import Foundation
import Metal
import simd

/// A frame prepared for filtering: its scale pyramid, motion-estimation pyramid and
/// motion fields toward its temporal neighbors.
final class PreparedFrame {
    let index: Int
    let scales: [[Plane]]     // [scale][plane]
    let me: [Plane]           // luma pyramid for motion estimation
    var mv: [Int: MTLBuffer] = [:]   // neighbor index -> int2 field (scale-0 pixel units, 8x8 grid)
    var mvW: Int { (scales[0][0].w + 7) / 8 }
    var mvH: Int { (scales[0][0].h + 7) / 8 }

    init(index: Int, scales: [[Plane]], me: [Plane]) {
        self.index = index
        self.scales = scales
        self.me = me
    }
}

/// Basic estimate (pass 1 output) of a frame, per scale and plane.
final class BasicFrame {
    let scales: [[Plane]]
    init(scales: [[Plane]]) { self.scales = scales }
}

/// GPU-side copy of the profile with the user's band noise-level multipliers applied.
final class ProfileGPU {
    let psd: [[MTLBuffer]]      // [scale][plane]
    let psdMean: [[Float]]      // [scale][plane] (raw, without multipliers)
    let gain: [MTLBuffer]       // [plane]

    init(profile: NoiseProfile, settings: FilterSettings, gpu: GPU) {
        var psd: [[MTLBuffer]] = []
        var means: [[Float]] = []
        for s in 0..<profile.scales {
            var row: [MTLBuffer] = []
            var mrow: [Float] = []
            for p in 0..<3 {
                let levels = p == 0 ? settings.lumaLevels : settings.chromaLevels
                var v = profile.psd[s][p]
                for k in 0..<64 {
                    let band = FrequencyBand.of(scale: s, u: k % 8, v: k / 8)
                    let m = band.rawValue < levels.count ? levels[band.rawValue] : 1
                    v[k] *= m * m
                }
                row.append(gpu.device.makeBuffer(bytes: v, length: 256, options: .storageModeShared)!)
                mrow.append(profile.psd[s][p].reduce(0, +) / 64)
            }
            psd.append(row)
            means.append(mrow)
        }
        self.psd = psd
        self.psdMean = means
        gain = (0..<3).map { gpu.device.makeBuffer(bytes: profile.gain[$0], length: NoiseProfile.lutSize * 4, options: .storageModeShared)! }
    }
}

/// The filter engine. Not thread safe: use from one thread/actor at a time.
public final class DenoiseEngine {
    let gpu: GPU
    public private(set) var profile: NoiseProfile
    public private(set) var settings: FilterSettings
    private var profGPU: ProfileGPU
    private var scratch: [String: MTLBuffer] = [:]

    public init(profile: NoiseProfile, settings: FilterSettings, gpu: GPU = .shared) {
        self.gpu = gpu
        self.profile = profile
        self.settings = settings
        profGPU = ProfileGPU(profile: profile, settings: settings, gpu: gpu)
    }

    public func update(profile: NoiseProfile? = nil, settings: FilterSettings? = nil) {
        if let p = profile { self.profile = p }
        if let s = settings { self.settings = s }
        profGPU = ProfileGPU(profile: self.profile, settings: self.settings, gpu: gpu)
    }

    private func scratchBuffer(_ name: String, bytes: Int) -> MTLBuffer {
        if let b = scratch[name], b.length >= bytes { return b }
        let b = gpu.buffer(bytes: bytes)
        scratch[name] = b
        return b
    }

    public func releaseScratch() { scratch.removeAll() }

    // MARK: - Preparation

    func numScales(w: Int, h: Int) -> Int {
        var s = 1
        var cw = w, ch = h
        let maxS = min(settings.scales, profile.scales)
        while s < maxS {
            cw = (cw + 1) / 2; ch = (ch + 1) / 2
            // chroma planes must stay >= 16 px for 8x8 patches to be meaningful
            if cw / 2 < 16 || ch < 16 { break }
            s += 1
        }
        return s
    }

    func prepare(_ frame: YCbCrFrame, index: Int) -> PreparedFrame {
        let S = numScales(w: frame.w, h: frame.h)
        var scales: [[Plane]] = [frame.planes]
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        func down(_ src: Plane) -> Plane {
            let dst = Plane(w: (src.w + 1) / 2, h: (src.h + 1) / 2, gpu: gpu)
            var d = Dims(sw: Int32(src.w), sh: Int32(src.h), dw: Int32(dst.w), dh: Int32(dst.h))
            enc.setBuffer(src.buffer, offset: 0, index: 0)
            enc.setBuffer(dst.buffer, offset: 0, index: 1)
            enc.setBytes(&d, length: MemoryLayout<Dims>.size, index: 2)
            gpu.dispatch2D(enc, "down2", w: dst.w, h: dst.h)
            return dst
        }
        for s in 1..<max(S, 1) {
            scales.append(scales[s - 1].map { down($0) })
        }
        var me = scales.map { $0[0] }
        while me.count < 6, min(me.last!.w, me.last!.h) / 2 >= 24 {
            me.append(down(me.last!))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return PreparedFrame(index: index, scales: scales, me: me)
    }

    // MARK: - Motion estimation

    func computeMotion(center: PreparedFrame, neighbors: [PreparedFrame]) {
        let todo = neighbors.filter { $0.index != center.index && center.mv[$0.index] == nil }
        guard !todo.isEmpty else { return }
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        let L = min(center.me.count, todo.map { $0.me.count }.min() ?? 1)
        for ref in todo {
            var parent: MTLBuffer? = nil
            var pw = 0, ph = 0
            for l in stride(from: L - 1, through: 0, by: -1) {
                let cur = center.me[l], rf = ref.me[l]
                let bw = (cur.w + 7) / 8, bh = (cur.h + 7) / 8
                let out = gpu.buffer(bytes: bw * bh * 8)
                let sigma = sqrt(profGPU.psdMean[min(l, profGPU.psdMean.count - 1)][0] * 4.0 / pow(2.0, Float(max(0, l - profGPU.psdMean.count + 1))))
                var p = MEParams(w: Int32(cur.w), h: Int32(cur.h), bw: Int32(bw), bh: Int32(bh),
                                 searchR: Int32(l == L - 1 ? (L >= 4 ? 5 : 8) : 1), hasParent: parent == nil ? 0 : 1,
                                 pw: Int32(pw), ph: Int32(ph), lambda: 4.0 * sigma + 0.002)
                enc.setBuffer(cur.buffer, offset: 0, index: 0)
                enc.setBuffer(rf.buffer, offset: 0, index: 1)
                enc.setBuffer(parent ?? out, offset: 0, index: 2)
                enc.setBuffer(out, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout<MEParams>.size, index: 4)
                gpu.dispatch2D(enc, "me_search", w: bw, h: bh)
                parent = out; pw = bw; ph = bh
            }
            center.mv[ref.index] = parent
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if debugStats {
            print(String(format: "motion gpu %.0f ms (%d fields)", (cb.gpuEndTime - cb.gpuStartTime) * 1000, todo.count))
        }
    }

    // MARK: - Filter pass

    /// Runs one pass on the frame `window[center]`. Returns per-scale filtered planes.
    func runPass(pass: Int, window: [PreparedFrame], center: Int, pilots: [BasicFrame]?) -> [[Plane]] {
        let c = window[center]
        let S = c.scales.count
        let nF = window.count
        // non-local grouping aggregates every group member, so a sparser reference grid suffices
        let step = nonLocalBlocks(nFrames: window.count) > 0 ? max(settings.quality.step, nonLocalPatchStep) : settings.quality.step
        let mvW = c.mvW, mvH = c.mvH
        var results: [[Plane]] = []

        let cb = gpu.queue.makeCommandBuffer()!

        // stacked motion fields: slot j holds center -> window[j]
        let mvStack = scratchBuffer("mv", bytes: nF * mvW * mvH * 8)
        do {
            let blit = cb.makeBlitCommandEncoder()!
            for (j, f) in window.enumerated() {
                if j == center {
                    blit.fill(buffer: mvStack, range: (j * mvW * mvH * 8)..<((j + 1) * mvW * mvH * 8), value: 0)
                } else if let field = c.mv[f.index] {
                    blit.copy(from: field, sourceOffset: 0, to: mvStack, destinationOffset: j * mvW * mvH * 8, size: mvW * mvH * 8)
                }
            }
            blit.endEncoding()
        }

        for s in 0..<S {
            let planes = c.scales[s]
            let Yp = planes[0]
            let w = Yp.w, h = Yp.h
            if w < 8 || h < 8 {
                results.append(planes)
                continue
            }
            // stack frames (and pilots) per plane
            var stacks: [MTLBuffer] = []
            var pstacks: [MTLBuffer] = []
            let blit = cb.makeBlitCommandEncoder()!
            for p in 0..<3 {
                let n = planes[p].count * 4
                let st = scratchBuffer("st\(s)_\(p)", bytes: nF * n)
                for (j, f) in window.enumerated() {
                    blit.copy(from: f.scales[s][p].buffer, sourceOffset: 0, to: st, destinationOffset: j * n, size: n)
                }
                stacks.append(st)
                if let pil = pilots {
                    let ps = scratchBuffer("ps\(s)_\(p)", bytes: nF * n)
                    for j in 0..<nF {
                        blit.copy(from: pil[j].scales[s][p].buffer, sourceOffset: 0, to: ps, destinationOffset: j * n, size: n)
                    }
                    pstacks.append(ps)
                } else {
                    pstacks.append(st)
                }
                let acc = scratchBuffer("acc\(p)", bytes: n * 2)
                blit.fill(buffer: acc, range: 0..<(n * 2), value: 0)
            }
            blit.endEncoding()

            let enc = cb.makeComputeCommandEncoder()!
            // --- luma patch matching
            let gw = (w - 8 + step - 1) / step + 1
            let gh = (h - 8 + step - 1) / step + 1
            let matches = scratchBuffer("match\(s)", bytes: gw * gh * nF * 8)
            let tau = max(0.05, settings.motionThreshold)
            var mp = MatchParams(w: Int32(w), h: Int32(h), step: Int32(step), gw: Int32(gw), gh: Int32(gh),
                                 nFrames: Int32(nF), center: Int32(center), R: Int32(s == 0 ? 2 : 1),
                                 scaleShift: Int32(s), mvW: Int32(mvW), mvH: Int32(mvH), planeSize: Int32(w * h),
                                 thrMul: pass == 1 ? 2.0 * (1.0 + 1.0 * tau) : 0.5 + 1.5 * tau,
                                 thrAbs: pass == 1 ? 1e-6 : 2e-7,
                                 psdMean: profGPU.psdMean[s][0], usePilot: pilots == nil ? 0 : 1,
                                 subpel: (pilots != nil && subpelEnabled) ? 1 : 0, pilotNoise: 0.15,
                                 relTol: relTol * tau * Float(1 << s))
            enc.setBuffer(stacks[0], offset: 0, index: 0)
            enc.setBuffer(pstacks[0], offset: 0, index: 1)
            enc.setBuffer(mvStack, offset: 0, index: 2)
            enc.setBuffer(profGPU.gain[0], offset: 0, index: 3)
            enc.setBuffer(matches, offset: 0, index: 4)
            enc.setBytes(&mp, length: MemoryLayout<MatchParams>.size, index: 5)
            gpu.dispatchGroups(enc, "match_patches", gw: gw, gh: gh, maxFrames: nF)

            // --- same-frame similar patches (non-local grouping)
            let K = min(nonLocalBlocks(nFrames: nF), 16 - nF)
            let smatches = scratchBuffer("smatch\(s)", bytes: max(1, gw * gh * K) * 8)
            if K > 0 {
                var sp = SpatialMatchParams(w: Int32(w), h: Int32(h), step: Int32(step), gw: Int32(gw), gh: Int32(gh),
                                            center: Int32(center), planeSize: Int32(w * h), R: Int32(nonLocalRadius), K: Int32(K),
                                            usePilot: pilots == nil ? 0 : 1, minDist: Int32(nonLocalMinDist), cstride: Int32(nonLocalStride),
                                            thrMul: pass == 1 ? nonLocalThr1 : nonLocalThr2, thrAbs: pass == 1 ? 1e-6 : 2e-7,
                                            psdMean: profGPU.psdMean[s][0], pilotNoise: 0.15, relTol: nonLocalRelTol)
                enc.setBuffer(stacks[0], offset: 0, index: 0)
                enc.setBuffer(pstacks[0], offset: 0, index: 1)
                enc.setBuffer(profGPU.gain[0], offset: 0, index: 2)
                enc.setBuffer(smatches, offset: 0, index: 3)
                enc.setBytes(&sp, length: MemoryLayout<SpatialMatchParams>.size, index: 4)
                enc.setComputePipelineState(gpu.pipeline("match_spatial"))
                enc.dispatchThreadgroups(MTLSize(width: gw, height: gh, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            }

            // --- 3D filtering per plane
            var outPlanes: [Plane] = []
            let spatial: Float = settings.spatialEnabled ? 1.0 : 0.0
            let temporal = settings.temporalStrength * settings.temporalStrength
            for p in 0..<3 {
                let pl = planes[p]
                let isC = p > 0
                let csx = isC ? (Yp.w + pl.w - 1) / pl.w : 1
                let csy = isC ? (Yp.h + pl.h - 1) / pl.h : 1
                let pgw = (pl.w - 8 + step - 1) / step + 1
                let pgh = (pl.h - 8 + step - 1) / step + 1
                let n = pl.count * 4
                let acc = scratchBuffer("acc\(p)", bytes: n * 2)
                var fp = FilterParams(w: Int32(pl.w), h: Int32(pl.h), planeSize: Int32(pl.count), step: Int32(step),
                                      gw: Int32(pgw), gh: Int32(pgh), nFrames: Int32(nF), center: Int32(center),
                                      pass: Int32(pass), mgw: Int32(gw), mgh: Int32(gh), mstep: Int32(step),
                                      mw: Int32(w), mh: Int32(h), csx: Int32(csx), csy: Int32(csy),
                                      isChroma: isC ? 1 : 0, refineR: (isC && chromaRefine) ? 1 : 0,
                                      lambdaHard: 2.7, spatialMult: spatial, temporalMult: temporal,
                                      lumaW: Int32(w), lumaH: Int32(h), nSpatial: Int32(K), nAggregate: Int32(min(K, nonLocalAggregateCount)))
                enc.setBuffer(stacks[p], offset: 0, index: 0)
                enc.setBuffer(pstacks[p], offset: 0, index: 1)
                enc.setBuffer(matches, offset: 0, index: 2)
                enc.setBuffer(profGPU.psd[s][p], offset: 0, index: 3)
                enc.setBuffer(profGPU.gain[p], offset: 0, index: 4)
                enc.setBuffer(planes[0].buffer, offset: 0, index: 5)
                enc.setBuffer(gpu.tdctBuffer, offset: 0, index: 6)
                enc.setBuffer(gpu.dctBuffer, offset: 0, index: 7)
                enc.setBuffer(gpu.windowBuffer, offset: 0, index: 8)
                enc.setBuffer(acc, offset: 0, index: 9)
                enc.setBuffer(acc, offset: n, index: 10)
                enc.setBytes(&fp, length: MemoryLayout<FilterParams>.size, index: 11)
                enc.setBuffer(smatches, offset: 0, index: 12)
                gpu.dispatchGroups(enc, "filter3d", gw: pgw, gh: pgh, maxFrames: nF + K)

                let out = Plane(w: pl.w, h: pl.h, gpu: gpu)
                var cnt = UInt32(pl.count)
                enc.setBuffer(acc, offset: 0, index: 0)
                enc.setBuffer(acc, offset: n, index: 1)
                enc.setBuffer(pl.buffer, offset: 0, index: 2)
                enc.setBuffer(out.buffer, offset: 0, index: 3)
                enc.setBytes(&cnt, length: 4, index: 4)
                gpu.dispatch1D(enc, "normalize_acc", n: pl.count)
                outPlanes.append(out)
            }
            enc.endEncoding()
            results.append(outPlanes)
        }
        cb.commit()
        cb.waitUntilCompleted()
        if debugStats {
            print(String(format: "pass %d gpu %.0f ms (nF %d)", pass, (cb.gpuEndTime - cb.gpuStartTime) * 1000, nF))
        }
        if debugStats {
            var line = "pass \(pass) accept:"
            for s in 0..<S {
                let w = c.scales[s][0].w, h = c.scales[s][0].h
                if w < 8 || h < 8 { continue }
                let gw = (w - 8 + step - 1) / step + 1, gh = (h - 8 + step - 1) / step + 1
                let m = scratch["match\(s)"]!.contents().bindMemory(to: SIMD2<Int32>.self, capacity: gw * gh * nF)
                var acc = 0
                for i in 0..<(gw * gh * nF) where m[i].x != -32768 { acc += 1 }
                line += String(format: " s%d %.0f%%", s, 100 * Double(acc - gw * gh) / Double(max(1, gw * gh * (nF - 1))))
            }
            print(line)
        }
        return results
    }

    // MARK: - Multiscale fusion and finishing

    /// final_s = E_s + up(final_{s+1} - down(E_s)), coarsest first.
    // Tuned internals (see README "Validation"):
    /// Chroma does its own motion refinement (worse than reusing sub-pel luma motion: off).
    var chromaRefine = false
    /// Half-pel refinement in the pilot-based (second pass) matching.
    var subpelEnabled = true
    /// Match tolerance relative to patch signal variance (absorbs sub-pixel/aliasing mismatch, x2 per scale).
    var relTol: Float = 0.02
    /// Band-limiting of the coarse-scale correction during multiscale fusion.
    var fusionBlur: Float = 1.0
    /// Non-local grouping: search radius (pixels at each scale) and match thresholds (x noise variance).
    var nonLocalRadius = Int(ProcessInfo.processInfo.environment["DN_NLR"] ?? "") ?? 18
    var nonLocalThr1 = Float(ProcessInfo.processInfo.environment["DN_NLT1"] ?? "") ?? 3.0
    var nonLocalThr2 = Float(ProcessInfo.processInfo.environment["DN_NLT2"] ?? "") ?? 1.0
    var nonLocalStride = Int(ProcessInfo.processInfo.environment["DN_NLS"] ?? "") ?? 3
    var nonLocalPatchStep = Int(ProcessInfo.processInfo.environment["DN_NLSTEP"] ?? "") ?? 3
    var nonLocalMinDist = Int(ProcessInfo.processInfo.environment["DN_NLMIN"] ?? "") ?? 6
    var nonLocalRelTol = Float(ProcessInfo.processInfo.environment["DN_NLREL"] ?? "") ?? 0.1

    /// Number of same-frame similar patches per group.
    func nonLocalBlocks(nFrames: Int) -> Int {
        if let e = ProcessInfo.processInfo.environment["DN_NLK"], let k = Int(e) { return k }
        if settings.similarBlocks >= 0 { return settings.similarBlocks }
        // Only without temporal neighbours: with them, mixing in same-frame patches measured worse
        // (synthetic test, radius 1 and 2: -0.4 to -0.5 dB luma).
        guard nFrames == 1 else { return 0 }
        return settings.quality == .best ? 15 : 8
    }

    /// How many same-frame group members are written back besides the reference patch.
    /// 3 of 8 is within 0.1 dB of writing back all 15 at about a quarter of the time.
    var nonLocalAggregateCount: Int {
        if let e = ProcessInfo.processInfo.environment["DN_NLAGG"], let k = Int(e) { return k }
        return settings.quality == .best ? 16 : 3
    }
    /// Print GPU timings / match acceptance (debug).
    var debugStats = ProcessInfo.processInfo.environment["DN_STATS"] != nil

    /// Multiscale fusion of the filtered scales (before amount / sharpening).
    func fuseScales(filtered: [[Plane]]) -> [Plane] {
        let S = filtered.count
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        var outPlanes: [Plane] = []
        for p in 0..<3 {
            var final = filtered[S - 1][p]
            if S > 1 {
                for s in stride(from: S - 2, through: 0, by: -1) {
                    let E = filtered[s][p]
                    let coarse = final
                    var d = Plane(w: coarse.w, h: coarse.h, gpu: gpu)
                    var dims = Dims(sw: Int32(E.w), sh: Int32(E.h), dw: Int32(d.w), dh: Int32(d.h))
                    enc.setBuffer(E.buffer, offset: 0, index: 0)
                    enc.setBuffer(d.buffer, offset: 0, index: 1)
                    enc.setBytes(&dims, length: MemoryLayout<Dims>.size, index: 2)
                    gpu.dispatch2D(enc, "down2", w: d.w, h: d.h)
                    var cnt = UInt32(d.count)
                    enc.setBuffer(coarse.buffer, offset: 0, index: 0)
                    enc.setBuffer(d.buffer, offset: 0, index: 1)
                    enc.setBuffer(d.buffer, offset: 0, index: 2)
                    enc.setBytes(&cnt, length: 4, index: 3)
                    gpu.dispatch1D(enc, "sub", n: d.count)
                    // band-limit the coarse correction: the coarse scale is unreliable near its Nyquist
                    if fusionBlur > 0 {
                        let d2 = Plane(w: d.w, h: d.h, gpu: gpu)
                        var bp = BlurParams(w: Int32(d.w), h: Int32(d.h), mixw: fusionBlur)
                        enc.setBuffer(d.buffer, offset: 0, index: 0)
                        enc.setBuffer(d2.buffer, offset: 0, index: 1)
                        enc.setBytes(&bp, length: MemoryLayout<BlurParams>.size, index: 2)
                        gpu.dispatch2D(enc, "blur121", w: d.w, h: d.h)
                        d = d2
                    }
                    let o = Plane(w: E.w, h: E.h, gpu: gpu)
                    var ud = Dims(sw: Int32(d.w), sh: Int32(d.h), dw: Int32(E.w), dh: Int32(E.h))
                    enc.setBuffer(E.buffer, offset: 0, index: 0)
                    enc.setBuffer(d.buffer, offset: 0, index: 1)
                    enc.setBuffer(o.buffer, offset: 0, index: 2)
                    enc.setBytes(&ud, length: MemoryLayout<Dims>.size, index: 3)
                    gpu.dispatch2D(enc, "up2add", w: E.w, h: E.h)
                    final = o
                }
            }
            outPlanes.append(final)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return outPlanes
    }

    func fuse(filtered: [[Plane]], noisy: [[Plane]]) -> YCbCrFrame {
        finish(fused: fuseScales(filtered: filtered), noisy: noisy[0], settings: settings)
    }

    /// Final steps that do not need the filter to run again: blend with the original (amount)
    /// and noise-aware sharpening. Cheap, so slider changes can be applied to a cached result.
    public func finish(fused: [Plane], noisy: [Plane], settings: FilterSettings) -> YCbCrFrame {
        finish(fused: fused, noisy: noisy, settings: settings, sigma2: profile.psd[0][0].reduce(0, +) / 64, gain: profGPU.gain[0])
    }

    /// Finishing for an image whose noise is described by a measured luma noise variance per brightness
    /// (64 bins over 0...1) instead of the profile: developed RAW-data results, where amount, detail and
    /// sharpening must work on the full-resolution developed image, not on the half-resolution mosaic domain.
    public func finish(fused: [Plane], noisy: [Plane], settings: FilterSettings, noiseVariance lut: [Float]) -> YCbCrFrame {
        let ref = max(lut.sorted()[lut.count / 2], 1e-12)
        let g = lut.map { max($0, 1e-12) / ref }
        let buf = gpu.device.makeBuffer(bytes: g, length: g.count * 4, options: .storageModeShared)!
        return finish(fused: fused, noisy: noisy, settings: settings, sigma2: ref, gain: buf)
    }

    /// Luma noise variance per brightness (64 bins) from a noisy image and its denoised version: the
    /// median of the squared difference per bin of the denoised brightness (robust to lost detail),
    /// gaps filled from neighbours.
    public static func noiseVariance(noisy: Plane, denoised: Plane) -> [Float] {
        let n = NoiseProfile.lutSize
        var bins = [[Float]](repeating: [], count: n)
        let N = noisy.ptr, D = denoised.ptr
        let count = min(noisy.count, denoised.count)
        var i = 0
        while i < count {
            let d = N[i] - D[i]
            let b = min(n - 1, max(0, Int((D[i] * Float(n - 1)).rounded())))
            bins[b].append(d * d)
            i += 3
        }
        var v = [Float](repeating: -1, count: n)
        for b in 0..<n where bins[b].count >= 50 {
            var a = bins[b]
            let k = a.count / 2
            a.withUnsafeMutableBufferPointer { p in _ = p.partitionedMedian(k) }
            v[b] = a[k] / 0.455   // median of chi-square(1)
        }
        // fill gaps: nearest measured bin
        let known = (0..<n).filter { v[$0] >= 0 }
        guard !known.isEmpty else { return [Float](repeating: 1e-6, count: n) }
        for b in 0..<n where v[b] < 0 {
            let nb = known.min { abs($0 - b) < abs($1 - b) }!
            v[b] = v[nb]
        }
        return v
    }

    private func finish(fused: [Plane], noisy: [Plane], settings: FilterSettings, sigma2: Float, gain: MTLBuffer) -> YCbCrFrame {
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        var outPlanes: [Plane] = []
        for p in 0..<3 {
            var final = fused[p]
            if p == 0 && settings.detail > 0.001 {
                final = recoverDetail(enc, filtered: final, noisy: noisy[0], amount: settings.detail, sigma2: sigma2, gain: gain)
            }
            let amount = p == 0 ? settings.lumaAmount : settings.chromaAmount
            if amount < 0.999 {
                // keep fine grain; the coarse part of the noise (mottle) comes back much less (see grain_mix)
                let o = Plane(w: final.w, h: final.h, gpu: gpu)
                let w = Self.grainWeights(amount)
                var gp = GrainParams(w: Int32(o.w), h: Int32(o.h), fine: w.fine, coarse: w.coarse)
                enc.setBuffer(noisy[p].buffer, offset: 0, index: 0)
                enc.setBuffer(final.buffer, offset: 0, index: 1)
                enc.setBuffer(o.buffer, offset: 0, index: 2)
                enc.setBytes(&gp, length: MemoryLayout<GrainParams>.size, index: 3)
                gpu.dispatch2D(enc, "grain_mix", w: o.w, h: o.h)
                final = o
            }
            if p == 0 && settings.sharpen > 0.001 {
                let o = Plane(w: final.w, h: final.h, gpu: gpu)
                // Threshold at the noise left after filtering (a fraction of the profiled noise, plus whatever
                // the amount slider brought back; follows brightness through the gain curve), not at the
                // original noise: almost all real detail is below the original noise level after denoising,
                // so that would sharpen nothing.
                var sp = SharpParams(w: Int32(o.w), h: Int32(o.h), amount: settings.sharpen * sharpenGain,
                                     thresh: sigma2.squareRoot() * (sharpenThreshold + (1 - max(0, min(1, amount)))))
                enc.setBuffer(final.buffer, offset: 0, index: 0)
                enc.setBuffer(o.buffer, offset: 0, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<SharpParams>.size, index: 2)
                enc.setBuffer(gain, offset: 0, index: 3)
                gpu.dispatch2D(enc, "sharpen", w: o.w, h: o.h)
                final = o
            }
            outPlanes.append(final)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let csx = (noisy[0].w + noisy[1].w - 1) / noisy[1].w
        let csy = (noisy[0].h + noisy[1].h - 1) / noisy[1].h
        return YCbCrFrame(planes: outPlanes, csx: csx, csy: csy)
    }
    /// Weights of the fine (< ~1 px) and coarse parts of the removed noise for an amount: 1 - a and (1 - a)³,
    /// so 0 % is the original and e.g. 70 % keeps 30 % of the fine grain but under 3 % of the blotches.
    public static func grainWeights(_ amount: Float) -> (fine: Float, coarse: Float) {
        let k = 1 - max(0, min(1, amount))
        return (k, k * k * k)
    }

    // MARK: - Detail recovery

    /// Detail recovery: at 100% this fraction of the removed component returns in full texture; texture is
    /// the filtered image's local high-pass energy relative to the noise, faded in between `lo` and `hi`.
    var detailGain = Float(ProcessInfo.processInfo.environment["DN_DRK"] ?? "") ?? 0.7
    var detailLo = Float(ProcessInfo.processInfo.environment["DN_DRLO"] ?? "") ?? 0.02
    var detailHi = Float(ProcessInfo.processInfo.environment["DN_DRHI"] ?? "") ?? 0.2

    func recoverDetail(_ enc: MTLComputeCommandEncoder, filtered F: Plane, noisy N: Plane, amount: Float, sigma2: Float, gain: MTLBuffer) -> Plane {
        let out = Plane(w: F.w, h: F.h, gpu: gpu)
        var dp = DetailParams(w: Int32(F.w), h: Int32(F.h), amount: max(0, min(1, amount)) * detailGain,
                              sigma2: sigma2, lo: detailLo, hi: detailHi)
        enc.setBuffer(F.buffer, offset: 0, index: 0)
        enc.setBuffer(N.buffer, offset: 0, index: 1)
        enc.setBuffer(gain, offset: 0, index: 2)
        enc.setBuffer(out.buffer, offset: 0, index: 3)
        enc.setBytes(&dp, length: MemoryLayout<DetailParams>.size, index: 4)
        gpu.dispatch2D(enc, "detail_recover", w: F.w, h: F.h)
        return out
    }

    /// Sharpening: 100% adds this much of the fine detail; threshold as a fraction of the profiled noise.
    var sharpenGain = Float(ProcessInfo.processInfo.environment["DN_SHG"] ?? "") ?? 3.0
    var sharpenThreshold = Float(ProcessInfo.processInfo.environment["DN_SHT"] ?? "") ?? 0.15
}

/// Drives the engine over a sequence with a sliding temporal window.
/// Caches prepared frames, motion fields and basic estimates.
public final class TemporalProcessor {
    public let engine: DenoiseEngine
    public let frameCount: Int
    private let provider: (Int) throws -> YCbCrFrame
    private var prepared: [Int: PreparedFrame] = [:]
    private var basics: [Int: BasicFrame] = [:]

    /// `provider(i)` returns the noisy frame i (0 ..< frameCount).
    public init(engine: DenoiseEngine, frameCount: Int, provider: @escaping (Int) throws -> YCbCrFrame) {
        self.engine = engine
        self.frameCount = frameCount
        self.provider = provider
    }

    public func invalidateFilterResults() { basics.removeAll() }
    public func invalidateAll() { basics.removeAll(); prepared.removeAll() }

    private func preparedFrame(_ i: Int) throws -> PreparedFrame {
        if let p = prepared[i] { return p }
        let p = engine.prepare(try provider(i), index: i)
        prepared[i] = p
        return p
    }

    private func windowRange(_ t: Int) -> ClosedRange<Int> {
        let r = engine.settings.effectiveRadius
        return max(0, t - r)...min(frameCount - 1, t + r)
    }

    private func window(_ t: Int) throws -> ([PreparedFrame], Int) {
        let range = windowRange(t)
        let frames = try range.map { try preparedFrame($0) }
        let center = t - range.lowerBound
        engine.computeMotion(center: frames[center], neighbors: frames)
        return (frames, center)
    }

    private func basic(_ t: Int) throws -> BasicFrame {
        if let b = basics[t] { return b }
        let (frames, c) = try window(t)
        let b = BasicFrame(scales: engine.runPass(pass: 1, window: frames, center: c, pilots: nil))
        basics[t] = b
        return b
    }

    /// Denoised frame t.
    public func output(_ t: Int) throws -> YCbCrFrame {
        let r = engine.settings.effectiveRadius
        // evict what is no longer needed
        let keepLo = t - 2 * r - 1, keepHi = t + 2 * r + 1
        prepared = prepared.filter { $0.key >= keepLo && $0.key <= keepHi }
        basics = basics.filter { $0.key >= t - r - 1 && $0.key <= t + r + 1 }

        let (frames, c) = try window(t)
        let filtered: [[Plane]]
        if engine.settings.twoPass {
            let pil = try windowRange(t).map { try basic($0) }
            filtered = engine.runPass(pass: 2, window: frames, center: c, pilots: pil)
        } else {
            filtered = engine.runPass(pass: 1, window: frames, center: c, pilots: nil)
        }
        return engine.fuse(filtered: filtered, noisy: frames[c].scales)
    }

    /// The fused filter result before amount / sharpening, and the noisy frame at scale 0.
    /// `engine.finish` turns it into the output for any amount/sharpen settings.
    public func fused(_ t: Int) throws -> (fused: [Plane], noisy: [Plane]) {
        let r = engine.settings.effectiveRadius
        let keepLo = t - 2 * r - 1, keepHi = t + 2 * r + 1
        prepared = prepared.filter { $0.key >= keepLo && $0.key <= keepHi }
        basics = basics.filter { $0.key >= t - r - 1 && $0.key <= t + r + 1 }
        let (frames, c) = try window(t)
        let filtered = engine.settings.twoPass
            ? engine.runPass(pass: 2, window: frames, center: c, pilots: try windowRange(t).map { try basic($0) })
            : engine.runPass(pass: 1, window: frames, center: c, pilots: nil)
        return (engine.fuseScales(filtered: filtered), frames[c].scales[0])
    }

    /// Filtered output at a single scale with no fusion (for diagnostics).
    public func noisyFrame(_ t: Int) throws -> YCbCrFrame {
        let p = try preparedFrame(t)
        return YCbCrFrame(planes: p.scales[0], csx: 1, csy: 1)
    }
}

extension UnsafeMutableBufferPointer where Element == Float {
    /// Quickselect: moves the k-th smallest element to index k.
    mutating func partitionedMedian(_ k: Int) -> Float {
        var lo = 0, hi = count - 1
        while lo < hi {
            let pivot = self[(lo + hi) / 2]
            var i = lo, j = hi
            while i <= j {
                while self[i] < pivot { i += 1 }
                while self[j] > pivot { j -= 1 }
                if i <= j { swapAt(i, j); i += 1; j -= 1 }
            }
            if k <= j { hi = j } else if k >= i { lo = i } else { break }
        }
        return self[k]
    }
}
