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
        let step = settings.quality.step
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
                                      lumaW: Int32(w), lumaH: Int32(h))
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
                gpu.dispatchGroups(enc, "filter3d", gw: pgw, gh: pgh, maxFrames: nF)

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
    /// Print GPU timings / match acceptance (debug).
    var debugStats = ProcessInfo.processInfo.environment["DN_STATS"] != nil

    func fuse(filtered: [[Plane]], noisy: [[Plane]]) -> YCbCrFrame {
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
            // amount: blend with the original
            let amount = p == 0 ? settings.lumaAmount : settings.chromaAmount
            if amount < 0.999 {
                let o = Plane(w: final.w, h: final.h, gpu: gpu)
                var cnt = UInt32(o.count)
                var t = max(0, min(1, amount))
                enc.setBuffer(noisy[0][p].buffer, offset: 0, index: 0)
                enc.setBuffer(final.buffer, offset: 0, index: 1)
                enc.setBuffer(o.buffer, offset: 0, index: 2)
                enc.setBytes(&cnt, length: 4, index: 3)
                enc.setBytes(&t, length: 4, index: 4)
                gpu.dispatch1D(enc, "blend", n: o.count)
                final = o
            }
            if p == 0 && settings.sharpen > 0.001 {
                let o = Plane(w: final.w, h: final.h, gpu: gpu)
                var sp = SharpParams(w: Int32(o.w), h: Int32(o.h), amount: settings.sharpen * 1.5,
                                     thresh: profile.sigma(plane: 0) * 1.0)
                enc.setBuffer(final.buffer, offset: 0, index: 0)
                enc.setBuffer(o.buffer, offset: 0, index: 1)
                enc.setBytes(&sp, length: MemoryLayout<SharpParams>.size, index: 2)
                gpu.dispatch2D(enc, "sharpen", w: o.w, h: o.h)
                final = o
            }
            outPlanes.append(final)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let csx = (noisy[0][0].w + noisy[0][1].w - 1) / noisy[0][1].w
        let csy = (noisy[0][0].h + noisy[0][1].h - 1) / noisy[0][1].h
        return YCbCrFrame(planes: outPlanes, csx: csx, csy: csy)
    }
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

    /// Filtered output at a single scale with no fusion (for diagnostics).
    public func noisyFrame(_ t: Int) throws -> YCbCrFrame {
        let p = try preparedFrame(t)
        return YCbCrFrame(planes: p.scales[0], csx: 1, csy: 1)
    }
}
