import Foundation
import simd

public struct RegionRect: Codable, Equatable, Sendable {
    public var x: Int, y: Int, w: Int, h: Int
    public init(x: Int, y: Int, w: Int, h: Int) { self.x = x; self.y = y; self.w = w; self.h = h }
    public var asArray: [Int] { [x, y, w, h] }
}

public enum RegionWarning: Equatable, Sendable, Hashable {
    case tooSmall                   // not usable
    case small                      // usable but less accurate
    case notUniform([String])       // channels with structure
    case clipping([String])         // R/G/B channels with clipped values
    case lowNoise                   // almost no noise measured
    case noTemporalCheck

    public var isError: Bool { if case .tooSmall = self { return true }; return false }

    public var title: String {
        switch self {
        case .tooSmall: return "Area too small (min 64×64)"
        case .small: return "Small area: profile may be less accurate"
        case .notUniform(let c): return "Not uniform: " + c.joined(separator: ", ")
        case .clipping(let c): return "Clipping: " + c.joined(separator: ", ")
        case .lowNoise: return "Very little noise detected"
        case .noTemporalCheck: return ""
        }
    }

    public var help: String {
        switch self {
        case .tooSmall: return "Select at least 64×64 pixels; 128×128 or more is recommended."
        case .small: return "Larger areas give a more precise noise profile, especially for the low-frequency (blotchy) components."
        case .notUniform: return "The area seems to contain details, edges, gradients or texture in these channels. Details get mistaken for noise, so the profile will overestimate noise and the filter will remove details. Pick a flat, featureless area (wall, sky, out-of-focus background). Check the Profile Assist views below: a good area looks like pure, even grain."
        case .clipping: return "Many pixels sit exactly at the darkest or brightest value in these channels (crushed blacks or blown highlights). Clipping cuts off part of the noise, so it is underestimated there. Dark areas are fine as long as they are not crushed."
        case .lowNoise: return "The measured noise is extremely low. The area may be clipped, over-compressed or already denoised."
        case .noTemporalCheck: return ""
        }
    }
}

public struct RegionAnalysis: Sendable {
    public var rect: RegionRect
    public var psd: [[[Float]]]          // [scale][plane][64]
    public var sigma8: [Float]           // per plane noise std at scale 0, 8-bit units
    public var meanLuma: Float
    public var warnings: [RegionWarning]
    public var uniformity: [Float]       // per plane: 1 = perfectly uniform, larger = structure
    public var isUsable: Bool { !warnings.contains(where: { $0.isError }) }
    public var isGood: Bool { warnings.filter { $0 != .small }.isEmpty }

    /// A single number like the "noise level" readout: Y noise std in 8-bit units.
    public var noiseLevel: Float { sigma8[0] }
}

/// CPU-side analysis tools: noise spectrum estimation, region quality checks,
/// brightness dependency fitting and automatic sample search.
public enum ProfileBuilder {
    public static let defaultScales = 4

    // MARK: - Pyramid on CPU (same filter as the GPU path)

    struct Img {
        var d: [Float]
        var w: Int
        var h: Int
        @inline(__always) subscript(x: Int, y: Int) -> Float { d[y * w + x] }
    }

    static func img(_ p: Plane) -> Img {
        Img(d: Array(UnsafeBufferPointer(start: p.ptr, count: p.count)), w: p.w, h: p.h)
    }

    static func down2(_ s: Img) -> Img {
        let dw = (s.w + 1) / 2, dh = (s.h + 1) / 2
        let k: [Float] = [0.125, 0.375, 0.375, 0.125]
        // horizontal
        var t = [Float](repeating: 0, count: dw * s.h)
        for y in 0..<s.h {
            for x in 0..<dw {
                var a: Float = 0
                for i in 0..<4 { a += k[i] * s.d[y * s.w + min(max(2 * x - 1 + i, 0), s.w - 1)] }
                t[y * dw + x] = a
            }
        }
        var o = [Float](repeating: 0, count: dw * dh)
        for y in 0..<dh {
            for x in 0..<dw {
                var a: Float = 0
                for j in 0..<4 { a += k[j] * t[min(max(2 * y - 1 + j, 0), s.h - 1) * dw + x] }
                o[y * dw + x] = a
            }
        }
        return Img(d: o, w: dw, h: dh)
    }

    // MARK: - Spectrum estimation

    struct PSDResult {
        var psd: [Float]
        var tileRatio: Float      // upper-tail tile HF energy over the smooth noise-level surface
        var meanRatio: Float      // tile-mean variance vs expectation
        var blocks: Int
        var tileMeanVar: Float = 0
        var tileArea: Float = 0
        var tileAllowedLog: Float = 0
    }

    /// Extracts a region and removes a least-squares polynomial trend (plane, or quadratic
    /// surface for large regions) so smooth shading/vignetting/bokeh gradients are not
    /// mistaken for low-frequency noise.
    static func extractDetrended(_ im: Img, x0: Int, y0: Int, w: Int, h: Int) -> [Float] {
        var r = [Float](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w { r[y * w + x] = im[min(x0 + x, im.w - 1), min(y0 + y, im.h - 1)] } }
        let quadratic = min(w, h) >= 64
        let nb = quadratic ? 6 : 3
        let sx = 2.0 / Double(max(w - 1, 1)), sy = 2.0 / Double(max(h - 1, 1))
        func basis(_ x: Int, _ y: Int, _ out: inout [Double]) {
            let u = Double(x) * sx - 1, v = Double(y) * sy - 1
            out[0] = 1; out[1] = u; out[2] = v
            if nb == 6 { out[3] = u * u; out[4] = v * v; out[5] = u * v }
        }
        var A = [Double](repeating: 0, count: nb * nb), b = [Double](repeating: 0, count: nb)
        var f = [Double](repeating: 0, count: 6)
        for y in 0..<h { for x in 0..<w {
            basis(x, y, &f)
            let v = Double(r[y * w + x])
            for i in 0..<nb { b[i] += f[i] * v; for j in 0..<nb { A[i * nb + j] += f[i] * f[j] } }
        } }
        // Gaussian elimination with partial pivoting
        for c in 0..<nb {
            var piv = c
            for i in (c + 1)..<nb where abs(A[i * nb + c]) > abs(A[piv * nb + c]) { piv = i }
            if piv != c { for j in 0..<nb { A.swapAt(c * nb + j, piv * nb + j) }; b.swapAt(c, piv) }
            let d = A[c * nb + c]
            if abs(d) < 1e-12 { continue }
            for i in 0..<nb where i != c {
                let m = A[i * nb + c] / d
                if m == 0 { continue }
                for j in 0..<nb { A[i * nb + j] -= m * A[c * nb + j] }
                b[i] -= m * b[c]
            }
        }
        var coef = [Double](repeating: 0, count: nb)
        for i in 0..<nb { coef[i] = abs(A[i * nb + i]) > 1e-12 ? b[i] / A[i * nb + i] : 0 }
        for y in 0..<h { for x in 0..<w {
            basis(x, y, &f)
            var t = 0.0
            for i in 0..<nb { t += coef[i] * f[i] }
            r[y * w + x] -= Float(t)
        } }
        return r
    }

    static func estimatePSD(_ im: Img, x0: Int, y0: Int, w: Int, h: Int) -> PSDResult? {
        guard w >= 10, h >= 10 else { return nil }
        let r = extractDetrended(im, x0: x0, y0: y0, w: w, h: h)
        let step = (w * h < 64 * 64) ? 1 : 2
        var coefs: [[Float]] = []
        var energies: [Float] = []
        var origins: [(Int, Int)] = []
        var c = [Float](repeating: 0, count: 64)
        r.withUnsafeBufferPointer { rp in
            var y = 0
            while y + 8 <= h {
                var x = 0
                while x + 8 <= w {
                    c.withUnsafeMutableBufferPointer { cp in
                        DCT8.forward(rp.baseAddress! + y * w + x, stride: w, out: cp.baseAddress!)
                    }
                    var sq = [Float](repeating: 0, count: 64)
                    var e: Float = 0
                    for k in 0..<64 { sq[k] = c[k] * c[k]; if k > 0 { e += sq[k] } }
                    coefs.append(sq); energies.append(e); origins.append((x, y))
                    x += step
                }
                y += step
            }
        }
        guard coefs.count >= 4 else { return nil }
        // trimmed mean: drop the highest-energy blocks (outliers / small details)
        let q: Float = 0.08
        let sorted = energies.sorted()
        let cut = sorted[min(sorted.count - 1, Int(Float(sorted.count) * (1 - q)))]
        var psd = [Float](repeating: 0, count: 64)
        var n: Float = 0
        for (i, sq) in coefs.enumerated() where energies[i] <= cut {
            for k in 0..<64 { psd[k] += sq[k] }
            n += 1
        }
        for k in 0..<64 { psd[k] /= max(n, 1) }
        // bias correction for trimming a ~chi-square distribution with effective dof
        let s1 = psd[1...].reduce(0, +), s2 = psd[1...].reduce(0) { $0 + $1 * $1 }
        let dof = s2 > 0 ? 2 * s1 * s1 / s2 : 63
        let sd = sqrt(2 / max(dof, 1))
        let z: Float = 1.405, phi: Float = 0.1487
        let corr = 1 / max(0.5, 1 - phi / (1 - q) * sd)
        for k in 0..<64 { psd[k] *= corr }
        // DC: the plane fit removed the region mean; per-block DC variance stays valid.
        _ = z

        // --- uniformity: tile statistics
        let tilesX = max(2, w / 32), tilesY = max(2, h / 32)
        var tileE = [Float](repeating: 0, count: tilesX * tilesY)
        var tileN = [Float](repeating: 0, count: tilesX * tilesY)
        for (i, o) in origins.enumerated() {
            let tx = min(tilesX - 1, (o.0 + 4) * tilesX / w), ty = min(tilesY - 1, (o.1 + 4) * tilesY / h)
            tileE[ty * tilesX + tx] += energies[i]
            tileN[ty * tilesX + tx] += 1
        }
        var tx: [Float] = [], ty: [Float] = [], tl: [Float] = []
        for j in 0..<tilesY { for i in 0..<tilesX where tileN[j * tilesX + i] > 0 && tileE[j * tilesX + i] > 0 {
            tx.append((Float(i) + 0.5) / Float(tilesX) * 2 - 1)
            ty.append((Float(j) + 0.5) / Float(tilesY) * 2 - 1)
            tl.append(log(tileE[j * tilesX + i] / tileN[j * tilesX + i]))
        } }
        let rawRatio = tileOutlierRatio(x: tx, y: ty, logE: tl)
        // How much tile energies scatter by chance depends on the noise statistics: heavy-tailed or
        // compressed noise and few blocks per tile scatter more than Gaussian grain. The block-energy
        // spread is measured on trimmed blocks but capped relative to the Gaussian value implied by the
        // PSD, so texture cannot widen its own tolerance.
        var em: Double = 0, e2: Double = 0, ne: Double = 0
        for e in energies where e <= cut { em += Double(e); e2 += Double(e) * Double(e); ne += 1 }
        em /= max(ne, 1); e2 /= max(ne, 1)
        let cv2trim = em > 0 ? Float(max(0, e2 - em * em) / (em * em)) : 0
        let cv2 = min(cv2trim, 3 * 2 / max(dof, 1))
        let tileAreaPx = Float(w * h) / Float(tilesX * tilesY)
        let sigT = sqrt(1.5 * cv2 / max(1, tileAreaPx / 64))
        let zt: Float = tl.count >= 25 ? 1.75 : sqrt(2 * log(Float(max(2, tl.count))))
        let allowedLog = 1.25 * zt * sigT + 0.1

        // tile means of the detrended data (compared later against the coarser-scale noise level)
        var means: [Float] = []
        for ty in 0..<tilesY { for tx in 0..<tilesX {
            let xa = tx * w / tilesX, xb = (tx + 1) * w / tilesX, ya = ty * h / tilesY, yb = (ty + 1) * h / tilesY
            var s: Float = 0
            for y in ya..<yb { for x in xa..<xb { s += r[y * w + x] } }
            means.append(s / Float(max(1, (xb - xa) * (yb - ya))))
        } }
        let mm = means.reduce(0, +) / Float(means.count)
        let mv = means.reduce(0) { $0 + ($1 - mm) * ($1 - mm) } / Float(max(1, means.count - 1))
        let tileArea = tileAreaPx
        // provisional expectation for white-ish noise; analyze() replaces it using the next scale's PSD,
        // which captures low-frequency (blotchy) noise correlation
        let expected = psd[0] / 64 / max(1, tileArea / 64)
        let meanRatio = expected > 0 ? mv / expected : 1
        return PSDResult(psd: psd, tileRatio: rawRatio, meanRatio: meanRatio, blocks: coefs.count,
                         tileMeanVar: mv, tileArea: tileArea, tileAllowedLog: allowedLog)
    }

    /// Detail shows up as tiles whose noise energy is locally too high. A smooth change of the noise
    /// level across the area (brightness-dependent noise, vignetting, uneven compression) is legitimate,
    /// so a robust low-order surface is removed from the log tile energies first. Returns the energy
    /// ratio of the upper-tail tiles over that surface (~1.1-1.25 for pure noise).
    static func tileOutlierRatio(x: [Float], y: [Float], logE: [Float]) -> Float {
        let n = logE.count
        guard n >= 2 else { return 1 }
        let nb = n >= 30 ? 6 : (n >= 9 ? 3 : 1)
        func basis(_ i: Int) -> [Float] {
            let b: [Float] = [1, x[i], y[i], x[i] * x[i], x[i] * y[i], y[i] * y[i]]
            return Array(b[0..<nb])
        }
        var wts = [Float](repeating: 1, count: n)
        var res = logE
        for _ in 0..<3 {
            var A = [Double](repeating: 0, count: nb * nb), bv = [Double](repeating: 0, count: nb)
            for i in 0..<n where wts[i] > 0 {
                let b = basis(i)
                for r in 0..<nb { bv[r] += Double(b[r] * logE[i]); for c in 0..<nb { A[r * nb + c] += Double(b[r] * b[c]) } }
            }
            for r in 0..<nb { A[r * nb + r] += 1e-6 }
            guard let coef = solve(A, bv, nb) else { break }
            for i in 0..<n {
                let b = basis(i)
                var f: Double = 0
                for r in 0..<nb { f += coef[r] * Double(b[r]) }
                res[i] = logE[i] - Float(f)
            }
            let srt = res.sorted()
            let med = srt[n / 2]
            let mad = res.map { abs($0 - med) }.sorted()[n / 2] * 1.4826
            for i in 0..<n { wts[i] = abs(res[i] - med) > max(2.5 * mad, 0.05) ? 0 : 1 }
        }
        let srt = res.sorted()
        let med = srt[n / 2]
        // ignore the top ~4% of tiles: small specks are already removed by the trimmed PSD mean
        let idx = n >= 25 ? n - 1 - Int(Float(n) * 0.04) : n - 1
        return exp(srt[idx] - med)
    }

    static func solve(_ Ain: [Double], _ bin: [Double], _ n: Int) -> [Double]? {
        var A = Ain, b = bin
        for c in 0..<n {
            var p = c
            for r in c + 1..<n where abs(A[r * n + c]) > abs(A[p * n + c]) { p = r }
            if abs(A[p * n + c]) < 1e-12 { return nil }
            if p != c { for k in 0..<n { A.swapAt(c * n + k, p * n + k) }; b.swapAt(c, p) }
            for r in 0..<n where r != c {
                let f = A[r * n + c] / A[c * n + c]
                if f == 0 { continue }
                for k in c..<n { A[r * n + k] -= f * A[c * n + k] }
                b[r] -= f * b[c]
            }
        }
        return (0..<n).map { b[$0] / A[$0 * n + $0] }
    }


    // MARK: - Region analysis

    public static func analyze(frame: YCbCrFrame, rect inRect: RegionRect, matrix: ColorMatrix,
                               scales: Int = defaultScales) -> RegionAnalysis {
        var rect = inRect
        rect.x = max(0, min(rect.x, frame.w - 1)); rect.y = max(0, min(rect.y, frame.h - 1))
        rect.w = max(1, min(rect.w, frame.w - rect.x)); rect.h = max(1, min(rect.h, frame.h - rect.y))
        var warnings: [RegionWarning] = []
        if rect.w < 64 || rect.h < 64 {
            warnings.append(.tooSmall)
            return RegionAnalysis(rect: rect, psd: [], sigma8: [0, 0, 0], meanLuma: 0, warnings: warnings, uniformity: [1, 1, 1])
        }
        if rect.w < 128 || rect.h < 128 { warnings.append(.small) }
        let inRectClamped = rect

        // work on a padded crop (aligned to the coarsest grid) instead of the whole frame:
        // identical result inside the region, independent of the frame size
        let align = 32, margin = 32
        let cx0 = max(0, (rect.x - margin) / align * align), cy0 = max(0, (rect.y - margin) / align * align)
        let cx1 = min(frame.w, rect.x + rect.w + margin), cy1 = min(frame.h, rect.y + rect.h + margin)
        var base: [Img] = []
        for p in 0..<3 {
            let pl = frame.planes[p]
            let sx = p == 0 ? 1 : frame.csx, sy = p == 0 ? 1 : frame.csy
            let px0 = cx0 / sx, py0 = cy0 / sy
            let pw = min(pl.w - px0, (cx1 - cx0 + sx - 1) / sx), ph = min(pl.h - py0, (cy1 - cy0 + sy - 1) / sy)
            var d = [Float](repeating: 0, count: pw * ph)
            for y in 0..<ph { for x in 0..<pw { d[y * pw + x] = pl.ptr[(py0 + y) * pl.w + px0 + x] } }
            base.append(Img(d: d, w: pw, h: ph))
        }
        var imgs: [[Img]] = [base]
        for s in 1..<scales { imgs.append(imgs[s - 1].map { down2($0) }) }
        rect.x -= cx0; rect.y -= cy0     // region coordinates inside the crop (restored below)

        var psd: [[[Float]]] = []
        var uniform: [Float] = [1, 1, 1]
        var structured: [String] = []
        let chanNames = ["Y", "Cb", "Cr"]
        var base0 = [PSDResult?](repeating: nil, count: 3)
        for s in 0..<scales {
            var row: [[Float]] = []
            for p in 0..<3 {
                let sx = p == 0 ? 1 : frame.csx, sy = p == 0 ? 1 : frame.csy
                let f = 1 << s
                let x0 = rect.x / sx / f, y0 = rect.y / sy / f
                let w = rect.w / sx / f, h = rect.h / sy / f
                if let res = estimatePSD(imgs[s][p], x0: x0, y0: y0, w: w, h: h) {
                    row.append(res.psd)
                    if s == 0 { base0[p] = res }
                } else if let prev = psd.last?[p] {
                    // region too small at this scale: extrapolate geometrically from the two finer scales
                    if psd.count >= 2 {
                        let prev2 = psd[psd.count - 2][p]
                        let r = min(1.0, max(0.1, prev.reduce(0, +) / max(prev2.reduce(0, +), 1e-12)))
                        row.append(prev.map { $0 * r * r / max(r, 0.5) })
                    } else {
                        row.append(prev.map { $0 * 0.5 })
                    }
                } else {
                    row.append([Float](repeating: 1e-8, count: 64))
                }
            }
            psd.append(row)
        }
        // uniformity: combine the two indicators (each ~1 at the warning threshold)
        for p in 0..<3 {
            guard let r0 = base0[p] else { continue }
            var meanRatio = r0.meanRatio
            if psd.count > 1 {
                // a scale-1 block DC covers ~16x16 px: its variance/64 is the variance of a 16 px mean,
                // including correlated (blotchy) noise; a tile mean averages tileArea/256 of those
                let exp16 = psd[1][p][0] / 64
                let expected = exp16 / max(1, r0.tileArea / 256)
                if expected > 0 { meanRatio = r0.tileMeanVar / expected }
            }
            // compressed chroma noise is far more heavy-tailed than luma grain -> wider base tolerance
            let base: Float = p == 0 ? 1.6 : 2.2
            let thr = max(log(base), r0.tileAllowedLog)
            let tileU = exp(log(max(r0.tileRatio, 1)) / thr * log(Float(1.5))) / 1.5   // 1 at threshold
            let u = max(tileU, sqrt(max(meanRatio, 0) / 12))
            uniform[p] = u
            if ProcessInfo.processInfo.environment["DN_STATS"] != nil {
                FileHandle.standardError.write(String(format: "  uni[%d] tile %.2f thr %.2f mean %.2f\n", p, r0.tileRatio, exp(thr), meanRatio).data(using: .utf8)!)
            }
            if u > 1 { structured.append(chanNames[p]) }
        }
        if !structured.isEmpty { warnings.append(.notUniform(structured)) }

        // Clipping = values piled up at one extreme code (crushed blacks / blown highlights).
        // Detected as a histogram spike at the min/max of each channel; plain dark noise
        // (including chroma noise that maps to negative RGB) is not clipping.
        var lsum: Float = 0
        var clipCh: [String] = []
        let fr = inRectClamped
        for p in 0..<3 {
            let pl = frame.planes[p]
            let sx = p == 0 ? 1 : frame.csx, sy = p == 0 ? 1 : frame.csy
            var vals: [Float] = []
            vals.reserveCapacity(fr.w * fr.h / (sx * sy))
            for y in stride(from: fr.y / sy, to: (fr.y + fr.h) / sy, by: 1) {
                for x in stride(from: fr.x / sx, to: (fr.x + fr.w) / sx, by: 1) {
                    let v = pl[min(x, pl.w - 1), min(y, pl.h - 1)]
                    vals.append(v)
                    if p == 0 { lsum += v }
                }
            }
            guard let mn = vals.min(), let mx = vals.max(), mx > mn else { continue }
            let tol: Float = 0.6 / 876   // well below one 10-bit code
            let atMin = vals.reduce(0) { $0 + ($1 <= mn + tol ? 1 : 0) }
            let atMax = vals.reduce(0) { $0 + ($1 >= mx - tol ? 1 : 0) }
            let frac = 0.02 * Float(vals.count)
            // pile-up at an extreme that is also a plausible clip level
            let lowClip = Float(atMin) > frac && (p != 0 || mn < 0.1)
            let highClip = Float(atMax) > frac && (p != 0 || mx > 0.9)
            if lowClip || highClip {
                let name = ["Y", "Cb", "Cr"][p]
                clipCh.append(p == 0 ? (lowClip ? "Y (black)" : "Y (white)") : name)
            }
        }
        let npx = Float(fr.w * fr.h)
        if !clipCh.isEmpty { warnings.append(.clipping(clipCh)) }
        _ = matrix

        let sigma8 = (0..<3).map { p -> Float in sqrt(psd[0][p].reduce(0, +) / 64) * 255 }
        if sigma8[0] < 0.12 { warnings.append(.lowNoise) }
        return RegionAnalysis(rect: inRectClamped, psd: psd, sigma8: sigma8, meanLuma: lsum / npx, warnings: warnings, uniformity: uniform)
    }

    // MARK: - Brightness dependency (Ponomarenko-style flat block selection)

    /// Fits the per-channel noise gain vs luma over whole frames, normalized to 1 at `refLuma`.
    public static func fitBrightnessGain(frames: [YCbCrFrame], psd0: [[Float]], refLuma: Float) -> [[Float]] {
        let bins = 16
        var gains: [[Float]] = []
        for p in 0..<3 {
            let base = psd0[p]
            var hf: [Int] = [], lf: [Int] = []
            for v in 0..<8 { for u in 0..<8 {
                let s = u + v
                if s >= 4 { hf.append(v * 8 + u) } else if s >= 1 && s <= 2 { lf.append(v * 8 + u) }
            } }
            let sumHF = hf.reduce(Float(0)) { $0 + base[$1] }
            let sumAC = base[1...].reduce(0, +)
            var samples = [[(Float, Float)]](repeating: [], count: bins)
            for fr in frames {
                let pl = img(fr.planes[p])
                let Yp = fr.planes[0]
                let sx = p == 0 ? 1 : fr.csx, sy = p == 0 ? 1 : fr.csy
                var c = [Float](repeating: 0, count: 64)
                pl.d.withUnsafeBufferPointer { dp in
                    var y = 0
                    while y + 8 <= pl.h {
                        var x = 0
                        while x + 8 <= pl.w {
                            c.withUnsafeMutableBufferPointer { cp in
                                DCT8.forward(dp.baseAddress! + y * pl.w + x, stride: pl.w, out: cp.baseAddress!)
                            }
                            // luma of the block
                            var L: Float = 0
                            if p == 0 { L = c[0] / 8 } else {
                                var s: Float = 0, n: Float = 0
                                var yy = y * sy
                                while yy < min((y + 8) * sy, Yp.h) {
                                    var xx = x * sx
                                    while xx < min((x + 8) * sx, Yp.w) { s += Yp[xx, yy]; n += 1; xx += 2 }
                                    yy += 2
                                }
                                L = s / max(n, 1)
                            }
                            // skip blocks touching clipped values (they hide noise)
                            var clippedBlock = false
                            if p == 0 {
                                for yy in y..<(y + 8) where !clippedBlock {
                                    for xx in x..<(x + 8) {
                                        let v = dp[yy * pl.w + xx]
                                        if v <= 0.004 || v >= 0.996 { clippedBlock = true; break }
                                    }
                                }
                            } else {
                                let L0 = L
                                if L0 <= 0.01 || L0 >= 0.985 { clippedBlock = true }
                            }
                            if clippedBlock { x += 4; continue }
                            var l: Float = 0
                            for k in lf { l += c[k] * c[k] / max(base[k], 1e-12) }
                            var h: Float = 0
                            if p == 0 {
                                for k in hf { h += c[k] * c[k] }
                                h /= max(sumHF, 1e-12)
                            } else {
                                for k in 1..<64 { h += c[k] * c[k] }
                                h /= max(sumAC, 1e-12)
                            }
                            let b = min(bins - 1, max(0, Int(L * Float(bins))))
                            samples[b].append((l, h))
                            x += 4
                        }
                        y += 4
                    }
                }
            }
            var g = [Float?](repeating: nil, count: bins)
            for b in 0..<bins where samples[b].count >= 60 {
                if p == 0 {
                    // luma: Ponomarenko selection of the flattest blocks (lowest LF energy)
                    let s = samples[b].sorted { $0.0 < $1.0 }
                    let take = max(20, s.count / 10)
                    let rs = s.prefix(take).map { $0.1 }.sorted()
                    g[b] = max(rs[rs.count / 2], 1e-4)
                } else {
                    // chroma: low percentile of the whole-spectrum ratio (texture only adds energy)
                    let rs = samples[b].map { $0.1 }.sorted()
                    g[b] = max(rs[rs.count / 10], 1e-4)
                }
            }
            // fill gaps with nearest valid bin
            let valid = (0..<bins).filter { g[$0] != nil }
            var gb = [Float](repeating: 1, count: bins)
            if !valid.isEmpty {
                for b in 0..<bins {
                    let nb = valid.min(by: { abs($0 - b) < abs($1 - b) })!
                    gb[b] = g[nb]!
                }
                // light smoothing in log domain
                var lg = gb.map { log($0) }
                for _ in 0..<(p == 0 ? 1 : 3) {
                    var sm = lg
                    for b in 0..<bins {
                        let a = lg[max(0, b - 1)], c = lg[min(bins - 1, b + 1)]
                        sm[b] = 0.25 * a + 0.5 * lg[b] + 0.25 * c
                    }
                    lg = sm
                }
                gb = lg.map { exp($0) }
            }
            func interp(_ L: Float) -> Float {
                let x = L * Float(bins) - 0.5
                let i = max(0, min(bins - 2, Int(floor(x))))
                let f = max(0, min(1, x - Float(i)))
                return gb[i] * (1 - f) + gb[i + 1] * f
            }
            let ref = max(interp(refLuma), 1e-6)
            var lut = [Float](repeating: 1, count: NoiseProfile.lutSize)
            for i in 0..<NoiseProfile.lutSize {
                let L = Float(i) / Float(NoiseProfile.lutSize - 1)
                lut[i] = p == 0 ? min(12, max(0.05, interp(L) / ref)) : min(6, max(0.15, interp(L) / ref))
            }
            gains.append(lut)
        }
        // chroma noise comes from the same sensor noise as luma: regularize the (much less
        // reliable, often quantization-dominated) chroma curves toward the luma curve
        for p in 1..<3 {
            for i in 0..<NoiseProfile.lutSize {
                let own = min(4, max(0.25, gains[p][i])), luma = min(4, max(0.25, gains[0][i]))
                gains[p][i] = sqrt(own * luma)
            }
        }
        return gains
    }

    // MARK: - Profile creation

    public static func makeProfile(analysis: RegionAnalysis, frame: YCbCrFrame, gainFrames: [YCbCrFrame]?,
                                   frameIndex: Int, name: String = "Profile") -> NoiseProfile {
        let flat = [[Float]](repeating: [Float](repeating: 1, count: NoiseProfile.lutSize), count: 3)
        var gain = flat
        if let gf = gainFrames, !gf.isEmpty {
            gain = fitBrightnessGain(frames: gf, psd0: analysis.psd[0], refLuma: analysis.meanLuma)
        }
        var p = NoiseProfile(name: name, scales: analysis.psd.count, psd: analysis.psd, gain: gain,
                             refLuma: analysis.meanLuma, csx: frame.csx, csy: frame.csy)
        p.sampleRect = analysis.rect.asArray
        p.sampleFrame = frameIndex
        p.brightnessAdaptive = gainFrames != nil
        return p
    }

    // MARK: - Automatic sample search

    /// Finds the best flat area for profiling.
    public static func autoFindRegion(frame: YCbCrFrame, matrix: ColorMatrix) -> RegionRect? {
        let W = frame.w, H = frame.h
        let size = max(128, min(256, min(W, H) / 6))
        guard W >= size, H >= size else { return nil }
        // per 8x8 block HF energy for each plane on the luma block grid
        let bw = W / 8, bh = H / 8
        var energy = [[Float]](repeating: [Float](repeating: 0, count: bw * bh), count: 3)
        var lmean = [Float](repeating: 0, count: bw * bh)
        var c = [Float](repeating: 0, count: 64)
        for p in 0..<3 {
            let pl = frame.planes[p]
            let sx = p == 0 ? 1 : frame.csx, sy = p == 0 ? 1 : frame.csy
            for by in 0..<bh { for bx in 0..<bw {
                let x0 = min(bx * 8 / sx, pl.w - 8), y0 = min(by * 8 / sy, pl.h - 8)
                c.withUnsafeMutableBufferPointer { cp in
                    DCT8.forward(pl.ptr + y0 * pl.w + x0, stride: pl.w, out: cp.baseAddress!)
                }
                var e: Float = 0
                for k in 1..<64 where (k % 8) + (k / 8) >= 3 { e += c[k] * c[k] }
                energy[p][by * bw + bx] = e
                if p == 0 { lmean[by * bw + bx] = c[0] / 8 }
            } }
        }
        struct Cand { var rect: RegionRect; var score: Float }
        var cands: [Cand] = []
        let nb = size / 8
        let stride = max(2, nb / 4)
        var by = 0
        while by + nb <= bh {
            var bx = 0
            while bx + nb <= bw {
                var lsum: Float = 0
                var score: Float = 0
                var ok = true
                for p in 0..<3 {
                    // robust statistics of block HF energy: median level and spread
                    var es: [Float] = []
                    es.reserveCapacity(nb * nb)
                    for yy in by..<(by + nb) { for xx in bx..<(bx + nb) {
                        es.append(energy[p][yy * bw + xx])
                        if p == 0 { lsum += lmean[yy * bw + xx] }
                    } }
                    es.sort()
                    let med = es[es.count / 2]
                    let q90 = es[min(es.count - 1, es.count * 9 / 10)]
                    if p == 0 && med * 255 * 255 < 0.02 { ok = false }   // no noise: clipped / synthetic flat
                    let spread = q90 / max(med, 1e-12)                   // ~1.5-2 for pure noise, larger for texture/edges
                    // low HF level = no texture (relative to other areas of similar noise), even spread = no edges
                    score += (p == 0 ? 1.0 : 0.5) * (log(max(med, 1e-12)) + 2.5 * log(spread))
                }
                let lm = lsum / Float(nb * nb)
                if lm < 0.06 || lm > 0.94 { ok = false }
                if ok { cands.append(Cand(rect: RegionRect(x: bx * 8, y: by * 8, w: size, h: size), score: score)) }
                bx += stride
            }
            by += stride
        }
        guard !cands.isEmpty else { return nil }
        cands.sort { $0.score < $1.score }
        // keep the best non-overlapping candidates, then judge them with the full analysis
        var picked: [Cand] = []
        for c in cands {
            let overlaps = picked.contains { abs($0.rect.x - c.rect.x) < size / 2 && abs($0.rect.y - c.rect.y) < size / 2 }
            if !overlaps { picked.append(c) }
            if picked.count >= 40 { break }
        }
        var best: (RegionRect, Float)? = nil
        for cand in picked {
            let a = analyze(frame: frame, rect: cand.rect, matrix: matrix, scales: 2)
            let bad = Float(a.warnings.filter { $0 != .small }.count)
            let unif = a.uniformity.enumerated().reduce(Float(0)) { $0 + ($1.offset == 0 ? 2 : 1) * max($1.element, 0.5) }
            let s = bad * 10 + unif * 2 + 0.3 * log(max(a.sigma8[0], 0.05)) + cand.score * 0.05
            if best == nil || s < best!.1 { best = (cand.rect, s) }
        }
        return best?.0
    }

    // MARK: - Profile assist visualization

    /// Contrast-enhanced high-pass view of a plane around `rect` (Neat-style "Profile Assist").
    /// Returns 8-bit gray pixels of size (ow, oh) covering the luma-space area `area`.
    public static func assistImage(frame: YCbCrFrame, plane p: Int, area: RegionRect, sigma: Float) -> (pixels: [UInt8], w: Int, h: Int) {
        let pl = frame.planes[p]
        let sx = p == 0 ? 1 : frame.csx, sy = p == 0 ? 1 : frame.csy
        let x0 = max(0, area.x / sx), y0 = max(0, area.y / sy)
        let w = max(1, min(pl.w - x0, area.w / sx)), h = max(1, min(pl.h - y0, area.h / sy))
        var src = [Float](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w { src[y * w + x] = pl[x0 + x, y0 + y] } }
        // local mean (box 9x9 via integral image) and enhanced residual
        var integ = [Double](repeating: 0, count: (w + 1) * (h + 1))
        for y in 0..<h {
            var row: Double = 0
            for x in 0..<w { row += Double(src[y * w + x]); integ[(y + 1) * (w + 1) + x + 1] = integ[y * (w + 1) + x + 1] + row }
        }
        let r = 4
        var plane = [UInt8](repeating: 0, count: w * h)
        // robust noise estimate of the surroundings (MAD of the detail), so edges in the
        // selection cannot inflate the normalization and flatten the view
        var absd: [Float] = []
        absd.reserveCapacity(w * h / 4 + 1)
        var yy = 0
        while yy < h {
            var xx = 0
            while xx < w {
                let xa = max(0, xx - r), xb = min(w, xx + r + 1), ya = max(0, yy - r), yb = min(h, yy + r + 1)
                let sum = integ[yb * (w + 1) + xb] - integ[ya * (w + 1) + xb] - integ[yb * (w + 1) + xa] + integ[ya * (w + 1) + xa]
                absd.append(abs(src[yy * w + xx] - Float(sum / Double((xb - xa) * (yb - ya)))))
                xx += 2
            }
            yy += 2
        }
        absd.sort()
        let robust = absd.isEmpty ? sigma : 1.4826 * absd[absd.count / 2]
        let s = max(min(sigma, robust * 1.5), robust, 1e-4)
        for y in 0..<h { for x in 0..<w {
            let xa = max(0, x - r), xb = min(w, x + r + 1), ya = max(0, y - r), yb = min(h, y + r + 1)
            let sum = integ[yb * (w + 1) + xb] - integ[ya * (w + 1) + xb] - integ[yb * (w + 1) + xa] + integ[ya * (w + 1) + xa]
            let m = Float(sum / Double((xb - xa) * (yb - ya)))
            // local detail normalized by the noise level: pure noise looks like even grain,
            // edges/texture stand out strongly
            let d = (src[y * w + x] - m) / (4 * s)
            plane[y * w + x] = UInt8(max(0, min(255, (0.5 + 0.45 * tanh(d)) * 255)))
        } }
        // resample to luma geometry so all channels line up
        let ow = w * sx, oh = h * sy
        var out = [UInt8](repeating: 0, count: ow * oh)
        for y in 0..<oh { for x in 0..<ow { out[y * ow + x] = plane[(y / sy) * w + x / sx] } }
        return (out, ow, oh)
    }
}
