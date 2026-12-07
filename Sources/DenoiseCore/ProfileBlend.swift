import Foundation

/// Estimates a noise profile at an ISO that has no measured profile, from measured profiles of the
/// same camera at other ISOs.
///
/// Noise variance changes smoothly and close to a power law with ISO, so every spectrum element and
/// every point of the brightness curve is interpolated linearly in log(variance) against log(ISO)
/// between the nearest measured ISO below and above. Profiles measured at the same ISO are averaged
/// first (in the log domain), which also averages out measurement scatter. Outside the measured
/// range it extrapolates from the two nearest ISOs, by at most `maxExtrapolationStops`.
public enum ProfileBlend {
    public static let maxExtrapolationStops = 1.0

    public enum Failure: Error, CustomStringConvertible {
        case needTwoISOs, incompatible, tooFar(nearest: Int)
        public var description: String {
            switch self {
            case .needTwoISOs: return "Estimating needs measured profiles at two or more different ISOs."
            case .incompatible: return "The profiles differ in chroma format or number of scales."
            case .tooFar(let n): return "The ISO is more than \(Int(maxExtrapolationStops)) stop outside the measured range (nearest: ISO \(n))."
            }
        }
    }

    /// The measured ISOs that would be used for `iso`, or nil when it cannot be estimated.
    public static func sources(for iso: Int, isos: [Int]) -> (Int, Int)? {
        let u = Array(Set(isos.filter { $0 > 0 })).sorted()
        guard u.count >= 2, iso > 0, !u.contains(iso) else { return nil }
        if let hi = u.first(where: { $0 > iso }), let lo = u.last(where: { $0 < iso }) { return (lo, hi) }
        let (a, b) = iso < u[0] ? (u[0], u[1]) : (u[u.count - 2], u[u.count - 1])
        let near = iso < u[0] ? a : b
        guard abs(log2(Double(iso) / Double(near))) <= maxExtrapolationStops + 1e-9 else { return nil }
        return (a, b)
    }

    public static func estimate(iso: Int, from profiles: [NoiseProfile]) throws -> NoiseProfile {
        let measured = profiles.filter { ($0.capture?.iso ?? 0) > 0 && $0.estimatedFrom == nil }
        guard let first = measured.first else { throw Failure.needTwoISOs }
        guard measured.allSatisfy({ $0.csx == first.csx && $0.csy == first.csy && $0.scales == first.scales }) else { throw Failure.incompatible }
        let isos = measured.map { $0.capture!.iso! }
        guard Set(isos).count >= 2 else { throw Failure.needTwoISOs }
        guard let (lo, hi) = sources(for: iso, isos: isos) else {
            let near = isos.min { abs(log(Double($0) / Double(iso))) < abs(log(Double($1) / Double(iso))) }!
            throw Failure.tooFar(nearest: near)
        }
        let A = measured.filter { $0.capture!.iso == lo }, B = measured.filter { $0.capture!.iso == hi }
        // common reference brightness: the mean of the sample brightnesses
        let all = A + B
        let refL = all.map(\.refLuma).reduce(0, +) / Float(all.count)
        let la = logAverage(A, refL), lb = logAverage(B, refL)
        let t = Float(log(Double(iso) / Double(lo)) / log(Double(hi) / Double(lo)))   // <0 or >1 when extrapolating
        func mix(_ a: Float, _ b: Float) -> Float { exp(a + (b - a) * t) }

        var out = first
        out.psd = zip(la.psd, lb.psd).map { s in zip(s.0, s.1).map { p in zip(p.0, p.1).map(mix) } }
        out.gain = zip(la.gain, lb.gain).map { p in zip(p.0, p.1).map(mix) }
        out.refLuma = refL
        out.brightnessAdaptive = all.contains { $0.brightnessAdaptive }
        out.sampleRect = []
        out.sampleFrame = 0
        out.created = Date()
        var c = (A.first?.capture ?? first.capture) ?? CaptureInfo()
        c.iso = iso
        c.shutter = nil; c.aperture = nil; c.focalLength = nil; c.lens = nil; c.recorded = nil
        out.capture = c
        out.estimatedFrom = [lo, hi]
        return out
    }

    /// Log of psd and gain, renormalized to the reference brightness `refL` and averaged over profiles.
    private static func logAverage(_ ps: [NoiseProfile], _ refL: Float) -> (psd: [[[Float]]], gain: [[Float]]) {
        let n = Float(ps.count)
        var psd = ps[0].psd.map { $0.map { $0.map { _ in Float(0) } } }
        var gain = ps[0].gain.map { $0.map { _ in Float(0) } }
        for p in ps {
            for pl in 0..<3 {
                let g0 = max(p.gainAt(plane: pl, luma: refL), 1e-6)
                for s in 0..<p.scales { for k in 0..<p.psd[s][pl].count { psd[s][pl][k] += log(max(p.psd[s][pl][k] * g0, 1e-12)) / n } }
                for i in 0..<p.gain[pl].count { gain[pl][i] += log(max(p.gain[pl][i] / g0, 1e-6)) / n }
            }
        }
        return (psd, gain)
    }
}

extension ProfileBuilder {
    /// Region-free noise level vs brightness, for comparing clips: in each of `bins` luma bands, the
    /// 10th percentile of the high-frequency DCT energy of 8×8 blocks over all frames (the flattest
    /// blocks, Ponomarenko-style), as an 8-bit σ. Bands with fewer than 300 blocks are nil.
    /// Biased low in absolute terms, but the same bias for every clip.
    public static func noiseCurve(frames: [YCbCrFrame], bins: Int = 12) -> [[Float?]] {
        var out: [[Float?]] = []
        for p in 0..<3 {
            var e = [[Float]](repeating: [], count: bins)
            var c = [Float](repeating: 0, count: 64)
            var hf: [Int] = []
            for v in 0..<8 { for u in 0..<8 where u + v >= 3 { hf.append(v * 8 + u) } }
            for fr in frames {
                let pl = fr.planes[p], Y = fr.planes[0]
                let sx = p == 0 ? 1 : fr.csx, sy = p == 0 ? 1 : fr.csy
                var y = 0
                while y + 8 <= pl.h {
                    var x = 0
                    while x + 8 <= pl.w {
                        c.withUnsafeMutableBufferPointer { DCT8.forward(pl.ptr + y * pl.w + x, stride: pl.w, out: $0.baseAddress!) }
                        var L: Float = 0
                        if p == 0 { L = c[0] / 8 } else {
                            var s: Float = 0
                            for yy in stride(from: y * sy, to: min((y + 8) * sy, Y.h), by: 2) {
                                for xx in stride(from: x * sx, to: min((x + 8) * sx, Y.w), by: 2) { s += Y[xx, yy] }
                            }
                            L = s / Float(max(1, (8 * sy / 2) * (8 * sx / 2)))
                        }
                        if L > 0.01 && L < 0.98 {
                            var h: Float = 0
                            for k in hf { h += c[k] * c[k] }
                            e[min(bins - 1, Int(L * Float(bins)))].append(h / Float(hf.count))
                        }
                        x += 8
                    }
                    y += 8
                }
            }
            out.append(e.map { v in
                guard v.count >= 300 else { return nil }
                let s = v.sorted()
                return sqrt(s[s.count / 10]) * 255
            })
        }
        return out
    }
}
