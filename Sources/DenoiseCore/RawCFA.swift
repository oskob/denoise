import CoreImage
import Foundation
import ImageIO

// RAW denoising before demosaicing.
//
// The Bayer data is denoised as it comes off the sensor, before colour reconstruction (demosaicing) smears
// the noise into correlated clumps that are hard to tell from detail. Pipeline:
//
//   mosaic --(black/white, white balance)--> 4 half-resolution channels R, G1, G2, B
//          --(variance stabilization: generalized Anscombe, from the sensor's noise model)-->
//          --(4-point transform)--> Y, C1, C2 (filtered by the engine as luma + 2 chroma) and W (G1-G2,
//                                    shrunk locally)
//          --> inverse --> denoised mosaic --> DNG --> developed by Core Image like any RAW.

/// Sensor noise model in normalized units (0 = black, 1 = white level): variance = a * x + b.
public struct SensorNoise: Codable, Equatable, Sendable {
    public var a: Float
    public var b: Float
    public init(a: Float, b: Float) { self.a = a; self.b = b }
}

extension RawMosaic {
    /// Normalized value (black 0, white 1) of pixel (x, y), not white balanced.
    @inline(__always) func norm(_ x: Int, _ y: Int) -> Float {
        let k = (y & 1) * 2 + (x & 1)
        return (Float(data[y * width + x]) - black[k]) / (white - black[k])
    }

    /// Estimates the sensor noise model from the image itself: for 8×8 blocks of each colour channel,
    /// the mean and the variance of a diagonal high-pass; per brightness bin the low quantile of the
    /// variances (the flattest blocks) is taken as noise, and a line is fitted.
    public func estimateNoise() -> SensorNoise {
        let w2 = width / 2, h2 = height / 2
        let B = 8
        let bw = (w2 - 1) / B, bh = (h2 - 1) / B
        var samples: [(m: Float, v: Float)] = []
        samples.reserveCapacity(bw * bh * 4)
        let lock = NSLock()
        for k in 0..<4 {
            let ox = k & 1, oy = k >> 1
            DispatchQueue.concurrentPerform(iterations: bh) { by in
                var local: [(Float, Float)] = []
                for bx in 0..<bw {
                    var s = 0.0, s2 = 0.0, sm = 0.0, n = 0.0
                    var clipped = false
                    for yy in 0..<B {
                        for xx in 0..<B {
                            let x = (bx * B + xx) * 2 + ox, y = (by * B + yy) * 2 + oy
                            let p00 = norm(x, y), p10 = norm(x + 2, y), p01 = norm(x, y + 2), p11 = norm(x + 2, y + 2)
                            if p00 > 0.9 { clipped = true }
                            let d = Double(p00 - p10 - p01 + p11) * 0.5
                            s += d; s2 += d * d; sm += Double(p00); n += 1
                        }
                    }
                    if clipped { continue }
                    let v = (s2 - s * s / n) / (n - 1)
                    local.append((Float(sm / n), Float(v)))
                }
                lock.lock(); samples.append(contentsOf: local.map { (m: $0.0, v: $0.1) }); lock.unlock()
            }
        }
        // quantile correction: the q-quantile of block variances of pure noise, relative to the true variance
        let q: Float = 0.25
        let corr: Float = {
            var rng = SystemRandomNumberGenerator()
            var vs: [Float] = []
            for _ in 0..<3000 {
                var g = [Float](repeating: 0, count: 81)
                for i in 0..<81 { g[i] = gaussian(&rng) }
                var s = 0.0, s2 = 0.0
                for y in 0..<8 { for x in 0..<8 {
                    let d = Double(g[y * 9 + x] - g[y * 9 + x + 1] - g[(y + 1) * 9 + x] + g[(y + 1) * 9 + x + 1]) * 0.5
                    s += d; s2 += d * d
                } }
                vs.append(Float((s2 - s * s / 64) / 63))
            }
            vs.sort()
            return vs[Int(Float(vs.count) * q)]
        }()
        // bins over the brightness range (by quantiles of the block means, so each has enough blocks)
        samples.sort { $0.m < $1.m }
        let nb = 24
        var pts: [(m: Double, v: Double, w: Double)] = []
        for i in 0..<nb {
            let lo = samples.count * i / nb, hi = samples.count * (i + 1) / nb
            guard hi - lo >= 40 else { continue }
            let vs = samples[lo..<hi].map(\.v).sorted()
            let m = Double(samples[lo + (hi - lo) / 2].m)
            pts.append((m, Double(vs[Int(Float(vs.count) * q)] / corr), Double(hi - lo)))
        }
        // weighted line fit, dropping bins far above the line (texture everywhere at that brightness)
        var a = 0.0, b = 0.0
        var use = pts
        for _ in 0..<4 {
            var sw = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0
            for p in use {
                // relative error: weight by 1/v^2 so that the dark end (read noise) is fitted too
                let w = p.w / max(p.v * p.v, 1e-20)
                sw += w; sx += w * p.m; sy += w * p.v; sxx += w * p.m * p.m; sxy += w * p.m * p.v
            }
            let det = sw * sxx - sx * sx
            guard det > 0 else { break }
            a = (sw * sxy - sx * sy) / det
            b = (sy - a * sx) / sw
            let kept = pts.filter { $0.v < 1.5 * (a * $0.m + b) }
            if kept.count == use.count || kept.count < 3 { break }
            use = kept
        }
        if a <= 0 {   // no usable brightness range: assume pure read noise
            a = 1e-6
            b = pts.map(\.v).min() ?? 1e-6
        }
        return SensorNoise(a: Float(max(a, 1e-7)), b: Float(max(b, 1e-9)))
    }
}

/// Small deterministic generator (reproducible synthetic profiles).
struct SplitMix: RandomNumberGenerator {
    var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

@inline(__always) func gaussian<G: RandomNumberGenerator>(_ rng: inout G) -> Float {
    let u1 = Float.random(in: Float.ulpOfOne..<1, using: &rng), u2 = Float.random(in: 0..<1, using: &rng)
    return sqrt(-2 * log(u1)) * cos(2 * .pi * u2)
}

/// Half-resolution variant (2×2 packing), kept for comparison (`dncli rawexp`): it halves luminance resolution, so the
/// app uses CFAFullTransform. Its VST parameters and inverse are shared with the full-resolution variant.
/// Mosaic <-> filter-domain frame. The frame is half the sensor resolution, 4:4:4, planes (Y, C1, C2);
/// the fourth component W (G1 - G2) is kept here and shrunk separately.
public final class CFATransform: @unchecked Sendable {
    public let width: Int        // half resolution
    public let height: Int
    public let noise: SensorNoise
    let cfa: [Int]
    let black: [Float]
    let white: Float
    let wbn: [Float]             // per colour R, G, B, G2, normalized to green
    let k0: [Float]              // per colour: VST offset
    public let ac: [Float]       // per colour: shot-noise slope after white balance
    let sigma2: [Float]          // per colour: read-noise variance (normalized counts) after white balance

    public init(mosaic m: RawMosaic, noise: SensorNoise) {
        width = m.width / 2
        height = m.height / 2
        self.noise = noise
        cfa = m.cfa
        black = m.black
        white = m.white
        let g = m.wb[1] > 0 ? m.wb[1] : 1
        let wn = m.wb.map { $0 > 0 ? $0 / g : 1 }
        wbn = wn
        // white balanced v = g x: var = g a v + g^2 b
        ac = wn.map { $0 * noise.a }
        sigma2 = wn.map { gg in (gg * gg * noise.b) / ((gg * noise.a) * (gg * noise.a)) }
        // generalized Anscombe: 2 sqrt(v / a + sigma^2 + 3/8)  ==  2 / sqrt(a) * sqrt(v + k0)
        k0 = wn.map { gg in (gg * gg * noise.b) / (gg * noise.a) + 0.375 * gg * noise.a }
    }

    /// Filter-domain frame of the mosaic, and the W component.
    public func forward(_ m: RawMosaic) -> (frame: YCbCrFrame, w: [Float]) {
        let f = YCbCrFrame(w: width, h: height, csx: 1, csy: 1)
        var W = [Float](repeating: 0, count: width * height)
        let Y = f.planes[0].ptr, C1 = f.planes[1].ptr, C2 = f.planes[2].ptr
        let s2 = Float(2).squareRoot()
        W.withUnsafeMutableBufferPointer { wp in
            nonisolated(unsafe) let Wp = wp.baseAddress!
            DispatchQueue.concurrentPerform(iterations: height) { by in
                var e = [Float](repeating: 0, count: 4)
                for bx in 0..<width {
                    for k in 0..<4 {
                        let x = bx * 2 + (k & 1), y = by * 2 + (k >> 1)
                        let c = cfa[k]
                        let v = (Float(m.data[y * m.width + x]) - black[k]) / (white - black[k]) * wbn[c]
                        e[c] = (max(v + k0[c], 0)).squareRoot() - k0[c].squareRoot()
                    }
                    let i = by * width + bx
                    let R = e[0], G1 = e[1], B = e[2], G2 = e[3]
                    Y[i] = (R + G1 + G2 + B) * 0.25
                    C1[i] = (R - B) / (2 * s2)
                    C2[i] = (R + B - G1 - G2) * 0.25
                    Wp[i] = (G1 - G2) / (2 * s2)
                }
            }
        }
        return (f, W)
    }

    /// Noise variance of W (equal to that of the filter planes for white sensor noise).
    public var wNoiseVar: Float { (ac[1] + ac[3]) / 4 / 8 }

    /// W with noise removed by local Wiener shrinkage (it is mostly noise: the difference of the two greens).
    /// The noise level is over-estimated 3×: W carries almost no real detail, and leftover W noise turns into
    /// a maze pattern after demosaicing (synthetic M50 test: +0.6 dB luma, +0.4 dB chroma over 1×).
    public func shrinkW(_ W: [Float]) -> [Float] {
        let mode = ProcessInfo.processInfo.environment["DN_WMODE"] ?? "shrink"
        if mode == "zero" { return [Float](repeating: 0, count: W.count) }
        let n2 = wNoiseVar * (Float(ProcessInfo.processInfo.environment["DN_WK"] ?? "") ?? 3)
        var out = W
        let w = width, h = height
        W.withUnsafeBufferPointer { sp in
            out.withUnsafeMutableBufferPointer { dp in
                nonisolated(unsafe) let s = sp.baseAddress!, d = dp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: h) { y in
                    for x in 0..<w {
                        var e = Float(0), n: Float = 0
                        for dy in -2...2 { for dx in -2...2 {
                            let xx = min(max(x + dx, 0), w - 1), yy = min(max(y + dy, 0), h - 1)
                            let v = s[yy * w + xx]; e += v * v; n += 1
                        } }
                        e /= n
                        d[y * w + x] = s[y * w + x] * max(0, e - n2) / max(e, 1e-12)
                    }
                }
            }
        }
        return out
    }

    /// Back to a mosaic (raw values, black level included) from a filter-domain frame and W.
    /// `region` is where `frame` sits in the full half-resolution frame (crops for previews).
    public func inverse(_ f: YCbCrFrame, w Wf: [Float], region: RegionRect? = nil, template m: RawMosaic) -> [Float] {
        let r = region ?? RegionRect(x: 0, y: 0, w: width, h: height)
        let fw = f.w, fh = f.h
        var out = [Float](repeating: 0, count: fw * 2 * fh * 2)
        let Y = f.planes[0].ptr, C1 = f.planes[1].ptr, C2 = f.planes[2].ptr
        let s2 = Float(2).squareRoot()
        out.withUnsafeMutableBufferPointer { op in
            nonisolated(unsafe) let o = op.baseAddress!
            DispatchQueue.concurrentPerform(iterations: fh) { by in
                var e = [Float](repeating: 0, count: 4)
                for bx in 0..<fw {
                    let i = by * fw + bx
                    let gi = (by + r.y) * width + (bx + r.x)
                    let wv = Wf.isEmpty ? 0 : Wf[gi]
                    e[0] = Y[i] + C2[i] + s2 * C1[i]
                    e[2] = Y[i] + C2[i] - s2 * C1[i]
                    e[1] = Y[i] - C2[i] + s2 * wv
                    e[3] = Y[i] - C2[i] - s2 * wv
                    for k in 0..<4 {
                        let c = cfa[k]
                        let v = inverseVST(e[c], c)
                        let raw = v / wbn[c] * (white - black[k]) + black[k]
                        o[(by * 2 + (k >> 1)) * fw * 2 + bx * 2 + (k & 1)] = raw
                    }
                }
            }
        }
        return out
    }

    /// Exact unbiased inverse of the generalized Anscombe transform (closed-form approximation,
    /// Mäkitalo & Foi 2013), so that shadows do not darken after denoising.
    @inline(__always) func inverseVST(_ e: Float, _ c: Int) -> Float {
        let a = ac[c]
        let D = 2 * (e + k0[c].squareRoot()) / a.squareRoot()
        if D < 1.5 {   // the closed form diverges near 0: plain algebraic inverse there
            let s = e + k0[c].squareRoot()
            return s * s - k0[c]
        }
        let r = Float(1.5).squareRoot()
        let n = 0.25 * D * D + 0.25 * r / D - 1.375 / (D * D) + 0.625 * r / (D * D * D) - 0.125 - sigma2[c]
        return a * n
    }

    /// Plain inverse of an (unfiltered) mosaic frame, for the original image.
    public static func mosaicValues(_ m: RawMosaic) -> [Float] { m.data.map(Float.init) }
}

// MARK: - DNG

public enum DNGWriter {
    /// A minimal CFA DNG (uncompressed, 16 bit) that Core Image, Lightroom and Camera Raw can open.
    /// Values are stored scaled (by `scale`) so that denoised, fractional raw values keep their precision.
    public static func data(mosaic m: RawMosaic, values: [Float], width: Int, height: Int, orientation: Int,
                            exif: [String: Any]?, crop: RegionRect? = nil) -> Data {
        let scale = max(1, min(4, (65535 / max(m.white, 1)).rounded(.down)))
        var px = [UInt16](repeating: 0, count: width * height)
        values.withUnsafeBufferPointer { vp in
            px.withUnsafeMutableBufferPointer { pp in
                nonisolated(unsafe) let v = vp.baseAddress!, p = pp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: height) { y in
                    for x in 0..<width {
                        p[y * width + x] = UInt16(max(0, min(65535, (v[y * width + x] * scale).rounded())))
                    }
                }
            }
        }
        var t = TIFFBuilder()
        let model = [m.make, m.model].filter { !$0.isEmpty }.joined(separator: " ")
        t.add(254, .long, [0])
        t.add(256, .long, [UInt32(width)])
        t.add(257, .long, [UInt32(height)])
        t.add(258, .short, [16])
        t.add(259, .short, [1])
        t.add(262, .short, [32803])
        t.ascii(271, m.make)
        t.ascii(272, m.model)
        t.add(274, .short, [UInt32(orientation)])
        t.add(277, .short, [1])
        t.add(278, .long, [UInt32(height)])
        t.add(284, .short, [1])
        t.ascii(305, "Denoise")
        t.add(33421, .short, [2, 2])
        t.addBytes(33422, m.cfa.map { UInt8($0 == 3 ? 1 : $0) })
        t.addBytes(50706, [1, 4, 0, 0])
        t.addBytes(50707, [1, 1, 0, 0])
        t.ascii(50708, model.isEmpty ? "Camera" : model)
        t.addBytes(50710, [0, 1, 2])
        t.add(50711, .short, [1])
        t.add(50713, .short, [2, 2])
        t.rationals(50714, m.black.map { Double($0 * scale) })
        t.add(50717, .long, [UInt32((m.white * scale).rounded())])
        t.srationals(50721, m.camXYZ.map(Double.init))
        let g = m.wb[1] > 0 ? m.wb[1] : 1
        t.rationals(50728, [0, 1, 2].map { Double(m.wb[$0] > 0 ? g / m.wb[$0] : 1) })
        t.add(50778, .short, [21])   // D65
        if let c = crop, c.x + c.w <= width, c.y + c.h <= height {
            // DefaultCropOrigin / DefaultCropSize: the raw editor shows the camera's framing (e.g. 6000×4000)
            t.add(50719, .long, [UInt32(c.x), UInt32(c.y)])
            t.add(50720, .long, [UInt32(c.w), UInt32(c.h)])
        }
        if let exif { t.exif(exif) }
        return t.build(image: px.withUnsafeBufferPointer { Data(buffer: $0) })
    }
}

/// Little TIFF writer: one IFD with a single strip, optional EXIF sub-IFD.
struct TIFFBuilder {
    enum Kind: UInt16 { case byte = 1, ascii = 2, short = 3, long = 4, rational = 5, srational = 10 }
    struct Entry { var tag: UInt16; var kind: Kind; var count: UInt32; var bytes: Data }
    var entries: [Entry] = []
    var exifEntries: [Entry] = []

    static func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }

    mutating func add(_ tag: UInt16, _ k: Kind, _ v: [UInt32], exif: Bool = false) {
        var d = Data()
        for x in v { d += k == .short ? Self.le(UInt16(x)) : Self.le(x) }
        let e = Entry(tag: tag, kind: k, count: UInt32(v.count), bytes: d)
        if exif { exifEntries.append(e) } else { entries.append(e) }
    }
    mutating func addBytes(_ tag: UInt16, _ v: [UInt8]) { entries.append(Entry(tag: tag, kind: .byte, count: UInt32(v.count), bytes: Data(v))) }
    mutating func ascii(_ tag: UInt16, _ s: String, exif: Bool = false) {
        var d = Data(s.utf8); d.append(0)
        let e = Entry(tag: tag, kind: .ascii, count: UInt32(d.count), bytes: d)
        if exif { exifEntries.append(e) } else { entries.append(e) }
    }
    static func ratio(_ x: Double, signed: Bool) -> (Int64, Int64) {
        // largest power-of-ten denominator that keeps the numerator in 31 bits
        var den: Int64 = 1_000_000
        while den > 1 && abs(x) * Double(den) > 2_000_000_000 { den /= 10 }
        return (Int64((x * Double(den)).rounded()), den)
    }
    mutating func rationals(_ tag: UInt16, _ v: [Double], exif: Bool = false) {
        var d = Data()
        for x in v { let (n, dd) = Self.ratio(max(0, x), signed: false); d += Self.le(UInt32(n)) + Self.le(UInt32(dd)) }
        let e = Entry(tag: tag, kind: .rational, count: UInt32(v.count), bytes: d)
        if exif { exifEntries.append(e) } else { entries.append(e) }
    }
    mutating func srationals(_ tag: UInt16, _ v: [Double]) {
        var d = Data()
        for x in v { let (n, dd) = Self.ratio(x, signed: true); d += Self.le(Int32(n)) + Self.le(Int32(dd)) }
        entries.append(Entry(tag: tag, kind: .srational, count: UInt32(v.count), bytes: d))
    }

    /// EXIF fields from ImageIO properties that matter to raw converters (exposure, lens, date).
    mutating func exif(_ p: [String: Any]) {
        let ex = p[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        if let v = ex[kCGImagePropertyExifExposureTime as String] as? Double { rationals(33434, [v], exif: true) }
        if let v = ex[kCGImagePropertyExifFNumber as String] as? Double, v > 0 { rationals(33437, [v], exif: true) }
        if let v = (ex[kCGImagePropertyExifISOSpeedRatings as String] as? [Int])?.first { add(34855, .short, [UInt32(min(v, 65535))], exif: true) }
        if let v = ex[kCGImagePropertyExifDateTimeOriginal as String] as? String { ascii(36867, v, exif: true) }
        if let v = ex[kCGImagePropertyExifFocalLength as String] as? Double, v > 0 { rationals(37386, [v], exif: true) }
        if let v = ex[kCGImagePropertyExifLensModel as String] as? String, !v.isEmpty { ascii(42036, v, exif: true) }
    }

    func build(image: Data) -> Data {
        let hasExif = !exifEntries.isEmpty
        var all = entries
        // strip offset / byte count / exif pointer filled in below
        all.append(Entry(tag: 273, kind: .long, count: 1, bytes: Data(count: 4)))
        all.append(Entry(tag: 279, kind: .long, count: 1, bytes: Self.le(UInt32(image.count))))
        if hasExif { all.append(Entry(tag: 34665, kind: .long, count: 1, bytes: Data(count: 4))) }
        all.sort { $0.tag < $1.tag }
        let ex = exifEntries.sorted { $0.tag < $1.tag }

        func ifdSize(_ n: Int) -> Int { 2 + n * 12 + 4 }
        let ifd0 = 8
        var extra = ifd0 + ifdSize(all.count)
        let exifOff = extra
        if hasExif { extra += ifdSize(ex.count) }
        // out-of-line values
        var blobs = Data()
        var blobOffsets: [Int: Int] = [:]   // index into all / (1000 + index into ex)
        func place(_ d: Data, key: Int) {
            guard d.count > 4 else { return }
            if blobs.count % 2 == 1 { blobs.append(0) }
            blobOffsets[key] = extra + blobs.count
            blobs += d
        }
        for (i, e) in all.enumerated() { place(e.bytes, key: i) }
        for (i, e) in ex.enumerated() { place(e.bytes, key: 1000 + i) }
        var imageOff = extra + blobs.count
        if imageOff % 2 == 1 { blobs.append(0); imageOff += 1 }

        func writeIFD(_ list: [Entry], base: Int) -> Data {
            var d = Self.le(UInt16(list.count))
            for (i, e) in list.enumerated() {
                d += Self.le(e.tag) + Self.le(e.kind.rawValue) + Self.le(e.count)
                var v = e.bytes
                if e.tag == 273 && base == 0 { v = Self.le(UInt32(imageOff)) }
                if e.tag == 34665 && base == 0 { v = Self.le(UInt32(exifOff)) }
                if let off = blobOffsets[base + i] { d += Self.le(UInt32(off)) }
                else { v.append(Data(count: 4 - v.count)); d += v }
            }
            d += Self.le(UInt32(0))
            return d
        }
        var out = Data([0x49, 0x49]) + Self.le(UInt16(42)) + Self.le(UInt32(ifd0))
        out += writeIFD(all, base: 0)
        if hasExif { out += writeIFD(ex, base: 1000) }
        out += blobs
        out += image
        return out
    }
}

// MARK: - Developing

extension StillSource {
    /// Turns off Core Image's own noise reduction, sharpening and local contrast so the noise (or the
    /// denoised result) reaches the output untouched.
    static func configure(_ f: CIRAWFilter) {
        if f.isLuminanceNoiseReductionSupported { f.luminanceNoiseReductionAmount = 0 }
        if f.isColorNoiseReductionSupported { f.colorNoiseReductionAmount = 0 }
        if f.isSharpnessSupported { f.sharpnessAmount = 0 }
        if f.isDetailSupported { f.detailAmount = 0 }
        if f.isContrastSupported { f.contrastAmount = 0 }
        if f.isLocalToneMapSupported { f.localToneMapAmount = 0 }
        if f.isMoireReductionSupported { f.moireReductionAmount = 0 }
    }

    /// Develops DNG data the same way as a RAW file.
    public static func developDNG(_ data: Data) -> CIImage? {
        guard let f = CIRAWFilter(imageData: data, identifierHint: "com.adobe.raw-image") else { return nil }
        configure(f)
        return f.outputImage
    }

    /// Develops DNG data into a frame.
    public static func developFrame(_ data: Data, space: CGColorSpace, context: CIContext) -> YCbCrFrame {
        frame(from: developDNG(data)!, space: space, context: context)
    }

    /// Renders a developed image into a 4:4:4 Y'CbCr frame (BT.709 coefficients) in `space`.
    static func frame(from img: CIImage, space: CGColorSpace, context: CIContext, matrix: ColorMatrix = .bt709) -> YCbCrFrame {
        let e = img.extent
        let w = Int(e.width), h = Int(e.height)
        var rgba = [Float](repeating: 0, count: w * h * 4)
        rgba.withUnsafeMutableBytes { p in
            context.render(img, toBitmap: p.baseAddress!, rowBytes: w * 16, bounds: e, format: .RGBAf, colorSpace: space)
        }
        let f = YCbCrFrame(w: w, h: h, csx: 1, csy: 1)
        let Y = f.planes[0].ptr, Cb = f.planes[1].ptr, Cr = f.planes[2].ptr
        let (rv, _, _, bu) = matrix.coefficients
        let kr: Float = 0.2126, kb: Float = 0.0722, kg: Float = 1 - kr - kb
        rgba.withUnsafeBufferPointer { s in
            nonisolated(unsafe) let src = s.baseAddress!
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for x in 0..<w {
                    let o = (y * w + x) * 4, d = y * w + x
                    let r = src[o], g = src[o + 1], b = src[o + 2]
                    let yy = kr * r + kg * g + kb * b
                    Y[d] = yy
                    Cb[d] = (b - yy) / bu
                    Cr[d] = (r - yy) / rv
                }
            }
        }
        return f
    }
}

// MARK: - Pipeline helpers

public enum CFAPipeline {
    /// Profile computed from the sensor noise model instead of measured in a region: after variance
    /// stabilization each colour channel has white noise of variance a_c / 4, so a synthetic noise frame
    /// through the same transform gives the exact spectra per scale. Immune to texture that a measured
    /// region can contain.
    public static func modelProfile(_ t: CFATransform, seed: UInt64 = 1) -> NoiseProfile {
        let n = 512
        let f = YCbCrFrame(w: n, h: n, csx: 1, csy: 1)
        let Y = f.planes[0].ptr, C1 = f.planes[1].ptr, C2 = f.planes[2].ptr
        var rng = SplitMix(seed)
        let sd = t.ac.map { ($0 / 4).squareRoot() }
        let s2 = Float(2).squareRoot()
        for i in 0..<(n * n) {
            let R = gaussian(&rng) * sd[0], G1 = gaussian(&rng) * sd[1], B = gaussian(&rng) * sd[2], G2 = gaussian(&rng) * sd[3]
            Y[i] = 0.5 + (R + G1 + G2 + B) * 0.25
            C1[i] = (R - B) / (2 * s2)
            C2[i] = (R + B - G1 - G2) * 0.25
        }
        let a = ProfileBuilder.analyze(frame: f, rect: RegionRect(x: 0, y: 0, w: n, h: n), matrix: .bt709)
        var p = ProfileBuilder.makeProfile(analysis: a, frame: f, gainFrames: nil, frameIndex: 0)
        p.name = "Sensor noise model"
        return p
    }

    /// Builds a profile for a filter-domain frame (automatic region).
    public static func autoProfile(_ f: YCbCrFrame) -> NoiseProfile? {
        guard let r = ProfileBuilder.autoFindRegion(frame: f, matrix: .bt709) else { return nil }
        let a = ProfileBuilder.analyze(frame: f, rect: r, matrix: .bt709)
        guard a.isUsable else { return nil }
        return ProfileBuilder.makeProfile(analysis: a, frame: f, gainFrames: [f], frameIndex: 0)
    }

    /// Removes the brightness bias that denoising in the variance-stabilized domain leaves (mostly in the
    /// shadows): the noisy mosaic is unbiased in the linear domain, so per colour and brightness level the
    /// mean difference noisy - denoised is measured over the image and added back. A global curve per
    /// level, so no halos at edges. `noisy` and `den` are raw values of the same pixels.
    public static func debias(noisy: [UInt16], den: inout [Float], width: Int, height: Int, cfa: [Int], black: [Float], white: Float) {
        let nb = 48
        // bins on a square-root scale of the normalized denoised value
        func bin(_ v: Float) -> Int { Int((max(0, min(1, v)).squareRoot() * Float(nb - 1)).rounded()) }
        var sum = [[Double]](repeating: [Double](repeating: 0, count: nb), count: 4)
        var cnt = sum
        for y in 0..<height {
            for x in 0..<width {
                let k = (y & 1) * 2 + (x & 1), i = y * width + x
                let sc = white - black[k]
                let d = (den[i] - black[k]) / sc
                let b = bin(d)
                sum[k][b] += Double(Float(noisy[i]) - den[i]) / Double(sc)
                cnt[k][b] += 1
            }
        }
        // per CFA position: correction curve (bins with too few pixels borrow from neighbours), smoothed
        var corr = [[Float]](repeating: [Float](repeating: 0, count: nb), count: 4)
        for k in 0..<4 {
            var c = [Float](repeating: 0, count: nb)
            for b in 0..<nb {
                var s = 0.0, n = 0.0, r = 0
                while n < 2000 && r < nb {
                    for bb in [b - r, b + r] where bb >= 0 && bb < nb && (r > 0 || bb == b) { s += sum[k][bb]; n += cnt[k][bb] }
                    r += 1
                }
                c[b] = n > 0 ? Float(s / n) : 0
            }
            for b in 0..<nb { corr[k][b] = (c[max(0, b - 1)] + 2 * c[b] + c[min(nb - 1, b + 1)]) / 4 }
        }
        den.withUnsafeMutableBufferPointer { dp in
            nonisolated(unsafe) let d = dp.baseAddress!
            DispatchQueue.concurrentPerform(iterations: height) { y in
                for x in 0..<width {
                    let k = (y & 1) * 2 + (x & 1), i = y * width + x
                    let sc = white - black[k]
                    let v = (d[i] - black[k]) / sc
                    // interpolate between bins
                    let fb = max(0, min(1, v)).squareRoot() * Float(nb - 1)
                    let b0 = min(Int(fb), nb - 2), t = fb - Float(b0)
                    d[i] += (corr[k][b0] * (1 - t) + corr[k][b0 + 1] * t) * sc
                }
            }
        }
    }

    /// Denoised raw values (black level included) of a whole mosaic.
    public static func denoise(_ m: RawMosaic, transform t: CFATransform, frame: YCbCrFrame, w: [Float],
                               profile: NoiseProfile, settings: FilterSettings) throws -> [Float] {
        let engine = DenoiseEngine(profile: profile, settings: settings)
        let proc = TemporalProcessor(engine: engine, frameCount: 1) { _ in frame }
        let out = try proc.output(0)
        var v = t.inverse(out, w: t.shrinkW(w), template: m)
        if ProcessInfo.processInfo.environment["DN_NODEBIAS"] == nil {
            debias(noisy: m.data, den: &v, width: m.width, height: m.height, cfa: m.cfa, black: m.black, white: m.white)
        }
        return v
    }
}

extension RawMosaic {
    /// Same mosaic with other values (rounded to the sensor's integers).
    public func with(values v: [Float]) -> RawMosaic {
        var m = self
        m.data = v.map { UInt16(max(0, min(65535, $0.rounded()))) }
        return m
    }
}

// MARK: - Full-resolution variant

/// Full-resolution mosaic domain: the variance-stabilized mosaic is bilinearly demosaiced (in the
/// stabilized domain, where the noise is uniform), filtered at full resolution as Y, P, Q, and each sensor
/// pixel keeps only its own colour afterwards; the real demosaicing happens later on clean data.
/// Unlike the half-resolution 2×2 packing, luminance keeps full resolution.
public final class CFAFullTransform: @unchecked Sendable {
    public let width: Int      // = sensor (even)
    public let height: Int
    public let noise: SensorNoise
    let base: CFATransform     // VST parameters and colour layout
    /// Luminance weights (R, G, B, sum 1) of the white-balanced sensor colours: what the developed image's
    /// luminance is made of (from the camera's colour matrix). Y = w·rgb; the chroma directions are
    /// (1, 0, -1) - dP·(1, 1, 1) and (1, -1, 1) - dQ·(1, 1, 1), so that w·direction = 0: removing chroma noise
    /// leaves the developed luminance alone. With w = (¼, ½, ¼) (dP = dQ = 0) this is the plain transform.
    public let lumaWeights: [Float]
    let dP: Float, dQ: Float

    public init(mosaic m: RawMosaic, noise: SensorNoise) {
        base = CFATransform(mosaic: m, noise: noise)
        width = (m.width / 2) * 2
        height = (m.height / 2) * 2
        self.noise = noise
        let w = Self.splitChroma ? Self.lumaWeights(camXYZ: m.camXYZ, wbn: base.wbn) : [0.25, 0.5, 0.25]
        lumaWeights = w
        dP = w[0] - w[2]
        dQ = w[0] - w[1] + w[2]
    }

    /// Luminance (CIE Y) as a function of the white-balanced camera colours, normalized to sum 1:
    /// row Y of the inverse of the (white-normalized) XYZ -> camera matrix, divided by the white balance.
    /// Falls back to (¼, ½, ¼) when the matrix is missing or implausible.
    static func lumaWeights(camXYZ c: [Float], wbn: [Float]) -> [Float] {
        let plain: [Float] = [0.25, 0.5, 0.25]
        guard c.count == 9, wbn.count >= 3 else { return plain }
        var m = [Double](repeating: 0, count: 9)
        for r in 0..<3 {
            let s = Double(c[r * 3] + c[r * 3 + 1] + c[r * 3 + 2])
            guard abs(s) > 1e-6 else { return plain }
            for k in 0..<3 { m[r * 3 + k] = Double(c[r * 3 + k]) / s }
        }
        let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
        guard abs(det) > 1e-6 else { return plain }
        // row 1 (Y) of the inverse: cofactors of column 1
        let inv = [-(m[3] * m[8] - m[5] * m[6]) / det, (m[0] * m[8] - m[2] * m[6]) / det, -(m[0] * m[5] - m[2] * m[3]) / det]
        var w = (0..<3).map { inv[$0] / Double(max(wbn[$0], 1e-3)) }
        let sum = w.reduce(0, +)
        guard sum > 1e-6 else { return plain }
        w = w.map { $0 / sum }
        // plausibility: green dominates, red and blue within reason
        guard w[1] > 0.3, w[1] < 1.3, abs(w[0]) < 0.7, abs(w[2]) < 0.5 else { return plain }
        return w.map(Float.init)
    }

    /// Colour (0 R, 1 G, 2 B) at sensor pixel (x, y).
    @inline(__always) func colour(_ x: Int, _ y: Int) -> Int {
        let c = base.cfa[(y & 1) * 2 + (x & 1)]
        return c == 3 ? 1 : c
    }

    /// Bilinear demosaic of per-pixel values `e` (w×h, one colour per pixel) into Y, P, Q planes.
    func demosaicYPQ(_ e: UnsafePointer<Float>, w: Int, h: Int, into f: YCbCrFrame, colourAt: (Int, Int) -> Int) {
        let Y = f.planes[0].ptr, P = f.planes[1].ptr, Q = f.planes[2].ptr
        let lw = (lumaWeights[0], lumaWeights[1], lumaWeights[2])
        DispatchQueue.concurrentPerform(iterations: h) { y in
            for x in 0..<w {
                var sum: (Float, Float, Float) = (0, 0, 0)
                var cnt: (Float, Float, Float) = (0, 0, 0)
                let c0 = colourAt(x, y)
                var rgb: [Float] = [0, 0, 0]
                rgb[c0] = e[y * w + x]
                for dy in -1...1 { for dx in -1...1 where dx != 0 || dy != 0 {
                    let xx = x + dx, yy = y + dy
                    guard xx >= 0, yy >= 0, xx < w, yy < h else { continue }
                    let c = colourAt(xx, yy)
                    if c == c0 { continue }
                    // green from the 4 direct neighbours only; red/blue from all neighbours of that colour
                    if c == 1 && dx != 0 && dy != 0 { continue }
                    let v = e[yy * w + xx]
                    switch c { case 0: sum.0 += v; cnt.0 += 1; case 1: sum.1 += v; cnt.1 += 1; default: sum.2 += v; cnt.2 += 1 }
                } }
                if c0 != 0 { rgb[0] = cnt.0 > 0 ? sum.0 / cnt.0 : 0 }
                if c0 != 1 { rgb[1] = cnt.1 > 0 ? sum.1 / cnt.1 : 0 }
                if c0 != 2 { rgb[2] = cnt.2 > 0 ? sum.2 / cnt.2 : 0 }
                let i = y * w + x
                P[i] = (rgb[0] - rgb[2]) * 0.5
                Q[i] = (rgb[0] + rgb[2]) * 0.25 - rgb[1] * 0.5
                Y[i] = lw.0 * rgb[0] + lw.1 * rgb[1] + lw.2 * rgb[2]
            }
        }
        // Frequency split. The bilinear colour differences also hold every sensor pixel's deviation from its
        // neighbours, i.e. the finest luminance grain and detail; removing chroma noise there would leave a
        // 3×3-averaged, blotchy luminance. So the chroma planes keep only the smooth colour (5×5 binomial)
        // and Y is each pixel's own value minus that colour: all per-pixel content stays in luminance, and
        // `inverse` still reconstructs the mosaic exactly. (Without the split Y stays the bilinear w·rgb.)
        guard Self.splitChroma else { return }
        Self.binomial5(P, w: w, h: h)
        Self.binomial5(Q, w: w, h: h)
        DispatchQueue.concurrentPerform(iterations: h) { y in
            for x in 0..<w {
                let i = y * w + x
                Y[i] = e[i] - chroma(colourAt(x, y), P[i], Q[i])
            }
        }
    }

    /// Chroma part of a sensor pixel of colour c (0 R, 1 G, 2 B): the pixel is Y + chroma.
    @inline(__always) func chroma(_ c: Int, _ p: Float, _ q: Float) -> Float {
        switch c {
        case 0: return p * (1 - dP) + q * (1 - dQ)
        case 2: return p * (-1 - dP) + q * (1 - dQ)
        default: return p * -dP + q * (-1 - dQ)
        }
    }

    /// Frequency split and camera luminance weights (see demosaicYPQ, lumaWeights). DN_RAWSPLIT=0 restores the
    /// plain bilinear (¼, ½, ¼) transform, for comparison. Measured on a Canon M50 at ISO 6400 with only the
    /// chroma noise removed: the developed luminance noise kept 68–99 % per band (plain transform: 24–43 %,
    /// i.e. the finest grain removed and the coarse blotches left).
    static let splitChroma = ProcessInfo.processInfo.environment["DN_RAWSPLIT"] != "0"

    /// In-place separable 5-tap binomial blur (1 4 6 4 1)/16, edges clamped.
    static func binomial5(_ p: UnsafeMutablePointer<Float>, w: Int, h: Int) {
        var tmp = [Float](repeating: 0, count: w * h)
        tmp.withUnsafeMutableBufferPointer { tb in
            nonisolated(unsafe) let t = tb.baseAddress!
            nonisolated(unsafe) let s = p
            DispatchQueue.concurrentPerform(iterations: h) { y in
                let r = y * w
                for x in 0..<w {
                    let a = s[r + max(x - 2, 0)], b = s[r + max(x - 1, 0)], c = s[r + x]
                    let d = s[r + min(x + 1, w - 1)], e = s[r + min(x + 2, w - 1)]
                    t[r + x] = (a + e + 4 * (b + d) + 6 * c) * (1.0 / 16)
                }
            }
            DispatchQueue.concurrentPerform(iterations: h) { y in
                let y0 = max(y - 2, 0) * w, y1 = max(y - 1, 0) * w, y3 = min(y + 1, h - 1) * w, y4 = min(y + 2, h - 1) * w
                let r = y * w
                for x in 0..<w {
                    s[r + x] = (t[y0 + x] + t[y4 + x] + 4 * (t[y1 + x] + t[y3 + x]) + 6 * t[r + x]) * (1.0 / 16)
                }
            }
        }
    }

    public func forward(_ m: RawMosaic) -> YCbCrFrame {
        let w = width, h = height, t = base
        var e = [Float](repeating: 0, count: w * h)
        e.withUnsafeMutableBufferPointer { ep in
            nonisolated(unsafe) let E = ep.baseAddress!
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for x in 0..<w {
                    let k = (y & 1) * 2 + (x & 1), c = t.cfa[k]
                    let v = (Float(m.data[y * m.width + x]) - t.black[k]) / (t.white - t.black[k]) * t.wbn[c]
                    E[y * w + x] = (max(v + t.k0[c], 0)).squareRoot() - t.k0[c].squareRoot()
                }
            }
        }
        let f = YCbCrFrame(w: w, h: h, csx: 1, csy: 1)
        e.withUnsafeBufferPointer { demosaicYPQ($0.baseAddress!, w: w, h: h, into: f, colourAt: colour) }
        return f
    }

    /// Raw values (black included) of a filtered region (`region` in sensor pixels, even origin).
    public func inverse(_ f: YCbCrFrame, region: RegionRect) -> [Float] {
        let fw = f.w, fh = f.h, t = base
        var out = [Float](repeating: 0, count: fw * fh)
        let Y = f.planes[0].ptr, P = f.planes[1].ptr, Q = f.planes[2].ptr
        out.withUnsafeMutableBufferPointer { op in
            nonisolated(unsafe) let o = op.baseAddress!
            DispatchQueue.concurrentPerform(iterations: fh) { y in
                for x in 0..<fw {
                    let i = y * fw + x
                    let sx = x + region.x, sy = y + region.y
                    let k = (sy & 1) * 2 + (sx & 1), c = t.cfa[k]
                    let e = Y[i] + chroma(c == 3 ? 1 : c, P[i], Q[i])
                    let v = t.inverseVST(e, c)
                    o[i] = v / t.wbn[c] * (t.white - t.black[k]) + t.black[k]
                }
            }
        }
        return out
    }

    /// Profile from the noise model: synthetic sensor noise through the same demosaic and transform.
    public func modelProfile(seed: UInt64 = 1) -> NoiseProfile {
        let n = 512
        var rng = SplitMix(seed)
        let sd = base.ac.map { ($0 / 4).squareRoot() }
        var e = [Float](repeating: 0, count: n * n)
        for y in 0..<n { for x in 0..<n { e[y * n + x] = gaussian(&rng) * sd[base.cfa[(y & 1) * 2 + (x & 1)]] } }
        let f = YCbCrFrame(w: n, h: n, csx: 1, csy: 1)
        e.withUnsafeBufferPointer { demosaicYPQ($0.baseAddress!, w: n, h: n, into: f, colourAt: colour) }
        let Y = f.planes[0].ptr
        for i in 0..<(n * n) { Y[i] += 0.5 }
        let a = ProfileBuilder.analyze(frame: f, rect: RegionRect(x: 8, y: 8, w: n - 16, h: n - 16), matrix: .bt709)
        var p = ProfileBuilder.makeProfile(analysis: a, frame: f, gainFrames: nil, frameIndex: 0)
        p.name = "Sensor noise model"
        return p
    }
}

extension CFAFullTransform {
    /// Synthetic model noise (sensor mosaic, demosaiced and transformed like real data), Y offset to `level`.
    func modelNoiseFrame(n: Int, seed: UInt64, level: Float = 0.5) -> YCbCrFrame {
        var rng = SplitMix(seed)
        let sd = base.ac.map { ($0 / 4).squareRoot() }
        var e = [Float](repeating: 0, count: n * n)
        for y in 0..<n { for x in 0..<n { e[y * n + x] = gaussian(&rng) * sd[base.cfa[(y & 1) * 2 + (x & 1)]] } }
        let f = YCbCrFrame(w: n, h: n, csx: 1, csy: 1)
        e.withUnsafeBufferPointer { demosaicYPQ($0.baseAddress!, w: n, h: n, into: f, colourAt: colour) }
        let Y = f.planes[0].ptr
        for i in 0..<(n * n) { Y[i] += level }
        return f
    }

    /// Coarse-scale noise of a (1/4 downscaled) frame per plane and brightness bin, relative to the model,
    /// as a variance ratio: per 16×16 block the variance of a 3×3 high-pass; per bin a low quantile of the
    /// blocks (texture-robust), divided by the same statistic of model noise. Bins: 16 over 0...1 of Y.
    public func coarseNoiseRatio(_ f: YCbCrFrame) -> [[Float]] {
        let a = coarseNoiseRatio(f, levels: 1, block: 16)
        let b = coarseNoiseRatio(f, levels: 2, block: 8)
        return (0..<3).map { p in (0..<16).map { max(a[p][$0], b[p][$0]) } }
    }

    func coarseNoiseRatio(_ f: YCbCrFrame, levels: Int, block B: Int) -> [[Float]] {
        func down(_ g: YCbCrFrame) -> YCbCrFrame { var g = g; for _ in 0..<levels { g = StillSource.boxDown4(g) }; return g }
        func stats(_ g: YCbCrFrame) -> [[(y: Float, v: Float)]] {
            let w = g.w, h = g.h
            var out = [[(y: Float, v: Float)]](repeating: [], count: 3)
            for by in 0..<(h / B) { for bx in 0..<(w / B) {
                var ym: Float = 0
                for j in 0..<B { for i in 0..<B { ym += g.planes[0].ptr[(by * B + j) * w + bx * B + i] } }
                ym /= Float(B * B)
                for p in 0..<3 {
                    let s = g.planes[p].ptr
                    var acc: Float = 0, n: Float = 0
                    for j in 1..<(B - 1) { for i in 1..<(B - 1) {
                        let x = bx * B + i, y = by * B + j
                        var m: Float = 0
                        for dy in -1...1 { for dx in -1...1 { m += s[(y + dy) * w + x + dx] } }
                        let d = s[y * w + x] - m / 9
                        acc += d * d; n += 1
                    } }
                    out[p].append((ym, acc / n))
                }
            } }
            return out
        }
        let q: Float = 0.3
        let ref = stats(down(modelNoiseFrame(n: levels == 1 ? 1024 : 2048, seed: 7)))
        let real = stats(down(f))
        var ratio = [[Float]](repeating: [Float](repeating: 1, count: 16), count: 3)
        for p in 0..<3 {
            let rv = ref[p].map(\.v).sorted()
            let r0 = rv[Int(Float(rv.count) * q)]
            for b in 0..<16 {
                let lo = Float(b) / 16, hi = Float(b + 1) / 16
                let vs = real[p].filter { $0.y >= lo && $0.y < hi }.map(\.v).sorted()
                guard vs.count >= 20 else { ratio[p][b] = -1; continue }
                ratio[p][b] = vs[Int(Float(vs.count) * q)] / max(r0, 1e-20)
            }
        }
        return ratio
    }
}
