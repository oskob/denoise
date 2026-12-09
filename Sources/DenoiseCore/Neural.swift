import Accelerate
import CoreImage
import CoreML
import Foundation

/// Neural Detail (stills): an optional extra layer on top of the classical denoise.
///
/// A one-step diffusion restorer (HYPIR-SD2, built into a Core ML model by scripts/neural/convert_hypir.py)
/// is run in 512×512 tiles over the denoised image. Its output is not used as is: diffusion models invent
/// texture, change tone, and turn soft shading into lines. Only the model's luminance is kept, and from it
/// only fine detail, blended into the denoised image under three rules (see `blend`):
///
/// * low frequencies (tone, shape, colour) always stay those of the classical result;
/// * the finest band (structure too small for the sensor to resolve through the noise) is taken from the model;
/// * the next band (~1–4 px: what the sensor could have seen) is kept where the noisy capture confirms it, or
///   up to as much structure as the denoised image already has there. The model may sharpen what exists, not
///   draw new lines on smooth skin;
/// * detail fades out in deep shadows, where the capture carries no information.
///
/// Tested on a Canon M50 ISO 4000 frame: hair strands, eyelashes, iris and spectacle frames come back,
/// soft backgrounds and skin stay soft. Running HYPIR on the noisy image instead fails: the classical
/// denoise has to come first.
public enum NeuralDetail {
    public static let modelName = "HYPIR-SD2"
    public static let tile = 512
    public static let stride = 384

    public static var modelsFolder: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Denoise/Models", isDirectory: true)
    }
    public static var packageURL: URL { modelsFolder.appendingPathComponent(modelName + ".mlpackage") }
    public static var compiledURL: URL { modelsFolder.appendingPathComponent(modelName + ".mlmodelc") }

    /// The converted model is present (compiled or not).
    public static var isInstalled: Bool {
        FileManager.default.fileExists(atPath: packageURL.path) || FileManager.default.fileExists(atPath: compiledURL.path)
    }

    nonisolated(unsafe) private static var loaded: MLModel?
    private static let loadLock = NSLock()

    /// Forgets the loaded model (before it is replaced or removed).
    static func unload() {
        loadLock.lock(); defer { loadLock.unlock() }
        loaded = nil
    }

    /// Loads the model, compiling the .mlpackage once (kept next to it as .mlmodelc).
    public static func model() throws -> MLModel {
        loadLock.lock(); defer { loadLock.unlock() }
        if let m = loaded { return m }
        let fm = FileManager.default
        func date(_ u: URL) -> Date { ((try? fm.attributesOfItem(atPath: u.path))?[.modificationDate] as? Date) ?? .distantPast }
        if fm.fileExists(atPath: packageURL.path) && (!fm.fileExists(atPath: compiledURL.path) || date(compiledURL) < date(packageURL)) {
            let tmp = try MLModel.compileModel(at: packageURL)
            try? fm.removeItem(at: compiledURL)
            try fm.moveItem(at: tmp, to: compiledURL)
        }
        guard fm.fileExists(atPath: compiledURL.path) else {
            throw DenoiseError.video("The Neural Detail model is not installed. Set it up in the app (Neural Detail → Set Up AI Model), or run scripts/neural/convert_hypir.py (see README).")
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        let m = try MLModel(contentsOf: compiledURL, configuration: cfg)
        loaded = m
        return m
    }

    public struct Progress: Sendable { public var done: Int; public var total: Int; public var seconds: Double }

    /// Runs the model over a whole (denoised) image. Returns the model's luminance (Y' in the image's own
    /// working space, same scale as `den.planes[0]`), or nil when cancelled (`progress` returned false).
    public static func generate(den: YCbCrFrame, matrix: ColorMatrix, space: CGColorSpace,
                                progress: (Progress) -> Bool) throws -> Plane? {
        let m = try model()
        let W = den.w, H = den.h, T = tile
        let out = Plane(w: W, h: H)
        var wsum = [Float](repeating: 0, count: W * H)
        let o = out.ptr
        memset(o, 0, W * H * 4)
        func starts(_ n: Int) -> [Int] {
            if n <= T { return [0] }
            var s = Array(Swift.stride(from: 0, to: n - T, by: stride)); s.append(n - T); return s
        }
        let xs = starts(W), ys = starts(H)
        let total = xs.count * ys.count
        let conv = TileColor(space: space)
        let input = try MLMultiArray(shape: [1, 3, NSNumber(value: T), NSNumber(value: T)], dataType: .float32)
        let start = Date()
        var done = 0
        // feather weights: linear ramp over the overlap, flat at image borders
        let ramp = Float(T - stride)
        for y0 in ys {
            for x0 in xs {
                try autoreleasepool {
                    let tw = min(T, W - x0), th = min(T, H - y0)
                    // 1. tile -> sRGB 0...1, edge-replicated to 512×512 when the image is smaller
                    let rgb = conv.toSRGB(den, matrix: matrix, x: x0, y: y0, w: tw, h: th)
                    let ip = input.dataPointer.bindMemory(to: Float.self, capacity: 3 * T * T)
                    for c in 0..<3 { for yy in 0..<T { for xx in 0..<T {
                        let sy = min(yy, th - 1), sx = min(xx, tw - 1)
                        ip[c * T * T + yy * T + xx] = max(0, min(1, rgb[(sy * tw + sx) * 4 + c]))
                    } } }
                    // 2. model
                    let res = try m.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: input)]))
                    guard let r = res.featureValue(for: "restored")?.multiArrayValue else { throw DenoiseError.video("Neural model returned no image.") }
                    var outRGB = [Float](repeating: 1, count: tw * th * 4)
                    let st = r.strides.map(\.intValue)
                    r.withUnsafeBufferPointer(ofType: Float.self) { rp in
                        for c in 0..<3 { for yy in 0..<th { for xx in 0..<tw {
                            outRGB[(yy * tw + xx) * 4 + c] = rp[c * st[1] + yy * st[2] + xx * st[3]]
                        } } }
                    }
                    // 3. back to the working space, keep Y'
                    let yw = conv.lumaFromSRGB(outRGB, w: tw, h: th, matrix: matrix)
                    for yy in 0..<th {
                        let gy = y0 + yy
                        let wy: Float = (y0 == 0 && yy < th / 2) || (y0 + th == H && yy >= th / 2) ? 1 : min(1, Float(min(yy, th - 1 - yy) + 1) / ramp)
                        for xx in 0..<tw {
                            let gx = x0 + xx
                            let wx: Float = (x0 == 0 && xx < tw / 2) || (x0 + tw == W && xx >= tw / 2) ? 1 : min(1, Float(min(xx, tw - 1 - xx) + 1) / ramp)
                            let wt = wy * wx + 1e-6
                            o[gy * W + gx] += yw[yy * tw + xx] * wt
                            wsum[gy * W + gx] += wt
                        }
                    }
                }
                done += 1
                if !progress(Progress(done: done, total: total, seconds: Date().timeIntervalSince(start))) { return nil }
            }
        }
        for i in 0..<(W * H) { o[i] /= wsum[i] }
        return out
    }

    // MARK: - Blending

    /// Blends the neural detail into a denoised luma plane. `den`, `orig` (the noisy original, same
    /// development) and `neural` cover the same pixels. Returns the new Y' plane; chroma is left as it is.
    public static func blend(den: Plane, orig: Plane, neural: Plane, amount: Float) -> Plane {
        let n = den.count, w = den.w, h = den.h
        var d = [Float](repeating: 0, count: n), r = [Float](repeating: 0, count: n)
        vDSP_vsub(den.ptr, 1, neural.ptr, 1, &d, 1, vDSP_Length(n))     // d = H - D
        vDSP_vsub(den.ptr, 1, orig.ptr, 1, &r, 1, vDSP_Length(n))       // r = N - D
        let d1 = gauss(d, w, h, 1), d4 = gauss(d, w, h, 4)
        let r1 = gauss(r, w, h, 1), r4 = gauss(r, w, h, 4)
        let D = Array(UnsafeBufferPointer(start: den.ptr, count: n))
        let D1 = gauss(D, w, h, 1), D4 = gauss(D, w, h, 4)
        var fine = [Float](repeating: 0, count: n), mid = fine, rmid = fine, dmid = fine
        for i in 0..<n {
            fine[i] = d[i] - d1[i]
            mid[i] = d1[i] - d4[i]
            rmid[i] = r1[i] - r4[i]
            dmid[i] = D1[i] - D4[i]
        }
        var p1 = [Float](repeating: 0, count: n), p2 = p1, p3 = p1
        for i in 0..<n { p1[i] = mid[i] * rmid[i]; p2[i] = mid[i] * mid[i]; p3[i] = dmid[i] * dmid[i] }
        let num = gauss(p1, w, h, 8), den2 = gauss(p2, w, h, 8), dE = gauss(p3, w, h, 8)
        let out = Plane(w: w, h: h)
        let o = out.ptr
        let lo: Float = 0.04, hi: Float = 0.10      // deep-shadow fade (Y')
        for i in 0..<n {
            let c = num[i] / (den2[i] + 1e-7)                                  // confirmed by the capture
            let cap = sqrtf(dE[i]) / (sqrtf(den2[i]) + 1e-5)                   // up to the structure D already has
            let wMid = min(1, max(0, max(c, cap)))
            var t = (D4[i] - lo) / (hi - lo); t = min(1, max(0, t))
            let fade = t * t * (3 - 2 * t)
            o[i] = D[i] + amount * fade * (fine[i] + wMid * mid[i])
        }
        return out
    }

    /// Separable Gaussian (edges extended).
    static func gauss(_ src: [Float], _ w: Int, _ h: Int, _ sigma: Float) -> [Float] {
        let r = Int((3 * sigma).rounded(.up))
        var k = (0...(2 * r)).map { i -> Float in let x = Float(i - r); return expf(-x * x / (2 * sigma * sigma)) }
        let s = k.reduce(0, +); k = k.map { $0 / s }
        var out = [Float](repeating: 0, count: w * h)
        var srcCopy = src
        srcCopy.withUnsafeMutableBufferPointer { sp in
            out.withUnsafeMutableBufferPointer { op in
                var a = vImage_Buffer(data: sp.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                var b = vImage_Buffer(data: op.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                _ = vImageSepConvolve_PlanarF(&a, &b, nil, 0, 0, k, UInt32(k.count), k, UInt32(k.count), 0, 0, vImage_Flags(kvImageEdgeExtend))
            }
        }
        return out
    }

    /// A rectangle of a plane.
    public static func crop(_ p: Plane, x: Int, y: Int, w: Int, h: Int) -> Plane {
        let o = Plane(w: w, h: h)
        let s = p.ptr, d = o.ptr
        for yy in 0..<h { memcpy(d + yy * w, s + (y + yy) * p.w + x, w * 4) }
        return o
    }

    /// `frame` with its luma replaced by the blend (chroma shared, not copied).
    public static func apply(to frame: YCbCrFrame, orig: Plane, neural: Plane, amount: Float) -> YCbCrFrame {
        let y = blend(den: frame.planes[0], orig: orig, neural: neural, amount: amount)
        return YCbCrFrame(planes: [y, frame.planes[1], frame.planes[2]], csx: frame.csx, csy: frame.csy)
    }
}

/// Working space <-> sRGB for one tile (the model was trained on sRGB images).
final class TileColor {
    let space: CGColorSpace
    let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
    let isSRGB: Bool
    let ctx = CIContext(options: [.workingFormat: CIFormat.RGBAf, .cacheIntermediates: false,
                                  .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!])
    init(space: CGColorSpace) {
        self.space = space
        isSRGB = (space.name as String?) == (CGColorSpace.sRGB as String)
    }

    /// RGBA float, sRGB-encoded (not clipped).
    func toSRGB(_ f: YCbCrFrame, matrix: ColorMatrix, x: Int, y: Int, w: Int, h: Int) -> [Float] {
        var px = [Float](repeating: 1, count: w * h * 4)
        let Y = f.planes[0].ptr, Cb = f.planes[1].ptr, Cr = f.planes[2].ptr, W = f.w
        for yy in 0..<h { for xx in 0..<w {
            let i = (y + yy) * W + x + xx
            let c = matrix.rgb(y: Y[i], cb: Cb[i], cr: Cr[i])
            let o = (yy * w + xx) * 4
            px[o] = c.x; px[o + 1] = c.y; px[o + 2] = c.z
        } }
        return isSRGB ? px : convert(px, w: w, h: h, from: space, to: srgb)
    }

    /// Y' in the working space of an sRGB RGBA float tile.
    func lumaFromSRGB(_ rgba: [Float], w: Int, h: Int, matrix: ColorMatrix) -> [Float] {
        let px = isSRGB ? rgba : convert(rgba, w: w, h: h, from: srgb, to: space)
        let KR: Float, KB: Float
        switch matrix {
        case .bt601: KR = 0.299; KB = 0.114
        case .bt709: KR = 0.2126; KB = 0.0722
        case .bt2020: KR = 0.2627; KB = 0.0593
        }
        let KG = 1 - KR - KB
        var out = [Float](repeating: 0, count: w * h)
        for i in 0..<(w * h) { out[i] = KR * px[i * 4] + KG * px[i * 4 + 1] + KB * px[i * 4 + 2] }
        return out
    }

    private func convert(_ px: [Float], w: Int, h: Int, from: CGColorSpace, to: CGColorSpace) -> [Float] {
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        let img = CIImage(bitmapData: data, bytesPerRow: w * 16, size: CGSize(width: w, height: h), format: .RGBAf, colorSpace: from)
        var out = [Float](repeating: 0, count: w * h * 4)
        out.withUnsafeMutableBytes { b in
            ctx.render(img, toBitmap: b.baseAddress!, rowBytes: w * 16, bounds: CGRect(x: 0, y: 0, width: w, height: h), format: .RGBAf, colorSpace: to)
        }
        return out
    }
}
