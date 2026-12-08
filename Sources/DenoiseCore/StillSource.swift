import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Anything the app can denoise: a video clip or a set of still images (one image, or a burst whose
/// images act as frames for the temporal filter).
public protocol MediaSource: AnyObject, Sendable {
    var url: URL { get }
    var width: Int { get }
    var height: Int { get }
    var fps: Double { get }
    var frameCount: Int { get }
    var matrix: ColorMatrix { get }
    var capture: CaptureInfo { get }
    /// Colour space of the RGB the frames decode to (for the viewer).
    var displaySpace: CGColorSpace { get }
    var isStill: Bool { get }
    func frame(_ i: Int) throws -> YCbCrFrame
    func frames(_ range: ClosedRange<Int>) throws -> [Int: YCbCrFrame]
}

public enum MediaOpener {
    /// Opens one video, or one or more still images (RAW, TIFF, JPEG, HEIC, PNG ...).
    /// `rawData`: denoise RAW files before demosaicing when the camera's data allows it (Bayer sensors);
    /// otherwise they are developed first.
    public static func open(_ urls: [URL], rawData: Bool = false) async throws -> any MediaSource {
        guard let first = urls.first else { throw DenoiseError.video("Nothing to open.") }
        if urls.allSatisfy(StillSource.isStill) {
            let sorted = urls.sorted { $0.lastPathComponent < $1.lastPathComponent }
            if rawData, sorted.allSatisfy(StillSource.isRAWFile), let s = try? StillSource(urls: sorted, rawData: true) { return s }
            return try StillSource(urls: sorted)
        }
        if urls.count > 1 { throw DenoiseError.video("Open one video, or one or more still images.") }
        return try await VideoSource(url: first)
    }
}

/// Still images as a source. RAW files are developed by Core Image with its own noise reduction,
/// sharpening and local tone mapping turned off, into 16-bit-safe float ProPhoto (ROMM) RGB, so the
/// noise reaches the filter untouched. Other images keep their own colour space.
///
/// Pixels are converted to full-resolution (4:4:4) Y'CbCr with BT.709 coefficients, normalized like
/// video (Y 0...1, Cb/Cr ±0.5). The conversion is exactly inverted on export.
public final class StillSource: MediaSource, @unchecked Sendable {
    public let urls: [URL]
    public var url: URL { urls[0] }
    public let width: Int
    public let height: Int
    public let fps: Double = 1
    public var frameCount: Int { urls.count }
    public let matrix: ColorMatrix = .bt709
    public let isStill = true
    public let isRAW: Bool
    public let workingSpace: CGColorSpace
    public var displaySpace: CGColorSpace { workingSpace }
    public let captures: [CaptureInfo]
    public var capture: CaptureInfo { captures[0] }
    /// Original image properties (EXIF, TIFF, GPS, IPTC ...) per file, written to the output.
    public let properties: [[String: Any]]

    /// RAW data mode: denoise the Bayer data before demosaicing (see RawCFA.swift). Frames shown are the
    /// mosaic developed through a DNG, so original and result go through the same development.
    public let rawData: Bool
    /// Mosaic <-> filter domain, from the first image's sensor noise model (raw data mode).
    public let cfa: CFAFullTransform?
    /// Profile computed from the sensor noise model (raw data mode): no profile building needed.
    public private(set) var rawProfile: NoiseProfile?
    /// EXIF orientation of the images (raw data mode: applied when developing).
    public let orientation: Int
    private var mosaics: [Int: RawMosaic] = [:]
    private var mosaicOrder: [Int] = []
    private var filterFrames: [Int: (frame: YCbCrFrame, w: [Float])] = [:]
    private var filterOrder: [Int] = []
    /// RAW data mode: the camera's default crop (sensor orientation) of the first image, nil if none.
    public private(set) var sensorCrop: RegionRect?
    /// RAW data mode: per image, the colour correction (3×3, linear working space) that makes the
    /// development of our DNG match Core Image's own development of the RAW file (nil entry: none found).
    private var colourFix: [Int: [Float]?] = [:]

    private let lock = NSLock()
    private var cache: [Int: YCbCrFrame] = [:]
    private var order: [Int] = []
    private let context = CIContext(options: [.workingFormat: CIFormat.RGBAf, .cacheIntermediates: false])

    public static let rawExtensions: Set<String> = ["cr3", "cr2", "crw", "nef", "nrw", "arw", "srf", "sr2", "raf", "rw2", "orf",
                                                    "pef", "dng", "srw", "3fr", "iiq", "erf", "x3f", "mos", "mrw", "rwl", "kdc"]

    public static func isRAWFile(_ url: URL) -> Bool { rawExtensions.contains(url.pathExtension.lowercased()) }

    public static func isStill(_ url: URL) -> Bool {
        if isRAWFile(url) { return true }
        guard let t = UTType(filenameExtension: url.pathExtension) else { return false }
        return t.conforms(to: .image)
    }

    public init(urls: [URL], rawData wantRaw: Bool = false) throws {
        guard !urls.isEmpty else { throw DenoiseError.video("No images.") }
        self.urls = urls
        isRAW = urls.allSatisfy(Self.isRAWFile)
        if !isRAW && urls.contains(where: Self.isRAWFile) {
            throw DenoiseError.video("Open either RAW files or other images, not a mix.")
        }
        let props0 = (CGImageSourceCreateWithURL(urls[0] as CFURL, nil)).flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
        orientation = props0[kCGImagePropertyOrientation as String] as? Int ?? 1
        var size: CGSize?
        var space: CGColorSpace? = isRAW ? CGColorSpace(name: CGColorSpace.rommrgb) : nil
        var first: RawMosaic?
        if wantRaw && isRAW {
            // the mosaic size decides; every image of a burst must match
            for (i, u) in urls.enumerated() {
                let m = try RawMosaic(url: u)
                let s = Self.orientedSize(w: m.width - m.width % 2, h: m.height - m.height % 2, orientation: orientation)
                if let size, size != s { throw DenoiseError.video("\(u.lastPathComponent) has a different size. A burst must have one size.") }
                size = s
                if i == 0 { first = m }
            }
        }
        rawData = first != nil
        if let m = first {
            let t = CFAFullTransform(mosaic: m, noise: m.estimateNoise())
            cfa = t
            var p = t.modelProfile()
            // The model makes the noise uniform in theory; real sensors still have more (colour) noise in the
            // deep shadows. Its spectrum stays from the model, its dependence on brightness is measured from
            // flat blocks across the image, relative to the mid-tones where the model holds.
            let f0 = t.forward(m)
            if ProcessInfo.processInfo.environment["DN_NOGAINFIT"] == nil {
                // fine scale, and a coarse one (1/4 size): near black the sensor also has low-frequency
                // (pattern) noise that shows up as colour blotches; the gain per brightness is the larger of the two
                var g = ProfileBuilder.fitBrightnessGain(frames: [f0], psd0: p.psd[0], refLuma: 0.4)
                let r = t.coarseNoiseRatio(f0)
                if ProcessInfo.processInfo.environment["DN_STATS"] != nil {
                    for pl in 0..<3 { print("coarse ratio \(pl): " + r[pl].map { String(format: "%.2f", $0) }.joined(separator: " ")) }
                }
                // Colour noise in deep shadows is stronger at coarse scales than the sensor model says
                // (blotches). Raise the chroma gain below the mid-tones to the measured excess. The excess
                // can only fall with brightness, so walk dark → bright taking the running minimum: a textured
                // bin (where the measurement reads high) cannot raise it.
                for pl in 1..<3 {
                    var floorV: Float = 6
                    for b in 0...6 {                                       // bins up to Y 0.44
                        if r[pl][b] > 0 { floorV = min(floorV, 1 + 2 * max(r[pl][b] - 1, 0)) }   // ×2: still coarser scales grow more
                        for k in 0..<4 where b * 4 + k < g[pl].count { g[pl][b * 4 + k] = max(g[pl][b * 4 + k], floorV) }
                    }
                }
                p.gain = g
                p.brightnessAdaptive = true
            }
            if ProcessInfo.processInfo.environment["DN_STATS"] != nil {
                for pl in 0..<3 { print("raw gain \(pl): " + stride(from: 0, to: 64, by: 6).map { String(format: "%.2f", p.gain[pl][$0]) }.joined(separator: " ")) }
            }
            filterFrames[0] = (f0, [])
            filterOrder = [0]
            p.name = "Sensor noise model"
            rawProfile = p
            mosaics[0] = m
            sensorCrop = m.defaultCrop
            mosaicOrder = [0]
        } else {
            cfa = nil
            rawProfile = nil
        }
        for u in urls where !rawData {
            guard let img = Self.image(u, raw: isRAW) else { throw DenoiseError.video("Cannot read \(u.lastPathComponent).") }
            let s = img.extent.size
            if let size, size != s { throw DenoiseError.video("\(u.lastPathComponent) has a different size (\(Int(s.width))×\(Int(s.height))). A burst must have one size.") }
            size = s
            if space == nil {
                space = img.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)
            }
        }
        width = Int(size!.width)
        height = Int(size!.height)
        workingSpace = space!
        var caps: [CaptureInfo] = [], props: [[String: Any]] = []
        for u in urls {
            let p = (CGImageSourceCreateWithURL(u as CFURL, nil)).flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
            props.append(p)
            var c = CaptureInfo.read(imageProperties: p)
            c.width = width; c.height = height
            c.codec = u.pathExtension.uppercased()
            c.isStill = true
            caps.append(c)
        }
        captures = caps
        properties = props
        if rawData {
            // the profile describes this camera / ISO, like a built one
            var p = rawProfile!
            p.capture = caps[0]
            rawProfile = p
        }
    }

    /// 4×4 box downscale (like two steps of the engine's pyramid).
    static func boxDown4(_ f: YCbCrFrame) -> YCbCrFrame {
        let w = f.w / 4, h = f.h / 4
        let o = YCbCrFrame(w: w, h: h, csx: 1, csy: 1)
        for p in 0..<3 {
            let s = f.planes[p].ptr, d = o.planes[p].ptr, sw = f.w
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for x in 0..<w {
                    var a: Float = 0
                    for j in 0..<4 { for i in 0..<4 { a += s[(y * 4 + j) * sw + x * 4 + i] } }
                    d[y * w + x] = a / 16
                }
            }
        }
        return o
    }

    static func orientedSize(w: Int, h: Int, orientation: Int) -> CGSize {
        orientation >= 5 ? CGSize(width: h, height: w) : CGSize(width: w, height: h)
    }

    /// The developed image (orientation applied).
    static func image(_ url: URL, raw: Bool) -> CIImage? {
        if raw {
            guard let f = CIRAWFilter(imageURL: url) else { return nil }
            // Let the noise through untouched: no RAW noise reduction, sharpening or local contrast.
            configure(f)
            return f.outputImage
        }
        return CIImage(contentsOf: url, options: [.applyOrientationProperty: true])
    }

    public func frames(_ range: ClosedRange<Int>) throws -> [Int: YCbCrFrame] {
        var out: [Int: YCbCrFrame] = [:]
        for i in max(0, range.lowerBound)...min(frameCount - 1, range.upperBound) { out[i] = try frame(i) }
        return out
    }

    public func frame(_ i: Int) throws -> YCbCrFrame {
        lock.lock()
        if let f = cache[i] { lock.unlock(); return f }
        lock.unlock()
        let f = try decode(i)
        lock.lock()
        cache[i] = f
        order.removeAll { $0 == i }
        order.append(i)
        // a 24 MP 4:4:4 float frame is ~290 MB: keep at most ~2 GB of decoded images
        let maxFrames = max(2, 2_000_000_000 / max(1, width * height * 12))
        while order.count > maxFrames { cache.removeValue(forKey: order.removeFirst()) }
        lock.unlock()
        return f
    }

    private func decode(_ i: Int) throws -> YCbCrFrame {
        if rawData {
            let m = try mosaic(i)
            let w = m.width - m.width % 2, h = m.height - m.height % 2
            let d = DNGWriter.data(mosaic: m, values: Self.crop(m.data.map(Float.init), m.width, 0, 0, w, h), width: w, height: h,
                                   orientation: orientation, exif: nil)
            guard let img = Self.developDNG(d) else { throw DenoiseError.video("Cannot develop \(urls[i].lastPathComponent).") }
            return Self.frame(from: colourCorrected(img, index: i, dng: d), space: workingSpace, context: context, matrix: matrix)
        }
        guard let img = Self.image(urls[i], raw: isRAW) else { throw DenoiseError.video("Cannot read \(urls[i].lastPathComponent).") }
        return Self.frame(from: img, space: workingSpace, context: context, matrix: matrix)
    }
}

/// Writes denoised stills as 16-bit TIFF in the source's working colour space, with the original
/// EXIF/TIFF/GPS/IPTC metadata (orientation reset, since the pixels are already upright).
public final class StillExporter: @unchecked Sendable {
    public struct Progress: Sendable { public var frame: Int; public var total: Int; public var seconds: Double }
    private var cancelled = false
    private let cancelLock = NSLock()
    public init() {}
    public func cancel() { cancelLock.lock(); cancelled = true; cancelLock.unlock() }
    private var isCancelled: Bool { cancelLock.lock(); defer { cancelLock.unlock() }; return cancelled }

    /// Colour space of the separate AI detail layer: it must be that of the Photoshop document it goes into,
    /// or Photoshop converts it and its neutral grey (no change) moves off 0.5.
    public enum LayerSpace: String, CaseIterable, Sendable {
        case image, sRGB, displayP3, adobeRGB, proPhoto
        public var title: String {
            switch self {
            case .image: return "Same as image"
            case .sRGB: return "sRGB"
            case .displayP3: return "Display P3"
            case .adobeRGB: return "Adobe RGB (1998)"
            case .proPhoto: return "ProPhoto RGB"
            }
        }
        func space(image: CGColorSpace) -> CGColorSpace {
            switch self {
            case .image: return image
            case .sRGB: return CGColorSpace(name: CGColorSpace.sRGB)!
            case .displayP3: return CGColorSpace(name: CGColorSpace.displayP3)!
            case .adobeRGB: return CGColorSpace(name: CGColorSpace.adobeRGB1998)!
            case .proPhoto: return CGColorSpace(name: CGColorSpace.rommrgb)!
            }
        }
    }

    public enum Format: String, CaseIterable, Sendable {
        case tiff, dng
        public var ext: String { self == .dng ? "dng" : "tif" }
        public var title: String { self == .dng ? "DNG (denoised RAW)" : "16-bit TIFF" }
    }

    /// Output file for image `i`: `<name>_denoised.tif` (or .dng) in `folder`.
    public static func outputURL(_ source: StillSource, _ i: Int, folder: URL, format: Format = .tiff) -> URL {
        folder.appendingPathComponent(source.urls[i].deletingPathExtension().lastPathComponent + "_denoised." + format.ext)
    }

    public func export(source: StillSource, folder: URL, profile: NoiseProfile, settings: FilterSettings, format: Format = .tiff,
                       frameRange: ClosedRange<Int>? = nil, progress: @escaping (Progress) -> Void) throws {
        try export(source: source, output: { Self.outputURL(source, $0, folder: folder, format: format) }, profile: profile, settings: settings,
                   format: format, frameRange: frameRange, progress: progress)
    }

    /// The finished denoised image `index` as it is exported to TIFF (RAW data mode: developed, with amount,
    /// detail and sharpening), without neural detail. Input of Neural Detail.
    public static func denoised(source: StillSource, index t: Int, profile: NoiseProfile, settings: FilterSettings) throws -> YCbCrFrame {
        let raw = source.rawData
        let engine = DenoiseEngine(profile: profile, settings: raw ? settings.filterKey : settings)
        let proc = TemporalProcessor(engine: engine, frameCount: source.frameCount) { raw ? try source.filterFrame($0).frame : try source.frame($0) }
        let out = try proc.output(t)
        guard raw else { return out }
        let (fw, fh) = source.filterSize
        let full = RegionRect(x: 0, y: 0, w: fw, h: fh)
        let v = try source.rawValues(index: t, filtered: out, region: full)
        let dev = try source.develop(index: t, values: v, region: full)
        return try source.finishDeveloped(dev.frame, rect: dev.rect, index: t, engine: engine, settings: settings)
    }

    /// Neural detail layers per image index (from `NeuralDetail.generate`) and how much of them to blend in.
    /// TIFF: blended into the developed luma. DNG: baked into the raw values as a gain (see `bakeNeural`).
    public var neural: [Int: Plane] = [:]
    public var neuralAmount: Float = 0
    /// Write the neural detail as its own file (`<name>_ai_detail.tif`, always at 100 %) instead of baking it in.
    public var neuralSeparate = false
    /// Colour space the separate layer is written in (that of the document it is placed in).
    public var layerSpace: LayerSpace = .image

    /// File of the separate detail layer next to an output file.
    public static func detailLayerURL(_ output: URL) -> URL {
        output.deletingLastPathComponent().appendingPathComponent(output.deletingPathExtension().lastPathComponent + "_ai_detail.tif")
    }

    /// The separate layer for a finished image `fin`, in `layerSpace`: per channel 0.5 + (with − without)/2,
    /// both converted to that space. In Photoshop, blend mode Linear Light over the image (a document in the
    /// same colour space) gives base + 2·(layer − 0.5) = the image with the detail, as baked in; neutral grey 0.5
    /// is exactly "no change", so the overall brightness stays.
    private func writeDetailLayer(_ fin: YCbCrFrame, source: StillSource, index t: Int, to url: URL) throws {
        guard let n = neural[t], n.w == fin.w, n.h == fin.h else { return }
        // always at 100 %: the amount is set in Photoshop (opacity), not baked into the layer
        let b = NeuralDetail.blend(den: fin.planes[0], orig: try source.frame(t).planes[0], neural: n, amount: 1)
        let w = fin.w, h = fin.h
        let target = layerSpace.space(image: source.workingSpace)
        let convert = !CFEqual(target, source.workingSpace) && (target.name as String?) != (source.workingSpace.name as String?)
        let ctx = CIContext(options: [.workingFormat: CIFormat.RGBAf, .cacheIntermediates: false,
                                      .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!])
        let Y = fin.planes[0].ptr, Cb = fin.planes[1].ptr, Cr = fin.planes[2].ptr, B = b.ptr
        let m = source.matrix
        var px = [UInt16](repeating: 0, count: w * h * 3)
        let rows = 256
        for y0 in stride(from: 0, to: h, by: rows) {
            let rh = min(rows, h - y0)
            // two images side by side in one strip: without | with
            var rgba = [Float](repeating: 1, count: 2 * w * rh * 4)
            for yy in 0..<rh { for x in 0..<w {
                let i = (y0 + yy) * w + x
                let c0 = m.rgb(y: Y[i], cb: Cb[i], cr: Cr[i]), c1 = m.rgb(y: B[i], cb: Cb[i], cr: Cr[i])
                let o0 = (yy * 2 * w + x) * 4, o1 = (yy * 2 * w + w + x) * 4
                rgba[o0] = c0.x; rgba[o0 + 1] = c0.y; rgba[o0 + 2] = c0.z
                rgba[o1] = c1.x; rgba[o1 + 1] = c1.y; rgba[o1 + 2] = c1.z
            } }
            if convert {
                let data = rgba.withUnsafeBufferPointer { Data(buffer: $0) }
                let img = CIImage(bitmapData: data, bytesPerRow: 2 * w * 16, size: CGSize(width: 2 * w, height: rh), format: .RGBAf, colorSpace: source.workingSpace)
                rgba.withUnsafeMutableBytes { p in
                    ctx.render(img, toBitmap: p.baseAddress!, rowBytes: 2 * w * 16, bounds: CGRect(x: 0, y: 0, width: 2 * w, height: rh), format: .RGBAf, colorSpace: target)
                }
            }
            for yy in 0..<rh { for x in 0..<w {
                let o0 = (yy * 2 * w + x) * 4, o1 = (yy * 2 * w + w + x) * 4, d = ((y0 + yy) * w + x) * 3
                for k in 0..<3 {
                    let v = 0.5 + 0.5 * (rgba[o1 + k] - rgba[o0 + k])
                    px[d + k] = UInt16(max(0, min(65535, (v * 65535).rounded())))
                }
            } }
        }
        try Self.writeRGB16(px, w: w, h: h, space: target, source: source, index: t, to: url)
    }

    private func finished(_ f: YCbCrFrame, source: StillSource, index t: Int, output url: URL) throws -> YCbCrFrame {
        guard neural[t] != nil else { return f }
        if neuralSeparate { try writeDetailLayer(f, source: source, index: t, to: Self.detailLayerURL(url)); return f }
        return try withNeural(f, source: source, index: t)
    }

    private func withNeural(_ f: YCbCrFrame, source: StillSource, index t: Int) throws -> YCbCrFrame {
        guard neuralAmount > 0.001, let n = neural[t], n.w == f.w, n.h == f.h else { return f }
        return NeuralDetail.apply(to: f, orig: try source.frame(t).planes[0], neural: n, amount: neuralAmount)
    }

    /// DNG output needs RAW data mode; otherwise TIFF is written.
    public func export(source: StillSource, output: (Int) -> URL, profile: NoiseProfile, settings: FilterSettings, format: Format = .tiff,
                       frameRange: ClosedRange<Int>? = nil, progress: @escaping (Progress) -> Void) throws {
        let range = frameRange ?? 0...(source.frameCount - 1)
        let raw = source.rawData
        // RAW data mode: amount, detail and sharpening are applied to the developed image (see finishDeveloped)
        let engine = DenoiseEngine(profile: profile, settings: raw ? settings.filterKey : settings)
        let proc = TemporalProcessor(engine: engine, frameCount: source.frameCount) { raw ? try source.filterFrame($0).frame : try source.frame($0) }
        let start = Date()
        for t in range {
            if isCancelled { return }
            try autoreleasepool {       // per image: keeps Core Image / Metal temporaries from piling up
            let out = try proc.output(t)
            if raw {
                let (fw, fh) = source.filterSize
                let full = RegionRect(x: 0, y: 0, w: fw, h: fh)
                var v = try source.rawValues(index: t, filtered: out, region: full)
                if format == .dng {
                    // neural detail as a gain per sensor pixel, measured on the values the layer came from
                    var gain: [Float]? = nil
                    if let n = neural[t], neuralSeparate || neuralAmount > 0.001 {
                        if neuralSeparate {
                            let dev = try source.develop(index: t, values: v, region: full)
                            let fin = try source.finishDeveloped(dev.frame, rect: dev.rect, index: t, engine: engine, settings: settings)
                            try writeDetailLayer(fin, source: source, index: t, to: Self.detailLayerURL(output(t)))
                        } else {
                            gain = try source.neuralGain(index: t, values: v, neural: n, amount: neuralAmount, engine: engine, settings: settings)
                        }
                    }
                    // grain retention per sensor pixel; detail and sharpening are left to the raw editor
                    let a = max(0, min(1, settings.lumaAmount))
                    if a < 0.999 {
                        // fine grain back, blotches much less (as in the developed output): split the removed noise
                        // per colour at ~1 px of that colour (5-tap binomial over same-colour neighbours)
                        let m = try source.mosaic(t)
                        let wts = DenoiseEngine.grainWeights(a)
                        var r = [Float](repeating: 0, count: fw * fh)
                        for y in 0..<fh { for x in 0..<fw { r[y * fw + x] = Float(m.data[y * m.width + x]) - v[y * fw + x] } }
                        let k: [Float] = [0.0625, 0.25, 0.375, 0.25, 0.0625]
                        var tmp = [Float](repeating: 0, count: fw * fh)
                        for y in 0..<fh { for x in 0..<fw {
                            var c: Float = 0
                            for j in 0..<5 {
                                var xx = x + 2 * (j - 2)
                                while xx < 0 { xx += 2 }; while xx >= fw { xx -= 2 }
                                c += k[j] * r[y * fw + xx]
                            }
                            tmp[y * fw + x] = c
                        } }
                        for y in 0..<fh { for x in 0..<fw {
                            var c: Float = 0
                            for j in 0..<5 {
                                var yy = y + 2 * (j - 2)
                                while yy < 0 { yy += 2 }; while yy >= fh { yy -= 2 }
                                c += k[j] * tmp[yy * fw + x]
                            }
                            let i = y * fw + x
                            v[i] += wts.fine * (r[i] - c) + wts.coarse * c
                        } }
                    }
                    if let gain {
                        let m = try source.mosaic(t)
                        for y in 0..<fh { for x in 0..<fw {
                            let i = y * fw + x, b = m.black[(y & 1) * 2 + (x & 1)]
                            v[i] = b + (v[i] - b) * gain[i]
                        } }
                    }
                    try source.dngData(index: t, values: v).write(to: output(t))
                } else {
                    let dev = try source.develop(index: t, values: v, region: full)
                    let fin = try source.finishDeveloped(dev.frame, rect: dev.rect, index: t, engine: engine, settings: settings)
                    try Self.writeTIFF(try finished(fin, source: source, index: t, output: output(t)), source: source, index: t, to: output(t))
                }
            } else {
                try Self.writeTIFF(try finished(out, source: source, index: t, output: output(t)), source: source, index: t, to: output(t))
            }
            progress(Progress(frame: t - range.lowerBound + 1, total: range.count, seconds: Date().timeIntervalSince(start)))
            }
        }
    }

    static func writeTIFF(_ f: YCbCrFrame, source: StillSource, index: Int, to url: URL) throws {
        let w = f.w, h = f.h
        var px = [UInt16](repeating: 0, count: w * h * 3)
        let Y = f.planes[0].ptr, Cb = f.planes[1].ptr, Cr = f.planes[2].ptr
        let m = source.matrix
        px.withUnsafeMutableBufferPointer { d in
            nonisolated(unsafe) let dst = d.baseAddress!
            DispatchQueue.concurrentPerform(iterations: h) { y in
                for x in 0..<w {
                    let i = y * w + x
                    let c = m.rgb(y: Y[i], cb: Cb[i], cr: Cr[i])
                    for k in 0..<3 { dst[i * 3 + k] = UInt16(max(0, min(65535, (c[k] * 65535).rounded()))) }
                }
            }
        }
        try writeRGB16(px, w: w, h: h, space: source.workingSpace, source: source, index: index, to: url)
    }

    /// 16-bit RGB TIFF (uncompressed) with the original EXIF.
    static func writeRGB16(_ px: [UInt16], w: Int, h: Int, space: CGColorSpace, source: StillSource, index: Int, to url: URL) throws {
        // RAW data mode: the camera's framing, as in a normal development
        if let c = source.displayCrop, c.x + c.w <= w, c.y + c.h <= h, c.w < w || c.h < h {
            var out = [UInt16](repeating: 0, count: c.w * c.h * 3)
            for y in 0..<c.h {
                let src = ((c.y + y) * w + c.x) * 3
                out.withUnsafeMutableBufferPointer { o in
                    px.withUnsafeBufferPointer { p in
                        (o.baseAddress! + y * c.w * 3).update(from: p.baseAddress! + src, count: c.w * 3)
                    }
                }
            }
            return try writeRGB16(out, w: c.w, h: c.h, space: space, source: source, index: index, to: url)
        }
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        guard let provider = CGDataProvider(data: data as CFData),
              let img = CGImage(width: w, height: h, bitsPerComponent: 16, bitsPerPixel: 48, bytesPerRow: w * 6, space: space,
                                bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder16Little.rawValue | CGImageAlphaInfo.none.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw DenoiseError.video("Cannot create output image.") }
        guard let dst = CGImageDestinationCreateWithURL(url as CFURL, UTType.tiff.identifier as CFString, 1, nil) else {
            throw DenoiseError.video("Cannot write \(url.lastPathComponent).")
        }
        var props: [String: Any] = [:]
        let src = source.properties[index]
        for k in [kCGImagePropertyExifDictionary, kCGImagePropertyExifAuxDictionary, kCGImagePropertyGPSDictionary, kCGImagePropertyIPTCDictionary] as [CFString] {
            if let v = src[k as String] { props[k as String] = v }
        }
        var tiff = src[kCGImagePropertyTIFFDictionary as String] as? [String: Any] ?? [:]
        tiff[kCGImagePropertyTIFFOrientation as String] = 1
        tiff[kCGImagePropertyTIFFCompression as String] = 1   // none: LZW makes noisy 16-bit data larger
        tiff[kCGImagePropertyTIFFSoftware as String] = "Denoise"
        props[kCGImagePropertyTIFFDictionary as String] = tiff
        props[kCGImagePropertyOrientation as String] = 1
        CGImageDestinationAddImage(dst, img, props as CFDictionary)
        guard CGImageDestinationFinalize(dst) else { throw DenoiseError.video("Writing \(url.lastPathComponent) failed.") }
    }
}

extension CaptureInfo {
    /// From ImageIO image properties (EXIF / TIFF / ExifAux).
    public static func read(imageProperties p: [String: Any]) -> CaptureInfo {
        var c = CaptureInfo()
        let exif = p[kCGImagePropertyExifDictionary as String] as? [String: Any] ?? [:]
        let tiff = p[kCGImagePropertyTIFFDictionary as String] as? [String: Any] ?? [:]
        let aux = p[kCGImagePropertyExifAuxDictionary as String] as? [String: Any] ?? [:]
        c.make = (tiff[kCGImagePropertyTIFFMake as String] as? String)?.trimmingCharacters(in: .whitespaces)
        c.model = (tiff[kCGImagePropertyTIFFModel as String] as? String)?.trimmingCharacters(in: .whitespaces)
        if let iso = (exif[kCGImagePropertyExifISOSpeedRatings as String] as? [Int])?.first { c.iso = iso }
        else if let iso = exif[kCGImagePropertyExifISOSpeed as String] as? Int { c.iso = iso }
        else if let iso = exif[kCGImagePropertyExifRecommendedExposureIndex as String] as? Int { c.iso = iso }
        c.shutter = exif[kCGImagePropertyExifExposureTime as String] as? Double
        // 0 = unknown (manual lenses report f/0 and focal length 0)
        c.aperture = (exif[kCGImagePropertyExifFNumber as String] as? Double).flatMap { $0 > 0 ? $0 : nil }
        c.focalLength = (exif[kCGImagePropertyExifFocalLength as String] as? Double).flatMap { $0 > 0 ? $0 : nil }
        let lens = (exif[kCGImagePropertyExifLensModel as String] as? String) ?? (aux[kCGImagePropertyExifAuxLensModel as String] as? String)
        c.lens = lens.flatMap { $0.trimmingCharacters(in: .whitespaces).isEmpty ? nil : $0 }
        if let d = exif[kCGImagePropertyExifDateTimeOriginal as String] as? String { c.recorded = exifDate(d) }
        return c
    }
}

// MARK: - RAW data mode

extension StillSource {
    /// The Bayer data of image i (cached: a few images).
    public func mosaic(_ i: Int) throws -> RawMosaic {
        lock.lock()
        if let m = mosaics[i] { lock.unlock(); return m }
        lock.unlock()
        let m = try RawMosaic(url: urls[i])
        lock.lock()
        mosaics[i] = m
        mosaicOrder.removeAll { $0 == i }
        mosaicOrder.append(i)
        while mosaicOrder.count > 6 { mosaics.removeValue(forKey: mosaicOrder.removeFirst()) }
        lock.unlock()
        return m
    }

    /// Filter-domain frame of image i (full sensor resolution).
    public func filterFrame(_ i: Int) throws -> (frame: YCbCrFrame, w: [Float]) {
        lock.lock()
        if let f = filterFrames[i] { lock.unlock(); return f }
        lock.unlock()
        guard let t = cfa else { throw DenoiseError.video("Not in RAW data mode.") }
        let r = (t.forward(try mosaic(i)), [Float]())
        lock.lock()
        filterFrames[i] = r
        filterOrder.removeAll { $0 == i }
        filterOrder.append(i)
        while filterOrder.count > 4 { filterFrames.removeValue(forKey: filterOrder.removeFirst()) }
        lock.unlock()
        return r
    }

    /// Size of the filter domain (the sensor's visible area, even, not oriented).
    public var filterSize: (w: Int, h: Int) { (cfa?.width ?? 0, cfa?.height ?? 0) }

    /// Sensor rectangle (even origin and size, sensor orientation) covering a displayed rectangle.
    public func filterRect(forDisplay r: RegionRect) -> RegionRect {
        let (W, H) = filterSize
        func toSensor(_ X: Int, _ Y: Int) -> (Int, Int) {
            switch orientation {
            case 3: return (W - 1 - X, H - 1 - Y)
            case 6: return (Y, H - 1 - X)
            case 8: return (W - 1 - Y, X)
            default: return (X, Y)
            }
        }
        let a = toSensor(r.x, r.y), b = toSensor(r.x + r.w - 1, r.y + r.h - 1)
        var x0 = max(0, min(a.0, b.0)), y0 = max(0, min(a.1, b.1))
        x0 -= x0 % 2; y0 -= y0 % 2
        var x1 = min(W, max(a.0, b.0) + 1), y1 = min(H, max(a.1, b.1) + 1)
        if (x1 - x0) % 2 == 1 { x1 = min(W, x1 + 1) }
        if (y1 - y0) % 2 == 1 { y1 = min(H, y1 + 1) }
        return RegionRect(x: x0, y: y0, w: x1 - x0, h: y1 - y0)
    }

    /// Displayed rectangle of a sensor rectangle.
    public func displayRect(forFilter r: RegionRect) -> RegionRect {
        let (W, H) = filterSize
        func toDisplay(_ x: Int, _ y: Int) -> (Int, Int) {
            switch orientation {
            case 3: return (W - 1 - x, H - 1 - y)
            case 6: return (H - 1 - y, x)
            case 8: return (y, W - 1 - x)
            default: return (x, y)
            }
        }
        let a = toDisplay(r.x, r.y), b = toDisplay(r.x + r.w - 1, r.y + r.h - 1)
        return RegionRect(x: min(a.0, b.0), y: min(a.1, b.1), w: abs(a.0 - b.0) + 1, h: abs(a.1 - b.1) + 1)
    }

    static func crop(_ v: [Float], _ stride: Int, _ x0: Int, _ y0: Int, _ w: Int, _ h: Int) -> [Float] {
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w { out[y * w + x] = v[(y0 + y) * stride + x0 + x] } }
        return out
    }

    /// Denoised raw values (black included) for a filtered region of image i: inverse transform, then
    /// the brightness bias correction against the original mosaic of that region.
    public func rawValues(index i: Int, filtered: YCbCrFrame, region r: RegionRect) throws -> [Float] {
        guard let t = cfa else { throw DenoiseError.video("Not in RAW data mode.") }
        let m = try mosaic(i)
        var v = t.inverse(filtered, region: r)
        let cw = r.w, ch = r.h
        var noisy = [UInt16](repeating: 0, count: cw * ch)
        for y in 0..<ch { for x in 0..<cw { noisy[y * cw + x] = m.data[(r.y + y) * m.width + r.x + x] } }
        if ProcessInfo.processInfo.environment["DN_NODEBIAS"] == nil {
            CFAPipeline.debias(noisy: noisy, den: &v, width: cw, height: ch, cfa: m.cfa, black: m.black, white: m.white)
        }
        return v
    }

    /// Develops denoised raw values of a region; returns the developed frame and where it sits in the image.
    public func develop(index i: Int, values: [Float], region r: RegionRect) throws -> (frame: YCbCrFrame, rect: RegionRect) {
        let m = try mosaic(i)
        let d = DNGWriter.data(mosaic: m, values: values, width: r.w, height: r.h, orientation: orientation, exif: nil)
        guard let img = Self.developDNG(d) else { throw DenoiseError.video("Cannot develop the result.") }
        return (Self.frame(from: colourCorrected(img, index: i, dng: nil), space: workingSpace, context: context, matrix: matrix),
                displayRect(forFilter: r))
    }

    /// Amount, detail and sharpening on a developed result (RAW data mode), against the developed original
    /// of the same rectangle; the noise level for detail and sharpening is measured from the two.
    public func finishDeveloped(_ den: YCbCrFrame, rect: RegionRect, index i: Int, engine: DenoiseEngine, settings: FilterSettings) throws -> YCbCrFrame {
        let s = settings
        if s.lumaAmount >= 0.999 && s.chromaAmount >= 0.999 && s.detail <= 0.001 && s.sharpen <= 0.001 { return den }
        let orig = try frame(i).crop(x: rect.x, y: rect.y, w: den.w, h: den.h)
        let lut = DenoiseEngine.noiseVariance(noisy: orig.planes[0], denoised: den.planes[0])
        if ProcessInfo.processInfo.environment["DN_STATS"] != nil {
            print("developed noise sigma (8-bit) by brightness: " + stride(from: 0, to: lut.count, by: 6).map { String(format: "%.1f", sqrt(lut[$0]) * 255) }.joined(separator: " "))
        }
        return engine.finish(fused: den.planes, noisy: orig.planes, settings: s, noiseVariance: lut)
    }

    /// Neural detail for DNG output, to be multiplied into the raw values (above black). The detail is a luma change ΔY' in the
    /// developed image; it is turned into a gain per sensor pixel, the same for every colour, so the raw
    /// editor still sets white balance and tone. The pipeline's local slope dY'/d ln(raw) is measured by
    /// developing the values twice, once with all of them raised 2 % (tone curve, colour and clipping included):
    /// ln gain = ΔY' / slope. Where the slope is ~0 (clipped highlights, black) nothing changes.
    /// `v` are the denoised values the layer was generated from (before grain retention); ΔY' is taken
    /// against the finished image (amount, detail, sharpening) as in the TIFF, so the DNG gets the detail
    /// but not the sharpening. Returns the gain per sensor pixel (nil: sizes differ).
    public func neuralGain(index i: Int, values v: [Float], neural n: Plane, amount: Float,
                           engine: DenoiseEngine, settings: FilterSettings) throws -> [Float]? {
        let m = try mosaic(i)
        let (fw, fh) = filterSize
        let full = RegionRect(x: 0, y: 0, w: fw, h: fh)
        let d = try develop(index: i, values: v, region: full)
        let dev = d.frame
        guard n.w == dev.w, n.h == dev.h else { return nil }
        let fin = try finishDeveloped(dev, rect: d.rect, index: i, engine: engine, settings: settings)
        let fb = NeuralDetail.blend(den: fin.planes[0], orig: try frame(i).planes[0], neural: n, amount: amount)
        let Yf = fin.planes[0].ptr, Yfb = fb.ptr
        let eps: Float = 0.02
        var up = v
        for y in 0..<fh { for x in 0..<fw {
            let k = y * fw + x, b = m.black[(y & 1) * 2 + (x & 1)]
            up[k] = min(m.white, b + (v[k] - b) * (1 + eps))
        } }
        let devUp = try develop(index: i, values: up, region: full).frame
        let W = dev.w, H = dev.h, N = W * H
        let Y0 = dev.planes[0].ptr, Y1 = devUp.planes[0].ptr
        var slope = [Float](repeating: 0, count: N)
        let l = logf(1 + eps)
        for k in 0..<N { slope[k] = (Y1[k] - Y0[k]) / l }
        slope = NeuralDetail.gauss(slope, W, H, 2)          // per-pixel colour noise out of the slope
        var lnGain = [Float](repeating: 0, count: N)
        for k in 0..<N {
            let s = slope[k]
            // slope ≈ γ·Y' for a power curve; well below that means clipping
            guard s > 0.002, s > 0.25 * Y0[k] else { continue }
            lnGain[k] = max(-0.7, min(0.7, (Yfb[k] - Yf[k]) / s))
        }
        // sensor pixel -> developed pixel (see displayRect)
        var gain = [Float](repeating: 1, count: fw * fh)
        let o = orientation
        for y in 0..<fh { for x in 0..<fw {
            let X: Int, Yd: Int
            switch o {
            case 3: X = fw - 1 - x; Yd = fh - 1 - y
            case 6: X = fh - 1 - y; Yd = x
            case 8: X = y; Yd = fw - 1 - x
            default: X = x; Yd = y
            }
            gain[y * fw + x] = expf(lnGain[Yd * W + X])
        } }
        return gain
    }

    /// The denoised DNG of a whole image (with the original EXIF).
    public func dngData(index i: Int, values: [Float]) throws -> Data {
        let m = try mosaic(i)
        let (fw, fh) = filterSize
        return DNGWriter.data(mosaic: m, values: values, width: fw, height: fh, orientation: orientation, exif: properties[i],
                              crop: m.defaultCrop)
    }
}

// MARK: - RAW data mode: matching the camera's own development

extension StillSource {
    /// The camera's default crop in display coordinates (RAW data mode), applied to TIFF output so it has
    /// the same framing as a normal development (e.g. 6000×4000 instead of the 6024×4020 visible area).
    public var displayCrop: RegionRect? {
        guard rawData, let c = sensorCrop else { return nil }
        return displayRect(forFilter: c)
    }

    /// `img` (a development of our DNG of image i) with the colour correction of image i applied.
    /// `dng`: the DNG of the original mosaic if already at hand (saves writing it again).
    func colourCorrected(_ img: CIImage, index i: Int, dng: Data?) -> CIImage {
        if ProcessInfo.processInfo.environment["DN_NOCOLOURFIX"] != nil { return img }
        lock.lock()
        let known = colourFix[i]
        lock.unlock()
        let m: [Float]?
        if let known { m = known } else {
            m = fitColour(index: i, dng: dng)
            lock.lock(); colourFix[i] = .some(m); lock.unlock()
        }
        guard let m, let lin = Self.linearROMM else { return img }
        // the matrix was fitted in linear ProPhoto (ROMM): apply it there
        let f = CIFilter(name: "CIColorMatrix")!
        guard let inROMM = img.matchedFromWorkingSpace(to: lin) else { return img }
        f.setValue(inROMM, forKey: kCIInputImageKey)
        f.setValue(CIVector(x: CGFloat(m[0]), y: CGFloat(m[1]), z: CGFloat(m[2]), w: 0), forKey: "inputRVector")
        f.setValue(CIVector(x: CGFloat(m[3]), y: CGFloat(m[4]), z: CGFloat(m[5]), w: 0), forKey: "inputGVector")
        f.setValue(CIVector(x: CGFloat(m[6]), y: CGFloat(m[7]), z: CGFloat(m[8]), w: 0), forKey: "inputBVector")
        f.setValue(CIVector(x: 0, y: 0, z: 0, w: 1), forKey: "inputAVector")
        f.setValue(CIVector(x: 0, y: 0, z: 0, w: 0), forKey: "inputBiasVector")
        return f.outputImage?.matchedToWorkingSpace(from: lin) ?? img
    }

    /// Linear ProPhoto (ROMM) RGB: every real colour has positive components, so the fit can weight each
    /// channel by its relative error.
    static let linearROMM: CGColorSpace? = CGColorSpace(name: CGColorSpace.rommrgb).flatMap { CGColorSpaceCreateLinearized($0) }

    /// Our DNG carries only the single D65 colour matrix LibRaw knows, while Core Image develops the RAW
    /// file itself with the camera's own profile: the colours differ (on a Canon M50 under warm light blue
    /// came out ~20 % high). Both are developed at 1/8 size and a 3×3 matrix (rows: output R, G, B) is fitted
    /// in linear ProPhoto, relative error weighted so the shadows count. Returns nil when there is too
    /// little to fit or the result looks implausible.
    func fitColour(index i: Int, dng: Data?) -> [Float]? {
        guard rawData, let rf = CIRAWFilter(imageURL: urls[i]) else { return nil }
        Self.configure(rf)
        let s: Float = 0.125
        rf.scaleFactor = s
        guard let refImg = rf.outputImage else { return nil }
        let d: Data
        if let dng { d = dng } else {
            guard let m = try? mosaic(i) else { return nil }
            let w = m.width - m.width % 2, h = m.height - m.height % 2
            d = DNGWriter.data(mosaic: m, values: Self.crop(m.data.map(Float.init), m.width, 0, 0, w, h), width: w, height: h,
                               orientation: orientation, exif: nil)
        }
        guard let df = CIRAWFilter(imageData: d, identifierHint: "com.adobe.raw-image") else { return nil }
        Self.configure(df)
        df.scaleFactor = s
        guard let dngImg = df.outputImage else { return nil }
        guard let lin = Self.linearROMM else { return nil }
        func render(_ img: CIImage) -> (px: [Float], w: Int, h: Int) {
            let e = img.extent.integral
            let w = Int(e.width), h = Int(e.height)
            var px = [Float](repeating: 0, count: w * h * 4)
            px.withUnsafeMutableBytes { context.render(img, toBitmap: $0.baseAddress!, rowBytes: w * 16, bounds: e, format: .RGBAf, colorSpace: lin) }
            return (px, w, h)
        }
        let ref = render(refImg), dev = render(dngImg)
        guard ref.w > 32, ref.h > 32, dev.w > 32, dev.h > 32 else { return nil }
        // the reference covers the default crop (if any) of the full display area
        let fullW = Float(height(forOrientationW: true)), fullH = Float(height(forOrientationW: false))
        let crop = displayCrop ?? RegionRect(x: 0, y: 0, w: Int(fullW), h: Int(fullH))
        let B = 4
        var ata = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)
        var atb = [[Double]](repeating: [Double](repeating: 0, count: 3), count: 3)   // [output][input]
        var n = 0
        for by in 0..<(ref.h / B) { for bx in 0..<(ref.w / B) {
            var a: [Double] = [0, 0, 0], b: [Double] = [0, 0, 0]
            for j in 0..<B { for k in 0..<B {
                let u = bx * B + k, v = by * B + j
                let X = Float(crop.x) + (Float(u) + 0.5) * Float(crop.w) / Float(ref.w)
                let Y = Float(crop.y) + (Float(v) + 0.5) * Float(crop.h) / Float(ref.h)
                let du = min(dev.w - 1, max(0, Int(X / fullW * Float(dev.w))))
                let dv = min(dev.h - 1, max(0, Int(Y / fullH * Float(dev.h))))
                let ri = (v * ref.w + u) * 4, di = (dv * dev.w + du) * 4
                for c in 0..<3 { a[c] += Double(dev.px[di + c]); b[c] += Double(ref.px[ri + c]) }
            } }
            let inv = 1 / Double(B * B)
            a = a.map { $0 * inv }; b = b.map { $0 * inv }
            // clipped or (near) black blocks say nothing about the matrix
            guard a.max()! < 0.8, b.max()! < 0.8, b.min()! > 0.0003, a.min()! > 0.0003 else { continue }
            let wgt = 1 / (b[0] + b[1] + b[2] + 0.003)
            let w2 = wgt * wgt
            for p in 0..<3 {
                for q in 0..<3 { ata[p][q] += w2 * a[p] * a[q] }
                for o in 0..<3 { atb[o][p] += w2 * a[p] * b[o] }
            }
            n += 1
        } }
        guard n >= 200 else { return nil }
        var out = [Float](repeating: 0, count: 9)
        for o in 0..<3 {
            guard let x = Self.solve3(ata, atb[o]) else { return nil }
            for k in 0..<3 { out[o * 3 + k] = Float(x[k]) }
        }
        // plausibility: close to identity (a profile difference, not a different picture)
        for o in 0..<3 { for k in 0..<3 {
            let v = out[o * 3 + k]
            if o == k ? (v < 0.6 || v > 1.6) : abs(v) > 0.5 { return nil }
        } }
        if ProcessInfo.processInfo.environment["DN_STATS"] != nil {
            print("colour fix \(i) (\(n) blocks): " + out.map { String(format: "%.4f", $0) }.joined(separator: " "))
        }
        return out
    }

    /// Displayed width (w true) or height of the full visible area, orientation applied.
    private func height(forOrientationW w: Bool) -> Int {
        let (fw, fh) = filterSize
        let swap = orientation >= 5
        return w ? (swap ? fh : fw) : (swap ? fw : fh)
    }

    /// Solves a symmetric 3×3 system (Cramer's rule); nil when singular.
    static func solve3(_ a: [[Double]], _ b: [Double]) -> [Double]? {
        func det(_ m: [[Double]]) -> Double {
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        }
        let d = det(a)
        guard abs(d) > 1e-30 else { return nil }
        return (0..<3).map { c in
            var m = a
            for r in 0..<3 { m[r][c] = b[r] }
            return det(m) / d
        }
    }
}
