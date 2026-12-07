import Foundation
import DenoiseCore
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

// Test / batch harness for the denoiser.
//
//   dncli analyze <video> [--frame N] [--rect x,y,w,h | --auto]
//   dncli eval --clean <video> --noisy <video> [--frame N] [--count K] [--rect x,y,w,h | --auto]
//              [--radius R] [--quality fast|normal|high|best] [--png dir] [--crop x,y,w,h] [--onepass]
//   dncli denoise <in> <out.mov> [--frame N] [--rect ... | --auto] [--radius R] [--codec proRes422HQ|hevc10]
//              [--range a-b] [--profile p.json] [--dither] [--amount a]

var args = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    if let i = args.firstIndex(of: name), i + 1 < args.count { return args[i + 1] }
    return nil
}
func flag(_ name: String) -> Bool { args.contains(name) }
func rect(_ s: String?) -> RegionRect? {
    guard let s else { return nil }
    let v = s.split(separator: ",").compactMap { Int($0) }
    return v.count == 4 ? RegionRect(x: v[0], y: v[1], w: v[2], h: v[3]) : nil
}

func open(_ path: String) throws -> VideoSource {
    try awaitResult { try await VideoSource(url: URL(fileURLWithPath: path)) }
}

func awaitResult<T>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var r: Result<T, Error>!
    Task.detached { do { r = .success(try await body()) } catch { r = .failure(error) }; sem.signal() }
    sem.wait()
    return try r.get()
}

func settingsFromArgs() -> FilterSettings {
    var s = FilterSettings()
    if let r = opt("--radius"), let v = Int(r) { s.temporalRadius = v; s.temporalEnabled = v > 0 }
    if let q = opt("--quality"), let v = FilterQuality(rawValue: q) { s.quality = v }
    if let m = opt("--motion"), let v = Float(m) { s.motionThreshold = v }
    if let m = opt("--luma"), let v = Float(m) { s.lumaLevels = [Float](repeating: v, count: 5) }
    if let m = opt("--chroma"), let v = Float(m) { s.chromaLevels = [Float](repeating: v, count: 5) }
    if let m = opt("--tstrength"), let v = Float(m) { s.temporalStrength = v }
    if let m = opt("--scales"), let v = Int(m) { s.scales = v }
    if let m = opt("--sharpen"), let v = Float(m) { s.sharpen = v }
    if let m = opt("--amount"), let v = Float(m) { s.lumaAmount = v; s.chromaAmount = v }
    if flag("--onepass") { s.twoPass = false }
    if flag("--nospatial") { s.spatialEnabled = false }
    return s
}

func buildProfile(src: VideoSource, frameIndex: Int) throws -> NoiseProfile {
    if let pp = opt("--profile") {
        return try JSONDecoder().decode(NoiseProfile.self, from: Data(contentsOf: URL(fileURLWithPath: pp)))
    }
    let f = try src.frame(frameIndex)
    var r = rect(opt("--rect"))
    if r == nil || flag("--auto") {
        let t = Date()
        r = ProfileBuilder.autoFindRegion(frame: f, matrix: src.matrix)
        print("auto region: \(r.map { "\($0.x),\($0.y),\($0.w),\($0.h)" } ?? "none") (\(String(format: "%.2f", Date().timeIntervalSince(t)))s)")
    }
    guard let rr = r else { throw DenoiseError.profile("no region") }
    let a = ProfileBuilder.analyze(frame: f, rect: rr, matrix: src.matrix)
    printAnalysis(a)
    let adaptive = !flag("--flat")
    var gf: [YCbCrFrame]? = nil
    if adaptive {
        let idx = Set([frameIndex, max(0, frameIndex - 10), min(src.frameCount - 1, frameIndex + 10)])
        gf = try idx.sorted().map { try src.frame($0) }
    }
    var p = ProfileBuilder.makeProfile(analysis: a, frame: f, gainFrames: gf, frameIndex: frameIndex)
    p.capture = src.capture
    if adaptive {
        for pl in 0..<3 {
            let g = stride(from: 0, to: 64, by: 7).map { String(format: "%.2f", p.gain[pl][$0]) }.joined(separator: " ")
            print("gain \(NoiseProfile.planeNames[pl]): \(g)")
        }
    }
    if let out = opt("--save-profile") {
        let enc = JSONEncoder(); enc.outputFormatting = .prettyPrinted
        try enc.encode(p).write(to: URL(fileURLWithPath: out))
    }
    return p
}

func loadProfile(_ path: String) throws -> NoiseProfile {
    let dec = JSONDecoder()
    dec.dateDecodingStrategy = .custom { d in
        let c = try d.singleValueContainer()
        if let t = try? c.decode(Double.self) { return Date(timeIntervalSinceReferenceDate: t) }
        return ISO8601DateFormatter().date(from: try c.decode(String.self)) ?? Date()
    }
    return try dec.decode(NoiseProfile.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
}

func printAnalysis(_ a: RegionAnalysis) {
    print(String(format: "region %d,%d %dx%d  luma %.3f  sigma8 Y %.2f Cb %.2f Cr %.2f  uniformity %.2f %.2f %.2f",
                 a.rect.x, a.rect.y, a.rect.w, a.rect.h, a.meanLuma, a.sigma8[0], a.sigma8[1], a.sigma8[2],
                 a.uniformity[0], a.uniformity[1], a.uniformity[2]))
    for w in a.warnings { print("  warning: \(w.title)") }
    if !a.psd.isEmpty {
        for s in 0..<a.psd.count {
            let line = (0..<3).map { p in String(format: "%@ %.2f", NoiseProfile.planeNames[p], sqrt(a.psd[s][p].reduce(0, +) / 64) * 255) }.joined(separator: "  ")
            print("  scale \(s): \(line)")
        }
        // spectrum shape (Y, scale 0) rows
        print("  Y psd (sqrt, 8-bit) rows v=0..7:")
        for v in 0..<8 {
            print("   " + (0..<8).map { String(format: "%5.2f", sqrt(a.psd[0][0][v * 8 + $0]) * 255) }.joined(separator: " "))
        }
    }
}

func psnr(_ a: Plane, _ b: Plane, border: Int = 8) -> Double {
    var se = 0.0, n = 0.0
    for y in border..<(a.h - border) { for x in border..<(a.w - border) {
        let d = Double(a[x, y] - b[x, y]); se += d * d; n += 1
    } }
    return 10 * log10(1.0 / max(se / n, 1e-12))
}

func savePNG(_ frame: YCbCrFrame, matrix: ColorMatrix, crop: RegionRect?, path: String) {
    let r = crop ?? RegionRect(x: 0, y: 0, w: frame.w, h: frame.h)
    let (buf, w, h) = frame.renderBGRA(matrix: matrix, x: r.x, y: r.y, w: r.w, h: r.h)
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(data: buf.contents(), width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs,
                        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    let img = ctx.makeImage()!
    let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dst, img, nil)
    CGImageDestinationFinalize(dst)
}

do {
    guard let cmd = args.first else {
        print("usage: dncli info|analyze|eval|denoise ...")
        exit(1)
    }
    switch cmd {
    case "info":
        for path in args.dropFirst() {
            let src = try open(path)
            let c = src.capture
            print("\(path)\n  camera: \(c.camera ?? "-")  lens: \(c.lens ?? "-")  recorded: \(c.recorded.map { "\($0)" } ?? "-")\n  \(c.summary)")
        }

    case "blend":   // dncli blend --iso 1250 out.json in1.json in2.json ...
        let ps = try args.dropFirst(2).filter { $0.hasSuffix(".json") }.map { try loadProfile($0) }
        let p = try ProfileBlend.estimate(iso: Int(opt("--iso")!)!, from: ps)
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601
        try enc.encode(p).write(to: URL(fileURLWithPath: args[1]))
        print("estimated ISO \(p.capture?.iso ?? 0) from \(p.estimatedFrom ?? [])")

    case "noisecurve":   // dncli noisecurve clip.mov [--frames 10,40,70]  -> 8-bit sigma per luma band
        for path in args.dropFirst() where !path.hasPrefix("--") && !path.contains(",") {
            let src = try open(path)
            let ids = (opt("--frames") ?? "10,40,70").split(separator: ",").compactMap { Int($0) }.map { min($0, src.frameCount - 1) }
            let fr = try ids.map { try src.frame($0) }
            let cur = ProfileBuilder.noiseCurve(frames: fr)
            var line = "\(URL(fileURLWithPath: path).lastPathComponent) ISO \(src.capture.iso ?? 0)"
            for p in 0..<3 { line += " | " + cur[p].map { $0.map { String(format: "%5.2f", $0) } ?? "    -" }.joined(separator: " ") }
            print(line)
        }

    case "compare":   // dncli compare measured.json other.json : effective noise ratio other/measured
        let a = try loadProfile(args[1]), b = try loadProfile(args[2])
        let Ls: [Float] = [0.1, 0.2, 0.3, 0.45, 0.6, 0.75]
        var line = ""
        for pl in 0..<3 {
            line += NoiseProfile.planeNames[pl] + ":"
            for L in Ls {
                let sa = a.sigma(plane: pl) * sqrt(a.gainAt(plane: pl, luma: L) / a.gainAt(plane: pl, luma: a.refLuma))
                let sb = b.sigma(plane: pl) * sqrt(b.gainAt(plane: pl, luma: L) / b.gainAt(plane: pl, luma: b.refLuma))
                line += String(format: " %+4.0f", (sb / sa - 1) * 100)
            }
            // spectral shape: rms log difference of the normalized scale-0 spectra
            let na = a.psd[0][pl].reduce(0, +), nb = b.psd[0][pl].reduce(0, +)
            let d = zip(a.psd[0][pl], b.psd[0][pl]).map { pow(log(max($1 / nb, 1e-12)) - log(max($0 / na, 1e-12)), 2) }.reduce(0, +) / 64
            line += String(format: " | shape %3.0f%%   ", (exp(sqrt(d)) - 1) * 100)
        }
        print(line)

    case "analyze":
        let src = try open(args[1])
        print("video \(src.width)x\(src.height) @ \(src.fps) fps, \(src.frameCount) frames, matrix \(src.matrix)")
        _ = try buildProfile(src: src, frameIndex: Int(opt("--frame") ?? "0") ?? 0)

    case "eval":
        let clean = try open(opt("--clean")!)
        let noisy = try open(opt("--noisy")!)
        let f0 = Int(opt("--frame") ?? "10") ?? 10
        let count = Int(opt("--count") ?? "3") ?? 3
        let settings = settingsFromArgs()
        let profile = try buildProfile(src: noisy, frameIndex: f0)
        let engine = DenoiseEngine(profile: profile, settings: settings)
        let proc = TemporalProcessor(engine: engine, frameCount: noisy.frameCount) { i in try noisy.frame(i) }
        var sumN = [0.0, 0.0, 0.0], sumD = [0.0, 0.0, 0.0]
        for t in f0..<(f0 + count) {
            let tt = Date()
            let out = try proc.output(t)
            let dt = Date().timeIntervalSince(tt)
            let c = try clean.frame(t), n = try noisy.frame(t)
            var line = String(format: "frame %d (%.2fs):", t, dt)
            for p in 0..<3 {
                let pn = psnr(n.planes[p], c.planes[p]), pd = psnr(out.planes[p], c.planes[p])
                sumN[p] += pn; sumD[p] += pd
                line += String(format: "  %@ %.2f -> %.2f", NoiseProfile.planeNames[p], pn, pd)
            }
            print(line)
            if let dir = opt("--png") {
                let crop = rect(opt("--crop"))
                try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
                savePNG(out, matrix: noisy.matrix, crop: crop, path: "\(dir)/den_\(t).png")
                if t == f0 {
                    savePNG(n, matrix: noisy.matrix, crop: crop, path: "\(dir)/noisy_\(t).png")
                    savePNG(c, matrix: noisy.matrix, crop: crop, path: "\(dir)/clean_\(t).png")
                }
            }
        }
        let k = Double(count)
        print(String(format: "MEAN  Y %.2f -> %.2f   Cb %.2f -> %.2f   Cr %.2f -> %.2f",
                     sumN[0] / k, sumD[0] / k, sumN[1] / k, sumD[1] / k, sumN[2] / k, sumD[2] / k))

    case "denoise":
        let src = try open(args[1])
        let out = URL(fileURLWithPath: args[2])
        let f0 = Int(opt("--frame") ?? "0") ?? 0
        let profile = try buildProfile(src: src, frameIndex: f0)
        let codec = OutputCodec(rawValue: opt("--codec") ?? "proRes422HQ") ?? .proRes422HQ
        var range: ClosedRange<Int>? = nil
        if let r = opt("--range") {
            let v = r.split(separator: "-").compactMap { Int($0) }
            if v.count == 2 { range = v[0]...min(v[1], src.frameCount - 1) }
        }
        let ex = VideoExporter()
        var last = Date.distantPast
        try ex.export(source: src, to: out, profile: profile, settings: settingsFromArgs(), codec: codec, frameRange: range, dither: flag("--dither")) { p in
            if Date().timeIntervalSince(last) > 1 || p.frame == p.total {
                last = Date()
                print(String(format: "\r%d/%d  %.2f fps", p.frame, p.total, p.fps), terminator: "")
                fflush(stdout)
            }
        }
        print("\nwrote \(out.path)")

    default:
        print("unknown command \(cmd)")
        exit(1)
    }
} catch {
    print("error: \(error.localizedDescription)")
    exit(1)
}
