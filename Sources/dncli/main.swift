import Foundation
import DenoiseCore
import CoreGraphics
import ImageIO
import CoreImage
import UniformTypeIdentifiers

// Test / batch harness for the denoiser.
//
//   dncli analyze <video> [--frame N] [--rect x,y,w,h | --auto]
//   dncli eval --clean <video> --noisy <video> [--frame N] [--count K] [--rect x,y,w,h | --auto]
//              [--radius R] [--quality fast|normal|high|best] [--png dir] [--crop x,y,w,h] [--onepass]
//   dncli denoise <in> <out.mov> [--frame N] [--rect ... | --auto] [--radius R] [--codec proRes422HQ|hevc10]
//              [--range a-b] [--profile p.json] [--dither] [--amount a]
//              stills: [--rawdata] [--neural blend [--neural-separate [--layer-space sRGB|displayP3|adobeRGB|proPhoto]]]   (Neural Detail: needs the Core ML model)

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

func open(_ path: String) throws -> any MediaSource {
    // several still images (a burst): comma-separated paths
    try awaitResult { try await MediaOpener.open(path.split(separator: ",").map { URL(fileURLWithPath: String($0)) }, rawData: flag("--rawdata")) }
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
    if let m = opt("--chromabands") { let v = m.split(separator: ",").compactMap { Float($0) }; if v.count == 5 { s.chromaLevels = v } }
    if let m = opt("--lumabands") { let v = m.split(separator: ",").compactMap { Float($0) }; if v.count == 5 { s.lumaLevels = v } }
    if let m = opt("--tstrength"), let v = Float(m) { s.temporalStrength = v }
    if let m = opt("--scales"), let v = Int(m) { s.scales = v }
    if let m = opt("--sharpen"), let v = Float(m) { s.sharpen = v }
    if let m = opt("--detail"), let v = Float(m) { s.detail = v }
    if let m = opt("--amount"), let v = Float(m) { s.lumaAmount = v; s.chromaAmount = v }
    if flag("--onepass") { s.twoPass = false }
    if flag("--nospatial") { s.spatialEnabled = false }
    return s
}

func buildProfile(src: any MediaSource, frameIndex: Int) throws -> NoiseProfile {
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
    case "model":   // dncli model build  |  dncli model install HYPIR-SD2.mlpackage|.zip|.mlmodelc  |  dncli model remove  |  dncli model status
        switch args.dropFirst().first {
        case "install":
            guard args.count > 2 else { print("usage: dncli model install <file>"); exit(1) }
            let t = Date()
            try NeuralModelInstaller.install(from: URL(fileURLWithPath: args[2])) { print($0) }
            print(String(format: "installed: %@ (%.0f s)", NeuralDetail.compiledURL.path, Date().timeIntervalSince(t)))
        case "build":   // download HYPIR's published weights, convert, install (as the app's Download & Build)
            guard let (script, req) = NeuralModelBuilder.findScripts() else { print("convert_hypir.py not found"); exit(1) }
            let t = Date()
            var last = ""
            let b = NeuralModelBuilder(script: script, requirements: req) { st in
                let line = st.progress.map { String(format: "%@ (%.0f%%)", st.text, $0 * 100) } ?? st.text
                if line != last { print(String(format: "[%4.0f s] ", Date().timeIntervalSince(t)) + line); last = line }
            }
            try b.run()
            print(String(format: "installed: %@ (%.0f s)", NeuralDetail.compiledURL.path, Date().timeIntervalSince(t)))
        case "remove":
            try NeuralModelInstaller.remove()
            print("removed")
        default:
            print(NeuralDetail.isInstalled ? "installed: \(NeuralDetail.modelsFolder.path)" : "not installed")
        }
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

    case "rawinfo":   // dncli rawinfo file.CR3
        var t = Date()
        let m = try RawMosaic(url: URL(fileURLWithPath: args[1]))
        print(String(format: "%@ %@  %dx%d  bits %d  flip %d  ISO %.0f  read %.2fs", m.make, m.model, m.width, m.height, m.bits, m.flip, m.iso, Date().timeIntervalSince(t)))
        print("cfa \(m.cfa)  black \(m.black)  white \(m.white)  wb \(m.wb)")
        print("camXYZ \(m.camXYZ.map { String(format: "%.4f", $0) })  default crop \(m.defaultCrop.map { "\($0.x),\($0.y) \($0.w)x\($0.h)" } ?? "none")")
        t = Date()
        let n = m.estimateNoise()
        print(String(format: "noise a %.3g  b %.3g  (sigma at 0: %.1f DN, at 0.18: %.1f DN)  %.2fs", n.a, n.b,
                     sqrt(n.b) * (m.white - m.black[0]), sqrt(n.a * 0.18 + n.b) * (m.white - m.black[0]), Date().timeIntervalSince(t)))

    case "rawnoise":   // dncli rawnoise file.CR3 : model vs measured noise per scale in the full-res mosaic domain
        let m = try RawMosaic(url: URL(fileURLWithPath: args[1]))
        let t = CFAFullTransform(mosaic: m, noise: m.estimateNoise())
        let f = t.forward(m)
        let pm = t.modelProfile()
        let regions: [RegionRect] = rect(opt("--rect")).map { [$0] } ?? [ProfileBuilder.autoFindRegion(frame: f, matrix: .bt709)].compactMap { $0 }
        for r in regions {
            let a = ProfileBuilder.analyze(frame: f, rect: r, matrix: .bt709)
            print("region \(r.x),\(r.y) \(r.w)x\(r.h) luma \(String(format: "%.3f", a.meanLuma))")
            for sc in 0..<min(a.psd.count, pm.psd.count) {
                let line = (0..<3).map { p in
                    let mm = sqrt(pm.psd[sc][p].reduce(0, +) / 64) * 255, me = sqrt(a.psd[sc][p].reduce(0, +) / 64) * 255
                    return String(format: "%@ model %.2f meas %.2f (x%.2f)", NoiseProfile.planeNames[p], mm, me, me / max(mm, 1e-6)) }.joined(separator: " | ")
                print("  scale \(sc): \(line)")
            }
        }

    case "rawdng":    // dncli rawdng in.CR3 out.dng : unmodified mosaic as DNG (round trip test)
        let u = URL(fileURLWithPath: args[1])
        let m = try RawMosaic(url: u)
        let props = (CGImageSourceCreateWithURL(u as CFURL, nil)).flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
        let orient = props[kCGImagePropertyOrientation as String] as? Int ?? 1
        let d = DNGWriter.data(mosaic: m, values: m.data.map(Float.init), width: m.width, height: m.height, orientation: orient, exif: props)
        try d.write(to: URL(fileURLWithPath: args[2]))
        print("wrote \(args[2]) (\(d.count / 1_000_000) MB, orientation \(orient))")

    case "rawexp":    // dncli rawexp clean.CR3 --like noisy.CR3 --out dir [--crop x,y,w,h]
        // synthetic test: clean low-ISO mosaic + sensor noise of the "like" file; current pipeline (denoise
        // after developing) vs denoising the mosaic; PSNR of the developed results against the clean one.
        let dir = opt("--out")!
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        let cu = URL(fileURLWithPath: args[1])
        let clean = try RawMosaic(url: cu)
        let nm = try RawMosaic(url: URL(fileURLWithPath: opt("--like")!)).estimateNoise()
        print(String(format: "noise model a %.3g b %.3g", nm.a, nm.b))
        var rng = SystemRandomNumberGenerator()
        var noisyV = [Float](repeating: 0, count: clean.data.count)
        let real = flag("--real")   // no synthetic noise: compare the two pipelines on a real noisy file
        if real { noisyV = clean.data.map(Float.init) }
        for y in 0..<(real ? 0 : clean.height) { for x in 0..<clean.width {
            let k = (y & 1) * 2 + (x & 1), i = y * clean.width + x
            let sc = clean.white - clean.black[k]
            let v = max(0, (Float(clean.data[i]) - clean.black[k]) / sc)
            let g = Float.random(in: 0..<1, using: &rng)   // cheap gaussian: Box-Muller
            let g2 = Float.random(in: Float.ulpOfOne..<1, using: &rng)
            let n = sqrt(-2 * log(g2)) * cos(2 * .pi * g)
            noisyV[i] = min(clean.white, (v + n * sqrt(nm.a * v + nm.b)) * sc + clean.black[k])
        } }
        let noisy = clean.with(values: noisyV)
        let props = (CGImageSourceCreateWithURL(cu as CFURL, nil)).flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [String: Any] } ?? [:]
        let cleanDNG = DNGWriter.data(mosaic: clean, values: clean.data.map(Float.init), width: clean.width, height: clean.height, orientation: 1, exif: props)
        let noisyDNG = DNGWriter.data(mosaic: noisy, values: noisy.data.map(Float.init), width: clean.width, height: clean.height, orientation: 1, exif: props)
        try cleanDNG.write(to: URL(fileURLWithPath: "\(dir)/clean.dng"))
        try noisyDNG.write(to: URL(fileURLWithPath: "\(dir)/noisy.dng"))
        let space = CGColorSpace(name: CGColorSpace.rommrgb)!
        let ctx = CIContext(options: [.workingFormat: CIFormat.RGBAf, .cacheIntermediates: false])
        func dev(_ d: Data) -> YCbCrFrame { StillSource.developFrame(d, space: space, context: ctx) }
        let ref = dev(cleanDNG)
        let crop = rect(opt("--crop"))
        func report(_ name: String, _ f: YCbCrFrame) {
            let line = (0..<3).map { String(format: "%@ %.2f", NoiseProfile.planeNames[$0], psnr(f.planes[$0], ref.planes[$0])) }.joined(separator: "  ")
            var my = 0.0; for i in stride(from: 0, to: f.planes[0].count, by: 97) { my += Double(f.planes[0].ptr[i]) }
            print("\(name.padding(toLength: 22, withPad: " ", startingAt: 0)) \(line)  meanY \(String(format: "%.4f", my / Double(f.planes[0].count / 97)))  \(f.w)x\(f.h)")
            savePNG(f, matrix: .bt709, crop: crop, path: "\(dir)/\(name).png")
        }
        report("clean", ref)
        let noisyF = dev(noisyDNG)
        report("noisy", noisyF)
        let settings = settingsFromArgs()
        // A: current pipeline (develop, then denoise)
        var t0 = Date()
        let still = try StillSource(urls: [URL(fileURLWithPath: "\(dir)/noisy.dng")])
        let fA = try still.frame(0)
        guard let rA = ProfileBuilder.autoFindRegion(frame: fA, matrix: .bt709) else { throw DenoiseError.profile("no region A") }
        let aA = ProfileBuilder.analyze(frame: fA, rect: rA, matrix: .bt709)
        let pA = ProfileBuilder.makeProfile(analysis: aA, frame: fA, gainFrames: [fA], frameIndex: 0)
        let procA = TemporalProcessor(engine: DenoiseEngine(profile: pA, settings: settings), frameCount: 1) { _ in fA }
        report(String(format: "A_developed_%.0fs", Date().timeIntervalSince(t0)), try procA.output(0))
        // B: mosaic
        t0 = Date()
        let est = noisy.estimateNoise()
        print(String(format: "estimated noise a %.3g b %.3g (true %.3g %.3g)", est.a, est.b, nm.a, nm.b))
        let tr = CFATransform(mosaic: noisy, noise: est)
        let (fB, wB) = tr.forward(noisy)
        guard let pB = CFAPipeline.autoProfile(fB) else { throw DenoiseError.profile("no region B") }
        print(String(format: "CFA profile sigma Y %.2f C1 %.2f C2 %.2f (8-bit); W %.2f", pB.sigma(plane: 0) * 255, pB.sigma(plane: 1) * 255, pB.sigma(plane: 2) * 255, sqrt(tr.wNoiseVar) * 255))
        let vB = try CFAPipeline.denoise(noisy, transform: tr, frame: fB, w: wB, profile: pB, settings: settings)
        let dB = DNGWriter.data(mosaic: noisy, values: vB, width: noisy.width, height: noisy.height, orientation: 1, exif: props)
        try dB.write(to: URL(fileURLWithPath: "\(dir)/B.dng"))
        report(String(format: "B_mosaic_%.0fs", Date().timeIntervalSince(t0)), dev(dB))
        let pM = CFAPipeline.modelProfile(tr)
        print(String(format: "model profile sigma Y %.2f C1 %.2f C2 %.2f (8-bit)", pM.sigma(plane: 0) * 255, pM.sigma(plane: 1) * 255, pM.sigma(plane: 2) * 255))
        let vM = try CFAPipeline.denoise(noisy, transform: tr, frame: fB, w: wB, profile: pM, settings: settings)
        let dM = DNGWriter.data(mosaic: noisy, values: vM, width: noisy.width, height: noisy.height, orientation: 1, exif: props)
        report("B_model", dev(dM))
        // C: full-resolution mosaic domain
        t0 = Date()
        let trF = CFAFullTransform(mosaic: noisy, noise: est)
        let fC = trF.forward(noisy)
        let pC = trF.modelProfile()
        print(String(format: "full-res model profile sigma Y %.2f P %.2f Q %.2f (8-bit)", pC.sigma(plane: 0) * 255, pC.sigma(plane: 1) * 255, pC.sigma(plane: 2) * 255))
        let procC = TemporalProcessor(engine: DenoiseEngine(profile: pC, settings: settings.filterKey), frameCount: 1) { _ in fC }
        var vC = trF.inverse(try procC.output(0), region: RegionRect(x: 0, y: 0, w: trF.width, h: trF.height))
        let cw = trF.width
        var nC = [UInt16](repeating: 0, count: cw * trF.height)
        for y in 0..<trF.height { for x in 0..<cw { nC[y * cw + x] = noisy.data[y * noisy.width + x] } }
        CFAPipeline.debias(noisy: nC, den: &vC, width: cw, height: trF.height, cfa: noisy.cfa, black: noisy.black, white: noisy.white)
        let dC = DNGWriter.data(mosaic: noisy, values: vC, width: cw, height: trF.height, orientation: 1, exif: props)
        try dC.write(to: URL(fileURLWithPath: "\(dir)/C.dng"))
        report(String(format: "C_fullres_%.0fs", Date().timeIntervalSince(t0)), dev(dC))
        // D: the app's path (StillSource RAW data mode: full resolution, measured brightness gain)
        t0 = Date()
        let stD = try StillSource(urls: [URL(fileURLWithPath: "\(dir)/noisy.dng")], rawData: true)
        let procD = TemporalProcessor(engine: DenoiseEngine(profile: stD.rawProfile!, settings: settings.filterKey), frameCount: 1) { _ in try stD.filterFrame(0).frame }
        let (dw, dh) = stD.filterSize
        let vD = try stD.rawValues(index: 0, filtered: try procD.output(0), region: RegionRect(x: 0, y: 0, w: dw, h: dh))
        let devD = try stD.develop(index: 0, values: vD, region: RegionRect(x: 0, y: 0, w: dw, h: dh))
        report(String(format: "D_app_%.0fs", Date().timeIntervalSince(t0)), devD.frame)
        // B with the true noise model (estimator check)
        let tr2 = CFATransform(mosaic: noisy, noise: nm)
        let (fB2, wB2) = tr2.forward(noisy)
        if let pB2 = CFAPipeline.autoProfile(fB2) {
            let v2 = try CFAPipeline.denoise(noisy, transform: tr2, frame: fB2, w: wB2, profile: pB2, settings: settings)
            report("B_truemodel", dev(DNGWriter.data(mosaic: noisy, values: v2, width: noisy.width, height: noisy.height, orientation: 1, exif: props)))
        }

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
            if flag("--drstats") {
                // detail recovery diagnostics: what it adds vs the detail actually lost (clean - filtered)
                let (F, N) = try proc.fused(t)
                let c0 = try clean.frame(t).planes[0]
                for amt: Float in [1] {
                    var st = settings; st.detail = amt
                    let o = engine.finish(fused: F, noisy: N, settings: st).planes[0]
                    var sa = 0.0, st2 = 0.0, sat = 0.0, sr = 0.0, nz = 0
                    for i in 0..<o.count {
                        let a = Double(o.ptr[i] - F[0].ptr[i]), tr = Double(c0.ptr[i] - F[0].ptr[i]), r = Double(N[0].ptr[i] - F[0].ptr[i])
                        sa += a * a; st2 += tr * tr; sat += a * tr; sr += r * r
                        if a != 0 { nz += 1 }
                    }
                    let n = Double(o.count)
                    print(String(format: "detail %.1f: added rms %.3f  lost-detail rms %.3f  residual rms %.3f (8-bit)  corr %.3f  nonzero %.1f%%  gain-vs-truth %.3f",
                                 amt, sqrt(sa / n) * 255, sqrt(st2 / n) * 255, sqrt(sr / n) * 255, sat / sqrt(sa * st2 + 1e-30), 100 * Double(nz) / n, sat / max(sa, 1e-30)))
                }
            }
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
        let still0 = src as? StillSource
        let profile = try still0?.rawProfile ?? buildProfile(src: src, frameIndex: f0)
        let codec = OutputCodec(rawValue: opt("--codec") ?? "proRes422HQ") ?? .proRes422HQ
        var range: ClosedRange<Int>? = nil
        if let r = opt("--range") {
            let v = r.split(separator: "-").compactMap { Int($0) }
            if v.count == 2 { range = v[0]...min(v[1], src.frameCount - 1) }
        }
        if let still = src as? StillSource {
            let ex = StillExporter()
            if let a = opt("--neural"), let amount = Float(a) {   // Neural Detail: generate per image, blend `amount` in
                let range = 0...(still.frameCount - 1)
                for t in range {
                    let den = try StillExporter.denoised(source: still, index: t, profile: profile, settings: settingsFromArgs())
                    let t0 = Date()
                    guard let n = try NeuralDetail.generate(den: den, matrix: still.matrix, space: still.workingSpace, progress: { p in
                        if p.done % 20 == 0 || p.done == p.total { print(String(format: "neural %d: tile %d/%d  %.0f s", t, p.done, p.total, p.seconds)) }
                        return true
                    }) else { break }
                    print(String(format: "neural %d: %.0f s", t, Date().timeIntervalSince(t0)))
                    ex.neural[t] = n
                }
                ex.neuralAmount = amount
                ex.neuralSeparate = flag("--neural-separate")   // <name>_ai_detail.tif instead of baked in
                if let ls = opt("--layer-space"), let v = StillExporter.LayerSpace(rawValue: ls) { ex.layerSpace = v }   // image|sRGB|displayP3|adobeRGB|proPhoto
            }
            let e = out.pathExtension.lowercased()
            let isFile = e.hasPrefix("tif") || e == "dng"
            let format: StillExporter.Format = (e == "dng" || (!isFile && still.rawData)) ? .dng : .tiff
            if !isFile { try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true) }
            try ex.export(source: still, output: { isFile ? out : StillExporter.outputURL(still, $0, folder: out, format: format) },
                          profile: profile, settings: settingsFromArgs(), format: format) { p in
                print(String(format: "image %d/%d  %.1f s", p.frame, p.total, p.seconds))
            }
            print("wrote \(out.path)")
            break
        }
        guard let video = src as? VideoSource else { break }
        let ex = VideoExporter()
        var last = Date.distantPast
        try ex.export(source: video, to: out, profile: profile, settings: settingsFromArgs(), codec: codec, frameRange: range, dither: flag("--dither")) { p in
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
