import AppKit
import AVFoundation
import Observation
import SwiftUI
import UniformTypeIdentifiers
import DenoiseCore

enum Mode: String, CaseIterable, Identifiable {
    case profile = "Prepare Noise Profile"
    case preview = "Adjust & Preview"
    var id: String { rawValue }
}

/// Thread-safe "latest request wins" token: stale background jobs skip themselves before running.
final class Latest: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    func next() -> Int { lock.lock(); defer { lock.unlock() }; value += 1; return value }
    func isCurrent(_ g: Int) -> Bool { lock.lock(); defer { lock.unlock() }; return g == value }
    func invalidate() { _ = next() }
}

/// Renders filtered previews of a rectangle on a background queue, reusing the temporal
/// processor (prepared frames, motion fields, basic estimates) while only the frame changes.
final class PreviewRenderer: @unchecked Sendable {
    private let queue = DispatchQueue(label: "preview", qos: .userInitiated)
    private let lock = NSLock()
    private var generation = 0
    private struct Key: Equatable { var crop: RegionRect; var profile: NoiseProfile; var settings: FilterSettings; var url: URL }
    private var key: Key?
    private var proc: TemporalProcessor?
    /// Last filter result (before amount / sharpening) and its frame, so those sliders apply instantly.
    private var cached: (t: Int, fused: [Plane], noisy: [Plane])?
    /// RAW data mode: the developed denoised region (before amount / detail / sharpening) and its place.
    private var rawCached: (t: Int, dev: YCbCrFrame, rect: RegionRect)?

    func request(source: any MediaSource, frame t: Int, rect: RegionRect, profile: NoiseProfile, settings: FilterSettings,
                 neural: Plane? = nil, neuralAmount: Float = 0,
                 completion: @escaping @Sendable (CGImage?, CGRect, Double, String?) -> Void) {
        lock.lock(); generation += 1; let gen = generation; lock.unlock()
        queue.async { [self] in
            lock.lock(); let latest = generation; lock.unlock()
            guard gen == latest else { return }
            let t0 = Date()
            do {
                if let still = source as? StillSource, still.rawData {
                    let r = try rawPreview(still, frame: t, rect: rect, profile: profile, settings: settings, gen: gen,
                                           neural: neural, neuralAmount: neuralAmount)
                    completion(r, CGRect(x: rect.x, y: rect.y, width: rect.w, height: rect.h), Date().timeIntervalSince(t0), nil)
                    return
                }
                // crop with a margin so that the multi-scale / patch context is available
                let m = 48
                var x0 = max(0, rect.x - m), y0 = max(0, rect.y - m)
                x0 -= x0 % 2; y0 -= y0 % 2
                let x1 = min(source.width, rect.x + rect.w + m), y1 = min(source.height, rect.y + rect.h + m)
                let crop = RegionRect(x: x0, y: y0, w: max(64, x1 - x0), h: max(64, y1 - y0))
                let k = Key(crop: crop, profile: profile, settings: settings.filterKey, url: source.url)
                if k != key || proc == nil {
                    let engine = DenoiseEngine(profile: profile, settings: settings.filterKey)
                    proc = TemporalProcessor(engine: engine, frameCount: source.frameCount) { i in
                        try source.frame(i).crop(x: crop.x, y: crop.y, w: crop.w, h: crop.h)
                    }
                    key = k
                    cached = nil
                }
                if cached?.t != t {
                    let r = try proc!.fused(t)
                    cached = (t, r.fused, r.noisy)
                }
                var out = proc!.engine.finish(fused: cached!.fused, noisy: cached!.noisy, settings: settings)
                if let n = neural, neuralAmount > 0.001, n.w == source.width, n.h == source.height {
                    out = NeuralDetail.apply(to: out, orig: cached!.noisy[0], neural: NeuralDetail.crop(n, x: crop.x, y: crop.y, w: crop.w, h: crop.h),
                                             amount: neuralAmount)
                }
                lock.lock(); let still = generation == gen; lock.unlock()
                let img = still ? Self.cgImage(out, matrix: source.matrix, space: source.displaySpace, x: rect.x - crop.x, y: rect.y - crop.y, w: rect.w, h: rect.h) : nil
                let r = CGRect(x: rect.x, y: rect.y, width: rect.w, height: rect.h)
                completion(img, r, Date().timeIntervalSince(t0), nil)
            } catch {
                completion(nil, .zero, 0, error.localizedDescription)
            }
        }
    }

    func reset() { queue.async { self.proc = nil; self.key = nil; self.cached = nil; self.rawCached = nil } }

    /// RAW data mode: filter the mosaic region under the rectangle, then develop it like the original.
    private func rawPreview(_ still: StillSource, frame t: Int, rect: RegionRect, profile: NoiseProfile, settings: FilterSettings, gen: Int,
                            neural: Plane?, neuralAmount: Float) throws -> CGImage? {
        let fr = still.filterRect(forDisplay: rect)
        let (fw, fh) = still.filterSize
        let m = 48
        let x0 = max(0, fr.x - m), y0 = max(0, fr.y - m)   // even: fr is even and m is even
        var x1 = min(fw, max(fr.x + fr.w + m, x0 + 64)), y1 = min(fh, max(fr.y + fr.h + m, y0 + 64))
        if (x1 - x0) % 2 == 1 { x1 -= 1 }
        if (y1 - y0) % 2 == 1 { y1 -= 1 }
        let crop = RegionRect(x: x0, y: y0, w: x1 - x0, h: y1 - y0)
        let k = Key(crop: crop, profile: profile, settings: settings.filterKey, url: still.url)
        if k != key || proc == nil {
            let engine = DenoiseEngine(profile: profile, settings: settings.filterKey)
            proc = TemporalProcessor(engine: engine, frameCount: still.frameCount) { i in
                try still.filterFrame(i).frame.crop(x: crop.x, y: crop.y, w: crop.w, h: crop.h)
            }
            key = k
            cached = nil
            rawCached = nil
        }
        if rawCached?.t != t {
            // filter and develop once per region / filter settings; the finishing sliders only redo the end
            let r = try proc!.fused(t)
            let out = proc!.engine.finish(fused: r.fused, noisy: r.noisy, settings: settings.filterKey)
            lock.lock(); let current = generation == gen; lock.unlock()
            guard current else { return nil }
            let v = try still.rawValues(index: t, filtered: out, region: crop)
            let dev = try still.develop(index: t, values: v, region: crop)
            rawCached = (t, dev.frame, dev.rect)
        }
        let rc = rawCached!
        var fin = try still.finishDeveloped(rc.dev, rect: rc.rect, index: t, engine: proc!.engine, settings: settings)
        if let n = neural, neuralAmount > 0.001, n.w == still.width, n.h == still.height,
           rc.rect.x >= 0, rc.rect.y >= 0, rc.rect.x + fin.w <= n.w, rc.rect.y + fin.h <= n.h {
            let orig = try still.frame(t).crop(x: rc.rect.x, y: rc.rect.y, w: fin.w, h: fin.h)
            fin = NeuralDetail.apply(to: fin, orig: orig.planes[0], neural: NeuralDetail.crop(n, x: rc.rect.x, y: rc.rect.y, w: fin.w, h: fin.h),
                                     amount: neuralAmount)
        }
        return Self.cgImage(fin, matrix: still.matrix, space: still.displaySpace,
                            x: rect.x - rc.rect.x, y: rect.y - rc.rect.y, w: min(rect.w, fin.w - (rect.x - rc.rect.x)), h: min(rect.h, fin.h - (rect.y - rc.rect.y)))
    }

    static func cgImage(_ f: YCbCrFrame, matrix: DenoiseCore.ColorMatrix, space: CGColorSpace,
                        x: Int = 0, y: Int = 0, w: Int? = nil, h: Int? = nil) -> CGImage? {
        let (buf, W, H) = f.renderBGRA(matrix: matrix, x: x, y: y, w: w, h: h)
        let data = Data(bytes: buf.contents(), count: W * H * 4)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: W * 4,
                       space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

@Observable @MainActor
final class AppModel {
    // video
    var source: (any MediaSource)?

    /// Window title: the open file (for a burst, the image being viewed).
    var windowTitle: String {
        guard let src = source else { return "Denoise" }
        if let still = src as? StillSource, still.urls.count > 1 {
            let i = max(0, min(frameIndex, still.urls.count - 1))
            return "\(still.urls[i].lastPathComponent) (\(i + 1) of \(still.urls.count))"
        }
        return src.url.lastPathComponent
    }

    /// Camera and ISO under the title.
    var windowSubtitle: String {
        guard let c = source?.capture else { return "" }
        var parts: [String] = []
        if let cam = c.camera { parts.append(cam) }
        if let iso = c.iso { parts.append("ISO \(iso)") }
        return parts.joined(separator: " · ")
    }
    var frameIndex = 0 {
        didSet {
            // the filtered preview belongs to one frame: drop it as soon as the playhead moves
            // (scrub, step, in/out handle drag) so it never covers a different frame.
            // During playback it stays until the next one is ready, to avoid flashing.
            if frameIndex != oldValue && !playing { previewImage = nil; previewImageRect = nil }
        }
    }
    var frame: YCbCrFrame?
    var frameImage: CGImage?
    var thumbnails: [CGImage] = []

    // UI state
    var mode: Mode = .profile { didSet { if mode == .preview { ensurePreviewRect(); schedulePreview() } } }
    var status: String = ""
    var errorMessage: String?

    // profiling
    var selection: CGRect?
    var analysis: RegionAnalysis?
    var assistImages: [CGImage] = []
    var assistSelection: CGRect?      // selection rect inside the assist images (normalized 0..1)
    var profile: NoiseProfile? { didSet { if profile != nil { schedulePreview() } } }
    var fitBrightness = true
    /// Preset library (every Build adds one) and the preset the current profile came from.
    let presets = PresetStore()
    var activePresetID: UUID?
    var profileBusy = false

    // filter / preview
    var settings = FilterSettings() { didSet { if settings != oldValue { schedulePreview() } } }
    var previewRect: CGRect?
    var previewImage: CGImage?
    var previewImageRect: CGRect?
    var previewBusy = false
    var previewTime: Double?
    var filterOn = true
    var playing = false

    // Neural Detail (stills): AI detail layer per image, generated on request, blended in with `neuralAmount`
    @ObservationIgnored var neuralLayers: [Int: Plane] = [:]
    /// Images that have a neural layer (observable mirror of `neuralLayers`).
    var neuralReady: Set<Int> = []
    var neuralEnabled = true { didSet { if neuralEnabled != oldValue { schedulePreview() } } }
    /// Export: bake the neural detail into the output, or write it as its own layer file.
    var neuralSeparate = false
    /// Colour space of the separate layer = that of the Photoshop document (remembered).
    var layerSpace: StillExporter.LayerSpace = StillExporter.LayerSpace(rawValue: UserDefaults.standard.string(forKey: "layerSpace") ?? "") ?? .sRGB {
        didSet { UserDefaults.standard.set(layerSpace.rawValue, forKey: "layerSpace") }
    }
    var neuralAmount: Float = 1 { didSet { if neuralAmount != oldValue { schedulePreview() } } }
    var neuralBusy = false
    var neuralProgress: Double = 0
    var neuralStatus = ""
    @ObservationIgnored private let neuralToken = Latest()
    var neuralInstalled = NeuralDetail.isInstalled
    // model setup (download / install from a file)
    var modelSheet = false
    var modelBusy = false
    /// Download / install progress 0...1; nil while a step without progress runs.
    var modelProgress: Double?
    var modelStatus = ""
    /// The build can be cancelled until it installs; installing from a file cannot.
    var modelCancellable = false
    @ObservationIgnored private var modelBuilder: NeuralModelBuilder?
    @ObservationIgnored private let modelToken = Latest()
    /// Blend amount actually applied to image `i` (0 when off or not generated).
    func neuralBlend(for i: Int) -> (Plane, Float)? {
        guard neuralEnabled, neuralAmount > 0.001, let n = neuralLayers[i] else { return nil }
        return (n, neuralAmount)
    }

    // export range (frame indices, inclusive); nil = clip start / end
    var inPoint: Int?
    var outPoint: Int?
    /// Viewer-only brightness boost in stops (0 = off). Never affects analysis, profile or render.
    var viewBrightness: Double = 0
    /// Current viewer zoom (nil = fit), for the zoom controls.
    var zoomFactor: CGFloat?

    // export
    var exportCodec: OutputCodec = .proRes422HQ
    /// RAW stills: denoise the sensor data before demosaicing (remembered).
    var rawDataMode: Bool = UserDefaults.standard.object(forKey: "rawDataMode") as? Bool ?? true
    /// Output of RAW-data stills.
    var stillFormat: StillExporter.Format = .dng
    /// TPDF dither when writing 10-bit (export only).
    var exportDither = false
    var exporting = false
    var exportProgress: Double = 0
    var exportStatus = ""
    @ObservationIgnored private var exportCancel: (() -> Void)?

    @ObservationIgnored weak var canvas: CanvasView?
    var analysisPending = false
    /// width/height of one Profile Assist panel (set by the view)
    @ObservationIgnored var assistAspect: Double = 2.7

    // separate queues so profile building never waits behind decoding/analysis
    @ObservationIgnored private let decodeQ = DispatchQueue(label: "decode", qos: .userInitiated)
    @ObservationIgnored private let analysisQ = DispatchQueue(label: "analysis", qos: .userInitiated)
    @ObservationIgnored private let work = DispatchQueue(label: "profile", qos: .userInitiated)
    @ObservationIgnored private let renderer = PreviewRenderer()
    @ObservationIgnored private let frameToken = Latest()
    @ObservationIgnored private let scrubToken = Latest()
    @ObservationIgnored private let analysisToken = Latest()
    @ObservationIgnored private var scrubGenerator: AVAssetImageGenerator?
    @ObservationIgnored private var scrubExactTask: Task<Void, Never>?

    // MARK: - Opening

    func openPanel() {
        let p = NSOpenPanel()
        p.allowedContentTypes = [.movie, .video, .quickTimeMovie, .mpeg4Movie, .image, .rawImage]
        p.allowsMultipleSelection = true
        p.message = "Choose a video, a still image (RAW, TIFF, JPEG, HEIC), or several images of a burst"
        if p.runModal() == .OK, !p.urls.isEmpty { open(urls: p.urls) }
    }

    func open(url: URL) { open(urls: [url]) }

    func open(urls: [URL]) {
        guard let url = urls.first else { return }
        status = urls.count > 1 ? "Opening \(urls.count) images…" : "Opening \(url.lastPathComponent)…"
        Task {
            do {
                let src = try await MediaOpener.open(urls, rawData: self.rawDataMode)
                self.source = src
                self.selection = nil
                self.analysis = nil
                self.assistImages = []
                self.profile = nil
                self.activePresetID = nil
                self.previewRect = nil
                self.previewImage = nil
                self.inPoint = nil
                self.outPoint = nil
                self.scrubGenerator = nil
                self.mode = .profile
                self.renderer.reset()
                self.cancelNeural()
                self.neuralLayers = [:]
                self.neuralReady = []
                self.neuralStatus = ""
                if let still = src as? StillSource, still.rawData, let p = still.rawProfile {
                    self.profile = p   // sensor noise model: ready to preview straight away
                }
                if src.isStill {
                    self.status = "\(src.width)×\(src.height) · " + (src.frameCount > 1 ? "\(src.frameCount) images (burst)" : "still image")
                    self.loadFrame(0)
                } else {
                    self.status = "\(src.width)×\(src.height) · \(String(format: "%.3g", src.fps)) fps · \(src.frameCount) frames"
                    self.loadFrame(min(src.frameCount / 3, src.frameCount - 1))
                }
                self.makeThumbnails(src)
            } catch {
                self.errorMessage = error.localizedDescription
                self.status = ""
            }
        }
    }

    func setRawDataMode(_ on: Bool) {
        rawDataMode = on
        UserDefaults.standard.set(on, forKey: "rawDataMode")
        if let still = source as? StillSource, still.isRAW, still.rawData != on {
            let i = frameIndex
            open(urls: still.urls)
            if i > 0 { DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { self.loadFrame(i) } }
        }
    }

    nonisolated static func thumbnail(_ u: URL) -> CGImage? {
        guard let s = CGImageSourceCreateWithURL(u as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                     kCGImageSourceCreateThumbnailWithTransform: true,
                                     kCGImageSourceThumbnailMaxPixelSize: 240]
        return CGImageSourceCreateThumbnailAtIndex(s, 0, opts as CFDictionary)
    }

    private func makeThumbnails(_ src: any MediaSource) {
        thumbnails = []
        if let still = src as? StillSource {
            // embedded previews: instant, even for RAW
            let all = still.urls
            let urls: [URL] = all.count <= 12 ? all : (0..<12).map { all[$0 * (all.count - 1) / 11] }
            Task.detached {
                let imgs: [CGImage] = urls.compactMap(Self.thumbnail)
                await MainActor.run { self.thumbnails = imgs }
            }
            return
        }
        guard let video = src as? VideoSource else { return }
        let gen = AVAssetImageGenerator(asset: video.asset)
        gen.maximumSize = CGSize(width: 160, height: 90)
        gen.appliesPreferredTrackTransform = false
        let n = 12
        let last = Double(video.frameCount - 1)
        let times: [CMTime] = (0..<n).map { k in video.time(ofFrame: Int(Double(k) / Double(n - 1) * last)) }
        Task.detached {
            var imgs: [CGImage] = []
            for t in times {
                if let r = try? await gen.image(at: t) { imgs.append(r.image) }
            }
            let result = imgs
            await MainActor.run { self.thumbnails = result }
        }
    }

    // MARK: - Frames

    func loadFrame(_ i: Int) {
        guard let src = source else { return }
        let idx = max(0, min(src.frameCount - 1, i))
        frameIndex = idx
        let gen = frameToken.next()
        let token = frameToken
        decodeQ.async {
            guard token.isCurrent(gen) else { return }   // a newer frame was requested meanwhile
            do {
                let f = try src.frame(idx)
                guard token.isCurrent(gen) else { return }
                let img = PreviewRenderer.cgImage(f, matrix: src.matrix, space: src.displaySpace)
                DispatchQueue.main.async {
                    guard token.isCurrent(gen) else { return }
                    self.frame = f
                    self.frameImage = img
                    if self.mode == .profile, let s = self.selection { self.analyze(s) }
                    if self.mode == .preview { self.schedulePreview() }
                }
            } catch {
                DispatchQueue.main.async { self.errorMessage = error.localizedDescription }
            }
        }
    }

    func step(_ d: Int) { loadFrame(frameIndex + d) }

    // MARK: - In / out points

    func setIn() {
        inPoint = frameIndex
        if let o = outPoint, o < frameIndex { outPoint = nil }
    }

    func setOut() {
        outPoint = frameIndex
        if let i = inPoint, i > frameIndex { inPoint = nil }
    }

    func clearRange() { inPoint = nil; outPoint = nil }

    /// Timeline handle drags. A handle at the clip end is stored as nil (= open end).
    func dragIn(to f: Int) {
        guard let src = source else { return }
        let hi = outPoint ?? src.frameCount - 1
        let v = max(0, min(f, hi))
        inPoint = v == 0 ? nil : v
        scrub(to: v)
    }

    func dragOut(to f: Int) {
        guard let src = source else { return }
        let lo = inPoint ?? 0
        let v = min(src.frameCount - 1, max(f, lo))
        outPoint = v == src.frameCount - 1 ? nil : v
        scrub(to: v)
    }

    func moveRange(from start: ClosedRange<Int>, by d: Int) {
        guard let src = source else { return }
        let len = start.upperBound - start.lowerBound
        let lo = max(0, min(start.lowerBound + d, src.frameCount - 1 - len))
        inPoint = lo
        outPoint = lo + len
        scrub(to: lo)
    }

    /// Frames that will be rendered.
    var exportRange: ClosedRange<Int>? {
        guard let src = source else { return nil }
        let lo = max(0, inPoint ?? 0), hi = min(src.frameCount - 1, outPoint ?? src.frameCount - 1)
        return lo <= hi ? lo...hi : nil
    }

    var hasCustomRange: Bool { inPoint != nil || outPoint != nil }

    func frameTimecode(_ i: Int) -> String {
        guard let src = source else { return "--" }
        let fps = Int(src.fps.rounded())
        let s = Int(Double(i) / src.fps)
        let f = max(0, i - Int(Double(s) * src.fps))
        return String(format: "%02d:%02d:%02d:%02d", s / 3600, (s / 60) % 60, s % 60, min(f, max(fps - 1, 0)))
    }

    /// Live scrubbing: instant approximate frame (nearest keyframe, reduced size), exact frame once the scrub pauses.
    func scrub(to i: Int) {
        guard let src = source else { return }
        let idx = max(0, min(src.frameCount - 1, i))
        guard idx != frameIndex else { return }
        guard let video = src as? VideoSource else { loadFrame(idx); return }   // stills: decode the image directly
        frameIndex = idx
        frameToken.invalidate()
        if scrubGenerator == nil {
            let g = AVAssetImageGenerator(asset: video.asset)
            g.maximumSize = CGSize(width: 1280, height: 1280)
            g.appliesPreferredTrackTransform = false
            g.requestedTimeToleranceBefore = CMTime(seconds: 0.5, preferredTimescale: 600)
            g.requestedTimeToleranceAfter = CMTime(seconds: 0.5, preferredTimescale: 600)
            // keep HLG/PQ instead of tone-mapping to SDR, so scrub frames match the exact frames
            if #available(macOS 15, *) { g.dynamicRangePolicy = .matchSource }
            scrubGenerator = g
        }
        let g = scrubGenerator!
        let gen = scrubToken.next()
        let token = scrubToken
        let t = video.time(ofFrame: idx)
        let size = CGSize(width: src.width, height: src.height)
        let space = src.displaySpace
        Task.detached {
            guard token.isCurrent(gen), let r = try? await g.image(at: t) else { return }
            // scale up to frame size so overlays keep their pixel coordinates
            let img = Self.scaled(r.image, to: size, space: space)
            await MainActor.run { if token.isCurrent(gen) { self.frameImage = img } }
        }
        scrubExactTask?.cancel()
        scrubExactTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 150_000_000)
            if Task.isCancelled { return }
            self?.loadFrame(idx)
        }
    }

    func scrubEnded() {
        scrubExactTask?.cancel()
        scrubToken.invalidate()
        loadFrame(frameIndex)
    }

    /// Brings a generator frame into the colour space of the exact frames, at frame size.
    /// For Rec.709 sources the generator returns the same Y'CbCr->RGB values as our decode but tagged
    /// CoreMedia709, which macOS renders with a different tone curve than ITU-R 709: re-tag without
    /// converting. Other spaces (HLG/PQ/BT.2020, from dynamicRangePolicy = .matchSource) are colour-managed.
    nonisolated private static func scaled(_ img: CGImage, to size: CGSize, space: CGColorSpace) -> CGImage? {
        let isCM709 = (img.colorSpace?.name as String?) == "kCGColorSpaceCoreMedia709"
        let src = isCM709 ? (img.copy(colorSpace: space) ?? img) : img
        if src.width == Int(size.width) && src.height == Int(size.height) && src.colorSpace?.name == space.name { return src }
        guard let ctx = CGContext(data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8, bytesPerRow: 0,
                                  space: space, bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else { return src }
        ctx.interpolationQuality = .medium
        ctx.draw(src, in: CGRect(origin: .zero, size: size))
        return ctx.makeImage()
    }

    func handleKey(_ key: String) -> Bool {
        switch key {
        case "+", "=": canvas?.zoomStep(1); return true
        case "-", "_": canvas?.zoomStep(-1); return true
        case "0": canvas?.zoom = nil; return true
        case "left": step(-1); return true
        case "right": step(1); return true
        case "f", "F":
            if mode == .preview { filterOn.toggle() }
            return true
        case "i", "I", "o", "O", "x", "X":
            guard source?.isStill != true else { return true }      // no in/out points for photos
            switch key.lowercased() { case "i": setIn(); case "o": setOut(); default: clearRange() }
            return true
        case "space":
            if mode == .preview && source?.isStill != true { togglePlay() }
            return true
        default: return false
        }
    }

    // MARK: - Profiling

    /// While the rectangle is being dragged nothing is analysed or shown; the area is analysed on release.
    var selectionDragging = false

    func selectionChanged(_ r: CGRect, final: Bool) {
        selection = r
        selectionDragging = !final
        if final {
            analyze(r)
        } else {
            _ = analysisToken.next()      // drop results of an earlier selection
            analysisPending = false
        }
    }

    private func analyze(_ r: CGRect) {
        guard let f = frame, let src = source else { return }
        let gen = analysisToken.next()
        let token = analysisToken
        analysisPending = true
        let rect = RegionRect(x: Int(r.minX), y: Int(r.minY), w: Int(r.width), h: Int(r.height))
        let matrix = src.matrix
        let aspect = assistAspect
        analysisQ.async {
            guard token.isCurrent(gen) else { return }   // superseded by a newer drag position
            let a = ProfileBuilder.analyze(frame: f, rect: rect, matrix: matrix)
            guard token.isCurrent(gen) else { return }
            // profile assist: contrast-enhanced detail around the selection
            var imgs: [CGImage] = []
            var sel: CGRect? = nil
            if a.isUsable {
                // area around the selection, shaped like the assist panels
                let A = max(0.3, aspect)
                let mw = Double(rect.w) + max(Double(rect.w) * 0.5, 64), mh = Double(rect.h) + max(Double(rect.h) * 0.5, 48)
                var awD = max(mw, mh * A), ahD = awD / A
                if ahD < mh { ahD = mh; awD = ahD * A }
                let aw = min(f.w, Int(awD)), ah = min(f.h, Int(ahD))
                let cx = rect.x + rect.w / 2, cy = rect.y + rect.h / 2
                let ax = max(0, min(f.w - aw, cx - aw / 2)), ay = max(0, min(f.h - ah, cy - ah / 2))
                let area = RegionRect(x: ax, y: ay, w: aw, h: ah)
                for p in [0, 2, 1] {   // Y, Cr, Cb like the reference layout
                    let s = a.sigma8[p] / 255
                    let (px, w, h) = ProfileBuilder.assistImage(frame: f, plane: p, area: area, sigma: max(s, 0.3 / 255))
                    if let img = Self.grayImage(px, w: w, h: h, tint: p) { imgs.append(img) }
                }
                sel = CGRect(x: Double(rect.x - ax) / Double(aw), y: Double(rect.y - ay) / Double(ah),
                             width: Double(rect.w) / Double(aw), height: Double(rect.h) / Double(ah))
            }
            DispatchQueue.main.async {
                guard token.isCurrent(gen) else { return }
                self.analysisPending = false
                self.analysis = a
                if a.isUsable || a.rect.w < 16 || a.rect.h < 16 {
                    self.assistImages = imgs
                    self.assistSelection = sel
                }
            }
        }
    }

    private static func grayImage(_ px: [UInt8], w: Int, h: Int, tint: Int) -> CGImage? {
        // tint: 0 = gray (Y), 1 = bluish (Cb), 2 = reddish (Cr)
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        let t: (Float, Float, Float) = tint == 0 ? (1, 1, 1) : (tint == 2 ? (1.0, 0.78, 0.8) : (0.78, 0.8, 1.0))
        for i in 0..<(w * h) {
            let v = Float(px[i])
            rgba[i * 4] = UInt8(v * t.0)
            rgba[i * 4 + 1] = UInt8(v * t.1)
            rgba[i * 4 + 2] = UInt8(v * t.2)
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                       space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    func autoProfile() {
        guard let f = frame, let src = source else { return }
        if (src as? StillSource)?.rawData == true { return }   // profile comes from the sensor noise model
        profileBusy = true
        status = "Auto Profile: searching for a uniform area…"
        work.async {
            let r = ProfileBuilder.autoFindRegion(frame: f, matrix: src.matrix)
            DispatchQueue.main.async {
                self.profileBusy = false
                guard let r else {
                    self.errorMessage = "No suitable featureless area was found in this frame. Try another frame or select an area manually."
                    self.status = ""
                    return
                }
                let cr = CGRect(x: r.x, y: r.y, width: r.w, height: r.h)
                self.selection = cr
                self.analyze(cr)
                self.buildProfile()
            }
        }
    }

    func buildProfile() {
        guard let f = frame, let src = source, let sel = selection else { return }
        if (src as? StillSource)?.rawData == true { return }   // profile comes from the sensor noise model
        let rect = RegionRect(x: Int(sel.minX), y: Int(sel.minY), w: Int(sel.width), h: Int(sel.height))
        let idx = frameIndex
        let fit = fitBrightness
        profileBusy = true
        status = fit ? "Building profile and analyzing brightness dependency…" : "Building profile…"
        work.async {
            let a = ProfileBuilder.analyze(frame: f, rect: rect, matrix: src.matrix)
            guard a.isUsable else {
                DispatchQueue.main.async {
                    self.profileBusy = false
                    self.errorMessage = "The selected area is too small. Select at least 64×64 pixels."
                    self.status = ""
                }
                return
            }
            var gf: [YCbCrFrame]? = nil
            if fit {
                let ids = Set([idx, max(0, idx - 12), min(src.frameCount - 1, idx + 12)]).sorted()
                gf = ids.compactMap { try? src.frame($0) }
            }
            let file = src.url.deletingPathExtension().lastPathComponent
            var p = ProfileBuilder.makeProfile(analysis: a, frame: f, gainFrames: gf, frameIndex: idx, name: file)
            p.created = Date()
            p.capture = src.capture
            p.name = PresetStore.autoName(src.capture, fallback: file, date: p.created)
            DispatchQueue.main.async {
                self.profileBusy = false
                self.analysis = a
                let preset = self.presets.add(p, name: p.name, sourceFile: src.url.lastPathComponent)
                self.activePresetID = preset.id
                self.profile = preset.profile
                self.status = String(format: "Profile ready · noise Y %.2f  Cb %.2f  Cr %.2f", a.sigma8[0], a.sigma8[1], a.sigma8[2])
            }
        }
    }

    func saveProfile() {
        guard let p = profile else { return }
        exportPreset(p, defaultName: Self.exportName(presets.preset(activePresetID)?.name ?? p.name, p.capture))
    }

    /// "[camera] - ISO [iso]", unless the preset was renamed by the user.
    static func exportName(_ name: String, _ c: CaptureInfo?) -> String {
        let base = PresetStore.baseName(c, fallback: name)
        return name.hasPrefix(base) ? base : name
    }

    /// Saves a profile as JSON. The file name defaults to "[camera] - ISO [iso]".
    func exportPreset(_ profile: NoiseProfile, defaultName: String) {
        var p = profile
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.json]
        panel.nameFieldStringValue = "\(defaultName.replacingOccurrences(of: "/", with: "-")).nprofile.json"
        if panel.runModal() == .OK, let url = panel.url {
            p.name = url.lastPathComponent.replacingOccurrences(of: ".nprofile.json", with: "").replacingOccurrences(of: ".json", with: "")
            do {
                let enc = JSONEncoder()
                enc.outputFormatting = [.prettyPrinted, .sortedKeys]
                enc.dateEncodingStrategy = .iso8601
                try enc.encode(p).write(to: url)
            } catch { errorMessage = error.localizedDescription }
        }
    }

    func loadProfile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        if panel.runModal() == .OK, let url = panel.url {
            do {
                let dec = JSONDecoder()
                dec.dateDecodingStrategy = .iso8601
                let p = try dec.decode(NoiseProfile.self, from: Data(contentsOf: url))
                let preset = presets.add(p, name: p.name, sourceFile: url.lastPathComponent)
                loadPreset(preset)
            } catch { errorMessage = "Cannot load profile: \(error.localizedDescription)" }
        }
    }

    /// Makes a preset the current profile.
    func loadPreset(_ preset: Preset) {
        if let f = frame, f.csx != preset.profile.csx || f.csy != preset.profile.csy {
            errorMessage = "Note: this preset was built for a different chroma format; results may be less accurate."
        }
        activePresetID = preset.id
        profile = preset.profile
        status = "Preset: \(preset.name)"
    }

    func deletePreset(_ id: UUID) {
        presets.remove(id)
        if activePresetID == id { activePresetID = nil }   // the current profile itself stays loaded
    }

    /// Estimates a profile for the open clip's ISO by blending measured presets of the same camera at
    /// neighbouring ISOs, saves it as a preset and uses it.
    func estimatePresetForClip() {
        guard let src = source, let iso = src.capture.iso else { return }
        do {
            var p = try ProfileBlend.estimate(iso: iso, from: presets.blendCandidates(for: src.capture).map(\.profile))
            // keep the clip's own resolution/fps/codec description
            var c = src.capture
            c.shutter = nil; c.aperture = nil; c.focalLength = nil; c.lens = nil; c.recorded = nil
            p.capture = c
            let from = (p.estimatedFrom ?? []).map(String.init).joined(separator: " + ")
            let name = PresetStore.baseName(c, fallback: "Estimated") + " (est. from \(from)) - " + PresetStore.dateText(p.created)
            let preset = presets.add(p, name: name, sourceFile: nil)
            loadPreset(preset)
            status = "Estimated ISO \(iso) from ISO \(from). Building a profile from this clip is more accurate."
        } catch { errorMessage = "\(error)" }
    }

    /// The best preset for the open clip (same camera, ISO and gamma), if any.
    var matchingPresets: [Preset] { presets.matches(for: source?.capture) }

    // MARK: - Preview

    func ensurePreviewRect() {
        guard previewRect == nil, let src = source else { return }
        let w = min(src.width, max(256, src.width / 2)), h = min(src.height, max(160, src.height / 2))
        previewRect = CGRect(x: (src.width - w) / 2 / 2 * 2, y: (src.height - h) / 2 / 2 * 2, width: w, height: h)
    }

    func previewRectChanged(_ r: CGRect, final: Bool) {
        previewRect = r
        if final { schedulePreview() }
    }

    func fullFramePreview() {
        guard let src = source else { return }
        previewRect = CGRect(x: 0, y: 0, width: src.width, height: src.height)
        schedulePreview()
    }

    func schedulePreview() {
        guard mode == .preview, let src = source, let p = profile, let r = previewRect, r.width >= 16, r.height >= 16 else { return }
        let rect = RegionRect(x: Int(r.minX) / 2 * 2, y: Int(r.minY) / 2 * 2, w: Int(r.width) / 2 * 2, h: Int(r.height) / 2 * 2)
        previewBusy = true
        let t = frameIndex
        let nb = neuralBlend(for: t)
        renderer.request(source: src, frame: t, rect: rect, profile: p, settings: settings, neural: nb?.0, neuralAmount: nb?.1 ?? 0) { img, rr, dt, err in
            DispatchQueue.main.async {
                if let err { self.errorMessage = err; self.previewBusy = false; self.playing = false; return }
                guard let img, t == self.frameIndex else { return }
                self.previewImage = img
                self.previewImageRect = rr
                self.previewTime = dt
                self.previewBusy = false
                if self.playing {
                    if self.frameIndex < src.frameCount - 1 { self.loadFrame(self.frameIndex + 1) } else { self.playing = false }
                }
            }
        }
    }

    func togglePlay() {
        playing.toggle()
        if playing { step(1) }
    }

    // MARK: - Scripted demo (for automated UI checks): "x,y,w,h[;preview]" or "auto[;preview]"

    func runDemo(_ spec: String) {
        Task {
            while frame == nil { try? await Task.sleep(nanoseconds: 100_000_000) }
            let parts = spec.split(separator: ";").map(String.init)
            if parts[0] == "auto" { autoProfile() } else {
                let v = parts[0].split(separator: ",").compactMap { Double($0) }
                if v.count == 4 { selectionChanged(CGRect(x: v[0], y: v[1], width: v[2], height: v[3]), final: true) }
            }
            if parts.contains("build") || parts.contains("preview") {
                try? await Task.sleep(nanoseconds: 800_000_000)
                if parts[0] != "auto" { buildProfile() }
                while profile == nil { try? await Task.sleep(nanoseconds: 100_000_000) }
                if parts.contains("preview") { mode = .preview }
                // test hook: "set=lumaAmount:0,sharpen:1" applied 6 s after the preview starts
                if parts.contains("zoom100") { canvas?.setZoom(1) }
                // test hook: generate Neural Detail for the current image, then report what the preview did
                if parts.contains("neural") {
                    try? await Task.sleep(nanoseconds: 2_000_000_000)
                    generateNeural()
                    while neuralBusy { try? await Task.sleep(nanoseconds: 500_000_000) }
                    try? await Task.sleep(nanoseconds: 3_000_000_000)
                    print("demo neural: ready=\(neuralReady.contains(frameIndex)) status=\(neuralStatus) error=\(errorMessage ?? "-") preview=\(previewImage != nil) \(String(format: "%.0f ms", (previewTime ?? 0) * 1000))")
                    fflush(stdout)
                }
                if let set = parts.first(where: { $0.hasPrefix("set=") }) {
                    try? await Task.sleep(nanoseconds: 20_000_000_000)
                    for kv in set.dropFirst(4).split(separator: ",") {
                        let a = kv.split(separator: ":"); guard a.count == 2, let v = Float(a[1]) else { continue }
                        switch a[0] {
                        case "lumaAmount": settings.lumaAmount = v
                        case "chromaAmount": settings.chromaAmount = v
                        case "sharpen": settings.sharpen = v
                        case "detail": settings.detail = v
                        default: break
                        }
                    }
                }
            }
        }
    }

    // MARK: - Neural Detail

    /// Generates the neural detail layer of the current image (full resolution, from the current settings).
    func generateNeural() {
        guard let still = source as? StillSource, let p = profile, !neuralBusy else { return }
        let t = frameIndex
        let settings = self.settings
        let gen = neuralToken.next()
        let token = neuralToken
        neuralBusy = true
        neuralProgress = 0
        neuralStatus = "Denoising the full image…"
        Thread.detachNewThread {
            do {
                let den = try StillExporter.denoised(source: still, index: t, profile: p, settings: settings)
                guard token.isCurrent(gen) else { return }
                DispatchQueue.main.async { if token.isCurrent(gen) { self.neuralStatus = "Loading the model…" } }
                let layer = try NeuralDetail.generate(den: den, matrix: still.matrix, space: still.workingSpace) { pr in
                    let per = pr.seconds / Double(pr.done)
                    DispatchQueue.main.async {
                        guard token.isCurrent(gen) else { return }
                        self.neuralProgress = Double(pr.done) / Double(pr.total)
                        self.neuralStatus = "Tile \(pr.done) of \(pr.total) · \(Self.duration(per * Double(pr.total - pr.done))) left"
                    }
                    return token.isCurrent(gen)
                }
                DispatchQueue.main.async {
                    guard token.isCurrent(gen) else { return }
                    self.neuralBusy = false
                    guard let layer else { self.neuralStatus = ""; return }
                    self.neuralLayers[t] = layer
                    self.neuralReady.insert(t)
                    self.neuralEnabled = true
                    self.neuralStatus = "Generated for \(still.urls[t].lastPathComponent)"
                    self.schedulePreview()
                }
            } catch {
                DispatchQueue.main.async {
                    guard token.isCurrent(gen) else { return }
                    self.neuralBusy = false
                    self.neuralStatus = ""
                    self.errorMessage = error.localizedDescription
                }
            }
        }
    }

    func cancelNeural() {
        neuralToken.invalidate()
        neuralBusy = false
        neuralStatus = ""
    }

    // MARK: - Model setup

    /// Builds the model here from HYPIR's own published weights (see `NeuralModelBuilder`) and installs it.
    func buildModel() {
        guard !modelBusy else { return }
        guard let (script, req) = NeuralModelBuilder.findScripts() else {
            modelStatus = "The model builder (convert_hypir.py) is missing from the app."
            return
        }
        if let free = NeuralModelInstaller.freeBytes(at: NeuralModelBuilder.workFolder), free < NeuralModelBuilder.requiredFreeBytes {
            modelStatus = "Not enough free disk space: building the model needs about \(Self.gb(NeuralModelBuilder.requiredFreeBytes)) for a while (\(Self.gb(free)) free)."
            return
        }
        let gen = modelToken.next()
        let token = modelToken
        modelBusy = true
        modelCancellable = true
        modelProgress = nil
        modelStatus = "Starting…"
        let b = NeuralModelBuilder(script: script, requirements: req) { st in
            DispatchQueue.main.async {
                guard token.isCurrent(gen) else { return }
                self.modelStatus = st.text
                self.modelProgress = st.progress
                if st.text.hasPrefix("Step 4") { self.modelCancellable = false }
            }
        }
        modelBuilder = b
        Thread.detachNewThread {
            var failure: Error?
            do { try b.run() } catch { failure = error }
            DispatchQueue.main.async {
                guard token.isCurrent(gen) else { return }
                self.modelBuilder = nil
                self.finishModelSetup(failure)
            }
        }
    }

    private func finishModelSetup(_ failure: Error?) {
        modelBusy = false
        modelCancellable = false
        modelProgress = nil
        neuralInstalled = NeuralDetail.isInstalled
        if let failure {
            modelStatus = failure is CancellationError ? "" : failure.localizedDescription
        } else {
            modelStatus = ""
            if neuralInstalled { modelSheet = false }
        }
    }

    func chooseModelFile() {
        guard !modelBusy else { return }
        let p = NSOpenPanel()
        p.title = "Choose the Neural Detail model"
        p.message = "A converted model: HYPIR-SD2.mlpackage (from scripts/neural/convert_hypir.py), a .mlmodelc, or a .zip holding one"
        p.canChooseFiles = true
        p.canChooseDirectories = false
        p.treatsFilePackagesAsDirectories = false
        p.allowedContentTypes = []
        p.allowsOtherFileTypes = true
        guard p.runModal() == .OK, let url = p.url else { return }
        installModel(from: url, gen: modelToken.next())
    }

    private func installModel(from url: URL, gen: Int) {
        let token = modelToken
        modelBusy = true
        modelCancellable = false
        modelProgress = nil
        modelStatus = "Installing…"
        Thread.detachNewThread {
            var failure: Error?
            do {
                try NeuralModelInstaller.install(from: url) { s in
                    DispatchQueue.main.async { if token.isCurrent(gen) { self.modelStatus = s } }
                }
            } catch { failure = error }
            DispatchQueue.main.async { self.finishModelSetup(failure) }
        }
    }

    func cancelModelSetup() {
        guard modelCancellable, let b = modelBuilder else { return }
        modelCancellable = false
        modelStatus = "Cancelling…"
        b.cancel()   // run() then throws CancellationError, deletes its files and finishModelSetup clears the state
    }

    func removeModel() {
        cancelNeural()
        do { try NeuralModelInstaller.remove() } catch { modelStatus = error.localizedDescription }
        neuralInstalled = NeuralDetail.isInstalled
    }

    static func gb(_ b: Int64) -> String {
        let f = ByteCountFormatter()
        f.countStyle = .file
        return f.string(fromByteCount: b)
    }

    func discardNeural() {
        neuralLayers.removeValue(forKey: frameIndex)
        neuralReady.remove(frameIndex)
        neuralStatus = ""
        schedulePreview()
    }

    // MARK: - Export

    func exportPanel() {
        guard let src = source, profile != nil else { return }
        if let still = src as? StillSource { exportStillsPanel(still); return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.quickTimeMovie]
        var name = src.url.deletingPathExtension().lastPathComponent + "_denoised"
        if hasCustomRange, let r = exportRange { name += "_\(r.lowerBound)-\(r.upperBound)" }
        panel.nameFieldStringValue = name + ".mov"
        if panel.runModal() == .OK, let url = panel.url { startExport(to: url) }
    }

    /// Stills: one image -> choose the TIFF file; several -> choose a folder (`<name>_denoised.tif` each).
    func exportStillsPanel(_ still: StillSource) {
        let range = exportRange ?? 0...(still.frameCount - 1)
        let format: StillExporter.Format = still.rawData ? stillFormat : .tiff
        if range.count == 1 {
            let panel = NSSavePanel()
            panel.allowedContentTypes = [format == .dng ? UTType(filenameExtension: "dng") ?? .rawImage : .tiff]
            panel.nameFieldStringValue = StillExporter.outputURL(still, range.lowerBound, folder: URL(fileURLWithPath: "/"), format: format).lastPathComponent
            panel.directoryURL = still.urls[range.lowerBound].deletingLastPathComponent()
            if panel.runModal() == .OK, let url = panel.url { startStillExport(still, range: range, format: format) { _ in url } }
        } else {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.canCreateDirectories = true
            panel.prompt = "Render Here"
            panel.message = "Choose a folder for the \(range.count) denoised \(format == .dng ? "DNG" : "TIFF") files"
            panel.directoryURL = still.url.deletingLastPathComponent()
            if panel.runModal() == .OK, let dir = panel.url { startStillExport(still, range: range, format: format) { StillExporter.outputURL(still, $0, folder: dir, format: format) } }
        }
    }

    func startStillExport(_ still: StillSource, range: ClosedRange<Int>, format: StillExporter.Format = .tiff, output: @escaping @Sendable (Int) -> URL) {
        guard let p = profile else { return }
        exporting = true
        exportProgress = 0
        exportStatus = "Starting…"
        let ex = StillExporter()
        exportCancel = { ex.cancel() }
        let settings = self.settings
        let separate = neuralEnabled && neuralSeparate && neuralLayers.keys.contains(where: range.contains)
        if neuralEnabled {
            ex.neural = neuralLayers
            ex.neuralAmount = neuralAmount
            ex.neuralSeparate = neuralSeparate
            ex.layerSpace = layerSpace
        }
        Thread.detachNewThread {
            do {
                try ex.export(source: still, output: output, profile: p, settings: settings, format: format, frameRange: range) { pr in
                    DispatchQueue.main.async {
                        self.exportProgress = Double(pr.frame) / Double(pr.total)
                        let per = pr.seconds / Double(pr.frame)
                        self.exportStatus = String(format: "Image %d of %d · %.1f s per image · %@ left", pr.frame, pr.total, per, Self.duration(per * Double(pr.total - pr.frame)))
                    }
                }
                DispatchQueue.main.async {
                    self.exporting = false
                    var urls = range.map(output)
                    if separate {
                        urls += urls.map(StillExporter.detailLayerURL).filter { FileManager.default.fileExists(atPath: $0.path) }
                    }
                    self.status = range.count == 1 ? "Exported \(urls[0].lastPathComponent)" : "Exported \(range.count) images"
                    NSWorkspace.shared.activateFileViewerSelecting(urls)
                }
            } catch {
                DispatchQueue.main.async { self.exporting = false; self.errorMessage = error.localizedDescription }
            }
        }
    }

    func startExport(to url: URL) {
        guard let src = source as? VideoSource, let p = profile else { return }
        exporting = true
        exportProgress = 0
        exportStatus = "Starting…"
        let ex = VideoExporter()
        exportCancel = { ex.cancel() }
        let settings = self.settings, codec = exportCodec, dither = exportDither
        let range = exportRange
        Thread.detachNewThread {
            do {
                try ex.export(source: src, to: url, profile: p, settings: settings, codec: codec, frameRange: range, dither: dither) { pr in
                    DispatchQueue.main.async {
                        self.exportProgress = Double(pr.frame) / Double(pr.total)
                        let remain = Double(pr.total - pr.frame) / max(pr.fps, 0.01)
                        self.exportStatus = String(format: "Frame %d of %d · %.2f fps · %@ left", pr.frame, pr.total, pr.fps, Self.duration(remain))
                    }
                }
                DispatchQueue.main.async {
                    self.exporting = false
                    self.status = "Exported \(url.lastPathComponent)"
                    NSWorkspace.shared.activateFileViewerSelecting([url])
                }
            } catch {
                DispatchQueue.main.async {
                    self.exporting = false
                    self.errorMessage = error.localizedDescription
                }
            }
        }
    }

    func cancelExport() { exportCancel?(); exporting = false }

    static func duration(_ s: Double) -> String {
        let t = Int(s.rounded())
        return t >= 3600 ? String(format: "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60) : String(format: "%d:%02d", t / 60, t % 60)
    }

    var timecode: String {
        guard let src = source else { return "--:--:--" }
        if let still = src as? StillSource { return still.urls[min(frameIndex, still.frameCount - 1)].lastPathComponent }
        let s = Double(frameIndex) / src.fps
        let f = frameIndex - Int(floor(s)) * Int(src.fps.rounded())
        return String(format: "%02d:%02d:%02d:%02d", Int(s) / 3600, (Int(s) / 60) % 60, Int(s) % 60, max(0, f))
    }
}


