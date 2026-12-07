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

    func request(source: VideoSource, frame t: Int, rect: RegionRect, profile: NoiseProfile, settings: FilterSettings,
                 completion: @escaping @Sendable (CGImage?, CGRect, Double, String?) -> Void) {
        lock.lock(); generation += 1; let gen = generation; lock.unlock()
        queue.async { [self] in
            lock.lock(); let latest = generation; lock.unlock()
            guard gen == latest else { return }
            let t0 = Date()
            do {
                // crop with a margin so that the multi-scale / patch context is available
                let m = 48
                var x0 = max(0, rect.x - m), y0 = max(0, rect.y - m)
                x0 -= x0 % 2; y0 -= y0 % 2
                let x1 = min(source.width, rect.x + rect.w + m), y1 = min(source.height, rect.y + rect.h + m)
                let crop = RegionRect(x: x0, y: y0, w: max(64, x1 - x0), h: max(64, y1 - y0))
                let k = Key(crop: crop, profile: profile, settings: settings, url: source.url)
                if k != key || proc == nil {
                    let engine = DenoiseEngine(profile: profile, settings: settings)
                    proc = TemporalProcessor(engine: engine, frameCount: source.frameCount) { i in
                        try source.frame(i).crop(x: crop.x, y: crop.y, w: crop.w, h: crop.h)
                    }
                    key = k
                }
                let out = try proc!.output(t)
                lock.lock(); let still = generation == gen; lock.unlock()
                let img = still ? Self.cgImage(out, matrix: source.matrix, space: source.displaySpace, x: rect.x - crop.x, y: rect.y - crop.y, w: rect.w, h: rect.h) : nil
                let r = CGRect(x: rect.x, y: rect.y, width: rect.w, height: rect.h)
                completion(img, r, Date().timeIntervalSince(t0), nil)
            } catch {
                completion(nil, .zero, 0, error.localizedDescription)
            }
        }
    }

    func reset() { queue.async { self.proc = nil; self.key = nil } }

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
    var source: VideoSource?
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

    // export range (frame indices, inclusive); nil = clip start / end
    var inPoint: Int?
    var outPoint: Int?
    /// Viewer-only brightness boost in stops (0 = off). Never affects analysis, profile or render.
    var viewBrightness: Double = 0
    /// Current viewer zoom (nil = fit), for the zoom controls.
    var zoomFactor: CGFloat?

    // export
    var exportCodec: OutputCodec = .proRes422HQ
    /// TPDF dither when writing 10-bit (export only).
    var exportDither = false
    var exporting = false
    var exportProgress: Double = 0
    var exportStatus = ""
    private var exporter: VideoExporter?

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
        p.allowedContentTypes = [.movie, .video, .quickTimeMovie, .mpeg4Movie]
        p.allowsMultipleSelection = false
        if p.runModal() == .OK, let url = p.url { open(url: url) }
    }

    func open(url: URL) {
        status = "Opening \(url.lastPathComponent)…"
        Task {
            do {
                let src = try await VideoSource(url: url)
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
                self.mode = .profile
                self.renderer.reset()
                self.status = "\(src.width)×\(src.height) · \(String(format: "%.3g", src.fps)) fps · \(src.frameCount) frames"
                self.loadFrame(min(src.frameCount / 3, src.frameCount - 1))
                self.makeThumbnails(src)
            } catch {
                self.errorMessage = error.localizedDescription
                self.status = ""
            }
        }
    }

    private func makeThumbnails(_ src: VideoSource) {
        thumbnails = []
        let gen = AVAssetImageGenerator(asset: src.asset)
        gen.maximumSize = CGSize(width: 160, height: 90)
        gen.appliesPreferredTrackTransform = false
        let n = 12
        let times = (0..<n).map { src.time(ofFrame: Int(Double($0) / Double(n - 1) * Double(src.frameCount - 1))) }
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
        frameIndex = idx
        frameToken.invalidate()
        if scrubGenerator == nil {
            let g = AVAssetImageGenerator(asset: src.asset)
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
        let t = src.time(ofFrame: idx)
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
        case "i", "I": setIn(); return true
        case "o", "O": setOut(); return true
        case "x", "X": clearRange(); return true
        case "space":
            if mode == .preview { togglePlay() }
            return true
        default: return false
        }
    }

    // MARK: - Profiling

    func selectionChanged(_ r: CGRect, final: Bool) {
        selection = r
        analyze(r)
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
        renderer.request(source: src, frame: t, rect: rect, profile: p, settings: settings) { img, rr, dt, err in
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
            }
        }
    }

    // MARK: - Export

    func exportPanel() {
        guard let src = source, profile != nil else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.quickTimeMovie]
        var name = src.url.deletingPathExtension().lastPathComponent + "_denoised"
        if hasCustomRange, let r = exportRange { name += "_\(r.lowerBound)-\(r.upperBound)" }
        panel.nameFieldStringValue = name + ".mov"
        if panel.runModal() == .OK, let url = panel.url { startExport(to: url) }
    }

    func startExport(to url: URL) {
        guard let src = source, let p = profile else { return }
        exporting = true
        exportProgress = 0
        exportStatus = "Starting…"
        let ex = VideoExporter()
        exporter = ex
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

    func cancelExport() { exporter?.cancel(); exporting = false }

    static func duration(_ s: Double) -> String {
        let t = Int(s.rounded())
        return t >= 3600 ? String(format: "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60) : String(format: "%d:%02d", t / 60, t % 60)
    }

    var timecode: String {
        guard let src = source else { return "--:--:--" }
        let s = Double(frameIndex) / src.fps
        let f = frameIndex - Int(floor(s)) * Int(src.fps.rounded())
        return String(format: "%02d:%02d:%02d:%02d", Int(s) / 3600, (Int(s) / 60) % 60, Int(s) % 60, max(0, f))
    }
}


extension VideoSource {
    /// Colour space of the decoded RGB (Y'CbCr->RGB with the source matrix, still transfer-encoded),
    /// so macOS displays HLG/PQ/BT.2020 footage correctly in the viewer. Viewer only.
    var displaySpace: CGColorSpace {
        let tf = colorProperties[AVVideoTransferFunctionKey] as? String
        let prim = colorProperties[AVVideoColorPrimariesKey] as? String
        let name: CFString
        if tf == AVVideoTransferFunction_ITU_R_2100_HLG { name = CGColorSpace.itur_2100_HLG }
        else if tf == AVVideoTransferFunction_SMPTE_ST_2084_PQ { name = CGColorSpace.itur_2100_PQ }
        else if prim == AVVideoColorPrimaries_ITU_R_2020 || (prim == nil && matrix == .bt2020) { name = CGColorSpace.itur_2020 }
        else { name = CGColorSpace.itur_709 }
        return CGColorSpace(name: name) ?? CGColorSpaceCreateDeviceRGB()
    }
}
