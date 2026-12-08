import Foundation
import AVFoundation
import CoreVideo
import Metal

/// Converts between CVPixelBuffers (biplanar YCbCr, video range) and float frames.
public enum PixelConverter {
    public static func frame(from pb: CVPixelBuffer, gpu: GPU = .shared) throws -> YCbCrFrame {
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        let is16: Bool
        let csx: Int, csy: Int
        switch fmt {
        case kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange: is16 = true; csx = 2; csy = 1
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: is16 = true; csx = 2; csy = 2
        case kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange: is16 = true; csx = 1; csy = 1
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: is16 = false; csx = 2; csy = 2
        default: throw DenoiseError.video("Unsupported pixel format \(fmt)")
        }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let cw = CVPixelBufferGetWidthOfPlane(pb, 1), ch = CVPixelBufferGetHeightOfPlane(pb, 1)
        let ybpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0), cbpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        let ylen = ybpr * h, clen = cbpr * ch
        let ybuf = gpu.device.makeBuffer(bytes: CVPixelBufferGetBaseAddressOfPlane(pb, 0)!, length: ylen, options: .storageModeShared)!
        let cbuf = gpu.device.makeBuffer(bytes: CVPixelBufferGetBaseAddressOfPlane(pb, 1)!, length: clen, options: .storageModeShared)!
        let frame = YCbCrFrame(w: w, h: h, csx: csx, csy: csy, gpu: gpu)
        precondition(frame.planes[1].w == cw && frame.planes[1].h == ch)
        let bps = is16 ? 2 : 1
        var p: UnpackParams
        if is16 {
            p = UnpackParams(w: UInt32(w), h: UInt32(h), cw: UInt32(cw), ch: UInt32(ch),
                             yStride: UInt32(ybpr / bps), cStride: UInt32(cbpr / bps),
                             yOff: 64 * 64, yScale: 1.0 / (876 * 64), cOff: 512 * 64, cScale: 1.0 / (896 * 64))
        } else {
            p = UnpackParams(w: UInt32(w), h: UInt32(h), cw: UInt32(cw), ch: UInt32(ch),
                             yStride: UInt32(ybpr), cStride: UInt32(cbpr),
                             yOff: 16, yScale: 1.0 / 219, cOff: 128, cScale: 1.0 / 224)
        }
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(ybuf, offset: 0, index: 0)
        enc.setBuffer(cbuf, offset: 0, index: 1)
        for i in 0..<3 { enc.setBuffer(frame.planes[i].buffer, offset: 0, index: 2 + i) }
        enc.setBytes(&p, length: MemoryLayout<UnpackParams>.size, index: 5)
        gpu.dispatch2D(enc, is16 ? "unpack16" : "unpack8", w: w, h: h)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return frame
    }

    /// Writes a float frame into a 10-bit biplanar pixel buffer (any chroma layout).
    /// - Parameters:
    ///   - dither: TPDF dither (±1 code, triangular) before rounding to 10 bit. Turns the rounding of the
    ///     float result into fine, pattern-free noise instead of steps (banding) in smooth gradients.
    ///   - seed: changes the dither pattern (use the frame index).
    public static func write(_ frame: YCbCrFrame, to pb: CVPixelBuffer, gpu: GPU = .shared,
                             dither: Bool = false, seed: UInt32 = 0) throws {
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        guard [kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
               kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange].contains(fmt) else {
            throw DenoiseError.video("Unsupported output pixel format \(fmt)")
        }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let cw = CVPixelBufferGetWidthOfPlane(pb, 1), ch = CVPixelBufferGetHeightOfPlane(pb, 1)
        let ybpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 0), cbpr = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        let ybuf = gpu.buffer(bytes: ybpr * h), cbuf = gpu.buffer(bytes: cbpr * ch)
        let inC = frame.planes[1]
        var p = PackParams(w: UInt32(w), h: UInt32(h), cwOut: UInt32(cw), chOut: UInt32(ch),
                           yStride: UInt32(ybpr / 2), cStride: UInt32(cbpr / 2),
                           cwIn: UInt32(inC.w), chIn: UInt32(inC.h),
                           sx: Float(inC.w) / Float(cw), sy: Float(inC.h) / Float(ch),
                           yOff: 64 * 64, yScale: 1.0 / (876 * 64), cOff: 512 * 64, cScale: 1.0 / (896 * 64),
                           maxv: 65535, quant: 64, dither: dither ? 1 : 0, seed: seed)
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        for i in 0..<3 { enc.setBuffer(frame.planes[i].buffer, offset: 0, index: i) }
        enc.setBuffer(ybuf, offset: 0, index: 3)
        enc.setBuffer(cbuf, offset: 0, index: 4)
        enc.setBytes(&p, length: MemoryLayout<PackParams>.size, index: 5)
        gpu.dispatch2D(enc, "pack16", w: max(w, cw), h: max(h, ch))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        memcpy(CVPixelBufferGetBaseAddressOfPlane(pb, 0)!, ybuf.contents(), ybpr * h)
        memcpy(CVPixelBufferGetBaseAddressOfPlane(pb, 1)!, cbuf.contents(), cbpr * ch)
    }
}

/// Information about and random access into a video file.
public final class VideoSource: MediaSource, @unchecked Sendable {
    public let isStill = false
    public let url: URL
    public let asset: AVURLAsset
    public let track: AVAssetTrack
    public let width: Int
    public let height: Int
    public let fps: Double
    public let frameDuration: CMTime
    public let startTime: CMTime
    public let frameCount: Int
    public let matrix: ColorMatrix
    public let pixelFormat: OSType
    public let colorProperties: [String: Any]
    public let hasAudio: Bool
    /// Camera, ISO, exposure, gamma etc. from the clip's metadata.
    public let capture: CaptureInfo

    private let lock = NSLock()
    private var cache: [Int: YCbCrFrame] = [:]
    private var cacheOrder: [Int] = []
    public var cacheLimit = 48

    public init(url: URL) async throws {
        self.url = url
        asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let t = try await asset.loadTracks(withMediaType: .video).first else {
            throw DenoiseError.video("The file has no video track.")
        }
        track = t
        let (size, fr, minDur, range, fds) = try await t.load(.naturalSize, .nominalFrameRate, .minFrameDuration, .timeRange, .formatDescriptions)
        width = Int(size.width)
        height = Int(size.height)
        let rate = fr > 0 ? Double(fr) : (minDur.seconds > 0 ? 1.0 / minDur.seconds : 30)
        fps = rate
        frameDuration = minDur.isValid && minDur.seconds > 0 ? minDur : CMTime(seconds: 1.0 / rate, preferredTimescale: 600000)
        startTime = range.start
        frameCount = max(1, Int((range.duration.seconds * rate).rounded()))
        hasAudio = !(try await asset.loadTracks(withMediaType: .audio)).isEmpty

        var m = ColorMatrix.bt709
        var props: [String: Any] = [:]
        var subsampled444 = false
        if let fd = fds.first {
            let ext = CMFormatDescriptionGetExtensions(fd) as? [String: Any] ?? [:]
            if let mat = ext[kCVImageBufferYCbCrMatrixKey as String] as? String {
                if mat == (kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String) { m = .bt601 }
                else if mat == (kCVImageBufferYCbCrMatrix_ITU_R_2020 as String) { m = .bt2020 }
                props[AVVideoYCbCrMatrixKey] = mat
            } else if height < 720 {
                m = .bt601
            }
            if let prim = ext[kCVImageBufferColorPrimariesKey as String] as? String { props[AVVideoColorPrimariesKey] = prim }
            if let tf = ext[kCVImageBufferTransferFunctionKey as String] as? String { props[AVVideoTransferFunctionKey] = tf }
            let sub = CMFormatDescriptionGetMediaSubType(fd)
            // ProRes 4444 / 4444 XQ and 4:4:4 sources keep full chroma resolution
            if sub == kCMVideoCodecType_AppleProRes4444 || sub == kCMVideoCodecType_AppleProRes4444XQ { subsampled444 = true }
        }
        matrix = m
        // Only tags that are really in the source are carried over. A missing tag stays missing
        // (unspecified) rather than being guessed: e.g. stamping Rec.709 onto an untagged HLG clip
        // would make grading software interpret it wrongly.
        colorProperties = props
        pixelFormat = subsampled444 ? kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange : kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange
        capture = await CaptureInfo.read(asset: asset, track: t)
    }

    public var duration: Double { Double(frameCount) / fps }

    /// Colour space of the decoded RGB (Y'CbCr->RGB with the source matrix, still transfer-encoded),
    /// so macOS displays HLG/PQ/BT.2020 footage correctly in the viewer. Viewer only.
    public var displaySpace: CGColorSpace {
        let tf = colorProperties[AVVideoTransferFunctionKey] as? String
        let prim = colorProperties[AVVideoColorPrimariesKey] as? String
        let name: CFString
        if tf == AVVideoTransferFunction_ITU_R_2100_HLG { name = CGColorSpace.itur_2100_HLG }
        else if tf == AVVideoTransferFunction_SMPTE_ST_2084_PQ { name = CGColorSpace.itur_2100_PQ }
        else if prim == AVVideoColorPrimaries_ITU_R_2020 || (prim == nil && matrix == .bt2020) { name = CGColorSpace.itur_2020 }
        else { name = CGColorSpace.itur_709 }
        return CGColorSpace(name: name) ?? CGColorSpaceCreateDeviceRGB()
    }

    public func time(ofFrame i: Int) -> CMTime {
        CMTimeAdd(startTime, CMTimeMultiply(frameDuration, multiplier: Int32(i)))
    }

    public func frameIndex(at t: CMTime) -> Int {
        Int(((t - startTime).seconds * fps).rounded())
    }

    /// Decodes frames lo...hi (clamped) and caches them.
    public func frames(_ range: ClosedRange<Int>) throws -> [Int: YCbCrFrame] {
        let lo = max(0, range.lowerBound), hi = min(frameCount - 1, range.upperBound)
        guard lo <= hi else { return [:] }
        var result: [Int: YCbCrFrame] = [:]
        var missing: [Int] = []
        lock.lock()
        for i in lo...hi { if let f = cache[i] { result[i] = f } else { missing.append(i) } }
        lock.unlock()
        if missing.isEmpty { return result }

        let mlo = missing.min()!, mhi = missing.max()!
        let reader = try AVAssetReader(asset: asset)
        let start = CMTimeSubtract(time(ofFrame: mlo), CMTimeMultiplyByFloat64(frameDuration, multiplier: 0.5))
        let end = CMTimeAdd(time(ofFrame: mhi), CMTimeMultiplyByFloat64(frameDuration, multiplier: 0.5))
        reader.timeRange = CMTimeRange(start: CMTimeMaximum(start, .zero), end: end)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: pixelFormat])
        out.alwaysCopiesSampleData = false
        reader.add(out)
        guard reader.startReading() else { throw DenoiseError.video("Cannot read video: \(reader.error?.localizedDescription ?? "")") }
        var decoded: [Int: YCbCrFrame] = [:]
        while let sb = out.copyNextSampleBuffer() {
            guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            let idx = frameIndex(at: CMSampleBufferGetPresentationTimeStamp(sb))
            if idx < mlo || idx > mhi || decoded[idx] != nil { continue }
            decoded[idx] = try PixelConverter.frame(from: pb)
        }
        reader.cancelReading()
        // fill gaps (variable frame rate, dropped frames) with nearest decoded frame
        if !decoded.isEmpty {
            let keys = decoded.keys.sorted()
            for i in mlo...mhi where decoded[i] == nil {
                let nearest = keys.min(by: { abs($0 - i) < abs($1 - i) })!
                decoded[i] = decoded[nearest]
            }
        }
        lock.lock()
        for (i, f) in decoded {
            if cache[i] == nil { cacheOrder.append(i) }
            cache[i] = f
            if lo...hi ~= i { result[i] = f }
        }
        let frameBytes = width * height * 4 * 2
        let maxFrames = max(12, min(cacheLimit, 1_500_000_000 / max(frameBytes, 1)))
        while cacheOrder.count > maxFrames {
            let k = cacheOrder.removeFirst()
            cache.removeValue(forKey: k)
        }
        lock.unlock()
        guard result.count == hi - lo + 1 else { throw DenoiseError.video("Could not decode frames \(lo)...\(hi)") }
        return result
    }

    public func frame(_ i: Int) throws -> YCbCrFrame {
        guard let f = try frames(i...i)[i] else { throw DenoiseError.video("Could not decode frame \(i)") }
        return f
    }

    public func clearCache() {
        lock.lock(); cache.removeAll(); cacheOrder.removeAll(); lock.unlock()
    }
}

public enum OutputCodec: String, CaseIterable, Codable, Sendable {
    case proRes422HQ, proRes422, proRes4444, hevc10

    public var title: String {
        switch self {
        case .proRes422HQ: return "Apple ProRes 422 HQ"
        case .proRes422: return "Apple ProRes 422"
        case .proRes4444: return "Apple ProRes 4444"
        case .hevc10: return "HEVC 10-bit"
        }
    }

    var avCodec: AVVideoCodecType {
        switch self {
        case .proRes422HQ: return .proRes422HQ
        case .proRes422: return .proRes422
        case .proRes4444: return .proRes4444
        case .hevc10: return .hevc
        }
    }

    var pixelFormat: OSType {
        switch self {
        case .proRes422HQ, .proRes422: return kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange
        case .proRes4444: return kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange
        case .hevc10: return kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        }
    }

    public var fileExtension: String { "mov" }

    /// HEVC bitrate adapted to the source: match the source's data rate (noise is what consumes most of a
    /// noisy camera file's bits, so the denoised picture gets more bits for real detail than the original had,
    /// and HEVC is ~2x as efficient as H.264), clamped to 0.12...0.6 bits per pixel.
    public static func hevcBitrate(for source: VideoSource) -> Int {
        let pxRate = Double(source.width * source.height) * max(1, source.fps)
        let src = Double(source.track.estimatedDataRate)
        let target = src > 0 ? src : 0.3 * pxRate
        return Int(min(max(target, 0.12 * pxRate), 0.6 * pxRate))
    }

    /// Short description of the size/quality trade-off for the UI.
    public func sizeNote(for source: VideoSource) -> String {
        let pxRate = Double(source.width * source.height) * max(1, source.fps)
        let mbps: Double
        switch self {
        case .hevc10: mbps = Double(OutputCodec.hevcBitrate(for: source)) / 1e6
        case .proRes422: mbps = 2.36 * pxRate / 1e6      // Apple's nominal ProRes data rates (bits/pixel)
        case .proRes422HQ: mbps = 3.54 * pxRate / 1e6
        case .proRes4444: mbps = 5.31 * pxRate / 1e6
        }
        let srcMbps = Double(source.track.estimatedDataRate) / 1e6
        let use: String
        switch self {
        case .hevc10: use = "4:2:0, for delivery only. Halves the chroma of 4:2:2 sources; not for further grading"
        case .proRes422HQ: use = "10-bit 4:2:2, no loss vs. 10-bit sources; recommended for grading"
        case .proRes422: use = "10-bit 4:2:2, smaller than HQ"
        case .proRes4444: use = "4:4:4, for 4:4:4 sources"
        }
        return String(format: "≈ %.0f Mbit/s (source %.0f): %@", mbps, srcMbps, use)
    }
}

/// Whole-clip render: sequential decode -> denoise -> encode (+ audio passthrough).
public final class VideoExporter: @unchecked Sendable {
    public struct Progress: Sendable { public var frame: Int; public var total: Int; public var fps: Double }

    private var cancelled = false
    private let cancelLock = NSLock()
    public init() {}

    /// The source's movie metadata (make, model, dates, camera XML, ...) plus make/model and the full
    /// capture info under `CaptureInfo.metadataKey`, so a rendered file still reports camera and ISO.
    static func outputMetadata(_ source: VideoSource) -> [AVMetadataItem] {
        var items = ((try? awaitSync { try await source.asset.load(.metadata) }) ?? []).filter { $0.identifier != CaptureInfo.metadataIdentifier }
        func add(_ key: String, _ value: String) {
            let m = AVMutableMetadataItem()
            m.keySpace = .quickTimeMetadata
            m.key = key as NSString
            m.value = value as NSString
            m.dataType = kCMMetadataBaseDataType_UTF8 as String
            items.append(m)
        }
        let c = source.capture
        let keys = Set(items.compactMap { $0.identifier?.rawValue })
        if let mk = c.make, !keys.contains(AVMetadataIdentifier.quickTimeMetadataMake.rawValue) { add("com.apple.quicktime.make", mk) }
        if let mo = c.model, !keys.contains(AVMetadataIdentifier.quickTimeMetadataModel.rawValue) { add("com.apple.quicktime.model", mo) }
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601
        if let d = try? enc.encode(c), let j = String(data: d, encoding: .utf8) { add(CaptureInfo.metadataKey, j) }
        return items
    }

    public func cancel() { cancelLock.lock(); cancelled = true; cancelLock.unlock() }
    private var isCancelled: Bool { cancelLock.lock(); defer { cancelLock.unlock() }; return cancelled }

    public func export(source: VideoSource, to url: URL, profile: NoiseProfile, settings: FilterSettings,
                       codec: OutputCodec, frameRange: ClosedRange<Int>? = nil, dither: Bool = false,
                       progress: @escaping (Progress) -> Void) throws {
        try? FileManager.default.removeItem(at: url)
        let range = frameRange ?? 0...(source.frameCount - 1)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        var vset: [String: Any] = [AVVideoCodecKey: codec.avCodec, AVVideoWidthKey: source.width, AVVideoHeightKey: source.height]
        if !source.colorProperties.isEmpty, source.colorProperties.count == 3 { vset[AVVideoColorPropertiesKey] = source.colorProperties }
        if codec == .hevc10 {
            vset[AVVideoCompressionPropertiesKey] = [AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main10_AutoLevel as String,
                                                     AVVideoAverageBitRateKey: OutputCodec.hevcBitrate(for: source)] as [String: Any]
        }
        let vin = AVAssetWriterInput(mediaType: .video, outputSettings: vset)
        vin.expectsMediaDataInRealTime = false
        let tf = try? awaitSync { try await source.track.load(.preferredTransform) }
        if let tf { vin.transform = tf }
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vin, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: codec.pixelFormat,
            kCVPixelBufferWidthKey as String: source.width,
            kCVPixelBufferHeightKey as String: source.height,
        ])
        writer.add(vin)
        writer.metadata = Self.outputMetadata(source)

        // audio passthrough
        var audioReader: AVAssetReader? = nil
        var audioOut: AVAssetReaderTrackOutput? = nil
        var ain: AVAssetWriterInput? = nil
        if source.hasAudio, let atrack = try? awaitSync({ try await source.asset.loadTracks(withMediaType: .audio).first }) {
            let r = try AVAssetReader(asset: source.asset)
            r.timeRange = CMTimeRange(start: source.time(ofFrame: range.lowerBound), end: source.time(ofFrame: range.upperBound + 1))
            let o = AVAssetReaderTrackOutput(track: atrack, outputSettings: nil)
            r.add(o)
            let fds = (try? awaitSync { try await atrack.load(.formatDescriptions) }) ?? []
            let i = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: fds.first)
            i.expectsMediaDataInRealTime = false
            if writer.canAdd(i) { writer.add(i); audioReader = r; audioOut = o; ain = i }
        }

        guard writer.startWriting() else { throw DenoiseError.video("Cannot write: \(writer.error?.localizedDescription ?? "")") }
        let t0 = source.time(ofFrame: range.lowerBound)
        writer.startSession(atSourceTime: t0)

        let audioDone = DispatchSemaphore(value: 0)
        if let r = audioReader, let o = audioOut, let i = ain, r.startReading() {
            i.requestMediaDataWhenReady(on: DispatchQueue(label: "audio")) {
                while i.isReadyForMoreMediaData {
                    if let sb = o.copyNextSampleBuffer() { i.append(sb) } else {
                        i.markAsFinished(); audioDone.signal(); return
                    }
                }
            }
        } else { audioDone.signal() }

        // sequential decoder feeding the temporal processor
        let reader = try AVAssetReader(asset: source.asset)
        let r = settings.effectiveRadius
        let readLo = max(0, range.lowerBound - 2 * r), readHi = min(source.frameCount - 1, range.upperBound + 2 * r)
        reader.timeRange = CMTimeRange(start: CMTimeMaximum(.zero, CMTimeSubtract(source.time(ofFrame: readLo), CMTimeMultiplyByFloat64(source.frameDuration, multiplier: 0.5))),
                                       end: CMTimeAdd(source.time(ofFrame: readHi), CMTimeMultiplyByFloat64(source.frameDuration, multiplier: 0.5)))
        let vout = AVAssetReaderTrackOutput(track: source.track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: source.pixelFormat])
        vout.alwaysCopiesSampleData = false
        reader.add(vout)
        guard reader.startReading() else { throw DenoiseError.video("Cannot read: \(reader.error?.localizedDescription ?? "")") }

        var decoded: [Int: YCbCrFrame] = [:]
        var lastDecoded = readLo - 1
        var eof = false
        func decode(upTo i: Int) throws {
            while lastDecoded < i && !eof {
                guard let sb = vout.copyNextSampleBuffer() else { eof = true; break }
                guard let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
                var idx = source.frameIndex(at: CMSampleBufferGetPresentationTimeStamp(sb))
                if idx <= lastDecoded { idx = lastDecoded + 1 }
                let f = try PixelConverter.frame(from: pb)
                // fill gaps
                while lastDecoded + 1 < idx { lastDecoded += 1; decoded[lastDecoded] = f }
                decoded[idx] = f
                lastDecoded = idx
            }
        }

        let lastIndex = readHi
        let engine = DenoiseEngine(profile: profile, settings: settings)
        let proc = TemporalProcessor(engine: engine, frameCount: source.frameCount) { i in
            try decode(upTo: i)
            if let f = decoded[i] { return f }
            // past end of stream: clamp to the last decoded frame
            if let k = decoded.keys.max(), i > k { return decoded[k]! }
            throw DenoiseError.video("Missing frame \(i)")
        }
        _ = lastIndex

        let start = Date()
        for t in range {
            if isCancelled { break }
            // One pool per frame: this runs off the main thread, so autoreleased Metal command buffers,
            // decoded sample buffers and output pixel buffers would otherwise pile up until the export ends
            // (several GB on a long clip, until the machine swaps to a halt).
            try autoreleasepool {
            let out = try proc.output(t)
            decoded = decoded.filter { $0.key >= t - 2 * r - 1 }
            guard let pool = adaptor.pixelBufferPool else { throw DenoiseError.video("No pixel buffer pool: \(writer.error?.localizedDescription ?? "")") }
            var pbOut: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut)
            guard let pb = pbOut else { throw DenoiseError.video("Cannot allocate output buffer") }
            if !source.colorProperties.isEmpty {
                if let m = source.colorProperties[AVVideoYCbCrMatrixKey] { CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, m as CFTypeRef, .shouldPropagate) }
                if let m = source.colorProperties[AVVideoColorPrimariesKey] { CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, m as CFTypeRef, .shouldPropagate) }
                if let m = source.colorProperties[AVVideoTransferFunctionKey] { CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, m as CFTypeRef, .shouldPropagate) }
            }
            try PixelConverter.write(out, to: pb, dither: dither, seed: UInt32(truncatingIfNeeded: t))
            while !vin.isReadyForMoreMediaData {
                if writer.status == .failed { throw DenoiseError.video("Writer failed: \(writer.error?.localizedDescription ?? "")") }
                Thread.sleep(forTimeInterval: 0.002)
            }
            if !adaptor.append(pb, withPresentationTime: source.time(ofFrame: t)) {
                throw DenoiseError.video("Append failed: \(writer.error?.localizedDescription ?? "")")
            }
            let done = t - range.lowerBound + 1
            progress(Progress(frame: done, total: range.count, fps: Double(done) / max(0.001, Date().timeIntervalSince(start))))
            }
        }
        reader.cancelReading()
        vin.markAsFinished()
        if isCancelled { audioReader?.cancelReading(); ain?.markAsFinished(); writer.cancelWriting(); return }
        _ = audioDone.wait(timeout: .now() + 30)
        let sem = DispatchSemaphore(value: 0)
        writer.finishWriting { sem.signal() }
        sem.wait()
        if writer.status != .completed { throw DenoiseError.video("Export failed: \(writer.error?.localizedDescription ?? "unknown error")") }
    }
}

/// Runs an async throwing closure synchronously (for use off the main thread).
func awaitSync<T>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var result: Result<T, Error>!
    Task.detached {
        do { result = .success(try await body()) } catch { result = .failure(error) }
        sem.signal()
    }
    sem.wait()
    return try result.get()
}
