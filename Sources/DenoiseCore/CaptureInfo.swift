import AVFoundation
import Foundation

/// Camera and recording settings read from a clip's metadata. Everything is optional: what a camera
/// does not record stays nil and is never guessed.
///
/// Sources, in order of preference:
/// * EXIF/TIFF blocks inside the movie header (Panasonic `PANA` atom, Canon `CMT1`/`CMT2` boxes, ...):
///   make, model, ISO, shutter, aperture, focal length, lens, recording date.
/// * Camera XML in the header (Panasonic Semi-Pro clip metadata, Sony NonRealTimeMeta): make, model,
///   capture gamma and gamut, bit depth, codec.
/// * QuickTime / common metadata (iPhone and others): make, model, recording date.
/// * The video track itself: resolution, frame rate, codec, transfer function.
public struct CaptureInfo: Codable, Equatable, Sendable {
    public var make: String?
    public var model: String?
    public var lens: String?
    public var iso: Int?
    /// Exposure time in seconds.
    public var shutter: Double?
    public var aperture: Double?
    public var focalLength: Double?
    /// Capture gamma / transfer curve, e.g. "HLG", "V-Log", "PQ", "Rec.709".
    public var gamma: String?
    public var gamut: String?
    public var codec: String?
    public var bitDepth: Int?
    public var width: Int?
    public var height: Int?
    public var fps: Double?
    /// In-camera noise reduction setting (Panasonic: -5...+5, 0 = standard).
    public var inCameraNR: Int?
    public var recorded: Date?
    /// True for still images (RAW/TIFF/JPEG...). Still and video noise never match each other.
    public var isStill: Bool?

    public init() {}

    /// "Panasonic DC-GH5" (the make is dropped when the model already contains it, as on "Canon EOS M50").
    public var camera: String? {
        let mo = model?.trimmingCharacters(in: .whitespaces), mk = make?.trimmingCharacters(in: .whitespaces)
        switch (mk, mo) {
        case let (mk?, mo?) where !mk.isEmpty && !mo.isEmpty:
            return mo.lowercased().hasPrefix(mk.lowercased()) ? mo : "\(mk) \(mo)"
        case let (_, mo?) where !mo.isEmpty: return mo
        case let (mk?, _) where !mk.isEmpty: return mk
        default: return nil
        }
    }

    public var shutterText: String? {
        guard let s = shutter, s > 0 else { return nil }
        if s >= 0.3 { return String(format: "%.1fs", s) }
        return "1/\(Int((1 / s).rounded()))"
    }

    public var resolutionText: String? {
        guard let w = width, let h = height else { return nil }
        switch (w, h) {
        case (3840, 2160): return "UHD"
        case (4096, 2160): return "C4K"
        case (1920, 1080): return "1080p"
        case (1280, 720): return "720p"
        default: return "\(w)×\(h)"
        }
    }

    /// One-line summary of the settings that shape the noise.
    public var summary: String {
        var parts: [String] = []
        if let i = iso { parts.append("ISO \(i)") }
        if let s = shutterText { parts.append(s) }
        if let a = aperture { parts.append(String(format: "f/%.3g", a)) }
        if let g = gamma { parts.append(g) }
        if let r = resolutionText { parts.append(r) }
        if let f = fps { parts.append(String(format: "%.4g fps", f)) }
        if let b = bitDepth { parts.append("\(b)-bit") }
        if let c = codec { parts.append(c) }
        if let n = inCameraNR { parts.append("NR \(n >= 0 ? "+" : "")\(n)") }
        if let l = lens { parts.append(l) }
        return parts.joined(separator: " · ")
    }

    /// How well a profile captured with `self` fits a clip with `other`. Camera, ISO, gamma and
    /// resolution decide the noise; nil means it does not fit (different camera or missing camera).
    public func matchScore(_ other: CaptureInfo) -> Int? {
        guard let a = camera, let b = other.camera, a == b, (isStill ?? false) == (other.isStill ?? false) else { return nil }
        var s = 1
        if let x = iso, let y = other.iso { if x == y { s += 4 } else { return nil } }
        if let x = gamma, let y = other.gamma { if x == y { s += 2 } else { return nil } }
        if width == other.width && height == other.height { s += 1 }
        if inCameraNR == other.inCameraNR { s += 1 }
        return s
    }

    // MARK: - Reading

    /// Metadata key under which rendered files carry the source's capture info.
    public static let metadataKey = "local.denoise.capture"
    static var metadataIdentifier: AVMetadataIdentifier { AVMetadataItem.identifier(forKey: metadataKey, keySpace: .quickTimeMetadata)! }

    public static func read(asset: AVURLAsset, track: AVAssetTrack?) async -> CaptureInfo {
        var info = CaptureInfo()
        // a file rendered by this app: the original capture info (width/fps/codec are re-read below)
        if let items = try? await asset.load(.metadata),
           let item = items.first(where: { $0.identifier == metadataIdentifier }),
           let j = try? await item.load(.stringValue), let d = j.data(using: .utf8) {
            let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
            if var c = try? dec.decode(CaptureInfo.self, from: d) {
                c.codec = nil; c.bitDepth = nil
                info = c
            }
        }
        if let header = movieHeader(url: asset.url) {
            for tiff in tiffBlocks(in: header) { info.merge(exif: tiff) }
            info.mergeXML(in: header)
        }
        // QuickTime / common metadata (make, model, date)
        if let items = try? await asset.load(.metadata) {
            for item in items {
                guard let id = item.identifier else { continue }
                let s = try? await item.load(.stringValue)
                switch id {
                case .quickTimeMetadataMake, .commonIdentifierMake, .quickTimeUserDataMake:
                    if info.make == nil, let s, !s.isEmpty { info.make = s }
                case .quickTimeMetadataModel, .commonIdentifierModel, .quickTimeUserDataModel:
                    if info.model == nil, let s, !s.isEmpty { info.model = s }
                case .quickTimeMetadataCreationDate, .commonIdentifierCreationDate:
                    if info.recorded == nil, let d = try? await item.load(.dateValue) { info.recorded = d }
                default: break
                }
            }
        }
        if let t = track {
            if let (size, fr, fds) = try? await t.load(.naturalSize, .nominalFrameRate, .formatDescriptions) {
                info.width = Int(size.width); info.height = Int(size.height)
                if fr > 0 { info.fps = Double(fr) }
                if let fd = fds.first {
                    if info.codec == nil { info.codec = codecName(CMFormatDescriptionGetMediaSubType(fd)) }
                    let ext = CMFormatDescriptionGetExtensions(fd) as? [String: Any] ?? [:]
                    if info.gamma == nil, let tf = ext[kCVImageBufferTransferFunctionKey as String] as? String {
                        if tf == (kCVImageBufferTransferFunction_ITU_R_2100_HLG as String) { info.gamma = "HLG" }
                        else if tf == (kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String) { info.gamma = "PQ" }
                    }
                    if info.bitDepth == nil, let d = ext["BitsPerComponent"] as? Int { info.bitDepth = d }
                }
            }
        }
        return info
    }

    static func codecName(_ t: FourCharCode) -> String {
        switch t {
        case kCMVideoCodecType_H264: return "H.264"
        case kCMVideoCodecType_HEVC: return "HEVC"
        case kCMVideoCodecType_AppleProRes422HQ: return "ProRes 422 HQ"
        case kCMVideoCodecType_AppleProRes422: return "ProRes 422"
        case kCMVideoCodecType_AppleProRes422LT: return "ProRes 422 LT"
        case kCMVideoCodecType_AppleProRes422Proxy: return "ProRes Proxy"
        case kCMVideoCodecType_AppleProRes4444: return "ProRes 4444"
        case kCMVideoCodecType_AppleProRes4444XQ: return "ProRes 4444 XQ"
        default:
            let c = [24, 16, 8, 0].map { Character(UnicodeScalar(UInt8((t >> $0) & 0xff))) }
            return String(c).trimmingCharacters(in: .whitespaces)
        }
    }

    /// The `moov` atom (all header metadata), at most 64 MB. Sample data (`mdat`) is never read.
    static func movieHeader(url: URL) -> Data? {
        guard let fh = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? fh.close() }
        let size = (try? fh.seekToEnd()) ?? 0
        var off: UInt64 = 0
        while off + 8 <= size {
            try? fh.seek(toOffset: off)
            guard let h = try? fh.read(upToCount: 16), h.count >= 8 else { return nil }
            var len = UInt64(h.be32(0)); let type = String(bytes: h[4..<8], encoding: .ascii) ?? ""
            var hdr: UInt64 = 8
            if len == 1, h.count >= 16 { len = h.be64(8); hdr = 16 } else if len == 0 { len = size - off }
            guard len >= hdr else { return nil }
            if type == "moov" {
                guard len < 64 << 20 else { return nil }
                try? fh.seek(toOffset: off + hdr)
                return try? fh.read(upToCount: Int(len - hdr))
            }
            off += len
        }
        return nil
    }

    /// Every valid TIFF structure (IFD0 with a plausible entry count) in the header.
    static func tiffBlocks(in d: Data) -> [Data] {
        var out: [Data] = []
        let bytes = [UInt8](d)
        var i = 0
        while i + 8 < bytes.count {
            let le = bytes[i] == 0x49 && bytes[i + 1] == 0x49 && bytes[i + 2] == 0x2A && bytes[i + 3] == 0
            let be = bytes[i] == 0x4D && bytes[i + 1] == 0x4D && bytes[i + 2] == 0 && bytes[i + 3] == 0x2A
            if le || be {
                let t = Data(bytes[i..<min(bytes.count, i + 262_144)])
                let r = TIFFReader(t)
                if let o = r.u32(4), let n = r.u16(Int(o)), n > 0 && n < 400, Int(o) + 2 + Int(n) * 12 <= t.count {
                    out.append(t); i += 8; continue
                }
            }
            i += 1
        }
        return out
    }

    mutating func merge(exif t: Data) {
        let r = TIFFReader(t)
        guard let ifd0 = r.u32(4) else { return }
        var exifIFD: Int?
        for e in r.entries(Int(ifd0)) {
            switch e.tag {
            case 0x010F: if make == nil { make = r.string(e) }
            case 0x0110: if model == nil { model = r.string(e) }
            case 0x0132: if recorded == nil, let s = r.string(e) { recorded = Self.exifDate(s) }
            case 0x8769: exifIFD = r.int(e)
            case 0x8827, 0x829A, 0x829D, 0x920A, 0x9003, 0xA434, 0x927C: break
            default: break
            }
        }
        // Canon's CMT2 box is a bare EXIF IFD: treat IFD0 as the EXIF IFD when it holds exposure tags.
        let ids = [exifIFD, Int(ifd0)].compactMap { $0 }
        for o in ids {
            var makerNote: TIFFReader.Entry?
            for e in r.entries(o) {
                switch e.tag {
                case 0x8827: if iso == nil, let v = r.int(e), v > 0 { iso = v }
                case 0x8832: if iso == nil, let v = r.int(e), v > 0 { iso = v }   // RecommendedExposureIndex
                case 0x829A: if shutter == nil, let v = r.rational(e), v > 0 { shutter = v }
                case 0x829D: if aperture == nil, let v = r.rational(e), v > 0 { aperture = v }
                case 0x920A: if focalLength == nil, let v = r.rational(e), v > 0 { focalLength = v }
                case 0x9003: if recorded == nil, let s = r.string(e) { recorded = Self.exifDate(s) }
                case 0xA434: if lens == nil, let s = r.string(e), !s.isEmpty { lens = s }
                case 0x927C: makerNote = e
                default: break
                }
            }
            if let mn = makerNote { mergePanasonicMakerNote(r, mn) }
        }
    }

    /// Panasonic maker note: "Panasonic\0\0\0" + IFD (offsets relative to the TIFF header).
    mutating func mergePanasonicMakerNote(_ r: TIFFReader, _ e: TIFFReader.Entry) {
        let o = Int(e.valueOffset)
        guard o + 12 < r.d.count, r.d.subdata(in: o..<o + 9) == Data("Panasonic".utf8) else { return }
        for m in r.entries(o + 12) {
            switch m.tag {
            case 0x0051: if lens == nil, let s = r.string(m), !s.isEmpty { lens = s }
            case 0x003C: if iso == nil, let v = r.int(m), v > 0, v < 65535 { iso = v }   // ProgramISO
            case 0x002D:   // NoiseReduction (exiftool's mapping)
                if let v = r.int(m) {
                    let map: [Int: Int] = [0: 0, 1: -1, 2: 1, 3: -2, 4: 2, 5: -3, 6: 3, 7: -4, 8: 4, 9: -5, 10: 5]
                    inCameraNR = map[v]
                }
            default: break
            }
        }
    }

    /// Camera XML (Panasonic Semi-Pro, Sony NonRealTimeMeta) found anywhere in the header.
    mutating func mergeXML(in d: Data) {
        guard let s = String(data: d, encoding: .isoLatin1) else { return }
        func tag(_ name: String) -> String? {
            guard let a = s.range(of: "<\(name)>"), let b = s.range(of: "</\(name)>", range: a.upperBound..<s.endIndex) else { return nil }
            let v = s[a.upperBound..<b.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            return v.isEmpty || v.count > 80 ? nil : v
        }
        func attr(_ el: String, _ name: String) -> String? {
            guard let a = s.range(of: "<\(el) ") else { return nil }
            let rest = s[a.upperBound...].prefix(400)
            guard let k = rest.range(of: "\(name)=\"") else { return nil }
            let after = rest[k.upperBound...]
            guard let q = after.firstIndex(of: "\"") else { return nil }
            let v = String(after[..<q]); return v.isEmpty ? nil : v
        }
        if make == nil { make = tag("Manufacturer") ?? attr("Device", "manufacturer") }
        if model == nil { model = tag("ModelName") ?? attr("Device", "modelName") }
        if let g = tag("CaptureGamma") ?? tag("CaptureGammaEquation") {
            let map = ["HLG": "HLG", "V-Log": "V-Log", "VLOG": "V-Log", "rec709": "Rec.709", "S-Log3": "S-Log3", "s-log3-cine": "S-Log3",
                       "S-Log2": "S-Log2", "rec2100-hlg": "HLG"]
            gamma = map[g] ?? g
        }
        if gamut == nil { gamut = tag("CaptureGamut") ?? tag("CaptureColorPrimaries") }
        if bitDepth == nil, let b = tag("BitDepth"), let v = Int(b) { bitDepth = v }
        if codec == nil, let c = tag("Codec") { codec = c.replacingOccurrences(of: "_", with: " ") }
    }

    static func exifDate(_ s: String) -> Date? {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy:MM:dd HH:mm:ss"
        return f.date(from: s.trimmingCharacters(in: .whitespacesAndNewlines.union(.controlCharacters)))
    }
}

/// Minimal TIFF/EXIF IFD reader (both byte orders).
struct TIFFReader {
    struct Entry { var tag: UInt16; var type: UInt16; var count: UInt32; var valueOffset: UInt32; var entryPos: Int }
    let d: Data
    let le: Bool
    init(_ d: Data) { self.d = d; le = d.count > 1 && d[d.startIndex] == 0x49 }

    func u16(_ o: Int) -> UInt16? {
        guard o >= 0, o + 2 <= d.count else { return nil }
        let a = UInt16(d[d.startIndex + o]), b = UInt16(d[d.startIndex + o + 1])
        return le ? a | b << 8 : a << 8 | b
    }
    func u32(_ o: Int) -> UInt32? {
        guard let a = u16(o), let b = u16(o + 2) else { return nil }
        return le ? UInt32(a) | UInt32(b) << 16 : UInt32(a) << 16 | UInt32(b)
    }
    func entries(_ o: Int) -> [Entry] {
        guard let n = u16(o), n < 400 else { return [] }
        return (0..<Int(n)).compactMap { i in
            let p = o + 2 + 12 * i
            guard let tag = u16(p), let type = u16(p + 2), let cnt = u32(p + 4), let v = u32(p + 8) else { return nil }
            return Entry(tag: tag, type: type, count: cnt, valueOffset: v, entryPos: p + 8)
        }
    }
    private func dataPos(_ e: Entry) -> Int {
        let unit: [UInt16: Int] = [1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 8: 2, 9: 4, 10: 8]
        let size = (unit[e.type] ?? 1) * Int(e.count)
        return size <= 4 ? e.entryPos : Int(e.valueOffset)
    }
    func string(_ e: Entry) -> String? {
        let p = dataPos(e), n = Int(min(e.count, 256))
        guard p >= 0, p + n <= d.count else { return nil }
        let bytes = d.subdata(in: d.startIndex + p..<d.startIndex + p + n).prefix { $0 != 0 }
        return String(data: Data(bytes), encoding: .utf8)?.trimmingCharacters(in: .whitespaces)
    }
    func int(_ e: Entry) -> Int? {
        let p = dataPos(e)
        switch e.type {
        case 3: return u16(p).map { Int($0) }
        case 8: return u16(p).map { Int(Int16(bitPattern: $0)) }
        case 4: return u32(p).map { Int($0) }
        case 9: return u32(p).map { Int(Int32(bitPattern: $0)) }
        case 1, 7: return p < d.count ? Int(d[d.startIndex + p]) : nil
        default: return nil
        }
    }
    func rational(_ e: Entry) -> Double? {
        guard e.type == 5 || e.type == 10 else { return int(e).map(Double.init) }
        let p = dataPos(e)
        guard let n = u32(p), let m = u32(p + 4), m != 0 else { return nil }
        if e.type == 10 { return Double(Int32(bitPattern: n)) / Double(Int32(bitPattern: m)) }
        return Double(n) / Double(m)
    }
}

extension Data {
    func be32(_ o: Int) -> UInt32 {
        let s = startIndex + o
        return UInt32(self[s]) << 24 | UInt32(self[s + 1]) << 16 | UInt32(self[s + 2]) << 8 | UInt32(self[s + 3])
    }
    func be64(_ o: Int) -> UInt64 { UInt64(be32(o)) << 32 | UInt64(be32(o + 4)) }
}
