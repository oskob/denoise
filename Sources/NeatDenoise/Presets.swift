import Foundation
import Observation
import DenoiseCore

/// A saved noise profile. Every Build creates one automatically.
struct Preset: Codable, Identifiable, Equatable {
    var id = UUID()
    var name: String
    var created: Date
    var favorite = false
    var profile: NoiseProfile
    /// File name of the clip it was built from.
    var sourceFile: String?

    var capture: CaptureInfo? { profile.capture }
}

/// Preset library in ~/Library/Application Support/Denoise/presets.json.
/// Favorites are kept forever; of the others only the `recentLimit` newest are kept.
@Observable
final class PresetStore {
    static let recentLimit = 10
    private(set) var presets: [Preset] = []
    @ObservationIgnored private let url: URL

    init() {
        let dir = (FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                   ?? URL(fileURLWithPath: NSHomeDirectory())).appendingPathComponent("Denoise", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        url = dir.appendingPathComponent("presets.json")
        load()
    }

    var favorites: [Preset] { presets.filter(\.favorite).sorted { $0.created > $1.created } }
    var recent: [Preset] { presets.filter { !$0.favorite }.sorted { $0.created > $1.created } }
    func preset(_ id: UUID?) -> Preset? { presets.first { $0.id == id } }

    /// Default names: "Panasonic DC-GH5 - ISO 1250" (for saving) and, for automatic presets,
    /// the same plus the date: "Panasonic DC-GH5 - ISO 1250 - 2026-12-05 16:02".
    static func baseName(_ c: CaptureInfo?, fallback: String) -> String {
        var parts: [String] = []
        if let cam = c?.camera { parts.append(cam) } else { parts.append(fallback) }
        if let iso = c?.iso { parts.append("ISO \(iso)") }
        return parts.joined(separator: " - ")
    }

    static func autoName(_ c: CaptureInfo?, fallback: String, date: Date) -> String {
        baseName(c, fallback: fallback) + " - " + dateText(date)
    }

    static func dateText(_ d: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm"
        return f.string(from: d)
    }

    @discardableResult
    func add(_ profile: NoiseProfile, name: String, sourceFile: String?) -> Preset {
        // importing the same profile twice just returns the existing preset
        if let same = presets.first(where: { $0.profile.psd == profile.psd && $0.profile.gain == profile.gain }) { return same }
        var p = profile
        p.name = name
        let preset = Preset(name: name, created: Date(), profile: p, sourceFile: sourceFile)
        presets.append(preset)
        prune()
        save()
        return preset
    }

    func rename(_ id: UUID, to name: String) {
        let n = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !n.isEmpty, let i = presets.firstIndex(where: { $0.id == id }) else { return }
        presets[i].name = n
        presets[i].profile.name = n
        save()
    }

    func toggleFavorite(_ id: UUID) {
        guard let i = presets.firstIndex(where: { $0.id == id }) else { return }
        presets[i].favorite.toggle()
        // An un-favorited preset becomes a recent one; it is dropped only when newer builds push it out.
        save()
    }

    func remove(_ id: UUID) {
        presets.removeAll { $0.id == id }
        save()
    }

    /// Presets that fit a clip's camera/ISO/gamma, best first.
    func matches(for c: CaptureInfo?) -> [Preset] {
        guard let c else { return [] }
        var scored: [(preset: Preset, score: Int)] = []
        for p in presets {
            guard let m = p.capture?.matchScore(c) else { continue }
            scored.append((p, m + (p.profile.estimatedFrom == nil ? 10 : 0)))   // measured before estimated
        }
        scored.sort { a, b in a.score != b.score ? a.score > b.score : a.preset.created > b.preset.created }
        return scored.map(\.preset)
    }

    /// Measured presets that can be blended for a clip: same camera and gamma (and the same resolution when
    /// that still leaves two ISOs), never estimated ones.
    func blendCandidates(for c: CaptureInfo?) -> [Preset] {
        guard let c, let cam = c.camera, c.iso != nil else { return [] }
        let same = presets.filter { p in
            guard let pc = p.capture, p.profile.estimatedFrom == nil, pc.iso != nil, pc.camera == cam else { return false }
            return pc.gamma == c.gamma && (pc.isStill ?? false) == (c.isStill ?? false)
        }
        let sameRes = same.filter { $0.capture?.width == c.width && $0.capture?.height == c.height }
        return Set(sameRes.compactMap { $0.capture?.iso }).count >= 2 ? sameRes : same
    }

    /// The two measured ISOs an estimate for this clip would use, if possible.
    func blendSources(for c: CaptureInfo?) -> (Int, Int)? {
        guard let iso = c?.iso else { return nil }
        return ProfileBlend.sources(for: iso, isos: blendCandidates(for: c).compactMap { $0.capture?.iso })
    }

    private func prune() {
        let keep = Set(recent.prefix(Self.recentLimit).map(\.id))
        presets.removeAll { !$0.favorite && !keep.contains($0.id) }
    }

    private func load() {
        guard let d = try? Data(contentsOf: url) else { return }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        presets = (try? dec.decode([Preset].self, from: d)) ?? []
    }

    private func save() {
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        enc.outputFormatting = [.sortedKeys]
        if let d = try? enc.encode(presets) { try? d.write(to: url, options: .atomic) }
    }
}
