import SwiftUI
import DenoiseCore

/// Preset pane (left side of the window): one folder per camera model, favorites first in each, then by ISO.
/// Favorites are kept forever, of the others the 10 most recent builds. Click a row to use it.
struct PresetPane: View {
    @Bindable var model: AppModel
    @State private var renaming: UUID?
    @State private var draft = ""
    @State private var confirmDelete: Preset?
    @FocusState private var nameFocused: Bool
    /// Collapsed camera folders (remembered).
    @AppStorage("presetFoldersCollapsed") private var collapsedRaw = ""

    static let unknownCamera = "Unknown camera"

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                SectionHeader(title: "Presets")
                if !model.presets.presets.isEmpty {
                    Text("\(model.presets.presets.count)").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Import…") { model.loadProfile() }.controlSize(.small)
                    .help("Load a profile file (.nprofile.json) and add it to the presets")
            }
            .padding(.horizontal, 12).padding(.vertical, 10)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 8) { content }
                    .padding(10)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .confirmationDialog("Delete the favorite “\(confirmDelete?.name ?? "")”?", isPresented: Binding(get: { confirmDelete != nil }, set: { if !$0 { confirmDelete = nil } })) {
            Button("Delete", role: .destructive) { if let p = confirmDelete { model.deletePreset(p.id) }; confirmDelete = nil }
        } message: { Text("Favorites are otherwise kept forever. This cannot be undone.") }
    }

    private var collapsed: Set<String> {
        get { Set(collapsedRaw.split(separator: "\n").map(String.init)) }
    }
    private func setCollapsed(_ cam: String, _ c: Bool) {
        var s = collapsed
        if c { s.insert(cam) } else { s.remove(cam) }
        collapsedRaw = s.sorted().joined(separator: "\n")
    }

    /// Camera folders: the open clip's camera first, then alphabetical; unknown last.
    private var folders: [(camera: String, presets: [Preset])] {
        let groups = Dictionary(grouping: model.presets.presets) { $0.capture?.camera ?? Self.unknownCamera }
        let current = model.source?.capture.camera
        let names = groups.keys.sorted { a, b in
            if a == current { return true }
            if b == current { return false }
            if a == Self.unknownCamera { return false }
            if b == Self.unknownCamera { return true }
            return a.localizedStandardCompare(b) == .orderedAscending
        }
        return names.map { cam in
            (cam, groups[cam]!.sorted { x, y in
                if x.favorite != y.favorite { return x.favorite }
                let ix = x.capture?.iso ?? Int.max, iy = y.capture?.iso ?? Int.max
                return ix != iy ? ix < iy : x.created > y.created
            })
        }
    }

    @ViewBuilder private var content: some View {
        let store = model.presets
        let matches = Set(model.matchingPresets.map(\.id))
        if (model.source as? StillSource)?.rawData == true {
            Label("RAW data mode: the profile comes from the sensor noise model; presets are not used.", systemImage: "camera.aperture")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        if let best = model.matchingPresets.first, best.id != model.activePresetID, model.source != nil {
            HStack(spacing: 6) {
                Image(systemName: "camera.badge.ellipsis").foregroundStyle(.green)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Matches this clip").font(.caption.weight(.semibold))
                    Text(best.name).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
                Spacer()
                Button("Use") { model.loadPreset(best) }.controlSize(.small)
            }
            .padding(7)
            .background(RoundedRectangle(cornerRadius: 6).fill(Color.green.opacity(0.10)))
        }
        if model.matchingPresets.isEmpty, let src = model.source, let iso = src.capture.iso,
           let (lo, hi) = store.blendSources(for: src.capture) {
            HStack(spacing: 6) {
                Image(systemName: "chart.line.uptrend.xyaxis").foregroundStyle(.orange)
                VStack(alignment: .leading, spacing: 1) {
                    Text("No preset at ISO \(iso)").font(.caption.weight(.semibold))
                    Text("Estimate from ISO \(lo) + \(hi). A profile built from this clip is more accurate.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer()
                Button("Estimate") { model.estimatePresetForClip() }.controlSize(.small)
            }
            .padding(7)
            .background(RoundedRectangle(cornerRadius: 6).fill(Color.orange.opacity(0.10)))
        }
        if store.presets.isEmpty {
            Text("Every profile you build is saved here automatically, in a folder for the camera, named after the camera and ISO. Star a preset to keep it; otherwise the 10 most recent are kept.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        ForEach(folders, id: \.camera) { f in
            let open = !collapsed.contains(f.camera)
            VStack(alignment: .leading, spacing: 4) {
                Button { withAnimation(.easeOut(duration: 0.15)) { setCollapsed(f.camera, open) } } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "chevron.right").font(.caption2.weight(.bold))
                            .rotationEffect(.degrees(open ? 90 : 0)).frame(width: 10)
                        Image(systemName: open ? "folder.fill" : "folder").foregroundStyle(.secondary)
                        Text(f.camera).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                        if f.camera == model.source?.capture.camera {
                            Image(systemName: "camera.fill").font(.caption2).foregroundStyle(.green).help("Camera of the open file")
                        }
                        Spacer()
                        Text("\(f.presets.count)").font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                if open {
                    ForEach(f.presets) { row($0, match: matches.contains($0.id)).padding(.leading, 12) }
                }
            }
        }
    }

    private func row(_ p: Preset, match: Bool) -> some View {
        let active = p.id == model.activePresetID
        return HStack(alignment: .top, spacing: 6) {
            Button { model.presets.toggleFavorite(p.id) } label: {
                Image(systemName: p.favorite ? "star.fill" : "star")
                    .foregroundStyle(p.favorite ? Color.yellow : Color.secondary)
            }
            .buttonStyle(.plain)
            .help(p.favorite ? "Favorite: kept forever. Click to unfavorite." : "Favorite this preset to keep it forever")
            .padding(.top, 1)

            VStack(alignment: .leading, spacing: 2) {
                if renaming == p.id {
                    TextField("Name", text: $draft)
                        .textFieldStyle(.roundedBorder).controlSize(.small)
                        .focused($nameFocused)
                        .onSubmit { commitRename(p.id) }
                        .onExitCommand { renaming = nil }
                        .onChange(of: nameFocused) { _, f in if !f && renaming == p.id { commitRename(p.id) } }
                } else {
                    Text(p.name).font(.callout.weight(active ? .semibold : .regular))
                        .lineLimit(2).truncationMode(.middle).fixedSize(horizontal: false, vertical: true)
                }
                HStack(spacing: 4) {
                    Text(detail(p)).lineLimit(1).truncationMode(.tail)
                    if let f = p.profile.estimatedFrom {
                        Text("EST").font(.system(size: 8, weight: .bold)).padding(.horizontal, 3).padding(.vertical, 1)
                            .background(Capsule().fill(Color.orange.opacity(0.25))).foregroundStyle(.orange)
                            .help("Estimated by blending the ISO \(f.map(String.init).joined(separator: " and ")) presets, not measured")
                    }
                    if match { Text("MATCH").font(.system(size: 8, weight: .bold)).padding(.horizontal, 3).padding(.vertical, 1)
                        .background(Capsule().fill(Color.green.opacity(0.25))).foregroundStyle(.green)
                        .help("Same camera, ISO and gamma as the open clip") }
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            Menu {
                Button("Use") { model.loadPreset(p) }
                Button("Rename…") { startRename(p) }
                Button(p.favorite ? "Unfavorite" : "Favorite") { model.presets.toggleFavorite(p.id) }
                Button("Export…") { model.exportPreset(p.profile, defaultName: AppModel.exportName(p.name, p.capture)) }
                Divider()
                Button("Delete", role: .destructive) { if p.favorite { confirmDelete = p } else { model.deletePreset(p.id) } }
            } label: { Image(systemName: "ellipsis.circle") }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
        }
        .padding(.vertical, 5).padding(.horizontal, 6)
        .background(RoundedRectangle(cornerRadius: 6).fill(active ? Color.accentColor.opacity(0.18) : Color.primary.opacity(0.04)))
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { startRename(p) }
        .onTapGesture { if renaming != p.id { model.loadPreset(p) } }
        .help(tooltip(p))
        .contextMenu {
            Button("Use") { model.loadPreset(p) }
            Button("Rename…") { startRename(p) }
            Button(p.favorite ? "Unfavorite" : "Favorite") { model.presets.toggleFavorite(p.id) }
            Button("Export…") { model.exportPreset(p.profile, defaultName: AppModel.exportName(p.name, p.capture)) }
            Divider()
            Button("Delete", role: .destructive) { if p.favorite { confirmDelete = p } else { model.deletePreset(p.id) } }
        }
    }

    private func detail(_ p: Preset) -> String {
        var parts: [String] = []
        if let c = p.capture {
            if let i = c.iso { parts.append("ISO \(i)") }
            if let g = c.gamma { parts.append(g) }
            if let r = c.resolutionText { parts.append(r) }
        }
        parts.append(String(format: "Y %.2f", p.profile.sigma(plane: 0) * 255))
        // the date is in the automatic name; show it here only for renamed presets
        if !p.name.contains(PresetStore.dateText(p.created)) {
            parts.append(p.created.formatted(date: .numeric, time: .omitted))
        }
        return parts.joined(separator: " · ")
    }

    private func tooltip(_ p: Preset) -> String {
        var lines = [p.name]
        if let c = p.capture {
            if let cam = c.camera { lines.append(cam) }
            if !c.summary.isEmpty { lines.append(c.summary) }
            if let d = c.recorded { lines.append("Recorded " + d.formatted(date: .abbreviated, time: .shortened)) }
        }
        if let s = p.sourceFile { lines.append("From " + s) }
        if let f = p.profile.estimatedFrom { lines.append("Estimated from the ISO \(f.map(String.init).joined(separator: " and ")) presets (not measured)") }
        lines.append(String(format: "Noise Y %.2f  Cb %.2f  Cr %.2f (8-bit σ)", p.profile.sigma(plane: 0) * 255, p.profile.sigma(plane: 1) * 255, p.profile.sigma(plane: 2) * 255))
        lines.append("Click to use · double-click to rename")
        return lines.joined(separator: "\n")
    }

    private func startRename(_ p: Preset) {
        draft = p.name
        renaming = p.id
        DispatchQueue.main.async { nameFocused = true }
    }

    private func commitRename(_ id: UUID) {
        model.presets.rename(id, to: draft)
        renaming = nil
    }
}

/// Camera and settings of the open clip, shown in the profile panel.
struct ClipInfoBox: View {
    let info: CaptureInfo
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 5) {
                Image(systemName: "camera").foregroundStyle(.secondary)
                Text(info.camera ?? "Unknown camera").font(.callout.weight(.medium))
            }
            if !info.summary.isEmpty {
                Text(info.summary).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
