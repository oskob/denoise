import SwiftUI
import Charts
import DenoiseCore

struct ContentView: View {
    @Bindable var model: AppModel

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                CanvasRepresentable(model: model)
                    .frame(minWidth: 500, minHeight: 300)
                if model.mode == .profile && model.source != nil {
                    // always present (fixed height) so the image above never jumps
                    AssistStrip(model: model)
                        .frame(height: 210)
                }
                TimelineBar(model: model)
            }
            Divider()
            Sidebar(model: model)
                .frame(width: 330)
        }
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button { model.openPanel() } label: { Label("Open", systemImage: "folder") }
                    .help("Open a video file (⌘O)")
            }
            ToolbarItem(placement: .principal) {
                Picker("Mode", selection: $model.mode) {
                    ForEach(Mode.allCases) { m in Text(m.rawValue).tag(m) }
                }
                .pickerStyle(.segmented)
                .frame(width: 380)
                .disabled(model.source == nil)
            }
            ToolbarItem(placement: .primaryAction) {
                Button { model.exportPanel() } label: { Label("Render", systemImage: "square.and.arrow.up") }
                    .disabled(model.profile == nil || model.exporting)
                    .help("Denoise the whole clip and save it as a new movie")
            }
        }
        .sheet(isPresented: Binding(get: { model.exporting }, set: { _ in })) {
            ExportSheet(model: model)
        }
        .alert("Notice", isPresented: Binding(get: { model.errorMessage != nil }, set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK") { model.errorMessage = nil }
        } message: { Text(model.errorMessage ?? "") }
        .onChange(of: model.mode) { _, m in
            if m == .preview && model.profile == nil { model.mode = .profile; model.errorMessage = "Build or load a noise profile first." }
        }
    }
}

// MARK: - Sidebar

struct Sidebar: View {
    @Bindable var model: AppModel
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                if model.mode == .profile { ProfilePanel(model: model) } else { FilterPanel(model: model) }
                Spacer(minLength: 0)
            }
            .padding(14)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

struct SectionHeader: View {
    let title: String
    var body: some View {
        Text(title.uppercased()).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
    }
}

struct ProfilePanel: View {
    @Bindable var model: AppModel
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let c = model.source?.capture { ClipInfoBox(info: c) }
            SectionHeader(title: "Device Noise Profile")
            HStack {
                Button { model.autoProfile() } label: { Label("Auto Profile", systemImage: "wand.and.stars") }
                    .help("Find a featureless area automatically and build the profile from it")
                Button { model.buildProfile() } label: { Label("Build", systemImage: "hammer") }
                    .disabled(model.selection == nil || !(model.analysis?.isUsable ?? false))
                    .keyboardShortcut(.return, modifiers: [.command])
                    .help("Build the profile from the selected area (⌘↩)")
            }
            .disabled(model.frame == nil || model.profileBusy)
            HStack {
                Button("Save…") { model.saveProfile() }.disabled(model.profile == nil)
                    .help("Save the current profile as a file. The name defaults to camera and ISO.")
                if model.profileBusy { ProgressView().controlSize(.small) }
            }
            Toggle("Brightness-adaptive (analyze whole frame)", isOn: $model.fitBrightness)
                .help("Measure how the noise level depends on brightness using flat blocks across the frame. Recommended: noise is usually much stronger in shadows.")
                .font(.callout)

            if model.selection == nil && model.profile == nil {
                Text("Drag a rectangle over a flat, featureless area with visible noise — a wall, sky or out-of-focus background (at least 128×128 recommended). Or press Auto Profile.")
                    .font(.callout).foregroundStyle(.secondary)
            }

            if let a = model.analysis, model.selection != nil {
                AnalysisBox(analysis: a)
            }

            Divider()
            PresetDrawer(model: model)

            if let p = model.profile {
                Divider()
                ProfileSummary(profile: p)
                Button { model.mode = .preview } label: { Label("Adjust & Preview", systemImage: "arrow.right.circle.fill") }
                    .buttonStyle(.borderedProminent)
            } else {
                Text("profile not ready").font(.callout).foregroundStyle(.red)
            }
        }
    }
}

struct AnalysisBox: View {
    let analysis: RegionAnalysis
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Selected area").font(.callout.weight(.medium))
                Spacer()
                Text("\(analysis.rect.w)×\(analysis.rect.h)").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
            if analysis.isUsable {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                    GridRow {
                        Text("Noise").foregroundStyle(.secondary)
                        ForEach(0..<3, id: \.self) { p in
                            Text(String(format: "%@ %.2f", NoiseProfile.planeNames[p], analysis.sigma8[p])).monospacedDigit()
                        }
                    }
                    GridRow {
                        Text("Uniform").foregroundStyle(.secondary)
                        ForEach(0..<3, id: \.self) { p in
                            let u = analysis.uniformity[p]
                            Text(u <= 1 ? "✓" : String(format: "×%.2f", u)).foregroundStyle(u <= 1 ? .green : .orange)
                        }
                    }
                }
                .font(.caption)
            }
            ForEach(analysis.warnings.filter { $0 != .noTemporalCheck }, id: \.self) { w in
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: w.isError ? "xmark.octagon.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(w.isError ? .red : .yellow)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(w.title).font(.callout.weight(.medium))
                        Text(w.help).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            if analysis.isGood {
                Label("Good profiling area", systemImage: "checkmark.seal.fill").foregroundStyle(.green).font(.callout)
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
    }
}

struct ProfileSummary: View {
    let profile: NoiseProfile
    private let colors: [Color] = [.gray, .blue, .red]

    struct BandPoint: Identifiable { let id = UUID(); let channel: String; let band: String; let level: Float }
    struct CurvePoint: Identifiable { let id = UUID(); let channel: String; let luma: Float; let sigma: Float }

    var bandPoints: [BandPoint] {
        var out: [BandPoint] = []
        for p in 0..<3 {
            let lv = profile.bandLevels(plane: p)
            for (i, v) in lv.enumerated() where i < FrequencyBand.allCases.count {
                out.append(BandPoint(channel: NoiseProfile.planeNames[p], band: FrequencyBand(rawValue: i)!.title, level: v))
            }
        }
        return out
    }

    var curvePoints: [CurvePoint] {
        var out: [CurvePoint] = []
        for p in 0..<3 {
            let s0 = profile.sigma(plane: p) * 255
            for i in stride(from: 0, to: NoiseProfile.lutSize, by: 3) {
                let L = Float(i) / Float(NoiseProfile.lutSize - 1)
                out.append(CurvePoint(channel: NoiseProfile.planeNames[p], luma: L, sigma: s0 * sqrt(profile.gainAt(plane: p, luma: L))))
            }
        }
        return out
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                Text("Profile ready").font(.callout.weight(.semibold))
                Spacer()
                Text(profile.brightnessAdaptive ? "adaptive" : "single level").font(.caption).foregroundStyle(.secondary)
            }
            Text("Noise by frequency (8-bit σ)").font(.caption).foregroundStyle(.secondary)
            Chart(bandPoints) { pt in
                BarMark(x: .value("Band", pt.band), y: .value("σ", pt.level))
                    .foregroundStyle(by: .value("Channel", pt.channel))
                    .position(by: .value("Channel", pt.channel))
            }
            .chartForegroundStyleScale(["Y": Color.gray, "Cb": Color.blue, "Cr": Color.red])
            .frame(height: 120)
            Text("Noise vs brightness (8-bit σ)").font(.caption).foregroundStyle(.secondary)
            Chart(curvePoints) { pt in
                LineMark(x: .value("Brightness", pt.luma), y: .value("σ", pt.sigma))
                    .foregroundStyle(by: .value("Channel", pt.channel))
            }
            .chartForegroundStyleScale(["Y": Color.gray, "Cb": Color.blue, "Cr": Color.red])
            .chartXScale(domain: 0...1)
            .frame(height: 110)
        }
    }
}

// MARK: - Filter settings

struct LabeledSlider: View {
    let title: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    var format: (Float) -> String = { String(format: "%.0f%%", $0 * 100) }
    var help: String = ""
    var body: some View {
        HStack(spacing: 8) {
            Text(title).frame(width: 96, alignment: .leading).lineLimit(1)
            Slider(value: $value, in: range)
            Text(format(value)).monospacedDigit().frame(width: 46, alignment: .trailing).foregroundStyle(.secondary)
        }
        .font(.callout)
        .help(help)
    }
}

struct FilterPanel: View {
    @Bindable var model: AppModel
    @State private var showBands = false

    private func bandBinding(_ chroma: Bool, _ i: Int) -> Binding<Float> {
        Binding(get: { chroma ? model.settings.chromaLevels[i] : model.settings.lumaLevels[i] },
                set: { v in if chroma { model.settings.chromaLevels[i] = v } else { model.settings.lumaLevels[i] = v } })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Toggle(isOn: $model.filterOn) { Text("Show filtered") }
                    .toggleStyle(.switch)
                    .help("Toggle between filtered and original in the preview rectangle (F)")
                Spacer()
                if model.previewBusy { ProgressView().controlSize(.small) }
                if let t = model.previewTime { Text(String(format: "%.0f ms", t * 1000)).font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
            }
            HStack {
                Button { model.fullFramePreview() } label: { Label("Full frame", systemImage: "rectangle.dashed") }
                Button { model.togglePlay() } label: { Label(model.playing ? "Stop" : "Play", systemImage: model.playing ? "stop.fill" : "play.fill") }
                    .help("Step through frames with filtering (Space)")
            }

            Divider()
            PresetDrawer(model: model)

            Divider()
            HStack { SectionHeader(title: "Temporal filter"); Spacer(); Toggle("", isOn: $model.settings.temporalEnabled).toggleStyle(.switch).controlSize(.mini) }
            Group {
                HStack(spacing: 8) {
                    Text("Radius").frame(width: 96, alignment: .leading)
                    Picker("", selection: $model.settings.temporalRadius) {
                        ForEach(1...5, id: \.self) { Text("\($0)").tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }
                .font(.callout)
                .help("Frames used on each side of the current frame. More frames = stronger denoising, slower.")
                LabeledSlider(title: "Noise level", value: $model.settings.temporalStrength, range: 0.3...2.5,
                              help: "Scales the profile noise level for the temporal components (100% = as profiled).")
                LabeledSlider(title: "Motion thresh.", value: $model.settings.motionThreshold, range: 0.2...3,
                              help: "How different a motion-compensated block in a neighbour frame may be and still be used. Lower = safer with fast motion, higher = stronger.")
            }
            .disabled(!model.settings.temporalEnabled)

            Divider()
            HStack { SectionHeader(title: "Spatial filter"); Spacer(); Toggle("", isOn: $model.settings.spatialEnabled).toggleStyle(.switch).controlSize(.mini) }
            Group {
                LabeledSlider(title: "Luma level", value: Binding(get: { model.settings.lumaLevels[0] }, set: { v in
                    let d = v / max(model.settings.lumaLevels[0], 0.01)
                    model.settings.lumaLevels = model.settings.lumaLevels.map { min(4, max(0.1, $0 * d)) } }), range: 0.25...3,
                              help: "Noise level of the luminance channel relative to the profile.")
                LabeledSlider(title: "Chroma level", value: Binding(get: { model.settings.chromaLevels[0] }, set: { v in
                    let d = v / max(model.settings.chromaLevels[0], 0.01)
                    model.settings.chromaLevels = model.settings.chromaLevels.map { min(4, max(0.1, $0 * d)) } }), range: 0.25...3,
                              help: "Noise level of the color channels relative to the profile.")
                DisclosureGroup("Frequencies", isExpanded: $showBands) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Luminance").font(.caption).foregroundStyle(.secondary)
                        ForEach(FrequencyBand.allCases, id: \.rawValue) { b in
                            LabeledSlider(title: b.title, value: bandBinding(false, b.rawValue), range: 0.1...4)
                        }
                        Text("Chrominance").font(.caption).foregroundStyle(.secondary)
                        ForEach(FrequencyBand.allCases, id: \.rawValue) { b in
                            LabeledSlider(title: b.title, value: bandBinding(true, b.rawValue), range: 0.1...4)
                        }
                    }
                    .padding(.top, 4)
                }
                .font(.callout)
            }
            .disabled(!model.settings.spatialEnabled)

            Divider()
            SectionHeader(title: "Noise reduction amount")
            LabeledSlider(title: "Luminance", value: $model.settings.lumaAmount, range: 0...1,
                          help: "Lower values keep some of the original grain for a natural look.")
            LabeledSlider(title: "Chrominance", value: $model.settings.chromaAmount, range: 0...1)
            LabeledSlider(title: "Sharpen", value: $model.settings.sharpen, range: 0...1,
                          help: "Sharpens details that are above the noise level (does not amplify noise).")

            Divider()
            SectionHeader(title: "General")
            HStack(spacing: 8) {
                Text("Quality").frame(width: 96, alignment: .leading)
                Picker("", selection: $model.settings.quality) {
                    ForEach(FilterQuality.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                .labelsHidden()
            }
            .font(.callout)
            HStack(spacing: 8) {
                Text("Output").frame(width: 96, alignment: .leading)
                Picker("", selection: $model.exportCodec) {
                    ForEach(OutputCodec.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                .labelsHidden()
            }
            .font(.callout)
            Toggle(isOn: $model.exportDither) {
                Text("Dither 10-bit output")
            }
            .toggleStyle(.checkbox).font(.callout)
            .help("Adds a tiny triangular dither (±1 code) before rounding to 10 bit. Prevents banding in smooth gradients after heavy grading; adds no visible noise. Export only.")
            if let src = model.source {
                Text(model.exportCodec.sizeNote(for: src)).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Button("Reset to defaults") { model.settings = FilterSettings() }
                .font(.callout)
            Text("Drag the blue rectangle to choose the preview area. ← → step frames, F toggles the filter, Space plays. Scroll wheel or pinch zooms at the cursor (+ / − / 0 keys too); middle-drag, ⌥-drag or two-finger scroll pans; double-click fits.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

// MARK: - Profile assist strip

struct AssistStrip: View {
    var model: AppModel
    private let titles = ["Y Enhanced", "Cr Enhanced", "Cb Enhanced"]
    var body: some View {
        HStack(spacing: 2) {
            if model.assistImages.isEmpty {
                ForEach(titles, id: \.self) { t in
                    ZStack(alignment: .bottomTrailing) {
                        Color(white: 0.12)
                        Text(t).font(.caption2.weight(.semibold)).foregroundStyle(.secondary).padding(5)
                    }
                }
                .overlay(alignment: .center) { EmptyView() }
            }
            ForEach(Array(model.assistImages.enumerated()), id: \.offset) { i, img in
                GeometryReader { geo in
                    ZStack(alignment: .bottomTrailing) {
                        Image(decorative: img, scale: 1)
                            .resizable()
                            .interpolation(.none)
                            .aspectRatio(contentMode: .fit)
                            .frame(width: geo.size.width, height: geo.size.height)
                        if let s = model.assistSelection {
                            let fit = fitRect(img: CGSize(width: img.width, height: img.height), in: geo.size)
                            Rectangle()
                                .stroke(Color(white: 0.85), lineWidth: 3)
                                .frame(width: s.width * fit.width, height: s.height * fit.height)
                                .position(x: fit.minX + (s.midX) * fit.width, y: fit.minY + s.midY * fit.height)
                        }
                        Text(titles[min(i, 2)]).font(.caption2.weight(.semibold)).foregroundStyle(.white)
                            .shadow(radius: 2).padding(5)
                    }
                    .clipped()
                    .onAppear { model.assistAspect = geo.size.width / max(geo.size.height, 1) }
                    .onChange(of: geo.size) { _, sz in model.assistAspect = sz.width / max(sz.height, 1) }
                }
            }
        }
        .overlay {
            if model.assistImages.isEmpty {
                Text("Profile Assist — select an area of at least 64×64 pixels")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
        .background(Color.black)
        .help("Profile Assist: contrast-enhanced detail around the selection. A good profile area looks like even, featureless grain in all three channels.")
    }

    /// Rect of an aspect-fit image inside a container of `size`.
    func fitRect(img: CGSize, in size: CGSize) -> CGRect {
        let s = min(size.width / img.width, size.height / img.height)
        let w = img.width * s, h = img.height * s
        return CGRect(x: (size.width - w) / 2, y: (size.height - h) / 2, width: w, height: h)
    }
}

// MARK: - Timeline

struct TimelineBar: View {
    @Bindable var model: AppModel
    @State private var scrub: Double = 0
    @State private var dragging = false
    @State private var moveStart: ClosedRange<Int>?

    var body: some View {
        VStack(spacing: 6) {
            if !model.thumbnails.isEmpty, let src = model.source {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        HStack(spacing: 1) {
                            ForEach(Array(model.thumbnails.enumerated()), id: \.offset) { _, t in
                                Image(decorative: t, scale: 1).resizable().aspectRatio(contentMode: .fill)
                                    .frame(width: max(1, geo.size.width / CGFloat(model.thumbnails.count) - 1), height: 40).clipped()
                            }
                        }
                        let span = CGFloat(max(1, src.frameCount - 1))
                        let W = geo.size.width
                        let frameAt = { (x: CGFloat) -> Int in Int((max(0, min(1, x / W)) * span).rounded()) }
                        let r = model.exportRange ?? 0...(src.frameCount - 1)
                        let x0 = CGFloat(r.lowerBound) / span * W
                        let x1 = CGFloat(r.upperBound) / span * W
                        let custom = model.hasCustomRange
                        if custom {
                            // dim what is outside the export range
                            Rectangle().fill(Color.black.opacity(0.6)).frame(width: max(0, x0), height: 46)
                            Rectangle().fill(Color.black.opacity(0.6)).frame(width: max(0, W - x1), height: 46).offset(x: x1)
                            Rectangle().stroke(Color.yellow, lineWidth: 2).frame(width: max(2, x1 - x0), height: 44).offset(x: x0)
                            // grab bar along the top: drag to move the whole range
                            RangeMoveBar()
                                .frame(width: max(0, x1 - x0 - 24), height: 8)
                                .offset(x: x0 + 12, y: -19)
                                .highPriorityGesture(DragGesture(minimumDistance: 1, coordinateSpace: .named("timeline"))
                                    .onChanged { g in
                                        if moveStart == nil { moveStart = r }
                                        let d = Int((g.translation.width / W * span).rounded())
                                        if let st = moveStart { model.moveRange(from: st, by: d) }
                                    }
                                    .onEnded { _ in moveStart = nil; model.scrubEnded() })
                                .help("Drag to move the export range")
                        }
                        let x = CGFloat(model.frameIndex) / span * W
                        Rectangle().fill(Color.accentColor).frame(width: 2, height: 46).offset(x: x - 1)
                        // in / out handles
                        RangeHandle(isIn: true, active: custom)
                            .offset(x: x0)
                            .highPriorityGesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("timeline"))
                                .onChanged { g in model.dragIn(to: frameAt(g.location.x)) }
                                .onEnded { _ in model.scrubEnded() })
                            .help("Drag to set the export start (I)")
                        RangeHandle(isIn: false, active: custom)
                            .offset(x: x1 - RangeHandle.width)
                            .highPriorityGesture(DragGesture(minimumDistance: 0, coordinateSpace: .named("timeline"))
                                .onChanged { g in model.dragOut(to: frameAt(g.location.x)) }
                                .onEnded { _ in model.scrubEnded() })
                            .help("Drag to set the export end (O)")
                    }
                    .coordinateSpace(name: "timeline")
                    .contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { g in
                        let f = Int((max(0, min(1, g.location.x / geo.size.width))) * CGFloat(src.frameCount - 1))
                        model.scrub(to: f)
                    }.onEnded { _ in model.scrubEnded() })
                }
                .frame(height: 46)
            }
            HStack(spacing: 10) {
                Button { model.step(-1) } label: { Image(systemName: "backward.frame.fill") }.buttonStyle(.borderless)
                Button { model.step(1) } label: { Image(systemName: "forward.frame.fill") }.buttonStyle(.borderless)
                Text(model.timecode).font(.callout.monospacedDigit())
                if let src = model.source {
                    Text("frame \(model.frameIndex) / \(src.frameCount - 1)").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    Divider().frame(height: 16)
                    Button { model.setIn() } label: { Label("In", systemImage: "arrow.right.to.line") }
                        .buttonStyle(.borderless).help("Set export start at the current frame (I)")
                    Button { model.setOut() } label: { Label("Out", systemImage: "arrow.left.to.line") }
                        .buttonStyle(.borderless).help("Set export end at the current frame (O)")
                    if model.hasCustomRange, let r = model.exportRange {
                        Button { model.loadFrame(r.lowerBound) } label: {
                            Text("\(model.frameTimecode(r.lowerBound)) – \(model.frameTimecode(r.upperBound))  (\(AppModel.duration(Double(r.count) / src.fps)))")
                                .font(.callout.monospacedDigit()).foregroundStyle(.yellow)
                        }
                        .buttonStyle(.borderless).help("Export range — click to jump to its start")
                        Button { model.clearRange() } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.borderless).help("Clear in/out points (X) — render the whole clip")
                    }
                }
                Spacer()
                Text(model.status).font(.callout).foregroundStyle(.secondary).lineLimit(1)
                Divider().frame(height: 16)
                HStack(spacing: 4) {
                    Image(systemName: "sun.max").foregroundStyle(model.viewBrightness > 0 ? Color.yellow : Color.secondary)
                    Slider(value: $model.viewBrightness, in: 0...4).frame(width: 110).controlSize(.small)
                    Text(model.viewBrightness > 0 ? String(format: "+%.1f", model.viewBrightness) : "off")
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 26, alignment: .leading)
                }
                .help("View brightness: lifts shadows in the viewer only, so dark noise is easier to see. Does not affect the profile or the render. Double-click to reset.")
                .onTapGesture(count: 2) { model.viewBrightness = 0 }
                Divider().frame(height: 16)
                HStack(spacing: 2) {
                    Button { model.canvas?.zoomStep(-1) } label: { Image(systemName: "minus.magnifyingglass") }
                        .buttonStyle(.borderless).help("Zoom out (−)")
                    Menu {
                        Button("Fit (0)") { model.canvas?.zoom = nil }
                        Divider()
                        ForEach([0.25, 0.5, 1, 2, 4, 8], id: \.self) { z in
                            Button("\(Int(z * 100))%") { model.canvas?.setZoom(CGFloat(z)) }
                        }
                    } label: {
                        Text(model.zoomFactor.map { "\(Int(($0 * 100).rounded()))%" } ?? "Fit")
                            .font(.caption.monospacedDigit()).frame(width: 40)
                    }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .help("Zoom level. Scroll wheel zooms at the cursor; middle-drag or ⌥-drag pans")
                    Button { model.canvas?.zoomStep(1) } label: { Image(systemName: "plus.magnifyingglass") }
                        .buttonStyle(.borderless).help("Zoom in (+)")
                    Button { model.canvas?.zoom = nil } label: { Image(systemName: "arrow.up.left.and.down.right.and.arrow.up.right.and.down.left") }
                        .buttonStyle(.borderless).help("Fit to window (0)")
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color(nsColor: .underPageBackgroundColor))
    }
}

/// Grip on an edge of the export range.
struct RangeHandle: View {
    static let width: CGFloat = 9
    let isIn: Bool
    let active: Bool
    var body: some View {
        UnevenRoundedRectangle(topLeadingRadius: isIn ? 3 : 0, bottomLeadingRadius: isIn ? 3 : 0,
                               bottomTrailingRadius: isIn ? 0 : 3, topTrailingRadius: isIn ? 0 : 3)
            .fill(Color.yellow.opacity(active ? 1 : 0.55))
            .overlay(
                VStack(spacing: 2) { ForEach(0..<3, id: \.self) { _ in Rectangle().fill(Color.black.opacity(0.55)).frame(width: 3, height: 1) } }
            )
            .frame(width: Self.width, height: 46)
            .contentShape(Rectangle().inset(by: -4))
            .onHover { inside in if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() } }
    }
}

/// Grip bar along the top of the export range for moving it.
struct RangeMoveBar: View {
    var body: some View {
        Capsule().fill(Color.yellow.opacity(0.9))
            .frame(height: 5)
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .onHover { inside in if inside { NSCursor.openHand.push() } else { NSCursor.pop() } }
    }
}

// MARK: - Export

struct ExportSheet: View {
    var model: AppModel
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(model.hasCustomRange ? "Rendering selected range" : "Rendering").font(.headline)
            ProgressView(value: model.exportProgress)
            Text(model.exportStatus).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { model.cancelExport() }
            }
        }
        .padding(20)
        .frame(width: 420)
    }
}
