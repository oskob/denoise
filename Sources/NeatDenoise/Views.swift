import SwiftUI
import Charts
import DenoiseCore

struct ContentView: View {
    @Bindable var model: AppModel

    @AppStorage("presetPaneOpen") private var presetPaneOpen = true

    var body: some View {
        HStack(spacing: 0) {
            if presetPaneOpen {
                PresetPane(model: model)
                    .frame(width: 270)
                Divider()
            }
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
        .navigationTitle(model.windowTitle)
        .navigationSubtitle(model.windowSubtitle)
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button { withAnimation(.easeOut(duration: 0.15)) { presetPaneOpen.toggle() } } label: { Label("Presets", systemImage: "sidebar.left") }
                    .help(presetPaneOpen ? "Hide presets" : "Show presets")
            }
            ToolbarItem(placement: .navigation) {
                Button { model.openPanel() } label: { Label("Open", systemImage: "folder") }
                    .help("Open a video, a photo (RAW, TIFF, JPEG, HEIC) or several photos of a burst (⌘O)")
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
        .sheet(isPresented: $model.modelSheet) { ModelSetupSheet(model: model) }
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
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if model.mode == .profile { ProfilePanel(model: model) } else { FilterPanel(model: model) }
                    Spacer(minLength: 0)
                }
                .padding(14)
            }
            if model.source != nil {
                Divider()
                ExportPanel(model: model).padding(14)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }
}

/// Small "?" button that shows an explanation in a popover.
struct HelpButton: View {
    let title: String
    let text: String
    @State private var shown = false
    var body: some View {
        Button { shown.toggle() } label: {
            Image(systemName: "questionmark.circle").foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
        .help("What does \(title.lowercased()) do?")
        .popover(isPresented: $shown, arrowEdge: .leading) {
            VStack(alignment: .leading, spacing: 8) {
                Text(title).font(.headline)
                Text(.init(text)).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            .padding(14)
            .frame(width: 340)
        }
    }
}

enum HelpText {
    static let neural = """
An extra, optional step for photos: an AI model (a one-step diffusion restorer, HYPIR) looks at the **denoised** image and redraws fine detail the noise hid: hair strands, eyelashes, fabric, edges. It runs on this Mac.

• **Generate** runs the model over the whole image at full resolution (about 3 minutes for 24 MP on an M1 Pro). It uses the current filter settings; generate again after large changes.
• **Blend** sets how much of it is mixed in, instantly, in the preview and the render.
• Only fine detail is taken from the model. Tone, colour and shape stay those of the classical result; the model may sharpen structure that is there but not draw new lines on smooth areas such as skin, and nothing is added in deep shadows or soft out-of-focus areas.
• **The detail is generated, not measured.** It is plausible, not proof. Check faces and text at 100%.
• Export (bottom of the panel) either bakes it in or writes it as a separate layer. Baked into a 16-bit TIFF it is blended into the image; baked into a DNG it becomes brightness per sensor pixel, so white balance and tone stay editable in your raw editor. The separate layer (<name>_ai_detail.tif) goes on top in Photoshop with blend mode Linear Light.

The model (about 1.7 GB) is set up once with **Set Up AI Model…**: built on this Mac from HYPIR's own published weights, or from a file you already have. HYPIR's licence allows non-commercial use only.
"""
    static let rawData = """
Denoises the RAW file's sensor data **before** it is turned into a colour image (demosaicing).

Straight off the sensor, noise is fine-grained and random at every pixel, which makes it easiest to tell apart from detail. Colour reconstruction smears it into small clumps and "worms" that look like texture, so denoising afterwards has to choose between leaving them and blurring detail.

• The noise profile comes from the sensor's own noise model, measured automatically from the image: there is nothing to build.
• Tested on Canon M50 files with ISO 4000-level noise added to clean ISO 100 shots: 1.3–4.4 dB better luminance and 0.4–0.7 dB better colour than denoising the developed image.
• Output can be a **DNG**: a RAW file with the denoised data that you edit like the original.

Turn it off to develop first and denoise after (with profiles and presets, as for video).
"""
    static let temporal = """
Compares each frame with its neighbours. Motion is tracked so that the same piece of the picture lines up from frame to frame. **Noise changes randomly between frames while real detail stays**, so averaging the aligned blocks removes noise without blurring. This is the strongest and most detail-preserving part of video noise reduction.

• **Radius**: frames used on each side. More is cleaner and slower.
• **Noise level**: how strongly it filters (100% = as profiled).
• **Motion thresh.**: how different a block in a neighbour frame may be and still be used. Lower it if you see ghosting or smearing on fast motion.

Photos: needs several images of a burst. A single photo has no neighbours, so it uses only the spatial filter.
"""
    static let spatial = """
Works inside one frame. Each 8×8 block is grouped with similar blocks and transformed into frequencies, and **whatever matches the profiled noise is removed** while stronger structure is kept. It handles what the temporal filter cannot: moving areas, and single photos (where similar blocks are taken from elsewhere in the same image).

• **Luma / Chroma level**: the noise level the filter assumes, relative to the profile. Raise it to remove more, lower it to keep more texture.
• **Frequencies**: the same per band, from fine grain (High) to large blotches (Ultra Low). For example, lower High to keep a fine grain while still removing colour blotches.
"""
    static let amount = """
Applied after filtering, so changes show instantly.

• **Luminance / Chrominance**: how much of the removed noise is actually taken out. 100% removes all of it; 70% brings back 30% of the **fine** grain for a natural, film-like look, while the coarse blotches (mottle) and colour blotches come back far less (under 3%), so the result stays even. Colour (chroma) noise is usually best removed completely.
• **Detail**: brings back fine texture the filter removed (hair, fabric, foliage, bark), but **only where the image has texture**. Some original grain returns with it; texture hides it, and flat areas such as skin, sky and walls stay clean. Nothing new is invented, so it can't create artifacts.
• **Sharpen**: brings back crispness lost in denoising by boosting fine detail that is **clearly above the remaining noise**, so the noise itself is not sharpened back in. Edges are protected against halos. Start around 20–40% and check at 100% zoom.
"""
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
            if let still = model.source as? StillSource, still.isRAW {
                RawDataBox(model: model, still: still)
            }
            if let still = model.source as? StillSource, still.rawData, let p = model.profile {
                Divider()
                ProfileSummary(profile: p)
                Button { model.mode = .preview } label: { Label("Adjust & Preview", systemImage: "arrow.right.circle.fill") }
                    .buttonStyle(.borderedProminent)
            } else {
                devicePanel
            }
        }
    }

    @ViewBuilder private var devicePanel: some View {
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

            if let a = model.analysis, model.selection != nil, !model.selectionDragging {
                AnalysisBox(analysis: a)
            }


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

/// RAW files: denoise the sensor data before demosaicing (on by default), with an automatic noise profile.
struct RawDataBox: View {
    @Bindable var model: AppModel
    let still: StillSource
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Toggle("Denoise RAW data (before demosaicing)", isOn: Binding(get: { model.rawDataMode }, set: { model.setRawDataMode($0) }))
                    .toggleStyle(.switch).controlSize(.small).font(.callout.weight(.medium))
                HelpButton(title: "RAW data denoising", text: HelpText.rawData)
            }
            if still.rawData, let t = still.cfa {
                Label("Noise profile measured automatically from the sensor data. No profile to build.", systemImage: "checkmark.seal.fill")
                    .font(.caption).foregroundStyle(.green).fixedSize(horizontal: false, vertical: true)
                Text(String(format: "Sensor noise: %.2f%% of white in black, %.2f%% at mid grey", sqrt(t.noise.b) * 100, sqrt(t.noise.a * 0.18 + t.noise.b) * 100))
                    .font(.caption).foregroundStyle(.secondary)
            } else if model.rawDataMode {
                Text("This camera's RAW data can't be read directly (for example X-Trans or Foveon sensors), so the image is developed first and denoised after.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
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

            if (model.source as? StillSource)?.rawData == true {
                Divider()
                Label("RAW data mode: profile from the sensor noise model", systemImage: "camera.aperture")
                    .font(.caption).foregroundStyle(.secondary)
            }

            // a single photo has no neighbouring frames: nothing to set (the spatial filter does the work)
            if !(model.source?.isStill == true && (model.source?.frameCount ?? 0) < 2) {
                Divider()
                HStack { SectionHeader(title: model.source?.isStill == true ? "Burst filter (temporal)" : "Temporal filter"); HelpButton(title: "Temporal filter", text: HelpText.temporal); Spacer(); Toggle("", isOn: $model.settings.temporalEnabled).toggleStyle(.switch).controlSize(.mini) }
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
            }
            Divider()
            HStack { SectionHeader(title: "Spatial filter"); HelpButton(title: "Spatial filter", text: HelpText.spatial); Spacer(); Toggle("", isOn: $model.settings.spatialEnabled).toggleStyle(.switch).controlSize(.mini) }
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
            HStack { SectionHeader(title: "Noise reduction amount"); HelpButton(title: "Noise reduction amount", text: HelpText.amount) }
            LabeledSlider(title: "Luminance", value: $model.settings.lumaAmount, range: 0...1,
                          help: "Lower values keep some of the original grain for a natural look.")
            LabeledSlider(title: "Chrominance", value: $model.settings.chromaAmount, range: 0...1)
            LabeledSlider(title: "Detail", value: $model.settings.detail, range: 0...1,
                          help: "Brings back fine texture (hair, fabric, foliage) that the filter removed, only where the image has texture. Flat areas stay clean.")
            LabeledSlider(title: "Sharpen", value: $model.settings.sharpen, range: 0...1,
                          help: "Sharpens details that are above the noise level (does not amplify noise).")

            if model.source?.isStill == true {
                Divider()
                NeuralPanel(model: model)
            }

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
            Button("Reset to defaults") { model.settings = FilterSettings() }
                .font(.callout)
            Text("Drag the blue rectangle to choose the preview area. ← → step frames, F toggles the filter, Space plays. Scroll wheel or pinch zooms at the cursor (+ / − / 0 keys too); middle-drag, ⌥-drag or two-finger scroll pans; double-click fits.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

// MARK: - Export

struct ExportPanel: View {
    @Bindable var model: AppModel
    @State private var showInfo = false
    var body: some View {
        let still = model.source as? StillSource
        let aiReady = still != nil && model.neuralEnabled && !model.neuralReady.isEmpty
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                SectionHeader(title: "Export")
                Spacer()
                Button { showInfo.toggle() } label: { Image(systemName: "info.circle") }
                    .buttonStyle(.borderless)
                    .popover(isPresented: $showInfo, arrowEdge: .leading) {
                        Text(info(still)).font(.callout).padding(12).frame(width: 300).fixedSize(horizontal: false, vertical: true)
                    }
            }
            if let still, still.rawData {
                row("Format") {
                    Picker("", selection: $model.stillFormat) {
                        ForEach(StillExporter.Format.allCases, id: \.self) { Text($0.title).tag($0) }
                    }.labelsHidden()
                }
            } else if let still {
                row("Format") { Text("16-bit TIFF").foregroundStyle(.secondary) }
                Text(still.isRAW
                     ? "DNG output needs RAW data mode: turn on \"Denoise RAW data\" under Prepare Noise."
                     : "DNG output is for RAW files only.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else {
                row("Format") {
                    Picker("", selection: $model.exportCodec) {
                        ForEach(OutputCodec.allCases, id: \.self) { Text($0.title).tag($0) }
                    }.labelsHidden()
                }
                Toggle(isOn: $model.exportDither) { Text("Dither 10-bit output") }
                    .toggleStyle(.checkbox).font(.callout)
                    .help("Adds a tiny triangular dither (±1 code) before rounding to 10 bit. Prevents banding in smooth gradients after heavy grading; adds no visible noise.")
            }
            if aiReady {
                row("AI detail") {
                    Picker("", selection: $model.neuralSeparate) {
                        Text("Baked in").tag(false)
                        Text("Separate layer").tag(true)
                    }.labelsHidden()
                }
                if model.neuralSeparate {
                    row("Layer space") {
                        Picker("", selection: $model.layerSpace) {
                            ForEach(StillExporter.LayerSpace.allCases, id: \.self) { Text($0.title).tag($0) }
                        }.labelsHidden()
                    }
                    .help("The colour space of the Photoshop document you put the layer in. Otherwise Photoshop converts the layer and its grey midpoint moves, which shifts the brightness.")
                }
                Text(model.neuralSeparate
                     ? "Image without AI, plus <name>_ai_detail.tif at 100 % (Blend is not applied): in Photoshop put it on top with blend mode Linear Light; opacity 100 % = Blend 1.0, mask as you like. Choose the document's colour space above (Same as image: ProPhoto, as the TIFF)."
                     : (still?.rawData == true && model.stillFormat == .dng
                        ? "Baked into the sensor data; white balance and tone stay editable."
                        : "Blended into the image."))
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Button { model.exportPanel() } label: {
                Label(model.hasCustomRange ? "Export Range…" : "Export…", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(model.profile == nil || model.exporting)
            .help(model.profile == nil ? "Build or load a noise profile first" : "Denoise and save")
        }
    }

    private func row<C: View>(_ title: String, @ViewBuilder _ content: () -> C) -> some View {
        HStack(spacing: 8) {
            Text(title).frame(width: 72, alignment: .leading)
            content()
        }
        .font(.callout)
    }

    private func info(_ still: StillSource?) -> String {
        guard let still else { return (model.source as? VideoSource).map { model.exportCodec.sizeNote(for: $0) } ?? "A new movie file." }
        if still.rawData && model.stillFormat == .dng {
            return "A RAW file with the denoised sensor data, for Lightroom, Camera Raw, Capture One or Photos. Edit it like the original. Luminance amount is applied; Detail and Sharpen are not (use your editor's), and colour, white balance and exposure are left to the editor."
        }
        if still.rawData { return "Developed like the preview: ProPhoto RGB, 16 bit per channel, with the original EXIF." }
        return still.isRAW
            ? "ProPhoto RGB, 16 bit per channel, with the original EXIF (camera, lens, ISO). The RAW is developed with its own noise reduction and sharpening off; white balance and exposure as shot."
            : "16 bit per channel in the image's own colour space, with the original EXIF."
    }
}

// MARK: - Neural Detail

struct NeuralPanel: View {
    @Bindable var model: AppModel
    var body: some View {
        let ready = model.neuralReady.contains(model.frameIndex)
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                SectionHeader(title: "Neural Detail (AI)")
                HelpButton(title: "Neural Detail", text: HelpText.neural)
                Spacer()
                if ready { Toggle("", isOn: $model.neuralEnabled).toggleStyle(.switch).controlSize(.mini).help("Blend the neural detail in") }
                if model.neuralInstalled {
                    Button { model.modelSheet = true } label: { Image(systemName: "shippingbox").foregroundStyle(.secondary) }
                        .buttonStyle(.plain).help("AI model: where it is, licences, remove")
                }
            }
            if !model.neuralInstalled {
                Text("Off: the AI model is not installed (about \(AppModel.gb(NeuralModelInstaller.installedBytes)), runs on this Mac).")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Button { model.modelSheet = true } label: { Label("Set Up AI Model…", systemImage: "arrow.down.circle") }
                    .help("Download HYPIR's published weights and build the model on this Mac, or choose a model file you already have")
            } else if model.neuralBusy {
                ProgressView(value: model.neuralProgress).controlSize(.small)
                HStack {
                    Text(model.neuralStatus).font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Cancel") { model.cancelNeural() }.controlSize(.small)
                }
            } else {
                HStack {
                    Button { model.generateNeural() } label: { Label(ready ? "Regenerate" : "Generate Neural Detail", systemImage: "sparkles") }
                        .disabled(model.profile == nil)
                        .help("Runs the AI model over the whole denoised image (a few minutes). Then blend it in with the slider.")
                    if ready {
                        Button("Discard") { model.discardNeural() }.controlSize(.small)
                    }
                }
                if ready {
                    LabeledSlider(title: "Blend", value: $model.neuralAmount, range: 0...1.5,
                                  help: "How much of the neural detail is mixed into the denoised image.")
                        .disabled(!model.neuralEnabled)
                }
                if !model.neuralStatus.isEmpty {
                    Text(model.neuralStatus).font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .onAppear { model.neuralInstalled = NeuralDetail.isInstalled }
    }
}

/// Download / install / remove the Neural Detail model.
struct ModelSetupSheet: View {
    @Bindable var model: AppModel
    private let labelWidth: CGFloat = 92

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            // header
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: "sparkles")
                    .font(.system(size: 26, weight: .medium))
                    .foregroundStyle(.tint)
                    .frame(width: 44, height: 44)
                    .background(Color.accentColor.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                VStack(alignment: .leading, spacing: 4) {
                    Text(model.neuralInstalled ? "AI Model" : "Set Up the AI Model").font(.title3.weight(.semibold))
                    Text("Neural Detail uses **HYPIR**, a one-step image restorer built on Stable Diffusion 2.1, converted to Core ML. It runs entirely on this Mac: no image leaves it.")
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            // facts
            VStack(alignment: .leading, spacing: 10) {
                if !model.neuralInstalled {
                    row("Download") {
                        Text("\(AppModel.gb(NeuralModelBuilder.weightBytes)) of weights from Hugging Face, plus Python and PyTorch (about 1\u{00A0}GB, removed after building)")
                        Text("lxq007/HYPIR (the HYPIR authors) and sd2-community (Stable Diffusion 2.1 base)")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    row("Free space") { Text("About \(AppModel.gb(NeuralModelBuilder.requiredFreeBytes)) while building, \(AppModel.gb(NeuralModelInstaller.installedBytes)) afterwards") }
                } else {
                    row("Size") { Text(AppModel.gb(NeuralModelInstaller.installedBytes)) }
                }
                row("Location") {
                    HStack(spacing: 8) {
                        Text("~/Library/Application Support/Denoise/Models")
                            .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                        Spacer(minLength: 8)
                        Button("Show in Finder") {
                            let f = NeuralDetail.modelsFolder
                            try? FileManager.default.createDirectory(at: f, withIntermediateDirectories: true)
                            NSWorkspace.shared.activateFileViewerSelecting([model.neuralInstalled ? NeuralDetail.compiledURL : f])
                        }.controlSize(.small)
                    }
                }
                row("Licences") {
                    HStack(spacing: 6) {
                        Link("HYPIR", destination: NeuralModelInstaller.licenceHYPIR)
                        Text("non-commercial use only").foregroundStyle(.secondary)
                        Text("·").foregroundStyle(.tertiary)
                        Link("Stable Diffusion 2.1", destination: NeuralModelInstaller.licenceSD)
                        Text("Open RAIL++-M").foregroundStyle(.secondary)
                    }
                    .lineLimit(1)
                }
            }
            .font(.callout)
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))

            if !model.neuralInstalled {
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    Text("HYPIR's licence allows **non-commercial use only**: no processing of images for sale and no commercial products or services (for those, contact SupPixel). Building the model means accepting both licences.")
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .font(.callout)
                .padding(14)
                .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))

                Text("**Download & Build** gets the original weights from [huggingface.co/lxq007/HYPIR](https://huggingface.co/lxq007/HYPIR) and [huggingface.co/sd2-community/stable-diffusion-2-1-base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base), converts them on this Mac (about 10 minutes, depending on the connection), installs the model and deletes everything else. Already have a converted model? **Choose File…** takes a .mlpackage, a .mlmodelc or a .zip holding one.")
                    .font(.callout).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if model.modelBusy || !model.modelStatus.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    if model.modelBusy {
                        if let p = model.modelProgress { ProgressView(value: p) } else { ProgressView().progressViewStyle(.linear) }
                    }
                    if !model.modelStatus.isEmpty {
                        Text(model.modelStatus).font(.callout).foregroundStyle(model.modelBusy ? Color.secondary : Color.orange)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                    }
                }
            }

            HStack(spacing: 10) {
                if model.neuralInstalled {
                    Button("Remove Model", role: .destructive) { model.removeModel() }
                    Spacer()
                    Button("Done") { model.modelSheet = false }.keyboardShortcut(.defaultAction)
                } else if model.modelBusy {
                    Spacer()
                    Button("Cancel") { model.cancelModelSetup() }.disabled(!model.modelCancellable)
                } else {
                    Button("Close") { model.modelSheet = false }.keyboardShortcut(.cancelAction)
                    Spacer()
                    Button("Choose File…") { model.chooseModelFile() }
                    Button("Download & Build") { model.buildModel() }.keyboardShortcut(.defaultAction)
                }
            }
            .controlSize(.large)
        }
        .padding(24)
        .frame(width: 600)
        .interactiveDismissDisabled(model.modelBusy)
    }

    /// Label on the left (on the first line's baseline), content filling the rest of the width.
    private func row<C: View>(_ title: String, @ViewBuilder _ content: () -> C) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 14) {
            Text(title).foregroundStyle(.secondary)
                .frame(width: labelWidth, alignment: .leading)
            VStack(alignment: .leading, spacing: 3) { content() }
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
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
            // stills: no timeline for a single image; a burst keeps its strip to pick images, without in/out points
            if !model.thumbnails.isEmpty, let src = model.source, !(src.isStill && src.frameCount < 2) {
                let still = src.isStill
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
                        let custom = model.hasCustomRange && !still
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
                        if !still {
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
                if let src = model.source, src.isStill {
                    if src.frameCount > 1 {
                        Button { model.step(-1) } label: { Image(systemName: "chevron.left") }.buttonStyle(.borderless).help("Previous image (←)")
                        Button { model.step(1) } label: { Image(systemName: "chevron.right") }.buttonStyle(.borderless).help("Next image (→)")
                        Text("image \(model.frameIndex + 1) of \(src.frameCount)").font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    }
                } else if let src = model.source {
                Button { model.step(-1) } label: { Image(systemName: "backward.frame.fill") }.buttonStyle(.borderless)
                Button { model.step(1) } label: { Image(systemName: "forward.frame.fill") }.buttonStyle(.borderless)
                Text(model.timecode).font(.callout.monospacedDigit())
                    Text("frame \(model.frameIndex) / \(src.frameCount - 1)")
                        .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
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
