import SwiftUI
import AppKit
import DenoiseCore

@main
struct NeatDenoiseApp: App {
    @State private var model = AppModel()
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate

    var body: some Scene {
        WindowGroup("Denoise") {
            ContentView(model: model)
                .frame(minWidth: 1000, minHeight: 640)
                .onAppear {
                    delegate.model = model
                    let env = ProcessInfo.processInfo.environment
                    if let path = env["DENOISE_OPEN"] { model.open(url: URL(fileURLWithPath: path)) }
                    if let demo = env["DENOISE_DEMO"] { model.runDemo(demo) }
                    if env["DENOISE_MODEL_SHEET"] != nil { model.modelSheet = true }
                }
        }
        .defaultSize(width: 1500, height: 950)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open…") { model.openPanel() }.keyboardShortcut("o")
            }
            CommandGroup(after: .newItem) {
                Divider()
                Button("Import Noise Profile…") { model.loadProfile() }
                Button("Save Noise Profile…") { model.saveProfile() }.disabled(model.profile == nil)
                Divider()
                Button("Set In Point") { model.setIn() }.keyboardShortcut("i", modifiers: [])
                Button("Set Out Point") { model.setOut() }.keyboardShortcut("o", modifiers: [])
                Button("Clear In/Out") { model.clearRange() }.keyboardShortcut("x", modifiers: [.option])
                Divider()
                Button("Render Denoised Movie…") { model.exportPanel() }
                    .keyboardShortcut("e")
                    .disabled(model.profile == nil)
            }
            CommandMenu("Profile") {
                Button("Auto Profile") { model.autoProfile() }.keyboardShortcut("a", modifiers: [.command, .shift])
                Button("Build Profile from Selection") { model.buildProfile() }.keyboardShortcut(.return, modifiers: .command)
            }
            CommandMenu("View") {
                Button("Prepare Noise Profile") { model.mode = .profile }.keyboardShortcut("1")
                Button("Adjust & Preview") { if model.profile != nil { model.mode = .preview } }.keyboardShortcut("2")
                Divider()
                Button("Toggle Filter") { model.filterOn.toggle() }.keyboardShortcut("f", modifiers: [])
                Button("Zoom to Fit") { model.canvas?.zoom = nil }.keyboardShortcut("0")
                Button("Actual Size") { model.canvas?.setZoom(1) }.keyboardShortcut("=", modifiers: [.command, .option])
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var model: AppModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func application(_ application: NSApplication, open urls: [URL]) {
        if !urls.isEmpty { Task { @MainActor in self.model?.open(urls: urls) } }
    }
}
