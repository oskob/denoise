import CoreML
import CryptoKit
import Foundation

/// Getting the Neural Detail model onto the Mac: built here from HYPIR's own published weights
/// (`NeuralModelBuilder`), or from a file the user already has (a .mlpackage from scripts/neural/convert_hypir.py,
/// a compiled .mlmodelc, or a .zip holding one). Denoise does not host or redistribute the model: HYPIR's licence
/// does not allow it. Whatever the source, the model is compiled, checked against the interface
/// `NeuralDetail.generate` expects, and only then moved into `NeuralDetail.modelsFolder` as a .mlmodelc.
public enum NeuralModelInstaller {
    /// Size of the installed (compiled) model.
    public static let installedBytes: Int64 = 1_740_000_000

    public static let licenceHYPIR = URL(string: "https://github.com/oskob/denoise/blob/main/scripts/neural/licenses/LICENSE-HYPIR.txt")!
    public static let licenceSD = URL(string: "https://github.com/oskob/denoise/blob/main/scripts/neural/licenses/LICENSE-SD2-OpenRAIL%2B%2B-M.txt")!

    /// Free space on the volume of `folder` (nil when it cannot be read).
    public static func freeBytes(at folder: URL = NeuralDetail.modelsFolder) -> Int64? {
        var u = folder
        while !FileManager.default.fileExists(atPath: u.path) && u.pathComponents.count > 1 { u.deleteLastPathComponent() }
        let v = try? u.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return v?.volumeAvailableCapacityForImportantUsage
    }

    /// Installs the model from `source` (.zip, .mlpackage, .mlmodel or .mlmodelc), replacing the installed one.
    /// Blocking: call off the main thread. With `consumeSource` the archive is deleted as soon as it is unpacked.
    public static func install(from source: URL, consumeSource: Bool = false, status: (String) -> Void) throws {
        let fm = FileManager.default
        let folder = NeuralDetail.modelsFolder
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let staging = folder.appendingPathComponent(".install-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        var item = source
        if source.pathExtension.lowercased() == "zip" {
            status("Unpacking…")
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
            p.arguments = ["-x", "-k", source.path, staging.path]
            let err = Pipe()
            p.standardError = err
            try p.run()
            p.waitUntilExit()
            guard p.terminationStatus == 0 else {
                let msg = String(data: err.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                throw DenoiseError.video("Could not unpack \(source.lastPathComponent). \(msg)")
            }
            if consumeSource { try? fm.removeItem(at: source) }
            guard let found = findModel(in: staging) else {
                throw DenoiseError.video("\(source.lastPathComponent) does not contain a Core ML model (.mlpackage or .mlmodelc).")
            }
            item = found
        }

        let compiled = staging.appendingPathComponent(NeuralDetail.modelName + ".mlmodelc", isDirectory: true)
        switch item.pathExtension.lowercased() {
        case "mlpackage", "mlmodel":
            status("Compiling the model (about a minute)…")
            let tmp = try MLModel.compileModel(at: item)
            try fm.moveItem(at: tmp, to: compiled)
            if item.path.hasPrefix(staging.path) { try? fm.removeItem(at: item) }
        case "mlmodelc":
            status("Copying…")
            if item.path.hasPrefix(staging.path) { try fm.moveItem(at: item, to: compiled) } else { try fm.copyItem(at: item, to: compiled) }
        default:
            throw DenoiseError.video("Choose the model archive (.zip), a .mlpackage or a .mlmodelc.")
        }

        status("Checking the model…")
        try validate(compiled)

        NeuralDetail.unload()
        try? fm.removeItem(at: NeuralDetail.packageURL)
        try? fm.removeItem(at: NeuralDetail.compiledURL)
        try fm.moveItem(at: compiled, to: NeuralDetail.compiledURL)
    }

    /// Deletes the installed model (and any build files left by a failed build).
    public static func remove() throws {
        NeuralDetail.unload()
        let fm = FileManager.default
        try? fm.removeItem(at: NeuralModelBuilder.workFolder)
        for u in [NeuralDetail.compiledURL, NeuralDetail.packageURL] where fm.fileExists(atPath: u.path) {
            try fm.removeItem(at: u)
        }
    }

    /// Loads the compiled model and checks it has the interface `NeuralDetail.generate` uses:
    /// input "image" and output "restored", both [1, 3, tile, tile].
    static func validate(_ compiled: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        let m: MLModel
        do { m = try MLModel(contentsOf: compiled, configuration: cfg) } catch {
            throw DenoiseError.video("The model could not be loaded: \(error.localizedDescription)")
        }
        let t = NeuralDetail.tile
        func ok(_ d: MLFeatureDescription?) -> Bool {
            guard let c = d?.multiArrayConstraint else { return false }
            return c.shape.map(\.intValue) == [1, 3, t, t]
        }
        guard ok(m.modelDescription.inputDescriptionsByName["image"]),
              ok(m.modelDescription.outputDescriptionsByName["restored"]) else {
            throw DenoiseError.video("This is not the Neural Detail model: it needs an input \"image\" and an output \"restored\" of 1×3×\(t)×\(t).")
        }
    }

    /// First .mlpackage / .mlmodelc / .mlmodel below `dir` (not looking inside model bundles).
    static func findModel(in dir: URL) -> URL? {
        guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil) else { return nil }
        for case let u as URL in e {
            let ext = u.pathExtension.lowercased()
            if ext == "mlpackage" || ext == "mlmodelc" || ext == "mlmodel" { return u }
            if u.lastPathComponent == "__MACOSX" { e.skipDescendants() }
        }
        return nil
    }

    /// SHA-256 of a file, hex.
    public static func sha256(of url: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        var sha = SHA256()
        while true {
            let chunk = try autoreleasepool { try h.read(upToCount: 8 << 20) ?? Data() }
            if chunk.isEmpty { break }
            sha.update(data: chunk)
        }
        return sha.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// Builds the model on this Mac from HYPIR's own published weights, with one call:
///
/// 1. `uv` (Astral): the one on the PATH, or a pinned release downloaded from GitHub and checked by SHA-256;
/// 2. a private Python 3.12 environment with the pinned packages of scripts/neural/requirements.txt;
/// 3. scripts/neural/convert_hypir.py, which downloads the weights from Hugging Face (lxq007/HYPIR, the location
///    HYPIR's README gives, and the sd2-community mirror of Stable Diffusion 2.1 base; about 3.6 GB) and
///    converts them to a .mlpackage;
/// 4. `NeuralModelInstaller.install`: compile, check, replace the installed model.
///
/// Everything lives in `workFolder` (~/Library/Caches/Denoise/ModelBuild), deleted when the build succeeds or is
/// cancelled and kept after a failure (a retry then skips what is already downloaded; build.log is there).
public final class NeuralModelBuilder: @unchecked Sendable {
    public struct Status: Sendable {
        public var text: String
        public var progress: Double?
    }

    public static var workFolder: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Denoise/ModelBuild", isDirectory: true)
    }
    /// HYPIR_sd2.pth + the fp16 UNet, VAE and text encoder of SD 2.1 base.
    public static let weightBytes: Int64 = 3_620_000_000
    /// Peak disk use: weights, Python environment, .mlpackage, compiled model.
    public static let requiredFreeBytes: Int64 = 9_000_000_000

    static let uvVersion = "0.13.13"
#if arch(arm64)
    static let uvAsset = ("uv-aarch64-apple-darwin", "9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5")
#else
    static let uvAsset = ("uv-x86_64-apple-darwin", "3d03adbdd9f943190a6cc21042396d084f5389a2f2fdeea947616ed8f39d90f5")
#endif

    private let script: URL
    private let requirements: URL
    private let onStatus: (Status) -> Void
    private let lock = NSLock()
    private var process: Process?
    private var cancelled = false
    private var log: FileHandle?

    public init(script: URL, requirements: URL, onStatus: @escaping (Status) -> Void) {
        self.script = script
        self.requirements = requirements
        self.onStatus = onStatus
    }

    /// The converter script and its requirements: in the app bundle, or (dncli, swift run) in the source tree.
    public static func findScripts() -> (URL, URL)? {
        var dirs: [URL] = []
        if let r = Bundle.main.resourceURL { dirs.append(r) }
        var u = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
        for _ in 0..<6 { dirs.append(u.appendingPathComponent("scripts/neural")); u.deleteLastPathComponent() }
        dirs.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("scripts/neural"))
        for d in dirs {
            let s = d.appendingPathComponent("convert_hypir.py"), r = d.appendingPathComponent("requirements.txt")
            if FileManager.default.fileExists(atPath: s.path) && FileManager.default.fileExists(atPath: r.path) { return (s, r) }
        }
        return nil
    }

    public func cancel() {
        lock.lock()
        cancelled = true
        let p = process
        lock.unlock()
        if let p, p.isRunning {
            // uv and pip start children of their own
            let k = Process()
            k.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
            k.arguments = ["-TERM", "-P", String(p.processIdentifier)]
            try? k.run()
            k.waitUntilExit()
            p.terminate()
        }
    }

    private var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }
    private func checkCancelled() throws { if isCancelled { throw CancellationError() } }
    private func status(_ t: String, _ p: Double? = nil) { onStatus(Status(text: t, progress: p)) }

    /// Runs the whole build. Blocking: call off the main thread.
    public func run() throws {
        let fm = FileManager.default
        let work = Self.workFolder
        try fm.createDirectory(at: work, withIntermediateDirectories: true)
        fm.createFile(atPath: work.appendingPathComponent("build.log").path, contents: nil)
        log = try? FileHandle(forWritingTo: work.appendingPathComponent("build.log"))
        defer { try? log?.close(); log = nil }
        do {
            try build(work)
            try? fm.removeItem(at: work)
        } catch is CancellationError {
            try? log?.close(); log = nil
            try? fm.removeItem(at: work)
            throw CancellationError()
        }
    }

    /// Overall progress: the two downloads by bytes, conversion by its usual duration, then compile and check.
    static let pythonBytes: Int64 = 875_000_000          // uv's cache (828 MB) + Python 3.12 (48 MB)
    static let convertSeconds: Double = 90
    private static let steps = 4

    private func build(_ work: URL) throws {
        let fm = FileManager.default
        status("Step 1 of \(Self.steps) · Getting uv (Python installer)…", 0)
        let uv = try uvBinary(work)
        try checkCancelled()

        let env = environment(work)
        let venv = work.appendingPathComponent("venv")
        let python = venv.appendingPathComponent("bin/python")
        let pyWatch = Watch(dirs: [work.appendingPathComponent("uv-cache"), work.appendingPathComponent("python")],
                            total: Self.pythonBytes, label: "Step 1 of \(Self.steps) · Setting up Python and PyTorch", range: 0...0.18)
        status("\(pyWatch.label)…", 0)
        if !fm.fileExists(atPath: python.path) {
            try exec(uv, ["venv", "--python", "3.12", venv.path], env: env, step: "Setting up Python", watch: pyWatch)
        }
        try exec(uv, ["pip", "install", "--python", python.path, "-r", requirements.path], env: env,
                 step: "Installing PyTorch and Core ML tools", watch: pyWatch)
        try checkCancelled()

        let out = work.appendingPathComponent(NeuralDetail.modelName + ".mlpackage")
        try? fm.removeItem(at: out)
        let hfWatch = Watch(dirs: [work.appendingPathComponent("hf")], total: Self.weightBytes,
                            label: "Step 2 of \(Self.steps) · Downloading the weights from Hugging Face", range: 0.18...0.88)
        let convert = Watch(dirs: [], total: Int64(Self.convertSeconds),
                            label: "Step 3 of \(Self.steps) · Converting to Core ML (a minute or two)…", range: 0.88...0.97)
        status("\(hfWatch.label)…", hfWatch.range.lowerBound)
        try exec(python, ["-u", script.path, "--out", out.path], env: env, step: "Building the model",
                 watch: hfWatch, then: convert) { line in
            line.hasPrefix("merged LoRA") || line.hasPrefix("Loading")
        }
        try checkCancelled()
        try NeuralModelInstaller.install(from: out) { self.status("Step 4 of \(Self.steps) · \($0)", 0.97) }
    }

    /// Progress source while a tool runs: the size of `dirs` against `total` bytes, or (no dirs) the elapsed
    /// time against `total` seconds; mapped into `range` of the overall progress.
    struct Watch {
        var dirs: [URL]
        var total: Int64
        var label: String
        var range: ClosedRange<Double>
    }

    /// Environment for uv and Python: everything inside `work`, nothing from the user's own setup.
    private func environment(_ work: URL) -> [String: String] {
        let p = ProcessInfo.processInfo.environment
        return [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": p["HOME"] ?? NSHomeDirectory(),
            "TMPDIR": p["TMPDIR"] ?? NSTemporaryDirectory(),
            "LANG": "en_US.UTF-8",
            "UV_CACHE_DIR": work.appendingPathComponent("uv-cache").path,
            "UV_PYTHON_INSTALL_DIR": work.appendingPathComponent("python").path,
            "UV_PYTHON_PREFERENCE": "only-managed",
            "UV_NO_CONFIG": "1",
            "UV_LINK_MODE": "clone",
            "HF_HOME": work.appendingPathComponent("hf").path,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "TQDM_MININTERVAL": "2",
        ]
    }

    /// uv on the PATH (Homebrew, the official installer), else the pinned release, downloaded and verified.
    private func uvBinary(_ work: URL) throws -> URL {
        let home = NSHomeDirectory()
        for p in ["/opt/homebrew/bin/uv", "/usr/local/bin/uv", home + "/.local/bin/uv", home + "/.cargo/bin/uv"]
        where FileManager.default.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
        let dir = work.appendingPathComponent("uv-\(Self.uvVersion)")
        let bin = dir.appendingPathComponent(Self.uvAsset.0 + "/uv")
        if FileManager.default.isExecutableFile(atPath: bin.path) { return bin }
        let url = URL(string: "https://github.com/astral-sh/uv/releases/download/\(Self.uvVersion)/\(Self.uvAsset.0).tar.gz")!
        let tgz = work.appendingPathComponent("uv.tar.gz")
        try download(url, to: tgz)
        guard try NeuralModelInstaller.sha256(of: tgz) == Self.uvAsset.1 else {
            try? FileManager.default.removeItem(at: tgz)
            throw DenoiseError.video("The download of uv is damaged (checksum mismatch).")
        }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try exec(URL(fileURLWithPath: "/usr/bin/tar"), ["-xzf", tgz.path, "-C", dir.path], env: [:], step: "Unpacking uv")
        try? FileManager.default.removeItem(at: tgz)
        guard FileManager.default.isExecutableFile(atPath: bin.path) else { throw DenoiseError.video("uv could not be unpacked.") }
        return bin
    }

    private func download(_ url: URL, to dest: URL) throws {
        let sem = DispatchSemaphore(value: 0)
        var result: Result<URL, Error> = .failure(DenoiseError.video("Download failed."))
        let task = URLSession.shared.downloadTask(with: url) { loc, resp, err in
            if let err { result = .failure(err) }
            else if let r = resp as? HTTPURLResponse, r.statusCode != 200 { result = .failure(DenoiseError.video("Download failed (HTTP \(r.statusCode)): \(url.absoluteString)")) }
            else if let loc {
                try? FileManager.default.removeItem(at: dest)
                do { try FileManager.default.moveItem(at: loc, to: dest); result = .success(dest) } catch { result = .failure(error) }
            }
            sem.signal()
        }
        task.resume()
        while sem.wait(timeout: .now() + 0.5) == .timedOut {
            if isCancelled { task.cancel(); sem.wait(); throw CancellationError() }
        }
        _ = try result.get()
    }

    /// Runs a tool, logging its output. While it runs, `watch` reports progress; once `switchOn` returns true
    /// for a line of output, `then` takes over.
    private func exec(_ tool: URL, _ args: [String], env: [String: String], step: String,
                      watch: Watch? = nil, then: Watch? = nil, switchOn: ((String) -> Bool)? = nil) throws {
        let p = Process()
        p.executableURL = tool
        p.arguments = args
        if !env.isEmpty { p.environment = env }
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        let tailLock = NSLock()
        var tail: [String] = []
        var partial = ""
        var switched: Date?
        pipe.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            guard !d.isEmpty else { return }
            try? self.log?.write(contentsOf: d)
            partial += String(decoding: d, as: UTF8.self)
            let parts = partial.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" || $0 == "\r" })
            partial = String(parts.last ?? "")
            for l in parts.dropLast() {
                let line = l.trimmingCharacters(in: .whitespaces)
                guard !line.isEmpty else { continue }
                tailLock.lock()
                tail.append(line); if tail.count > 30 { tail.removeFirst() }
                if switched == nil, let switchOn, switchOn(line) { switched = Date() }
                tailLock.unlock()
            }
        }
        try log?.write(contentsOf: Data("\n$ \(tool.lastPathComponent) \(args.joined(separator: " "))\n".utf8))
        lock.lock()
        if cancelled { lock.unlock(); throw CancellationError() }
        process = p
        lock.unlock()
        try p.run()
        while p.isRunning {
            Thread.sleep(forTimeInterval: 1)
            tailLock.lock(); let since = switched; tailLock.unlock()
            if let since, let w = then {
                let f = min(0.99, Date().timeIntervalSince(since) / Double(max(w.total, 1)))
                status(w.label, w.range.lowerBound + f * (w.range.upperBound - w.range.lowerBound))
            } else if since == nil, let w = watch {
                var size: Int64 = 0
                for d in w.dirs { size += Self.folderSize(d) }
                let f = min(1, Double(size) / Double(max(w.total, 1)))
                status("\(w.label): \(Self.gb(min(size, w.total))) of \(Self.gb(w.total))",
                       w.range.lowerBound + f * (w.range.upperBound - w.range.lowerBound))
            }
        }
        p.waitUntilExit()
        pipe.fileHandleForReading.readabilityHandler = nil
        lock.lock(); process = nil; lock.unlock()
        try checkCancelled()
        guard p.terminationStatus == 0 else {
            tailLock.lock(); let last = tail.suffix(4).joined(separator: "\n"); tailLock.unlock()
            throw DenoiseError.video("\(step) failed (exit \(p.terminationStatus)).\n\(last)\n\nFull log: \(Self.workFolder.appendingPathComponent("build.log").path)")
        }
    }

    static func folderSize(_ dir: URL) -> Int64 {
        guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { return 0 }
        var n: Int64 = 0
        for case let u as URL in e {
            if let v = try? u.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), v.isRegularFile == true { n += Int64(v.fileSize ?? 0) }
        }
        return n
    }

    static func gb(_ b: Int64) -> String {
        let f = ByteCountFormatter()
        f.countStyle = .file
        return f.string(fromByteCount: b)
    }
}
