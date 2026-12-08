import Foundation
import Metal

public enum DenoiseError: Error, LocalizedError {
    case noMetal
    case shader(String)
    case video(String)
    case profile(String)

    public var errorDescription: String? {
        switch self {
        case .noMetal: return "Metal is not available on this Mac."
        case .shader(let s): return "Shader error: \(s)"
        case .video(let s): return s
        case .profile(let s): return s
        }
    }
}

/// Shared Metal state: device, queue and compiled pipelines.
public final class GPU: @unchecked Sendable {
    public static let shared: GPU = {
        do { return try GPU() } catch { fatalError("Metal init failed: \(error)") }
    }()

    public let device: MTLDevice
    public let queue: MTLCommandQueue
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private var variants: [String: MTLComputePipelineState] = [:]
    private let variantLock = NSLock()

    /// Orthonormal 8x8 DCT-II matrix C[u][x].
    public let dctBuffer: MTLBuffer
    /// Kaiser window (beta = 2) for aggregation.
    public let windowBuffer: MTLBuffer
    /// Orthonormal group (temporal / non-local) DCT matrices for n = 1...16, packed.
    public let tdctBuffer: MTLBuffer

    init() throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else { throw DenoiseError.noMetal }
        device = dev
        queue = q
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        let lib: MTLLibrary
        do { lib = try dev.makeLibrary(source: shaderSource, options: opts) } catch {
            throw DenoiseError.shader("\(error)")
        }
        for name in ["unpack16", "unpack8", "pack16", "to_bgra8", "crop", "down2", "up2add", "sub", "blend", "blur121",
                     "sharpen", "me_search", "match_patches", "filter3d", "normalize_acc", "match_spatial", "detail_recover", "grain_mix"] {
            guard let f = lib.makeFunction(name: name) else { throw DenoiseError.shader("missing \(name)") }
            pipelines[name] = try dev.makeComputePipelineState(function: f)
        }
        let dct = DCT8.matrix
        dctBuffer = dev.makeBuffer(bytes: dct, length: 64 * 4, options: .storageModeShared)!
        windowBuffer = dev.makeBuffer(bytes: DCT8.kaiserWindow(beta: 2.0), length: 64 * 4, options: .storageModeShared)!
        var t: [Float] = []
        for n in 1...16 {
            for m in 0..<n {
                for j in 0..<n {
                    let s = m == 0 ? sqrt(1.0 / Double(n)) : sqrt(2.0 / Double(n))
                    t.append(Float(s * cos(Double.pi * Double(2 * j + 1) * Double(m) / Double(2 * n))))
                }
            }
        }
        tdctBuffer = dev.makeBuffer(bytes: t, length: t.count * 4, options: .storageModeShared)!
    }

    func pipeline(_ name: String) -> MTLComputePipelineState { pipelines[name]! }

    /// Patch kernels compiled with threadgroup arrays sized for `maxFrames` (higher occupancy
    /// for small temporal windows).
    /// Mixed-precision patch kernels (FP16 storage/transforms, FP32 statistics). Experimental.
    public var useHalf = ProcessInfo.processInfo.environment["DN_HALF"] != nil

    func patchPipeline(_ name: String, maxFrames: Int) -> MTLComputePipelineState {
        let n = [3, 5, 7, 9, 11, 16].first { $0 >= maxFrames } ?? 16
        let h = useHalf ? "h" : ""
        let key = "\(name)#\(n)\(h)"
        variantLock.lock(); defer { variantLock.unlock() }
        if let p = variants[key] { return p }
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_0
        var macros: [String: NSObject] = ["MAXF_OVERRIDE": NSNumber(value: n)]
        if useHalf { macros["USE_HALF"] = NSNumber(value: 1) }
        opts.preprocessorMacros = macros
        let lib = try! device.makeLibrary(source: shaderSource, options: opts)
        for fn in ["match_patches", "filter3d"] {
            variants["\(fn)#\(n)\(h)"] = try! device.makeComputePipelineState(function: lib.makeFunction(name: fn)!)
        }
        return variants[key]!
    }

    public func buffer(floats: Int) -> MTLBuffer {
        device.makeBuffer(length: max(floats, 1) * 4, options: .storageModeShared)!
    }

    public func buffer(bytes: Int) -> MTLBuffer {
        device.makeBuffer(length: max(bytes, 4), options: .storageModeShared)!
    }

    // MARK: dispatch helpers

    func dispatch2D(_ enc: MTLComputeCommandEncoder, _ name: String, w: Int, h: Int) {
        let p = pipeline(name)
        enc.setComputePipelineState(p)
        let tw = 16, th = 16
        enc.dispatchThreads(MTLSize(width: max(w, 1), height: max(h, 1), depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tw, height: th, depth: 1))
    }

    func dispatch1D(_ enc: MTLComputeCommandEncoder, _ name: String, n: Int) {
        let p = pipeline(name)
        enc.setComputePipelineState(p)
        enc.dispatchThreads(MTLSize(width: max(n, 1), height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(256, p.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
    }

    func dispatchGroups(_ enc: MTLComputeCommandEncoder, _ name: String, gw: Int, gh: Int, maxFrames: Int = 11) {
        enc.setComputePipelineState(patchPipeline(name, maxFrames: maxFrames))
        enc.dispatchThreadgroups(MTLSize(width: gw, height: gh, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    }
}

public enum DCT8 {
    /// C[u][x] row-major, orthonormal.
    public static let matrix: [Float] = {
        var m = [Float](repeating: 0, count: 64)
        for u in 0..<8 {
            let s = u == 0 ? sqrt(1.0 / 8.0) : sqrt(2.0 / 8.0)
            for x in 0..<8 {
                m[u * 8 + x] = Float(s * cos(Double.pi * Double(2 * x + 1) * Double(u) / 16.0))
            }
        }
        return m
    }()

    static func kaiserWindow(beta: Double) -> [Float] {
        func i0(_ x: Double) -> Double {
            var sum = 1.0, term = 1.0
            for k in 1..<30 { term *= (x / (2.0 * Double(k))) * (x / (2.0 * Double(k))); sum += term }
            return sum
        }
        var w1 = [Double](repeating: 0, count: 8)
        for n in 0..<8 {
            let r = 2.0 * Double(n) / 7.0 - 1.0
            w1[n] = i0(beta * sqrt(max(0, 1 - r * r))) / i0(beta)
        }
        var w = [Float](repeating: 0, count: 64)
        for y in 0..<8 { for x in 0..<8 { w[y * 8 + x] = Float(w1[x] * w1[y]) } }
        return w
    }

    /// Forward 2D DCT of an 8x8 block (CPU), allocation free.
    @inline(__always)
    static func forward(_ src: UnsafePointer<Float>, stride: Int, out: UnsafeMutablePointer<Float>) {
        withUnsafeTemporaryAllocation(of: Float.self, capacity: 64) { tmp in
            matrixPtr.withMemoryRebound(to: Float.self, capacity: 64) { C in
                for y in 0..<8 {
                    let row = src + y * stride
                    for u in 0..<8 {
                        var s: Float = 0
                        for x in 0..<8 { s += C[u * 8 + x] * row[x] }
                        tmp[y * 8 + u] = s
                    }
                }
                for v in 0..<8 {
                    for u in 0..<8 {
                        var s: Float = 0
                        for y in 0..<8 { s += C[v * 8 + y] * tmp[y * 8 + u] }
                        out[v * 8 + u] = s
                    }
                }
            }
        }
    }

    nonisolated(unsafe) static let matrixPtr: UnsafeMutablePointer<Float> = {
        let p = UnsafeMutablePointer<Float>.allocate(capacity: 64)
        for i in 0..<64 { p[i] = matrix[i] }
        return p
    }()
}
