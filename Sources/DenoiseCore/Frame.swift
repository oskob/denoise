import Foundation
import Metal
import simd

/// A float image plane living in shared (CPU+GPU visible) memory.
public final class Plane: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let w: Int
    public let h: Int
    public var count: Int { w * h }

    public init(w: Int, h: Int, gpu: GPU = .shared) {
        self.w = w
        self.h = h
        buffer = gpu.buffer(floats: w * h)
    }

    public var ptr: UnsafeMutablePointer<Float> {
        buffer.contents().bindMemory(to: Float.self, capacity: count)
    }

    @inline(__always) public subscript(x: Int, y: Int) -> Float {
        get { ptr[y * w + x] }
        set { ptr[y * w + x] = newValue }
    }

    public func copy(gpu: GPU = .shared) -> Plane {
        let p = Plane(w: w, h: h, gpu: gpu)
        memcpy(p.buffer.contents(), buffer.contents(), count * 4)
        return p
    }
}

/// YCbCr color matrix used for display / clipping analysis.
public enum ColorMatrix: String, Codable, Sendable {
    case bt601, bt709, bt2020

    /// (rv, gu, gv, bu): R = Y + rv*Cr, G = Y + gu*Cb + gv*Cr, B = Y + bu*Cb
    public var coefficients: (Float, Float, Float, Float) {
        switch self {
        case .bt601: return (1.402, -0.344136, -0.714136, 1.772)
        case .bt709: return (1.5748, -0.187324, -0.468124, 1.8556)
        case .bt2020: return (1.4746, -0.164553, -0.571353, 1.8814)
        }
    }

    public func rgb(y: Float, cb: Float, cr: Float) -> SIMD3<Float> {
        let (rv, gu, gv, bu) = coefficients
        return SIMD3(y + rv * cr, y + gu * cb + gv * cr, y + bu * cb)
    }
}

/// A frame as three float planes: Y in [0,1], Cb/Cr in [-0.5, 0.5] (video range normalized).
public final class YCbCrFrame: @unchecked Sendable {
    public var planes: [Plane]
    public let csx: Int
    public let csy: Int
    public var w: Int { planes[0].w }
    public var h: Int { planes[0].h }

    public init(planes: [Plane], csx: Int, csy: Int) {
        self.planes = planes
        self.csx = csx
        self.csy = csy
    }

    public init(w: Int, h: Int, csx: Int, csy: Int, gpu: GPU = .shared) {
        self.csx = csx
        self.csy = csy
        let cw = (w + csx - 1) / csx, ch = (h + csy - 1) / csy
        planes = [Plane(w: w, h: h, gpu: gpu), Plane(w: cw, h: ch, gpu: gpu), Plane(w: cw, h: ch, gpu: gpu)]
    }

    public func copy() -> YCbCrFrame {
        YCbCrFrame(planes: planes.map { $0.copy() }, csx: csx, csy: csy)
    }

    /// Crop a luma-space rectangle (origin snapped to chroma grid).
    public func crop(x: Int, y: Int, w cw: Int, h chh: Int, gpu: GPU = .shared) -> YCbCrFrame {
        let x0 = (x / csx) * csx, y0 = (y / csy) * csy
        let out = YCbCrFrame(w: cw, h: chh, csx: csx, csy: csy, gpu: gpu)
        guard let cb = gpu.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return out }
        for p in 0..<3 {
            let src = planes[p], dst = out.planes[p]
            let sx = p == 0 ? 1 : csx, sy = p == 0 ? 1 : csy
            var params = CropParams(sw: Int32(src.w), sh: Int32(src.h), dw: Int32(dst.w), dh: Int32(dst.h),
                                    x0: Int32(x0 / sx), y0: Int32(y0 / sy))
            enc.setBuffer(src.buffer, offset: 0, index: 0)
            enc.setBuffer(dst.buffer, offset: 0, index: 1)
            enc.setBytes(&params, length: MemoryLayout<CropParams>.size, index: 2)
            gpu.dispatch2D(enc, "crop", w: dst.w, h: dst.h)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return out
    }

    /// Render to BGRA8 for display. mode: 0 color, 1 Y, 2 Cb, 3 Cr.
    public func renderBGRA(matrix: ColorMatrix, x: Int = 0, y: Int = 0, w ow: Int? = nil, h oh: Int? = nil,
                           mode: Int = 0, chromaGain: Float = 2, gpu: GPU = .shared) -> (MTLBuffer, Int, Int) {
        let W = ow ?? w, H = oh ?? h
        let out = gpu.buffer(bytes: W * H * 4)
        let (rv, gu, gv, bu) = matrix.coefficients
        var params = RGBParams(w: Int32(W), h: Int32(H), x0: Int32(x), y0: Int32(y), lw: Int32(self.w), lh: Int32(self.h),
                               cw: Int32(planes[1].w), ch: Int32(planes[1].h), csx: Int32(csx), csy: Int32(csy),
                               rv: rv, gu: gu, gv: gv, bu: bu, mode: Int32(mode), gain: chromaGain)
        let cb = gpu.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setBuffer(planes[0].buffer, offset: 0, index: 0)
        enc.setBuffer(planes[1].buffer, offset: 0, index: 1)
        enc.setBuffer(planes[2].buffer, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.setBytes(&params, length: MemoryLayout<RGBParams>.size, index: 4)
        gpu.dispatch2D(enc, "to_bgra8", w: W, h: H)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return (out, W, H)
    }
}

// MARK: - Kernel parameter structs (must match the MSL layout)

struct CropParams { var sw, sh, dw, dh, x0, y0: Int32 }
struct Dims { var sw, sh, dw, dh: Int32 }
struct UnpackParams { var w, h, cw, ch, yStride, cStride: UInt32; var yOff, yScale, cOff, cScale: Float }
struct PackParams {
    var w, h, cwOut, chOut, yStride, cStride: UInt32
    var cwIn, chIn: UInt32
    var sx, sy: Float
    var yOff, yScale, cOff, cScale: Float
    var maxv, quant: Float
    var dither: Float = 0
    var seed: UInt32 = 0
}
struct RGBParams {
    var w, h, x0, y0, lw, lh, cw, ch, csx, csy: Int32
    var rv, gu, gv, bu: Float
    var mode: Int32
    var gain: Float
}
struct BlurParams { var w, h: Int32; var mixw: Float }
struct SharpParams { var w, h: Int32; var amount, thresh: Float }
struct DetailParams { var w, h: Int32; var amount, sigma2, lo, hi: Float }
struct GrainParams { var w, h: Int32; var fine, coarse: Float }
struct MEParams { var w, h, bw, bh, searchR, hasParent, pw, ph: Int32; var lambda: Float }
struct MatchParams {
    var w, h, step, gw, gh, nFrames, center, R: Int32
    var scaleShift, mvW, mvH, planeSize: Int32
    var thrMul, thrAbs, psdMean: Float
    var usePilot: Int32
    var subpel: Int32
    var pilotNoise: Float
    var relTol: Float
}
struct FilterParams {
    var w, h, planeSize, step, gw, gh: Int32
    var nFrames, center, pass: Int32
    var mgw, mgh, mstep, mw, mh: Int32
    var csx, csy, isChroma, refineR: Int32
    var lambdaHard, spatialMult, temporalMult: Float
    var lumaW, lumaH: Int32
    var nSpatial: Int32 = 0
    var nAggregate: Int32 = 0
}
struct SpatialMatchParams {
    var w, h, step, gw, gh, center, planeSize, R, K, usePilot, minDist, cstride: Int32
    var thrMul, thrAbs, psdMean, pilotNoise, relTol: Float
}
