import Foundation
import CLibRaw

/// The Bayer data of a RAW file (visible area), read with LibRaw.
public struct RawMosaic: @unchecked Sendable {
    public let width: Int
    public let height: Int
    /// Colour per 2×2 position ((y & 1) * 2 + (x & 1)): 0 = R, 1 = G, 2 = B, 3 = second G.
    public let cfa: [Int]
    public let black: [Float]          // per 2×2 position
    public let white: Float
    public let wb: [Float]             // R, G, B, G2 multipliers (as shot)
    public let camXYZ: [Float]         // 3×3 row-major, XYZ (D65) -> camera
    public let bits: Int
    public let flip: Int
    public let iso: Float
    /// The camera's default crop in this visible area (sensor orientation), e.g. the 6000×4000 of a 6024×4020
    /// Canon frame; nil when the file has none.
    public let defaultCrop: RegionRect?
    public let make: String
    public let model: String
    public var data: [UInt16]

    public init(url: URL) throws {
        var info = rawcfa_info()
        var ptr: UnsafeMutablePointer<UInt16>?
        let rc = url.path.withCString { rawcfa_read($0, &info, &ptr) }
        guard rc == 0, let ptr else {
            let msg = withUnsafeBytes(of: info.error) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
            throw DenoiseError.video("\(url.lastPathComponent): cannot read the RAW data (\(msg)).")
        }
        defer { rawcfa_free(ptr) }
        width = Int(info.width); height = Int(info.height)
        func arr<T>(_ t: T, _ n: Int) -> [Float] { withUnsafeBytes(of: t) { Array($0.bindMemory(to: Float.self).prefix(n)) } }
        cfa = withUnsafeBytes(of: info.cfa) { Array($0.bindMemory(to: Int32.self).prefix(4)).map(Int.init) }
        black = arr(info.black, 4)
        white = info.white
        wb = arr(info.wb, 4)
        camXYZ = arr(info.camXYZ, 9)
        bits = Int(info.bits); flip = Int(info.flip); iso = info.iso
        let c = withUnsafeBytes(of: info.crop) { Array($0.bindMemory(to: Int32.self).prefix(4)).map(Int.init) }
        let mg = withUnsafeBytes(of: info.margin) { Array($0.bindMemory(to: Int32.self).prefix(2)).map(Int.init) }
        let cx = c[0] - mg[0], cy = c[1] - mg[1]
        if c[2] > 0, c[3] > 0, cx >= 0, cy >= 0, cx + c[2] <= width, cy + c[3] <= height,
           c[2] < width || c[3] < height {
            defaultCrop = RegionRect(x: cx, y: cy, w: c[2], h: c[3])
        } else {
            defaultCrop = nil
        }
        make = withUnsafeBytes(of: info.make) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
        model = withUnsafeBytes(of: info.model) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
        data = Array(UnsafeBufferPointer(start: ptr, count: width * height))
    }
}
