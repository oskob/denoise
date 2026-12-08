import Foundation

/// Device noise profile.
///
/// For every pyramid scale and channel (Y, Cb, Cr) the profile holds the 8x8 DCT
/// power spectrum of the noise (`psd[scale][plane][k]`, variance per orthonormal DCT
/// coefficient, in normalized units). This captures the noise *color*: its spatial
/// correlation caused by demosaicing, scaling, chroma subsampling and compression,
/// which is why a profile beats a single "noise sigma".
///
/// The brightness dependency of the noise is a separate gain curve per channel
/// (`gain[plane][i]`, i over 64 luma levels in [0,1]) normalized to 1 at the luma
/// of the analyzed sample (`refLuma`). Effective variance:
///     var(scale, plane, k, L) = psd[scale][plane][k] * gain[plane](L)
public struct NoiseProfile: Codable, Equatable, Sendable {
    public var version: Int = 1
    public var name: String = "Untitled"
    public var created: Date = Date()
    public var scales: Int
    public var psd: [[[Float]]]
    public var gain: [[Float]]
    public var refLuma: Float
    public var csx: Int
    public var csy: Int
    /// Sample area used to build the profile, in luma pixels (x, y, w, h).
    public var sampleRect: [Int] = []
    public var sampleFrame: Int = 0
    /// Whether the brightness curve was fitted from the whole frame.
    public var brightnessAdaptive: Bool = false
    /// Camera and settings of the clip the profile was built from (nil for old profiles).
    public var capture: CaptureInfo? = nil
    /// Set when the profile was estimated by blending profiles at these ISOs (not measured).
    public var estimatedFrom: [Int]? = nil

    public static let lutSize = 64
    public static let planeNames = ["Y", "Cb", "Cr"]

    /// Noise standard deviation (pixel domain) at the reference brightness, normalized units.
    public func sigma(plane: Int, scale: Int = 0) -> Float {
        let s = psd[min(scale, scales - 1)][plane]
        return sqrt(s.reduce(0, +) / Float(s.count))
    }

    public func gainAt(plane: Int, luma: Float) -> Float {
        let x = min(max(luma, 0), 1) * Float(NoiseProfile.lutSize - 1)
        let i = min(Int(x), NoiseProfile.lutSize - 2)
        let f = x - Float(i)
        return gain[plane][i] * (1 - f) + gain[plane][i + 1] * f
    }

    /// Radially averaged noise level (std, 8-bit units) per frequency band, for display.
    /// Bands: High, Mid (scale 0), Low (scale 1), Very Low (scale 2), Ultra Low (scale 3).
    public func bandLevels(plane: Int) -> [Float] {
        var out: [Float] = []
        let s0 = psd[0][plane]
        var hi: Float = 0, hn: Float = 0, mid: Float = 0, mn: Float = 0
        for v in 0..<8 { for u in 0..<8 where u + v > 0 {
            if FrequencyBand.of(u: u, v: v) == .high { hi += s0[v * 8 + u]; hn += 1 } else { mid += s0[v * 8 + u]; mn += 1 }
        } }
        out.append(sqrt(hi / hn) * 255)
        out.append(sqrt(mid / mn) * 255)
        for s in 1..<scales {
            let p = psd[s][plane]
            // coarse scales: report the "mid" part (the part of the spectrum that scale is responsible for)
            var a: Float = 0, n: Float = 0
            for v in 0..<8 { for u in 0..<8 where u + v > 0 && FrequencyBand.of(u: u, v: v) == .high { a += p[v * 8 + u]; n += 1 } }
            out.append(sqrt(a / n) * 255)
        }
        return out
    }
}

public enum FrequencyBand: Int, CaseIterable, Codable, Sendable {
    case high = 0, mid, low, veryLow, ultraLow

    public var title: String {
        switch self {
        case .high: return "High"
        case .mid: return "Mid"
        case .low: return "Low"
        case .veryLow: return "Very Low"
        case .ultraLow: return "Ultra Low"
        }
    }

    /// Band of a scale-0 DCT coefficient.
    static func of(u: Int, v: Int) -> FrequencyBand { max(u, v) >= 4 ? .high : .mid }

    /// Band of a coefficient at a given scale.
    static func of(scale: Int, u: Int, v: Int) -> FrequencyBand {
        if scale == 0 { return of(u: u, v: v) }
        return FrequencyBand(rawValue: min(scale + 1, 4))!
    }
}

public enum FilterQuality: String, Codable, CaseIterable, Sendable {
    case fast, normal, high, best
    /// Patch grid step: smaller = more overlap = better quality, slower.
    var step: Int {
        switch self { case .fast: return 4; case .normal: return 3; case .high: return 2; case .best: return 1 }
    }
    public var title: String { rawValue.capitalized }
}

public struct FilterSettings: Codable, Equatable, Sendable {
    // Temporal
    public var temporalEnabled = true
    public var temporalRadius = 2                    // frames on each side (1...5)
    public var temporalStrength: Float = 1.0         // noise level multiplier for temporal components
    public var motionThreshold: Float = 1.0          // higher = more frames accepted (more aggressive)

    // Spatial
    public var spatialEnabled = true
    /// Noise level multipliers (1 = profile) per band [High, Mid, Low, VeryLow, UltraLow].
    // coarse bands a little stronger: their residual noise is what reads as mottle (measured: about 3× less
    // residual noise at 15–30 px with 1.5 / 2 / 2.5, nothing visible lost)
    public static let defaultLevels: [Float] = [1, 1, 1.5, 2, 2.5]
    public var lumaLevels: [Float] = FilterSettings.defaultLevels
    public var chromaLevels: [Float] = FilterSettings.defaultLevels
    /// Noise reduction amount (0...1); lower keeps some of the original noise.
    public var lumaAmount: Float = 1.0
    public var chromaAmount: Float = 1.0
    public var sharpen: Float = 0.0
    /// Detail recovery (0...1): puts back structured detail (edges, lines, texture) from what the filter removed.
    public var detail: Float = 0.0

    // General
    public var quality: FilterQuality = .high
    public var scales = 4
    /// Similar patches from the same frame added to every group (BM3D-style non-local grouping),
    /// -1 = automatic: 8 (Best: 15) for a single image, which has no temporal neighbours; none otherwise.
    public var similarBlocks = -1
    public var twoPass = true

    public init() {}

    public var effectiveRadius: Int { temporalEnabled ? max(0, min(5, temporalRadius)) : 0 }

    /// The settings that need the filter to run again (amount and sharpening are applied afterwards).
    public var filterKey: FilterSettings {
        var s = self
        s.lumaAmount = 1; s.chromaAmount = 1; s.sharpen = 0; s.detail = 0
        return s
    }
}
