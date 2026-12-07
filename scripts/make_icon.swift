// Renders the app icon: scripts/make_icon.swift <out.png> [size]
// A lit orb on a deep gradient tile, split by a compare wipe: grainy on the left, clean on the right,
// with a green profile-selection bracket on the noisy side.
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let out = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "icon.png"
let S = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2])! : 1024
let k = CGFloat(S) / 1024
let cs = CGColorSpace(name: CGColorSpace.sRGB)!

func color(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> CGColor { CGColor(colorSpace: cs, components: [r, g, b, a])! }
func ctxNew() -> CGContext {
    CGContext(data: nil, width: S, height: S, bitsPerComponent: 8, bytesPerRow: S * 4, space: cs,
              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
}

// macOS icon grid: 824 pt rounded square centred on a 1024 canvas
let tile = CGRect(x: 100 * k, y: 100 * k, width: 824 * k, height: 824 * k)
let tilePath = CGPath(roundedRect: tile, cornerWidth: 186 * k, cornerHeight: 186 * k, transform: nil)
let splitX = tile.midX + 40 * k

// ---------- 1. clean artwork (tile content) ----------
let art = ctxNew()
art.addPath(tilePath); art.clip()
// background gradient: deep indigo -> night teal
art.drawLinearGradient(CGGradient(colorsSpace: cs, colors: [color(0.05, 0.06, 0.16), color(0.04, 0.16, 0.24)] as CFArray, locations: [0, 1])!,
                       start: CGPoint(x: tile.minX, y: tile.maxY), end: CGPoint(x: tile.maxX, y: tile.minY), options: [])
// soft glow behind the orb
let c = CGPoint(x: tile.midX, y: tile.midY - 6 * k)
art.drawRadialGradient(CGGradient(colorsSpace: cs, colors: [color(0.35, 0.55, 1.0, 0.45), color(0.2, 0.4, 0.9, 0)] as CFArray, locations: [0, 1])!,
                       startCenter: c, startRadius: 0, endCenter: c, endRadius: 400 * k, options: [])
// orb: lit from the upper left, warm rim on the lower right
let R: CGFloat = 250 * k
art.saveGState()
art.addEllipse(in: CGRect(x: c.x - R, y: c.y - R, width: 2 * R, height: 2 * R)); art.clip()
art.drawRadialGradient(CGGradient(colorsSpace: cs, colors: [color(1.0, 0.93, 0.80), color(0.98, 0.62, 0.36), color(0.62, 0.20, 0.42), color(0.16, 0.07, 0.24)] as CFArray,
                                  locations: [0, 0.30, 0.78, 1])!,
                       startCenter: CGPoint(x: c.x + 0.02 * R, y: c.y + 0.40 * R), startRadius: 0,
                       endCenter: c, endRadius: R * 1.0, options: [.drawsAfterEndLocation])
// rim light
art.drawRadialGradient(CGGradient(colorsSpace: cs, colors: [color(0.3, 0.8, 1.0, 0), color(0.3, 0.85, 1.0, 0.55)] as CFArray, locations: [0.82, 1])!,
                       startCenter: c, startRadius: 0, endCenter: c, endRadius: R, options: [])
art.restoreGState()

// ---------- 2. grain on the left of the split (stronger in shadows, with chroma) ----------
let data = art.data!.bindMemory(to: UInt8.self, capacity: S * S * 4)
var rng: UInt64 = 0x9E3779B97F4A7C15
func rnd() -> CGFloat { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return CGFloat(rng % 1_000_000) / 1_000_000 }
func gauss() -> CGFloat { (rnd() + rnd() + rnd() + rnd() - 2) * 1.2 }
let cell = max(1, Int((6 * k).rounded()))   // grain size: visible down to small icon sizes
var y = 0
while y < S {
    var x = 0
    while x < Int(splitX) {
        let nl = gauss(), ncb = gauss(), ncr = gauss()
        for yy in y..<min(S, y + cell) { for xx in x..<min(Int(splitX), x + cell) {
            let i = (yy * S + xx) * 4
            let a = CGFloat(data[i + 3]) / 255
            if a == 0 { continue }
            let r0 = CGFloat(data[i]) / 255, g0 = CGFloat(data[i + 1]) / 255, b0 = CGFloat(data[i + 2]) / 255
            let lum = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0
            let amp = 0.035 + 0.11 * (1 - lum)       // shot-noise look: more grain in the dark
            let l = nl * amp, cb = ncb * amp * 0.55, cr = ncr * amp * 0.55
            let r = r0 + l + 1.402 * cr, g = g0 + l - 0.344 * cb - 0.714 * cr, b = b0 + l + 1.772 * cb
            data[i] = UInt8(max(0, min(1, r)) * 255 * a)
            data[i + 1] = UInt8(max(0, min(1, g)) * 255 * a)
            data[i + 2] = UInt8(max(0, min(1, b)) * 255 * a)
        } }
        x += cell
    }
    y += cell
}
// darken the noisy side slightly so the clean side reads as "after"
art.saveGState()
art.addPath(tilePath); art.clip()
art.setFillColor(color(0, 0, 0, 0.06)); art.fill(CGRect(x: 0, y: 0, width: splitX, height: CGFloat(S)))
art.restoreGState()

// ---------- 3. overlays: profile bracket, wipe line + knob ----------
art.saveGState()
art.addPath(tilePath); art.clip()
// profile selection brackets (green), on the noisy half
let pr = CGRect(x: tile.minX + 95 * k, y: tile.minY + 110 * k, width: 210 * k, height: 170 * k)
art.setStrokeColor(color(0.25, 1.0, 0.45)); art.setLineWidth(15 * k); art.setLineCap(.round); art.setLineJoin(.round)
art.setShadow(offset: .zero, blur: 18 * k, color: color(0.2, 1.0, 0.4, 0.8))
let L: CGFloat = 54 * k
for (px, py, dx, dy) in [(pr.minX, pr.minY, 1.0, 1.0), (pr.maxX, pr.minY, -1.0, 1.0), (pr.minX, pr.maxY, 1.0, -1.0), (pr.maxX, pr.maxY, -1.0, -1.0)] as [(CGFloat, CGFloat, CGFloat, CGFloat)] {
    art.move(to: CGPoint(x: px + dx * L, y: py)); art.addLine(to: CGPoint(x: px, y: py)); art.addLine(to: CGPoint(x: px, y: py + dy * L))
}
art.strokePath()
// wipe line
art.setShadow(offset: .zero, blur: 26 * k, color: color(0.6, 0.85, 1.0, 0.95))
art.setFillColor(color(1, 1, 1, 0.95))
art.fill(CGRect(x: splitX - 5 * k, y: tile.minY, width: 10 * k, height: tile.height))
art.restoreGState()
// knob
art.setShadow(offset: CGSize(width: 0, height: -6 * k), blur: 20 * k, color: color(0, 0, 0, 0.5))
let kr: CGFloat = 46 * k, kc = CGPoint(x: splitX, y: c.y)
art.setFillColor(color(1, 1, 1)); art.fillEllipse(in: CGRect(x: kc.x - kr, y: kc.y - kr, width: 2 * kr, height: 2 * kr))
art.setShadow(offset: .zero, blur: 0, color: nil)
art.setFillColor(color(0.10, 0.14, 0.28))
for dir in [-1.0, 1.0] as [CGFloat] {   // ◀ ▶ arrows
    art.move(to: CGPoint(x: kc.x + dir * 30 * k, y: kc.y))
    art.addLine(to: CGPoint(x: kc.x + dir * 9 * k, y: kc.y + 17 * k))
    art.addLine(to: CGPoint(x: kc.x + dir * 9 * k, y: kc.y - 17 * k))
    art.closePath()
}
art.fillPath()
// subtle top highlight on the tile
art.saveGState()
art.addPath(tilePath); art.clip()
art.drawLinearGradient(CGGradient(colorsSpace: cs, colors: [color(1, 1, 1, 0.10), color(1, 1, 1, 0)] as CFArray, locations: [0, 1])!,
                       start: CGPoint(x: 0, y: tile.maxY), end: CGPoint(x: 0, y: tile.maxY - 260 * k), options: [])
art.restoreGState()
let artImg = art.makeImage()!

// ---------- 4. compose with the standard drop shadow ----------
let fin = ctxNew()
fin.setShadow(offset: CGSize(width: 0, height: -10 * k), blur: 28 * k, color: color(0, 0, 0, 0.35))
fin.addPath(tilePath); fin.setFillColor(color(0.05, 0.08, 0.18)); fin.fillPath()
fin.setShadow(offset: .zero, blur: 0, color: nil)
fin.draw(artImg, in: CGRect(x: 0, y: 0, width: S, height: S))
// hairline edge
fin.addPath(tilePath); fin.setStrokeColor(color(1, 1, 1, 0.12)); fin.setLineWidth(2 * k); fin.strokePath()

let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: out) as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(dst, fin.makeImage()!, nil)
CGImageDestinationFinalize(dst)
print("wrote \(out) (\(S)px)")
