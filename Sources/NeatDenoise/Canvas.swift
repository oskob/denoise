import AppKit
import Accelerate
import SwiftUI

/// Image viewer with zoom/pan and an editable rectangle overlay.
/// Coordinates of rectangles are in image pixels.
final class CanvasView: NSView {
    enum RectStyle { case profileGood, profileWarn, profileBad, profileDrawing, preview, none }

    var image: CGImage? { didSet { if oldValue?.width != image?.width || oldValue?.height != image?.height { fitIfNeeded() }; needsDisplay = true } }
    var overlayImage: CGImage? { didSet { needsDisplay = true } }
    var overlayRect: CGRect? { didSet { needsDisplay = true } }
    var showOverlay = true { didSet { needsDisplay = true } }
    /// While the mouse is held down on the preview rectangle the original is shown (compare).
    private var holdOriginal = false { didSet { needsDisplay = true } }
    var rect: CGRect? { didSet { needsDisplay = true } }
    var style: RectStyle = .none { didSet { needsDisplay = true } }
    var topLabel: String? { didSet { needsDisplay = true } }
    var bottomLines: [String] = [] { didSet { needsDisplay = true } }
    var cornerLabel: String? { didSet { needsDisplay = true } }
    var busy = false { didSet { needsDisplay = true } }
    /// View-only shadow lift (1 = off). Applied when drawing; never touches frames, profile or export.
    var viewGain: CGFloat = 1 { didSet { if viewGain != oldValue { needsDisplay = true } } }
    private var adjCache: [Int: (src: CGImage, gain: CGFloat, out: CGImage)] = [:]
    var onRectChange: ((CGRect, Bool) -> Void)?
    var onKey: ((String) -> Bool)?

    /// nil = fit to view
    var zoom: CGFloat? = nil { didSet { needsDisplay = true; onZoomChange?(zoom == nil ? nil : scale) } }
    /// Reports the zoom factor (nil = fit) for the UI.
    var onZoomChange: ((CGFloat?) -> Void)?
    var center: CGPoint = .zero   // image point at view center when zoomed

    private enum Drag { case none, create(CGPoint), move(CGPoint, CGRect), resize(Edges, CGRect), pan(CGPoint, CGPoint) }
    private struct Edges: OptionSet { let rawValue: Int; static let l = Edges(rawValue: 1), r = Edges(rawValue: 2), t = Edges(rawValue: 4), b = Edges(rawValue: 8) }
    private var drag: Drag = .none

    override var isFlipped: Bool { true }
    // Since the macOS 14 SDK views no longer clip their drawing by default: keep the zoomed image inside the canvas.
    override var clipsToBounds: Bool { get { true } set {} }
    override var acceptsFirstResponder: Bool { true }

    private func fitIfNeeded() { zoom = nil; if let i = image { center = CGPoint(x: i.width / 2, y: i.height / 2) } }

    var scale: CGFloat { zoom ?? fitScale }

    var fitScale: CGFloat {
        guard let img = image else { return 1 }
        let margin: CGFloat = 16
        return max(0.01, min((bounds.width - margin) / CGFloat(img.width), (bounds.height - margin) / CGFloat(img.height)))
    }

    static let zoomSteps: [CGFloat] = [0.1, 0.125, 0.167, 0.25, 0.333, 0.5, 0.667, 1, 1.5, 2, 3, 4, 6, 8, 12, 16]

    /// Next/previous preset zoom level (dir = +1 / -1), anchored at the view centre or a point.
    func zoomStep(_ dir: Int, around p: CGPoint? = nil) {
        let s = scale
        let next = dir > 0 ? Self.zoomSteps.first { $0 > s * 1.001 } ?? 16
                           : Self.zoomSteps.last { $0 < s * 0.999 } ?? 0.1
        setZoom(next, around: p)
    }

    var origin: CGPoint {
        guard let img = image else { return .zero }
        let s = scale
        if zoom == nil {
            return CGPoint(x: (bounds.width - CGFloat(img.width) * s) / 2, y: (bounds.height - CGFloat(img.height) * s) / 2)
        }
        return CGPoint(x: bounds.midX - center.x * s, y: bounds.midY - center.y * s)
    }

    func toView(_ r: CGRect) -> CGRect {
        let s = scale, o = origin
        return CGRect(x: o.x + r.minX * s, y: o.y + r.minY * s, width: r.width * s, height: r.height * s)
    }

    func toImage(_ p: CGPoint) -> CGPoint {
        let s = scale, o = origin
        return CGPoint(x: (p.x - o.x) / s, y: (p.y - o.y) / s)
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(white: 0.16, alpha: 1).setFill()
        bounds.fill()
        guard let ctx = NSGraphicsContext.current?.cgContext, let img = image else {
            let s = "Open a video or photos, RAW included (⌘O), or drop files here" as NSString
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 15, weight: .medium), .foregroundColor: NSColor(white: 0.6, alpha: 1)]
            let sz = s.size(withAttributes: attrs)
            s.draw(at: CGPoint(x: bounds.midX - sz.width / 2, y: bounds.midY - sz.height / 2), withAttributes: attrs)
            return
        }
        let full = toView(CGRect(x: 0, y: 0, width: img.width, height: img.height))
        ctx.saveGState()
        ctx.interpolationQuality = scale >= 2 ? .none : .high
        drawImage(ctx, adjusted(img, slot: 0), in: full)
        if showOverlay && !holdOriginal, let ov = overlayImage, let r = overlayRect {
            drawImage(ctx, adjusted(ov, slot: 1), in: toView(r))
        }
        ctx.restoreGState()

        guard let r = rect else { return }
        let vr = toView(r)
        let color: NSColor
        let lineW: CGFloat
        switch style {
        case .profileGood: color = NSColor(calibratedRed: 0.1, green: 0.85, blue: 0.1, alpha: 1); lineW = 4
        case .profileWarn: color = NSColor(calibratedRed: 0.95, green: 0.78, blue: 0.1, alpha: 1); lineW = 4
        case .profileBad: color = NSColor(calibratedRed: 0.95, green: 0.2, blue: 0.15, alpha: 1); lineW = 4
        case .profileDrawing: color = NSColor(white: 0.92, alpha: 1); lineW = 2      // being dragged: not judged yet
        case .preview: color = NSColor(calibratedRed: 0.25, green: 0.45, blue: 1.0, alpha: 1); lineW = 1.5
        case .none: return
        }
        color.setStroke()
        let path = NSBezierPath(rect: vr.insetBy(dx: -lineW / 2, dy: -lineW / 2))
        path.lineWidth = lineW
        path.stroke()
        // resize handles for the preview rectangle
        if style == .preview {
            color.setFill()
            for p in [CGPoint(x: vr.minX, y: vr.minY), CGPoint(x: vr.maxX, y: vr.minY), CGPoint(x: vr.minX, y: vr.maxY), CGPoint(x: vr.maxX, y: vr.maxY)] {
                NSBezierPath(rect: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)).fill()
            }
        }
        let shadow = NSShadow()
        shadow.shadowColor = .black
        shadow.shadowBlurRadius = 2
        shadow.shadowOffset = .zero
        if let t = topLabel {
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.boldSystemFont(ofSize: 12), .foregroundColor: NSColor.white, .shadow: shadow]
            let sz = (t as NSString).size(withAttributes: attrs)
            (t as NSString).draw(at: CGPoint(x: vr.midX - sz.width / 2, y: vr.minY - sz.height - 6), withAttributes: attrs)
        }
        var y = vr.maxY + 6
        for line in bottomLines {
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.boldSystemFont(ofSize: 12), .foregroundColor: color == NSColor.green ? NSColor.white : color, .shadow: shadow]
            let sz = (line as NSString).size(withAttributes: attrs)
            (line as NSString).draw(at: CGPoint(x: vr.midX - sz.width / 2, y: y), withAttributes: attrs)
            y += sz.height + 1
        }
        if let c = holdOriginal ? "Original" : cornerLabel {
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 12, weight: .semibold), .foregroundColor: NSColor.white, .shadow: shadow]
            let sz = (c as NSString).size(withAttributes: attrs)
            (c as NSString).draw(at: CGPoint(x: vr.maxX - sz.width - 8, y: vr.minY + 6), withAttributes: attrs)
        }
        if busy {
            let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11, weight: .medium), .foregroundColor: NSColor(white: 1, alpha: 0.85), .shadow: shadow]
            ("Processing…" as NSString).draw(at: CGPoint(x: vr.minX + 8, y: vr.minY + 6), withAttributes: attrs)
        }
    }

    /// Display-only brightness: y = g·x / (1 + (g-1)·x) on the encoded values. Lifts shadows by g while
    /// keeping white at white, so dark noise becomes visible without blowing out highlights.
    private func adjusted(_ img: CGImage, slot: Int) -> CGImage {
        let g = viewGain
        guard g > 1.001 else { return img }
        if let c = adjCache[slot], c.src === img, c.gain == g { return c.out }
        let w = img.width, h = img.height
        let space = img.colorSpace ?? CGColorSpace(name: CGColorSpace.itur_709)!
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                                  bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
              let data = ctx.data else { return img }
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        var table = [UInt8](repeating: 0, count: 256)
        for v in 0..<256 {
            let x = CGFloat(v) / 255
            table[v] = UInt8(max(0, min(255, (g * x / (1 + (g - 1) * x)) * 255 + 0.5)))
        }
        var buf = vImage_Buffer(data: data, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
        table.withUnsafeBufferPointer { t in
            _ = vImageTableLookUp_ARGB8888(&buf, &buf, t.baseAddress, t.baseAddress, t.baseAddress, t.baseAddress, vImage_Flags(kvImageNoFlags))
        }
        guard let out = ctx.makeImage() else { return img }
        adjCache[slot] = (img, g, out)
        return out
    }

    private func drawImage(_ ctx: CGContext, _ img: CGImage, in r: CGRect) {
        // flipped view: flip the image back
        ctx.saveGState()
        ctx.translateBy(x: r.minX, y: r.maxY)
        ctx.scaleBy(x: 1, y: -1)
        let dst = CGRect(x: 0, y: 0, width: r.width, height: r.height)
        // HLG / PQ: ITU-R HDR->SDR tone mapping, so highlights above reference white roll off instead of clipping
        if #available(macOS 15, *), let n = img.colorSpace?.name,
           n == CGColorSpace.itur_2100_HLG || n == CGColorSpace.itur_2100_PQ {
            if !ctx.draw(img, in: dst, by: .ituRecommended, options: nil) { ctx.draw(img, in: dst) }
        } else {
            ctx.draw(img, in: dst)
        }
        ctx.restoreGState()
    }

    // MARK: mouse

    private func hit(_ p: CGPoint) -> Drag {
        guard let r = rect, style != .none else { return .none }
        let vr = toView(r)
        let tol: CGFloat = 7
        var e: Edges = []
        if abs(p.x - vr.minX) < tol { e.insert(.l) }
        if abs(p.x - vr.maxX) < tol { e.insert(.r) }
        if abs(p.y - vr.minY) < tol { e.insert(.t) }
        if abs(p.y - vr.maxY) < tol { e.insert(.b) }
        let inside = vr.insetBy(dx: -tol, dy: -tol).contains(p)
        if inside && !e.isEmpty { return .resize(e, r) }
        if vr.contains(p) { return .move(toImage(p), r) }
        return .none
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let p = convert(event.locationInWindow, from: nil)
        if event.modifierFlags.contains(.option) || event.modifierFlags.contains(.command) {
            drag = .pan(p, center)
            return
        }
        if event.clickCount == 2 { zoom = nil; drag = .none; return }
        let h = hit(p)
        if case .none = h { drag = image == nil ? .none : .create(toImage(p)) } else { drag = h }
        if style == .preview, let r = rect, toView(r).insetBy(dx: -7, dy: -7).contains(p) { holdOriginal = true }
    }

    override func mouseDragged(with event: NSEvent) {
        guard let img = image else { return }
        let p = convert(event.locationInWindow, from: nil)
        let ip = toImage(p)
        let bounds = CGRect(x: 0, y: 0, width: img.width, height: img.height)
        var nr: CGRect?
        switch drag {
        case .none: return
        case .pan(let start, let c0):
            if zoom == nil { zoom = scale }
            center = CGPoint(x: c0.x - (p.x - start.x) / scale, y: c0.y - (p.y - start.y) / scale)
            needsDisplay = true
            return
        case .create(let s):
            let a = CGPoint(x: min(max(s.x, 0), bounds.maxX), y: min(max(s.y, 0), bounds.maxY))
            let b = CGPoint(x: min(max(ip.x, 0), bounds.maxX), y: min(max(ip.y, 0), bounds.maxY))
            nr = CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y))
        case .move(let s, let r0):
            var r = r0.offsetBy(dx: ip.x - s.x, dy: ip.y - s.y)
            r.origin.x = min(max(r.origin.x, 0), bounds.maxX - r.width)
            r.origin.y = min(max(r.origin.y, 0), bounds.maxY - r.height)
            nr = r
        case .resize(let e, let r0):
            var x0 = r0.minX, x1 = r0.maxX, y0 = r0.minY, y1 = r0.maxY
            if e.contains(.l) { x0 = min(max(ip.x, 0), x1 - 8) }
            if e.contains(.r) { x1 = max(min(ip.x, bounds.maxX), x0 + 8) }
            if e.contains(.t) { y0 = min(max(ip.y, 0), y1 - 8) }
            if e.contains(.b) { y1 = max(min(ip.y, bounds.maxY), y0 + 8) }
            nr = CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
        }
        if let r = nr?.integral, r.width >= 2, r.height >= 2 {
            rect = r
            onRectChange?(r, false)
        }
    }

    override func mouseUp(with event: NSEvent) {
        holdOriginal = false
        if case .pan = drag { drag = .none; return }
        if case .none = drag { return }
        drag = .none
        if let r = rect { onRectChange?(r, true) }
    }

    override func resetCursorRects() {
        super.resetCursorRects()
    }

    override func scrollWheel(with event: NSEvent) {
        guard image != nil else { return }
        let p = convert(event.locationInWindow, from: nil)
        // mouse wheel (or ⌘ + any scroll): zoom around the cursor. Trackpad scroll: pan (pinch zooms).
        if !event.hasPreciseScrollingDeltas || event.modifierFlags.contains(.command) {
            let d = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY * 0.5 : event.scrollingDeltaY * 4
            guard d != 0 else { return }
            setZoom(scale * pow(1.01, d), around: p)
            return
        }
        if zoom == nil { return }
        center.x -= event.scrollingDeltaX / scale
        center.y -= event.scrollingDeltaY / scale
        needsDisplay = true
    }

    // middle-button drag pans
    override func otherMouseDown(with event: NSEvent) {
        drag = .pan(convert(event.locationInWindow, from: nil), center)
    }
    override func otherMouseDragged(with event: NSEvent) { mouseDragged(with: event) }
    override func otherMouseUp(with event: NSEvent) { drag = .none }

    override func magnify(with event: NSEvent) {
        setZoom(scale * (1 + event.magnification), around: convert(event.locationInWindow, from: nil))
    }

    func setZoom(_ z: CGFloat, around p: CGPoint? = nil) {
        let anchor = p ?? CGPoint(x: bounds.midX, y: bounds.midY)
        let ip = toImage(anchor)
        let nz = min(max(z, 0.05), 16)
        // zooming out to (or past) the fitted size returns to "fit"
        if nz <= fitScale * 1.0001 { zoom = nil; if let i = image { center = CGPoint(x: i.width / 2, y: i.height / 2) }; return }
        zoom = nz
        // keep the image point under the cursor fixed
        center = CGPoint(x: ip.x - (anchor.x - bounds.midX) / nz, y: ip.y - (anchor.y - bounds.midY) / nz)
        needsDisplay = true
    }

    override func keyDown(with event: NSEvent) {
        let key: String
        switch event.keyCode {
        case 123: key = "left"
        case 124: key = "right"
        case 49: key = "space"
        default: key = event.charactersIgnoringModifiers ?? ""
        }
        if onKey?(key) != true { super.keyDown(with: event) }
    }

    // MARK: drag & drop of files
    var onDropFile: (([URL]) -> Void)?
    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        registerForDraggedTypes([.fileURL])
    }
    required init?(coder: NSCoder) { fatalError() }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL], !urls.isEmpty else { return false }
        onDropFile?(urls)
        return true
    }
}

struct CanvasRepresentable: NSViewRepresentable {
    var model: AppModel

    func makeNSView(context: Context) -> CanvasView {
        let v = CanvasView(frame: .zero)
        model.canvas = v
        return v
    }

    func updateNSView(_ v: CanvasView, context: Context) {
        let m = model
        v.image = m.frameImage
        v.viewGain = CGFloat(pow(2, m.viewBrightness))
        v.onDropFile = { urls in m.open(urls: urls) }
        v.onKey = { key in m.handleKey(key) }
        v.onZoomChange = { z in DispatchQueue.main.async { m.zoomFactor = z } }
        switch m.mode {
        case .profile:
            v.overlayImage = nil
            v.rect = m.selection
            v.onRectChange = { r, final in m.selectionChanged(r, final: final) }
            v.cornerLabel = nil
            v.busy = false
            if m.selectionDragging {
                v.topLabel = nil                    // nothing until the rectangle is released
                v.bottomLines = []
                v.style = .profileDrawing
            } else if m.analysisPending && m.selection != nil && m.analysis == nil {
                v.topLabel = "Analyzing…"
                v.bottomLines = []
                v.style = .profileWarn
            } else if let a = m.analysis, m.selection != nil {
                v.topLabel = String(format: "Noise Level: %.1f", a.noiseLevel)
                v.bottomLines = a.warnings.map { $0.title }
                v.style = !a.isUsable ? .profileBad : (a.isGood ? .profileGood : .profileWarn)
            } else {
                v.topLabel = nil
                v.bottomLines = []
                v.style = m.selection == nil ? .none : .profileGood
            }
        case .preview:
            v.rect = m.previewRect
            v.style = m.previewRect == nil ? .none : .preview
            v.onRectChange = { r, final in m.previewRectChanged(r, final: final) }
            v.topLabel = nil
            v.bottomLines = []
            v.overlayImage = m.previewImage
            v.overlayRect = m.previewImageRect
            v.showOverlay = m.filterOn
            v.cornerLabel = m.filterOn ? (m.previewImage == nil ? "Filtered (computing…)" : "Filtered") : "Original"
            v.busy = m.previewBusy
        }
        v.needsDisplay = true
    }
}
