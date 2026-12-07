# Denoise

A native macOS (Metal) video noise reducer built on **noise profiling**, in the spirit of Neat Video.
It uses classical signal processing, not AI.

![Denoise: profiling a flat sky area, with the Profile Assist strip, timeline with in/out range, and the preset drawer](docs/ui.svg)

*Simplified illustration of the main window in Prepare Noise Profile mode.*

## Example

![Original and denoised frame, alternating](docs/gh5-before-after.png)

Tested on footage from a **Panasonic GH5**: 10-bit 4:2:2 **HLG** (BT.2020), UHD 3840×2160 at 29.97p, H.264 Long GOP at 150 Mbps,
**ISO 1250**, 1/80 s, f/1.7 (LUMIX G 25 mm f/1.7), in-camera noise reduction at its default (0). The frames alternate
between the original and the denoised result. Crop of a full frame.

## Build & run

```bash
./scripts/build_app.sh         # -> build/Denoise.app and build/dncli
open build/Denoise.app
```

Requires macOS 14+ and Apple Silicon (Metal 3, float atomics).

The app icon is drawn in code by `scripts/make_icon.swift`. To regenerate `Resources/AppIcon.icns`:

```bash
swiftc -O scripts/make_icon.swift -o build/mkicon && mkdir -p build/AppIcon.iconset
for s in 16 32 128 256 512; do build/mkicon build/AppIcon.iconset/icon_${s}x${s}.png $s
  build/mkicon build/AppIcon.iconset/icon_${s}x${s}@2x.png $((s*2)); done
iconutil -c icns build/AppIcon.iconset -o Resources/AppIcon.icns
```

## Workflow

1. **Prepare Noise Profile.** Open a clip (⌘O or drag and drop) and go to a frame. Drag a rectangle over a
   flat, featureless area (a wall, the sky, an out-of-focus background). The area is analyzed live:
   * **Noise Level** (Y noise σ in 8-bit units) is shown above the rectangle.
   * Warnings appear below it: **Not uniform: Y/Cb/Cr** (detail or texture in that channel), **Clipping** (crushed blacks or blown highlights),
     **too small**, and **very little noise**. The rectangle turns green, yellow or red accordingly.
   * **Profile Assist** strip: contrast-enhanced Y / Cr / Cb detail around the area. Pure even grain means a good area.
   * **Auto Profile** finds the best area automatically. **Build** (⌘↩) makes the profile. Profiles save and load as JSON.
   * The clip's camera metadata is shown at the top: camera, ISO, shutter, aperture, gamma (e.g. HLG), resolution, frame rate,
     bit depth, codec, lens and, on Panasonic, the in-camera NR setting. It is read from the EXIF block and camera XML in the
     movie header (Panasonic, Canon, Sony XML, iPhone make and model). Nothing is guessed.
   * **Presets.** Every Build saves a preset automatically, named `[camera] - ISO [iso] - [date]`. Star a preset to keep it
     forever; otherwise the 10 most recent are kept. Click to use it (in either view), double-click to rename, and use the ⋯ menu
     to export or delete. Presets with the same camera, ISO and gamma as the open clip are marked **MATCH**, and the best one is
     offered when the clip opens. When no preset has the clip's ISO but the same camera and gamma have presets at two
     other ISOs, **Estimate** blends the nearest ISO below and above. Each spectrum value and each point of the brightness curve
     is interpolated in log variance against log ISO, at most 1 stop outside the measured range. Estimated presets are marked
     **EST** and are never used as blend sources. It is a starting point; a profile built from the clip itself is more accurate. **Save…** names the file `[camera] - ISO [iso]` by default. The library is stored in
     `~/Library/Application Support/Denoise/presets.json`.
2. **Adjust & Preview.** The blue rectangle shows the filtered result in place. Drag or resize it, press **F** to
   toggle filtered/original, use ← → to step frames, Space to play, and **Full frame** to preview everything.
   Settings:
   * temporal radius (1–5), temporal noise level, motion threshold
   * spatial luma/chroma noise levels, plus per-band levels (High, Mid, Low, Very Low, Ultra Low)
   * noise reduction amount (luma/chroma), noise-aware sharpening, quality
   * The **☀ slider** in the bottom bar lifts shadows in the viewer only, so dark noise is easier to judge. It never affects the profile or the render.
3. **Render** (⌘E). Set in/out points with I/O, or drag the yellow handles on the timeline (drag the bar on top to move the range). Outputs **ProRes 422 HQ** (10-bit 4:2:2) by default: no bit-depth or chroma loss for 10-bit 4:2:2 or 4:2:0 sources such as GH5 HLG. Tested: a pure decode-to-encode pass is identical on 99.8% of pixels and within 1 code elsewhere (ProRes's own generation loss), and the denoised output uses the full set of 10-bit codes. ProRes 422 and 4444 are also available. HEVC 10-bit (4:2:0, bitrate matched to the source) is for delivery only. **Dither 10-bit output** (export option, off by default) adds ±1-code TPDF dither before rounding to 10 bit, with a new pattern every frame. On a shallow-gradient test it cut banding 7× (0.19 to 0.026 codes RMS) and added 0.57 codes of grain (the source had 3). Use it when the result will be graded hard. The source's movie metadata (camera, dates, camera XML) is copied, plus the capture info, so a rendered file still matches its presets. Color tags are copied exactly as in the source (including HLG/PQ); missing tags are not guessed. Audio passes through. The viewer displays HLG, PQ and BT.2020 footage in the correct color space.

CLI for batch work and evaluation:

```bash
dncli info in.mov                                  # camera, ISO, exposure, gamma from metadata
dncli blend --iso 1250 out.json a.json b.json      # estimate a profile between measured ISOs
dncli noisecurve a.mov b.mov                       # region-free noise vs brightness, to compare clips
dncli analyze in.mov --frame 100 --auto
dncli denoise in.mov out.mov --frame 100 --rect 600,400,200,200 --radius 3 --codec proRes422HQ
dncli eval --clean clean.mov --noisy noisy.mov --auto --radius 2     # PSNR vs ground truth
```

## How it works

**Noise profile.** For each channel (Y, Cb, Cr) and each of 4 pyramid scales, the profile stores the full
8×8 DCT power spectrum of the noise. This captures the noise *color*: correlation from demosaicing, scaling,
chroma subsampling and compression, including blotchy low-frequency chroma noise. It is measured from the
selected area after polynomial detrending, using a trimmed mean with a χ² trimming-bias correction.
A separate **noise-vs-brightness curve** per channel is fitted over whole frames: a Ponomarenko-style selection of
the flattest blocks for luma, a robust low-percentile estimate for chroma (regularized toward the luma curve),
and clipped blocks excluded. The effective noise variance at a point is `psd[scale][channel][k] · gain[channel](local luma)`.

**Area checks.** Detail is detected per channel as 32 px tiles whose noise energy is locally too high, measured after a
robust low-order surface has been removed from the tile energies. A smooth change in noise level (brightness-dependent noise,
vignetting, uneven compression) is legitimate and is not flagged. The tolerance accounts for heavy-tailed, compressed chroma noise
and small tile counts. Tile-mean variance is compared with the next coarser scale's noise level, so blotchy low-frequency
chroma noise is not mistaken for structure. Clipping is detected as a histogram pile-up at an extreme code.

**Filter** (`Sources/DenoiseCore/Shaders.swift`):
1. Hierarchical block motion estimation (5 levels, with predictor smoothness).
2. Per patch, a match in every frame of the temporal window: integer search, then half-pel refinement on the pilot,
   with an interpolation-noise bias correction. Rejection uses a noise-relative threshold plus a tolerance relative
   to the patch's own signal variance, to handle occlusions and scene cuts.
3. A 3D transform of each motion-aligned group (2D DCT per patch, then a temporal DCT), shrunk against the profile's
   colored-noise variance. Pass 1 uses hard thresholding to produce a pilot; pass 2 applies an empirical Wiener filter
   using that pilot (VBM3D-style). Kaiser-weighted aggregation.
4. Steps 1–3 run at 4 scales. A band-limited Laplacian fusion lets the coarse scales remove the low and very-low
   frequency noise that 8×8 blocks cannot reach.

## Validation

Synthetic test material: a moving 720p clip, with signal-dependent shot and read noise added in linear light,
demosaic-like correlated grain, low-frequency chroma blotches, and gamma. Y/U/V PSNR in dB (ffmpeg's measurement):

| | Y | U | V |
|---|---|---|---|
| noisy | 33.2 | 36.1 | 35.9 |
| ffmpeg hqdn3d (best tuned) | 34.5 | 40.6 | 40.7 |
| ffmpeg bm3d (best tuned, white-noise model) | 34.0 | 38.2 | 38.0 |
| ffmpeg nlmeans (best tuned) | 38.0 | 43.9 | 43.9 |
| **Denoise, auto profile, radius 2** | **≈40.9** | **≈48.0** | **≈48.2** |

* The measured profile matches the true noise spectrum within about 1% at every scale where it can be measured.
  The brightness curve matches within about 3%.
* A clip with a fast-moving object and a hard scene cut showed no ghosting.

## Limitations

* Rotation metadata is not applied in the viewer; it is carried to the output.
* Interlaced material is processed as progressive.
* No dust and scratches or flicker filters.
