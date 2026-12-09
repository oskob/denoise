# Denoise

A native macOS (Metal) noise reducer for **video and still photos (including RAW)**, built on **noise profiling**, in the spirit of Neat Video.
It uses classical signal processing, not AI. For photos there is one optional exception: [Neural Detail](#neural-detail-ai-stills-optional),
which you turn on yourself.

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
   * presets: the left pane (toolbar button to hide it) keeps every built profile in a folder per camera model
   * temporal radius (1–5), temporal noise level, motion threshold
   * spatial luma/chroma noise levels, plus per-band levels (High, Mid, Low, Very Low, Ultra Low). The defaults are
     1, 1, 1.5, 2, 2.5: what is left of the noise in the coarse bands reads as mottle, and these levels leave about a
     third of it at 15–30 px (measured on a Canon M50 RAW, ISO 6400) without visible loss of detail
   * noise reduction amount (luma/chroma), noise-aware sharpening, quality. Amount and sharpen are applied after
     filtering, so they update instantly. **Amount** below 100% brings back the removed noise split at ~1 px: the fine
     grain with weight 1 − a, the coarse part (blotches) with (1 − a)³, so 70% keeps 30% of the fine grain but under 3%
     of the mottle (the DNG output does the same per sensor colour). **Sharpen** restores crispness lost in denoising: it boosts only detail that
     is clearly above the noise left after filtering (the threshold follows brightness through the profile's gain curve),
     with a soft knee and a clamp to the 5×5 min/max (±10%) so edges get no halos. Start at 20–40% and judge at 100% zoom.
     **Detail** puts back what the filter removed, but only where the filtered image has texture (local high-pass energy
     well above the noise): hair, fabric, foliage. The grain that comes with it is hidden by the texture, and flat areas stay
     clean. Nothing is synthesized, so it can't create artifacts. It is a visual trade: at 100% it costs about 0.2 dB PSNR on
     the synthetic video test. An edge-directed version (averaging the removed part along edges) was tried first and
     dropped: it added faint streaks to skin and nothing measurable.
   * Each section has a **?** button that explains what it does.
   * The **☀ slider** in the bottom bar lifts shadows in the viewer only, so dark noise is easier to judge. It never affects the profile or the render.
3. **Render** (⌘E). Set in/out points with I/O, or drag the yellow handles on the timeline (drag the bar on top to move the range). Outputs **ProRes 422 HQ** (10-bit 4:2:2) by default: no bit-depth or chroma loss for 10-bit 4:2:2 or 4:2:0 sources such as GH5 HLG. Tested: a pure decode-to-encode pass is identical on 99.8% of pixels and within 1 code elsewhere (ProRes's own generation loss), and the denoised output uses the full set of 10-bit codes. ProRes 422 and 4444 are also available. HEVC 10-bit (4:2:0, bitrate matched to the source) is for delivery only. **Dither 10-bit output** (export option, off by default) adds ±1-code TPDF dither before rounding to 10 bit, with a new pattern every frame. On a shallow-gradient test it cut banding 7× (0.19 to 0.026 codes RMS) and added 0.57 codes of grain (the source had 3). Use it when the result will be graded hard. The source's movie metadata (camera, dates, camera XML) is copied, plus the capture info, so a rendered file still matches its presets. Color tags are copied exactly as in the source (including HLG/PQ); missing tags are not guessed. Audio passes through. The viewer displays HLG, PQ and BT.2020 footage in the correct color space.

## Still photos and RAW

Open a photo (⌘O or drag and drop): RAW (Canon CR3/CR2, Nikon, Sony, Fujifilm, Panasonic RW2, DNG, and more: anything macOS
can read), TIFF, JPEG, HEIC or PNG. The workflow is the same as for video: profile, adjust, render.

### RAW data mode (default for RAW files)

Bayer RAW files (Canon, Nikon, Sony, Panasonic, Olympus, Bayer DNG…) are denoised **before demosaicing**, on the sensor data
itself. Straight off the sensor the noise is fine-grained and independent at every pixel, so it is easiest to separate from
detail. Demosaicing smears it into correlated clumps and "worms" that look like texture. The switch is in the profile panel.

* **Reading the data:** [LibRaw](https://www.libraw.org) 0.22.3 is built into the app (`Sources/CLibRaw`, CDDL / LGPL 2.1,
  licence files included, unmodified). X-Trans and Foveon files fall back to developing first.
* **No profile to build:** the sensor noise model (variance = a·signal + b) is estimated from the image itself (per
  brightness bin, the flattest 8×8 blocks). A generalized Anscombe transform then makes the noise uniform, and the profile
  is computed exactly from that model, so texture can't mislead it. On M50 files the estimate is within 2–4% of the true
  model.
* **Filter domain:** the stabilized mosaic is bilinearly demosaiced (in the stabilized domain, where the noise is uniform)
  and filtered at full resolution as Y, P, Q. Afterwards each sensor pixel keeps only its own colour, and the real
  demosaicing happens later on clean data. The inverse uses the exact unbiased inverse of the transform, and a
  per-brightness correction measured against the noisy data keeps the mean level exact. A first version packed each 2×2
  block into one half-resolution pixel (Y, C1, C2 + G1−G2). It measured well but halved luminance resolution: soft, and
  boxy once sharpened. It was replaced.
* **Luma/chroma split:** a plain bilinear split put every sensor pixel's deviation from its neighbours (the finest
  grain) into the chroma planes, and weighted the colours (¼, ½, ¼) while the developed luminance of a Canon is about
  (0.24, 0.88, −0.11). Removing only colour noise then also removed about two thirds of the luminance grain and left
  the coarse part: blotchy, where Adobe leaves fine grain. Now the chroma planes keep only the smooth colour
  (5×5 binomial), luminance keeps each pixel's own value minus that colour, and the luminance weights come from the
  camera's colour matrix (chroma directions with zero luminance weight). With only colour noise removed the developed
  luminance keeps 68–99 % of its noise per band (before 24–43 %). `DN_RAWSPLIT=0` restores the plain split.
* **Same look as a normal development:** our DNG carries only the single (D65) colour matrix LibRaw knows, while
  Core Image develops the RAW file itself with the camera's own profile; under warm light blue came out up to 25 %
  high. Per image, both are developed at 1/8 size and a 3×3 matrix is fitted in linear ProPhoto (relative error
  weighted); it is applied to every development in RAW data mode (preview and TIFF), so colours match within ~3 %.
  The TIFF is cropped to the camera's default crop (e.g. 6000×4000 of the 6024×4020 visible area), and the DNG
  carries it as DefaultCrop tags. `DN_NOCOLOURFIX=1` turns the correction off.
* **Shadow colour noise:** in deep shadows real sensors have more low-frequency colour noise than the
  sensor model predicts (olive/magenta blotches after denoising). On opening, the coarse-scale chroma noise of
  the image (at 1/4 and 1/16 size, low quantile of 16×16 / 8×8 blocks per brightness, against model noise
  put through the same steps) is measured, and the chroma gain below the mid-tones is raised to cover it
  (running minimum from black upward, so textured areas cannot raise it).
* **Finishing on the developed image:** Luminance / Chrominance amount, Detail and Sharpen work on the developed
  full-resolution result, against the developed original. The noise level they need is measured per brightness from those
  two.
* **Development:** the denoised data is written as a DNG and developed by Core Image. The original shown in the viewer goes
  through the same DNG development, so before and after differ only in noise. Lens corrections are not applied in either
  (your editor applies them to the DNG).
* **Output:** **DNG** (denoised RAW with the original EXIF, for Lightroom, Camera Raw, Capture One or Photos; Luminance
  amount is applied per sensor pixel, Detail and Sharpen are left to the editor) or a developed 16-bit TIFF with everything
  applied.
* **Measured** (Canon M50, clean ISO 100 shots plus simulated noise with the M50's ISO 4000 noise model; PSNR of the
  developed image against the clean one):

  | Shot | Denoise after developing | RAW data mode |
  |---|---|---|
  | Indoor scene | Y 39.6 · Cb 44.6 · Cr 47.3 dB | **Y 44.0 · Cb 45.0 · Cr 48.0** dB |
  | Hair / face | Y 41.6 · Cb 43.7 · Cr 46.0 dB | **Y 42.9 · Cb 44.2 · Cr 46.6** dB |

  Hair strands and fabric stay finer, and the mean level matches the clean image (denoising after developing leaves it
  about 1% too bright, because noise lifts the shadows when it is developed). About 7–8 s per 24 MP image (M1 Pro), the same
  as denoising after developing.

### Developing first (other images, or RAW data mode off)

* **RAW development.** Core Image develops the RAW with its own noise reduction, sharpening, local tone mapping and moiré
  reduction **turned off**, so the untouched noise reaches the profile and the filter. White balance and exposure are as
  shot; lens corrections are left to your editor. Working space: ProPhoto RGB (ROMM), 32-bit float.
* **Output: 16-bit TIFF** (uncompressed) in ProPhoto RGB for RAW, or the image's own colour space otherwise, with the original EXIF
  (camera, lens, ISO, exposure, date, GPS, IPTC). Orientation is applied to the pixels. Lightroom, Capture One and Photoshop
  read it directly.
* **Single image:** there are no neighbouring frames, so each group is filled BM3D-style with the most similar 8×8 patches
  from the same image: 8 per group (15 in Best quality), searched within ±18 px on a 3 px grid and at least 6 px away so
  their noise is independent. The best 3 (Best: all) are written back to their own positions as well. Without this, a single
  image only gets 2D DCT shrinkage, which leaves streaky, JPEG-like residue in smooth areas at high ISO. Synthetic test:
  +0.3 dB luma, +1.2 dB chroma. About 8 s per 24 MP image (Best: about 28 s). Video and bursts do not use it: with temporal
  neighbours, mixing in same-frame patches measured 0.4–0.5 dB worse.
* **Burst:** select several images of the same size (e.g. a handheld series) and they become frames. The motion-compensated
  temporal filter then uses the neighbouring shots, with the same motion rejection as for video. You can render one image or
  all of them, one TIFF each (`<name>_denoised.tif`).
* Camera, ISO and exposure come from EXIF and presets are named after them, as for video (e.g. `Canon EOS M50 - ISO 6400`).
  Still and video presets never match each other: the noise of a RAW and of an H.264 video from the same camera is completely
  different.
* Tested on Canon EOS M50 CR3 files (24 MP, ISO 4000–6400): about 3–6 s per image on an M1 Pro, with the mean level
  unchanged to within 0.1%.

CLI for batch work and evaluation:

```bash
dncli info in.mov                                  # camera, ISO, exposure, gamma from metadata
dncli blend --iso 1250 out.json a.json b.json      # estimate a profile between measured ISOs
dncli noisecurve a.mov b.mov                       # region-free noise vs brightness, to compare clips
dncli analyze in.mov --frame 100 --auto
dncli denoise in.mov out.mov --frame 100 --rect 600,400,200,200 --radius 3 --codec proRes422HQ
dncli denoise IMG_6104.CR3 IMG_6104_denoised.dng --rawdata                # RAW data mode, denoised DNG
dncli denoise IMG_6104.CR3 IMG_6104_denoised.tif --rawdata --detail 0.5   # same, developed TIFF
dncli rawexp clean_ISO100.CR3 --like noisy.CR3 --out dir                  # RAW data mode vs developing first, PSNR
dncli denoise IMG_6104.CR3 IMG_6104_denoised.tif --auto                   # one photo, developed first
dncli denoise a.CR3,b.CR3,c.CR3 outfolder --auto --radius 1               # burst, one TIFF per image
dncli eval --clean clean.mov --noisy noisy.mov --auto --radius 2     # PSNR vs ground truth
dncli denoise IMG_5088.CR3 out.tif --rawdata --neural 1                   # with Neural Detail (model installed)
dncli denoise IMG_5088.CR3 out.dng --rawdata --neural 1 --neural-separate # DNG + out_ai_detail.tif layer
```

### Neural Detail (AI, stills, optional)

An extra step after denoising, for photos: an AI model redraws fine detail the noise hid (hair strands, eyelashes,
fabric, edges). In the **Neural Detail (AI)** section, **Generate Neural Detail** runs it over the whole image at full
resolution (about 3 minutes for a 24 MP image on an M1 Pro, 176 tiles); the **Blend** slider then mixes it in instantly, in the preview and in the render.
In a **DNG** the detail is baked into the sensor data: the luma change is turned into a gain per sensor pixel (the same
for all colours), using the pipeline's local slope measured by developing the image twice, once 2 % brighter. White
balance, exposure and tone stay editable in the raw editor; the blend amount is fixed in the file.
**Export** (bottom of the right panel) can instead write the detail as a **separate layer**, `<name>_ai_detail.tif`, next to
the image without AI: per channel 0.5 + (with − without)/2, computed in the **Layer space** you pick, which must be the
colour space of the Photoshop document (sRGB, Display P3, Adobe RGB, ProPhoto, or the image's own). In another space
Photoshop converts the layer, its neutral grey moves off 0.5 (ProPhoto 0.5 becomes 146/255 in sRGB) and the image gets
brighter. In Photoshop, put it on top with blend mode **Linear Light** (base + 2·(layer − 0.5) = the image with the
detail, as baked in), then mask or lower its opacity as you like. The layer is always written at 100 % (Blend is not applied):
opacity 100 % = Blend 1.0.
In a DNG the detail comes out about 20–30 % weaker than in a TIFF (the raw editor's demosaicing softens the finest band)
and none is added in clipped highlights. It runs on the Mac (Core ML, GPU); nothing is uploaded.

* **Model:** [HYPIR-SD2](https://github.com/XPixelGroup/HYPIR) (XPixelGroup / SupPixel; its licence allows non-commercial use only and does not allow redistributing the weights, so the model is not shipped with Denoise), a one-step diffusion
  restorer: Stable Diffusion 2.1 base with a LoRA, run once at a fixed timestep. It is general-purpose (no training on your
  camera). `scripts/neural/convert_hypir.py` merges the LoRA, bakes in a fixed prompt and the timestep, and converts
  encode → one UNet step → decode into one Core ML model (512×512 tiles, FP16, about 1.7 GB) in
  `~/Library/Application Support/Denoise/Models`. Setup instructions are at the top of the script (about 3.4 GB of weights
  to download, then about a minute to convert). Without the model the AI section is off and shows **Set Up AI Model…**.
  **Download & Build** does all of it in one go (`NeuralInstall.swift`): it takes `uv` from the PATH or downloads a
  pinned release (checked by SHA-256), sets up a private Python 3.12 with the pinned packages of
  `scripts/neural/requirements.txt`, runs the script (weights from Hugging Face: `lxq007/HYPIR`, the location HYPIR's
  README gives, and the `sd2-community` mirror of SD 2.1 base), compiles and checks the model, replaces the installed
  one and deletes the rest (Python, PyTorch, weights) from `~/Library/Caches/Denoise/ModelBuild`. A failed build keeps
  that folder and its `build.log`, so a retry skips what is already downloaded. Denoise does not host the model.
  **Choose File…** takes a converted `.mlpackage`, a `.mlmodelc` or a `.zip` holding one, checks its interface (input
  `image`, output `restored`, 1×3×512×512) and installs it. From the command line: `dncli model build`,
  `dncli model install <file>`, `dncli model remove`. Licence texts:
  `scripts/neural/licenses/`. Core ML and PyTorch outputs differ by 0.0005 on average (0.025 at most).
* **It must run on the denoised image.** Fed the noisy image at ISO 4000 it fails (keeps the grain, loses the eye);
  fed the classical result it brings back iris, lashes, hair and spectacle hinges.
* **Only fine detail is kept** (`Neural.swift`), from the model's luminance. Used as is, the model also changes tone and
  contrast, adds grain-like texture to out-of-focus areas and turns soft shading on skin into wrinkles. So:
  * low frequencies (tone, colour, shape) always come from the classical result;
  * the finest band (below ~1 px scale) comes from the model;
  * the ~1–4 px band, where structure is coarse enough for the sensor to have seen it, is kept where the noisy original
    confirms it (local least-squares fit against the removed noise) or up to the structure the denoised image already has
    there: the model may sharpen what exists, not draw new lines on smooth skin;
  * detail fades out in deep shadows, where the capture carries no information (the model made "stars" in a black sofa).
  * The prompt describes a sharp subject on a blurred background. "Sharp focus, fine detail" made it texture the bokeh.
* **The detail is generated, not measured.** It is plausible and consistent with the image, not recovered information.
  Check faces and text at 100%.
* Small general models were tried first (SCUNet real-GAN, Real-ESRGAN x2, 9–17 M parameters): they smoothed the image
  but added no detail at this noise level, and were worse than the classical result when run on the noisy image.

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
* Neural Detail is for stills only (a frame-by-frame diffusion model would flicker in video).

## Licence

Denoise is released into the public domain under [The Unlicense](LICENSE): do anything you like with it. Exceptions,
which keep their own licences: LibRaw (`Sources/CLibRaw/LibRaw`, LGPL 2.1 or CDDL 1.0), `scripts/neural/convert_hypir.py`
(derived from HYPIR's code: HYPIR licence, non-commercial use only) and the Neural Detail model built from HYPIR's weights
(HYPIR licence, non-commercial use only, and CreativeML Open RAIL++-M for Stable Diffusion 2.1). See [LICENSE](LICENSE)
and `scripts/neural/licenses/`.
