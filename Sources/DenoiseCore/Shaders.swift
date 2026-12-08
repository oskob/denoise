// Metal compute kernels for the denoiser, compiled at runtime.
//
// Design overview
// ---------------
// Frames are processed as three float planes (Y, Cb, Cr) in normalized video
// units (Y in [0,1], C in [-0.5,0.5]), at the native chroma subsampling of the
// decoded stream (4:2:2 by default). Every plane is decomposed into a small
// pyramid (scales 0..S-1). At each scale the plane is filtered by a two-pass
// motion compensated 3D transform filter (in the spirit of VBM3D/VBM4D):
//
//   pass 1: groups of motion-aligned 8x8 patches (one per frame of the temporal
//           window) -> 2D DCT -> 1D temporal DCT -> hard threshold against the
//           colored-noise variance from the noise profile -> inverse -> weighted
//           aggregation  ==> "basic estimate" (pilot)
//   pass 2: groups re-matched on the pilot; empirical Wiener shrinkage using the
//           pilot spectrum and the profile's noise PSD.
//
// The per-coefficient noise variance is  psd[scale][plane][k] * gain[plane](L)
// where psd is the measured 8x8 DCT power spectrum of the noise at that scale
// (colored noise, i.e. correlation from demosaicing / compression is modeled)
// and gain(L) is the brightness dependency of the noise.
// The scales are fused Laplacian-style so that low/very-low frequency noise
// (blotchy chroma) is removed by the coarse scales.

let shaderSource = #"""
#include <metal_stdlib>
using namespace metal;

#ifdef USE_HALF
typedef half ft;      // patch storage / transform arithmetic
#else
typedef float ft;
#endif

#ifdef MAXF_OVERRIDE
#define MAXF MAXF_OVERRIDE
#else
#define MAXF 11
#endif

// ---------------------------------------------------------------- IO

struct UnpackParams { uint w, h, cw, ch, yStride, cStride; float yOff, yScale, cOff, cScale; };

kernel void unpack16(device const ushort* ysrc [[buffer(0)]],
                     device const ushort* csrc [[buffer(1)]],
                     device float* Y [[buffer(2)]],
                     device float* Cb [[buffer(3)]],
                     device float* Cr [[buffer(4)]],
                     constant UnpackParams& p [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]])
{
    if (g.x < p.w && g.y < p.h)
        Y[g.y * p.w + g.x] = (float(ysrc[g.y * p.yStride + g.x]) - p.yOff) * p.yScale;
    if (g.x < p.cw && g.y < p.ch) {
        uint i = g.y * p.cStride + 2 * g.x;
        Cb[g.y * p.cw + g.x] = (float(csrc[i]) - p.cOff) * p.cScale;
        Cr[g.y * p.cw + g.x] = (float(csrc[i + 1]) - p.cOff) * p.cScale;
    }
}

kernel void unpack8(device const uchar* ysrc [[buffer(0)]],
                    device const uchar* csrc [[buffer(1)]],
                    device float* Y [[buffer(2)]],
                    device float* Cb [[buffer(3)]],
                    device float* Cr [[buffer(4)]],
                    constant UnpackParams& p [[buffer(5)]],
                    uint2 g [[thread_position_in_grid]])
{
    if (g.x < p.w && g.y < p.h)
        Y[g.y * p.w + g.x] = (float(ysrc[g.y * p.yStride + g.x]) - p.yOff) * p.yScale;
    if (g.x < p.cw && g.y < p.ch) {
        uint i = g.y * p.cStride + 2 * g.x;
        Cb[g.y * p.cw + g.x] = (float(csrc[i]) - p.cOff) * p.cScale;
        Cr[g.y * p.cw + g.x] = (float(csrc[i + 1]) - p.cOff) * p.cScale;
    }
}

struct PackParams {
    uint w, h, cwOut, chOut, yStride, cStride;
    uint cwIn, chIn;
    float sx, sy;               // chroma in-coord = (o + 0.5) * s - 0.5
    float yOff, yScale, cOff, cScale;
    float maxv, quant;          // max code value, quantization step (e.g. 64 for 10 bit in 16)
    float dither;               // 1 = TPDF dither before rounding, 0 = plain rounding
    uint seed;                  // per-frame seed so the dither pattern changes every frame
};

// TPDF dither in [-1, 1] quantization steps (sum of two independent uniform [-0.5, 0.5])
inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
inline float tpdf(uint x, uint y, uint seed, uint ch) {
    uint h1 = pcg_hash(x ^ pcg_hash(y ^ pcg_hash(seed * 4u + ch)));
    uint h2 = pcg_hash(h1 ^ 0x9E3779B9u);
    return float(h1) * (1.0f / 4294967296.0f) + float(h2) * (1.0f / 4294967296.0f) - 1.0f;
}

inline float bilinear(device const float* src, int w, int h, float x, float y) {
    x = clamp(x, 0.0f, float(w - 1));
    y = clamp(y, 0.0f, float(h - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float fx = x - x0, fy = y - y0;
    float a = src[y0 * w + x0], b = src[y0 * w + x1];
    float c = src[y1 * w + x0], d = src[y1 * w + x1];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

kernel void pack16(device const float* Y [[buffer(0)]],
                   device const float* Cb [[buffer(1)]],
                   device const float* Cr [[buffer(2)]],
                   device ushort* ydst [[buffer(3)]],
                   device ushort* cdst [[buffer(4)]],
                   constant PackParams& p [[buffer(5)]],
                   uint2 g [[thread_position_in_grid]])
{
    if (g.x < p.w && g.y < p.h) {
        float v = Y[g.y * p.w + g.x] / p.yScale + p.yOff;
        float d = p.dither * tpdf(g.x, g.y, p.seed, 0u);
        v = clamp(round(v / p.quant + d) * p.quant, 0.0f, p.maxv);
        ydst[g.y * p.yStride + g.x] = ushort(v);
    }
    if (g.x < p.cwOut && g.y < p.chOut) {
        float x = (float(g.x) + 0.5f) * p.sx - 0.5f;
        float y = (float(g.y) + 0.5f) * p.sy - 0.5f;
        float cb = bilinear(Cb, p.cwIn, p.chIn, x, y);
        float cr = bilinear(Cr, p.cwIn, p.chIn, x, y);
        float db = p.dither * tpdf(g.x, g.y, p.seed, 1u), dr = p.dither * tpdf(g.x, g.y, p.seed, 2u);
        float vb = clamp(round((cb / p.cScale + p.cOff) / p.quant + db) * p.quant, 0.0f, p.maxv);
        float vr = clamp(round((cr / p.cScale + p.cOff) / p.quant + dr) * p.quant, 0.0f, p.maxv);
        uint i = g.y * p.cStride + 2 * g.x;
        cdst[i] = ushort(vb);
        cdst[i + 1] = ushort(vr);
    }
}

struct RGBParams {
    int w, h;          // output size
    int x0, y0;        // origin in luma coords
    int lw, lh;        // luma plane size
    int cw, ch;        // chroma plane size
    int csx, csy;
    float rv, gu, gv, bu;
    int mode;          // 0 = color, 1 = Y only, 2 = Cb only, 3 = Cr only
    float gain;        // for chroma visualisation
};

kernel void to_bgra8(device const float* Y [[buffer(0)]],
                     device const float* Cb [[buffer(1)]],
                     device const float* Cr [[buffer(2)]],
                     device uchar4* out [[buffer(3)]],
                     constant RGBParams& p [[buffer(4)]],
                     uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.w || int(g.y) >= p.h) return;
    int lx = clamp(int(g.x) + p.x0, 0, p.lw - 1);
    int ly = clamp(int(g.y) + p.y0, 0, p.lh - 1);
    float y = Y[ly * p.lw + lx];
    float cx = (float(lx) + 0.5f) / float(p.csx) - 0.5f;
    float cy = (float(ly) + 0.5f) / float(p.csy) - 0.5f;
    float cb = bilinear(Cb, p.cw, p.ch, cx, cy);
    float cr = bilinear(Cr, p.cw, p.ch, cx, cy);
    float3 rgb;
    if (p.mode == 1) rgb = float3(y);
    else if (p.mode == 2) rgb = float3(0.5f + cb * p.gain);
    else if (p.mode == 3) rgb = float3(0.5f + cr * p.gain);
    else rgb = float3(y + p.rv * cr, y + p.gu * cb + p.gv * cr, y + p.bu * cb);
    rgb = clamp(rgb, 0.0f, 1.0f);
    out[g.y * p.w + g.x] = uchar4(uchar(rgb.b * 255.0f + 0.5f), uchar(rgb.g * 255.0f + 0.5f), uchar(rgb.r * 255.0f + 0.5f), 255);
}

struct CropParams { int sw, sh, dw, dh, x0, y0; };
kernel void crop(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                 constant CropParams& p [[buffer(2)]], uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.dw || int(g.y) >= p.dh) return;
    int x = clamp(int(g.x) + p.x0, 0, p.sw - 1);
    int y = clamp(int(g.y) + p.y0, 0, p.sh - 1);
    dst[g.y * p.dw + g.x] = src[y * p.sw + x];
}

// ---------------------------------------------------------------- pyramid

struct Dims { int sw, sh, dw, dh; };

// 2x decimation with a [1 3 3 1]/8 separable kernel (sample center at 2i+0.5)
kernel void down2(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                  constant Dims& d [[buffer(2)]], uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= d.dw || int(g.y) >= d.dh) return;
    const float w[4] = {0.125f, 0.375f, 0.375f, 0.125f};
    float acc = 0.0f;
    for (int j = 0; j < 4; j++) {
        int y = clamp(int(g.y) * 2 - 1 + j, 0, d.sh - 1);
        float row = 0.0f;
        for (int i = 0; i < 4; i++) {
            int x = clamp(int(g.x) * 2 - 1 + i, 0, d.sw - 1);
            row += w[i] * src[y * d.sw + x];
        }
        acc += w[j] * row;
    }
    dst[g.y * d.dw + g.x] = acc;
}

// out = fine + up(coarse) where coarse has dims (sw,sh) and out/fine have dims (dw,dh)
kernel void up2add(device const float* fine [[buffer(0)]], device const float* coarse [[buffer(1)]],
                   device float* out [[buffer(2)]], constant Dims& d [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= d.dw || int(g.y) >= d.dh) return;
    float cx = float(g.x) * 0.5f - 0.25f;
    float cy = float(g.y) * 0.5f - 0.25f;
    uint i = g.y * d.dw + g.x;
    out[i] = fine[i] + bilinear(coarse, d.sw, d.sh, cx, cy);
}

// separable [1 2 1]/4 blur (applied `taps` times worth via weight w: out = mix(x, blur(x), w))
struct BlurParams { int w, h; float mixw; };
kernel void blur121(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                    constant BlurParams& p [[buffer(2)]], uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.w || int(g.y) >= p.h) return;
    const float k[3] = {0.25f, 0.5f, 0.25f};
    float a = 0.0f;
    for (int j = 0; j < 3; j++) {
        int y = clamp(int(g.y) + j - 1, 0, p.h - 1);
        for (int i = 0; i < 3; i++) {
            int x = clamp(int(g.x) + i - 1, 0, p.w - 1);
            a += k[i] * k[j] * src[y * p.w + x];
        }
    }
    float x = src[g.y * p.w + g.x];
    dst[g.y * p.w + g.x] = x + p.mixw * (a - x);
}

kernel void sub(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = a[i] - b[i];
}

// out = a + t * (b - a)
kernel void blend(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                  device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                  constant float& t [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if (i < n) out[i] = a[i] + t * (b[i] - a[i]);
}

// Grain retention ("amount" below 100 %): puts back part of the removed noise r = N - F, split at ~1 px
// (5-tap binomial, sigma 1): the fine part with weight `fine`, the coarse part (blotches) with `coarse`,
// which is much smaller. Fine grain reads as natural; coarse residual noise reads as mottle.
struct GrainParams { int w, h; float fine, coarse; };
kernel void grain_mix(device const float* N [[buffer(0)]], device const float* F [[buffer(1)]],
                      device float* out [[buffer(2)]], constant GrainParams& p [[buffer(3)]],
                      uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.w || int(g.y) >= p.h) return;
    const float k[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float c = 0.0f;
    for (int j = 0; j < 5; j++) {
        int y = clamp(int(g.y) + j - 2, 0, p.h - 1);
        for (int i = 0; i < 5; i++) {
            int x = clamp(int(g.x) + i - 2, 0, p.w - 1);
            int q = y * p.w + x;
            c += k[i] * k[j] * (N[q] - F[q]);
        }
    }
    int o = g.y * p.w + g.x;
    float r = N[o] - F[o];
    out[o] = F[o] + p.fine * (r - c) + p.coarse * c;
}

// Noise-aware unsharp mask (luma):
//   d = x - gauss(x)                      fine detail (Gaussian, sigma ~1 px)
//   t = thresh * sqrt(gain(L))            residual-noise level at this brightness
//   y = x + amount * d * d^2/(d^2 + t^2)  detail well above t is boosted fully, noise-level detail barely
// then clamped to the 3x3 neighbourhood range plus a small margin, so edges do not get halos.
struct SharpParams { int w, h; float amount, thresh; };
inline float lut_gain_s(device const float* lut, float L) {
    float x = clamp(L, 0.0f, 1.0f) * 63.0f;
    int i = min(int(x), 62);
    return mix(lut[i], lut[i + 1], x - float(i));
}
kernel void sharpen(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                    constant SharpParams& p [[buffer(2)]], device const float* gainLut [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.w || int(g.y) >= p.h) return;
    const float k[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    float b = 0.0f;
    float mn = INFINITY, mx = -INFINITY;
    for (int j = 0; j < 5; j++) {
        int y = clamp(int(g.y) + j - 2, 0, p.h - 1);
        for (int i = 0; i < 5; i++) {
            int x = clamp(int(g.x) + i - 2, 0, p.w - 1);
            float v = src[y * p.w + x];
            b += k[i] * k[j] * v;
            mn = min(mn, v); mx = max(mx, v);
        }
    }
    float x = src[g.y * p.w + g.x];
    float d = x - b;
    float t = p.thresh * sqrt(max(lut_gain_s(gainLut, x), 1e-6f));
    float s = d * d / (d * d + t * t + 1e-12f);
    float y = x + p.amount * d * s;
    float margin = 0.1f * (mx - mn);
    dst[g.y * p.w + g.x] = clamp(y, mn - margin, mx + margin);
}

// ---------------------------------------------------------------- detail recovery
// Puts back what the filter removed (noisy - filtered), but only where the filtered image has texture:
// high-pass energy well above the noise level there. In texture the returning grain is masked by the
// detail and reads as crispness (hair, fabric, foliage); flat areas (skin, sky, walls) stay clean.
// Nothing is synthesized, so it cannot create artifacts: at most original noise comes back in texture.

struct DetailParams { int w, h; float amount, sigma2, lo, hi; };

kernel void detail_recover(device const float* F [[buffer(0)]], device const float* N [[buffer(1)]],
                           device const float* gainLut [[buffer(2)]], device float* out [[buffer(3)]],
                           constant DetailParams& p [[buffer(4)]], uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.w || int(g.y) >= p.h) return;
    uint idx = g.y * p.w + g.x;
    float x = F[idx];
    float s2 = p.sigma2 * lut_gain_s(gainLut, x);
    float T = 0.0f;
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            int xx = clamp(int(g.x) + i, 1, p.w - 2), yy = clamp(int(g.y) + j, 1, p.h - 2);
            float c = F[yy * p.w + xx];
            float b = (F[(yy - 1) * p.w + xx] + F[(yy + 1) * p.w + xx] + F[yy * p.w + xx - 1] + F[yy * p.w + xx + 1]) * 0.25f;
            T += (c - b) * (c - b);
        }
    }
    T /= 25.0f;
    float m = smoothstep(p.lo, p.hi, T / max(s2, 1e-12f));
    out[idx] = x + p.amount * m * (N[idx] - x);
}

// ---------------------------------------------------------------- motion estimation

struct MEParams { int w, h, bw, bh, searchR, hasParent, pw, ph; float lambda; };

inline float block_sad(thread const float* c, device const float* ref, int w, int h, int ox, int oy) {
    float s = 0.0f;
    for (int j = 0; j < 8; j++) {
        int y = clamp(oy + j, 0, h - 1);
        for (int i = 0; i < 8; i++) {
            int x = clamp(ox + i, 0, w - 1);
            s += abs(c[j * 8 + i] - ref[y * w + x]);
        }
    }
    return s;
}

kernel void me_search(device const float* cur [[buffer(0)]],
                      device const float* ref [[buffer(1)]],
                      device const int2* parent [[buffer(2)]],
                      device int2* out [[buffer(3)]],
                      constant MEParams& p [[buffer(4)]],
                      uint2 g [[thread_position_in_grid]])
{
    if (int(g.x) >= p.bw || int(g.y) >= p.bh) return;
    int ox = min(int(g.x) * 8, max(p.w - 8, 0));
    int oy = min(int(g.y) * 8, max(p.h - 8, 0));
    float c[64];
    for (int j = 0; j < 8; j++)
        for (int i = 0; i < 8; i++)
            c[j * 8 + i] = cur[clamp(oy + j, 0, p.h - 1) * p.w + clamp(ox + i, 0, p.w - 1)];

    int2 best = int2(0);
    float bestCost = INFINITY;
    int2 pred = int2(0);
    if (p.hasParent) {
        int px = min(int(g.x) / 2, p.pw - 1), py = min(int(g.y) / 2, p.ph - 1);
        pred = parent[py * p.pw + px] * 2;
        int2 cands[6];
        cands[0] = pred;
        cands[1] = parent[py * p.pw + max(px - 1, 0)] * 2;
        cands[2] = parent[py * p.pw + min(px + 1, p.pw - 1)] * 2;
        cands[3] = parent[max(py - 1, 0) * p.pw + px] * 2;
        cands[4] = parent[min(py + 1, p.ph - 1) * p.pw + px] * 2;
        cands[5] = int2(0);
        for (int k = 0; k < 6; k++) {
            int2 d = cands[k];
            float cost = block_sad(c, ref, p.w, p.h, ox + d.x, oy + d.y) + p.lambda * float(abs(d.x - pred.x) + abs(d.y - pred.y));
            if (cost < bestCost) { bestCost = cost; best = d; }
        }
        // iterative small diamond refinement
        for (int it = 0; it < 3; it++) {
            int2 center = best;
            bool moved = false;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    int2 d = center + int2(dx, dy);
                    float cost = block_sad(c, ref, p.w, p.h, ox + d.x, oy + d.y) + p.lambda * float(abs(d.x - pred.x) + abs(d.y - pred.y));
                    if (cost < bestCost) { bestCost = cost; best = d; moved = true; }
                }
            if (!moved) break;
        }
    } else {
        for (int dy = -p.searchR; dy <= p.searchR; dy++)
            for (int dx = -p.searchR; dx <= p.searchR; dx++) {
                float cost = block_sad(c, ref, p.w, p.h, ox + dx, oy + dy) + p.lambda * float(abs(dx) + abs(dy));
                if (cost < bestCost) { bestCost = cost; best = int2(dx, dy); }
            }
    }
    out[g.y * p.bw + g.x] = best;
}

// ---------------------------------------------------------------- helpers for patch kernels

inline float tg_sum(float v, threadgroup float* scratch, uint sg, uint lane) {
    float s = simd_sum(v);
    if (lane == 0) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = scratch[0] + scratch[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

inline float lut_gain(device const float* lut, float L) {
    float x = clamp(L, 0.0f, 1.0f) * 63.0f;
    int i = min(int(x), 62);
    float f = x - float(i);
    return mix(lut[i], lut[i + 1], f);
}

#define REJECT -32768

// ---------------------------------------------------------------- patch matching (luma)

struct MatchParams {
    int w, h, step, gw, gh, nFrames, center, R;
    int scaleShift, mvW, mvH, planeSize;
    float thrMul, thrAbs, psdMean;
    int usePilot;
    int subpel;            // half-pel refinement
    float pilotNoise;      // residual noise of the pilot relative to the profile (variance ratio)
    float relTol;          // tolerance relative to the patch signal variance
};

// bilinear fetch with edge clamping
inline float fetch(device const float* fr, int w, int h, float x, float y) {
    x = clamp(x, 0.0f, float(w - 1));
    y = clamp(y, 0.0f, float(h - 1));
    int x0 = int(x), y0 = int(y);
    float fx = x - float(x0), fy = y - float(y0);
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float a = fr[y0 * w + x0], b = fr[y0 * w + x1], c = fr[y1 * w + x0], d = fr[y1 * w + x1];
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

kernel void match_patches(device const float* frames [[buffer(0)]],
                          device const float* pilot [[buffer(1)]],
                          device const int2* mv [[buffer(2)]],
                          device const float* gainLut [[buffer(3)]],
                          device int2* out [[buffer(4)]],
                          constant MatchParams& p [[buffer(5)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[2];
    threadgroup float refp[64];
    threadgroup float part[MAXF * 25 * 8];
    threadgroup float ssdA[MAXF * 25];
    threadgroup int2 predS[MAXF];
    threadgroup int2 bestS[MAXF];
    threadgroup float bestV[MAXF];
    threadgroup float subA[MAXF * 8];

    int gx = int(tg.x), gy = int(tg.y);
    if (gx >= p.gw || gy >= p.gh) return;
    int px = min(gx * p.step, p.w - 8);
    int py = min(gy * p.step, p.h - 8);
    int tx = int(tid.x), ty = int(tid.y);
    int lid = ty * 8 + tx;
    device const float* src = p.usePilot ? pilot : frames;
    float r = src[p.center * p.planeSize + (py + ty) * p.w + px + tx];
    refp[lid] = r;
    float L = tg_sum(frames[p.center * p.planeSize + (py + ty) * p.w + px + tx], scratch, sg, lane) / 64.0f;
    float sigma2 = p.psdMean * lut_gain(gainLut, L);
    float rmean = tg_sum(r, scratch, sg, lane) / 64.0f;
    float rvar = tg_sum((r - rmean) * (r - rmean), scratch, sg, lane) / 64.0f;
    float sigVar = max(0.0f, rvar - sigma2 * (p.usePilot ? p.pilotNoise : 1.0f));
    float thr = p.thrMul * sigma2 + p.thrAbs + p.relTol * sigVar;

    // motion field lookup (field is in scale-0 luma pixel units on an 8x8 grid)
    int cx0 = (px + 4) << p.scaleShift, cy0 = (py + 4) << p.scaleShift;
    int bx = clamp(cx0 / 8, 0, p.mvW - 1), by = clamp(cy0 / 8, 0, p.mvH - 1);
    float scale = 1.0f / float(1 << p.scaleShift);
    if (lid < p.nFrames) {
        int2 m = mv[lid * p.mvW * p.mvH + by * p.mvW + bx];
        predS[lid] = int2(round(float2(m) * scale));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // integer search: (frame, candidate, row) partial SSDs in parallel
    int side = 2 * p.R + 1, nC = side * side;
    int tasks = p.nFrames * nC * 8;
    for (int t = lid; t < tasks; t += 64) {
        int f = t / (nC * 8);
        int rem = t - f * nC * 8;
        int c = rem >> 3, row = rem & 7;
        float acc = 0.0f;
        if (f != p.center) {
            int dx = c % side - p.R, dy = c / side - p.R;
            int2 pr = predS[f];
            int qx = clamp(px + pr.x + dx, 0, p.w - 8);
            int qy = clamp(py + pr.y + dy, 0, p.h - 8);
            device const float* fr = src + f * p.planeSize + (qy + row) * p.w + qx;
            for (int i = 0; i < 8; i++) { float d = refp[row * 8 + i] - fr[i]; acc += d * d; }
        }
        part[t] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = lid; t < p.nFrames * nC; t += 64) {
        float a = 0.0f;
        for (int row = 0; row < 8; row++) a += part[t * 8 + row];
        int c = t % nC;
        int dx = c % side - p.R, dy = c / side - p.R;
        // tiny bias toward the predictor to stabilise flat areas
        ssdA[t] = a * (1.0f + 0.02f * float(abs(dx) + abs(dy)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < p.nFrames) {
        int f = lid;
        float best = INFINITY; int2 bd = int2(0);
        int2 pr = predS[f];
        for (int c = 0; c < nC; c++) {
            float v = ssdA[f * nC + c];
            if (v < best) {
                best = v;
                int dx = c % side - p.R, dy = c / side - p.R;
                int qx = clamp(px + pr.x + dx, 0, p.w - 8), qy = clamp(py + pr.y + dy, 0, p.h - 8);
                bd = int2(qx - px, qy - py);
            }
        }
        bestS[f] = bd; bestV[f] = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // half-pel refinement around the best integer position
    if (p.subpel) {
        float s2 = sigma2 * (p.usePilot ? p.pilotNoise : 1.0f);
        int stasks = p.nFrames * 8 * 8;   // frame, offset (8 neighbours), row
        for (int t = lid; t < stasks; t += 64) {
            int f = t >> 6, o = (t >> 3) & 7, row = t & 7;
            int oo = o < 4 ? o : o + 1;         // skip the centre of the 3x3
            int hx = oo % 3 - 1, hy = oo / 3 - 1;
            float acc = 0.0f;
            if (f != p.center) {
                float qx = float(px + bestS[f].x) + 0.5f * float(hx);
                float qy = float(py + bestS[f].y) + 0.5f * float(hy);
                if (qx < 0.0f || qy < 0.0f || qx > float(p.w - 8) || qy > float(p.h - 8)) acc = INFINITY;
                else {
                    device const float* fr = src + f * p.planeSize;
                    for (int i = 0; i < 8; i++) {
                        float d = refp[row * 8 + i] - fetch(fr, p.w, p.h, qx + float(i), qy + float(row));
                        acc += d * d;
                    }
                }
            }
            part[t] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < p.nFrames * 8) {
            float a = 0.0f;
            for (int row = 0; row < 8; row++) a += part[lid * 8 + row];
            int o = lid & 7, oo = o < 4 ? o : o + 1;
            int hx = oo % 3 - 1, hy = oo / 3 - 1;
            // interpolation averages the candidate's noise: compensate so that half-pel
            // positions are not favoured just for being smoother
            float alpha = (hx != 0 ? 0.5f : 1.0f) * (hy != 0 ? 0.5f : 1.0f);
            subA[lid] = a + 64.0f * s2 * (1.0f - alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < p.nFrames) {
        int f = lid;
        int base = (gy * p.gw + gx) * p.nFrames;
        if (f == p.center) { out[base + f] = int2(0); return; }
        float best = bestV[f];
        int2 bh = bestS[f] * 2;   // half-pel units
        if (p.subpel) {
            for (int o = 0; o < 8; o++) {
                float v = subA[f * 8 + o];
                if (v < best) {
                    best = v;
                    int oo = o < 4 ? o : o + 1;
                    bh = bestS[f] * 2 + int2(oo % 3 - 1, oo / 3 - 1);
                }
            }
        }
        out[base + f] = (best / 64.0f < thr) ? bh : int2(REJECT, REJECT);
    }
}

// ---------------------------------------------------------------- non-local (same-frame) block matching
//
// BM3D-style grouping inside the reference frame: for every reference patch, the K most similar 8x8
// patches within +-R (excluding the patch itself), ordered by distance. Pass 1 compares the noisy
// patches, pass 2 the pilot. Results are integer luma offsets, REJECT-terminated.

struct SpatialMatchParams {
    int w, h, step, gw, gh, center, planeSize, R, K, usePilot, minDist, cstride;
    float thrMul, thrAbs, psdMean, pilotNoise, relTol;
};

#define MAXC 1089   // (2*16+1)^2 candidates

kernel void match_spatial(device const float* frames [[buffer(0)]],
                          device const float* pilot [[buffer(1)]],
                          device const float* gainLut [[buffer(2)]],
                          device int2* out [[buffer(3)]],
                          constant SpatialMatchParams& p [[buffer(4)]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[2];
    threadgroup float refp[64];
    threadgroup float dist[MAXC];
    threadgroup float minV[2];
    threadgroup int minI[2];

    int gx = int(tg.x), gy = int(tg.y);
    if (gx >= p.gw || gy >= p.gh) return;
    int px = min(gx * p.step, p.w - 8);
    int py = min(gy * p.step, p.h - 8);
    int tx = int(tid.x), ty = int(tid.y);
    int lid = ty * 8 + tx;
    device const float* src = (p.usePilot ? pilot : frames) + p.center * p.planeSize;
    float r = src[(py + ty) * p.w + px + tx];
    refp[lid] = r;
    float L = tg_sum(frames[p.center * p.planeSize + (py + ty) * p.w + px + tx], scratch, sg, lane) / 64.0f;
    float sigma2 = p.psdMean * lut_gain(gainLut, L);
    float rmean = tg_sum(r, scratch, sg, lane) / 64.0f;
    float rvar = tg_sum((r - rmean) * (r - rmean), scratch, sg, lane) / 64.0f;
    float sigVar = max(0.0f, rvar - sigma2 * (p.usePilot ? p.pilotNoise : 1.0f));
    float thr = p.thrMul * sigma2 + p.thrAbs + p.relTol * sigVar;

    int cs = max(1, p.cstride);
    int side = 2 * (p.R / cs) + 1, nC = side * side;
    int x0 = px - (p.R / cs) * cs, y0 = py - (p.R / cs) * cs;
    for (int c = lid; c < nC; c += 64) {
        int qx = x0 + (c % side) * cs, qy = y0 + (c / side) * cs;
        float d = INFINITY;
        if (qx >= 0 && qy >= 0 && qx <= p.w - 8 && qy <= p.h - 8 && max(abs(qx - px), abs(qy - py)) >= p.minDist) {
            d = 0.0f;
            device const float* q = src + qy * p.w + qx;
            for (int yy = 0; yy < 8; yy++)
                for (int xx = 0; xx < 8; xx++) { float e = refp[yy * 8 + xx] - q[yy * p.w + xx]; d += e * e; }
            d /= 64.0f;
            if (d >= thr) d = INFINITY;
        }
        dist[c] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base = (gy * p.gw + gx) * p.K;
    for (int j = 0; j < p.K; j++) {
        // parallel arg-min
        float bv = INFINITY; int bi = -1;
        for (int c = lid; c < nC; c += 64) { float v = dist[c]; if (v < bv) { bv = v; bi = c; } }
        float m = simd_min(bv);
        int mi = simd_min(bv == m && bi >= 0 ? bi : 0x7fffffff);
        if (lane == 0) { minV[sg] = m; minI[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float best = min(minV[0], minV[1]);
        int besti = minV[0] <= minV[1] ? minI[0] : minI[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!isfinite(best) || besti == 0x7fffffff) {
            if (lid == 0) for (int k = j; k < p.K; k++) out[base + k] = int2(REJECT, REJECT);
            return;
        }
        if (lid == 0) {
            out[base + j] = int2(x0 + (besti % side) * cs - px, y0 + (besti / side) * cs - py);
            dist[besti] = INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------- 3D transform filter

struct FilterParams {
    int w, h, planeSize, step, gw, gh;
    int nFrames, center, pass;
    int mgw, mgh, mstep, mw, mh;   // luma match grid & luma plane size (same scale)
    int csx, csy, isChroma, refineR;
    float lambdaHard, spatialMult, temporalMult;
    int lumaW, lumaH;              // guide (luma) plane dims
    int nSpatial;                  // same-frame similar patches per luma match-grid cell (0 = none)
    int nAggregate;                // how many of them are written back (besides the reference)
};

kernel void filter3d(device const float* frames [[buffer(0)]],
                     device const float* pilot [[buffer(1)]],
                     device const int2* matches [[buffer(2)]],
                     device const float* psd [[buffer(3)]],
                     device const float* gainLut [[buffer(4)]],
                     device const float* guide [[buffer(5)]],
                     constant float* tdct [[buffer(6)]],
                     constant float* dct [[buffer(7)]],
                     constant float* window [[buffer(8)]],
                     device atomic_float* acc [[buffer(9)]],
                     device atomic_float* wacc [[buffer(10)]],
                     constant FilterParams& p [[buffer(11)]],
                     device const int2* smatches [[buffer(12)]],
                     uint2 tid [[thread_position_in_threadgroup]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]])
{
    threadgroup ft blk[MAXF * 64];
    threadgroup ft pil[MAXF * 64];
    threadgroup float scratch[2];
    threadgroup float2 qpos[MAXF];
    threadgroup int fidx[MAXF];
    threadgroup int shared_n, shared_ci, shared_nt;

    int gx = int(tg.x), gy = int(tg.y);
    if (gx >= p.gw || gy >= p.gh) return;
    int px = min(gx * p.step, p.w - 8);
    int py = min(gy * p.step, p.h - 8);
    int tx = int(tid.x), ty = int(tid.y);
    int k = ty * 8 + tx;
    bool pass2 = p.pass == 2;

    // ---- group formation from the luma matches
    int mi, cell;
    if (p.isChroma) {
        int lx = px * p.csx + 4 * p.csx - 4;
        int ly = py * p.csy + 4 * p.csy - 4;
        int mgx = clamp(int(round(float(lx) / float(p.mstep))), 0, p.mgw - 1);
        int mgy = clamp(int(round(float(ly) / float(p.mstep))), 0, p.mgh - 1);
        cell = mgy * p.mgw + mgx;
    } else {
        cell = gy * p.gw + gx;
    }
    mi = cell * p.nFrames;
    if (k == 0) {
        int n = 0, ci = 0;
        for (int f = 0; f < p.nFrames; f++) {
            int2 di = matches[mi + f];
            if (di.x == REJECT) continue;
            // matches are in half-pel luma units
            float2 d = float2(di) * 0.5f / float2(p.csx, p.csy);
            if (f == p.center) { ci = n; d = float2(0.0f); }
            qpos[n] = float2(clamp(float(px) + d.x, 0.0f, float(p.w - 8)), clamp(float(py) + d.y, 0.0f, float(p.h - 8)));
            fidx[n] = f;
            n++;
        }
        int nt = n;
        // same-frame similar patches (non-local grouping); offsets are integer luma pixels
        for (int j = 0; j < p.nSpatial && n < MAXF; j++) {
            int2 di = smatches[cell * p.nSpatial + j];
            if (di.x == REJECT) break;
            float2 d = float2(di) / float2(p.csx, p.csy);
            qpos[n] = float2(clamp(float(px) + d.x, 0.0f, float(p.w - 8)), clamp(float(py) + d.y, 0.0f, float(p.h - 8)));
            fidx[n] = p.center;
            n++;
        }
        shared_n = n; shared_ci = ci; shared_nt = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = shared_n, ci = shared_ci, nt = shared_nt;

    device const float* msrc = pass2 ? pilot : frames;
    // ---- chroma: small refinement of the (subsampled) luma motion on its own data
    if (p.isChroma && p.refineR > 0) {
        float r = msrc[p.center * p.planeSize + (py + ty) * p.w + px + tx];
        for (int j = 0; j < nt; j++) {
            if (j == ci) continue;
            float2 q0 = qpos[j];
            device const float* fr = msrc + fidx[j] * p.planeSize;
            float best = INFINITY; float2 bq = q0;
            for (int dy = -p.refineR; dy <= p.refineR; dy++)
                for (int dx = -p.refineR; dx <= p.refineR; dx++) {
                    float qx = clamp(q0.x + float(dx), 0.0f, float(p.w - 8)), qy = clamp(q0.y + float(dy), 0.0f, float(p.h - 8));
                    float d = r - fetch(fr, p.w, p.h, qx + float(tx), qy + float(ty));
                    float ssd = tg_sum(d * d, scratch, sg, lane) * (1.0f + 0.05f * float(abs(dx) + abs(dy)));
                    if (ssd < best) { best = ssd; bq = float2(qx, qy); }
                }
            if (k == 0) qpos[j] = bq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ---- local brightness -> noise variance
    float lsum = 0.0f;
    {
        int gxL = px * p.csx, gyL = py * p.csy;
        for (int sy = 0; sy < p.csy; sy++)
            for (int sx = 0; sx < p.csx; sx++) {
                int xx = clamp(gxL + tx * p.csx + sx, 0, p.lumaW - 1);
                int yy = clamp(gyL + ty * p.csy + sy, 0, p.lumaH - 1);
                lsum += guide[yy * p.lumaW + xx];
            }
    }
    float L = tg_sum(lsum, scratch, sg, lane) / float(64 * p.csx * p.csy);
    float var2d = psd[k] * lut_gain(gainLut, L);

    // ---- load blocks. The group mean is kept in FP32 and removed before the transforms, so the
    // (possibly FP16) transform arithmetic only carries the small residual (noise + detail).
    // A constant offset only changes the (k=0, m=0) coefficient of the orthonormal 3D transform,
    // which is restored exactly in FP32 below.
    float bv[MAXF], pv[MAXF];
    float bs = 0.0f, ps = 0.0f;
    for (int j = 0; j < n; j++) {
        float2 q = qpos[j] + float2(tx, ty);
        int fo = fidx[j] * p.planeSize;
        bv[j] = fetch(frames + fo, p.w, p.h, q.x, q.y); bs += bv[j];
        pv[j] = pass2 ? fetch(pilot + fo, p.w, p.h, q.x, q.y) : 0.0f; ps += pv[j];
    }
    float invN = 1.0f / (64.0f * float(n));
    float mb = tg_sum(bs, scratch, sg, lane) * invN;
    float mp = pass2 ? tg_sum(ps, scratch, sg, lane) * invN : 0.0f;
    for (int j = 0; j < n; j++) {
        blk[j * 64 + k] = ft(bv[j] - mb);
        if (pass2) pil[j * 64 + k] = ft(pv[j] - mp);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- forward 2D DCT (rows then columns); thread (tx=u, ty=row)
    // (in place: compute into registers, barrier, write back)
    ft rr[MAXF];
    ft dr[8], dc[8];
    for (int i = 0; i < 8; i++) { dr[i] = ft(dct[tx * 8 + i]); dc[i] = ft(dct[ty * 8 + i]); }
    for (int pass_ = 0; pass_ < (pass2 ? 2 : 1); pass_++) {
        threadgroup ft* B = pass_ == 0 ? blk : pil;
        for (int j = 0; j < n; j++) {
            ft s = 0;
            for (int x = 0; x < 8; x++) s += dr[x] * B[j * 64 + ty * 8 + x];
            rr[j] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < n; j++) B[j * 64 + ty * 8 + tx] = rr[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < n; j++) {
            ft s = 0;
            for (int y = 0; y < 8; y++) s += dc[y] * B[j * 64 + y * 8 + tx];
            rr[j] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < n; j++) B[j * 64 + ty * 8 + tx] = rr[j];   // coefficient (v=ty, u=tx)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- temporal transform per coefficient (thread owns coefficient k)
    int toff = 0;
    for (int m = 1; m < n; m++) toff += m * m;
    float c[MAXF], P[MAXF];
    for (int m = 0; m < n; m++) {
        ft s = 0, sp = 0;
        for (int j = 0; j < n; j++) {
            ft t = ft(tdct[toff + m * n + j]);
            s += t * blk[j * 64 + k];
            if (pass2) sp += t * pil[j * 64 + k];
        }
        c[m] = float(s); P[m] = float(sp);
    }
    // restore the group mean in the 3D DC coefficient (FP32): DC = mean * 8 * sqrt(n)
    if (k == 0) { float dcs = 8.0f * sqrt(float(n)); c[0] += mb * dcs; P[0] += mp * dcs; }

    // ---- shrinkage
    float wsum = 0.0f;
    for (int m = 0; m < n; m++) {
        float v = var2d * (m == 0 ? p.spatialMult : p.temporalMult);
        if (pass2) {
            float e = P[m] * P[m];
            float W = e / (e + v + 1e-12f);
            c[m] *= W;
            wsum += W * W * var2d;
        } else {
            if (k == 0 && m == 0) { wsum += var2d; continue; }
            if (abs(c[m]) < p.lambdaHard * sqrt(v)) c[m] = 0.0f;
            else wsum += var2d;
        }
    }

    float wtot = tg_sum(wsum, scratch, sg, lane);
    float weight = 1.0f / max(wtot, 1e-10f);
    float wk = window[k] * weight;

    // ---- inverse transform and aggregation of every member that lies in the reference frame at an
    // integer position: the reference patch and its same-frame similar patches (BM3D aggregation).
    // Members from other frames only contribute through the transform.
    for (int j = 0; j < n; j++) {
        bool own = j == ci || (j >= nt && j < nt + p.nAggregate && fidx[j] == p.center);
        float2 q = qpos[j];
        if (!own || q.x != floor(q.x) || q.y != floor(q.y)) continue;   // uniform across the threadgroup
        float o = 0.0f;
        for (int m = 0; m < n; m++) o += tdct[toff + m * n + j] * c[m];
        // remove the mean again before the inverse 2D DCT (IDCT of DC 8*mb is exactly the constant mb)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pil[k] = ft(k == 0 ? o - 8.0f * mb : o);   // coefficient (v=ty,u=tx)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // rows: R[v][x] = sum_u C[u][x] * c[v][u]
            ft s = 0;
            for (int u = 0; u < 8; u++) s += ft(dct[u * 8 + tx]) * pil[ty * 8 + u];
            blk[k] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ft vs = 0;
        for (int v = 0; v < 8; v++) vs += ft(dct[v * 8 + ty]) * blk[v * 8 + tx];
        float val = float(vs) + mb;
        int oi = (int(q.y) + ty) * p.w + int(q.x) + tx;
        atomic_fetch_add_explicit(&acc[oi], val * wk, memory_order_relaxed);
        atomic_fetch_add_explicit(&wacc[oi], wk, memory_order_relaxed);
    }
}

kernel void normalize_acc(device const float* acc [[buffer(0)]], device const float* wacc [[buffer(1)]],
                          device const float* fallback [[buffer(2)]], device float* out [[buffer(3)]],
                          constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float w = wacc[i];
    out[i] = w > 0.0f ? acc[i] / w : fallback[i];
}
"""#
