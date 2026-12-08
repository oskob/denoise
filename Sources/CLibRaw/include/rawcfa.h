#ifndef RAWCFA_H
#define RAWCFA_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/// Bayer mosaic of a RAW file (visible area), as read by LibRaw.
typedef struct {
    int width, height;        // visible area
    int cfa[4];               // colour at (y&1)*2 + (x&1): 0 = R, 1 = G, 2 = B, 3 = second G
    float black[4];           // black level per CFA position (same order as cfa)
    float white;              // saturation level
    float wb[4];              // as-shot white balance multipliers for R, G, B, G2
    float camXYZ[9];          // XYZ (D65) -> camera matrix, row-major (DNG ColorMatrix1)
    int bits;                 // nominal bits per sample
    int flip;                 // LibRaw orientation (0, 3, 5, 6)
    float iso;
    int crop[4];              // camera's default crop in the raw frame (left, top, width, height); width 0 = none
    int margin[2];            // left_margin, top_margin of the visible area in the raw frame
    char make[64];
    char model[64];
    char error[128];
} rawcfa_info;

/// Reads the mosaic. On success returns 0 and a malloc'd width*height buffer in *data (free with rawcfa_free).
int rawcfa_read(const char *path, rawcfa_info *info, uint16_t **data);
void rawcfa_free(void *p);

#ifdef __cplusplus
}
#endif
#endif
