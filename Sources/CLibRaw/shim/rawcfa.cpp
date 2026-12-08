#include "../include/rawcfa.h"
#include "../LibRaw/libraw/libraw.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>

extern "C" int rawcfa_read(const char *path, rawcfa_info *info, uint16_t **data) {
    memset(info, 0, sizeof(*info));
    *data = nullptr;
    LibRaw *lr = new LibRaw();
    int rc = lr->open_file(path);
    if (rc == LIBRAW_SUCCESS) rc = lr->unpack();
    if (rc != LIBRAW_SUCCESS) {
        snprintf(info->error, sizeof(info->error), "%s", libraw_strerror(rc));
        delete lr;
        return rc ? rc : -1;
    }
    libraw_data_t &d = lr->imgdata;
    unsigned filters = d.idata.filters;
    if (!d.rawdata.raw_image || filters < 1000 || d.idata.colors != 3) {
        snprintf(info->error, sizeof(info->error), "Not a Bayer RAW (X-Trans, Foveon and linear DNG are not supported)");
        delete lr;
        return -2;
    }
    int W = d.sizes.width, H = d.sizes.height;
    int top = d.sizes.top_margin, left = d.sizes.left_margin;
    int pitch = d.sizes.raw_pitch / 2;
    info->width = W; info->height = H;
    for (int i = 0; i < 4; i++) {
        int y = i >> 1, x = i & 1;
        int c = lr->COLOR(y, x);
        // second green of the 2x2 block is reported as 1 or 3: make it 3 when two greens share a row pattern
        info->cfa[i] = c;
        float b = (float)d.color.black + (float)d.color.cblack[c];
        if (d.color.cblack[4] && d.color.cblack[5])
            b += (float)d.color.cblack[6 + (y % d.color.cblack[4]) * d.color.cblack[5] + x % d.color.cblack[5]];
        info->black[i] = b;
    }
    // distinguish the two greens
    int g = 0;
    for (int i = 0; i < 4; i++) if (info->cfa[i] == 1 || info->cfa[i] == 3) { info->cfa[i] = g ? 3 : 1; g++; }
    info->white = (float)d.color.maximum;
    for (int i = 0; i < 4; i++) info->wb[i] = d.color.cam_mul[i];
    if (info->wb[3] <= 0) info->wb[3] = info->wb[1];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) info->camXYZ[r * 3 + c] = d.color.cam_xyz[r][c];
    info->bits = d.color.raw_bps;
    info->flip = d.sizes.flip;
    info->iso = d.other.iso_speed;
    const libraw_raw_inset_crop_t &ic = d.sizes.raw_inset_crops[0];
    info->crop[0] = ic.cleft; info->crop[1] = ic.ctop; info->crop[2] = ic.cwidth; info->crop[3] = ic.cheight;
    if (ic.cleft == 0xffff || ic.ctop == 0xffff) info->crop[2] = 0;
    info->margin[0] = left; info->margin[1] = top;
    snprintf(info->make, sizeof(info->make), "%s", d.idata.make);
    snprintf(info->model, sizeof(info->model), "%s", d.idata.model);
    uint16_t *out = (uint16_t *)malloc((size_t)W * H * 2);
    for (int y = 0; y < H; y++)
        memcpy(out + (size_t)y * W, d.rawdata.raw_image + (size_t)(y + top) * pitch + left, (size_t)W * 2);
    *data = out;
    delete lr;
    return 0;
}

extern "C" void rawcfa_free(void *p) { free(p); }
