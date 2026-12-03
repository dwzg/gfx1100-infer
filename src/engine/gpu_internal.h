// What the parts of the GPU engine (gpu_*.cpp) share and nothing else needs: the push constants
// of the kernels, as the shaders declare them, and the load-time bookkeeping.
#pragma once
#include <cstdint>

namespace gfx {

// Where the time of a load goes (printed with GFX_LOAD_TIMES): packing here, the rest in vk.cpp.
extern double g_t_pack, g_t_sum, g_t_memcpy, g_t_copy;
void load_mark(const char *what);

namespace {
struct PcMatvec {
    uint32_t n_in, n_rows, row0, flags;
};
struct PcMatvecQ {
    uint32_t n_sb, stride, n_rows, row0, flags;
    float p0 = 0, p1 = 0;
    uint32_t seg_sb = 0, y_stride = 0;
};
struct PcNorm {
    uint32_t n, flags;
    float eps;
};
struct PcAttnPrep {
    uint32_t hd, nh, nkv, qw, rope_dim, flags;
    float eps;
    uint32_t stride, page_shift;
};
struct PcMatmatQ {
    uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_sb = 0, seg_stride = 0;
};
struct PcMatmat {
    uint32_t n_in, n_rows, row0, flags, n_tokens, y_stride;
};
struct PcWmma {
    uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch = 0, seg_stride = 0;
};
struct PcScore {
    uint32_t hd, stride, n_ctx;
    float scale;
    uint32_t nh, tq0, page_shift;
};
struct PcSoft {
    uint32_t n_ctx, nh, tq0;
};
struct PcVsum {
    uint32_t hd, nh, nkv, n_ctx, seg, part_stride, tq0;
};
struct PcCombine {
    uint32_t hd, nh, seg, flags, part_stride, tq0, n_seg;
};
struct PcDnUpdate {
    uint32_t hk, s, n_tokens, hv_total, c_total;
    float eps;
};
struct PcDnHist {
    uint32_t c_total, hw, n_tokens, segs, stride;
};
constexpr uint32_t k_page = 1024;       // cached positions per page (also the segment of the value sum)
struct PcDnPrep {
    uint32_t n_norm, kw;
    float eps;
    uint32_t c_total, segs, stride, flags;
};
constexpr uint32_t k_ctl_header = 16;  // bytes before the rotation table
}  // namespace

}  // namespace gfx
