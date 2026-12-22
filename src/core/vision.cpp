#include "vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <tuple>

#include "quant.h"
#include "threads.h"
#include "tokenizer.h"

namespace gfx {

namespace {

inline float dot(const float *a, const float *b, size_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) acc[k] += a[i + k] * b[i + k];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f)); }

const TensorInfo *need(const GGUF &g, const std::string &name) {
    const TensorInfo *t = g.tensor(name);
    if (!t) throw std::runtime_error("vision file is missing tensor " + name);
    return t;
}
void expect(const TensorInfo *t, std::initializer_list<uint64_t> dims) {
    std::vector<uint64_t> have = t->dims, want(dims);
    while (have.size() > 1 && have.back() == 1) have.pop_back();
    if (have != want) {
        std::string s;
        for (uint64_t d : t->dims) s += (s.empty() ? "" : " x ") + std::to_string(d);
        throw std::runtime_error("vision tensor " + t->name + " has an unexpected shape (" + s + ")");
    }
}

// PIL's resampling filter and fixed-point arithmetic (libImaging/Resample.c), for one direction.
struct Coeffs {
    int ksize = 0;
    std::vector<int> bounds;   // per output pixel: first input, count
    std::vector<int32_t> k;    // per output pixel: ksize coefficients
};
constexpr int k_precision_bits = 32 - 8 - 2;
double bicubic_filter(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}
double lanczos_filter(double x) {
    auto sinc = [](double v) { return v == 0.0 ? 1.0 : std::sin(v * 3.141592653589793) / (v * 3.141592653589793); };
    return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0;
}
Coeffs precompute(int in_size, int out_size, bool lanczos) {
    const double support_base = lanczos ? 3.0 : 2.0, scale = (double)in_size / out_size;
    const double filterscale = std::max(1.0, scale), support = support_base * filterscale;
    Coeffs c;
    c.ksize = (int)std::ceil(support) * 2 + 1;
    c.bounds.resize(2 * out_size);
    c.k.assign((size_t)out_size * c.ksize, 0);
    std::vector<double> kk(c.ksize);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double at = (x + xmin - center + 0.5) * ss, w = lanczos ? lanczos_filter(at) : bicubic_filter(at);
            kk[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            const double v = ww != 0.0 ? kk[x] / ww : 0.0;
            c.k[(size_t)xx * c.ksize + x] = (int32_t)(v < 0 ? -0.5 + v * (1 << k_precision_bits) : 0.5 + v * (1 << k_precision_bits));
        }
        c.bounds[2 * xx] = xmin;
        c.bounds[2 * xx + 1] = xmax;
    }
    return c;
}
inline uint8_t clip8(int64_t v) {
    v >>= k_precision_bits;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

}  // namespace

bool is_vision(const GGUF &g) { return g.architecture == "clip" && g.get_int("clip.has_vision_encoder", 0) != 0; }

VisionDesc describe_vision(const GGUF &g) {
    if (!is_vision(g)) throw std::runtime_error("not a vision file (architecture " + g.architecture + ")");
    std::string proj = g.get_str("clip.projector_type");
    if (proj.empty()) proj = g.get_str("clip.vision.projector_type");
    const bool muse = proj == "muse-glimmer-1.5";
    if (proj != "qwen3vl_merger" && !muse)
        throw std::runtime_error("vision projector type '" + proj + "' is not supported (Qwen 4's is qwen3vl_merger, Muse Glimmer 1.5's muse-glimmer-1.5)");
    VisionDesc d;
    d.muse = muse;
    d.n_embd = (int)g.get_int("clip.vision.embedding_length", 0);
    d.n_head = (int)g.get_int("clip.vision.attention.head_count", 0);
    d.n_ff = (int)g.get_int("clip.vision.feed_forward_length", 0);
    d.n_layer = (int)g.get_int("clip.vision.block_count", 0);
    d.patch = (int)g.get_int("clip.vision.patch_size", 0);
    d.merge = (int)g.get_int("clip.vision.spatial_merge_size", 2);
    d.out_dim = (int)g.get_int("clip.vision.projection_dim", 0);
    d.eps = (float)g.get_float("clip.vision.attention.layer_norm_epsilon", 1e-6);
    d.min_pixels = g.get_int("clip.vision.image_min_pixels", d.min_pixels);
    d.max_pixels = g.get_int("clip.vision.image_max_pixels", d.max_pixels);
    if (d.n_embd <= 0 || d.n_head <= 0 || d.n_embd % d.n_head || d.n_ff <= 0 || d.n_layer <= 0 || d.patch <= 0 || d.out_dim <= 0)
        throw std::runtime_error("vision file lacks its dimensions");
    if (d.merge != 2) throw std::runtime_error("vision: only a spatial merge of 2 x 2 is supported");
    d.head_dim = d.n_embd / d.n_head;
    if (d.head_dim % 4) throw std::runtime_error("vision: the head size must be a multiple of 4");
    for (auto [key, out] : {std::pair<const char *, float *>{"clip.vision.image_mean", d.mean}, {"clip.vision.image_std", d.std}}) {
        const MetaValue *v = g.find(key);
        if (!v) continue;
        if (v->type != M_ARR || v->count < 3) throw std::runtime_error(std::string("vision: ") + key + " is not an array of three");
        for (int c = 0; c < 3; c++) out[c] = (float)v->arr_float(c);
    }
    if (const MetaValue *v = g.find("clip.vision.is_deepstack_layers"); v && v->type == M_ARR)
        for (uint64_t i = 0; i < v->count; i++)
            if (v->arr_int(i)) throw std::runtime_error("vision: deepstack layers are not supported");

    const int n = d.n_embd, P = d.patch;
    d.patch_w0 = need(g, "v.patch_embd.weight");
    d.patch_w1 = need(g, "v.patch_embd.weight.1");
    if (!muse) d.patch_b = need(g, "v.patch_embd.bias");
    expect(d.patch_w0, {(uint64_t)P, (uint64_t)P, 3, (uint64_t)n});
    expect(d.patch_w1, {(uint64_t)P, (uint64_t)P, 3, (uint64_t)n});
    if (!muse) expect(d.patch_b, {(uint64_t)n});
    d.pos_embd = need(g, "v.position_embd.weight");
    if (d.pos_embd->dim(0) != (uint64_t)n) throw std::runtime_error("vision: position embedding of the wrong width");
    d.pos_side = (int)std::lround(std::sqrt((double)d.pos_embd->dim(1)));
    if ((uint64_t)d.pos_side * d.pos_side != d.pos_embd->dim(1)) throw std::runtime_error("vision: the position embedding is not a square grid");
    d.post_ln_w = need(g, "v.post_ln.weight");
    d.post_ln_b = need(g, "v.post_ln.bias");
    d.mm0_w = need(g, "mm.0.weight");
    d.mm2_w = need(g, "mm.2.weight");
    const uint64_t m = 4ull * n;
    if (muse) {
        d.window = d.pos_side;
        d.default_tokens = 1024;
        d.pre_ln_w = need(g, "v.pre_ln.weight");
        d.pre_ln_b = need(g, "v.pre_ln.bias");
        d.mm1_w = need(g, "mm.1.weight");
        const uint64_t mid = d.mm0_w->dims.back();
        expect(d.mm0_w, {m, mid});
        expect(d.mm1_w, {mid, mid});
        expect(d.mm2_w, {mid, (uint64_t)d.out_dim});
    } else {
        d.mm0_b = need(g, "mm.0.bias");
        d.mm2_b = need(g, "mm.2.bias");
        expect(d.mm0_w, {m, m});
        expect(d.mm2_w, {m, (uint64_t)d.out_dim});
    }
    for (int il = 0; il < d.n_layer; il++) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        VisionLayer L;
        L.ln1_w = need(g, p + "ln1.weight");
        L.ln1_b = need(g, p + "ln1.bias");
        L.ln2_w = need(g, p + "ln2.weight");
        L.ln2_b = need(g, p + "ln2.bias");
        if (muse) {
            for (auto [w, b, name] : {std::tuple{&L.q_w, &L.q_b, "attn_q"}, {&L.k_w, &L.k_b, "attn_k"}, {&L.v_w, &L.v_b, "attn_v"}}) {
                *w = need(g, p + name + ".weight");
                *b = need(g, p + name + ".bias");
                expect(*w, {(uint64_t)n, (uint64_t)n});
            }
        } else {
            L.qkv_w = need(g, p + "attn_qkv.weight");
            L.qkv_b = need(g, p + "attn_qkv.bias");
            expect(L.qkv_w, {(uint64_t)n, 3ull * n});
        }
        L.out_w = need(g, p + "attn_out.weight");
        L.out_b = need(g, p + "attn_out.bias");
        L.up_w = need(g, p + "ffn_up.weight");
        L.up_b = need(g, p + "ffn_up.bias");
        L.down_w = need(g, p + "ffn_down.weight");
        L.down_b = need(g, p + "ffn_down.bias");
        expect(L.out_w, {(uint64_t)n, (uint64_t)n});
        expect(L.up_w, {(uint64_t)n, (uint64_t)d.n_ff});
        expect(L.down_w, {(uint64_t)d.n_ff, (uint64_t)n});
        d.layers.push_back(L);
    }
    return d;
}

// Muse's processor (transformers' get_aspect_ratio_preserving_size): of the whole numbers of squares
// around the image's own size, scaled down to the limit, those closest to its aspect ratio.
static void muse_size(int f, int w, int h, int max_tokens, int &out_w, int &out_h) {
    double nh = (double)h / f, nw = (double)w / f;
    const double ratio = nw / nh, target = (double)h / (double)w;
    if (nh * nw > max_tokens) {
        nh = std::sqrt(max_tokens / ratio);
        nw = nh * ratio;
    }
    int bh = -1, bw = -1;
    double best = 0;
    for (int a : {(int)std::floor(nh), (int)std::ceil(nh)})
        for (int b : {(int)std::floor(nw), (int)std::ceil(nw)}) {
            if (a < 1 || b < 1 || a * b > max_tokens) continue;
            const double off = std::fabs((double)a / b - target);
            if (bh < 0 || off < best || (off == best && a * b > bh * bw)) bh = a, bw = b, best = off;
        }
    if (bh < 0) {   // none fits
        bh = std::clamp((int)std::lround(nh), 1, max_tokens);
        bw = std::clamp((int)std::lround(nw), 1, max_tokens / bh);
    }
    out_w = bw * f;
    out_h = bh * f;
}

void vision_size(const VisionDesc &d, int w, int h, int max_tokens, int &out_w, int &out_h, int pool) {
    if (w <= 0 || h <= 0) throw std::runtime_error("image has no pixels");
    if ((double)std::max(w, h) / std::min(w, h) > 200) throw std::runtime_error("image is too narrow (aspect ratio over 200)");
    const int f = d.unit();
    if (pool > 1) return muse_size(f * pool, w, h, std::min(d.k_video_tokens, (max_tokens > 0 ? max_tokens : d.default_tokens) / (pool * pool)), out_w, out_h);
    if (d.muse) return muse_size(f, w, h, std::min(max_tokens > 0 ? max_tokens : d.default_tokens, k_media_max_tokens), out_w, out_h);
    int64_t max_pixels = d.max_pixels;
    if (max_tokens > 0) max_pixels = std::min<int64_t>(max_pixels, (int64_t)max_tokens * f * f);
    max_pixels = std::min<int64_t>(max_pixels, (int64_t)k_media_max_tokens * f * f);
    const int64_t min_pixels = std::min<int64_t>(d.min_pixels, max_pixels);
    // Python's round() rounds halves to even, as nearbyint does by default.
    int64_t hb = (int64_t)std::nearbyint((double)h / f) * f, wb = (int64_t)std::nearbyint((double)w / f) * f;
    if (hb * wb > max_pixels) {
        const double beta = std::sqrt((double)h * w / (double)max_pixels);
        hb = std::max<int64_t>(f, (int64_t)std::floor(h / beta / f) * f);
        wb = std::max<int64_t>(f, (int64_t)std::floor(w / beta / f) * f);
    } else if (hb * wb < min_pixels) {
        const double beta = std::sqrt((double)min_pixels / ((double)h * w));
        hb = (int64_t)std::ceil(h * beta / f) * f;
        wb = (int64_t)std::ceil(w * beta / f) * f;
    }
    out_w = (int)std::max<int64_t>(f, wb);
    out_h = (int)std::max<int64_t>(f, hb);
}

Image resize_bicubic(const Image &src, int w, int h, bool lanczos) {
    if (src.w == w && src.h == h) return src;
    // Horizontal pass first, over the rows the vertical pass reads, each rounded to 8 bits.
    const Coeffs ch = precompute(src.w, w, lanczos), cv = precompute(src.h, h, lanczos);
    const int y_first = cv.bounds[0], y_last = cv.bounds[2 * (h - 1)] + cv.bounds[2 * (h - 1) + 1];
    Image mid;
    mid.w = w;
    mid.h = y_last - y_first;
    mid.rgb.assign((size_t)mid.w * mid.h * 3, 0);
    for (int y = 0; y < mid.h; y++) {
        const uint8_t *in = src.rgb.data() + (size_t)(y + y_first) * src.w * 3;
        uint8_t *out = mid.rgb.data() + (size_t)y * w * 3;
        for (int x = 0; x < w; x++) {
            const int x0 = ch.bounds[2 * x], nx = ch.bounds[2 * x + 1];
            const int32_t *k = ch.k.data() + (size_t)x * ch.ksize;
            for (int c = 0; c < 3; c++) {
                int64_t ss = 1 << (k_precision_bits - 1);
                for (int i = 0; i < nx; i++) ss += (int64_t)in[(x0 + i) * 3 + c] * k[i];
                out[x * 3 + c] = clip8(ss);
            }
        }
    }
    Image dst;
    dst.w = w;
    dst.h = h;
    dst.rgb.assign((size_t)w * h * 3, 0);
    for (int y = 0; y < h; y++) {
        const int y0 = cv.bounds[2 * y] - y_first, ny = cv.bounds[2 * y + 1];
        const int32_t *k = cv.k.data() + (size_t)y * cv.ksize;
        uint8_t *out = dst.rgb.data() + (size_t)y * w * 3;
        for (int x = 0; x < w * 3; x++) {
            int64_t ss = 1 << (k_precision_bits - 1);
            for (int i = 0; i < ny; i++) ss += (int64_t)mid.rgb[(size_t)(y0 + i) * w * 3 + x] * k[i];
            out[x] = clip8(ss);
        }
    }
    return dst;
}

// An image of the tower's size, normalised and cut into patches in the merger's order.
static std::vector<float> cut_patches(const VisionDesc &d, const Image &r) {
    const int P = d.patch, M = d.merge, W = r.w, gw = W / d.unit(), gh = r.h / d.unit();
    std::vector<float> out((size_t)gw * gh * M * M * d.patch_values());
    // The image processor rescales by 1/255 and normalises in one step: (v - 255 mean) / (255 std).
    float off[3], div[3];
    for (int c = 0; c < 3; c++) {
        off[c] = d.mean[c] * 255.0f;
        div[c] = d.std[c] * 255.0f;
    }
    float *o = out.data();
    for (int by = 0; by < gh; by++)
        for (int bx = 0; bx < gw; bx++)
            for (int dy = 0; dy < M; dy++)
                for (int dx = 0; dx < M; dx++) {
                    const int py = (by * M + dy) * P, px = (bx * M + dx) * P;
                    for (int c = 0; c < 3; c++)
                        for (int y = 0; y < P; y++)
                            for (int x = 0; x < P; x++) *o++ = ((float)r.rgb[((size_t)(py + y) * W + px + x) * 3 + c] - off[c]) / div[c];
                }
    return out;
}

static Image fit(const VisionDesc &d, const Image &img, int max_tokens, int pool = 1) {
    if (img.w <= 0 || img.h <= 0 || img.rgb.size() != (size_t)img.w * img.h * 3) throw std::runtime_error("image has no pixels");
    int w, h;
    vision_size(d, img.w, img.h, max_tokens, w, h, pool);
    return resize_bicubic(img, w, h, d.muse);
}

VisionInput vision_prepare(const VisionDesc &d, const Image &img, int max_tokens) {
    const Image r = fit(d, img, max_tokens);
    VisionInput in;
    in.gw = r.w / d.unit();
    in.gh = r.h / d.unit();
    in.patches = cut_patches(d, r);
    return in;
}

VisionInput vision_prepare_pair(const VisionDesc &d, const Image &first, const Image &second, int max_tokens) {
    if (!d.muse) throw std::runtime_error("this vision tower does not read videos here");
    if (first.w != second.w || first.h != second.h) throw std::runtime_error("the frames of a video differ in size");
    const Image a = fit(d, first, max_tokens, d.k_video_pool), b = fit(d, second, max_tokens, d.k_video_pool);
    VisionInput in;
    in.pool = d.k_video_pool;
    in.gw = a.w / (d.unit() * in.pool);
    in.gh = a.h / (d.unit() * in.pool);
    in.patches = cut_patches(d, a);
    in.second = cut_patches(d, b);
    return in;
}

std::vector<float> vision_pos_embd(const VisionDesc &d, const float *table, int pw, int ph) {
    const int n = d.n_embd, side = d.pos_side, M = d.merge;
    // torch.linspace(0, side - 1, steps) in single precision, as the model computes it.
    auto linspace = [&](int steps) {
        std::vector<float> v(steps);
        if (steps == 1) {
            v[0] = 0.0f;
            return v;
        }
        const float step = (float)(side - 1) / (float)(steps - 1);
        for (int i = 0; i < steps; i++) v[i] = i < steps / 2 ? (float)i * step : (float)(side - 1) - (float)(steps - 1 - i) * step;
        return v;
    };
    std::vector<float> hs = linspace(ph), ws = linspace(pw);
    if (d.muse)   // pixel centres aligned, the grid's edge continued
        for (auto [v, steps] : {std::pair{&hs, ph}, {&ws, pw}})
            for (int i = 0; i < steps; i++) (*v)[i] = std::clamp(((float)i + 0.5f) / ((float)steps / (float)side) - 0.5f, 0.0f, (float)(side - 1));
    std::vector<float> out((size_t)pw * ph * n);
    const int gw = pw / M, gh = ph / M;
    size_t p = 0;
    for (int by = 0; by < gh; by++)
        for (int bx = 0; bx < gw; bx++)
            for (int dy = 0; dy < M; dy++)
                for (int dx = 0; dx < M; dx++, p++) {
                    const int y = by * M + dy, x = bx * M + dx;
                    const int y0 = (int)hs[y], x0 = (int)ws[x], y1 = std::min(y0 + 1, side - 1), x1 = std::min(x0 + 1, side - 1);
                    const float fy = hs[y] - (float)y0, fx = ws[x] - (float)x0;
                    const float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
                    const float *r00 = table + (size_t)(y0 * side + x0) * n, *r01 = table + (size_t)(y0 * side + x1) * n;
                    const float *r10 = table + (size_t)(y1 * side + x0) * n, *r11 = table + (size_t)(y1 * side + x1) * n;
                    float *o = out.data() + p * n;
                    for (int i = 0; i < n; i++) o[i] = ((r00[i] * w00 + r01[i] * w01) + r10[i] * w10) + r11[i] * w11;
                }
    return out;
}

std::vector<float> vision_rotations(const VisionDesc &d, int pw, int ph) {
    const int half = d.head_dim / 2, quarter = half / 2, M = d.merge;
    std::vector<float> inv(quarter);
    for (int j = 0; j < quarter; j++) inv[j] = 1.0f / std::pow(d.rope_base, (float)(2 * j) / (float)half);
    std::vector<float> out((size_t)pw * ph * half * 2);
    float *o = out.data();
    for (int by = 0; by < ph / M; by++)
        for (int bx = 0; bx < pw / M; bx++)
            for (int dy = 0; dy < M; dy++)
                for (int dx = 0; dx < M; dx++) {
                    float y = (float)(by * M + dy), x = (float)(bx * M + dx);
                    if (d.muse) std::swap(++x, ++y);   // the column first, both from 1
                    for (int i = 0; i < half; i++) {
                        const float a = i < quarter ? y * inv[i] : x * inv[i - quarter];
                        *o++ = (float)std::cos((double)a);
                        *o++ = (float)std::sin((double)a);
                    }
                }
    return out;
}

VisionWindows vision_windows(const VisionDesc &d, int gw, int gh) {
    const int side = d.window ? d.window / d.merge : std::max(gw, gh);
    VisionWindows w;
    for (int wy = 0; wy < gh; wy += side)
        for (int wx = 0; wx < gw; wx += side) {
            const int first = (int)w.square.size();
            for (int y = wy; y < std::min(gh, wy + side); y++)
                for (int x = wx; x < std::min(gw, wx + side); x++) w.square.push_back(y * gw + x);
            w.first.resize(w.square.size(), first);
            w.last.resize(w.square.size(), (int)w.square.size());
        }
    return w;
}
void VisionWindows::apply(std::vector<float> &rows, size_t per) const {
    std::vector<float> out(rows.size());
    for (size_t i = 0; i < square.size(); i++) memcpy(out.data() + i * per, rows.data() + (size_t)square[i] * per, 4 * per);
    rows.swap(out);
}
void VisionWindows::undo(std::vector<float> &rows, size_t per) const {
    std::vector<float> out(rows.size());
    for (size_t i = 0; i < square.size(); i++) memcpy(out.data() + (size_t)square[i] * per, rows.data() + i * per, 4 * per);
    rows.swap(out);
}

std::vector<int> vision_pool_order(const VisionInput &in) {
    std::vector<int> ix;
    for (int y = 0; y < in.gh; y++)
        for (int x = 0; x < in.gw; x++)
            for (int s = 0; s < 4; s++) ix.push_back((2 * y + s / 2) * 2 * in.gw + 2 * x + s % 2);
    return ix;
}

// ---- The CPU reference ----

VisionRef::VisionRef(const GGUF &, const VisionDesc &d, int n_threads) : d_(d), pool_(std::make_unique<ThreadPool>(std::max(1, n_threads))) {}
VisionRef::~VisionRef() = default;

const float *VisionRef::full(const TensorInfo *t) {
    for (auto &[k, v] : decoded_)
        if (k == t) return v.data();
    std::vector<float> v(t->nelems);
    if (!t->data || !dequantize(t->type, t->data, v.data(), t->nelems)) throw std::runtime_error("vision: cannot decode tensor " + t->name);
    decoded_.emplace_back(t, std::move(v));
    return decoded_.back().second.data();
}

void VisionRef::linear(const TensorInfo *w, const TensorInfo *b, const float *x, float *y, int T) {
    const int rows = (int)w->dims.back(), cols = (int)(w->nelems / rows);
    const float *W = full(w), *B = b ? full(b) : nullptr;
    // Blocks of rows by blocks of inputs, so both stay in the cache.
    const int RB = 16, TB = 64, nrb = (rows + RB - 1) / RB, ntb = (T + TB - 1) / TB;
    pool_->run((size_t)nrb * ntb, [&](size_t job) {
        const int r0 = (int)(job / ntb) * RB, t0 = (int)(job % ntb) * TB;
        for (int r = r0; r < std::min(rows, r0 + RB); r++)
            for (int t = t0; t < std::min(T, t0 + TB); t++) y[(size_t)t * rows + r] = dot(W + (size_t)r * cols, x + (size_t)t * cols, cols) + (B ? B[r] : 0.0f);
    });
}

void VisionRef::layer_norm(const float *x, const TensorInfo *w, const TensorInfo *b, float *y, int T, int n) {
    const float *W = full(w), *B = full(b);
    pool_->run((size_t)T, [&](size_t t) {
        const float *xi = x + t * n;
        float *yi = y + t * n;
        double mean = 0, var = 0;
        for (int i = 0; i < n; i++) mean += xi[i];
        mean /= n;
        for (int i = 0; i < n; i++) var += (xi[i] - mean) * (xi[i] - mean);
        var /= n;
        const float m = (float)mean, s = (float)(1.0 / std::sqrt(var + d_.eps));
        for (int i = 0; i < n; i++) yi[i] = (xi[i] - m) * s * W[i] + B[i];
    });
}

std::vector<float> VisionRef::encode(const VisionInput &in) {
    const int M = d_.merge, n = d_.n_embd, H = d_.n_head, hd = d_.head_dim, half = hd / 2, ff = d_.n_ff;
    const int T = in.n_patches(M), pw = in.gw * M * in.pool, ph = in.gh * M * in.pool, pv = d_.patch_values();
    const std::vector<float> &second = in.second.empty() ? in.patches : in.second;
    if (in.patches.size() != (size_t)T * pv || second.size() != in.patches.size()) throw std::runtime_error("vision input of the wrong size");
    trace_.clear();
    std::vector<float> x((size_t)T * n), tmp((size_t)T * n), h((size_t)T * n), qkv((size_t)T * 3 * n), att((size_t)T * n), up((size_t)T * ff);
    // A still image is both frames of the patch convolution.
    linear(d_.patch_w0, d_.patch_b, in.patches.data(), x.data(), T);
    linear(d_.patch_w1, nullptr, second.data(), tmp.data(), T);
    const std::vector<float> pos = vision_pos_embd(d_, full(d_.pos_embd), pw, ph);
    for (size_t i = 0; i < x.size(); i++) x[i] = (x[i] + tmp[i]) + pos[i];
    std::vector<float> rot = vision_rotations(d_, pw, ph);
    const VisionWindows win = vision_windows(d_, in.gw * in.pool, in.gh * in.pool);
    if (d_.window) {
        win.apply(x, 4 * (size_t)n);
        win.apply(rot, 4 * (size_t)hd);
    }
    if (d_.pre_ln_w) {
        layer_norm(x.data(), d_.pre_ln_w, d_.pre_ln_b, h.data(), T, n);
        x = h;
    }
    if (keep_trace_) trace_.push_back(x);
    const float scale = 1.0f / std::sqrt((float)hd);
    for (int il = 0; il < d_.n_layer; il++) {
        const VisionLayer &L = d_.layers[il];
        layer_norm(x.data(), L.ln1_w, L.ln1_b, h.data(), T, n);
        if (L.q_w) {
            int part = 0;
            for (auto [w, b] : {std::pair{L.q_w, L.q_b}, {L.k_w, L.k_b}, {L.v_w, L.v_b}}) {
                linear(w, b, h.data(), tmp.data(), T);
                for (int t = 0; t < T; t++) memcpy(qkv.data() + ((size_t)t * 3 + part) * n, tmp.data() + (size_t)t * n, 4 * (size_t)n);
                part++;
            }
        } else linear(L.qkv_w, L.qkv_b, h.data(), qkv.data(), T);
        // Rotate the queries and keys: pairs (i, i + half) of each head.
        pool_->run((size_t)T, [&](size_t t) {
            const float *r = rot.data() + t * half * 2;
            for (int part = 0; part < 2; part++)
                for (int hh = 0; hh < H; hh++) {
                    float *v = qkv.data() + t * 3 * n + (size_t)part * n + (size_t)hh * hd;
                    for (int i = 0; i < half; i++) {
                        const int ia = d_.muse ? 2 * i : i, ib = d_.muse ? 2 * i + 1 : i + half;
                        const float c = r[2 * i], s = r[2 * i + 1], a = v[ia], b = v[ib];
                        v[ia] = a * c - b * s;
                        v[ib] = b * c + a * s;
                    }
                }
        });
        // Every patch attends to every patch, or to those of its window.
        const bool global = d_.global(il);
        pool_->run((size_t)T * H, [&](size_t job) {
            const int t = (int)(job / H), hh = (int)(job % H);
            const float *q = qkv.data() + (size_t)t * 3 * n + (size_t)hh * hd;
            std::vector<float> s(T);
            const int j0 = global ? 0 : 4 * win.first[t / 4], j1 = global ? T : 4 * win.last[t / 4];
            float mx = -1e30f;
            for (int j = j0; j < j1; j++) {
                s[j] = dot(q, qkv.data() + (size_t)j * 3 * n + n + (size_t)hh * hd, hd) * scale;
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            for (int j = j0; j < j1; j++) sum += (s[j] = std::exp(s[j] - mx));
            std::vector<double> o(hd, 0.0);
            for (int j = j0; j < j1; j++) {
                const float *v = qkv.data() + (size_t)j * 3 * n + 2 * (size_t)n + (size_t)hh * hd;
                for (int i = 0; i < hd; i++) o[i] += (double)s[j] * v[i];
            }
            for (int i = 0; i < hd; i++) att[(size_t)t * n + (size_t)hh * hd + i] = (float)(o[i] / sum);
        });
        linear(L.out_w, L.out_b, att.data(), tmp.data(), T);
        for (size_t i = 0; i < x.size(); i++) x[i] += tmp[i];
        layer_norm(x.data(), L.ln2_w, L.ln2_b, h.data(), T, n);
        linear(L.up_w, L.up_b, h.data(), up.data(), T);
        for (float &v : up) v = d_.muse ? gelu_erf(v) : gelu_tanh(v);
        linear(L.down_w, L.down_b, up.data(), tmp.data(), T);
        for (size_t i = 0; i < x.size(); i++) x[i] += tmp[i];
        if (keep_trace_) trace_.push_back(x);
    }
    // The merger: a norm per patch, then four patches side by side (consecutive rows) through two maps.
    layer_norm(x.data(), d_.post_ln_w, d_.post_ln_b, h.data(), T, n);
    const int Tm = in.n_tokens();
    std::vector<float> mid((size_t)Tm * 4 * n), out((size_t)Tm * d_.out_dim);
    if (in.pool > 1) {
        // The four patches of a square averaged; the squares then stand for patches.
        win.undo(h, 4 * (size_t)n);
        const std::vector<int> ix = vision_pool_order(in);
        for (size_t r = 0; r < ix.size(); r++)
            for (int c = 0; c < n; c++) {
                const float *four = h.data() + ((size_t)ix[r] * 4) * n + c;
                tmp[r * n + c] = (four[0] + four[n] + four[2 * n] + four[3 * n]) * 0.25f;
            }
        h.swap(tmp);
    }
    if (d_.muse) {
        // the four values of a channel side by side
        for (int t = 0; t < Tm; t++)
            for (int s = 0; s < 4; s++)
                for (int c = 0; c < n; c++) mid[(size_t)t * 4 * n + c * 4 + s] = h[((size_t)t * 4 + s) * n + c];
        const size_t w = d_.mm0_w->dims.back();
        std::vector<float> a((size_t)Tm * w), b((size_t)Tm * w);
        linear(d_.mm0_w, nullptr, mid.data(), a.data(), Tm);
        for (float &v : a) v = gelu_erf(v);
        linear(d_.mm1_w, nullptr, a.data(), b.data(), Tm);
        for (float &v : b) v = gelu_erf(v);
        linear(d_.mm2_w, nullptr, b.data(), out.data(), Tm);
        if (in.pool == 1) win.undo(out, d_.out_dim);
        return out;
    }
    linear(d_.mm0_w, d_.mm0_b, h.data(), mid.data(), Tm);
    for (float &v : mid) v = gelu_erf(v);   // the merger's GELU is the exact one, the blocks' the tanh approximation
    linear(d_.mm2_w, d_.mm2_b, mid.data(), out.data(), Tm);
    return out;
}

// ---- The images of a program ----

ImageStore::ImageStore(const VisionDesc &d, Encoder encode, int max_tokens, uint64_t cache_bytes, uint64_t source_bytes)
    : d_(d), encode_(std::move(encode)), max_tokens_(max_tokens), cache_bytes_(cache_bytes), source_bytes_(source_bytes) {}

int ImageStore::add(const uint8_t *data, size_t n) {
    // FNV-1a over the bytes, with the length: a file is known again by its content.
    uint64_t key = 0xcbf29ce484222325ull ^ (uint64_t)n * 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; i++) key = (key ^ data[i]) * 0x100000001b3ull;
    std::unique_lock<std::mutex> lock(mu_);
    if (auto it = by_key_.find(key); it != by_key_.end()) {
        const int slot = it->second;
        slots_[slot].used = ++clock_;
        if (!slots_[slot].pixels.rgb.empty() || !slots_[slot].embd.empty()) return slot;
        lock.unlock();   // both let go: the pixels again
        const Image img = decode_image(data, n);
        Image r = fit(d_, img, max_tokens_);
        lock.lock();
        if (slots_[slot].pixels.rgb.empty()) slots_[slot].pixels = std::move(r);
        return slot;
    }
    lock.unlock();
    const Image img = decode_image(data, n);
    Image r = fit(d_, img, max_tokens_);
    lock.lock();
    if (auto it = by_key_.find(key); it != by_key_.end()) return it->second;   // another thread was quicker
    return put(std::move(r), key, true);
}

int ImageStore::add(const Image &img) {
    Image r = fit(d_, img, max_tokens_);
    std::lock_guard<std::mutex> lock(mu_);
    return put(std::move(r), 0, false);
}

int ImageStore::add_pair(const Image &first, const Image &second, int slot) {
    if (!d_.muse) throw std::runtime_error("this vision tower does not read videos here");
    Image a = fit(d_, first, max_tokens_, d_.k_video_pool), b = fit(d_, second, max_tokens_, d_.k_video_pool);
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0) return put(std::move(a), 0, false, std::move(b));
    Entry &e = slots_.at(slot);
    const int unit = d_.unit() * d_.k_video_pool;
    if (e.gw != a.w / unit || e.gh != a.h / unit) throw std::runtime_error("internal: a video's size changed");
    e.pixels = std::move(a);
    e.second = std::move(b);
    e.used = ++clock_;
    return slot;
}

int ImageStore::put(Image resized, uint64_t key, bool keyed, Image second) {
    if ((int)slots_.size() >= k_media_max_slots) throw std::runtime_error("too many images in one run of the program");
    Entry e;
    const int unit = d_.unit() * (second.rgb.empty() ? 1 : d_.k_video_pool);
    e.gw = resized.w / unit;
    e.gh = resized.h / unit;
    e.pixels = std::move(resized);
    e.second = std::move(second);
    e.used = ++clock_;
    slots_.push_back(std::move(e));
    const int slot = (int)slots_.size() - 1;
    if (keyed) by_key_[key] = slot;
    return slot;
}

// Lets go of the least recently used embeddings, then pixels, beyond the budgets; never `keep`'s.
void ImageStore::trim(int keep) {
    for (int pass = 0; pass < 2; pass++) {
        const uint64_t budget = pass == 0 ? cache_bytes_ : source_bytes_;
        auto size = [&](const Entry &e) { return pass == 0 ? 4ull * e.embd.size() : (uint64_t)e.bytes(); };
        uint64_t total = 0;
        for (const Entry &e : slots_) total += size(e);
        while (total > budget) {
            int oldest = -1;
            for (int i = 0; i < (int)slots_.size(); i++)
                if (i != keep && size(slots_[i]) > 0 && (oldest < 0 || slots_[i].used < slots_[oldest].used)) oldest = i;
            if (oldest < 0) break;
            total -= size(slots_[oldest]);
            if (pass == 0) std::vector<float>().swap(slots_[oldest].embd);
            else if (!slots_[oldest].embd.empty()) {
                std::vector<uint8_t>().swap(slots_[oldest].pixels.rgb);
                std::vector<uint8_t>().swap(slots_[oldest].second.rgb);
            } else break;   // its pixels are all that is left of it: kept
        }
    }
}

std::vector<int32_t> ImageStore::tokens(int slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    const Entry &e = slots_.at(slot);
    std::vector<int32_t> t(e.gw * e.gh);
    for (int i = 0; i < (int)t.size(); i++) t[i] = media_token(slot, i);
    return t;
}

bool ImageStore::kept(int slot) const {
    std::lock_guard<std::mutex> lock(mu_);
    return slot >= 0 && slot < (int)slots_.size() && (!slots_[slot].pixels.rgb.empty() || !slots_[slot].embd.empty());
}

int32_t image_pad_token(const Tokenizer &tok) {
    const int32_t pad = tok.find("<|image_pad|>");
    return pad >= 0 ? pad : tok.find("<|patch|>");
}

void expand_media(std::vector<int32_t> &ids, int32_t pad, const std::vector<int> &slots, const ImageStore &store) {
    std::vector<std::vector<int32_t>> media;
    for (int s : slots) media.push_back(store.tokens(s));
    expand_media(ids, pad, media);
}

void expand_media(std::vector<int32_t> &ids, int32_t pad, const std::vector<std::vector<int32_t>> &media) {
    std::vector<int32_t> out;
    size_t next = 0;
    for (int32_t t : ids) {
        if (t != pad) {
            out.push_back(t);
            continue;
        }
        if (next >= media.size()) throw std::runtime_error("more <|image_pad|> than images");
        const std::vector<int32_t> &it = media[next++];
        out.insert(out.end(), it.begin(), it.end());
    }
    if (next != media.size()) throw std::runtime_error("more images than <|image_pad|>");
    ids.swap(out);
}

bool ImageStore::grid(int slot, int &gw, int &gh) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot < 0 || slot >= (int)slots_.size()) return false;
    gw = slots_[slot].gw;
    gh = slots_[slot].gh;
    return true;
}

const float *ImageStore::rows(int slot) {
    std::lock_guard<std::mutex> lock(mu_);   // held while encoding: an add() waits that long
    Entry &e = slots_.at(slot);
    e.used = ++clock_;
    if (e.embd.empty()) {
        if (e.pixels.rgb.empty()) throw std::runtime_error("an image's pixels are no longer kept; send it again");
        const auto t0 = std::chrono::steady_clock::now();
        VisionInput in = e.second.rgb.empty() ? vision_prepare(d_, e.pixels, max_tokens_) : vision_prepare_pair(d_, e.pixels, e.second, max_tokens_);
        if (in.gw != e.gw || in.gh != e.gh) throw std::runtime_error("internal: an image's size changed");
        e.embd = encode_(in);
        encode_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (e.embd.size() != (size_t)e.gw * e.gh * d_.out_dim) throw std::runtime_error("internal: the vision encoder returned the wrong size");
    }
    trim(slot);
    return slots_[slot].embd.data();
}

// ---- Positions ----

int rope_component(const int sections[3], int pair) {
    if (pair % 3 == 1 && pair < 3 * sections[1]) return 1;
    if (pair % 3 == 2 && pair < 3 * sections[2]) return 2;
    return 0;
}

RopePos rope_next(const MediaSource *media, bool has_prev, int32_t prev, RopePos prev_pos, int32_t token) {
    auto grid = [&](int32_t t, int &gw, int &gh) {
        if (!media || !media->grid(media_slot(t), gw, gh)) throw std::runtime_error("an image token names an image that is not there");
    };
    // Where the next text or image starts: after text one on, after an image by its larger side.
    auto after = [&]() -> int32_t {
        if (!has_prev) return 0;
        if (!is_media(prev)) return prev_pos.t + 1;
        int gw, gh;
        grid(prev, gw, gh);
        return prev_pos.t + std::max(gw, gh);
    };
    if (!is_media(token)) {
        const int32_t p = after();
        return {p, p, p};
    }
    int gw, gh;
    grid(token, gw, gh);
    const int i = media_index(token);
    if (i >= gw * gh) throw std::runtime_error("an image token is past the end of its image");
    int32_t start;
    if (i == 0) start = after();
    else {
        if (!has_prev || !is_media(prev) || media_slot(prev) != media_slot(token) || media_index(prev) != i - 1)
            throw std::runtime_error("image tokens out of order");
        start = prev_pos.t;
    }
    return {start, start + i / gw, start + i % gw};
}

}  // namespace gfx
