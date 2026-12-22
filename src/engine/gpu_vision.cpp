#include "gpu_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/quant.h"

namespace gfx {

namespace {

constexpr uint32_t k_tile = 64;   // vis_linear computes 64 tokens x 64 rows at a time
uint32_t up(uint64_t v, uint32_t m) { return (uint32_t)((v + m - 1) / m * m); }

std::vector<float> decode(const TensorInfo *t) {
    std::vector<float> v(t->nelems);
    if (!t->data || !dequantize(t->type, t->data, v.data(), t->nelems)) throw std::runtime_error("vision: cannot decode tensor " + t->name);
    return v;
}

// Activations for an image of `tokens` tokens (4 patches each), every buffer rounded up to whole tiles.
struct Sizes {
    uint64_t T, Tm, x32, h16, heads, big, rot;
};
// Muse: one block's weights and biases on the card at a time.
struct Room {
    uint64_t w, b;
};
Room room(const VisionDesc &d) {
    const uint64_t n = d.n_embd, ff = d.n_ff;
    return {2 * (4 * n * n + 2 * n * ff) + 4096, 64 * (4 * n + ff + n) + 4096};
}
Sizes sizes(const VisionDesc &d, int tokens) {
    Sizes s;
    const uint64_t n = d.n_embd, ff = up(d.n_ff, k_tile), M2 = (uint64_t)d.merge * d.merge;
    s.T = up(M2 * tokens, k_tile);
    s.Tm = up(tokens, k_tile);
    const uint64_t rows = std::max(s.T, M2 * s.Tm);   // the merger reads M2 patches as one token
    s.x32 = 4 * rows * n;
    s.h16 = 2 * rows * n;
    s.heads = std::max(3 * 2 * s.T * n, 4 * s.Tm * (uint64_t)d.out_dim);
    s.big = std::max({4 * s.T * 3 * n, 2 * s.T * ff, 2 * s.T * 2 * (uint64_t)d.patch_values(), 2 * s.Tm * M2 * n});
    s.rot = 4 * s.T * (uint64_t)d.head_dim;
    return s;
}

}  // namespace

uint64_t GpuVision::card_bytes(const VisionDesc &d, int max_tokens) {
    const Sizes s = sizes(d, max_tokens);
    const uint64_t n = d.n_embd, ff = up(d.n_ff, k_tile), m = 4 * n;
    if (d.muse) {
        const Room r = room(d);
        return r.w + r.b + 2ull * n * up(2 * d.patch_values(), 16) + 64ull * d.out_dim + 16ull * n * (d.n_layer + 1) + s.x32 + s.h16 + s.heads + s.big + s.rot +
               16 * s.T + (1ull << 20);
    }
    uint64_t w = 2ull * n * 2 * d.patch_values() + (uint64_t)d.n_layer * 2 * (3 * n * n + n * n + ff * n + n * ff) + 2 * (m * m + (uint64_t)d.out_dim * m);
    w += 4ull * 16 * ((uint64_t)d.n_layer * (3 * n + n + ff + n) + n + m + d.out_dim);   // biases, as tiles
    return w + s.x32 + s.h16 + s.heads + s.big + s.rot + (1ull << 20);
}

GpuVision::Lin GpuVision::load(const TensorInfo *w, const TensorInfo *b, uint32_t cols_p, const TensorInfo *w_second) {
    const uint32_t rows = (uint32_t)w->dims.back(), cols = (uint32_t)(w->nelems / rows);
    Lin l;
    l.rows_p = up(rows, k_tile);
    l.cols_p = cols_p;
    const std::vector<float> a = decode(w), a2 = w_second ? decode(w_second) : std::vector<float>{};
    const uint32_t ct = cols_p / 16, all_cols = w_second ? 2 * cols : cols;
    if (all_cols > cols_p || cols_p % 16) throw std::runtime_error("internal: vision matrix columns");
    // Tiles of 16 rows x 16 columns, row by row inside; a second matrix (the patch convolution's
    // other frame) continues each row.
    std::vector<uint16_t> packed((size_t)l.rows_p * cols_p, 0);
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t c = 0; c < all_cols; c++) {
            const float v = c < cols ? a[(size_t)r * cols + c] : a2[(size_t)r * cols + c - cols];
            packed[((size_t)(r / 16) * ct + c / 16) * 256 + (r % 16) * 16 + c % 16] = fp32_to_fp16(v);
        }
    l.w = dev_.alloc(2ull * packed.size());
    dev_.upload(l.w, packed.data(), 2ull * packed.size());
    std::vector<float> bias((size_t)l.rows_p * 16, 0.0f);
    if (b) {
        const std::vector<float> bv = decode(b);
        if (bv.size() != rows) throw std::runtime_error("vision: bias " + b->name + " of the wrong size");
        for (uint32_t r = 0; r < rows; r++)
            for (int t = 0; t < 16; t++) bias[(size_t)(r / 16) * 256 + t * 16 + r % 16] = bv[r];
    }
    l.b = dev_.alloc(4ull * bias.size());
    dev_.upload(l.b, bias.data(), 4ull * bias.size());
    return l;
}

GpuVision::GpuVision(Device &dev, const GGUF &g, const VisionDesc &d, int max_tokens) : dev_(dev), d_(d), max_tokens_(max_tokens) {
    if (!dev.caps().coop_matrix || !dev.caps().fp16 || !dev.caps().storage16)
        throw std::runtime_error(
            "the vision tower needs a device with matrix instructions (cooperative matrices) and half precision (--vision-cpu runs it on the CPU)");
    if (max_tokens <= 0 || max_tokens > k_media_max_tokens) throw std::runtime_error("vision: tokens per image out of range");
    // The products write whole tiles of 64 rows into rows as wide as the tower: its widths must be
    // multiples of 64 (Qwen 4's are: 1,152 and 2,048).
    if (d.head_dim != (d.muse ? 96 : 72) || d.n_embd > 64 * 32 || d.n_embd % k_tile || d.out_dim % k_tile)
        throw std::runtime_error("vision: this tower's head size or width has no kernel");
    const uint32_t n = d.n_embd;
    ff_p_ = up(d.n_ff, k_tile);
    auto vec = [&](const TensorInfo *t) {
        const std::vector<float> v = decode(t);
        Buffer b = dev_.alloc(4ull * v.size());
        dev_.upload(b, v.data(), 4ull * v.size());
        return b;
    };
    patch_ = load(d.patch_w0, d.patch_b, up(2 * d.patch_values(), 16), d.patch_w1);
    if (d.muse && (d.n_ff % k_tile || d.mm0_w->dims.back() % k_tile)) throw std::runtime_error("vision: this tower's widths have no kernel");
    for (const VisionLayer &L : d.layers) {
        Layer l;
        l.ln1_w = vec(L.ln1_w);
        l.ln1_b = vec(L.ln1_b);
        l.ln2_w = vec(L.ln2_w);
        l.ln2_b = vec(L.ln2_b);
        if (d.muse) {
            layers_.push_back(std::move(l));
            continue;
        }
        l.qkv = load(L.qkv_w, L.qkv_b, n);
        l.out = load(L.out_w, L.out_b, n);
        l.up = load(L.up_w, L.up_b, n);
        l.down = load(L.down_w, L.down_b, ff_p_);
        layers_.push_back(std::move(l));
    }
    pos_table_ = decode(d.pos_embd);
    post_w_ = vec(d.post_ln_w);
    post_b_ = vec(d.post_ln_b);
    const Sizes s = sizes(d, max_tokens);
    if (d.muse) {
        const Room r = room(d);
        pre_w_ = vec(d.pre_ln_w);
        pre_b_ = vec(d.pre_ln_b);
        room_ = dev_.alloc(r.w);
        room_b_ = dev_.alloc(r.b);
        no_bias_ = dev_.alloc(64ull * d.out_dim);
        range_ = dev_.alloc(16 * s.T);
        pool_ix_ = dev_.alloc(4 * s.T);
        for (const Buffer *b : {&room_, &room_b_, &no_bias_, &range_, &pool_ix_}) dev_.fill_zero(*b);
    } else {
        mm0_ = load(d.mm0_w, d.mm0_b, 4 * n);
        mm2_ = load(d.mm2_w, d.mm2_b, 4 * n);
    }
    for (auto [buf, bytes] : {std::pair{&x32_, s.x32}, {&h16_, s.h16}, {&heads_, s.heads}, {&big_, s.big}, {&rot_, s.rot}}) {
        *buf = dev_.alloc(bytes);
        dev_.fill_zero(*buf);
    }
    dummy_ = dev_.alloc(256);
}

void GpuVision::linear(Program &p, const Lin &l, const Buffer &x, uint32_t xs, uint32_t T, int out, int act, const Buffer &y16, const Buffer &y32,
                       uint32_t ys) {
    static const char *names[] = {"vis_linear", "vis_linear_gelu", "vis_linear_gelu_erf"};
    const char *kernel = out == 1 ? "vis_linear_f32" : out == 2 ? "vis_linear_add" : names[act];
    struct {
        uint32_t col_tiles, xs, ys;
    } pc{l.cols_p / 16, xs, ys};
    p.dispatch(dev_.pipeline(kernel, {}, 32), {R(l.w), R(x), out == 0 ? W(y16) : R(dummy_), R(l.b), out == 0 ? R(dummy_) : W(y32)}, &pc, sizeof pc,
               l.rows_p / k_tile, T / k_tile);
}

std::vector<float> GpuVision::run(const VisionInput &in, int stop) {
    if (d_.muse) return run_muse(in, stop);
    const VisionDesc &d = d_;
    const int M = d.merge;
    const uint32_t n = d.n_embd, hd = d.head_dim, pv = d.patch_values(), P = in.n_patches(M), m = 4 * n;
    if (in.n_tokens() > max_tokens_)
        throw std::runtime_error("image of " + std::to_string(in.n_tokens()) + " tokens, more than the " + std::to_string(max_tokens_) + " allowed");
    if (in.patches.size() != (size_t)P * pv) throw std::runtime_error("vision input of the wrong size");
    const Sizes s = sizes(d, in.n_tokens());
    const uint32_t T = (uint32_t)s.T, Tm = (uint32_t)s.Tm, pw = in.gw * M, ph = in.gh * M;

    // The inputs: each patch twice (the convolution's two frames), the position embedding as the
    // residual stream's start, the rotations.
    {
        const uint32_t cols = patch_.cols_p;
        std::vector<uint16_t> x((size_t)T * cols, 0);
        for (uint32_t t = 0; t < P; t++)
            for (uint32_t i = 0; i < pv; i++) x[(size_t)t * cols + i] = x[(size_t)t * cols + pv + i] = fp32_to_fp16(in.patches[(size_t)t * pv + i]);
        dev_.upload(big_, x.data(), 2ull * x.size());
        std::vector<float> pos = vision_pos_embd(d, pos_table_.data(), pw, ph);
        pos.resize((size_t)T * n, 0.0f);
        dev_.upload(x32_, pos.data(), 4ull * pos.size());
        std::vector<float> rot = vision_rotations(d, pw, ph);
        rot.resize((size_t)T * hd, 0.0f);
        dev_.upload(rot_, rot.data(), 4ull * rot.size());
    }
    const Buffer q = heads_.sub(0, 2ull * T * n), k = heads_.sub(2ull * T * n, 2ull * T * n), v = heads_.sub(4ull * T * n, 2ull * T * n);
    struct {
        uint32_t n, xs, ys;
        float eps;
    } pn{n, n, n, d.eps};
    struct {
        uint32_t heads, hd, stride;
    } pr{(uint32_t)d.n_head, hd, T};
    struct {
        uint32_t n, stride, heads;
        float scale;
    } pa{P, T, (uint32_t)d.n_head, 1.0f / std::sqrt((float)hd)};

    Program p(dev_);
    linear(p, patch_, big_, patch_.cols_p, T, 2, 0, dummy_, x32_, n);
    auto residual = [&]() {
        p.finish();
        p.run();
        std::vector<float> r((size_t)P * n);
        dev_.download(x32_, r.data(), 4ull * r.size());
        return r;
    };
    if (stop == -1) return residual();
    for (const Layer &l : layers_) {
        p.split();   // a block to a submission: a large image's would otherwise run past the driver's limit
        p.dispatch(dev_.pipeline("vis_norm"), {R(x32_), R(l.ln1_w), R(l.ln1_b), W(h16_)}, &pn, sizeof pn, T);
        linear(p, l.qkv, h16_, n, T, 1, 0, dummy_, big_, 3 * n);
        p.dispatch(dev_.pipeline("vis_rope"), {R(big_), R(rot_), W(q), W(k), W(v)}, &pr, sizeof pr, T);
        p.dispatch(dev_.pipeline("vis_attn", {}, 32), {R(q), R(k), R(v), W(h16_)}, &pa, sizeof pa, T / 64, d.n_head);
        linear(p, l.out, h16_, n, T, 2, 0, dummy_, x32_, n);
        p.dispatch(dev_.pipeline("vis_norm"), {R(x32_), R(l.ln2_w), R(l.ln2_b), W(h16_)}, &pn, sizeof pn, T);
        linear(p, l.up, h16_, n, T, 0, 1, big_, dummy_, ff_p_);
        linear(p, l.down, big_, ff_p_, T, 2, 0, dummy_, x32_, n);
        if (stop == &l - layers_.data()) return residual();
    }
    p.split();
    // The merger: four consecutive patches' normed rows are one row of its first product.
    p.dispatch(dev_.pipeline("vis_norm"), {R(x32_), R(post_w_), R(post_b_), W(h16_)}, &pn, sizeof pn, T);
    linear(p, mm0_, h16_, m, Tm, 0, 2, big_, dummy_, m);
    linear(p, mm2_, big_, m, Tm, 1, 0, dummy_, heads_, d.out_dim);
    p.finish();
    p.run();
    std::vector<float> out((size_t)in.n_tokens() * d.out_dim);
    dev_.download(heads_, out.data(), 4ull * out.size());
    return out;
}

// ---- Muse Glimmer 1.5 ----

GpuVision::Waiting GpuVision::wait(const TensorInfo *w, const TensorInfo *b, uint32_t perm) {
    Waiting m;
    m.rows = (uint32_t)w->dims.back();
    m.cols = (uint32_t)(w->nelems / m.rows);
    m.perm = perm;
    if (m.cols % 32 || m.rows % 16) throw std::runtime_error("vision: tensor " + w->name + " has a size without a kernel");
    m.q8 = w->type == T_Q8_0;
    if (m.q8) {
        const uint64_t bytes = w->nelems / 32 * 34;
        m.src = dev_.alloc_host(bytes);
        memcpy(m.src.mapped, w->data, bytes);
    } else {
        const std::vector<float> v = decode(w);
        m.src = dev_.alloc_host(2ull * v.size());
        uint16_t *o = (uint16_t *)m.src.mapped;
        for (size_t i = 0; i < v.size(); i++) o[i] = fp32_to_fp16(v[i]);
    }
    if (b) {
        const std::vector<float> bv = decode(b);
        if (bv.size() != m.rows) throw std::runtime_error("vision: bias " + b->name + " of the wrong size");
        m.b = dev_.alloc_host(64ull * m.rows);
        float *o = (float *)m.b.mapped;
        for (uint32_t r = 0; r < m.rows; r++)
            for (int t = 0; t < 16; t++) o[(size_t)(r / 16) * 256 + t * 16 + r % 16] = bv[r];
    }
    return m;
}

void GpuVision::load_waiting() {
    if (!waiting_.empty()) return;
    std::vector<WaitingLayer> all;
    for (const VisionLayer &L : d_.layers)
        all.push_back({wait(L.q_w, L.q_b), wait(L.k_w, L.k_b), wait(L.v_w, L.v_b), wait(L.out_w, L.out_b), wait(L.up_w, L.up_b), wait(L.down_w, L.down_b)});
    wmm_[0] = wait(d_.mm0_w, nullptr, (uint32_t)d_.n_embd);
    wmm_[1] = wait(d_.mm1_w, nullptr);
    wmm_[2] = wait(d_.mm2_w, nullptr);
    waiting_ = std::move(all);
}

GpuVision::Lin GpuVision::fetch(Program &p, std::initializer_list<const Waiting *> parts, uint64_t &at) {
    // `at` counts rows' worth of bias (64 bytes a row) in its upper half and weight bytes in its lower.
    uint64_t wat = at & 0xffffffffu, bat = at >> 32;
    Lin l;
    for (const Waiting *m : parts) l.rows_p += m->rows;
    l.cols_p = (*parts.begin())->cols;
    const uint64_t bytes = 2ull * l.rows_p * l.cols_p;
    if (wat + bytes > room_.size || bat + 64ull * l.rows_p > room_b_.size) throw std::runtime_error("internal: vision weights do not fit their room");
    l.w = room_.sub(wat, bytes);
    const bool bias = (*parts.begin())->b.valid();
    l.b = bias ? room_b_.sub(bat, 64ull * l.rows_p) : no_bias_;
    uint32_t r0 = 0;
    for (const Waiting *m : parts) {
        const uint32_t pc[4] = {m->rows, m->cols, r0, m->perm};
        p.dispatch(dev_.pipeline(m->q8 ? "vis_unpack_q8" : "vis_unpack_f16"), {R(m->src), W(l.w)}, pc, sizeof pc, (m->rows * (m->cols / 32) + 63) / 64);
        if (bias) p.copy(m->b, l.b.sub(64ull * r0, 64ull * m->rows));
        r0 += m->rows;
    }
    wat = (wat + bytes + 255) & ~255ull;
    if (bias) bat = (bat + 64ull * l.rows_p + 255) & ~255ull;
    at = bat << 32 | wat;
    return l;
}

std::vector<float> GpuVision::run_muse(const VisionInput &in, int stop) {
    const VisionDesc &d = d_;
    const uint32_t n = d.n_embd, hd = d.head_dim, pv = d.patch_values(), P = in.n_patches(d.merge), heads = d.n_head, ff = d.n_ff;
    const int tokens = (int)P / (d.merge * d.merge);   // what it would be as a still image
    if (tokens > max_tokens_)
        throw std::runtime_error("image of " + std::to_string(tokens) + " tokens, more than the " + std::to_string(max_tokens_) + " allowed");
    if (in.patches.size() != (size_t)P * pv || (!in.second.empty() && in.second.size() != in.patches.size()))
        throw std::runtime_error("vision input of the wrong size");
    load_waiting();
    const Sizes s = sizes(d, tokens);
    const uint32_t T = (uint32_t)s.T, Tm = up(in.n_tokens(), k_tile), pw = in.gw * d.merge * in.pool, ph = in.gh * d.merge * in.pool;
    const VisionWindows win = vision_windows(d, in.gw * in.pool, in.gh * in.pool);
    {
        std::vector<float> px = in.patches, px2 = in.second;
        win.apply(px, 4 * (size_t)pv);
        if (!px2.empty()) win.apply(px2, 4 * (size_t)pv);
        const std::vector<float> &other = px2.empty() ? px : px2;
        const uint32_t cols = patch_.cols_p;
        std::vector<uint16_t> x((size_t)T * cols, 0);
        for (uint32_t t = 0; t < P; t++)
            for (uint32_t i = 0; i < pv; i++) {
                x[(size_t)t * cols + i] = fp32_to_fp16(px[(size_t)t * pv + i]);
                x[(size_t)t * cols + pv + i] = fp32_to_fp16(other[(size_t)t * pv + i]);
            }
        dev_.upload(big_, x.data(), 2ull * x.size());
        std::vector<float> pos = vision_pos_embd(d, pos_table_.data(), pw, ph);
        win.apply(pos, 4 * (size_t)n);
        pos.resize((size_t)T * n, 0.0f);
        dev_.upload(x32_, pos.data(), 4ull * pos.size());
        std::vector<float> rot = vision_rotations(d, pw, ph);
        win.apply(rot, 4 * (size_t)hd);
        rot.resize((size_t)T * hd, 0.0f);
        dev_.upload(rot_, rot.data(), 4ull * rot.size());
        // Per query its window's keys, and those of the windows of its group of 64 queries.
        std::vector<uint32_t> range((size_t)T * 4, 0);
        for (uint32_t t = 0; t < P; t++) {
            range[t * 4] = 4 * win.first[t / 4];
            range[t * 4 + 1] = 4 * win.last[t / 4];
            const uint32_t end = std::min(P, (t & ~63u) + 64) - 1;
            range[t * 4 + 2] = 4 * win.first[(t & ~63u) / 4];
            range[t * 4 + 3] = 4 * win.last[end / 4];
        }
        dev_.upload(range_, range.data(), 4ull * range.size());
        if (in.pool > 1) {
            std::vector<uint32_t> place(win.square.size()), ix;   // the squares are kept window by window
            for (size_t i = 0; i < place.size(); i++) place[win.square[i]] = (uint32_t)i;
            for (int q : vision_pool_order(in)) ix.push_back(place[q]);
            dev_.upload(pool_ix_, ix.data(), 4ull * ix.size());
        }
    }
    const Buffer q = heads_.sub(0, 2ull * T * n), k = heads_.sub(2ull * T * n, 2ull * T * n), v = heads_.sub(4ull * T * n, 2ull * T * n);
    struct {
        uint32_t n, xs, ys;
        float eps;
    } pn{n, n, n, d.eps};
    struct {
        uint32_t heads, hd, stride;
    } pr{heads, hd, T};
    struct {
        uint32_t n, stride, heads;
        float scale;
    } pa{P, T, heads, 1.0f / std::sqrt((float)hd)};
    Program p(dev_);
    auto residual = [&]() {
        p.finish();
        p.run();
        std::vector<float> r((size_t)P * n);
        dev_.download(x32_, r.data(), 4ull * r.size());
        return r;
    };
    linear(p, patch_, big_, patch_.cols_p, T, 2, 0, dummy_, x32_, n);
    p.dispatch(dev_.pipeline("vis_norm_f32"), {R(x32_), R(pre_w_), R(pre_b_), W(big_)}, &pn, sizeof pn, T);
    p.copy(big_.sub(0, 4ull * T * n), x32_.sub(0, 4ull * T * n));
    if (stop == -1) return residual();
    for (int il = 0; il < d.n_layer; il++) {
        p.split();
        const Layer &l = layers_[il];
        const WaitingLayer &w = waiting_[il];
        uint64_t at = 0;
        const Lin qkv = fetch(p, {&w.q, &w.k, &w.v}, at), out = fetch(p, {&w.out}, at), up_ = fetch(p, {&w.up}, at), down = fetch(p, {&w.down}, at);
        p.dispatch(dev_.pipeline("vis_norm"), {R(x32_), R(l.ln1_w), R(l.ln1_b), W(h16_)}, &pn, sizeof pn, T);
        linear(p, qkv, h16_, n, T, 1, 0, dummy_, big_, 3 * n);
        p.dispatch(dev_.pipeline("vis_rope_pairs"), {R(big_), R(rot_), W(q), W(k), W(v)}, &pr, sizeof pr, T);
        if (d.global(il)) p.dispatch(dev_.pipeline("vis_attn_96", {}, 32), {R(q), R(k), R(v), W(h16_)}, &pa, sizeof pa, T / 64, heads);
        else p.dispatch(dev_.pipeline("vis_attn_96_win", {}, 32), {R(q), R(k), R(v), W(h16_), R(range_)}, &pa, sizeof pa, T / 64, heads);
        linear(p, out, h16_, n, T, 2, 0, dummy_, x32_, n);
        p.dispatch(dev_.pipeline("vis_norm"), {R(x32_), R(l.ln2_w), R(l.ln2_b), W(h16_)}, &pn, sizeof pn, T);
        linear(p, up_, h16_, n, T, 0, 2, big_, dummy_, ff);
        linear(p, down, big_, ff, T, 2, 0, dummy_, x32_, n);
        if (stop == il) return residual();
    }
    // The merger: a row of its first product is four patches' normed rows (the columns' order: vis_unpack.comp).
    const uint32_t mid = wmm_[0].rows;
    p.split();
    uint64_t at = 0;
    const Lin a = fetch(p, {&wmm_[0]}, at);
    p.dispatch(dev_.pipeline("vis_norm"), {R(x32_), R(post_w_), R(post_b_), W(h16_)}, &pn, sizeof pn, T);
    if (in.pool > 1) p.dispatch(dev_.pipeline("vis_pool"), {R(h16_), R(pool_ix_), W(heads_)}, &n, sizeof n, (n + 63) / 64, 4 * in.n_tokens());
    linear(p, a, in.pool > 1 ? heads_ : h16_, 4 * n, Tm, 0, 2, big_, dummy_, mid);
    p.split();
    at = 0;
    const Lin b = fetch(p, {&wmm_[1]}, at);
    linear(p, b, big_, mid, Tm, 0, 2, x32_, dummy_, mid);
    p.split();
    at = 0;
    const Lin c = fetch(p, {&wmm_[2]}, at);
    linear(p, c, x32_, mid, Tm, 1, 0, dummy_, heads_, d.out_dim);
    p.finish();
    p.run();
    std::vector<float> out((size_t)in.n_tokens() * d.out_dim);
    dev_.download(heads_, out.data(), 4ull * out.size());
    if (in.pool == 1) win.undo(out, d.out_dim);
    return out;
}

}  // namespace gfx
