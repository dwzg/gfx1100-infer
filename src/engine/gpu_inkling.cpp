// The GPU engine for Inkling 2 models. See core/inkling.h for the architecture; this file loads
// its weights and records its forward pass. Sequences, paging and state copies are shared with
// the other architectures (gpu_model.cpp).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/env.h"
#include "core/quant.h"
#include "gpu_model.h"
#include "core/threads.h"
#include "pack.h"

namespace gfx {

namespace {
struct PcNorm {
    uint32_t n, flags;
    float eps;
};
struct PcMv32 {
    uint32_t n_in, n_rows, x_stride, y_stride;
};
struct PcMix {
    uint32_t n, n_states, out_stride, flags;
    float eps;
};
struct PcCtl {
    uint32_t n, rank, flags;
    float eps;
};
struct PcConv {
    uint32_t n_ch, nc, n_tokens, x_stride, flags, per_head, taps_stride, used, keep_stride;
};
struct PcPrep {
    uint32_t hd, nh, nkv, nr, flags;
    float qk_clip, rel_clip, eps;
    uint32_t stride, page_shift, ring, extent;
};
struct PcScore {
    uint32_t hd, stride, n_ctx;
    float scale;
    uint32_t nh, tq0, page_shift, extent, ring, window, n_batch;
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
struct PcRoute {
    uint32_t n_expert, used;
    float scale;
    uint32_t flags, n;
};
struct PcExpert {
    uint32_t n_sb, stride, n_rows, row0, flags, used, x_stride, xs_stride;
    float p0 = 0, p1 = 0;
};
struct PcXw {
    uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch = 0, seg_stride = 0;
};   // as the matrix-instruction kernel's (matvec_q.comp, WMMA)
constexpr uint32_t k_ring_seg = 256;   // places of a sliding-window cache summed per workgroup
}  // namespace

struct GpuModel::Ink {
    InklingDesc d;
    struct Layer {
        bool window = false;
        Matrix wq, wk, wv, wo, wgate, rel;
        Buffer sink, k_taps, v_taps, q_clip, rel_clip, rel_bias, k_conv, v_conv, attn_conv, ffn_conv;
        Buffer attn_norms, attn_query, ffn_query, ffn_norm, router, router_bias;   // attn_norms: one norm weight per mixed input (q, k, v for full layers)
        Buffer gate_up, down, gate_up_scale, down_scale;   // all experts of the layer, one after another
        const PackFormat *gu_fmt = nullptr, *dn_fmt = nullptr;
        uint32_t probe_expert = 0;   // an expert that was loaded
        Buffer msg_query, ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
        uint32_t extent = 0;
    };
    std::vector<Layer> layers;
    // A cache slot: a paged cache (layers that attend to everything) or a ring that keeps the
    // sliding window, and the convolution history.
    struct Slot {
        Buffer kc, vc, hist;
    };
    std::vector<Slot> slots;
    Buffer tok_norm, output_norm, output_query;
    Matrix output;
    uint32_t ring = 0, ring_segs = 0, table_stride = 0;
    // activations (B = batch capacity)
    Buffer xraw, x, cur, blk[5], pass_out[2], m, ms, msg, qraw, kraw, vraw, kcv, vcv, rraw, sink, gate, ktaps, vtaps, q, table, scores, zsum, part;
    Buffer a, f, ids, wts, act, acts, dn, logits;
    Buffer tinfo, xind, qof, xy;   // a batch's (token, expert) pairs sorted by expert: see ink_group.comp
    Buffer relv;                   // a batch's relative vectors, [token][head][n_rel], for ink_table.comp
    Buffer tok, xg, acth;   // the expert products on the matrix instructions: a place's token, the inputs by place, the activations in half precision
    std::vector<uint32_t> xw_ok;   // (tensor type, product) pairs whose kernel passed the on-device check: 2 * type + (down ? 1 : 0)
    uint32_t xw_min = 2;   // tiles of 16 an expert needs in a batch to go to the matrix instructions
    Buffer qh, sh;   // a batch's queries and attention weights in half precision (matrix-instruction attention of the window layers)
    std::vector<Buffer> rsubs;   // per recorded pass: its sub-batches of queries, as attn_score_w.comp reads them
    bool trace = false;
    Buffer ids_host;
    uint64_t trace_stride = 0;   // trace_experts: [slot][token][used]
    Buffer keep, kept_host;
    uint32_t keep_ch = 0;   // a guess: the convolutions' inputs, [slot][token][channels of a slot]; how many tokens were kept
    std::unique_ptr<Program> hist_fix;   // the histories after the kept tokens (ink_hist.comp)
    Vec h[3], hf, mix, h_last;   // m/ms: the mixed attention inputs, normalised, with their block sums; h[j]: the same as vectors (and after the controllers)
};

GpuModel::~GpuModel() = default;

uint64_t GpuModel::bytes_per_token(const InklingDesc &d, bool kv8) {
    uint64_t words = kv8 ? d.head_dim / 4 + d.head_dim / 64 : d.head_dim / 2;
    return (uint64_t)d.n_full_slots() * 2 * 4 * d.n_head_kv * words;
}

GpuModel::GpuModel(Device &dev, const GGUF &g, const InklingDesc &desc, int n_ctx, bool kv8, uint64_t reserve_bytes, int batch, bool allow_wmma,
                   const ExpertFilter &want_expert)
    : dev_(dev), g_(g), n_ctx_(n_ctx), kv8_(kv8) {
    ink_ = std::make_shared<Ink>();
    Ink &k = *ink_;
    k.d = desc;
    const InklingDesc &D = k.d;
    // The parts of the description the shared code reads.
    d_.name = D.name;
    d_.arch_name = g.architecture;
    d_.n_vocab = D.n_vocab;
    d_.n_embd = D.n_embd;
    d_.n_layer = D.n_layer;
    d_.n_ff = D.n_ff;
    d_.n_ctx_train = D.n_ctx_train;
    d_.n_head = D.n_head;
    d_.n_head_kv = D.n_head_kv;
    d_.head_dim = D.head_dim;
    d_.norm_eps = D.norm_eps;
    d_.tok_embd = D.tok_embd;
    ink_tau_alpha_ = D.log_alpha;
    ink_tau_floor_ = (float)D.log_floor;
    ink_softcap_ = D.softcap;
    if (D.n_conv > 8 || D.n_expert > 256 || D.n_expert_used > 32 || D.n_rel > D.head_dim || D.n_ff % 16)
        throw std::runtime_error("Inkling dimensions outside what the kernels were written for");
    init_batching(batch, allow_wmma);
    // The layers that attend to everything take a batch's attention on the matrix instructions as the
    // other architectures do (eval_batch divides the queries up; GFX_INK_NO_FULL_WMMA=1: the portable kernels).
    attn_wmma_ = wmma_ && !wmma_emu_ && D.head_dim % 64 == 0 && D.n_head / D.n_head_kv <= 6 && batch_ >= (int)k_attn_tile && D.n_full_slots() > 0 &&
                 !env(Env::INK_NO_FULL_WMMA);

    const uint32_t n = D.n_embd, ne = D.n_expert, nff = D.n_ff;
    auto ones = [&](size_t count) {
        std::vector<float> v(count, 1.0f);
        Buffer b = dev_.alloc(count * 4);
        dev_.upload(b, v.data(), count * 4);
        return b;
    };
    // All experts of a layer in one buffer, each in the plane-major layout of its format.
    // interleave: the first and second half of each expert's rows alternate (gate 0, up 0, gate 1, ...),
    // which lets the kernel apply the activation to each pair.
    auto load_experts = [&](const TensorInfo *w, int layer, const PackFormat *&fmt, bool interleave) {
        const uint32_t n_in = (uint32_t)w->dim(0), n_out = (uint32_t)w->dim(1);
        fmt = pack_format(w->type);
        if (!fmt || n_in % fmt->sb_cols || fmt->needs_table)
            throw std::runtime_error("tensor " + w->name + ": this weight format is not supported for expert matrices yet");
        const uint32_t stride = (n_out + 63) / 64 * 64;
        const uint64_t words = (uint64_t)(n_in / fmt->sb_cols) * fmt->sb_words * stride;
        if (words * 4 * ne > dev_.caps().max_storage_range) throw std::runtime_error("tensor " + w->name + " is too large for one buffer on this device");
        Buffer b = dev_.alloc(words * 4 * ne);
        // All experts are packed straight into the memory the card copies from, and the tensor
        // goes over in one piece (an upload per expert was 6,144 submissions, 1.7 s of the load).
        uint32_t *stg = (uint32_t *)dev_.stage(words * 4 * ne), sum = 0;
        const TypeInfo *ti = type_info(w->type);
        const uint64_t row_bytes = (uint64_t)n_in / ti->block_elems * ti->block_bytes;
        std::vector<uint8_t> rows(interleave ? row_bytes * n_out : 0);
        bool have_probe = false;
        for (uint32_t e = 0; e < ne; e++) {
            uint32_t *dst = stg + (uint64_t)e * words;
            if (want_expert && !want_expert(layer, (int)e)) {
                memset(dst, 0, words * 4);
                continue;
            }
            if (!have_probe) {
                k.layers[layer].probe_expert = e;
                have_probe = true;
            }
            if (interleave) {
                const uint8_t *src = w->data + (uint64_t)e * n_out * row_bytes;
                parallel_ranges(n_out / 2, 64, [&](uint64_t r0, uint64_t r1) {
                    for (uint64_t r = r0; r < r1; r++) {
                        memcpy(&rows[2 * r * row_bytes], src + r * row_bytes, row_bytes);
                        memcpy(&rows[(2 * r + 1) * row_bytes], src + (n_out / 2 + r) * row_bytes, row_bytes);
                    }
                });
                sum += pack_rows(*fmt, rows.data(), n_in, 0, n_out, stride, dst);
            } else sum += pack_rows(*fmt, w->data, n_in, e * n_out, n_out, stride, dst);
        }
        dev_.upload_staged(b, words * 4 * ne, sum);
        weight_bytes_ += b.size;
        return b;
    };
    k.layers.resize(D.n_layer);
    for (int i = 0; i < D.n_layer; i++) {
        const InklingLayer &ld = D.layers[i];
        Ink::Layer &l = k.layers[i];
        l.window = ld.window;
        l.extent = (uint32_t)ld.rel_bias->dim(1);
        l.wq = load_matrix(ld.wq);
        l.wk = load_matrix(ld.wk);
        l.wv = load_matrix(ld.wv);
        l.wo = load_matrix(ld.wo);
        l.wgate = load_matrix(ld.wgate);
        l.rel = load_matrix(ld.rel);
        l.sink = load_transposed(ld.sink);
        l.q_clip = load_vector(ld.q_clip);
        l.rel_clip = load_vector(ld.rel_clip);
        l.rel_bias = load_vector(ld.rel_bias);
        l.k_conv = load_vector(ld.k_conv);
        l.v_conv = load_vector(ld.v_conv);
        l.attn_conv = load_vector(ld.attn_conv);
        l.ffn_conv = load_vector(ld.ffn_conv);
        if (ld.window) l.attn_norms = load_vector(ld.attn_norm);
        else {
            // The three input norms one after another, as the mixing kernel indexes them by query.
            std::vector<float> w(3 * (size_t)n);
            const TensorInfo *parts[3] = {ld.q_norm, ld.k_norm, ld.v_norm};
            for (int j = 0; j < 3; j++)
                if (!dequantize(parts[j]->type, parts[j]->data, w.data() + (size_t)j * n, n))
                    throw std::runtime_error("no decoder for tensor " + parts[j]->name);
            l.attn_norms = dev_.alloc(w.size() * 4);
            dev_.upload(l.attn_norms, w.data(), w.size() * 4);
            weight_bytes_ += l.attn_norms.size;
            l.k_taps = load_transposed(ld.k_taps);
            l.v_taps = load_transposed(ld.v_taps);
        }
        if (ld.attn_query) l.attn_query = load_vector(ld.attn_query);
        l.ffn_query = load_vector(ld.ffn_query);
        l.ffn_norm = load_vector(ld.ffn_norm);
        l.router = load_transposed(ld.router);
        if (ld.router_bias) l.router_bias = load_vector(ld.router_bias);
        l.gate_up = load_experts(ld.gate_up, i, l.gu_fmt, true);
        l.down = load_experts(ld.down, i, l.dn_fmt, false);
        l.gate_up_scale = ld.gate_up_scale ? load_vector(ld.gate_up_scale) : ones(ne);
        l.down_scale = ld.down_scale ? load_vector(ld.down_scale) : ones(ne);
        if (ld.msg_query) {
            l.msg_query = load_vector(ld.msg_query);
            for (int c = 0; c < 4; c++) {
                l.ctrl_down[c] = load_transposed(ld.ctrl_down[c]);
                l.ctrl_gain[c] = load_transposed(ld.ctrl_gain[c]);
                l.ctrl_forget[c] = load_transposed(ld.ctrl_forget[c]);
            }
        }
    }
    k.tok_norm = load_vector(D.tok_norm);
    k.output_norm = load_vector(D.output_norm);
    k.output_query = load_vector(D.output_query);
    k.output = load_matrix(D.output);

    // Caches: paged for the slots that attend to everything, rings for the sliding windows.
    const uint64_t B = batch_cap_, HQ = (uint64_t)D.n_head * D.head_dim, HK = (uint64_t)D.n_head_kv * D.head_dim, RN = (uint64_t)D.n_head * D.n_rel;
    const uint64_t per_pos = 4ull * D.n_head_kv * kv_words_;
    k.ring = ((uint32_t)D.window + (uint32_t)B + 63) / 64 * 64;
    k.ring_segs = (k.ring + k_ring_seg - 1) / k_ring_seg;
    const uint64_t n_window_slots = D.n_slots() - D.n_full_slots();
    const uint64_t fixed = n_window_slots * 2 * per_pos * k.ring + B * 4 * (30 * n + 6 * HQ + 5ull * D.n_expert_used * 2 * n) + 4ull * D.n_vocab_padded +
                           7 * k_scores_budget + (32ull << 20);
    init_context(reserve_bytes, fixed, D.n_full_slots());
    k.slots.resize(D.n_slots());
    size_t ci = 0;
    for (int s = 0; s < D.n_slots(); s++) {
        Ink::Slot &sl = k.slots[s];
        sl.hist = dev_.alloc(4ull * D.conv_channels() * (D.n_conv - 1));
        state_bufs_.push_back(sl.hist);
        state_bytes_ += sl.hist.size;
        if (D.layers[D.slot_layer(s)].window) {
            sl.kc = dev_.alloc(per_pos * k.ring);
            sl.vc = dev_.alloc(per_pos * k.ring);
            state_bufs_.push_back(sl.kc);
            state_bufs_.push_back(sl.vc);
            state_bytes_ += sl.kc.size + sl.vc.size;
        } else {
            sl.kc = caches_[ci].first;
            sl.vc = caches_[ci].second;
            ci++;
        }
        if (wmma_) {
            dev_.fill_zero(sl.kc);
            dev_.fill_zero(sl.vc);
        }   // the matrix-instruction kernels read whole tiles, up to 15 positions past the last one written
    }

    // Activations.
    k.table_stride = (uint32_t)std::max(D.window, D.rel_extent) + 1;
    k.xraw = scratch(B * n);
    k.x = scratch(B * n);
    k.cur = scratch(B * n);
    for (Buffer &b : k.blk) b = scratch(B * n);
    for (Buffer &b : k.pass_out) b = scratch(B * n);
    k.m = scratch(3 * B * n);
    k.ms = scratch(3 * B * n / 16);
    k.msg = scratch(4 * B * n);
    for (Vec &v : k.h) v = scratch_vec(B * n);
    k.hf = scratch_vec(B * n);
    k.mix = scratch_vec(B * HQ);
    k.h_last = scratch_vec(n);
    k.qraw = scratch(B * HQ);
    k.kraw = scratch(B * HK);
    k.vraw = scratch(B * HK);
    k.kcv = scratch(B * HK);
    k.vcv = scratch(B * HK);
    k.rraw = scratch(B * RN);
    k.sink = scratch(B * D.n_head);
    k.gate = scratch(B * HQ);
    k.ktaps = scratch(B * D.n_conv * D.n_head_kv);
    k.vtaps = scratch(B * D.n_conv * D.n_head_kv);
    k.q = scratch(B * HQ);
    k.table = scratch(B * D.n_head * k.table_stride);
    k.zsum = scratch(B * D.n_head);
    k.relv = scratch(B * RN);
    // Four times the other architectures' score scratch: this model's attention is many small steps that wait
    // for one another, and the fewer sub-batches of queries the better (a 30,000-token text: 2,010 tok/s with
    // 64 MiB, 2,278 with 256, 2,309 with 512).
    uint64_t budget = 4 * k_scores_budget;
    if (const char *e = env(Env::SCORES_BUDGET)) budget = strtoull(e, nullptr, 10);   // testing aid
    const uint64_t per_query = 4ull * D.n_head * std::max<uint64_t>(stride_, k.ring), limit = std::min<uint64_t>(budget, dev_.caps().max_storage_range);
    q_batch_ = (int)std::max<uint64_t>(1, std::min<uint64_t>(batch_, limit / per_query));
    part_stride_ = (uint32_t)(std::max<uint64_t>((uint64_t)n_ctx_ / page_, k.ring_segs) * HQ);
    const uint64_t q16 = ((uint64_t)q_batch_ + 15) / 16 * 16;   // the matrix-instruction kernels take whole tiles of 16 queries
    k.scores = dev_.alloc(per_query * q16);
    k.part = dev_.alloc(4ull * part_stride_ * q16);
    attn_cap_tiles_ = (uint32_t)(q16 / 16);
    if (B > 1 && (!kv8_ || attn_wmma_)) {
        k.qh = dev_.alloc(2ull * (B + 16) * HQ + 64);
        dev_.fill_zero(k.qh);
        k.sh = dev_.alloc(per_query / 2 * q16 + 64);
        dev_.fill_zero(k.sh);
    }
    const uint64_t U = D.n_expert_used;
    k.a = scratch(B * n);
    k.f = scratch(B * n);
    k.ids = scratch(B * U);
    k.wts = scratch(B * U);
    // A batch's expert products go by tiles of 16 pairs of one expert: at most one tile per 16 pairs and one more per expert.
    const uint64_t places = B > 1 ? B * U + 16ull * D.n_expert : B * U;   // every expert may leave up to 15 places of its last tile empty
    k.act = scratch(places * nff);
    k.acts = scratch(places * nff / 16);
    k.dn = scratch(places * n);
    if (B > 1) {
        k.tinfo = scratch(32 * ((B * U + 15) / 16 + 3ull * D.n_expert) + 4 * (B * U / 128 + D.n_expert + 1));
        k.xind = scratch(64);
        k.qof = scratch(B * U);
        k.xy = scratch(places * 2 * nff);
        k.tok = scratch(places);
        if (wmma_ && !wmma_emu_ && B >= 32 && !env(Env::INK_NO_XW)) {
            k.xg = dev_.alloc(2ull * places * (n + k_hpad) + 64);
            dev_.fill_zero(k.xg);
            k.acth = dev_.alloc(2ull * places * (nff + k_hpad) + 64);
            dev_.fill_zero(k.acth);
        }
    }
    k.logits = scratch(D.n_vocab_padded);
    ink_logit_rows_ = (size_t)D.n_vocab_padded;
    if (wmma_) verify_wmma();
    if (k.xg.valid()) verify_xw();
    finish_init();
}

// The experts' products on the matrix instructions are checked on the device before use, as
// the other matrices' are (verify_wmma): for one layer of each weight format, the product of a
// loaded expert with 16 random inputs by the portable tile kernel and by the matrix-instruction
// kernel, which is only used for the format if the two agree.
// One such check: expert `expert` of the matrices in `w` (n_in columns, `rows` rows each) with
// their scales in `scale`. Returns whether the two kernels agree; `diff`: their relative difference.
bool GpuModel::xw_check(const PackFormat *fmt, const Buffer &w, const Buffer &scale, uint32_t n_in, uint32_t rows, uint32_t expert, uint32_t used,
                        uint32_t seed, double *diff) {
    const uint32_t stride = (rows + 63) / 64 * 64, T = 16;
    *diff = -1.0;
    if (n_in % 64 || n_in % fmt->sb_cols || rows % 32) return false;
    try {
        std::vector<float> x((size_t)T * n_in), xs((size_t)T * n_in / 16), y1((size_t)T * rows), y2((size_t)T * rows);
        for (auto &v : x) {
            seed = seed * 1664525u + 1013904223u;
            v = ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        }
        for (size_t b = 0; b < xs.size(); b++) {
            float t = 0;
            for (int i = 0; i < 16; i++) t += x[16 * b + i];
            xs[b] = t;
        }
        Vec tx{dev_.alloc(x.size() * 4), dev_.alloc(xs.size() * 4), dev_.alloc(x.size() * 2 + 2ull * k_hpad * T + 64), 0};
        Buffer ta = dev_.alloc(y1.size() * 4), tb = dev_.alloc(y2.size() * 4), tl = dev_.alloc(32 * 4), wl = dev_.alloc(16);
        dev_.upload(tx.v, x.data(), x.size() * 4);
        dev_.upload(tx.s, xs.data(), xs.size() * 4);
        dev_.fill_zero(ta);
        dev_.fill_zero(tb);
        dev_.fill_zero(tx.h);
        uint32_t rec[32] = {expert, T, 0, 0}, grp[4] = {expert, 1, 0, 0};
        for (uint32_t i = 0; i < T; i++) rec[4 + i] = i;
        dev_.upload(tl, rec, sizeof rec);
        dev_.upload(wl, grp, sizeof grp);
        const Buffer table = table_for(fmt);
        Program p(dev_);
        to_half(p, tx, n_in, T);
        PcExpert pe{n_in / fmt->sb_cols, stride, rows, 0, 2u, used, n_in, n_in / 16, 0, 0};
        p.dispatch(dev_.pipeline(std::string("xtile") + (fmt->kernel + 6)), {R(w), R(tx.v), R(tx.s), W(ta), R(scale), R(table), R(tl)}, &pe, sizeof pe,
                   stride / 64, 1);
        PcXw pw{n_in / fmt->sb_cols, stride, rows, 0, 0, 0, n_in + k_hpad, 0, rows};
        p.dispatch(dev_.pipeline(std::string("xw") + (fmt->kernel + 6), {}, 32), {R(w), R(tx.h), R(dummy_), W(tb), R(scale), R(table), R(wl)}, &pw, sizeof pw,
                   (rows + 31) / 32, 1);
        p.finish();
        p.run();
        dev_.download(ta, y1.data(), y1.size() * 4);
        dev_.download(tb, y2.data(), y2.size() * 4);
        double num = 0, den = 0;
        for (size_t i = 0; i < y1.size(); i++) {
            double d = (double)y2[i] - y1[i];
            num += d * d;
            den += (double)y1[i] * y1[i];
        }
        if (den > 0) *diff = std::sqrt(num / den);
        return den > 0 && std::isfinite(num) && std::sqrt(num / den) < 5e-3;
    } catch (const std::exception &) { return false; }
}

void GpuModel::verify_xw() {
    Ink &k = *ink_;
    const InklingDesc &D = k.d;
    if (const char *e = env(Env::INK_XW_MIN)) k.xw_min = (uint32_t)std::max(1, atoi(e));
    std::vector<uint32_t> seen;
    std::string ok_names, bad_names;
    for (const Ink::Layer &l : k.layers)
        for (uint32_t down = 0; down < 2; down++) {
            const PackFormat *fmt = down ? l.dn_fmt : l.gu_fmt;
            const uint32_t key = 2 * fmt->type + down;
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
            seen.push_back(key);
            const uint32_t n_in = down ? D.n_ff : D.n_embd, rows = down ? D.n_embd : 2 * D.n_ff;
            const std::string name = std::string(type_info(fmt->type)->name) + (down ? " (down)" : " (gate, up)");
            double diff;
            const bool ok = !fmt->needs_table && xw_check(fmt, down ? l.down : l.gate_up, down ? l.down_scale : l.gate_up_scale, n_in, rows, l.probe_expert,
                                                          (uint32_t)D.n_expert_used, 777 + key, &diff);
            if (env(Env::XW_TRACE)) fprintf(stderr, "[experts on the matrix instructions, %s: relative difference %.2e]\n", name.c_str(), diff);
            if (ok) {
                k.xw_ok.push_back(key);
                ok_names += std::string(ok_names.empty() ? "" : ", ") + name;
            } else bad_names += std::string(bad_names.empty() ? "" : ", ") + name;
        }
    wmma_report_ += "; experts: " + (ok_names.empty() ? std::string("none") : ok_names);
    if (!bad_names.empty()) wmma_report_ += " (not: " + bad_names + ")";
}

std::vector<std::vector<int>> GpuModel::last_experts() { return {}; }

void GpuModel::trace_experts(bool on) {
    programs_.clear();   // the recorded passes copy the experts out, or do not
    if (q4_) return q4_trace_experts(on);
    if (nm_) return nm_trace_experts(on);
    if (!ink_) throw std::runtime_error("trace_experts is for Inkling, Qwen 4 and Mistral 5 Nano models");
    Ink &k = *ink_;
    k.trace = on;
    k.trace_stride = (uint64_t)batch_cap_ * k.d.n_expert_used;
    if (on && !k.ids_host.valid()) k.ids_host = dev_.alloc_host(4ull * k.d.n_slots() * k.trace_stride);
}
std::vector<std::vector<int>> GpuModel::experts_of(int token) {
    if (q4_) return q4_experts_of(token);
    if (nm_) return nm_experts_of(token);
    Ink &k = *ink_;
    if (!k.trace) throw std::runtime_error("experts_of needs trace_experts");
    const uint32_t *ids = (const uint32_t *)k.ids_host.mapped;
    const int U = k.d.n_expert_used;
    std::vector<std::vector<int>> per_slot(k.d.n_slots());
    for (int sl = 0; sl < k.d.n_slots(); sl++)
        for (int u = 0; u < U; u++) per_slot[sl].push_back((int)ids[sl * k.trace_stride + (uint64_t)token * U + u]);
    return per_slot;
}

// A guess that was wrong from token `kept` on: the convolutions' histories as they are after the
// kept tokens, from what the guess's pass kept of their inputs and from the copy of the histories
// before it (`shadow`, the slots' histories one after the other).
void GpuModel::ink_guess_fix(int kept, const Buffer &shadow) {
    Ink &k = *ink_;
    const uint32_t nh = (uint32_t)k.d.n_conv - 1;
    if (!k.hist_fix) {
        k.kept_host = dev_.alloc_host(16);
        k.hist_fix = std::make_unique<Program>(dev_);
        uint64_t off = 0;
        for (size_t sl = 0; sl < k.slots.size(); sl++) {
            struct {
                uint32_t n_ch, nh;
            } pc{k.keep_ch, nh};
            const uint64_t hb = k.slots[sl].hist.size;
            k.hist_fix->dispatch(dev_.pipeline("ink_hist"),
                                 {R(k.keep.sub(4ull * sl * guess_max() * k.keep_ch, 4ull * guess_max() * k.keep_ch)), R(shadow.sub(off, hb)),
                                  W(k.slots[sl].hist), R(k.kept_host)},
                                 &pc, sizeof pc, (k.keep_ch + 63) / 64);
            off += hb;
        }
        k.hist_fix->finish();
    }
    *(uint32_t *)k.kept_host.mapped = (uint32_t)kept;
    k.hist_fix->run();
}
bool GpuModel::ink_guess_keep() {
    Ink &k = *ink_;
    if (k.keep.valid()) return true;
    if (env(Env::GUESS_REDO)) return false;
    k.keep_ch = (uint32_t)(k.slots[0].hist.size / 4 / (k.d.n_conv - 1));   // channels of a slot's histories
    for (const Ink::Slot &sl : k.slots)
        if (sl.hist.size != k.slots[0].hist.size) return false;
    k.keep = dev_.alloc(4ull * k.slots.size() * guess_max() * k.keep_ch);
    programs_.clear();   // the guesses' passes write to it
    return true;
}

std::vector<Buffer> GpuModel::ink_guess_state() const {
    std::vector<Buffer> v;
    for (const Ink::Slot &sl : ink_->slots) v.push_back(sl.hist);
    return v;
}

std::vector<const GpuModel::Matrix *> GpuModel::ink_matrices() const {
    std::vector<const Matrix *> all;
    for (const Ink::Layer &l : ink_->layers)
        for (const Matrix *m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.rel}) all.push_back(m);
    return all;
}

// What the steps of an Inkling pass share while it is recorded: the program and its tokens, the
// model's sizes, which paths the batch takes, the kernels, and the layer being recorded.
struct GpuModel::InkPass {
    Program &p;
    uint32_t N;
    bool all_logits;
    uint32_t attn_subs;
    struct Dims {
        uint32_t n, hd, nh, nkv, nr, nc, B, HQ, HK, G, ne, U, nff, rank;
    } dims;
    uint64_t vec;   // bytes of one activation of every token
    bool halves;   // the matrix-instruction kernels get half-precision inputs,
    uint64_t n16;   // for this many tokens (whole tiles)
    bool full_w, attn_w;   // batch attention on the matrix instructions: full-context layers, window layers
    Buffer rsub;   // the window layers' sub-batches of queries, as their kernels read them
    struct Pipes {
        const Pipeline *p_norm, *p_mv32, *p_mix, *p_ctl, *p_conv, *p_route, *p_prep, *p_score, *p_wscore, *p_soft, *p_wsoft, *p_vsum, *p_wvsum, *p_combine;
    } pipes;
    int n_recorded = 0;   // layers so far
    // the layer being recorded
    int slot = 0, ip = 0;
    const Ink::Layer *l = nullptr;
    const Ink::Slot *sl = nullptr;
    std::vector<Buffer> *blocks = nullptr;
    const Buffer *block_store = nullptr, *messages = nullptr;
};

// The steps of a layer are fused so that few of them have to wait for one another: every
// dispatch that reads what an earlier one wrote costs a synchronisation point.
void GpuModel::ink_half(InkPass &ctx, const Vec &y) {
    if (ctx.halves) to_half(ctx.p, y, ctx.dims.n, ctx.n16);
}

void GpuModel::ink_mv32(InkPass &ctx, const Buffer &w, uint32_t n_in, uint32_t rows, const Buffer &x, uint32_t xs, const Buffer &y, uint32_t ys) {
    PcMv32 pc{n_in, rows, xs, ys};
    ctx.p.dispatch(ctx.pipes.p_mv32, {R(w), R(x), W(y)}, &pc, sizeof pc, (rows + 63) / 64, ctx.N);
}

// Depth mixing for nq queries: out[q][token] (B vectors per query). With `norm`, the result
// is normalised with weight norm[q] and its block sums go to `sums`.
void GpuModel::ink_mix(InkPass &ctx, const std::vector<Buffer> &states, const Buffer &query, uint32_t nq, const Buffer &out, const Buffer *norm,
                       const Buffer *sums) {
    const uint32_t n = ctx.dims.n, B = ctx.dims.B;
    if (states.size() > 5) throw std::runtime_error("internal: too many residual streams to mix");
    std::vector<Binding> b;
    for (size_t i = 0; i < 5; i++) b.push_back(R(i < states.size() ? states[i] : dummy_));
    b.push_back(R(query));
    b.push_back(W(out));
    b.push_back(R(norm ? *norm : dummy_));
    b.push_back(W(sums ? *sums : dummy_));
    PcMix pc{n, (uint32_t)states.size(), B * n, norm ? 1u : 0u, ink_->d.norm_eps};
    ctx.p.dispatch(ctx.pipes.p_mix, b, &pc, sizeof pc, nq, ctx.N);
}

// Message controller c of a looped layer: its low-rank gate and
// out = norm((1 - forget) * cur + gain * message) with block sums, in one kernel.
void GpuModel::ink_control(InkPass &ctx, const Buffer &cur, const Buffer &message, int ctl, const Buffer &norm, const Vec &out) {
    const Ink::Layer &l = *ctx.l;
    PcCtl pc{ctx.dims.n, ctx.dims.rank, 1u, ink_->d.norm_eps};
    ctx.p.dispatch(ctx.pipes.p_ctl, {R(cur), R(message), R(l.ctrl_down[ctl]), R(l.ctrl_gain[ctl]), R(l.ctrl_forget[ctl]), W(out.v), R(norm), W(out.s)}, &pc,
                   sizeof pc, ctx.N);
}

// Convolution over the slot's history at channel `offset`; see the kernel for the flags.
void GpuModel::ink_conv(InkPass &ctx, const Buffer &x, const Buffer &out, uint32_t channels, const Buffer &w, uint32_t offset, const Buffer *taps,
                        uint32_t heads, const Buffer *base, bool experts) {
    Program &p = ctx.p;
    const uint32_t N = ctx.N, nc = ctx.dims.nc, U = ctx.dims.U;
    Ink &k = *ink_;
    const Ink::Slot &sl = *ctx.sl;
    PcConv pc{channels, nc, N, channels, (taps ? 1u : 0u) | (base ? 2u : 0u) | (experts ? 4u : 0u), channels / heads, nc * heads, U, k.keep_ch};
    // A guess keeps what the convolutions saw, so that their histories can be put right for the tokens kept.
    const bool keeping = ctx.all_logits && N > 1 && k.keep.valid();
    if (keeping) pc.flags |= 32u;
    const Buffer kb =
        keeping ? k.keep.sub(4ull * ((uint64_t)ctx.slot * guess_max() * k.keep_ch + offset), 4ull * ((uint64_t)(N - 1) * k.keep_ch + channels)) : dummy_;
    const bool grouped = experts && N > 1;
    if (grouped) pc.flags |= 16u;
    p.dispatch(ctx.pipes.p_conv,
               {R(x), R(w), W(sl.hist.sub(4ull * offset * (nc - 1), 4ull * channels * (nc - 1))), R(taps ? *taps : dummy_), R(base ? *base : dummy_),
                R(experts ? k.wts : dummy_), W(out), R(grouped ? k.qof : dummy_), W(kb)},
               &pc, sizeof pc, (channels + 63) / 64, N == 1 ? 1 : (N + 7) / 8);   // a batch's tokens do not wait for each other: 8 per workgroup
}

// The attention part of a layer: the normalised (and, in a later loop pass, message-controlled)
// inputs, the five projections, keys and values into the slot's cache, scores, softmax and
// value sums for every query, and the output projection with its convolution into k.cur.
void GpuModel::ink_attention(InkPass &ctx) {
    Program &p = ctx.p;
    const uint32_t N = ctx.N;
    Ink &k = *ink_;
    const InklingDesc &D = k.d;
    const auto &[n, hd, nh, nkv, nr, nc, B, HQ, HK, G, ne, U, nff, rank] = ctx.dims;
    const auto &[p_norm, p_mv32, p_mix, p_ctl, p_conv, p_route, p_prep, p_score, p_wscore, p_soft, p_wsoft, p_vsum, p_wvsum, p_combine] = ctx.pipes;
    const Ink::Layer &l = *ctx.l;
    const Ink::Slot &sl = *ctx.sl;
    const Buffer *messages = ctx.messages;
    std::vector<Buffer> &blocks = *ctx.blocks;
    const bool halves = ctx.halves, full_w = ctx.full_w, attn_w = ctx.attn_w;
    const uint64_t n16 = ctx.n16, vec = ctx.vec;
    const uint32_t attn_subs = ctx.attn_subs;
    const int ip = ctx.ip;
    const Buffer &block_store = *ctx.block_store;
    const Buffer &rsub = ctx.rsub;
    std::vector<Buffer> states = blocks;
    states.push_back(k.x);

    // Normalised inputs of the query, key and value projections: one for the layers with a
    // sliding window (unless messages make them differ), three for the others.
    const uint32_t nq = l.window ? 1 : 3;
    Vec hin[3];
    if (!l.attn_query.valid()) {
        // The first layer has nothing to mix.
        PcNorm pc{n, 4u, D.norm_eps};
        p.dispatch(p_norm, {R(k.x), R(dummy_), R(l.attn_norms), R(dummy_), W(k.h[0].v), W(k.h[0].s)}, &pc, sizeof pc, N);
        hin[0] = hin[1] = hin[2] = k.h[0];
        ink_half(ctx, k.h[0]);
    } else if (!messages) {
        ink_mix(ctx, states, l.attn_query, nq, k.m, &l.attn_norms, &k.ms);
        for (int j = 0; j < 3; j++) {
            const uint64_t q = l.window ? 0 : j;
            hin[j] = Vec{k.m.sub(q * vec, vec), k.ms.sub(q * vec / 16, vec / 16), k.h[q].h, 0};
        }
        for (uint32_t q = 0; q < nq; q++) ink_half(ctx, hin[q]);
    } else {
        ink_mix(ctx, states, l.attn_query, nq, k.m, nullptr, nullptr);
        for (int j = 0; j < 3; j++) {
            ink_control(ctx, k.m.sub((l.window ? 0 : j) * vec, vec), messages->sub(j * vec, vec), j, l.attn_norms.sub(l.window ? 0 : 4ull * j * n, 4ull * n),
                        k.h[j]);
            hin[j] = k.h[j];
        }
        for (int j = 0; j < 3; j++) ink_half(ctx, k.h[j]);
    }
    const Vec &hq = hin[0], &hk = hin[1], &hv = hin[2];
    matmul(p, l.wq, hq, k.qraw, N);
    matmul(p, l.wk, hk, k.kraw, N);
    matmul(p, l.wv, hv, k.vraw, N);
    matmul(p, l.rel, hq, k.rraw, N);
    matmul(p, l.wgate, hq, k.gate, N);
    flush_sums(p);   // the products' columns are split over workgroups: add their parts up
    ink_mv32(ctx, l.sink, n, nh, hq.v, n, k.sink, nh);
    if (!l.window) {
        ink_mv32(ctx, l.k_taps, n, nc * nkv, hk.v, n, k.ktaps, nc * nkv);
        ink_mv32(ctx, l.v_taps, n, nc * nkv, hv.v, n, k.vtaps, nc * nkv);
    }
    ink_conv(ctx, k.kraw, k.kcv, HK, l.k_conv, 0, l.window ? nullptr : &k.ktaps, nkv, nullptr, false);
    ink_conv(ctx, k.vraw, k.vcv, HK, l.v_conv, HK, l.window ? nullptr : &k.vtaps, nkv, nullptr, false);

    // A batch's position-bias tables are a kernel of their own (ink_table.comp).
    const bool table_apart = N > 1 && nr == 16 && !env(Env::INK_TABLE_OLD);
    PcPrep pp{hd,
              nh,
              nkv,
              nr,
              (l.window ? 2u : 1u) | (table_apart ? 4u : 0u) | (!l.window && full_w && !env(Env::NO_ZERO_AHEAD) ? 8u : 0u),
              D.qk_clip,
              D.rel_clip,
              D.norm_eps,
              l.window ? k.ring : stride_,
              page_shift_,
              k.ring,
              l.extent};
    p.dispatch(p_prep,
               {R(k.qraw), R(k.kcv), R(k.vcv), R(k.rraw), R(l.q_clip), R(l.rel_clip), R(ctl_), W(k.q), W(table_apart ? dummy_ : k.table), W(sl.kc), W(sl.vc),
                R(pt_), R(l.rel_bias), R(k.sink), W(table_apart ? k.relv : dummy_)},
               &pp, sizeof pp, std::max(nh, nkv), N);
    if (table_apart) {
        struct {
            uint32_t nh, extent;
        } pt{nh, l.extent};
        p.dispatch(dev_.pipeline("ink_table"), {R(l.rel_bias), R(k.relv), R(k.sink), W(k.table)}, &pt, sizeof pt, (l.extent + 1 + 63) / 64, N);
    }

    // All keys and values of the batch are cached now; each query attends up to its own position.
    const float scale = 1.0f / std::sqrt((float)hd);
    if (l.window ? attn_w : full_w) {
        struct {
            uint32_t n, row;
        } pq{(uint32_t)(n16 * HQ), 0};
        p.dispatch(dev_.pipeline("to_f16"), {R(k.q), W(k.qh)}, &pq, sizeof pq, (pq.n / 2 + 63) / 64);
    }
    for (uint32_t sub = 0; !l.window && full_w && sub < attn_subs; sub++) {
        // Scores and value sums as matrix products, as the other architectures' batches: their
        // kernels as they are, between them a softmax that adds this model's position bias and sink.
        struct {
            uint32_t hd, stride, nh, page_shift, sub, window;
        } ps{hd, stride_, nh, page_shift_, sub, 0};
        p.dispatch_indirect(dev_.pipeline(kv8_ ? "attn_score_w_kv8" : "attn_score_w", {G}, 32), {R(k.qh), R(sl.kc), R(ctl_), W(k.scores), R(pt_), R(sub_)}, &ps,
                            sizeof ps, ind2_.sub(64ull * sub, 12));
        struct {
            uint32_t nh;
            float scale;
            uint32_t sub, extent;
        } pf{nh, scale, sub, l.extent};
        p.dispatch_indirect(dev_.pipeline("ink_soft_h"), {R(ctl_), R(k.scores), W(k.zsum), W(k.sh), R(sub_), R(k.table)}, &pf, sizeof pf,
                            ind2_.sub(64ull * sub + 32, 12));
        struct {
            uint32_t hd, nh, nkv, seg, sub, window;
        } pv{hd, nh, nkv, page_, sub, 0};
        p.dispatch_indirect(dev_.pipeline(kv8_ ? "attn_vsum_w_kv8" : "attn_vsum_w", {G, k_attn_hpw}, 32),
                            {R(sl.vc), R(k.sh), R(ctl_), W(k.part), R(pt_), R(sub_)}, &pv, sizeof pv, ind2_.sub(64ull * sub + 16, 12));
        PcCombine pcb{hd, nh, page_, 1u, 0, sub, 0};
        p.dispatch_indirect(dev_.pipeline("attn_combine_h", {hd}), {R(k.part), R(k.zsum), R(k.gate), R(ctl_), W(k.mix.v), W(k.mix.s), W(k.mix.h), R(sub_)},
                            &pcb, sizeof pcb, ind2_.sub(64ull * sub + 48, 12));
    }
    for (uint32_t q0 = 0, sub = 0; (l.window || !full_w) && q0 < N; q0 += q_batch_, sub++) {
        const uint32_t nb = std::min<uint32_t>(q_batch_, N - q0);
        if (l.window && attn_w) {
            // On the matrix instructions, as the other model's batches (attn_score_w.comp and
            // attn_vsum_w.comp with RING; the softmax is this model's own, ink_wsoft_h.comp).
            const uint32_t skip_window =
                (uint32_t)D.window;   // only the places a tile of queries can attend to are scored and summed (ink_wsoft_h.comp counts on it)
            struct {
                uint32_t hd, stride, nh, page_shift, sub, window;
            } ps{hd, k.ring, nh, 0, sub, skip_window};
            p.dispatch(dev_.pipeline("attn_score_w_ring", {G}, 32), {R(k.qh), R(sl.kc), R(ctl_), W(k.scores), R(dummy_), R(rsub)}, &ps, sizeof ps, k.ring / 32,
                       nkv, (nb + 15) / 16);
            struct {
                uint32_t ring, nh, tq0;
                float scale;
                uint32_t extent, window, n_batch;
            } pf{k.ring, nh, q0, scale, l.extent, (uint32_t)D.window, N};
            p.dispatch(dev_.pipeline("ink_wsoft_h"), {R(ctl_), R(k.scores), W(k.zsum), W(k.sh), R(k.table)}, &pf, sizeof pf, nh, nb);
            const uint32_t n_hg = (G + k_attn_hpw - 1) / k_attn_hpw;
            struct {
                uint32_t hd, nh, nkv, seg, sub, window;
            } pv{hd, nh, nkv, k_ring_seg, sub, skip_window};
            p.dispatch(dev_.pipeline("attn_vsum_w_ring", {G, k_attn_hpw}, 32), {R(sl.vc), R(k.sh), R(ctl_), W(k.part), R(dummy_), R(rsub)}, &pv, sizeof pv,
                       nkv * n_hg * (hd / 64), k.ring_segs, (nb + 15) / 16);
            PcCombine pcb{hd, nh, k_ring_seg, 1u, part_stride_, q0, k.ring_segs};
            p.dispatch(p_combine, {R(k.part), R(k.zsum), R(k.gate), R(ctl_), W(k.mix.v), W(k.mix.s)}, &pcb, sizeof pcb, nh, nb);
        } else if (l.window) {
            PcScore ps{hd, k.ring, k.ring, scale, nh, q0, 0, l.extent, k.ring, (uint32_t)D.window, N};
            p.dispatch(p_wscore, {R(k.q), R(sl.kc), R(ctl_), W(k.scores), R(dummy_), R(k.table)}, &ps, sizeof ps, k.ring / 64, nkv, nb);
            PcSoft pf{k.ring, nh, q0};
            p.dispatch(p_wsoft, {R(ctl_), W(k.scores), W(k.zsum)}, &pf, sizeof pf, nh, nb);
            PcVsum pv{hd, nh, nkv, k.ring, k_ring_seg, part_stride_, q0};
            p.dispatch(p_wvsum, {R(sl.vc), R(k.scores), R(ctl_), W(k.part)}, &pv, sizeof pv, k.ring_segs, nkv, nb);
            PcCombine pcb{hd, nh, k_ring_seg, 1u, part_stride_, q0, k.ring_segs};
            p.dispatch(p_combine, {R(k.part), R(k.zsum), R(k.gate), R(ctl_), W(k.mix.v), W(k.mix.s)}, &pcb, sizeof pcb, nh, nb);
        } else {
            PcScore ps{hd, stride_, stride_, scale, nh, q0, page_shift_, l.extent, 0, 0, N};
            p.dispatch_indirect(p_score, {R(k.q), R(sl.kc), R(ctl_), W(k.scores), R(pt_), R(k.table)}, &ps, sizeof ps, ind_.sub(32ull * sub, 12));
            PcSoft pf{stride_, nh, q0};
            p.dispatch(p_soft, {R(ctl_), W(k.scores), W(k.zsum)}, &pf, sizeof pf, nh, nb);
            PcVsum pv{hd, nh, nkv, stride_, page_, part_stride_, q0};
            p.dispatch_indirect(p_vsum, {R(sl.vc), R(k.scores), R(ctl_), W(k.part), R(pt_)}, &pv, sizeof pv, ind_.sub(32ull * sub + 16, 12));
            PcCombine pcb{hd, nh, page_, 1u, part_stride_, q0, 0};
            p.dispatch(p_combine, {R(k.part), R(k.zsum), R(k.gate), R(ctl_), W(k.mix.v), W(k.mix.s)}, &pcb, sizeof pcb, nh, nb);
        }
    }
    if (halves && (l.window || !full_w)) to_half(p, k.mix, HQ, n16);
    matmul(p, l.wo, k.mix, k.a, N);
    flush_sums(p);

    // The first layer of a block starts a new residual stream (its input joins the mixed
    // streams); the others add to the stream they got.
    if (ip % D.block == 0) {
        p.copy(k.x.sub(0, 4ull * N * n), block_store.sub(0, 4ull * N * n));
        blocks.push_back(block_store);
        ink_conv(ctx, k.a, k.cur, n, l.attn_conv, 2 * HK, nullptr, 1, nullptr, false);
    } else ink_conv(ctx, k.a, k.cur, n, l.attn_conv, 2 * HK, nullptr, 1, &k.x, false);
}

// The mixture of experts of a layer: routing, the chosen experts' products (a batch's pairs
// sorted by expert, on the matrix instructions where an expert has enough of them), and their
// weighted sum with its convolution and the residual into k.x.
void GpuModel::ink_experts(InkPass &ctx) {
    Program &p = ctx.p;
    const uint32_t N = ctx.N;
    Ink &k = *ink_;
    const InklingDesc &D = k.d;
    const auto &[n, hd, nh, nkv, nr, nc, B, HQ, HK, G, ne, U, nff, rank] = ctx.dims;
    const auto &[p_norm, p_mv32, p_mix, p_ctl, p_conv, p_route, p_prep, p_score, p_wscore, p_soft, p_wsoft, p_vsum, p_wvsum, p_combine] = ctx.pipes;
    const Ink::Layer &l = *ctx.l;
    const Buffer *messages = ctx.messages;
    std::vector<Buffer> &blocks = *ctx.blocks;
    const bool halves = ctx.halves;
    const uint64_t n16 = ctx.n16, vec = ctx.vec;
    const int slot = ctx.slot;
    std::vector<Buffer> states;
    // Mixture of experts.
    states = blocks;
    states.push_back(k.cur);
    if (!messages) ink_mix(ctx, states, l.ffn_query, 1, k.hf.v, &l.ffn_norm, &k.hf.s);
    else {
        ink_mix(ctx, states, l.ffn_query, 1, k.f, nullptr, nullptr);
        ink_control(ctx, k.f, messages->sub(3 * vec, vec), 3, l.ffn_norm, k.hf);
    }
    PcRoute pr{ne, U, D.expert_scale, l.router_bias.valid() ? 1u : 0u, n};
    p.dispatch(p_route, {R(k.hf.v), R(l.router), R(l.router_bias.valid() ? l.router_bias : dummy_), W(k.ids), W(k.wts)}, &pr, sizeof pr, N);
    if (k.trace) p.copy(k.ids.sub(0, 4ull * N * U), k.ids_host.sub(4ull * slot * k.trace_stride, 4ull * N * U));
    if (N > 1) {
        // A batch: the pairs are sorted by expert, and each expert's weights are read once for
        // the tokens that chose it, 16 to a workgroup (one pair at a time, the two products
        // were 430 of the 590 ms of a 256-token batch on a 7900 XTX).
        const uint32_t rows = 2 * nff, gstride = (rows + 63) / 64 * 64, dstride = (n + 63) / 64 * 64;
        // the tile lists: of 16 first (at most one per 16 pairs and one more per expert), then of 8 and of 4 (one per expert each)
        // then the groups of an expert's tiles of 16 that go to the matrix instructions instead (at most one per 128 pairs and one more per expert)
        const uint32_t o8 = 32 * ((N * U + 15) / 16 + ne), o4 = o8 + 32 * ne, ow = o4 + 32 * ne;
        auto xw_ok = [&](const PackFormat *f, uint32_t down) { return std::find(k.xw_ok.begin(), k.xw_ok.end(), 2 * f->type + down) != k.xw_ok.end(); };
        const bool xw = halves && k.xg.valid() && xw_ok(l.gu_fmt, 0) && xw_ok(l.dn_fmt, 1);
        struct {
            uint32_t n_pairs, used, n_expert, gx0, gx1, gx2, o8, o4, ow, wmin, gw0, gw2, gxg, flags;
        } pg{N * U,
             U,
             ne,
             gstride / 64,
             (nff + 63) / 64,
             dstride / 64,
             o8,
             o4,
             ow,
             xw ? k.xw_min : 0xFFFFu,
             rows / 32,
             n / 32,
             ((n + 7) / 8 + 63) / 64,
             env(Env::INK_XW_NOPAD) ? 1u : 0u};
        if (pg.n_pairs > 16384) throw std::runtime_error("internal: batch too large for the expert sort");
        p.dispatch(dev_.pipeline("ink_group"), {R(k.ids), W(k.tinfo), W(k.xind), W(k.qof), W(k.tok)}, &pg, sizeof pg, 1);
        const Buffer groups = k.tinfo.sub(4ull * ow, 4ull * 4 * (N * U / 128 + ne + 1));
        if (xw) {
            // The experts with many pairs: their inputs by place in half precision, and the product
            // on the matrix instructions, which decodes an expert once per 128 pairs.
            to_half(p, k.hf, n, n16);
            struct {
                uint32_t n, stride, n_tokens;
            } pc{n / 8, (n + k_hpad) / 8, N};
            p.dispatch_indirect(dev_.pipeline("ink_gather"), {R(k.hf.h), R(k.tok), W(k.xg)}, &pc, sizeof pc, k.xind.sub(16ull * 9, 12));
            PcXw pw{n / l.gu_fmt->sb_cols, gstride, rows, 0, 0, 0, n + k_hpad, 0, rows};
            p.dispatch_indirect(dev_.pipeline(std::string("xw") + (l.gu_fmt->kernel + 6), {}, 32),
                                {R(l.gate_up), R(k.xg), R(dummy_), W(k.xy), R(l.gate_up_scale), R(dummy_), R(groups)}, &pw, sizeof pw,
                                k.xind.sub(16ull * 7, 12));
        }
        const Buffer lists[3] = {k.tinfo.sub(0, 4ull * o8), k.tinfo.sub(4ull * o8, 4ull * 32 * ne), k.tinfo.sub(4ull * o4, 4ull * 32 * ne)};
        const char *sizes[3] = {"xtile", "xtile8", "xtile4"};
        // (Tried for the NVFP4 experts, whose weights are small integers: the products in integers,
        // with the inputs as 16-bit integers in two bytes and the instruction that multiplies four
        // pairs of bytes at once. Eight instructions per token and block of 16 instead of 16, and
        // 15% slower: 1,291 against 1,514 tok/s.)
        PcExpert pe{n / l.gu_fmt->sb_cols, gstride, rows, 0, 0u, U, n, n / 16, 0, 0};
        for (int c = 0; c < 3; c++)
            p.dispatch_indirect(dev_.pipeline(std::string(sizes[c]) + (l.gu_fmt->kernel + 6)),
                                {R(l.gate_up), R(k.hf.v), R(k.hf.s), W(k.xy), R(l.gate_up_scale), R(dummy_), R(lists[c])}, &pe, sizeof pe,
                                k.xind.sub(16ull * c, 12));
        struct {
            uint32_t n_ff;
            float beta, lb;
            uint32_t h_stride;
        } pa{nff, D.situ_beta, D.situ_linear_beta, xw ? nff + k_hpad : 0u};
        p.dispatch_indirect(dev_.pipeline("ink_act"), {R(k.xy), W(k.act), W(k.acts), W(xw ? k.acth : dummy_)}, &pa, sizeof pa, k.xind.sub(48, 12));
        if (xw) {
            PcXw pw{nff / l.dn_fmt->sb_cols, dstride, n, 0, 0, 0, nff + k_hpad, 0, n};
            p.dispatch_indirect(dev_.pipeline(std::string("xw") + (l.dn_fmt->kernel + 6), {}, 32),
                                {R(l.down), R(k.acth), R(dummy_), W(k.dn), R(l.down_scale), R(dummy_), R(groups)}, &pw, sizeof pw, k.xind.sub(16ull * 8, 12));
        }
        PcExpert pd{nff / l.dn_fmt->sb_cols, dstride, n, 0, 2u, U, nff, nff / 16, 0, 0};
        for (int c = 0; c < 3; c++)
            p.dispatch_indirect(dev_.pipeline(std::string(sizes[c]) + (l.dn_fmt->kernel + 6)),
                                {R(l.down), R(k.act), R(k.acts), W(k.dn), R(l.down_scale), R(dummy_), R(lists[c])}, &pd, sizeof pd,
                                k.xind.sub(64ull + 16ull * c, 12));
    } else {
        {
            // Each chosen expert's gate and up halves, with the activation applied in the kernel.
            const uint32_t rows = 2 * nff, stride = (rows + 63) / 64 * 64;
            PcExpert pe{n / l.gu_fmt->sb_cols, stride, rows, 0, 8u, U, n, n / 16, D.situ_beta, D.situ_linear_beta};
            std::string kernel = std::string("expertpair") + (l.gu_fmt->kernel + 6);
            p.dispatch(dev_.pipeline(kernel), {R(l.gate_up), R(k.hf.v), R(k.hf.s), W(k.act), R(l.gate_up_scale), R(dummy_), R(k.ids), W(k.acts)}, &pe,
                       sizeof pe, stride / 64, U, N);
        }
        {
            const uint32_t stride = (n + 63) / 64 * 64;
            PcExpert pe{nff / l.dn_fmt->sb_cols, stride, n, 0, 2u, U, nff, nff / 16};
            std::string kernel = std::string("expert") + (l.dn_fmt->kernel + 6);
            p.dispatch(dev_.pipeline(kernel), {R(l.down), R(k.act), R(k.acts), W(k.dn), R(l.down_scale), R(dummy_), R(k.ids)}, &pe, sizeof pe, stride / 64, U,
                       N);
        }
    }
    // The experts' weighted sum, its convolution and the residual, in one step.
    ink_conv(ctx, k.dn, k.x, n, l.ffn_conv, 2 * HK + n, nullptr, 1, &k.cur, true);
}

// One layer in cache slot `slot`. x: the stream (updated in place). blocks: the inputs of the
// blocks so far. messages: of a later loop pass, four vectors per token.
// A batch of more than 128 tokens goes to the card in four parts: a submission that runs for
// two seconds is taken for a hang, and a pass of 2,048 tokens takes most of one (batch_limit
// counts on the parts).
void GpuModel::ink_layer(InkPass &ctx, int slot, int ip, std::vector<Buffer> &blocks, const Buffer &block_store, const Buffer *messages) {
    Ink &k = *ink_;
    if (ctx.N > 128 && ctx.n_recorded > 0 && ctx.n_recorded % ((k.d.n_slots() + 3) / 4) == 0) ctx.p.split();
    ctx.n_recorded++;
    ctx.slot = slot;
    ctx.ip = ip;
    ctx.l = &k.layers[ip];
    ctx.sl = &k.slots[slot];
    ctx.blocks = &blocks;
    ctx.block_store = &block_store;
    ctx.messages = messages;
    ink_attention(ctx);
    ink_experts(ctx);
}

// The forward pass of an Inkling model for N tokens: the layers before the loop, the loop's
// passes (each layer of a later pass in a cache slot of its own, steered by messages mixed
// from the pass before), the layers after it, and the logits.
void GpuModel::record_inkling(Program &p, uint32_t N, bool all_logits, uint32_t attn_subs) {
    // The columns of this model's matrix products are not split over workgroups as the other
    // model's are (GFX_INK_SEG=1 does it): each product alone is twice as fast for it (a batch's
    // attention projections 42 us instead of 98, a single token's 8 instead of 16), but the
    // five of a layer run side by side as they are, and adding the parts up is a step that the
    // next one waits for. In a whole pass it was 1% slower (1,413 against 1,430 tok/s).
    seg_ = env(Env::INK_SEG) != nullptr;
    Ink &k = *ink_;
    const InklingDesc &D = k.d;
    const uint32_t n = D.n_embd, hd = D.head_dim, nh = D.n_head, nkv = D.n_head_kv, nr = D.n_rel, nc = D.n_conv, B = batch_cap_;
    const uint32_t HQ = nh * hd, HK = nkv * hd, G = nh / nkv, ne = D.n_expert, U = D.n_expert_used, nff = D.n_ff, rank = D.gate_rank;
    const uint64_t vec = 4ull * B * n;   // bytes of one activation of every token
    const bool halves = wmma_ && !wmma_ok_.empty() && N >= wmma_min_;
    const uint64_t n16 = (N + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile;
    // The window layers' attention of a batch on the matrix instructions (half-precision cache):
    // its sub-batches of queries as the kernels read them (first query, queries, places per
    // score row, floats per query of partial sums).
    const bool full_w = halves && attn_wmma_ && attn_subs > 0 && k.qh.valid();   // the layers that attend to everything
    const bool attn_w = halves && !kv8_ && k.qh.valid() && hd % 64 == 0 && G <= 6 && k.ring % 32 == 0 && k.ring <= 4096 && (uint32_t)D.window + 64 <= k.ring &&
                        D.window <= 4032 && !env(Env::INK_NO_ATTN_WMMA);
    Buffer rsub = dummy_;
    if (attn_w) {
        std::vector<uint32_t> subs;
        for (uint32_t q0 = 0; q0 < N; q0 += q_batch_)
            for (uint32_t v : {q0, std::min<uint32_t>(q_batch_, N - q0), k.ring, part_stride_}) subs.push_back(v);
        rsub = dev_.alloc(subs.size() * 4);
        dev_.upload(rsub, subs.data(), subs.size() * 4);
        k.rsubs.push_back(rsub);
    }

    if (n > 4096 || rank > 64 || ne > 256)
        throw std::runtime_error(
            "this Inkling model is larger than the controller and routing kernels are written for (width 4096, gate rank 64, 256 experts)");
    const Pipeline *p_norm = dev_.pipeline("norm"), *p_mv32 = dev_.pipeline("matvec_f32"), *p_mix = dev_.pipeline("ink_mix"), *p_ctl = dev_.pipeline("ink_ctl"),
                   *p_conv = dev_.pipeline(N == 1 ? "ink_conv_seq" : "ink_conv"), *p_route = dev_.pipeline("ink_route");
    const Pipeline *p_prep = dev_.pipeline(kv8_ ? "ink_prep_kv8" : "ink_prep", {hd});
    const Pipeline *p_score = dev_.pipeline(kv8_ ? "ink_score_kv8" : "ink_score", {G}), *p_wscore = dev_.pipeline(kv8_ ? "ink_wscore_kv8" : "ink_wscore", {G});
    const Pipeline *p_soft = dev_.pipeline("ink_soft"), *p_wsoft = dev_.pipeline("ink_wsoft");
    const uint32_t vwords = kv8_ ? hd / 4 : hd / 2;
    const Pipeline *p_vsum = dev_.pipeline(kv8_ ? "attn_vsum_kv8" : "attn_vsum", {vwords, G}),
                   *p_wvsum = dev_.pipeline(std::string(N == 1 ? "ink_wvsum1" : "ink_wvsum") + (kv8_ ? "_kv8" : ""),
                                            {vwords, G});   // a single query: the weights through the scalar path (see attn_vsum.comp)
    const Pipeline *p_combine = dev_.pipeline("attn_combine", {hd});

    InkPass ctx{p,
                N,
                all_logits,
                attn_subs,
                {n, hd, nh, nkv, nr, nc, B, HQ, HK, G, ne, U, nff, rank},
                vec,
                halves,
                n16,
                full_w,
                attn_w,
                rsub,
                {p_norm, p_mv32, p_mix, p_ctl, p_conv, p_route, p_prep, p_score, p_wscore, p_soft, p_wsoft, p_vsum, p_wvsum, p_combine}};

    p.copy(embd_.sub(0, 4ull * N * n), k.xraw.sub(0, 4ull * N * n));
    {
        PcNorm pc{n, 0u, D.norm_eps};
        p.dispatch(p_norm, {R(k.xraw), R(dummy_), R(k.tok_norm), R(dummy_), W(k.x), W(dummy_)}, &pc, sizeof pc, N);
    }
    std::vector<Buffer> blocks;
    const int start = D.loop_start, end = D.loop_end;
    // Where the input of each block is kept: block b of the layers, with two copies for the
    // blocks inside the loop, which the next pass still reads while this one writes its own.
    auto store = [&](int ip, int pass) -> const Buffer & {
        const int b = ip / D.block, first_loop_block = start / D.block;
        if (D.loop_count > 1 && ip >= start && ip < end && b > first_loop_block) return pass % 2 ? k.blk[4] : k.blk[2];
        return k.blk[std::min(b, 3)];
    };
    if (D.loop_count <= 1) {
        if (D.n_layer / D.block > 4) throw std::runtime_error("internal: more residual blocks than this engine keeps");
        for (int il = 0; il < D.n_layer; il++) ink_layer(ctx, il, il, blocks, k.blk[il / D.block], nullptr);
    } else {
        if (start != D.block || end != 3 * D.block || D.n_layer != 4 * D.block)
            throw std::runtime_error("this loop layout is not supported on the GPU path yet");
        for (int il = 0; il < start; il++) ink_layer(ctx, il, il, blocks, k.blk[0], nullptr);
        // Every pass starts from the output of the layers before the loop, which is also the
        // input of the loop's first block (kept in blk[1]).
        std::vector<Buffer> before = blocks;
        for (int pass = 0; pass < D.loop_count; pass++) {
            std::vector<Buffer> bank;
            if (pass > 0) {
                bank.push_back(store(start + D.block, pass - 1));   // the previous pass's blocks after its first
                bank.push_back(k.pass_out[(pass - 1) % 2]);   // and its output
                p.copy(k.blk[1].sub(0, 4ull * N * n), k.x.sub(0, 4ull * N * n));
                blocks = before;
            }
            for (int ip = start; ip < end; ip++) {
                if (pass == 0) {
                    ink_layer(ctx, ip, ip, blocks, store(ip, pass), nullptr);
                    continue;
                }
                const int slot = D.n_layer + (pass - 1) * (end - start) + (ip - start);
                ink_mix(ctx, bank, k.layers[ip].msg_query, 4, k.msg, nullptr, nullptr);
                ink_layer(ctx, slot, ip, blocks, store(ip, pass), &k.msg);
            }
            if (pass + 1 < D.loop_count) p.copy(k.x.sub(0, 4ull * N * n), k.pass_out[pass % 2].sub(0, 4ull * N * n));
        }
        for (int il = end; il < D.n_layer; il++) ink_layer(ctx, il, il, blocks, k.blk[3], nullptr);
    }
    // Output: mix the streams once more; only the last token's logits are needed.
    std::vector<Buffer> states = blocks;
    states.push_back(k.x);
    ink_mix(ctx, states, k.output_query, 1, k.f, nullptr, nullptr);
    if (all_logits) {
        // A guess (eval_guess): the logits after every token, one read of the output projection for all of them.
        PcNorm pc{n, 4u, D.norm_eps};
        p.dispatch(p_norm, {R(k.f), R(dummy_), R(k.output_norm), R(dummy_), W(k.hf.v), W(k.hf.s)}, &pc, sizeof pc, N);
        ink_half(ctx, k.hf);   // a guess of wmma_min_ tokens or more takes the matrix instructions here too
        matmul(p, k.output, k.hf, logits_all_, N);
        flush_sums(p);
        p.copy(logits_all_.sub(0, 4ull * N * k.output.n_out), logits_all_host_.sub(0, 4ull * N * k.output.n_out));
        seg_ = false;
        return;
    }
    {
        PcNorm pc{n, 4u, D.norm_eps};
        p.dispatch(p_norm, {R(k.f.sub(4ull * (N - 1) * n, 4ull * n)), R(dummy_), R(k.output_norm), R(dummy_), W(k.h_last.v), W(k.h_last.s)}, &pc, sizeof pc, 1);
    }
    matmul(p, k.output, k.h_last, k.logits, 1);
    flush_sums(p);
    p.copy(k.logits, logits_host_);
    seg_ = false;
}

}   // namespace gfx
