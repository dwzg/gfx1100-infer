// GPU engine: a DFlash2 drafter beside the model (core/dflash.h says what it computes).
//
// Every pass of the model also feeds the drafter: the residual stream before a few layers goes
// through one projection, and each of the drafter's layers makes a key and a value of it. These
// caches have the model's sliding window, so they are more layers of the window layers' pool
// (gpu_cache.cpp), and what holds there for branches, for going back and for saved contexts holds
// for them. A guess that was wrong needs no repair: its rows are written again by the pass that
// takes those positions. draft_tokens() then is one small pass over a block: the token chosen last
// and masks after it. Its result, 16 candidates a position, is weighed on the host (dflash_walk),
// whose tables are 200 MB that would be read a few rows at a time.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "core/env.h"
#include "core/quant.h"
#include "gpu_internal.h"
#include "gpu_model.h"

namespace gfx {

struct GpuModel::Df {
    struct Layer {
        Buffer attn_norm, ffn_norm, qk_norm, attn_base, ffn_base;
        Matrix wq, wk, wv, wo, attn_proj, ffn_proj, gu, down;
    };
    DflashDesc d;
    std::vector<Layer> layers;
    Matrix fc, hidden;
    Buffer fc_norm, out_norm;
    // of a pass of the model
    Vec rows, g;
    Buffer k, v;
    // of a block: of B tokens, or the first few of them (draft_tokens)
    uint32_t B = 0, B_short = 0, pieces = 0;
    bool held = false;   // the last guess was right to its end
    Buffer embd, ctl, x, a, r, q, qfull, kraw, vraw, qh, kb, vb, part, dyn, gu, logits, keys, blk, val, gate, host;
    Vec h, hc, mix, act;
    std::unique_ptr<Program> pass, pass_short;
};

void GpuModel::df_clear() {
    if (!df_) return;
    df_->pass.reset();
    df_->pass_short.reset();
}

bool GpuModel::has_drafter() const { return df_ != nullptr; }
uint32_t GpuModel::window_heads(size_t cache) const { return (int)cache < n_window_layers() ? (uint32_t)d_.n_head_kv : (uint32_t)df_->d.n_head_kv; }
int GpuModel::df_layers() const { return df_ ? df_->d.n_layer : 0; }

// The bytes a position takes in the window layers' pool: the model's own, and the drafter's.
uint64_t GpuModel::window_bytes_per_pos() const {
    return 8ull * d_.n_head_kv * kv_words_ * n_window_layers() + (df_ ? 8ull * df_->d.n_head_kv * kv_words_ * df_->d.n_layer : 0);
}

void GpuModel::df_load(const DflashDesc &d) {
    if (kv8_) throw std::runtime_error("a drafter needs the half-precision cache (no --kv8)");
    if (!fuse_ || !window_ || (int)window_ != d.window || d.head_dim != d_.head_dim || d.head_dim != 128 || d.rope_base != d_.rope_base ||
        d_.rope_dim != d_.head_dim)
        throw std::runtime_error(
            "this model and drafter do not fit together (sliding window, head size or rotation), or the device has no matrix instructions");
    if (d.group != 16 || d.n_ff % 16 || d.n_embd > 8192) throw std::runtime_error("the drafter's sizes have no kernel");
    df_ = std::make_shared<Df>();
    const bool half_native = half_native_;
    half_native_ = true;   // its half-precision matrices in the layout that has fast kernels
    Df &f = *df_;
    f.d = d;
    f.fc = load_matrix(d.fc);
    f.fc_norm = load_vector(d.fc_norm);
    f.out_norm = load_vector(d.out_norm);
    f.hidden = load_matrix(d.sel_hidden);
    for (const DflashLayer &l : d.layers) {
        Df::Layer o;
        o.attn_norm = load_vector(l.attn_norm);
        o.ffn_norm = load_vector(l.ffn_norm);
        o.attn_base = load_vector(l.attn_base);
        o.ffn_base = load_vector(l.ffn_base);
        o.qk_norm = load_qk_norm(l.q_norm, l.k_norm);
        o.wq = load_matrix(l.wq);
        o.wk = load_matrix(l.wk);
        o.wv = load_matrix(l.wv);
        o.wo = load_matrix(l.wo);
        o.attn_proj = load_matrix(l.attn_proj);
        o.ffn_proj = load_matrix(l.ffn_proj);
        o.gu = load_pair(l.gate, l.up);
        if (o.gu.chunks.empty()) throw std::runtime_error("the drafter's feed-forward weights are in a format without a paired kernel");
        o.down = load_matrix(l.down);
        f.layers.push_back(std::move(o));
    }
    half_native_ = half_native;
    const uint64_t n = d.n_embd, hd = d.head_dim, kv = d.n_head_kv * hd, qn = d.n_head * hd, row = n * d.taps.size(), cap = batch_cap_;
    // Up to wmma_min_ - 1 tokens go through the portable kernels, more through the half-precision copy.
    f.rows.v = scratch((uint64_t)wmma_min_ * row);
    f.rows.s = scratch((uint64_t)wmma_min_ * row / 16);
    f.rows.h = dev_.alloc(2 * cap * (row + k_hpad));
    dev_.fill_zero(f.rows.h);
    f.g = scratch_vec(cap * n);
    f.k = scratch(cap * kv);
    f.v = scratch(cap * kv);

    f.B = (uint32_t)std::min({d.block, k_guess_max, (int)k_wmma_min_tokens - 1});
    f.B_short = std::min(f.B, k_draft_short);
    if (const char *e = env(Env::DRAFT_BLOCK)) f.B_short = (uint32_t)std::min((int)f.B, std::max(2, atoi(e)));   // tuning aid
    const uint64_t B = f.B;
    f.pieces = ((uint32_t)d.window + 30) / 32 + 2;   // the window from any position on, and the block's own
    const uint64_t K = d.top_k;
    f.embd = dev_.alloc_host(4 * B * n);
    f.ctl = dev_.alloc_host(k_ctl_header + 4 * B * hd);
    for (Buffer *b : {&f.x, &f.a, &f.r}) *b = scratch(B * n);
    f.q = scratch(B * qn);
    f.qfull = scratch(B * qn);
    f.qh = scratch(B * qn / 2);
    f.kraw = scratch(B * kv);
    f.vraw = scratch(B * kv);
    f.kb = scratch(64 * kv / 2);
    f.vb = scratch(64 * kv / 2);
    f.part = dev_.alloc(16 * 33 * B * d.n_head * f.pieces);
    f.dyn = scratch(B * 2 * DflashDesc::k_taps * d.n_groups());
    f.gu = scratch(B * 2 * d.n_ff);
    f.h = scratch_vec(B * n);
    f.hc = scratch_vec(B * n);
    f.mix = scratch_vec(B * qn);
    f.act = scratch_vec(B * d.n_ff);
    f.logits = dev_.alloc(4 * B * d_.n_vocab);
    f.keys = dev_.alloc(4 * B * ((d_.n_vocab + 63) / 64));
    f.blk = dev_.alloc(4 * B * (K + 1));
    f.val = dev_.alloc(4 * B * K * 64);
    f.gate = scratch(B * d.rank);
    f.host = dev_.alloc_host(f.blk.size + f.val.size + f.gate.size);
}

// In a pass of the model, before layer `il`'s attention: the residual stream is complete in act_.x.
void GpuModel::df_tap(Pass &pass, int il) {
    if (!df_) return;
    const std::vector<int> &taps = df_->d.taps;
    const auto at = std::find(taps.begin(), taps.end(), il);
    if (at == taps.end()) return;
    if (pass.N >= wmma_min_ && !use_wmma(df_->fc, pass.N))
        throw std::runtime_error("the drafter's weights are in a format the matrix instructions do not cover here");
    pass.p.label("drafter");
    const uint32_t pc[4] = {(uint32_t)d_.n_embd, (uint32_t)taps.size(), (uint32_t)(at - taps.begin()), use_wmma(df_->fc, pass.N) ? 1u : 0u};
    pass.p.dispatch(dev_.pipeline("df_rows"), {R(act_.x), W(pc[3] ? dummy_ : df_->rows.v), W(pc[3] ? dummy_ : df_->rows.s), W(pc[3] ? df_->rows.h : dummy_)},
                    pc, sizeof pc, (pc[0] / 16 + 63) / 64, pass.N);
}

// After the model's layers: the drafter's keys and values of the pass's tokens.
void GpuModel::df_inject(Pass &pass) {
    if (!df_) return;
    Df &f = *df_;
    Program &p = pass.p;
    p.label("drafter");
    matmul(p, f.fc, f.rows, act_.a, pass.N);
    flush_sums(p);
    if (!record_norm(pass, act_.a, Buffer{}, f.fc_norm, Buffer{}, f.g, d_.n_embd, pass.N, pass.halves, f.d.eps) && pass.halves)
        to_half(p, f.g, d_.n_embd, pass.n16);
    for (int il = 0; il < f.d.n_layer; il++) {
        matmul(p, f.layers[il].wk, f.g, f.k, pass.N);
        matmul(p, f.layers[il].wv, f.g, f.v, pass.N);
        flush_sums(p);
        const auto &c = wcaches_[n_window_layers() + il];
        PcAttnPrep pp{
            (uint32_t)f.d.head_dim, 0, (uint32_t)f.d.n_head_kv, (uint32_t)f.d.head_dim, (uint32_t)f.d.head_dim, 1u | 4u, f.d.eps, wstride_, page_shift_};
        p.dispatch(dev_.pipeline("attn_prep", {(uint32_t)f.d.head_dim, key_shift_}),
                   {R(dummy_), R(f.k), R(f.v), R(f.layers[il].qk_norm), R(ctlw_), W(dummy_), W(dummy_), W(c.first), W(c.second), R(ptw_)}, &pp, sizeof pp,
                   (uint32_t)f.d.n_head_kv, pass.N);
    }
}

// The pass over a block of B tokens, recorded once: what depends on the position is in ctl and the page table.
std::unique_ptr<Program> GpuModel::df_record(uint32_t B) {
    Df &f = *df_;
    const uint32_t n = (uint32_t)d_.n_embd, hd = (uint32_t)f.d.head_dim, nh = (uint32_t)f.d.n_head, nkv = (uint32_t)f.d.n_head_kv;
    auto prog = std::make_unique<Program>(dev_);
    Program &p = *prog;
    Pass pass{p, B, false, 0, false, B};
    seg_ = !env(Env::NO_SEG);
    watch_sums(p);
    p.copy(f.embd.sub(0, 4ull * B * n), f.x.sub(0, 4ull * B * n));
    auto conv = [&](const Buffer &x, const Buffer &base, const Buffer &y, const Buffer &s, uint32_t side) {
        flush_sums(p);
        const uint32_t pc[2] = {n, side};
        p.dispatch(dev_.pipeline("df_conv"), {R(x), R(f.dyn), R(base), W(y), W(s)}, pc, sizeof pc, (n / 16 + 63) / 64, B);
    };
    Buffer add;   // what the layer before left for the residual
    for (int il = 0; il < f.d.n_layer; il++) {
        const Df::Layer &l = f.layers[il];
        p.label("draft.attn");
        record_norm(pass, f.x, add, l.attn_norm, Buffer{}, f.h, n, B, false, f.d.eps);
        matmul(p, l.attn_proj, f.h, f.dyn, B);
        conv(f.h.v, l.attn_base, f.hc.v, f.hc.s, 0);
        matmul(p, l.wq, f.hc, f.qfull, B);
        matmul(p, l.wk, f.hc, f.kraw, B);
        matmul(p, l.wv, f.hc, f.vraw, B);
        flush_sums(p);
        PcAttnPrep pp{hd, nh, nkv, hd, hd, 1u | 4u, f.d.eps, 64, page_shift_};
        p.dispatch(dev_.pipeline("attn_prep_h", {hd, key_shift_}),
                   {R(f.qfull), R(f.kraw), R(f.vraw), R(l.qk_norm), R(f.ctl), W(f.q), W(dummy_), W(f.kb), W(f.vb), R(dummy_), W(f.qh)}, &pp, sizeof pp, nh, B);
        const auto &c = wcaches_[n_window_layers() + il];
        struct {
            uint32_t n, nh, nkv, stride, page_shift, window;
            float scale;
        } pa{B, nh, nkv, wstride_, page_shift_, (uint32_t)f.d.window, 1.0f / std::sqrt((float)hd)};
        p.dispatch(dev_.pipeline("df_attn", {}, 32), {R(f.qh), R(c.first), R(c.second), R(ptw_), R(f.ctl), R(f.kb), R(f.vb), W(f.part)}, &pa, sizeof pa,
                   f.pieces, nh);
        const uint32_t pj[2] = {nh, f.pieces};
        p.dispatch(dev_.pipeline("df_join"), {R(f.part), W(f.mix.v), W(f.mix.s)}, pj, sizeof pj, nh, B);
        matmul(p, l.wo, f.mix, f.a, B);
        conv(f.a, l.attn_base, f.r, f.hc.s, 1);

        p.label("draft.ffn");
        record_norm(pass, f.x, f.r, l.ffn_norm, Buffer{}, f.h, n, B, false, f.d.eps);
        matmul(p, l.ffn_proj, f.h, f.dyn, B);
        conv(f.h.v, l.ffn_base, f.hc.v, f.hc.s, 0);
        matmul(p, l.gu, f.hc, f.gu, B);
        const Parts pg = take_parts(f.gu);
        struct {
            uint32_t n, flags, g_segs, g_stride, u_segs, u_stride, row;
        } pc{B * (uint32_t)f.d.n_ff, 1, pg.segs, pg.stride, 1, 0, (uint32_t)f.d.n_ff};
        p.dispatch(dev_.pipeline("act_pair"), {R(pg.buf), R(dummy_), W(f.act.v), W(f.act.s), W(dummy_)}, &pc, sizeof pc, (pc.n / 16 + 63) / 64);
        matmul(p, l.down, f.act, f.a, B);
        conv(f.a, l.ffn_base, f.r, f.hc.s, 1);
        add = f.r;
    }
    p.label("draft.output");
    record_norm(pass, f.x, add, f.out_norm, Buffer{}, f.h, n, B, false, f.d.eps);
    // The masks' rows only.
    const uint32_t M = B - 1, nv = (uint32_t)d_.n_vocab, nb = (nv + 63) / 64, K = (uint32_t)f.d.top_k;
    const Vec last{f.h.v.sub(4ull * n, 4ull * n * M), f.h.s.sub(n / 4, (uint64_t)n / 4 * M), Buffer{}, 0};
    matmul(p, output_, last, f.logits, M);
    matmul(p, f.hidden, last, f.gate, M);
    flush_sums(p);
    if (env(Env::DRAFT_CAP)) record_logit_cap(p, f.logits, (uint64_t)M * nv);
    const uint32_t pb[3] = {nv, nv, nb}, pp[2] = {nb, K}, pt[3] = {nv, nv, K};
    p.dispatch(dev_.pipeline("logit_bmax"), {R(f.logits), W(f.keys)}, pb, sizeof pb, (nb + 15) / 16, M);
    p.dispatch(dev_.pipeline("logit_pick"), {R(f.keys), W(f.blk)}, pp, sizeof pp, M);
    p.dispatch(dev_.pipeline("logit_take"), {R(f.logits), R(f.blk), W(f.val)}, pt, sizeof pt, K, M);
    p.copy(f.blk, f.host.sub(0, f.blk.size));
    p.copy(f.val, f.host.sub(f.blk.size, f.val.size));
    p.copy(f.gate, f.host.sub(f.blk.size + f.val.size, f.gate.size));
    p.finish();
    seg_ = false;
    p.before_step = nullptr;
    return prog;
}

std::vector<float> GpuModel::draft_rows(int n) {
    std::vector<float> v((size_t)n * d_.n_embd * df_->d.taps.size());
    if (n >= (int)wmma_min_) throw std::runtime_error("internal: the rows of a long pass are in half precision");
    dev_.download(df_->rows.v, v.data(), v.size() * 4);
    return v;
}

DflashLattice GpuModel::draft_lattice(int32_t first, bool brief) {
    if (!df_) throw std::runtime_error("internal: no drafter");
    Df &f = *df_;
    const Seq &s = seqs_[active_];
    const uint32_t n = (uint32_t)s.len, B = brief ? f.B_short : f.B, hd = (uint32_t)f.d.head_dim;
    if (first < 0 || first >= d_.n_vocab) throw std::runtime_error("token id out of range");
    std::unique_ptr<Program> &pass = brief ? f.pass_short : f.pass;
    if (!pass) pass = df_record(B);
    const TypeInfo *ti = type_info(d_.tok_embd->type);
    const uint64_t row = (uint64_t)(d_.n_embd / ti->block_elems) * ti->block_bytes;
    float *e = (float *)f.embd.mapped;
    for (uint32_t t = 0; t < std::min(B, 2u); t++)
        if (!dequantize(d_.tok_embd->type, d_.tok_embd->data + (uint64_t)(t ? f.d.mask : first) * row, e + (size_t)t * d_.n_embd, d_.n_embd))
            throw std::runtime_error("no decoder for the embedding table");
    for (uint32_t t = 2; t < B; t++) memcpy(e + (size_t)t * d_.n_embd, e + d_.n_embd, 4ull * d_.n_embd);
    // The window's first page as the page table's first entry, as a pass of the model has it (prep_batch).
    const uint32_t base = win_lo(n), rel = n - base, lo = n + 1 > window_ ? n + 1 - window_ - base : 0;
    uint32_t *ctl = (uint32_t *)f.ctl.mapped, *pt = (uint32_t *)ptw_.mapped;
    ctl[0] = 0;
    ctl[1] = rel;
    ctl[2] = lo / 32 * 32;
    for (size_t pi = base / page_; pi < s.wpages.size(); pi++) pt[pi - base / page_] = (uint32_t)std::max(0, s.wpages[pi]);
    float *rot = (float *)((char *)f.ctl.mapped + k_ctl_header);
    for (uint32_t t = 0; t < B; t++)
        for (uint32_t i = 0; i < hd / 2; i++) {
            const double th = (double)(n + t) * std::pow((double)f.d.rope_base, -2.0 * i / hd);
            rot[(size_t)t * hd + 2 * i] = (float)std::cos(th);
            rot[(size_t)t * hd + 2 * i + 1] = (float)std::sin(th);
        }
    pass->run();
    DflashLattice l;
    l.n = (int)B - 1;
    const int K = f.d.top_k;
    const uint32_t *blk = (const uint32_t *)f.host.mapped;
    const float *val = (const float *)((const char *)f.host.mapped + f.blk.size),
                *gate = (const float *)((const char *)f.host.mapped + f.blk.size + f.val.size);
    l.gate.assign(gate, gate + (size_t)l.n * f.d.rank);
    std::vector<std::pair<float, int32_t>> c;
    for (int t = 0; t < l.n; t++) {
        // The K largest are in the K blocks with the largest maxima.
        c.clear();
        const uint32_t *b = blk + (size_t)t * (K + 1);
        for (uint32_t i = 0; i < b[0]; i++)
            for (int j = 0; j < 64; j++)
                if ((int)b[1 + i] * 64 + j < d_.n_vocab) c.emplace_back(-val[((size_t)t * K + i) * 64 + j], (int32_t)b[1 + i] * 64 + j);
        std::partial_sort(c.begin(), c.begin() + K, c.end());
        for (int i = 0; i < K; i++) {
            l.ids.push_back(c[i].second);
            l.logit.push_back(-c[i].first);
        }
    }
    return l;
}

// The guess, and how much of it is worth checking. A pass over m tokens takes the longer the more
// they are (k_pass_ms: Muse Glimmer 1.5 on a 7900 XTX), and the i-th token of a guess is kept with
// the probability that it and all before it are right. Of the lengths, the one with the most
// tokens kept per time. A block of eight tokens takes little more than half the time of the whole one and its
// guesses are hardly worse, so the whole one is for text whose guesses hold to their end.
int GpuModel::draft_tokens(int32_t first, int32_t *out, int max) {
    static constexpr float k_pass_ms[17] = {0, 18.3f, 19.1f, 19.8f, 20.5f, 21.9f, 23.3f, 24.6f, 25.7f, 49, 49, 49, 49, 49, 49, 49, 49};
    const bool brief = !df_->held && df_->B_short < df_->B;
    const float draft_ms = brief ? 4.1f : 7.6f;
    const std::vector<DflashGuess> g = dflash_walk(df_->d, draft_lattice(first, brief), first);
    max = std::min({max, (int)g.size(), guess_max() - 1});
    if (env(Env::DRAFT_LOG)) {
        fprintf(stderr, "[draft");
        for (const DflashGuess &x : g) fprintf(stderr, " %d:%.3f", x.token, x.p);
        fprintf(stderr, "]\n");
    }
    for (int i = 0; i < max; i++) out[i] = g[i].token;
    if (const char *e = env(Env::DRAFT_LEN)) return std::min(max, atoi(e));   // testing aid: always so many
    float p = 1, kept = 1, best = 1 / (draft_ms + k_pass_ms[1]);
    int n = 0;
    for (int i = 0; i < max; i++) {
        p *= g[i].p;
        kept += p;
        const float rate = kept / (draft_ms + k_pass_ms[i + 2]);
        if (rate > best) {
            best = rate;
            n = i + 1;
        }
    }
    return n;
}

void GpuModel::draft_result(int right, int checked) { df_->held = right == checked && checked + 1 >= (int)df_->B_short; }

}  // namespace gfx
