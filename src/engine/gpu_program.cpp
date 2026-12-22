// GPU engine: recording the forward pass of the Qwen-style and Llama-style models.
#include "gpu_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "core/env.h"
#include "core/quant.h"
#include "gpu_internal.h"
#include "pack.h"

namespace gfx {

// The forward pass for N tokens at consecutive positions, recorded once per N and resubmitted.
// Everything position dependent (first position, rotation tables, dispatch sizes of the
// position-parallel attention kernels) is read from host buffers at submission time.
Program &GpuModel::program(int n_tokens, bool all_logits, uint32_t attn_subs, bool no_logits, bool dense, bool wide, int far) {
    if (ink_) no_logits = false;
    auto &slot = programs_[n_tokens + (wide ? k_wide : 0) + far * k_far + (dense ? k_dense : 0) + (all_logits ? k_all_logits : 0) +
                           (no_logits ? k_no_logits : 0) + (top_active() && !no_logits ? k_top : 0) + (int64_t)attn_subs * k_attn_subs];
    if (slot) return *slot;
    if (ink_ || q4_ || nm_) {
        slot = std::make_unique<Program>(dev_);
        if (ink_) record_inkling(*slot, (uint32_t)n_tokens, all_logits, attn_subs);
        else if (nm_) record_nemo(*slot, (uint32_t)n_tokens, all_logits, attn_subs, no_logits, dense, far);
        else record_qwen4(*slot, (uint32_t)n_tokens, all_logits, attn_subs, no_logits, dense, wide, far);
        slot->finish();
        return *slot;
    }
    // Qwen-style and Llama-style models: one layer after the other, each a delta-net or an
    // attention part followed by the feed-forward part.
    slot = std::make_unique<Program>(dev_);
    const uint32_t N = (uint32_t)n_tokens;
    const int n = d_.n_embd;
    // Inputs of the matrix-instruction kernels: half-precision copies, for whole tiles of tokens.
    Pass pass{*slot, N, all_logits, attn_subs, wmma_ && !wmma_ok_.empty() && N >= wmma_min_, (N + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile};
    Program &p = pass.p;
    Act &a = act_;
    seg_ = !env(Env::NO_SEG);
    watch_sums(p);
    p.copy(embd_.sub(0, 4ull * N * n), a.x.sub(0, 4ull * N * n));
    if (d_.embd_norm) {
        // Muse Glimmer: the embedding is normalised first (a norm without weight)
        p.label("norm");
        record_norm(pass, a.x, Buffer{}, ones_, Buffer{}, a.h, n, N);
        p.copy(a.h.v.sub(0, 4ull * N * n), a.x.sub(0, 4ull * N * n));
    }
    for (int il = 0; il < d_.n_layer; il++) {
        Layer &l = layers_[il];
        p.label("norm");
        if (!record_norm(pass, a.x, il > 0 ? part_out() : Buffer{}, l.attn_norm, Buffer{}, a.h, n, N, pass.halves) && pass.halves) to_half(p, a.h, n, pass.n16);
        df_tap(pass, il);
        if (l.recurrent) record_delta_net(pass, l);
        else record_attention(pass, l);
        if (l.attn_post.valid()) record_post_norm(pass, l.attn_post);
        record_ffn(pass, l);
        if (l.ffn_post.valid()) record_post_norm(pass, l.ffn_post);
    }
    record_output(pass, no_logits);
    df_inject(pass);
    p.finish();
    seg_ = false;
    p.before_step = nullptr;
    return p;
}

// Normalise `groups` spans of `len` elements into y, with its 16-element block sums. Returns
// whether it also wrote y in half precision (asked for with `half`).
bool GpuModel::record_norm(Pass &pass, const Buffer &xin, const Buffer &add, const Buffer &w, const Buffer &gt, const Vec &y, uint32_t len, uint32_t groups,
                           bool half, float eps) {
    Program &p = pass.p;
    if (eps < 0) eps = d_.norm_eps;
    if (len % 16 == 0 && len <= 8192 && !gt.valid() && !env(Env::NORM_OLD)) {
        // A product still waiting for its partial results to be summed is summed by the norm itself.
        half = half && y.h.valid();
        struct {
            uint32_t n, segs, seg_stride;
            float eps;
            uint32_t flags, wgroups;
        } pc{len, add.valid() ? 1u : 0u, 0, eps, half ? 1u : 0u, 1};
        Buffer addend = add.valid() ? add : dummy_;
        for (size_t i = 0; i < sums_.size(); i++) {
            const PendingSum &ps = sums_[i];
            if (!add.valid() || ps.y.handle != add.handle || ps.y.offset != add.offset || ps.n != len * groups) continue;
            pc.segs = ps.segs;
            pc.seg_stride = ps.stride;
            addend = ps.part;
            sums_.erase(sums_.begin() + i);
            break;
        }
        flush_sums(p);
        p.dispatch(dev_.pipeline("norm2"), {W(xin), R(addend), R(w), W(y.v), W(y.s), W(half ? y.h : dummy_)}, &pc, sizeof pc, groups);
        return half;
    }
    flush_sums(p);
    PcNorm pc{len, (add.valid() ? 1u : 0u) | (gt.valid() ? 2u : 0u) | 4u, eps};
    p.dispatch(dev_.pipeline("norm"), {W(xin), R(add.valid() ? add : dummy_), R(w), R(gt.valid() ? gt : dummy_), W(y.v), W(y.s)}, &pc, sizeof pc, groups);
    return false;
}

// A part's result in act_.a normalised into act_.post (Muse Glimmer's norms after the attention
// and after the feed-forward part), which the next norm adds to the residual.
void GpuModel::record_post_norm(Pass &pass, const Buffer &w) {
    pass.p.label("norm");
    record_norm(pass, act_.a, Buffer{}, w, Buffer{}, act_.post, d_.n_embd, pass.N, false, d_.post_norm_eps);
}

// A gated delta-net layer: its four products, the convolution and normalisation of what they
// give, the state update with its read-out, and the output projection. Leaves the result in act_.a.
void GpuModel::record_delta_net(Pass &pass, Layer &l) {
    Program &p = pass.p;
    const uint32_t N = pass.N;
    Act &a = act_;
    const bool halves = pass.halves, all_logits = pass.all_logits;
    const uint64_t n16 = pass.n16;
    const int S = d_.dn_head_dim, HK = d_.dn_k_heads, HV = d_.dn_v_heads, C = d_.dn_conv_dim();
    const bool dn_reg = S == 128 && !env(Env::DN_OLD);   // the kernels that keep the state in registers
    if (dn_sigmoid_ && !dn_reg) throw std::runtime_error("this model's delta-net layers need the kernels for heads of 128 (and no GFX_DN_OLD)");
    // A guess (eval_guess): what this layer feeds its state update goes to buffers of its
    // own instead of the shared scratch, so the update can be done again for fewer tokens.
    const bool keep = all_logits && dn_reg && l.g_qkv.valid();
    const Buffer &b_mixed = keep ? l.g_mixed : a.mixed, &b_qkv = keep ? l.g_qkv : a.qkv, &b_alpha = keep ? l.g_alpha : a.alpha,
                 &b_beta = keep ? l.g_beta : a.beta;
    p.label("dn.qkv");
    matmul(p, l.wqkv, a.h, b_mixed, N);
    p.label("dn.z");
    matmul(p, l.wz, a.h, a.z, N);
    p.label("dn.beta/alpha");
    matmul(p, l.wbeta, a.h, b_beta, N);
    matmul(p, l.walpha, a.h, b_alpha, N);
    p.label("dn");
    // These kernels add up the partial results of the products above themselves, the two
    // gates' included (a few values each; a guess keeps them in buffers of its own, summed).
    const Parts pm = keep ? Parts{b_mixed, 1, 0} : take_parts(b_mixed), pz = dn_reg ? take_parts(a.z) : Parts{a.z, 1, 0};
    Parts pal{b_alpha, 1, 0}, pbe{b_beta, 1, 0};
    if (dn_reg && !keep && !env(Env::DN_GATE_PSUM)) {
        auto pending = [&](const Buffer &y) -> const PendingSum * {
            for (const PendingSum &ps : sums_)
                if (ps.y.handle == y.handle && ps.y.offset == y.offset) return &ps;
            return nullptr;
        };
        const PendingSum *sa = pending(b_alpha), *sb = pending(b_beta);
        if (sa && sb && sa->segs == sb->segs && sa->stride == sb->stride && sa->segs <= 256) {
            pal = take_parts(b_alpha);
            pbe = take_parts(b_beta);
        }
    }
    flush_sums(p);
    const bool fuse_hist = N == 1 && d_.dn_conv <= 8;
    PcDnPrep pp{(uint32_t)(2 * HK), (uint32_t)d_.dn_conv, d_.norm_eps, (uint32_t)C, pm.segs, pm.stride, fuse_hist ? 1u : 0u};
    p.dispatch(dev_.pipeline("dn_prep", {(uint32_t)S}), {R(pm.buf), fuse_hist ? W(l.hist) : R(l.hist), R(l.conv_w), W(b_qkv)}, &pp, sizeof pp, C / S, N);
    if (!fuse_hist) {
        PcDnHist ph{(uint32_t)C, (uint32_t)(d_.dn_conv - 1), N, pm.segs, pm.stride};
        p.dispatch(dev_.pipeline("dn_hist"), {R(pm.buf), W(l.hist)}, &ph, sizeof ph, (C + 63) / 64);
    }
    // State update, read-out, and the gated per-head norm of the read-out, in one step.
    if (dn_reg) {
        // The state stays in registers for the whole batch; the read-out's norm is a separate, parallel step.
        struct {
            uint32_t hk, n_tokens, hv_total, c_total, g_segs, g_stride;
        } ps{(uint32_t)HK, N, (uint32_t)HV, (uint32_t)C, pal.segs, pal.stride};
        p.dispatch(dev_.pipeline("dn_step"), {R(b_qkv), R(pal.buf), R(pbe.buf), R(l.dt), R(l.a), W(l.state), W(a.dn_o)}, &ps, sizeof ps, 4 * HV);
        struct {
            uint32_t hv_total;
            float eps;
            uint32_t segs, stride, flags;
        } pn{(uint32_t)HV, d_.norm_eps, pz.segs, pz.stride, (halves ? 1u : 0u) | (dn_sigmoid_ ? 2u : 0u)};
        p.dispatch(dev_.pipeline("dn_norm", {(uint32_t)S}), {R(a.dn_o), R(l.ssm_norm), R(pz.buf), W(a.dn_on.v), W(a.dn_on.s), W(halves ? a.dn_on.h : dummy_)},
                   &pn, sizeof pn, HV, N);
    } else {
        PcDnUpdate pu{(uint32_t)HK, (uint32_t)S, N, (uint32_t)HV, (uint32_t)C, d_.norm_eps};
        p.dispatch(dev_.pipeline("dn_update", {(uint32_t)S}),
                   {R(a.qkv), R(a.alpha), R(a.beta), R(l.dt), R(l.a), W(l.state), W(a.dn_on.v), R(l.ssm_norm), R(a.z), W(a.dn_on.s)}, &pu, sizeof pu, HV);
    }
    if (halves && !dn_reg) to_half(p, a.dn_on, HV * S, n16);
    p.label("dn.out");
    matmul(p, l.ssm_out, a.dn_on, a.a, N);
}

// An attention layer: query, key and value products, keys and values into the cache, scores,
// softmax and value sums for every query of the batch, and the output projection into act_.a.
void GpuModel::record_attention(Pass &pass, Layer &l) {
    Program &p = pass.p;
    const uint32_t N = pass.N;
    Act &a = act_;
    const bool halves = pass.halves;
    const uint64_t n16 = pass.n16;
    const int hd = d_.head_dim, nh = d_.n_head, nkv = d_.n_head_kv, qw = d_.q_has_gate ? 2 * hd : hd;
    const uint32_t G = (uint32_t)(nh / nkv);
    // One query: the kernels that read the caches in waves of 64 like the single-token matrix
    // kernels (0 of 15 runs deviated with them at 64; deep in a context a token is 0.5 ms faster).
    const uint32_t wq = N == 1 ? wave_single() : 0;
    // A sliding window (Muse Glimmer): a specialisation constant of each kernel, which then starts
    // at the window's first page (window.glsl). Positions count from the page where the batch's
    // first window starts (prep_batch), so the rows of scores are as short as the window.
    const uint32_t win = l.window;
    const Buffer &ind1 = win ? indw_ : ind_, &ind2 = win ? ind2w_ : ind2_, &ctl = win ? ctlw_ : ctl_, &pt = win ? ptw_ : pt_, &sub_b = win ? subw_ : sub_;
    const uint32_t kstride = win ? wstride_ : stride_, attn_subs = win ? pass.attn_subs >> 16 : pass.attn_subs & 0xFFFFu;   // (prep_batch)
    auto spec = [&](std::vector<uint32_t> s, uint32_t id, std::vector<uint32_t> extra = {}) {
        if (!win) return s;
        s.resize(id, 0u);
        s.push_back(win);
        s.insert(s.end(), extra.begin(), extra.end());
        return s;
    };
    const Pipeline *p_soft = dev_.pipeline("attn_soft", spec({}, 1, {page_}), wq);   // attn_soft_p below
    // A single query has kernels of its own, whose weights and query come through the scalar path.
    const std::string one = N == 1 && !env(Env::ATTN_OLD) ? "1" : "", k8 = kv8_ ? "_kv8" : "";
    // Qwen 4's sparse attention: scores and value sums only for the positions the indexer's
    // blocks cover, from a list per query, or on the matrix instructions per tile of 16 queries.
    const bool attn_w = attn_wmma_ && N >= wmma_min_, masked = l.masked && !pass.dense;
    const bool gather = attn_w && masked && gather_cap_ != 0 && !pass.wide, gather1 = !attn_w && masked && gather_cap1_ != 0;
    const std::string g1 = gather1 ? "_g" : "";
    // one query, with lists or without a mask: its scores in segments of the dimensions (score_parts_)
    const bool parts = score_parts_ > 1 && N == 1 && (gather1 || !masked);
    const Pipeline *p_score = parts ? dev_.pipeline("attn_score1" + g1 + "_p" + k8, spec({G, key_shift_, score_parts_}, 3), wq)
                                    : dev_.pipeline("attn_score" + one + g1 + k8, spec({G, key_shift_}, 3), wq);
    const Pipeline *p_vsum = dev_.pipeline("attn_vsum" + one + g1 + k8 + (!one.empty() && !kv8_ && vsum_heads1() < G ? "_32" : ""),
                                           {(uint32_t)(kv8_ ? hd / 4 : hd / 2), G, win, N == 1 ? vsum_heads1() : G}, wq);
    const Pipeline *p_combine = dev_.pipeline("attn_combine", spec({(uint32_t)hd}, 1));
    const Pipeline *p_prep = dev_.pipeline(kv8_ ? "attn_prep_kv8" : "attn_prep", {(uint32_t)hd, key_shift_});
    p.label("attn.q");
    if (pass.q_done == 0) matmul(p, l.wq, a.h, a.qfull, N);
    else matmul_groups(p, l.wq, a.h, a.qfull, pass.q_done, matmul_group_count(l.wq));   // the rest of a product begun beside earlier steps
    pass.q_done = 0;
    if (!pass.kv_done) {
        p.label("attn.k/v");
        matmul(p, l.wk, a.h, a.kraw, N);
        matmul(p, l.wv, a.h, a.vraw, N);
    }
    pass.kv_done = false;
    p.label("attn");
    flush_sums(p);
    if (fuse_) return record_attention_fused(pass, l);
    PcAttnPrep pp{(uint32_t)hd,
                  (uint32_t)nh,
                  (uint32_t)nkv,
                  (uint32_t)qw,
                  l.rope ? (uint32_t)d_.rope_dim : 0u,
                  (l.has_qk_norm ? 1u : 0u) | (d_.q_has_gate ? 2u : 0u) | (d_.rope_half_split ? 4u : 0u) | (attn_w && !env(Env::NO_ZERO_AHEAD) ? 8u : 0u),
                  d_.norm_eps,
                  kstride,
                  page_shift_};
    p.dispatch(p_prep, {R(a.qfull), R(a.kraw), R(a.vraw), R(l.has_qk_norm ? l.qk_norm : dummy_), R(ctl), W(a.q), W(a.gate), W(l.kc), W(l.vc), R(pt)}, &pp,
               sizeof pp, std::max(nh, nkv), N);
    // All keys and values of the batch are in the cache now; each query attends up to its own position.
    if (attn_w) {
        struct {
            uint32_t n, row;
        } pq{(uint32_t)(n16 * nh * hd), 0};
        p.dispatch(dev_.pipeline("to_f16"), {R(a.q), W(a.qh)}, &pq, sizeof pq, (pq.n / 2 + 63) / 64);
    }
    // The lists' lengths are known on the card only, so the division into sub-batches is made
    // there too, for as many as the host counted for rows of whole length.
    const uint32_t n_subs = attn_subs ? attn_subs : (N + k_attn_tile - 1) / k_attn_tile;
    const Buffer &subs = gather ? gather_sub_ : sub_b, &inds = gather ? gather_ind_ : ind2_;
    if (gather || (gather1 && !pass.lists)) {
        struct {
            uint32_t n, per, kp, sel_stride, ucap;
        } pu{N, gather ? k_attn_tile : 1, mask_kpool_, mask_stride_, gather ? gather_cap_ : gather_cap1_};
        p.dispatch(dev_.pipeline("q4_idx_union"), {R(ctl), R(mask_sel_), W(gather_list_), W(gather_cnt_)}, &pu, sizeof pu, (N + pu.per - 1) / pu.per);
    }
    if (gather) {
        struct {
            uint32_t n, slots, cap_rows, cap_segs, seg, nh, hd, nkv, vsum_x;
        } pl{N,
             n_subs,
             attn_cap_tiles_ * stride_,
             attn_cap_tiles_ * ((uint32_t)n_ctx_ / page_),
             page_,
             (uint32_t)nh,
             (uint32_t)hd,
             (uint32_t)nkv,
             (uint32_t)(nkv * ((G + k_attn_hpw - 1) / k_attn_hpw) * (hd / 64))};
        p.dispatch(dev_.pipeline("q4_attn_plan"), {R(gather_cnt_), W(gather_sub_), W(gather_ind_)}, &pl, sizeof pl, 1);
    }
    for (uint32_t sub = 0; attn_w && sub < n_subs; sub++) {
        // Scores and value sums as matrix products on the matrix instructions. How many
        // queries a sub-batch takes depends on the position (eval_batch fills in sub_ and
        // the workgroup counts): all of them near the start of a context, 16 at its end.
        struct {
            uint32_t hd, stride, nh, page_shift, sub, window;
        } ps{(uint32_t)hd, kstride, (uint32_t)nh, page_shift_, sub, gather_cap_};
        if (gather)
            p.dispatch_indirect(dev_.pipeline("attn_score_wg" + k8, {G, key_shift_}, 32),
                                {R(a.qh), R(l.kc), R(ctl), W(a.scores), R(pt), R(subs), R(gather_list_), R(gather_cnt_)}, &ps, sizeof ps,
                                inds.sub(64ull * sub, 12));
        else
            p.dispatch_indirect(dev_.pipeline("attn_score_w" + k8, {G, key_shift_, win, attn_heads_w()}, 32),
                                {R(a.qh), R(l.kc), R(ctl), W(a.scores), R(pt), R(sub_b)}, &ps, 20, ind2.sub(64ull * sub, 12));
        struct {
            uint32_t nh;
            float scale;
            uint32_t sub;
            uint32_t sel_stride, kpool;   // Qwen 4's sparse attention: only the positions of the blocks the indexer chose
            uint32_t ucap;
        } pf{(uint32_t)nh, 1.0f / std::sqrt((float)hd), sub, mask_stride_, mask_kpool_, gather_cap_};
        if (gather)
            p.dispatch_indirect(dev_.pipeline("attn_soft_hg"),
                                {R(ctl), R(a.scores), W(a.zsum), W(a.sh), R(subs), R(mask_sel_), R(gather_list_), R(gather_cnt_)}, &pf, sizeof pf,
                                inds.sub(64ull * sub + 32, 12));
        else if (masked)
            p.dispatch_indirect(dev_.pipeline("attn_soft_hm"), {R(ctl), R(a.scores), W(a.zsum), W(a.sh), R(sub_b), R(mask_sel_)}, &pf, 20,
                                ind2_.sub(64ull * sub + 32, 12));
        else
            p.dispatch_indirect(dev_.pipeline("attn_soft_h", spec({}, 1, {page_})), {R(ctl), R(a.scores), W(a.zsum), W(a.sh), R(sub_b)}, &pf, 12,
                                ind2.sub(64ull * sub + 32, 12));
        struct {
            uint32_t hd, nh, nkv, seg, sub, window;
        } pv{(uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, page_, sub, gather_cap_};
        if (gather)
            p.dispatch_indirect(dev_.pipeline("attn_vsum_wg" + k8, {G, k_attn_hpw}, 32),
                                {R(l.vc), R(a.sh), R(ctl), W(a.part), R(pt), R(subs), R(gather_list_), R(gather_cnt_)}, &pv, sizeof pv,
                                inds.sub(64ull * sub + 16, 12));
        else
            p.dispatch_indirect(dev_.pipeline("attn_vsum_w" + k8, spec({G, k_attn_hpw}, 2), 32), {R(l.vc), R(a.sh), R(ctl), W(a.part), R(pt), R(sub_b)}, &pv,
                                20, ind2.sub(64ull * sub + 16, 12));
        PcCombine pcb{(uint32_t)hd, (uint32_t)nh, page_, (d_.q_has_gate ? 1u : 0u) | (gather ? 2u : 0u), 0, sub, 0};
        p.dispatch_indirect(dev_.pipeline("attn_combine_h", spec({(uint32_t)hd}, 1)),
                            {R(a.part), R(a.zsum), R(a.gate), R(ctl), W(a.mix.v), W(a.mix.s), W(a.mix.h), R(subs)}, &pcb, sizeof pcb,
                            (gather ? inds : ind2).sub(64ull * sub + 48, 12));
    }
    for (uint32_t q0 = 0, sub = 0; !attn_w && q0 < N; q0 += q_batch_, sub++) {
        uint32_t nb = std::min<uint32_t>(q_batch_, N - q0);
        // With lists: rows of scores and weights as long as a list, the value sums in segments of the list.
        const uint32_t row = gather1 ? gather_cap1_ : stride_, n_seg = gather1 ? (gather_cap1_ + gather_seg_ - 1) / gather_seg_ : 0;
        PcScore ps{(uint32_t)hd, kstride, row, 1.0f / std::sqrt((float)hd), (uint32_t)nh, q0, page_shift_};
        const Buffer &sp = parts ? score_parts_buf_ : dummy_;
        if (gather1)
            p.dispatch(p_score, {R(a.q), R(l.kc), R(ctl), W(a.scores), R(pt), R(gather_list_), R(gather_cnt_), W(sp)}, &ps, sizeof ps, row / 64,
                       nkv * (parts ? score_parts_ : 1), nb);
        else if (parts)
            p.dispatch_indirect(p_score, {R(a.q), R(l.kc), R(ctl), W(a.scores), R(pt), R(dummy_), R(dummy_), W(sp)}, &ps, sizeof ps, ind1.sub(32ull * sub, 12));
        else p.dispatch_indirect(p_score, {R(a.q), R(l.kc), R(ctl), W(a.scores), R(pt)}, &ps, sizeof ps, ind1.sub(32ull * sub, 12));
        if (gather1) {
            struct {
                uint32_t n_ctx, nh, tq0, sel_stride, kpool;
            } pf{row, (uint32_t)nh, q0, mask_stride_, mask_kpool_};
            if (parts)
                p.dispatch(dev_.pipeline("attn_soft_g_p", {score_parts_}, wq),
                           {R(ctl), W(a.scores), W(a.zsum), R(mask_sel_), R(gather_list_), R(gather_cnt_), R(sp)}, &pf, sizeof pf, nh, nb);
            else
                p.dispatch(dev_.pipeline("attn_soft_g", {}, wq), {R(ctl), W(a.scores), W(a.zsum), R(mask_sel_), R(gather_list_), R(gather_cnt_)}, &pf,
                           sizeof pf, nh, nb);
        } else if (masked) {
            // Qwen 4's sparse attention: only the positions of the blocks the indexer chose (q4_idx_select.comp)
            struct {
                uint32_t n_ctx, nh, tq0, sel_stride, kpool;
            } pf{stride_, (uint32_t)nh, q0, mask_stride_, mask_kpool_};
            p.dispatch(dev_.pipeline("attn_soft_mask", {}, wq), {R(ctl), W(a.scores), W(a.zsum), R(mask_sel_)}, &pf, sizeof pf, nh, nb);
        } else {
            PcSoft pf{stride_, (uint32_t)nh, q0};
            if (parts)
                p.dispatch(dev_.pipeline("attn_soft_p", spec({score_parts_}, 1, {page_}), wq),
                           {R(ctl), W(a.scores), W(a.zsum), R(dummy_), R(dummy_), R(dummy_), R(sp)}, &pf, sizeof pf, nh, nb);
            else p.dispatch(p_soft, {R(ctl), W(a.scores), W(a.zsum)}, &pf, sizeof pf, nh, nb);
        }
        PcVsum pv{(uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, stride_, page_, part_stride_, q0};
        if (gather1) {
            struct {
                PcVsum v;
                uint32_t page_shift;
            } pg{{(uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, row, gather_seg_, part_stride_, q0}, page_shift_};
            p.dispatch(p_vsum, {R(l.vc), R(a.scores), R(ctl), W(a.part), R(pt), R(gather_list_), R(gather_cnt_)}, &pg, sizeof pg, n_seg, nkv, nb);
        }
        // Stress aid: GFX_VSUM_REPEAT=n runs this step n times (see the note on scalar loads in attn_vsum.comp).
        for (int rep = 0, reps = gather1 ? 0 : env(Env::VSUM_REPEAT) ? atoi(env(Env::VSUM_REPEAT)) : 1; rep < reps; rep++)
            p.dispatch_indirect(p_vsum, {R(l.vc), R(a.scores), R(ctl), W(a.part), R(pt)}, &pv, sizeof pv, ind1.sub(32ull * sub + 16, 12));
        PcCombine pcb{(uint32_t)hd, (uint32_t)nh, page_, d_.q_has_gate ? 1u : 0u, part_stride_, q0, n_seg};
        p.dispatch(p_combine, {R(a.part), R(a.zsum), R(a.gate), R(ctl), W(a.mix.v), W(a.mix.s)}, &pcb, sizeof pcb, nh, nb);
    }
    if (halves && !attn_w) to_half(p, a.mix, nh * hd, n16);
    p.label("attn.o");
    matmul(p, l.wo, a.mix, a.a, N);
}

// The rest of an attention layer where 16 query heads share a key head (fuse_).
void GpuModel::record_attention_fused(Pass &pass, Layer &l) {
    Program &p = pass.p;
    Act &a = act_;
    const uint32_t N = pass.N, win = l.window, hd = (uint32_t)d_.head_dim, nh = (uint32_t)d_.n_head, nkv = (uint32_t)d_.n_head_kv;
    // a window layer's positions count from its own first page (prep_batch)
    const Buffer &ctl = win ? ctlw_ : ctl_, &pt = win ? ptw_ : pt_, &sub_b = win ? subw_ : sub_, &ind = win ? ind2w_ : ind2_;
    const uint32_t kstride = win ? wstride_ : stride_;
    const float scale = 1.0f / std::sqrt((float)hd);
    PcAttnPrep pp{hd,
                  nh,
                  nkv,
                  d_.q_has_gate ? 2 * hd : hd,
                  l.rope ? (uint32_t)d_.rope_dim : 0u,
                  (l.has_qk_norm ? 1u : 0u) | (d_.q_has_gate ? 2u : 0u) | (d_.rope_half_split ? 4u : 0u) | (env(Env::NO_ZERO_AHEAD) ? 0u : 8u),
                  d_.norm_eps,
                  kstride,
                  page_shift_};
    p.dispatch(dev_.pipeline("attn_prep_h", {hd, key_shift_}),
               {R(a.qfull), R(a.kraw), R(a.vraw), R(l.has_qk_norm ? l.qk_norm : dummy_), R(ctl), W(a.q), W(a.gate), W(l.kc), W(l.vc), R(pt), W(a.qh)}, &pp,
               sizeof pp, std::max(nh, nkv), N);
    if (N == 1) {
        struct {
            uint32_t stride, nh;
            float scale;
        } ps{kstride, nh, scale};
        p.dispatch_indirect(dev_.pipeline("attn_weigh1", {0, win, page_}, 32), {R(a.qh), R(l.kc), R(ctl), W(a.sh), R(pt), R(sub_b), W(a.segp)}, &ps, sizeof ps,
                            ind.sub(0, 12));
        const uint32_t pv[3] = {hd, nh, nkv};
        p.dispatch_indirect(dev_.pipeline("attn_vsum1_s", {k_fuse_dims, win, page_, k_fuse_step}, 32),
                            {R(l.vc), R(a.sh), R(ctl), W(a.part), R(pt), R(sub_b), R(a.segp), W(a.segz)}, pv, sizeof pv, ind.sub(16, 12));
    }
    const uint32_t code = win ? pass.attn_subs >> 16 : pass.attn_subs & 0xFFFFu, subs = N == 1 ? 1 : code & 31u,
                   chunks = N == 1 ? 1 : code >> 5;   // (fused_counts)
    for (uint32_t sub = 0; sub < subs; sub++) {
        for (uint32_t job = sub * chunks; N > 1 && job < (sub + 1) * chunks; job++) {
            const uint32_t ps[5] = {hd, kstride, nh, page_shift_, job};
            p.dispatch_indirect(dev_.pipeline("attn_score_c", {nh / nkv, key_shift_, 0, attn_heads_w()}, 32),
                                {R(a.qh), R(l.kc), R(ctl), W(a.scores), R(pt), R(sub_b)}, ps, sizeof ps, ind.sub(64ull * job, 12));
            struct {
                uint32_t nh;
                float scale;
                uint32_t sub, hd;
            } pf{nh, scale, job, hd};
            p.dispatch_indirect(dev_.pipeline("attn_soft_c", {0, win, page_}), {R(ctl), R(a.scores), W(a.segz), W(a.sh), R(sub_b)}, &pf, sizeof pf,
                                ind.sub(64ull * job + 32, 12));
            const uint32_t pv[5] = {hd, nh, nkv, page_, job};
            p.dispatch_indirect(dev_.pipeline("attn_vsum_c", {nh / nkv, k_attn_hpw}, 32), {R(l.vc), R(a.sh), R(ctl), W(a.part), R(pt), R(sub_b)}, pv, sizeof pv,
                                ind.sub(64ull * job + 16, 12));
        }
        PcCombine pcb{hd, nh, page_, d_.q_has_gate ? 1u : 0u, 0, 2 * sub * chunks, 0};
        p.dispatch_indirect(dev_.pipeline("attn_combine_s", {hd, win}), {R(a.part), R(a.segz), R(a.gate), R(ctl), W(a.mix.v), W(a.mix.s), W(a.mix.h), R(sub_b)},
                            &pcb, sizeof pcb, ind.sub(64ull * sub * chunks + 48, 12));
    }
    p.label("attn.o");
    matmul(p, l.wo, a.mix, a.a, N);
}

// The feed-forward part of a layer: normalisation, gate and up products with the activation,
// and the down projection into act_.a.
void GpuModel::record_ffn(Pass &pass, Layer &l) {
    Program &p = pass.p;
    const uint32_t N = pass.N;
    Act &a = act_;
    const bool halves = pass.halves;
    const uint64_t n16 = pass.n16;
    const int n = d_.n_embd;
    p.label("norm");
    if (!record_norm(pass, a.x, l.attn_post.valid() ? a.post.v : a.a, l.ffn_norm, Buffer{}, a.h, n, N, halves) && halves) to_half(p, a.h, n, n16);
    record_swiglu(pass, l);
}

void GpuModel::record_swiglu(Pass &pass, Layer &l, uint32_t stages, bool split) {
    Program &p = pass.p;
    const uint32_t N = pass.N;
    Act &a = act_;
    const bool halves = pass.halves;
    const uint64_t n16 = pass.n16;
    const bool paired = !l.ffn_gu.chunks.empty(), fused = paired && N == 1 && !split;
    p.label("ffn.gate+up");
    // The activation adds up the products' partial results itself, and writes what the down
    // projection reads: half precision for the matrix-instruction kernels (whole tiles of
    // tokens, as those read them), else single precision with its block sums.
    const bool act_half = halves && use_wmma(l.ffn_down, N);
    auto activation = [&](const Buffer &g, const Buffer &u, bool paired) {
        if (d_.n_ff % 16 != 0) {
            uint32_t nff = N * d_.n_ff;
            flush_sums(p);
            p.dispatch(dev_.pipeline(paired ? "swiglu_pair" : "swiglu"), {R(g), R(paired ? dummy_ : u), W(a.act.v), W(a.act.s)}, &nff, sizeof nff,
                       (nff / 16 + 63) / 64);
            if (halves) to_half(p, a.act, d_.n_ff, n16);
            return;
        }
        const Parts pg = take_parts(g), pu = paired ? Parts{dummy_, 1, 0} : take_parts(u);
        struct {
            uint32_t n, flags, g_segs, g_stride, u_segs, u_stride, row;
        } pc{(uint32_t)((act_half ? n16 : N) * d_.n_ff), act_half ? 2u : 1u, pg.segs, pg.stride, pu.segs, pu.stride, (uint32_t)d_.n_ff};
        p.dispatch(dev_.pipeline(paired ? "act_pair" : "act"),
                   {R(pg.buf), R(pu.buf), W(act_half ? dummy_ : a.act.v), W(act_half ? dummy_ : a.act.s), W(act_half ? a.act.h : dummy_)}, &pc, sizeof pc,
                   (pc.n / 16 + 63) / 64);
        if (halves && !act_half) to_half(p, a.act, d_.n_ff, n16);
    };
    if (stages & 1u) {
        if (!paired) {
            matmul(p, l.ffn_gate, a.h, a.g, N);
            matmul(p, l.ffn_up, a.h, a.u, N);
        } else if (fused) {
            // Gate, up and the activation in one kernel.
            const Matrix &m = l.ffn_gu;
            uint32_t row0 = 0;
            for (size_t c = 0; c < m.chunks.size(); c++) {
                Buffer table = dummy_;
                if (m.fmt->needs_table)
                    for (auto &t : tables_)
                        if (t.first == m.fmt->type) table = t.second;
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, m.stride(c), m.chunk_rows[c], row0, 0};
                p.dispatch(dev_.pipeline(std::string("pair") + (m.fmt->kernel + 6), {}, wave_single()),
                           {R(m.chunks[c]), R(a.h.v), R(a.h.s), W(a.act.v), R(dummy_), R(table), R(dummy_), W(a.act.s)}, &pc, sizeof pc,
                           (m.chunk_rows[c] + 63) / 64);
                row0 += m.chunk_rows[c];
            }
        } else matmul(p, l.ffn_gu, a.h, a.gu, N);
    }
    if ((stages & 2u) && !fused) {
        p.label("ffn.gate+up");
        if (paired) activation(a.gu, dummy_, true);
        else activation(a.g, a.u, false);
    }
    if (!(stages & 4u)) return;
    p.label("ffn.down");
    matmul(p, l.ffn_down, a.act, a.a, N);
}

// The logits: of every token (a guess), of none (a batch in the middle of a prompt), or of the last.
void GpuModel::record_output(Pass &pass, bool no_logits) {
    Program &p = pass.p;
    const uint32_t N = pass.N;
    Act &a = act_;
    const bool all_logits = pass.all_logits;
    const int n = d_.n_embd;
    p.label("output");
    if (all_logits) {
        // One read of the output projection for all tokens (the portable batched kernels: a guess is a few tokens).
        record_norm(pass, a.x, part_out(), output_norm_, Buffer{}, a.h, n, N);
        matmul(p, output_, a.h, logits_all_, N);
        flush_sums(p);
        record_logit_cap(p, logits_all_, (uint64_t)N * d_.n_vocab);
        p.copy(logits_all_.sub(0, 4ull * N * d_.n_vocab), logits_all_host_.sub(0, 4ull * N * d_.n_vocab));
    } else if (no_logits) {
        // A batch in the middle of a prompt: nobody reads its logits, and the output projection is a
        // gigabyte to read (1.4 ms on a 7900 XTX, a twentieth of a batch of 4 tokens).
        flush_sums(p);
    } else {
        // Only the last token's logits are needed.
        const uint64_t last = 4ull * (N - 1) * n;
        record_norm(pass, a.x.sub(last, 4ull * n), part_out().sub(last, 4ull * n), output_norm_, Buffer{}, a.h_last, n, 1);
        matmul(p, output_, a.h_last, a.logits, 1);
        flush_sums(p);
        record_logit_cap(p, a.logits, d_.n_vocab);
        p.copy(a.logits, logits_host_);
    }
}

// The model's last step on its logits, if it has one (cap_logits in model.h).
void GpuModel::record_logit_cap(Program &p, const Buffer &y, uint64_t n) {
    if (d_.logit_scale == 1.0f && d_.logit_softcap == 0.0f) return;
    struct {
        uint32_t n;
        float scale, cap;
    } pc{(uint32_t)n, d_.logit_scale, d_.logit_softcap};
    p.dispatch(dev_.pipeline("logit_cap"), {W(y)}, &pc, sizeof pc, (uint32_t)((n + 63) / 64));
}

// The single-token pass recorded at start-up (Qwen 4: the one for a context within the sparse attention's budget).
// The recorded pass of one token, whichever of its variants there is.
static int64_t single_token_key(const std::map<int64_t, std::unique_ptr<Program>> &programs, int k_dense, int k_top) {
    for (int64_t key : {1, 1 + k_dense, 1 + k_top, 1 + k_dense + k_top})
        if (programs.count(key)) return key;
    throw std::runtime_error("internal: no pass of one token has been recorded");
}
size_t GpuModel::dispatches_per_token() const { return programs_.at(single_token_key(programs_, k_dense, k_top))->n_dispatches(); }

size_t GpuModel::barriers_per_token() const { return programs_.at(single_token_key(programs_, k_dense, k_top))->n_barriers(); }

}  // namespace gfx
