// GPU engine: Mistral 5 Nano (architecture "nemochonk"; core/nemochonk.h describes it).
//
// What it shares with the other models: the matrix products, the attention (one key / value
// head, no rotation), the convolution of the linear-attention layers (dn_prep), and Qwen 4's
// choice of positions for the sparse attention (q4_idx_take and its siblings, with blocks of one
// position). Its own kernels: the residual streams (nm_read, nm_write), the Gated DeltaProduct
// (gdp_step, gdp_norm), the indexer's keys, weights and scores (nm_idx_*), the routing of 512
// experts (nm_route, nm_route_pick), the activation (nm_act) and the experts' sum in the latent
// (nm_moe_sum).
//
// Its weights are three times the card: the experts that do not fit stay in system memory
// (GpuModel::alloc_experts), every layer's in proportion, and the kernels read a chosen expert
// there over the bus. A token's experts are read pair by pair (the batched path of the other
// mixtures of experts, sorted by expert, is not there yet), so a batch's pass goes to the card a
// layer per submission: with every expert from system memory a token takes about 1 ms per layer.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "core/quant.h"
#include "gpu_internal.h"
#include "gpu_model.h"
#include "pack.h"

namespace gfx {

namespace {
struct PcExpertN {
    uint32_t n_sb, stride, n_rows, row0, flags, used, x_stride, xs_stride;
    float p0 = 0, p1 = 0;
};   // as matvec_q.comp's (EXPERT)

// What a tensor takes on the card (as gpu_qwen4.cpp counts it).
uint64_t planned(const TensorInfo *t) {
    if (!t) return 0;
    const uint64_t rows = t->nelems / t->dim(0);
    const PackFormat *pf = pack_format(t->type);
    if (t->dims.size() < 2 || rows == 1) return t->nelems * 4;
    if (pf && t->dim(0) % pf->sb_cols == 0) return (t->dim(0) / pf->sb_cols) * pf->sb_words * 4 * ((t->dim(1) + 63) / 64 * 64) * (rows / t->dim(1));
    return t->nelems * 2;
}

// Matrices with the same columns and encoding, one's rows after the other's.
struct Stacked {
    std::vector<uint8_t> bytes;
    TensorInfo t;
};
Stacked stack_rows(const std::vector<const TensorInfo *> &parts) {
    Stacked s;
    s.t = *parts[0];
    uint64_t rows = 0;
    for (const TensorInfo *p : parts) {
        if (p->type != parts[0]->type || p->dim(0) != parts[0]->dim(0)) throw std::runtime_error("cannot stack tensor " + p->name);
        s.bytes.insert(s.bytes.end(), p->data, p->data + p->nbytes);
        rows += p->nelems / p->dim(0);
        s.t.name += "+" + p->name;
    }
    s.t.dims = {parts[0]->dim(0), rows};
    s.t.nelems = rows * parts[0]->dim(0);
    s.t.nbytes = s.bytes.size();
    s.t.data = s.bytes.data();
    return s;
}
}  // namespace

struct GpuModel::Nm {
    NemoDesc d;
    struct L {
        Buffer attn_read, attn_norm, attn_mix, attn_write, ffn_read, ffn_norm, ffn_mix, ffn_write, moe_read, moe_norm;
        // the indexer
        Matrix idx_q, idx_k;
        Buffer iq_w, iq_b, ik_w, ik_b, iproj, icache;
        // experts
        Buffer router, rbias, routed_norm, up_exps, down_exps;
        Matrix lat_down, lat_up;
        const PackFormat *up_fmt = nullptr, *dn_fmt = nullptr;
    };
    std::vector<L> layers;
    Buffer head_read, head_norm;
    Buffer res;                                  // [token][3][n]
    Vec sc, qn, lat, lmix, eact;                 // shortcut; indexer query input; latent; experts' sum; experts' activations
    Buffer ik, iq, iw, scr, sel;                 // indexer: keys, queries, head weights, scores, choice
    uint32_t scr_stride = 0, sel_stride = 0;
    Buffer gmix, gqkv, galpha, gbeta, gz, go;    // Gated DeltaProduct
    Vec gon;
    Buffer rpart, ids, wts, eu, edn, u2, ones;   // routing and experts
    uint64_t expert_bytes = 0;
    bool trace = false;   // copy every layer's choice of experts out (trace_experts)
    uint64_t trace_stride = 0;
    Buffer ids_host;
};

GpuModel::GpuModel(Device &dev, const GGUF &g, const NemoDesc &desc, int n_ctx, bool kv8, uint64_t reserve_bytes, int batch, bool allow_wmma)
    : dev_(dev), g_(g), n_ctx_(n_ctx), kv8_(kv8) {
    nm_ = std::make_shared<Nm>();
    Nm &q = *nm_;
    q.d = desc;
    const NemoDesc &D = q.d;
    // The parts of the description the shared code reads.
    d_.arch = Arch::Qwen35;
    d_.name = D.name;
    d_.arch_name = g.architecture;
    d_.n_vocab = D.n_vocab;
    d_.n_embd = D.n_embd;
    d_.n_layer = D.n_layer;
    int n_ff = 16;
    for (const NemoLayer &l : D.layers) n_ff = std::max({n_ff, l.n_ff, l.n_ff_exp});
    d_.n_ff = n_ff;
    d_.n_ctx_train = D.n_ctx_train;
    d_.n_head = D.n_head;
    d_.n_head_kv = 1;
    d_.head_dim = D.head_dim;
    d_.norm_eps = D.rms_eps;
    d_.rope_dim = 0;   // no position encoding
    d_.q_has_gate = false;
    d_.tok_embd = D.tok_embd;
    d_.output = D.output;
    d_.layers.resize(D.n_layer);
    for (int il = 0; il < D.n_layer; il++) d_.layers[il].recurrent = D.layers[il].recurrent;
    const uint32_t n = D.n_embd, H = D.gdp_heads, K = D.gdp_k, V = D.gdp_v, RS = D.gdp_steps, C = D.gdp_channels(), U = D.n_expert_used, lat = D.n_latent;
    if (n % 64 || n > 4096 || K != 128 || V != 64 || RS > 8 || lat % 64 || lat > 1024 || D.n_expert > 512 || U > 64 || D.idx_dim % 4 || D.idx_heads > 8 ||
        C % K || D.head_dim > 256)
        throw std::runtime_error("Mistral 5 Nano dimensions outside what the GPU kernels were written for");
    dev_.note_uploads(!env(Env::NO_VERIFY));
    half_native_ = true;
    init_batching(batch, allow_wmma);

    auto vec = [&](const TensorInfo *t) { return t ? load_vector(t) : Buffer{}; };
    layers_.resize(D.n_layer);
    q.layers.resize(D.n_layer);
    for (int il = 0; il < D.n_layer; il++) {
        const NemoLayer &ld = D.layers[il];
        Layer &l = layers_[il];
        Nm::L &ql = q.layers[il];
        l.recurrent = ld.recurrent;
        ql.attn_read = vec(ld.attn_read);
        ql.attn_norm = vec(ld.attn_norm);
        ql.attn_mix = vec(ld.attn_mix);
        ql.attn_write = vec(ld.attn_write);
        if (ld.recurrent) {
            const Stacked qkv = stack_rows({ld.wq, ld.wk, ld.wv});
            l.wqkv = load_matrix(&qkv.t);
            l.wz = load_matrix(ld.wg);
            l.wbeta = load_matrix(ld.ssm_beta);
            l.walpha = load_matrix(ld.ssm_alpha);
            l.ssm_out = load_matrix(ld.wo);
            l.conv_w = load_vector(ld.conv);
            l.dt = load_vector(ld.dt_bias);
            l.a = load_vector(ld.ssm_a);
            l.ssm_norm = load_vector(ld.ssm_norm);
            l.state = dev_.alloc(4ull * H * K * V);
            l.hist = dev_.alloc(4ull * C * (D.gdp_conv - 1));
            state_bytes_ += l.state.size + l.hist.size;
            state_bufs_.push_back(l.state);
            state_bufs_.push_back(l.hist);
        } else {
            l.wq = load_matrix(ld.wq);
            l.wk = load_matrix(ld.wk);
            l.wv = load_matrix(ld.wv);
            l.wo = load_matrix(ld.wo);
            l.masked = true;
            ql.idx_q = load_matrix(ld.idx_q);
            ql.idx_k = load_matrix(ld.idx_k);
            ql.iq_w = vec(ld.idx_q_norm);
            ql.iq_b = vec(ld.idx_q_norm_b);
            ql.ik_w = vec(ld.idx_k_norm);
            ql.ik_b = vec(ld.idx_k_norm_b);
            ql.iproj = vec(ld.idx_proj);   // [head][n], single precision
        }
        if (ld.ffn_norm) {
            ql.ffn_read = vec(ld.ffn_read);
            ql.ffn_norm = vec(ld.ffn_norm);
            ql.ffn_mix = vec(ld.ffn_mix);
            ql.ffn_write = vec(ld.ffn_write);
        }
        if (ld.n_ff_exp) {
            ql.moe_read = vec(ld.moe_read);
            ql.moe_norm = vec(ld.moe_norm);
            ql.router = load_transposed(ld.router);
            ql.rbias = vec(ld.router_bias);
            ql.routed_norm = vec(ld.routed_norm);
            ql.lat_down = load_matrix(ld.latent_down);
            ql.lat_up = load_matrix(ld.latent_up);
            l.ffn_up = load_matrix(ld.up_shexp);   // the shared expert
            l.ffn_down = load_matrix(ld.down_shexp);
            q.expert_bytes += planned(ld.up_exps) + planned(ld.down_exps);
        } else if (ld.n_ff) {
            l.ffn_up = load_matrix(ld.ffn_up);
            l.ffn_down = load_matrix(ld.ffn_down);
        }
    }
    q.head_read = vec(D.head_read);
    q.head_norm = vec(D.output_norm);
    output_ = load_matrix(D.output);
    std::vector<float> ones(D.n_expert, 1.0f);
    q.ones = dev_.alloc(ones.size() * 4);
    dev_.upload(q.ones, ones.data(), ones.size() * 4);
    load_mark("weights besides the experts uploaded");

    // The context, and every working buffer, before the experts: they take what is left.
    const uint64_t B = batch_cap_, idx_row = 4ull * D.idx_dim;
    const int n_attn = D.n_attn_layers();
    const uint64_t pairs = B * U, per_pos = (uint64_t)n_attn * idx_row + 4 * B;   // per position: the indexer's keys, a score per token of a batch
    const uint64_t fixed = 4ull * B * (8 * n + 4 * (uint64_t)n_ff + 6ull * D.n_head * D.head_dim + 6ull * C + 2ull * n + 16 * 512) +
                           4ull * pairs * (2 * (uint64_t)n_ff + lat * 2) + 4ull * D.n_vocab + 2 * k_scores_budget + (64ull << 20);
    if (n_ctx_ <= 0 && q.expert_bytes > 0) {
        // A context that fills the card would leave nothing for the experts: as much as fits
        // beside all of them, or else a fixed size, with the experts that do not fit beside it in
        // system memory.
        const uint64_t freeb = dev_.vram_free(), room = freeb > q.expert_bytes + k_offload_margin ? freeb - q.expert_bytes - k_offload_margin : 0;
        const uint64_t fit = context_fit(room, reserve_bytes, fixed, n_attn, per_pos);
        n_ctx_ = (int)std::max<uint64_t>(fit, std::min<uint64_t>(k_nm_ctx, D.n_ctx_train > 0 ? (uint64_t)D.n_ctx_train : k_nm_ctx));
    }
    init_context(reserve_bytes, fixed, n_attn, per_pos);
    size_t ci = 0;
    for (int il = 0; il < D.n_layer; il++) {
        Layer &l = layers_[il];
        if (l.recurrent) continue;
        l.kc = caches_[ci].first;
        l.vc = caches_[ci].second;
        ci++;
        Nm::L &ql = q.layers[il];
        ql.icache = alloc_rows(idx_row, false);
        dev_.fill_zero(ql.icache);
        row_caches_.emplace_back(ql.icache, idx_row);
        state_bytes_ += ql.icache.size;
        cache_bytes_ += ql.icache.size;
    }
    alloc_activations();
    q.res = scratch(B * 3 * n);
    q.sc = scratch_vec(B * n);
    q.qn = scratch_vec(B * n);
    q.lat = scratch_vec(B * lat);
    q.lmix = scratch_vec(B * lat);
    q.eact = Vec{scratch(pairs * n_ff), scratch(pairs * n_ff / 16), Buffer{}, 0};
    q.ik = scratch(B * D.idx_dim);
    q.iq = scratch(B * D.idx_heads * D.idx_dim);
    q.iw = scratch(B * D.idx_heads);
    q.scr_stride = (uint32_t)n_ctx_;
    q.sel_stride = 1 + ((uint32_t)n_ctx_ + 31) / 32;
    q.scr = dev_.alloc(4ull * B * q.scr_stride);
    q.sel = scratch(B * q.sel_stride);
    mask_sel_ = q.sel;
    mask_stride_ = q.sel_stride;
    mask_kpool_ = 1;
    q.gmix = scratch(B * C);
    q.gqkv = scratch(B * C);
    q.galpha = scratch(B * H);
    q.gbeta = scratch(B * H * RS);
    q.gz = scratch(B * H * V);
    q.go = scratch(B * H * V);
    q.gon = scratch_vec(B * H * V);
    q.rpart = scratch(B * 16 * 512);
    q.ids = scratch(pairs);
    q.wts = scratch(pairs);
    q.eu = scratch(pairs * n_ff);
    q.edn = scratch(pairs * lat);
    q.u2 = scratch(B * n);
    load_mark("context and working buffers allocated");

    // The experts: each layer's in one buffer per matrix, plane-major per expert; what the card
    // has no room for in system memory.
    plan_expert_offload(q.expert_bytes, first_use_bytes() + reserve_bytes);
    auto load_experts = [&](const TensorInfo *t, const PackFormat *&fmt) {
        const uint32_t n_in = (uint32_t)t->dim(0), rows = (uint32_t)t->dim(1), ne = (uint32_t)D.n_expert;
        fmt = pack_format(t->type);
        if (!fmt || n_in % fmt->sb_cols) throw std::runtime_error("tensor " + t->name + ": this weight format is not supported for expert matrices yet");
        table_for(fmt);
        const uint32_t stride = (rows + 63) / 64 * 64;
        const uint64_t words = (uint64_t)(n_in / fmt->sb_cols) * fmt->sb_words * stride;
        if (words * 4 * ne > dev_.caps().max_storage_range) throw std::runtime_error("tensor " + t->name + " is too large for one buffer on this device");
        Buffer buf = alloc_experts(words * 4 * ne);
        uint32_t *stg = (uint32_t *)dev_.stage(words * 4 * ne), sum = 0;
        for (uint32_t e = 0; e < ne; e++) sum += pack_rows(*fmt, t->data, n_in, (uint64_t)e * rows, rows, stride, stg + (uint64_t)e * words);
        dev_.upload_staged(buf, words * 4 * ne, sum);
        return buf;
    };
    for (int il = 0; il < D.n_layer; il++) {
        const NemoLayer &ld = D.layers[il];
        if (!ld.n_ff_exp) continue;
        Nm::L &ql = q.layers[il];
        ql.up_exps = load_experts(ld.up_exps, ql.up_fmt);
        ql.down_exps = load_experts(ld.down_exps, ql.dn_fmt);
    }
    load_mark("experts uploaded");
    if (wmma_) verify_wmma();
    load_mark("matrix kernels verified");
    finish_init();
}

std::string GpuModel::nm_note() const {
    if (!nm_ || !exp_host_done_) return "";
    char b[200];
    snprintf(b, sizeof b, "experts: %.1f GiB on the card, %.1f GiB in system memory (read over the bus when chosen)",
             (double)(nm_->expert_bytes - std::min(nm_->expert_bytes, exp_host_done_)) / 1073741824.0, (double)exp_host_done_ / 1073741824.0);
    return b;
}

bool GpuModel::nm_dense(uint32_t pos0, int n) const { return pos0 + (uint32_t)n <= (uint32_t)nm_->d.idx_top_k; }

// As q4_far, with blocks of one position.
int GpuModel::nm_far(uint32_t pos0, int n) const {
    const uint32_t seen = pos0 + (uint32_t)n, cap = 32u * 1024;
    int far = 0;
    while (far < 4 && seen > (cap << far)) far++;
    return far;
}

void GpuModel::nm_trace_experts(bool on) {
    Nm &q = *nm_;
    q.trace = on;
    q.trace_stride = (uint64_t)batch_cap_ * q.d.n_expert_used;
    if (on && !q.ids_host.valid()) q.ids_host = dev_.alloc_host(4ull * q.d.n_layer * q.trace_stride);
}

std::vector<std::vector<int>> GpuModel::nm_experts_of(int token) {
    Nm &q = *nm_;
    if (!q.trace) throw std::runtime_error("experts_of needs trace_experts");
    const uint32_t *ids = (const uint32_t *)q.ids_host.mapped;
    const int U = q.d.n_expert_used;
    std::vector<std::vector<int>> per_layer(q.d.n_layer);
    for (int il = 0; il < q.d.n_layer; il++)
        if (q.d.layers[il].n_ff_exp)
            for (int u = 0; u < U; u++) per_layer[il].push_back((int)ids[il * q.trace_stride + (uint64_t)token * U + u]);
    return per_layer;
}

void GpuModel::nm_layer(Pass &pass, int il) {
    Program &p = pass.p;
    Nm &q = *nm_;
    const NemoDesc &D = q.d;
    const NemoLayer &ld = D.layers[il];
    Layer &l = layers_[il];
    Nm::L &ql = q.layers[il];
    Act &a = act_;
    const uint32_t N = pass.N, n = D.n_embd, H = D.gdp_heads, V = D.gdp_v, RS = D.gdp_steps, C = D.gdp_channels(), U = D.n_expert_used, lat = D.n_latent;
    auto read = [&](const Buffer &w, const Buffer &norm, const Vec &out) {
        struct {
            uint32_t n, hc;
            float eps;
        } pc{n, 3, D.rms_eps};
        p.dispatch(dev_.pipeline("nm_read"), {R(q.res), R(w), R(norm), W(out.v), W(out.s)}, &pc, sizeof pc, N);
        if (pass.halves) to_half(p, out, n, pass.n16);
    };
    auto write = [&](const Buffer &mix, const Buffer &w, const Buffer &u, const Buffer *u2) {
        struct {
            uint32_t n, total, flags;
        } pc{n, N * n, u2 ? 1u : 0u};
        p.dispatch(dev_.pipeline("nm_write"), {W(q.res), R(u), R(u2 ? *u2 : dummy_), R(mix), R(w)}, &pc, sizeof pc, (N * n + 63) / 64);
    };
    auto act = [&](const Buffer &x, const Vec &out, uint64_t total, uint64_t row) {
        struct {
            uint32_t total;
            float c;
        } pc{(uint32_t)total, D.act_clamp};
        p.dispatch(dev_.pipeline("nm_act"), {R(x), W(out.v), W(out.s)}, &pc, sizeof pc, (uint32_t)((total + 63) / 64));
        if (pass.halves && out.h.valid()) to_half(p, out, row, pass.n16);
    };

    p.label("read");
    read(ql.attn_read, ql.attn_norm, a.h);
    if (ld.n_ff_exp) read(ql.moe_read, ql.moe_norm, q.sc);
    if (ld.recurrent) {
        p.label("gdp");
        matmul(p, l.wqkv, a.h, q.gmix, N);
        matmul(p, l.wz, a.h, q.gz, N);
        matmul(p, l.wbeta, a.h, q.gbeta, N);
        matmul(p, l.walpha, a.h, q.galpha, N);
        flush_sums(p);
        const bool fuse_hist = N == 1;
        PcDnPrep pp{H * (1 + RS), (uint32_t)D.gdp_conv, 1e-6f, C, 1, 0, fuse_hist ? 1u : 0u};
        p.dispatch(dev_.pipeline("dn_prep", {(uint32_t)D.gdp_k}), {R(q.gmix), fuse_hist ? W(l.hist) : R(l.hist), R(l.conv_w), W(q.gqkv)}, &pp, sizeof pp,
                   C / D.gdp_k, N);
        if (!fuse_hist) {
            PcDnHist ph{C, (uint32_t)(D.gdp_conv - 1), N, 1, 0};
            p.dispatch(dev_.pipeline("dn_hist"), {R(q.gmix), W(l.hist)}, &ph, sizeof ph, (C + 63) / 64);
        }
        struct {
            uint32_t heads, n_tokens, c_total, steps;
        } ps{H, N, C, RS};
        p.dispatch(dev_.pipeline("gdp_step"), {R(q.gqkv), R(q.galpha), R(q.gbeta), R(l.dt), R(l.a), W(l.state), W(q.go)}, &ps, sizeof ps, 2 * H);
        struct {
            uint32_t heads;
            float eps;
        } pn{H, D.rms_eps};
        p.dispatch(dev_.pipeline("gdp_norm"), {R(q.go), R(q.gz), R(l.ssm_norm), W(q.gon.v), W(q.gon.s)}, &pn, sizeof pn, H, N);
        if (pass.halves) to_half(p, q.gon, H * V, pass.n16);
        p.label("gdp.out");
        matmul(p, l.ssm_out, q.gon, a.a, N);
    } else {
        // The indexer: every token's key into its cache; for a batch in which some query sees
        // more than idx_top_k positions, the scores of all it sees and the choice.
        p.label("indexer");
        matmul(p, ql.idx_k, a.h, q.ik, N);
        flush_sums(p);
        struct {
            uint32_t page_shift;
            float eps;
        } pk{page_shift_, D.ln_eps};
        p.dispatch(dev_.pipeline("nm_idx_key", {(uint32_t)D.idx_dim}), {R(ctl_), R(q.ik), R(ql.ik_w), R(ql.ik_b), W(ql.icache), R(pt_)}, &pk, sizeof pk, N);
        if (!pass.dense) {
            struct {
                uint32_t n, hc;
                float eps;
            } pl{n, 0, D.ln_eps};
            p.dispatch(dev_.pipeline("nm_layernorm"), {R(a.h.v), R(ql.iq_b), R(ql.iq_w), W(q.qn.v), W(q.qn.s)}, &pl, sizeof pl, N);
            if (pass.halves) to_half(p, q.qn, n, pass.n16);
            matmul(p, ql.idx_q, q.qn, q.iq, N);
            struct {
                uint32_t n;
                float scale;
            } pw{n, 1.0f / std::sqrt((float)(D.idx_dim * D.idx_heads))};
            p.dispatch(dev_.pipeline("nm_idx_w", {(uint32_t)D.idx_heads}), {R(a.h.v), R(ql.iproj), W(q.iw)}, &pw, sizeof pw, N);
            flush_sums(p);
            struct {
                uint32_t n_top, page_shift, scr_stride;
            } ps{(uint32_t)D.idx_top_k, page_shift_, q.scr_stride};
            p.dispatch(dev_.pipeline("nm_idx_score", {(uint32_t)D.idx_heads, (uint32_t)D.idx_dim}), {R(ctl_), R(q.iq), R(ql.icache), R(pt_), W(q.scr), R(q.iw)},
                       &ps, sizeof ps, ((uint32_t)n_ctx_ + 63) / 64, N);
            struct {
                uint32_t heads, d, kp, n_top, rope_dim, page_shift, scr_stride, sel_stride;
                float eps, scale;
                uint32_t ucap;
            } pt{(uint32_t)D.idx_heads, (uint32_t)D.idx_dim, 1, (uint32_t)D.idx_top_k, 0, page_shift_, q.scr_stride, q.sel_stride, 0.0f, 1.0f, 0};
            const uint32_t words = ((uint32_t)n_ctx_ + 31) / 32, lanes = words <= 256 ? 256 : words <= 512 ? 512 : 1024;
            const int far = pass.far;
            const std::string kernel = far == 0 ? "q4_idx_take" : far == 4 ? "q4_idx_pick" : "q4_idx_far" + std::to_string(1 << far);
            const std::vector<uint32_t> spec = far == 0 ? std::vector<uint32_t>{lanes} : std::vector<uint32_t>{};
            p.dispatch(dev_.pipeline(kernel, spec), {R(ctl_), R(q.scr), W(q.sel)}, &pt, sizeof pt, N);
        }
        record_attention(pass, l);
    }
    p.label("write");
    write(ql.attn_mix, ql.attn_write, a.a, nullptr);
    if (!ld.ffn_norm) return;
    p.label("read");
    read(ql.ffn_read, ql.ffn_norm, a.h);
    // dense feed-forward or shared expert: up, activation, down into act_.a
    p.label(ld.n_ff_exp ? "shexp" : "ffn");
    const uint32_t ff = ld.n_ff_exp ? (uint32_t)ld.n_ff_exp : (uint32_t)ld.n_ff;
    matmul(p, l.ffn_up, a.h, a.g, N);
    flush_sums(p);
    act(a.g, a.act, (uint64_t)N * ff, ff);
    matmul(p, l.ffn_down, a.act, a.a, N);
    if (!ld.n_ff_exp) {
        p.label("write");
        write(ql.ffn_mix, ql.ffn_write, a.a, nullptr);
        return;
    }
    // The routed experts, in the latent: route on the shortcut, project it down, each pair's up
    // product, activation and down product, their weighted sum normalised, projected back up.
    p.label("route");
    struct {
        uint32_t n_expert, n, segs;
    } pr{(uint32_t)D.n_expert, n, 16};
    p.dispatch(dev_.pipeline("nm_route"), {R(q.sc.v), R(ql.router), W(q.rpart)}, &pr, sizeof pr, 16, N);
    struct {
        uint32_t n_expert, used, segs;
        float scale;
    } pp{(uint32_t)D.n_expert, U, 16, D.expert_scale};
    p.dispatch(dev_.pipeline("nm_route_pick"), {R(q.rpart), R(ql.rbias), W(q.ids), W(q.wts)}, &pp, sizeof pp, N);
    if (q.trace) p.copy(q.ids.sub(0, 4ull * N * U), q.ids_host.sub(4ull * il * q.trace_stride, 4ull * N * U));
    p.label("experts");
    matmul(p, ql.lat_down, q.sc, q.lat.v, N);
    flush_sums(p);
    const uint32_t nb = N * lat / 16;
    p.dispatch(dev_.pipeline("blocksum"), {R(q.lat.v), W(q.lat.s)}, &nb, sizeof nb, (nb + 63) / 64);
    const uint32_t ffe = (uint32_t)ld.n_ff_exp, ustride = (ffe + 63) / 64 * 64, dstride = (lat + 63) / 64 * 64;
    PcExpertN pe{lat / ql.up_fmt->sb_cols, ustride, ffe, 0, 0u, U, lat, lat / 16};
    p.dispatch(dev_.pipeline(std::string("expert") + (ql.up_fmt->kernel + 6)),
               {R(ql.up_exps), R(q.lat.v), R(q.lat.s), W(q.eu), R(q.ones), R(table_for(ql.up_fmt)), R(q.ids)}, &pe, sizeof pe, ustride / 64, U, N);
    act(q.eu, q.eact, (uint64_t)N * U * ffe, ffe);
    PcExpertN pd{ffe / ql.dn_fmt->sb_cols, dstride, lat, 0, 2u, U, ffe, ffe / 16};
    p.dispatch(dev_.pipeline(std::string("expert") + (ql.dn_fmt->kernel + 6)),
               {R(ql.down_exps), R(q.eact.v), R(q.eact.s), W(q.edn), R(q.ones), R(table_for(ql.dn_fmt)), R(q.ids)}, &pd, sizeof pd, dstride / 64, U, N);
    struct {
        uint32_t lat, used;
        float eps;
    } pm{lat, U, D.rms_eps};
    p.dispatch(dev_.pipeline("nm_moe_sum"), {R(q.edn), R(q.wts), R(ql.routed_norm), W(q.lmix.v), W(q.lmix.s)}, &pm, sizeof pm, N);
    if (pass.halves) to_half(p, q.lmix, lat, pass.n16);
    matmul(p, ql.lat_up, q.lmix, q.u2, N);
    p.label("write");
    write(ql.ffn_mix, ql.ffn_write, a.a, &q.u2);
}

void GpuModel::record_nemo(Program &p, uint32_t N, bool all_logits, uint32_t attn_subs, bool no_logits, bool dense, int far) {
    Nm &q = *nm_;
    const NemoDesc &D = q.d;
    Pass pass{p, N, all_logits, attn_subs, wmma_ && !wmma_ok_.empty() && N >= wmma_min_, (N + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile, dense};
    pass.far = far;
    Act &a = act_;
    const uint32_t n = D.n_embd;
    // Every stream starts as the token's embedding.
    std::vector<VkBufferCopy> spread;
    for (uint32_t t = 0; t < N; t++)
        for (uint32_t s = 0; s < 3; s++) spread.push_back({4ull * t * n, 4ull * (t * 3 + s) * n, 4ull * n});
    p.copy_many(embd_, q.res, spread);
    seg_ = !env(Env::NO_SEG);
    watch_sums(p);
    for (int il = 0; il < D.n_layer; il++) {
        // A batch's pass goes to the card a layer at a time (see the top of the file).
        if (N > 1 && il > 0) {
            flush_sums(p);
            p.split();
        }
        nm_layer(pass, il);
    }
    // The output head reads the streams as a sublayer does; the logits of the last token, or of every one.
    p.label("output");
    const uint32_t T = all_logits ? N : 1;
    struct {
        uint32_t n, hc;
        float eps;
    } pc{n, 3, D.rms_eps};
    const Vec &h = all_logits ? a.h : a.h_last;
    if (no_logits) {
        flush_sums(p);
    } else {
        const Buffer src = all_logits ? q.res : q.res.sub(4ull * (N - 1) * 3 * n, 4ull * 3 * n);
        p.dispatch(dev_.pipeline("nm_read"), {R(src), R(q.head_read), R(q.head_norm), W(h.v), W(h.s)}, &pc, sizeof pc, T);
        if (pass.halves && all_logits) to_half(p, h, n, pass.n16);
        matmul(p, output_, h, all_logits ? logits_all_ : a.logits, T);
        flush_sums(p);
        if (all_logits) p.copy(logits_all_.sub(0, 4ull * N * d_.n_vocab), logits_all_host_.sub(0, 4ull * N * d_.n_vocab));
        else p.copy(a.logits, logits_host_);
    }
    seg_ = false;
    p.before_step = nullptr;
}

}  // namespace gfx
