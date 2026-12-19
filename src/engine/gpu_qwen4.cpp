// The GPU engine for Qwen 4 models. See core/qwen4.h for the architecture. The delta-net and
// attention blocks are those of Qwen 3.5 (record_delta_net and record_attention, with a sigmoid
// gate and the sparse attention's mask), and the shared expert is record_swiglu; this file adds
// the residual streams and their mixers, the n-gram embedding, the indexer of the sparse
// attention and the mixture of experts. Sequences, paging and state copies are shared with the
// other architectures.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "core/env.h"
#include "core/quant.h"
#include "core/sampler.h"
#include "core/threads.h"
#include "gpu_internal.h"
#include "gpu_model.h"
#include "pack.h"

namespace gfx {

namespace {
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

// Rows [r0, r0 + n) of a matrix, as a tensor of its own.
TensorInfo rows_of(const TensorInfo *t, uint64_t r0, uint64_t n, const char *what) {
    const TypeInfo *ti = type_info(t->type);
    const uint64_t row_bytes = t->dim(0) / ti->block_elems * ti->block_bytes;
    TensorInfo v = *t;
    v.name += std::string(" (") + what + ")";
    v.dims = {t->dim(0), n};
    v.data = t->data + r0 * row_bytes;
    v.nbytes = n * row_bytes;
    v.nelems = n * t->dim(0);
    return v;
}

// Two matrices with the same columns and encoding, one's rows after the other's.
struct Stacked {
    std::vector<uint8_t> bytes;
    TensorInfo t;
};
Stacked stack_rows(const TensorInfo *a, const TensorInfo *b) {
    if (a->type != b->type || a->dim(0) != b->dim(0)) throw std::runtime_error("tensors " + a->name + " and " + b->name + " differ in their encoding");
    Stacked s;
    s.bytes.resize(a->nbytes + b->nbytes);
    memcpy(s.bytes.data(), a->data, a->nbytes);
    memcpy(s.bytes.data() + a->nbytes, b->data, b->nbytes);
    s.t = *a;
    s.t.name += " + " + b->name;
    s.t.dims = {a->dim(0), a->dim(1) + b->dim(1)};
    s.t.data = s.bytes.data();
    s.t.nbytes = s.bytes.size();
    s.t.nelems = a->nelems + b->nelems;
    return s;
}
// A matrix with zero rows appended, up to `rows` of them.
Stacked pad_rows(const TensorInfo &t, uint64_t rows) {
    const uint64_t row_bytes = t.nbytes / t.dim(1);
    Stacked s;
    s.bytes.assign(rows * row_bytes, 0);
    memcpy(s.bytes.data(), t.data, t.nbytes);
    s.t = t;
    s.t.dims = {t.dim(0), rows};
    s.t.data = s.bytes.data();
    s.t.nbytes = s.bytes.size();
    s.t.nelems = rows * t.dim(0);
    return s;
}
}  // namespace

// A stream mixer: the per-stream norm, the low-rank product (down rows, then the inject rows, then
// zero rows up to a multiple of 16, which the matrix-instruction kernels need) and the up
// projection.
struct GpuModel::Q4Mix {
    Buffer norm;
    Matrix down, up;
    uint32_t lo_rows = 0;
    bool inject = false;
};

struct GpuModel::Q4 {
    // The n-gram table stays in the mapped file, and a token reads 16 rows from anywhere in it:
    // out of the page cache each row is a read from the disk, for every text with n-grams that
    // were not read before (the first prompt after a cold start ran at 1,217 to 1,776 tok/s
    // instead of 3,900 to 4,460). A thread reads the file's part with the table once in the
    // background, which brings it into the page cache (GFX_Q4_TABLE_LAZY: not). It reads the
    // file and does not touch the mapping: walking the mapped pages was tried first and held
    // the row fetches up for as long as it ran, 40 s cold and 1.5 s with everything cached. It
    // waits while a batch fetches its rows (fill_busy), so that those come first on the disk.
    std::thread warm;
    std::atomic<bool> warm_stop{false};
    std::atomic<int> fill_busy{0};
    ~Q4() {
        warm_stop = true;
        if (warm.joinable()) warm.join();
    }
    Qwen4Desc d;
    struct Layer {
        Q4Mix attn_mix, ffn_mix;
        // sparse attention: positions per indexer block; the indexer's products and norms; its
        // caches of raw keys (per position) and block keys (per block), both paged
        uint32_t kp = 0;
        Matrix idx_q, idx_k;
        Buffer idx_q_norm, idx_k_norm, raw, pooled;
        // mixture of experts: the router, every expert's gate and up rows interleaved, the down
        // projections, a scale of one per expert; the shared expert's gate (its matrices are in
        // the shared Layer)
        Buffer router, gate_up, down, ones, shexp_gate;
        const PackFormat *gu_fmt = nullptr, *dn_fmt = nullptr;
        // n-gram embedding
        Matrix ple_key, ple_value;
        Buffer ple_nk, ple_nq, ple_nc, ple_conv, ple_hist;
    };
    std::vector<Layer> layers;
    Q4Mix head;
    // The multi-token-prediction block (GpuModel::draft): its layer, in the two parts every layer
    // has here; its own output mixer; the projection of its input rows and the weights of the
    // two norms in front of it. mres: the block's streams, [B][hc][n]; min: its input rows,
    // [B * hc][2n]; mtp_h: the trunk's streams at the last position evaluated (state).
    GpuModel::Layer mtp_l;
    Layer mtp;
    Q4Mix mtp_head;
    Matrix mtp_eh;
    Buffer mtp_enorm, mtp_hnorm, mres, mtp_h;
    Vec min;
    uint32_t n_blocks = 0, scr_stride = 0, sel_stride = 0, kp = 0;
    // activations (B = batch capacity, n = n_embd, hc = streams)
    Buffer res;                 // the residual streams, [B][hc][n]
    Vec xn, hact, emb;          // the streams normalised; the mixer's activation; the n-gram rows
    Buffer lo, gate, inj;       // the mixer's low-rank product, up projection and inject weights
    Buffer ids, wts, eact, eacts, dn;   // the experts: chosen, their weights, activations, results
    Buffer rpart;                       // the router's logits in column segments, [token][16][256]
    Buffer idx_ind;                     // workgroups of q4_idx_score for this batch: as many as its last query sees blocks (host)
    bool idx_split = false;             // the blocks scored by q4_idx_score, a lane each, and chosen by q4_idx_pick
    bool last_dense = false;            // the last batch chose no blocks
    Buffer sel_host;                    // trace_experts: the block choices of the last batch, [layer][token][sel_stride]
    // A batch's (token, expert) pairs sorted by expert (ink_group.comp): the tile lists, the
    // workgroup counts of the steps that follow, each pair's place and each place's token; the
    // gate and up products by place; and for the experts on the matrix instructions their inputs
    // and activations by place, in half precision. The activations and results of a batch are
    // rows by place as well.
    Buffer tinfo, xind, qof, tok, xy, xg, eacth;
    bool trace = false;            // keep every token's experts (trace_experts): ids_host is [layer][token][used]
    Buffer ids_host;
    uint64_t trace_stride = 0;
    std::vector<uint32_t> xw_ok;   // (tensor type, product) pairs whose kernel passed the on-device check: 2 * type + (down ? 1 : 0)
    uint32_t group_min = 48;       // tokens in a batch from which its (token, expert) pairs are sorted by expert (GFX_Q4_GROUP_MIN)
    uint32_t xw_min = 1;           // tiles of 16 an expert needs in a batch to go to the matrix instructions (text, 5,476 tokens: 1 is 1 to 7% ahead of 2)
    Buffer iq, ik, scr, sel;    // the indexer: queries, keys, scores, choice of blocks
    Buffer pkey, pval, pgated, pnormed;   // the n-gram embedding
    Buffer emb_host, rot;       // host: the n-gram rows; rotations from position pos0 - kp
};

uint64_t GpuModel::bytes_per_token(const Qwen4Desc &d, bool kv8) {
    uint64_t words = kv8 ? d.head_dim / 4 + d.head_dim / 64 : d.head_dim / 2, idx = 0;
    for (const Qwen4Layer &l : d.layers)
        if (!l.recurrent && l.compress > 0) idx += 4ull * d.idx_dim + 4ull * d.idx_dim / l.compress;
    return (uint64_t)d.n_attn_layers() * 2 * 4 * d.n_head_kv * words + idx;
}

// The bytes a tensor takes on the card (what `gfxi plan` sums; the loaders differ from it by a
// fraction of a percent).
static uint64_t planned(const TensorInfo *t, uint64_t *fallback) {
    if (!t) return 0;
    const uint64_t rows = t->nelems / t->dim(0);
    const PackFormat *pf = pack_format(t->type);
    if (t->dims.size() < 2 || rows == 1) return t->nelems * 4;
    if (pf && t->dim(0) % pf->sb_cols == 0) return (t->dim(0) / pf->sb_cols) * pf->sb_words * 4 * ((t->dim(1) + 63) / 64 * 64) * (rows / t->dim(1));
    if (fallback) *fallback += t->nelems * 2;
    return t->nelems * 2;   // half precision
}

// The weights on the card: the trunk's, or (block) what the multi-token-prediction block adds.
uint64_t GpuModel::planned_bytes(const Qwen4Desc &d, bool block, uint64_t *fallback) {
    uint64_t sum = 0;
    auto mixer = [&](const Qwen4Mixer &m) {
        for (const TensorInfo *t : {m.norm, m.down, m.inject, m.down_inject, m.up}) sum += planned(t, fallback);
    };
    auto layer = [&](const Qwen4Layer &l) {
        mixer(l.attn_mix);
        mixer(l.ffn_mix);
        for (const TensorInfo *t : {l.wq,
                                    l.wk,
                                    l.wv,
                                    l.wqkv,
                                    l.wo,
                                    l.q_norm,
                                    l.k_norm,
                                    l.idx_q,
                                    l.idx_k,
                                    l.idx_q_norm,
                                    l.idx_k_norm,
                                    l.dn_qkv,
                                    l.dn_z,
                                    l.dn_qkvz,
                                    l.conv,
                                    l.dt_bias,
                                    l.ssm_a,
                                    l.dn_beta,
                                    l.dn_alpha,
                                    l.dn_beta_alpha,
                                    l.ssm_norm,
                                    l.ssm_out,
                                    l.ple_key,
                                    l.ple_value,
                                    l.ple_norm_key,
                                    l.ple_norm_query,
                                    l.ple_norm_conv,
                                    l.ple_conv,
                                    l.router,
                                    l.gate_exps,
                                    l.up_exps,
                                    l.gate_up_exps,
                                    l.down_exps,
                                    l.shexp_gate_inp,
                                    l.shexp_gate,
                                    l.shexp_up,
                                    l.shexp_down,
                                    l.ffn_gate,
                                    l.ffn_up,
                                    l.ffn_down})
            sum += planned(t, fallback);
    };
    if (block) {
        if (!d.has_mtp) return 0;
        layer(d.mtp);
        mixer(d.mtp_head_mix);
        for (const TensorInfo *t : {d.mtp_eh_proj, d.mtp_enorm, d.mtp_hnorm}) sum += planned(t, fallback);
    } else {
        for (const Qwen4Layer &l : d.layers) layer(l);
        mixer(d.head_mix);
        sum += planned(d.output, fallback);
    }
    return sum;
}

std::string GpuModel::draft_note() const {
    char b[240];
    if (mtp_auto_ == 1) snprintf(b, sizeof b, "prediction block loaded: guesses from the model itself (--no-mtp: without it, more context, slower generation)");
    else if (mtp_auto_ == 2)
        snprintf(b, sizeof b, "prediction block left out: beside it %llu tokens of context would fit, fewer than %s (--mtp loads it anyway)",
                 (unsigned long long)mtp_fit_, n_ctx_req_ > 0 ? "asked for" : "the 40,960 it is worth");
    else return "";
    return b;
}

Buffer GpuModel::table_for(const PackFormat *f) {
    if (!f || !f->needs_table) return dummy_;
    for (auto &t : tables_)
        if (t.first == f->type) return t.second;
    uint32_t count;
    const uint32_t *data = pack_table(*f, &count);
    Buffer b = dev_.alloc(count * 4ull);
    dev_.upload(b, data, count * 4ull);
    tables_.emplace_back(f->type, b);
    return b;
}

GpuModel::GpuModel(Device &dev, const GGUF &g, const Qwen4Desc &desc, int n_ctx, bool kv8, uint64_t reserve_bytes, int batch, bool allow_wmma, int mtp)
    : dev_(dev), g_(g), n_ctx_(n_ctx), kv8_(kv8) {
    q4_ = std::make_shared<Q4>();
    Q4 &q = *q4_;
    q.d = desc;
    mtp_ = mtp == k_mtp_on && desc.has_mtp;   // k_mtp_auto: decided below, when the trunk is on the card
    // This model's products are small and waited for one after the other; a Q8_0 matrix (cheap to
    // decode) is read as fast from half the workgroups, which are started sooner and leave fewer
    // partial results to sum (a token 5.41 ms instead of 5.56 on the 4-bit file, 1 to 2% on the 2-bit).
    seg_target_q8_ = 160;
    const Qwen4Desc &D = q.d;
    // The parts of the description the shared code reads.
    d_.arch = Arch::Qwen35;
    d_.name = D.name;
    d_.arch_name = g.architecture;
    d_.n_vocab = D.n_vocab;
    d_.n_embd = D.n_embd;
    d_.n_layer = D.n_layer;
    d_.n_ff = D.n_expert > 0 ? std::max(D.n_ff_shexp, 16) : D.n_ff;
    d_.n_ctx_train = D.n_ctx_train;
    d_.n_head = D.n_head;
    d_.n_head_kv = D.n_head_kv;
    d_.head_dim = D.head_dim;
    d_.norm_eps = D.norm_eps;
    d_.rope_dim = D.rope_dim;
    d_.rope_base = D.rope_base;
    d_.rope_half_split = true;
    d_.q_has_gate = true;
    d_.dn_head_dim = D.dn_head_dim;
    d_.dn_k_heads = D.dn_k_heads;
    d_.dn_v_heads = D.dn_v_heads;
    d_.dn_conv = D.dn_conv;
    d_.tok_embd = D.tok_embd;
    d_.output = D.output;
    d_.layers.resize(D.n_layer);
    for (int il = 0; il < D.n_layer; il++) d_.layers[il].recurrent = D.layers[il].recurrent;
    dn_sigmoid_ = true;
    const uint32_t n = D.n_embd, hc = D.n_stream, r = D.mix_rank;
    if (n % 64 || r % 16 || hc != 4 || D.n_expert > 256 || D.n_expert_used > 64 || (D.n_expert > 0 && D.n_ff_exp % 16) || D.n_ff_shexp % 16 ||
        (D.n_attn_layers() < D.n_layer && D.dn_head_dim != 128) || D.idx_heads * D.idx_dim > 1024 || D.idx_dim > 512 || D.rope_dim > D.head_dim)
        throw std::runtime_error("Qwen 4 dimensions outside what the GPU kernels were written for");
    dev_.note_uploads(!env(Env::NO_VERIFY));
    half_native_ = true;
    init_batching(batch, allow_wmma);
    // Attention of a batch on the matrix instructions, as for the other models; the softmax between
    // its two products applies the sparse attention's mask (attn_soft.comp, HALF_OUT MASK).
    attn_wmma_ = wmma_ && !wmma_emu_ && (!kv8_ || !env(Env::NO_ATTN_WMMA8)) && D.n_attn_layers() > 0 && D.head_dim % 64 == 0 && D.n_head / D.n_head_kv <= 8 &&
                 batch_ >= (int)k_attn_tile && !env(Env::NO_ATTN_WMMA);

    auto load_mixer = [&](const Qwen4Mixer &m, bool inject) {
        Q4Mix x;
        x.norm = load_vector(m.norm);
        x.inject = inject;
        const uint32_t lo = r + (inject ? hc : 0), lo_pad = (lo + 15) / 16 * 16;
        Stacked both;
        const TensorInfo *down = m.down_inject ? m.down_inject : m.down;
        if (!m.down_inject && inject) {
            both = stack_rows(m.down, m.inject);
            down = &both.t;
        }
        if (down->dim(1) != lo) throw std::runtime_error("unexpected stream mixer shape");
        if (lo_pad != lo) {
            const Stacked padded = pad_rows(*down, lo_pad);
            x.down = load_matrix(&padded.t);
        } else x.down = load_matrix(down);
        x.lo_rows = lo_pad;
        {
            // The up projection's rows by (element, stream) instead of (stream, element): the
            // kernels that mix the streams then have an element's gates side by side.
            const TensorInfo *up = m.up;
            const uint64_t row_bytes = up->nbytes / up->dim(1);
            if (up->dim(1) != (uint64_t)n * hc) throw std::runtime_error("unexpected stream mixer shape");
            std::vector<uint8_t> rows(up->nbytes);
            parallel_ranges(n, 64, [&](uint64_t i0, uint64_t i1) {
                for (uint64_t i = i0; i < i1; i++)
                    for (uint64_t st = 0; st < hc; st++) memcpy(&rows[(i * hc + st) * row_bytes], up->data + (st * n + i) * row_bytes, row_bytes);
            });
            TensorInfo t = *up;
            t.name += " (by element)";
            t.data = rows.data();
            x.up = load_matrix(&t);
        }
        return x;
    };
    // Every expert's matrix in one buffer, in the plane-major layout of its format; with `b`, the
    // rows of a and b interleaved (a's row 0, b's row 0, a's row 1, ...), or with `split`, the
    // first and second half of a's rows, so that the kernel can apply the activation to each pair.
    auto load_experts = [&](const TensorInfo *a, const TensorInfo *b, bool split, const PackFormat *&fmt) {
        const uint32_t n_in = (uint32_t)a->dim(0), rows_a = (uint32_t)a->dim(1), ne = (uint32_t)D.n_expert;
        const uint32_t n_out = b ? 2 * rows_a : rows_a;
        fmt = pack_format(a->type);
        if (!fmt || n_in % fmt->sb_cols || (b && b->type != a->type))
            throw std::runtime_error("tensor " + a->name + ": this weight format is not supported for expert matrices yet");
        table_for(fmt);
        const uint32_t stride = (n_out + 63) / 64 * 64;
        const uint64_t words = (uint64_t)(n_in / fmt->sb_cols) * fmt->sb_words * stride;
        if (words * 4 * ne > dev_.caps().max_storage_range) throw std::runtime_error("tensor " + a->name + " is too large for one buffer on this device");
        Buffer buf = alloc_experts(words * 4 * ne);
        uint32_t *stg = (uint32_t *)dev_.stage(words * 4 * ne), sum = 0;
        const TypeInfo *ti = type_info(a->type);
        const uint64_t row_bytes = (uint64_t)n_in / ti->block_elems * ti->block_bytes;
        std::vector<uint8_t> rows(b || split ? row_bytes * n_out : 0);
        for (uint32_t e = 0; e < ne; e++) {
            uint32_t *dst = stg + (uint64_t)e * words;
            const uint8_t *src_a = a->data + (uint64_t)e * rows_a * row_bytes;
            if (b || split) {
                const uint8_t *src_b = b ? b->data + (uint64_t)e * rows_a * row_bytes : src_a + (uint64_t)(n_out / 2) * row_bytes;
                parallel_ranges(n_out / 2, 64, [&](uint64_t r0, uint64_t r1) {
                    for (uint64_t k = r0; k < r1; k++) {
                        memcpy(&rows[2 * k * row_bytes], src_a + k * row_bytes, row_bytes);
                        memcpy(&rows[(2 * k + 1) * row_bytes], src_b + k * row_bytes, row_bytes);
                    }
                });
                sum += pack_rows(*fmt, rows.data(), n_in, 0, n_out, stride, dst);
            } else sum += pack_rows(*fmt, a->data, n_in, (uint64_t)e * n_out, n_out, stride, dst);
        }
        dev_.upload_staged(buf, words * 4 * ne, sum);
        return buf;
    };
    // A feed-forward of gate, up and down matrices into the shared layer, as the other
    // architectures keep theirs (gate and up interleaved when they can be).
    auto load_swiglu = [&](Layer &l, const TensorInfo *gate, const TensorInfo *up, const TensorInfo *down) {
        l.ffn_down = load_matrix(down);
        const PackFormat *pf = pack_format(gate->type);
        if (pf && gate->type == up->type && gate->dim(0) % pf->sb_cols == 0 && gate->dim(1) % 16 == 0 && !env(Env::NO_PAIR)) {
            const TypeInfo *ti = type_info(gate->type);
            const uint64_t row_bytes = gate->dim(0) / ti->block_elems * ti->block_bytes, rows = gate->dim(1);
            std::vector<uint8_t> both(2 * rows * row_bytes);
            for (uint64_t k = 0; k < rows; k++) {
                memcpy(&both[2 * k * row_bytes], gate->data + k * row_bytes, row_bytes);
                memcpy(&both[(2 * k + 1) * row_bytes], up->data + k * row_bytes, row_bytes);
            }
            TensorInfo t = *gate;
            t.name += " + up";
            t.dims = {gate->dim(0), 2 * rows};
            t.data = both.data();
            t.nbytes = both.size();
            t.nelems = 2 * gate->nelems;
            l.ffn_gu = load_matrix(&t);
        } else {
            l.ffn_gate = load_matrix(gate);
            l.ffn_up = load_matrix(up);
        }
    };

    layers_.resize(D.n_layer);
    q.layers.resize(D.n_layer);
    const uint32_t S = D.dn_head_dim, HV = D.dn_v_heads, C = D.dn_conv_dim(), hd = D.head_dim, nh = D.n_head, nkv = D.n_head_kv;
    auto load_layer = [&](int il) {
        const bool block = il == D.n_layer;   // the prediction block's layer
        const Qwen4Layer &ld = block ? D.mtp : D.layers[il];
        Layer &l = block ? q.mtp_l : layers_[il];
        Q4::Layer &ql = block ? q.mtp : q.layers[il];
        l.recurrent = ld.recurrent;
        ql.attn_mix = load_mixer(ld.attn_mix, true);
        ql.ffn_mix = load_mixer(ld.ffn_mix, true);
        if (ld.recurrent) {
            if (ld.dn_qkvz) {
                const TensorInfo qkv = rows_of(ld.dn_qkvz, 0, C, "qkv"), z = rows_of(ld.dn_qkvz, C, (uint64_t)HV * S, "z");
                l.wqkv = load_matrix(&qkv);
                l.wz = load_matrix(&z);
            } else {
                l.wqkv = load_matrix(ld.dn_qkv);
                l.wz = load_matrix(ld.dn_z);
            }
            if (ld.dn_beta_alpha) {
                const TensorInfo beta = rows_of(ld.dn_beta_alpha, 0, HV, "beta"), alpha = rows_of(ld.dn_beta_alpha, HV, HV, "alpha");
                l.wbeta = load_matrix(&beta);
                l.walpha = load_matrix(&alpha);
            } else {
                l.wbeta = load_matrix(ld.dn_beta);
                l.walpha = load_matrix(ld.dn_alpha);
            }
            l.ssm_out = load_matrix(ld.ssm_out);
            l.conv_w = load_vector(ld.conv);
            l.dt = load_vector(ld.dt_bias);
            l.a = load_vector(ld.ssm_a);
            l.ssm_norm = load_vector(ld.ssm_norm);
            l.state = dev_.alloc(4ull * HV * S * S);
            l.hist = dev_.alloc(4ull * C * (D.dn_conv - 1));
            state_bytes_ += l.state.size + l.hist.size;
            state_bufs_.push_back(l.state);
            state_bufs_.push_back(l.hist);
        } else {
            if (ld.wqkv) {
                const uint64_t q_out = 2ull * nh * hd, kv_out = (uint64_t)nkv * hd;
                const TensorInfo tq = rows_of(ld.wqkv, 0, q_out, "q"), tk = rows_of(ld.wqkv, q_out, kv_out, "k"),
                                 tv = rows_of(ld.wqkv, q_out + kv_out, kv_out, "v");
                l.wq = load_matrix(&tq);
                l.wk = load_matrix(&tk);
                l.wv = load_matrix(&tv);
            } else {
                l.wq = load_matrix(ld.wq);
                l.wk = load_matrix(ld.wk);
                l.wv = load_matrix(ld.wv);
            }
            l.wo = load_matrix(ld.wo);
            l.has_qk_norm = true;
            std::vector<float> both(2 * (size_t)hd);
            dequantize(ld.q_norm->type, ld.q_norm->data, both.data(), hd);
            dequantize(ld.k_norm->type, ld.k_norm->data, both.data() + hd, hd);
            l.qk_norm = dev_.alloc(both.size() * 4);
            dev_.upload(l.qk_norm, both.data(), both.size() * 4);
            if (ld.compress > 0) {
                if (q.kp && q.kp != (uint32_t)ld.compress) throw std::runtime_error("sparse attention layers with different block sizes are not supported");
                q.kp = ql.kp = (uint32_t)ld.compress;
                ql.idx_q = load_matrix(ld.idx_q);
                ql.idx_k = load_matrix(ld.idx_k);
                ql.idx_q_norm = load_vector(ld.idx_q_norm);
                ql.idx_k_norm = load_vector(ld.idx_k_norm);
                l.masked = true;
            }
        }
        if (ld.ple) {
            ql.ple_key = load_matrix(ld.ple_key);
            ql.ple_value = load_matrix(ld.ple_value);
            ql.ple_nk = load_vector(ld.ple_norm_key);
            ql.ple_nq = load_vector(ld.ple_norm_query);
            ql.ple_nc = load_vector(ld.ple_norm_conv);
            ql.ple_conv = load_vector(ld.ple_conv);
            ql.ple_hist = dev_.alloc(4ull * (D.ple_conv - 1) * D.ple_ngram * n * hc);
            state_bytes_ += ql.ple_hist.size;
            state_bufs_.push_back(ql.ple_hist);
        }
        if (ld.router) {
            ql.router = load_transposed(ld.router);
            if (ld.gate_up_exps) ql.gate_up = load_experts(ld.gate_up_exps, nullptr, true, ql.gu_fmt);
            else ql.gate_up = load_experts(ld.gate_exps, ld.up_exps, false, ql.gu_fmt);
            ql.down = load_experts(ld.down_exps, nullptr, false, ql.dn_fmt);
            std::vector<float> ones(D.n_expert, 1.0f);
            ql.ones = dev_.alloc(ones.size() * 4);
            dev_.upload(ql.ones, ones.data(), ones.size() * 4);
            if (ld.shexp_up) {
                load_swiglu(l, ld.shexp_gate, ld.shexp_up, ld.shexp_down);
                ql.shexp_gate = load_vector(ld.shexp_gate_inp);
            }
        } else load_swiglu(l, ld.ffn_gate, ld.ffn_up, ld.ffn_down);
    };
    if (env(Env::EXPERTS_HOST)) {   // Qwen 4 fits on 24 GB: in system memory only when asked (testing the offload)
        uint64_t experts = 0;
        for (const Qwen4Layer &ld : D.layers)
            for (const TensorInfo *t : {ld.gate_exps, ld.up_exps, ld.gate_up_exps, ld.down_exps}) experts += planned(t, nullptr);
        plan_expert_offload(experts, 0);
    }
    for (int il = 0; il < D.n_layer; il++) load_layer(il);
    q.head = load_mixer(D.head_mix, false);
    output_ = load_matrix(D.output);

    // The context: the paged key / value caches, and the indexer's paged caches of raw keys (a
    // row per position) and block keys (a row per block, that is a part of one per position).
    const uint64_t B = batch_cap_, hcn = (uint64_t)hc * n, U = std::max(1, D.n_expert_used), ffe = std::max(16, D.n_ff_exp), id = D.idx_dim;
    const bool block_sparse = D.has_mtp && !D.mtp.recurrent && D.mtp.compress > 0;
    int n_sparse_trunk = 0;
    for (const Q4::Layer &ql : q.layers) n_sparse_trunk += ql.kp > 0;
    const uint64_t idx_row = 4 * id;
    // A batch's expert products go by tiles of pairs of one expert, and every expert may leave up
    // to 15 places of its last tile empty.
    if (const char *e = env(Env::Q4_GROUP_MIN)) q.group_min = (uint32_t)std::max(2, atoi(e));
    const bool grouped = B >= q.group_min && D.n_expert > 0 && D.n_ff_exp % 64 == 0 && !env(Env::Q4_NO_GROUP);
    const bool xw_bufs = grouped && wmma_ && !wmma_emu_ && B >= 32 && !env(Env::Q4_NO_XW);
    const uint64_t places = grouped ? B * U + 16ull * D.n_expert : B * U;
    // the experts' buffers: activations, results, (grouped) gate and up halves, (matrix instructions) half-precision inputs
    const uint64_t expert_bytes =
        4 * places * (ffe + ffe / 16 + n + (grouped ? 2 * ffe + 1 : 0)) + (xw_bufs ? 2 * places * (n + ffe + 2ull * k_hpad) : 0) + 4 * B * (16 * 256 + 3 * U);
    // What a context costs, without the prediction block and with it: the working buffers, the
    // number of caches, and the indexer's bytes per position.
    auto fixed_for = [&](bool block) {
        return 4ull * B * (8 * hcn + 6 * n + 4 * (uint64_t)d_.n_ff + 8 * (uint64_t)nh * hd + 4 * C + id * (D.idx_heads + 1)) + expert_bytes + 4ull * D.n_vocab +
               2 * k_scores_budget + (32ull << 20) + (block ? 4ull * D.n_vocab + B * hcn * (4 + 8 + 5) : 0);
    };
    auto caches_for = [&](bool block) { return D.n_attn_layers() + (block ? 1 : 0); };
    auto per_pos_for = [&](bool block) {
        const uint64_t kp = q.kp ? q.kp : block && block_sparse ? (uint64_t)D.mtp.compress : 0;   // (the block's layer sets q.kp when it is loaded)
        return (n_sparse_trunk + (block && block_sparse ? 1 : 0)) * (idx_row + (kp ? 4 * id / kp : 0)) + (kp ? 4ull * B / kp : 0);
    };
    // The prediction block when nobody said (k_mtp_auto): loaded if the context still fits beside
    // it, the one asked for, or of a context that fills the card at least k_mtp_min_ctx tokens.
    if (mtp == k_mtp_auto && D.has_mtp) {
        n_ctx_req_ = n_ctx_;
        const uint64_t freeb = dev_.vram_free(), blk = planned_bytes(D, true);
        const uint64_t with = freeb > blk ? context_fit(freeb - blk, reserve_bytes, fixed_for(true), caches_for(true), per_pos_for(true)) : 0;
        mtp_ = with >= (uint64_t)(n_ctx_ > 0 ? n_ctx_ : k_mtp_min_ctx);
        mtp_auto_ = mtp_ ? 1 : 2;
        mtp_fit_ = with;
    }
    if (mtp_) {
        load_layer(D.n_layer);
        q.mtp_head = load_mixer(D.mtp_head_mix, false);
        q.mtp_eh = load_matrix(D.mtp_eh_proj);
        q.mtp_enorm = load_vector(D.mtp_enorm);
        q.mtp_hnorm = load_vector(D.mtp_hnorm);
    }
    const uint64_t pool_row = q.kp ? 4 * id / q.kp : 0;
    if (q.kp && (4 * id) % q.kp) throw std::runtime_error("unexpected indexer dimensions");
    // The sparse attention reads the keys of chosen blocks of q.kp positions: with four planes of
    // the key cache interleaved a block of four is whole 64-byte lines, not a quarter of each.
    key_shift_ = q.kp != 0 && q.kp % 4 == 0 && !env(Env::Q4_KEYS_BY_PLANE) ? 2 : 0;
    // The raw indexer keys are read where a block is pooled, the caches where attention chose: both may be in system memory.
    const int sparse_layers = n_sparse_trunk + (mtp_ && block_sparse ? 1 : 0);
    init_context(reserve_bytes, fixed_for(mtp_), caches_for(mtp_), per_pos_for(mtp_), sparse_layers * idx_row, sparse_layers == caches_for(mtp_));
    if (q.kp && page_ % q.kp) throw std::runtime_error("internal: pages must hold whole indexer blocks");
    size_t ci = 0;
    for (int il = 0; il < D.n_layer + (mtp_ ? 1 : 0); il++) {
        Layer &l = il == D.n_layer ? q.mtp_l : layers_[il];
        if (l.recurrent) continue;
        l.kc = caches_[ci].first;
        l.vc = caches_[ci].second;
        ci++;
        Q4::Layer &ql = il == D.n_layer ? q.mtp : q.layers[il];
        if (!ql.kp) continue;
        ql.raw = alloc_rows(idx_row, true);
        ql.pooled = dev_.alloc(pool_row * n_ctx_);
        dev_.fill_zero(ql.raw);
        dev_.fill_zero(ql.pooled);
        row_caches_.emplace_back(ql.raw, idx_row);
        row_caches_.emplace_back(ql.pooled, pool_row);
        state_bytes_ += ql.raw.size + ql.pooled.size;
        cache_bytes_ += ql.raw.size + ql.pooled.size;
    }
    if (mtp_) {
        q.mtp_h = dev_.alloc(4ull * hcn);
        dev_.fill_zero(q.mtp_h);
        state_bytes_ += q.mtp_h.size;
        state_bufs_.push_back(q.mtp_h);
    }
    // The value sums over a query's list of positions: segments of 64 entries where 40 segments
    // hold the list (2,048 positions: 33). With 17 of 128 the sums took 9.5 us and adding them up
    // 2.3, with 33 of 64 6.6 and 2.8, with 66 of 32 6.2 and 3.7.
    part_segs_ = env(Env::Q4_GATHER_SEGS) ? (uint32_t)atoi(env(Env::Q4_GATHER_SEGS)) : 40;
    alloc_activations();
    // A single token's attention scores in four segments of a head's dimensions (two where the
    // 8-bit cache's blocks of 32 leave no more), when its attention goes by lists.
    if (!env(Env::Q4_NO_GATHER) && !env(Env::ATTN_OLD) && D.head_dim % 64 == 0) {
        score_parts_ = kv8_ && D.head_dim % 128 != 0 ? 2 : 4;
        if (const char *e = env(Env::Q4_SCORE_PARTS)) score_parts_ = (uint32_t)atoi(e);
        if (score_parts_ > 1) score_parts_buf_ = dev_.alloc(4ull * (score_parts_ - 1) * D.n_head * stride_);
    }
    if (mtp_) {
        const uint64_t rows = B * hc, count = rows * 2 * n;
        q.mres = scratch(B * hcn);
        q.min = Vec{scratch(count), scratch(count / 16), Buffer{}, 0};
        if (wmma_) {
            q.min.h = dev_.alloc(2 * count + 2ull * k_hpad * (rows + k_wmma_tile) + 4);
            dev_.fill_zero(q.min.h);
        }
        draft_logits_ = scratch(D.n_vocab);
        draft_logits_host_ = dev_.alloc_host(4ull * D.n_vocab);
        const uint32_t n_cand = (D.n_vocab + 255) / 256;
        draft_cand_ = scratch(n_cand);
        draft_exact_ = scratch(n_cand);
        draft_top_host_ = dev_.alloc_host(8ull * n_cand);
    }

    q.res = scratch(B * hcn);
    q.xn = scratch_vec(B * hcn);
    q.lo = scratch(B * ((r + hc + 15) / 16 * 16));
    q.hact = scratch_vec(B * r);
    q.gate = scratch(B * hcn);
    q.inj = scratch(B * hc);
    q.ids = scratch(B * U);
    q.rpart = scratch(B * 16 * 256);
    q.wts = scratch(B * U);
    q.eact = scratch(places * ffe);
    q.eacts = scratch(places * ffe / 16);
    q.dn = scratch(places * n);
    if (grouped) {
        if (B * U > 16384) throw std::runtime_error("batch too large for the expert sort");
        q.tinfo = scratch(32 * ((B * U + 15) / 16 + 3ull * D.n_expert) + 4 * (B * U / 128 + D.n_expert + 1));
        q.xind = scratch(64);
        q.qof = scratch(B * U);
        q.xy = scratch(places * 2 * ffe);
        q.tok = scratch(places);
        if (xw_bufs) {
            q.xg = dev_.alloc(2ull * places * (n + k_hpad) + 64);
            dev_.fill_zero(q.xg);
            q.eacth = dev_.alloc(2ull * places * (ffe + k_hpad) + 64);
            dev_.fill_zero(q.eacth);
        }
    }
    q.rot = dev_.alloc_host(4ull * std::max(2, D.rope_dim) * (B + std::max<uint32_t>(q.kp, 1)));
    if (q.kp) {
        q.n_blocks = (uint32_t)n_ctx_ / q.kp;
        q.scr_stride = q.n_blocks;
        q.sel_stride = 1 + (q.n_blocks + 31) / 32;
        q.iq = scratch(B * D.idx_heads * id);
        q.ik = scratch(B * id);
        q.scr = dev_.alloc(4ull * B * q.scr_stride);
        q.idx_ind = dev_.alloc_host(16);
        q.idx_split = id % 4 == 0 && D.idx_heads <= 8 && !env(Env::Q4_IDX_OLD);
        q.sel = scratch(B * q.sel_stride);
        mask_sel_ = q.sel;
        mask_stride_ = q.sel_stride;
        mask_kpool_ = q.kp;
        if (!env(Env::Q4_NO_GATHER)) {
            // A query attends to its budget of blocks and the positions after its last whole
            // block; a tile of 16 queries to at most 16 budgets, and to no more than the context.
            const uint64_t tiles = (B + k_attn_tile - 1) / k_attn_tile, budget = (uint64_t)(D.idx_top_k / q.kp) * q.kp,
                           ctx64 = ((uint64_t)n_ctx_ + 63) / 64 * 64;
            gather_cap1_ = (uint32_t)std::min((budget + q.kp + 1 + 63) / 64 * 64, ctx64);
            if (attn_wmma_) gather_cap_ = (uint32_t)std::min((k_attn_tile * budget + q.kp + k_attn_tile + 63) / 64 * 64, ctx64);
            // as many segments of a query's list as the partial sums have room for, of at least a wave
            for (gather_seg_ = 64; (gather_cap1_ + gather_seg_ - 1) / gather_seg_ > part_segs_;) gather_seg_ *= 2;
            gather_list_ = dev_.alloc(4ull * std::max(tiles * gather_cap_, B * gather_cap1_));
            gather_cnt_ = dev_.alloc(4ull * B);
            gather_sub_ = dev_.alloc(16ull * batch_cap_);
            gather_ind_ = dev_.alloc(64ull * batch_cap_);
        }
    }
    if (D.ple_layer >= 0) {
        // A row is one or two pages and the next one is somewhere else: without this hint a page
        // fault reads the pages around it as well, nearly three times what is wanted (625 MB
        // instead of 229 MB for a text of 5,476 tokens), from a disk that gives 39,000 random
        // reads a second at any queue depth. Asking for a batch's rows ahead of reading them
        // (MADV_WILLNEED) was tried for that reason and gains nothing, and costs 1.4% once cached.
        if (!env(Env::Q4_TABLE_AROUND)) {
            const uintptr_t a0 = (uintptr_t)D.ple_table->data & ~(uintptr_t)4095, a1 = (uintptr_t)D.ple_table->data + D.ple_table->nbytes;
            madvise((void *)a0, a1 - a0, MADV_RANDOM);
        }
        std::string path;
        uint64_t off = 0;
        if (!env(Env::Q4_TABLE_LAZY) && D.ple_table->nbytes > (64ull << 20) && g.locate(*D.ple_table, path, off))
            q.warm = std::thread([path, off, bytes = D.ple_table->nbytes, stop = &q.warm_stop, busy = &q.fill_busy] {
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0) return;
                std::vector<char> buf(1 << 20);
                for (uint64_t o = 0; o < bytes && !stop->load();) {
                    if (busy->load() > 0) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        continue;
                    }
                    const ssize_t r = ::pread(fd, buf.data(), (size_t)std::min<uint64_t>(buf.size(), bytes - o), (off_t)(off + o));
                    if (r <= 0) break;
                    o += (uint64_t)r;
                }
                ::close(fd);
            });
        const uint64_t E = (uint64_t)D.ple_heads() * D.ple_head_dim;
        q.emb = scratch_vec(B * E);
        q.emb_host = dev_.alloc_host(4ull * B * E);
        q.pkey = scratch(B * hcn);
        q.pval = scratch(B * n);
        q.pgated = scratch(B * hcn);
        q.pnormed = scratch(B * hcn);
    }
    load_mark("init finished");
    if (wmma_) verify_wmma();
    if (q.xg.valid()) q4_verify_xw();
    load_mark("matrix kernels verified");
    finish_init();
}

void GpuModel::q4_trace_experts(bool on) {
    Q4 &q = *q4_;
    q.trace = on;
    q.trace_stride = (uint64_t)batch_cap_ * std::max(1, q.d.n_expert_used);
    // (one layer more: the prediction block's, see draft_choices)
    if (on && !q.ids_host.valid()) q.ids_host = dev_.alloc_host(4ull * (q.d.n_layer + 1) * q.trace_stride);
    if (on && q.kp && !q.sel_host.valid()) q.sel_host = dev_.alloc_host(4ull * (q.d.n_layer + 1) * batch_cap_ * q.sel_stride);
}

// The blocks the sparse attention chose for a token of the last batch, per layer: empty where the
// layer is not sparse or the token saw every position.
std::vector<std::vector<int>> GpuModel::q4_blocks_of(int token) {
    Q4 &q = *q4_;
    if (!q.trace) throw std::runtime_error("blocks_of needs trace_experts");
    std::vector<std::vector<int>> per_layer(q.d.n_layer);
    if (!q.sel_host.valid() || q.last_dense) return per_layer;
    const uint32_t *all = (const uint32_t *)q.sel_host.mapped;
    for (int il = 0; il < q.d.n_layer; il++) {
        if (!q.layers[il].kp) continue;
        const uint32_t *sel = all + ((uint64_t)il * batch_cap_ + token) * q.sel_stride;
        for (uint32_t b = 0; b < sel[0]; b++)
            if (sel[1 + (b >> 5)] >> (b & 31) & 1) per_layer[il].push_back((int)b);
    }
    return per_layer;
}

// With trace_experts on, after draft(): the experts and the blocks the prediction block chose.
void GpuModel::draft_choices(std::vector<int> &experts, std::vector<int> &blocks) {
    Q4 &q = *q4_;
    if (!q.trace || !mtp_) throw std::runtime_error("draft_choices needs trace_experts and a prediction block");
    experts.clear();
    blocks.clear();
    const int il = q.d.n_layer, U = q.d.n_expert_used;
    const uint32_t *ids = (const uint32_t *)q.ids_host.mapped;
    if (q.mtp.router.valid())
        for (int u = 0; u < U; u++) experts.push_back((int)ids[il * q.trace_stride + u]);
    if (!q.sel_host.valid() || q.last_dense || !q.mtp.kp) return;
    const uint32_t *sel = (const uint32_t *)q.sel_host.mapped + (uint64_t)il * batch_cap_ * q.sel_stride;
    for (uint32_t b = 0; b < sel[0]; b++)
        if (sel[1 + (b >> 5)] >> (b & 31) & 1) blocks.push_back((int)b);
}

std::vector<std::vector<int>> GpuModel::q4_experts_of(int token) {
    Q4 &q = *q4_;
    if (!q.trace) throw std::runtime_error("experts_of needs trace_experts");
    const uint32_t *ids = (const uint32_t *)q.ids_host.mapped;
    const int U = q.d.n_expert_used;
    std::vector<std::vector<int>> per_layer(q.d.n_layer);
    for (int il = 0; il < q.d.n_layer; il++)
        if (q.layers[il].router.valid())
            for (int u = 0; u < U; u++) per_layer[il].push_back((int)ids[il * q.trace_stride + (uint64_t)token * U + u]);
    return per_layer;
}

// The experts' products on the matrix instructions, checked on the device before use as
// Inkling's are (xw_check): expert 0 of one layer of each weight format.
void GpuModel::q4_verify_xw() {
    Q4 &q = *q4_;
    const Qwen4Desc &D = q.d;
    if (const char *e = env(Env::INK_XW_MIN)) q.xw_min = (uint32_t)std::max(1, atoi(e));
    std::vector<uint32_t> seen;
    std::string ok_names, bad_names;
    std::vector<const Q4::Layer *> with_experts;
    for (const Q4::Layer &l : q.layers) with_experts.push_back(&l);
    if (mtp_) with_experts.push_back(&q.mtp);
    for (const Q4::Layer *lp : with_experts) {
        const Q4::Layer &l = *lp;
        if (!l.router.valid()) continue;
        for (uint32_t down = 0; down < 2; down++) {
            const PackFormat *fmt = down ? l.dn_fmt : l.gu_fmt;
            const uint32_t key = 2 * fmt->type + down;
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
            seen.push_back(key);
            const uint32_t n_in = down ? D.n_ff_exp : D.n_embd, rows = down ? D.n_embd : 2 * D.n_ff_exp;
            const std::string name = std::string(type_info(fmt->type)->name) + (down ? " (down)" : " (gate, up)");
            double diff;
            const bool ok = xw_check(fmt, down ? l.down : l.gate_up, l.ones, n_in, rows, 0, (uint32_t)D.n_expert_used, 777 + key, &diff);
            if (env(Env::XW_TRACE)) fprintf(stderr, "[experts on the matrix instructions, %s: relative difference %.2e]\n", name.c_str(), diff);
            if (ok) {
                q.xw_ok.push_back(key);
                ok_names += std::string(ok_names.empty() ? "" : ", ") + name;
            } else bad_names += std::string(bad_names.empty() ? "" : ", ") + name;
        }
    }
    wmma_report_ += "; experts: " + (ok_names.empty() ? std::string("none") : ok_names);
    if (!bad_names.empty()) wmma_report_ += " (not: " + bad_names + ")";
}

std::vector<const GpuModel::Matrix *> GpuModel::q4_matrices() const {
    std::vector<const Matrix *> all;
    auto mixer = [&](const Q4Mix &m) {
        all.push_back(&m.down);
        all.push_back(&m.up);
    };
    for (const Q4::Layer &l : q4_->layers) {
        mixer(l.attn_mix);
        mixer(l.ffn_mix);
        for (const Matrix *m : {&l.idx_q, &l.idx_k, &l.ple_key, &l.ple_value}) all.push_back(m);
    }
    mixer(q4_->head);
    if (mtp_) {
        const Q4 &q = *q4_;
        mixer(q.mtp.attn_mix);
        mixer(q.mtp.ffn_mix);
        mixer(q.mtp_head);
        for (const Matrix *m : {&q.mtp.idx_q, &q.mtp.idx_k, &q.mtp_eh, &q.mtp_l.wq, &q.mtp_l.wk, &q.mtp_l.wv, &q.mtp_l.wo, &q.mtp_l.ffn_down, &q.mtp_l.ffn_gu,
                                &q.mtp_l.ffn_gate, &q.mtp_l.ffn_up})
            all.push_back(m);
    }
    return all;
}

// Until a context is longer than the sparse attention's budget every query attends to all it
// sees, and a batch's pass is recorded without the choice of blocks and without the mask.
bool GpuModel::q4_dense(uint32_t pos0, int n) const {
    const Q4 &q = *q4_;
    return q.kp && !env(Env::Q4_NO_DENSE) && (pos0 + (uint32_t)n) / q.kp <= (uint32_t)q.d.idx_top_k / q.kp;
}

// Lists of positions per tile of 16 queries pay once the context is several budgets long: up to
// three, the queries of a tile choose most of it between them (910 of 1,280 blocks at 5,120
// tokens of text, 1,900 of 7,552 at 30,000), and the kernels that go by a list are the slower ones
// per position (a 5,476-token text in a context of 8,192: 1% behind; level in a larger context,
// which has room for more queries at once, and ahead from 6,800 tokens on).
bool GpuModel::q4_wide(uint32_t pos0, int n) const {
    const Q4 &q = *q4_;
    return gather_cap_ != 0 && n >= (int)wmma_min_ && !q4_dense(pos0, n) && (uint64_t)pos0 + n <= 3ull * (q.d.idx_top_k / q.kp) * q.kp;
}

// The kernel that chooses a pass's blocks, by what the pass sees and not by the context's
// capacity (a token 28,672 deep in a context of 262,144 cost 5.02 ms where one of 65,536 gives
// 4.88). 0: q4_idx_take, the scores in registers, 32 blocks a lane, 131,072 positions in its
// 1,024 lanes. 1 to 3: q4_idx_far with 2, 4 and 8 words of blocks a lane, up to 1,048,576
// positions (from 131,072 on, n_top = 512 of its lanes are full, which its bound needs; a
// one-word variant below that gained nothing in the pass: 5.11 ms a token 106,496 deep either
// way, the step waits for the products there). 4: beyond, q4_idx_pick, which reads the scores
// in every pass.
int GpuModel::q4_far(uint32_t pos0, int n) const {
    const Q4 &q = *q4_;
    if (!q.kp) return 0;
    const uint32_t seen = (pos0 + (uint32_t)n) / q.kp, cap = 32u * 1024;
    if (env(Env::Q4_NO_FAR)) return seen <= cap ? 0 : 4;
    int far = 0;
    while (far < 4 && seen > (cap << far)) far++;
    // testing aid: N words a lane also where fewer or the registers would do (without its bound the kernel is right, and slow)
    if (const char *e = env(Env::Q4_FAR_WIDE))
        while (far < 3 && (1 << far) < atoi(e)) far++;
    return far;
}

// The host's part of a batch: the n-gram rows of each token, decoded, and the rotations from
// kp positions before the batch (the indexer's block keys are rotated to their first position).
const int *GpuModel::q4_sections() const { return q4_->d.rope_sections; }

bool GpuModel::batch_rope(const int32_t *tokens, int n) {
    batch_pos_.clear();
    const Seq &s = seqs_[active_];
    bool media = !s.rpos.empty();
    for (int t = 0; t < n && !media; t++) media = is_media(tokens[t]);
    if (!media || !q4_) return false;
    if (!media_) throw std::runtime_error("an image token, and no vision model to read it");
    batch_pos_.resize(n);
    const std::vector<int32_t> &prev = s.toks;
    for (int t = 0; t < n; t++) {
        const bool has_prev = t > 0 || s.len > 0;
        const int32_t pt = t > 0 ? tokens[t - 1] : has_prev && (size_t)s.len <= prev.size() ? prev[s.len - 1] : -1;
        const RopePos pp = t > 0 ? batch_pos_[t - 1] : has_prev ? rope_at(s.len - 1) : RopePos{};
        batch_pos_[t] = rope_next(media_, has_prev, pt, pp, tokens[t]);   // (checks the image tokens)
    }
    return true;
}

void GpuModel::q4_fill(const int32_t *tokens, int n, uint32_t pos0) {
    Q4 &q = *q4_;
    const Qwen4Desc &D = q.d;
    q.last_dense = q4_dense(pos0, n);
    if (q.idx_ind.valid()) {
        const uint32_t c[4] = {((pos0 + (uint32_t)n) / q.kp + 63) / 64, (uint32_t)n, 1, 0};
        memcpy(q.idx_ind.mapped, c, sizeof c);
    }
    const int kp = (int)std::max<uint32_t>(q.kp, 1), rd = D.rope_dim;
    float *rot = (float *)q.rot.mapped;
    const bool mrope = !batch_pos_.empty();
    for (int t = -kp; t < n; t++) {
        const int64_t p = (int64_t)pos0 + t;
        float *row = rot + (size_t)(t + kp) * std::max(2, rd);
        // With images, the token's three positions (M-RoPE); a position before the first is the first's.
        RopePos rp{};
        if (mrope && p >= 0) rp = t >= 0 ? batch_pos_[t] : rope_at((int)p);
        const int32_t rp3[3] = {rp.t, rp.h, rp.w};
        for (int i = 0; i < rd / 2; i++) {
            const double theta =
                (mrope ? (double)rp3[rope_component(D.rope_sections, i)] : (double)std::max<int64_t>(p, 0)) * std::pow((double)D.rope_base, -2.0 * i / rd);
            row[2 * i] = (float)std::cos(theta);
            row[2 * i + 1] = (float)std::sin(theta);
        }
    }
    if (D.ple_layer < 0) return;
    const std::vector<int32_t> &prev = seqs_[active_].toks;
    const int nh = D.ple_heads(), hd = D.ple_head_dim;
    const TypeInfo *ti = type_info(D.ple_table->type);
    const size_t row_bytes = (size_t)hd / ti->block_elems * ti->block_bytes;
    float *out = (float *)q.emb_host.mapped;
    for (int t = 0; t < n; t++)
        if ((tokens[t] < 0 && !is_media(tokens[t])) || tokens[t] >= D.n_vocab) throw std::runtime_error("token id out of range");
    // The n-gram embedding hashes an image token as <|image_pad|>.
    auto id = [&](int32_t t) { return is_media(t) ? D.image_token : t; };
    // Every row is somewhere else in a table of 10 GiB, so each is a page fault: 8,000 of them for
    // 512 tokens, 2 us each when the file is in the page cache and a read from the disk when it
    // is not. A batch's rows are fetched by several threads: a tenth of a prompt batch on one.
    std::atomic<bool> undecoded{false};
    auto fill = [&](uint64_t t0, uint64_t t1) {
        for (int t = (int)t0; t < (int)t1; t++) {
            int32_t before[8];
            int n_prev = 0;
            for (int s = 1; s < D.ple_ngram && s <= 8; s++, n_prev++) {
                const int64_t j = (int64_t)t - s;
                if (j >= 0) before[s - 1] = id(tokens[j]);
                else if ((int64_t)prev.size() + j >= 0) before[s - 1] = id(prev[prev.size() + j]);
                else break;
            }
            uint32_t rows[64];
            qwen4_ngram_rows(D, id(tokens[t]), before, n_prev, rows);
            float *e = out + (size_t)t * nh * hd;
            for (int h = 0; h < nh; h++)
                if (!dequantize(D.ple_table->type, D.ple_table->data + rows[h] * row_bytes, e + (size_t)h * hd, hd)) undecoded = true;
            if (D.ple_scale != 1.0f)
                for (int i = 0; i < nh * hd; i++) e[i] *= D.ple_scale;
        }
    };
    q.fill_busy++;   // the background read of the table waits
    if (n >= 32 && !env(Env::Q4_FILL_SERIAL)) parallel_ranges((uint64_t)n, 8, fill);
    else fill(0, (uint64_t)n);
    q.fill_busy--;
    if (undecoded) throw std::runtime_error("no decoder for the n-gram table");
}

// A stream mixer for T tokens of `res`: into `out`, the block's input with its block sums (and
// half-precision copy with `halves`); the inject weights into q.inj if the mixer has them.
// `normed`: the streams are normalised already (q4_resnorm, with the residual before this mixer).
// Each step adds up the partial results of the product before it, and for a single token the
// up projection applies the mixing itself: four steps in a row, where the first version had
// eight (the residual, the norm, two products, their two sums, the activation and the mixing),
// 81 times per token.
void GpuModel::q4_mix(Pass &pass, const Buffer &res, uint32_t T, const Q4Mix &m, const Vec &out, bool halves, bool normed) {
    Program &p = pass.p;
    Q4 &q = *q4_;
    const uint32_t n = d_.n_embd, hc = q.d.n_stream, r = q.d.mix_rank, t16 = (T + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile;
    p.label("mix");
    if (!normed) {
        struct {
            uint32_t n, segs, seg_stride;
            float eps;
            uint32_t flags, wgroups;
        } pn{n, 0, 0, d_.norm_eps, halves ? 1u : 0u, hc};
        p.dispatch(dev_.pipeline("norm2"), {W(res), R(dummy_), R(m.norm), W(q.xn.v), W(q.xn.s), W(halves ? q.xn.h : dummy_)}, &pn, sizeof pn, T * hc);
    }
    matmul(p, m.down, q.xn, q.lo, T);
    const Parts lo = take_parts(q.lo);
    struct {
        uint32_t r, hc, lo_stride, flags, segs, seg_stride;
    } pa{r, hc, m.lo_rows, m.inject ? 1u : 0u, lo.segs, lo.stride};
    p.dispatch(dev_.pipeline("q4_hcact"), {R(lo.buf), W(q.hact.v), W(q.hact.s), W(q.inj)}, &pa, sizeof pa, (r + (m.inject ? hc : 0) + 63) / 64, T);
    if (halves) to_half(p, q.hact, r, t16);
    if (T == 1 && m.up.fmt && m.up.chunks.size() == 1 && !env(Env::Q4_NO_MIXUP)) {
        PcMatvecQ pc{m.up.n_in / m.up.fmt->sb_cols, m.up.stride(0), m.up.chunk_rows[0], 0, 0};
        p.dispatch(dev_.pipeline(std::string("mixup") + (m.up.fmt->kernel + 6), {}, wave_single()),
                   {R(m.up.chunks[0]), R(q.hact.v), R(q.hact.s), W(out.v), R(dummy_), R(table_for(m.up.fmt)), R(q.xn.v), W(out.s)}, &pc, sizeof pc,
                   (m.up.chunk_rows[0] + 63) / 64);
    } else {
        matmul(p, m.up, q.hact, q.gate, T);
        const Parts g = take_parts(q.gate);
        struct {
            uint32_t n, segs, seg_stride;
        } pm{n, g.segs, g.stride / 4};
        p.dispatch(dev_.pipeline("q4_hcmix"), {R(q.xn.v), R(g.buf), W(out.v), W(out.s)}, &pm, sizeof pm, n / 64, T);
    }
    if (halves) to_half(p, out, n, t16);
}

// A guess that was wrong from token `kept` on (eval_guess): the n-gram embedding's history, put
// back to before the guess by the caller, moved on by the kept tokens. What the convolution read
// for them is still where the guess's pass left it; its sums go to a scratch buffer.
void GpuModel::q4_guess_replay(Program &p, int kept) {
    Q4 &q = *q4_;
    const Qwen4Desc &D = q.d;
    const uint32_t hcn = (uint32_t)d_.n_embd * D.n_stream;
    for (int il = 0; il < D.n_layer; il++) {
        if (!D.layers[il].ple) continue;
        struct {
            uint32_t C, K, dil, n_tokens;
        } pc{hcn, (uint32_t)D.ple_conv, (uint32_t)D.ple_ngram, (uint32_t)kept};
        p.dispatch(dev_.pipeline("q4_ple_conv"), {R(q.pgated), R(q.pnormed), R(q.layers[il].ple_conv), W(q.layers[il].ple_hist), W(q.pkey)}, &pc, sizeof pc,
                   (hcn + 63) / 64);
    }
    // The prediction block pairs the next token with the trunk's streams at the last kept one,
    // which the guess's pass left in their rows.
    if (mtp_) p.copy(q.res.sub(4ull * (kept - 1) * hcn, 4ull * hcn), q.mtp_h);
}

// The forward pass of a Qwen 4 model for N tokens.
// The prediction block's streams for the batch (q.mres): each a projection of the token's
// embedding and of that stream as the trunk left it one position back, both normalised
// (q4_mtp_in.comp). One product over all (token, stream) rows.
void GpuModel::q4_mtp_input(Pass &pass) {
    Program &p = pass.p;
    Q4 &q = *q4_;
    const uint32_t n = d_.n_embd, hc = q.d.n_stream, T = pass.N * hc;
    p.label("mtp");
    struct {
        uint32_t n, hc;
        float eps;
    } pc{n, hc, d_.norm_eps};
    p.dispatch(dev_.pipeline("q4_mtp_in"), {R(embd_), R(q.res), R(q.mtp_h), R(q.mtp_enorm), R(q.mtp_hnorm), W(q.min.v), W(q.min.s)}, &pc, sizeof pc, 2 * T);
    if (use_wmma(q.mtp_eh, T)) to_half(p, q.min, 2 * n, (T + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile);
    matmul(p, q.mtp_eh, q.min, q.mres, T);
}

// The block alone for the token that follows what has been evaluated: its caches at that position
// (the pass that evaluates the token writes the same there again), and its logits.
// which: 0 the whole projection, 1 the coarse one, 2 the coarse one with the candidates' rows exactly.
void GpuModel::run_draft(int32_t next, int which) {
    if (!mtp_) throw std::runtime_error("this model was loaded without a multi-token-prediction block");
    Q4 &q = *q4_;
    const int n_past = seqs_[active_].len;
    if (n_past + 1 > n_ctx_) throw std::runtime_error("context is full");
    take_pages((uint32_t)n_past, 1);
    prep_batch(&next, 1, (uint32_t)n_past);
    const bool dense = q4_dense((uint32_t)n_past, 1);
    auto &slot = drafts_[(dense ? 0 : 1) + 2 * which];
    if (!slot) {
        slot = std::make_unique<Program>(dev_);
        Program &p = *slot;
        Pass pass{p, 1, false, 0, false, k_wmma_tile, dense};
        seg_ = !env(Env::NO_SEG);
        watch_sums(p);
        q4_mtp_input(pass);
        bool normed = false;
        q4_layer(pass, q.d.n_layer, q.mres, normed, nullptr);
        q4_mix(pass, q.mres, 1, q.mtp_head, act_.h_last, false, false);
        p.label("output");
        coarse_ = which != 0;
        matmul(p, output_, act_.h_last, draft_logits_, 1);
        coarse_ = false;
        flush_sums(p);
        if (which == 2) {
            const uint32_t nv = (uint32_t)d_.n_vocab, n_cand = (nv + 255) / 256;
            p.dispatch(dev_.pipeline("q4_topwg"), {R(draft_logits_), W(draft_cand_)}, &nv, sizeof nv, n_cand);
            const Matrix &m = output_;
            uint32_t row0 = 0;
            for (size_t c = 0; c < m.chunks.size(); c++) {
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, m.stride(c), m.chunk_rows[c], row0, 0, 0, 0, 0, n_cand};
                p.dispatch(dev_.pipeline(std::string("rows") + (m.fmt->kernel + 6)),
                           {R(m.chunks[c]), R(act_.h_last.v), R(act_.h_last.s), W(draft_exact_), R(dummy_), R(dummy_), R(draft_cand_)}, &pc, sizeof pc,
                           (n_cand + 63) / 64);
                row0 += m.chunk_rows[c];
            }
            p.copy(draft_cand_, draft_top_host_.sub(0, 4ull * n_cand));
            p.copy(draft_exact_, draft_top_host_.sub(4ull * n_cand, 4ull * n_cand));
        } else p.copy(draft_logits_, draft_logits_host_);
        seg_ = false;
        p.before_step = nullptr;
        p.finish();
    }
    slot->run();
}

bool GpuModel::draft_coarse() const { return mtp_ && output_.fmt && output_.fmt->type == T_Q6_K && !env(Env::Q4_DRAFT_EXACT); }

const float *GpuModel::draft(int32_t next, bool coarse) {
    run_draft(next, coarse ? 1 : 0);
    return (const float *)draft_logits_host_.mapped;
}

int32_t GpuModel::draft_top(int32_t next) {
    if (!draft_coarse()) return argmax(draft(next), d_.n_vocab);
    run_draft(next, 2);
    const uint32_t n_cand = ((uint32_t)d_.n_vocab + 255) / 256;
    const uint32_t *cand = (const uint32_t *)draft_top_host_.mapped;
    const float *exact = (const float *)draft_top_host_.mapped + n_cand;
    uint32_t best = 0;
    for (uint32_t i = 1; i < n_cand; i++)
        if (exact[i] > exact[best] || (exact[i] == exact[best] && cand[i] < cand[best])) best = i;
    return (int32_t)cand[best];
}

// One layer on the streams `res`: the n-gram embedding if it is this layer's, the token mixer
// (attention with its indexer, or the delta-net), and the feed-forward. il = n_layer is the
// prediction block's layer, on its own streams. `after`: the mixer that follows at once, if any;
// `normed`: whether the streams come normalised for this layer's first mixer, and on return
// whether they are for the next.
void GpuModel::q4_layer(Pass &pass, int il, const Buffer &res, bool &normed, const Q4Mix *after) {
    Program &p = pass.p;
    Q4 &q = *q4_;
    const Qwen4Desc &D = q.d;
    Act &a = act_;
    const bool block = il == D.n_layer, dense = pass.dense;
    const Qwen4Layer &ld = block ? D.mtp : D.layers[il];
    Layer &l = block ? q.mtp_l : layers_[il];
    Q4::Layer &ql = block ? q.mtp : q.layers[il];
    const uint32_t N = pass.N, n = d_.n_embd, hc = D.n_stream, U = D.n_expert_used, ne = D.n_expert, hcn = n * hc;
    // A block's output (act_.a, or the experts' weighted sum and the shared expert) added back to
    // the streams. With `next`, the mixer that follows at once, the same step normalises the
    // streams for it; returns whether it did.
    auto residual = [&](const Q4::Layer &ql, bool experts, bool grouped, const Q4Mix *next) {
        p.label("residual");
        const bool shexp = experts && ql.shexp_gate.valid();
        // Without a mixer to follow at once (before the n-gram embedding, before the prediction
        // block or the logits), a single token and a small batch take the same kernel with this
        // layer's mixer's weights, and nothing reads the normalised streams: q4_combine waits
        // for one load per expert and needs the block's partial results added up before it, 18
        // us for the two steps where this one is 3.
        const bool small = !pass.halves && N < q.group_min && U <= 8 && !env(Env::Q4_RESNORM16);
        if ((next || (small && !env(Env::Q4_COMBINE))) && !env(Env::Q4_NO_RESNORM)) {
            const Parts pa = !experts || shexp ? take_parts(a.a) : Parts{dummy_, 0, 0};
            struct {
                uint32_t n, segs, seg_stride;
                float eps;
                uint32_t flags, hc, used;
            } pc{n, pa.segs, pa.stride, d_.norm_eps, (pass.halves ? 1u : 0u) | (experts ? 2u : 0u) | (shexp ? 12u : 0u) | (grouped ? 16u : 0u), hc, U};
            // four elements per lane where the step is waited for and not a matter of throughput
            const bool el4 = small && pa.segs <= 16;
            p.dispatch(dev_.pipeline(el4 ? "q4_resnorm4" : "q4_resnorm"),
                       {W(res), R(pa.buf), R(next ? next->norm : ql.attn_mix.norm), W(q.xn.v), W(q.xn.s), W(pass.halves ? q.xn.h : dummy_), R(q.inj),
                        R(experts ? q.dn : dummy_), R(experts ? q.wts : dummy_), R(grouped ? q.qof : dummy_), R(shexp ? a.h.v : dummy_),
                        R(shexp ? ql.shexp_gate : dummy_)},
                       &pc, sizeof pc, N * hc);
            return next != nullptr;
        }
        struct {
            uint32_t n, hc, used, flags;
        } pb{n, hc, experts ? U : 0u, experts ? 1u | (shexp ? 6u : 0u) | (grouped ? 8u : 0u) : 0u};
        p.dispatch(dev_.pipeline("q4_combine"),
                   {W(res), R(!experts || shexp ? a.a : dummy_), R(q.inj), R(experts ? q.dn : dummy_), R(experts ? q.wts : dummy_), R(shexp ? a.h.v : dummy_),
                    R(shexp ? ql.shexp_gate : dummy_), R(grouped ? q.qof : dummy_)},
                   &pb, sizeof pb, N);
        return false;
    };
    if (ld.ple) {
        // The n-gram embedding, added to the streams before the layer's blocks.
        p.label("ngram");
        const uint32_t E = (uint32_t)(D.ple_heads() * D.ple_head_dim);
        p.copy(q.emb_host.sub(0, 4ull * N * E), q.emb.v.sub(0, 4ull * N * E));
        const uint32_t nb = N * E / 16;
        p.dispatch(dev_.pipeline("blocksum"), {R(q.emb.v), W(q.emb.s)}, &nb, sizeof nb, (nb + 63) / 64);
        if (pass.halves) to_half(p, q.emb, E, pass.n16);
        matmul(p, ql.ple_key, q.emb, q.pkey, N);
        matmul(p, ql.ple_value, q.emb, q.pval, N);
        struct {
            uint32_t n, hc;
            float eps;
        } pg{n, hc, d_.norm_eps};
        p.dispatch(dev_.pipeline("q4_ple_gate"), {R(q.pkey), R(res), R(q.pval), R(ql.ple_nk), R(ql.ple_nq), R(ql.ple_nc), W(q.pgated), W(q.pnormed)}, &pg,
                   sizeof pg, hc, N);
        struct {
            uint32_t C, K, dil, n_tokens;
        } pc{hcn, (uint32_t)D.ple_conv, (uint32_t)D.ple_ngram, N};
        p.dispatch(dev_.pipeline("q4_ple_conv"), {R(q.pgated), R(q.pnormed), R(ql.ple_conv), W(ql.ple_hist), W(res)}, &pc, sizeof pc, (hcn + 63) / 64);
    }
    // The token mixer.
    q4_mix(pass, res, N, ql.attn_mix, a.h, pass.halves, normed);
    if (l.recurrent) record_delta_net(pass, l);
    else {
        if (ql.kp) {
            // The indexer: the keys into their caches, the blocks completed by the batch, and for
            // each query that sees more blocks than its budget, the choice of blocks.
            p.label("indexer");
            matmul(p, ql.idx_k, a.h, q.ik, N);
            // the queries' product beside the keys', so that their sums are one step and the keys'
            // pooling and the queries' rotation another (in turn they were five)
            if (!dense) matmul(p, ql.idx_q, a.h, q.iq, N);
            // A single token: the indexer's steps hardly read memory and each is waited for, while
            // the attention's own products wait for nothing but the layer's input. So the key and
            // value products go beside the indexer's (their sums are then one step with its sums),
            // and of the query's product, 18 MB, the first rows go beside the query's rotation
            // (7 us with nothing else to do) and the rest beside the choice of blocks (12 us):
            // 28,672 tokens into a text the five steps before the attention take 45 us, not 51.
            // More of the product beside the indexer's products or beside the scores, which read
            // the block keys, was slower. For Q8_0 only, whose product is as long as its reading:
            // a Q6_K workgroup (the 2-bit file's) takes 16 us for its columns however few rows are
            // dispatched, so two pieces took 32 us where the whole takes 24.
            const bool early = N == 1 && l.wq.fmt && l.wq.fmt->type == T_Q8_0 && l.wq.chunks.size() == 1 && !env(Env::Q4_Q_WHOLE);
            if (early) {
                p.label("attn.k/v");
                matmul(p, l.wk, a.h, a.kraw, N);
                matmul(p, l.wv, a.h, a.vraw, N);
                pass.kv_done = true;
                p.label("indexer");
                flush_sums(p);
            }
            struct {
                uint32_t d, kp, rope_dim, page_shift;
                float eps;
            } pp{(uint32_t)D.idx_dim, ql.kp, (uint32_t)D.rope_dim, page_shift_, d_.norm_eps};
            p.dispatch(dev_.pipeline("q4_idx_pool"), {R(ctl_), R(q.ik), W(ql.raw), W(ql.pooled), R(ql.idx_k_norm), R(q.rot), R(pt_)}, &pp, sizeof pp, N);
            struct {
                uint32_t heads, d, kp, n_top, rope_dim, page_shift, scr_stride, sel_stride;
                float eps, scale;
                uint32_t ucap;
            } ps{(uint32_t)D.idx_heads, (uint32_t)D.idx_dim, ql.kp,       (uint32_t)D.idx_top_k / ql.kp,      (uint32_t)D.rope_dim, page_shift_,
                 q.scr_stride,          q.sel_stride,        d_.norm_eps, 1.0f / std::sqrt((float)D.idx_dim), gather_cap1_};
            // The attention kernels that take a list of positions per query (one token, small batches) get it from the selection.
            pass.lists = !dense && q.idx_split && gather_cap1_ != 0 && !(attn_wmma_ && N >= wmma_min_);
            if (dense) {
                // nothing to choose: every query of the batch attends to all it sees
            } else if (q.idx_split) {
                struct {
                    uint32_t heads, d, kp, n_top, rope_dim;
                    float eps;
                } pq{ps.heads, ps.d, ps.kp, ps.n_top, ps.rope_dim, ps.eps};
                p.dispatch(dev_.pipeline("q4_idx_query"), {R(ctl_), W(q.iq), R(ql.idx_q_norm), R(q.rot)}, &pq, sizeof pq, N);
                if (early) {
                    uint32_t share = 55;
                    if (const char *e = env(Env::Q4_QSPLIT)) share = (uint32_t)atoi(e);
                    const uint32_t groups = matmul_group_count(l.wq), g1 = std::min(groups - 1, groups * share / 100);
                    p.label("attn.q");
                    matmul_groups(p, l.wq, a.h, a.qfull, 0, g1);
                    pass.q_done = g1;
                    p.label("indexer");
                }
                struct {
                    uint32_t kp, n_top, page_shift, scr_stride;
                    float scale;
                } pc{ps.kp, ps.n_top, ps.page_shift, ps.scr_stride, ps.scale};
                if (N == 1 && !env(Env::Q4_SCORE_INDIRECT))
                    p.dispatch(dev_.pipeline("q4_idx_score", {ps.heads, ps.d}), {R(ctl_), R(q.iq), R(ql.pooled), R(pt_), W(q.scr)}, &pc, sizeof pc,
                               ((uint32_t)n_ctx_ / ql.kp + 63) / 64);
                else
                    p.dispatch_indirect(dev_.pipeline("q4_idx_score", {ps.heads, ps.d}), {R(ctl_), R(q.iq), R(ql.pooled), R(pt_), W(q.scr)}, &pc, sizeof pc,
                                        q.idx_ind.sub(0, 12));
                // a lane per 32 blocks of the context where 1,024 lanes are enough for that (q4_idx_take.comp)
                const uint32_t words = ((uint32_t)n_ctx_ / ql.kp + 31) / 32, lanes = words <= 256 ? 256 : words <= 512 ? 512 : 1024;
                const int far = env(Env::Q4_PICK_SCAN) ? 4 : pass.far;   // (see q4_far)
                const std::string kernel = far == 0 ? "q4_idx_take" : far == 4 ? "q4_idx_pick" : "q4_idx_far" + std::to_string(1 << far);
                const std::vector<uint32_t> spec = far == 0 ? std::vector<uint32_t>{lanes} : std::vector<uint32_t>{};
                if (pass.lists)
                    p.dispatch(dev_.pipeline(kernel + "_l", spec), {R(ctl_), R(q.scr), W(q.sel), W(gather_list_), W(gather_cnt_)}, &ps, sizeof ps, N);
                else p.dispatch(dev_.pipeline(kernel, spec), {R(ctl_), R(q.scr), W(q.sel)}, &ps, sizeof ps, N);
            } else {
                p.dispatch(dev_.pipeline("q4_idx_select"), {R(ctl_), R(q.iq), R(ql.idx_q_norm), R(q.rot), R(ql.pooled), R(pt_), W(q.scr), W(q.sel)}, &ps,
                           sizeof ps, N);
            }
            if (q.trace && !dense)
                p.copy(q.sel.sub(0, 4ull * N * q.sel_stride), q.sel_host.sub(4ull * il * batch_cap_ * q.sel_stride, 4ull * N * q.sel_stride));
        }
        record_attention(pass, l);
    }
    normed = residual(ql, false, false, &ql.ffn_mix);
    // The feed-forward: experts and the shared expert, or a dense one.
    q4_mix(pass, res, N, ql.ffn_mix, a.h, pass.halves, normed);
    if (!ql.router.valid()) {
        record_swiglu(pass, l);
        normed = residual(ql, false, false, after);
        return;
    }
    p.label("experts");
    const float scale = D.expert_scale != 0.0f ? D.expert_scale : 1.0f;
    // The shared expert of a single token, and of a batch too small for the sort by expert
    // (a guess of two 7.3 ms instead of 7.5), goes along with the routed ones, step by step: every step
    // that reads what the one before it wrote waits for everything recorded so far, so the
    // two chains (route, pick, gate and up, down; and gate and up, activation, down) take
    // four waits side by side and six one after the other.
    const bool shexp = ql.shexp_gate.valid(), along = shexp && (N == 1 || N < q.group_min) && !env(Env::Q4_SHEXP_AFTER);
    if (env(Env::Q4_ROUTE_OLD)) {
        PcRoute pr{ne, U, scale, 2u, n};
        p.dispatch(dev_.pipeline("ink_route"), {R(a.h.v), R(ql.router), R(dummy_), W(q.ids), W(q.wts)}, &pr, sizeof pr, N);
        if (along) record_swiglu(pass, l, 3, true);
    } else {
        // the router's product in 16 column segments, then the choice
        struct {
            uint32_t n_expert, n, segs;
        } pv{ne, n, 16};
        p.dispatch(dev_.pipeline("q4_route"), {R(a.h.v), R(ql.router), W(q.rpart)}, &pv, sizeof pv, 16, N);
        if (along) record_swiglu(pass, l, 1, true);
        struct {
            uint32_t n_expert, used;
            float scale;
        } pk{ne, U, scale};
        p.label("experts");
        p.dispatch(dev_.pipeline(U <= 8 && !env(Env::Q4_PICK_ALL) ? "q4_route_pick8" : "q4_route_pick"), {R(q.rpart), W(q.ids), W(q.wts)}, &pk, sizeof pk, N);
        if (along) record_swiglu(pass, l, 2, true);
    }
    p.label("experts");
    if (q.trace) p.copy(q.ids.sub(0, 4ull * N * U), q.ids_host.sub(4ull * il * q.trace_stride, 4ull * N * U));
    const uint32_t ff = D.n_ff_exp, rows = 2 * ff, stride = (rows + 63) / 64 * 64, dstride = (n + 63) / 64 * 64;
    // Sorting the pairs by expert pays from about 48 tokens on: below that few pairs share
    // an expert, and the sort and its lists are steps a small batch waits for (a guess of
    // two tokens 7.3 ms instead of 8.6, batches of 16 at 1,099 tok/s instead of 764; at 48
    // the 4-bit file is level and the 2-bit one 12% ahead sorted; at 64, 2,063 against 1,980).
    const bool grouped = N >= q.group_min && q.tinfo.valid();
    if (grouped) {
        // A batch: the pairs are sorted by expert, and each expert's weights are read once for
        // the tokens that chose it, as Inkling's are (GpuModel::ink_experts). One pair at a
        // time, the two products were 90 of the 222 ms of a 256-token batch on a 7900 XTX.
        // The tile lists: of 16 first (at most one per 16 pairs and one more per expert), then of
        // 8 and of 4 (one per expert each), then the groups of an expert's tiles of 16 that go
        // to the matrix instructions instead, which decode an expert once per 128 pairs.
        const uint32_t o8 = 32 * ((N * U + 15) / 16 + ne), o4 = o8 + 32 * ne, ow = o4 + 32 * ne;
        auto xw_ok = [&](const PackFormat *f, uint32_t down) { return std::find(q.xw_ok.begin(), q.xw_ok.end(), 2 * f->type + down) != q.xw_ok.end(); };
        const bool xw = pass.halves && q.xg.valid() && xw_ok(ql.gu_fmt, 0) && xw_ok(ql.dn_fmt, 1);
        struct {
            uint32_t n_pairs, used, n_expert, gx0, gx1, gx2, o8, o4, ow, wmin, gw0, gw2, gxg, flags;
        } pg{N * U,
             U,
             ne,
             stride / 64,
             (ff + 63) / 64,
             dstride / 64,
             o8,
             o4,
             ow,
             xw ? q.xw_min : 0xFFFFu,
             rows / 32,
             n / 32,
             ((n + 7) / 8 + 63) / 64,
             env(Env::INK_XW_NOPAD) ? 1u : 0u};
        p.dispatch(dev_.pipeline("ink_group"), {R(q.ids), W(q.tinfo), W(q.xind), W(q.qof), W(q.tok)}, &pg, sizeof pg, 1);
        const Buffer groups = q.tinfo.sub(4ull * ow, 4ull * 4 * (N * U / 128 + ne + 1));
        if (xw) {
            struct {
                uint32_t n, stride, n_tokens;
            } pc{n / 8, (n + k_hpad) / 8, N};
            p.dispatch_indirect(dev_.pipeline("ink_gather"), {R(a.h.h), R(q.tok), W(q.xg)}, &pc, sizeof pc, q.xind.sub(16ull * 9, 12));
            PcXw pw{n / ql.gu_fmt->sb_cols, stride, rows, 0, 0, 0, n + k_hpad, 0, rows};
            p.dispatch_indirect(dev_.pipeline(std::string("xw") + (ql.gu_fmt->kernel + 6), {}, 32),
                                {R(ql.gate_up), R(q.xg), R(dummy_), W(q.xy), R(ql.ones), R(table_for(ql.gu_fmt)), R(groups)}, &pw, sizeof pw,
                                q.xind.sub(16ull * 7, 12));
        }
        const Buffer lists[3] = {q.tinfo.sub(0, 4ull * o8), q.tinfo.sub(4ull * o8, 4ull * 32 * ne), q.tinfo.sub(4ull * o4, 4ull * 32 * ne)};
        const char *sizes[3] = {"xtile", "xtile8", "xtile4"};
        PcExpert pe{n / ql.gu_fmt->sb_cols, stride, rows, 0, 0u, U, n, n / 16, 0, 0};
        for (int c = 0; c < 3; c++)
            p.dispatch_indirect(dev_.pipeline(std::string(sizes[c]) + (ql.gu_fmt->kernel + 6)),
                                {R(ql.gate_up), R(a.h.v), R(a.h.s), W(q.xy), R(ql.ones), R(table_for(ql.gu_fmt)), R(lists[c])}, &pe, sizeof pe,
                                q.xind.sub(16ull * c, 12));
        struct {
            uint32_t n_ff;
            float beta, lb;
            uint32_t h_stride;
        } pa{ff, 0.0f, 0.0f, xw ? ff + k_hpad : 0u};
        p.dispatch_indirect(dev_.pipeline("ink_act"), {R(q.xy), W(q.eact), W(q.eacts), W(xw ? q.eacth : dummy_)}, &pa, sizeof pa, q.xind.sub(48, 12));
        if (xw) {
            PcXw pw{ff / ql.dn_fmt->sb_cols, dstride, n, 0, 0, 0, ff + k_hpad, 0, n};
            p.dispatch_indirect(dev_.pipeline(std::string("xw") + (ql.dn_fmt->kernel + 6), {}, 32),
                                {R(ql.down), R(q.eacth), R(dummy_), W(q.dn), R(ql.ones), R(table_for(ql.dn_fmt)), R(groups)}, &pw, sizeof pw,
                                q.xind.sub(16ull * 8, 12));
        }
        PcExpert pd{ff / ql.dn_fmt->sb_cols, dstride, n, 0, 2u, U, ff, ff / 16, 0, 0};
        for (int c = 0; c < 3; c++)
            p.dispatch_indirect(dev_.pipeline(std::string(sizes[c]) + (ql.dn_fmt->kernel + 6)),
                                {R(ql.down), R(q.eact), R(q.eacts), W(q.dn), R(ql.ones), R(table_for(ql.dn_fmt)), R(lists[c])}, &pd, sizeof pd,
                                q.xind.sub(64ull + 16ull * c, 12));
    } else {
        PcExpert pe{n / ql.gu_fmt->sb_cols, stride, rows, 0, 0u, U, n, n / 16};
        // A single token: each row's columns in four parts (its experts' 128 workgroups otherwise walk all
        // the columns alone: 20 us, 15.5 in parts). From two tokens on there are waves enough, and the
        // parts cost more than they give (a batch of 8 at 792 tok/s against 818).
        p.dispatch(dev_.pipeline(std::string(N > 1 || env(Env::Q4_PAIR_WHOLE) ? "expertpair" : "expertpair4") + (ql.gu_fmt->kernel + 6)),
                   {R(ql.gate_up), R(a.h.v), R(a.h.s), W(q.eact), R(ql.ones), R(table_for(ql.gu_fmt)), R(q.ids), W(q.eacts)}, &pe, sizeof pe, stride / 64, U,
                   N);
        if (along) record_swiglu(pass, l, 4, true);
        p.label("experts");
        PcExpert pd{ff / ql.dn_fmt->sb_cols, dstride, n, 0, 2u, U, ff, ff / 16};
        p.dispatch(dev_.pipeline(std::string("expert") + (ql.dn_fmt->kernel + 6)),
                   {R(ql.down), R(q.eact), R(q.eacts), W(q.dn), R(ql.ones), R(table_for(ql.dn_fmt)), R(q.ids)}, &pd, sizeof pd, dstride / 64, U, N);
    }
    if (shexp && !along) record_swiglu(pass, l);
    normed = residual(ql, true, grouped, after);
}

void GpuModel::record_qwen4(Program &p, uint32_t N, bool all_logits, uint32_t attn_subs, bool no_logits, bool dense, bool wide, int far) {
    Q4 &q = *q4_;
    const Qwen4Desc &D = q.d;
    Pass pass{p, N, all_logits, attn_subs, wmma_ && !wmma_ok_.empty() && N >= wmma_min_, (N + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile, dense};
    pass.wide = wide;
    pass.far = far;
    Act &a = act_;
    const uint32_t n = d_.n_embd, hc = D.n_stream, hcn = n * hc;
    // Every stream starts as the token's embedding.
    std::vector<VkBufferCopy> spread;
    for (uint32_t t = 0; t < N; t++)
        for (uint32_t s = 0; s < hc; s++) spread.push_back({4ull * t * n, 4ull * (t * hc + s) * n, 4ull * n});
    p.copy_many(embd_, q.res, spread);
    seg_ = !env(Env::NO_SEG);
    watch_sums(p);
    bool normed = false;   // the streams are normalised for the next mixer already
    for (int il = 0; il < D.n_layer; il++) {
        // A large batch goes to the card in four parts: a submission must stay well under the two
        // seconds the kernel driver allows one (batch_limit counts on this).
        if (N > 128 && il > 0 && il % std::max(1, (D.n_layer + 3) / 4) == 0) {
            flush_sums(p);
            p.split();
        }
        // The mixer after this layer's feed-forward, if it follows at once.
        // After the last layer that is the output's, where it follows at once and for every token.
        const bool head_next = il + 1 == D.n_layer && !mtp_ && !no_logits && (all_logits || N == 1);
        const Q4Mix *after = il + 1 < D.n_layer && !D.layers[il + 1].ple ? &q.layers[il + 1].attn_mix : head_next ? &q.head : nullptr;
        q4_layer(pass, il, q.res, normed, after);
    }
    if (mtp_) {
        // The prediction block sees every position: its streams from this batch's tokens and
        // the trunk's streams one position back, its layer, and the last position's streams
        // kept for the first token of the next pass.
        q4_mtp_input(pass);
        normed = false;
        q4_layer(pass, D.n_layer, q.mres, normed, nullptr);
        p.copy(q.res.sub(4ull * (N - 1) * hcn, 4ull * hcn), q.mtp_h);
    }
    if (all_logits) {
        // A guess (eval_guess): the logits after every token, one read of the output projection for all of them.
        q4_mix(pass, q.res, N, q.head, a.h, pass.halves, normed);
        p.label("output");
        matmul(p, output_, a.h, logits_all_, N);
        flush_sums(p);
        if (top_active()) record_top(p, logits_all_, N, d_.n_vocab);
        else p.copy(logits_all_.sub(0, 4ull * N * d_.n_vocab), logits_all_host_.sub(0, 4ull * N * d_.n_vocab));
    } else if (no_logits) flush_sums(p);
    else {
        // The last mixer is the output norm; the logits of the last token.
        q4_mix(pass, q.res.sub(4ull * (N - 1) * hcn, 4ull * hcn), 1, q.head, a.h_last, false, normed && N == 1);
        p.label("output");
        matmul(p, output_, a.h_last, a.logits, 1);
        flush_sums(p);
        if (top_active()) record_top(p, a.logits, 1, d_.n_vocab);
        else p.copy(a.logits, logits_host_);
    }
    seg_ = false;
    p.before_step = nullptr;
}

}  // namespace gfx
