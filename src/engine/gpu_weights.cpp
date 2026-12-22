// GPU engine: uploading weights and allocating the activations.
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

Buffer GpuModel::load_vector(const TensorInfo *t) {
    std::vector<float> v(t->nelems);
    if (!dequantize(t->type, t->data, v.data(), t->nelems)) throw std::runtime_error("no decoder for tensor " + t->name);
    Buffer b = dev_.alloc(v.size() * 4);
    dev_.upload(b, v.data(), v.size() * 4);
    weight_bytes_ += b.size;
    return b;
}

// A small single-precision matrix (rows of dim(0) values, dim(1) rows) for the kernels that give
// a row to a lane: stored as [group of four columns][row][4], so that every lane loads four
// values at once and adjacent lanes read adjacent words. What such a kernel costs is its number
// of load instructions (a compute unit gets through one in about seven cycles, and these kernels
// run in a single workgroup): stored row after row a load fetched four values from a different
// cache line per lane; stored [column][row] it took four times as many loads. With either the
// kernels, small as they are, took 30 to 150 us each on a 7900 XTX.
Buffer GpuModel::load_transposed(const TensorInfo *t) {
    const uint64_t cols = t->dim(0), rows = t->nelems / cols;
    if (cols % 4) throw std::runtime_error("tensor " + t->name + ": the number of columns is not a multiple of four");
    std::vector<float> v(t->nelems), tr(t->nelems + 4 * 64, 0.0f);   // a lane past the last row may read on
    if (!dequantize(t->type, t->data, v.data(), t->nelems)) throw std::runtime_error("no decoder for tensor " + t->name);
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c = 0; c < cols; c++) tr[((c >> 2) * rows + r) * 4 + (c & 3)] = v[r * cols + c];
    Buffer b = dev_.alloc(tr.size() * 4);
    dev_.upload(b, tr.data(), tr.size() * 4);
    weight_bytes_ += b.size;
    return b;
}

// The gate and up projections of a feed-forward part as one matrix with their rows interleaved,
// if they are in the same native format, so that a kernel can apply the activation itself.
GpuModel::Matrix GpuModel::load_pair(const TensorInfo *gate, const TensorInfo *up) {
    const PackFormat *pf = force_fp16_ ? nullptr : pack_format(gate->type);
    if (!pf || gate->type != up->type || gate->dim(0) != up->dim(0) || gate->dim(1) != up->dim(1) || gate->dim(0) % pf->sb_cols || gate->dim(1) % 16 ||
        env(Env::NO_PAIR))
        return {};
    const TypeInfo *ti = type_info(gate->type);
    const uint64_t row_bytes = gate->dim(0) / ti->block_elems * ti->block_bytes, rows = gate->dim(1);
    std::vector<uint8_t> both(2 * rows * row_bytes);
    for (uint64_t r = 0; r < rows; r++) {
        memcpy(&both[2 * r * row_bytes], gate->data + r * row_bytes, row_bytes);
        memcpy(&both[(2 * r + 1) * row_bytes], up->data + r * row_bytes, row_bytes);
    }
    TensorInfo t = *gate;
    t.name += " + up";
    t.dims = {gate->dim(0), 2 * rows};
    t.data = both.data();
    t.nbytes = both.size();
    t.nelems = 2 * gate->nelems;
    return load_matrix(&t);
}

// The weights of the queries' norm, then of the keys'.
Buffer GpuModel::load_qk_norm(const TensorInfo *q, const TensorInfo *k) {
    const size_t hd = q->nelems;
    std::vector<float> both(2 * hd);
    dequantize(q->type, q->data, both.data(), hd);
    dequantize(k->type, k->data, both.data() + hd, hd);
    Buffer b = dev_.alloc(both.size() * 4);
    dev_.upload(b, both.data(), both.size() * 4);
    return b;
}

// Upload a matrix. Encodings with a native layout keep their exact bits (see pack.h); anything else
// is stored as half-precision rows. Either way the matrix is split into row chunks that fit the
// device's storage-binding limit.
GpuModel::Matrix GpuModel::load_matrix(const TensorInfo *w, const TensorInfo *bias) {
    Matrix m;
    m.n_in = (uint32_t)w->dim(0);
    m.n_out = (uint32_t)w->dim(1);
    const TypeInfo *ti = type_info(w->type);
    if (m.n_in % ti->block_elems) throw std::runtime_error("tensor " + w->name + ": rows are not block aligned");
    const uint64_t limit = std::min<uint64_t>(dev_.caps().max_storage_range, 1ull << 30);
    m.fmt = force_fp16_ ? nullptr : pack_format(w->type);
    if (!m.fmt && half_native_ && !force_fp16_) m.fmt = pack_format_half(w->type);
    if (m.fmt && m.n_in % m.fmt->sb_cols) m.fmt = nullptr;
    if (m.fmt && m.fmt->needs_table) {
        bool have = false;
        for (auto &t : tables_) have |= t.first == m.fmt->type;
        if (!have) {
            uint32_t count;
            const uint32_t *data = pack_table(*m.fmt, &count);
            Buffer b = dev_.alloc(count * 4ull);
            dev_.upload(b, data, count * 4ull);
            tables_.emplace_back(m.fmt->type, b);
        }
    }
    if (m.fmt) {
        const uint64_t words_per_row = (uint64_t)(m.n_in / m.fmt->sb_cols) * m.fmt->sb_words;
        uint64_t max_rows = limit / (words_per_row * 4) / 64 * 64;
        if (max_rows == 0) throw std::runtime_error("tensor " + w->name + " is too wide for this device's buffer limit");
        for (uint32_t r0 = 0; r0 < m.n_out;) {
            uint32_t rows = (uint32_t)std::min<uint64_t>(max_rows, m.n_out - r0), stride = (rows + 63) / 64 * 64;
            const auto tp0 = std::chrono::steady_clock::now();
            // packed straight into the memory the card copies from, and added up on the way
            const size_t n_words = words_per_row * stride;
            uint32_t *const buf = (uint32_t *)dev_.stage(n_words * 4);
            const uint32_t sum = pack_rows(*m.fmt, w->data, m.n_in, r0, rows, stride, buf);
            g_t_pack += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            Buffer b = dev_.alloc(n_words * 4);
            dev_.upload_staged(b, n_words * 4, sum);
            m.chunks.push_back(b);
            m.chunk_rows.push_back(rows);
            weight_bytes_ += b.size;
            r0 += rows;
        }
    } else {
        uint64_t row_bytes = 2ull * m.n_in;
        uint32_t rows_per_chunk = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(m.n_out, limit / row_bytes));
        uint64_t src_row_bytes = (uint64_t)m.n_in / ti->block_elems * ti->block_bytes;
        std::vector<float> f(m.n_in);
        std::vector<uint16_t> hbuf;
        for (uint32_t r0 = 0; r0 < m.n_out; r0 += rows_per_chunk) {
            uint32_t rows = std::min(rows_per_chunk, m.n_out - r0);
            hbuf.resize((size_t)rows * m.n_in);
            for (uint32_t r = 0; r < rows; r++) {
                if (!dequantize(w->type, w->data + (uint64_t)(r0 + r) * src_row_bytes, f.data(), m.n_in))
                    throw std::runtime_error("no decoder for tensor " + w->name);
                uint16_t *o = &hbuf[(size_t)r * m.n_in];
                for (uint32_t i = 0; i < m.n_in; i++) o[i] = fp32_to_fp16(f[i]);
            }
            Buffer b = dev_.alloc(hbuf.size() * 2);
            dev_.upload(b, hbuf.data(), hbuf.size() * 2);
            m.chunks.push_back(b);
            m.chunk_rows.push_back(rows);
            weight_bytes_ += b.size;
        }
    }
    if (bias) m.bias = load_vector(bias);
    return m;
}

void GpuModel::plan_expert_offload(uint64_t experts, uint64_t other) {
    exp_total_ = experts;
    exp_seen_ = exp_host_done_ = exp_host_total_ = 0;
    if (!experts) return;
    const char *e = env(Env::EXPERTS_HOST);
    if (e && *e) {   // testing aid: "all", or a fraction of the experts' bytes
        const double f = strcmp(e, "all") == 0 ? 1.0 : std::clamp(atof(e), 0.0, 1.0);
        exp_host_total_ = (uint64_t)(f * (double)experts);
    } else {
        const uint64_t freeb = dev_.vram_free(), need = experts + other + k_offload_margin;
        if (need > freeb) exp_host_total_ = std::min(experts, need - freeb);
        // What the card can map of system memory has a limit of its own (the kernel's GTT size,
        // half the RAM by default), and staging takes some of it while the weights load.
        dev_.release_stage();   // (what staged the weights so far is not counted against the experts)
        const uint64_t host = dev_.host_free(), host_need = exp_host_total_ + k_offload_margin / 4;
        if (exp_host_total_ && host_need > host) {
            char m[400];
            snprintf(m, sizeof m,
                     "the experts do not fit: %.1f GiB of them would be in system memory, and the card can map %.1f GiB more of it (the kernel's GTT "
                     "limit, ttm.pages_limit); a smaller --batch or --ctx leaves more of them room on the card",
                     exp_host_total_ / 1073741824.0, host / 1073741824.0);
            throw std::runtime_error(m);
        }
    }
    if (exp_host_total_ && !dev_.caps().sparse_align)
        throw std::runtime_error("the weights do not fit on the card, and this device cannot put part of a buffer in system memory (no sparse binding)");
}

// A layer's experts: the share of exp_host_total_ that falls on its bytes at the end of the buffer,
// in system memory, rounded to the sparse binding's granularity.
Buffer GpuModel::alloc_experts(uint64_t bytes) {
    if (!exp_host_total_) {
        Buffer b = dev_.alloc(bytes);
        weight_bytes_ += b.size;
        return b;
    }
    const uint64_t al = dev_.caps().sparse_align, size = (bytes + al - 1) / al * al;
    exp_seen_ += bytes;
    const uint64_t due = (uint64_t)((double)exp_host_total_ * std::min(1.0, (double)exp_seen_ / (double)exp_total_));
    uint64_t host = due > exp_host_done_ ? (due - exp_host_done_ + al - 1) / al * al : 0;
    host = std::min(host, size);
    exp_host_done_ += host;
    Buffer b = dev_.alloc_split(size, host ? std::vector<std::pair<uint64_t, uint64_t>>{{size - host, host}} : std::vector<std::pair<uint64_t, uint64_t>>{});
    weight_bytes_ += size - host;
    b.size = bytes;
    return b;
}

GpuModel::Vec GpuModel::scratch_vec(uint64_t n) {
    Vec v{scratch(n), scratch((n + 15) / 16), Buffer{}, 0};
    if (wmma_) {
        v.h = dev_.alloc(2 * n + 2ull * k_hpad * (batch_cap_ + k_wmma_tile) + 4);
        dev_.fill_zero(v.h);
    }
    return v;
}

void GpuModel::alloc_activations() {
    const uint64_t B = batch_cap_, n = d_.n_embd, hd = d_.head_dim, nh = d_.n_head, nkv = d_.n_head_kv, qw = d_.q_has_gate ? 2 * hd : hd;
    const uint64_t S = d_.dn_head_dim, HV = d_.dn_v_heads, C = d_.dn_conv_dim(), n_seg_max = (uint64_t)n_ctx_ / page_;
    Act &a = act_;
    a.x = scratch(B * n);
    a.a = scratch(B * n);
    a.g = scratch(B * d_.n_ff);
    if (!nm_) {   // (Mistral 5 Nano's feed-forwards have no gate)
        a.u = scratch(B * d_.n_ff);
        a.gu = scratch(B * 2 * d_.n_ff);
    }
    a.h = scratch_vec(B * n);
    a.act = scratch_vec(B * d_.n_ff);
    a.mix = scratch_vec(B * nh * hd);
    a.h_last = scratch_vec(n);
    if (!d_.layers.empty() && d_.layers[0].attn_post_norm) a.post = scratch_vec(B * n);
    a.qfull = scratch(B * nh * qw);
    a.kraw = scratch(B * nkv * hd);
    a.vraw = scratch(B * nkv * hd);
    a.q = scratch(B * nh * hd);
    a.gate = scratch(B * nh * hd);
    a.zsum = scratch(B * nh);
    // Scores need one row of n_ctx per query head and query token, so queries are scored in
    // sub-batches small enough for the scratch budget.
    uint64_t budget = k_scores_budget;
    if (const char *e = env(Env::SCORES_BUDGET)) budget = strtoull(e, nullptr, 10);   // testing aid
    const uint64_t per_query = 4ull * nh * stride_, limit = std::min<uint64_t>(budget, dev_.caps().max_storage_range);
    q_batch_ = (int)std::max<uint64_t>(1, std::min<uint64_t>(batch_, limit / per_query));
    // fuse_: a batch's scores and weights by chunks of pages, one query's weights over the whole context
    const uint64_t fuse_rows = 4ull * nh * k_attn_tile * fuse_chunk_ * (page_ + k_fuse_pad);
    if (attn_wmma_) {
        // Whole tiles of queries; their scores, and the weights in half precision.
        q_batch_ = (int)k_attn_tile;
        a.sh = dev_.alloc(fuse_ ? std::max<uint64_t>(fuse_rows / 2, 2ull * nh * (stride_ + k_fuse_pad)) : 2ull * nh * stride_ * q_batch_);
        dev_.fill_zero(a.sh);
        a.qh = dev_.alloc(2ull * B * nh * hd + 64);
        dev_.fill_zero(a.qh);
        for (auto &c : caches_) {
            dev_.fill_zero(c.first);
            dev_.fill_zero(c.second);
        }   // a tile reaches up to 15 positions past the last one written
        for (auto &c : wcaches_) {
            dev_.fill_zero(c.first);
            dev_.fill_zero(c.second);
        }
    }
    part_stride_ = (uint32_t)(std::max<uint64_t>(n_seg_max, part_segs_) * nh * hd);
    a.scores = dev_.alloc(fuse_ ? fuse_rows : per_query * q_batch_);
    if (fuse_) {
        fuse_cap_ = (uint32_t)std::max<uint64_t>(k_fuse_sums, n_seg_max);
        a.part = dev_.alloc(4ull * fuse_cap_ * k_attn_tile * nh * hd);
        a.segz = dev_.alloc(8ull * fuse_cap_ * k_attn_tile * nh);
        a.segp = dev_.alloc(8ull * nh * (stride_ / std::min(page_, 128u) + 1));
    } else a.part = dev_.alloc(4ull * part_stride_ * q_batch_);
    if (C > 0) {
        a.mixed = scratch(B * C);
        a.z = scratch(B * HV * S);
        a.alpha = scratch(B * HV);
        a.beta = scratch(B * HV);
        a.qkv = scratch(B * C);
        a.dn_o = scratch(B * HV * S);
        a.dn_on = scratch_vec(B * HV * S);
    }
    a.logits = scratch(d_.n_vocab);
}

}  // namespace gfx
