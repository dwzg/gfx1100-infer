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
    a.u = scratch(B * d_.n_ff);
    a.gu = scratch(B * 2 * d_.n_ff);
    a.h = scratch_vec(B * n);
    a.act = scratch_vec(B * d_.n_ff);
    a.mix = scratch_vec(B * nh * hd);
    a.h_last = scratch_vec(n);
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
    if (attn_wmma_) {
        // Whole tiles of queries; their scores, and the weights in half precision.
        q_batch_ = (int)k_attn_tile;
        a.sh = dev_.alloc(2ull * nh * stride_ * q_batch_);
        dev_.fill_zero(a.sh);
        a.qh = dev_.alloc(2ull * B * nh * hd + 64);
        dev_.fill_zero(a.qh);
        for (auto &c : caches_) {
            dev_.fill_zero(c.first);
            dev_.fill_zero(c.second);
        }   // a tile reaches up to 15 positions past the last one written
    }
    part_stride_ = (uint32_t)(std::max<uint64_t>(n_seg_max, part_segs_) * nh * hd);
    a.scores = dev_.alloc(per_query * q_batch_);
    a.part = dev_.alloc(4ull * part_stride_ * q_batch_);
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
