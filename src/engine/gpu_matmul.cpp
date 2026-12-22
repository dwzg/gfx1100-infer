// GPU engine: matrix products (single-token, portable batched, matrix instructions) and the
// deferred sums of their column segments.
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

void GpuModel::flush_sums(Program &p) {
    if (flushing_ || sums_.empty()) return;
    flushing_ = true;
    struct {
        uint32_t n, segs, stride;
    } pc;
    std::vector<PendingSum> todo;
    todo.swap(sums_);
    for (const PendingSum &ps : todo) {
        pc = {ps.n, ps.segs, ps.stride};
        p.dispatch(dev_.pipeline("psum"), {R(ps.part), W(ps.y)}, &pc, sizeof pc, (ps.n + 63) / 64);
    }
    flushing_ = false;
}

// Most results are read by exactly one kernel, and that kernel can add the partial results up
// while it reads them, which saves the summing step: a short step, but one more that the next
// step has to wait for. Only for results nothing else reads: y itself is never written then.
GpuModel::Parts GpuModel::take_parts(const Buffer &y) {
    for (size_t i = 0; i < sums_.size(); i++) {
        const PendingSum &ps = sums_[i];
        if (ps.y.handle != y.handle || ps.y.offset != y.offset) continue;
        Parts r{ps.part, ps.segs, ps.stride};
        sums_.erase(sums_.begin() + i);
        return r;
    }
    return {y, 1, 0};
}

// The sums are deferred so that several products can run side by side before any is summed; they
// must be emitted before a step reads (or overwrites) a result, or reuses a partial buffer.
void GpuModel::watch_sums(Program &p) {
    p.before_step = [this, &p](const std::vector<Binding> &bindings) {
        if (flushing_ || sums_.empty()) return;
        auto overlap = [](const Buffer &a, const Buffer &b) { return a.handle == b.handle && a.offset < b.offset + b.size && b.offset < a.offset + a.size; };
        for (const Binding &b : bindings)
            for (const PendingSum &ps : sums_)
                if (overlap(b.buf, ps.y) || (b.write && overlap(b.buf, ps.part))) {
                    flush_sums(p);
                    return;
                }
    };
}

// Tokens per workgroup of the portable batched kernels: the batch itself up to 8 tokens (every
// size has its kernel), else 16.
uint32_t GpuModel::batch_tile(uint32_t n_tokens) const {
    if (tile_forced_) return tile_;
    if (n_tokens <= 2) return 2;
    if (n_tokens <= 8 && !env(Env::TILE_POW2)) return n_tokens;
    return n_tokens <= 4 ? 4 : n_tokens <= 8 ? 8 : 16;
}

// One row chunk of a quantised matrix times a few tokens on the portable batched kernels
// (matvec_q.comp, BATCH). b: the kernel's bindings, with the result at b[3].
void GpuModel::dispatch_batched(Program &p, const Matrix &m, size_t c, uint32_t row0, std::vector<Binding> b, const Buffer &y, uint32_t n_tokens) {
    const uint32_t rows = m.chunk_rows[c], stride = m.stride(c), groups = (rows + 63) / 64, flags = m.bias.valid() ? 1u : 0u;
    const uint32_t T = batch_tile(n_tokens), tiles = (n_tokens + T - 1) / T;
    const std::string batched_kernel = T == 4 ? "matmat" : "matmat" + std::to_string(T);
    std::string kernel = batched_kernel + (m.fmt->kernel + 6);   // "matvec_x" -> "matmat_x"
    PcMatmatQ pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, flags, n_tokens, m.n_in, m.n_in / 16, m.n_out};
    // The columns are split as for a single token: a few tokens over a matrix with few
    // rows are otherwise a few dozen waves (60 ms for a batch of 2 to 8 tokens of a 27B
    // model, three times a single token).
    const bool lut = m.fmt->type == T_IQ4_XS || m.fmt->type == T_IQ4_NL || m.fmt->type == T_NVFP4 || m.fmt->type == T_MXFP4;
    // With 8 or 16 tokens per workgroup a wave computes longer between its loads, and it takes
    // more of them to keep the memory busy: 8 tokens of a 27B model in 38.1 ms from 320 waves,
    // 32.8 from 1,280 (and no less from 2,560); 11 tokens in 63.8 and 49.1.
    // The same holds between 2 and 4 tokens, and the formats that decode through a table
    // want more again (tok/s of the 27B model, batches of 4: 148.6 from 320 workgroups and
    // 1,024 for the table formats, 159.0 from 640 and 1,024, 161.4 from 640 and 2,000, 161.1
    // from 960 and 2,000, 150.7 from 320 and 2,000; batches of 2: 88.5 from 320 and 1,024,
    // 89.4 from 480 and 2,000, 87.8 from 240 and 1,024; of 8: 246.7 and 249.4 with 2,560).
    const uint32_t n_sb = pc.n_sb, waves = groups * tiles;
    uint32_t target = T >= 8 ? (lut ? 2560 : 1280) : lut ? 2000 : T >= 5 ? 960 : T >= 3 ? 640 : 480;
    if (const char *e = env(Env::BSEG_TARGET)) {
        const char *c = strchr(e, ',');
        target = (uint32_t)atoi(lut && c ? c + 1 : e);
    }   // tuning aid: "plain,table"
    uint32_t bsegs = seg_ && m.chunks.size() == 1 ? std::min(n_sb, (target + waves - 1) / waves) : 1;
    // No more parts than the buffer for them holds.
    bsegs = (uint32_t)std::min<uint64_t>(bsegs, std::max<uint64_t>(1, batch_part_bytes() / (4ull * n_tokens * m.n_out)));
    if (bsegs > 1) {
        const uint32_t bseg_sb = (n_sb + bsegs - 1) / bsegs;
        bsegs = (n_sb + bseg_sb - 1) / bseg_sb;
        const uint64_t need = 4ull * bsegs * n_tokens * m.n_out;
        if (bsegs > 1 && need <= batch_part_bytes()) {
            b[3] = W(batch_part(need));
            pc.seg_sb = bseg_sb;
            pc.seg_stride = n_tokens * m.n_out;
        } else bsegs = 1;
    }
    // Two rows per lane for the formats that have the code for it (matvec_q.comp, ROWS;
    // GFX_ROWS=1 turns it off, GFX_ROWS_TILES limits it to some tile sizes).
    uint32_t rpl = 1;
    if (strstr("q4_k q5_k q6_k q8_0 iq4_xs", m.fmt->kernel + 7) && !(env(Env::ROWS) && atoi(env(Env::ROWS)) == 1)) {
        const char *tl = env(Env::ROWS_TILES);
        const uint32_t rmin = env(Env::ROWS_MIN) ? (uint32_t)atoi(env(Env::ROWS_MIN)) : k_rows2_min;
        if (rows >= rmin && (!tl || strstr(tl, (" " + std::to_string(T) + " ").c_str()))) rpl = 2;
    }
    if (rpl > 1) kernel = batched_kernel + "_r2" + (m.fmt->kernel + 6);
    p.dispatch(dev_.pipeline(kernel), b, &pc, sizeof pc, (groups + rpl - 1) / rpl, tiles, bsegs);
    if (bsegs > 1) sums_.push_back({b[3].buf, y.sub(0, 4ull * n_tokens * m.n_out), n_tokens * m.n_out, bsegs, n_tokens * m.n_out});
}

void GpuModel::matmul_groups(Program &p, const Matrix &m, const Vec &x, const Buffer &y, uint32_t g0, uint32_t g1) {
    if (g0 >= g1) return;
    mm_g0_ = g0;
    mm_g1_ = g1;
    matmul(p, m, x, y, 1);
    mm_g0_ = 0;
    mm_g1_ = UINT32_MAX;
}

void GpuModel::matmul(Program &p, const Matrix &m, const Vec &x, const Buffer &y, uint32_t n_tokens) {
    const Buffer &bias = m.bias.valid() ? m.bias : dummy_;
    const bool batched = n_tokens > 1;
    // How many workgroups share the columns of a single-token product: enough for a few hundred
    // waves in flight (measured on a 7900 XTX: a 5120-row matrix reads at 520 GB/s from 80 waves
    // and at 980 GB/s from 320; the formats that decode through a table want about 1000).
    uint32_t segs = 1, seg_sb = 0;
    Buffer part;
    if (seg_ && !batched && m.fmt && m.chunks.size() == 1) {
        const bool lut = m.fmt->type == T_IQ4_XS || m.fmt->type == T_IQ4_NL || m.fmt->type == T_NVFP4 || m.fmt->type == T_MXFP4;
        const bool q8 = m.fmt->type == T_Q8_0;
        uint32_t target = lut ? 1024 : q8 ? seg_target_q8_ : 320;
        if (const char *e = env(Env::SEG_TARGET)) target = (uint32_t)atoi(e) * (lut ? 3 : 1);
        if (const char *e = env(Env::SEG_Q8)) target = q8 ? (uint32_t)atoi(e) : target;
        const uint32_t n_sb = m.n_in / m.fmt->sb_cols, groups = (m.n_out + 63) / 64;
        segs = std::min(n_sb, (target + groups - 1) / groups);
        if (segs > 1) {
            seg_sb = (n_sb + segs - 1) / segs;
            segs = (n_sb + seg_sb - 1) / seg_sb;
            const uint64_t part_floats = 1024ull * 64 + 65536;   // bounds segs * n_out for either target
            if (part_pool_.empty())
                for (int i = 0; i < 8; i++) part_pool_.push_back(dev_.alloc(4 * part_floats));
            if ((uint64_t)segs * m.n_out > part_floats) throw std::runtime_error("internal: partial-sum buffer too small");
            if (mm_g1_ != UINT32_MAX && mm_g0_ > 0) part = mm_part_;   // a later piece of a product in pieces
            else part = mm_part_ = part_pool_[part_next_++ % part_pool_.size()].sub(0, 4ull * segs * m.n_out);
        }
    }
    const bool window = mm_g1_ != UINT32_MAX;
    if (window && (batched || !m.fmt || m.chunks.size() != 1 || use_wmma(m, n_tokens)))
        throw std::runtime_error("internal: this product cannot be dispatched in pieces");
    // Half-precision matrices have batched kernels for tiles of 2 and 4 tokens.
    const uint32_t Tf = batch_tile(n_tokens) == 2 ? 2 : 4, tiles_f = (n_tokens + Tf - 1) / Tf;
    const std::string batched_f16 = Tf == 2 ? "matmat2_f16" : "matmat_f16";
    uint32_t row0 = 0, flags = m.bias.valid() ? 1u : 0u;
    for (size_t c = 0; c < m.chunks.size(); c++) {
        uint32_t rows = m.chunk_rows[c];
        if (m.fmt) {
            uint32_t stride = m.stride(c), groups = (rows + 63) / 64;
            std::vector<Binding> b{R(m.chunks[c]), R(x.v), R(x.s), W(y), R(bias)};
            if (m.fmt->needs_table)
                for (auto &t : tables_)
                    if (t.first == m.fmt->type) b.push_back(R(t.second));
            if (use_wmma(m, n_tokens)) {
                dispatch_wmma(p, m, c, row0, x.h, y, n_tokens, seg_ && m.chunks.size() == 1);
            } else if (batched) {
                dispatch_batched(p, m, c, row0, b, y, n_tokens);
            } else if (segs > 1) {
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, flags, 0, 0, seg_sb, m.n_out};
                b[3] = W(part);
                if (window)
                    p.dispatch_base(dev_.pipeline(m.fmt->kernel, {}, wave_single(), true), b, &pc, sizeof pc, mm_g0_, std::min(mm_g1_, groups) - mm_g0_, segs);
                else p.dispatch(dev_.pipeline(m.fmt->kernel, {}, wave_single()), b, &pc, sizeof pc, groups, segs);
                if (!window || mm_g1_ >= groups) sums_.push_back({part, y.sub(0, 4ull * m.n_out), m.n_out, segs, m.n_out});
            } else {
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, flags};
                const char *kernel = m.fmt->kernel;
                if (coarse_ && m.fmt->type == T_Q6_K) kernel = "coarse_q6_k";
                if (window) p.dispatch_base(dev_.pipeline(kernel, {}, wave_single(), true), b, &pc, sizeof pc, mm_g0_, std::min(mm_g1_, groups) - mm_g0_);
                else p.dispatch(dev_.pipeline(kernel, {}, wave_single()), b, &pc, sizeof pc, groups);
            }
        } else if (batched) {
            PcMatmat pc{m.n_in, rows, row0, flags, n_tokens, m.n_out};
            p.dispatch(dev_.pipeline(batched_f16), {R(m.chunks[c]), R(x.v), W(y), R(bias)}, &pc, sizeof pc, (rows + 63) / 64, tiles_f);
        } else {
            PcMatvec pc{m.n_in, rows, row0, flags};
            p.dispatch(dev_.pipeline("matvec_f16"), {R(m.chunks[c]), R(x.v), W(y), R(bias)}, &pc, sizeof pc, (rows + 63) / 64);
        }
        row0 += rows;
    }
}

// The matrix-instruction kernels work on 256-column steps and 16-row tiles, and have no bias term.
bool GpuModel::use_wmma(const Matrix &m, uint32_t n_tokens) const {
    if (!wmma_ || n_tokens < wmma_min_ || !m.fmt || m.bias.valid() || m.n_in % 256 || m.n_out % 16) return false;
    return std::find(wmma_ok_.begin(), wmma_ok_.end(), m.fmt->type) != wmma_ok_.end();
}

// Buffers for the partial results of batched products whose columns are split; used in turn, so
// a result must be summed (or read by the kernel that sums it) before five more are split.
// One holds the parts of any product, whatever the batch: a product is split only while it has
// fewer waves than the target, and that bounds segments * rows * tokens.
// Matrix-instruction kernels (dispatch_wmma): segments <= W / (groups * tgroups) + 1 with W =
// k_wmma_waves, groups >= rows / 32 and at most k_wmma_group tokens per token group, so the
// parts are at most 32 * W * k_wmma_group floats plus one result, and a result that is split
// (groups * tgroups < W) is less than as much again.
// Portable kernels (dispatch_batched): likewise 64 rows and 16 tokens per workgroup and a
// target of at most 2,560: 2 * 64 * 16 * 2,560 floats, which is less.
// (Until item 33 of the lab notes it was the bound per token times the batch capacity: 96 MiB
// each for batches of 512.)
uint64_t GpuModel::batch_part_bytes() { return 4ull * 2 * 32 * k_wmma_waves * k_wmma_group; }

// (declared in the header: what `gfxi plan` counts for the same)
uint64_t GpuModel::first_use_bytes(uint64_t n_logits, uint64_t state, uint64_t replay) {
    return 5 * batch_part_bytes() + 8 * 4 * (1024ull * 64 + 65536) + 4ull * k_guess_max * n_logits + state + replay + (2ull << 20);
}

Buffer GpuModel::batch_part(uint64_t bytes) {
    if (bpart_pool_.empty())
        for (int i = 0; i < 5; i++) bpart_pool_.push_back(dev_.alloc(batch_part_bytes()));
    return bpart_pool_[bpart_next_++ % bpart_pool_.size()].sub(0, bytes);
}

void GpuModel::dispatch_wmma(Program &p, const Matrix &m, size_t c, uint32_t row0, const Buffer &xh, const Buffer &y, uint32_t n_tokens, bool may_split) {
    uint32_t rows = m.chunk_rows[c], stride = m.stride(c);
    std::string kernel = std::string(wmma_emu_ ? "wmmaemu" : "wmma") + (m.fmt->kernel + 6);   // "matvec_x" -> "wmma_x"
    PcWmma pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, 0, n_tokens, m.n_in + k_hpad, m.n_in / 16, m.n_out};
    // One wave of 32 per workgroup: 32 rows, and up to k_wmma_group tokens per decoded weight. The
    // kernel only reaches its speed with many waves in flight, so a matrix with few rows has its
    // columns split over several workgroups, whose partial results are summed afterwards.
    const uint32_t groups = (rows + 31) / 32, tgroups = (n_tokens + k_wmma_group - 1) / k_wmma_group, n_ch = m.n_in / 64;
    const uint32_t n16 = (n_tokens + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile;
    uint32_t segs = may_split ? std::min(n_ch, (k_wmma_waves + groups * tgroups - 1) / (groups * tgroups)) : 1;
    Buffer out = y;
    if (segs > 1) {
        const uint32_t seg_ch = (n_ch + segs - 1) / segs;
        segs = (n_ch + seg_ch - 1) / seg_ch;
        // segs * rows is at most about k_wmma_waves * 32 + rows
        const uint32_t seg_stride = n16 * m.n_out;
        const uint64_t need = 4ull * segs * seg_stride;
        if (need > batch_part_bytes()) segs = 1;
        else {
            out = batch_part(need);
            pc.seg_ch = seg_ch;
            pc.seg_stride = seg_stride;
        }
    }
    std::vector<Binding> b{R(m.chunks[c]), R(xh), R(dummy_), W(out), R(dummy_)};
    if (m.fmt->needs_table)
        for (auto &t : tables_)
            if (t.first == m.fmt->type) b.push_back(R(t.second));
    p.dispatch(dev_.pipeline(kernel, {}, wmma_emu_ ? 0 : 32), b, &pc, sizeof pc, groups, tgroups, segs);
    if (segs > 1) sums_.push_back({out, y.sub(0, 4ull * n_tokens * m.n_out), n_tokens * m.n_out, segs, pc.seg_stride});
}

// Half-precision copy of x: tokens rows of row elements (whole token tiles, rounded up by the
// caller), each followed by k_hpad unused elements in the copy.
void GpuModel::to_half(Program &p, const Vec &x, uint64_t row, uint64_t tokens) {
    struct {
        uint32_t n, row;
    } pc{(uint32_t)(row * tokens), (uint32_t)row};
    uint32_t nn = pc.n;
    p.dispatch(dev_.pipeline("to_f16"), {R(x.v), W(x.h)}, &pc, sizeof pc, (nn / 2 + 63) / 64);
}

// The matrix-instruction kernels cannot be tested without a device that has them, so they are
// checked here, on the device, before use: for one matrix of each weight format, the product with
// 16 random input vectors is computed by the portable batched kernel and by the matrix-instruction
// kernel, and the format is only enabled if the two agree.
void GpuModel::verify_wmma() {
    std::vector<const Matrix *> all;
    for (const Layer &l : layers_)
        for (const Matrix *m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wqkv, &l.wz, &l.wbeta, &l.walpha, &l.ssm_out, &l.ffn_gate, &l.ffn_up, &l.ffn_gu, &l.ffn_down})
            all.push_back(m);
    all.push_back(&output_);
    if (ink_)
        for (const Matrix *m : ink_matrices()) all.push_back(m);
    if (q4_)
        for (const Matrix *m : q4_matrices()) all.push_back(m);
    std::vector<uint32_t> seen;
    std::string ok_names, bad_names;
    const uint32_t N = k_wmma_tile;
    for (const Matrix *m : all) {
        if (!m->fmt || m->chunks.empty() || m->bias.valid() || m->n_in % 256 || m->n_out % 16) continue;
        if (std::find(seen.begin(), seen.end(), m->fmt->type) != seen.end()) continue;
        seen.push_back(m->fmt->type);
        const uint32_t rows = std::min<uint32_t>(m->chunk_rows[0], 256), n_in = m->n_in;   // the first rows are enough
        Matrix probe = *m;
        probe.chunks.resize(1);
        probe.chunk_stride = {m->stride(0)};
        probe.chunk_rows = {rows};
        probe.n_out = rows;
        std::vector<float> x((size_t)N * n_in), xs((size_t)N * n_in / 16), y1((size_t)N * rows), y2((size_t)N * rows);
        uint32_t seed = 4242;
        for (auto &v : x) {
            seed = seed * 1664525u + 1013904223u;
            v = ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        }
        for (size_t b = 0; b < xs.size(); b++) {
            float t = 0;
            for (int i = 0; i < 16; i++) t += x[16 * b + i];
            xs[b] = t;
        }
        Vec tx{dev_.alloc(x.size() * 4), dev_.alloc(xs.size() * 4), dev_.alloc(x.size() * 2 + 2ull * k_hpad * N + 4), 0};
        Buffer ta = dev_.alloc(y1.size() * 4), tb = dev_.alloc(y2.size() * 4);
        dev_.upload(tx.v, x.data(), x.size() * 4);
        dev_.upload(tx.s, xs.data(), xs.size() * 4);
        dev_.fill_zero(ta);
        dev_.fill_zero(tb);
        bool ok = false;
        try {
            Program p(dev_);
            to_half(p, tx, probe.n_in, N);
            wmma_ = false;
            matmul(p, probe, tx, ta, N);
            wmma_ = true;   // portable batched kernel
            dispatch_wmma(p, probe, 0, 0, tx.h, tb, N);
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
            ok = den > 0 && std::isfinite(num) && std::sqrt(num / den) < 5e-3;
        } catch (const std::exception &) { wmma_ = true; }
        const char *name = type_info(m->fmt->type)->name;
        if (ok) {
            wmma_ok_.push_back(m->fmt->type);
            ok_names += std::string(ok_names.empty() ? "" : ", ") + name;
        } else bad_names += std::string(bad_names.empty() ? "" : ", ") + name;
    }
    wmma_report_ = ok_names.empty() ? "none" : ok_names;
    if (!bad_names.empty()) wmma_report_ += " (failed the check, using the portable kernels: " + bad_names + ")";
}

}  // namespace gfx
