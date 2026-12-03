#include "gpu_model.h"
#include <chrono>
namespace gfx { double g_t_pack = 0; extern double g_t_sum, g_t_memcpy, g_t_copy;
static const auto g_t_start = std::chrono::steady_clock::now();
void load_mark(const char *what) { if (getenv("GFX_LOAD_TIMES")) fprintf(stderr, "[t=%.2f s] %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t_start).count(), what); } }   // GFX_LOAD_TIMES=1: the phases of a load

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "core/quant.h"
#include "pack.h"

namespace gfx {

namespace {
struct PcMatvec { uint32_t n_in, n_rows, row0, flags; };
struct PcMatvecQ { uint32_t n_sb, stride, n_rows, row0, flags; float p0 = 0, p1 = 0; uint32_t seg_sb = 0, y_stride = 0; };
struct PcNorm { uint32_t n, flags; float eps; };
struct PcAttnPrep { uint32_t hd, nh, nkv, qw, rope_dim, flags; float eps; uint32_t stride, page_shift; };
struct PcMatmatQ { uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_sb = 0, seg_stride = 0; };
struct PcMatmat { uint32_t n_in, n_rows, row0, flags, n_tokens, y_stride; };
struct PcWmma { uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch = 0, seg_stride = 0; };
struct PcScore { uint32_t hd, stride, n_ctx; float scale; uint32_t nh, tq0, page_shift; };
struct PcSoft { uint32_t n_ctx, nh, tq0; };
struct PcVsum { uint32_t hd, nh, nkv, n_ctx, seg, part_stride, tq0; };
struct PcCombine { uint32_t hd, nh, seg, flags, part_stride, tq0, n_seg; };
struct PcDnUpdate { uint32_t hk, s, n_tokens, hv_total, c_total; float eps; };
struct PcDnHist { uint32_t c_total, hw, n_tokens, segs, stride; };
constexpr uint32_t k_page = 1024;       // cached positions per page (also the segment of the value sum)
struct PcDnPrep { uint32_t n_norm, kw; float eps; uint32_t c_total, segs, stride, flags; };
constexpr uint32_t k_ctl_header = 16;  // bytes before the rotation table
}  // namespace

uint64_t GpuModel::bytes_per_token(const ModelDesc &d, bool kv8) {
    uint64_t words = kv8 ? d.head_dim / 4 + d.head_dim / 64 : d.head_dim / 2;
    // key + value cache in every attention layer; with the half-precision cache also the scores and
    // weights of the 16 queries that a batch's attention takes at a time (attn_score_w, attn_vsum_w;
    // counted whether or not the device has the matrix instructions those need)
    const bool attn_w = !kv8 && d.n_attn_layers() > 0 && d.head_dim % 64 == 0 && d.n_head / std::max(1, d.n_head_kv) <= 6;
    return (uint64_t)d.n_attn_layers() * 2 * 4 * d.n_head_kv * words + (attn_w ? 6ull * 16 * d.n_head : 0);
}

GpuModel::GpuModel(Device &dev, const GGUF &g, const ModelDesc &desc, int n_ctx, bool force_fp16, bool kv8, uint64_t reserve_bytes, int batch, bool allow_wmma) : dev_(dev), g_(g), d_(desc), n_ctx_(n_ctx), force_fp16_(force_fp16), kv8_(kv8) {
    load_mark("model constructor entered");
    dev_.note_uploads(!getenv("GFX_NO_VERIFY"));
    init_batching(batch, allow_wmma);
    // Attention of a batch on the matrix instructions. The half-precision cache's values are tiles
    // as they are; the 8-bit cache's are multiplied out in shared memory (GFX_NO_ATTN_WMMA8: not for it).
    attn_wmma_ = wmma_ && !wmma_emu_ && (!kv8_ || !getenv("GFX_NO_ATTN_WMMA8")) && d_.n_attn_layers() > 0 && d_.head_dim % 64 == 0 && d_.n_head / d_.n_head_kv <= 6 && batch_ >= (int)k_attn_tile && !getenv("GFX_NO_ATTN_WMMA");

    layers_.resize(d_.n_layer);
    for (int il = 0; il < d_.n_layer; il++) {
        const LayerDesc &ld = d_.layers[il];
        Layer &l = layers_[il];
        l.recurrent = ld.recurrent;
        l.attn_norm = load_vector(ld.attn_norm); l.ffn_norm = load_vector(ld.ffn_norm);
        l.ffn_down = load_matrix(ld.ffn_down);
        // The gate and up projections become one matrix with their rows interleaved when they
        // can (same native format), so that the kernel can apply the activation itself.
        const PackFormat *pf = force_fp16_ ? nullptr : pack_format(ld.ffn_gate->type);
        if (pf && ld.ffn_gate->type == ld.ffn_up->type && ld.ffn_gate->dim(0) == ld.ffn_up->dim(0) && ld.ffn_gate->dim(1) == ld.ffn_up->dim(1) && ld.ffn_gate->dim(0) % pf->sb_cols == 0 &&
            ld.ffn_gate->dim(1) % 16 == 0 && !getenv("GFX_NO_PAIR")) {
            const TypeInfo *ti = type_info(ld.ffn_gate->type);
            const uint64_t row_bytes = ld.ffn_gate->dim(0) / ti->block_elems * ti->block_bytes, rows = ld.ffn_gate->dim(1);
            std::vector<uint8_t> both(2 * rows * row_bytes);
            for (uint64_t r = 0; r < rows; r++) {
                memcpy(&both[2 * r * row_bytes], ld.ffn_gate->data + r * row_bytes, row_bytes);
                memcpy(&both[(2 * r + 1) * row_bytes], ld.ffn_up->data + r * row_bytes, row_bytes);
            }
            TensorInfo t = *ld.ffn_gate;
            t.name += " + up"; t.dims = {ld.ffn_gate->dim(0), 2 * rows}; t.data = both.data(); t.nbytes = both.size(); t.nelems = 2 * ld.ffn_gate->nelems;
            l.ffn_gu = load_matrix(&t);
        } else { l.ffn_gate = load_matrix(ld.ffn_gate); l.ffn_up = load_matrix(ld.ffn_up); }
        if (ld.recurrent) {
            l.wqkv = load_matrix(ld.wqkv); l.wz = load_matrix(ld.wz); l.wbeta = load_matrix(ld.wbeta); l.walpha = load_matrix(ld.walpha);
            l.ssm_out = load_matrix(ld.ssm_out);
            l.conv_w = load_vector(ld.conv); l.dt = load_vector(ld.dt_bias); l.a = load_vector(ld.ssm_a); l.ssm_norm = load_vector(ld.ssm_norm);
            l.state = dev_.alloc(4ull * d_.dn_v_heads * d_.dn_head_dim * d_.dn_head_dim);
            l.hist = dev_.alloc(4ull * d_.dn_conv_dim() * (d_.dn_conv - 1));
            state_bytes_ += l.state.size + l.hist.size;
            state_bufs_.push_back(l.state); state_bufs_.push_back(l.hist);
        } else {
            l.wq = load_matrix(ld.wq, ld.bq); l.wk = load_matrix(ld.wk, ld.bk); l.wv = load_matrix(ld.wv, ld.bv); l.wo = load_matrix(ld.wo, ld.bo);
            l.has_qk_norm = ld.q_norm && ld.k_norm;
            if (l.has_qk_norm) {
                std::vector<float> both(2 * (size_t)d_.head_dim);
                dequantize(ld.q_norm->type, ld.q_norm->data, both.data(), d_.head_dim);
                dequantize(ld.k_norm->type, ld.k_norm->data, both.data() + d_.head_dim, d_.head_dim);
                l.qk_norm = dev_.alloc(both.size() * 4); dev_.upload(l.qk_norm, both.data(), both.size() * 4);
            }
        }
    }
    output_norm_ = load_vector(d_.output_norm);
    output_ = load_matrix(d_.output);

    const uint64_t fixed = 4ull * batch_cap_ * (4 * d_.n_embd + 4 * d_.n_ff + 8 * d_.n_head * d_.head_dim + 4 * d_.dn_conv_dim()) + 4ull * d_.n_vocab + 2 * k_scores_budget + (16ull << 20);
    init_context(reserve_bytes, fixed, d_.n_attn_layers());
    size_t ci = 0;
    for (Layer &l : layers_) if (!l.recurrent) { l.kc = caches_[ci].first; l.vc = caches_[ci].second; ci++; }
    alloc_activations();
    load_mark("init finished");
    if (wmma_) verify_wmma();
    load_mark("matrix kernels verified");
    finish_init();
}

// Batch size, the matrix-instruction path, and the small host buffers every forward pass uses.
void GpuModel::init_batching(int batch, bool allow_wmma) {
    // Batching addresses per-token vectors inside shared buffers, which needs aligned vector sizes.
    if (d_.n_embd % 16 || d_.n_ff % 16 || d_.head_dim % 16 || (d_.dn_head_dim % 16)) throw std::runtime_error("vector sizes that are not multiples of 16 are not supported");
    bool can_batch = d_.n_embd % 64 == 0 && d_.n_ff % 16 == 0 && (d_.n_head * d_.head_dim) % 16 == 0 && (d_.dn_v_heads * d_.dn_head_dim) % 16 == 0;
    batch_ = can_batch ? std::max(1, std::min(batch, ink_ ? 2048 : 256)) : 1;   // an Inkling batch shares each expert among its tokens: the more tokens, the more share
    wmma_emu_ = getenv("GFX_WMMA_EMU") != nullptr;   // testing aid, see the kernel source
    wmma_min_ = ink_ ? k_wmma_min_ink : k_wmma_min_tokens;
    if (const char *e = getenv("GFX_WMMA_MIN")) wmma_min_ = (uint32_t)std::max(2, atoi(e));   // tuning aid
    wmma_ = allow_wmma && (dev_.caps().coop_matrix || wmma_emu_) && batch_ >= (int)wmma_min_ && !getenv("GFX_NO_WMMA");
    if (const char *e = getenv("GFX_TILE")) { int t = atoi(e); tile_ = (t >= 2 && t <= 8) || t == 16 ? t : 4; tile_forced_ = true; }   // tuning aid: see `gfxi bench --tile`
    const int cap_unit = (int)k_wmma_tile;   // whole tiles of tokens: 16, the largest tile of either kind of kernel
    batch_cap_ = (batch_ + cap_unit - 1) / cap_unit * cap_unit;
    if (kv8_ && d_.head_dim % 64) throw std::runtime_error("the 8-bit cache needs a head size that is a multiple of 64");
    if (d_.head_dim % 2 || d_.n_head % d_.n_head_kv) throw std::runtime_error("unsupported attention head layout");
    kv_words_ = kv8_ ? d_.head_dim / 4 + d_.head_dim / 64 : d_.head_dim / 2;
    ind_ = dev_.alloc_host(32ull * batch_cap_);
    ind2_ = dev_.alloc_host(64ull * batch_cap_);
    sub_ = dev_.alloc_host(16ull * batch_cap_);
    if (d_.head_dim > 256) throw std::runtime_error("attention heads wider than 256 are not supported");
    dummy_ = dev_.alloc(256); dev_.fill_zero(dummy_);
    ctl_ = dev_.alloc_host(k_ctl_header + 4ull * std::max(d_.rope_dim, 2) * batch_cap_);
    embd_ = dev_.alloc_host(4ull * d_.n_embd * batch_cap_);
    logits_host_ = dev_.alloc_host(4ull * d_.n_vocab);
    logits_.resize(d_.n_vocab);
}

// Size the context (n_ctx_ <= 0: from the free GPU memory), set up the pages and allocate
// `n_caches` paged key/value caches.
void GpuModel::init_context(uint64_t reserve_bytes, uint64_t fixed, int n_caches) {
    const uint64_t per_pos_layer = 4ull * d_.n_head_kv * kv_words_;
    const uint64_t limit_ctx = dev_.caps().max_storage_range / std::max<uint64_t>(per_pos_layer, 4ull * d_.n_head) / 64 * 64;
    if (n_ctx_ <= 0) {
        uint64_t freeb = dev_.vram_free();
        if (freeb <= reserve_bytes + fixed) throw std::runtime_error("no GPU memory left for context after loading the weights");
        // Per position: the caches, and with attention on the matrix instructions the scores and weights of 16 queries.
        uint64_t fit = (freeb - reserve_bytes - fixed) / std::max<uint64_t>(1, 2 * per_pos_layer * n_caches + (attn_wmma_ ? 6ull * k_attn_tile * d_.n_head : 0));
        if (d_.n_ctx_train > 0) fit = std::min<uint64_t>(fit, d_.n_ctx_train);
        n_ctx_ = (int)(std::min(fit, limit_ctx) / 64 * 64);
        if (n_ctx_ < 64) throw std::runtime_error("not enough GPU memory left for any context");
        if (n_ctx_ >= (int)k_page) n_ctx_ = n_ctx_ / k_page * k_page;
    }
    // Pages: 1024 positions, or less for contexts smaller than that. A requested size is rounded
    // up to whole pages.
    page_ = k_page;
    if (const char *e = getenv("GFX_PAGE")) page_ = (uint32_t)strtoul(e, nullptr, 10);   // testing aid
    while (page_ > 64 && page_ > (uint32_t)n_ctx_) page_ /= 2;
    for (page_shift_ = 6; (1u << page_shift_) < page_; page_shift_++) {}
    if ((1u << page_shift_) != page_) throw std::runtime_error("the page size must be a power of two, at least 64");
    n_ctx_ = (int)(((uint64_t)n_ctx_ + page_ - 1) / page_ * page_);
    if ((uint64_t)n_ctx_ > limit_ctx) throw std::runtime_error("context too large for this device's buffer limit (maximum " + std::to_string(limit_ctx / page_ * page_) + ")");
    stride_ = (uint32_t)n_ctx_;
    const uint32_t n_pages = (uint32_t)n_ctx_ / page_;
    page_ref_.assign(n_pages, 0);
    const bool backwards = getenv("GFX_PAGE_REVERSE") != nullptr;   // testing aid: hand pages out from the top
    for (uint32_t i = 0; i < n_pages; i++) free_pages_.push_back(backwards ? i : n_pages - 1 - i);
    pt_ = dev_.alloc_host(4ull * n_pages);
    seqs_.resize(1); seqs_[0].live = true;
    write_page_table();
    for (int i = 0; i < n_caches; i++) {
        uint64_t kbytes = per_pos_layer * stride_, vbytes = per_pos_layer * (uint64_t)n_ctx_;
        caches_.emplace_back(dev_.alloc(kbytes), dev_.alloc(vbytes));
        state_bytes_ += kbytes + vbytes; cache_bytes_ += kbytes + vbytes;
    }
}

// Host copy of the state outside the paged caches, filled and read back with one submission each.
void GpuModel::finish_init() {
    dev_.release_stage();
    load_mark("weights uploaded");
    if (getenv("GFX_LOAD_TIMES")) fprintf(stderr, "load times: pack %.2f s, checksum %.2f, copy to staging %.2f, copy to the card %.2f\n", g_t_pack, g_t_sum, g_t_memcpy, g_t_copy);
    // What is on the card must be what was sent: every weight buffer is added up there and compared
    // with the sum taken while it was uploaded (20 ms for 15 GB). GFX_NO_VERIFY skips it.
    if (!getenv("GFX_NO_VERIFY")) {
        size_t n = 0;
        const size_t bad = dev_.verify_uploads(&n);
        dev_.note_uploads(false);
        if (getenv("GFX_TRACE")) fprintf(stderr, "[%zu uploaded buffers checked on the card, %zu differ]\n", n, bad);
        if (bad) throw std::runtime_error(std::to_string(bad) + " of " + std::to_string(n) + " weight buffers on the GPU do not hold what was sent to them (memory or transfer errors; check the card's memory clock)");
    }
    load_mark("uploads verified");
    for (const Buffer &b : state_bufs_) recurrent_bytes_ += b.size;
    if (recurrent_bytes_) {
        snap_ = dev_.alloc_host(recurrent_bytes_);
        snap_save_ = std::make_unique<Program>(dev_); snap_load_ = std::make_unique<Program>(dev_);
        uint64_t off = 0;
        for (const Buffer &b : state_bufs_) {
            snap_save_->copy(b, snap_.sub(off, b.size)); snap_load_->copy(snap_.sub(off, b.size), b);
            off += b.size;
        }
        snap_save_->finish(); snap_load_->finish();
    }
    reset();
    program(1);
}

void GpuModel::reset() {
    seq_truncate(0);
    state_clear();
}

void GpuModel::state_clear() {
    for (const Buffer &b : state_bufs_) dev_.fill_zero(b);
    std::fill(logits_.begin(), logits_.end(), 0.0f);
}

void GpuModel::skip_to(int n) {
    reset();
    for (auto &c : caches_) { dev_.fill_zero(c.first); dev_.fill_zero(c.second); }
    if (n > 0) take_pages(0, (uint32_t)n);
    seqs_[active_].len = n;
}

// ---- Sequences and cache pages ----

void GpuModel::write_page_table() {
    uint32_t *pt = (uint32_t *)pt_.mapped;
    const Seq &s = seqs_[active_];
    for (size_t i = 0; i < page_ref_.size(); i++) pt[i] = i < s.pages.size() ? s.pages[i] : 0;
}

int GpuModel::seq_create() {
    for (size_t i = 0; i < seqs_.size(); i++) if (!seqs_[i].live) { seqs_[i] = Seq{true, 0, {}}; return (int)i; }
    seqs_.push_back(Seq{true, 0, {}});
    return (int)seqs_.size() - 1;
}

void GpuModel::release_pages(Seq &s, size_t keep) {
    while (s.pages.size() > keep) {
        uint32_t pg = s.pages.back(); s.pages.pop_back();
        if (--page_ref_[pg] == 0) free_pages_.push_back(pg);
    }
}

void GpuModel::seq_destroy(int id) {
    if (id == active_) throw std::runtime_error("internal: the selected sequence cannot be destroyed");
    Seq &s = seqs_.at(id);
    if (!s.live) return;
    release_pages(s, 0);
    s = Seq{};
}

int GpuModel::seq_fork(int src, int n) {
    if (n < 0 || n > seqs_.at(src).len) throw std::runtime_error("internal: fork position outside the sequence");
    int id = seq_create();
    Seq &s = seqs_[id];
    const Seq &from = seqs_[src];
    s.pages.assign(from.pages.begin(), from.pages.begin() + ((size_t)n + page_ - 1) / page_);
    for (uint32_t pg : s.pages) page_ref_[pg]++;
    s.len = n;
    return id;
}

void GpuModel::seq_select(int id) {
    if (!seqs_.at(id).live) throw std::runtime_error("internal: selecting a sequence that does not exist");
    active_ = id;
    write_page_table();
}

void GpuModel::seq_truncate(int n) {
    Seq &s = seqs_[active_];
    if (n < 0 || n > s.len) throw std::runtime_error("internal: truncating beyond the sequence");
    release_pages(s, ((size_t)n + page_ - 1) / page_);
    s.len = n;
}

int GpuModel::pages_needed(int id, int upto) const {
    const Seq &s = seqs_.at(id);
    if (upto <= s.len) return 0;
    int need = 0;
    for (size_t pi = (size_t)s.len / page_; pi <= ((size_t)upto - 1) / page_; pi++)
        if (pi >= s.pages.size() || page_ref_[s.pages[pi]] > 1) need++;
    return need;
}

int GpuModel::pages_owned(int id) const {
    int n = 0;
    for (uint32_t pg : seqs_.at(id).pages) n += page_ref_[pg] == 1;
    return n;
}

// Make positions [pos0, pos0 + n) of the selected sequence writable: new pages where it has
// none, private copies of pages it shares.
void GpuModel::take_pages(uint32_t pos0, uint32_t n) {
    Seq &s = seqs_[active_];
    uint32_t *pt = (uint32_t *)pt_.mapped;
    for (size_t pi = pos0 / page_; pi <= (pos0 + n - 1) / page_; pi++) {
        if (pi < s.pages.size() && page_ref_[s.pages[pi]] == 1) continue;
        if (free_pages_.empty()) throw std::runtime_error("context is full");
        uint32_t pg = free_pages_.back(); free_pages_.pop_back();
        page_ref_[pg] = 1;
        if (pi < s.pages.size()) { copy_page(s.pages[pi], pg); page_ref_[s.pages[pi]]--; s.pages[pi] = pg; }
        else s.pages.push_back(pg);
        pt[pi] = pg;
    }
}

void GpuModel::copy_page(uint32_t from, uint32_t to) {
    Program p(dev_);
    const uint64_t planes = (uint64_t)d_.n_head_kv * kv_words_, pb = 4ull * page_;
    std::vector<VkBufferCopy> rk(planes);
    for (uint64_t pl = 0; pl < planes; pl++) rk[pl] = {(pl * stride_ + (uint64_t)from * page_) * 4, (pl * stride_ + (uint64_t)to * page_) * 4, pb};
    for (const auto &c : caches_) {
        p.copy_many(c.first, c.first, rk);
        p.copy_many(c.second, c.second, {{from * pb * planes, to * pb * planes, pb * planes}});
    }
    p.run();
}

// The parts of a key / value cache that hold the first n positions of a sequence, in order.
GpuModel::Regions GpuModel::key_regions(const Seq &s, int n) const {
    Regions r;
    const uint64_t planes = (uint64_t)d_.n_head_kv * kv_words_;
    for (uint64_t pl = 0; pl < planes; pl++)
        for (uint64_t pi = 0; pi * page_ < (uint64_t)n; pi++)
            r.emplace_back((pl * stride_ + (uint64_t)s.pages[pi] * page_) * 4, 4 * std::min<uint64_t>(page_, n - pi * page_));
    return r;
}
GpuModel::Regions GpuModel::value_regions(const Seq &s, int n) const {
    Regions r;
    const uint64_t row = 4ull * d_.n_head_kv * kv_words_;
    for (uint64_t pi = 0; pi * page_ < (uint64_t)n; pi++) r.emplace_back((uint64_t)s.pages[pi] * page_ * row, row * std::min<uint64_t>(page_, n - pi * page_));
    return r;
}

// Gather / scatter buffer ranges through a host buffer, many ranges per submission.
void GpuModel::read_regions(const Buffer &b, const Regions &regs, std::vector<uint8_t> &out) {
    if (!xfer_.valid()) xfer_ = dev_.alloc_host(32ull << 20);
    uint64_t total = 0;
    for (auto &r : regs) total += r.second;
    out.resize(total);
    uint64_t done = 0;
    std::vector<VkBufferCopy> batch;
    uint64_t fill = 0;
    auto flush = [&] {
        if (batch.empty()) return;
        Program p(dev_); p.copy_many(b, xfer_, batch); p.run();
        memcpy(out.data() + done, xfer_.mapped, fill);
        done += fill; fill = 0; batch.clear();
    };
    for (auto [off, bytes] : regs)
        while (bytes) {
            uint64_t n = std::min(bytes, xfer_.size - fill);
            batch.push_back({off, fill, n});
            fill += n; off += n; bytes -= n;
            if (fill == xfer_.size || batch.size() >= 4096) flush();
        }
    flush();
}
void GpuModel::write_regions(const Buffer &b, const Regions &regs, const uint8_t *data) {
    if (!xfer_.valid()) xfer_ = dev_.alloc_host(32ull << 20);
    uint64_t done = 0, fill = 0;
    std::vector<VkBufferCopy> batch;
    auto flush = [&] {
        if (batch.empty()) return;
        memcpy(xfer_.mapped, data + done, fill);
        Program p(dev_); p.copy_many(xfer_, b, batch); p.run();
        done += fill; fill = 0; batch.clear();
    };
    for (auto [off, bytes] : regs)
        while (bytes) {
            uint64_t n = std::min(bytes, xfer_.size - fill);
            batch.push_back({fill, off, n});
            fill += n; off += n; bytes -= n;
            if (fill == xfer_.size || batch.size() >= 4096) flush();
        }
    flush();
}

void GpuModel::state_save(std::vector<uint8_t> &out) {
    out.resize(state_size());
    if (recurrent_bytes_) { snap_save_->run(); memcpy(out.data(), snap_.mapped, recurrent_bytes_); }
    memcpy(out.data() + recurrent_bytes_, logits_.data(), 4 * logits_.size());
}
void GpuModel::state_load(const std::vector<uint8_t> &in) {
    if (in.size() != state_size()) throw std::runtime_error("internal: state of the wrong size");
    if (recurrent_bytes_) { memcpy(snap_.mapped, in.data(), recurrent_bytes_); snap_load_->run(); }
    memcpy(logits_.data(), in.data() + recurrent_bytes_, 4 * logits_.size());
}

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
    for (uint64_t r = 0; r < rows; r++) for (uint64_t c = 0; c < cols; c++) tr[((c >> 2) * rows + r) * 4 + (c & 3)] = v[r * cols + c];
    Buffer b = dev_.alloc(tr.size() * 4);
    dev_.upload(b, tr.data(), tr.size() * 4);
    weight_bytes_ += b.size;
    return b;
}

// Upload a matrix. Encodings with a native layout keep their exact bits (see pack.h); anything else
// is stored as half-precision rows. Either way the matrix is split into row chunks that fit the
// device's storage-binding limit.
GpuModel::Matrix GpuModel::load_matrix(const TensorInfo *w, const TensorInfo *bias) {
    Matrix m; m.n_in = (uint32_t)w->dim(0); m.n_out = (uint32_t)w->dim(1);
    const TypeInfo *ti = type_info(w->type);
    if (m.n_in % ti->block_elems) throw std::runtime_error("tensor " + w->name + ": rows are not block aligned");
    const uint64_t limit = std::min<uint64_t>(dev_.caps().max_storage_range, 1ull << 30);
    m.fmt = force_fp16_ ? nullptr : pack_format(w->type);
    if (m.fmt && m.n_in % m.fmt->sb_cols) m.fmt = nullptr;
    if (m.fmt && m.fmt->needs_table) {
        bool have = false;
        for (auto &t : tables_) have |= t.first == m.fmt->type;
        if (!have) {
            uint32_t count; const uint32_t *data = pack_table(*m.fmt, &count);
            Buffer b = dev_.alloc(count * 4ull); dev_.upload(b, data, count * 4ull);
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
            m.chunks.push_back(b); m.chunk_rows.push_back(rows);
            weight_bytes_ += b.size; r0 += rows;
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
                if (!dequantize(w->type, w->data + (uint64_t)(r0 + r) * src_row_bytes, f.data(), m.n_in)) throw std::runtime_error("no decoder for tensor " + w->name);
                uint16_t *o = &hbuf[(size_t)r * m.n_in];
                for (uint32_t i = 0; i < m.n_in; i++) o[i] = fp32_to_fp16(f[i]);
            }
            Buffer b = dev_.alloc(hbuf.size() * 2);
            dev_.upload(b, hbuf.data(), hbuf.size() * 2);
            m.chunks.push_back(b); m.chunk_rows.push_back(rows);
            weight_bytes_ += b.size;
        }
    }
    if (bias) m.bias = load_vector(bias);
    return m;
}

Buffer GpuModel::scratch(uint64_t n_floats) { Buffer b = dev_.alloc(n_floats * 4); dev_.fill_zero(b); return b; }

GpuModel::Vec GpuModel::scratch_vec(uint64_t n) {
    Vec v{scratch(n), scratch((n + 15) / 16), Buffer{}, 0};
    if (wmma_) { v.h = dev_.alloc(2 * n + 2ull * k_hpad * (batch_cap_ + k_wmma_tile) + 4); dev_.fill_zero(v.h); }
    return v;
}

void GpuModel::alloc_activations() {
    const uint64_t B = batch_cap_, n = d_.n_embd, hd = d_.head_dim, nh = d_.n_head, nkv = d_.n_head_kv, qw = d_.q_has_gate ? 2 * hd : hd;
    const uint64_t S = d_.dn_head_dim, HV = d_.dn_v_heads, C = d_.dn_conv_dim(), n_seg_max = (uint64_t)n_ctx_ / page_;
    Act &a = act_;
    a.x = scratch(B * n); a.a = scratch(B * n); a.g = scratch(B * d_.n_ff); a.u = scratch(B * d_.n_ff); a.gu = scratch(B * 2 * d_.n_ff);
    a.h = scratch_vec(B * n); a.act = scratch_vec(B * d_.n_ff); a.mix = scratch_vec(B * nh * hd); a.h_last = scratch_vec(n);
    a.qfull = scratch(B * nh * qw); a.kraw = scratch(B * nkv * hd); a.vraw = scratch(B * nkv * hd);
    a.q = scratch(B * nh * hd); a.gate = scratch(B * nh * hd); a.zsum = scratch(B * nh);
    // Scores need one row of n_ctx per query head and query token, so queries are scored in
    // sub-batches small enough for the scratch budget.
    uint64_t budget = k_scores_budget;
    if (const char *e = getenv("GFX_SCORES_BUDGET")) budget = strtoull(e, nullptr, 10);   // testing aid
    const uint64_t per_query = 4ull * nh * stride_, limit = std::min<uint64_t>(budget, dev_.caps().max_storage_range);
    q_batch_ = (int)std::max<uint64_t>(1, std::min<uint64_t>(batch_, limit / per_query));
    if (attn_wmma_) {
        // Whole tiles of queries; their scores, and the weights in half precision.
        q_batch_ = (int)k_attn_tile;
        a.sh = dev_.alloc(2ull * nh * stride_ * q_batch_); dev_.fill_zero(a.sh);
        a.qh = dev_.alloc(2ull * B * nh * hd + 64); dev_.fill_zero(a.qh);
        for (auto &c : caches_) { dev_.fill_zero(c.first); dev_.fill_zero(c.second); }   // a tile reaches up to 15 positions past the last one written
    }
    part_stride_ = (uint32_t)(n_seg_max * nh * hd);
    a.scores = dev_.alloc(per_query * q_batch_);
    a.part = dev_.alloc(4ull * part_stride_ * q_batch_);
    if (C > 0) {
        a.mixed = scratch(B * C); a.z = scratch(B * HV * S); a.alpha = scratch(B * HV); a.beta = scratch(B * HV);
        a.qkv = scratch(B * C); a.dn_o = scratch(B * HV * S); a.dn_on = scratch_vec(B * HV * S);
    }
    a.logits = scratch(d_.n_vocab);
}

void GpuModel::flush_sums(Program &p) {
    if (flushing_ || sums_.empty()) return;
    flushing_ = true;
    struct { uint32_t n, segs, stride; } pc;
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
                if (overlap(b.buf, ps.y) || (b.write && overlap(b.buf, ps.part))) { flush_sums(p); return; }
    };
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
        const bool lut = m.fmt->type == T_IQ4_XS || m.fmt->type == T_IQ4_NL || m.fmt->type == T_NVFP4;
        uint32_t target = lut ? 1024 : 320;
        if (const char *e = getenv("GFX_SEG_TARGET")) target = (uint32_t)atoi(e) * (lut ? 3 : 1);
        const uint32_t n_sb = m.n_in / m.fmt->sb_cols, groups = (m.n_out + 63) / 64;
        segs = std::min(n_sb, (target + groups - 1) / groups);
        if (segs > 1) {
            seg_sb = (n_sb + segs - 1) / segs; segs = (n_sb + seg_sb - 1) / seg_sb;
            const uint64_t part_floats = 1024ull * 64 + 65536;   // bounds segs * n_out for either target
            if (part_pool_.empty()) for (int i = 0; i < 8; i++) part_pool_.push_back(dev_.alloc(4 * part_floats));
            if ((uint64_t)segs * m.n_out > part_floats) throw std::runtime_error("internal: partial-sum buffer too small");
            part = part_pool_[part_next_++ % part_pool_.size()].sub(0, 4ull * segs * m.n_out);
        }
    }
    // Tokens per workgroup of the portable batched kernels: the smallest tile that holds the batch.
    const uint32_t T = tile_forced_ ? tile_ : n_tokens <= 2 ? 2 : n_tokens <= 8 && !getenv("GFX_TILE_POW2") ? n_tokens : n_tokens <= 4 ? 4 : n_tokens <= 8 ? 8 : 16, Tf = T == 2 ? 2 : 4;
    const uint32_t tiles = (n_tokens + T - 1) / T, tiles_f = (n_tokens + Tf - 1) / Tf;
    const std::string batched_kernel = T == 4 ? "matmat" : "matmat" + std::to_string(T), batched_f16 = Tf == 2 ? "matmat2_f16" : "matmat_f16";
    uint32_t row0 = 0, flags = m.bias.valid() ? 1u : 0u;
    for (size_t c = 0; c < m.chunks.size(); c++) {
        uint32_t rows = m.chunk_rows[c];
        if (m.fmt) {
            uint32_t stride = m.stride(c), groups = (rows + 63) / 64;
            std::vector<Binding> b{R(m.chunks[c]), R(x.v), R(x.s), W(y), R(bias)};
            if (m.fmt->needs_table) for (auto &t : tables_) if (t.first == m.fmt->type) b.push_back(R(t.second));
            if (use_wmma(m, n_tokens)) {
                dispatch_wmma(p, m, c, row0, x.h, y, n_tokens, seg_ && m.chunks.size() == 1);
            } else if (batched) {
                std::string kernel = batched_kernel + (m.fmt->kernel + 6);   // "matvec_x" -> "matmat_x"
                PcMatmatQ pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, flags, n_tokens, m.n_in, m.n_in / 16, m.n_out};
                // The columns are split as for a single token: a few tokens over a matrix with few
                // rows are otherwise a few dozen waves (60 ms for a batch of 2 to 8 tokens of a 27B
                // model, three times a single token).
                const bool lut = m.fmt->type == T_IQ4_XS || m.fmt->type == T_IQ4_NL || m.fmt->type == T_NVFP4;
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
                if (const char *e = getenv("GFX_BSEG_TARGET")) { const char *c = strchr(e, ','); target = (uint32_t)atoi(lut && c ? c + 1 : e); }   // tuning aid: "plain,table"
                uint32_t bsegs = seg_ && m.chunks.size() == 1 ? std::min(n_sb, (target + waves - 1) / waves) : 1;
                // No more parts than the buffer for them holds.
                bsegs = (uint32_t)std::min<uint64_t>(bsegs, std::max<uint64_t>(1, batch_part_bytes() / (4ull * n_tokens * m.n_out)));
                if (bsegs > 1) {
                    const uint32_t bseg_sb = (n_sb + bsegs - 1) / bsegs;
                    bsegs = (n_sb + bseg_sb - 1) / bseg_sb;
                    const uint64_t need = 4ull * bsegs * n_tokens * m.n_out;
                    if (bsegs > 1 && need <= batch_part_bytes()) {
                        b[3] = W(batch_part(need));
                        pc.seg_sb = bseg_sb; pc.seg_stride = n_tokens * m.n_out;
                    } else bsegs = 1;
                }
                // Two rows per lane for the formats that have the code for it (matvec_q.comp, ROWS;
                // GFX_ROWS=1 turns it off, GFX_ROWS_TILES limits it to some tile sizes).
                uint32_t rpl = 1;
                if (strstr("q4_k q5_k q6_k q8_0 iq4_xs", m.fmt->kernel + 7) && !(getenv("GFX_ROWS") && atoi(getenv("GFX_ROWS")) == 1)) {
                    const char *tl = getenv("GFX_ROWS_TILES");
                    const uint32_t rmin = getenv("GFX_ROWS_MIN") ? (uint32_t)atoi(getenv("GFX_ROWS_MIN")) : k_rows2_min;
                    if (rows >= rmin && (!tl || strstr(tl, (" " + std::to_string(T) + " ").c_str()))) rpl = 2;
                }
                if (rpl > 1) kernel = batched_kernel + "_r2" + (m.fmt->kernel + 6);
                p.dispatch(dev_.pipeline(kernel), b, &pc, sizeof pc, (groups + rpl - 1) / rpl, tiles, bsegs);
                if (bsegs > 1) sums_.push_back({b[3].buf, y.sub(0, 4ull * n_tokens * m.n_out), n_tokens * m.n_out, bsegs, n_tokens * m.n_out});
            } else if (segs > 1) {
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, flags, 0, 0, seg_sb, m.n_out};
                b[3] = W(part);
                p.dispatch(dev_.pipeline(m.fmt->kernel, {}, wave_single()), b, &pc, sizeof pc, groups, segs);
                sums_.push_back({part, y.sub(0, 4ull * m.n_out), m.n_out, segs, m.n_out});
            } else {
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, stride, rows, row0, flags};
                p.dispatch(dev_.pipeline(m.fmt->kernel, {}, wave_single()), b, &pc, sizeof pc, groups);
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
// Matrix-instruction kernels: segments * rows is at most about k_wmma_waves * 32 + rows, per token.
// Portable kernels: segments * rows * tokens is at most about 1024 * 64 * 4 + rows * tokens.
uint64_t GpuModel::batch_part_bytes() const { return 4ull * (std::max(batch_cap_, 64) * (k_wmma_waves * 32ull + 16384) + (1ull << 20)); }   // room for a small batch's parts whatever the capacity
Buffer GpuModel::batch_part(uint64_t bytes) {
    if (bpart_pool_.empty()) for (int i = 0; i < 5; i++) bpart_pool_.push_back(dev_.alloc(batch_part_bytes()));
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
            pc.seg_ch = seg_ch; pc.seg_stride = seg_stride;
        }
    }
    std::vector<Binding> b{R(m.chunks[c]), R(xh), R(dummy_), W(out), R(dummy_)};
    if (m.fmt->needs_table) for (auto &t : tables_) if (t.first == m.fmt->type) b.push_back(R(t.second));
    p.dispatch(dev_.pipeline(kernel, {}, wmma_emu_ ? 0 : 32), b, &pc, sizeof pc, groups, tgroups, segs);
    if (segs > 1) sums_.push_back({out, y.sub(0, 4ull * n_tokens * m.n_out), n_tokens * m.n_out, segs, pc.seg_stride});
}

// Half-precision copy of x: tokens rows of row elements (whole token tiles, rounded up by the
// caller), each followed by k_hpad unused elements in the copy.
void GpuModel::to_half(Program &p, const Vec &x, uint64_t row, uint64_t tokens) {
    struct { uint32_t n, row; } pc{(uint32_t)(row * tokens), (uint32_t)row};
    uint32_t nn = pc.n;
    p.dispatch(dev_.pipeline("to_f16"), {R(x.v), W(x.h)}, &pc, sizeof pc, (nn / 2 + 63) / 64);
}

// The matrix-instruction kernels cannot be tested without a device that has them, so they are
// checked here, on the device, before use: for one matrix of each weight format, the product with
// 16 random input vectors is computed by the portable batched kernel and by the matrix-instruction
// kernel, and the format is only enabled if the two agree.
void GpuModel::verify_wmma() {
    std::vector<const Matrix *> all;
    for (const Layer &l : layers_) for (const Matrix *m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wqkv, &l.wz, &l.wbeta, &l.walpha, &l.ssm_out, &l.ffn_gate, &l.ffn_up, &l.ffn_gu, &l.ffn_down}) all.push_back(m);
    all.push_back(&output_);
    if (ink_) for (const Matrix *m : ink_matrices()) all.push_back(m);
    std::vector<uint32_t> seen;
    std::string ok_names, bad_names;
    const uint32_t N = k_wmma_tile;
    for (const Matrix *m : all) {
        if (!m->fmt || m->chunks.empty() || m->bias.valid() || m->n_in % 256 || m->n_out % 16) continue;
        if (std::find(seen.begin(), seen.end(), m->fmt->type) != seen.end()) continue;
        seen.push_back(m->fmt->type);
        const uint32_t rows = std::min<uint32_t>(m->chunk_rows[0], 256), n_in = m->n_in;   // the first rows are enough
        Matrix probe = *m; probe.chunks.resize(1); probe.chunk_stride = {m->stride(0)}; probe.chunk_rows = {rows}; probe.n_out = rows;
        std::vector<float> x((size_t)N * n_in), xs((size_t)N * n_in / 16), y1((size_t)N * rows), y2((size_t)N * rows);
        uint32_t seed = 4242;
        for (auto &v : x) { seed = seed * 1664525u + 1013904223u; v = ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
        for (size_t b = 0; b < xs.size(); b++) { float t = 0; for (int i = 0; i < 16; i++) t += x[16 * b + i]; xs[b] = t; }
        Vec tx{dev_.alloc(x.size() * 4), dev_.alloc(xs.size() * 4), dev_.alloc(x.size() * 2 + 2ull * k_hpad * N + 4), 0};
        Buffer ta = dev_.alloc(y1.size() * 4), tb = dev_.alloc(y2.size() * 4);
        dev_.upload(tx.v, x.data(), x.size() * 4); dev_.upload(tx.s, xs.data(), xs.size() * 4);
        dev_.fill_zero(ta); dev_.fill_zero(tb);
        bool ok = false;
        try {
            Program p(dev_);
            to_half(p, tx, probe.n_in, N);
            wmma_ = false; matmul(p, probe, tx, ta, N); wmma_ = true;   // portable batched kernel
            dispatch_wmma(p, probe, 0, 0, tx.h, tb, N);
            p.finish(); p.run();
            dev_.download(ta, y1.data(), y1.size() * 4); dev_.download(tb, y2.data(), y2.size() * 4);
            double num = 0, den = 0;
            for (size_t i = 0; i < y1.size(); i++) { double d = (double)y2[i] - y1[i]; num += d * d; den += (double)y1[i] * y1[i]; }
            ok = den > 0 && std::isfinite(num) && std::sqrt(num / den) < 5e-3;
        } catch (const std::exception &) { wmma_ = true; }
        const char *name = type_info(m->fmt->type)->name;
        if (ok) { wmma_ok_.push_back(m->fmt->type); ok_names += std::string(ok_names.empty() ? "" : ", ") + name; }
        else bad_names += std::string(bad_names.empty() ? "" : ", ") + name;
    }
    wmma_report_ = ok_names.empty() ? "none" : ok_names;
    if (!bad_names.empty()) wmma_report_ += " (failed the check, using the portable kernels: " + bad_names + ")";
}

// The forward pass for N tokens at consecutive positions, recorded once per N and resubmitted.
// Everything position dependent (first position, rotation tables, dispatch sizes of the
// position-parallel attention kernels) is read from host buffers at submission time.
Program &GpuModel::program(int n_tokens, bool all_logits, uint32_t attn_subs, bool no_logits) {
    if (ink_) no_logits = false;
    auto &slot = programs_[n_tokens + (all_logits ? k_all_logits : 0) + (no_logits ? k_no_logits : 0) + (int)attn_subs * k_attn_subs];
    if (slot) return *slot;
    if (ink_) {
        slot = std::make_unique<Program>(dev_);
        record_inkling(*slot, (uint32_t)n_tokens, all_logits, attn_subs);
        slot->finish();
        return *slot;
    }
    const uint32_t N = (uint32_t)n_tokens;
    const int n = d_.n_embd, hd = d_.head_dim, nh = d_.n_head, nkv = d_.n_head_kv, qw = d_.q_has_gate ? 2 * hd : hd;
    const int S = d_.dn_head_dim, HK = d_.dn_k_heads, HV = d_.dn_v_heads, C = d_.dn_conv_dim();
    const uint32_t G = (uint32_t)(nh / nkv);
    Act &a = act_;

    // One query: the kernels that read the caches in waves of 64 like the single-token matrix
    // kernels (0 of 15 runs deviated with them at 64; deep in a context a token is 0.5 ms faster).
    const uint32_t wq = N == 1 ? wave_single() : 0;
    const Pipeline *p_norm = dev_.pipeline("norm"), *p_soft = dev_.pipeline("attn_soft", {}, wq);
    // A single query has kernels of its own, whose weights and query come through the scalar path.
    const std::string one = N == 1 && !getenv("GFX_ATTN_OLD") ? "1" : "", k8 = kv8_ ? "_kv8" : "";
    const Pipeline *p_score = dev_.pipeline("attn_score" + one + k8, {G}, wq);
    const Pipeline *p_vsum = dev_.pipeline("attn_vsum" + one + k8, {(uint32_t)(kv8_ ? hd / 4 : hd / 2), G}, wq);
    const Pipeline *p_combine = dev_.pipeline("attn_combine", {(uint32_t)hd});
    const Pipeline *p_prep = dev_.pipeline(kv8_ ? "attn_prep_kv8" : "attn_prep", {(uint32_t)hd});
    const Pipeline *p_dn_prep = C > 0 ? dev_.pipeline("dn_prep", {(uint32_t)S}) : nullptr;
    const Pipeline *p_dn_update = C > 0 ? dev_.pipeline("dn_update", {(uint32_t)S}) : nullptr;
    const Pipeline *p_dn_hist = C > 0 ? dev_.pipeline("dn_hist") : nullptr;

    slot = std::make_unique<Program>(dev_);
    Program &p = *slot;
    // Inputs of the matrix-instruction kernels: half-precision copies, for whole tiles of tokens.
    const bool halves = wmma_ && !wmma_ok_.empty() && N >= wmma_min_;
    const uint64_t n16 = (N + k_wmma_tile - 1) / k_wmma_tile * k_wmma_tile;
    p.copy(embd_.sub(0, 4ull * N * n), a.x.sub(0, 4ull * N * n));
    // Normalise `groups` spans of `len` elements into y, with its 16-element block sums.
    seg_ = !getenv("GFX_NO_SEG");
    watch_sums(p);
    // Returns whether it also wrote y in half precision (asked for with `half`).
    auto norm = [&](const Buffer &xin, const Buffer &add, const Buffer &w, const Buffer &gt, const Vec &y, uint32_t len, uint32_t groups, bool half = false) {
        if (len % 16 == 0 && len <= 8192 && !gt.valid() && !getenv("GFX_NORM_OLD")) {
            // A product still waiting for its partial results to be summed is summed by the norm itself.
            half = half && y.h.valid();
            struct { uint32_t n, segs, seg_stride; float eps; uint32_t flags; } pc{len, add.valid() ? 1u : 0u, 0, d_.norm_eps, half ? 1u : 0u};
            Buffer addend = add.valid() ? add : dummy_;
            for (size_t i = 0; i < sums_.size(); i++) {
                const PendingSum &ps = sums_[i];
                if (!add.valid() || ps.y.handle != add.handle || ps.y.offset != add.offset || ps.n != len * groups) continue;
                pc.segs = ps.segs; pc.seg_stride = ps.stride; addend = ps.part;
                sums_.erase(sums_.begin() + i);
                break;
            }
            flush_sums(p);
            p.dispatch(dev_.pipeline("norm2"), {W(xin), R(addend), R(w), W(y.v), W(y.s), W(half ? y.h : dummy_)}, &pc, sizeof pc, groups);
            return half;
        }
        flush_sums(p);
        PcNorm pc{len, (add.valid() ? 1u : 0u) | (gt.valid() ? 2u : 0u) | 4u, d_.norm_eps};
        p.dispatch(p_norm, {W(xin), R(add.valid() ? add : dummy_), R(w), R(gt.valid() ? gt : dummy_), W(y.v), W(y.s)}, &pc, sizeof pc, groups);
        return false;
    };
    for (int il = 0; il < d_.n_layer; il++) {
        Layer &l = layers_[il];
        p.label("norm");
        if (!norm(a.x, il > 0 ? a.a : Buffer{}, l.attn_norm, Buffer{}, a.h, n, N, halves) && halves) to_half(p, a.h, n, n16);
        if (l.recurrent) {
            const bool dn_reg = S == 128 && !getenv("GFX_DN_OLD");   // the kernels that keep the state in registers
            // A guess (eval_guess): what this layer feeds its state update goes to buffers of its
            // own instead of the shared scratch, so the update can be done again for fewer tokens.
            const bool keep = all_logits && dn_reg && l.g_qkv.valid();
            const Buffer &b_mixed = keep ? l.g_mixed : a.mixed, &b_qkv = keep ? l.g_qkv : a.qkv, &b_alpha = keep ? l.g_alpha : a.alpha, &b_beta = keep ? l.g_beta : a.beta;
            p.label("dn.qkv"); matmul(p, l.wqkv, a.h, b_mixed, N);
            p.label("dn.z"); matmul(p, l.wz, a.h, a.z, N);
            p.label("dn.beta/alpha"); matmul(p, l.wbeta, a.h, b_beta, N); matmul(p, l.walpha, a.h, b_alpha, N);
            p.label("dn");
            // These kernels add up the partial results of the products above themselves, the two
            // gates' included (a few values each; a guess keeps them in buffers of its own, summed).
            const Parts pm = keep ? Parts{b_mixed, 1, 0} : take_parts(b_mixed), pz = dn_reg ? take_parts(a.z) : Parts{a.z, 1, 0};
            Parts pal{b_alpha, 1, 0}, pbe{b_beta, 1, 0};
            if (dn_reg && !keep && !getenv("GFX_DN_GATE_PSUM")) {
                auto pending = [&](const Buffer &y) -> const PendingSum * { for (const PendingSum &ps : sums_) if (ps.y.handle == y.handle && ps.y.offset == y.offset) return &ps; return nullptr; };
                const PendingSum *sa = pending(b_alpha), *sb = pending(b_beta);
                if (sa && sb && sa->segs == sb->segs && sa->stride == sb->stride && sa->segs <= 256) { pal = take_parts(b_alpha); pbe = take_parts(b_beta); }
            }
            flush_sums(p);
            const bool fuse_hist = N == 1 && d_.dn_conv <= 8;
            PcDnPrep pp{(uint32_t)(2 * HK), (uint32_t)d_.dn_conv, d_.norm_eps, (uint32_t)C, pm.segs, pm.stride, fuse_hist ? 1u : 0u};
            p.dispatch(p_dn_prep, {R(pm.buf), fuse_hist ? W(l.hist) : R(l.hist), R(l.conv_w), W(b_qkv)}, &pp, sizeof pp, C / S, N);
            if (!fuse_hist) {
                PcDnHist ph{(uint32_t)C, (uint32_t)(d_.dn_conv - 1), N, pm.segs, pm.stride};
                p.dispatch(p_dn_hist, {R(pm.buf), W(l.hist)}, &ph, sizeof ph, (C + 63) / 64);
            }
            // State update, read-out, and the gated per-head norm of the read-out, in one step.
            if (dn_reg) {
                // The state stays in registers for the whole batch; the read-out's norm is a separate, parallel step.
                struct { uint32_t hk, n_tokens, hv_total, c_total, g_segs, g_stride; } ps{(uint32_t)HK, N, (uint32_t)HV, (uint32_t)C, pal.segs, pal.stride};
                p.dispatch(dev_.pipeline("dn_step"), {R(b_qkv), R(pal.buf), R(pbe.buf), R(l.dt), R(l.a), W(l.state), W(a.dn_o)}, &ps, sizeof ps, 4 * HV);
                struct { uint32_t hv_total; float eps; uint32_t segs, stride, flags; } pn{(uint32_t)HV, d_.norm_eps, pz.segs, pz.stride, halves ? 1u : 0u};
                p.dispatch(dev_.pipeline("dn_norm", {(uint32_t)S}), {R(a.dn_o), R(l.ssm_norm), R(pz.buf), W(a.dn_on.v), W(a.dn_on.s), W(halves ? a.dn_on.h : dummy_)}, &pn, sizeof pn, HV, N);
            } else {
                PcDnUpdate pu{(uint32_t)HK, (uint32_t)S, N, (uint32_t)HV, (uint32_t)C, d_.norm_eps};
                p.dispatch(p_dn_update, {R(a.qkv), R(a.alpha), R(a.beta), R(l.dt), R(l.a), W(l.state), W(a.dn_on.v), R(l.ssm_norm), R(a.z), W(a.dn_on.s)}, &pu, sizeof pu, HV);
            }
            if (halves && !dn_reg) to_half(p, a.dn_on, HV * S, n16);
            p.label("dn.out"); matmul(p, l.ssm_out, a.dn_on, a.a, N);
        } else {
            p.label("attn.q"); matmul(p, l.wq, a.h, a.qfull, N);
            p.label("attn.k/v"); matmul(p, l.wk, a.h, a.kraw, N); matmul(p, l.wv, a.h, a.vraw, N);
            p.label("attn");
            flush_sums(p);
            PcAttnPrep pp{(uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, (uint32_t)qw, (uint32_t)d_.rope_dim,
                          (l.has_qk_norm ? 1u : 0u) | (d_.q_has_gate ? 2u : 0u) | (d_.rope_half_split ? 4u : 0u), d_.norm_eps, stride_, page_shift_};
            p.dispatch(p_prep, {R(a.qfull), R(a.kraw), R(a.vraw), R(l.has_qk_norm ? l.qk_norm : dummy_), R(ctl_), W(a.q), W(a.gate), W(l.kc), W(l.vc), R(pt_)}, &pp, sizeof pp, std::max(nh, nkv), N);
            // All keys and values of the batch are in the cache now; each query attends up to its own position.
            const bool attn_w = attn_wmma_ && N >= wmma_min_;
            if (attn_w) { struct { uint32_t n, row; } pq{(uint32_t)(n16 * nh * hd), 0}; p.dispatch(dev_.pipeline("to_f16"), {R(a.q), W(a.qh)}, &pq, sizeof pq, (pq.n / 2 + 63) / 64); }
            for (uint32_t sub = 0; attn_w && sub < (attn_subs ? attn_subs : (N + k_attn_tile - 1) / k_attn_tile); sub++) {
                // Scores and value sums as matrix products on the matrix instructions. How many
                // queries a sub-batch takes depends on the position (eval_batch fills in sub_ and
                // the workgroup counts): all of them near the start of a context, 16 at its end.
                struct { uint32_t hd, stride, nh, page_shift, sub; } ps{(uint32_t)hd, stride_, (uint32_t)nh, page_shift_, sub};
                p.dispatch_indirect(dev_.pipeline(kv8_ ? "attn_score_w_kv8" : "attn_score_w", {G}, 32), {R(a.qh), R(l.kc), R(ctl_), W(a.scores), R(pt_), R(sub_)}, &ps, sizeof ps, ind2_.sub(64ull * sub, 12));
                struct { uint32_t nh; float scale; uint32_t sub; } pf{(uint32_t)nh, 1.0f / std::sqrt((float)hd), sub};
                p.dispatch_indirect(dev_.pipeline("attn_soft_h"), {R(ctl_), R(a.scores), W(a.zsum), W(a.sh), R(sub_)}, &pf, sizeof pf, ind2_.sub(64ull * sub + 32, 12));
                struct { uint32_t hd, nh, nkv, seg, sub; } pv{(uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, page_, sub};
                p.dispatch_indirect(dev_.pipeline(kv8_ ? "attn_vsum_w_kv8" : "attn_vsum_w", {G, k_attn_hpw}, 32), {R(l.vc), R(a.sh), R(ctl_), W(a.part), R(pt_), R(sub_)}, &pv, sizeof pv, ind2_.sub(64ull * sub + 16, 12));
                PcCombine pcb{(uint32_t)hd, (uint32_t)nh, page_, d_.q_has_gate ? 1u : 0u, 0, sub, 0};
                p.dispatch_indirect(dev_.pipeline("attn_combine_h", {(uint32_t)hd}), {R(a.part), R(a.zsum), R(a.gate), R(ctl_), W(a.mix.v), W(a.mix.s), W(a.mix.h), R(sub_)}, &pcb, sizeof pcb, ind2_.sub(64ull * sub + 48, 12));
            }
            for (uint32_t q0 = 0, sub = 0; !attn_w && q0 < N; q0 += q_batch_, sub++) {
                uint32_t nb = std::min<uint32_t>(q_batch_, N - q0);
                PcScore ps{(uint32_t)hd, stride_, stride_, 1.0f / std::sqrt((float)hd), (uint32_t)nh, q0, page_shift_};
                p.dispatch_indirect(p_score, {R(a.q), R(l.kc), R(ctl_), W(a.scores), R(pt_)}, &ps, sizeof ps, ind_.sub(32ull * sub, 12));
                PcSoft pf{stride_, (uint32_t)nh, q0};
                p.dispatch(p_soft, {R(ctl_), W(a.scores), W(a.zsum)}, &pf, sizeof pf, nh, nb);
                PcVsum pv{(uint32_t)hd, (uint32_t)nh, (uint32_t)nkv, stride_, page_, part_stride_, q0};
                // Stress aid: GFX_VSUM_REPEAT=n runs this step n times (see the note on scalar loads in attn_vsum.comp).
                for (int rep = 0, reps = getenv("GFX_VSUM_REPEAT") ? atoi(getenv("GFX_VSUM_REPEAT")) : 1; rep < reps; rep++)
                    p.dispatch_indirect(p_vsum, {R(l.vc), R(a.scores), R(ctl_), W(a.part), R(pt_)}, &pv, sizeof pv, ind_.sub(32ull * sub + 16, 12));
                PcCombine pcb{(uint32_t)hd, (uint32_t)nh, page_, d_.q_has_gate ? 1u : 0u, part_stride_, q0, 0};
                p.dispatch(p_combine, {R(a.part), R(a.zsum), R(a.gate), R(ctl_), W(a.mix.v), W(a.mix.s)}, &pcb, sizeof pcb, nh, nb);
            }
            if (halves && !attn_w) to_half(p, a.mix, nh * hd, n16);
            p.label("attn.o"); matmul(p, l.wo, a.mix, a.a, N);
        }
        p.label("norm");
        if (!norm(a.x, a.a, l.ffn_norm, Buffer{}, a.h, n, N, halves) && halves) to_half(p, a.h, n, n16);
        p.label("ffn.gate+up");
        // The activation adds up the products' partial results itself, and writes what the down
        // projection reads: half precision for the matrix-instruction kernels (whole tiles of
        // tokens, as those read them), else single precision with its block sums.
        const bool act_half = halves && use_wmma(l.ffn_down, N);
        auto activation = [&](const Buffer &g, const Buffer &u, bool paired) {
            if (d_.n_ff % 16 != 0) {
                uint32_t nff = N * d_.n_ff;
                flush_sums(p);
                p.dispatch(dev_.pipeline(paired ? "swiglu_pair" : "swiglu"), {R(g), R(paired ? dummy_ : u), W(a.act.v), W(a.act.s)}, &nff, sizeof nff, (nff / 16 + 63) / 64);
                if (halves) to_half(p, a.act, d_.n_ff, n16);
                return;
            }
            const Parts pg = take_parts(g), pu = paired ? Parts{dummy_, 1, 0} : take_parts(u);
            struct { uint32_t n, flags, g_segs, g_stride, u_segs, u_stride, row; } pc{(uint32_t)((act_half ? n16 : N) * d_.n_ff), act_half ? 2u : 1u, pg.segs, pg.stride, pu.segs, pu.stride, (uint32_t)d_.n_ff};
            p.dispatch(dev_.pipeline(paired ? "act_pair" : "act"), {R(pg.buf), R(pu.buf), W(act_half ? dummy_ : a.act.v), W(act_half ? dummy_ : a.act.s), W(act_half ? a.act.h : dummy_)}, &pc, sizeof pc,
                       (pc.n / 16 + 63) / 64);
            if (halves && !act_half) to_half(p, a.act, d_.n_ff, n16);
        };
        if (l.ffn_gu.chunks.empty()) {
            matmul(p, l.ffn_gate, a.h, a.g, N); matmul(p, l.ffn_up, a.h, a.u, N);
            activation(a.g, a.u, false);
        } else if (N == 1) {
            // Gate, up and the activation in one kernel.
            const Matrix &m = l.ffn_gu;
            uint32_t row0 = 0;
            for (size_t c = 0; c < m.chunks.size(); c++) {
                Buffer table = dummy_;
                if (m.fmt->needs_table) for (auto &t : tables_) if (t.first == m.fmt->type) table = t.second;
                PcMatvecQ pc{m.n_in / m.fmt->sb_cols, m.stride(c), m.chunk_rows[c], row0, 0};
                p.dispatch(dev_.pipeline(std::string("pair") + (m.fmt->kernel + 6), {}, wave_single()), {R(m.chunks[c]), R(a.h.v), R(a.h.s), W(a.act.v), R(dummy_), R(table), R(dummy_), W(a.act.s)}, &pc, sizeof pc,
                           (m.chunk_rows[c] + 63) / 64);
                row0 += m.chunk_rows[c];
            }
        } else {
            matmul(p, l.ffn_gu, a.h, a.gu, N);
            activation(a.gu, dummy_, true);
        }
        p.label("ffn.down"); matmul(p, l.ffn_down, a.act, a.a, N);
    }
    p.label("output");
    if (all_logits) {
        // One read of the output projection for all tokens (the portable batched kernels: a guess is a few tokens).
        norm(a.x, a.a, output_norm_, Buffer{}, a.h, n, N);
        matmul(p, output_, a.h, logits_all_, N);
        flush_sums(p);
        p.copy(logits_all_.sub(0, 4ull * N * d_.n_vocab), logits_all_host_.sub(0, 4ull * N * d_.n_vocab));
    } else if (no_logits) {
        // A batch in the middle of a prompt: nobody reads its logits, and the output projection is a
        // gigabyte to read (1.4 ms on a 7900 XTX, a twentieth of a batch of 4 tokens).
        flush_sums(p);
    } else {
        // Only the last token's logits are needed.
        const uint64_t last = 4ull * (N - 1) * n;
        norm(a.x.sub(last, 4ull * n), a.a.sub(last, 4ull * n), output_norm_, Buffer{}, a.h_last, n, 1);
        matmul(p, output_, a.h_last, a.logits, 1);
        flush_sums(p);
        p.copy(a.logits, logits_host_);
    }
    p.finish();
    seg_ = false;
    p.before_step = nullptr;
    return p;
}

size_t GpuModel::dispatches_per_token() const { return programs_.at(1)->n_dispatches(); }
size_t GpuModel::barriers_per_token() const { return programs_.at(1)->n_barriers(); }

void GpuModel::eval_batch(const int32_t *tokens, int n, bool all_logits, bool no_logits) {
    const int n_past = seqs_[active_].len;
    if (n_past + n > n_ctx_) throw std::runtime_error("context is full");
    take_pages((uint32_t)n_past, (uint32_t)n);
    // Embedding rows are decoded on the CPU; the table never occupies GPU memory unless it is
    // also the output projection.
    const TypeInfo *ti = type_info(d_.tok_embd->type);
    const uint64_t row_bytes = (uint64_t)(d_.n_embd / ti->block_elems) * ti->block_bytes;
    const uint32_t pos0 = (uint32_t)n_past;
    memcpy(ctl_.mapped, &pos0, 4);
    float *rot = (float *)((char *)ctl_.mapped + k_ctl_header);
    for (int t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= d_.n_vocab) throw std::runtime_error("token id out of range");
        if (!dequantize(d_.tok_embd->type, d_.tok_embd->data + (uint64_t)tokens[t] * row_bytes, (float *)embd_.mapped + (size_t)t * d_.n_embd, d_.n_embd))
            throw std::runtime_error("no decoder for the embedding table");
        // Inkling has no rotation; its queries are scaled by a slowly growing function of the position.
        if (ink_) rot[(size_t)t * 2] = 1.0f + ink_tau_alpha_ * std::log(std::max(1.0f, (float)(pos0 + t + 1) / ink_tau_floor_));
        // Rotation table for this token's position, computed in double precision.
        for (int i = 0; i < d_.rope_dim / 2; i++) {
            double theta = (double)(pos0 + t) * std::pow((double)d_.rope_base, -2.0 * i / d_.rope_dim);
            rot[(size_t)t * d_.rope_dim + 2 * i] = (float)std::cos(theta); rot[(size_t)t * d_.rope_dim + 2 * i + 1] = (float)std::sin(theta);
        }
    }
    // Group counts of the position-parallel attention kernels, per query sub-batch: enough
    // positions for the last query of the sub-batch.
    uint32_t *ind = (uint32_t *)ind_.mapped;
    for (uint32_t q0 = 0, sub = 0; q0 < (uint32_t)n; q0 += q_batch_, sub++) {
        uint32_t nb = std::min<uint32_t>(q_batch_, n - q0), last_pos = pos0 + q0 + nb - 1;
        uint32_t v[8] = {last_pos / 64 + 1, (uint32_t)d_.n_head_kv, nb, 0, last_pos / page_ + 1, (uint32_t)d_.n_head_kv, nb, 0};
        memcpy(ind + 8 * sub, v, sizeof v);
    }
    uint32_t attn_subs = 0;
    if (attn_wmma_ && n >= (int)wmma_min_) {
        // Sub-batches of the matrix-instruction attention kernels. The score and partial-sum
        // buffers hold 16 queries at the full context; a batch that reaches only to position P
        // needs rows of P, so that many more queries fit and are taken together.
        const uint32_t P = pos0 + (uint32_t)n, row = (P + 31) / 32 * 32, segs = (P - 1) / page_ + 1, n_seg_max = (uint32_t)n_ctx_ / page_;
        const uint32_t tiles_max = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>((uint64_t)attn_cap_tiles_ * stride_ / row, (uint64_t)attn_cap_tiles_ * n_seg_max / segs)), per_sub = tiles_max * k_attn_tile;
        const uint32_t Gq = (uint32_t)(d_.n_head / d_.n_head_kv), n_hg = (Gq + k_attn_hpw - 1) / k_attn_hpw;
        uint32_t *sb = (uint32_t *)sub_.mapped, *w = (uint32_t *)ind2_.mapped;
        // The pass is recorded once for each number of sub-batches that comes up (at most 8 for 128 tokens).
        attn_subs = ((uint32_t)n + per_sub - 1) / per_sub;
        for (uint32_t s = 0; s < attn_subs; s++, sb += 4, w += 16) {
            const uint32_t tq0 = s * per_sub, nq = tq0 < (uint32_t)n ? std::min(per_sub, (uint32_t)n - tq0) : 0, tiles = (nq + k_attn_tile - 1) / k_attn_tile;
            const uint32_t last = pos0 + tq0 + (nq ? nq - 1 : 0);
            const uint32_t v[4] = {tq0, nq, row, segs * (uint32_t)(d_.n_head * d_.head_dim)};
            memcpy(sb, v, sizeof v);
            // workgroups of: attn_score_w (32 positions, key head, 16 queries); attn_vsum_w (head group and 64 dimensions, page, 16 queries); attn_soft_h and attn_combine_h (head, query)
            const uint32_t c[16] = {nq ? last / 32 + 1 : 0, (uint32_t)d_.n_head_kv, tiles, 0, nq ? (uint32_t)(d_.n_head_kv * n_hg * (d_.head_dim / 64)) : 0, last / page_ + 1, tiles, 0,
                                    nq ? (uint32_t)d_.n_head : 0, nq, 1, 0, nq ? (uint32_t)d_.n_head : 0, nq, 1, 0};
            memcpy(w, c, sizeof c);
        }
    }
    if (getenv("GFX_TRACE")) { fprintf(stderr, "[batch of %d at position %u]\n", n, pos0); fflush(stderr); }
    program(n, all_logits, attn_subs, no_logits).run();
    seqs_[active_].len += n;
}

int GpuModel::batch_limit(int n_past) const {
    // Assumed, conservatively for the 7900 XTX: 1.5 ms of matrix products per token (measured: 1.0
    // for a 27B model in batches of 128), plus attention: with the matrix-instruction kernels
    // 25 ns per token and position (measured: 15, 0.34 ms per token 22,000 tokens deep), else the
    // cache read at 400 GB/s per token. The aim is 0.6 s per submission, a third of the limit.
    const double per_pos = n_ctx_ > 0 ? (double)cache_bytes_ / n_ctx_ : 0.0;
    // (An Inkling 2 Mini token of a batch is 0.65 ms, and its attention beyond the window does not grow as fast.)
    // Its layers that attend to everything: 20 ns per token and position (measured: 7, 4,000 tokens deep).
    // A pass of more than 128 of its tokens goes to the card in four parts (record_inkling).
    const double per_token = ink_ ? 0.8e-3 + (n_past + batch_) * 20e-9 : 1.5e-3 + (n_past + batch_) * (attn_wmma_ ? 25e-9 : per_pos / 400e9);
    int limit = (int)std::min<double>(batch_, 0.6 / per_token), n = 1;
    if (ink_ && 4 * 0.6 / per_token > 128) limit = (int)std::min<double>(batch_, 4 * 0.6 / per_token);
    while (2 * n <= limit) n *= 2;      // few distinct sizes: each has its own recorded program
    return limit >= batch_ ? batch_ : n;
}

// The state update of every linear-attention layer for the first `kept` tokens of the last
// guess, from the inputs that guess left in the layers' own buffers and the state before it.
Program &GpuModel::guess_replay(int kept) {
    auto &slot = replays_[kept];
    if (slot) return *slot;
    slot = std::make_unique<Program>(dev_);
    Program &p = *slot;
    const uint32_t C = (uint32_t)d_.dn_conv_dim(), HV = (uint32_t)d_.dn_v_heads, HK = (uint32_t)d_.dn_k_heads;
    for (Layer &l : layers_) {
        if (!l.recurrent) continue;
        PcDnHist ph{C, (uint32_t)(d_.dn_conv - 1), (uint32_t)kept, 1, 0};
        p.dispatch(dev_.pipeline("dn_hist"), {R(l.g_mixed), W(l.hist)}, &ph, sizeof ph, (C + 63) / 64);
        struct { uint32_t hk, n_tokens, hv_total, c_total, g_segs, g_stride; } ps{HK, (uint32_t)kept, HV, C, 1, 0};
        p.dispatch(dev_.pipeline("dn_step"), {R(l.g_qkv), R(l.g_alpha), R(l.g_beta), R(l.dt), R(l.a), W(l.state), W(act_.dn_o)}, &ps, sizeof ps, 4 * HV);
    }
    p.finish();
    return p;
}

int GpuModel::guess_max() const { return std::min<int>({k_guess_max, batch_cap_, ink_ ? k_guess_max : (int)wmma_min_ - 1}); }

int GpuModel::eval_guess(const int32_t *tokens, int n, const std::function<int32_t(const float *logits)> &next, std::vector<int32_t> &out) {
    if (n <= 0) throw std::runtime_error("eval_guess needs at least one token");
    n = std::min(n, guess_max());
    if (n == 1) { out.push_back(next(eval(tokens, 1).data())); return 1; }
    // rs: floats from one token's logits to the next (an Inkling output projection has more rows than the vocabulary)
    const size_t nv = logits_.size(), rs = std::max<size_t>(nv, ink_logit_rows_);
    if (!logits_all_.valid()) {
        logits_all_ = dev_.alloc(4ull * guess_max() * rs);
        logits_all_host_ = dev_.alloc_host(4ull * guess_max() * rs);
        if (recurrent_bytes_) {
            shadow_ = dev_.alloc(recurrent_bytes_);
            shadow_save_ = std::make_unique<Program>(dev_); shadow_load_ = std::make_unique<Program>(dev_);
            uint64_t off = 0;
            // Inkling: only what a wrong guess leaves wrong is kept, the convolutions' histories.
            // Its caches need no putting back: a ring's places written by the tokens taken back
            // are those of positions further behind any later query than its window reaches, and
            // are written again before they are read as anything else.
            for (const Buffer &b : ink_ ? ink_guess_state() : state_bufs_) {
                shadow_save_->copy(b, shadow_.sub(off, b.size)); shadow_load_->copy(shadow_.sub(off, b.size), b);
                off += b.size;
            }
            shadow_save_->finish(); shadow_load_->finish();
            if (d_.dn_head_dim == 128 && !getenv("GFX_DN_OLD") && !getenv("GFX_GUESS_REDO"))
                for (Layer &l : layers_) if (l.recurrent) {
                    const uint64_t per_token = 4ull * guess_max();
                    l.g_mixed = dev_.alloc(per_token * d_.dn_conv_dim()); l.g_qkv = dev_.alloc(per_token * d_.dn_conv_dim());
                    l.g_alpha = dev_.alloc(per_token * d_.dn_v_heads); l.g_beta = dev_.alloc(per_token * d_.dn_v_heads);
                }
        }
    }
    bool replay = recurrent_bytes_ != 0 && !ink_;
    const bool ink_fix = ink_ && recurrent_bytes_ && ink_guess_keep();   // Inkling: the convolutions' histories are put right from what the guess kept
    for (const Layer &l : layers_) if (l.recurrent && !l.g_qkv.valid()) replay = false;
    const int base = seqs_[active_].len;
    if (recurrent_bytes_) shadow_save_->run();
    eval_batch(tokens, n, true);
    float *rows = (float *)logits_all_host_.mapped;
    if (ink_softcap_ != 0.0f) for (size_t i = 0; i < (size_t)n * rs; i++) rows[i] = ink_softcap_ * std::tanh(rows[i] / ink_softcap_);
    int kept = 0;
    for (;;) {
        const int32_t t = next(rows + (size_t)kept * rs);
        out.push_back(t);
        kept++;
        if (kept == n || t != tokens[kept]) break;
    }
    if (kept == n || !recurrent_bytes_ || replay || ink_fix) {
        // Attention only looks back, so the cache entries of the kept tokens are right as they are.
        // The linear-attention state has taken in the wrong guesses: back to before, and its
        // update again for the kept tokens only, from what each layer fed it.
        if (kept < n) seq_truncate(base + kept);
        if (kept < n && replay) { shadow_load_->run(); guess_replay(kept).run(); }
        if (kept < n && ink_fix) ink_guess_fix(kept, shadow_);
        memcpy(logits_.data(), rows + (size_t)(kept - 1) * rs, nv * 4);
    } else {
        // Without the layers' own buffers (other head sizes): back to before, and the whole pass again with the kept tokens.
        seq_truncate(base);
        shadow_load_->run();
        eval(tokens, kept);
    }
    return kept;
}

const std::vector<float> &GpuModel::eval(const int32_t *tokens, int n) {
    if (n <= 0) throw std::runtime_error("eval needs at least one token");
    for (int done = 0; done < n;) {
        int take = std::min(batch_limit(seqs_[active_].len), n - done);
        eval_batch(tokens + done, take, false, done + take < n && !logits_every_batch_);
        done += take;
    }
    memcpy(logits_.data(), logits_host_.mapped, logits_.size() * 4);
    if (ink_softcap_ != 0.0f) for (float &v : logits_) v = ink_softcap_ * std::tanh(v / ink_softcap_);
    return logits_;
}

}  // namespace gfx

namespace gfx {

namespace {
struct StateHeader {
    char magic[8];
    uint32_t version, kv8, n_layer, n_attn, head_dim, n_head_kv, kv_words, n_embd, n_vocab, n_past, n_tokens, pad;
    uint64_t model_bytes;
};
const char k_state_magic[8] = {'G', 'F', 'X', 'C', 'T', 'X', '1', 0};

struct File {
    FILE *f; std::string path;
    File(const std::string &p, const char *mode) : f(fopen(p.c_str(), mode)), path(p) { if (!f) throw std::runtime_error("cannot open " + p); }
    ~File() { if (f) fclose(f); }
    void write(const void *d, size_t n) { if (n && fwrite(d, 1, n, f) != n) throw std::runtime_error("write failed: " + path); }
    void read(void *d, size_t n) { if (n && fread(d, 1, n, f) != n) throw std::runtime_error("state file is truncated: " + path); }
};
}  // namespace

void GpuModel::save_state(const std::string &path, const std::vector<int32_t> &tokens) {
    File f(path, "wb");
    const Seq &sq = seqs_[active_];
    StateHeader h{};
    memcpy(h.magic, k_state_magic, 8);
    h.version = 2; h.kv8 = kv8_; h.n_layer = d_.n_layer; h.n_attn = d_.n_attn_layers(); h.head_dim = d_.head_dim; h.n_head_kv = d_.n_head_kv;
    h.kv_words = kv_words_; h.n_embd = d_.n_embd; h.n_vocab = d_.n_vocab; h.n_past = sq.len; h.n_tokens = (uint32_t)tokens.size(); h.model_bytes = g_.file_size;
    f.write(&h, sizeof h);
    f.write(tokens.data(), tokens.size() * 4);
    f.write(logits_.data(), logits_.size() * 4);
    std::vector<uint8_t> buf;
    const Regions kr = key_regions(sq, sq.len), vr = value_regions(sq, sq.len);
    for (const Buffer &b : state_bufs_) { read_regions(b, {{0, b.size}}, buf); f.write(buf.data(), buf.size()); }
    for (const auto &c : caches_) {
        // each key plane's filled positions, then the value rows, in sequence order
        read_regions(c.first, kr, buf); f.write(buf.data(), buf.size());
        read_regions(c.second, vr, buf); f.write(buf.data(), buf.size());
    }
}

std::vector<int32_t> GpuModel::saved_tokens(const std::string &path) const {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return {};
    StateHeader h;
    std::vector<int32_t> tokens;
    const bool ok = fread(&h, 1, sizeof h, f) == sizeof h && !memcmp(h.magic, k_state_magic, 8) && h.version == 2 && h.model_bytes == g_.file_size && h.n_layer == (uint32_t)d_.n_layer &&
                    h.head_dim == (uint32_t)d_.head_dim && h.n_embd == (uint32_t)d_.n_embd && h.n_vocab == (uint32_t)d_.n_vocab && h.kv8 == (uint32_t)kv8_ && h.kv_words == kv_words_ &&
                    (int)h.n_past < n_ctx_ && h.n_tokens == h.n_past;
    if (ok) { tokens.resize(h.n_tokens); if (fread(tokens.data(), 4, tokens.size(), f) != tokens.size()) tokens.clear(); }
    fclose(f);
    return tokens;
}

std::vector<int32_t> GpuModel::load_state(const std::string &path) {
    File f(path, "rb");
    StateHeader h;
    f.read(&h, sizeof h);
    if (memcmp(h.magic, k_state_magic, 8) || h.version != 2) throw std::runtime_error(path + " is not a saved context");
    if (h.model_bytes != g_.file_size || h.n_layer != (uint32_t)d_.n_layer || h.head_dim != (uint32_t)d_.head_dim || h.n_head_kv != (uint32_t)d_.n_head_kv ||
        h.n_embd != (uint32_t)d_.n_embd || h.n_vocab != (uint32_t)d_.n_vocab)
        throw std::runtime_error("the saved context was made with a different model");
    if (h.kv8 != (uint32_t)kv8_ || h.kv_words != kv_words_) throw std::runtime_error(std::string("the saved context uses the ") + (h.kv8 ? "8-bit" : "half-precision") + " cache; run with the same cache type");
    if ((int)h.n_past >= n_ctx_) throw std::runtime_error("the saved context (" + std::to_string(h.n_past) + " tokens) does not fit the current context size");
    std::vector<int32_t> tokens(h.n_tokens);
    f.read(tokens.data(), tokens.size() * 4);
    f.read(logits_.data(), logits_.size() * 4);
    seq_truncate(0);
    if (h.n_past > 0) take_pages(0, h.n_past);
    Seq &sq = seqs_[active_];
    std::vector<uint8_t> buf;
    auto restore = [&](const Buffer &b, const Regions &r) {
        uint64_t total = 0;
        for (auto &x : r) total += x.second;
        buf.resize(total); f.read(buf.data(), total); write_regions(b, r, buf.data());
    };
    const Regions kr = key_regions(sq, (int)h.n_past), vr = value_regions(sq, (int)h.n_past);
    for (const Buffer &b : state_bufs_) restore(b, {{0, b.size}});
    for (const auto &c : caches_) { restore(c.first, kr); restore(c.second, vr); }
    sq.len = (int)h.n_past;
    return tokens;
}

}  // namespace gfx
