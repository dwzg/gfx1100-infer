// GPU engine: construction, and evaluating batches and guesses.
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

double g_t_pack = 0;
static const auto g_t_start = std::chrono::steady_clock::now();
void load_mark(const char *what) {
    if (env(Env::LOAD_TIMES)) fprintf(stderr, "[t=%.2f s] %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t_start).count(), what);
}

uint64_t GpuModel::bytes_per_token(const ModelDesc &d, bool kv8) {
    uint64_t words = kv8 ? d.head_dim / 4 + d.head_dim / 64 : d.head_dim / 2;
    // key + value cache in every attention layer; with the half-precision cache also the scores and
    // weights of the 16 queries that a batch's attention takes at a time (attn_score_w, attn_vsum_w;
    // counted whether or not the device has the matrix instructions those need)
    const bool attn_w =
        !kv8 && d.n_attn_layers() > 0 && d.head_dim % 64 == 0 && (d.n_head / std::max(1, d.n_head_kv) <= 6 || d.n_head / std::max(1, d.n_head_kv) % 8 == 0);
    int n_attn = d.n_attn_layers();
    for (const LayerDesc &l : d.layers) n_attn -= !l.recurrent && l.window > 0;   // (window layers' caches do not grow with the context)
    return (uint64_t)n_attn * 2 * 4 * d.n_head_kv * words + (attn_w ? 6ull * 16 * d.n_head : 0);
}

GpuModel::GpuModel(Device &dev, const GGUF &g, const ModelDesc &desc, int n_ctx, bool force_fp16, bool kv8, uint64_t reserve_bytes, int batch, bool allow_wmma)
    : dev_(dev), g_(g), d_(desc), n_ctx_(n_ctx), force_fp16_(force_fp16), kv8_(kv8) {
    load_mark("model constructor entered");
    dev_.note_uploads(!env(Env::NO_VERIFY));
    init_batching(batch, allow_wmma);
    // Attention of a batch on the matrix instructions. The half-precision cache's values are tiles
    // as they are; the 8-bit cache's are multiplied out in shared memory (GFX_NO_ATTN_WMMA8: not for it).
    attn_wmma_ = wmma_ && !wmma_emu_ && (!kv8_ || !env(Env::NO_ATTN_WMMA8)) && d_.n_attn_layers() > 0 && d_.head_dim % 64 == 0 &&
                 (d_.n_head / d_.n_head_kv <= 6 || d_.n_head / d_.n_head_kv % 8 == 0) && batch_ >= (int)k_attn_tile && !env(Env::NO_ATTN_WMMA);
    fuse_ = attn_wmma_ && !kv8_ && d_.n_head / d_.n_head_kv == 16 && d_.head_dim == 128 && !env(Env::NO_ATTN_FUSE);
    if (fuse_) {
        fuse_chunk_ = k_attn_tile * 2;   // (two pages of a batch of 256: 108 MB of scores and weights)
        for (Buffer *b : {&ind2_, &sub_}) *b = dev_.alloc_host((b == &sub_ ? 32ull : 64ull) * k_fuse_jobs);
    }
    if (fuse_) key_shift_ = 6;   // all 64 words of a head's key together

    layers_.resize(d_.n_layer);
    for (int il = 0; il < d_.n_layer; il++) {
        const LayerDesc &ld = d_.layers[il];
        Layer &l = layers_[il];
        l.recurrent = ld.recurrent;
        l.attn_norm = load_vector(ld.attn_norm);
        l.ffn_norm = load_vector(ld.ffn_norm);
        l.ffn_down = load_matrix(ld.ffn_down);
        // The gate and up projections become one matrix with their rows interleaved when they
        // can (same native format), so that the kernel can apply the activation itself.
        const PackFormat *pf = force_fp16_ ? nullptr : pack_format(ld.ffn_gate->type);
        if (pf && ld.ffn_gate->type == ld.ffn_up->type && ld.ffn_gate->dim(0) == ld.ffn_up->dim(0) && ld.ffn_gate->dim(1) == ld.ffn_up->dim(1) &&
            ld.ffn_gate->dim(0) % pf->sb_cols == 0 && ld.ffn_gate->dim(1) % 16 == 0 && !env(Env::NO_PAIR)) {
            const TypeInfo *ti = type_info(ld.ffn_gate->type);
            const uint64_t row_bytes = ld.ffn_gate->dim(0) / ti->block_elems * ti->block_bytes, rows = ld.ffn_gate->dim(1);
            std::vector<uint8_t> both(2 * rows * row_bytes);
            for (uint64_t r = 0; r < rows; r++) {
                memcpy(&both[2 * r * row_bytes], ld.ffn_gate->data + r * row_bytes, row_bytes);
                memcpy(&both[(2 * r + 1) * row_bytes], ld.ffn_up->data + r * row_bytes, row_bytes);
            }
            TensorInfo t = *ld.ffn_gate;
            t.name += " + up";
            t.dims = {ld.ffn_gate->dim(0), 2 * rows};
            t.data = both.data();
            t.nbytes = both.size();
            t.nelems = 2 * ld.ffn_gate->nelems;
            l.ffn_gu = load_matrix(&t);
        } else {
            l.ffn_gate = load_matrix(ld.ffn_gate);
            l.ffn_up = load_matrix(ld.ffn_up);
        }
        if (ld.recurrent) {
            l.wqkv = load_matrix(ld.wqkv);
            l.wz = load_matrix(ld.wz);
            l.wbeta = load_matrix(ld.wbeta);
            l.walpha = load_matrix(ld.walpha);
            l.ssm_out = load_matrix(ld.ssm_out);
            l.conv_w = load_vector(ld.conv);
            l.dt = load_vector(ld.dt_bias);
            l.a = load_vector(ld.ssm_a);
            l.ssm_norm = load_vector(ld.ssm_norm);
            l.state = dev_.alloc(4ull * d_.dn_v_heads * d_.dn_head_dim * d_.dn_head_dim);
            l.hist = dev_.alloc(4ull * d_.dn_conv_dim() * (d_.dn_conv - 1));
            state_bytes_ += l.state.size + l.hist.size;
            state_bufs_.push_back(l.state);
            state_bufs_.push_back(l.hist);
        } else if (ld.wgate) {
            // The output gate's rows go after each head's query rows (as Qwen 3.5 has them in its Q projection).
            if (ld.wgate->type != ld.wq->type || ld.bq) throw std::runtime_error("an attention gate in another format than the queries is not supported yet");
            const TypeInfo *ti = type_info(ld.wq->type);
            const uint64_t row_bytes = ld.wq->dim(0) / ti->block_elems * ti->block_bytes, hd = (uint64_t)d_.head_dim, head = hd * row_bytes;
            std::vector<uint8_t> both(2 * ld.wq->nbytes);
            for (int h = 0; h < d_.n_head; h++) {
                memcpy(&both[2 * h * head], ld.wq->data + h * head, head);
                memcpy(&both[(2 * h + 1) * head], ld.wgate->data + h * head, head);
            }
            TensorInfo t = *ld.wq;
            t.name += " + gate";
            t.dims = {ld.wq->dim(0), 2 * ld.wq->dim(1)};
            t.data = both.data();
            t.nbytes = both.size();
            t.nelems = 2 * ld.wq->nelems;
            l.wq = load_matrix(&t);
        } else {
            l.wq = load_matrix(ld.wq, ld.bq);
        }
        if (!ld.recurrent) {
            l.wk = load_matrix(ld.wk, ld.bk);
            l.wv = load_matrix(ld.wv, ld.bv);
            l.wo = load_matrix(ld.wo, ld.bo);
            l.has_qk_norm = ld.q_norm && ld.k_norm;
            if (l.has_qk_norm) {
                std::vector<float> both(2 * (size_t)d_.head_dim);
                dequantize(ld.q_norm->type, ld.q_norm->data, both.data(), d_.head_dim);
                dequantize(ld.k_norm->type, ld.k_norm->data, both.data() + d_.head_dim, d_.head_dim);
                l.qk_norm = dev_.alloc(both.size() * 4);
                dev_.upload(l.qk_norm, both.data(), both.size() * 4);
            }
            l.window = (uint32_t)ld.window;
            l.rope = ld.rope;
            if (l.window && window_ && l.window != window_) throw std::runtime_error("sliding windows of different lengths are not supported");
            if (l.window) window_ = l.window;
        }
        if (ld.attn_post_norm) l.attn_post = load_vector(ld.attn_post_norm);
        if (ld.ffn_post_norm) l.ffn_post = load_vector(ld.ffn_post_norm);
    }
    if (window_) {
        // the window layers' workgroup counts (as ind_ and ind2_, which init_batching made)
        indw_ = dev_.alloc_host(32ull * batch_cap_);
        ind2w_ = dev_.alloc_host(ind2_.size);
        subw_ = dev_.alloc_host(sub_.size);
        ctlw_ = dev_.alloc_host(ctl_.size);
    }
    if (d_.embd_norm) {
        std::vector<float> ones(d_.n_embd, 1.0f);
        ones_ = dev_.alloc(4ull * d_.n_embd);
        dev_.upload(ones_, ones.data(), 4ull * d_.n_embd);
    }
    output_norm_ = load_vector(d_.output_norm);
    output_ = load_matrix(d_.output);

    // act_.post (Muse Glimmer) with its half copy: about 7 bytes an element
    const uint64_t post_bytes = d_.layers.empty() || !d_.layers[0].attn_post_norm ? 0 : 7ull * batch_cap_ * d_.n_embd;
    uint64_t fixed = 4ull * batch_cap_ * (4 * d_.n_embd + 4 * d_.n_ff + 8 * d_.n_head * d_.head_dim + 4 * d_.dn_conv_dim()) + post_bytes + 4ull * d_.n_vocab +
                     2 * k_scores_budget + (16ull << 20);
    if (fuse_) fixed += 4ull * k_fuse_sums * k_attn_tile * d_.n_head * (d_.head_dim + 2);
    const int n_win = n_window_layers(), n_full = d_.n_attn_layers() - n_win;
    if (n_win) {
        // The window layers' pool, before the context gets the rest. A context that was asked for
        // comes first: the pool then takes what is left, down to what two conversations need.
        const uint64_t per_pos = 8ull * d_.n_head_kv * kv_words_, least = 2ull * (window_ + batch_cap_ + 3 * k_page);
        wpool_ = k_window_pool;
        if (n_ctx_ > 0) {
            const uint64_t freeb = dev_.vram_free();
            const uint64_t taken = reserve_bytes + fixed + first_use_bytes() + (uint64_t)n_ctx_ * (per_pos * n_full + attn_bytes_per_pos());
            wpool_ = std::min<uint64_t>(wpool_, freeb > taken ? (freeb - taken) / (per_pos * n_win) : 0);
        }
        wpool_ = std::max(wpool_, least);
        if (const char *e = env(Env::WINDOW_POOL)) wpool_ = strtoull(e, nullptr, 10);   // testing aid
        fixed += (n_ctx_ > 0 ? std::min<uint64_t>(wpool_, n_ctx_) : wpool_) * per_pos * n_win;
    }
    init_context(reserve_bytes, fixed, n_full);
    if (n_win) init_window_cache();
    size_t ci = 0, wi = 0;
    for (Layer &l : layers_)
        if (!l.recurrent) {
            const auto &c = l.window ? wcaches_[wi++] : caches_[ci++];
            l.kc = c.first;
            l.vc = c.second;
        }
    alloc_activations();
    load_mark("init finished");
    if (wmma_) verify_wmma();
    load_mark("matrix kernels verified");
    finish_init();
}

// Batch size, the matrix-instruction path, and the small host buffers every forward pass uses.
void GpuModel::init_batching(int batch, bool allow_wmma) {
    // Batching addresses per-token vectors inside shared buffers, which needs aligned vector sizes.
    if (d_.n_embd % 16 || d_.n_ff % 16 || d_.head_dim % 16 || (d_.dn_head_dim % 16))
        throw std::runtime_error("vector sizes that are not multiples of 16 are not supported");
    bool can_batch = d_.n_embd % 64 == 0 && d_.n_ff % 16 == 0 && (d_.n_head * d_.head_dim) % 16 == 0 && (d_.dn_v_heads * d_.dn_head_dim) % 16 == 0;
    batch_ = can_batch ? std::max(1, std::min(batch, ink_ || q4_ ? 2048
                                                     : nm_       ? 1024
                                                                 : 256))
                       : 1;   // a batch of a mixture of experts shares each expert among its tokens: the more tokens, the more share
    wmma_emu_ = env(Env::WMMA_EMU) != nullptr;   // testing aid, see the kernel source
    wmma_min_ = ink_ ? k_wmma_min_ink : k_wmma_min_tokens;
    if (const char *e = env(Env::WMMA_MIN)) wmma_min_ = (uint32_t)std::max(2, atoi(e));   // tuning aid
    wmma_ = allow_wmma && (dev_.caps().coop_matrix || wmma_emu_) && batch_ >= (int)wmma_min_ && !env(Env::NO_WMMA);
    if (const char *e = env(Env::TILE)) {
        int t = atoi(e);
        tile_ = (t >= 2 && t <= 8) || t == 16 ? t : 4;
        tile_forced_ = true;
    }   // tuning aid: see `gfxi bench --tile`
    const int cap_unit = (int)k_wmma_tile;   // whole tiles of tokens: 16, the largest tile of either kind of kernel
    batch_cap_ = (batch_ + cap_unit - 1) / cap_unit * cap_unit;
    if (kv8_ && d_.head_dim % 64) throw std::runtime_error("the 8-bit cache needs a head size that is a multiple of 64");
    if (d_.head_dim % 2 || d_.n_head % d_.n_head_kv) throw std::runtime_error("unsupported attention head layout");
    kv_words_ = kv8_ ? d_.head_dim / 4 + d_.head_dim / 64 : d_.head_dim / 2;
    ind_ = dev_.alloc_host(32ull * batch_cap_);
    ind2_ = dev_.alloc_host(64ull * batch_cap_);
    sub_ = dev_.alloc_host(16ull * batch_cap_);
    if (d_.head_dim > 256) throw std::runtime_error("attention heads wider than 256 are not supported");
    dummy_ = dev_.alloc(256);
    dev_.fill_zero(dummy_);
    ctl_ = dev_.alloc_host(k_ctl_header + 4ull * std::max(d_.rope_dim, 2) * batch_cap_);
    embd_ = dev_.alloc_host(4ull * d_.n_embd * batch_cap_);
    logits_host_ = dev_.alloc_host(4ull * d_.n_vocab);
    logits_.resize(d_.n_vocab);
}

// Size the context (n_ctx_ <= 0: from the free GPU memory), set up the pages and allocate
// `n_caches` paged key/value caches.
// What is allocated on the card on first use, after the context has been sized: the pool for the
// partial results of batched products (batch_part), and what a guess needs (eval_guess: the
// logits of every guessed token, a copy of the recurrent state to go back to, each recurrent
// layer's inputs for the replay). A context that takes all the memory that is left has to leave
// room for them: what does not fit on the card is put in system memory by the driver, and a
// guess's copy of the state then crosses the bus each time (Qwen 4's 66 MB in 2.5 ms, Qwen
// 3.8's 150 MB in 5.5: with that the server's guesses cost more than they saved).
// Not for Inkling: its products are not split, and its fixed share is wide enough for the rest
// (0.55 GiB stay free after a long prompt and guesses, with 0.25 reserved).
uint64_t GpuModel::first_use_bytes() const {
    if (ink_) return 0;
    uint64_t state = 0, replay = 0;
    for (const Buffer &b : state_bufs_) state += b.size;
    for (const Layer &l : layers_)
        if (l.recurrent) replay += 4ull * k_guess_max * (2ull * d_.dn_conv_dim() + 2ull * d_.dn_v_heads);
    return first_use_bytes((uint64_t)d_.n_vocab, state, replay);
}

uint64_t GpuModel::context_fit(uint64_t freeb, uint64_t reserve_bytes, uint64_t fixed, int n_caches, uint64_t extra_per_pos) const {
    const uint64_t per_pos_layer = 4ull * d_.n_head_kv * kv_words_;
    const uint64_t limit_ctx = dev_.caps().max_storage_range / std::max<uint64_t>(per_pos_layer, 4ull * d_.n_head) / 64 * 64;
    fixed += first_use_bytes();
    if (freeb <= reserve_bytes + fixed) return 0;
    // Per position: the caches, and with attention on the matrix instructions the scores and weights of 16 queries.
    uint64_t fit = (freeb - reserve_bytes - fixed) / std::max<uint64_t>(1, 2 * per_pos_layer * n_caches + extra_per_pos + attn_bytes_per_pos());
    if (d_.n_ctx_train > 0) fit = std::min<uint64_t>(fit, d_.n_ctx_train);
    fit = std::min(fit, limit_ctx) / 64 * 64;
    return fit >= k_page ? fit / k_page * k_page : fit;
}

void GpuModel::init_context(uint64_t reserve_bytes, uint64_t fixed, int n_caches, uint64_t extra_per_pos, uint64_t movable, bool may_tier) {
    const uint64_t per_pos_layer = 4ull * d_.n_head_kv * kv_words_;
    const uint64_t limit_ctx = dev_.caps().max_storage_range / std::max<uint64_t>(per_pos_layer, 4ull * d_.n_head) / 64 * 64;
    uint64_t card_ctx = 0;   // tiered: the positions on the card
    if (n_ctx_ <= 0) {
        const uint64_t freeb = dev_.vram_free();
        if (freeb <= reserve_bytes + fixed + first_use_bytes()) throw std::runtime_error("no GPU memory left for context after loading the weights");
        n_ctx_ = (int)context_fit(freeb, reserve_bytes, fixed, n_caches, extra_per_pos);
        if (n_ctx_ < 64) throw std::runtime_error("not enough GPU memory left for any context");
    } else if (may_tier && dev_.caps().sparse_align && !env(Env::NO_TIER) && !env(Env::KV_HOST)) {
        // A context that was asked for and does not fit: what a kernel reads of every position
        // (the indexer's block keys, the scores of a batch) stays on the card for all of it; the
        // caches of which only the chosen positions are read, for as many positions as fit, and
        // for the others in system memory (lab notes, item 35).
        const uint64_t freeb = dev_.vram_free(), fit = context_fit(freeb, reserve_bytes, fixed, n_caches, extra_per_pos);
        const char *force = env(Env::TIER_CARD);   // testing aid
        if (fit < (uint64_t)n_ctx_ || force) {
            // the ranges of a split buffer are whole multiples of the driver's granularity: positions in units of
            const uint64_t al = dev_.caps().sparse_align, kb = 4ull << key_shift_;
            uint64_t unit = k_page;
            while ((unit * kb) % al) unit *= 2;
            const uint64_t n = ((uint64_t)n_ctx_ + unit - 1) / unit * unit;
            const uint64_t card_only = extra_per_pos - movable + attn_bytes_per_pos();
            const uint64_t move = 2 * per_pos_layer * n_caches + movable, taken = reserve_bytes + fixed + first_use_bytes() + n * card_only;
            card_ctx = freeb > taken ? std::min(n, (freeb - taken) / move / unit * unit) : 0;
            if (force) card_ctx = std::min<uint64_t>(card_ctx, std::max<uint64_t>(2 * unit, (uint64_t)atoll(force) / unit * unit));
            if (card_ctx < 2 * unit)
                throw std::runtime_error("not enough GPU memory left for a context of " + std::to_string(n_ctx_) +
                                         " tokens, even with most of its cache in system memory");
            n_ctx_ = (int)n;
        }
    }
    // Pages: 1024 positions, or less for contexts smaller than that. A requested size is rounded
    // up to whole pages.
    page_ = k_page;
    if (const char *e = env(Env::PAGE)) page_ = (uint32_t)strtoul(e, nullptr, 10);   // testing aid
    while (page_ > 64 && page_ > (uint32_t)n_ctx_) page_ /= 2;
    for (page_shift_ = 6; (1u << page_shift_) < page_; page_shift_++) {}
    if ((1u << page_shift_) != page_) throw std::runtime_error("the page size must be a power of two, at least 64");
    n_ctx_ = (int)(((uint64_t)n_ctx_ + page_ - 1) / page_ * page_);
    if ((uint64_t)n_ctx_ > limit_ctx)
        throw std::runtime_error("context too large for this device's buffer limit (maximum " + std::to_string(limit_ctx / page_ * page_) + ")");
    stride_ = (uint32_t)n_ctx_;
    const uint32_t n_pages = (uint32_t)n_ctx_ / page_;
    page_ref_.assign(n_pages, 0);
    if (card_ctx) {
        tiered_ = true;
        card_pages_ = (uint32_t)(card_ctx / page_);
    } else if (const char *e = env(Env::CARD_PAGES)) card_pages_ = (uint32_t)std::max(1, atoi(e));   // testing aid: the page logic alone
    const bool backwards = env(Env::PAGE_REVERSE) != nullptr;   // testing aid: hand pages out from the top
    for (uint32_t i = 0; i < n_pages; i++) free_pages_.push_back(backwards ? i : n_pages - 1 - i);
    pt_ = dev_.alloc_host(4ull * n_pages);
    seqs_.resize(1);
    seqs_[0].live = true;
    write_page_table();
    for (int i = 0; i < n_caches; i++) {
        // the keys' planes in whole groups of 2^key_shift_
        const uint64_t planes = (uint64_t)d_.n_head_kv * kv_words_, group = 1ull << key_shift_;
        uint64_t kbytes = 4ull * ((planes + group - 1) / group * group) * stride_, vbytes = per_pos_layer * (uint64_t)n_ctx_;
        if (tiered_) {
            // the keys: in every group of planes, the positions from card_ctx on
            std::vector<std::pair<uint64_t, uint64_t>> host;
            const uint64_t groups = (planes + group - 1) / group, gb = 4ull * group;
            for (uint64_t g = 0; g < groups; g++) host.emplace_back((g * stride_ + card_ctx) * gb, ((uint64_t)stride_ - card_ctx) * gb);
            caches_.emplace_back(dev_.alloc_split(kbytes, host), alloc_rows(per_pos_layer, true));
        } else if (env(Env::KV_HOST)) caches_.emplace_back(dev_.alloc_host(kbytes), dev_.alloc_host(vbytes));
        else caches_.emplace_back(dev_.alloc(kbytes), dev_.alloc(vbytes));
        state_bytes_ += kbytes + vbytes;
        cache_bytes_ += kbytes + vbytes;
    }
}

Buffer GpuModel::alloc_rows(uint64_t row_bytes, bool movable) {
    const uint64_t bytes = row_bytes * (uint64_t)n_ctx_, card = (uint64_t)card_pages_ * page_;
    if (!tiered_ || !movable) return dev_.alloc(bytes);
    // (a row size that does not divide the driver's granularity: the boundary moves up to the next multiple)
    const uint64_t al = dev_.caps().sparse_align, from = (card * row_bytes + al - 1) / al * al, end = (bytes + al - 1) / al * al;
    if (from >= end) return dev_.alloc_split(bytes, {});
    return dev_.alloc_split(bytes, {{from, end - from}});
}

// Host copy of the state outside the paged caches, filled and read back with one submission each.
void GpuModel::finish_init() {
    dev_.release_stage();
    load_mark("weights uploaded");
    if (env(Env::LOAD_TIMES))
        fprintf(stderr, "load times: pack %.2f s, checksum %.2f, copy to staging %.2f, copy to the card %.2f\n", g_t_pack, g_t_sum, g_t_memcpy, g_t_copy);
    // What is on the card must be what was sent: every weight buffer is added up there and compared
    // with the sum taken while it was uploaded (20 ms for 15 GB). GFX_NO_VERIFY skips it.
    if (!env(Env::NO_VERIFY)) {
        size_t n = 0;
        const size_t bad = dev_.verify_uploads(&n);
        dev_.note_uploads(false);
        if (env(Env::TRACE)) fprintf(stderr, "[%zu uploaded buffers checked on the card, %zu differ]\n", n, bad);
        if (bad)
            throw std::runtime_error(std::to_string(bad) + " of " + std::to_string(n) +
                                     " weight buffers on the GPU do not hold what was sent to them (memory or transfer errors; check the card's memory clock)");
    }
    load_mark("uploads verified");
    for (const Buffer &b : state_bufs_) recurrent_bytes_ += b.size;
    if (recurrent_bytes_) {
        snap_ = dev_.alloc_host(recurrent_bytes_);
        snap_save_ = std::make_unique<Program>(dev_);
        snap_load_ = std::make_unique<Program>(dev_);
        uint64_t off = 0;
        for (const Buffer &b : state_bufs_) {
            snap_save_->copy(b, snap_.sub(off, b.size));
            snap_load_->copy(snap_.sub(off, b.size), b);
            off += b.size;
        }
        snap_save_->finish();
        snap_load_->finish();
    }
    reset();
    program(1, false, 0, false, (q4_ && q4_dense(0, 1)) || (nm_ && nm_dense(0, 1)));
}

Buffer GpuModel::scratch(uint64_t n_floats) {
    Buffer b = dev_.alloc(n_floats * 4);
    dev_.fill_zero(b);
    return b;
}

void GpuModel::eval_batch(const int32_t *tokens, int n, bool all_logits, bool no_logits) {
    const int n_past = seqs_[active_].len;
    if (n_past + n > n_ctx_) throw std::runtime_error("context is full");
    take_pages((uint32_t)n_past, (uint32_t)n);
    const uint32_t pos0 = (uint32_t)n_past, attn_subs = prep_batch(tokens, n, pos0);
    if (env(Env::TRACE)) {
        fprintf(stderr, "[batch of %d at position %u]\n", n, pos0);
        fflush(stderr);
    }
    program(n, all_logits, attn_subs, no_logits, (q4_ && q4_dense(pos0, n)) || (nm_ && nm_dense(pos0, n)), q4_ && q4_wide(pos0, n),
            q4_   ? q4_far(pos0, n)
            : nm_ ? nm_far(pos0, n)
                  : 0)
        .run();
    Seq &s = seqs_[active_];
    if (!batch_pos_.empty()) {
        if (s.rpos.empty())
            for (int i = 0; i < s.len; i++) s.rpos.push_back({i, i, i});
        s.rpos.insert(s.rpos.end(), batch_pos_.begin(), batch_pos_.end());
    }
    s.len += n;
    if (q4_) s.toks.insert(s.toks.end(), tokens, tokens + n);
    if (nm_) nm_after_pass(n);
}

// What a pass reads from the host for n tokens at position pos0: the embeddings, the rotations,
// the workgroup counts of the attention kernels (and a Qwen 4 batch's own, q4_fill).
uint32_t GpuModel::prep_batch(const int32_t *tokens, int n, uint32_t pos0) {
    // Embedding rows are decoded on the CPU; the table never occupies GPU memory unless it is
    // also the output projection.
    const TypeInfo *ti = type_info(d_.tok_embd->type);
    const uint64_t row_bytes = (uint64_t)(d_.n_embd / ti->block_elems) * ti->block_bytes;
    const bool mrope = batch_rope(tokens, n);
    if (q4_) q4_fill(tokens, n, pos0);
    memcpy(ctl_.mapped, &pos0, 4);
    float *rot = (float *)((char *)ctl_.mapped + k_ctl_header);
    for (int t = 0; t < n; t++) {
        float *row = (float *)embd_.mapped + (size_t)t * d_.n_embd;
        if (is_media(tokens[t]) && media_) {
            // An image token: its row of the image's embeddings.
            int gw = 0, gh = 0;
            if (!media_->grid(media_slot(tokens[t]), gw, gh) || media_index(tokens[t]) >= gw * gh)
                throw std::runtime_error("an image token of an unknown image");
            memcpy(row, media_->rows(media_slot(tokens[t])) + (size_t)media_index(tokens[t]) * d_.n_embd, 4ull * d_.n_embd);
        } else {
            if (tokens[t] < 0 || tokens[t] >= d_.n_vocab) throw std::runtime_error("token id out of range");
            if (!dequantize(d_.tok_embd->type, d_.tok_embd->data + (uint64_t)tokens[t] * row_bytes, row, d_.n_embd))
                throw std::runtime_error("no decoder for the embedding table");
        }
        // Inkling has no rotation; its queries are scaled by a slowly growing function of the position.
        if (ink_) rot[(size_t)t * 2] = 1.0f + ink_tau_alpha_ * std::log(std::max(1.0f, (float)(pos0 + t + 1) / ink_tau_floor_));
        // Rotation table for this token's position, computed in double precision.
        const RopePos rp = mrope ? batch_pos_[t] : RopePos{(int32_t)(pos0 + t), (int32_t)(pos0 + t), (int32_t)(pos0 + t)};
        const int32_t rp3[3] = {rp.t, rp.h, rp.w};
        for (int i = 0; i < d_.rope_dim / 2; i++) {
            double theta = (double)rp3[mrope ? rope_component(q4_sections(), i) : 0] * std::pow((double)d_.rope_base, -2.0 * i / d_.rope_dim);
            rot[(size_t)t * d_.rope_dim + 2 * i] = (float)std::cos(theta);
            rot[(size_t)t * d_.rope_dim + 2 * i + 1] = (float)std::sin(theta);
        }
    }
    uint32_t subs = attn_counts(pos0, n, (uint32_t *)ind_.mapped, (uint32_t *)ind2_.mapped, (uint32_t *)sub_.mapped, false);
    if (window_) {
        // The window layers' positions count from the first page their kernels read.
        const uint32_t base = win_lo(pos0), rel = pos0 - base;
        memcpy(ctlw_.mapped, ctl_.mapped, k_ctl_header + 4ull * d_.rope_dim * n);
        memcpy(ctlw_.mapped, &rel, 4);
        const Seq &s = seqs_[active_];
        uint32_t *pt = (uint32_t *)ptw_.mapped;
        for (size_t pi = base / page_; pi < s.wpages.size(); pi++) pt[pi - base / page_] = (uint32_t)std::max(0, s.wpages[pi]);
        subs |= attn_counts(rel, n, (uint32_t *)indw_.mapped, (uint32_t *)ind2w_.mapped, (uint32_t *)subw_.mapped, true) << 16;
    }
    return subs;
}

// Workgroup counts of the position-parallel attention kernels for n queries from position pos0
// on, and how the matrix-instruction kernels divide them into sub-batches (returned: how many).
// `windowed`: from the page of the earliest position that a sub-batch's window reaches.
uint32_t GpuModel::attn_counts(uint32_t pos0, int n, uint32_t *ind, uint32_t *w, uint32_t *sb, bool windowed) const {
    if (fuse_) return fused_counts(pos0, n, w, sb, windowed);
    // One query, or without the matrix instructions: enough positions for the sub-batch's last query.
    for (uint32_t q0 = 0, sub = 0; q0 < (uint32_t)n; q0 += q_batch_, sub++) {
        const uint32_t nb = std::min<uint32_t>(q_batch_, n - q0), last_pos = pos0 + q0 + nb - 1, lo = windowed ? win_lo(pos0 + q0) : 0;
        // a single query's scores: a workgroup per key head and segment of its dimensions
        const uint32_t v[8] = {last_pos / 64 + 1 - lo / 64,
                               (uint32_t)d_.n_head_kv * (n == 1 ? score_parts_ : 1),
                               nb,
                               0,
                               last_pos / page_ + 1 - lo / page_,
                               (uint32_t)d_.n_head_kv * (n == 1 ? (uint32_t)(d_.n_head / d_.n_head_kv) / vsum_heads1() : 1),
                               nb,
                               0};
        memcpy(ind + 8 * sub, v, sizeof v);
    }
    if (!attn_wmma_ || n < (int)wmma_min_) return 0;
    // Sub-batches of the matrix-instruction attention kernels. The score and partial-sum
    // buffers hold 16 queries at the full context; a batch that reaches only to position P
    // needs rows of P, so that many more queries fit and are taken together.
    const uint32_t P = pos0 + (uint32_t)n, row = (P + 31) / 32 * 32, segs = (P - 1) / page_ + 1, n_seg_max = (uint32_t)n_ctx_ / page_;
    const uint32_t tiles_max = (uint32_t)std::max<uint64_t>(
                       1, std::min<uint64_t>((uint64_t)attn_cap_tiles_ * stride_ / row, (uint64_t)attn_cap_tiles_ * n_seg_max / segs)),
                   per_sub = tiles_max * k_attn_tile;
    const uint32_t Gq = (uint32_t)(d_.n_head / d_.n_head_kv), n_hg = (Gq + k_attn_hpw - 1) / k_attn_hpw;
    // The pass is recorded once for each number of sub-batches that comes up (at most 8 for 128 tokens).
    const uint32_t attn_subs = ((uint32_t)n + per_sub - 1) / per_sub;
    for (uint32_t s = 0; s < attn_subs; s++, sb += 4, w += 16) {
        const uint32_t tq0 = s * per_sub, nq = tq0 < (uint32_t)n ? std::min(per_sub, (uint32_t)n - tq0) : 0, tiles = (nq + k_attn_tile - 1) / k_attn_tile;
        const uint32_t last = pos0 + tq0 + (nq ? nq - 1 : 0), lo = windowed ? win_lo(pos0 + tq0) : 0;
        const uint32_t v[4] = {tq0, nq, row, segs * (uint32_t)(d_.n_head * d_.head_dim)};
        memcpy(sb, v, sizeof v);
        // workgroups of: attn_score_w (32 positions, key head and group of query heads, 16 queries); attn_vsum_w (head group and 64 dimensions, page, 16 queries); attn_soft_h and attn_combine_h (head, query)
        const uint32_t c[16] = {nq ? last / 32 + 1 - lo / 32 : 0,
                                (uint32_t)d_.n_head_kv * (Gq / attn_heads_w()),
                                tiles,
                                0,
                                nq ? (uint32_t)(d_.n_head_kv * n_hg * (d_.head_dim / 64)) : 0,
                                last / page_ + 1 - lo / page_,
                                tiles,
                                0,
                                nq ? (uint32_t)d_.n_head : 0,
                                nq,
                                1,
                                0,
                                nq ? (uint32_t)d_.n_head : 0,
                                nq,
                                1,
                                0};
        memcpy(w, c, sizeof c);
    }
    return attn_subs;
}

// The same for record_attention_fused's kernels.
uint32_t GpuModel::fused_counts(uint32_t pos0, int n, uint32_t *w, uint32_t *sb, bool windowed) const {
    const uint32_t nh = (uint32_t)d_.n_head, nkv = (uint32_t)d_.n_head_kv, row_part = nh * (uint32_t)d_.head_dim, N = (uint32_t)n;
    if (n == 1) {
        const uint32_t lo = windowed ? win_lo(pos0) : 0, segs = pos0 / page_ + 1 - lo / page_;
        const uint32_t v[4] = {0, 1, stride_ + k_fuse_pad, (pos0 / page_ + 1) * row_part};
        // workgroups of attn_weigh1 (a piece of 128 positions), attn_vsum1_s (32 dimensions, page), -, attn_combine_s
        const uint32_t piece = std::min(page_, 128u);
        const uint32_t c[16] = {(pos0 - lo) / piece + 1, nkv, 1, 0, nkv * ((uint32_t)d_.head_dim / (16 * k_fuse_dims)), segs, 1, 0, 0, 0, 0, 0, nh, 1, 1, 0};
        memcpy(sb, v, sizeof v);
        memcpy(w, c, sizeof c);
        return 0;
    }
    // Sub-batches: as many queries as the partial sums have room for at this depth; each in chunks
    // of as many pages as the scores have room for. A pass is recorded per number of chunks, so
    // beyond eight that is rounded up, and the chunks there are none of have no workgroups.
    const uint32_t segs = (pos0 + N - 1) / page_ + 1, first = windowed ? win_lo(pos0) / page_ : 0;
    const uint32_t tiles_sub = std::min(std::max(1u, fuse_cap_ / segs), (N + k_attn_tile - 1) / k_attn_tile), per_sub = tiles_sub * k_attn_tile;
    const uint32_t subs = (N + per_sub - 1) / per_sub, pages = std::max(1u, fuse_chunk_ / tiles_sub);
    uint32_t chunks = (segs - first + pages - 1) / pages;
    if (chunks > 8) chunks = (chunks + 7) / 8 * 8;
    if (subs * chunks > k_fuse_jobs) throw std::runtime_error("internal: too many chunks of attention in a pass");
    const uint32_t Gq = nh / nkv;
    for (uint32_t s = 0; s < subs; s++)
        for (uint32_t c = 0; c < chunks; c++, sb += 8, w += 16) {
            const uint32_t tq0 = s * per_sub, nq = std::min(per_sub, N - tq0), tiles = (nq + k_attn_tile - 1) / k_attn_tile;
            const uint32_t end = pos0 + tq0 + nq, sg0 = first + c * pages, sg1 = std::min(sg0 + pages, (end - 1) / page_ + 1);
            const uint32_t n_seg = sg1 > sg0 ? sg1 - sg0 : 0, n_pos = n_seg ? std::min(end, sg1 * page_) - sg0 * page_ : 0;
            const uint32_t v[8] = {tq0, nq, pages * page_ + k_fuse_pad, segs * row_part, sg0, 0, 0, 0};
            const uint32_t cnt[16] = {(n_pos + 31) / 32,
                                      nkv * (Gq / attn_heads_w()),
                                      tiles,
                                      0,
                                      nkv * ((Gq + k_attn_hpw - 1) / k_attn_hpw) * ((uint32_t)d_.head_dim / 64),
                                      n_seg,
                                      tiles,
                                      0,
                                      nh,
                                      nq,
                                      n_seg,
                                      0,
                                      nh,
                                      nq,
                                      1,
                                      0};
            memcpy(sb, v, sizeof v);
            memcpy(w, cnt, sizeof cnt);
        }
    return subs | chunks << 5;
}

uint64_t GpuModel::attn_bytes_per_pos() const {
    if (!attn_wmma_) return 0;
    if (fuse_) return 2ull * d_.n_head + 8ull * d_.n_head / 64;   // one query's weights, their pieces' sums; the rest is part of what is fixed
    return 6ull * k_attn_tile * d_.n_head;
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
    // (A Qwen 4 token of a batch is 0.3 to 0.4 ms, and its attention 20 ns per token and position,
    // measured over a 5,476-token text; its passes of more than 128 tokens go in four parts too.)
    const double per_token = ink_    ? 0.8e-3 + (n_past + batch_) * 20e-9
                             : q4_   ? 0.6e-3 + (n_past + batch_) * 40e-9
                             : fuse_ ? 1.0e-3 + (n_past + batch_) * 8e-9   // (Muse Glimmer; measured: 0.75 ms, 7 ns)
                                     : 1.5e-3 + (n_past + batch_) * (attn_wmma_ ? 25e-9 : per_pos / 400e9);
    int limit = (int)std::min<double>(batch_, 0.6 / per_token), n = 1;
    // Mistral 5 Nano: a layer per submission (see gpu_nemochonk.cpp), whose experts a batch reads
    // once each: a layer of 1,024 tokens is about 50 ms.
    if (nm_) limit = batch_;
    if ((ink_ || q4_) && 4 * 0.6 / per_token > 128) limit = (int)std::min<double>(batch_, 4 * 0.6 / per_token);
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
        struct {
            uint32_t hk, n_tokens, hv_total, c_total, g_segs, g_stride;
        } ps{HK, (uint32_t)kept, HV, C, 1, 0};
        p.dispatch(dev_.pipeline("dn_step"), {R(l.g_qkv), R(l.g_alpha), R(l.g_beta), R(l.dt), R(l.a), W(l.state), W(act_.dn_o)}, &ps, sizeof ps, 4 * HV);
    }
    if (q4_) q4_guess_replay(p, kept);
    p.finish();
    return p;
}

// (Qwen 4: its n-gram history is state like the linear attention's and is put back with it. The
// sparse attention's caches need nothing: a raw key is written again with its position, and a
// block's key by the token that completes the block, before any query reads either.)
int GpuModel::guess_max() const {
    if (nm_) return 1;   // (no replay of the delta product's state yet)
    return std::min<int>({k_guess_max, batch_cap_, ink_ ? k_guess_max : (int)wmma_min_ - 1});
}

// The logits' way to the host in parts (see the header). The card's three steps after the output
// projection: the largest of every block of 64 logits, the k blocks with the largest of those,
// and the logits of these blocks; what crosses the bus is 260 bytes per block.
int GpuModel::top_max() const { return q4_ && d_.n_vocab <= 64 * 8192 && !env(Env::NO_TOP) ? k_top_cap : 0; }

void GpuModel::top_blocks(int k) {
    if (k < 0 || k > top_max()) throw std::runtime_error("internal: more blocks of logits than a pass can send");
    if (k == top_k_) return;
    logits();   // those of the last token, while the view's layout is the one they were sent in
    if (k > 0 && !top_host_.valid()) {
        const uint64_t nb = ((uint64_t)d_.n_vocab + 63) / 64, cap = (uint64_t)guess_max();
        top_keys_ = dev_.alloc(4 * cap * nb);
        top_blk_ = dev_.alloc(4 * cap * (k_top_cap + 1));
        top_val_ = dev_.alloc(4 * cap * k_top_cap * 64);
        top_host_ = dev_.alloc_host(top_val_.size + top_blk_.size);
    }
    // the passes recorded with another number of blocks
    for (auto it = programs_.begin(); it != programs_.end();) it = (it->first & k_top) ? programs_.erase(it) : std::next(it);
    top_k_ = k;
}

void GpuModel::record_top(Program &p, const Buffer &logits, uint32_t N, uint32_t stride) {
    const uint32_t nv = (uint32_t)d_.n_vocab, nb = (nv + 63) / 64, K = (uint32_t)top_k_;
    p.label("top");
    struct {
        uint32_t n, stride, nb;
    } pb{nv, stride, nb};
    p.dispatch(dev_.pipeline("logit_bmax"), {R(logits), W(top_keys_)}, &pb, sizeof pb, (nb + 15) / 16, N);
    struct {
        uint32_t nb, n_top;
    } pp{nb, K};
    p.dispatch(dev_.pipeline("logit_pick"), {R(top_keys_), W(top_blk_)}, &pp, sizeof pp, N);
    struct {
        uint32_t n, stride, n_top;
    } pt{nv, stride, K};
    p.dispatch(dev_.pipeline("logit_take"), {R(logits), R(top_blk_), W(top_val_)}, &pt, sizeof pt, K, N);
    p.copy(top_val_.sub(0, 256ull * N * K), top_host_.sub(0, 256ull * N * K));
    p.copy(top_blk_.sub(0, 4ull * N * (K + 1)), top_host_.sub(top_val_.size, 4ull * N * (K + 1)));
}

LogitView GpuModel::top_view(int at) const {
    const uint32_t *blk = (const uint32_t *)((const uint8_t *)top_host_.mapped + top_val_.size) + (size_t)at * (top_k_ + 1);
    return {d_.n_vocab, nullptr, (int)blk[0], (const int32_t *)(blk + 1), (const float *)top_host_.mapped + (size_t)at * top_k_ * 64};
}

std::vector<LogitView> GpuModel::top_of(const float *rows, int n) {
    if (!top_active() || n < 1 || n > guess_max()) throw std::runtime_error("internal: top_of needs top_blocks and at most guess_max() rows");
    logits();   // the last token's view is overwritten
    const uint64_t bytes = 4ull * n * d_.n_vocab;
    if (!top_rows_.valid()) top_rows_ = dev_.alloc(4ull * guess_max() * d_.n_vocab);
    dev_.upload(top_rows_, rows, bytes);
    Program p(dev_);
    record_top(p, top_rows_, (uint32_t)n, (uint32_t)d_.n_vocab);
    p.finish();
    p.run();
    std::vector<LogitView> v;
    for (int i = 0; i < n; i++) v.push_back(top_view(i));
    return v;
}

LogitView GpuModel::view() {
    if (logits_stale_) return top_view(view_at_);
    return {d_.n_vocab, logits_.data()};
}

const std::vector<float> &GpuModel::logits() {
    if (logits_stale_) {
        Program p(dev_);
        p.copy(logits_at_, logits_host_);
        p.finish();
        p.run();
        memcpy(logits_.data(), logits_host_.mapped, logits_.size() * 4);
        logits_stale_ = false;
    }
    return logits_;
}

int GpuModel::eval_guess(const int32_t *tokens, int n, const std::function<int32_t(const LogitView &logits)> &next, std::vector<int32_t> &out) {
    if (n <= 0) throw std::runtime_error("eval_guess needs at least one token");
    n = std::min(n, guess_max());
    if (n == 1) {
        out.push_back(next(eval_view(tokens, 1)));
        return 1;
    }
    // rs: floats from one token's logits to the next (an Inkling output projection has more rows than the vocabulary)
    const size_t nv = logits_.size(), rs = std::max<size_t>(nv, ink_logit_rows_);
    if (!logits_all_.valid()) {
        logits_all_ = dev_.alloc(4ull * guess_max() * rs);
        logits_all_host_ = dev_.alloc_host(4ull * guess_max() * rs);
        if (recurrent_bytes_) {
            shadow_ = dev_.alloc(recurrent_bytes_);
            shadow_save_ = std::make_unique<Program>(dev_);
            shadow_load_ = std::make_unique<Program>(dev_);
            uint64_t off = 0;
            // Inkling: only what a wrong guess leaves wrong is kept, the convolutions' histories.
            // Its caches need no putting back: a ring's places written by the tokens taken back
            // are those of positions further behind any later query than its window reaches, and
            // are written again before they are read as anything else.
            for (const Buffer &b : ink_ ? ink_guess_state() : state_bufs_) {
                shadow_save_->copy(b, shadow_.sub(off, b.size));
                shadow_load_->copy(shadow_.sub(off, b.size), b);
                off += b.size;
            }
            shadow_save_->finish();
            shadow_load_->finish();
            if (d_.dn_head_dim == 128 && !env(Env::DN_OLD) && !env(Env::GUESS_REDO))
                for (Layer &l : layers_)
                    if (l.recurrent) {
                        const uint64_t per_token = 4ull * guess_max();
                        l.g_mixed = dev_.alloc(per_token * d_.dn_conv_dim());
                        l.g_qkv = dev_.alloc(per_token * d_.dn_conv_dim());
                        l.g_alpha = dev_.alloc(per_token * d_.dn_v_heads);
                        l.g_beta = dev_.alloc(per_token * d_.dn_v_heads);
                    }
        }
    }
    bool replay = recurrent_bytes_ != 0 && !ink_;
    const bool ink_fix = ink_ && recurrent_bytes_ && ink_guess_keep();   // Inkling: the convolutions' histories are put right from what the guess kept
    for (const Layer &l : layers_)
        if (l.recurrent && !l.g_qkv.valid()) replay = false;
    const int base = seqs_[active_].len;
    if (recurrent_bytes_) shadow_save_->run();
    const bool top = top_active();
    eval_batch(tokens, n, true);
    float *rows = (float *)logits_all_host_.mapped;
    if (ink_softcap_ != 0.0f)
        for (size_t i = 0; i < (size_t)n * rs; i++) rows[i] = ink_softcap_ * std::tanh(rows[i] / ink_softcap_);
    int kept = 0;
    for (;;) {
        const int32_t t = next(top ? top_view(kept) : LogitView{(int)nv, rows + (size_t)kept * rs});
        out.push_back(t);
        kept++;
        if (kept == n || t != tokens[kept]) break;
    }
    if (kept == n || !recurrent_bytes_ || replay || ink_fix) {
        // Attention only looks back, so the cache entries of the kept tokens are right as they are.
        // The linear-attention state has taken in the wrong guesses: back to before, and its
        // update again for the kept tokens only, from what each layer fed it.
        if (kept < n) seq_truncate(base + kept);
        if (kept < n && replay) {
            shadow_load_->run();
            guess_replay(kept).run();
        }
        if (kept < n && ink_fix) ink_guess_fix(kept, shadow_);
        logits_stale_ = top;
        if (top) {
            logits_at_ = logits_all_.sub(4ull * (kept - 1) * rs, 4ull * nv);
            view_at_ = kept - 1;
        } else memcpy(logits_.data(), rows + (size_t)(kept - 1) * rs, nv * 4);
    } else {
        // Without the layers' own buffers (other head sizes): back to before, and the whole pass again with the kept tokens.
        seq_truncate(base);
        shadow_load_->run();
        eval_run(tokens, kept);
    }
    return kept;
}

void GpuModel::eval_run(const int32_t *tokens, int n) {
    if (n <= 0) throw std::runtime_error("eval needs at least one token");
    for (int done = 0; done < n;) {
        int take = std::min(batch_limit(seqs_[active_].len), n - done);
        eval_batch(tokens + done, take, false, done + take < n && !logits_every_batch_);
        done += take;
    }
    logits_stale_ = top_active();
    if (logits_stale_) {
        // the pass sent the blocks of the last token's largest logits; the logits stay on the card
        logits_at_ = act_.logits;
        view_at_ = 0;
        return;
    }
    memcpy(logits_.data(), logits_host_.mapped, logits_.size() * 4);
    if (ink_softcap_ != 0.0f)
        for (float &v : logits_) v = ink_softcap_ * std::tanh(v / ink_softcap_);
}

const std::vector<float> &GpuModel::eval(const int32_t *tokens, int n) {
    eval_run(tokens, n);
    return logits();
}

LogitView GpuModel::eval_view(const int32_t *tokens, int n) {
    eval_run(tokens, n);
    return view();
}

}  // namespace gfx
