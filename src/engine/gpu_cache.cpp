// GPU engine: sequences and the pages of the attention cache, and saving and restoring state.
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

void GpuModel::reset() {
    seq_truncate(0);
    state_clear();
}

void GpuModel::state_clear() {
    for (const Buffer &b : state_bufs_) dev_.fill_zero(b);
    std::fill(logits_.begin(), logits_.end(), 0.0f);
    logits_stale_ = false;
}

void GpuModel::skip_to(int n) {
    reset();
    for (auto &c : caches_) {
        dev_.fill_zero(c.first);
        dev_.fill_zero(c.second);
    }
    for (auto &c : row_caches_) dev_.fill_zero(c.first);
    for (auto &c : wcaches_) {
        dev_.fill_zero(c.first);
        dev_.fill_zero(c.second);
    }
    if (n > 0) take_pages(0, (uint32_t)n, win_lo((uint32_t)n) / page_);
    seqs_[active_].len = n;
    if (q4_) seqs_[active_].toks.assign(n, -1);   // unknown tokens: the n-gram window is cut there
    seqs_[active_].rpos.clear();
}

// ---- Sequences and cache pages ----

void GpuModel::write_page_table() {
    uint32_t *pt = (uint32_t *)pt_.mapped;
    const Seq &s = seqs_[active_];
    for (size_t i = 0; i < page_ref_.size(); i++) pt[i] = i < s.pages.size() ? s.pages[i] : 0;
}

int GpuModel::seq_create() {
    for (size_t i = 0; i < seqs_.size(); i++)
        if (!seqs_[i].live) {
            seqs_[i] = Seq{true, 0, {}, {}};
            return (int)i;
        }
    seqs_.push_back(Seq{true, 0, {}, {}});
    return (int)seqs_.size() - 1;
}

void GpuModel::release_pages(Seq &s, size_t keep) {
    while (s.pages.size() > keep) {
        uint32_t pg = s.pages.back();
        s.pages.pop_back();
        if (--page_ref_[pg] == 0) free_pages_.push_back(pg);
    }
    release_window_pages(s, keep);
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
    s.toks.assign(from.toks.begin(), from.toks.begin() + std::min<size_t>(n, from.toks.size()));
    s.rpos.assign(from.rpos.begin(), from.rpos.begin() + std::min<size_t>(n, from.rpos.size()));
    s.wpages.assign(from.wpages.begin(), from.wpages.begin() + std::min(s.pages.size(), from.wpages.size()));
    for (int32_t pg : s.wpages)
        if (pg >= 0) wpage_ref_[pg]++;
    for (int k : from.keeps)
        if (k <= n) s.keeps.push_back(k);
    s.used = from.used;
    return id;
}

void GpuModel::seq_select(int id) {
    if (!seqs_.at(id).live) throw std::runtime_error("internal: selecting a sequence that does not exist");
    active_ = id;
    seqs_[id].used = ++seq_clock_;
    if (card_pages_ < page_ref_.size() && !env(Env::TIER_NO_RETURN)) pages_to_card();
    write_page_table();
}

void GpuModel::move_page(uint32_t from, uint32_t to) {
    copy_page(from, to);
    for (Seq &q : seqs_)
        for (uint32_t &pg : q.pages)
            if (pg == from) pg = to;
    page_ref_[to] = page_ref_[from];
    page_ref_[from] = 0;
}

// A context partly in system memory, and a conversation that is returned to: while another
// one grew, its pages left the card (free_page takes those first). Its newest pages come back,
// as many as the card holds, each in exchange for a card page of another conversation or for
// one of its own older ones. A page is 26 MiB over the bus, about a millisecond; an exchange
// needs a page nobody uses to pass through, so a context without one stays as it is.
void GpuModel::pages_to_card() {
    Seq &s = seqs_[active_];
    std::vector<char> mine(page_ref_.size(), 0);
    for (uint32_t pg : s.pages) mine[pg] = 1;
    size_t keep = 0;
    if (const char *e = env(Env::TIER_KEEP)) keep = std::min<size_t>((size_t)std::max(0, atoi(e)), card_pages_);
    const size_t n = s.pages.size(), newest = card_pages_ - std::min<size_t>(keep, n);   // the first `keep` stay where they are
    const size_t first = n > newest ? n - newest : 0;
    size_t older = keep;   // the next of its own older pages to look at
    for (size_t pi = n; pi-- > first;) {
        const uint32_t pg = s.pages[pi];
        if (pg < card_pages_) continue;
        int64_t c = -1;
        for (size_t i = free_pages_.size(); i-- > 0 && c < 0;)
            if (free_pages_[i] < card_pages_) {
                c = free_pages_[i];
                free_pages_.erase(free_pages_.begin() + (long)i);
            }
        if (c < 0) {
            if (free_pages_.empty()) break;
            int64_t v = -1;
            for (uint32_t q = 0; q < card_pages_ && v < 0; q++)
                if (page_ref_[q] > 0 && !mine[q]) v = q;
            for (; older < first && v < 0; older++)
                if (s.pages[older] < card_pages_) v = s.pages[older];
            if (v < 0) break;
            const uint32_t t = free_pages_.back();   // (in system memory: no card page is free)
            free_pages_.pop_back();
            move_page((uint32_t)v, t);
            if (mine[v]) mine[t] = 1;
            mine[v] = 0;
            c = v;
        }
        move_page(pg, (uint32_t)c);
        mine[c] = 1;
        mine[pg] = 0;
        free_pages_.push_back(pg);
    }
}

void GpuModel::seq_truncate(int n) {
    Seq &s = seqs_[active_];
    if (n < 0 || n > s.len) throw std::runtime_error("internal: truncating beyond the sequence");
    release_pages(s, ((size_t)n + page_ - 1) / page_);
    s.len = n;
    if (s.toks.size() > (size_t)n) s.toks.resize(n);
    if (s.rpos.size() > (size_t)n) s.rpos.resize(n);
    if (n == 0) s.rpos.clear();
    while (!s.keeps.empty() && s.keeps.back() > n) s.keeps.pop_back();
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
// none, private copies of pages it shares. window_from: the window layers get none for the
// (logical) pages before that one, which no later query of theirs reaches.
void GpuModel::take_pages(uint32_t pos0, uint32_t n, size_t window_from) {
    Seq &s = seqs_[active_];
    uint32_t *pt = (uint32_t *)pt_.mapped;
    for (size_t pi = pos0 / page_; pi <= (pos0 + n - 1) / page_; pi++) {
        if (pi < s.pages.size() && page_ref_[s.pages[pi]] == 1) continue;
        if (free_pages_.empty()) throw std::runtime_error("context is full");
        uint32_t pg = free_page(pi);
        page_ref_[pg] = 1;
        if (pi < s.pages.size()) {
            copy_page(s.pages[pi], pg);
            page_ref_[s.pages[pi]]--;
            s.pages[pi] = pg;
        } else s.pages.push_back(pg);
        pt[pi] = pg;
    }
    if (window_) take_window_pages(pos0, n, window_from);
}

// ---- Window layers ----
// A layer with a sliding window reads the last window_ positions only, so its caches are a pool
// of pages smaller than the context. A sequence has a page there for each of its pages until
// the pool runs out; then the ones that no window needs any more go first. A sequence that lost
// pages can still be continued at its end, but no longer from everywhere before it
// (seq_resumable), and that is what the older pages are kept for as long as there is room.

void GpuModel::init_window_cache() {
    const uint64_t need = ((uint64_t)window_ + page_ - 1) / page_ + 2 + ((uint64_t)batch_cap_ + page_ - 1) / page_ + 1;   // one sequence's window and a batch
    const uint64_t pages = std::min<uint64_t>(std::max<uint64_t>(wpool_ / page_, need), (uint64_t)n_ctx_ / page_ + 1);
    wstride_ = (uint32_t)(pages * page_);
    wpage_ref_.assign(pages, 0);
    for (uint32_t i = 0; i < pages; i++) wfree_.push_back((uint32_t)pages - 1 - i);
    ptw_ = dev_.alloc_host(pt_.size);
    const bool host = env(Env::KV_HOST) != nullptr;
    for (int i = 0; i < n_window_layers() + df_layers(); i++) {
        const uint64_t planes = (uint64_t)window_heads(i) * kv_words_, group = 1ull << key_shift_;
        const uint64_t kbytes = 4ull * ((planes + group - 1) / group * group) * wstride_, vbytes = 4ull * planes * wstride_;
        if (host) wcaches_.emplace_back(dev_.alloc_host(kbytes), dev_.alloc_host(vbytes));
        else wcaches_.emplace_back(dev_.alloc(kbytes), dev_.alloc(vbytes));
        state_bytes_ += kbytes + vbytes;
    }
}

void GpuModel::release_window_pages(Seq &s, size_t keep) {
    while (s.wpages.size() > keep) {
        const int32_t pg = s.wpages.back();
        s.wpages.pop_back();
        if (pg >= 0 && --wpage_ref_[pg] == 0) wfree_.push_back((uint32_t)pg);
    }
}

void GpuModel::take_window_pages(uint32_t pos0, uint32_t n, size_t from) {
    Seq &s = seqs_[active_];
    if (from == 0 && seq_resumable(active_, (int)pos0) != (int)pos0) throw std::runtime_error("internal: the window layers' cache no longer reaches back here");
    for (size_t pi = pos0 / page_; pi <= (pos0 + n - 1) / page_; pi++) {
        const bool have = pi < s.wpages.size() && s.wpages[pi] >= 0;
        if (have && wpage_ref_[s.wpages[pi]] == 1) continue;
        int32_t pg = -1;
        if (pi >= from) {
            pg = (int32_t)free_window_page(from ? (uint32_t)(from * page_) : win_lo(pos0));
            wpage_ref_[pg] = 1;
            if (have) {
                copy_cache_page(wcaches_, wstride_, (uint32_t)s.wpages[pi], (uint32_t)pg);
                if (--wpage_ref_[s.wpages[pi]] == 0) wfree_.push_back((uint32_t)s.wpages[pi]);
            }
        }
        if (pi < s.wpages.size()) s.wpages[pi] = pg;
        else s.wpages.push_back(pg);
    }
    // A place to branch off every k_window_keep positions, besides the ones seq_keep() marks.
    const int at = (int)((pos0 + n) / k_window_keep * k_window_keep);
    if (at > (int)pos0 && (s.keeps.empty() || s.keeps.back() < at)) s.keeps.push_back(at);
}

// A page for the selected sequence, whose window now starts at position lo. With none free, one
// is taken away: from what no sequence needs to be continued (the furthest behind its end), then
// from the places kept to branch off, then from the ends of other sequences; of those two kinds
// the sequence that was selected longest ago gives first.
uint32_t GpuModel::free_window_page(uint32_t lo) {
    if (wfree_.empty()) {
        struct Use {
            int need = 0;   // 0 nobody's, 1 a kept place, 2 the end of another sequence, 3 the selected sequence's window
            uint64_t used = 0;   // when a sequence with that need was last selected
            size_t behind = SIZE_MAX;   // pages between it and the nearest end
        };
        std::vector<Use> use(wpage_ref_.size());
        for (size_t id = 0; id < seqs_.size(); id++) {
            const Seq &s = seqs_[id];
            if (!s.live) continue;
            auto mark = [&](size_t first, size_t end, int need) {
                for (size_t pi = first; pi < std::min(end, s.wpages.size()); pi++) {
                    if (s.wpages[pi] < 0) continue;
                    Use &u = use[s.wpages[pi]];
                    if (need > u.need) u.used = 0;
                    if (need >= u.need) u.used = std::max(u.used, s.used);
                    u.need = std::max(u.need, need);
                    u.behind = std::min(u.behind, s.wpages.size() - pi);
                }
            };
            mark(0, s.wpages.size(), 0);
            for (int k : s.keeps) mark(win_lo((uint32_t)k) / page_, ((size_t)k + page_ - 1) / page_, 1);
            if ((int)id == active_) mark(lo / page_, s.wpages.size(), 3);
            else mark(win_lo((uint32_t)s.len) / page_, s.wpages.size(), 2);
        }
        int64_t v = -1;
        for (size_t pg = 0; pg < use.size(); pg++) {
            const Use &u = use[pg];
            if (u.need == 3 || wpage_ref_[pg] == 0) continue;
            if (v < 0 || u.need < use[v].need ||
                (u.need == use[v].need && ((u.need && u.used != use[v].used) ? u.used < use[v].used : u.behind > use[v].behind)))
                v = (int64_t)pg;
        }
        if (v < 0) throw std::runtime_error("internal: no room in the window layers' cache");
        for (Seq &s : seqs_)
            for (int32_t &pg : s.wpages)
                if (pg == v) pg = -1;
        wpage_ref_[v] = 0;
        wfree_.push_back((uint32_t)v);
    }
    const uint32_t pg = wfree_.back();
    wfree_.pop_back();
    return pg;
}

int GpuModel::seq_resumable(int id, int n) const {
    if (!window_) return n;
    const Seq &s = seqs_.at(id);
    while (n > 0) {
        // the last page missing among those the query at position n reads (n itself is new)
        const int first = (int)(win_lo((uint32_t)n) / page_);
        int pi = (n - 1) / (int)page_;
        while (pi >= first && (size_t)pi < s.wpages.size() && s.wpages[pi] >= 0) pi--;
        if (pi < first) break;
        n = pi * (int)page_;
    }
    return n;
}

void GpuModel::seq_keep() {
    Seq &s = seqs_[active_];
    if (window_ && s.len > 0 && (s.keeps.empty() || s.keeps.back() < s.len)) s.keeps.push_back(s.len);
}

// A free page for new positions of the selected sequence, which are its logical pages from
// first_new on. With all of a context on the card: any. With part of it in system memory
// (pages from card_pages_ on): one on the card, since the newest positions are the ones
// attention chooses most (a third of its choices are among the newest 4,096 positions). When
// the card's are all taken, one of them is moved to system memory first: a page the selected
// sequence does not use, else the page of its oldest positions on the card.
uint32_t GpuModel::free_page(size_t first_new) {
    for (size_t i = free_pages_.size(); i-- > 0;)
        if (free_pages_[i] < card_pages_) {
            const uint32_t pg = free_pages_[i];
            free_pages_.erase(free_pages_.begin() + (long)i);
            return pg;
        }
    const uint32_t h = free_pages_.back();   // (every free page is in system memory)
    free_pages_.pop_back();
    Seq &s = seqs_[active_];
    std::vector<char> mine(page_ref_.size(), 0);
    for (uint32_t pg : s.pages) mine[pg] = 1;
    int64_t victim = -1;
    for (uint32_t pg = 0; pg < card_pages_ && pg < page_ref_.size() && victim < 0; pg++)
        if (page_ref_[pg] > 0 && !mine[pg]) victim = pg;
    size_t keep = 0;
    if (const char *e = env(Env::TIER_KEEP)) keep = (size_t)std::max(0, atoi(e));
    for (size_t pi = keep; pi < std::min(first_new, s.pages.size()) && victim < 0; pi++)
        if (s.pages[pi] < card_pages_) victim = s.pages[pi];
    if (victim < 0) return h;
    move_page((uint32_t)victim, h);
    write_page_table();
    return (uint32_t)victim;
}

void GpuModel::copy_page(uint32_t from, uint32_t to) {
    copy_cache_page(caches_, stride_, from, to);
    if (row_caches_.empty()) return;
    Program p(dev_);
    for (const auto &c : row_caches_) p.copy_many(c.first, c.first, {{from * page_ * c.second, to * page_ * c.second, page_ * c.second}});
    p.run();
}

void GpuModel::copy_cache_page(const std::vector<std::pair<Buffer, Buffer>> &caches, uint32_t stride, uint32_t from, uint32_t to) {
    if (caches.empty()) return;
    Program p(dev_);
    const uint64_t pb = 4ull * page_;
    for (size_t i = 0; i < caches.size(); i++) {
        // a page of the keys: its positions in every group of 2^key_shift_ interleaved planes
        const uint64_t planes = (uint64_t)(&caches == &wcaches_ ? window_heads(i) : d_.n_head_kv) * kv_words_,
                       groups = (planes + (1ull << key_shift_) - 1) >> key_shift_;
        std::vector<VkBufferCopy> rk(groups);
        for (uint64_t g = 0; g < groups; g++)
            rk[g] = {((g * stride + (uint64_t)from * page_) * 4) << key_shift_, ((g * stride + (uint64_t)to * page_) * 4) << key_shift_, pb << key_shift_};
        p.copy_many(caches[i].first, caches[i].first, rk);
        p.copy_many(caches[i].second, caches[i].second, {{from * pb * planes, to * pb * planes, pb * planes}});
    }
    p.run();
}

// The parts of a key / value cache that hold the first n positions of a sequence, in order.
GpuModel::Regions GpuModel::key_regions(const Seq &s, int n, bool window, uint32_t heads) const {
    Regions r;
    const uint64_t planes = (uint64_t)(heads ? heads : d_.n_head_kv) * kv_words_, groups = (planes + (1ull << key_shift_) - 1) >> key_shift_;
    const uint64_t stride = window ? wstride_ : stride_, first = window ? win_lo((uint32_t)n) / page_ : 0;
    for (uint64_t g = 0; g < groups; g++)
        for (uint64_t pi = first; pi * page_ < (uint64_t)n; pi++) {
            const uint64_t pg = window ? (uint64_t)s.wpages[pi] : s.pages[pi];
            r.emplace_back(((g * stride + pg * page_) * 4) << key_shift_, (4 * std::min<uint64_t>(page_, n - pi * page_)) << key_shift_);
        }
    return r;
}

GpuModel::Regions GpuModel::value_regions(const Seq &s, int n, bool window, uint32_t heads) const {
    const uint64_t row = 4ull * (heads ? heads : d_.n_head_kv) * kv_words_;
    if (!window) return row_regions(s, n, row);
    Regions r;
    for (uint64_t pi = win_lo((uint32_t)n) / page_; pi * page_ < (uint64_t)n; pi++)
        r.emplace_back((uint64_t)s.wpages[pi] * page_ * row, row * std::min<uint64_t>(page_, n - pi * page_));
    return r;
}

GpuModel::Regions GpuModel::row_regions(const Seq &s, int n, uint64_t row) const {
    Regions r;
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
        Program p(dev_);
        p.copy_many(b, xfer_, batch);
        p.run();
        memcpy(out.data() + done, xfer_.mapped, fill);
        done += fill;
        fill = 0;
        batch.clear();
    };
    for (auto [off, bytes] : regs)
        while (bytes) {
            uint64_t n = std::min(bytes, xfer_.size - fill);
            batch.push_back({off, fill, n});
            fill += n;
            off += n;
            bytes -= n;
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
        Program p(dev_);
        p.copy_many(xfer_, b, batch);
        p.run();
        done += fill;
        fill = 0;
        batch.clear();
    };
    for (auto [off, bytes] : regs)
        while (bytes) {
            uint64_t n = std::min(bytes, xfer_.size - fill);
            batch.push_back({fill, off, n});
            fill += n;
            off += n;
            bytes -= n;
            if (fill == xfer_.size || batch.size() >= 4096) flush();
        }
    flush();
}

void GpuModel::state_save(std::vector<uint8_t> &out) {
    out.resize(state_size());
    if (recurrent_bytes_) {
        snap_save_->run();
        memcpy(out.data(), snap_.mapped, recurrent_bytes_);
    }
    memcpy(out.data() + recurrent_bytes_, logits().data(), 4 * logits_.size());
}

void GpuModel::state_load(const std::vector<uint8_t> &in) {
    if (in.size() != state_size()) throw std::runtime_error("internal: state of the wrong size");
    if (recurrent_bytes_) {
        memcpy(snap_.mapped, in.data(), recurrent_bytes_);
        snap_load_->run();
    }
    memcpy(logits_.data(), in.data() + recurrent_bytes_, 4 * logits_.size());
    logits_stale_ = false;
}

namespace {
struct StateHeader {
    char magic[8];
    uint32_t version, kv8, n_layer, n_attn, head_dim, n_head_kv, kv_words, n_embd, n_vocab, n_past, n_tokens,
        window_page;   // window_page: models with window layers, whose caches are saved from a page's start; else 0
    uint64_t model_bytes;
};
const char k_state_magic[8] = {'G', 'F', 'X', 'C', 'T', 'X', '1', 0};

struct File {
    FILE *f;
    std::string path;
    File(const std::string &p, const char *mode) : f(fopen(p.c_str(), mode)), path(p) {
        if (!f) throw std::runtime_error("cannot open " + p);
    }
    ~File() {
        if (f) fclose(f);
    }
    void write(const void *d, size_t n) {
        if (n && fwrite(d, 1, n, f) != n) throw std::runtime_error("write failed: " + path);
    }
    void read(void *d, size_t n) {
        if (n && fread(d, 1, n, f) != n) throw std::runtime_error("state file is truncated: " + path);
    }
};
}   // namespace

void GpuModel::save_state(const std::string &path, const std::vector<int32_t> &tokens) {
    for (int32_t t : tokens)
        if (is_media(t)) throw std::runtime_error("a context with images cannot be saved (their numbers mean nothing to another process)");
    File f(path, "wb");
    const Seq &sq = seqs_[active_];
    StateHeader h{};
    memcpy(h.magic, k_state_magic, 8);
    h.version = 2;
    h.kv8 = kv8_;
    h.n_layer = d_.n_layer;
    h.n_attn = d_.n_attn_layers() + (mtp_ ? 1 : 0);   // with Qwen 4's prediction block: its cache too
    h.head_dim = d_.head_dim;
    h.n_head_kv = d_.n_head_kv;
    h.kv_words = kv_words_;
    h.n_embd = d_.n_embd;
    h.n_vocab = d_.n_vocab;
    h.n_past = sq.len;
    h.n_tokens = (uint32_t)tokens.size();
    h.window_page = window_layout();
    h.model_bytes = g_.file_size;
    f.write(&h, sizeof h);
    f.write(tokens.data(), tokens.size() * 4);
    f.write(logits().data(), logits_.size() * 4);
    std::vector<uint8_t> buf;
    const Regions kr = key_regions(sq, sq.len), vr = value_regions(sq, sq.len);
    for (const Buffer &b : state_bufs_) {
        read_regions(b, {{0, b.size}}, buf);
        f.write(buf.data(), buf.size());
    }
    for (const auto &c : caches_) {
        // each key plane's filled positions, then the value rows, in sequence order
        read_regions(c.first, kr, buf);
        f.write(buf.data(), buf.size());
        read_regions(c.second, vr, buf);
        f.write(buf.data(), buf.size());
    }
    if (window_) {
        for (size_t i = 0; i < wcaches_.size(); i++) {
            const auto &c = wcaches_[i];
            const Regions wk = key_regions(sq, sq.len, true, window_heads(i)), wv = value_regions(sq, sq.len, true, window_heads(i));
            read_regions(c.first, wk, buf);
            f.write(buf.data(), buf.size());
            read_regions(c.second, wv, buf);
            f.write(buf.data(), buf.size());
        }
    }
    for (const auto &c : row_caches_) {
        read_regions(c.first, row_regions(sq, sq.len, c.second), buf);
        f.write(buf.data(), buf.size());
    }
}

std::vector<int32_t> GpuModel::saved_tokens(const std::string &path) const {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return {};
    StateHeader h;
    std::vector<int32_t> tokens;
    const bool ok = fread(&h, 1, sizeof h, f) == sizeof h && !memcmp(h.magic, k_state_magic, 8) && h.version == 2 && h.model_bytes == g_.file_size &&
                    h.n_layer == (uint32_t)d_.n_layer && h.head_dim == (uint32_t)d_.head_dim && h.n_embd == (uint32_t)d_.n_embd &&
                    h.n_vocab == (uint32_t)d_.n_vocab && h.kv8 == (uint32_t)kv8_ && h.kv_words == kv_words_ && (int)h.n_past < n_ctx_ &&
                    h.n_tokens == h.n_past && h.window_page == window_layout() && h.n_attn == (uint32_t)(d_.n_attn_layers() + (mtp_ ? 1 : 0));
    if (ok) {
        tokens.resize(h.n_tokens);
        if (fread(tokens.data(), 4, tokens.size(), f) != tokens.size()) tokens.clear();
    }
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
    if (h.n_attn != (uint32_t)(d_.n_attn_layers() + (mtp_ ? 1 : 0)))
        throw std::runtime_error("the saved context was made with the model's prediction block " + std::string(mtp_ ? "off" : "on") +
                                 "; run the same way (--mtp, --no-mtp)");
    if (h.kv8 != (uint32_t)kv8_ || h.kv_words != kv_words_)
        throw std::runtime_error(std::string("the saved context uses the ") + (h.kv8 ? "8-bit" : "half-precision") + " cache; run with the same cache type");
    if (h.window_page != window_layout())
        throw std::runtime_error("the saved context's sliding-window caches are laid out differently; process the text again");
    if ((int)h.n_past >= n_ctx_) throw std::runtime_error("the saved context (" + std::to_string(h.n_past) + " tokens) does not fit the current context size");
    std::vector<int32_t> tokens(h.n_tokens);
    f.read(tokens.data(), tokens.size() * 4);
    // Image tokens name images by numbers this process gave them; another process's mean nothing.
    for (int32_t t : tokens)
        if (is_media(t)) throw std::runtime_error("the saved context holds images, which are not kept across processes");
    f.read(logits_.data(), logits_.size() * 4);
    logits_stale_ = false;
    seq_truncate(0);
    if (h.n_past > 0) take_pages(0, h.n_past, win_lo(h.n_past) / page_);
    Seq &sq = seqs_[active_];
    std::vector<uint8_t> buf;
    auto restore = [&](const Buffer &b, const Regions &r) {
        uint64_t total = 0;
        for (auto &x : r) total += x.second;
        buf.resize(total);
        f.read(buf.data(), total);
        write_regions(b, r, buf.data());
    };
    const Regions kr = key_regions(sq, (int)h.n_past), vr = value_regions(sq, (int)h.n_past);
    for (const Buffer &b : state_bufs_) restore(b, {{0, b.size}});
    for (const auto &c : caches_) {
        restore(c.first, kr);
        restore(c.second, vr);
    }
    if (window_) {
        for (size_t i = 0; i < wcaches_.size(); i++) {
            const auto &c = wcaches_[i];
            const Regions wk = key_regions(sq, (int)h.n_past, true, window_heads(i)), wv = value_regions(sq, (int)h.n_past, true, window_heads(i));
            restore(c.first, wk);
            restore(c.second, wv);
        }
    }
    for (const auto &c : row_caches_) restore(c.first, row_regions(sq, (int)h.n_past, c.second));
    sq.len = (int)h.n_past;
    if (q4_) {
        sq.toks = tokens;
        sq.toks.resize(h.n_past, -1);
    }
    return tokens;
}

}   // namespace gfx
