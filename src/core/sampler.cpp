#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gfx {

namespace {
constexpr int k_block = k_logit_block;

// The largest logit of every block of 64. Sixteen maxima side by side, which a compiler turns
// into vector instructions; one running maximum it does not.
void block_maxima(const float *x, int n, std::vector<float> &bm) {
    const int nb = (n + k_block - 1) / k_block;
    bm.resize(nb);
    int b = 0;
    for (; (b + 1) * k_block <= n; b++) {
        const float *p = x + (size_t)b * k_block;
        float m[16];
        for (int j = 0; j < 16; j++) m[j] = p[j];
        for (int i = 16; i < k_block; i += 16)
            for (int j = 0; j < 16; j++) m[j] = p[i + j] > m[j] ? p[i + j] : m[j];
        for (int w = 8; w >= 1; w /= 2)
            for (int j = 0; j < w; j++) m[j] = m[j + w] > m[j] ? m[j + w] : m[j];
        bm[b] = m[0];
    }
    if (b < nb) bm[b] = *std::max_element(x + (size_t)b * k_block, x + n);
}
}  // namespace

int32_t argmax(const float *logits, int n) {
    if (n < 4 * k_block) return (int32_t)(std::max_element(logits, logits + n) - logits);
    static thread_local std::vector<float> bm;
    block_maxima(logits, n, bm);
    const int b = (int)(std::max_element(bm.begin(), bm.end()) - bm.begin());   // the first block that holds the largest
    const float *p = logits + (size_t)b * k_block;
    return (int32_t)(std::max_element(p, std::min(p + k_block, logits + n)) - logits);
}

void top_blocks(const float *logits, int n, int k, std::vector<int32_t> &block, std::vector<float> &value) {
    std::vector<float> bm;
    block_maxima(logits, n, bm);
    std::vector<int32_t> order(bm.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int32_t)i;
    const size_t keep = std::min<size_t>(std::max(k, 0), order.size());
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int32_t a, int32_t b) { return bm[a] > bm[b] || (bm[a] == bm[b] && a < b); });
    block.assign(order.begin(), order.begin() + keep);
    std::sort(block.begin(), block.end());
    value.assign(keep * k_block, 0.0f);
    for (size_t i = 0; i < keep; i++)
        for (int j = block[i] * k_block, e = std::min(n, j + k_block), o = 0; j < e; j++, o++) value[i * k_block + o] = logits[j];
}

int32_t argmax(const LogitView &v) {
    if (v.all) return argmax(v.all, v.n_vocab);
    if (v.n_blocks < 1) throw std::runtime_error("internal: a view of the logits without blocks");
    int32_t best = -1;
    float m = 0;
    for (int i = 0; i < v.n_blocks; i++)
        for (int j = v.block[i] * k_block, e = std::min(v.n_vocab, j + k_block), o = 0; j < e; j++, o++)
            if (best < 0 || v.value[i * k_block + o] > m) {
                m = v.value[i * k_block + o];
                best = j;
            }
    return best;
}

float logit_of(const LogitView &v, int32_t a) {
    if (v.all) return v.all[a];
    for (int i = 0; i < v.n_blocks; i++)
        if (v.block[i] == a / k_block) return v.value[i * k_block + a % k_block];
    return -INFINITY;
}

float runner_up(const LogitView &v, int32_t a) {
    float second = -3e38f;
    if (v.all) {
        for (int i = 0; i < v.n_vocab; i++)
            if (i != a && v.all[i] > second) second = v.all[i];
        return second;
    }
    if (v.n_blocks < 2 && v.n_vocab > k_block) throw std::runtime_error("internal: the second largest logit needs two blocks of the view");
    for (int i = 0; i < v.n_blocks; i++)
        for (int j = v.block[i] * k_block, e = std::min(v.n_vocab, j + k_block), o = 0; j < e; j++, o++)
            if (j != a && v.value[i * k_block + o] > second) second = v.value[i * k_block + o];
    return second;
}

bool Sampler::banned(int32_t t) const {
    for (int32_t b : p_.banned)
        if (b == t) return true;
    return false;
}

int32_t Sampler::sample(const LogitView &v) {
    if (v.all) return sample(v.all, v.n_vocab);
    if (p_.temperature <= 0.0f && p_.banned.empty()) return argmax(v);
    if (p_.temperature <= 0.0f) {   // the largest logit of a token that is not banned
        int32_t best = -1;
        float m = 0;
        for (int i = 0; i < v.n_blocks; i++)
            for (int j = v.block[i] * k_block, e = std::min(v.n_vocab, j + k_block), o = 0; j < e; j++, o++)
                if (!banned(j) && (best < 0 || v.value[i * k_block + o] > m)) {
                    m = v.value[i * k_block + o];
                    best = j;
                }
        return best;
    }
    const int need = blocks_needed(), n_all = (v.n_vocab + k_block - 1) / k_block;
    if (need == 0 || v.n_blocks < std::min(need, n_all)) throw std::runtime_error("internal: a view of the logits with too few blocks for this sampler");
    cand_.clear();
    for (int i = 0; i < v.n_blocks; i++)
        for (int j = v.block[i] * k_block, e = std::min(v.n_vocab, j + k_block), o = 0; j < e; j++, o++)
            if (!banned(j)) cand_.push_back({v.value[i * k_block + o], j});
    const size_t keep = std::min<size_t>((size_t)p_.top_k, cand_.size());
    std::partial_sort(cand_.begin(), cand_.begin() + keep, cand_.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    cand_.resize(keep);
    return draw();
}

int32_t Sampler::sample(const float *logits, int n) {
    if (!p_.banned.empty()) {   // rare (a reply that must not call a tool): the plain way, on a copy
        std::vector<float> l(logits, logits + n);
        for (int32_t b : p_.banned)
            if (b >= 0 && b < n) l[b] = -3e38f;
        SamplerParams q = p_;
        q.banned.clear();
        Sampler plain(q);
        plain.rng_ = rng_;
        const int32_t t = plain.sample(l.data(), n);
        rng_ = plain.rng_;
        return t;
    }
    if (p_.temperature <= 0.0f) return argmax(logits, n);
    size_t keep = (p_.top_k > 0 && p_.top_k < n) ? (size_t)p_.top_k : (size_t)n;
    // Largest first, and of equal logits the lower token first.
    auto before = [](const auto &a, const auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    cand_.clear();
    if (keep * 4 * k_block < (size_t)n) {
        // The `keep` largest logits are in the `keep` blocks with the largest maxima: a logit in any
        // other block has that many larger ones before it. So one pass for the maxima, and the
        // candidates are 64 per kept token instead of the vocabulary (as pairs to sort, the
        // vocabulary was 0.6 ms of every sampled token).
        block_maxima(logits, n, bmax_);
        blocks_.resize(bmax_.size());
        for (size_t i = 0; i < blocks_.size(); i++) blocks_[i] = (int32_t)i;
        std::partial_sort(blocks_.begin(), blocks_.begin() + keep, blocks_.end(),
                          [&](int32_t a, int32_t b) { return bmax_[a] > bmax_[b] || (bmax_[a] == bmax_[b] && a < b); });
        for (size_t i = 0; i < keep; i++)
            for (int j = blocks_[i] * k_block, e = std::min(n, j + k_block); j < e; j++) cand_.push_back({logits[j], j});
        std::partial_sort(cand_.begin(), cand_.begin() + keep, cand_.end(), before);
        cand_.resize(keep);
    } else {
        cand_.resize(n);
        for (int i = 0; i < n; i++) cand_[i] = {logits[i], i};
        if (keep < cand_.size()) {
            std::partial_sort(cand_.begin(), cand_.begin() + keep, cand_.end(), before);
            cand_.resize(keep);
        } else std::sort(cand_.begin(), cand_.end(), before);
    }
    return draw();
}

int32_t Sampler::draw() {
    float mx = cand_[0].first;
    double sum = 0;
    for (auto &c : cand_) {
        c.first = std::exp((c.first - mx) / p_.temperature);
        sum += c.first;
    }
    if (p_.top_p < 1.0f) {
        double acc = 0;
        size_t cut = cand_.size();
        for (size_t i = 0; i < cand_.size(); i++) {
            acc += cand_[i].first / sum;
            if (acc >= p_.top_p) {
                cut = i + 1;
                break;
            }
        }
        cand_.resize(cut);
        sum = 0;
        for (auto &c : cand_) sum += c.first;
    }
    double r = std::uniform_real_distribution<double>(0.0, sum)(rng_), acc = 0;
    for (auto &c : cand_) {
        acc += c.first;
        if (r < acc) return c.second;
    }
    return cand_.back().second;
}

}  // namespace gfx
