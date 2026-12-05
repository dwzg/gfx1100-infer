#include "sampler.h"

#include <algorithm>
#include <cmath>

namespace gfx {

namespace {
constexpr int k_block = 64;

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

int32_t Sampler::sample(const float *logits, int n) {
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
