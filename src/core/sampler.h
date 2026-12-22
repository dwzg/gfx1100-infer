// Token sampling: temperature, top-k and nucleus (top-p) filtering.
#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace gfx {

struct SamplerParams {
    float temperature = 0.7f;  // <= 0 selects the most likely token
    int top_k = 20;            // <= 0 disables
    float top_p = 0.8f;        // >= 1 disables
    uint64_t seed = 0;
    // Tokens never drawn (the server's way to keep a reply from opening a tool call). Each costs
    // the view one block more, so that the candidates kept are still the largest of the others.
    std::vector<int32_t> banned;
};

// A position's logits as a sampler reads them: all of them (`all`), or, where the engine sends
// only those (GpuModel::top_blocks), the blocks of 64 logits that hold the largest: n_blocks
// blocks with the largest maxima, of equal maxima the lower blocks first; block[i] is a block's
// number, ascending, and value + 64 i its logits. The k largest logits are in the k blocks with
// the largest maxima, so a sampler that keeps k candidates draws the same token from k or more
// blocks as from all the logits.
struct LogitView {
    int n_vocab = 0;
    const float *all = nullptr;
    int n_blocks = 0;
    const int32_t *block = nullptr;
    const float *value = nullptr;
};
constexpr int k_logit_block = 64;

// The blocks of a LogitView for k candidates, from all the logits: what the card computes
// (logit_bmax.comp, logit_pick.comp, logit_take.comp), on the host.
void top_blocks(const float *logits, int n_vocab, int k, std::vector<int32_t> &block, std::vector<float> &value);

// The index of the largest logit, the first of them if several are equal (as std::max_element,
// which takes 0.15 ms for a vocabulary of 250,000 where this takes 0.02).
int32_t argmax(const float *logits, int n_vocab);
int32_t argmax(const LogitView &v);
// The largest logit other than token a's (--near, the reports of narrow choices). A view in
// blocks needs two of them.
float runner_up(const LogitView &v, int32_t a);
// Token a's logit; minus infinity if the view does not have it.
float logit_of(const LogitView &v, int32_t a);

class Sampler {
  public:
    explicit Sampler(const SamplerParams &p) : p_(p), rng_(p.seed) {}
    int32_t sample(const float *logits, int n_vocab);
    int32_t sample(const LogitView &v);
    // The blocks a LogitView needs for this sampler: the candidates it keeps; 0: all the logits.
    int blocks_needed() const {
        const int base = p_.temperature <= 0.0f ? 1 : p_.top_k > 0 ? p_.top_k : 0;
        return base == 0 ? 0 : base + (int)p_.banned.size();
    }

  private:
    int32_t draw();   // from cand_, the kept candidates, largest first
    bool banned(int32_t t) const;
    SamplerParams p_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, int32_t>> cand_;
    std::vector<float> bmax_;
    std::vector<int32_t> blocks_;
};

}  // namespace gfx
