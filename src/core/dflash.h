// DFlash2 drafters: a small model beside a large one (its target) that guesses the next tokens a
// block at a time. It reads the target's residual stream before a few of its layers, one row per
// token of the context; its five layers keep keys and values made from those rows (inject), and a
// block (the token just chosen and masks after it) attends to them and to itself, in both
// directions (draft). For every mask it then has a few candidates and scores for each pair of
// neighbouring ones; the guess is the best path from candidate to candidate (dflash_walk).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "gguf.h"
#include "model.h"

namespace gfx {

class ThreadPool;

struct DflashLayer {
    const TensorInfo *attn_norm, *ffn_norm, *wq, *wk, *wv, *wo, *q_norm, *k_norm, *gate, *up, *down;
    // A short convolution over the block, before and after either part of a layer: its weights are
    // the base's, [side][tap][n_embd], plus what the projection makes of the token's normalised
    // row, [side][tap][group of channels].
    const TensorInfo *attn_base, *attn_proj, *ffn_base, *ffn_proj;
};

struct DflashDesc {
    std::string name;
    int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0;
    int window = 0, block = 0, group = 0, rank = 0, top_k = 0;
    int32_t mask = -1;
    float eps = 1e-5f, rope_base = 10000.0f;
    std::vector<int> taps;   // the target's layers whose input it reads, ascending
    const TensorInfo *fc = nullptr, *fc_norm = nullptr, *out_norm = nullptr;
    const TensorInfo *sel_prev = nullptr, *sel_next = nullptr, *sel_hidden = nullptr;
    std::vector<DflashLayer> layers;
    int n_groups() const { return n_embd / group; }
    static constexpr int k_taps = 2;   // the convolution's: the row itself and the one before it
};
// Throws what is missing or does not fit the target.
DflashDesc describe_dflash(const GGUF &g, const ModelDesc &target);

// What a draft leaves to be chosen from, for the positions after the block's first token.
struct DflashLattice {
    int n = 0;
    std::vector<int32_t> ids;   // [n][top_k]
    std::vector<float> logit;   // the same candidates' logits
    std::vector<float> gate;    // [n][rank]
};
struct DflashGuess {
    int32_t token;
    float p;   // the selector's probability of it, given the one before
};
std::vector<DflashGuess> dflash_walk(const DflashDesc &d, const DflashLattice &l, int32_t first);

// The plain version on the CPU, which the card's is compared with.
class DflashRef {
  public:
    DflashRef(const DflashDesc &d, const ModelDesc &target, int threads);
    ~DflashRef();
    // The target's rows (taps side by side) of the context's next `n` tokens.
    void inject(const float *rows, int n);
    int n_past() const { return n_past_; }
    void truncate(int n) { n_past_ = n; }
    // A block of `n` tokens after the context, `first` and masks.
    DflashLattice draft(int32_t first, int n);

  private:
    void matmul(const TensorInfo *w, const float *x, float *y, int n);   // n rows of x, each times w
    const std::vector<float> &all(const TensorInfo *w);
    void norm(float *x, int n, const TensorInfo *w);
    void rope(float *x, int heads, int pos) const;
    DflashDesc d_;
    ModelDesc t_;
    int n_past_ = 0;
    std::unique_ptr<ThreadPool> pool_;
    std::vector<std::vector<float>> k_, v_;   // per layer, [position][kv heads x head size]
    std::vector<std::pair<const TensorInfo *, std::vector<float>>> small_;
};

}  // namespace gfx
