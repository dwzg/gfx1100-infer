// Mistral 5 Nano (published as NemoChonk-Nano-95B-A7B-Preview; architecture "nemochonk", as
// llama.cpp names it): model description and a plain CPU reference of its forward pass.
//
// The architecture, in short (llama.cpp src/models/nemochonk.cpp, Mistral's vLLM fork):
//   - Three residual streams. A sublayer reads a weighted sum of them (the weights already
//     sigmoid-ed in the file) through an RMS norm, and writes back: every stream scaled by its
//     retention (a 3 x 3 diagonal matrix in the file) plus the sublayer's output times a weight
//     per stream. The output head reads the streams the same way.
//   - 40 blocks of a token mixer and an optional feed-forward. 32 mixers are a Gated DeltaProduct:
//     the gated delta rule of Qwen 3.5 run three times per token, with three keys, values and
//     betas, the decay on the first update and the query read after the last; values of 64 per
//     head against keys of 128. 8 are multi-query attention (16 heads, one key / value head of
//     256, no position encoding) made sparse beyond 2,048 positions: a small indexer scores every
//     earlier position and a query attends to the 2,048 best.
//   - Feed-forwards: four dense ones, 28 mixtures of experts, the rest none. An expert block
//     routes 10 of 512 experts on a "shortcut" read from the streams before the mixer, in a
//     latent of 768 (projected down, experts, RMS norm, projected up), and adds a shared expert
//     that reads the usual post-mixer input. Every activation is relu(16 tanh(x / 16)) squared.
//   - Routing: top 10 by sigmoid(logit) + bias; weights sigmoid(logit) of those, normalised to
//     sum 1, times 3.16.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"

namespace gfx {

class ThreadPool;

struct NemoLayer {
    bool recurrent = false;   // Gated DeltaProduct; otherwise sparse multi-query attention
    int n_ff = 0;             // dense feed-forward width (0: none)
    int n_ff_exp = 0;         // expert width (0: no experts)
    // the streams: read weights and their norm, retention and write weights
    const TensorInfo *attn_read = nullptr, *attn_norm = nullptr, *attn_mix = nullptr, *attn_write = nullptr;
    const TensorInfo *ffn_read = nullptr, *ffn_norm = nullptr, *ffn_mix = nullptr, *ffn_write = nullptr;
    const TensorInfo *moe_read = nullptr, *moe_norm = nullptr;   // the experts' shortcut
    // both mixers
    const TensorInfo *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    // Gated DeltaProduct
    const TensorInfo *wg = nullptr, *conv = nullptr, *ssm_alpha = nullptr, *ssm_beta = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *ssm_norm = nullptr;
    // the attention's indexer
    const TensorInfo *idx_q_norm = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
    const TensorInfo *idx_q = nullptr, *idx_k = nullptr, *idx_proj = nullptr;
    // feed-forward
    const TensorInfo *ffn_up = nullptr, *ffn_down = nullptr;
    const TensorInfo *router = nullptr, *router_bias = nullptr, *latent_down = nullptr, *latent_up = nullptr, *routed_norm = nullptr;
    const TensorInfo *up_exps = nullptr, *down_exps = nullptr, *up_shexp = nullptr, *down_shexp = nullptr;
};

struct NemoDesc {
    std::string name;
    int n_vocab = 0, n_embd = 0, n_layer = 0, n_ctx_train = 0;
    int n_head = 0, head_dim = 0;   // one key / value head
    int n_stream = 0;
    float rms_eps = 1e-5f, ln_eps = 1e-6f;
    // Gated DeltaProduct: heads, key and value dimensions of a head, updates per token, convolution width
    int gdp_heads = 0, gdp_k = 0, gdp_v = 0, gdp_steps = 0, gdp_conv = 0;
    int gdp_channels() const { return gdp_heads * (gdp_k + gdp_steps * (gdp_k + gdp_v)); }
    // indexer
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    // experts
    int n_expert = 0, n_expert_used = 0, n_latent = 0;
    float expert_scale = 1.0f, act_clamp = 16.0f;
    const TensorInfo *tok_embd = nullptr, *output = nullptr, *output_norm = nullptr, *head_read = nullptr;
    std::vector<NemoLayer> layers;

    int n_attn_layers() const {
        int n = 0;
        for (const auto &l : layers) n += !l.recurrent;
        return n;
    }
    int n_moe_layers() const {
        int n = 0;
        for (const auto &l : layers) n += l.n_ff_exp > 0;
        return n;
    }
};

bool is_nemochonk(const GGUF &g);
// Throws std::runtime_error naming what is missing or unexpected.
NemoDesc describe_nemochonk(const GGUF &g);

// One token at a time, scalar, single precision. Weights are decoded from the file as they are
// used, except the small ones.
class NemoRef {
  public:
    NemoRef(const GGUF &g, const NemoDesc &desc, int n_ctx, int n_threads);
    ~NemoRef();
    void reset();
    int n_past() const { return n_past_; }
    int n_ctx() const { return n_ctx_; }
    const std::vector<float> &eval(const int32_t *tokens, int n);
    // The experts the last token used, per layer (empty for a layer without experts).
    const std::vector<std::vector<int>> &last_experts() const { return experts_; }
    // The next token takes these experts in each layer instead of choosing its own (weighted as
    // the router weights them), for comparing with an engine whose choice near a tie fell the
    // other way.
    void force_experts(std::vector<std::vector<int>> per_layer) { forced_ = std::move(per_layer); }
    // The smallest margin by which an expert was chosen over the best one left out (in the
    // biased score), since the last call, and the layer it was in.
    float take_closest_gap(int *layer) {
        const float g = gap_;
        if (layer) *layer = gap_layer_;
        gap_ = 1e30f;
        gap_layer_ = -1;
        return g;
    }

  private:
    using Vec = std::vector<float>;
    const float *full(const TensorInfo *t);
    void matvec(const TensorInfo *w, const float *x, float *y, uint64_t row0 = 0, uint64_t rows = 0);
    void rms_norm(const float *x, const float *w, float *y, int n, int groups);
    void layer_norm(const float *x, const float *w, const float *b, float *y, int n);
    void read(const TensorInfo *weights, const TensorInfo *norm, float *out);
    void write(const TensorInfo *mix, const TensorInfo *weights, const float *update);
    void attention(int il, int slot, const float *h, float *out);
    void delta_product(int il, int slot, const float *h, float *out);
    void dense(const TensorInfo *up, const TensorInfo *down, int ff, const float *h, float *out);
    void experts(int il, const float *h, const float *shortcut, float *out);
    void eval_one(int32_t token);

    NemoDesc d_;
    int n_ctx_, n_past_ = 0;
    std::unique_ptr<ThreadPool> pool_;
    std::unordered_map<const TensorInfo *, Vec> decoded_;   // the small tensors
    std::vector<int> slot_;                                 // layer -> index among attention / recurrent layers
    std::vector<Vec> k_cache_, v_cache_, idx_cache_;        // per attention layer: [position][head_dim], [position][idx_dim]
    std::vector<Vec> state_, conv_;                         // per recurrent layer: [head][value][key], [channel][conv - 1]
    std::vector<std::vector<int>> experts_, forced_;
    float gap_ = 1e30f;
    int gap_layer_ = -1;
    Vec res_, logits_;                                      // res_: [n_stream][n_embd]
};

}  // namespace gfx
