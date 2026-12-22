// Model description: hyper-parameters and the tensors of each layer, resolved from a GGUF file.
#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"

namespace gfx {

enum class Arch {
    Llama,   // pre-norm decoder with rotary attention and SwiGLU (llama, qwen2, qwen3 families; Muse Glimmer)
    Qwen35,  // hybrid: gated delta-net (linear attention) layers with periodic gated full attention
};

struct LayerDesc {
    bool recurrent = false;  // true: gated delta-net layer; false: full attention layer
    const TensorInfo *attn_norm = nullptr, *ffn_norm = nullptr;
    // full attention
    const TensorInfo *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const TensorInfo *bq = nullptr, *bk = nullptr, *bv = nullptr, *bo = nullptr;
    const TensorInfo *q_norm = nullptr, *k_norm = nullptr;
    const TensorInfo *wgate = nullptr;   // the attention's output gate as a matrix of its own (Muse Glimmer; Qwen 3.5's is part of wq)
    int window = 0;                      // attends to the last `window` positions only (0: to all)
    bool rope = true;                    // rotary position encoding on its queries and keys
    // norms of the attention's and the feed-forward part's results before they join the residual (Muse Glimmer)
    const TensorInfo *attn_post_norm = nullptr, *ffn_post_norm = nullptr;
    // gated delta-net
    const TensorInfo *wqkv = nullptr, *wz = nullptr, *conv = nullptr, *dt_bias = nullptr, *ssm_a = nullptr;
    const TensorInfo *wbeta = nullptr, *walpha = nullptr, *ssm_norm = nullptr, *ssm_out = nullptr;
    // feed-forward
    const TensorInfo *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
};

struct ModelDesc {
    Arch arch = Arch::Llama;
    std::string arch_name, name;
    int n_vocab = 0, n_embd = 0, n_layer = 0, n_ff = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    float norm_eps = 1e-5f;
    // rotary position encoding
    int rope_dim = 0;            // number of leading dimensions of each head that are rotated
    float rope_base = 10000.0f;
    bool rope_half_split = false;  // false: pairs (2i, 2i+1); true: pairs (i, i + rope_dim/2)
    bool q_has_gate = false;       // the attention has a per-head output gate (in the Q projection, or LayerDesc::wgate)
    // Muse Glimmer: the token embedding is RMS-normalised (without a weight); the post norms' epsilon;
    // the logits are multiplied by logit_scale and then capped: softcap * tanh(logit / softcap)
    bool embd_norm = false;
    float post_norm_eps = 1e-5f, logit_scale = 1.0f, logit_softcap = 0.0f;
    // gated delta-net
    int dn_head_dim = 0, dn_k_heads = 0, dn_v_heads = 0, dn_conv = 0;
    int dn_key_dim() const { return dn_head_dim * dn_k_heads; }
    int dn_value_dim() const { return dn_head_dim * dn_v_heads; }
    int dn_conv_dim() const { return 2 * dn_key_dim() + dn_value_dim(); }

    const TensorInfo *tok_embd = nullptr, *output_norm = nullptr, *output = nullptr;
    std::vector<LayerDesc> layers;

    int n_attn_layers() const {
        int n = 0;
        for (const auto &l : layers) n += !l.recurrent;
        return n;
    }
    // Bytes of key/value cache one token occupies, for a given bytes-per-element.
    uint64_t kv_bytes_per_token(int elem_bytes) const { return (uint64_t)n_attn_layers() * 2 * n_head_kv * head_dim * elem_bytes; }
    // Bytes of context-independent recurrent state (fp32).
    uint64_t recurrent_state_bytes() const;
};

// The model's last step on its logits, if it has one (Muse Glimmer: a scale, then a cap).
inline void cap_logits(const ModelDesc &d, float *logits, int n) {
    if (d.logit_scale == 1.0f && d.logit_softcap == 0.0f) return;
    for (int i = 0; i < n; i++) {
        float v = logits[i] * d.logit_scale;
        logits[i] = d.logit_softcap > 0 ? d.logit_softcap * std::tanh(v / d.logit_softcap) : v;
    }
}

// Throws std::runtime_error naming what is missing if the architecture is not supported.
ModelDesc describe_model(const GGUF &g);

}  // namespace gfx
