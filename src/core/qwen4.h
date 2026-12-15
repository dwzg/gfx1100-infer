// Qwen 4 (architecture "qwen4exp", the name llama.cpp gave it): model description and a plain CPU
// reference of its forward pass.
//
// The architecture, in short. It keeps the layer pattern of Qwen 3.5 (three gated delta-net layers,
// then one attention layer) and changes four things around it:
//   - Four residual streams instead of one ("hyper-connections"). Every block (token mixer or
//     feed-forward) reads a learned, gated mix of the streams, and adds its output back to each
//     stream with a learned per-stream weight. The mixers take the place of the layer norms; the
//     last one is the output norm.
//   - The attention layers are sparse (QSA). A small indexer scores blocks of four positions by
//     one pooled key each; a query attends to the positions of its best 512 blocks and to those
//     of its own unfinished block. Below 2,048 positions that is every position: plain attention.
//   - One layer adds an n-gram embedding: the current token with the one or two before it are
//     hashed into 16 rows of a large table (20 GB in half precision), and the result is gated into
//     the streams, with a dilated causal convolution over the last positions.
//   - The feed-forward is a mixture of experts (8 of 256) plus one shared expert.
// The delta-net layers are those of Qwen 3.5 with a sigmoid instead of SiLU on the output gate.
//
// The file ends with a multi-token-prediction block: one more attention layer with weights and
// caches of its own, which reads the next token's embedding together with the streams the trunk
// left behind at the token before, and predicts the token after the next. It is a guess, checked
// by the trunk (speculative decoding); see Qwen4Ref::draft.
//
// Images: the vision tower is core/vision.h; here an image token takes its embedding from there
// and the rotations their three positions (Qwen4Ref::set_media).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.h"
#include "vision.h"

namespace gfx {

class ThreadPool;

// A stream mixer (build_hc_mix in llama.cpp): a norm per stream, a low-rank gate, and for the
// mixers in front of a block the per-stream weights its output is added back with.
struct Qwen4Mixer {
    const TensorInfo *norm = nullptr;          // [n_embd * streams]
    const TensorInfo *down = nullptr;          // [n_embd * streams -> rank]
    const TensorInfo *inject = nullptr;        // [n_embd * streams -> streams]
    const TensorInfo *down_inject = nullptr;   // the two above as one matrix: down rows, then inject rows
    const TensorInfo *up = nullptr;            // [rank -> n_embd * streams]
};

struct Qwen4Layer {
    bool recurrent = false;   // gated delta-net layer; otherwise attention
    bool ple = false;         // the layer that adds the n-gram embedding
    int compress = 0;         // attention: positions per indexer block (0: dense attention)
    Qwen4Mixer attn_mix, ffn_mix;
    // attention
    const TensorInfo *wq = nullptr, *wk = nullptr, *wv = nullptr, *wqkv = nullptr, *wo = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const TensorInfo *idx_q = nullptr, *idx_k = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // gated delta-net
    const TensorInfo *dn_qkv = nullptr, *dn_z = nullptr, *dn_qkvz = nullptr, *conv = nullptr, *dt_bias = nullptr, *ssm_a = nullptr;
    const TensorInfo *dn_beta = nullptr, *dn_alpha = nullptr, *dn_beta_alpha = nullptr, *ssm_norm = nullptr, *ssm_out = nullptr;
    // n-gram embedding
    const TensorInfo *ple_key = nullptr, *ple_value = nullptr, *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr;
    const TensorInfo *ple_conv = nullptr;
    // feed-forward: experts, or a dense one in a model without experts
    const TensorInfo *router = nullptr, *gate_exps = nullptr, *up_exps = nullptr, *gate_up_exps = nullptr, *down_exps = nullptr;
    const TensorInfo *shexp_gate_inp = nullptr, *shexp_gate = nullptr, *shexp_up = nullptr, *shexp_down = nullptr;
    const TensorInfo *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
};

struct Qwen4Desc {
    std::string name;
    int n_vocab = 0, n_embd = 0, n_layer = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0;
    float norm_eps = 1e-6f;
    int rope_dim = 0;            // leading dimensions of a head that are rotated, pairs (i, i + rope_dim/2)
    float rope_base = 10000.0f;
    // M-RoPE: pairs of rotary dimensions that take an image token's row and column, interleaved
    // (core/vision.h, rope_component); text has the same position in all three.
    int rope_sections[3] = {0, 0, 0};
    int32_t image_token = -1;    // <|image_pad|>: what an image token is to the n-gram embedding
    // gated delta-net
    int dn_head_dim = 0, dn_k_heads = 0, dn_v_heads = 0, dn_conv = 0;
    int dn_key_dim() const { return dn_head_dim * dn_k_heads; }
    int dn_value_dim() const { return dn_head_dim * dn_v_heads; }
    int dn_conv_dim() const { return 2 * dn_key_dim() + dn_value_dim(); }
    // residual streams
    int n_stream = 0, mix_rank = 0;
    // sparse attention indexer
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    // feed-forward
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0, n_ff = 0;
    float expert_scale = 0;      // 0 or 1: none
    // n-gram embedding
    int ple_layer = -1, ple_ngram = 0, ple_per_ngram = 0, ple_conv = 0, ple_head_dim = 0;
    int32_t ple_eos = 0;
    float ple_scale = 1.0f;
    std::vector<uint64_t> ple_mult, ple_offset, ple_vocab;
    int ple_heads() const { return (ple_ngram - 1) * ple_per_ngram; }

    const TensorInfo *tok_embd = nullptr, *output = nullptr, *ple_table = nullptr;
    Qwen4Mixer head_mix;
    std::vector<Qwen4Layer> layers;
    // The multi-token-prediction block (blk.<n_layer>), if the file has one: its layer, its own
    // output mixer, the norms of its two inputs and the projection of the pair to a stream.
    bool has_mtp = false;
    Qwen4Layer mtp;
    Qwen4Mixer mtp_head_mix;
    const TensorInfo *mtp_eh_proj = nullptr, *mtp_enorm = nullptr, *mtp_hnorm = nullptr;

    int n_attn_layers() const {
        int n = 0;
        for (const auto &l : layers) n += !l.recurrent;
        return n;
    }
};

bool is_qwen4(const GGUF &g);
// Throws std::runtime_error naming what is missing or unexpected.
Qwen4Desc describe_qwen4(const GGUF &g);

// The rows of the n-gram table one token reads: ple_heads() of them, from the token and the
// ple_ngram - 1 before it (prev[0] the one just before; fewer than that at the start of the text).
// An end-of-text token in the window cuts off what came before it.
void qwen4_ngram_rows(const Qwen4Desc &d, int32_t token, const int32_t *prev, int n_prev, uint32_t *rows);

// One token at a time, scalar, single precision. Weights are decoded from the file as they are
// used, except the small ones.
class Qwen4Ref {
  public:
    Qwen4Ref(const GGUF &g, const Qwen4Desc &desc, int n_ctx, int n_threads);
    ~Qwen4Ref();
    void reset();
    int n_past() const { return n_past_; }
    int n_ctx() const { return n_ctx_; }
    const std::vector<float> &eval(const int32_t *tokens, int n);
    // Where image tokens are looked up (as GpuModel::set_media).
    void set_media(MediaSource *m) { media_ = m; }
    // The multi-token-prediction block. After set_mtp(true) (before the first token) it is run
    // for every position, which its attention needs. draft(next): `next` is the token that
    // follows what has been evaluated (and must be evaluated next); returns the block's logits
    // for the token after it.
    void set_mtp(bool on);
    const std::vector<float> &draft(int32_t next);
    // The next draft() takes these experts and blocks in the block's layer (see force_experts).
    void force_draft(std::vector<int> experts, std::vector<int> blocks) {
        forced_mtp_ = std::move(experts);
        forced_mtp_blocks_ = std::move(blocks);
    }
    // The experts the last token used, per layer.
    const std::vector<std::vector<int>> &last_experts() const { return experts_; }
    // The next token takes these experts in each layer instead of choosing its own (weighted as
    // the router weights them): for comparing with an engine whose choice near a tie came out
    // the other way, after which the two would no longer compute the same thing.
    void force_experts(std::vector<std::vector<int>> per_layer) { forced_ = std::move(per_layer); }
    // The same for the sparse attention's choice of blocks: the next token attends to these
    // blocks in each layer that chooses (an empty list: the layer chooses itself).
    void force_blocks(std::vector<std::vector<int>> per_layer) { forced_blocks_ = std::move(per_layer); }
    // The smallest margin by which a block was chosen over the best one left out (in the
    // indexer's score), since the last call.
    float take_closest_block_gap() {
        const float g = block_gap_;
        block_gap_ = 1e30f;
        return g;
    }
    // The smallest margin by which an expert was chosen over the best one left out (in the
    // router's probability), since the last call, and the layer it was in.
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
    void rope(float *x, int n_heads, int stride, RopePos pos) const;
    RopePos pos_of_next(int32_t token) const;   // the rotary position of `token` after what has been evaluated
    void embed(int32_t token, float *out) const;
    Vec mix(const Vec &res, const Qwen4Mixer &m, Vec *inject);
    void ngram(int il, Vec &res, int32_t token);
    void attention(int il, int slot, const float *h, float *out);
    void linear_attention(int il, int slot, const float *h, float *out);
    void feed_forward(int il, const float *h, float *out);
    void eval_one(int32_t token);
    void mtp_step(int32_t token);
    const Qwen4Layer &layer(int il) const { return il < d_.n_layer ? d_.layers[il] : d_.mtp; }
    const std::vector<int> &forced_of(int il) const { return il == d_.n_layer ? forced_mtp_ : (size_t)il < forced_.size() ? forced_[il] : none_; }
    const std::vector<int> &forced_blocks_of(int il) const {
        return il == d_.n_layer ? forced_mtp_blocks_ : (size_t)il < forced_blocks_.size() ? forced_blocks_[il] : none_;
    }

    Qwen4Desc d_;
    int n_ctx_, n_past_ = 0;
    std::unique_ptr<ThreadPool> pool_;
    std::unordered_map<const TensorInfo *, Vec> decoded_;   // the small tensors
    std::vector<int> slot_;                                 // layer -> index among attention / recurrent layers
    std::vector<Vec> k_cache_, v_cache_;                    // per attention layer: [position][n_head_kv * head_dim]
    std::vector<Vec> idx_raw_, idx_pooled_;                 // per attention layer: [position][idx_dim], [block][idx_dim]
    std::vector<Vec> dn_state_, dn_conv_;                   // per recurrent layer
    Vec ple_hist_;                                          // [(ple_conv - 1) * ple_ngram][n_embd * n_stream], oldest first
    std::vector<int32_t> tokens_;                           // the text so far
    std::vector<RopePos> rpos_;                             // its rotary positions
    RopePos cur_pos_;                                       // of the token being evaluated
    MediaSource *media_ = nullptr;
    std::vector<std::vector<int>> experts_, forced_;
    std::vector<std::vector<int>> forced_blocks_;
    float block_gap_ = 1e30f;
    float gap_ = 1e30f;
    int gap_layer_ = -1;
    Vec res_, logits_;                                      // res_: [n_stream][n_embd]
    bool mtp_ = false;
    std::vector<int> forced_mtp_, forced_mtp_blocks_, none_;
    int mtp_past_ = 0;                                      // positions the prediction block has seen
    Vec mtp_res_, mtp_logits_;
};

}  // namespace gfx
