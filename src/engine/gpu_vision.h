// Qwen 4's vision tower on the card (what it computes: core/vision.h). Its own kernels
// (vis_*.comp): the products are those of the video models, on the matrix instructions, with the
// bias, the activation and the residual folded into them.
//
// The weights stay on the card in half precision (0.9 GB), and the activations are allocated
// once, for the largest image allowed (`max_tokens`): about 0.12 MB per token of an image. A
// program that loads this beside a language model creates it first, so that the context the
// language model sizes to the memory that is left does not take that memory too.
#pragma once
#include <cstdint>
#include <vector>

#include "core/vision.h"
#include "vk/vk.h"

namespace gfx {

class GpuVision {
  public:
    GpuVision(Device &dev, const GGUF &g, const VisionDesc &d, int max_tokens);
    // Card memory the weights and activations take.
    static uint64_t card_bytes(const VisionDesc &d, int max_tokens);
    int max_tokens() const { return max_tokens_; }
    const VisionDesc &desc() const { return d_; }
    // [n_tokens][out_dim]
    std::vector<float> encode(const VisionInput &in) { return run(in, -2); }
    // For locating a difference: the residual stream after block `layer` (-1: before the first),
    // [n_patches][n_embd], as VisionRef::trace has it.
    std::vector<float> trace(const VisionInput &in, int layer) { return run(in, layer); }

  private:
    std::vector<float> run(const VisionInput &in, int stop);
    struct Lin {
        Buffer w, b;
        uint32_t rows_p = 0, cols_p = 0;   // rounded up to 64 rows and 16 columns
    };
    Lin load(const TensorInfo *w, const TensorInfo *b, uint32_t cols_p, const TensorInfo *w_second = nullptr);
    // y = act(W x + b) for T tokens (a multiple of 64) of x, `xs` elements apart; out: 0 half
    // precision into y16, 1 single precision into y32, 2 added to y32; `ys` elements apart.
    void linear(Program &p, const Lin &l, const Buffer &x, uint32_t xs, uint32_t T, int out, int act, const Buffer &y16, const Buffer &y32, uint32_t ys);

    Device &dev_;
    VisionDesc d_;
    int max_tokens_;
    uint32_t ff_p_ = 0;   // the feed-forward width, rounded up to 64
    Lin patch_, mm0_, mm2_;
    struct Layer {
        Buffer ln1_w, ln1_b, ln2_w, ln2_b;
        Lin qkv, out, up, down;
    };
    std::vector<Layer> layers_;
    Buffer post_w_, post_b_;
    std::vector<float> pos_table_;   // the learned position grid, resampled per image on the host
    // Activations: the residual stream (x32), a norm's output that is also the attention's (h16),
    // the queries, keys and values per head (heads, later the result), and the largest of the
    // other intermediates (big).
    Buffer x32_, h16_, heads_, big_, rot_, dummy_;
};

}  // namespace gfx
