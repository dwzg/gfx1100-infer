// RelayVSR's small network (arXiv 2609.37850). The large one makes a latent of every 15th frame; this one
// enlarges every frame, with the latents of the key frames before and after it and the frame just before it
// for reference.
#pragma once
#include "core/safetensors.h"
#include "vk/vk.h"

#include <memory>
#include <string>
#include <vector>

namespace gfx {

constexpr uint32_t k_relay_interval = 15;

class RelayDecoder {
  public:
    // Size of the small frames; factor: 2 or 4, the one the model was trained for. `match`: the model makes pictures
    // a little brighter; keep the colour the small ones have over areas of some 16 pixels.
    RelayDecoder(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, uint32_t factor, bool match = false, bool taps = false);
    ~RelayDecoder();

    uint32_t latent_rows() const;
    uint32_t latent_cols() const;
    // The next key frame's latent, rows x cols x 48 values. It takes the place of the older one of two.
    void keyframe(const float *latent);
    // A small frame in 16-bit RGB to a large one. `fresh`: there is no frame before it. The memory returned is
    // used again by the call after the next.
    const uint16_t *frame(const uint16_t *rgb, bool fresh);

    struct Tap {
        std::string layer;   // tokens x 512 in blocks of 4 x 4 tokens, in tiles
        bool condition;      // written by keyframe(), otherwise by frame()
        Buffer buf;
    };
    const std::vector<Tap> &taps() const;
    // Value c of the token at row, col in a tap
    size_t tap_index(uint32_t row, uint32_t col, uint32_t c) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gfx
