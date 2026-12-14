// RelayVSR's large network (arXiv 2609.37850, after Wan2.2-TI2V-5B): from every 15th small frame to the latent that
// RelayDecoder makes the large frames from. One step of a diffusion model with one fixed text.
#pragma once
#include "core/safetensors.h"
#include "vk/vk.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gfx {

class RelayKeyframes {
  public:
    // Size of the small frames; factor: 2 or 4, the one the model was trained for.
    RelayKeyframes(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, uint32_t factor);
    ~RelayKeyframes();

    uint32_t latent_rows() const;
    uint32_t latent_cols() const;
    // Small frames in 16-bit RGB, one behind the other in time, to a latent of rows x cols x 48 values each. Every one
    // sees the three before it. `noise` is what the model starts from, as large as the result; without it, it comes
    // from `seed`.
    std::vector<float> latents(const std::vector<const uint16_t *> &frames, uint64_t seed, const float *noise = nullptr);

    // For tests: called when a layer is done with a frame. x: tokens x 3072, value c of the token at row, col is at
    // tap_index.
    std::function<void(const std::string &layer, uint32_t frame, const Buffer &x)> after_layer;
    size_t tap_index(uint32_t row, uint32_t col, uint32_t c) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gfx
