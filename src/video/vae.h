// SeedVR2's video autoencoder. Frames of 8 rows x 8 columns times the size of a latent become latents of
// 16 channels and back: the first frame one latent, then every four frames another.
//
// It is causal in time, and everything in it but the convolutions works on a frame by itself. So it runs
// two frames at a time (a convolution of two needs fewer products than two of one) and keeps, for every
// convolution, its last two input frames on the card.
#pragma once
#include "core/safetensors.h"
#include "vk/vk.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gfx {

// A layer's newest output, kept for tests.
struct VaeTap {
    std::string layer;   // as the model's file names it
    int stage;           // the part of the network it is in: they run at different rates
    int frames;          // how many of them, one after the other; after the first run only the first is meant
    uint64_t elems;      // of a frame
    Buffer buf;
};

class VaeDecoder {
  public:
    // Sizes of a latent.
    VaeDecoder(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, bool taps = false);
    ~VaeDecoder();

    // The next latent: rows x cols x 16 half-precision values, the model's scaling taken out. `frame` gets
    // the finished frames in order: 8 rows x 8 cols x 4 half-precision values, about -1 to 1, the fourth
    // unused. The memory is used again for the next frame.
    void decode(const uint16_t *latent, const std::function<void(const uint16_t *)> &frame);

    const std::vector<VaeTap> &taps() const;
    std::function<void(int stage, bool first)> after_stage;   // the taps of `stage` hold its newest frames

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class VaeEncoder {
  public:
    // Sizes of a latent.
    VaeEncoder(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, bool taps = false);
    ~VaeEncoder();

    // The next frame, in the form the decoder returns them. After the first and then after every fourth it
    // returns a latent, rows x cols x 32 half-precision values: 16 means, then 16 log variances; otherwise
    // nullptr. The memory is used again for the next latent.
    const uint16_t *encode(const uint16_t *frame);

    const std::vector<VaeTap> &taps() const;
    std::function<void(int stage, bool first)> after_stage;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gfx
