// Frames between frames: RIFE 4.25 and 4.26 (github.com/hzwer/Practical-RIFE), five small networks that find the
// motion from coarse to fine.
#pragma once
#include "core/safetensors.h"
#include "vk/vk.h"

#include <memory>
#include <string>

namespace gfx {

class Interpolator {
  public:
    Interpolator(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols);
    ~Interpolator();
    // The next frame in 16-bit RGB; what was the newest becomes the older of the two.
    void put(const uint16_t *rgb);
    // The frame at `time`, above 0 and below 1, from the older to the newer one. The memory returned is used again by
    // the call after the next.
    const uint16_t *between(float time);

    // For tests, after between(): value c of a pixel in the output of block 0 to 4, at 1/16 to 1/1 of the padded size,
    // and of the older frame's features (block -1).
    float value(int block, uint32_t row, uint32_t col, uint32_t c);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gfx
