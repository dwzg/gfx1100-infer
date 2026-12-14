// Layout of the video models' matrices on the card, as the vid_ kernels read them.
#pragma once
#include "core/safetensors.h"

#include <vector>

namespace gfx {

// `rows` rows of a matrix from row0 on (0: all of them) times `scale`, both sizes multiples of 16, in
// tiles of 16 rows, then of 16 columns; in a tile row by row. Trailing dimensions of 1 (a 1x1x1
// convolution) are ignored.
std::vector<uint16_t> pack_linear(const SafeTensor &w, uint64_t row0 = 0, uint64_t rows = 0, double scale = 1);
// Each 16 values of a bias as 16 equal lines, a tile to add to 16 tokens.
std::vector<float> pack_bias(const SafeTensor &b, uint64_t first = 0, uint64_t n = 0, double scale = 1);

// out x in x 3 x 3 x 3 filters for Winograd F(4x4,3x3): 36 matrices of out x (3 frames x in) as pack_linear lays them
// out. Output channels are filled up to a multiple of `row_tile` with zeros, input channels to one of 16.
// With `pair`, for two frames at once: 4 products as vid_pair.comp has them in place of the 3 frames.
std::vector<uint16_t> pack_wino44(const SafeTensor &w, uint64_t row_tile, bool pair = false);

// out x in x frames x 3 x 3 filters as a matrix of out x (frames x 9 x in), for vid_unfold.comp.
std::vector<uint16_t> pack_unfold(const SafeTensor &w);

// out x in x 3 x 3 filters as a matrix of out x (9 x in), for relay_unfold.comp: input channels are filled up to a
// multiple of 4 with zeros, the columns to one of 16.
std::vector<uint16_t> pack_conv33(const SafeTensor &w);

}  // namespace gfx
