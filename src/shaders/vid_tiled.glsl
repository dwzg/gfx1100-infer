// Where four neighbouring values of a tiled matrix are, counted in vec4: tokens x columns in tiles of
// 16 x 16, row by row in a tile, `stride` elements per token on average (vid_linear.comp, TILED_X, TILED_Y).
uint tiled(uint token, uint col4, uint stride) { return (token >> 4) * 4u * stride + (col4 >> 2) * 64u + (token & 15u) * 4u + (col4 & 3u); }
