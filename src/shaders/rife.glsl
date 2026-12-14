// RIFE's frames on the card. All sizes are those of the padded frame, multiples of 64; frames are row by row.
//   a block's output  a token per 4 x 4 pixels of its scale, in tiles: 16 values per pixel, of which the first 13 are
//                     what is added to the flow (from the new frame to the older one, then to the newer), the mask
//                     between the two and 8 features for the next block
//   features          a token per 2 x 2 pixels, in tiles: 4 values per pixel
#include "common.glsl"
#include "vid_tiled.glsl"
const uint BLOCK_STRIDE = 320u, FEATURE_STRIDE = 128u;

// Where four values of a frame between its pixels come from: the two nearest rows and columns, and the share of the second
struct Near {
    ivec4 p;   // x0, y0, x1, y1
    vec2 f;
};
Near near(vec2 at, ivec2 size) {
    at = clamp(at, vec2(0.0), vec2(size - 1));
    const ivec2 a = ivec2(floor(at));
    return Near(ivec4(a, min(a + 1, size - 1)), at - vec2(a));
}
// The place of vec4 number g of a pixel in a block's output whose frame is `wide` pixels wide
uint in_block(int x, int y, int wide, uint g) { return tiled(uint(y / 4 * (wide / 4) + x / 4), uint(y % 4 * 4 + x % 4) * 4u + g, BLOCK_STRIDE); }
#define MIX4(get, n) mix(mix(get(n.p.x, n.p.y), get(n.p.z, n.p.y), n.f.x), mix(get(n.p.x, n.p.w), get(n.p.z, n.p.w), n.f.x), n.f.y)
