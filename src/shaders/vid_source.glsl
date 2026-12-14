// Where a convolution of the video autoencoder gets its newest frame from, so that the step before it
// (normalisation, or putting the channels of an upsampling step in place) needs no pass and no buffer of
// its own. SRC:
//   0  the frame as it is
//   1  group normalisation and SiLU: `affine` holds a factor and an offset per channel (vid_norm_stat)
//   2  twice as large in both directions: a pixel of the buffer holds its 2x2 pixels one after the other
//   3  group normalisation alone
//   4  a picture of 4 values per pixel, as the first 4 channels
// Frames are rows x columns x channels. The includer declares src[] and affine[]. `frame` picks the first or
// second of two frames, FRAME_NEXT elements of src apart.
const uint AFFINE_NEXT = 256u;          // and the room for a frame's factors and offsets
// In two steps, so that a kernel can send its loads together: what is stored for a pixel, then its value.
f16vec4 raw(uint frame, uint pixel, uint ch, uint cols, uint c4) {
    const uint s0 = frame * FRAME_NEXT;
#if SRC == 2
    const uint row = pixel / cols, col = pixel % cols;
    return src[s0 + ((row >> 1) * (cols >> 1) + (col >> 1)) * 4u * c4 + ((row & 1u) * 2u + (col & 1u)) * c4 + ch];
#elif SRC == 4
    return ch == 0u ? src[s0 + pixel] : f16vec4(0.0);
#else
    return src[s0 + pixel * c4 + ch];
#endif
}
struct Curve { vec4 factor, offset; };
Curve curve_of(uint frame, uint ch, uint c4) {
#if SRC == 1 || SRC == 3
    const uint a0 = frame * AFFINE_NEXT;
    return Curve(affine[a0 + ch], affine[a0 + c4 + ch]);
#else
    return Curve(vec4(1.0), vec4(0.0));
#endif
}
vec4 finish(f16vec4 v, Curve k) {
#if SRC == 1
    const vec4 n = vec4(v) * k.factor + k.offset;
    return n / (1.0 + exp(-n));
#elif SRC == 3
    return vec4(v) * k.factor + k.offset;
#else
    return vec4(v);
#endif
}
