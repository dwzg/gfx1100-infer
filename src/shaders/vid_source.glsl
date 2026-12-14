// Where a convolution of the video autoencoder gets its newest frame from, so that the step before it
// (normalisation, or putting the channels of an upsampling step in place) needs no pass and no buffer of
// its own. SRC:
//   0  the frame as it is
//   1  group normalisation and SiLU: `affine` holds a factor and an offset per channel (vid_norm_stat)
//   2  twice as large in both directions: a pixel of the buffer holds its 2x2 pixels one after the other
//   3  group normalisation alone
//   4  a picture of 4 values per pixel, as the first 4 channels
// Frames are rows x columns x channels. The includer declares src[] and affine[].
vec4 source(uint row, uint col, uint ch, uint cols, uint c4) {
#if SRC == 2
    return vec4(src[((row >> 1) * (cols >> 1) + (col >> 1)) * 4u * c4 + ((row & 1u) * 2u + (col & 1u)) * c4 + ch]);
#elif SRC == 4
    return ch == 0u ? vec4(src[row * cols + col]) : vec4(0.0);
#else
    const vec4 v = vec4(src[(row * cols + col) * c4 + ch]);
#if SRC == 0
    return v;
#else
    const vec4 n = v * affine[ch] + affine[c4 + ch];
#if SRC == 1
    return n / (1.0 + exp(-n));
#else
    return n;
#endif
#endif
#endif
}
