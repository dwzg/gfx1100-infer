// Included by the kernels that write keys and values into the 8-bit cache (attn_prep.comp,
// ink_prep.comp): an element is stored as a signed byte times the half-precision scale of its
// block of 32. Expects the including kernel's shared arrays sv[], red[] (floats) and sq[] (ints),
// one element per lane.
// Quantise this lane's element with its 32-element block's scale. Returns the scale; the
// quantised value is left in sq[] for all lanes.
float quantise8(float v) {
    uint d = gl_LocalInvocationID.x;
    sv[d] = v;
    barrier();
    if ((d & 31u) == 0u) { float m = 0.0; for (uint i = 0u; i < 32u; i++) m = max(m, abs(sv[d + i])); red[d >> 5] = m; }
    barrier();
    float sc = float(float16_t(red[d >> 5] / 127.0));    // the scale as it will be stored
    sq[d] = sc > 0.0 ? int(clamp(round(v / sc), -127.0, 127.0)) : 0;
    barrier();
    return sc;
}
float block_scale(uint b) { return float(float16_t(red[b] / 127.0)); }
uint packed4(uint d) { return uint(sq[d] & 255) | (uint(sq[d + 1u] & 255) << 8) | (uint(sq[d + 2u] & 255) << 16) | (uint(sq[d + 3u]) << 24); }
