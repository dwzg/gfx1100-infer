// Included by the kernels that write half-precision copies of their results for the
// matrix-instruction kernels: four values as two words, saturating at the largest finite half.
uvec2 halves(vec4 v) { v = clamp(v, vec4(-65504.0), vec4(65504.0)); return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }
