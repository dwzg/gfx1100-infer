// Shared preamble for all kernels.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require

// Half-precision activations for the matrix-instruction kernels are stored with this many unused
// elements after each token's row (GpuModel::k_hpad): rows a whole number of pages apart evict
// one another from the cache when a kernel reads the same columns of many tokens.
const uint H_PAD = 64u;

float silu(float x) { return x / (1.0 + exp(-x)); }
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float softplus(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }
