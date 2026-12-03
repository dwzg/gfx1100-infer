// Included by the kernels that use the card's matrix instructions (cooperative matrices): a wave
// multiplies 16x16 tiles of half-precision values and accumulates in single precision.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#define CM(use) coopmat<float16_t, gl_ScopeSubgroup, 16, 16, use>
#define CMACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
