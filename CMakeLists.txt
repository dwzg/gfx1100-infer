cmake_minimum_required(VERSION 3.20)
project(gfx1100-infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
# For example -DGFX_SANITIZE=address,undefined (the CI does).
set(GFX_SANITIZE "" CACHE STRING "Sanitizers to build with, as -fsanitize= takes them")
if(GFX_SANITIZE)
  add_compile_options(-fsanitize=${GFX_SANITIZE} -fno-sanitize-recover=undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${GFX_SANITIZE})
endif()
option(GFX_WERROR "Treat compiler warnings as errors (the CI builds do)" OFF)
if(GFX_WERROR)
  add_compile_options(-Werror)
endif()
option(GFX_NATIVE "Optimise the CPU code for this machine" ON)
if(GFX_NATIVE)
  add_compile_options(-march=native)
endif()
find_package(Threads REQUIRED)

add_library(gfxcore STATIC
  src/core/chat.cpp
  src/core/gguf.cpp
  src/core/inkling.cpp
  src/core/json.cpp
  src/core/model.cpp
  src/core/quant.cpp
  src/core/qwen4.cpp
  src/core/ref.cpp
  src/core/regex.cpp
  src/core/safetensors.cpp
  src/core/sampler.cpp
  src/core/tokenizer.cpp
  src/core/unicode.cpp)
target_include_directories(gfxcore PUBLIC src)
target_link_libraries(gfxcore PUBLIC Threads::Threads)

find_package(Vulkan REQUIRED)
include(cmake/shaders.cmake)
gfx_shader(matvec_f16 matvec_f16.comp)
# Rows per lane (matvec_q.comp, ROWS): the formats that have the code for it.
foreach(fmt Q4_K Q5_K Q6_K Q8_0 IQ4_XS)
  string(TOLOWER ${fmt} fmt_lower)
  gfx_shader(matmat_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH ROWS=2)
  gfx_shader(matmat2_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILE2 ROWS=2)
  gfx_shader(matmat8_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILE8 ROWS=2)
  gfx_shader(matmat16_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILE16 ROWS=2)
  gfx_shader(matmat3_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=3u TODD ROWS=2)
  gfx_shader(matmat5_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=5u TODD ROWS=2)
  gfx_shader(matmat6_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=6u ROWS=2)
  gfx_shader(matmat7_r2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=7u TODD ROWS=2)
endforeach()
foreach(fmt Q4_K Q5_K Q6_K Q3_K IQ4_XS IQ4_NL Q4_0 Q8_0 NVFP4 IQ3_S IQ3_XXS IQ2_S IQ2_XS IQ2_XXS FP16)
  string(TOLOWER ${fmt} fmt_lower)
  gfx_shader(matvec_${fmt_lower} matvec_q.comp FMT_${fmt})
  gfx_shader(matmat_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH)
  gfx_shader(matmat2_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILE2)
  gfx_shader(matmat8_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILE8)
  gfx_shader(matmat16_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILE16)
  gfx_shader(matmat3_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=3u TODD)
  gfx_shader(matmat5_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=5u TODD)
  gfx_shader(matmat6_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=6u)
  gfx_shader(matmat7_${fmt_lower} matvec_q.comp FMT_${fmt} BATCH TILEN=7u TODD)
  gfx_shader(wmma_${fmt_lower} matvec_q.comp FMT_${fmt} WMMA)
  gfx_shader(wmmaemu_${fmt_lower} matvec_q.comp FMT_${fmt} WMMA WMMA_EMU)
  gfx_shader(xw_${fmt_lower} matvec_q.comp FMT_${fmt} WMMA XW)
  gfx_shader(expert_${fmt_lower} matvec_q.comp FMT_${fmt} EXPERT)
  gfx_shader(xtile_${fmt_lower} matvec_q.comp FMT_${fmt} XTILE)
  gfx_shader(xtile8_${fmt_lower} matvec_q.comp FMT_${fmt} XTILE XT8)
  gfx_shader(xtile4_${fmt_lower} matvec_q.comp FMT_${fmt} XTILE XT4)
  gfx_shader(pair_${fmt_lower} matvec_q.comp FMT_${fmt} PAIR)
  gfx_shader(expertpair_${fmt_lower} matvec_q.comp FMT_${fmt} EXPERT PAIR)
  gfx_shader(expertpair4_${fmt_lower} matvec_q.comp FMT_${fmt} EXPERT PAIR ESEG=4)
  gfx_shader(mixup_${fmt_lower} matvec_q.comp FMT_${fmt} HCMIX)
endforeach()
gfx_shader(coarse_q6_k matvec_q.comp FMT_Q6_K COARSE)
gfx_shader(rows_q6_k matvec_q.comp FMT_Q6_K ROWIDS)
gfx_shader(q4_topwg q4_topwg.comp)
gfx_shader(logit_bmax logit_bmax.comp)
gfx_shader(logit_pick logit_pick.comp)
gfx_shader(logit_take logit_take.comp)
# Matrix products besides matvec_q.comp
gfx_shader(blocksum blocksum.comp)
gfx_shader(psum psum.comp)
gfx_shader(matmat_f16 matmat_f16.comp)
gfx_shader(matmat2_f16 matmat_f16.comp TILE2)
gfx_shader(to_f16 to_f16.comp)
gfx_shader(matvec_f32 matvec_f32.comp)

# Normalisation and activation
gfx_shader(norm norm.comp)
gfx_shader(norm2 norm2.comp)
gfx_shader(swiglu swiglu.comp)
gfx_shader(swiglu_pair swiglu.comp PAIRED)
gfx_shader(act act.comp)
gfx_shader(act_pair act.comp PAIRED)

# Attention (src/shaders/README.md says what the symbols select)
gfx_shader(attn_prep attn_prep.comp)
gfx_shader(attn_prep_kv8 attn_prep.comp KV8)
gfx_shader(attn_score attn_score.comp)
gfx_shader(attn_score_kv8 attn_score.comp KV8)
gfx_shader(attn_score1 attn_score.comp SCALAR_Q)
gfx_shader(attn_score1_kv8 attn_score.comp KV8 SCALAR_Q)
gfx_shader(attn_soft attn_soft.comp)
gfx_shader(attn_vsum attn_vsum.comp)
gfx_shader(attn_vsum_kv8 attn_vsum.comp KV8)
gfx_shader(attn_vsum1 attn_vsum.comp SCALAR_W NP8)
gfx_shader(attn_vsum1_kv8 attn_vsum.comp KV8 SCALAR_W NP16)
gfx_shader(attn_combine attn_combine.comp)
gfx_shader(attn_combine_h attn_combine.comp HALF_OUT)
gfx_shader(attn_score_w attn_score_w.comp)
gfx_shader(attn_score_w_kv8 attn_score_w.comp KV8)
gfx_shader(attn_score_w_ring attn_score_w.comp RING)
gfx_shader(attn_soft_h attn_soft.comp HALF_OUT)
gfx_shader(attn_vsum_w attn_vsum_w.comp)
gfx_shader(attn_vsum_w_kv8 attn_vsum_w.comp KV8)
gfx_shader(attn_vsum_w_ring attn_vsum_w.comp RING)

# Delta-net layers
gfx_shader(dn_prep dn_prep.comp)
gfx_shader(dn_update dn_update.comp)
gfx_shader(dn_step dn_step.comp)
gfx_shader(dn_norm dn_norm.comp)
gfx_shader(dn_hist dn_hist.comp)

# Qwen 4
gfx_shader(q4_hcact q4_hcact.comp)
gfx_shader(q4_mtp_in q4_mtp_in.comp)
gfx_shader(q4_hcmix q4_hcmix.comp)
gfx_shader(q4_combine q4_combine.comp)
gfx_shader(q4_resnorm q4_resnorm.comp)
gfx_shader(q4_resnorm4 q4_resnorm.comp EL4)
gfx_shader(q4_route q4_route.comp)
gfx_shader(q4_route_pick q4_route_pick.comp)
gfx_shader(q4_route_pick8 q4_route_pick.comp TOP8)
gfx_shader(q4_ple_gate q4_ple_gate.comp)
gfx_shader(q4_ple_conv q4_ple_conv.comp)
gfx_shader(q4_idx_pool q4_idx_pool.comp)
gfx_shader(q4_idx_select q4_idx_select.comp)
gfx_shader(q4_idx_pick q4_idx_select.comp SCORED)
gfx_shader(q4_idx_pick_l q4_idx_select.comp SCORED LIST)
gfx_shader(q4_idx_take q4_idx_take.comp)
gfx_shader(q4_idx_take_l q4_idx_take.comp LIST)
gfx_shader(q4_idx_far2 q4_idx_far.comp WORDS=2)
gfx_shader(q4_idx_far2_l q4_idx_far.comp LIST WORDS=2)
gfx_shader(q4_idx_far4 q4_idx_far.comp WORDS=4)
gfx_shader(q4_idx_far4_l q4_idx_far.comp LIST WORDS=4)
gfx_shader(q4_idx_far8 q4_idx_far.comp WORDS=8)
gfx_shader(q4_idx_far8_l q4_idx_far.comp LIST WORDS=8)
gfx_shader(q4_idx_union q4_idx_union.comp)
gfx_shader(q4_attn_plan q4_attn_plan.comp)
gfx_shader(attn_score_wg attn_score_w.comp GATHER)
gfx_shader(attn_vsum_wg attn_vsum_w.comp GATHER)
gfx_shader(attn_soft_hg attn_soft.comp HALF_OUT MASK GATHER)
gfx_shader(attn_score_wg_kv8 attn_score_w.comp KV8 GATHER)
gfx_shader(attn_vsum_wg_kv8 attn_vsum_w.comp KV8 GATHER)
gfx_shader(attn_score_g attn_score.comp GATHER)
gfx_shader(attn_score_g_kv8 attn_score.comp KV8 GATHER)
gfx_shader(attn_score1_g attn_score.comp SCALAR_Q GATHER)
gfx_shader(attn_score1_p attn_score.comp SCALAR_Q PARTS)
gfx_shader(attn_score1_p_kv8 attn_score.comp KV8 SCALAR_Q PARTS)
gfx_shader(attn_score1_g_p attn_score.comp SCALAR_Q GATHER PARTS)
gfx_shader(attn_score1_g_p_kv8 attn_score.comp KV8 SCALAR_Q GATHER PARTS)
gfx_shader(attn_soft_p attn_soft.comp PARTS)
gfx_shader(attn_soft_g_p attn_soft.comp MASK GATHER PARTS)
gfx_shader(attn_score1_g_kv8 attn_score.comp KV8 SCALAR_Q GATHER)
gfx_shader(attn_vsum_g attn_vsum.comp GATHER)
gfx_shader(attn_vsum_g_kv8 attn_vsum.comp KV8 GATHER)
gfx_shader(attn_vsum1_g attn_vsum.comp SCALAR_W NP8 GATHER)
gfx_shader(attn_vsum1_g_kv8 attn_vsum.comp KV8 SCALAR_W NP16 GATHER)
gfx_shader(attn_soft_g attn_soft.comp MASK GATHER)
gfx_shader(q4_idx_query q4_idx_query.comp)
gfx_shader(q4_idx_score q4_idx_score.comp)
gfx_shader(attn_soft_mask attn_soft.comp MASK)
gfx_shader(attn_soft_hm attn_soft.comp HALF_OUT MASK)

# Inkling
gfx_shader(ink_wsoft_h ink_wsoft_h.comp)
gfx_shader(ink_mix ink_mix.comp)
gfx_shader(ink_ctl ink_ctl.comp)
gfx_shader(ink_conv ink_conv.comp)
gfx_shader(ink_conv_seq ink_conv_seq.comp)
gfx_shader(ink_group ink_group.comp)
gfx_shader(ink_gather ink_gather.comp)
gfx_shader(ink_table ink_table.comp)
gfx_shader(ink_hist ink_hist.comp)
gfx_shader(ink_act ink_act.comp)
gfx_shader(ink_route ink_route.comp)
gfx_shader(ink_prep ink_prep.comp)
gfx_shader(ink_prep_kv8 ink_prep.comp KV8)
gfx_shader(ink_score ink_score.comp)
gfx_shader(ink_score_kv8 ink_score.comp KV8)
gfx_shader(ink_wscore ink_score.comp RING)
gfx_shader(ink_wscore_kv8 ink_score.comp KV8 RING)
gfx_shader(ink_soft attn_soft.comp SINK)
gfx_shader(ink_soft_h attn_soft.comp HALF_OUT SINK TABLE)
gfx_shader(ink_wsoft attn_soft.comp SINK RING)
gfx_shader(ink_wvsum attn_vsum.comp RING)
gfx_shader(ink_wvsum_kv8 attn_vsum.comp KV8 RING)
gfx_shader(ink_wvsum1 attn_vsum.comp RING SCALAR_W NP8)
gfx_shader(ink_wvsum1_kv8 attn_vsum.comp KV8 RING SCALAR_W NP16)

# Video models (src/video)
gfx_shader(vid_linear vid_linear.comp)
gfx_shader(vid_linear_tiled vid_linear.comp TILED_X TILED_Y)
gfx_shader(vid_linear_tiled_x vid_linear.comp TILED_X)
gfx_shader(vid_linear_tiled_5x4 vid_linear.comp TILED_X TILED_Y NT=5)
foreach(src 0 1 2 4)   # where a convolution's newest frame comes from: vid_source.glsl
  gfx_shader(vid_wino_in_${src} vid_wino_in.comp SRC=${src})
  gfx_shader(vid_wino_in2_${src} vid_wino_in.comp PAIR=1 SRC=${src})
  gfx_shader(vid_store_${src} vid_store.comp SRC=${src})
endforeach()
gfx_shader(vid_store_3 vid_store.comp SRC=3)
gfx_shader(vid_wino_out vid_wino_out.comp)
gfx_shader(vid_pair vid_pair.comp)
gfx_shader(vid_unfold vid_unfold.comp)
gfx_shader(vid_norm_sum vid_norm_sum.comp)
gfx_shader(vid_norm_stat vid_norm_stat.comp)
gfx_shader(vid_soft vid_soft.comp)
gfx_shader(vid_tile_rows vid_tile.comp TURN=0)
gfx_shader(vid_tile_cols vid_tile.comp TURN=1)
gfx_shader(vid_add vid_add.comp)
gfx_shader(vid_peak_f16 vid_peak.comp ELEM=float16_t SUM=float)
gfx_shader(vid_peak_f16h vid_peak.comp ELEM=float16_t SUM=float16_t)
# A measurement only (gfxv bench). The glslang of Ubuntu 24.04 does not know the type yet.
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/bfloat16.comp "#version 460\n#extension GL_EXT_bfloat16 : require\nvoid main() {}\n")
execute_process(COMMAND ${GLSLANG} -V --target-env vulkan1.3 -o ${CMAKE_CURRENT_BINARY_DIR}/bfloat16.spv ${CMAKE_CURRENT_BINARY_DIR}/bfloat16.comp
  RESULT_VARIABLE no_bfloat16 OUTPUT_QUIET ERROR_QUIET)
if(no_bfloat16 EQUAL 0)
  gfx_shader(vid_peak_bf16 vid_peak.comp BF16 ELEM=bfloat16_t SUM=float)
endif()
gfx_shader(vid_peak_i8 vid_peak.comp ELEM=int8_t SUM=int)

# Measurement
gfx_shader(memread memread.comp)
gfx_shader(wsum wsum.comp)
gfx_shader(wmma_peak wmma_peak.comp)
gfx_shaders_finish()

add_library(gfxgpu STATIC
  src/engine/gpu_model.cpp src/engine/gpu_cache.cpp src/engine/gpu_weights.cpp src/engine/gpu_matmul.cpp
  src/engine/gpu_program.cpp src/engine/gpu_inkling.cpp src/engine/gpu_qwen4.cpp src/engine/context.cpp
  src/engine/pack.cpp
  src/vk/vk.cpp
  src/vk/shaders.cpp)
target_link_libraries(gfxgpu PUBLIC gfxcore gfxshaders Vulkan::Vulkan)

find_package(Threads REQUIRED)
add_library(gfxserver STATIC
  src/server/prompt.cpp
  src/server/reply.cpp
  src/server/server.cpp)
target_link_libraries(gfxserver PUBLIC gfxgpu Threads::Threads)

add_executable(gfxi
  src/tools/main.cpp
  src/tools/common.cpp
  src/tools/inspect.cpp
  src/tools/generate.cpp
  src/tools/verify.cpp
  src/tools/bench.cpp)
target_link_libraries(gfxi PRIVATE gfxserver)

# The video upscaler: its own program on the same Vulkan layer.
add_executable(gfxv src/video/bench.cpp src/video/main.cpp src/video/pack.cpp src/video/vae.cpp)
target_link_libraries(gfxv PRIVATE gfxgpu)

# Tests that need neither a model nor a GPU. The others are run by tests/run_tests.sh.
include(CTest)
if(BUILD_TESTING)
  add_executable(gfx_unit tests/unit.cpp)
  target_link_libraries(gfx_unit PRIVATE gfxcore)
  add_test(NAME unit COMMAND gfx_unit)
endif()

# The fuzz targets of the parsers that read untrusted input (Clang's libFuzzer; run one with
# build/fuzz_json -max_total_time=60).
option(GFX_FUZZ "Build the fuzz targets (needs Clang)" OFF)
if(GFX_FUZZ)
  foreach(target json gguf)
    add_executable(fuzz_${target} tests/fuzz/fuzz_${target}.cpp src/core/json.cpp src/core/gguf.cpp)
    target_include_directories(fuzz_${target} PRIVATE src)
    target_compile_options(fuzz_${target} PRIVATE -g -O1 -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined)
    target_link_options(fuzz_${target} PRIVATE -fsanitize=fuzzer,address,undefined)
  endforeach()
endif()
