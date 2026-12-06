# Design

**Vulkan compute on RADV.** What the engine uses of the card:

- `VK_KHR_cooperative_matrix` exposes the card's matrix instructions (WMMA): 16x16x16,
  half precision to single precision, and 8-bit integer to 32-bit.
- Packed 8-bit integer dot products compile to `v_dot4_i32_iu8`.
- Compute shaders can be built for wave size 32 or 64 (64 by default; the matrix-instruction
  kernels ask for 32).
- A storage buffer binding can be up to 4 GiB.

**Generation is limited by memory bandwidth**, so the engine is organised around reading each
weight exactly once per token, as cheaply as possible:

- *Weights keep the exact bits of their GGUF encoding* but are re-laid-out plane-major
  (`src/engine/pack.h`): with one lane per output row, the 64 lanes of a wave read 64 adjacent
  words for every load, and the input vector is the same for all lanes, so the driver loads it
  through the scalar path. In the generated code for Q4_K the inner loop is 8 coalesced weight
  loads and 4 scalar loads of 16 inputs each per 64 columns.
- *Enough waves per matrix.* A matrix with few rows has the columns of its single-token product
  split over several workgroups (`matvec_q.comp`, `seg_sb`), each writing a partial result;
  the sums are deferred so that the products of a group still run side by side, and are emitted
  automatically before any step touches a result (`GpuModel::watch_sums`). The normalisation
  that follows a product takes the partial results directly.
- *Per-block offsets stay out of the inner loop.* Every format decodes as
  `scale * (code - offset)`; the offset term only needs the sum of the input over the block,
  which is computed once per input vector.
- *One submission per token (or per prompt batch).* The forward pass is recorded once per batch
  size as a command buffer and resubmitted; position-dependent values come from small host
  buffers. Sync points are placed only where one dispatch reads what an earlier one wrote.
- *Steps that would wait for each other are fused.* The feed-forward's gate and up projections
  are stored as one matrix with their rows interleaved, so the kernel that multiplies by it
  applies the activation to each pair itself. Qwen 3.8 27B is 1,174 dispatches and 726 sync
  points per token.
- *The linear-attention state stays in registers for a whole batch* (`dn_step.comp`): one lane
  per head and value dimension, 128 registers for its column of the state, no communication
  between lanes. The read-out is normalised afterwards, for all tokens at once.
- *Prompts in batches.* Every kernel takes a token dimension. The matrix kernels are written
  against a few accumulator operations that are scalar for generation, 4 tokens wide for short
  batches (each weight decoded once per tile), or emit finished half-precision weights into
  shared memory for the matrix-instruction path: a wave of 32 decodes 64 columns of 32 rows
  (4 KiB), then multiplies 16x16 tiles of them with the inputs of up to 128 tokens. The comment
  at the top of `matvec_q.comp` lists what that kernel's speed depends on.
- *The embedding table stays on the CPU* (one row is decoded per token), unless it is also the
  output projection.
- *The attention cache is read once per token, in parallel.* Keys are stored plane-major like the
  weights (Qwen 4's with four planes interleaved, so that the blocks of four positions its
  sparse attention reads are whole cache lines; [item 31](lab-notes.md#item-31)), so scoring is the same kernel shape with one lane per cached position, and all query
  heads that share a key head are scored in one pass. Value sums run over 1024-position segments
  in parallel. Dispatch sizes follow the filled context through indirect dispatch. The kernels
  that loop over positions issue the loads of several positions together, and read data that an
  earlier kernel wrote with vector loads only (see [item 5](lab-notes.md#item-5)).
- *The attention cache is paged.* It is divided into pages of 1,024 positions, and the three
  kernels that touch it go through a page table (one extra scalar load per workgroup). A token
  stream owns a list of pages, so several conversations share the memory, a conversation can
  branch off another by sharing its pages (a shared page is copied when written to), and nothing
  is ever moved. The linear-attention state lives outside the cache and is copied to main memory
  where a conversation may later be resumed (`src/engine/context.h`).

**Inkling 2** (`src/core/inkling.h` describes the architecture) adds, on top of the above:

- *Experts picked on the GPU.* A layer's 128 experts sit in one buffer, each in the plane-major
  layout. A small kernel routes each token (sigmoid gate, top 8), and the matrix kernels get an
  "expert" mode that reads the chosen expert's index and offsets every weight load by it, so a
  token touches only the 8 experts it uses and nothing is copied or selected on the CPU.
- *Two kinds of cache.* Layers that attend to everything use the paged cache; the others use a
  ring of 1,024 positions plus one batch, addressed by position modulo its size. The rings and the
  convolution history are small and travel with a conversation like the linear-attention state.
- *Position bias and sinks in the score kernel.* A table of bias by distance is computed per query
  head once per token; the score kernel adds its entry for each position's distance, and the
  softmax kernel adds the sink's term.
- *The loop is unrolled when the forward pass is recorded*: 48 slot executions. Consecutive
  steps are fused into single kernels where one would otherwise wait for the other (mixing with
  the norm that follows it, the message controllers, routing with its matrix product, the bias
  table with the cache write, each expert's gate and up halves with their activation, the
  experts' sum with the convolution and the residual). That leaves 1,244 dispatches and 848
  synchronisation points per token (1,963 and 1,449 before fusing).

**Correctness first.** `src/core/ref.cpp` is a plain scalar implementation of the forward pass.
The GPU engine is checked against it logit by logit, and it is itself checked by generating
coherent text on real models.
