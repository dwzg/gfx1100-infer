# The compute kernels

Each `.comp` file is one kernel source; `CMakeLists.txt` builds one or more kernels from it by
setting preprocessor symbols (`gfx_shader(<kernel> <file> <symbols...>)`). The head of every
file says what the kernel computes, what its bindings and push constants are, and what was
measured to decide how it is written. `gfxi kernels <name> --code` prints the machine code the
driver generates for a kernel on this device.

Includes: `common.glsl` (extensions, activation functions), `coopmat.glsl` (the matrix
instructions), `half.glsl` (half-precision packing), `kv8_quantise.glsl` (the 8-bit cache's
quantiser), `key_cache.glsl` (where a word of the key cache is: by plane, or with planes interleaved), and, for `matvec_q.comp`, `matvec_acc.glsl` and `matvec_formats.glsl`.

## Matrix products

| File | Kernels | |
|---|---|---|
| `matvec_q.comp` | `matvec_<fmt>` | A quantised matrix times one vector, one lane per row. For each of 14 weight formats, and for half-precision rows in the same layout (`fp16`: Qwen 4's F16 and BF16 matrices, which then have every variant below) |
| | `pair_<fmt>` | The same for the fused gate and up matrices, with the activation applied |
| | `matmat<T>_<fmt>`, T = 2 to 8, 16 | Times a tile of T tokens (the portable batched kernels) |
| | `matmat<T>_r2_<fmt>` | The same with two rows per lane (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) |
| | `wmma_<fmt>`, `wmmaemu_<fmt>` | Times up to 128 tokens on the matrix instructions; emulated with plain arithmetic for testing |
| | `expert_<fmt>`, `expertpair_<fmt>`, `expertpair4_<fmt>` | One expert of a mixture, one (token, expert) pair per workgroup (a single token and small batches); `expertpair4`: each row's columns over four lanes (Qwen 4's single token) |
| | `xtile_<fmt>`, `xtile8_`, `xtile4_` | One expert times a tile of 16, 8 or 4 of the pairs that chose it (batches) |
| | `xw_<fmt>` | One expert times up to 128 of its pairs on the matrix instructions |
| `matvec_f16.comp`, `matmat_f16.comp` | `matvec_f16`, `matmat_f16`, `matmat2_f16` | Half-precision matrices (formats without a native layout) |
| `matvec_f32.comp` | `matvec_f32` | A small single-precision matrix, stored four columns to a load (Inkling) |
| `psum.comp` | `psum` | Adds up the partial results of a product whose columns were split over workgroups |
| `blocksum.comp` | `blocksum` | Sums of an input over blocks of 16 columns, which the quantised kernels use for the formats' offsets |
| `to_f16.comp` | `to_f16` | Half-precision copy of a vector, for the matrix-instruction kernels |

## Normalisation and activation

| File | Kernels | |
|---|---|---|
| `norm2.comp` | `norm2` | RMS normalisation with block sums; adds up a pending product's parts itself |
| `norm.comp` | `norm` | The first version, for spans that are not multiples of 16 (and `GFX_NORM_OLD`) |
| `act.comp` | `act`, `act_pair` | Feed-forward activation silu(g) * u from the products' partial results |
| `swiglu.comp` | `swiglu`, `swiglu_pair` | The same for widths that are not multiples of 16 |

## Attention

| File | Kernels | |
|---|---|---|
| `df_rows.comp`, `df_conv.comp`, `df_attn.comp`, `df_join.comp` | the same | A DFlash2 drafter (`engine/gpu_dflash.cpp`): its input from the model's layers, the convolution over a block, and the attention of a block to the context's window and itself in pieces of 32 keys, put together by the last |
| `attn_prep.comp` | `attn_prep`, `attn_prep_kv8` | Normalises and rotates queries and keys, writes keys and values into the cache; for a batch on the matrix instructions also zeros into the value rows up to the next multiple of 16 positions, which the value sums multiply by weights of zero (`GFX_NO_ZERO_AHEAD=1`: not) |
| `attn_score.comp` | `attn_score`, `attn_score1`, each also `_g` and `_kv8`; `attn_score1_p`, `attn_score1_g_p`, each also `_kv8` | Scores of each query against the cached positions; `1`: a single query through the scalar path; `_g`: against the positions of the query's list only (Qwen 4's sparse attention); `_p`: a workgroup per segment of the head's dimensions, a row of scores each |
| `attn_soft.comp` | `attn_soft`, `attn_soft_h`, `attn_soft_hm`, `attn_soft_mask`, `attn_soft_g`, `attn_soft_hg`, `attn_soft_p`, `attn_soft_g_p`; `ink_soft`, `ink_soft_h`, `ink_wsoft` | Softmax over a query head's scores; `_h`: half-precision output for the matrix instructions; `_mask`: only the positions Qwen 4's indexer chose; `_hm`: both, for its batches on the matrix instructions; `_g`, `_hg`: the same two over rows that have an element per entry of a list of positions; `_p`: a score is the sum of several rows (`attn_score1_p`); `ink_`: with Inkling's sink (and position bias), `w`: a sliding window |
| `attn_vsum.comp` | `attn_vsum`, `attn_vsum1`, `ink_wvsum`, `ink_wvsum1`, each also `_kv8`; `attn_vsum_g`, `attn_vsum1_g` | Weighted sum of cached values, a page of positions per workgroup; `_g`: a segment of the query's list |
| `attn_combine.comp` | `attn_combine`, `attn_combine_h` | Adds the pages' (or the list's segments') partial sums, applies the gate |
| `attn_score_w.comp` | `attn_score_w`, `_kv8`, `_ring`; `attn_score_wg`, `_kv8` | Scores of a batch of queries on the matrix instructions; `_ring`: a sliding-window cache; `_wg`: against the positions a tile of 16 queries attends to between them (Qwen 4's sparse attention) |
| `attn_vsum_w.comp` | `attn_vsum_w`, `_kv8`, `_ring`; `attn_vsum_wg`, `_kv8` | Value sums of a batch on the matrix instructions; `_wg`: over a tile's list of positions |

## Delta-net layers

| File | Kernels | |
|---|---|---|
| `dn_prep.comp` | `dn_prep` | Convolution over the last projections and normalisation of queries and keys |
| `dn_hist.comp` | `dn_hist` | Keeps the last projections for the next batch's convolution |
| `dn_step.comp` | `dn_step` | State update and read-out for a batch, the state in registers |
| `dn_norm.comp` | `dn_norm` | Normalisation and gate of the read-out (SiLU, or Qwen 4's sigmoid), all tokens at once |
| `dn_update.comp` | `dn_update` | The first version, state in memory (heads that are not 128 wide, and `GFX_DN_OLD`) |

## Inkling

| File | Kernels | |
|---|---|---|
| `ink_mix.comp` | `ink_mix` | Attention over the depth: mixes up to five residual streams of a token |
| `ink_ctl.comp` | `ink_ctl` | Message controller of a looped layer |
| `ink_conv.comp`, `ink_conv_seq.comp` | `ink_conv`, `ink_conv_seq` | Short causal convolution with a residual: a batch in parallel, a single token in order |
| `ink_hist.comp` | `ink_hist` | The convolutions' histories after only the kept tokens of a guess |
| `ink_prep.comp` | `ink_prep`, `ink_prep_kv8` | Prepares queries, keys and values and writes the cache (pages, or a ring for the window layers) |
| `ink_table.comp` | `ink_table` | The position bias by distance for the tokens of a batch |
| `ink_score.comp` | `ink_score`, `ink_wscore`, each also `_kv8` | Scores with the position bias; `w`: a sliding window |
| `ink_wsoft_h.comp` | `ink_wsoft_h` | Softmax of the window layers for a batch on the matrix instructions |
| `ink_route.comp` | `ink_route` | Expert routing: the router's logits and the choice of experts (Inkling's sigmoid; Qwen 4's softmax as a fallback, `GFX_Q4_ROUTE_OLD`) |
| `ink_group.comp` | `ink_group` | Sorts a batch's (token, expert) pairs by expert and makes the tile lists |
| `ink_gather.comp` | `ink_gather` | Copies the experts' inputs by place, in half precision |
| `ink_act.comp` | `ink_act` | The experts' activation for a batch |

## Qwen 4

| File | Kernels | |
|---|---|---|
| `q4_hcact.comp` | `q4_hcact` | Stream mixer: the activation of its low-rank product (which it adds up from the product's column segments), and the weights a block's output is added back with |
| `q4_hcmix.comp` | `q4_hcmix` | Stream mixer, batches: a block's input, the gated mean of the normalised streams, from the up projection's column segments |
| `matvec_q.comp` | `mixup_<fmt>` | Stream mixer, a single token: the up projection with the mixing applied (its rows are stored by element and stream) |
| `q4_resnorm.comp` | `q4_resnorm`, `q4_resnorm4` (small batches: four elements per lane, every load sent first) | A block's output (or the experts' weighted sum and the shared expert) added back to each stream, and the streams normalised for the mixer that follows |
| `q4_combine.comp` | `q4_combine` | The same residual without the norm, where no mixer follows at once (before the n-gram embedding and the logits), for large batches; single tokens and small batches take `q4_resnorm4` there too |
| `q4_route.comp`, `q4_route_pick.comp` | `q4_route`, `q4_route_pick`, `q4_route_pick8` | Expert routing: the router's logits in 16 column segments, then the choice of experts and their softmax weights; `8`: for at most eight experts, counting within 32 lanes first |
| `q4_ple_gate.comp` | `q4_ple_gate` | n-gram embedding: the gate of each stream and the normalised gated value |
| `q4_ple_conv.comp` | `q4_ple_conv` | n-gram embedding: the dilated causal convolution into the streams, and its history |
| `q4_idx_pool.comp` | `q4_idx_pool` | Sparse attention: the indexer's keys into their cache, and the key of each completed block |
| `q4_idx_query.comp`, `q4_idx_score.comp` | `q4_idx_query`, `q4_idx_score` | Sparse attention: the indexer's query normalised and rotated; the score of every block the query sees, one lane per block, as many workgroups as the context has blocks |
| `q4_idx_take.comp` | `q4_idx_take`, `q4_idx_take_l` | Sparse attention: the choice of blocks from their scores, a lane per 32 blocks with the scores in registers, for a query that sees up to 131,072 positions (`GFX_Q4_PICK_SCAN=1` for the kernels below) |
| `q4_idx_far.comp` | `q4_idx_far2`, `q4_idx_far4`, `q4_idx_far8`, each also `_l` | The same for a query that sees more, up to 1,048,576 positions: 2, 4 or 8 words of blocks a lane, kept as bits: a bound from the lanes' largest scores leaves about a fiftieth of the scores as candidates, and only those are counted (`GFX_Q4_NO_FAR=1`: `q4_idx_pick` there; `gfxi test-take` checks both against the host) |
| `q4_idx_select.comp` | `q4_idx_pick`, `q4_idx_pick_l`; `q4_idx_select` | Sparse attention: chooses the best blocks for a query (a top-k by the scores' bits); `_l`: and writes the positions it attends to as a list; `q4_idx_select`: scores them too, in the one workgroup (`GFX_Q4_IDX_OLD=1`) |
| `q4_topwg.comp` | `q4_topwg` | The largest of every 256 logits of a coarse output projection (`coarse_q6_k`, a variant of `matvec_q.comp` that reads Q6_K's high bits only): the candidates whose rows `rows_q6_k` computes exactly, for the prediction block's guess |
| `logit_bmax.comp` | `logit_bmax` | The largest of every block of 64 logits, as a key that orders like the logits: first step of the logits' way to the host in parts (`GpuModel::top_blocks`) |
| `logit_pick.comp` | `logit_pick` | The blocks with the k largest of those maxima, of equal ones the lower blocks first: the blocks that hold a position's k largest logits (the method of `q4_idx_take.comp`) |
| `logit_take.comp` | `logit_take` | The logits of the chosen blocks, all that a sampler with k candidates reads and all that crosses the bus |
| `q4_mtp_in.comp` | `q4_mtp_in` | Multi-token-prediction block: its input rows, a token's embedding and the trunk's streams one position back, both normalised |
| `q4_idx_union.comp`, `q4_attn_plan.comp` | `q4_idx_union`, `q4_attn_plan` | Sparse attention: the list of positions a tile of 16 queries attends to between them (or one query, where the selection did not write it); the sub-batches of the matrix-instruction attention kernels, whose rows are as long as the longest list (`GFX_Q4_NO_GATHER=1`: every position, masked) |

## Video models (`gfxv`)

Frames are rows x columns x channels in half precision, sums are single precision.

| File | Kernels | |
|---|---|---|
| `vid_linear.comp` | `vid_linear`, `vid_linear_tiled`, `vid_linear_tiled_x`, `vid_linear_tiled_5x4` | A half-precision matrix times thousands of tokens on the matrix instructions, 4x4 (5x4) tiles of 16 tokens x 16 rows per wave; tokens and results row by row or in tiles of 16 x 16 (`vid_tiled.glsl`) |
| `vid_wino_in.comp`, `vid_wino_out.comp` | `vid_wino_in_<source>`, `vid_wino_in2_<source>`, `vid_wino_out` | 3x3x3 convolution as Winograd F(4x4,3x3): the transforms before and after 36 matrix products. A quarter of the multiplications, 2 to 3.5 times the speed of the same convolution done directly (1080p, RX 7900 XTX), relative error about 1e-3 instead of 2e-4 |
| `vid_pair.comp` | `vid_pair` | Those matrix products for two frames at once, Winograd F(2,3) over time: four instead of six, 1.35 to 1.55 times the speed of `vid_linear_tiled` on the same frames. `vid_wino_in2_<source>` is its forward transform |
| `vid_unfold.comp` | `vid_unfold` | 3x3 convolution with stride 2: lays out the pixels under the filter, the rest is one `vid_linear` |
| `vid_store.comp` | `vid_store_<source>` | Keeps a convolution's newest frame for the next two |
| `vid_norm_sum.comp`, `vid_norm_stat.comp` | the same | Group normalisation: partial sums, then a factor and an offset per channel |
| `vid_soft.comp`, `vid_tile.comp` | `vid_soft`, `vid_tile_rows`, `vid_tile_cols` | Attention within a frame: softmax; keys and values in the layout of `vid_linear`'s matrix |
| `vid_window.comp` | `vid_window_64x2`, `vid_window_128x1` | Attention over windows around each token, for heads of 64 (keys shared by four) and 128 dimensions: scores, softmax and weighted sum of 16 neighbouring queries in one kernel on the matrix instructions. 32 x 10^12 multiply-adds/s on RelayVSR's decoder, 3.1 times ComfyUI's kernel for ROCm |
| `vid_add.comp` | `vid_add` | Adds a residual branch |

`<source>` says where the newest frame comes from (`vid_source.glsl`): 0 as it is, 1 normalised and
through a SiLU, 2 from an upsampling step's channels, 3 normalised only, 4 a picture.

RelayVSR's decoder (`src/video/relay.cpp`) keeps its tokens in blocks of 4x4 and everything in tiles. Beside
`vid_linear_tiled` and `vid_window_64x2` it uses:

| File | Kernels | Purpose |
|---|---|---|
| `relay_unfold.comp` | `relay_unfold`, `relay_unfold_picture` | 3x3 convolution with a border of zeros: lays out the pixels under the filter, from the picture or through SiLU from the layer before |
| `relay_norm.comp` | `relay_norm_<mode>` | Adds a layer's output to the residual stream and normalises it for the next layer by its root mean square |
| `relay_heads.comp` | `relay_heads` | Queries, keys and values from one product: normalisation, rotary positions, layout for `vid_window` |
| `relay_turn.comp` | `relay_turn` | Turns a frame's keys on by one step in time, to be the keys of the frame before |
| `relay_act.comp` | `relay_silu`, `relay_gate` | Activations in place |
| `relay_mean.comp` | `relay_mean`, `relay_blur` | What the decoder adds to the colour of an area, to take it out again |
| `relay_out.comp` | `relay_out`, `relay_out_matched` | The finished picture: bicubic enlargement plus the decoder's output, 16-bit RGB |

Its large model (`src/video/keyframes.cpp`) shares that layout and `relay_unfold`, uses `vid_window_128x1`, and adds:

| File | Kernels | Purpose |
|---|---|---|
| `wan_patch.comp` | `wan_patch` | The small picture, enlarged if the model wants that, as tokens |
| `wan_norm.comp` | `wan_norm` | Adds a layer's output times a gate per channel and normalises the sum for the next layer |
| `wan_heads.comp` | `wan_heads` | Queries, keys and values from one product: normalisation, rotary positions in time, rows and columns, layout for `vid_window` |
| `wan_rms.comp` | `wan_rms` | Root mean square normalisation in place |
| `wan_soft.comp` | `wan_soft` | Softmax over the tokens of the text |
| `relay_act.comp` | `relay_gelu` | GELU in place |

RIFE, frames between frames (`src/video/interpolate.cpp`), is convolutions through `relay_unfold` (with its own
activations: `rife_unfold`, `rife_unfold_leaky`, `rife_unfold_frame`) and `vid_linear_tiled`, and:

| File | Kernels | Purpose |
|---|---|---|
| `rife_pad.comp` | `rife_pad` | A frame mirrored up to a multiple of 64 pixels |
| `rife_in.comp` | `rife_in`, `rife_in_first` | What a block sees: frames and features moved along the flow so far, at the block's scale. Only the pixels that count there are worked out |
| `rife_res.comp` | `rife_res`, `rife_res_first` | Residual and leaky ReLU |
| `rife_flow.comp` | `rife_flow` | Adds a block's result to the flow at full size |
| `rife_out.comp` | `rife_out` | The frame in between, 16-bit RGB |

## Measurement

| File | Kernels | |
|---|---|---|
| `memread.comp` | `memread` | Reads a buffer with the access pattern of the quantised kernels (`gfxi bench`) |
| `wmma_peak.comp` | `wmma_peak` | The matrix instruction on tiles in registers: its ceiling |
| `vid_peak.comp` | `vid_peak_f16`, `vid_peak_f16h`, `vid_peak_bf16`, `vid_peak_i8` | The same per number format (`gfxv bench`) |
| `wsum.comp` | `wsum` | Checksum of a buffer on the card, to verify uploads |
