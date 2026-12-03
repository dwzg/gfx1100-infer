# gfx1100-infer

A from-scratch LLM inference engine for the AMD Radeon RX 7900 XTX (Navi 31, `gfx1100`),
built on Vulkan compute. No ROCm, no llama.cpp, no ML framework: it reads GGUF files directly
and runs the model with its own compute kernels.

It includes a server that speaks the Anthropic Messages API, so
[Claude Code](#claude-code) can use a local model as its backend.

**Status: it runs on the card.** The engine was first written in a container without a GPU and
then brought up, corrected and tuned on an RX 7900 XTX (RADV, Mesa 26.3.1, Linux 7.3). With
Qwen 3.8 27B (`UD-Q4_K_XL`, 15.4 GiB of weights on the GPU) it generates 44.7 tokens per second and
processes prompts at 1,245 tokens per second (1,020 averaged over a 30,000-token prompt), with
the card at stock settings; llama.cpp's Vulkan backend on the same machine and file does 42.8
and 1,043 (866 over 30,000 tokens). The logits match the CPU
reference. Where a reply repeats text that is already in the context - a
file being edited, a quoted passage - speculative decoding by lookup generates at about 250
tokens per second with the same output. The card was undervolted while all of this was
measured except the comparison table, and that, not the engine or the driver, turned out to be
behind the wrong values. Five GPU hangs that took the machine down are unexplained. See [Measured](#measured) for the numbers and for what
bringing it up on real hardware turned up.

## What works

| Area | State |
|---|---|
| Qwen 3.5 / 3.6 / 3.8 dense models (`qwen35`: gated delta-net layers + gated full attention) | Runs on the GPU path; matches the CPU reference |
| Llama-style models (`llama`, `qwen2`, `qwen3`) | Runs on the GPU path; matches the CPU reference |
| Weight formats with a native GPU layout | Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, NVFP4 |
| Other weight formats (Q2_K, Q4_1, Q5_0, Q5_1, F16, F32; MXFP4 and BF16 untested) | Stored as half precision on the GPU |
| Inkling's expert matrices | NVFP4 and Q5_K (what its `UD-Q4_K_M` file uses) and the other formats without a codebook table; all 128 experts of a layer share one buffer |
| Tokenizer | Byte-pair vocabularies with the `qwen35`, `qwen2`, `llama3`, `inkling2`/`gpt-4o`, `smollm`, `gpt-2` rules |
| Attention cache | Half precision, or 8-bit with `--kv8`; context sized automatically with `--ctx max` |
| Saving and restoring a processed context | `--save-state` / `--load-state` |
| Inkling 2 Mini (`inkling2_loop`) | Runs on the card (`UD-Q4_K_M`, 15.0 GiB of weights): 88 tok/s generation against llama.cpp's 79; prompts on text 3,243 tok/s against 2,003 in batches of 2,048 (the default of both), 1,886 against 1,408 at 256, and ahead at every size measured from 2 up (Measured, items 20, 22 and 23); lookup decoding (item 21). Matches its CPU reference to 3e-4 to 1.4e-3 with the half-precision cache and 4e-3 to 1e-2 with the 8-bit one when the reference takes the device's choice of experts (`gfxi compare --follow`; Measured, items 19, 20 and 22) |
| Batched prompt processing | Yes: prompt tokens go through in batches (default 256, for Inkling 2,048; fewer deep into a long context). Ahead of llama.cpp b12930 at every batch size measured from 2 up, both models (Measured, item 23) |
| Matrix instructions (WMMA) for prompts | In use for the weights: each format is enabled after an on-device check against the portable kernels; all eight formats of the Qwen 3.8 27B file pass. With the half-precision cache also for attention (scores and value sums of a batch) |
| Attention on the matrix instructions | Prompt batches of 17 tokens and more (Inkling: 8 and more), both caches (`GFX_NO_ATTN_WMMA=1`, and `GFX_NO_ATTN_WMMA8=1` for the 8-bit cache alone, give the one-position-per-lane kernels) |
| Speculative decoding by lookup | On by default in `gfxi serve` (`--lookup N`, default 4, 0 turns it off); `gfxi run --lookup N`. Same output as without for Qwen-style models; six times the speed where the reply copies from the context, no loss elsewhere. Inkling: 1.9 times on a rewrite, and its output can differ from a run without (Measured, item 21). Not in `gfxi chat` |
| Interactive chat | `gfxi chat`, ChatML-style templates only, with `--system` and `--no-think` |
| Messages API server (`gfxi serve`) | Streaming, tool calls, reasoning blocks, token counting; drives the real Claude Code CLI end to end (on a CPU driver, with a small model) |
| Reuse of processed context between requests | Several conversations share the context memory; a request only pays for what no earlier one has processed |
| Images, chat templates other than ChatML, YaRN context extension, SentencePiece vocabularies | Not yet |

## Measured

RX 7900 XTX (24 GB), Ryzen 9 5950X, Linux 7.3.6, RADV from Mesa 26.3.1, desktop running.
Model: Qwen 3.8 27B, `UD-Q4_K_XL` (17.6 GB file; Q5_K, IQ4_XS, Q4_K, Q6_K and four smaller formats).

**The card was tuned, not stock, for every number on this page, and the tune caused the wrong
values** (in dense kernels, shown at stock voltage in item 12; the hangs of item 6 are a separate
and open question, one came at 60 mV): memory at
1,400 MHz instead of 1,249 (nominally 1,075 instead of 960 GB/s), core voltage below stock,
power limit 350 W instead of 339. This was noticed only after the first measurements. The
undervolt was 110 mV, then 100 mV, and both were too much: walking it down from stock with the
test of item 12, the first wrong result came at 70 mV, and 60 mV gave none in 128 runs. The card
is at 60 mV since, and the table below was measured there, both engines in turn. The history
under "What the card taught" was measured at 110 or 100 mV. Prompts were about 3% faster
there, for both engines: during a prompt the card sits at its 350 W limit, at about 2,700 MHz
of the 2,985 it is allowed, and less voltage leaves room for more clock. Generation, bound by
the memory, was the same.
After the fifth hang (at 60 mV) the card was put at stock altogether, to see whether the hangs
stop: no voltage offset, memory at 1,250 MHz, 339 W. **The table below was measured there**,
both engines in turn. Against the tuned card generation is 8% slower for both (the memory
clock) and prompts 2 to 3%.

| | gfxi | llama.cpp, Vulkan (b12930 unless noted) |
|---|---|---|
| Generation, start of a context | 45.6 tok/s (21.9 ms per token) | 43.3 tok/s (measured 512 tokens in; b11541: 42.8) |
| Generation, 30,000 tokens in | 40.6 tok/s (24.6 ms per token; over an all-zero cache, `--skip`; 42.2 with the 8-bit cache) | 38.0 (b11541; 26.3 ms; from the time of a 30,000-token prompt with and without 1,024 generated tokens, `-pg 30000,1024`) |
| Prompt, batches of 2 | 87.7 tok/s | 83.7 tok/s |
| Prompt, batches of 3 | 125.7 | 122.7 |
| Prompt, batches of 4 | 159.9 | 158.2 |
| Prompt, batches of 5 / 6 / 7 | 188.4 / 214.1 / 232.4 | 172.4 / 194.1 / 213.0 |
| Prompt, batches of 8 | 252.5 | 229.7 |
| Prompt, batches of 9 / 12 | 183.4 / 241.5 | 122.7 / 161.6 |
| Prompt, batches of 16 | 316.4 | 212.1 |
| Prompt, batches of 17 / 20 | 234.0 / 272.9 | 224.0 / 259.7 |
| Prompt, batches of 24 | 324.6 | 311.4 |
| Prompt, batches of 32 | 427.6 | 405.7 tok/s |
| Prompt, batches of 64 | 756.2 | 668.0 (b11541: 681) |
| Prompt, batches of 128 | 1,170 | 909 (b11541: 927) |
| Prompt, batches of 256 (gfxi's default) | 1,234 | 995 (b11541: 1,009) |
| Prompt, one batch of 512 (llama-bench's default) | runs as batches of 256 | 1,034 (b11541: 1,043) |
| Prompt of 512 tokens, each engine at its best batch size | 1,234 (1,247 without the logits after each batch) | 1,034 (b11541: 1,043, 1,055 in an earlier run) |
| Prompt of 30,000 tokens, average | 1,020 (batches of 256, context of 32,768) | 866 (b11541; one batch of 512 at a time) |
| Prompt, a batch 22,000 / 30,000 / 50,000 tokens deep | 973 / 881 / 677 | not measured |
| Generation, rewriting a 70-line file with one name changed (1,200 tokens out, `gfxi run`) | 259 tok/s with lookup, 44.0 without (the same text) | not measured (no draft model configured) |
| Generation, a review that quotes from the file (500 tokens, `gfxi run`) | 50.1 tok/s with lookup, 41.1 without | not measured |
| Generation, an essay with nothing to copy (500 tokens) | 43.4 tok/s either way | not measured |
| Load, file in the page cache: process start to the end of a one-token reply | 2.8 s (the load itself 2.6; 7.9 before item 18; 44 s from disk, not measured again). Inkling 2 Mini: 3.2 s | 4.2 s (`llama-cli -st --no-warmup`). Inkling 2 Mini, b12930: 4.0 s |

llama.cpp's figures are `llama-bench -ngl 99 -p 512 -n 128 -b <batch>` on the same file (and
`-p 30000`), with the current build (b12930) where a row was measured again on 2026-12-03 and
the installed one (b11541) elsewhere; the two differ by 1 to 2% either way. Plain generation is
5.3% ahead, 6.8% 30,000 tokens in; both are bound by the
memory. Attention over 30,000 positions cost both 3.0 ms per token, and here 2.5 since item 16.
Prompts: ahead at every batch size measured, 2 to 256 (1% at 4, 2 to 5% at 2, 3, 17, 20, 24 and
32, 9 to 10% at 5 to 8, 13 to 29% from 64, 49% at 9 to 16, past the 8 tokens llama.cpp's
single-token kernel takes) and by 19% with each engine at its
best. Until item 23 llama.cpp led at 4 (and, as it turned out, at 3, 5, 6 and 7, which had
not been measured). A long prompt: 18% ahead. Until the input rows were moved off the page grid (item 14)
batches of 256 were the one row llama.cpp led, 965 against 1,019. A batch is one
submission, and the kernel driver resets the GPU when one runs longer than 2 s, so batches are
also bounded from that side. The small-batch rows compute the last token's logits after every
batch, as llama-bench does (`gfxi bench --each-logits`); inside a prompt neither llama-server
nor this engine does, and without them the batches of 2, 4 and 8 run at 93.9, 170 and 265 tok/s. Lookup, before the
small-batch kernels of item 15 and at 110 mV: 140 tok/s for a rewrite, with guesses of at most
8 tokens.
Where this engine started on the card, the evening before: 31.5 tok/s
generation and 29 tok/s prompts.

Generation cannot be much faster on this card with any engine: every token reads all 16.5 GB of
weights once, which at the memory's nominal rate would be 58 tok/s at stock clocks and 65 as
tuned. At stock this engine reads 732 GB/s, as tuned 795.

Generation deeper into a context (`gfxi bench --skip N`, which measures over an all-zero cache of
N tokens, so it times the kernels rather than a real conversation):

| Context filled (at 100 mV, before item 16; at stock now 44.7 / 41.1 / 39.8 / 36.9 at 0 / 22,000 / 30,000 / 50,000, and with the 8-bit cache 41.3 / 39.2 / 35.0 at 30,000 / 50,000 / 100,000) | half-precision cache | 8-bit cache (`--kv8`) |
|---|---|---|
| 0 | 48.0 tok/s | 48.3 |
| 22,000 | 43.1 | not measured |
| 30,000 | 42.1 | 42.1 |
| 50,000 | 39.7 | not measured |
| 100,000 | 33.0 (measured before the wave-size change) | 36.3 (the same) |
| 200,000 | does not fit | 30.0 (the same) |

The kernels on their own (`gfxi bench`, random data, matrices of this model's shapes):

- One token, a 34816x5120 matrix: 930 to 1,000 GB/s of weights read for Q4_K, Q5_K, Q6_K and
  Q8_0, 830 for Q3_K, 680 to 750 for the formats that decode through a table (IQ4, NVFP4). The
  card's memory as tuned is nominally 1,075 GB/s (each repetition reads a different 60 to 120 MB
  of a 2 GiB buffer, so the card's 96 MB cache does not help).
- 128 tokens with the matrix instructions: 33 to 38 * 10^12 multiply-adds per second for every
  format (21 to 22 with 64 tokens per workgroup), against 4 to 8 for the portable batched kernels.
  The instruction on its own, tiles in registers and no memory access, does 66.5 on this card,
  from 192 waves up.
- A dispatch with a synchronisation point costs 0.8 us; an empty submission 20 to 25 us.

`gfxi bench model.gguf --profile` submits every dispatch on its own and prints the time per kernel
and matrix; that table is what the tuning below followed.

### What the card taught

The engine had only ever run on Mesa's CPU driver. On the card:

1. **The matrix-instruction kernels were correct and seven times slower than not using them.**
   Prompts ran at 29 tok/s with them and 203 without. One instruction multiplies 16x16 tiles
   (4,096 multiply-adds) and is cheap; everything around it decided the speed. In order of what
   it bought: decode each weight once and in one pass (the first version scaled the weights in a
   second pass over shared memory, one 16-bit access per weight); store four weights per
   shared-memory write, because those cost per instruction, not per byte (3.8x on the decode);
   64 instead of 16 tokens per decoded weight; and 4 KiB of shared memory per workgroup instead
   of 32 - a compute unit has 64 KiB, so the large footprint left room for two waves per unit
   and every load waited unhidden (from 16 to 4 KiB alone: 1.6x on the multiply loop). From 0.63
   to 22 * 10^12 multiply-adds per second.
   The comparison with llama.cpp at equal batch sizes then showed what was left. A pass over the
   model's weights took 73 ms carrying 16 tokens and 78 ms carrying 64: most of a pass costs the
   same whatever it carries, so the tokens per pass set the speed. 128 tokens per wave: 731 to
   996 tok/s. 192 is slower again (the kernel then needs 240 registers per lane and fewer waves
   fit), and so is sharing one decoded copy between two or four waves of a workgroup (810 to
   886 tok/s against 958 in the same run): the barrier between decoding and multiplying then
   really waits.
   That fixed cost first looked like the decode. Leaving parts of the kernel out says otherwise
   (`gfxi bench --wmma`, one pass over a 34816x5120 matrix with 128 tokens): 0.60 ms complete,
   0.18 decoding only, 0.51 multiplying only, and the instruction itself at the card's ceiling
   would need 0.34. So the kernel is at 57% of what the instruction allows, the multiplying is the
   larger part, and what it loses is spent waiting, mostly for the tiles of the inputs. Loading
   those four at a time instead of one by one, and removing two leftover branches from the
   inner loop, brought 996 to 1,098 tok/s (38 * 10^12 multiply-adds per second).
2. **A matrix with few rows keeps the card idle.** One lane per output row means a 5120-row
   matrix is 80 waves on a card with 96 compute units, each walking 17,408 columns alone: 520 GB/s,
   and 166 GB/s for IQ4_XS, which is not even reading fast enough to be limited by memory.
   Splitting the columns over several workgroups (320 waves, or about 1,000 for the table formats)
   and summing the partial results reads the same matrix at 980 GB/s (IQ4_XS: 720). More than
   half of this model's weights are in such matrices; generation went from 31.5 to 41 tok/s.
3. **State that is updated per token belongs in registers.** The linear-attention layers update a
   128x128 matrix per head for every token. With the matrix in memory each token of a batch waited
   for 128 loads and 128 stores: 1.2 ms per token, half of all prompt time at that point. Each
   lane now keeps its column of the matrix in 128 registers for the whole batch.
4. **Small steps between the large ones cost latency, not work.** The normalisation between two
   matrix products handled its 5,120 values as 16 loads and stores in sequence per lane, with a
   reduction over nine rounds of shared memory; it now issues its loads together and lets each wave
   add up its own part. It also sums the preceding product's partial results itself.
5. **Scalar loads of data another kernel has just written are not reliable here.** Where every
   lane reads the same value, the driver's compiler uses the scalar memory path. In the two
   attention kernels that loop over positions that went wrong with batches of 64 queries (never
   with one): the value sum hung about once in 300 to 1,600 dispatches, after which the kernel
   driver resets the GPU, and the scoring kernel returned wrong values now and then (two runs of
   one prompt differing by 6e-4 in the logits, one run NaN). Reading those buffers with vector
   loads (declared `volatile`, four values per load) ended both: runs are bit-identical, and nine
   runs of 65 batches produced no reset where six of six had. The cause - compiler, driver or
   hardware - is not known. Token-by-token generation, which reads its input vectors the same
   way in the matrix kernels, was bit-identical over 300 tokens in every test.
   Two things weaken the scalar-load explanation. The matrix kernels and the fixed value sum
   still contain scalar buffer loads in their loops (`gfxi kernels --code`) and run without
   fault. And the card was undervolted by 110 mV with its memory overclocked the whole time: rare
   hangs and occasional wrong values are also what a marginal tune looks like under a new kind of
   load, and a changed kernel can hide that as well as fix a bug. The kernel log has no GPU
   timeout in the 30 days before this engine first ran on the card.
6. **One hang after those fixes, and it took the machine down.** A 7,063-token prompt in batches
   of 32 with the 8-bit cache hung about 1,200 tokens in; the same prompt had just passed in
   batches of 128 (both caches) and of 32 (half-precision cache). The kernel driver's reset of the
   queue failed this time, the full GPU reset that followed ended in a machine check, and the
   machine rebooted. Which kernel hung is not known (the run was not traced).
   It happened again three hours later (and a fourth time in the evening, in a control run of
   the wave-size tests of item 12), the same way to the end: a 96-token batch at the start
   of an empty context, with the matrix instructions switched off (`GFX_NO_WMMA=1`), in the
   third of three short runs. So it is not a matter of depth. What the two runs share is the
   portable batched kernels: the first had the 8-bit cache, whose attention has no
   matrix-instruction kernels, the second had nothing else. See item 12.
7. **A step that waits for the one before it costs about 4 us, whatever it does.** A token is
   about 650 such steps (`gfxi bench` prints the count), 2.6 ms of the 21. Leaving kernels out of
   the pass (`GFX_SKIP=name,...`, which the per-kernel profile cannot show because it submits
   every kernel separately) gives 18.0 ms for the matrix products alone, 915 GB/s, which is what
   the plain memory-read benchmark reaches. Summing the partial results inside the kernels that
   read them removed 290 dispatches per token and bought 0.2 ms, because four sums side by side
   were one step, not four. So single-token generation is within a few percent of what this
   design can do; what is left is fusing whole steps (the delta-net's three, attention's five).
8. **Loops that load and compute element by element wait for memory once per element.** The
   feed-forward activation did (one lane per 16 elements, in a loop): 10 ms of a 130 ms batch.
   Issuing a lane's loads first and computing after, and adding up the product's partial results
   and writing half precision in the same kernel: 2 ms.
9. **A few tokens at once cost three single tokens, until their products were split too.** The
   portable batched kernels had no column split, so a batch of 2 to 8 tokens took 60 ms. With
   it, 4 tokens take 28 ms (1.3 single tokens). That matters for short prompts and is what
   speculative decoding needs: checking three guessed tokens for a third more than computing one.
10. **Guessing from the context is where generation can be much faster.** One token is bound by
   memory: 16.5 GB read, 21 ms. Four tokens in one pass are 28 ms, eight are 46. So when the
   last few tokens repeat something already in the context, the tokens that followed there are
   evaluated together with the certain one, the sampler is asked for each position in order,
   and the guesses count as far as it agrees (`core/lookup.h`, `GpuModel::eval_guess`). The
   text is the same as without: byte-identical in every case tried, at temperature 0 and with
   sampling at a fixed seed.
   What it took, in order, on a rewrite of a 600-token file with a method added and a name
   changed (44 tok/s plain):
   - Guesses after an exact repeat of eight tokens, a wrong guess paid for with a second pass
     over the weights (the linear-attention state has taken the wrong tokens in): 120 tok/s.
   - A wrong guess taken back for about a millisecond. In a guess, every linear-attention layer
     writes what it feeds its state update (a few values per token) to buffers of its own; the
     state is copied back from before the guess and the update alone runs again for the kept
     tokens. Attention only needs its cache shortened. 123 tok/s; a review that quotes from the
     file, where barely half the guesses are right, went from 46.6 to 50.6 (window of four).
   - Following a passage across changes: after a wrong guess the next tokens are looked for a
     little further on in the same passage, since copied text drops, replaces or inserts a few
     tokens and goes on. 139 tok/s, 590 of 635 guessed tokens right.
   With wrong guesses this cheap a window of four tokens does as well as eight; several
   chance matches in a row that are wrong from the first token rest the rule for 32 tokens.
   A tutorial that is mostly new text: 43.8 tok/s with and without. Prose: no guesses.
   Now the limit is the batch: eight tokens take two passes of four (46 ms, 174 tok/s at best).
   Eight per workgroup in one pass was slower (55 ms): the portable kernels read their inputs
   through scalar loads, one wait each.
11. **Deep in a context, attention was most of a prompt batch, and it is a matrix product too.**
   Claude Code's first request (22,290 tokens) took 32 s: 22,000 tokens deep a batch ran at
   451 tok/s against 1,098 at the start. The profile there: scoring and the value sum 120 ms of
   313, at 4.6 * 10^12 multiply-adds per second. Three things, in order of what they bought:
   - The estimate that keeps a submission under the driver's two seconds cut batches to 64
     tokens at that depth, which cost the weight kernels 67 ms per 128 tokens. Its allowance
     for attention was a model of the single-token kernels.
   - Scores on the matrix instructions (`attn_score_w.comp`): the same shape as the weight
     kernel, a wave's lanes are 32 positions that copy 64 dimensions of the plane-major key
     cache into shared memory as tiles, multiplied with tiles of 16 queries for the six query
     heads of a key head. 60 to 13 ms per batch.
   - The value sum (`attn_vsum_w.comp`) loads both operands as tiles straight from memory: the
     value cache is row-major half precision, and the softmax writes the weights in half
     precision. First version 53 ms, barely better than before: every workgroup covered six
     heads and 32 dimensions, so the weights were read by eight workgroups each and were most
     of the traffic. Two heads and 64 dimensions per workgroup, and the workgroups of one
     page side by side in the dispatch: 21 ms. Loading the next step's tiles ahead, into a
     second set of registers, was slower each time it was tried.
   - How many queries a sub-batch takes follows the depth. The buffers hold the scores of 16
     queries at the full context; a batch that reaches position P needs rows of P, so n_ctx / P
     times as many fit, and near the start of a context all 128 queries go through in one
     step instead of eight (`sub_` and the indirect workgroup counts are filled in per batch,
     the recorded pass does not change). 1,092 to 1,112 tok/s at the start, 843 to 903 at
     22,000 tokens with a 65,536-token context.
   Now 947 tok/s over a 30,000-token prompt (921 before the last step). It costs memory: the
   scores and weights of 16 queries, 2.3 KiB per token of context, which takes the largest
   half-precision context from 122,465 to 118,306 tokens. The 8-bit cache keeps the old kernels.
12. **In waves of 64 some kernels did not always compute the same thing twice; in waves of 32
   they do. The cause was the card's undervolt.** Nothing in the engine is random, so the same prompt must give the same bits every
   time. It did not: separate runs of a 1,513-token prompt on the portable batched kernels
   differed in about one run in four, by about 1e-3 in the logits, and so did token-by-token
   runs now and then. `gfxi test-repeat` (the same prompt several times in one process, the
   linear-attention state and the logits compared bit for bit) shows a deviating run starting
   in one layer, with all earlier layers identical: sometimes every value of the layer slightly
   off (one wrong value upstream, spread by the normalisation), once one attention head.
   What it was not: the scalar loads of item 5 in the matrix kernels (their inputs read through
   vector loads instead, `VLOAD` in `matvec_q.comp`: same rate, and a token 7% slower); the
   way the delta-net state update is written (two versions, same rate); the undervolt going
   from 110 to 100 mV (no visible change).
   What it was: the wave size. RADV runs compute kernels in waves of 64 on this card unless
   asked otherwise. With every kernel asked for waves of 32, alternating with 64 in one session:
   | Path (1,513-token prompt) | Waves of 64 | Waves of 32 |
   |---|---|---|
   | Portable batched kernels | 12 of 39 runs deviated | 0 of 48 |
   | One token at a time | 2 of 15 | 0 of 12 |
   | Matrix instructions (their kernels ask for 32 themselves) | 0 of 48 | 0 of 12 |
   Family by family, with only that family in waves of 64: the batched portable matrix kernels
   deviate (5 of 24), the delta-net kernels deviate (3 of 15), the single-token matrix kernels
   do not (0 of 20), nor the attention kernels with one query (0 of 15), nor the norm and the
   sums (0 of 45). So everything now runs in waves of 32 except the single-token matrix
   kernels, which read memory 3 to 5% faster in 64 (`Device::pipeline`, `GpuModel::wave_single`;
   `GFX_WAVE=64` and `GFX_WAVE64=name,...` bring the old behaviour back for a test).
   Later the single-query attention kernels went back to waves of 64 as well (0 of 15 runs
   deviated with them there, and a token deep in a context is 0.5 ms faster).
   How far the cause was tracked, with a Mesa 26.3.1 built from source so that the compiler
   could be changed (the locally built, unchanged driver deviates like the installed one, 20 of
   48 runs):
   | Portable kernels in waves of 64, with | Deviating runs |
   |---|---|
   | nothing changed (all controls) | 55 of 144 |
   | `ACO_DEBUG=force-waitdeps`: a dependency wait before every instruction | 0 of 24 |
   | that wait for one dependency counter only, each of the seven in turn | 0 of 112 |
   | a wait instruction that waits for nothing, before every instruction | 0 of 16 |
   | a plain `s_nop` before every instruction | 0 of 16 |
   | the wait before vector (VALU) instructions only | 0 of 16 |
   | the wait before scalar-ALU instructions only | 10 of 16 |
   | before branches only / vector memory only / shared memory only | 6, 5, 4 of 16 |
   | before scalar memory loads only | 1 of 16 |
   | the card cold (44 C at the start) / hot (60 C) | 16 of 48 / 11 of 32 |
   So two vector instructions directly after one another are what goes wrong, sometimes, in
   waves of 64, and anything between them cures it; it is none of the dependency counters the
   compiler's hazard pass knows. One documented gap was tried and is not it: the pass forgets
   which scalar registers were read as a lane mask as soon as a vector instruction reads any
   other scalar register (LLVM dropped that rule for this hazard in llvm-project #138663);
   without the rule the generated code gains the missing waits and the runs deviate as before
   (13 of 24).
   That reads like a compiler fault, and a day went into treating it as one. It is not. A
   logic hazard between consecutive vector instructions is cured by spacing them, and so is an
   electrical margin, since a no-op before every vector instruction halves the vector unit's
   load; waves of 32 lower it too. The run that tells them apart is the control at stock
   voltage, and it took four minutes: **32 of 32 runs identical**, against 55 of 144 at 100 and
   110 mV of undervolt. Walked down from stock: 20, 40 and 50 mV none in 32 each, 60 mV none in
   128, 70 mV one in 24. The card now runs at 60 mV. The card miscomputes under back-to-back vector instructions in waves of
   64 because of the undervolt. That the rate was the same at 110 and 100 mV, and the same cold
   and hot, had argued against a margin; it only meant both settings were well past it. Games
   and llama.cpp had run on this tune for weeks without a fault.
   The lesson is the order of the tests: the one that changes a setting somebody else owns was
   left for last because it needed asking.
   The hangs do not follow from it. Two of the first four were in exactly this configuration
   (item 6), which made them look like the same fault, but a fifth came at 60 mV, in waves of
   32, nine seconds into the kernel benchmark that had run through two minutes before. What the
   hangs are (a voltage margin of another kind, the memory at 1,400 MHz, the driver or the
   card's firmware) is not known. What takes the machine down is: the driver's full reset of
   the card never returns, and 40 to 100 s later the processor's own watchdog fires for a core
   that has stopped (machine check `0xbea0000000000108` in the Execution Unit bank, read from
   the log at the next boot, three boots of three). That code is also what an unstable
   processor tune produces; here it comes after the GPU hang every time.
   The engine keeps waves of 32 regardless: it is no slower overall, and a card at the edge of
   its tune then computes correctly here.
   One more kind was seen once: a process whose five runs agreed with each other and not with
   the six other processes of the same test. Something loaded once per process was different,
   which points at the weights; the engine now has the card add up every weight buffer after
   loading and compares with the sums taken while uploading (0.6 s for 15 GB, `GFX_NO_VERIFY`
   skips it). It has not found a difference yet.
13. **The delta-net state update was one token's chain long.** With one lane per state column
   (128 registers, the key and query through scalar loads waited for in turn) a token took
   1.4 us in every layer, 9 ms of a 117 ms batch, on a card where most lanes were idle: there
   are 5,120 columns per layer. Two lanes per column, 64 elements each, that add their halves
   of the three sums once per token (`subgroupClusteredAdd`), with the key and query as vector
   loads issued 16 elements ahead: 1,112 to 1,128 tok/s. An intermediate version that only
   stopped holding the key between two passes changed nothing.
14. **Rows a whole number of pages apart evict one another.** Batches of 256 were slower per
   token than batches of 128 although the matrix kernel does the same work per token in both,
   and the profile put the whole difference on two matrices, the output projections of both
   kinds of layer: 4.2 times the time for twice the tokens. The kernel benchmark reproduced it
   without a model (`gfxi bench --shapes`, 10^12 multiply-adds per second, Q5_K, 5,120 rows):
   | Columns, tokens | split over 1 | 2 | 4 | 8 | 16 workgroups |
   |---|---|---|---|---|---|
   | 6,144, 128 tokens | 17.9 | 23.7 | 23.4 | 29.2 | 30.4 |
   | 6,144, 256 | 26.4 | 19.9 | **15.5** | 23.4 | 29.9 |
   | 17,408, 128 | 18.1 | 24.1 | 29.6 | 27.1 | 20.9 |
   | 17,408, 256 | 26.5 | 26.6 | 26.9 | 18.9 | 16.4 |
   | 6,144, 256, input rows 64 elements further apart | 27.1 | 31.1 | 35.0 | 34.5 | 33.8 |
   | 17,408, 256, the same | 26.7 | 31.1 | 34.5 | 35.4 | 36.3 |
   Varied one at a time: skipping the decode or the multiply kept the pattern, a different
   stride of the weights or of the output changed nothing, and any padding of the input rows
   from 8 elements up removed it. Every workgroup reads the same 64 columns of all its tokens,
   and the half-precision activations were stored as [token][column]: with 6,144 columns one
   token's row is 12,288 bytes after the last, exactly three pages, with 17,408 it is 8.5, and
   lines that far apart land in the same cache set. With 128 or 256 of them the workgroups
   that should share those lines from the cache fetch them again instead. Each token's row
   is now followed by 64 unused elements (`H_PAD` in `common.glsl`, `GpuModel::k_hpad`; the
   kernels that write those activations skip them and the matrix kernel is told the stride).
   The logits did not change by a bit. At stock settings: batches of 128 from 1,055 to 1,157
   tok/s (the feed-forward output matrix, a fifth of the time, ran 20% below what it could),
   batches of 256 from 965 to 1,219, and with them as the default and the columns split over
   960 waves instead of 1,280, 1,245. Batches of 384 and 512 reached 1,235 and 1,211 over
   3,072 tokens against 1,201 and need half as much scratch memory again, so 256 stays the
   most. It only matters where many workgroups share the data: the same padding for the
   queries of the attention kernel changed nothing 30,000 tokens deep (881 tok/s either way),
   nor did moving the planes of the key cache, which lie a context length apart and are read
   once (875); both were taken out.
15. **The card has about a hundred scalar registers, and the small-batch kernel wanted 128.**
   llama.cpp was ahead at batches of 2 to 8 tokens, which is what a lookup guess and the end of
   every prompt are: 157 tok/s against 127 at 4, 237 against 154 at 8 (it multiplies up to 8
   tokens in its single-token kernel). The portable batched kernel has one lane per row, so
   the inputs are the same for all lanes and arrive by scalar loads, 16 columns of one token
   per load, in scalar registers. The nibble formats decode a word into four columns of one
   block and four of the next, so 16 columns of two blocks were in use at a time, for four
   tokens: 128 values. The disassembly showed where they went: per 64 weights 256
   multiply-adds and, around them, 86 `v_readlane`, 69 `v_writelane` and 96 scalar moves,
   the compiler parking scalars in spare lanes of a vector register. That was why a tile of 8
   tokens had been slower than two of 4 when it was tried.
   The decoders of the batched build now collect the codes of 16 consecutive columns and hand
   them over together (`acc_mul16`), and those are multiplied for two tokens at a time: 32
   scalars in use, four sums that do not wait for each other. Any tile then fits, and the
   engine takes the smallest of 2, 4, 8 and 16 that holds the batch (before: always 4). Tiles
   of 8 and 16 also need more waves (1,280 instead of 320: a wave computes longer between its
   loads). Milliseconds per batch of a 27B model, card at stock:
   | Tokens | before | now | llama.cpp |
   |---|---|---|---|
   | 2 | 31.7 | 24.0 | 24.1 |
   | 4 | 31.3 | 26.2 | 25.4 |
   | 8 | 51.7 (two passes of 4) | 32.7 | 33.8 |
   | 11 | 63.8 | 49.1 | - |
   | 16 | 69.4 (matrix instructions) | 50.2 | 91.1 |
   | 24 | 72.6 (matrix instructions) | the same | 92.8 |
   The matrix-instruction kernels now start at 17 tokens instead of 12. What is left at 4
   tokens is the wave size: these kernels run in waves of 32 as protection for a card at the
   edge of its tune (item 12), and in waves of 64 the same batch takes 25.3 ms. Whether the
   new kernels are as sensitive as the old ones has not been measured on an undervolted card.
   (Item 23 found what the wave size was doing there, and gets it in waves of 32.)
   Two things follow from the cheaper small batches. A batch in the middle of a prompt no
   longer computes logits nobody reads (the output projection is a gigabyte, 1.4 ms: 24.9 ms
   for a batch of 4 instead of 26.2). And a lookup guess may be 16 tokens instead of 8, its
   length doubling from 4 while the guesses hold: the rewrite of a 70-line file went from 202
   to 251 tok/s (41 without lookup, the same bytes), a review that quotes from 49 to 50, and
   an essay with nothing to copy stayed at 43.4.
16. **Attention for one query reads its weights through the scalar path again.** The two
   portable attention kernels had been given vector loads for the query and for the weights
   (the same address in every lane, `volatile` to force it) after the scalar loads were blamed
   for wrong values and for hangs with batches of 64 queries; that was on the undervolted
   card, before item 12 found the undervolt. A vector load of one value occupies the memory
   path like any other, six of them per four positions in the value sum, next to the one
   load that fetches data. For a single query, where it never failed, the kernels
   (`attn_score1`, `attn_vsum1`) use the scalar path again: the query 16 dimensions of two
   heads at a time, as in item 15, and the value sum with 8 positions per step (16 with the
   8-bit cache) instead of 4, which pays only now. 30,000 positions of 16 layers, ms:
   | | value sum | scores | token |
   |---|---|---|---|
   | half-precision cache, before | 1.89 | 1.37 | 25.66 |
   | now | 1.45 (678 GB/s) | 1.36 | 25.15 |
   | 8-bit cache, before | 1.94 | 1.13 | 25.60 |
   | now | 0.96 | 0.64 | 24.22 |
   The 8-bit cache is now the faster one deep in a context, as half the bytes should be:
   41.3 tok/s at 30,000 against 39.8. The kernels for several queries are unchanged. Logits
   of a 1,513-token prompt, one token at a time: 3.4e-5 from the earlier build with the
   half-precision cache; 1.0e-3 with the 8-bit cache, which is also what two builds that
   differ only in the order of a sum give there (a value near a rounding boundary lands on
   the other side).
17. **The 8-bit cache got the matrix-instruction attention too, and is then the faster cache.**
   Its prompt batches had kept the one-position-per-lane kernels: 454 tok/s 30,000 tokens deep
   against 882 with the half-precision cache, 119 at 100,000. The half-precision kernels load
   their value tiles straight from the cache; 8-bit rows are bytes with a scale per 32
   dimensions, so the lanes multiply them out into half-precision tiles in shared memory first
   (`attn_score_w_kv8`, `attn_vsum_w_kv8`: for the scores as the half-precision kernel already
   relays its keys, for the value sum 16 positions of 64 dimensions per step, each lane 32
   dimensions of one position). That is more work per tile and half the bytes, and the bytes
   win. Prompt batches of 256, tok/s, card at stock:
   | Tokens deep | half-precision cache | 8-bit, before | 8-bit, now |
   |---|---|---|---|
   | 0 | 1,262 | 1,209 | 1,262 |
   | 30,000 | 882 | 454 | 946 |
   | 50,000 | 683 | 261 | 735 |
   | 100,000 | does not fit | 119 | 445 |
   | a 30,000-token prompt, average | 1,020 | - | 1,035 |
   The price is context: the scores and weights of 16 queries are 2.3 KiB per position next
   to the cache's 35, so the most that fits went from 232,448 to 218,112 tokens
   (`GFX_NO_ATTN_WMMA8=1` gives the old kernels and the old size). Logits of a 1,513-token
   prompt differ from the old kernels' by 1.7e-3 to 3.3e-3, the spread any two paths have with
   this cache (item 16), and by 3.3e-3 from the half-precision reference, as the old ones do
   (3.0e-3 to 3.6e-3).
18. **Loading was one thread walking the file the wrong way.** llama.cpp answered 4.2 s after
   its process started, this engine 7.9 s, the file being in the page cache for both. The
   weights are repacked on the way in (plane-major, see `pack.h`), and of 7.6 s the packing
   took 4.9, adding up the words for the on-card check 0.5, the copy into the staging buffer
   0.8 and the copy to the card 0.7 (`GFX_LOAD_TIMES=1`). The packing took one super-block
   and walked it down all rows of the matrix, which in the row-major file is a jump of 3 to
   12 KB per 176 bytes read: a page and a cache miss each time. On 16 threads that way still
   took 3.9 s, the memory being the limit and not the processor. In blocks of rows small
   enough to stay in the cache (512 KiB of source), on the threads: 1.6 s. Packed straight
   into the memory the card copies from, with the sum taken from the words as they are
   written (no second buffer, no pass to add up, no copy): 1.2 s, and 2.6 s for the load.
   The check on the card still passes, with sums that now come from the packing.
   Inkling's experts took the same route a little later: packed into the staging memory a
   whole tensor at a time (an upload per expert had been 6,144 submissions, 1.7 s). Process
   start to the end of a one-token reply: 4.75 s before, 3.2 s now, llama.cpp b12930 4.0 s.
19. **Inkling on the card: right at once, and slow in six small kernels.** The Inkling engine
   had only run on Mesa's CPU driver. On the card (`Inkling-2-Mini-UD-Q4_K_M`, both engines at
   stock settings, llama.cpp b12930 because the installed b11541 does not know the
   architecture) it generated 31.4 tok/s and took prompts at 343; llama.cpp 78.2 and 2,006.
   *Right:* `gfxi compare` passed, though with a logit error of 3e-2 on the default prompt
   where the CPU driver had given 7e-5. The reference now reports its narrowest expert
   choice: on that prompt one of the 8 experts was taken over the ninth by 4e-6 in the routing
   score, the card rounds the other way, and from there the two are different computations.
   On prompts whose narrowest choice is 3e-5 or more the error is 2e-4 to 4e-4, token by
   token, in batches of 2 and 4 and as one batch. (`--all-experts` uploads every expert
   instead of those the reference picked; with the 8-bit cache the first steps are at 3e-3
   and a choice flips soon after.)
   *Slow:* a token reads only 3.5 GB of this model (8 of 128 experts), 5 ms at the memory's
   rate, and it took 32. The time was in kernels that do almost nothing: the two message
   controllers of the looped layers (150 and 120 us per call, 96 calls each), the expert
   routing (123 us), three tiny products (43 us), the depth mixing (11 us, 120 calls) and the
   attention preparation (20 us). They had been written without a card to time them on, and
   all had the same faults:
   - *One lane walks a row alone.* A lane that reads its row element by element waits for
     memory at every step, about a microsecond each. The work is now spread over all 1,024
     lanes of a workgroup (a segment of the columns per lane) and joined through shared memory.
   - *Loops of unknown length.* The compiler unrolls a loop only if it knows how long it is;
     only then are its loads issued together and waited for once. The loops over memory now
     have an inner loop of 16 or 48 steps.
   - *Rows stored one after the other, one lane per row.* A load instruction then fetches
     from as many cache lines as the wave has lanes, and a single workgroup runs on one
     compute unit, which gets through one load instruction in about seven cycles. Storing
     the matrix as [column][row] fixed the lines and quadrupled the instructions (the
     controller: 59 us row-major, 82 us that way). As [four columns][row][4], four values per
     load and adjacent lanes on adjacent words: 25 us (`GpuModel::load_transposed`).
   - *Sums over a workgroup by one lane or by a tree.* Lane 0 adding up 128 or 256 values from
     shared memory, or a tree with a barrier per level (18 barriers in the mixing kernel),
     where `subgroupAdd` and one value per wave in shared memory do it with one barrier.
   | us per call | before | now |
   |---|---|---|
   | message controller (two kernels, now one) | 150 + 120 | 25 |
   | expert routing | 123 | 18 |
   | 24- and 32-row products | 43 | 3.9 |
   | depth mixing | 11 | 2.3 |
   | attention preparation | 20 | 10.8 |
   | softmax (shared with Qwen) | 9 | under 4 |
   Generation: 31.4, 45.8 (controllers and routing over all lanes), 55.4 (loops of known
   length), 59.9 (the small products), 68.6 (four columns per load), 74.6 (mixing), 77.2
   (softmax), 81.2 (preparation), and 88.0 tok/s once the two attention kernels of the window
   layers followed the same rules for a single query (scores: eight words of the key per
   step instead of one, 16.5 to 4.6 us; value sum: weights through the scalar path and eight
   positions per step, 19.8 to 10.7 us); llama.cpp 78.2 then, 78.9 measured next to the last. The softmax change also took Qwen
   from 880 to 896 tok/s for a batch 30,000 tokens deep. What a token costs now, 12.3 ms:
   the expert products 2.8 (bound by memory), the attention projections about 1.5, the
   controllers 1.2, and some 800 steps that each wait for the one before, about 4 us apiece
   before they do anything.
   Prompts are a different matter: 447 tok/s, see the next item.
20. **Inkling prompts: an expert's weights once for all the tokens that chose it.** A batch
   of 256 tokens ran its expert products one (token, expert) pair at a time, 2,048 products
   per layer and 430 of the batch's 590 ms. Now a kernel sorts the pairs by expert on the
   card (`ink_group`: every pair counts the pairs of its expert before it and so finds its
   place; the expert tiles are dispatched indirectly, their number being known only then),
   and the batched portable kernel multiplies one expert's weights into the 16 inputs of a
   tile (`xtile_*`, the `XTILE` build of `matvec_q.comp`; the activation is a kernel of its
   own between the two products). Tok/s for a 512-token prompt in batches of 256:
   | Step | tok/s |
   |---|---|
   | as it first ran | 343 |
   | the small kernels of item 19 | 447 |
   | the convolution: a token needs the three inputs before it and nothing else, so the tokens of a batch no longer wait for each other (a lane had waited for memory once per token: 44 ms of a batch in 192 calls) | 468 |
   | experts by tiles | 1,253 |
   | the matrix-instruction kernels for the attention matrices (the on-card check had only looked at the other model's matrices and enabled nothing) | 1,376 |
   | tiles of 8 and 4 for what an expert's tokens leave over after the tiles of 16 (a third of all places had been empty: 3,008 for 2,048 pairs, now 2,184), and a sort in which each expert's lane numbers its pairs in one walk instead of every pair counting those before it (173 us, now 93) | 1,462 |
   | the NVFP4 codes decoded four at a time by arithmetic instead of one by one through a 64-bit table shift | 1,518 |
   | the window layers' attention on the matrix instructions (the other model's batch kernels with the cache as a ring, `RING`, and a softmax of this model's own that adds the position bias and the sink, `ink_wsoft_h`) | 1,596 then, 1,546 in later runs (as was the step before it then: these two rows differ by 5% whenever they were measured together) |
   Both engines by batch size, logits after every batch, card at stock:
   | Batch | gfxi | llama.cpp b12930 |
   |---|---|---|
   | 4 | 221 | 188 |
   | 8 | 286 | 252 |
   | 64 | 1,016 | 899 |
   | 128 | 1,293 | 1,209 |
   | 256 | 1,546 | 1,576 (measured in turn with it; 1,593 an hour before) |
   | 512 | 1,546 | 2,006 |
   | 2,048 | not possible | 2,093 |
   | generation | 88.0 | 78.9 |
   Ahead up to batches of 128, 2% behind at 256, a quarter behind at 512. llama.cpp gets
   cheaper per token as the batch grows (about 43 ms per batch and 440 us per token); this
   engine costs about 630 us per token at any size, 380 of them in the expert products. Those
   are bound by their multiply-adds: the tiles of 16 alone are 815 us of a layer's two
   products and keep the whole card's vector units busy (1.4 * 10^13 multiply-adds per
   second, one instruction each), so neither a larger batch nor fewer trips to memory changes
   them (four tokens per round of scalar loads instead of two: no difference). What would: the
   matrix instructions for experts that many tokens chose. With this kernel's cost per pass
   they pay from about 40 tokens per expert, which a batch of 256 does not have (16 on
   average) and one of 2,048 would. (Built since, item 22: they pay from 16, and the 512 of the
   table above was two passes of 256.)
   Tried for the same reason, both slower than the plain multiply-adds: the expert products in
   integers, NVFP4 weights being small integers times a scale and the inputs given as 16-bit
   integers with a scale per row. The instruction for two products of 16-bit pairs does not
   exist on this generation of cards (the compiler writes two multiplies: 1,238 tok/s); the
   one for four products of bytes does, and with each input in two bytes a block of 16 is
   eight of them per token instead of sixteen multiply-adds, exact to the last bit (1,291).
   *Checking it.* With more than a few tokens some expert choice is always a near-tie (the
   narrowest of a 37-token prompt: 6e-6), so the logits of the batch paths, which begin at 17
   tokens, could not be compared with the reference's at all: 1e-2 to 7e-2, with or without a
   fault. `gfxi compare --follow` runs the device first and has the reference take the
   device's experts, token by token and cache slot by cache slot (the recorded pass copies
   them out; `InklingRef::force_experts`). Then: a 37-token prompt as one batch 8.8e-4 (7.8e-4
   with the old attention kernels), in batches of 8 3.7e-4; the default prompt, 3e-2 before,
   9.2e-4; about 400 tokens in batches of 256 1.3e-3 and of 64 8.7e-4; and the 8-bit cache,
   which had not been shown right beyond its first steps, 5.0e-3 and 8.2e-3.
   Tried and left off: splitting the columns of this model's attention projections over
   workgroups as the other model's are. Each product alone is twice as fast for it (42 us
   instead of 98 for a batch), but a layer's five run side by side as they are and the step
   that adds the parts up is one more that the next waits for: 1,413 against 1,430 tok/s
   (`GFX_INK_SEG=1`).
21. **Lookup decoding for Inkling, and what a mixture of experts does to "the same output".**
   Inkling took no guesses (`guess_max()` was 1 for it). It does now, up to 16 tokens as the
   other model: its pass can give the logits after every token, and a guess that turns out
   wrong is taken back cheaply. What a wrong guess leaves wrong in this model is little: the
   caches of the full layers only look back; a sliding-window cache is a ring, and the places
   the withdrawn tokens wrote belong to positions that lie further behind any later query than
   its window reaches, and are written again before they count as anything else. That leaves
   the four short convolutions per layer, whose histories have moved on past the tokens kept.
   The guess's pass keeps what the convolutions saw (`ink_conv`, flag 32), and a small kernel
   sets the histories to the inputs of the last three kept tokens (`ink_hist`). Before that a
   wrong guess meant the kept tokens' pass again: an essay lost 4% to it, now 1%.
   | 900 tokens, `gfxi run --chat` | without | with lookup |
   |---|---|---|
   | rewrite of a 70-line file with one name changed (the model reasons first, then copies) | 76.9 tok/s | 143.7, the same bytes (after the faster single-token kernels: 82.4 and 130.4, and no longer the same text) |
   | review that quotes from the file | 76.9 | 82.6, another text |
   | essay with nothing to copy | 79.1 | 78.2, another text |
   The two that differ are the point. With the other model a guess gives the logits of one
   token at a time to within rounding, and the same token is sampled. Here a batch of guessed
   tokens and a token alone go through different kernels, an expert chosen by a margin of
   1e-6 in one is not chosen in the other, and the logits then differ by percent: some token
   comes out differently, and from there the text is another one, as good as the first. The
   same is true of this model between any two batch sizes, here and in any engine.
   Checked with the reference following the device's experts and the prompt fed as guesses,
   every other one wrong at a varying place (`gfxi compare --follow --guess`): 2.6e-4, and
   4.8e-3 with the 8-bit cache. `gfxi test-guess`, which compares guesses with single tokens on
   the device, cannot pass for this model for the reason above (5.3e-3 where it allows 5e-3).
22. **Inkling prompts on the matrix instructions, in batches of 2,048.** Item 20 ended on
   an estimate: the matrix instructions would pay for an expert from about 40 of a batch's
   tokens. They pay from 16. And the batches of 512 of that item's table had never run: the
   guard that keeps a submission under two seconds (item 6) assumed the other model's 1.5 ms
   per token and cut every pass at 256. What changed, with a 5,318-token text in the default
   batch (tok/s; this file's first 17,000 bytes, `gfxi run -n 1`):
   | Step | 256 | 2,048 |
   |---|---|---|
   | as item 20 left it | 1,407 | (two passes of 256 per 512: 1,515) |
   | experts on the matrix instructions (`xw_*`, the `XW` build of the kernel of item 9: a workgroup has 32 rows of one expert and up to eight tiles of 16 of the pairs that chose it, so an expert is decoded once per 128 pairs instead of once per 16; the sort makes the groups and puts their places first; the inputs are copied to the places in half precision, `ink_gather`, because the instruction reads a tile's rows a fixed stride apart) and passes of up to 2,048 tokens (the sort takes 16,384 pairs: its lanes are [segment of the pairs][expert] and walk their segment twice, to count and to place; a pass of more than 128 tokens goes to the card as four submissions, `Program::split`) | 1,631 | 2,508 |
   | the window layers score and sum only the places a tile of 16 queries can attend to (the ring has room for a batch beside the window: 3,072 places for batches of 2,048, of which a tile needs 1,039) | 1,631 | 2,659 |
   | the layers that attend to everything on the matrix instructions too (the other model's score and value-sum kernels as they are, between them its softmax with this model's position bias and sink, `ink_soft_h`), and four times the score scratch (fewer sub-batches of queries: this attention is a chain of small steps that wait for one another) | 1,738 | 2,799 |
   | the window softmax walks the 1,088 positions around a query instead of the ring's 3,072 places with a division each (144 us per call, now 65), and the position-bias tables are a kernel of their own with a lane per distance and the heads' vectors through the scalar path (`ink_table`; in the prepare kernel, read from shared memory per product, they were most of 1.4 ms per layer) | | 3,092 |
   | what an expert's pairs leave over after its tiles of 16 rides along as one more, partly empty tile when its last group of eight has room (as tiles of 8 and 4 on the portable kernel they were 6% of the pairs and 8% of the time) | 1,879 | 3,243 |
   Both engines on text, tok/s (llama.cpp b12930 with `-b` and `-ub` at the batch size):
   | | gfxi | llama.cpp |
   |---|---|---|
   | 5,318 tokens, batches of 256 | 1,886 | 1,408 |
   | 512 | 2,428 | 1,783 |
   | 1,024 | 2,906 | 1,986 |
   | 2,048 (the default of both) | 3,243 | 2,003 |
   | 29,790 tokens (this file and a part of it again), default batch | 2,499 | 1,796 |
   The 29,790-token text was 1,553 tok/s before the layers that attend to everything had
   their batch attention on the matrix instructions: behind llama.cpp, and 14 ns per token and
   position, which is more than everything else in a token from 25,000 tokens on.
   2,048 is now what `run`, `chat` and `serve` take for an Inkling model if no batch is given
   (the other models keep 256). It costs 1% of the generation speed (86.8 against 87.7
   tok/s: the window layers' ring is 3,072 places instead of 1,280) and nothing at load.
   *What the benchmark's tokens hid.* `gfxi bench` and `llama-bench` feed pseudo-random
   tokens. For this model those choose their experts unlike text does (fewer, with more pairs
   each), and this engine's speed depends on that as llama.cpp's does not: 2,694 tok/s
   against 2,659 on text at 2,048 when first measured, but 2,114 against 1,636 at 256. The
   prompt speeds of items 19 and 20 are of benchmark tokens; on text the engine of item 20
   was at 1,407, not 1,546. llama.cpp is 2,093 on its benchmark and 2,014 on the text.
   *What the scale cost.* The leftover step raised the error of a 600-token prompt against
   the reference from 1.0e-3 to 3.6e-3, and that was not the step's fault: an expert's pairs
   are numbered in the order of the tokens, so what is left over are mostly the last tokens'
   pairs, the compared token's among them, and those had gone through the exact portable tiles
   until then. The error was the matrix-instruction path's own. An NVFP4 weight is a 4-bit
   code times a scale with a 3-bit mantissa: exact in half precision. The first version
   multiplied the expert's scale into the decoded weights, which rounds every one of them.
   Now the results are multiplied by it (a cooperative matrix times a scalar): the on-card
   check against the portable kernel went from 4.6e-4 to 3.5e-4, which is the inputs' rounding
   alone, and the 600-token prompt to 9.4e-4 with every pair on the matrix instructions.
   *Two processes on the card.* While this was measured a reference comparison ran past ten
   minutes in the background and a benchmark was started beside it: two processes with
   15 GiB each on 24 GB, submissions of more than two seconds, and the kernel reset the ring
   twice within a minute. Both resets succeeded and the machine stayed up, at stock settings
   (the five hangs of item 6 all ended in a reset that did not return).
   Where a pass of 2,048 benchmark tokens goes now (655 ms in separate submissions): the
   experts' products 225, 187 of them on the matrix instructions (3.1 * 10^13 multiply-adds
   per second, about what the other model's matrices reach), the attention matrices 78
   (3.4 * 10^13), the controllers 57, the window layers' attention 86, the full layers' 50,
   and the convolutions, routing, sorting, mixing, activation, tables and copies 150.
   Through the server the rewrite request of item 21 is 1,418 prompt tokens in 0.6 s and
   1,300 generated at 80 tok/s, 156 with lookup.
23. **Small batches again: what they wait for is load instructions.** llama.cpp's current
   build (b12930) was measured on both models at every batch size from 2 up, with the last
   token's logits after every batch as llama-bench computes them. It led in more rows than
   the one known: this model's prompts in batches of 4 (158 tok/s against 152) and, never
   measured before, of 3, 5 and 6 (still behind after the three steps below: 122.7 against
   121.1, 172.4 against 162.7, 194.1 against 193.4); Inkling's in batches of exactly 16 (366
   against 350) and of 5; and it was level at 2 (83.6 against 83.8). What changed, batches of 4 over 512 tokens:
   | Step | tok/s |
   |---|---|
   | as it was | 152.2 |
   | more workgroups per product: the columns split for 640 waves instead of 320, and for 2,000 instead of 1,024 with the formats that decode through a table (item 15 had found the same for tiles of 8 and 16; without the logits 148.6 to 161.4) | 152.5 |
   | the delta-net step adds up its two gates' partial results itself, the lanes of a wave sharing the parts, instead of two summing steps per layer before it: 97 fewer steps per pass | 154.8 |
   | two rows per lane | 160.4 |
   The second step is in a generated token too: there the kernel had walked the 160 parts of
   each gate one after the other, 8 us of its 19 in every layer, and generation went from 44.8
   to 45.6 tok/s.
   The third came from a measurement that was not supposed to matter any more: the same
   kernels in waves of 64 ran at 161.6 against 155.1. A wave of 64 has no two-at-a-time
   multiply-adds (the compiler pairs them only in waves of 32, and had paired 91 of this
   kernel's 150 slots for Q5_K and 26 of 229 for Q6_K), so it spends more arithmetic
   instructions per row and was still faster: the kernel does not wait for arithmetic. What
   a wave of 64 halves is the load instructions per row, and most of those are not weights
   but inputs: per 256 columns a wave issues 44 loads of weight words and, for four tokens,
   64 scalar loads of inputs, the same 64 however many rows it has. So a lane now has two
   adjacent rows, their words in one 8-byte load (`ROWS` in `matvec_q.comp`; Q4_K, Q5_K,
   Q6_K, Q8_0 and IQ4_XS, for matrices of 4,096 rows and more, since Inkling's 2,304-row
   matrices lost 2% by it): a wave of 32 issues the loads of a wave of 64 and keeps the
   paired multiply-adds. Four rows per lane were slower again (156.8: twice the registers in
   use), and so were two other ideas for the same wait: loading the next super-block's words
   before multiplying this one (136 against 164 without logits) and four tokens per round of
   scalar loads (142 against 144). One token gains nothing from two rows per lane: its
   kernels are in waves of 64 already and wait for the memory itself (22.28 against 21.87 ms
   per token).
   *Tiles of exactly the batch.* A batch of 3 ran on the kernel for 4 and one of 5 to 7 on
   the kernel for 8, multiplying for tokens that are not there. Every size from 2 to 8 now has
   its kernel (an odd one's last token goes alone): 3 tokens from 121.1 to 125.7 tok/s, 5 from
   162.7 to 188.4, 6 from 193.4 to 214.1, 7 from 223.7 to 232.4. The first version wrote the loop over a
   tile's token pairs as `t + 1 < T`, which the compiler does not unroll for an unsigned `t`:
   the sums then live in memory, and 8 tokens fell from 252 to 222 tok/s until the bound was
   written as a constant.
   *Inkling.* Its matrix-instruction path began at 17 tokens because the other model's does
   (a pass of those kernels over 27B weights costs 69 ms whatever it carries). For Inkling a
   pass costs 25 to 38 ms and pays from 8 tokens: 298 tok/s against 291 at 8, 324 against 241
   at 9, 423 against 350 at 16; below 8 the portable kernels with their exact tiles are
   ahead (5 tokens: 222 against 203). The comparison with the reference caught what this
   broke: a guess of 8 to 16 tokens now took the matrix instructions for the output
   projection too, whose half-precision inputs nobody had written (logits 0.9 off; one
   line).
   Both engines in turn, card at stock, tok/s over 512 tokens with logits after every batch
   (`gfxi bench --each-logits`, `llama-bench -p 512 -b N`):
   | Batch | gfxi | llama.cpp b12930 | Inkling: gfxi | llama.cpp b12930 |
   |---|---|---|---|---|
   | 2 | 87.7 | 83.7 | 131.4 | 123.2 |
   | 3 | 125.7 | 122.7 | 182.0 | 160.0 |
   | 4 | 159.9 | 158.2 | 225.2 | 188.8 |
   | 5 | 188.4 | 172.4 | 222.6 | 206.4 |
   | 6 | 214.1 | 194.1 | 247.4 | 222.7 |
   | 7 | 232.4 | 213.0 | 269.5 | 239.1 |
   | 8 | 252.5 | 229.7 | 298.2 | 251.8 |
   | 12 | 241.5 | 161.6 | 399.4 | 299.7 |
   | 16 | 316.4 | 212.1 | 423.0 | 366.1 |
   | 24 | 324.6 | 311.4 | 569 | 481 |
   | 32 | 427.6 | 405.7 | 672 | 594 |
   | 64 | 756.2 | 668.0 | 1,101 | 909 |
   | 128 | 1,170 | 909 | 1,666 | 1,191 |
   | 256 | 1,234 | 995 | 2,326 | 1,553 |
   | generation | 45.6 | 43.3 | 87.7 | 78.9 |
   (Inkling's are benchmark tokens for both engines, which item 22 shows to flatter this
   engine from 256 up; on text it is 1,886 against 1,408 there.) Neither engine is monotonic:
   llama.cpp drops from 230 at 8 to 123 at 9, this engine from 316 at 16 to 234 at 17, where
   the matrix instructions begin and a pass costs 73 ms whatever it carries (the portable
   kernels would give 199 at 17). The lookup rewrite of the table above went from 246 to 259
   tok/s by the way, the same bytes.
6. **One submission may not run for two seconds.** amdgpu's `lockup_timeout` resets the GPU
   after 2 s whatever the job is doing, so the benchmark's first version reset the card, and a
   batch of prompt tokens over a very long context could. `GpuModel::batch_limit` shrinks the
   batch as the context fills. `GFX_TRACE=1` names every dispatch before it runs, which is how the
   kernel in item 5 was found: the last name printed before the reset.
7. **The first measurement of anything is wrong.** The card raises its clocks under sustained
   load only, so a 10 ms measurement reads about half; and its 96 MB cache makes a repeated read of
   the same 100 MB look twice as fast as memory allows. The benchmark warms up and reads a
   different region every time.

## Build

Needs a C++20 compiler, CMake, the Vulkan headers and loader, and `glslangValidator`.

```sh
# Debian/Ubuntu: apt install build-essential cmake ninja-build libvulkan-dev glslang-tools
cmake -S . -B build -G Ninja
cmake --build build
```

(Arch: `pacman -S cmake ninja vulkan-headers glslang`.) At run time it needs a Vulkan 1.3 driver.
For the 7900 XTX that is Mesa's RADV; 26.3.1 is the version everything here was measured with.

## Use

```sh
build/gfxi devices                          # which device, and which hardware features are usable
build/gfxi plan  model.gguf --vram 24       # GPU memory needed and how much context fits
build/gfxi run   model.gguf --chat -p "Why is the sky blue?" -n 200
build/gfxi chat  model.gguf --kv8 --ctx max                 # interactive, context kept between turns (Qwen-style and Inkling models)
build/gfxi serve model.gguf --kv8 --ctx max                 # Messages API server, e.g. for Claude Code
build/gfxi run   model.gguf --chat -p @edit_request.txt -n 2000 --lookup 8   # guess from the context (the server does by default)
build/gfxi run   model.gguf --kv8 --ctx max -p @long_prompt.txt --save-state doc.ctx   # process once
build/gfxi run   model.gguf --kv8 --load-state doc.ctx --chat -p "Summarise it."         # reuse
build/gfxi bench                            # kernel throughput on random data, dispatch cost
build/gfxi bench model.gguf                 # prompt and generation tokens per second (--profile: time per kernel)
build/gfxi compare model.gguf               # GPU engine vs. CPU reference, logit by logit
build/gfxi test-matvec 12 model.gguf        # the matrix kernels of a weight format (12 = Q4_K) on the model's own weights
build/gfxi kernels matvec_q4_k --code       # the machine code the driver generated for a kernel
```

`run` defaults to greedy decoding; add `--temp 0.7 --top-k 20 --top-p 0.8` to sample.
`--device cpu` uses the slow scalar reference path. `GFX_DEVICE=<index|name>` picks a Vulkan device.

### Claude Code

`gfxi serve` makes the model available over the Anthropic Messages API, which is what Claude Code
speaks. Start the server, then start Claude Code with the settings the server prints:

```sh
build/gfxi serve Qwen3.8-27B-UD-Q4_K_S.gguf --kv8 --prompt-cache ~/.cache/gfxi   # listens on 127.0.0.1:8080

export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=local                       # any text, unless the server has --api-key
export ANTHROPIC_MODEL=Qwen3.8-27B-UD-Q4_K_S            # the name the server reports (--model-id)
export ANTHROPIC_DEFAULT_HAIKU_MODEL=$ANTHROPIC_MODEL   # background requests (titles, summaries)
export CLAUDE_CODE_SUBAGENT_MODEL=$ANTHROPIC_MODEL
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=229376            # printed by the server for its context size
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

The same variables can go in the `env` block of `~/.claude/settings.json`. Claude Code does not
know the model, so without `CLAUDE_CODE_MAX_CONTEXT_TOKENS` it assumes a window of a million
tokens; with it, it compacts the conversation before the server's context is full. Anthropic does
not support Claude Code with models other than Claude: expect it to work as well as the model
follows a long system prompt and calls tools reliably, which is the model's doing, not the server's.

What the server does with a request:

- **Formats it as the model was trained.** The system prompt, tool definitions, tool calls, tool
  results and reasoning are written in the model's own chat format (read from the template in the
  model file; ChatML with tool calls as `<function=...>` blocks, as Qwen 3.5 and later use, or as
  JSON, as Qwen 3 and Hermes-style models use). The reply is split back into `thinking`, `text`
  and `tool_use` blocks and streamed as it is generated. Text that comes from outside (file
  contents, tool results, the user's messages) is never read as markup: a file containing
  `<|im_end|>` cannot end a message.
- **Processes each token of a conversation once.** Claude Code resends the whole conversation with
  every request. The server keeps what it has processed on the GPU and only runs the new part: in
  the test run below, the second request of a tool loop reused 1,570 of 1,599 prompt tokens.
  `usage` reports reused tokens as `cache_read_input_tokens`.
- **Keeps several conversations at once.** The main conversation, background requests (titles,
  summaries) and subagents each keep their place; the context memory is handed out to them in
  pages of 1,024 tokens, and conversations with the same beginning (two subagents with the same
  instructions, a conversation and a side question about it) share the pages of that beginning.
  When the memory runs out, conversations idle for an hour go first, then the cheapest to redo.
- **Remembers the system prompt across restarts.** With `--prompt-cache DIR`, the processed
  context at the end of the tool list and at the end of the system prompt is written to a file
  the first time it is computed (if it took at least 512 tokens). A later request that begins the
  same way, after a restart or in a new session, starts from the file instead of processing
  Claude Code's whole prompt again. The eight most recently used files are kept; for Qwen 3.8 27B
  with the 8-bit cache a file is roughly 35 KiB per token plus 150 MiB.
- **Keeps reasoning in the conversation.** Earlier reasoning stays in the prompt (as Qwen 3.8's
  template does by default), so the conversation only ever grows at its end. `--drop-thinking`
  follows templates that drop it instead, at the cost of reprocessing each turn.

Options: `--think auto|on|off` (default: reason when the request enables thinking, which Claude
Code does), `--effort low|medium|high` (overrides the request; Qwen 3.8's template has effort
levels), `--temp/--top-k/--top-p` (defaults 0.6 / 20 / 0.95; the request's own sampling settings
are ignored unless `--client-sampling`), `--host`, `--port`, `--api-key`, `--model-id`,
`--conversations N`, `--checkpoints N`, `--prompt-cache DIR`, `--log-prompts`, `--dump-requests DIR`.

Limits to know about:

- One request generates at a time; others wait their turn (they are kept alive with pings).
- Claude Code gives up on a request that has produced nothing after ten minutes (`API_TIMEOUT_MS`)
  and sends it again. The server keeps what it had processed, so the retry continues from there
  (seen in the test run on the CPU driver, where the first prompt took twenty minutes).
- The context is shared by all conversations the server keeps, which is why the window given to
  Claude Code above is smaller than the server's context.
- Qwen 3.5 and later mix attention with linear-attention layers, whose state cannot be rewound.
  The server keeps copies of that state at useful points (the end of the tool list, the end of the
  system prompt, the end of each request); a request that diverges from a conversation elsewhere
  reprocesses from the nearest earlier copy. For Qwen 3.8 27B a copy is about 150 MiB of main
  memory, and up to 8 conversations x 5 copies are kept (`--conversations`, `--checkpoints`).
- Not implemented: images and documents (replaced by a placeholder), structured-output schemas
  (not enforced), server-side tools such as web search (ignored), and `tool_choice` beyond forcing
  a call.

### Getting the most context out of 24 GB

Three things decide how much context fits: how much memory the weights take, how many bytes each
token of context costs, and how much the desktop is already using.

- `--kv8` stores the attention cache in 8 bits instead of 16: 34.1 KiB per token instead of 64.1 KiB
  for Qwen 3.8 27B. It costs some accuracy (see Verification).
- `--ctx max` sizes the context from the GPU memory that is actually free after the weights are
  loaded, minus `--reserve` (default 0.25 GiB). Close browsers and other GPU-heavy programs first.
- Pick the quantisation with `gfxi plan`. For Qwen 3.8 27B, with 1.5 GiB assumed for the desktop
  (computed from the files' tensor lists, not measured):

| File | Weights on GPU | Context, half-precision cache | Context, 8-bit cache |
|---|---|---|---|
| `UD-Q4_K_XL` (loaded on the card: 15.38 GiB; 0.75 GiB left for the desktop) | 15.38 GiB | 118,306 (118,784 measured with batches of 256) | 230,524 (measured: 218,112 since the 8-bit cache has matrix-instruction attention, whose scores for 16 queries take 2.3 KiB per position; 232,448 with `GFX_NO_ATTN_WMMA8=1`) |
| `UD-Q4_K_M` | 14.44 GiB | about 122,600 | 238,521 |
| `UD-Q4_K_S` | 13.49 GiB | about 137,600 | 262,144 (the model's trained limit) |
| `UD-IQ4_XS` | 12.66 GiB | 156,022 | 262,144 |
| `UD-Q3_K_XL` | 11.79 GiB | 170,290 | 262,144 |

So `UD-Q4_K_S` with `--kv8` reaches the model's full 262,144 tokens on a card that also drives a
desktop. Going past 262,144 would need YaRN position scaling, which is not implemented.

Inkling 2 Mini (`UD-Q4_K_M`, 15.0 GiB of weights on the GPU) keeps a context-length cache in only
8 of its 48 cache slots; the other 40 keep a 1,024-token sliding window. Its cache therefore costs
32.0 KiB per token at half precision and 17.0 KiB at 8 bits, and with the same 1.5 GiB left for
the desktop `gfxi plan` gives **228,607 tokens (half precision) or 435,120 tokens (8-bit)**.

Two things to know before relying on a very long context:

- **Filling it takes a while.** At about 700 tok/s a 100,000-token prompt is two and a half
  minutes. Save a long prompt once with `--save-state` and reuse it.
- **Generation slows down as the context fills**, because the whole cache is read for every token:
  measured with `UD-Q4_K_XL`, 47 tok/s at the start, 36 at 100,000 tokens and 30 at 200,000 with
  the 8-bit cache (see Measured).

## Design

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
  weights, so scoring is the same kernel shape with one lane per cached position, and all query
  heads that share a key head are scored in one pass. Value sums run over 1024-position segments
  in parallel. Dispatch sizes follow the filled context through indirect dispatch. The kernels
  that loop over positions issue the loads of several positions together, and read data that an
  earlier kernel wrote with vector loads only (see Measured, item 5).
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

## Verification

What was checked, and how:

| Check | Against | Result |
|---|---|---|
| Weight decoders, 18 quantised formats (all but MXFP4) plus F16 and F32 | `gguf` Python package | Bit-identical |
| Tokenizer, 5 model families, 442 strings each | Hugging Face `tokenizers` | Identical |
| Quantised matvec kernels (IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, Q3_K, NVFP4) on weights sampled from the real Qwen 3.8 and Inkling files | Scalar decoder | Relative error about 1e-7 |
| GPU engine end to end, 12 model files across 4 architectures | CPU reference | Relative logit error under 2.5e-3, same top token |
| Long context: a 1,251-token prompt, and a start at position 120,000 over an empty cache | CPU reference | Same top token; relative error 7e-4 (half precision), 6e-3 to 2e-2 (8-bit) |
| Restored context | Uninterrupted run | Bit-identical logits |
| Batched prompts (batch sizes 1, 5, 7, 32; forced query sub-batches), all 12 model files | CPU reference | Same results as token-by-token |
| Batched and emulated matrix-path kernels, all 14 native formats, on real weight samples | Scalar decoder | Relative error about 3e-7 (batched) and 3e-4 (half-precision matrix path) |
| 8-bit cache | CPU reference | Relative logit error 0.4-0.9% on Qwen 3.5 0.8B; 1-2% on a 135M Llama-style model |
| Every kernel compiles for the 7900 XTX, including the matrix-instruction and Inkling ones | RADV 25.2.8 as Navi 31 (no hardware) | All 148 compile, none spills vector registers; the 4-token batched kernels of seven formats spill 27-38 scalar registers, their 2-token variants (`GFX_TILE=2`) none; the matrix kernels contain `v_wmma_f32_16x16x16_f16` |
| Paged cache with small pages handed out in reverse order, half-precision and 8-bit | CPU reference | Same errors as unpaged |
| Conversation cache: continuing, branching, returning, same prompt again, eviction (Qwen 3.5 with both cache types, Qwen 3) | Processing the same prompt from scratch | Bit-identical logits |
| Prompt formatting: 86 prompts with system text, tools, calls, results, reasoning and effort levels, on the templates of Qwen 3.8, 3.5, 3, 2.5 and SmolLM2 | The model's own template, run with jinja2 | Byte-identical |
| Reply parser: 14 replies, each fed in pieces of 1, 2, 3, 7, 64 bytes and whole | Expected blocks; events add up to the blocks; parsed and written back gives the original text | All pass |
| Server protocol: streaming, forced tool call, tool result, reuse across turns and across a side request, cancel, stop sequence, errors | Official `anthropic` Python SDK 2.14 as the client | All pass; a follow-up turn reused 432 of 432 earlier tokens |
| Inkling 2 Mini, CPU reference | The text it writes | Coherent reasoning and a correct answer ("Capital of France is Paris ... `s[::-1]`") |
| Inkling 2 Mini, GPU engine: token by token, prompts in batches of 8, 8-bit cache, and a start at position 9,000 (ring wrap-around, distances past the bias table, position scaling) | Its CPU reference | Relative logit error 7e-5 (half precision), 4e-4 at position 9,000, about 2e-2 (8-bit; 6e-2 at position 9,000 over the all-zero cache of that test); same top token throughout |
| Conversation cache with the Inkling engine: continuing, a side request branching off, returning, a second conversation with the same beginning | Processing the same tokens from scratch | Bit-identical logits |
| Inkling prompt formatting (32 prompts) and reply parsing (6 cases at every piece size) | Its own template run with jinja2; expected blocks | Byte-identical; all pass |
| Prompt store: a request, a server restart, the same request and a different one | The first run | The restart begins from the stored prefix (415 of 430 tokens), gives the same answer, and the next question reuses it too |
| Claude Code itself: CLI 2.1.332 with its default system prompt and 13 tools (12,453 prompt tokens), asked to read a file and report a value from it; Qwen 3.5 0.8B on the CPU driver | The right answer | Called its Read tool, then answered correctly; the second request reused 12,558 of 12,587 prompt tokens |

The rows above are from the development container (Mesa's CPU driver, small models). On the
7900 XTX, with Qwen 3.8 27B `UD-Q4_K_XL`:

| Check | Against | Result |
|---|---|---|
| GPU engine end to end: a 19-token prompt as one batch (matrix instructions, column segments), then 8 tokens one at a time; also with the prompt in batches of 4 (portable kernels, column segments) | CPU reference | Relative logit error at most 4.3e-4 (half-precision cache), 3.0e-3 (8-bit cache) and 2.1e-4 (batches of 4); same top token in every step |
| Matrix kernels of the file's eight formats (Q4_K, Q5_K, Q6_K, Q8_0, Q3_K, IQ4_XS, IQ4_NL, IQ3_S), on its own weights, 168 input vectors: one vector, batched, matrix path emulated and on the matrix instructions, each also with column segments (nine checks per format) | Scalar decoder | Relative error 2e-7 to 4e-7; 2.8e-4 on the half-precision matrix path |
| A 1,513-token prompt in batches of 128, twice, and against batches of 1, 4, 8, 16 and the portable kernels | Itself and each other | Bit-identical run to run (checked before the last kernel changes); 1e-4 between the single-precision paths, 5e-4 to 8e-4 between those and the half-precision matrix path; same top token |
| Same prompt, batch sizes 1, 32, 64, 128, and old against new kernels | Each other | 4e-6 between the token-by-token paths; 3e-4 between batched ones (half-precision inputs) |
| Determinism: a 7,063-token prompt twice or more, both cache types; 300 generated tokens twice, both cache types | Itself | Bit-identical logits (after the fix in Measured, item 5; before it, half-precision runs differed by 6e-4) |
| 8-bit against half-precision cache after 7,063 tokens | Each other | 0.5% relative logit difference, same top token |
| Stress: 9 runs of 65 batches of 64 tokens, then 3 more (with 64 tokens per pass, before the kernel went to 128) | No GPU reset | None (6 of 6 runs reset before the fix) |
| The 7,063-token prompt with 128 tokens per pass: batches of 128 twice and of 32 once (half-precision cache), batches of 128 (8-bit cache), batches of 32 (8-bit cache) | No GPU reset | Four runs completed, their logits were lost; the fifth hung the GPU and the machine rebooted (Measured, item 6) |
| Guessed tokens (`gfxi test-guess`): 40 tokens in 13 groups of 2 to 8, six of them with a wrong guess at varying places | One token at a time | Relative logit error at most 2.1e-5 (9.5e-4 with the 8-bit cache); kept counts and sequence lengths as expected |
| Lookup decoding: five prompts with `gfxi run` (two file rewrites, a review, a tutorial, prose), windows 2, 3, 4, 6 and 8, at temperature 0; two of them at temperature 0.6 with a fixed seed; through the server an edit and a second turn that carries the first reply | The same without lookup | Byte-identical text in every case; the second turn reused 1,690 of 1,724 prompt tokens |
| Claude Code 2.1 (headless, built-in tools only) against `gfxi serve` with a 65,536-token context: add a method to a header and write a notes file, once with lookup and once without | The files it left | Correct edit and file both times; three and four requests, 55 to 58 s, no GPU reset. 22,290 prompt tokens in 32 s, later requests reused all but the new tokens. Generation 25,000 tokens deep: 41.5 tok/s plain; with lookup 44.4, 58.2 (the request that made the edit) and 42.6 |
| Attention on the matrix instructions (batches, half-precision cache): the 19-token comparison against the CPU reference again; a 17,524-token prompt against the old attention kernels, and twice | CPU reference; the old kernels; itself | 4.8e-4 against the reference, same top tokens; 7.2e-4 against the old kernels (two batch sizes of the old kernels differ by 5.2e-4); bit-identical run to run there, and see Measured, item 12 |
| The build with depth-dependent attention sub-batches and the two-lane delta-net update, at 100 mV: the comparisons against the CPU reference, the nine kernel checks of all eight formats, the guess test with both caches, and six in-process repeats of a 1,513-token prompt | As in the rows above | 5.1e-4 and 2.2e-4 against the reference, same top tokens; all kernel checks pass; guess test 3.5e-5 (1.0e-3 with the 8-bit cache); repeats bit-identical |
| The build with padded activation rows, batches of 256 by default and 960 waves, at stock settings: the comparisons against the CPU reference (default, batches of 4, 8-bit cache), the guess test (both caches), the nine kernel checks for all eight weight formats, repeat runs (default, batches of 128, 8 and 1) and a 1,513-token prompt in batches of 256, 128 and 48 against the batch-of-1 logits of the day before | CPU reference, itself, and the earlier build | All pass: 6.1e-4, 2.2e-4, 3.0e-3; 1.9e-5 and 1.0e-3; 72 of 72; 38 runs bit-identical; 8.5e-4 to 9.5e-4 with the same top token. With only the padding changed the logits were bit-identical to the build before it |
| The build with the 16-column portable batched kernels (tiles of 2, 4, 8 and 16 tokens) and the matrix instructions from 17 tokens, at stock settings: the comparisons against the CPU reference (default, batches of 4, 8 and 16, 8-bit cache), the guess test (both caches), the nine kernel checks for all eight weight formats, repeat runs (default, batches of 128, 16, 8, 4 and 1) and a 1,513-token prompt in batches of 256, 16, 8 and 4 against the batch-of-1 logits of the day before | CPU reference, itself, and the earlier build | All pass: 6.2e-4, 2.1e-4, 2.2e-4, 2.2e-4, 3.0e-3; 3.6e-5 and 1.1e-3; 72 of 72; 52 runs bit-identical; 8.5e-4 for 256 and 3e-5 to 4e-5 for the small batches, same top token |
| The same with logits only after the last batch of a prompt and guesses of up to 16 tokens: CPU reference (default, batches of 4, 8, 256, 8-bit cache), the guess test (both caches), repeat runs (default, batches of 8), a 1,513-token prompt in batches of 256 and 8, and one rewrite, one review and one essay with and without lookup | CPU reference, itself, the build before, and the output without lookup | All pass; 11 runs bit-identical; logits bit-identical to the build before; the three texts byte-identical with and without lookup, also through the server |
| The single-query attention kernels with scalar loads: CPU reference (both caches), a 1,513-token prompt one token at a time against the earlier logits (both caches), repeat runs (default, one token at a time with both caches), the guess test (both caches), the rewrite with lookup | CPU reference, itself, the build before | All pass: 6.1e-4 and 2.9e-3; 3.4e-5 and 1.0e-3 (see Measured, item 16); 14 runs bit-identical; 3.4e-5 and 9.3e-4; the same bytes |
| Matrix-instruction attention for the 8-bit cache: CPU reference, a 1,513-token prompt in batches of 256 and 128 against the old kernels and the half-precision reference, repeat runs (default and batches of 64), the guess test | CPU reference, the old kernels, itself | Pass (2.9e-3, as the old kernels); 1.7e-3 to 3.3e-3 (see Measured, item 17); 11 runs bit-identical; 9.3e-4 |
| The whole evening's build (items 14 to 17) once more, at stock settings: CPU reference (default, batches of 4, 8, 16, 8-bit cache), guess test (both caches), 72 kernel checks, repeat runs (default, batches of 128, 16, 8, 4, 1, 8-bit cache in batches and one token at a time), a 1,513-token prompt in batches of 256, 16, 8, 4, the rewrite with and without lookup | CPU reference, itself, earlier logits | All pass; 59 runs bit-identical; 8.5e-4 and 3e-5 to 4e-5; the same bytes at 43.0 and 251 tok/s |
| The threaded load that packs into the staging memory: the on-card check of every weight buffer against the sums taken while packing, CPU reference (both caches), repeat runs | What was sent, CPU reference, itself | No buffer differs; 6.1e-4 and 2.9e-3; 6 runs bit-identical with the same checksum as before |
| Inkling 2 Mini on the card (`UD-Q4_K_M`), after the rewrite of its small kernels: CPU reference on two prompts without a near-tie in the expert choice, one token at a time, in batches of 4 and as one batch; repeat runs (one token at a time, one batch of 256); a chat prompt | CPU reference, itself, the text | 2.3e-4 to 4.5e-4, same top token in all 9 steps; 6 runs bit-identical; coherent reasoning at 80 tok/s. The 8-bit cache starts at 3e-3 and then diverges through expert choices (6.6e-2 after 9 steps, one top token different): not shown to be right beyond its first steps |
| Inkling with experts by tiles, the parallel convolution and matrix-instruction attention matrices: CPU reference on prompts without a near-tie, as one batch (matrix instructions from 17 tokens) and in batches of 2, 4 and 16; repeat runs (one batch of 256, batches of 64, one token at a time) | CPU reference, itself | 3.8e-4 to 4.4e-4, same top token in all steps; 9 runs bit-identical |
| Inkling with tiles of 16, 8 and 4, the arithmetic NVFP4 decode and the window layers' attention on the matrix instructions, the reference following the device's experts (`gfxi compare --follow`): a 37-token prompt as one batch and in batches of 8, the default prompt, about 400 tokens in batches of 256 and of 64, each also with the 8-bit cache where given | CPU reference | 8.8e-4 and 3.7e-4; 9.2e-4; 1.3e-3 and 8.7e-4; 8-bit cache 5.0e-3 (37 tokens, both batch sizes) and 8.2e-3 (400 tokens); same top token in every step |
| Qwen again after the night's changes to shared kernels (softmax reductions, ring variants of the batch attention kernels, threaded load): the whole suite | CPU reference, itself, earlier logits | All pass: CPU reference 5.4e-4 (default), 2.2e-4 (batches of 4, 8, 16), 3.0e-3 (8-bit cache); guess test 6.2e-5 and 8.9e-4; 72 of 72 kernel checks; 59 runs bit-identical; 1,513-token logits 8.5e-4 (256) and 6e-5 to 1.1e-4 (16, 8, 4); the rewrite the same bytes at 43 and 246 tok/s |
| Inkling's guesses (`gfxi compare --follow --guess`: a 36-token prompt as guesses of 2 to 16 tokens, every other one wrong at a varying place, then two single tokens), with the cheap take-back, both caches; Qwen's guess test and rewrite again, the code being shared | CPU reference following the device's experts; one token at a time; the output without lookup | 2.6e-4 and 4.8e-3 (8-bit), the number of kept tokens right in every group; Qwen 6.2e-5 and 8.9e-4, the rewrite the same bytes at 248 tok/s |
| Both models with the build of 2026-12-03 00:00 (after the faster single-query window attention), card at stock. Inkling, the reference following the device's experts: default prompt as one batch, one token at a time and in batches of 4; 37 tokens as one batch, in batches of 8 and 16, and as guesses; about 400 tokens in batches of 256 and 64; with the 8-bit cache one token at a time, 37 tokens as one batch and as guesses, about 400 tokens; repeat runs in four modes. Qwen: the whole suite | CPU reference, itself, earlier logits | Inkling: 9.3e-4, 4.7e-4, 4.8e-4; 8.5e-4, 3.7e-4, 3.7e-4, 2.8e-4; 1.2e-3, 7.0e-4; 8-bit 5.2e-3, 5.0e-3, 4.8e-3, 8.2e-3; same top token in every step; 12 runs bit-identical. Qwen: all pass (5.4e-4, 2.2e-4 in batches of 4, 8, 16, 3.0e-3 with the 8-bit cache; 72 of 72 kernel checks; 59 runs bit-identical; the rewrite the same bytes at 43 and 246 tok/s) |
| Both models with the build of 2026-12-03 03:23 (Measured, item 22), card at stock. Inkling, the reference following the device's experts: the checks of the row above; about 600 tokens in one pass (batch capacity 2,048 and 1,024), in batches of 512 and 128, with the 8-bit cache, with experts on the matrix instructions from one tile of 16, with none there, with the position tables in the prepare kernel, without matrix instructions at all; 37 tokens at capacity 32; the 600 tokens 3,000 deep (also 8-bit cache, 8 MiB of score scratch, portable attention); guesses at capacity 2,048; repeat runs in ten modes, among them a 5,318-token and a 29,790-token text. Qwen: the whole suite | CPU reference, itself, earlier logits | Inkling: 9.4e-4, 4.7e-4, 4.1e-4; 8.6e-4, 3.9e-4, 3.9e-4, 2.7e-4; 9.1e-4, 6.7e-4; 8-bit 5.2e-3, 4.3e-3, 4.1e-3, 6.1e-3; 600 tokens 9.4e-4, 9.4e-4, 1.4e-3, 8.9e-4, 8-bit 7.3e-3, 8.3e-4, 1.1e-3, 1.3e-3, 3.7e-4; 5.6e-4; 3,000 deep 1.0e-3, 8-bit 1.0e-2, 1.0e-3, 8.2e-4; 2.7e-4; same top token in every step; 29 runs bit-identical. Qwen: all pass (5.4e-4, 2.2e-4, 2.1e-4, 2.1e-4, 3.0e-3 with the 8-bit cache; 72 of 72 kernel checks; 59 runs bit-identical; the rewrite the same bytes at 43 and 246 tok/s) |
| Both models after item 23 (2026-12-03 07:00: more column segments, the gates summed in the delta-net step, two rows per lane, a tile kernel for every batch size from 2 to 8, Inkling's matrix instructions from 8 tokens), card at stock. Qwen: the whole suite, the reference in batches of 2, 3, 5, 6 and 7, repeat runs in batches of 3, 5 and 7, the guess test (on the build of 06:34, before the last change, which moved only Inkling's threshold). Inkling, the reference following the device's experts: default prompt; 37 tokens in batches of 3, 5, 6, 7, 8 and 16 and as guesses; with the 8-bit cache as guesses and in batches of 5 and 8; repeat runs in batches of 5, 7 and 8; the lookup rewrite | CPU reference, itself, earlier logits | Qwen: all pass (6.3e-4, 2.2e-4 at every batch size, 2.9e-3 with the 8-bit cache; 72 of 72 kernel checks; 83 runs bit-identical; guesses 2.8e-5; the rewrite the same bytes at 44 and 259 tok/s). Inkling: 9.4e-4; 3.9e-4 in batches of 3 to 7, 6.2e-4, 6.6e-4, guesses 5.9e-4; 8-bit 4.2e-3, 5.4e-3, 6.4e-3; 24 runs bit-identical; the rewrite the same bytes at 81 and 149 tok/s |
| Separate runs of the same 1,513-token prompt, logits compared bit for bit | Each other | Default path 48 of 48 identical; portable batched kernels 13 of 16 and 8 of 10 (Measured, item 12) |
| Text: a chat prompt | Reading it | Correct, coherent answer; 45 tok/s |
| Server: two requests through the Messages API with curl | The answers | Correct; 45.8 tok/s; the second request reused the shared system prompt |

Not checked:

- **Lookup decoding in longer use.** One short Claude Code session is all (below): three
  requests, 25,000 tokens deep. Not checked: long sessions, large files, 100,000 tokens.
- **What hangs the card** (items 6 and 12): five times in two days of load, the last at an
  undervolt that computes correctly. Not tried: a day of the same load at stock settings.
- **The engine at stock voltage beyond one test.** The wave-64 control ran there (item 12);
  speeds and everything else were measured on the undervolted card.
- **The 8-bit cache in long use.** It has run the benchmarks, a 1,513-token prompt, a
  30,000-token benchmark prompt and the guess test, not a real long conversation.

- **Long contexts against the reference.** The CPU reference needs about 25 s per token for this
  model, so the comparison above is 22 tokens long. Beyond that there is determinism, agreement
  between batch sizes and cache types, and the text; the depth benchmarks run over an all-zero
  cache. A 100,000-token document has not been processed.
- **The test suite on the card.** `tests/run_tests.sh` needs the small test models and Python
  packages that are not on the workstation yet. What ran here is listed above; the conversation
  cache test, the server test with the SDK, and the chat-format tests did not.
- **Claude Code against the 27B model beyond one small task.** See the table above.
- **Agreement with llama.cpp** beyond speed: its logits were not compared.
- **Inkling 2 Mini beyond 3,600 tokens against its reference.** The comparisons on the card go
  3,000 tokens deep (the reference is a CPU, and slow); the 29,790-token text was only run
  twice for the same logits, with the half-precision cache. Its matrix products are not
  split into column segments.
- **Other formats on the card.** IQ3_XXS, the IQ2 family, Q4_0 and NVFP4 have no tensor in this
  file; their kernels compile for the card and were tested on the CPU driver, with code that has
  since been restructured (the format code now emits one quarter of a super-block at a time).
- **Why scalar loads misbehave** (Measured, item 5), and so whether the matrix kernels' scalar
  loads of their input vector are safe in every situation. They were bit-identical and matched
  the reference wherever tested.
- **Other models on the card.** Everything measured is Qwen 3.8 27B.

Run the suite with `tests/run_tests.sh <models-dir> [python]`.

## Next

1. On the tune the card will keep: the speeds again (it clocks differently), a long session,
   and the wave-64 probe of item 12 on the multi-query attention kernels of item 16, which
   are faster in waves of 64 or with scalar loads and are held back as protection (the
   portable batched kernels of item 15 got what waves of 64 gave them in waves of 32, item 23).
2. What hangs the card (items 6 and 12): the result of a day at stock settings, then the tune
   back one setting at a time.
3. Prompts deep in a context with the half-precision cache: 30,000 tokens deep attention is 402
   of 1,134 us per token (value sum 181, scores 144, softmax 60) and the 8-bit cache is now
   ahead of it. Both kernels read their cache once per 16 queries; 32 queries per workgroup
   would halve that.
4. Prompts beyond 128 tokens per pass. Registers cap one wave at 128 tokens and the kernel is at
   57% of the instruction's ceiling. Untried: 16 rows per wave with 256 tokens (same registers,
   twice the input-tile loads), loading the next step's input tiles while the current one
   multiplies, and the delta-net step (46 of 831 us per token: its 256 key and query values per
   token arrive through 16 scalar loads that it waits for in turn).
5. Batches of 17 to 64 tokens: a pass of the matrix kernel costs about 70 ms whatever it
   carries (decode 0.18 and the first tile 0.28 of 0.47 ms per pass over a wide matrix).
6. Small batches (item 23): two rows per lane are unwritten for Q3_K, IQ4_NL and IQ3_S; the attention layers still sum their three products' parts in
   steps of their own (48 per pass); a batch of 17 to 20 tokens is slower per token than one
   of 16.
7. Generation at the start: the matrix products take about 20 of the 21.9 ms at stock clocks. Left to
   try are the table formats (IQ4_XS: 3.1 GB of this file) and fewer dependent steps
   (Measured, item 7).
8. `gfxi chat` with lookup; longer Claude Code sessions; the test suite on the card (small
   models, Python packages); a real 100,000-token context.
9. Inkling prompts (3,243 tok/s on text, llama.cpp 2,003): the controllers are one workgroup
   per token and layer and 9% of a pass of 2,048 (a batch of them is a matrix product too);
   sorting, routing, convolutions, mixing and activation are 14% together; the 8-bit cache's
   window attention is still on the portable kernels (a 29,790-token text at 1,792 tok/s
   against 2,499). Inkling generation: the windowed attention is four kernels in a row
   (score, softmax, value sum, combine) for 1,024 positions, and with the default batch
   capacity of 2,048 they walk a ring of 3,072 places (1% of a token).

## Layout

```
src/core/     GGUF reader, weight decoders, tokenizer, model descriptions, CPU references (ref.cpp, inkling.cpp), sampler
src/vk/       Vulkan device, memory, pipelines, recorded programs
src/engine/   GPU weight layouts, the GPU engine, the conversation cache
src/shaders/  compute kernels (GLSL)
src/server/   Messages API server: prompt formatting, reply parsing, HTTP
src/tools/    gfxi command line
tests/        decoder, tokenizer, chat-format, server and end-to-end tests
```

`src/core/iq3s_grid.inc` is the IQ3_S codebook, a constant of that GGUF format, with values taken
from ggml (MIT licence).
