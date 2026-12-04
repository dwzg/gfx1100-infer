# Verification

## In the development container

Mesa's CPU driver and small models. What was checked, and how:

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
| Qwen 4 CPU reference on a tiny random model (`tests/test_qwen4.py`): four residual streams, delta-net and sparse attention layers, the n-gram embedding, experts, merged and separate tensors; prompts of 13 to 74 tokens, one across an end-of-text token, and the model split into two files | A NumPy forward pass over the whole sequence, written from llama.cpp's graph (`qwen4exp.cpp` at 74e7f44) | Relative logit error 4e-5 to 1e-4, same top token; the split file bit-identical. The check is not blind: dense attention in place of the block selection gives 0.14, a hash without the end-of-text cut 0.06 |
| The same tiny model with llama.cpp itself (74e7f44, its CPU code; the fused query-key-value tensor split into three, which its graph needs) | llama.cpp's logits (`tests/llamacpp/llama_logits.cpp`) | Relative logit error 3e-5 |
| Qwen 4 on the real file (Qwen4-35B-A3B `UD-IQ2_XXS`, two parts): token ids of five texts, and the logits of the last position of a 14-token chat prompt and a 5-token sentence (`tests/compare_llamacpp.py`) | llama.cpp (74e7f44, CPU) | Token ids identical. KL divergence 6.3e-3 and 2.7e-2, same top token, top five the same on the first and four of five on the second. llama.cpp rounds the activations to 8 bits (16 for BF16 weights) before its quantised products and gfxi does not; with that rounding emulated in the reference the divergence drops to 4.4e-4 and 1.3e-2, and the rounding alone moves the reference by 5.3e-3 and 1.3e-2. A 2-bit model is that sensitive; the rest was not traced further. The reference writes coherent text (" Paris. The capital of Germany is Berlin"). On a 2,294-token text (more than the 2,048 positions the block selection keeps, so it selects): KL 3.0e-3, top five the same |
| Qwen 4 GPU engine on a tiny random model of GPU-sized dimensions (Q8_0 experts; `tests/test_qwen4.py --gpu`): an 87-token prompt across an end-of-text token with the block selection active, then 6 generated tokens; in batches of 16, token by token, with the 8-bit cache | Its CPU reference (`gfxi compare`) | Relative logit error 3.8e-5 (both) and 9.4e-4 (8-bit cache), same top token in every step. Not blind: without the attention mask 0.14 |
| Conversation cache with the Qwen 4 engine: continuing, branching, returning, eviction, in pages of 64 positions (the indexer's keys and the n-gram history included) | Processing the same prompt from scratch | Relative error at most 1.5e-6 (most cases bit-identical) |
| Qwen 4 prompt formatting (45 prompts: effort levels, tools, calls, results in another order than the calls, earlier reasoning kept and dropped) and reply parsing (5 cases at every piece size) | Its own template run with jinja2; expected blocks | Byte-identical; all pass |
| Claude Code itself: CLI 2.1.332 with its default system prompt and 13 tools (12,453 prompt tokens), asked to read a file and report a value from it; Qwen 3.5 0.8B on the CPU driver | The right answer | Called its Read tool, then answered correctly; the second request reused 12,558 of 12,587 prompt tokens |

## On the RX 7900 XTX

With Qwen 3.8 27B `UD-Q4_K_XL`, and Inkling 2 Mini `UD-Q4_K_M` where a row says so:

| Check | Against | Result |
|---|---|---|
| GPU engine end to end: a 19-token prompt as one batch (matrix instructions, column segments), then 8 tokens one at a time; also with the prompt in batches of 4 (portable kernels, column segments) | CPU reference | Relative logit error at most 4.3e-4 (half-precision cache), 3.0e-3 (8-bit cache) and 2.1e-4 (batches of 4); same top token in every step |
| Matrix kernels of the file's eight formats (Q4_K, Q5_K, Q6_K, Q8_0, Q3_K, IQ4_XS, IQ4_NL, IQ3_S), on its own weights, 168 input vectors: one vector, batched, matrix path emulated and on the matrix instructions, each also with column segments (nine checks per format) | Scalar decoder | Relative error 2e-7 to 4e-7; 2.8e-4 on the half-precision matrix path |
| A 1,513-token prompt in batches of 128, twice, and against batches of 1, 4, 8, 16 and the portable kernels | Itself and each other | Bit-identical run to run (checked before the last kernel changes); 1e-4 between the single-precision paths, 5e-4 to 8e-4 between those and the half-precision matrix path; same top token |
| Same prompt, batch sizes 1, 32, 64, 128, and old against new kernels | Each other | 4e-6 between the token-by-token paths; 3e-4 between batched ones (half-precision inputs) |
| Determinism: a 7,063-token prompt twice or more, both cache types; 300 generated tokens twice, both cache types | Itself | Bit-identical logits (after the fix in [item 5](lab-notes.md#item-5); before it, half-precision runs differed by 6e-4) |
| 8-bit against half-precision cache after 7,063 tokens | Each other | 0.5% relative logit difference, same top token |
| Stress: 9 runs of 65 batches of 64 tokens, then 3 more (with 64 tokens per pass, before the kernel went to 128) | No GPU reset | None (6 of 6 runs reset before the fix) |
| The 7,063-token prompt with 128 tokens per pass: batches of 128 twice and of 32 once (half-precision cache), batches of 128 (8-bit cache), batches of 32 (8-bit cache) | No GPU reset | Four runs completed, their logits were lost; the fifth hung the GPU and the machine rebooted ([item 6](lab-notes.md#item-6)) |
| Guessed tokens (`gfxi test-guess`): 40 tokens in 13 groups of 2 to 8, six of them with a wrong guess at varying places | One token at a time | Relative logit error at most 2.1e-5 (9.5e-4 with the 8-bit cache); kept counts and sequence lengths as expected |
| Lookup decoding: five prompts with `gfxi run` (two file rewrites, a review, a tutorial, prose), windows 2, 3, 4, 6 and 8, at temperature 0; two of them at temperature 0.6 with a fixed seed; through the server an edit and a second turn that carries the first reply | The same without lookup | Byte-identical text in every case; the second turn reused 1,690 of 1,724 prompt tokens |
| Claude Code 2.1 (headless, built-in tools only) against `gfxi serve` with a 65,536-token context: add a method to a header and write a notes file, once with lookup and once without | The files it left | Correct edit and file both times; three and four requests, 55 to 58 s, no GPU reset. 22,290 prompt tokens in 32 s, later requests reused all but the new tokens. Generation 25,000 tokens deep: 41.5 tok/s plain; with lookup 44.4, 58.2 (the request that made the edit) and 42.6 |
| Attention on the matrix instructions (batches, half-precision cache): the 19-token comparison against the CPU reference again; a 17,524-token prompt against the old attention kernels, and twice | CPU reference; the old kernels; itself | 4.8e-4 against the reference, same top tokens; 7.2e-4 against the old kernels (two batch sizes of the old kernels differ by 5.2e-4); bit-identical run to run there, and see [item 12](lab-notes.md#item-12) |
| The build with depth-dependent attention sub-batches and the two-lane delta-net update, at 100 mV: the comparisons against the CPU reference, the nine kernel checks of all eight formats, the guess test with both caches, and six in-process repeats of a 1,513-token prompt | As in the rows above | 5.1e-4 and 2.2e-4 against the reference, same top tokens; all kernel checks pass; guess test 3.5e-5 (1.0e-3 with the 8-bit cache); repeats bit-identical |
| The build with padded activation rows, batches of 256 by default and 960 waves, at stock settings: the comparisons against the CPU reference (default, batches of 4, 8-bit cache), the guess test (both caches), the nine kernel checks for all eight weight formats, repeat runs (default, batches of 128, 8 and 1) and a 1,513-token prompt in batches of 256, 128 and 48 against the batch-of-1 logits of the day before | CPU reference, itself, and the earlier build | All pass: 6.1e-4, 2.2e-4, 3.0e-3; 1.9e-5 and 1.0e-3; 72 of 72; 38 runs bit-identical; 8.5e-4 to 9.5e-4 with the same top token. With only the padding changed the logits were bit-identical to the build before it |
| The build with the 16-column portable batched kernels (tiles of 2, 4, 8 and 16 tokens) and the matrix instructions from 17 tokens, at stock settings: the comparisons against the CPU reference (default, batches of 4, 8 and 16, 8-bit cache), the guess test (both caches), the nine kernel checks for all eight weight formats, repeat runs (default, batches of 128, 16, 8, 4 and 1) and a 1,513-token prompt in batches of 256, 16, 8 and 4 against the batch-of-1 logits of the day before | CPU reference, itself, and the earlier build | All pass: 6.2e-4, 2.1e-4, 2.2e-4, 2.2e-4, 3.0e-3; 3.6e-5 and 1.1e-3; 72 of 72; 52 runs bit-identical; 8.5e-4 for 256 and 3e-5 to 4e-5 for the small batches, same top token |
| The same with logits only after the last batch of a prompt and guesses of up to 16 tokens: CPU reference (default, batches of 4, 8, 256, 8-bit cache), the guess test (both caches), repeat runs (default, batches of 8), a 1,513-token prompt in batches of 256 and 8, and one rewrite, one review and one essay with and without lookup | CPU reference, itself, the build before, and the output without lookup | All pass; 11 runs bit-identical; logits bit-identical to the build before; the three texts byte-identical with and without lookup, also through the server |
| The single-query attention kernels with scalar loads: CPU reference (both caches), a 1,513-token prompt one token at a time against the earlier logits (both caches), repeat runs (default, one token at a time with both caches), the guess test (both caches), the rewrite with lookup | CPU reference, itself, the build before | All pass: 6.1e-4 and 2.9e-3; 3.4e-5 and 1.0e-3 (see [item 16](lab-notes.md#item-16)); 14 runs bit-identical; 3.4e-5 and 9.3e-4; the same bytes |
| Matrix-instruction attention for the 8-bit cache: CPU reference, a 1,513-token prompt in batches of 256 and 128 against the old kernels and the half-precision reference, repeat runs (default and batches of 64), the guess test | CPU reference, the old kernels, itself | Pass (2.9e-3, as the old kernels); 1.7e-3 to 3.3e-3 (see [item 17](lab-notes.md#item-17)); 11 runs bit-identical; 9.3e-4 |
| The whole evening's build (items [14](lab-notes.md#item-14) to [17](lab-notes.md#item-17)) once more, at stock settings: CPU reference (default, batches of 4, 8, 16, 8-bit cache), guess test (both caches), 72 kernel checks, repeat runs (default, batches of 128, 16, 8, 4, 1, 8-bit cache in batches and one token at a time), a 1,513-token prompt in batches of 256, 16, 8, 4, the rewrite with and without lookup | CPU reference, itself, earlier logits | All pass; 59 runs bit-identical; 8.5e-4 and 3e-5 to 4e-5; the same bytes at 43.0 and 251 tok/s |
| The threaded load that packs into the staging memory: the on-card check of every weight buffer against the sums taken while packing, CPU reference (both caches), repeat runs | What was sent, CPU reference, itself | No buffer differs; 6.1e-4 and 2.9e-3; 6 runs bit-identical with the same checksum as before |
| Inkling 2 Mini on the card (`UD-Q4_K_M`), after the rewrite of its small kernels: CPU reference on two prompts without a near-tie in the expert choice, one token at a time, in batches of 4 and as one batch; repeat runs (one token at a time, one batch of 256); a chat prompt | CPU reference, itself, the text | 2.3e-4 to 4.5e-4, same top token in all 9 steps; 6 runs bit-identical; coherent reasoning at 80 tok/s. The 8-bit cache starts at 3e-3 and then diverges through expert choices (6.6e-2 after 9 steps, one top token different): not shown to be right beyond its first steps |
| Inkling with experts by tiles, the parallel convolution and matrix-instruction attention matrices: CPU reference on prompts without a near-tie, as one batch (matrix instructions from 17 tokens) and in batches of 2, 4 and 16; repeat runs (one batch of 256, batches of 64, one token at a time) | CPU reference, itself | 3.8e-4 to 4.4e-4, same top token in all steps; 9 runs bit-identical |
| Inkling with tiles of 16, 8 and 4, the arithmetic NVFP4 decode and the window layers' attention on the matrix instructions, the reference following the device's experts (`gfxi compare --follow`): a 37-token prompt as one batch and in batches of 8, the default prompt, about 400 tokens in batches of 256 and of 64, each also with the 8-bit cache where given | CPU reference | 8.8e-4 and 3.7e-4; 9.2e-4; 1.3e-3 and 8.7e-4; 8-bit cache 5.0e-3 (37 tokens, both batch sizes) and 8.2e-3 (400 tokens); same top token in every step |
| Qwen again after the night's changes to shared kernels (softmax reductions, ring variants of the batch attention kernels, threaded load): the whole suite | CPU reference, itself, earlier logits | All pass: CPU reference 5.4e-4 (default), 2.2e-4 (batches of 4, 8, 16), 3.0e-3 (8-bit cache); guess test 6.2e-5 and 8.9e-4; 72 of 72 kernel checks; 59 runs bit-identical; 1,513-token logits 8.5e-4 (256) and 6e-5 to 1.1e-4 (16, 8, 4); the rewrite the same bytes at 43 and 246 tok/s |
| Inkling's guesses (`gfxi compare --follow --guess`: a 36-token prompt as guesses of 2 to 16 tokens, every other one wrong at a varying place, then two single tokens), with the cheap take-back, both caches; Qwen's guess test and rewrite again, the code being shared | CPU reference following the device's experts; one token at a time; the output without lookup | 2.6e-4 and 4.8e-3 (8-bit), the number of kept tokens right in every group; Qwen 6.2e-5 and 8.9e-4, the rewrite the same bytes at 248 tok/s |
| Both models with the build of 2026-12-03 00:00 (after the faster single-query window attention), card at stock. Inkling, the reference following the device's experts: default prompt as one batch, one token at a time and in batches of 4; 37 tokens as one batch, in batches of 8 and 16, and as guesses; about 400 tokens in batches of 256 and 64; with the 8-bit cache one token at a time, 37 tokens as one batch and as guesses, about 400 tokens; repeat runs in four modes. Qwen: the whole suite | CPU reference, itself, earlier logits | Inkling: 9.3e-4, 4.7e-4, 4.8e-4; 8.5e-4, 3.7e-4, 3.7e-4, 2.8e-4; 1.2e-3, 7.0e-4; 8-bit 5.2e-3, 5.0e-3, 4.8e-3, 8.2e-3; same top token in every step; 12 runs bit-identical. Qwen: all pass (5.4e-4, 2.2e-4 in batches of 4, 8, 16, 3.0e-3 with the 8-bit cache; 72 of 72 kernel checks; 59 runs bit-identical; the rewrite the same bytes at 43 and 246 tok/s) |
| Both models with the build of 2026-12-03 03:23 ([item 22](lab-notes.md#item-22)), card at stock. Inkling, the reference following the device's experts: the checks of the row above; about 600 tokens in one pass (batch capacity 2,048 and 1,024), in batches of 512 and 128, with the 8-bit cache, with experts on the matrix instructions from one tile of 16, with none there, with the position tables in the prepare kernel, without matrix instructions at all; 37 tokens at capacity 32; the 600 tokens 3,000 deep (also 8-bit cache, 8 MiB of score scratch, portable attention); guesses at capacity 2,048; repeat runs in ten modes, among them a 5,318-token and a 29,790-token text. Qwen: the whole suite | CPU reference, itself, earlier logits | Inkling: 9.4e-4, 4.7e-4, 4.1e-4; 8.6e-4, 3.9e-4, 3.9e-4, 2.7e-4; 9.1e-4, 6.7e-4; 8-bit 5.2e-3, 4.3e-3, 4.1e-3, 6.1e-3; 600 tokens 9.4e-4, 9.4e-4, 1.4e-3, 8.9e-4, 8-bit 7.3e-3, 8.3e-4, 1.1e-3, 1.3e-3, 3.7e-4; 5.6e-4; 3,000 deep 1.0e-3, 8-bit 1.0e-2, 1.0e-3, 8.2e-4; 2.7e-4; same top token in every step; 29 runs bit-identical. Qwen: all pass (5.4e-4, 2.2e-4, 2.1e-4, 2.1e-4, 3.0e-3 with the 8-bit cache; 72 of 72 kernel checks; 59 runs bit-identical; the rewrite the same bytes at 43 and 246 tok/s) |
| Both models after [item 23](lab-notes.md#item-23) (2026-12-03 07:00: more column segments, the gates summed in the delta-net step, two rows per lane, a tile kernel for every batch size from 2 to 8, Inkling's matrix instructions from 8 tokens), card at stock. Qwen: the whole suite, the reference in batches of 2, 3, 5, 6 and 7, repeat runs in batches of 3, 5 and 7, the guess test (on the build of 06:34, before the last change, which moved only Inkling's threshold). Inkling, the reference following the device's experts: default prompt; 37 tokens in batches of 3, 5, 6, 7, 8 and 16 and as guesses; with the 8-bit cache as guesses and in batches of 5 and 8; repeat runs in batches of 5, 7 and 8; the lookup rewrite | CPU reference, itself, earlier logits | Qwen: all pass (6.3e-4, 2.2e-4 at every batch size, 2.9e-3 with the 8-bit cache; 72 of 72 kernel checks; 83 runs bit-identical; guesses 2.8e-5; the rewrite the same bytes at 44 and 259 tok/s). Inkling: 9.4e-4; 3.9e-4 in batches of 3 to 7, 6.2e-4, 6.6e-4, guesses 5.9e-4; 8-bit 4.2e-3, 5.4e-3, 6.4e-3; 24 runs bit-identical; the rewrite the same bytes at 81 and 149 tok/s |
| The IQ4 levels as a polynomial ([item 24](lab-notes.md#item-24)), card at stock: the kernels of IQ4_XS and IQ4_NL on the file's own weights; the whole Qwen suite | Scalar decoder, CPU reference, itself, earlier logits | 9 of 9 for both formats; all pass with the errors of the row above to the last digit (6.3e-4, 2.2e-4, 2.9e-3 with the 8-bit cache; 72 of 72 kernel checks; 59 runs bit-identical; the rewrite the same bytes at 45 and 267 tok/s) |
| Separate runs of the same 1,513-token prompt, logits compared bit for bit | Each other | Default path 48 of 48 identical; portable batched kernels 13 of 16 and 8 of 10 ([item 12](lab-notes.md#item-12)) |
| Text: a chat prompt | Reading it | Correct, coherent answer; 45 tok/s |
| Server: two requests through the Messages API with curl | The answers | Correct; 45.8 tok/s; the second request reused the shared system prompt |

## Not checked

- **Lookup decoding in longer use.** One short Claude Code session is all (below): three
  requests, 25,000 tokens deep. Not checked: long sessions, large files, 100,000 tokens.
- **What hangs the card** (items [6](lab-notes.md#item-6) and [12](lab-notes.md#item-12)): five times in two days of load, the last at an
  undervolt that computes correctly. Not tried: a day of the same load at stock settings.
- **The engine at stock voltage beyond one test.** The wave-64 control ran there ([item 12](lab-notes.md#item-12));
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
- **Agreement with llama.cpp** beyond speed: compared for Qwen 4 only (on the CPU), above.
- **Qwen 4 on the card.** The engine ran on Mesa's CPU driver with a tiny model; the real file
  has not been on a GPU, and its IQ2_XXS and IQ2_XS expert kernels (which read a codebook) have
  not run in this engine.
- **Inkling 2 Mini beyond 3,600 tokens against its reference.** The comparisons on the card go
  3,000 tokens deep (the reference is a CPU, and slow); the 29,790-token text was only run
  twice for the same logits, with the half-precision cache. Its matrix products are not
  split into column segments.
- **Other formats on the card.** IQ3_XXS, the IQ2 family, Q4_0 and NVFP4 have no tensor in this
  file; their kernels compile for the card and were tested on the CPU driver, with code that has
  since been restructured (the format code now emits one quarter of a super-block at a time).
- **Why scalar loads misbehave** ([item 5](lab-notes.md#item-5)), and so whether the matrix kernels' scalar
  loads of their input vector are safe in every situation. They were bit-identical and matched
  the reference wherever tested.
- **Other models on the card.** Everything measured is Qwen 3.8 27B and Inkling 2 Mini.

## Running the tests

`tests/run_tests.sh <models-dir> [python]` runs the suite that needs model files and a device.

Without either (`ctest --test-dir build`, and what GitHub Actions runs on every push,
`.github/workflows/build.yml`):

| Check | Against | Where |
|---|---|---|
| Build with GCC and Clang, warnings as errors; every kernel compiled to SPIR-V | | CI |
| Unit tests: the JSON value, the lookup of guesses, the tables of switches and weight formats (`tests/unit.cpp`, 902 checks) | Expected values | CTest, CI |
| Weight decoders of 13 formats on generated blocks (`tests/make_samples.py`, `tests/test_quant.py --raw`) | `gguf` Python package | CI: bit-identical |
| Matrix kernels of six formats on the same blocks (`gfxi test-matvec`) | Scalar decoder | CI, on Mesa's CPU Vulkan driver |
| Qwen 4's CPU reference on a tiny random model, whole and split into two files (`tests/test_qwen4.py`) | NumPy forward pass after llama.cpp's graph | CI: relative logit error under 2e-4 |
| Qwen 4's GPU engine on a second tiny model, in batches, token by token, with the 8-bit cache, and its conversation cache (`tests/test_qwen4.py --gpu`) | Its CPU reference; processing from scratch | CI, on Mesa's CPU Vulkan driver: relative logit error under 1e-3 (8-bit cache 3e-3), same top tokens |
| The unit tests, the decoders and the Qwen 4 test again, built with the address and undefined-behaviour sanitizers (`-DGFX_SANITIZE=address,undefined`) | | CI |
| Fuzzing of the JSON parser and the GGUF reader, the two parsers of untrusted input (`-DGFX_FUZZ=ON`, `tests/fuzz/`), one minute each | No crash, no sanitizer report | CI |

The first fuzzing of the GGUF reader found two defects, both fixed: a metadata number outside
the range of a 64-bit integer was converted to one (undefined behaviour), and header counts
were believed up to 16 million entries before anything checked them against the file's size (a
2 GB allocation from a 40-byte file). The unit tests found that the JSON parser took numbers
with leading zeros.
