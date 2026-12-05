# What works

The state of each part of the engine. Speeds and how they were measured are in [Performance](performance.md).

| Area | State |
|---|---|
| Qwen 3.5 / 3.6 / 3.8 dense models (`qwen35`: gated delta-net layers + gated full attention) | Runs on the GPU path; matches the CPU reference |
| Llama-style models (`llama`, `qwen2`, `qwen3`) | Runs on the GPU path; matches the CPU reference |
| Qwen 4 (`qwen4exp`, as llama.cpp names it: Qwen4-35B-A3B) | Runs on the GPU path, and on a CPU reference (`--device cpu`): the four residual streams, sparse attention with its block selection, the n-gram embedding (its 11 GB table stays in main memory; the 16 rows a token reads are decoded on the CPU), 8 of 256 experts plus the shared one. The GPU engine matches the CPU reference on a tiny random model on Mesa's CPU driver (relative logit error 4e-5 in batches and token by token, 9e-4 with the 8-bit cache), and so does the conversation cache; the real file there too (1.5e-4 on a short prompt); it has not run on the card, so its speed is not known. The CPU reference agrees with llama.cpp on the real file (`UD-IQ2_XXS`) within the rounding llama.cpp applies to activations (also over 2,294 tokens, where the block selection drops positions), and with a NumPy pass on the tiny model. Chat and server prompts follow its template (effort levels, the `tool` role). Not yet: guessed tokens (lookup decoding gives no speed-up for it), attention on the matrix instructions, the multi-token-prediction block |
| Qwen 4's expert matrices | Every format with a native layout, all 256 experts of a layer in one buffer; checked with Q8_0, and with the real file's IQ2_XXS and IQ2_XS experts on Mesa's CPU driver |
| Weight formats with a native GPU layout | Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, NVFP4 |
| Other weight formats (Q2_K, Q4_1, Q5_0, Q5_1, F16, F32; MXFP4 and BF16 untested) | Stored as half precision on the GPU |
| Inkling's expert matrices | NVFP4 and Q5_K (what its `UD-Q4_K_M` file uses) and the other formats without a codebook table; all 128 experts of a layer share one buffer |
| Tokenizer | Byte-pair vocabularies with the `qwen35`, `qwen4`, `qwen2`, `llama3`, `inkling2`/`gpt-4o`, `smollm`, `gpt-2` rules |
| Attention cache | Half precision, or 8-bit with `--kv8`; context sized automatically with `--ctx max` |
| Models split into several files | Opened by the first part (`<name>-00001-of-0000N.gguf`, as llama.cpp's `gguf-split` writes them) |
| Saving and restoring a processed context | `--save-state` / `--load-state` |
| Inkling 2 Mini (`inkling2_loop`) | Runs on the card (`UD-Q4_K_M`, 15.0 GiB of weights): 88 tok/s generation against llama.cpp's 79; prompts on text 3,243 tok/s against 2,003 in batches of 2,048 (the default of both), 1,886 against 1,408 at 256, and ahead at every size measured from 2 up (items [20](lab-notes.md#item-20), [22](lab-notes.md#item-22) and [23](lab-notes.md#item-23)); lookup decoding ([item 21](lab-notes.md#item-21)). Matches its CPU reference to 3e-4 to 1.4e-3 with the half-precision cache and 4e-3 to 1e-2 with the 8-bit one when the reference takes the device's choice of experts (`gfxi compare --follow`; items [19](lab-notes.md#item-19), [20](lab-notes.md#item-20) and [22](lab-notes.md#item-22)) |
| Batched prompt processing | Yes: prompt tokens go through in batches (default 256, for Inkling 2,048; fewer deep into a long context). Ahead of llama.cpp b12930 at every batch size measured from 2 up, both models ([item 23](lab-notes.md#item-23)) |
| Matrix instructions (WMMA) for prompts | In use for the weights: each format is enabled after an on-device check against the portable kernels; all eight formats of the Qwen 3.8 27B file pass. With the half-precision cache also for attention (scores and value sums of a batch) |
| Attention on the matrix instructions | Prompt batches of 17 tokens and more (Inkling: 8 and more), both caches (`GFX_NO_ATTN_WMMA=1`, and `GFX_NO_ATTN_WMMA8=1` for the 8-bit cache alone, give the one-position-per-lane kernels) |
| Speculative decoding by lookup | On by default in `gfxi serve` (`--lookup N`, default 4, 0 turns it off); `gfxi run --lookup N`. Same output as without for Qwen-style models; six times the speed where the reply copies from the context, no loss elsewhere. Inkling: 1.9 times on a rewrite, and its output can differ from a run without ([item 21](lab-notes.md#item-21)). Not in `gfxi chat` |
| Interactive chat | `gfxi chat`, ChatML-style templates only, with `--system`, `--no-think` and `--effort` (Qwen 4's levels) |
| Messages API server (`gfxi serve`) | Streaming, tool calls, reasoning blocks, token counting; drives the real Claude Code CLI end to end (on a CPU driver, with a small model) |
| Reuse of processed context between requests | Several conversations share the context memory; a request only pays for what no earlier one has processed |
| Images, chat templates other than ChatML, YaRN context extension, SentencePiece vocabularies | Not yet |
