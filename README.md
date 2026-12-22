# gfx1100-infer

[![build](https://github.com/dwzg/gfx1100-infer/actions/workflows/build.yml/badge.svg)](https://github.com/dwzg/gfx1100-infer/actions/workflows/build.yml)

A from-scratch LLM inference engine for the AMD Radeon RX 7900 XTX (Navi 31, `gfx1100`),
built on Vulkan compute. No ROCm, no llama.cpp, no ML framework: it reads GGUF files directly
and runs the model with its own compute kernels.

It includes a server that speaks the Anthropic Messages API, so
[Claude Code](docs/usage.md#claude-code) can use a local model as its backend.

## Status

It runs on the card and matches its CPU reference. The engine was first written in a
container without a GPU, then brought up, corrected and tuned on an RX 7900 XTX (RADV from
Mesa 26.3.1, Linux 7.3). Against llama.cpp's Vulkan backend on the same machine and files it
is ahead in generation and at every prompt batch size measured for the two models it was tuned
on. For Qwen 4, which came to the card last, it is ahead in generation, on text and on long
prompts, and level at batches of 2 to 8 tokens:

| Card at stock settings, tokens per second | gfxi | llama.cpp (Vulkan) |
|---|---|---|
| **Qwen 3.8 27B** (`UD-Q4_K_XL`, 15.4 GiB of weights) | | |
| Generation | 46.9 | 43.3 |
| Generation, 30,000 tokens in | 41.5 | 38.4 |
| Prompt of 512 tokens, each engine at its best batch size | 1,240 | 1,034 |
| Prompt of 30,000 tokens, average | 1,032 | 879 |
| Prompt in batches of 4 / 8 / 16 (what a guess or the end of a prompt is) | 166 / 263 / 328 | 158 / 230 / 212 |
| Generation where the reply copies from the context (rewriting a file) | 267 with lookup, 45 without, the same text | not measured |
| Load, file in the page cache | 2.8 s | 4.2 s |
| **Inkling 2 Mini** (`UD-Q4_K_M`, 15.0 GiB of weights) | | |
| Generation | 87.7 | 78.9 |
| Prompt, a 5,318-token text | 3,243 | 2,003 |
| Prompt, a 29,790-token text | 2,499 | 1,796 |
| Generation, 30,000 tokens in | 76.8 | 62.8 |
| Generation where the reply copies from the context | 149 with lookup, 81 without | not measured |
| Load, file in the page cache | 3.2 s | 4.0 s |
| **Qwen 4 35B-A3B** (`UD-Q4_K_S`, 20.3 GiB of weights) | | |
| Generation | 197 | 127 |
| Generation, 30,000 tokens in | 187 | 116 |
| Prompt, a 5,476-token text, batches of 512 (the default of both) | 3,884 | 3,444 |
| The same, each engine at its best batch size | 4,278 (batches of 1,024) | 4,194 (batches of 2,048) |
| Prompt of 30,000 tokens | 3,711 | 2,812 |
| Generation where the reply copies from the context (rewriting a file) | 878 with lookup, 184 without, the same text | not measured |
| **Mistral 5 Nano 95B-A7B** (`UD-Q4_K_XL`, 49.7 GiB: 30 GiB of its experts in system memory) | | |
| Generation, a 600-token story | 56.2 | 34.1 (`-ncmoe 25`, its best) |
| Generation after a 3,006-token prompt | 46.0 | 33.0 |
| A 3,006-token prompt, each engine at its default | 581 | 197 |
| Prompt on text, batches of 1,024 / llama.cpp's best (micro-batches of 4,096) | 684 | 410 / 961 |
| **Muse Glimmer 1.5 30B** (`UD-Q4_K_XL`, 13.9 GiB of weights) | | |
| Generation, at the start / 65,536 / 262,144 tokens in | 54.5 / 50.2 / 41.5 | 51.1 / 48.0 / 40.9 |
| Prompt of 512 tokens, at the same depths | 1,314 / 852 / 422 | 1,057 / 714 / 369 |
| Generation with its drafter: a Python class / a story / an explanation | 123 / 117 / 105.5 | 91 / 104 / 105.5 (the better of two settings) |
| Default context on the 24 GB card | 559,104 tokens (431,104 with the drafter) | not measured |

llama.cpp is build b12930 (b13004 for Qwen 4, which older builds do not load; 517de4b and a1798ca from its master branch for Mistral 5 Nano and Muse Glimmer), except the load of the first model (b11541). All rows, how they were measured, and the ones at other batch sizes and depths are
in [Performance](docs/performance.md).

Two things to know before relying on it:

- **Five GPU hangs that took the machine down are unexplained.** They happened with the card
  undervolted. At stock settings there was none in a day and about 20 hours of load, which is
  suggestive and not proof; the card stays at stock
  ([lab notes, item 6](docs/lab-notes.md#item-6)).
- **An undervolt that passes games gave wrong values here.** Dense compute kernels in waves of
  64 did not always compute the same thing twice at 100 mV below stock. It looked like a
  driver bug for a day ([item 12](docs/lab-notes.md#item-12)). The engine runs those kernels in
  waves of 32, and `gfxi test-repeat` measures whether a card is affected.

## What it does

- **Models:** Qwen 3.5 / 3.6 / 3.8 (gated delta-net layers and gated attention), Llama-style
  models (`llama`, `qwen2`, `qwen3`), Inkling 2 Mini (a looped mixture of experts), and Qwen 4
  (Qwen4-35B-A3B: sparse attention, four residual streams, 8 of 256 experts), Muse Glimmer 1.5
  30B (dense, three of four layers with a sliding window), and Mistral 5
  Nano (95B, 10 of 512 experts; larger than the card: the experts that do not fit are in system
  memory, a token's computed there by the CPU, and the ones chosen most often move to the card).
- **Weights:** fourteen quantised GGUF formats in a native GPU layout (Q3_K to Q8_0, the IQ2,
  IQ3 and IQ4 families, Q4_0, NVFP4); the others as half precision.
- **Prompts** in batches on the card's matrix instructions, **generation** at the rate the
  card's memory allows, and **speculative decoding by lookup**: where a reply repeats text
  from its context, up to 16 tokens are guessed and checked in one pass. Qwen 4 can guess
  with its own multi-token-prediction block as well, and does where the context still fits
  beside it (227 to 251 tok/s instead of 190; `--no-mtp` for the context instead). Muse Glimmer 1.5
  runs with its drafter, a small model of its own (`--draft`), at twice the speed or more.
- **Long contexts:** a half-precision or 8-bit attention cache, sized automatically
  (`--ctx max`: over 200,000 tokens for the 27B model with the 8-bit cache), saved to and
  restored from disk, and shared between conversations in the server. Qwen 4, whose
  attention reads only the positions it chose, takes a context longer than the card holds
  (`--ctx 262144` beside 20 GiB of weights): the older positions' caches go to system
  memory, at 137 tok/s 245,000 tokens deep.
- **A Messages API server** with streaming, tool calls, reasoning blocks and token counting,
  which drives the Claude Code CLI.
- **Images** for Qwen 4 and Muse Glimmer 1.5, with the vision tower from the model's mmproj file (`--mmproj`): PNG and
  JPEG in `gfxi run` and in requests to the server, also as a tool's result. A 2,000-token
  picture takes 0.7 s on the card. Muse Glimmer reads **videos** too (`--video`, through ffmpeg).
- **Not yet:** chat templates other than ChatML, Inkling's, Mistral's and Muse's, YaRN context extension,
  SentencePiece vocabularies, images for the other models.

The full table is in [What works](docs/status.md).

## Build

Needs a C++20 compiler, CMake, the Vulkan headers and loader, and `glslangValidator`.

```sh
# Debian/Ubuntu: apt install build-essential cmake ninja-build libvulkan-dev glslang-tools
# Arch:          pacman -S cmake ninja vulkan-headers glslang
cmake -S . -B build -G Ninja
cmake --build build
```

At run time it needs a Vulkan 1.3 driver. For the 7900 XTX that is Mesa's RADV; 26.3.1 is the
version everything here was measured with.

## Use

```sh
build/gfxi devices                                   # which device, and which hardware features are usable
build/gfxi plan  model.gguf --vram 24                # GPU memory needed and how much context fits
build/gfxi run   model.gguf --chat -p "Why is the sky blue?" -n 200
build/gfxi chat  model.gguf --kv8 --ctx max          # interactive, context kept between turns
build/gfxi serve model.gguf --kv8 --ctx max          # Messages API server, e.g. for Claude Code
build/gfxi bench model.gguf                          # prompt and generation tokens per second
build/gfxi compare model.gguf                        # GPU engine against the CPU reference, logit by logit
```

Every command, the setup for Claude Code and how to get the most context out of 24 GB are in
[Using gfxi](docs/usage.md).

## Documentation

| | |
|---|---|
| [Using gfxi](docs/usage.md) | The command line, Claude Code against the server, context and memory |
| [What works](docs/status.md) | The state of each part: models, formats, caches, server |
| [Performance](docs/performance.md) | Both engines side by side, the card's settings, the kernels on their own |
| [Lab notes](docs/lab-notes.md) | What bringing it up on real hardware turned up, in 24 notes: what was slow or wrong, why, and what was tried and did not help |
| [Design](docs/design.md) | How the engine uses the card, the weight layouts, the two model families |
| [Verification](docs/verification.md) | What was checked against what, with the results, and what was not checked |
| [Working on the code](docs/development.md) | Where things are, build options, how a change is checked, switches, kernels |
| [Next](docs/roadmap.md) | What is open |

## Layout

```
src/core/     GGUF reader, weight decoders, tokenizer, model descriptions, CPU references (ref.cpp, inkling.cpp), sampler
src/vk/       Vulkan device, memory, pipelines, recorded programs
src/engine/   GPU weight layouts, the GPU engine (gpu_*.cpp: weights, matrix products, the recorded pass, the cache), the conversation cache
src/shaders/  compute kernels (GLSL)
src/server/   Messages API server: prompt formatting, reply parsing, HTTP
src/tools/    gfxi command line, one file per group of commands
tests/        unit tests, decoder, tokenizer, chat-format, server and end-to-end tests, fuzz targets
docs/         the documents above
```

## Licence

[MIT](LICENSE). `src/core/iq3s_grid.inc` is the IQ3_S codebook, a constant of that GGUF format,
with values taken from ggml, also MIT ([third-party notice](THIRD_PARTY.md)).
