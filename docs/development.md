# Working on the code

## Where things are

```
src/core/      no GPU needed: GGUF reader, weight decoders, tokenizer, JSON, model descriptions,
               the CPU references (ref.cpp, inkling.cpp, qwen4.cpp), sampler, lookup of guesses,
               image.cpp (PNG and JPEG), vision.cpp (images as tokens, the vision tower's CPU
               reference), env.h (the table of GFX_* switches)
src/vk/        Vulkan: device, memory, pipelines, recorded programs
src/engine/    the GPU engine
                 pack.cpp          weight layouts on the card
                 gpu_model.cpp     construction, evaluating batches and guesses
                 gpu_weights.cpp   uploading weights, allocating activations
                 gpu_matmul.cpp    matrix products and the deferred sums of their column segments
                 gpu_program.cpp   the recorded pass of the Qwen-style and Llama-style models
                 gpu_inkling.cpp   the Inkling engine: weights, cache, the recorded pass
                 gpu_qwen4.cpp     the Qwen 4 engine: streams, n-gram embedding, indexer, experts
                 gpu_cache.cpp     sequences, cache pages, saved state
                 context.cpp       conversations sharing the cache (the server's)
                 gpu_vision.cpp    Qwen 4's vision tower on the card
src/shaders/   the compute kernels (GLSL); CMakeLists.txt lists the variants built from each
src/server/    Messages API server: prompt formatting, reply parsing, HTTP
src/tools/     gfxi: main.cpp is the command table, the commands are in inspect.cpp,
               generate.cpp, verify.cpp, bench.cpp and vision.cpp
tests/         unit.cpp (CTest), the Python tests, fuzz targets, the sample generator;
               llamacpp/llama_logits.cpp (built against llama.cpp) for compare_llamacpp.py
```

A forward pass is recorded once per batch size as a `Program` (a list of dispatches with their
synchronisation points) and resubmitted; everything that depends on the position is read from
host buffers at submission. `GpuModel::program` in `gpu_program.cpp` is the place to start
reading, and [Design](design.md) says why it is built that way.

## Building

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build                 # the unit tests
```

| Option | |
|---|---|
| `-DGFX_NATIVE=OFF` | do not optimise the CPU code for this machine (portable binaries, CI) |
| `-DGFX_WERROR=ON` | warnings are errors, as in CI; the code builds without warnings with GCC and Clang |
| `-DGFX_SANITIZE=address,undefined` | build with sanitizers |
| `-DGFX_FUZZ=ON` | build `fuzz_json`, `fuzz_gguf` and `fuzz_image` (Clang; `build/fuzz_gguf -max_total_time=60`) |

`scripts/format.sh` formats the C++ sources as `.clang-format` says, and `scripts/format.sh
--check` is what CI runs, with clang-format 23.1.5 (`pip install clang-format==23.1.5`; other
versions format a few constructs differently). The shaders are not formatted by a tool.

## Checking a change

What CI runs on every push needs neither a GPU nor a model file; it is listed under
[Verification](verification.md#running-the-tests). It cannot tell whether a model still computes
the right thing on the card, or how fast. For that:

1. **Kernels**: `gfxi test-matvec <type> <model.gguf>` runs every variant of a weight format's
   kernels (single token, every batch tile, two rows per lane, column segments, the matrix
   instructions) against the scalar decoder on the model's own weights.
2. **A model against the CPU reference**: `gfxi compare <model.gguf>`, with `--batch N`, `--kv8`,
   `--skip N`; for Inkling with `--follow`, because a mixture of experts cannot be compared
   otherwise ([lab notes, item 20](lab-notes.md#item-20)), and so for Qwen 4, whose reference then
   also takes the device's choice of attention blocks ([item 25](lab-notes.md#item-25)). `--follow --guess`
   feeds the prompt as guesses, every other one wrong somewhere; `--limit N` cuts it to N tokens, and `--ctx N` gives the
   engine a context of at least N, to repeat the start of a long comparison with its buffers.
   Qwen 4's CPU reference is compared with llama.cpp by `tests/compare_llamacpp.py`.
3. **Against itself**: `gfxi test-repeat` (the same batch several times must give the same
   bits, and prints a checksum of the logits), `gfxi test-guess` (with `-p <text> --at N`: the tokens from position N as a batch, as a guess and
   one at a time, from the same state, with the experts each way chose), `gfxi test-context`.
   `gfxi test-top`: the blocks of logits the card sends a sampler against the host's choice from all the logits (rows made for it, then the model's own); `test-context --top K` runs the conversation cache that way.
   A context partly in system memory ([item 35](lab-notes.md#item-35)) has two aids: `GFX_CARD_PAGES=N` counts only N pages as on the card, so that pages move with any model and driver, and `GFX_TIER_CARD=N` splits the buffers of a context that fits, with N positions on the card, to compare bits and speeds with the plain buffers. `GFX_Q4_FAR_WIDE=2` (4, 8) runs the choice of blocks with the kernel for queries that see more than 131,072 positions where the registers would do, and `gfxi test-take` runs every kernel of the choice on scores made for it, against the host, with `--time` for the microseconds of each ([item 38](lab-notes.md#item-38)).
   `gfxi test-context --history`: a conversation's logits in a cache of zeros and in one another conversation filled, bit for bit, with a batch that takes the matrix instructions; `gfxi test-wmma-zero` shows why that needed a fix ([item 37](lab-notes.md#item-37)).
   `test-repeat --skip N` runs at a depth over an all-zero cache; `gfxi bench --blocks` prints a checksum of the blocks Qwen 4's queries chose, to compare two ways of choosing, and where in the context they are.
   Qwen 4's prediction block: `gfxi test-mtp` (the card against the reference at every position of a text, `--guess`: with the tokens as guesses;
   and the guess generation takes, through the coarse projection, against the whole projection's logits). `gfxi bench --mtp` prints the guess's time both ways.
4. **Speed**: `gfxi bench <model.gguf>`, with `--batch N --each-logits` for the small batches and
   `--profile` for the time per kernel (every step a submission of its own: for large batches) or `--timeline` (the device's clock inside the one submission: for single tokens and small batches, whose steps are short; [item 30](lab-notes.md#item-30)).
   `gfxi run --near X` reports the tokens whose two largest logits are closer than X, where a text can part from another run's.
   `gfxi run` and `gfxi serve` load Qwen 4's prediction block where the context allows ([item 34](lab-notes.md#item-34)): `--no-mtp` for the plain pass when two texts or speeds are compared; `gfxi bench` takes it only with `--mtp`.
   `bench` sends the host one block of logits per position where the engine can, as `gfxi run` does; `--top K` another number, `--top 0` all the logits ([item 32](lab-notes.md#item-32)).
   `--skip N` measures at a depth over an all-zero cache, which for Qwen 4 is the worst case of its choice of blocks (every block scores the same);
   `--text <file> -n <its tokens> --deep` generates in the context the prompt left ([item 31](lab-notes.md#item-31)).
   The first measurement after a pause reads low: the card
   raises its clocks under sustained load only. So does the first after the model file has left
   the page cache (another model's file pushes it out): the token embeddings, and Qwen 4's
   n-gram rows, are read from the mapped file during the prompt ([item 25](lab-notes.md#item-25)).

A change that is not meant to change any result (a refactoring) is checked by the checksums
`test-repeat` prints: they must be the same before and after, for every batch size and both
cache types. That is how the restructuring of December 2026 was verified.

Two rules from the [lab notes](lab-notes.md) that cost a day each when ignored:

- **One GPU process at a time**, and no submission that runs for two seconds: the kernel driver
  takes it for a hang and resets the card ([item 6](lab-notes.md#item-6)).
- **Measure at stock voltage** before suspecting the driver ([item 12](lab-notes.md#item-12)).

## Switches

`gfxi switches` lists the `GFX_*` environment variables: fallbacks to older or portable kernels
(kept so that a new path can be compared with the one it replaced), tuning aids and debugging
aids. They live in one table, `src/core/env.h`; a new one is added there, with a line saying
what it does, and read with `env(Env::NAME)`.

## Kernels

`src/shaders/README.md` is the index: every kernel source, the kernels built from it, and what
they compute.

One source file gives many kernels: `matvec_q.comp` is the product of a quantised matrix with
one vector, with a tile of 2 to 16 tokens, with two rows per lane, on the matrix instructions,
for one expert of many, each for fourteen weight formats. The variants are preprocessor
symbols set in `CMakeLists.txt` (`gfx_shader(<name> <file> <symbols...>)`), and the head of the
file says what each one means and what was measured to decide it. The file itself holds the
variants' declarations and the main functions; `matvec_acc.glsl` has the accumulator operations
the decoders are written against, and `matvec_formats.glsl` the decoders of the fourteen formats.

`gfxi kernels <name> --code` prints the machine code the driver generated for a kernel on this
device. Much of the tuning in the lab notes came from reading it: registers that spilled, loops
that were not unrolled, pairs of instructions that were not formed.
