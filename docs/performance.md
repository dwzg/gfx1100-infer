# Performance

RX 7900 XTX (24 GB), Ryzen 9 5950X, Linux 7.3.6, RADV from Mesa 26.3.1, desktop running.
Model: Qwen 3.8 27B, `UD-Q4_K_XL` (17.6 GB file; Q5_K, IQ4_XS, Q4_K, Q6_K and four smaller formats).

## Both engines, card at stock

Every number in the table below was measured with the card at stock settings (no voltage
offset, memory at 1,250 MHz, 339 W), both engines in turn.

That was not so from the start, and it matters for the history in the
[lab notes](lab-notes.md). The card had been tuned: memory at 1,400 MHz instead of 1,249
(nominally 1,075 instead of 960 GB/s), core voltage 110 mV and then 100 mV below stock, power
limit 350 W instead of 339. This was noticed only after the first measurements, and **the
undervolt, not the engine or the driver, caused the wrong values** that dense kernels gave
([item 12](lab-notes.md#item-12)): walking it down from stock, the first wrong result came at
70 mV, and 60 mV gave none in 128 runs. Most of the lab notes were measured at 110 or 100 mV.
Against the tuned card, stock is 8% slower in generation for both engines (the memory clock) and
2 to 3% in prompts (during a prompt the card sits at its power limit, and less voltage leaves
room for more clock).

The GPU hangs of [item 6](lab-notes.md#item-6) are a separate and open question: five took the
machine down, the last at 60 mV, and after that one the card was put at stock altogether to
see whether they stop.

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
| Load, file in the page cache: process start to the end of a one-token reply | 2.8 s (the load itself 2.6; 7.9 before [item 18](lab-notes.md#item-18); 44 s from disk, not measured again). Inkling 2 Mini: 3.2 s | 4.2 s (`llama-cli -st --no-warmup`). Inkling 2 Mini, b12930: 4.0 s |

llama.cpp's figures are `llama-bench -ngl 99 -p 512 -n 128 -b <batch>` on the same file (and
`-p 30000`), with the current build (b12930) where a row was measured again on 2026-12-03 and
the installed one (b11541) elsewhere; the two differ by 1 to 2% either way. Plain generation is
5.3% ahead, 6.8% 30,000 tokens in; both are bound by the
memory. Attention over 30,000 positions cost both 3.0 ms per token, and here 2.5 since [item 16](lab-notes.md#item-16).
Prompts: ahead at every batch size measured, 2 to 256 (1% at 4, 2 to 5% at 2, 3, 17, 20, 24 and
32, 9 to 10% at 5 to 8, 13 to 29% from 64, 49% at 9 to 16, past the 8 tokens llama.cpp's
single-token kernel takes) and by 19% with each engine at its
best. Until [item 23](lab-notes.md#item-23) llama.cpp led at 4 (and, as it turned out, at 3, 5, 6 and 7, which had
not been measured). A long prompt: 18% ahead. Until the input rows were moved off the page grid ([item 14](lab-notes.md#item-14))
batches of 256 were the one row llama.cpp led, 965 against 1,019. A batch is one
submission, and the kernel driver resets the GPU when one runs longer than 2 s, so batches are
also bounded from that side. The small-batch rows compute the last token's logits after every
batch, as llama-bench does (`gfxi bench --each-logits`); inside a prompt neither llama-server
nor this engine does, and without them the batches of 2, 4 and 8 run at 93.9, 170 and 265 tok/s. Lookup, before the
small-batch kernels of [item 15](lab-notes.md#item-15) and at 110 mV: 140 tok/s for a rewrite, with guesses of at most
8 tokens.
Where this engine started on the card, the evening before: 31.5 tok/s
generation and 29 tok/s prompts.

## Where the limits are

Generation cannot be much faster on this card with any engine: every token reads all 16.5 GB of
weights once, which at the memory's nominal rate would be 58 tok/s at stock clocks and 65 as
tuned. At stock this engine reads 732 GB/s, as tuned 795.

## Deep in a context

Generation deeper into a context (`gfxi bench --skip N`, which measures over an all-zero cache of
N tokens, so it times the kernels rather than a real conversation):

| Context filled (at 100 mV, before [item 16](lab-notes.md#item-16); at stock now 44.7 / 41.1 / 39.8 / 36.9 at 0 / 22,000 / 30,000 / 50,000, and with the 8-bit cache 41.3 / 39.2 / 35.0 at 30,000 / 50,000 / 100,000) | half-precision cache | 8-bit cache (`--kv8`) |
|---|---|---|
| 0 | 48.0 tok/s | 48.3 |
| 22,000 | 43.1 | not measured |
| 30,000 | 42.1 | 42.1 |
| 50,000 | 39.7 | not measured |
| 100,000 | 33.0 (measured before the wave-size change) | 36.3 (the same) |
| 200,000 | does not fit | 30.0 (the same) |

## The kernels on their own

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
and matrix; that table is what the tuning in the [lab notes](lab-notes.md) followed.
