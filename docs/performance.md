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
see whether they stop. In the day that followed, with about 20 hours of load, there was no
spontaneous hang. Two submissions did time out, when two processes shared the card by mistake
([item 22](lab-notes.md#item-22)), and both resets succeeded where the five before had not
returned. Five in two days against none in one is suggestive, not proof; the card stays at stock.

| | gfxi | llama.cpp, Vulkan (b12930 unless noted) |
|---|---|---|
| Generation, start of a context | 46.9 tok/s (21.3 ms per token) | 43.3 tok/s (measured 512 tokens in; b11541: 42.8) |
| Generation, 30,000 tokens in | 41.5 tok/s (24.1 ms per token; over an all-zero cache, `--skip`; 43.2 with the 8-bit cache) | 38.4 (26.0 ms; from the time of a 30,000-token prompt with and without 1,024 generated tokens, `-pg 30000,1024`; b11541: 38.0) |
| Prompt, batches of 2 | 89.7 tok/s | 83.7 tok/s |
| Prompt, batches of 3 | 130.0 | 122.7 |
| Prompt, batches of 4 | 165.9 | 158.2 |
| Prompt, batches of 5 / 6 / 7 | 195.9 / 222.4 / 242.3 | 172.4 / 194.1 / 213.0 |
| Prompt, batches of 8 | 262.7 | 229.7 |
| Prompt, batches of 9 / 12 | 189.7 / 249.6 | 122.7 / 161.6 |
| Prompt, batches of 16 | 327.6 | 212.1 |
| Prompt, batches of 17 / 20 | 234.2 / 273.0 | 224.0 / 259.7 |
| Prompt, batches of 24 | 325.0 | 311.4 |
| Prompt, batches of 32 | 428.2 | 405.7 tok/s |
| Prompt, batches of 64 | 757.7 | 668.0 (b11541: 681) |
| Prompt, batches of 128 | 1,176 | 909 (b11541: 927) |
| Prompt, batches of 256 (gfxi's default) | 1,240 | 995 (b11541: 1,009) |
| Prompt, one batch of 512 (llama-bench's default) | runs as batches of 256 | 1,034 (b11541: 1,043) |
| Prompt of 512 tokens, each engine at its best batch size | 1,240 (1,250 without the logits after each batch) | 1,034 (b11541: 1,043, 1,055 in an earlier run) |
| Prompt of 30,000 tokens, average | 1,032 (batches of 256, context of 32,768) | 879 (one batch of 512 at a time; b11541: 866) |
| Prompt, a batch 22,000 / 30,000 / 50,000 tokens deep | 973 / 881 / 677 | not measured |
| Generation, rewriting a 70-line file with one name changed (1,200 tokens out, `gfxi run`) | 267 tok/s with lookup, 45.2 without (the same text) | not measured (no draft model configured) |
| Generation, a review that quotes from the file (500 tokens, `gfxi run`) | 50.1 tok/s with lookup, 41.1 without | not measured |
| Generation, an essay with nothing to copy (500 tokens) | 43.4 tok/s either way | not measured |
| Load, file in the page cache: process start to the end of a one-token reply | 2.8 s (the load itself 2.6; 7.9 before [item 18](lab-notes.md#item-18); 44 s from disk, not measured again). Inkling 2 Mini: 3.2 s | 4.2 s (`llama-cli -st --no-warmup`). Inkling 2 Mini, b12930: 4.0 s |
| Inkling 2 Mini, 30,000 tokens in (benchmark tokens for both; on text see [item 22](lab-notes.md#item-22)) | generation 76.8 tok/s (13.0 ms per token); a 30,000-token prompt at 2,635 | generation 62.8 (15.9 ms); the prompt at 1,826 |

llama.cpp's figures are `llama-bench -ngl 99 -p 512 -n 128 -b <batch>` on the same file (and
`-p 30000`), with the current build (b12930) where a row was measured again on 2026-12-03 and
the installed one (b11541) elsewhere; the two differ by 1 to 2% either way. Plain generation is
8% ahead, and 8% 30,000 tokens in; both are bound by the
memory. Attention over 30,000 positions cost both 3.0 ms per token, and here 2.5 since [item 16](lab-notes.md#item-16).
Prompts: ahead at every batch size measured, 2 to 256 (4 to 7% at 2 to 4 and at 17 to 32, 13
to 15% at 5 to 8 and at 64, 25 to 29% from 128, 54% at 9 to 16, past the 8 tokens
llama.cpp's single-token kernel takes) and by 20% with each engine at its
best. Until [item 23](lab-notes.md#item-23) llama.cpp led at 4 (and, as it turned out, at 3, 5, 6 and 7, which had
not been measured). A long prompt: 17% ahead. Until the input rows were moved off the page grid ([item 14](lab-notes.md#item-14))
batches of 256 were the one row llama.cpp led, 965 against 1,019. A batch is one
submission, and the kernel driver resets the GPU when one runs longer than 2 s, so batches are
also bounded from that side. The small-batch rows compute the last token's logits after every
batch, as llama-bench does (`gfxi bench --each-logits`); inside a prompt neither llama-server
nor this engine does, and without them the batches of 2, 4 and 8 run at 96.2, 177 and 276 tok/s. Lookup, before the
small-batch kernels of [item 15](lab-notes.md#item-15) and at 110 mV: 140 tok/s for a rewrite, with guesses of at most
8 tokens.
Where this engine started on the card, the evening before: 31.5 tok/s
generation and 29 tok/s prompts.

## Qwen 4

Qwen4-35B-A3B, `UD-Q4_K_S` (20.3 GiB of weights on the card; its 10.7 GiB n-gram table stays
in main memory) and `UD-IQ2_XXS` (10.6 GiB), card at stock, 2026-12-05. llama.cpp is build
b13004, the first that loads the model.

| `UD-Q4_K_S` | gfxi | llama.cpp, Vulkan (b13004) |
|---|---|---|
| Generation, start of a context | 196.8 tok/s (5.08 ms per token; 173.0 before items [30](lab-notes.md#item-30) to [32](lab-notes.md#item-32)) | 126.9 |
| Generation, 30,000 tokens in | 187.0 tok/s 28,672 tokens into a text (5.35 ms; `--deep`); 183.2 over an all-zero cache (`--skip`), where every block scores the same ([item 31](lab-notes.md#item-31)) | 115.6 (8.65 ms; from a 30,000-token prompt with and without 256 generated tokens) |
| Prompt, batches of 2 / 4 / 8, logits after each | 318.1 / 538.9 / 816.0 (240.3 / 425.4 / 587.5 before [item 28](lab-notes.md#item-28)) | 241.5 / 418.3 / 579.2 |
| Prompt, batches of 16 / 32 / 64 | 1,128 / 1,550 / 2,074 (763.5 / 1,348 / 2,070 before) | 655.5 / 1,025 / 1,518 |
| Prompt, batches of 128 / 256 / 512 | 2,848 / 3,698 / 4,445 | 2,234 / 2,962 / 3,867 |
| Prompt, a 5,476-token text, batches of 256 / 512 / 1,024 / 2,048 | 3,240 / 3,884 / 4,278 / 3,829 | not measured / 3,444 / 4,006 / 4,194 |
| Prompt of 30,000 tokens, average | 3,711 (batches of 512), 3,980 (1,024); a 30,663-token text 3,637 and 4,029 | 2,812 (its default, 2,048 with 512 at a time) |
| Prompt, a batch 30,000 tokens deep | 4,017 | not measured |
| Generation, rewriting a 70-line file with one name changed (1,200 tokens out, `gfxi run`) | 878 tok/s with lookup (639 before item 28, 816 before [item 32](lab-notes.md#item-32)), 184 without (the same text) | not measured |
| A context of 262,144 (`--ctx 262144`: the caches of 57,344 positions on the card, the others in system memory, [item 35](lab-notes.md#item-35)), 245,760 tokens into a text: prompt average / generation | 1,770 / 136.5 (129.6 before [item 38](lab-notes.md#item-38); 2,150 / 151.9 with `--kv8`); within the card's part as above | not measured |
| Generation with the model's own guesses (the default, [item 34](lab-notes.md#item-34); [item 29](lab-notes.md#item-29)), 400 tokens of code / prose / a rewrite | 244.0 / 227.4 / 250.7 (190 / 191 / 186 with `--no-mtp`; the same text for the first two) | 160.0 / 151.9 / 166.8 with `--spec-type draft-mtp` (126.5 without) |
| Through `gfxi serve` at its default context, a 300-token reply: neither kind of guess / lookup / the block / both (the default) | 193 / 212 / 269 / 265 (with guesses 176 / 180 / 166 until the context left room for their buffers, [item 33](lab-notes.md#item-33)) | not measured |
| `UD-IQ3_S` (16.4 GiB on the card; with `--kv8` its context is 282,624 tokens beside the prediction block) | | |
| Generation, start of a context / prompt, 512 benchmark tokens | 201 / 4,409 | not measured |
| Generation with the model's own guesses (the default), 400 tokens of code / prose / a rewrite | 246 / 228 / 243 (194 / 194 / 193 with `--no-mtp`) | not measured |
| `UD-IQ2_XXS` | | |
| Generation, start of a context / 28,672 tokens into a text | 219.0 / 204.5 (205.3 over an all-zero cache at 30,000) | 152.4 / not measured |
| Prompt, 512 benchmark tokens | 4,465 | 3,575 |
| Prompt, the 5,476-token text, batches of 256 / 512 / 1,024 / 2,048 | 3,279 / 3,911 / 4,312 / 4,416 | not measured / 3,173 / 3,711 / 3,901 |
| Prompt of 30,000 tokens, batches of 512 | 3,733 | not measured |
| 245,760 tokens into a text (context of 262,144, all on the card): prompt average / generation | 2,760 / 186.7 (155.1 before [item 36](lab-notes.md#item-36), 173.3 before [item 38](lab-notes.md#item-38)) | not measured |
| 360,448 tokens into a text (context of 393,216): prompt average / generation | 2,354 / 173.5 (132.0 before item 36, 154.6 before item 38) | not measured |
| The rewrite | 850 with lookup (584 before item 28), 203 without (the same text) | not measured |

The rows without the word text feed both engines arbitrary tokens (`gfxi bench`,
`llama-bench -p 512 -n 0 -b <batch>`); the text rows are `gfxi run` and `llama-completion` on
the same file, the logits after the last token only. Generation is 55% ahead on the 4-bit
file and 44% on the 2-bit one; with 30,000 tokens of context, 62%. Prompts are level at
batches of 2 to 8 (2 is 0.5% behind), 16% ahead at 16, 25 to 36% from 32 to 256 and 15% at 512. On
text: 13% and 23% ahead at 512, and with each engine at its best batch size 2% (4,278
against 4,194) and 13% (4,416 against 3,901). A 30,000-token prompt: 32% ahead in batches
of 512, 42% in batches of 1,024.

What to know about these numbers:

- **A token is steps, not memory.** One token reads 8 of 256 experts per layer, a few hundred
  MB, in 1,006 dispatches of which 744 wait for the one before
  ([item 25](lab-notes.md#item-25)).
- **Batches of 2,048 are slower than 1,024 on the 4-bit file and faster on the 2-bit one.**
  With 20.3 GiB of weights the card is nearly full; the cause was not looked for further.
  The default is 512 for both, because the working buffers of a larger batch come out of
  the context ([usage](usage.md)).
- **llama-bench's default run** (`-p 512 -n 128`) gives 1,421 to 1,644 tok/s for the prompt
  on the 4-bit file, and 3,867 with `-n 0`. The table has the higher figure.
- **The n-gram table and the page cache.** Every token needs 16 rows from anywhere in the
  table. Out of the page cache each is a read from the disk: the first prompt after the file
  has left the cache runs at 1,776 tok/s instead of 4,460 (398 before the rows were fetched
  by several threads), which is what the disk gives. A thread reads the table into the cache
  in the background, 25 s from this disk, so that only the texts of that first half minute
  pay ([item 27](lab-notes.md#item-27)). The measurements here are second runs.
- **Depth costs little.** The indexer chooses 2,048 positions per query once a context is
  longer than that, and scores and value sums are computed for those only: from a list per
  query for single tokens, and for prompt batches, once a context is longer than 6,144
  tokens, from a list of what the 16 queries of a tile chose between them, about a quarter
  of a 30,000-token context ([item 26](lab-notes.md#item-26)). Deep in a text a token costs
  0.27 ms more than at the start ([item 31](lab-notes.md#item-31)), and a prompt batch 13%
  more (it was 2.0 ms and 72%). `GFX_Q4_NO_GATHER=1` scores every position and masks.
  245,760 tokens deep a token costs 0.5 ms more than at 28,672 on the 2-bit file (5.35
  against 4.88 ms): the indexer's scores over 61,440 block keys. The choice among them,
  which was as much again, keeps a bit per candidate and no longer shows
  ([item 38](lab-notes.md#item-38)).

## Mistral 5 Nano

`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (49.7 GiB; 47.25 GiB of MXFP4 experts, of which
about 30 GiB are in system memory), card at stock, Ryzen 9 5950X with DDR4-3600 in two
channels, PCIe 4.0 x16, 2026-12-20. llama.cpp is 517de4b from its master branch (Vulkan,
flash attention, `-ngl 99`); `-ncmoe 25` was its best of 17 to 28 for both prompt and
generation ([item 39](lab-notes.md#item-39)).

| | gfxi | llama.cpp, Vulkan (517de4b) |
|---|---|---|
| Generation, a 600-token story (`gfxi run`, temperature 0) | 56.2 tok/s (33.5 with the experts left where loading put them, `GFX_NM_NO_MOVE=1`) | 34.1 (35.3 in `llama-bench`, 64 tokens) |
| A 3,006-token prompt, then 400 tokens | 5.17 s, then 46.0 tok/s | 15.2 s (its default micro-batch of 512), then 33.0 |
| Prompt on text, 4,096 tokens, batches of 512 / 1,024 | 440 / 684 (without the matrix instructions 357 / 484, and 256 in batches of 256) | 249 / 410 |
| Prompt, llama.cpp's micro-batches of 2,048 / 4,096 | do not fit (the experts' share of the memory the card can map) | 646 / 961 |

Prompts are bound by the bus: a batch reads every expert in system memory once (1,356 ms of
a batch of 1,024). The server's default context is 24,576 tokens at batches of 256 on this
machine: the memory the card can map (the kernel's GTT limit, half the RAM) holds the
experts with room for little else.

## Muse Glimmer 1.5

`Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (13.89 GiB on the card, all Q4_K), card at stock, 2026-12-22.
llama.cpp is a1798ca from its master branch (Vulkan, flash attention, `-ngl 99`), measured with
`llama-bench -p 512 -d DEPTH`; gfxi with `gfxi bench --skip DEPTH` (over an all-zero cache), each
at its default batch (gfxi 256, llama.cpp 512).

| Tokens in the context | Generation, gfxi | llama.cpp (a1798ca) | Prompt, gfxi | llama.cpp |
|---|---|---|---|---|
| 0 | 54.5 tok/s | 51.1 | 1,314 tok/s | 1,057 |
| 16,384 | 52.8 | 50.2 | 1,118 | 895 |
| 65,536 | 50.2 | 48.0 | 852 | 714 |
| 131,072 | 47.1 | 45.3 | 645 | 563 |
| 262,144 | 41.5 | 40.9 | 422 | 369 |
| 540,000 | 32.9 | not measured | 177 | not measured |

llama.cpp's rows from 131,072 on are single runs of 32 tokens. Beyond 131,072 tokens gfxi cuts its
batches (to 128, and 64 at the end) to keep each submission far below the driver's two seconds.

The default context is 559,104 tokens (`--ctx max` with the half-precision cache on 24 GB; 8.8 GiB,
nothing in system memory): the 39 window layers share a pool of 49,152 positions, the other 13
take 13 KB a token ([item 41](lab-notes.md#item-41)). A real first request of Claude Code
(15,367 tokens) was read in 13.3 s, and 44,973 tokens on top of it in 47.2 s.

### With its drafter

Generation through the server's API at temperature 0 with reasoning on, from the first token on,
400 tokens (1,200 for the copies), `--draft` with the drafter's `Q4_K_M` file, 2026-12-22.
llama.cpp (a1798ca) with the same file at 7 and at 4 guessed tokens a step, its better one per
row in bold. The texts of the two engines are not the same to the token.

| | gfxi, lookup only | gfxi with the drafter | llama.cpp, 7 | llama.cpp, 4 |
|---|---|---|---|---|
| A Python class | 59 tok/s | 123 | **91** | 85 |
| A story | 69 | 117 | 68 | **104** |
| An explanation | 55 | 105.5 | 79 | **105.5** |
| Repeating a short function | 114 | 207 | **187** | 150 |
| Copying a file of 1,600 tokens, a variable renamed | 276 | 290 | **230** | 168 |
| The same with a file of 3,700 tokens | 290 | 294 | **162** | 144 |

Without either, every row is 54 tok/s. With the server's
usual sampling (temperature 0.6), drafter against lookup alone: 116 against 62 tok/s, 139 against 75,
99.5 against 56, 177 against 118, and 293 against 279 and 289 for the copies.

A block of eight takes 4.1 ms, one of sixteen 7.6. Checking 2, 4, 8 and 16 tokens takes 19.1,
20.4, 25.7 and 49 ms, one token 18.3. A prompt goes in 2 % slower, since the drafter reads it
too. The largest context is 431,104 tokens instead of 559,104.

## Where the limits are

Generation cannot be much faster on this card with any engine: every token reads all 16.5 GB of
weights once, which at the memory's nominal rate would be 58 tok/s at stock clocks and 65 as
tuned. At stock this engine reads 774 GB/s (732 before [item 23](lab-notes.md#item-23) and [item 24](lab-notes.md#item-24)), as tuned it read 795.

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
