# Lab notes: what the card taught

The engine was written in a container without a GPU and had only ever run on Mesa's CPU driver.
These are the notes of bringing it up and tuning it on an RX 7900 XTX, in the order things were
found: what was slow or wrong, why, what fixed it, and what was tried and did not help. The
numbers are of their day (the card's settings at the time are in [Performance](performance.md));
the current ones are in [Performance](performance.md) and in the last notes.

## Contents

1. [The matrix-instruction kernels were correct and seven times slower than not using them](#item-1)
2. [A matrix with few rows keeps the card idle](#item-2)
3. [State that is updated per token belongs in registers](#item-3)
4. [Small steps between the large ones cost latency, not work](#item-4)
5. [Scalar loads of data another kernel has just written are not reliable here](#item-5)
6. [One hang after those fixes, and it took the machine down](#item-6)
7. [A step that waits for the one before it costs about 4 us, whatever it does](#item-7)
8. [Loops that load and compute element by element wait for memory once per element](#item-8)
9. [A few tokens at once cost three single tokens, until their products were split too](#item-9)
10. [Guessing from the context is where generation can be much faster](#item-10)
11. [Deep in a context, attention was most of a prompt batch, and it is a matrix product too](#item-11)
12. [In waves of 64 some kernels did not always compute the same thing twice; in waves of 32 they do. The cause was the card's undervolt](#item-12)
13. [The delta-net state update was one token's chain long](#item-13)
14. [Rows a whole number of pages apart evict one another](#item-14)
15. [The card has about a hundred scalar registers, and the small-batch kernel wanted 128](#item-15)
16. [Attention for one query reads its weights through the scalar path again](#item-16)
17. [The 8-bit cache got the matrix-instruction attention too, and is then the faster cache](#item-17)
18. [Loading was one thread walking the file the wrong way](#item-18)
19. [Inkling on the card: right at once, and slow in six small kernels](#item-19)
20. [Inkling prompts: an expert's weights once for all the tokens that chose it](#item-20)
21. [Lookup decoding for Inkling, and what a mixture of experts does to "the same output"](#item-21)
22. [Inkling prompts on the matrix instructions, in batches of 2,048](#item-22)
23. [Small batches again: what they wait for is load instructions](#item-23)
24. [A table of sixteen levels is a polynomial](#item-24)
25. [Qwen 4 on the card: a token is 750 small steps](#item-25)
26. [Qwen 4's sparse attention, computed over what it chose](#item-26)
27. [Qwen 4's n-gram table off a cold disk](#item-27)
28. [Qwen 4's small batches: the experts unsorted](#item-28)
29. [Qwen 4's own guesses: the multi-token-prediction block](#item-29)
30. [Qwen 4's single token: a clock inside the pass, loads sent together, and the host's share](#item-30)
31. [Qwen 4 deep in a context: the choice of blocks, and a benchmark that measured ties](#item-31)
32. [The logits' way to the host: the card picks what the sampler reads](#item-32)
33. [Guesses that crossed the bus: a full card and buffers allocated on first use](#item-33)
34. [Qwen 4's prediction block by default](#item-34)

Two rules that apply to every measurement here are [at the end](#rules).

<a id="item-1"></a>

## 1. The matrix-instruction kernels were correct and seven times slower than not using them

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

<a id="item-2"></a>

## 2. A matrix with few rows keeps the card idle

One lane per output row means a 5120-row
matrix is 80 waves on a card with 96 compute units, each walking 17,408 columns alone: 520 GB/s,
and 166 GB/s for IQ4_XS, which is not even reading fast enough to be limited by memory.
Splitting the columns over several workgroups (320 waves, or about 1,000 for the table formats)
and summing the partial results reads the same matrix at 980 GB/s (IQ4_XS: 720). More than
half of this model's weights are in such matrices; generation went from 31.5 to 41 tok/s.

<a id="item-3"></a>

## 3. State that is updated per token belongs in registers

The linear-attention layers update a
128x128 matrix per head for every token. With the matrix in memory each token of a batch waited
for 128 loads and 128 stores: 1.2 ms per token, half of all prompt time at that point. Each
lane now keeps its column of the matrix in 128 registers for the whole batch.

<a id="item-4"></a>

## 4. Small steps between the large ones cost latency, not work

The normalisation between two
matrix products handled its 5,120 values as 16 loads and stores in sequence per lane, with a
reduction over nine rounds of shared memory; it now issues its loads together and lets each wave
add up its own part. It also sums the preceding product's partial results itself.

<a id="item-5"></a>

## 5. Scalar loads of data another kernel has just written are not reliable here

Where every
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

<a id="item-6"></a>

## 6. One hang after those fixes, and it took the machine down

A 7,063-token prompt in batches
of 32 with the 8-bit cache hung about 1,200 tokens in; the same prompt had just passed in
batches of 128 (both caches) and of 32 (half-precision cache). The kernel driver's reset of the
queue failed this time, the full GPU reset that followed ended in a machine check, and the
machine rebooted. Which kernel hung is not known (the run was not traced).
It happened again three hours later (and a fourth time in the evening, in a control run of
the wave-size tests of [item 12](#item-12)), the same way to the end: a 96-token batch at the start
of an empty context, with the matrix instructions switched off (`GFX_NO_WMMA=1`), in the
third of three short runs. So it is not a matter of depth. What the two runs share is the
portable batched kernels: the first had the 8-bit cache, whose attention has no
matrix-instruction kernels, the second had nothing else. See [item 12](#item-12).

<a id="item-7"></a>

## 7. A step that waits for the one before it costs about 4 us, whatever it does

A token is
about 650 such steps (`gfxi bench` prints the count), 2.6 ms of the 21. Leaving kernels out of
the pass (`GFX_SKIP=name,...`, which the per-kernel profile cannot show because it submits
every kernel separately) gives 18.0 ms for the matrix products alone, 915 GB/s, which is what
the plain memory-read benchmark reaches. Summing the partial results inside the kernels that
read them removed 290 dispatches per token and bought 0.2 ms, because four sums side by side
were one step, not four. So single-token generation is within a few percent of what this
design can do; what is left is fusing whole steps (the delta-net's three, attention's five).

<a id="item-8"></a>

## 8. Loops that load and compute element by element wait for memory once per element

The
feed-forward activation did (one lane per 16 elements, in a loop): 10 ms of a 130 ms batch.
Issuing a lane's loads first and computing after, and adding up the product's partial results
and writing half precision in the same kernel: 2 ms.

<a id="item-9"></a>

## 9. A few tokens at once cost three single tokens, until their products were split too

The
portable batched kernels had no column split, so a batch of 2 to 8 tokens took 60 ms. With
it, 4 tokens take 28 ms (1.3 single tokens). That matters for short prompts and is what
speculative decoding needs: checking three guessed tokens for a third more than computing one.

<a id="item-10"></a>

## 10. Guessing from the context is where generation can be much faster

One token is bound by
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

<a id="item-11"></a>

## 11. Deep in a context, attention was most of a prompt batch, and it is a matrix product too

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

<a id="item-12"></a>

## 12. In waves of 64 some kernels did not always compute the same thing twice; in waves of 32 they do. The cause was the card's undervolt

Nothing in the engine is random, so the same prompt must give the same bits every
time. It did not: separate runs of a 1,513-token prompt on the portable batched kernels
differed in about one run in four, by about 1e-3 in the logits, and so did token-by-token
runs now and then. `gfxi test-repeat` (the same prompt several times in one process, the
linear-attention state and the logits compared bit for bit) shows a deviating run starting
in one layer, with all earlier layers identical: sometimes every value of the layer slightly
off (one wrong value upstream, spread by the normalisation), once one attention head.
What it was not: the scalar loads of [item 5](#item-5) in the matrix kernels (their inputs read through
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
([item 6](#item-6)), which made them look like the same fault, but a fifth came at 60 mV, in waves of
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

<a id="item-13"></a>

## 13. The delta-net state update was one token's chain long

With one lane per state column
(128 registers, the key and query through scalar loads waited for in turn) a token took
1.4 us in every layer, 9 ms of a 117 ms batch, on a card where most lanes were idle: there
are 5,120 columns per layer. Two lanes per column, 64 elements each, that add their halves
of the three sums once per token (`subgroupClusteredAdd`), with the key and query as vector
loads issued 16 elements ahead: 1,112 to 1,128 tok/s. An intermediate version that only
stopped holding the key between two passes changed nothing.

<a id="item-14"></a>

## 14. Rows a whole number of pages apart evict one another

Batches of 256 were slower per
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

<a id="item-15"></a>

## 15. The card has about a hundred scalar registers, and the small-batch kernel wanted 128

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
edge of its tune ([item 12](#item-12)), and in waves of 64 the same batch takes 25.3 ms. Whether the
new kernels are as sensitive as the old ones has not been measured on an undervolted card.
(Item 23 found what the wave size was doing there, and gets it in waves of 32.)
Two things follow from the cheaper small batches. A batch in the middle of a prompt no
longer computes logits nobody reads (the output projection is a gigabyte, 1.4 ms: 24.9 ms
for a batch of 4 instead of 26.2). And a lookup guess may be 16 tokens instead of 8, its
length doubling from 4 while the guesses hold: the rewrite of a 70-line file went from 202
to 251 tok/s (41 without lookup, the same bytes), a review that quotes from 49 to 50, and
an essay with nothing to copy stayed at 43.4.

<a id="item-16"></a>

## 16. Attention for one query reads its weights through the scalar path again

The two
portable attention kernels had been given vector loads for the query and for the weights
(the same address in every lane, `volatile` to force it) after the scalar loads were blamed
for wrong values and for hangs with batches of 64 queries; that was on the undervolted
card, before [item 12](#item-12) found the undervolt. A vector load of one value occupies the memory
path like any other, six of them per four positions in the value sum, next to the one
load that fetches data. For a single query, where it never failed, the kernels
(`attn_score1`, `attn_vsum1`) use the scalar path again: the query 16 dimensions of two
heads at a time, as in [item 15](#item-15), and the value sum with 8 positions per step (16 with the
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

<a id="item-17"></a>

## 17. The 8-bit cache got the matrix-instruction attention too, and is then the faster cache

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
this cache ([item 16](#item-16)), and by 3.3e-3 from the half-precision reference, as the old ones do
(3.0e-3 to 3.6e-3).

<a id="item-18"></a>

## 18. Loading was one thread walking the file the wrong way

llama.cpp answered 4.2 s after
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

<a id="item-19"></a>

## 19. Inkling on the card: right at once, and slow in six small kernels

The Inkling engine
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

<a id="item-20"></a>

## 20. Inkling prompts: an expert's weights once for all the tokens that chose it

A batch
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
| the small kernels of [item 19](#item-19) | 447 |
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
average) and one of 2,048 would. (Built since, [item 22](#item-22): they pay from 16, and the 512 of the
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

<a id="item-21"></a>

## 21. Lookup decoding for Inkling, and what a mixture of experts does to "the same output"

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

<a id="item-22"></a>

## 22. Inkling prompts on the matrix instructions, in batches of 2,048

Item 20 ended on
an estimate: the matrix instructions would pay for an expert from about 40 of a batch's
tokens. They pay from 16. And the batches of 512 of that item's table had never run: the
guard that keeps a submission under two seconds ([item 6](#item-6)) assumed the other model's 1.5 ms
per token and cut every pass at 256. What changed, with a 5,318-token text in the default
batch (tok/s; this file's first 17,000 bytes, `gfxi run -n 1`):
| Step | 256 | 2,048 |
|---|---|---|
| as [item 20](#item-20) left it | 1,407 | (two passes of 256 per 512: 1,515) |
| experts on the matrix instructions (`xw_*`, the `XW` build of the kernel of [item 9](#item-9): a workgroup has 32 rows of one expert and up to eight tiles of 16 of the pairs that chose it, so an expert is decoded once per 128 pairs instead of once per 16; the sort makes the groups and puts their places first; the inputs are copied to the places in half precision, `ink_gather`, because the instruction reads a tile's rows a fixed stride apart) and passes of up to 2,048 tokens (the sort takes 16,384 pairs: its lanes are [segment of the pairs][expert] and walk their segment twice, to count and to place; a pass of more than 128 tokens goes to the card as four submissions, `Program::split`) | 1,631 | 2,508 |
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
prompt speeds of items [19](#item-19) and [20](#item-20) are of benchmark tokens; on text the engine of [item 20](#item-20)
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
(the five hangs of [item 6](#item-6) all ended in a reset that did not return).
Where a pass of 2,048 benchmark tokens goes now (655 ms in separate submissions): the
experts' products 225, 187 of them on the matrix instructions (3.1 * 10^13 multiply-adds
per second, about what the other model's matrices reach), the attention matrices 78
(3.4 * 10^13), the controllers 57, the window layers' attention 86, the full layers' 50,
and the convolutions, routing, sorting, mixing, activation, tables and copies 150.
Through the server the rewrite request of [item 21](#item-21) is 1,418 prompt tokens in 0.6 s and
1,300 generated at 80 tok/s, 156 with lookup.

<a id="item-23"></a>

## 23. Small batches again: what they wait for is load instructions

llama.cpp's current
build (b12930) was measured on both models at every batch size from 2 up, with the last
token's logits after every batch as llama-bench computes them. It led in more rows than
the one known: this model's prompts in batches of 4 (158 tok/s against 152) and, never
measured before, of 3, 5 and 6 (still behind after the three steps below: 122.7 against
121.1, 172.4 against 162.7, 194.1 against 193.4); Inkling's in batches of exactly 16 (366
against 350) and of 5; and it was level at 2 (83.6 against 83.8). What changed, batches of 4 over 512 tokens:
| Step | tok/s |
|---|---|
| as it was | 152.2 |
| more workgroups per product: the columns split for 640 waves instead of 320, and for 2,000 instead of 1,024 with the formats that decode through a table ([item 15](#item-15) had found the same for tiles of 8 and 16; without the logits 148.6 to 161.4) | 152.5 |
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
(Inkling's are benchmark tokens for both engines, which [item 22](#item-22) shows to flatter this
engine from 256 up; on text it is 1,886 against 1,408 there.) Neither engine is monotonic:
llama.cpp drops from 230 at 8 to 123 at 9, this engine from 316 at 16 to 234 at 17, where
the matrix instructions begin and a pass costs 73 ms whatever it carries (the portable
kernels would give 199 at 17). The lookup rewrite in the [comparison table](performance.md) went from 246 to 259
tok/s by the way, the same bytes.

<a id="item-24"></a>

## 24. A table of sixteen levels is a polynomial

With the small batches within two milliseconds of a single token, what is left is the single
token, and the kernels alone (`gfxi bench`, a 34816x5120 matrix, card at stock) showed where:
Q4_K read at 873 GB/s and IQ4_XS at 650, and 3.1 GB of this file is IQ4_XS. An IQ4 weight is
one of sixteen levels that follow no rule (-127, -104, -83, ... 89, 113), and the kernel picked
each out of two 64-bit constants: a compare, two selects, a 64-bit shift, a mask and a
conversion per weight. A polynomial of degree 4 passes within 0.433 of all sixteen, so
rounding it gives them exactly: a byte to a float, four multiply-adds, one rounding.
| | before | now |
|---|---|---|
| IQ4_XS kernel alone | 650 GB/s | 756 |
| IQ4_NL kernel alone | 686 | 805 |
| Generation | 45.6 tok/s | 46.9 |
| Generation, 30,000 tokens in | 40.6 | 41.5 (8-bit cache: 43.2) |
| Prompt, batches of 4 / 8 / 16, logits after each | 159.9 / 252.5 / 316.4 | 165.9 / 262.7 / 327.6 |
| Lookup, the rewrite | 259 | 267, the same bytes |
The matrix instructions' batches do not change (1,240 tok/s at 256: their decode is a small
part of a pass). The logits are the same to the last digit of every comparison, as they
should be for the same weights. The least-squares fit of degree 4 leaves 0.476, too close to
a half for comfort; the coefficients in the kernel are a minimax fit. Degree 3 misses by 0.98.

<a id="item-25"></a>

## 25. Qwen 4 on the card: a token is 750 small steps

The Qwen 4 engine was written away from this machine and had only run on Mesa's CPU driver.
On the card it was right at the first run (1.9e-4 from its reference on a short prompt, as
on the CPU driver) and slow: 99 tok/s generated and 1,130 tok/s for prompts with `UD-IQ2_XXS`,
where llama.cpp b13004 does 152 and 3,645.

**Prompts** first, with what [item 20](#item-20) and [item 22](#item-22) had built for Inkling:
a batch's (token, expert) pairs sorted by expert, each expert's weights read once for the
tokens that chose it, on the matrix instructions from 13 pairs up. The n-gram embedding's and
the indexer's matrices are BF16 in the file and were on a fallback kernel, 23% of a pass;
half precision became a format of the quantised kernel family. The stream mixers' low-rank
products went to the matrix instructions too. That gave 2,800 tok/s.

**Generation** is not bound by memory here. A token reads 8 of 256 experts per layer, a few
hundred MB, and what it costs is the number of steps that each wait for the one before:
40 layers with two blocks each, and around every block a stream mixer (a norm over four
streams, a low-rank product down, an activation, a product up, the mixing, the residual),
81 mixers of eight steps. They are four steps now: the residual and the next mixer's norm
are one kernel (`q4_resnorm`), the activation and the mixing add up the column segments of
the product before them themselves instead of a step that only sums, and for a single token
the up product does the mixing (its matrix is stored with rows by element and stream, so one
workgroup has the four streams of an element). The router was one workgroup per token
walking 256 rows; it is a product in 16 column segments and a pick. The shared expert is
recorded beside the routed ones instead of after them.
| `gfxi bench`, stock | first run on the card | after the prompt work | now | llama.cpp b13004 |
|---|---|---|---|---|
| Generation, `UD-Q4_K_S` | | 98.0 tok/s | 169.4 (5.90 ms; 1,036 dispatches, 754 of them waiting for the one before) | 126.9 |
| Generation, `UD-IQ2_XXS` | 99 | 101 | 174.1 | 152.4 |
At 5.9 ms for 754 dependent steps a step is 7.8 microseconds, and a step that does nothing
costs about 4 ([item 7](#item-7)): half of a token is still waiting, so the next gain is
fewer steps again. (Ten of them went with the block selection below: 172.7 and 178.0 tok/s.)

**Two choices, not one, fall either way.** [Item 21](#item-21) found that an expert chosen by
a margin of 1e-6 is not chosen on another kernel path, and `gfxi compare --follow` lets the
reference take the device's experts. With that, a 565-token prompt is 2e-3 from the
reference where it is 5e-2 to 8e-2 without. The tiny test model then failed in a way that
looked like a kernel error: with experts on the matrix instructions from one tile instead of
two, the tokens after an 87-token batch were 9.6e-2 off. Seven switches each made it pass or
fail; what settled it was that two configurations with no kernel in common failed with the
same 9.62e-2. A rounding error does not repeat to three digits across kernels, a decision
does. Qwen 4's sparse attention chooses the blocks of the context a query attends to, by an
indexer's score, and in the random model one block was chosen by 2e-4. The reference now
reports its narrowest block choice beside the narrowest expert choice and with `--follow`
takes the device's blocks too. The real model's indexer decides by margins down to 5e-7
once the context exceeds its 2,048-position budget.

**Guessed tokens.** What a wrong guess leaves wrong in this model is the delta-net state, as
in Qwen 3.8, and the history of the n-gram embedding's convolution; both are put back and
the history is moved on by the tokens kept (`q4_guess_replay`). Guesses are up to 16 tokens,
below the matrix instructions' batches.
| 1,200 tokens, rewriting a 70-line file with one name changed | without | with lookup |
|---|---|---|
| `UD-Q4_K_S` | 154.2 tok/s | 634.3, the same bytes (82 guesses of 1,125 tokens, 1,105 right) |
| `UD-IQ2_XXS` | 159.4 | 579.8, the same bytes |
The same bytes are luck of this prompt, for the reason in [item 21](#item-21); on the device
guesses against single tokens are 6e-5 over 40 tokens and 0.3 over 2,400, somewhere in which
an expert fell the other way. With the reference following (`--follow --guess`, 2,815 tokens
in 392 groups, every other with a wrong token) every group is within 2.5e-3 except one at
2.2e-2. That one is a token, not a fault: plain batches are 4.8e-3 from the reference there
and 1.0e-3 beside it, and a batch and a guess from the same state with the same experts
differ by 1.3e-5.

**Attention with a mask on the matrix instructions.** The batched attention of
[item 11](#item-11) is two products with a softmax between them, and the softmax is where
the sparse attention's block mask goes (`attn_soft_hm`); until then Qwen 4's batches used the
one-position-per-lane kernels. A 5,476-token text, `UD-Q4_K_S`, as it was then:
| Batches of | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| one position per lane | 2,698 tok/s | 3,129 | 3,260 | 2,992 |
| matrix instructions | 3,009 | 3,556 | 3,700 | 3,380 |
| context that fits beside the weights (24 GB, desktop running) | 98,304 | 90,112 | 75,776 | 47,104 |
It costs precision, which it did not for the other models: 2,815 tokens deep, in batches
of 1,024 and with the reference following, 4.6e-3 to 9.6e-3 against 2.7e-3 to 3.1e-3 on the
old kernels, the top token the same throughout. Left on, with the switch
`GFX_NO_ATTN_WMMA=1`. The default batch for this model is 512: 1,024 is 9% faster in the
end and costs 14,000 tokens of context on the 4-bit file. On that file 2,048 is slower than
1,024 and on the 2-bit one it is the fastest (4,416 tok/s), so the nearly full card is the
likely reason; it was not looked into.

**The choice of blocks was one workgroup per query.** Nothing above had been measured
beyond 5,476 tokens. 30,000 tokens in, generation was 61 tok/s where llama.cpp does 116:
the kernel that scores the context's blocks for a query and takes the best 512 did all of
it in one workgroup, 7,500 blocks of 512 multiply-adds each on four waves of a card that
runs hundreds, 1.25 ms in each of the ten sparse layers. The scores are a kernel of their
own now, a lane per block and as many workgroups as the context has blocks (`q4_idx_score`,
its size set per batch like the attention kernels'), between one that prepares the query
and one that only chooses. And while a context is within the budget of 2,048 positions
there is nothing to choose: that pass is recorded without the indexer's query, the choice
and the mask.
| `UD-Q4_K_S`, benchmark tokens | before | now | llama.cpp |
|---|---|---|---|
| Generation, 30,000 tokens in | 61.2 tok/s | 128.8 | 115.6 |
| Prompt, a batch of 512 at 30,000 | 1,976 | 2,548 | |
| Prompt of 30,000 tokens, batches of 512 | 2,616 | 3,223 | 2,812 |
| Generation at the start (744 dependent steps instead of 754) | 169.4 | 172.7 | 126.9 |
The same blocks are chosen: against the reference, every step of two long comparisons has
the error of the old kernel to the last digit. What is left of the depth is attention
itself, which still computes scores and value sums over all 30,000 positions and lets the
softmax drop all but 2,048: 40% of a prompt batch there.

**Sixteen page faults per token.** Two runs of the same build gave 4,168 and 3,830 tok/s
half an hour apart, and llama.cpp had been run in between. Its load reads the whole 10.7 GiB
n-gram table; this engine maps the file and reads 16 rows per token from wherever they are,
8,000 page faults for a batch of 512. With the whole file in the page cache a fault maps
the cached pages around it as well and costs 2 microseconds, a tenth of the batch; with
only the touched pages cached it is cheaper, and with none each is a read from the disk.
A batch's rows are fetched by 16 threads now:
| 2,048 benchmark tokens, batches of 512, `UD-Q4_K_S` | one thread | 16 |
|---|---|---|
| table wholly in the page cache | 3,830 to 3,990 tok/s | 4,450 |
| only the pages touched before | 4,258 | 4,469 |
| table not in the cache (first run) | 398 | 1,776 |
The same state of the cache explains a figure for Qwen 3.8 that looked like a regression
for ten minutes: 441 tok/s instead of 1,260 in the run right after its file had been
pushed out of the cache by another model's, 1,260 again in the next (its token embeddings
are rows read from the mapped file as well).

**Waves of 8.** The kernels written on the card had only run on the card, and the pull
request's first CI run, on Mesa's CPU driver, gave NaN in every step. A subgroup there is 8
lanes, not 32 or 64: the routing kept one partial sum per subgroup in an array of 16 and has
32 subgroups there, and three kernels summed clusters of 16 lanes, which a subgroup of 8
cannot hold (their sums go through shared memory on such a driver now). The CPU driver is
unpacked from the distribution's package for local runs since
(`VK_DRIVER_FILES=<its icd.json>`).

**Where it stands** (`UD-Q4_K_S` / `UD-IQ2_XXS`, a 5,476-token text; [performance](performance.md#qwen-4)):
| Batches of | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| gfxi | 3,240 / 3,279 tok/s | 3,911 / 3,911 | 4,278 / 4,278 | 3,829 / 4,416 |
| llama.cpp b13004 | | 3,444 / 3,173 | 4,006 / 3,711 | 4,194 / 3,901 |
`gfxi bench` and `llama-bench` feed arbitrary tokens, which share fewer experts than text
and stay at the start of a context; `gfxi bench --text <file>` takes a text's tokens. On
this model the two differ less than expected (4,464 against 4,171 tok/s for the first
2,048 tokens), and llama-bench's default run reports 1,421 to 1,644 tok/s for the 4-bit
file's prompt where `-n 0` gives 3,867, which is the figure to compare with.

**And a regression in another model, found by a line that should not have changed.** The
check after a refactoring ([development](development.md)) compares checksums of the other two
models' outputs; one prompt of Qwen 3.8 had 1,267 tokens instead of 1,256. The chat format
was detected by the template speaking of a "Reasoning effort", which Qwen 3.8's template does
too, so Qwen 3.8 got Qwen 4's system turn. It is detected by the level being a variable in
the template now, with a unit test on both.

<a id="item-26"></a>

## 26. Qwen 4's sparse attention, computed over what it chose

[Item 25](#item-25) left attention as the cost of depth: the indexer chooses 2,048 positions
for a query, and the kernels still scored all 30,000 and summed all their values, for the
softmax between them to drop the rest. 30,000 tokens in, that was 88 of the 220 ms of a
512-token batch and 1.2 of the 2 ms a generated token cost more than at the start.

**One query** is the simple case: the kernel that chooses the blocks also writes the
positions as a list (the members of the 512 blocks, then the few positions after the
query's last whole block), and the score, softmax and value-sum kernels take entry *i* of
the list where they took position *i* (`_g`). Rows are 2,112 long whatever the depth.

**A batch on the matrix instructions** is not, because those kernels share their keys and
values among 16 queries: a tile of keys is multiplied with 16 queries at once, so a position
is either scored for all 16 or for none. What the queries of a tile have in common decides
whether that is worth anything, and `gfxi bench --blocks` counts it. On 30,208 tokens of
text, in the last batch:
| Blocks, of 7,552 | |
|---|---|
| chosen by one query | 512 |
| chosen by the 16 queries of a tile between them | 1,711 to 2,286, about 1,900 |
| the same in groups of 8 blocks (what skipping whole workgroups of 32 positions would need) | 505 to 714 of 944 groups |
| chosen by the 512 queries of the batch | 6,291 to 6,795 |
Neighbouring queries choose alike, but not the same: a tile needs a quarter of the context.
So there is a list per tile (`q4_idx_union`, the union of the 16 choices from their bit
masks), the lanes of the score kernel fetch their keys by it and those of the value-sum
kernel copy the value rows into shared memory by it, and the softmax, which already masked
by query, masks within the list. Skipping workgroups without a list would have saved a
third of the work; a list per query would have computed every key tile for one query
instead of 16.

The lists' lengths are known on the card only, and the host decides how many queries are
scored at once from the length of a score row. That decision moved to the card for these
passes (`q4_attn_plan`: the sub-batches and the workgroup counts of the four kernels, from
the longest list of the batch); the pass is recorded with as many sub-batches as rows of
whole length would need, 32 for a batch of 512 at 30,000 tokens, and those the shorter rows
leave without queries are dispatched with no workgroups.

**The choice of blocks was the largest cost of depth after that**, 0.89 ms of a token's
1.2. It finds the 512th largest of 7,500 scores by their bits, eight bits per pass, and in
each pass one lane walked the 256 counts to find the bin; then every lane added up the
counts of all lanes before it to know its rank among equal scores. Both are sums over a
shared array of 256, and both are two levels now: 16 lanes add up groups of 16, and every
lane gets what it needs from 30 values. The scores are loaded eight at a time, their loads
issued together ([item 8](#item-8)). 88 us per query and layer became 49, with the list
written; for a batch of 512, 3.6 ms became 1.5. The logits of a 30,000-token text are
bit-identical with the old kernel.

**Lists per tile do not pay in a short context.** At 5,120 tokens a tile chooses 910 of
1,280 blocks between its queries, and the kernels that go by a list are the slower ones per
position: a 5,476-token text in a context of 8,192 was 1% behind (3,856 against 3,884
tok/s in batches of 512). In a context of 32,768, which has room for more queries at once,
it was level at 4,500 tokens and ahead from 6,800 on. Batches use the lists once the
context is longer than three budgets, 6,144 positions, and mask until then. One query
always goes by its list: 6.27 against 6.54 ms per token at 2,600 tokens.

| `UD-Q4_K_S` (`UD-IQ2_XXS`) | before | now | llama.cpp |
|---|---|---|---|
| Generation, 30,000 tokens in | 128.9 tok/s (133.1) | 153.8 (159.6) | 115.6 |
| Generation at the start | 172.7 (178.0) | 173.0 (178.1) | 126.9 (152.4) |
| Prompt, a batch of 512 at 30,000 | 2,598 | 3,941 | |
| Prompt of 30,000 benchmark tokens, batches of 512 / 1,024 | 3,358 (3,340) / 3,517 | 3,711 (3,733) / 3,980 | 2,812 |
| Prompt, 30,663 tokens of text, batches of 512 / 1,024 | 3,126 / not measured | 3,637 / 4,029 | |
A token at 30,000 costs 0.72 ms more than at the start now, 0.49 of it the choice of
blocks. In a batch there the four attention kernels are 8 ms of 130 (88 before), and the
indexer's scores, 512 queries against 7,500 block keys in single precision with a lane per
block, are 7.

**What "the same result" means that deep.** Two runs of the 30,663-token text that differ
in anything, the batch size or which attention kernels ran, end with logits 7e-2 to 9e-2
apart (the lists against the mask 7.2e-2; the mask against the one-position-per-lane
kernels 8.2e-2; the mask in batches of 512 against 1,024, 7.9e-2), the top token the same:
30,000 tokens of experts and blocks chosen by margins that rounding decides
([item 21](#item-21)). So the check is the reference following the device's choices
(`--follow`), which is slow that deep: 7,277 tokens of text in batches of 512 (half an
hour of the reference), 1.0e-3 to 2.9e-3 in every step after the first; single tokens to
2,815 positions, 3.3e-3 where the lists are in use; the 8-bit cache 9.2e-3. Guessed tokens
against a batch and against single tokens at position 2,300 on the device: 6e-6 to 8e-6.

**And one token where half precision shows.** The first step of that comparison failed:
4.7e-2 after token 511 of this file's own text, the top token the same, and 3.1e-2 and
3.7e-2 for two tokens generated from there, in a pass that chooses no blocks and uses no
list. The batches after it are at 1e-3 to 3e-3 again, so it is that place in the text and
not the state. The commit before this work gives the same figure to the last digit. It is
the half precision of the batch kernels, at a token that is sensitive to it:
| The first 512 tokens, then two generated | error after token 511 |
|---|---|
| one batch of 512 | 4.7e-2 |
| batches of 256 / 128 | 3.4e-2 / 1.7e-2 |
| one batch, attention not on the matrix instructions (`GFX_NO_ATTN_WMMA=1`) | 7.3e-3 |
| one batch, experts not on them (`GFX_Q4_NO_XW=1`) | 1.5e-2 |
| one batch, nothing on them (`GFX_NO_WMMA=1`) | 3.2e-3 |
| token by token | 3.0e-3 |
[Item 25](#item-25) had found 1e-2 at most, on another text. The queries and the softmax
weights of the batched attention are half precision, and so are the experts' inputs; which
of them this token needs more of was not looked for. Open ([roadmap](roadmap.md)).
`gfxi compare` has `--ctx` since, to repeat the first batches of a long comparison with
the buffers of the long one. (A test file cut to 1,750 bytes for the same purpose had 495
tokens, and so did not contain the token.)

<a id="item-27"></a>

## 27. Qwen 4's n-gram table off a cold disk

The table stays in the mapped file ([item 25](#item-25)), and the first prompt after it has
left the page cache ran at a third of the speed. Four things were tried, on a text of 5,476
tokens in batches of 512 (`UD-Q4_K_S`, 3,911 tok/s with the table cached), the table
dropped from the cache before each first run:

| | first run | read from the disk |
|---|---|---|
| as it was | 1,339 tok/s | 625 MB |
| the mapping marked as read at random (`MADV_RANDOM`) | 1,717 | 229 MB |
| and a batch's rows asked for before they are read (`MADV_WILLNEED`) | 1,784 | 229 MB |
| a thread walking the mapped table in the background | 138 | all of it |
| a thread reading the table's file in the background, waiting during row fetches | 1,717 | what it gets to |

- **The hint is the gain.** A page fault in a mapped file reads the pages around it too,
  nearly three times what the rows need here.
- **The disk is the limit after that.** A test program reading random pages of the file
  gets 5,200 reads a second with one thread and 39,000 with 16, 64 or 256 (an SSD under
  LUKS); the text needs 58,000 pages. Asking for a batch's rows ahead therefore changes
  nothing, and costs 1.4% with everything cached (3,856 tok/s), so it is not in.
- **Reading the whole table is cheap in sequence**, 25 s at 451 MB/s, and that is what the
  background thread does. Through the mapping it was a disaster: the row fetches waited
  behind it for as long as it ran (40 s cold, and 1.5 s more on the next run with every
  page cached). Reading the file with `pread` does not touch the mapping, and the thread
  waits while a batch fetches its rows, so the first prompt is as fast as without it
  (30,663 tokens cold: 1,914 and 1,921 tok/s).
- **What it buys** is every later text. After that cold prompt of 16 s the thread had 5.1 GiB
  of the table cached instead of 0.9, and a different text ran its first time at 2,489
  instead of 2,402 tok/s; after 25 s of idle time there is nothing left to read.
  `GFX_Q4_TABLE_LAZY=1` turns the thread off, `GFX_Q4_TABLE_AROUND=1` the hint.

<a id="item-28"></a>

## 28. Qwen 4's small batches: the experts unsorted

Found while costing the multi-token-prediction block: a guess of two tokens took 8.6 ms
where one token takes 5.8, and a guess is only worth its second token if the pair costs
little more than one. The profile of a batch of two against a single token (net of the
dispatches' own time) had everything level or lower except the experts, 3.03 ms against
1.47. A batch sorts its (token, expert) pairs by expert so that each expert's weights are
read once for all its tokens ([item 25](#item-25)): a sort, tile lists and indirect counts,
240 more steps per pass, and with two tokens there is nothing to share. The path of the
single token, one pair at a time, takes any number of tokens.

| `UD-Q4_K_S`, tok/s by batch size | 2 | 4 | 8 | 16 | 32 | 48 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| sorted by expert | 240 | 425 | 588 | 764 | 1,348 | 1,773 | 2,063 | 2,856 |
| a pair at a time | 297 | 500 | 787 | 1,103 | 1,551 | 1,709 to 1,814 | 1,980 | 2,261 |

The pairs are sorted from 48 tokens on now (`GFX_Q4_GROUP_MIN`; on the 2-bit file sorting
is 12% ahead at 48 and 4% behind at 32). Below that the shared expert also runs beside the
routed ones step by step, as the single token's does (2% more).

- A guess of two tokens: 7.0 ms (was 8.6), of four 8.1 ms.
- The rewrite with lookup, whose guesses are batches of up to 16: 752 tok/s (was 639), on
  the 2-bit file 725 (was 584). The text is the same.
- Checked against the reference in batches of 2, 8 and 48: 7.2e-4, 6.4e-4, 1.8e-3.

`gfxi bench --guess N` times a guess of N tokens, all right and wrong from the second.

<a id="item-29"></a>

## 29. Qwen 4's own guesses: the multi-token-prediction block

The file ends with a block the engine skipped: one more attention layer (`blk.40`, with its
own indexer, experts and output mixer) and a projection in front of it. It reads the *next*
token's embedding together with the four streams the trunk left at the token before, and
predicts the token *after* the next. llama.cpp uses it as the draft of speculative decoding
(`--spec-type draft-mtp`), and this engine already checks guessed tokens for the lookup
([item 10](#item-10)), so the block is a second source of guesses: `gfxi run --mtp`,
`gfxi serve --mtp`.

**What it is worth was measured first**, with llama.cpp (b13004, `UD-Q4_K_S`, three chat
tasks of 400 tokens at temperature 0): one draft token per step is accepted 87%, 75% and 90%
of the time (code, prose, a rewrite) and lifts its generation from 126.5 to 160, 152 and
167 tok/s; three drafts per step are accepted 38%, 33% and 54% and give 135, 132 and 172.
So: one draft. And a draft only pays if two tokens cost little more than one, which is what
[item 28](#item-28) came out of.

**How it runs here.**
- The block's attention has a cache of its own and has to see every position. Its layer is
  therefore appended to every pass, prompt batches included, on streams of its own:
  `q4_mtp_in.comp` normalises each token's embedding and the trunk's streams one position
  back (the last position of the pass before is kept as state), one product over all
  (token, stream) rows projects the pairs, and the layer is the trunk's own recording
  (`q4_layer`, split out of `record_qwen4` for this; the checksums of `test-repeat` did not
  change).
- A draft is then one small pass: the block for the token just sampled, its output mixer
  and the output projection, 0.9 ms, most of it the projection's read of 413 MB. Its first
  choice is checked together with the sampled token as a guess of two (7.0 ms; 5.8 for one
  token). A wrong guess costs 0.3 ms more and nothing else: the block attends backwards
  only, and the streams it pairs the next token with are taken from the kept token's row.
- The sampler is asked for every token in the same order, so the text is the same as long as
  the logits are: a pass of two tokens rounds differently from a pass of one, and where two
  logits are nearly equal the text can go the other way ([item 30](#item-30) has a case).

| `UD-Q4_K_S`, 400 tokens, tok/s | plain | `--mtp` | guesses right | llama.cpp, plain / MTP |
|---|---|---|---|---|
| code | 164.6 | 208.7 | 179 of 220 | 126.5 / 160.0 |
| prose | 164.3 | 193.2 | 163 of 237 | 126.3 / 151.9 |
| the notes of item 25, rewritten | 163.0 | 219.8 | 194 of 206 | 126.7 / 166.8 |
| `UD-IQ2_XXS`: code / prose | 167.2 / 165.1 | 213.9 / 204.7 | 173 of 227 / 165 of 235 | not measured |

The 70-line rewrite of the lookup test: 210 tok/s with the block alone (600 guesses of 600
right; 155 plain), 739 with lookup and the block (747 with lookup alone: where lookup has a
guess the block is not asked, and its layer in every pass costs 1%). Through `gfxi serve`
(a 300-token reply to the code task, then a second turn on the cached conversation): 169
to 218 tok/s, and 413 to 435 where lookup carries most of the reply; the same replies.
(Those guesses were paying for a full card: 265 to 269 since [item 33](#item-33).)

**What it costs.** 0.55 GiB more weights on the card and a cache for a 41st layer: the
largest context beside the 4-bit file falls from 90,112 to 60,416 tokens (80,896 to 51,200
since [item 33](#item-33)). Prompts are 3 to
4% slower (4,440 to 4,302 tok/s on 2,048 benchmark tokens, 3,900 to 3,751 on the text), a
token that is not guessed 2.6% (5.79 to 5.95 ms). So it is a switch, off by default
(on where the context allows since [item 34](#item-34)).

**Checked.**
- The CPU reference has the block (`Qwen4Ref::draft`), and the tiny test model has one too,
  with a numpy version of it in `tests/test_qwen4.py`: 3.5e-5 between the two.
- The card against the reference, the reference taking the card's choices of experts and
  blocks (`gfxi test-mtp`): 5.6e-4 over 59 positions one token at a time, 1.8e-3 after a
  prompt in batches of 64, and the same 5.6e-4 with the tokens evaluated as guesses, right
  and wrong in turn. Past 2,300 positions,
  where the block's own attention chooses blocks, after a prompt in batches of 512 and as
  guesses: 6.5e-3 at 33 positions (the trunk's own logits are 6.9e-3 off there). No first
  choice differs in any of these.
- On real text the reference's block agrees with the trunk's first choice at 72% of 349
  positions of this repository's README (it was never trained on being forced along a
  text; on the model's own output it is the 69 to 94% of the table).

Not done: two drafts per step where the first is nearly always right (the rewrite), which
needs the block run on its own output; a gate on the draft's confidence (worth little:
a guess pays from a 23% chance of being right); `gfxi chat`, which has no guesses at all;
`gfxi plan` does not count the block.

<a id="item-30"></a>

## 30. Qwen 4's single token: a clock inside the pass, loads sent together, and the host's share

A token of this model is 2.96 GB of weights, which the card reads in 3.5 ms, and it took
5.8. The rest is the 744 steps that wait for one another, and the per-step profile could not
say where: with every step as a submission of its own it added up to 14.4 ms, and its
largest entries were not the pass's.

**A clock inside the pass.** `gfxi bench --timeline` records the same pass as one
submission with the device's clock written before every step (a timestamp query; the driver
writes it after whatever the step waits for). A step's time is then what passed until the
next step could start; steps that nothing waits for count for the one that is waited for.
It costs nothing measurable (5.45 ms with the clock, 5.43 without), and it runs on Mesa's
CPU driver.

**What it showed, and what was done** (`UD-Q4_K_S`, us per step):

| step, times per token | before | after | what |
|---|---|---|---|
| residual and norm (`q4_resnorm`), 78 | 4.7 | 2.8 | It summed 10 partial results, or 8 and 8 experts, in loops of `segs` and `used` rounds: each round's load was waited for before the next was sent. `q4_resnorm4` (single tokens and small batches) sends every load first, in loops of known length, and gives a lane four elements instead of sixteen |
| sums of partial results: `psum`, `dn_norm`, `dn_prep`, `act_pair`; 30 to 40 each | 2.0 to 4.0 | 0.5 to 2.5 | the same, eight loads (four segments) at a time, added in the old order: Qwen 3.8 and Inkling keep their checksums |
| the experts' gate and up projection, 40 | 20 | 15.5 | 128 workgroups that each walked all 2,048 columns alone, and took as long for two tokens as for one. `expertpair4`: each row's columns over four lanes, summed in shared memory before the activation. Only for a single token: from two on the plain kernel has waves enough and is faster (a batch of 8 at 818 tok/s against 792) |
| the mixers' activation (`q4_hcact`), 81 | 2.6 | 1.8 | fewer partial results to sum, see below |

**Fewer workgroups for Q8_0.** A single-token product is split over 320 workgroups, measured
on Qwen 3.8's 5,120-row matrices. This model's matrices are smaller and Q8_0 is cheap to
decode: with 160 a token is 5.41 ms instead of 5.56, and on the 2-bit file (whose large
matrices are Q4_K and Q6_K, and want the 320) 1 to 2% faster. So 160 for Q8_0 in this
engine only (`GFX_SEG_Q8`).

**The host's share.** `gfxi run` gave 164.6 tok/s where the pass alone gives 172.7. The
difference was `std::max_element` over 248,320 logits: 0.55 ms a token, a compare that waits
for the one before it. With `--mtp` it ran twice a step, on the trunk's logits and on the
draft's. Sampling with a temperature was 0.19 ms (the vocabulary as pairs, then a partial
sort). Now the largest logit of every block of 64 is found first, 16 maxima side by side
(vector instructions), and the candidates are the blocks with the largest maxima: 0.05 ms
either way, the same token (the first of equal logits; among equal logits a sampler with a
temperature now takes the lower token first, where the order was unspecified).

| tok/s | before | now |
|---|---|---|
| `UD-Q4_K_S`, the pass alone, start of a context / 30,000 tokens in | 173.0 / 153.8 | 186.4 / 165.3 |
| `gfxi run`, 400 tokens, code / prose / a rewrite | 164.6 / 164.3 / 163.0 | 180 / 180 / 178 (two runs between 172 and 180) |
| the same with `--mtp` | 208.7 / 193.2 / 219.8 | 231.6 / 222.7 / 238.7 (225.6 / 215.1 / 236.4 before the draft's coarse projection, below) |
| a guess of two / of four tokens | 7.0 / 8.1 ms | 6.6 / 7.7 ms |
| the 70-line rewrite, lookup / plain | 752 / 155 | 803 / 169 |
| `UD-IQ2_XXS`, the pass alone, start / 30,000 in | 178.1 / 159.6 | 203 / 183.8 |
| `UD-IQ2_XXS`, `gfxi run`, code / prose, plain | 167.2 / 165.1 | 189.6 / 191.1 |
| the same with `--mtp` | 213.9 / 204.7 | 231.6 / 223.4 |
| `UD-IQ2_XXS`, the rewrite, lookup / plain | 725 / 160 | 774 / 178 |

**The draft's projection.** With `--mtp` a step is the block's guess (0.87 ms) and a pass of
two tokens (6.8 ms with the block's layer in it). Two thirds of the guess is the output
projection, 417 MB of Q6_K, and all that is wanted of it is the largest logit, which need
not even be right. Q6_K keeps the two high bits of its weights apart from the low nibbles,
so `coarse_q6_k` reads the high bits and the scales alone, two fifths of the bytes, with the
nibble taken as 7 or 8.
- The largest coarse logit as the guess: 0.49 ms, and too coarse. It is another token than
  the whole projection's at 29% of the positions of a foreign text, and generation lost
  more guesses than the time was worth (code: 163 of 236 right and 217 tok/s, against 179
  of 220 and 224).
- So the coarse logits only choose candidates: the largest of every 256 (`q4_topwg`), whose
  970 rows are then computed exactly (`rows_q6_k`: the product kernel with a row number
  per lane), and the host takes the largest of those. 0.55 ms; another token at 8% of the
  foreign text's positions, nearly all of them where neither guess is the text's (102
  against 104 right of 199), and on the model's own output 176 of 223 against 179 of 220.
  Candidates from every 1,024: 0.52 ms and 15%; from every 64: 0.75 ms and 6%.
- The 2-bit file's output matrix is Q5_K, with one high bit: there the same scheme cost as
  many guesses as it saved time (232 against 232 tok/s on code, 219 against 222 on prose),
  so it keeps the whole projection.

`gfxi test-mtp` checks at every position that the guess is the best of its candidates, from
the coarse and the whole logits of the same position; the tiny test model's output matrix
is Q6_K for that. `gfxi bench --mtp` prints the guess's time both ways.

**A text that parted.** The prose task's 400 tokens with `--mtp` are no longer the bytes
without it. `gfxi run --near 0.02` names the place: at token 196 the two largest logits are
19.0097 and 19.0045 one token at a time, and 19.0064 and 19.0064 (1.1e-5 apart) where the
token came from a guess of two. The two passes differ by 3e-3 in a logit of 19 (2e-4 of it,
what `test-guess` and the reference comparisons measure), and that is more than the gap.
Before this item's changes both fell on the same side; the other five texts still do. So
"the same text" with guesses, from the lookup or from the block, holds for this model only
where no two logits are that close, as for Inkling ([item 21](#item-21)).

**Where a token is now** (5.43 ms; the timeline's sum by part): the delta-net layers'
products and state 1.57 ms, the experts 1.41 (shared expert included), the stream mixers
0.83, attention 0.63, the output projection 0.58, residual and norm 0.25. The large products
read at 800 to 840 GB/s, which is the card. What is left over the 3.5 ms of reading is
about 2.8 us for each of some 680 steps, and most steps are now near the 2 to 2.5 us that the
smallest ones take. Fewer steps is what remains: the mixer's down projection with its
activation (81 steps), the delta-net's three small steps as one (60), the choice of experts
(5 us, in one workgroup: every lane counts the logits ahead of its own).

Tried and not kept: eight lanes per row for the experts' projection (15.8 us, as four); a
lower bound on the columns per workgroup instead of a number of workgroups (1,024 columns:
5.75 ms); 96 workgroups (level with 160 on the 4-bit file, 12% slower on the 2-bit one when
it applied to every format).

<a id="item-31"></a>

## 31. Qwen 4 deep in a context: the choice of blocks, and a benchmark that measured ties

A token 30,000 tokens into a context cost 0.7 ms more than at the start, and
[item 26](#item-26) had put most of that on the choice of attention blocks. The timeline of
[item 30](#item-30) says where it goes, and that the number was not a real context's.

**`--skip` is the worst case.** `gfxi bench --skip N` moves the position over caches filled
with zeros. For Qwen 4 every block key is then zero and every block scores the same, so the
choice counts every score in each of its four passes and then ranks the ties: the case a text
never produces. `gfxi bench --text <file> -n <tokens> --deep` generates in the context the
prompt left. What follows is 28,672 tokens into a text (these notes), `UD-Q4_K_S`.

**The choice of blocks** (`q4_idx_pick_l`, one workgroup per query) is recorded beside the
attention's three products, which take 24 us alone; with it the step took 43. It read the
7,200 scores from memory seven times (four counting passes, one for the equal scores, two
that take), and beside 20 MB of products each of those loads queues behind theirs.
`q4_idx_take` gives a lane one word of 32 blocks, loads its scores once and keeps them in
registers; the passes are then register and shared-memory work. Its sums over the lanes come
from the subgroup's own (`subgroupExclusiveAdd`) and one total per subgroup, a pass is left
out once all scores of the bin found are taken, and the equal scores are ranked only if not
all of them are. The workgroup is 256, 512 or 1,024 lanes by the context's size. The step is
26 us again: the choice is hidden behind the products. Over a zero cache it still shows (35
us; every pass is 7,500 atomic additions to one counter).

**The scores** (`q4_idx_score`, a lane per block) took 11.4 us for 3.7 MB of keys. The loop
was over the key with the four heads inside: every four dimensions took four loads of the
query through the scalar path, 128 in all, each waited for. With the key in registers and a
head at a time the query comes 16 values a load: 9.3 us. A single query's scores are now
dispatched for the whole context (the kernel leaves the blocks it does not see) instead of
with a count read from the host's buffer: 0.8 us less.

**The indexer's two products**, of the keys and of the queries, were recorded one after the
other with their sums and the pooling between: five steps in a row. Side by side they are
three (4.6 us less per layer).

**The choice of experts**, at any depth: `q4_route_pick` let each of 256 lanes count the
logits ahead of its own, 64 loads of four from shared memory, and that counting was the step
(5.3 us; 2.8 with three eighths of it). A chosen expert is among the eight largest of its 32
lanes, so `q4_route_pick8` counts within the 32 first and the eight of each 32 among those 64:
24 loads instead of 64, 2.6 us.

| | before | now |
|---|---|---|
| One token at the start, the pass alone (`UD-Q4_K_S` / `UD-IQ2_XXS`) | 186.4 / 203 tok/s | 194.1 / 215.9 |
| 28,672 tokens into a text, the pass alone | 170.5 / 188.5 (with the old choice and dispatch) | 184.4 / 202.0 |
| The same by the timeline | 5.99 ms | 5.52 |
| `gfxi run` 28,772 tokens into the text | 166.4 | 182.5 (the same text) |
| Over a zero cache at 30,000 (`--skip`) | 165.3 / 183.8 | 180.2 / 200.4 |
| `gfxi run`, 400 tokens of code / prose / a rewrite | 178 to 180 | 183.7 / 185.3 / 182.7 |
| the same with `--mtp` | 231.6 / 222.7 / 238.7 | 237.1 / 222.4 / 244.6 |

(The prose task's acceptance moved from 168 of 231 to 165 of 235 with the experts' weights
summed in another order: its text has the near-ties of [item 30](#item-30).)

**Checked.** The new and the old choice give the same checksum of every query's blocks
(`gfxi bench --blocks`), over the zero cache, where every score ties, and at the end of the
text; the same 300 tokens after the text; the tiny models on the card and on Mesa's CPU
driver; the reference at the start of a context (6.5e-4, batches of two 3.0e-4, the 2-bit
file 7.7e-4).

**What misled.** Three experiments that timed the choice with part of it disabled gave
numbers that fitted no explanation: a kernel that computes something else also takes other
branches afterwards, and the kernels after it get other work. Leaving the kernel early at
successive points, with its loads kept alive, was what worked. And the tuning itself aimed
at the tie case for an hour before the benchmark was suspected.

Tried and not kept: the mixer's activation inside the up projection (`q4_hcact` as part of
`mixup`: every workgroup sums the 32 partial results for the 256 values and reads its input
from shared memory instead of through the scalar path: 6.2 us where the two steps take 5.7);
counting without a branch per score, adding 0 for those that do not count (slower: the
additions are what costs).

**The attention's products beside the indexer.** With the choice out of the way, a layer's
indexer was five steps in a row (its products 4.8 us, their sums 1.9, the keys' pooling and
the query's rotation 6.8, the scores 9.4, the choice with the attention's three products
beside it 26.4), and the first four hardly read memory. The attention's products wait for
none of them. So the key and value products (1.1 MB each) are recorded with the indexer's
two, and their sums are one step with its sums. The query's product is 18 MB and 22 us, as
long as its reading, and can be cut by rows: `vkCmdDispatchBase` starts a dispatch at a
given workgroup (`Program::dispatch_base`, `GpuModel::matmul_groups`; the pieces write the
same partial results, summed after the last). 55% of its rows go beside the rotation, the
rest beside the choice, which takes 12 us alone:

| us per attention layer | before | now |
|---|---|---|
| the indexer's products (now with keys' and values') | 4.8 | 7.0 |
| their sums | 1.9 | 2.0 |
| pooling and rotation (now with 55% of the query's product) | 6.8 | 12.9 |
| the scores | 9.4 | 9.1 |
| the choice (was: with the three products; now: with the rest of the query's) | 26.4 | 12.9 |
| the attention's sums | 1.5 | 1.2 |

A token there is 5.62 ms instead of 5.70. A piece beside the indexer's products (2.4 us
is too short for it) or beside the scores (which read 3.7 MB of block keys themselves) made
the pass slower, and so did all of it beside the rotation. The logits are the same bits as
with the products in their old place (`GFX_Q4_Q_WHOLE=1`): the same kernels sum the same
parts.

Not for the 2-bit file, whose query matrix is Q6_K: a workgroup of that product takes 16 us
for its columns however few rows are dispatched (the decoder's chain is its time, not the
reading), so two pieces were 32 us where the whole takes 24. And nothing at the start of a
context, where the indexer has no query to rotate and nothing to choose.

**The attention over the chosen positions** is five steps in a row after the products, 41.5
us a layer. Each was asked where its time goes by cutting it short or replacing its loads
with constants:

| us per attention layer, 28,672 tokens deep | before | now |
|---|---|---|
| prepare (normalise and rotate query and key, write the cache) | 5.3 | 4.2 |
| scores | 12.7 | 12.9 (7.1 after what follows) |
| softmax | 7.3 | 3.7 |
| value sums | 12.1 | 6.7 |
| adding them up | 4.1 | 2.8 |

- *Softmax* (`attn_soft_g`). A score with a list is three loads in turn: the list's entry,
  its block's word of the selection, the score. They sat behind the branches of a function
  that returns early, so each was waited for by itself: 48 waits in the two passes, where a
  softmax without a mask has two. Now eight entries are loaded together, then their words
  and scores, the mask is a selection, and the first pass writes the masked scores back for
  the second.
- *Value sums* (`attn_vsum1_g`). A row's place is two loads in turn (the entry, its page of
  the cache), then the row: three waits per step of eight positions. The entries are now
  read two steps ahead and the pages one: 9.5 us. And 33 segments of 64 entries instead of
  17 of 128: 6.6 (66 of 32: 6.2, but adding them up then takes 3.7).
- *Adding up* (`attn_combine`) waited for one segment's sum per turn of its loop. Eight at a
  time, added in the same order: 2.3 us with 17 segments, 2.8 with 33. Qwen 3.8 has the
  same kernel and 118 segments 30,000 tokens deep.
- *Prepare* (`attn_prep`) normalised and rotated the query, then the key, each with its
  loads where they were used and seven barriers between them. Side by side, with all loads
  first and three barriers: 4.2.
- *Scores* (`attn_score1_g`) are not waits. With a quarter of the dimensions per workgroup
  and four times the workgroups the step took the same 12.7 us; with a quarter of the work
  done at all, 5.3; without the query's loads 13.1; without the keys' loads 6.4. It is the
  keys: their cache is ordered by plane, `[head][plane][position]`, so that a wave of
  neighbouring positions reads neighbouring words, and a chosen block of four positions is
  16 bytes of each plane's 64-byte line. The 2 MB of keys a token needs come as 8 MB of
  lines, which is 10 us at the card's bandwidth. (At the start of a context the step is
  waits, 64 of them for 11 us.)

A token 28,672 tokens into the text was then 5.51 ms on the 4-bit file and 5.04 on the 2-bit
one (5.62 and 5.16). A prompt of those tokens went from 3,702 to 3,759 tok/s: the batch's
softmax over a tile's list (`attn_soft_hg`) has the same three loads. The 300 tokens after
the text are the same on both files, with 17 segments and with 33; against the reference,
six tokens after 2,400 of the text are 6e-4 to 1.3e-3 off with the same top token.

**The key cache, four planes interleaved.** Qwen 4's key cache is now
`[plane / 4][position][plane % 4]` (`key_cache.glsl`, a specialisation constant of the three
kernels that touch it; the other models keep theirs by plane and compile to what they had).
A block of four positions is then one 64-byte line of each four planes, and a wave of
neighbouring positions still reads neighbouring lines. The scores: 12.9 to 10.3 us, less
than the fourth the reading became, because the 64 waits were next in line. A prompt of
28,672 tokens 3,759 to 3,772 tok/s (its scores over a tile's list read the same blocks);
prompts at the start of a context are level.

**Then the scores in parts.** With the reading out of the way the split that had shown
nothing before did: a workgroup per key head and quarter of the head's dimensions
(`attn_score1_p`, `attn_score1_g_p`), each with 16 waits instead of 64, a row of scores per
quarter. No step adds them up: the softmax reads four values where it read one, in the same
wait, and writes the sum back in its first pass (`attn_soft_p`, `attn_soft_g_p`).

| us per attention layer | scores | softmax |
|---|---|---|
| 28,672 tokens deep, whole | 10.3 | 3.7 |
| in 2 / 4 / 8 parts | 7.3 / 7.1 / 7.4 | 3.7 / 4.0 / 4.4 |
| at the start of a context, whole | 11.3 | 2.5 |
| in 2 / 4 / 8 parts | 7.5 / 5.6 / 4.7 | 2.6 / 2.7 / 3.0 |

Four parts. A token is 5.18 ms at the start of a context (5.25) and 5.45 deep in the text
(5.51); on the 2-bit file 4.66 and 4.99 (4.72 and 5.04).

**A text that parted, again.** The scores' sum in another order is a change in the last
bit, and the 400 tokens of the rewrite task are no longer the same bytes (the code and prose
tasks' are, and the 300 after the long text). The two ways give top logits 1e-4 apart for
the first tokens and 1e-2 apart after fifty: the reference reports choices of experts decided
by 5e-9, and an expert that falls the other way moves the logits by more than any rounding
(0.55 at token 58). At token 76 the two best logits are 0.11 apart and the texts part.
Against the reference, which takes the card's choices, 204 tokens one at a time are 5.54e-4
off with the parts and 5.53e-4 without. With `--mtp` the rewrite is still the old text.

**Two residuals that had kept the old way.** Where no mixer follows a block at once (before
the layer with the n-gram embedding, and after the last layer) the residual was
`q4_combine`, which waits for one load per expert and needs the block's partial results
added up in a step before it: 18 us for the two, twice a token. A single token now takes
`q4_resnorm4` there too, with any mixer's weights for the norm nobody reads (2.7 us), and
after the last layer the output's own, so that its mixer finds the streams normalised.
A token: 5.17 to 5.15 ms.

**Deep, what is left** (per attention layer, us): the 45 before the attention, of which the
choice's 12 and the indexer's scores' 9 are the floors; then the attention's five steps, 25
(prepare 4.2, scores 7.1, softmax 4.0, value sums 6.6, adding up 2.8); the output product
11. And once per token, at any depth: the logits' way to the host is 52 us (1 MB at the
bus's speed) and the n-gram rows' way to the card 20.

<a id="rules"></a>

<a id="item-32"></a>

## 32. The logits' way to the host: the card picks what the sampler reads

Once per token, whatever the depth, the last step of a pass was a copy: the logits, 248,320
floats, from the card's memory to the host's. 52 us by the timeline, of which the copy is
37 (a megabyte at what the bus gives, 27 GB/s) and the rest the output product's sums, which
nothing had waited for before. The host then copied the megabyte once more and read it a
third time for the sampler: 0.06 ms of every token in all. A guess multiplies it: a
megabyte per guessed position, 0.53 ms of a 14.4 ms pass of 16 tokens before the host has
read any of it.

The sampler does not need the megabyte. Since [item 30](#item-30) it takes the largest of
every block of 64 logits first and then reads only the blocks with the k largest maxima,
for k candidates: the k largest logits are in those (a logit in any other block has k larger
ones before it). So the card does that part and sends the blocks (`GpuModel::top_blocks`):

- `logit_bmax`: the largest of every block of 64, as a key that orders like the logits when
  compared as integers, with the two zeros alike;
- `logit_pick`: the k blocks with the largest keys, of equal keys the lower blocks first, which
  is the order the host's sampler takes them in. The method is the sparse attention's choice
  of blocks ([item 31](#item-31), `q4_idx_take`): a lane keeps 32 keys in registers, the k-th
  largest is found by its bits, 8 at a time, and equal keys are ranked only where not all
  of them are taken;
- `logit_take`: the logits of those blocks, 260 bytes each with the block's number.

| us per token | all the logits | k = 1 | k = 20 |
|---|---|---|---|
| the output product's sums, with the first step that waits | (in the copy) | 15 (with the maxima) | 15 |
| choice of blocks | | 6 | 6 |
| their logits, and the two copies | 52 | 3 | 3 |

What the sampler draws from k blocks or more is what it drew from all the logits: the same
candidates in the same order, since equal logits are ordered by token. `gfxi run` asks for
one block (two with `--near`), `gfxi chat` and the server for as many as the sampler's
top-k; without a top-k (or beyond 64) the logits cross as before. All the logits of the last
token are still to be had (`logits()`, saved contexts, the conversation cache's
checkpoints): they stay on the card and are fetched with a submission of their own when
somebody asks. `GFX_NO_TOP=1` is the old way; `gfxi bench` sends one block as `gfxi run`
does, `--top 0` all.

| `UD-Q4_K_S` | all the logits | the sampler's blocks |
|---|---|---|
| One token at the start, the pass alone (4-bit / 2-bit file) | 193.9 / 215.9 tok/s | 196.8 / 219.0 |
| 28,672 tokens into a text | 184.4 / 202.0 | 187.0 / 204.5 |
| A guess of 16 tokens, all right | 14.4 ms | 13.9 |
| `gfxi run`, 400 tokens of code / prose / a rewrite | 184.5 / 186.8 / 183.8 | 190.9 / 189.1 / 188.9 |
| the same with `--mtp` | 239.7 / 222.1 / 240.6 | 245.2 / 230.1 / 250.5 (243 / 228 / 246 in the final run) |
| Rewriting a file with lookup, 1,200 tokens (4-bit / 2-bit) | 823 / 797 | 881 / 850 |
| the same sampled (temperature 0.7, top-k 20), 600 tokens | 744 | 787 |

A token is 5.08 ms (5.15). The guesses gain most: every guessed position had its megabyte.

`gfxi test-top` checks the card's choice against the host's from all the logits: on rows
made for it (random, few values, all equal, negative ones with both zeros, the largest in
the last short block, rising, falling, more blocks with the largest value than are taken),
for 1, 2, 5, 20 and 64 blocks, and on the model's own logits one token at a time and as
guesses with a wrong token at each place, where the logits fetched afterwards must be those
of a run that sent them all. The texts are the same bytes with and without: greedy, sampled
(temperature 0.7 with top-k 20 and lookup; 0.9 with top-k 40 and top-p 0.95), with `--mtp`,
and the server's replies.

Not done: Qwen 3.8 and Inkling still send all their logits (a smaller share of their tokens,
0.3% of Qwen 3.8's 21 ms; Inkling's soft cap would be applied to the blocks). The output product's sums and the
blocks' maxima could be one step.

<a id="item-33"></a>

## 33. Guesses that crossed the bus: a full card and buffers allocated on first use

Through `gfxi serve` the prediction block of [item 29](#item-29) lost: 180 tok/s on a
300-token reply where the server without it does 193, and `gfxi run --mtp` 243 to 251 on
the same prompt. Lookup alone: 176. Both: 166. The replies were the same text each way.

Timers around a guess's parts found the copy of the recurrent state, which a guess takes
before it runs so that a wrong token can be undone: 0.19 ms in `gfxi run`, 2.45 ms in the
server, for the same 66 MB on the card. 66 MB in 2.3 ms is 29 GB/s: what sixteen lanes of
PCIe 4.0 carry, not what the card's memory does.

The difference between the two commands is the context. `gfxi run` has a default of 8,192
tokens; the server takes all the memory that is free after the weights, less `--reserve`
(0.25 GiB), as `--ctx max` does. What the engine allocates later was not in that sum:

| `UD-Q4_K_S` with `--mtp`, the server | free on the card |
|---|---|
| when the context is sized (0.25 GiB of it reserved, 0.68 GiB for the buffers counted) | 2,772 MiB |
| after loading | 422 MiB |
| after the first pass: five buffers of 96 MiB for the partial results of batched products ([item 23](#item-23)), an arena | 34 MiB |
| the first guess: the copy of the state (63 MiB), the logits of 16 positions (16 MiB) | in system memory |

Nothing fails. The driver places what the card cannot hold in system memory, the kernels
run on it as on any buffer, and every guess copies the state over the bus (and reads its
logits from there). Qwen 3.8 had the same in its server, with a state of 150 MB: 5.5 ms a
guess, about a quarter of a token.

Now the size of a context that fills the card leaves room for what is allocated on first
use (`first_use_bytes`): the pool of partial results, the logits of 16 guessed tokens, a
copy of the recurrent state, and the recurrent layers' inputs for the replay. Inkling is
left as it was: its products are not split and 0.55 GiB stay free after a long prompt and
guesses. `gfxi plan` counts the same.

| The server at its default context, a 300-token reply, greedy | before | now |
|---|---|---|
| Qwen 4, neither lookup nor the prediction block | 193 tok/s | 193 |
| lookup (53 of 145 guessed tokens right) | 176 | 212 |
| `--mtp` (146 of 154 right) | 180 | 269 |
| both | 166 | 265 |
| Qwen 3.8, lookup (129 of 167 right, 259 tokens) | 77 to 80 | 84.5 |

It is paid in context, which the earlier figures promised and the first pass then took from
the reserve. Most of that was the pool: five buffers of 4 * 47,104 bytes per token of the
batch capacity, 480 MiB for batches of 512 and 960 for 1,024, from a bound on the parts of
one token's product times the batch. The bound was the wrong way round. A product is split
only while it has fewer waves than its target (960 on the matrix instructions, at most
2,560 workgroups on the portable kernels), so the more tokens a batch has, the fewer parts:
parts * rows * tokens stays under 64 * 960 * 128 floats, 30 MiB, whatever the batch. Five
buffers of that are 150 MiB, and no product is split differently (the logits' checksums
for batches of 17 to 1,024 tokens are the same).

| Largest context (`--ctx max`, desktop running, 0.25 GiB reserved) | before | first use counted | and the pool at 30 MiB a buffer |
|---|---|---|---|
| Qwen 4 `UD-Q4_K_S`, batches of 256 / 512 / 1,024 | 98,304 / 90,112 / 75,776 | 83,968 / 68,608 / 37,888 | 88,064 / 80,896 / 65,536 |
| with `--mtp` (batches of 512) | 60,416 | 40,960 | 51,200 |
| with the 8-bit cache | not measured | 102,400 | 120,832 |
| Qwen 3.8 `UD-Q4_K_XL`, half precision / 8-bit | 118,784 / 218,112 | 111,616 / 203,776 | 112,640 / 206,848 |

**Checked.** The replies are the same bytes before and after, and with and without the
guesses. After two requests 0.46 GiB are free on the card (Qwen 4 with `--mtp`), 0.38
for Qwen 3.8, and what the driver keeps in system memory does not grow with the first
guess, nor with a prompt of 18,879 tokens in batches of 512 or 1,024. The checksums of
Qwen 3.8 and Inkling are unchanged at a fixed context.

<a id="item-34"></a>

## 34. Qwen 4's prediction block by default

Since [item 33](#item-33) the block of [item 29](#item-29) pays in the server as it does in
`gfxi run`. What it costs is 0.55 GiB of weights and a 41st cache, and beside the 4-bit file
that is context: 51,200 tokens with it, 80,896 without. `gfxi run` and `gfxi serve` now load
it unless told (`--mtp`, `--no-mtp`):

- a context that was asked for (`--ctx N`, or what `gfxi run` takes for its prompt): if it
  still fits beside the block;
- a context that fills the card (the server's default, `--ctx max`): if at least 40,960
  tokens are left with the block.

The engine decides when the trunk is on the card, from the memory that is then free and the
block's size by the tensor list, and says what it did. 40,960 and not a rounder 50,000: the
4-bit file leaves 51,200 with the desktop running, and a threshold one browser tab below
that would make the default a matter of the day.

| | by default | `--no-mtp` |
|---|---|---|
| `gfxi run`, 400 tokens of code / prose / a rewrite, `UD-Q4_K_S` | 244 / 227 / 251 tok/s | 190 / 191 / 186 |
| the same, `UD-IQ2_XXS` | 249 / 241 / 254 | 212 / 208 / 206 |
| `gfxi serve`, a 300-token reply (lookup on in both) | 265 | 212 |
| the server's context, `UD-Q4_K_S` | 51,200 tokens | 80,896 |
| the window it announces to Claude Code | 38,400 | 64,512 |
| `gfxi run --ctx 70000` | left out, and said so | |

What comes with it: a text can part from the plain one where two logits are nearly equal
([item 30](#item-30); the rewrite on the 4-bit file does), prompts are 3 to 4% slower, and a
saved context is loaded the way it was made (the error says so). `gfxi bench`, `gfxi chat`
and the test commands take the block only when asked, as before. `gfxi plan` prints the
context with the block.

**Checked.** The texts by default are those of `--mtp` (three tasks, both files); the
server's reply is the same bytes; the block on the card against the reference at 33
positions of the real file 5.2e-4; the tiny model on the card and on Mesa's CPU driver,
with a run by default (block loaded and used) and one with `--no-mtp`; Qwen 4's checksums
for batches of 17 to 1,024 tokens and those of Qwen 3.8 and Inkling unchanged.

<a id="item-35"></a>

## 35. A context longer than the card holds: the older positions' caches in system memory

Beside the 4-bit file 88,064 tokens of context fit, and the model was trained for a million.
Of the 28,928 bytes a position costs on the card, 25,600 are caches of which a token reads
little: the keys and values of the ten sparse layers (2,048 bytes each), read at the 2,048
positions the indexer chose, and the indexer's raw keys (512 each), read once when their
block of four is pooled. What a kernel reads of every position is the rest: the pooled block
keys, and for a prompt batch the scores. So the caches can be somewhere slower, and
system memory is: the card reads it over the bus at 27 to 29 GB/s ([item 33](#item-33),
where that was the accident).

**The worst case first.** All keys and values in system memory (`GFX_KV_HOST=1`), 28,672
tokens deep in a text: generation 139 tok/s instead of 187, prompts 2,300 instead of 3,780.
A token reads 42 MB of cache, which is 1.5 ms at the bus's rate, and 1.6 ms is what the
attention's two kernels grew by (scores 1.00 ms and value sum 0.64 ms for the ten layers,
both under 0.1 ms on the card). Usable, and a floor: whatever stays on the card is better.

**One buffer, two memories.** The kernels address a cache by physical page through the page
table, which is read at submission. With sparse binding (the driver has it, and so has
Mesa's CPU driver) a buffer's ranges are bound to memory separately, 64 KiB at a time: each
cache is still one buffer, its first pages on card memory and the others on system memory,
and no kernel changes. `Device::alloc_split` makes one; the key cache, which is plane groups
by position, gets a range per group. 64 KiB at 16 bytes of keys per position and group makes
the unit 4,096 positions. A split buffer by itself costs nothing: 205 tok/s 28,672 deep
either way.

**Which positions.** New positions take a card page. When none is free, a page moves to
system memory first: one that the conversation in use does not hold, else its oldest on the
card (a copy of 26 MiB and a changed page table). So the card holds the newest positions,
which are also the ones written. How much that is worth depends on the depth: 28,000 tokens
deep a third of the chosen blocks are among the newest 4,096 positions; 245,000 deep, 5 to
8% (uniform would be 1.7), the newest fifth has a fifth to a third, and the oldest 16,384
positions 4 to 9% (uniform: 6.7). What decides the speed there is the share of the context
on the card.

Keeping the first pages of a conversation on the card as well (`GFX_TIER_KEEP=N`) was
measured and is not the default: 245,760 deep with 0 / 4 / 8 / 16 / 32 pages kept,
generation 129.6 / 134.9 / 135.5 / 137.4 / 137.1 tok/s and prompts 1,770 / 1,756 / 1,739 /
1,716 / 1,598. The gain is this text's: the pages that make room lie in a stretch the model
hardly attends to (2 to 7% of the choices for a fifth of the positions), and the prompt,
which wants the recent positions at every depth on the way, pays. Choosing by what was
attended to would need the choices on the host.

**When.** Only for a context that was asked for and does not fit (`--ctx 262144`); the
context that fills the card (`--ctx max`, the server's default) is on the card as before,
and so is everything of Qwen 3.8 and Inkling, whose attention reads every position. The
positions on the card are what is left after the weights, the working buffers and the 3,328
bytes of every position; the engine says how many. The prediction block is left out of
such a context unless `--mtp` asks for it: it takes card memory worth 30,000 positions.

| `UD-Q4_K_S`, `--ctx 262144` | on the card | in system memory |
|---|---|---|
| half-precision cache | 57,344 positions | 204,800 (4.9 GiB) |
| the same with `--mtp` | 24,576 | 237,568 (6.2 GiB) |
| `--kv8` | 90,112 | 172,032 |

| 245,760 tokens deep in a text (`bench --text … --deep`) | prompt, average over the text | generation |
|---|---|---|
| `UD-Q4_K_S`, 57,344 positions on the card | 1,770 tok/s | 129.6 tok/s |
| the same, `--kv8` (90,112 on the card) | 2,141 | 142.9 |
| `UD-IQ2_XXS`, all on the card | 2,738 | 173.3 |
| `UD-IQ2_XXS`, split as the 4-bit file's (`GFX_TIER_CARD=57344`) | 1,797 | 137.6 |
| 28,672 deep, `UD-IQ2_XXS`: plain buffers / split, all on the card / 8,192 on the card | 3,776 / 3,777 / 2,383 | 205.0 / 205.1 / 155.3 |

So the split costs a fifth of generation and a third of the prompt speed at the far end,
against the 2-bit file that holds it all, and a context within the card's part runs as
before. A prompt of 249,410 tokens (this repository's notes and sources, with a code to
remember in its first sentence) took 173 s on the 4-bit file, and the reply named the code,
at 128 tok/s. With `--mtp` the prompt took 239 s and the reply came at 142; the 2-bit file,
all on the card, 97 s and 166. These figures have [item 36](#item-36) in them, which this
work found: without it the 4-bit file's 129.6 was 119.5.

**Checked.** The 2-bit file with plain and with split buffers: the same reply after the
249,410 tokens, of which 188 pages had moved. The tiny model, on the card and on Mesa's CPU
driver: the conversation cache test with two of sixteen pages counted as on the card
(`GFX_CARD_PAGES=2`), so that pages move at every turn; the logits after 9,733 tokens with
split buffers, 8,192 positions on the card, the bits of the run with plain ones. The
driver's counters during a split run: 5,000 MiB more in system memory than a context on the
card has, which is the split's part and nothing else. CHECKSUMS35

<a id="item-36"></a>

## 36. The choice of blocks by what a pass sees, and beyond 131,072 positions

A token 28,672 deep cost 5.02 ms in a context of 262,144 and 4.88 in one of 65,536, with
plain buffers too. The timeline put it in the step where the choice of blocks runs beside
the attention's products: `q4_idx_take` ([item 31](#item-31)) holds 32 blocks a lane, so
1,024 lanes hold 131,072 positions, and the engine took it or the kernel it replaced,
`q4_idx_pick`, by the context's *capacity*. Every context longer than 131,072 ran the slow
choice from its first token: the 2-bit file's default, `UD-IQ3_S` with `--kv8`, and
everything [item 35](#item-35) makes possible.

Two changes:

- The kernel goes by what a pass sees. A recorded pass exists per depth class, as it does
  for the dense start of a context: `GpuModel::q4_far`.
- A lane can hold two or four words of blocks (`q4_idx_take2`, `q4_idx_take4`; the same
  source, 64 and 128 scores in registers), which covers 262,144 and 524,288 positions.
  Beyond that `q4_idx_pick` is still what there is. ([Item 38](#item-38) replaced these two
  kernels, and their switches, with one that keeps bits.)

| Generation, `UD-IQ2_XXS` on the card | before | now |
|---|---|---|
| 28,672 deep in a context of 262,144 | 5.02 ms (199.1 tok/s) | 4.88 (205.0), as in a context of 65,536 |
| 245,760 deep | 6.45 ms (155.1) | 5.77 (173.3), two words a lane |
| 360,448 deep, a context of 393,216 | 7.58 ms (132.0) | 6.47 (154.6), four words a lane |
| `UD-Q4_K_S`, the split context of item 35, 28,672 / 245,760 deep | 181.5 / 119.5 tok/s | 186.2 / 129.6 |

245,760 deep the step is 72 us a layer where it was 139, and 24 at 28,672: what is left is
the kernel's passes over 61,440 scores, an addition into shared memory for each. The other
cost of depth is the indexer's scores, 55 us a layer for 61,440 block keys.

On the way: the depth class went through `q4_ && q4_far(...)`, which makes a bool of it, so
the four-word class would have run the two-word kernel on more blocks than it holds. The
switch that was to show the old kernel's speed showed the new one's, and the timeline named
the same kernel twice.

**Checked.** The blocks the last 512 queries of the 245,760-token text chose: the same
checksum with two words a lane and with `q4_idx_pick`. The reply after a prompt of 249,410
tokens and after one of 365,990 (four words a lane): the same bytes as with
`GFX_Q4_TAKE_WORDS=1` and `2`, which leave the wider kernels out. The tiny model on both
drivers: the logits after 9,733 tokens with the two-word kernel, the four-word one
(`GFX_Q4_TAKE_WIDE`) and `q4_idx_pick`, in a batch and from the list a single token takes,
the bits of the default.

<a id="item-37"></a>

## 37. A weight of zero is not neutral: an earlier conversation in a reply's last bit

Testing [item 38](#item-38)'s page return with two conversations asked in turn, the second
one's reply differed between a context on the card, a split one and a split one without the
return, while the first one's was the same in all three. Where a page is must not change a
bit. It was not the pages: with plain buffers the second reply already depended on what the
*first conversation* had been (a short one before it, or a long one), on Qwen 4 and, as it
turned out, on Qwen 3.8.

The way down, each step a pair of server runs:

- `GFX_NO_ATTN_WMMA=1` (batch attention on the portable kernels): the dependence is gone.
- The second conversation branches off the first after the 13 tokens they share, in a copy
  of the first one's page. Zeroing what the copy holds beyond the branch, one buffer at a
  time: the keys and the indexer's rows change nothing, the **values** remove the
  dependence. Of the values, three rows: positions 525 to 527, where the first batch of
  the prompt ends at 525.
- Those rows are read. `attn_vsum_w` multiplies tiles of 16 positions, so a batch's value
  sums run to the next multiple of 16, and `attn_soft` writes the weights there as zeros.
  Zero times anything adds nothing, in arithmetic.

On this card's matrix instruction it adds something. `gfxi test-wmma-zero`: one product of
16x16 tiles, the weights of the last three positions zero, and the values under them changed:

| The values under the weights of zero | sums that differ, of 256 |
|---|---|
| zeros instead | 32 |
| the same values, a thousand times larger | 0 |
| the same values, negated | 58 |
| negative zeros | 26 |

by one unit in the last place of the single-precision sum (on Mesa's CPU driver, which
computes the product with ordinary arithmetic: none in any row). It is the sign, not the size;
and it is by groups of four positions: with the zeros starting at position 4, 8 or 12 of
the tile nothing differs, at any other start a fifth to a quarter of the sums do when the
values are negated, even with a single weight that is not zero (so the sum is not the
exact product either). A group of four whose
weights are all zero is neutral; one that mixes a weight with zeros takes the signs of what
the zeros multiply into its rounding.

In the engine that is: the last query of a batch, in the group of four positions its own
position is in, when the batch does not end on a multiple of four; and the rows after it
are whatever the page held. A fresh conversation in a fresh context finds zeros there. A
conversation that branched off another, or took over another's pages
([item 35](#item-35) recycles them all the time), finds the other's rows. The attention's
output is rounded to half precision for the next product, which has 13 bits fewer and so
absorbs a change in the last single-precision bit all but once in about 8,192 values: so most batch ends leave no
trace at all, a short test passes bit for bit, and a prompt of some thousand tokens flips
a value somewhere, after which a model that chooses experts at near-ties
([item 20](#item-20)) writes another reply.

**The fix** is where the rows are written: for a batch on the matrix instructions,
`attn_prep` (and `ink_prep` for Inkling's layers that attend to everything) writes zeros
into the value rows from the batch's end to the next multiple of 16. They belong to the
conversation's own page and are overwritten when their positions come.
`GFX_NO_ZERO_AHEAD=1` leaves them. Within a batch the same thing remains by design: a
query's sums carry the signs of the values of the tokens after it in its group of four,
which is one more way a result depends on how a prompt was cut into batches, and no way
for it to depend on anything else.

**Checked.** `gfxi test-context <model> --history`: a prompt of 955 tokens in batches of
19 (fifty batch ends), in a cache of zeros and in one whose every page another
conversation filled; the logits bit for bit. Qwen 3.8 and Qwen 4 (`UD-IQ2_XXS`,
`UD-Q4_K_S`), half-precision and 8-bit cache: the same bits, and with
`GFX_NO_ZERO_AHEAD=1` they differ in every one of those. The server: the second
conversation's reply after a long first one and after a short one, on plain buffers, on
split ones and without the page return: four different replies before, one after. A
fresh context computes what it did: the checksums of all three models are unchanged.
Not shown to matter: Inkling (its conversations are evaluated from position 0; the two
replies agreed with and without the fix); not examined: the places of its ring that a
query does not count, which have weights of zero too.

<a id="item-38"></a>

## 38. Deep contexts: the choice of blocks from bits, pages that come back, the 8-bit cache

Three of the points [items 35](#item-35) and [36](#item-36) left open.

**The choice of blocks.** 245,760 tokens deep the kernel was 104 us a layer by itself
(72 in the pass, beside the products), and cut short at each of its stages: loading
61,440 scores 2 us, the first counting pass 53, the list of positions 45. A workgroup
with shared memory runs on one compute unit, about one instruction of one wave per
cycle, so the kernel costs its instructions per lane times 32 waves; `q4_idx_take` with
two words of blocks a lane had code for 64 scores in every stage, and the first pass is
an addition into shared memory for each of 61,440 scores.

`q4_idx_far` keeps bits, not scores:

- A bound first. Each lane's largest score among 32 of its blocks, and of those 1,024
  maxima the 512th largest, to 16 bits: two passes with one addition per lane. At least
  512 scores are at or above it, so nothing below it is taken.
- The scores are read once more, four to a load, and compared with the bound: about a
  fiftieth remain as candidates, a bit each.
- The 512th largest of the candidates by its bits, from the first bit in which the bound
  and the largest score differ; a candidate's score is loaded when it is needed. The list
  of positions is written from the bits that are set.

It needs 512 full lanes, which a query that sees more than 131,072 positions has with
two words a lane, and so on with four and eight: `q4_idx_far2`, `4` and `8` take the
place of the two wider register kernels and reach 1,048,576 positions (`q4_idx_pick`
beyond). A one-word variant from 65,536 positions was faster by itself (9 us against 21
to 30) and gained nothing in the pass: 5.11 ms a token 106,496 deep either way, the
step waits for the products there. It is not built.

| The kernel alone, with the list (`gfxi test-take --time`) | registers, 2 / 4 words | `q4_idx_far` |
|---|---|---|
| 61,440 blocks, scores that differ | 69 us | 12.8 |
| 131,072 blocks | 190 | 24.7 |
| 262,144 blocks | | 61 |
| 61,440 / 131,072 blocks, all scores equal | 230 / 451 | 37 / 74 |

| Generation, `UD-IQ2_XXS` on the card | item 36 | now |
|---|---|---|
| 245,760 deep | 5.77 ms (173.3 tok/s) | 5.35 (186.7); `q4_idx_pick` there: 6.44 |
| 360,448 deep, a context of 393,216 | 6.47 ms (154.6) | 5.76 (173.5) |
| 28,672 deep | 4.88 ms | the same kernel as before |
| `UD-Q4_K_S`, the split context, 245,760 deep (`--kv8`) | 129.6 tok/s (142.9) | 136.5 (151.9) |

What depth costs now is the indexer's scores: 49 us a layer for 61,440 block keys,
which is the 0.47 ms between 28,672 and 245,760 deep. They are 31 MB read per layer
and token.

`gfxi test-take` is the kernels' own test, since the tiny model reaches none of these
depths: scores made for it (all different, few values with the boundary among equal
ones, all equal), 19 sizes from 513 to 262,144 blocks either side of where the engine
changes kernels, the bitmap and the list against the host's choice.

**Pages that come back.** In a split context `free_page` takes another conversation's
card pages first, so a conversation the server returns to found its newest pages in
system memory and nothing brought them back. `seq_select` now does
(`GpuModel::pages_to_card`): its newest pages, as many as the card holds, each in
exchange for a card page of another conversation or one of its own older ones, through a
free page. `UD-IQ2_XXS` with 8,192 of 65,536 positions on the card, two conversations of
18,900 tokens asked in turn: a reply to the one returned to came at 151.6 tok/s and
comes at 164.5 (166.3 the first time, 204 with everything on the card). An exchange is
two copies of a page; `GFX_TIER_NO_RETURN=1` leaves the pages where they are.

**The 8-bit cache at depth.** Against the CPU reference, with `--follow`, after 7,277
tokens in batches of 512: the worst step 4.77e-2, the same batch token that is 4.70e-2
with the half-precision cache, the others 2.5e-3 to 8.0e-3 (half precision: 1.0e-3 to
2.9e-3), and no top token differs in 17 steps. At 246,134 tokens there is no reference
to run, so against the half-precision cache on the same file (`UD-IQ2_XXS`): the logits
differ by 2.6e-2 of the largest, where two half-precision runs with batches of 256 and
512 differ by 2.3e-2; the same top token, the same three largest. The 4-bit file with
`--ctx 262144 --kv8`: the code in the first sentence of the 249,410-token prompt is
recalled.

**Checked.** The blocks the last 512 queries of the 245,760-token text chose: the
checksum of item 36. The replies after 249,410 and 365,990 tokens: the same bytes as
before. The tiny model on both drivers: the logits after 9,733 tokens with the register
kernel throughout, with two and eight words a lane of the new one, and with
`q4_idx_pick`.

<a id="item-39"></a>

## 39. Mistral 5 Nano: a 95B mixture of experts on a 24 GB card, with the CPU and moving experts

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`, 49.7 GiB) has 40 blocks, 28 of
them with 512 experts, 10 chosen per token, in a latent space of 768; 47.25 GiB of the file
are MXFP4 experts. The card holds about 17 GiB of them beside everything else, so 30 GiB stay
in system memory, in the same buffers by sparse binding (the tail
of each layer's buffer).

**A single token: the CPU computes the experts in system memory.** Read over the bus by the
card, a chosen expert in system memory costs its 3.5 MB at about 25 GB/s. The CPU reads its
own memory faster (48 GB/s plain, 32 to 34 GB/s for the MXFP4 products with 16 threads, AVX2,
`cpu_experts.cpp`), and it can do so while the card does the attention and the shared expert:
the route is read back after the router, the CPU starts on its experts, the card computes its
own (a slot the CPU took reads as `~0` and is skipped), and the sum waits for both. With the
experts where loading put them, 63% of the picks were the CPU's and generation ran at 33.5
tok/s on a 600-token story, against llama.cpp's 34.1 (Vulkan, `-ncmoe 25`, its best).

**The experts that are chosen move to the card.** The picks are skewed: over the same story,
the 195 experts most often chosen per layer would have left the CPU 4.4% of them. The router
now picks a slot, not an expert (`nm_route_pick` reads a table per layer), and the engine
counts the choices. After a prompt, up to 512 of the most chosen experts in system memory
change places with the least chosen ones on the card; during generation, up to 32 every 16
tokens, for an expert chosen at least 1.5 times as often plus two (so that two of about equal
use do not go back and forth); the counts decay by a tenth at each round. A swap is three
copies on the card through a small buffer. The CPU's share fell to 22% overall and 13% over
the last thousand tokens, and the same story ran at 56.2 tok/s (59.7 at best; every 8 to 64
tokens and 16 to 128 swaps all gave 56 to 60). After a 3,006-token prompt, 46.0 tok/s against
llama.cpp's 33.0. A trace of expert choices (`gfxi compare --follow`) switches the moves off,
so that the slots it reports stay the experts they were. `GFX_NM_NO_MOVE=1` keeps them where
they are.

**A prompt: the bus decides.** A batch sorts its (token, expert) pairs by expert
(`ink_group.comp` for 512 experts, two ids a word) and reads each expert once for the tokens
that chose it, the experts with whole tiles of 16 on the matrix instructions, as Qwen 4's do
(checked on the device first). A batch of 1,024 takes 1,356 ms, of which the experts are
three quarters: every expert in system memory is read once a batch, 30 GiB over a bus of 25
GB/s. On text, 684 tok/s in batches of 1,024 (484 without the matrix instructions); a
3,006-token prompt took 5.17 s, llama.cpp 15.2 s at its default micro-batch of 512. With
larger micro-batches llama.cpp reads the bus less often: 410, 646 and 961 tok/s at 1,024,
2,048 and 4,096. Batches of 2,048 do not fit here (below); a prompt computed layer by layer
over all its batches would read each expert once per prompt instead of once per batch.

**The system memory the card can map has a limit.** Under Linux it is the kernel's GTT size,
`ttm.pages_limit`, half the RAM by default: 31.35 GiB on this machine with 62. The first batch
of 2,048 failed with "Not enough memory for command submission" and no ring reset; later a
batch of 1,024 with the matrix instructions' buffers did too. Each byte the card uses for
something else moves a byte of experts there, and 30 GiB of them leave half a GiB. The
loader now checks it and says so (`Device::host_free`, from the driver's budget), stages the
experts 64 at a time instead of a whole layer, and the default context (the server's) first
shrinks the batch, 1,024 to 512 to 256, to make room for 32,768 tokens, and only then the
context: 24,576 tokens at batches of 256 with the matrix instructions' buffers. A larger
`ttm.pages_limit` would leave both.

**Loading.** With 30 GiB pinned for the card, the page cache cannot hold the 49.7 GB file:
every load reads it from the disk, 95 to 110 s, once ten minutes under I/O pressure.

**Checked.** `gfxi compare --follow` on a 175-token text, sorted batch then single tokens on
the CPU: worst relative error 8.9e-4 with the matrix instructions (6.8e-4 without), the same
top token in all steps. Greedy text: the same bytes as before the CPU path, the moves and the
batch changes on a short prompt; on the 3,006-token prompt the text changes from its third
line, from the half-precision inputs of the matrix instructions. The chat prompts against
the file's template (36 of 36), the reply parser (`tests/test_reply.py --mistral`), the
server with reasoning, a tool call and its result, streamed. Qwen 4 Unbound: the same 200
tokens, 166.5 tok/s.

## Two rules for measuring on this card

**One submission may not run for two seconds.** amdgpu's `lockup_timeout` resets the GPU
after 2 s whatever the job is doing, so the benchmark's first version reset the card, and a
batch of prompt tokens over a very long context could. `GpuModel::batch_limit` shrinks the
batch as the context fills. `GFX_TRACE=1` names every dispatch before it runs, which is how the
kernel in [item 5](#item-5) was found: the last name printed before the reset.

**The first measurement of anything is wrong.** The card raises its clocks under sustained
load only, so a 10 ms measurement reads about half; and its 96 MB cache makes a repeated read of
the same 100 MB look twice as fast as memory allows. The benchmark warms up and reads a
different region every time.

<a id="item-40"></a>

## 40. Muse Glimmer: sixteen heads to a key, and an error that was the prompt's

Muse Glimmer 1.5 30B is a dense model of 52 layers. Three of four attend to the last 2,048
positions only, and its 32 query heads share 2 key heads, so 16 share each. The first version
was right (9.0e-4 from the CPU reference over 2,839 tokens) and as fast as llama.cpp at the
start of a context, but at 16,384 tokens it did 39.8 tok/s against 50.2, and 336 on prompts
against 895. The window layers scored every position and masked most of them, so the suspicion
was the window.

**The window was not what a token waited for.** With the kernels of a window layer starting at
the page of the window (`window.glsl`), prompts went to 596 tok/s and a token from 25.1 to only
24.5 ms. The profile had 5.7 of those in one kernel, the value sum of a single query, against
0.5 at the start. It reads its weights through the scalar path, 8 positions for each head: 128
scalars with 16 heads, more than there are registers. With the heads in groups, each of which
reads the values again:

| Heads per workgroup, positions per step | value sum, 52 layers | token |
|---|---|---|
| 16, 8 | 5.70 ms | 24.55 ms |
| 8, 8 | 2.38 | 21.19 |
| 4, 8 | 2.28 | 21.01 |
| 2, 8 | 2.10 | 20.63 |
| 2, 16 | 1.34 | 20.01 |
| 2, 32 | 1.03 | 19.58 |

Reading everything eight times is the fastest: the step waited for memory, not for its
bandwidth. The matrix-instruction attention had not run at all, as its score kernel took at
most 6 heads to a key; in groups of 8 heads it brings prompts at that depth to 1,039 tok/s.

**An error that was the prompt's.** With the window cut to 48 positions (`GFX_WINDOW`) one test
prompt, a sentence repeated forty times, was 19% off the reference, and off by another amount
when the batches were cut elsewhere, which looks like a bug in the mask. A second CPU reference
settled it, exact but for keys and values rounded to half precision, as the card's cache holds
them. Both against the exact one, the worst in each hundred tokens:

| Tokens | card | reference with half-precision keys and values |
|---|---|---|
| 0 to 99 | 9.4e-4 | 4.9e-4 |
| 200 to 299 | 4.3e-2 | 3.5e-2 |
| 400 to 499 | 0.39 | 0.31 |
| 900 to 999 | 0.44 | 0.35 |

The rounding alone does it: that text under that window amplifies any difference. Ordinary text
under the same window stays at 2.8e-3. A repeated sentence is a bad test of a short window.

<a id="item-41"></a>

## 41. Muse Glimmer's context: 172,032 to 559,104 tokens, and some wrong guesses

**A pool of pages for the window layers.** 39 of the 52 layers look back 2,048 positions but
kept all of them: 40 of the 53 KB a token took. They now have a page pool of their own (49,152
positions), shared by all conversations. When it runs out, pages behind every window go first,
then the places kept to branch off (the marked ends of prompts, and every 65,536 positions), then
the ends of the conversations used longest ago. A conversation can be continued from any position
whose window is still there (`seq_resumable`). 45,402 tokens through a pool of 5,120 positions
leave the same bits as through 49,152. For their kernels the window layers' positions count from
the window's first page, so they always see a short context.

**The scores of a batch stay in the cache.** At 65,536 positions a batch of 256 took 400 ms, 100
of them in the softmax, which read each score twice from memory. What was tried:

| Scores, softmax and value sums of a batch of 256 at 65,536 positions | ms |
|---|---|
| Scores, softmax, value sums, each over all positions | 204 |
| The softmax by pages, each relative to its own maximum (one read) | 193 |
| All three in one workgroup per page, head and 16 queries | 231 |
| The same with room for the partial sums of the whole batch | 208 |
| The same, rows copied to shared memory with wide loads | 291 |
| The three steps over two pages at a time | 107 |

The single workgroup keeps the scores off the memory, but it holds so many registers and so much
shared memory that two or three fit on a SIMD, and they wait. Spills, narrow loads and too many
sub-batches were each taken for the reason in turn; only the last was part of it. Two pages of
scores and weights are 108 MB at most, and the three steps stay the efficient kernels they were.
The scores' memory no longer grows with the context either (3 KB a token).

**One query.** Its 16 heads that share a key are the 16 rows of the matrix instruction's tile, so
keys and values are read once. The value sum was then a chain of 64 loads down each page, 3.0 ms
a token at any depth; loading eight tiles at once spilled registers (8.5 ms). Four waves to a page
with two tiles a step take 1.0 ms at 65,536 positions, where the scalar kernel took 1.8.

At 262,144 positions that was still behind llama.cpp (25.2 ms a token against 24.5). Scores and
weights on their way between the steps were 384 of the 1,408 bytes a position moved. One step for
everything lost again (26.3 ms). What won keeps two streaming passes: the score kernel takes the
softmax of its own 128 positions and writes weights in half precision, relative to their own
maximum, and the value sum scales the pieces as it adds them up (`attn_weigh1`, `attn_vsum1_s`):
24.1 ms, and one step less per layer at every depth.

<a id="item-42"></a>

## 42. A vision model that waits in system memory (Muse Glimmer 1.5)

Muse Glimmer's vision model has 1.9 billion weights: 3.8 GB in half precision, the room of about
300,000 tokens of context. An image needs every weight once, so they do not have to be on the card.
They stay in pinned system memory as the file has them (Q8_0, 2 GB), and `vis_unpack` reads each
block over the bus and unpacks it into the one block's room there is on the card, in the same
submission that computes it. The card keeps 223 MiB for up to 1,024 tokens an image, and the
largest context goes from 559,104 to 543,744 tokens. A picture of 294 tokens takes 0.21 s, one of
984 tokens 0.59 s; the first one of a run about 0.3 s more.

**A noisy reference.** The first comparison with llama.cpp was off by 0.34 (relative rms), most
tokens the same and a few far away. Its CPU path rounds the activations to 8 bits too where the
weights are Q8_0, and this tower has patches with very large activations. With the same weights
written out in half precision, llama.cpp differed from its own Q8_0 run by 0.28, and from the
tower here by 0.10 on the CPU and 0.018 on the card. A disturbance of 1e-4 of the pixels moves the
result by 0.046, so a final difference of a few hundredths says little here; the blocks have to be
compared one by one (`gfxi test-vision --trace`).

<a id="item-43"></a>

## 43. A drafter in the page pool, and how many of its guesses to check (Muse Glimmer 1.5)

Muse Glimmer's drafter (DFlash2, 1.9 GB) reads the large model's residual stream before five of
its layers and guesses a block of 15 tokens at once. Each of its five layers keeps keys and
values of the last 2,048 positions, the same window as the large model's own window layers. So
they are five more caches in that page pool, and going back, branches and saved contexts needed no code
of their own: a wrong guess's rows are written again by the pass that takes those positions.

**How many to check.** llama.cpp checks a fixed number: with 7 it leads on text that repeats, with 4 on
a story, and neither is good at both. The drafter's selector gives each token a probability, and
the product of them says roughly how many will hold: over four texts the sums were 26, 9 and 26 %
above what was kept, and 6 % below.
With the measured time of a pass per length, the best length is the one with the most
tokens expected per time, chosen anew for each guess.

**Blocks of eight.** Checking up to 8 tokens costs little (25.7 ms against 18.3 for one), 9 to 16
cost 49. The whole block took 11.4 ms at first, over half of it in ten half-precision
matrices on the generic kernel; in the native layout it takes 7.6. A block of 8 takes 4.1, and its
guesses were hardly worse: 105 tok/s against 96 on an explanation. The
whole block is used after a guess that held to its end. Between 5 and 8 the length of the short
one made no clear difference.

**Lookup beside it.** On text near by, the drafter is better than what followed the last 4 equal
tokens. But it does not see past its window: for a copy of a 3,700-token file, lookup after 12
equal tokens brought 219 tok/s against 193 without.

**A comparison that was not one.** One round had llama.cpp ahead on a story, 104 tok/s against 88. The
two servers were not writing the same thing: llama.cpp's reasons by default, this one does when the
client asks. One row gave it away, 136 tokens where the other had 400.

**Videos.** Two frames share one pass through the vision model, whose patch convolution always had two
frames; a still image was both. Reading that code again showed that images had been resized with
the bicubic filter in `run` and the server, where this model wants Lanczos. The test did not see
it, because it prepared its picture by another path than the program does.
