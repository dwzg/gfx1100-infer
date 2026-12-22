# Next

What is open, roughly in the order it would be taken up.

1. Mistral 5 Nano runs with 30 GiB of its experts in system memory
   ([item 39](lab-notes.md#item-39)). Open there:
   - Prompts read every expert in system memory over the bus once a batch. A prompt
     computed layer by layer over all its batches would read them once a prompt; so would
     a larger batch, if its buffers fit.
   - The memory the card can map (the kernel's GTT limit) holds the experts with half a GiB
     to spare, which limits batch and context; the engine could say how much a larger
     `ttm.pages_limit` would give.
   - Guessed tokens: the file has no prediction block; lookup needs the delta-product
     layers' state to be replayed for the rejected guesses.
   - The CPU's MXFP4 products reach 32 to 34 GB/s of the 48 a plain read does.
2. Muse Glimmer 1.5 runs on the card ([item 40](lab-notes.md#item-40)). Open there:
   - Going back to a position deep in a long conversation whose window pages were given up
     starts from the last place kept (every 65,536 positions, while the pool has room). The
     pages could go to system memory instead.
   - The 8-bit cache still takes the older kernels.
   - A pass over 9 to 16 tokens takes 49 ms, one over 8 takes 25.7: kernels for sizes in
     between would let the drafter's longer guesses pay off more often.
   - A video's frame pairs go through the vision model one at a time, 0.65 s each, about
     0.1 of it the weights' way over the bus, which several pairs could share.
3. Qwen 4 (Qwen4-35B-A3B, December 2026) runs on the card, with guessed tokens and prompt
   batches on the matrix instructions ([item 25](lab-notes.md#item-25),
   [performance](performance.md#qwen-4)). What is open there:
   - Deep in a context, what depth still costs is the indexer
     ([item 26](lab-notes.md#item-26)): for a batch its scores, 512 queries against 7,500
     block keys at 30,000 tokens in single precision, a lane per block (7 ms of a 130 ms
     batch); for a token 0.27 ms ([item 31](lab-notes.md#item-31)): the scores (9 us a
     layer) and the choice of blocks (12), which the attention's products now run beside,
     and the attention over the chosen positions (25).
     The 2-bit file's Q6_K query product does not divide by rows; more column segments
     for its pieces are untried.
     The scores are a matrix product and would go on the matrix instructions, but
     half-precision scores choose other blocks where the margins are narrow. The threshold
     from which a batch's attention goes by lists per tile of queries (three budgets of
     context) was measured at two context sizes only, and the sub-batches that the lists
     make unnecessary are still dispatched, empty.
   - Prompts at the start of a context, a batch of 1,024: the experts are 38% (an expert
     with few pairs still costs a whole reading of its weights; sorting the pairs and the
     router's product, which reads the router once per token, are 10% together), the
     stream mixers 15%, the delta-net state update, which walks the tokens one after the
     other, 14%.
   - Batches of 2,048 are slower than 1,024 on the 4-bit file (not on the 2-bit one). The
     default batch could follow the memory that is left after the weights.
   - A buffer that does not fit on the card goes to system memory without a word
     ([item 33](lab-notes.md#item-33)); the engine could compare the driver's counters after
     the first pass and the first guess and say so.
   - Attention on the matrix instructions costs this model precision: 5e-3 to 1e-2 against
     the reference 2,800 tokens deep where the one-position-per-lane kernels give 1e-3 to
     3e-3 (`GFX_NO_ATTN_WMMA=1`). The queries and the weights are half precision there.
     At one token of another text, 512 tokens in, a batch is 4.7e-2 off (top token the
     same) where single tokens are 3.0e-3; attention and the experts' kernels both
     contribute ([item 26](lab-notes.md#item-26)). To find: which half-precision operand it
     is, and what a second product for the low part of the queries would cost.
   - The first prompt after a cold start reads its n-gram rows from the disk, at the 39,000
     random reads a second this disk gives (1,717 tok/s instead of 3,911 for a text of 5,476
     tokens; [item 27](lab-notes.md#item-27)). Only fewer reads would help: the table on the
     card fits beside the 2-bit file only.
   - Not measured: the quantisations other than `UD-Q4_K_S`, `UD-IQ3_S` and `UD-IQ2_XXS` (`gfxi plan` only), the model behind `gfxi serve` with Claude Code.
   - A context partly in system memory ([item 35](lab-notes.md#item-35)): which pages stay
     on the card could follow what was attended to, if the choices came to the host (keeping
     the first pages helped one text's generation by 6% and cost its prompt 3%); the
     prediction block is left out, though with it a reply 249,410 tokens deep came at 142
     tok/s instead of 128 (the prompt took 239 s instead of 173); the scores of a prompt
     batch (1,536 bytes per position) are allocated for the whole context, though dense
     attention is used up to three budgets only, and their row stride is the key planes'.
   - Very deep ([item 38](lab-notes.md#item-38)): what a token 245,760 deep costs more than
     one 28,672 deep is now the indexer's scores, 49 us a layer for 61,440 block keys, 31 MB
     read per layer and token; keys of fewer bytes would be a change of accuracy to measure.
   - Weights of zero on the matrix instructions ([item 37](lab-notes.md#item-37)): Inkling's
     ring layers give the places a query does not count a weight of zero, and what those
     places hold was not examined; `gfxi test-context --history` does not run for Inkling.
   - `gfxi test-context` on the real 4-bit file fails where its two ways of splitting a prompt
     choose differently at a near-tie ([verification](verification.md)); it would have to follow
     the experts as `compare --follow` does to tell that from a wrong cache.
   - Generation (items [30](lab-notes.md#item-30), [31](lab-notes.md#item-31)): 5.08 ms a token where reading the weights
     takes 3.5; the rest is about 680 steps at 2 to 3 us each. Steps that could be merged:
     the delta-net's three small steps; the mixer's four (its activation inside the up
     projection was slower). The output projection is 0.58 ms of
     every token; the draft's now goes through the weights' high bits (Q6_K only; the
     2-bit file's Q5_K has one high bit, too few). Of the logits only the blocks a sampler reads go to
     the host ([item 32](lab-notes.md#item-32)); Qwen 3.8 and Inkling still send all of them,
     and a sampler without a top-k gets all.
   - The multi-token-prediction block gives one guess per step
     ([item 29](lab-notes.md#item-29); on by default where the context allows,
     [item 34](lab-notes.md#item-34)): +19 to +35% generation. Open: a second guess from the
     block's own output where the first is nearly always right; guesses in `gfxi chat`; a
     saved context that says which way it was made, so that loading it picks the same.
4. The wave-64 probe of [item 12](lab-notes.md#item-12) on the multi-query attention kernels of [item 16](lab-notes.md#item-16), now
   that the card stays at stock: they are faster in waves of 64 or with scalar loads and are
   held back as protection for an undervolted card (the portable batched kernels of
   [item 15](lab-notes.md#item-15) got what waves of 64 gave them in waves of 32, [item 23](lab-notes.md#item-23)).
5. What hung the card (items [6](lab-notes.md#item-6) and [12](lab-notes.md#item-12)): a day at stock settings had no hang
   ([Performance](performance.md)), and the card stays at stock. Whether it was the memory clock, the
   voltage or the power limit is not known and no longer looked for.
6. Prompts deep in a context with the half-precision cache: 30,000 tokens deep attention is 402
   of 1,134 us per token (value sum 181, scores 144, softmax 60) and the 8-bit cache is now
   ahead of it. Both kernels read their cache once per 16 queries; 32 queries per workgroup
   would halve that.
7. Prompts beyond 128 tokens per pass. Registers cap one wave at 128 tokens and the kernel is at
   57% of the instruction's ceiling. Untried: 16 rows per wave with 256 tokens (same registers,
   twice the input-tile loads), loading the next step's input tiles while the current one
   multiplies, and the delta-net step (46 of 831 us per token: its 256 key and query values per
   token arrive through 16 scalar loads that it waits for in turn).
8. Batches of 17 to 64 tokens: a pass of the matrix kernel costs about 70 ms whatever it
   carries (decode 0.18 and the first tile 0.28 of 0.47 ms per pass over a wide matrix).
9. Small batches ([item 23](lab-notes.md#item-23)): two rows per lane are unwritten for Q3_K, IQ4_NL and IQ3_S; the attention layers still sum their three products' parts in
   steps of their own (48 per pass); a batch of 17 to 20 tokens is slower per token than one
   of 16.
10. Generation at the start: the matrix products take about 19.5 of the 21.3 ms at stock clocks.
   The table formats were one lever ([item 24](lab-notes.md#item-24): IQ4_XS still reads at 756
   GB/s where Q4_K reads at 873, and Q6_K at 810); left to try are fewer dependent steps
   ([item 7](lab-notes.md#item-7)).
11. `gfxi chat` with lookup; longer Claude Code sessions; the test suite on the card (small
   models, Python packages); a real 100,000-token context.
12. Inkling prompts (3,243 tok/s on text, llama.cpp 2,003): the controllers are one workgroup
   per token and layer and 9% of a pass of 2,048 (a batch of them is a matrix product too);
   sorting, routing, convolutions, mixing and activation are 14% together; the 8-bit cache's
   window attention is still on the portable kernels (a 29,790-token text at 1,792 tok/s
   against 2,499). Inkling generation: the windowed attention is four kernels in a row
   (score, softmax, value sum, combine) for 1,024 positions, and with the default batch
   capacity of 2,048 they walk a ring of 3,072 places (1% of a token).
