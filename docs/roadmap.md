# Next

What is open, roughly in the order it would be taken up.

1. Qwen 4 (Qwen4-35B-A3B, December 2026). Done: reading the file (also split into two parts), the
   tokenizer, and a CPU reference checked on a tiny random model against a NumPy pass written
   from llama.cpp's graph. Next, in order: the CPU reference on the real file against llama.cpp
   (top tokens and logits on a few prompts, one past 2,048 tokens so that the sparse attention
   chooses); the chat format (an effort line in the system message, `<think>` without line
   breaks, the `tool` role); then the GPU engine. Its new parts: four residual streams through
   every layer and the mixers between them; the indexer, a second small key cache, a top-k over
   blocks and attention over the chosen positions; 8 of 256 experts per token (Inkling's
   expert kernels take 8 of 128); the n-gram table (about 11 GB at 4 bits) kept in main memory
   and read 16 rows per token. With it the 4-bit files leave about 20 to 24 GB for the card.
2. The wave-64 probe of [item 12](lab-notes.md#item-12) on the multi-query attention kernels of [item 16](lab-notes.md#item-16), now
   that the card stays at stock: they are faster in waves of 64 or with scalar loads and are
   held back as protection for an undervolted card (the portable batched kernels of
   [item 15](lab-notes.md#item-15) got what waves of 64 gave them in waves of 32, [item 23](lab-notes.md#item-23)).
3. What hung the card (items [6](lab-notes.md#item-6) and [12](lab-notes.md#item-12)): a day at stock settings had no hang
   ([Performance](performance.md)), and the card stays at stock. Whether it was the memory clock, the
   voltage or the power limit is not known and no longer looked for.
4. Prompts deep in a context with the half-precision cache: 30,000 tokens deep attention is 402
   of 1,134 us per token (value sum 181, scores 144, softmax 60) and the 8-bit cache is now
   ahead of it. Both kernels read their cache once per 16 queries; 32 queries per workgroup
   would halve that.
5. Prompts beyond 128 tokens per pass. Registers cap one wave at 128 tokens and the kernel is at
   57% of the instruction's ceiling. Untried: 16 rows per wave with 256 tokens (same registers,
   twice the input-tile loads), loading the next step's input tiles while the current one
   multiplies, and the delta-net step (46 of 831 us per token: its 256 key and query values per
   token arrive through 16 scalar loads that it waits for in turn).
6. Batches of 17 to 64 tokens: a pass of the matrix kernel costs about 70 ms whatever it
   carries (decode 0.18 and the first tile 0.28 of 0.47 ms per pass over a wide matrix).
7. Small batches ([item 23](lab-notes.md#item-23)): two rows per lane are unwritten for Q3_K, IQ4_NL and IQ3_S; the attention layers still sum their three products' parts in
   steps of their own (48 per pass); a batch of 17 to 20 tokens is slower per token than one
   of 16.
8. Generation at the start: the matrix products take about 19.5 of the 21.3 ms at stock clocks.
   The table formats were one lever ([item 24](lab-notes.md#item-24): IQ4_XS still reads at 756
   GB/s where Q4_K reads at 873, and Q6_K at 810); left to try are fewer dependent steps
   ([item 7](lab-notes.md#item-7)).
9. `gfxi chat` with lookup; longer Claude Code sessions; the test suite on the card (small
   models, Python packages); a real 100,000-token context.
10. Inkling prompts (3,243 tok/s on text, llama.cpp 2,003): the controllers are one workgroup
   per token and layer and 9% of a pass of 2,048 (a batch of them is a matrix product too);
   sorting, routing, convolutions, mixing and activation are 14% together; the 8-bit cache's
   window attention is still on the portable kernels (a 29,790-token text at 1,792 tok/s
   against 2,499). Inkling generation: the windowed attention is four kernels in a row
   (score, softmax, value sum, combine) for 1,024 positions, and with the default batch
   capacity of 2,048 they walk a ring of 3,072 places (1% of a token).
