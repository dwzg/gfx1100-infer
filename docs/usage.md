# Using gfxi

- [Commands](#commands)
- [Claude Code](#claude-code)
- [Getting the most context out of 24 GB](#getting-the-most-context-out-of-24-gb)

## Commands

```sh
build/gfxi devices                          # which device, and which hardware features are usable
build/gfxi plan  model.gguf --vram 24       # GPU memory needed and how much context fits
build/gfxi run   model.gguf --chat -p "Why is the sky blue?" -n 200
build/gfxi chat  model.gguf --kv8 --ctx max                 # interactive, context kept between turns (Qwen-style and Inkling models)
build/gfxi serve model.gguf --kv8 --ctx max                 # Messages API server, e.g. for Claude Code
build/gfxi run   model.gguf --chat -p @edit_request.txt -n 2000 --lookup 8   # guess from the context (the server does by default)
build/gfxi serve qwen4.gguf --no-mtp                        # Qwen 4: without its prediction block's guesses (more context, slower)
build/gfxi run   model.gguf --kv8 --ctx max -p @long_prompt.txt --save-state doc.ctx   # process once
build/gfxi run   model.gguf --kv8 --load-state doc.ctx --chat -p "Summarise it."         # reuse
build/gfxi bench                            # kernel throughput on random data, dispatch cost
build/gfxi bench model.gguf                 # prompt and generation tokens per second (--profile: time per kernel; --text file: its tokens)
build/gfxi compare model.gguf               # GPU engine vs. CPU reference, logit by logit
build/gfxi test-matvec 12 model.gguf        # the matrix kernels of a weight format (12 = Q4_K) on the model's own weights
build/gfxi kernels matvec_q4_k --code       # the machine code the driver generated for a kernel
```

```sh
build/gfxi run   qwen4.gguf --mmproj mmproj-F16.gguf --image photo.jpg --chat -p "What is this?" -n 200
build/gfxi serve qwen4.gguf --mmproj mmproj-F16.gguf       # requests with images (PNG, JPEG)
```

Images, for Qwen 4 and Muse Glimmer 1.5: `--mmproj` names the vision tower's file, as llama.cpp's converter writes it
(`mmproj-*.gguf` beside the model, projector type `qwen3vl_merger` or `muse-glimmer-1.5`). `run --image FILE` (several
allowed) puts the pictures before the prompt's text, or where the prompt writes
`<|vision_start|><|image_pad|><|vision_end|>`. An image is resized as the model's processor does:
sides a multiple of 32 pixels, at least 64 and at most `--image-tokens` tokens (default 2,048; a
token covers 32 x 32 pixels). The tower runs on the card (1.06 GiB, loaded before the model, so
the context is sized without it); `--vision-cpu` runs it on the CPU instead, which suits small
pictures only (6.5 s for 300 tokens). The server takes image blocks (base64, `image/png` or
`image/jpeg`) in user messages and in tool results, which is how Claude Code's Read shows a
picture; other formats and images by URL get the note that the model cannot see them, and a
file that does not decode is a 400 error. A conversation's images come again with each request:
they are recognised and their tokens reused, but a context with an image is never written to the
prompt cache on disk.

Muse Glimmer's images take at most 1,024 tokens each unless `--image-tokens` says otherwise, and
small ones are not enlarged. Its vision model is large (1.9 billion weights), so it stays in system
memory, 2 GB with the `Q8_0` file, read at the first image; the card keeps 0.22 GiB of room for it.

Muse Glimmer 1.5 also reads videos, with `ffmpeg` and `ffprobe` installed:

```sh
build/gfxi run muse.gguf --mmproj mmproj-Q8_0.gguf --video clip.mp4 --chat -p "What happens here?" -n 400
```

It sees two frames a second (at most 600, spread over the whole length) and no sound. Two frames
together are up to 256 tokens, so a minute of video is about 16,000 tokens and takes 40 s of the
card. A smaller `--image-tokens` N lowers that to N / 4 tokens a pair. In requests to the server a
video is a content block like an image's, an addition of this server to the Messages API:
`{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`.
The usual containers are read (MP4, MOV, MKV, WebM, AVI, MPEG, FLV, Ogg, ASF, GIF); playlists and
other files that point to files are refused.

`--draft FILE` (`run`, `serve`) guesses tokens with a DFlash2 drafter, a small model made for the
large one (`dflash-*.gguf` beside Muse Glimmer 1.5). The text is the same as without it, at about
twice the speed or more ([performance](performance.md#muse-glimmer-15)). It takes the room of 128,000
tokens of context, and it needs the half-precision cache. The server still guesses by lookup where the last 12 tokens
(instead of 4) repeat something, since the drafter sees only the last 2,048 positions.

`run` defaults to greedy decoding; add `--temp 0.7 --top-k 20 --top-p 0.8` to sample.
`--device cpu` uses the slow scalar reference path. `GFX_DEVICE=<index|name>` picks a Vulkan device.

`gfxi switches` lists the `GFX_*` environment variables the engine reads: fallbacks to older or
portable kernels kept for comparison, tuning aids for measurements, and debugging aids (the
table is `src/core/env.h`). A `GFX_*` variable that is set but is not one of them is reported at
start-up.

## Claude Code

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
- **Ends reasoning that would use up the reply.** A model that reasons until `max_tokens` cuts
  it off has answered nothing, and the client's next attempt ends the same way. After three
  quarters of the request's `max_tokens` (`--think-budget N`: after N tokens if that is fewer; the
  request's own thinking budget if that is fewer still; `0`: never) the server writes the `</think>` itself, and
  the model goes on to its answer with the reasoning it has.
- **Notices a model that repeats itself.** A model can copy its next step from its last ones in
  the context, and every copy makes the next surer: the same tool call again and again, or two
  in turn, each with the same result, until the context is full. When the last calls and their
  results have come three times over (`--repeat-note N`), the server adds a note after the last
  result that says so; at ten times (`--repeat-stop N`) it answers in the model's place, which
  ends the client's turn. Calls whose results differ (waiting for something that changes) are
  not counted; `0` turns either off.
- **Holds back tool calls a request forbids.** With `tool_choice` none, or when the last message
  says "Do NOT call any tools" (Claude Code's request for a summary when it compacts a
  conversation, which still lists every tool), the reply cannot open a tool call: the sampler
  never draws the token that starts one. The prompt is the same as with tools allowed, so the
  conversation's cache is used in full. Qwen 4 had called a tool there after its reasoning; the
  summary came back empty and Claude Code ended the session.
- **Keeps reasoning in the conversation.** Earlier reasoning stays in the prompt (as Qwen 3.8's
  template does by default), so the conversation only ever grows at its end. `--drop-thinking`
  follows templates that drop it instead, at the cost of reprocessing each turn.

Options: `--think auto|on|off` (default: reason when the request enables thinking, which Claude
Code does), `--effort low|medium|high` (overrides the request; Qwen 3.8's template has effort
levels), `--temp/--top-k/--top-p` (defaults 0.6 / 20 / 0.95; the request's own sampling settings
are ignored unless `--client-sampling`), `--host`, `--port`, `--api-key`, `--model-id`,
`--conversations N`, `--checkpoints N`, `--prompt-cache DIR`, `--log-prompts`, `--dump-requests DIR`,
`--idle-exit S` (the server exits after S seconds without a connection and gives the card back:
for a service that is started when it is needed; started by a systemd socket unit, it takes
the listening socket from it, so the next connection starts it again and waits for the model).

**As a service that is started when it is needed.** A model that fills the card should not hold
it while nobody asks. With `--idle-exit S` the server exits after S seconds without a
connection, and a systemd socket unit starts it again at the next one: the connection waits
while the model loads (about 5 s with the file in the page cache).

```ini
# ~/.config/systemd/user/gfxi-serve.socket          (systemctl --user start gfxi-serve.socket)
[Socket]
ListenStream=127.0.0.1:8080

# ~/.config/systemd/user/gfxi-serve.service
[Unit]
Requires=gfxi-serve.socket
[Service]
ExecCondition=/bin/sh -c '! pgrep -x "gfxi|gfxv|llama-server" >/dev/null'   # one GPU process at a time
ExecStart=%h/.local/bin/gfxi serve %h/models/model.gguf --kv8 --prompt-cache %h/.cache/gfxi --idle-exit 600
Restart=on-failure
```

With `--prompt-cache` a start does not process Claude Code's system prompt again. Run a copy of
the binary, not the one in the build directory, if the tree is rebuilt while the server runs.

A fine-tune of Qwen 4 may carry a rewritten chat template in its file. The server recognises
the format by the effort line that opens the system turn and writes the prompt as Qwen 4's own
template does, tool list included; what such a template does differently is not followed.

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
- Not implemented: documents, images other than Qwen 4's and Muse Glimmer's with `--mmproj` (above), structured-output
  schemas (not enforced), tools that Anthropic's servers run (web search, web fetch, code
  execution), and `tool_choice` beyond forcing a call. The server says so where silence would
  mislead. In place of a picture it cannot show or a document the model reads a note that it
  cannot see it (given a bare placeholder, Qwen 4 described a picture it had never seen). A server-run tool beside other tools is left out; a request that offers
  nothing else is refused, because the model would write the search results from memory. Claude
  Code's WebSearch is such a request: it now reports the server's error, and the model goes on
  with WebFetch, which fetches the page itself and works.

## Getting the most context out of 24 GB

Three things decide how much context fits: how much memory the weights take, how many bytes each
token of context costs, and how much the desktop is already using.

- `--kv8` stores the attention cache in 8 bits instead of 16: 34.1 KiB per token instead of 64.1 KiB
  for Qwen 3.8 27B. It costs some accuracy (see Verification).
- `--ctx max` sizes the context from the GPU memory that is actually free after the weights are
  loaded, minus `--reserve` (default 0.25 GiB) and what the engine allocates on first use: the
  partial results of prompt batches and the buffers of guesses. A buffer that does not
  fit is not an error: the driver puts it in system memory, and what uses it is slow
  ([lab notes, item 33](lab-notes.md#item-33)). Close browsers and other GPU-heavy programs first.
- Pick the quantisation with `gfxi plan`. For Qwen 3.8 27B, with 1.5 GiB assumed for the desktop
  (computed from the files' tensor lists, not measured):

| File | Weights on GPU | Context, half-precision cache | Context, 8-bit cache |
|---|---|---|---|
| `UD-Q4_K_XL` (loaded on the card: 15.38 GiB; 0.75 GiB left for the desktop) | 15.38 GiB | 113,348 (112,640 measured) | 220,862 (measured: 206,848 since the 8-bit cache has matrix-instruction attention, whose scores for 16 queries take 2.3 KiB per position; 220,160 with `GFX_NO_ATTN_WMMA8=1`) |
| `UD-Q4_K_M` | 14.44 GiB | about 117,600 | 228,859 |
| `UD-Q4_K_S` | 13.49 GiB | about 132,600 | about 258,200 |
| `UD-IQ4_XS` | 12.66 GiB | 151,064 | 262,144 (the model's trained limit) |
| `UD-Q3_K_XL` | 11.79 GiB | 165,332 | 262,144 |

So `UD-IQ4_XS` with `--kv8` reaches the model's full 262,144 tokens on a card that also drives a
desktop, and `UD-Q4_K_S` comes within 2% of it. Going past 262,144 would need YaRN position scaling, which is not implemented.

Qwen4-35B-A3B keeps a context-length cache in 10 of its 40 layers (26.2 KiB per token at half
precision, 16.9 KiB at 8 bits, the sparse attention's indexer keys included) and its 10.7 GiB
n-gram table in main memory, so the weights on the card decide. `gfxi plan` for 24 GB with
0.75 GiB left for the desktop (computed from the files' tensor lists; the model was trained for
1,048,576 tokens):

| File | Weights on GPU | Context, half-precision cache | Context, 8-bit cache |
|---|---|---|---|
| `UD-IQ3_S` | 16.36 GiB | 249,690 (measured as the row below: 225,280 with `--no-mtp`, 187,392 with the prediction block) | 388,407 (measured: 337,920 with `--no-mtp`, 282,624 with the block, 296,960 with it and batches of 256) |
| `UD-Q3_K_XL` | 17.40 GiB | 208,240 | 323,929 |
| `UD-IQ4_XS` | 18.22 GiB | 175,297 | 272,684 |
| `UD-Q4_K_S` (loaded on the card: 20.32 GiB) | 20.27 GiB | 93,396 (measured with `--ctx max`, the desktop running and 0.25 GiB reserved: with `--no-mtp` 88,064 with batches of 256, 80,896 with the default 512, 65,536 with 1,024; with the prediction block, which is loaded by default, 51,200) | 145,283 (measured: 120,832) |
| `UD-Q4_K_M` | 21.16 GiB | 57,754 | 89,840 |
| `UD-Q4_K_XL` | 22.24 GiB | 14,753 | 22,949 |

The working buffers grow with the prompt batch (`--batch`), which is why the measured column
falls with it; the plan assumes batches of 256. The file has a multi-token-prediction block,
whose guesses make generation a fifth to a third faster and which takes 0.55 GiB and a cache
of its own: `gfxi run` and `gfxi serve` load it if the context asked for still fits beside it,
or, of a context that fills the card (the server's default, `--ctx max`), at least 40,960
tokens are left with it. `--no-mtp` leaves it out, `--mtp` loads it regardless; the engine
says which it did, and `gfxi plan` gives the context both ways. A saved context is loaded
the way it was made. The n-gram table is read row by row from the
mapped file: the first prompt after a cold start gets its rows from the disk and runs at well
under half the speed of the next. The engine reads the table into the page cache in the
background after loading (`GFX_Q4_TABLE_LAZY=1`: not), which needs its 10.7 GiB of free memory
to stay there.

A context longer than the table says can be asked for: `--ctx 262144` (`gfxi run`, `gfxi
serve`). Qwen 4's attention reads only the positions it chose, so the caches of the older
positions can be in system memory, where the card reads them over the bus
([lab notes, item 35](lab-notes.md#item-35)). The engine keeps as many of the newest
positions on the card as fit and says how many: beside `UD-Q4_K_S` 57,344 of 262,144
(90,112 with `--kv8`), the other 204,800 in 4.9 GiB of system memory. A conversation within
the card's part runs as before; 245,760 tokens deep generation is 137 tok/s (152 with
`--kv8`) and prompts average 1,770 tok/s over the whole text (2,150), where the 2-bit file,
which holds all of it on the card, gives 187 and 2,750. With several conversations in
such a context, the one the server returns to gets its newest pages back onto the card
([item 38](lab-notes.md#item-38)). The prediction block is left out of
such a context (`--mtp` loads it: 24,576 positions on the card). `--ctx max` and the
server's default never do this: they size the context to the card. `GFX_NO_TIER=1` makes a
context that does not fit an error again.

Inkling 2 Mini (`UD-Q4_K_M`, 15.0 GiB of weights on the GPU) keeps a context-length cache in only
8 of its 48 cache slots; the other 40 keep a 1,024-token sliding window. Its cache therefore costs
32.0 KiB per token at half precision and 17.0 KiB at 8 bits, and with the same 1.5 GiB left for
the desktop `gfxi plan` gives **228,607 tokens (half precision) or 435,120 tokens (8-bit)**.

Two things to know before relying on a very long context:

- **Filling it takes a while.** At about 700 tok/s a 100,000-token prompt is two and a half
  minutes. Save a long prompt once with `--save-state` and reuse it.
- **Generation slows down as the context fills**, because the whole cache is read for every token:
  measured with `UD-Q4_K_XL`, 47 tok/s at the start, 36 at 100,000 tokens and 30 at 200,000 with
  the 8-bit cache (see [Performance](performance.md)).
