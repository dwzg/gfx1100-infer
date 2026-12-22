// Environment switches. Every GFX_* variable the engine reads is listed here once, with what it
// does; the code asks for it by name (gfx::env(Env::NO_WMMA)), so a switch that is not in the
// table does not compile, `gfxi switches` prints the table, and a GFX_* variable that is set but
// not in it (a typo) is reported at start-up.
//
// Options a user is meant to set are command-line options of gfxi. What is here are selectors
// (which device), fallbacks to older or portable kernels kept for comparison and verification,
// tuning aids for measurements, and debugging aids.
#pragma once
#include <cstdlib>

namespace gfx {

// clang-format off
// X(name without the GFX_ prefix, kind, what it does)
#define GFX_ENV_SWITCHES(X) \
    X(DEVICE,            "select",   "Vulkan device to use: an index or a part of its name") \
    X(MAX_BINDING_MIB,   "select",   "largest buffer range to bind, in MiB (Mesa's CPU driver needs it for Inkling's expert buffers)") \
    X(WAVE,              "tuning",   "wave size for every kernel (32 or 64) instead of the engine's choice per kernel") \
    X(WAVE64,            "tuning",   "comma-separated parts of kernel names that run in waves of 64") \
    X(NO_WMMA,           "fallback", "no matrix-instruction kernels: prompts on the portable batched kernels") \
    X(WMMA_EMU,          "testing",  "the matrix-instruction path with the instruction replaced by plain arithmetic (any device)") \
    X(WMMA_MIN,          "tuning",   "smallest batch that takes the matrix instructions (default 17, Inkling 8)") \
    X(NO_ATTN_WMMA,      "fallback", "batch attention on the one-position-per-lane kernels") \
    X(NO_ATTN_WMMA8,     "fallback", "the same for the 8-bit cache only") \
    X(ATTN_OLD,          "fallback", "a single query on the multi-query attention kernels") \
    X(NO_SEG,            "fallback", "matrix products not split into column segments") \
    X(SEG_TARGET,        "tuning",   "workgroups a single-token product is split for (default 320; three times that for table formats)") \
    X(SEG_Q8,            "tuning",   "the same for Q8_0 matrices alone") \
    X(NO_ATTN_FUSE,      "fallback", "Muse Glimmer: attention in separate steps (scores, softmax, value sums), with the key cache by plane") \
    X(WINDOW,            "testing",  "Muse Glimmer: the sliding window's length instead of the file's (2,048), for the window on short texts") \
    X(WINDOW_POOL,       "testing",  "Muse Glimmer: positions the sliding-window layers' caches hold, all sequences together (default 49,152, less if the context needs the room)") \
    X(NM_TOP_K,          "testing",  "Mistral 5 Nano: the indexer's budget of positions instead of the file's (2,048), for the sparse attention on short texts") \
    X(NM_NO_CPU,         "testing",  "Mistral 5 Nano: a single token's experts in system memory read by the card over the bus instead of computed on the CPU") \
    X(NM_NO_MOVE,        "testing",  "Mistral 5 Nano: the experts stay where they were loaded, instead of the ones chosen most often moving to the card") \
    X(NM_NO_XW,          "testing",  "Mistral 5 Nano: a batch's experts on the portable kernels only, not on the matrix instructions") \
    X(NM_GROUP_MIN,      "tuning",   "Mistral 5 Nano: tokens in a batch from which its (token, expert) pairs are sorted by expert (16)") \
    X(NM_NO_GROUP,       "testing",  "Mistral 5 Nano: a batch's experts pair by pair, unsorted") \
    X(NM_CPU_THREADS,    "tuning",   "Mistral 5 Nano: CPU threads for a single token's experts in system memory (default: half the hardware threads)") \
    X(Q4_GATHER_SEGS,    "tuning",   "Qwen 4: the most segments a query's list of positions is cut into for the value sums (40; 32 is what it was)") \
    X(Q4_SCORE_PARTS,    "tuning",   "Qwen 4: the segments of a head's dimensions a single token's attention scores are computed in (4; 1: whole)") \
    X(Q4_QSPLIT,         "tuning",   "Qwen 4: the percent of a single token's attention query product recorded beside the indexer's query rotation (55)") \
    X(BSEG_TARGET,       "tuning",   "the same for the portable batched kernels: \"plain\" or \"plain,table\"") \
    X(TILE,              "tuning",   "tokens per workgroup of the portable batched kernels (2 to 8, or 16)") \
    X(TILE_POW2,         "fallback", "tiles of 2, 4, 8 and 16 tokens only, as before every size had its kernel") \
    X(ROWS,              "fallback", "1: one row per lane in the portable batched kernels") \
    X(ROWS_MIN,          "tuning",   "rows from which a matrix takes two rows per lane (default 4096)") \
    X(ROWS_TILES,        "tuning",   "tile sizes that take two rows per lane, each between spaces (\" 4 8 \")") \
    X(NO_PAIR,           "fallback", "gate and up products without the fused activation") \
    X(NO_HPAD,           "fallback", "half-precision input rows without padding (a whole number of pages apart)") \
    X(NORM_OLD,          "fallback", "the first normalisation kernel") \
    X(DN_OLD,            "fallback", "the delta-net update with its state in memory") \
    X(DN_GATE_PSUM,      "fallback", "the delta-net gates' partial results summed in steps of their own") \
    X(DRAFT_CAP,         "testing", "the drafter's logits with the model's scale and cap") \
    X(DRAFT_BLOCK,       "tuning", "tokens in a drafter's shorter block, the one known included") \
    X(DRAFT_LOG,         "testing", "a line per draft: its tokens' probabilities and how many are checked") \
    X(DRAFT_LEN,         "testing", "check so many of a drafter's tokens, whatever it thinks of them") \
    X(GUESS_REDO,        "fallback", "a wrong guess is taken back by processing the kept tokens again") \
    X(SCORES_BUDGET,     "testing",  "bytes of attention score scratch (bounds how many queries are scored together)") \
    X(VSUM_REPEAT,       "testing",  "run the attention value sum this many times (measurement)") \
    X(PAGE,              "testing",  "tokens per page of the attention cache") \
    X(PAGE_REVERSE,      "testing",  "hand cache pages out from the top") \
    X(Q4_NO_FAR,         "fallback", "Qwen 4: the choice of blocks without q4_idx_far: in registers for queries that see up to 131,072 positions, q4_idx_pick beyond") \
    X(Q4_FAR_WIDE,       "testing",  "Qwen 4: the choice of blocks by q4_idx_far with at least N words of blocks a lane (2, 4, 8), also where the registers would do") \
    X(KV_HOST,           "testing",  "the paged key and value caches in system memory, not on the card") \
    X(CARD_PAGES,        "testing",  "count only the first N cache pages as on the card: the others are treated as the part of a context in system memory") \
    X(TIER_CARD,         "testing",  "split the cache buffers of a context that was asked for even if it fits, with at most N positions on the card") \
    X(TIER_KEEP,         "tuning",   "a context partly in system memory: the first N pages of a sequence never leave the card (default 0)") \
    X(NO_ZERO_AHEAD,     "fallback", "batches on the matrix instructions: the value rows from a batch's end to the next multiple of 16 positions are left as they are, not written as zeros") \
    X(TIER_NO_RETURN,    "fallback", "a context partly in system memory: a conversation that is returned to keeps its pages where they are") \
    X(NO_TIER,           "fallback", "a context that does not fit on the card is an error, not put partly in system memory") \
    X(EXPERTS_HOST,      "testing",  "experts in system memory even where they fit: \"all\", or the fraction of their bytes (the rest of each layer's stay on the card)") \
    X(NO_VERIFY,         "testing",  "skip the check of uploaded weights and of the matrix-instruction kernels at start-up") \
    X(INK_NO_XW,         "fallback", "Inkling: expert products on the portable tile kernels") \
    X(INK_XW_MIN,        "tuning",   "Inkling, Qwen 4: tiles of 16 pairs from which an expert takes the matrix instructions (default 2, Qwen 4: 1)") \
    X(INK_XW_NOPAD,      "fallback", "Inkling, Qwen 4: leftover pairs of an expert on the portable kernels instead of a padded tile") \
    X(Q4_GROUP_MIN,      "tuning",   "Qwen 4: tokens in a batch from which its expert products go sorted by expert (default 48)") \
    X(Q4_NO_GROUP,       "fallback", "Qwen 4: a batch's expert products one (token, expert) pair at a time") \
    X(Q4_NO_MIXUP,       "fallback", "Qwen 4: a single token's stream mixing as a step after the up projection") \
    X(Q4_NO_RESNORM,     "fallback", "Qwen 4: the residual and the next mixer's norm as two steps") \
    X(Q4_ROUTE_OLD,      "fallback", "Qwen 4: expert routing in one workgroup per token (ink_route)") \
    X(Q4_IDX_OLD,        "fallback", "Qwen 4: the sparse attention's blocks scored and chosen in one workgroup per query") \
    X(Q4_TABLE_LAZY,     "fallback", "Qwen 4: the n-gram table is not read into memory in the background after loading") \
    X(Q4_TABLE_AROUND,   "fallback", "Qwen 4: page faults in the n-gram table read the pages around them as well (no MADV_RANDOM)") \
    X(Q4_FILL_SERIAL,    "fallback", "Qwen 4: a batch's n-gram rows fetched from the table by one thread") \
    X(Q4_NO_GATHER,      "fallback", "Qwen 4: the sparse attention scored over every position, the unchosen ones masked") \
    X(Q4_NO_DENSE,       "fallback", "Qwen 4: the block selection's steps also while no query sees more blocks than its budget") \
    X(Q4_DRAFT_EXACT,    "fallback", "Qwen 4: the prediction block's guess from the whole output projection, not through a coarse one (Q6_K)") \
    X(Q4_SCORE_INDIRECT, "fallback", "Qwen 4: a single query's block scores dispatched with the count read from the host's buffer, not for the whole context") \
    X(Q4_KEYS_BY_PLANE,  "fallback", "Qwen 4: the key cache ordered by plane as the other models', not four planes interleaved") \
    X(NO_TOP,            "fallback", "every position's logits to the host (a megabyte each), not only the blocks of 64 that hold the sampler's candidates") \
    X(Q4_COMBINE,        "fallback", "Qwen 4: a residual that no mixer follows at once by q4_combine, for single tokens and small batches too") \
    X(Q4_Q_WHOLE,        "fallback", "Qwen 4: a single token's attention products after the indexer's steps, not beside them") \
    X(Q4_PICK_SCAN,      "fallback", "Qwen 4: the choice of attention blocks reads the scores in every pass, not once into registers") \
    X(Q4_PICK_ALL,       "fallback", "Qwen 4: the choice of experts by counting among all of them, not within 32 lanes first") \
    X(Q4_PAIR_WHOLE,     "fallback", "Qwen 4: the experts' gate and up projection of a single token with one lane per row, not four") \
    X(Q4_RESNORM16,      "fallback", "Qwen 4: a small batch's residual and norm with 16 elements per lane, as large batches have it, not 4") \
    X(Q4_SHEXP_AFTER,    "fallback", "Qwen 4: the shared expert of a single token or a small batch after the routed ones, not step by step beside them") \
    X(Q4_NO_XW,          "fallback", "Qwen 4: expert products on the portable tile kernels") \
    X(INK_NO_FULL_WMMA,  "fallback", "Inkling: full-context layers' batch attention on the portable kernels") \
    X(INK_NO_ATTN_WMMA,  "fallback", "Inkling: window layers' batch attention on the portable kernels") \
    X(INK_TABLE_OLD,     "fallback", "Inkling: position-bias tables computed in the prepare kernel") \
    X(INK_SEG,           "tuning",   "Inkling: split its matrix products into column segments") \
    X(INK_DEBUG,         "debug",    "Inkling CPU reference: print intermediate values") \
    X(XW_TRACE,          "debug",    "print the start-up check of the expert kernels") \
    X(TRACE,             "debug",    "name every dispatch before it runs (the last name before a GPU reset is the kernel that hung)") \
    X(SKIP,              "debug",    "comma-separated parts of step names (label_kernel, label_copy) whose dispatches and copies are left out") \
    X(LOAD_TIMES,        "debug",    "print where the load time goes")
// clang-format on

enum class Env {
#define X(name, kind, doc) name,
    GFX_ENV_SWITCHES(X)
#undef X
        count_
};

struct EnvSwitch {
    const char *name, *kind, *doc;
};
inline const EnvSwitch &env_switch(Env e) {
    static const EnvSwitch table[] = {
#define X(name, kind, doc) {"GFX_" #name, kind, doc},
        GFX_ENV_SWITCHES(X)
#undef X
    };
    return table[(int)e];
}
// The variable's value, or null if it is not set.
inline const char *env(Env e) { return std::getenv(env_switch(e).name); }

}  // namespace gfx
