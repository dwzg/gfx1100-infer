// GPU inference engine: uploads the model to the device and runs the forward pass as a
// pre-recorded sequence of compute dispatches, one submission per token.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/dflash.h"
#include "core/env.h"
#include "core/inkling.h"
#include "core/model.h"
#include "core/nemochonk.h"
#include "core/qwen4.h"
#include "core/sampler.h"
#include "core/vision.h"
#include "vk/vk.h"

namespace gfx {

class GpuModel {
  public:
    // force_fp16: store every matrix as half-precision rows (the simple baseline path, for testing).
    // kv8: keep the key/value cache as 8-bit integers with a scale per 32 values (about half the
    //      memory and memory traffic of the half-precision cache, at a small accuracy cost).
    // n_ctx <= 0: use as much context as fits in the GPU memory that is free after loading the
    //      weights (capped at the model's trained context), keeping `reserve_bytes` unallocated.
    // batch: how many prompt tokens are processed together (1 disables batching).
    GpuModel(Device &dev, const GGUF &g, const ModelDesc &desc, int n_ctx, bool force_fp16 = false, bool kv8 = false, uint64_t reserve_bytes = 256ull << 20,
             int batch = k_default_batch, bool allow_wmma = true, const DflashDesc *drafter = nullptr);
    // Inkling 2 models. `want_expert`, a testing aid, limits which experts are uploaded (the rest
    // of each layer's expert buffer is left unwritten), for machines that cannot hold them all.
    using ExpertFilter = std::function<bool(int layer, int expert)>;
    GpuModel(Device &dev, const GGUF &g, const InklingDesc &desc, int n_ctx, bool kv8 = false, uint64_t reserve_bytes = 256ull << 20,
             int batch = k_default_batch, bool allow_wmma = true, const ExpertFilter &want_expert = {});
    static uint64_t bytes_per_token(const InklingDesc &d, bool kv8);
    // Qwen 4 models (gpu_qwen4.cpp).
    // mtp: load the file's multi-token-prediction block too, if it has one (see draft()).
    GpuModel(Device &dev, const GGUF &g, const Qwen4Desc &desc, int n_ctx, bool kv8 = false, uint64_t reserve_bytes = 256ull << 20, int batch = k_default_batch,
             bool allow_wmma = true, int mtp = k_mtp_off);
    static uint64_t bytes_per_token(const Qwen4Desc &d, bool kv8);
    // Mistral 5 Nano (gpu_nemochonk.cpp): its experts in system memory as far as the card has no
    // room for them; a context that would fill the card is k_nm_ctx tokens instead, or as much as
    // fits beside all the experts if that is more ...
    GpuModel(Device &dev, const GGUF &g, const NemoDesc &desc, int n_ctx, bool kv8 = false, uint64_t reserve_bytes = 256ull << 20, int batch = k_default_batch,
             bool allow_wmma = true);
    static constexpr int k_nm_ctx = 32768;
    // ... unless the experts the card has no room for then do not fit in the system memory it can
    // map, with k_nm_host_slack of that left for the rest: then smaller batches first, down to
    // k_nm_batch_min tokens, and then less context, down to k_nm_ctx_min.
    static constexpr int k_nm_ctx_min = 8192, k_nm_batch_min = 256;
    static constexpr uint64_t k_nm_host_slack = 512ull << 20;
    // Mistral 5 Nano's experts moved to the card at most after a prompt, every k_nm_move_every
    // single tokens (a story of 600 tokens, every 8 to 64 of them and 16 to 128 moves: 56 to 60
    // tok/s, without moves 34), and the experts on their way at a time (nm_rebalance).
    static constexpr int k_nm_moves_batch = 512, k_nm_moves_single = 32, k_nm_move_every = 16, k_nm_move_tmp = 4;
    // Where its experts went, as a line for the user; empty when they are all on the card.
    std::string nm_note() const;
    // The experts the last token used, per cache slot (Inkling; for tests).
    std::vector<std::vector<int>> last_experts();
    // Inkling and Qwen 4, for tests: keep the experts every token of a batch is given in every
    // cache slot (Qwen 4: layer; set before the first eval), and read them for token `token` of
    // the last batch.
    void trace_experts(bool on);
    std::vector<std::vector<int>> experts_of(int token);
    // With trace_experts on, Qwen 4: the blocks the sparse attention chose for that token, per layer (empty: none chosen, it saw everything).
    std::vector<std::vector<int>> blocks_of(int token) { return q4_ ? q4_blocks_of(token) : std::vector<std::vector<int>>{}; }
    int batch() const { return batch_; }
    // The most tokens one submission should process when `n_past` tokens are already in the
    // context: the kernel driver resets the GPU when a submission runs for more than 2 s (amdgpu's
    // lockup_timeout), and every token of a batch reads the whole attention cache.
    int batch_limit(int n_past) const;
    // Which weight formats passed the on-device check of the matrix-instruction kernels (empty if
    // the device has none, or they are disabled).
    const std::string &wmma_report() const { return wmma_report_; }
    // GPU bytes one token of context costs, for a given cache type.
    static uint64_t bytes_per_token(const ModelDesc &d, bool kv8);
    // What an engine allocates on the card on first use, and sets aside when it sizes a context
    // to the memory that is left: the pool for the partial results of batched products, and what
    // a guess needs: n_logits per guessed token, a copy of the recurrent `state`, and the
    // recurrent layers' inputs for the replay.
    static uint64_t first_use_bytes(uint64_t n_logits, uint64_t state, uint64_t replay = 0);
    ~GpuModel();

    // ---- Token streams ----
    // The attention caches are divided into pages that token streams ("sequences") take as they
    // grow, so several conversations share the context memory, and one can branch off another
    // without copying what they have in common. eval() and the calls below act on the selected
    // sequence; sequence 0 exists from the start.
    int seq_create();                        // a new, empty sequence
    void seq_destroy(int id);                // give its pages back (not the selected one)
    // A new sequence that starts as the first n positions of `src`, sharing their cache pages
    // (a shared page is copied when one of the two writes to it).
    int seq_fork(int src, int n);
    // Sliding-window layers (Muse Glimmer) keep only the pages their window reaches back to, and
    // older ones while there is room for them: the highest position up to n that sequence `id`
    // can be continued from. n itself for models without such layers.
    int seq_resumable(int id, int n) const;
    // The selected sequence's length is a position worth coming back to: what the window layers
    // need to continue from it goes last.
    void seq_keep();
    // Select the sequence eval() continues. The linear-attention state on the GPU is not part
    // of a sequence: the caller pairs sequences with state_save()/state_load().
    void seq_select(int id);
    int seq_selected() const { return active_; }
    int seq_len(int id) const { return seqs_[id].len; }
    void seq_truncate(int n);                // selected sequence: forget positions >= n
    // Cache pages that extending sequence `id` to `upto` positions would take from the free ones.
    int pages_needed(int id, int upto) const;
    int pages_owned(int id) const;           // pages only sequence `id` uses (what destroying it would free)
    int pages_free() const { return (int)free_pages_.size(); }
    int pages_total() const { return (int)page_ref_.size(); }
    int page_size() const { return (int)page_; }

    // Everything outside the attention caches that depends on the tokens processed so far: the
    // linear-attention state and the logits of the last token. Saved at position n of a sequence
    // and loaded back later, it lets that sequence continue from n (models without
    // linear-attention layers can continue from any position; for them this is just the logits).
    bool has_recurrent_state() const { return recurrent_bytes_ > 0; }
    size_t state_size() const { return recurrent_bytes_ + 4 * logits_.size(); }
    void state_save(std::vector<uint8_t> &out);
    void state_load(const std::vector<uint8_t> &in);
    void state_clear();                      // the state before the first token

    void reset();                            // selected sequence back to empty
    // Test aid: continue from position n as if n all-zero cache entries preceded it.
    void skip_to(int n);
    int n_past() const { return seqs_[active_].len; }
    int n_ctx() const { return n_ctx_; }     // longest sequence; also the positions all sequences share
    // A context asked for that does not fit on the card (Qwen 4, whose attention reads only the
    // positions it chose): the positions whose caches are on the card, the newest of a sequence;
    // the others are in system memory. n_ctx() when all of it is on the card.
    int card_ctx() const { return (int)std::min<uint64_t>((uint64_t)card_pages_ * page_, (uint64_t)n_ctx_); }
    // Process tokens at the next positions. Returns the logits for the last one.
    const std::vector<float> &eval(const int32_t *tokens, int n);
    // Images (Qwen 4): image tokens (core/vision.h, media_token) are looked up here, their
    // embeddings in place of a token's, and their positions make the rotations three-dimensional
    // (M-RoPE). Without a source an image token is an error. The source must outlive the engine's use of it.
    void set_media(MediaSource *m) { media_ = m; }
    // The logits' way to the host in parts. With top_blocks(k), k > 0, a pass sends, instead of
    // each position's logits (a megabyte across the bus, 52 us, and as much again for the host to
    // read), the k blocks of 64 logits that hold its largest (LogitView), chosen on the card: for
    // a sampler that keeps k candidates. top_max(): the most blocks, 0 where this model's passes
    // always send the logits. eval_view is eval with the view for a result; eval() and logits()
    // still give all the logits of the last token, which are then fetched from the card when
    // asked for (a submission of its own).
    int top_max() const;
    void top_blocks(int k);
    int top_blocks() const { return top_k_; }
    LogitView eval_view(const int32_t *tokens, int n);
    LogitView view();   // of the last token evaluated
    // Test aid: the card's choice (top_blocks(k) set) for n rows of logits the host gives, at most
    // guess_max() of them; the views hold until the next pass.
    std::vector<LogitView> top_of(const float *rows, int n);
    // Compute the last token's logits after every batch of a prompt, not only after the last one
    // (what llama-bench measures; `gfxi bench --each-logits`).
    void set_logits_every_batch(bool on) { logits_every_batch_ = on; }

    // Guessed tokens: tokens[0] is certain, tokens[1..n) are guesses at what follows it (n at most
    // guess_max()). `next` is called with the logits (a view of them) after each token in turn and returns the
    // token that really follows (or a negative value to stop); the first one that differs from
    // the guess ends the run. Returns how many of the tokens were kept, at least 1, and leaves
    // the sequence, the state and logits() as if exactly those had been evaluated. `out` receives
    // what `next` returned, one per kept token. A few tokens cost little more than one, so a run
    // of right guesses is nearly free, and a wrong one costs about a millisecond: attention only
    // looks back, and the linear-attention state is brought back to before the guess and
    // updated again for the kept tokens from what each layer fed it.
    int guess_max() const;
    // A model with a multi-token-prediction block (Qwen 4, loaded with it): the block's logits for
    // the token after `next`, where `next` is the token that follows what has been evaluated and
    // is evaluated next. A guess from the model itself, for eval_guess: {next, the draft's first
    // choice}. The block has caches of its own and runs over every position along with the
    // trunk, so this is one layer and the output projection, 0.9 ms.
    bool has_draft() const { return mtp_; }
    // A DFlash2 drafter was given to the constructor (gpu_dflash.cpp): draft_tokens writes up to
    // `max` guesses at what follows `first`, which is pushed next, and returns how many of them
    // are worth checking (eval_guess), perhaps none; draft_result says how it went. draft_lattice: what they are chosen from.
    bool has_drafter() const;
    int draft_tokens(int32_t first, int32_t *out, int max);
    void draft_result(int right, int checked);   // how many of the tokens checked were right
    DflashLattice draft_lattice(int32_t first, bool brief = false);   // brief: of a shorter block (k_draft_short)
    std::vector<float> draft_rows(int n);   // test aid: what the drafter was given of the last pass, of n tokens (fewer than guess_max())
    // The block's `mtp` argument. k_mtp_auto: loaded if the context asked for still fits beside
    // it, or, of a context that fills the card, at least k_mtp_min_ctx tokens are left with it
    // (the block is 0.55 GiB and one more cache; it makes generation a third faster).
    enum { k_mtp_off = 0, k_mtp_on = 1, k_mtp_auto = 2 };
    static constexpr int k_mtp_min_ctx = 40960;
    static constexpr uint64_t k_offload_margin = 512ull << 20;   // left free on the card when experts go to system memory
    // What k_mtp_auto decided, as a line for the user; empty when it was not asked or the file has no block.
    std::string draft_note() const;
    // Qwen 4: the bytes of the weights on the card, the trunk's or (block) what the prediction block adds.
    static uint64_t planned_bytes(const Qwen4Desc &d, bool block, uint64_t *fallback = nullptr);
    // coarse: the output projection from the two high bits of its weights only (Q6_K): logits to
    // choose candidates by, at two fifths of the bytes.
    const float *draft(int32_t next, bool coarse = false);
    // The block's first choice alone, as generation wants it: the coarse projection, the largest of
    // every 1,024 of its logits as candidates, and their rows exactly. The same token as from
    // draft()'s logits unless the largest is not its 1,024's largest in the coarse ones.
    int32_t draft_top(int32_t next);
    bool draft_coarse() const;   // whether draft_top goes that way (a Q6_K output matrix), or takes the largest of draft()'s logits
    void draft_choices(std::vector<int> &experts, std::vector<int> &blocks);   // with trace_experts: what the block chose in the last draft()
    int eval_guess(const int32_t *tokens, int n, const std::function<int32_t(const LogitView &logits)> &next, std::vector<int32_t> &out);

    // Save / restore the selected sequence with its state in a file, so a long prompt is only
    // paid for once. The file is tied to the model and cache type it was written with.
    void save_state(const std::string &path, const std::vector<int32_t> &tokens);
    std::vector<int32_t> load_state(const std::string &path);   // returns the tokens it was saved with
    // The tokens a saved context holds, without loading it; empty if the file is not a saved
    // context of this model and cache type.
    std::vector<int32_t> saved_tokens(const std::string &path) const;
    const std::vector<float> &logits();

    uint64_t weight_bytes() const { return weight_bytes_; }   // on the card
    uint64_t expert_host_bytes() const { return exp_host_done_; }   // experts in system memory (see alloc_experts)
    uint64_t state_bytes() const { return state_bytes_; }
    size_t dispatches_per_token() const;
    size_t barriers_per_token() const;
    // Forget the recorded forward passes; they are recorded again on use (after switching profiling on or off).
    void clear_programs() {
        programs_.clear();
        df_clear();
    }

    static constexpr int k_default_batch =
        256;                 // tokens per prompt batch: two passes of the matrix kernels; 1,219 tok/s against 1,157 at 128 (27B model, stock 7900 XTX)
    static constexpr int k_default_batch_ink =
        2048;   // for an Inkling model: its experts are shared among a batch's tokens, the more tokens the more (text, stock 7900 XTX: 1,631 tok/s at 256, 2,417 at 1,024, 2,659 at 2,048)
    // For a Qwen 4 model, for the same reason: a 5,476-token text on a stock 7900 XTX at 3,240 tok/s in batches of 256, 3,911 at 512, 4,278 at
    // 1,024 and 3,829 at 2,048 (UD-Q4_K_S; the 2-bit file, with half the weights on the card, does 4,416 at 2,048). The working buffers grow
    // with the batch: on 24 GB the 4-bit file has room for 98,000 tokens of context at 256, 90,000 at 512, 76,000 at 1,024 and 47,000 at 2,048.
    static constexpr int k_default_batch_q4 = 512;
    // For Mistral 5 Nano: most of its experts are in system memory, and a batch reads each of them
    // over the bus once a layer, however many of its tokens chose it (measured below).
    static constexpr int k_default_batch_nm = 1024;
    static constexpr uint32_t k_hpad = 64;   // unused elements after each token's row of half-precision activations (H_PAD in common.glsl)
    static constexpr uint32_t k_wmma_group = 128;   // tokens per workgroup of the matrix-instruction kernels (16 * NTT in matvec_q.comp)

  private:
    bool tile_forced_ = false, logits_every_batch_ = false;
    size_t ink_logit_rows_ = 0;   // rows of an Inkling model's output projection
    uint32_t tile_ = 4;   // tokens per workgroup in the batched matrix kernels (T in the shaders): 4, or 2 with GFX_TILE=2
    static constexpr uint32_t k_wmma_tile = 16;   // tokens per tile of the matrix-instruction kernels (inputs are converted in whole tiles)
    static constexpr uint32_t k_wmma_min_tokens =
        17;   // below this the portable batched kernels are used (16 tokens of a 27B model: 50 ms in one pass of theirs, 69 on the matrix instructions; 24 tokens: 86 and 73)
    static constexpr uint32_t k_rows2_min = 4096;   // rows from which the portable batched kernels take two rows per lane
    static constexpr uint32_t k_wmma_min_ink =
        8;   // an Inkling model: 8 tokens 298 tok/s against 291 on the portable kernels, 9: 324 and 241, 16: 423 and 350; below it the portable ones (7: 269 against 267, 6: 247 and 234, 5: 222 and 203)
    uint32_t wmma_min_ = k_wmma_min_tokens;   // the one in use (GFX_WMMA_MIN)
    static constexpr uint64_t k_scores_budget = 64ull << 20;   // bytes of score scratch (bounds how many queries are scored together)
    struct Matrix {
        uint32_t n_in = 0, n_out = 0;
        const struct PackFormat *fmt = nullptr;   // native quantised layout, or nullptr for fp16 rows
        std::vector<Buffer> chunks;   // consecutive row ranges
        std::vector<uint32_t> chunk_rows;   // rows in each chunk (its plane stride is rows rounded up to 64)
        std::vector<uint32_t> chunk_stride;   // optional explicit plane stride (when only some rows are computed)
        uint32_t stride(size_t c) const { return c < chunk_stride.size() ? chunk_stride[c] : (chunk_rows[c] + 63) / 64 * 64; }
        Buffer bias;   // fp32, optional
    };
    // An activation vector that feeds matrix products, with its 16-column block sums.
    struct Vec {
        Buffer v, s, h;
        uint32_t n = 0;
    };   // h: half-precision copy (matrix-instruction path only)
    struct Layer {
        bool recurrent = false;
        Buffer attn_norm, ffn_norm, qk_norm;
        Matrix wq, wk, wv, wo, wqkv, wz, wbeta, walpha, ssm_out, ffn_gate, ffn_up, ffn_down;
        Matrix ffn_gu;   // gate and up with their rows interleaved (then ffn_gate and ffn_up are empty)
        Buffer kc, vc;   // key cache (plane-major) / value cache (row-major)
        Buffer conv_w, dt, a, ssm_norm, state, hist;
        Buffer g_mixed, g_qkv, g_alpha, g_beta;   // a guess's inputs to this layer's state update, per token (see eval_guess)
        bool has_qk_norm = false;
        bool masked = false;   // sparse attention (Qwen 4): the softmax skips the positions the indexer left out (mask_sel_)
        uint32_t window = 0;   // a sliding window (Muse Glimmer): the softmax sees the last `window` positions only
        bool rope = true;
        Buffer attn_post, ffn_post;   // norms of the attention's and the feed-forward part's results (Muse Glimmer)
    };
    Matrix load_matrix(const TensorInfo *w, const TensorInfo *bias = nullptr);
    Matrix load_pair(const TensorInfo *gate, const TensorInfo *up);   // their rows interleaved; empty if there is no kernel for that
    Buffer load_qk_norm(const TensorInfo *q, const TensorInfo *k);
    Buffer load_vector(const TensorInfo *t);
    Buffer load_transposed(const TensorInfo *t);
    Buffer scratch(uint64_t n_floats);
    Vec scratch_vec(uint64_t n);
    // y[t] = M x[t] for the first n_tokens vectors of x; y holds vectors of m.n_out elements.
    void matmul(Program &p, const Matrix &m, const Vec &x, const Buffer &y, uint32_t n_tokens);
    uint32_t batch_tile(uint32_t n_tokens) const;
    void dispatch_batched(Program &p, const Matrix &m, size_t c, uint32_t row0, std::vector<Binding> b, const Buffer &y, uint32_t n_tokens);
    // Single-token products of matrices with few rows are computed in column segments (see
    // matvec_q.comp) into a partial buffer; the sums are emitted together by flush_sums(), which
    // must run before anything reads the results.
    struct PendingSum {
        Buffer part, y;
        uint32_t n, segs, stride;
    };
    std::vector<PendingSum> sums_;
    std::vector<Buffer> part_pool_, bpart_pool_;   // partial results: single-token products; batched ones
    size_t part_next_ = 0, bpart_next_ = 0;
    // A single-token product in pieces (matmul_groups): the window of row workgroups the next
    // matmul dispatches, and the partial-result buffer its pieces share.
    uint32_t mm_g0_ = 0, mm_g1_ = UINT32_MAX;
    Buffer mm_part_;
    static constexpr uint32_t k_wmma_waves =
        960;   // waves a matrix-instruction product is spread over (measured: 160 waves run at half the speed; 1,280 is 1% slower in the model, 640 3%)
    bool seg_ = false, flushing_ = false;   // segmenting allowed (while recording a program that watches its steps)
    uint32_t seg_target_q8_ = 320;   // workgroups a single-token product of a Q8_0 matrix is split for
    void flush_sums(Program &p);
    void watch_sums(Program &p);   // from here on, a step that touches a pending sum's result gets it summed first
    static uint64_t batch_part_bytes();
    Buffer batch_part(uint64_t bytes);
    struct Parts {
        Buffer buf;
        uint32_t segs, stride;
    };
    // Row workgroups [g0, g1) of a single token's product, to spread a large product over steps
    // that wait for other things; the pieces must cover the rows in order, the last one ending at
    // matmul_group_count. Its partial results are summed after the last.
    void matmul_groups(Program &p, const Matrix &m, const Vec &x, const Buffer &y, uint32_t g0, uint32_t g1);
    static uint32_t matmul_group_count(const Matrix &m) { return (m.n_out + 63) / 64; }
    Parts take_parts(const Buffer &y);   // for a kernel that adds up the partial results itself: y's pending sum (then removed), or y as a single part
    bool use_wmma(const Matrix &m, uint32_t n_tokens) const;
    void dispatch_wmma(Program &p, const Matrix &m, size_t chunk, uint32_t row0, const Buffer &xh, const Buffer &y, uint32_t n_tokens, bool may_split = false);
    void to_half(Program &p, const Vec &x, uint64_t row, uint64_t tokens);
    std::vector<const Matrix *> ink_matrices() const;
    std::vector<const Matrix *> q4_matrices() const;   // a Qwen 4 model's own matrices, for verify_wmma
    std::vector<Buffer> ink_guess_state() const;   // what eval_guess keeps a copy of for an Inkling model
    void verify_xw();   // the on-device check of the experts' matrix-instruction kernels
    bool xw_check(const struct PackFormat *fmt, const Buffer &w, const Buffer &scale, uint32_t n_in, uint32_t rows, uint32_t expert, uint32_t used,
                  uint32_t seed, double *diff);
    void q4_verify_xw();
    void q4_trace_experts(bool on);
    std::vector<std::vector<int>> q4_experts_of(int token);
    std::vector<std::vector<int>> q4_blocks_of(int token);
    bool ink_guess_keep();   // sets up what a guess's pass keeps for ink_guess_fix; false: wrong guesses are run again
    void ink_guess_fix(int kept, const Buffer &shadow);   // an Inkling model's matrices for verify_wmma
    void verify_wmma();
    void alloc_activations();
    void init_batching(int batch, bool allow_wmma);
    // movable: the bytes of extra_per_pos that may be in system memory with the caches, if may_tier.
    void init_context(uint64_t reserve_bytes, uint64_t fixed, int n_caches, uint64_t extra_per_pos = 0, uint64_t movable = 0, bool may_tier = false);
    Buffer alloc_rows(uint64_t row_bytes, bool movable);   // a cache of n_ctx rows, the card's pages first
    uint32_t free_page(size_t first_new);
    void move_page(uint32_t from, uint32_t to);   // a page's contents and every sequence's use of it, to a page nobody uses
    void pages_to_card();   // the selected sequence's newest pages, where part of the context is in system memory
    uint64_t first_use_bytes() const;
    // The largest context for `freeb` bytes of free card memory (0: none).
    uint64_t context_fit(uint64_t freeb, uint64_t reserve_bytes, uint64_t fixed, int n_caches, uint64_t extra_per_pos) const;
    void finish_init();
    // all_logits: the logits of every token, not only the last. attn_subs: how many sub-batches the
    // matrix-instruction attention kernels are recorded with (0: as many as 16 queries each need).
    Program &program(int n_tokens, bool all_logits = false, uint32_t attn_subs = 0, bool no_logits = false, bool dense = false, bool wide = false, int far = 0);
    struct Ink;   // everything specific to Inkling 2 models (gpu_inkling.cpp)
    std::shared_ptr<Ink> ink_;
    struct Q4;   // everything specific to Qwen 4 models (gpu_qwen4.cpp)
    std::shared_ptr<Q4> q4_;
    struct Nm;   // everything specific to Mistral 5 Nano (gpu_nemochonk.cpp)
    std::shared_ptr<Nm> nm_;
    struct Df;   // a drafter (gpu_dflash.cpp)
    std::shared_ptr<Df> df_;
    void df_load(const DflashDesc &d);
    std::unique_ptr<Program> df_record(uint32_t B);
    void df_clear();
    int df_layers() const;
    uint32_t window_heads(size_t cache) const;   // key heads of a cache in the window layers' pool, whose last ones are the drafter's
    uint64_t window_bytes_per_pos() const;
    struct Q4Mix;
    bool dn_sigmoid_ = false;   // the delta-net read-out's gate is a sigmoid (Qwen 4), not SiLU
    Buffer mask_sel_;   // the sparse attention's choice of blocks, per query (q4_idx_select.comp)
    uint32_t mask_stride_ = 0, mask_kpool_ = 0;
    // Scores and value sums for the chosen positions only: the list of positions a query attends
    // to and its length (q4_idx_union.comp); on the matrix instructions one list per tile of 16
    // queries, what they attend to between them, and the sub-batches that follow from the
    // lengths (q4_attn_plan.comp).
    Buffer gather_list_, gather_cnt_, gather_sub_, gather_ind_;
    uint32_t gather_cap_ = 0, gather_cap1_ = 0;   // room of a tile's list and of a query's (0: not in use)
    uint32_t gather_seg_ = 64;   // entries of a query's list per workgroup of the value sums
    uint32_t part_segs_ = 0;   // segments the value sums' partial results have room for at least (alloc_activations)
    Buffer table_for(const struct PackFormat *f);   // the codebook buffer of a format that needs one (loaded on first use)
    // What the steps of a pass share while it is recorded: the program, its tokens, whether every
    // token's logits are wanted (a guess), the attention sub-batches, and whether the
    // matrix-instruction kernels get half-precision inputs (for n16 tokens: whole tiles).
    struct Pass {
        Program &p;
        uint32_t N;
        bool all_logits;
        uint32_t attn_subs;
        bool halves;
        uint64_t n16;
        bool dense = false;   // Qwen 4: no query of the batch sees more blocks than its budget, so the sparse attention is not masked
        bool kv_done = false;   // Qwen 4: the attention's key and value products are already recorded (beside the indexer's)
        uint32_t q_done = 0;   // Qwen 4: row workgroups of the attention's query product already dispatched (beside the indexer's steps)
        bool lists = false;   // Qwen 4: the block selection wrote each query's list of positions itself (q4_idx_pick_l)
        bool wide = false;   // Qwen 4: the batch's attention on the matrix instructions scores every position and masks, no lists per tile
        int far = 0;   // Qwen 4: a query sees more than 32,768 blocks (1), 65,536 (2), 131,072 (3): which kernel chooses among them (q4_far)
    };
    bool record_norm(Pass &pass, const Buffer &xin, const Buffer &add, const Buffer &w, const Buffer &gt, const Vec &y, uint32_t len, uint32_t groups,
                     bool half = false, float eps = -1.0f);   // eps < 0: the model's
    // What a layer's last part leaves to be added to the residual: its result, or that after its post norm.
    const Buffer &part_out() const { return act_.post.v.valid() ? act_.post.v : act_.a; }
    void record_post_norm(Pass &pass, const Buffer &w);
    void record_logit_cap(Program &p, const Buffer &y, uint64_t n);
    void df_tap(Pass &pass, int il);
    void df_inject(Pass &pass);
    void record_delta_net(Pass &pass, Layer &l);
    void record_attention(Pass &pass, Layer &l);
    void record_ffn(Pass &pass, Layer &l);
    // record_ffn without its norm: from act_.h into act_.a. `stages`: the products (1), the
    // activation (2) and the down projection (4), for a caller that records other steps between
    // them. `split`: a single token's gate and up product in column segments with the activation
    // as a step of its own, instead of one kernel that does both.
    void record_swiglu(Pass &pass, Layer &l, uint32_t stages = 7, bool split = false);
    void record_output(Pass &pass, bool no_logits);
    void record_inkling(Program &p, uint32_t N, bool all_logits, uint32_t attn_subs);
    void record_qwen4(Program &p, uint32_t N, bool all_logits, uint32_t attn_subs, bool no_logits, bool dense, bool wide, int far);
    void record_nemo(Program &p, uint32_t N, bool all_logits, uint32_t attn_subs, bool no_logits, bool dense, int far);
    void nm_layer(Pass &pass, int il);
    void nm_trace_experts(bool on);
    void nm_cpu_setup();
    void nm_after_pass(int n);
    void nm_rebalance(int budget);
    std::vector<std::vector<int>> nm_experts_of(int token);
    bool nm_dense(uint32_t pos0, int n) const;   // whether no query of a Mistral 5 Nano batch sees more positions than the indexer's budget
    int nm_far(uint32_t pos0, int n) const;   // as q4_far, for its positions
    // One layer of a Qwen 4 pass on the streams `res` (il = n_layer: the prediction block's).
    void q4_layer(Pass &pass, int il, const Buffer &res, bool &normed, const Q4Mix *after);
    void run_draft(int32_t next, int which);
    void q4_mtp_input(Pass &pass);   // the prediction block's streams from the tokens' embeddings and the trunk's streams one position back
    uint32_t prep_batch(const int32_t *tokens, int n, uint32_t pos0);   // a batch's host inputs; returns its attention sub-batches
    uint32_t attn_counts(uint32_t pos0, int n, uint32_t *ind, uint32_t *w, uint32_t *sb, bool windowed) const;
    void q4_guess_replay(Program &p, int kept);   // the n-gram history again for the kept tokens of a guess
    void q4_mix(Pass &pass, const Buffer &res, uint32_t T, const Q4Mix &m, const Vec &out, bool halves, bool normed);
    bool q4_dense(uint32_t pos0, int n) const;   // whether a Qwen 4 batch at that position chooses no blocks (its pass then leaves the choosing out)
    int q4_far(uint32_t pos0, int n) const;   // how far it sees, for the choice of blocks (see Pass::far)
    bool q4_wide(uint32_t pos0, int n) const;   // whether its tiles of queries would attend to most of the context between them (see Pass::wide)
    void q4_fill(const int32_t *tokens, int n, uint32_t pos0);   // a Qwen 4 batch's host inputs (eval_batch)
    // The parts of an Inkling pass (gpu_inkling.cpp).
    struct InkPass;
    void ink_half(InkPass &ctx, const Vec &y);
    void ink_mv32(InkPass &ctx, const Buffer &w, uint32_t n_in, uint32_t rows, const Buffer &x, uint32_t xs, const Buffer &y, uint32_t ys);
    void ink_mix(InkPass &ctx, const std::vector<Buffer> &states, const Buffer &query, uint32_t nq, const Buffer &out, const Buffer *norm, const Buffer *sums);
    void ink_control(InkPass &ctx, const Buffer &cur, const Buffer &message, int ctl, const Buffer &norm, const Vec &out);
    void ink_conv(InkPass &ctx, const Buffer &x, const Buffer &out, uint32_t channels, const Buffer &w, uint32_t offset, const Buffer *taps, uint32_t heads,
                  const Buffer *base, bool experts);
    void ink_attention(InkPass &ctx);
    void ink_experts(InkPass &ctx);
    void ink_layer(InkPass &ctx, int slot, int ip, std::vector<Buffer> &blocks, const Buffer &block_store, const Buffer *messages);
    void eval_batch(const int32_t *tokens, int n, bool all_logits = false, bool no_logits = false);   // no_logits: more of the prompt follows
    Buffer logits_all_, logits_all_host_;   // [token][vocabulary], for eval_guess
    // top_blocks: the blocks' maxima as keys [token][blocks], the chosen blocks [token][1 + k],
    // their logits [token][k][64]; on the host the logits, then the blocks. logits_stale_: the
    // last pass sent blocks, logits_ is not the last token's, whose logits are logits_at_ on the
    // card and whose view is the view_at_-th of the pass.
    static constexpr int k_top_cap = 64;
    int top_k_ = 0, view_at_ = 0;
    bool logits_stale_ = false;
    Buffer top_keys_, top_blk_, top_val_, top_host_, logits_at_, top_rows_;
    bool top_active() const { return top_k_ > 0; }
    void record_top(Program &p, const Buffer &logits, uint32_t N, uint32_t stride);
    LogitView top_view(int at) const;
    void eval_run(const int32_t *tokens, int n);
    Buffer shadow_;   // GPU copy of the linear-attention state, to take a guess back
    std::unique_ptr<Program> shadow_save_, shadow_load_;
    bool mtp_ = false;   // Qwen 4: the prediction block is loaded and runs with every pass
    int mtp_auto_ = 0, n_ctx_req_ = 0;   // k_mtp_auto: 1 loaded, 2 left out; the context that was asked for (0: what fits)
    uint64_t mtp_fit_ = 0;   // k_mtp_auto: the context that fits (or would fit) beside the block
    bool coarse_ = false;   // while recording: single-token products of Q5_K and Q6_K matrices read the high bits only
    std::unique_ptr<Program> drafts_[6];   // draft(): the block alone for one token, without and with the choice of blocks
    Buffer draft_logits_, draft_logits_host_, draft_cand_, draft_exact_, draft_top_host_;
    std::map<int, std::unique_ptr<Program>> replays_;   // by number of tokens: the state update again, for the kept tokens of a guess
    Program &guess_replay(int kept);
    struct Seq {
        bool live = false;
        int len = 0;
        std::vector<uint32_t> pages;
        std::vector<int32_t> toks;   // Qwen 4: the tokens, for the n-gram embedding
        std::vector<RopePos> rpos;   // Qwen 4 with images: every position's rotary position; empty while that is the index
        std::vector<int32_t> wpages;   // window layers: their page for each of `pages`, -1 where it was given up
        std::vector<int> keeps;   // seq_keep()
        uint64_t used = 0;   // when it was last selected
    };
    MediaSource *media_ = nullptr;
    std::vector<RopePos> batch_pos_;   // the batch prep_batch prepared, when its positions are not the indices
    // The rotary positions of n tokens after the selected sequence into batch_pos_; false (and
    // batch_pos_ empty) when they are the indices, as for text that no image came before.
    bool batch_rope(const int32_t *tokens, int n);
    const int *q4_sections() const;
    RopePos rope_at(int i) const {
        const Seq &s = seqs_[active_];
        return s.rpos.empty() ? RopePos{i, i, i} : s.rpos[i];
    }
    void take_pages(uint32_t pos0, uint32_t n, size_t window_from = 0);
    void release_pages(Seq &s, size_t keep);
    void copy_page(uint32_t from, uint32_t to);
    // The window layers' pages, a smaller pool of their own (gpu_cache.cpp, "window layers").
    void take_window_pages(uint32_t pos0, uint32_t n, size_t from);
    void release_window_pages(Seq &s, size_t keep);
    uint32_t free_window_page(uint32_t pos0);
    void init_window_cache();
    uint32_t window_layout() const { return window_ ? page_ | key_shift_ << 24 | (df_ ? 1u << 31 : 0) : 0; }   // of a saved context's caches
    void copy_cache_page(const std::vector<std::pair<Buffer, Buffer>> &caches, uint32_t stride, uint32_t from, uint32_t to);
    int n_window_layers() const {
        int n = 0;
        for (const LayerDesc &l : d_.layers) n += !l.recurrent && l.window > 0;
        return n;
    }
    void write_page_table();
    using Regions = std::vector<std::pair<uint64_t, uint64_t>>;   // (offset, bytes) inside a buffer
    void read_regions(const Buffer &b, const Regions &r, std::vector<uint8_t> &out);
    void write_regions(const Buffer &b, const Regions &r, const uint8_t *data);
    // (window: of the window layers' caches, from the page where the window of position n starts)
    Regions key_regions(const Seq &s, int n, bool window = false, uint32_t heads = 0) const;   // heads: key heads, 0: the model's
    Regions value_regions(const Seq &s, int n, bool window = false, uint32_t heads = 0) const;
    Regions row_regions(const Seq &s, int n, uint64_t row) const;   // a cache with `row` bytes per position, page after page

    Device &dev_;
    const GGUF &g_;
    ModelDesc d_;
    int n_ctx_;
    bool force_fp16_ = false, kv8_ = false;
    bool half_native_ = false;   // F16 and BF16 matrices in the layout of the quantised formats (pack_format_half), so that they get those kernels
    std::vector<Layer> layers_;
    Buffer output_norm_;
    Matrix output_;
    Buffer ctl_, ind_, ind2_, sub_, embd_, logits_host_, dummy_;   // ind_, ind2_: workgroup counts of the attention kernels, which depend on the position
    std::vector<Seq> seqs_;
    int active_ = 0;
    uint32_t page_ = 1024, page_shift_ = 10;   // cache positions per page
    uint32_t card_pages_ = UINT32_MAX;   // pages below this are on the card, the others in system memory
    bool tiered_ = false;   // the cache buffers are split that way (not only counted so, GFX_CARD_PAGES)
    std::vector<uint32_t> page_ref_, free_pages_;   // sequences using each page; unused pages
    Buffer pt_;   // page table of the selected sequence, read by the attention kernels
    Buffer snap_, xfer_;   // host copies: linear-attention state; transfers
    std::unique_ptr<Program> snap_save_, snap_load_;
    uint64_t recurrent_bytes_ = 0;
    float ink_tau_alpha_ = 0, ink_tau_floor_ = 1, ink_softcap_ = 0;
    std::vector<std::pair<uint32_t, Buffer>> tables_;   // codebooks, by tensor type
    uint32_t stride_ = 0, kv_words_ = 0;   // cache plane stride (positions, padded) and words per head per position
    // A single query's scores in so many segments of a head's dimensions (attn_score1_p), the
    // segments after the first in score_parts_buf_; the softmax adds them (attn_soft_p). 1: whole.
    uint32_t score_parts_ = 1;
    Buffer score_parts_buf_;
    uint32_t key_shift_ = 0;   // the key cache interleaves 2^key_shift_ planes (key_cache.glsl); set before init_context
    std::vector<std::pair<Buffer, Buffer>> caches_;   // paged key / value caches, one pair per layer that attends to everything
    std::vector<std::pair<Buffer, uint64_t>> row_caches_;   // other paged caches, a row of the given bytes per position (Qwen 4's indexer keys)
    std::vector<Buffer> state_bufs_;   // everything else that depends on the tokens processed (cleared by reset)
    // Activations for up to batch_cap_ tokens (one vector per token, consecutive).
    struct Act {
        Buffer x, a, g, u, gu, qfull, kraw, vraw, q, qh, gate, scores, sh, zsum, segz, segp, part, mixed, z, alpha, beta, qkv, dn_o, logits;
        Vec h, act, mix, dn_on, h_last;
        Vec post;   // a part's result after its post norm (Muse Glimmer), which then joins the residual
    } act_;
    Buffer ones_;   // n_embd ones: the weight of a norm that has none
    // Sliding windows (Muse Glimmer; all of the same length): the attention kernels of a window
    // layer start at the page of the earliest position a sub-batch sees (window.glsl), with
    // workgroup counts of their own in indw_ and ind2w_ (laid out as ind_ and ind2_).
    // 16 query heads to a key head (Muse Glimmer), half-precision cache: a batch's attention in one
    // step (attn_fuse), a single query's with its heads as the tile (attn_weigh1, attn_vsum1_s),
    // the key cache by row. No scores of a batch go through memory, so a context costs little
    // beyond its caches.
    bool fuse_ = false;
    void record_attention_fused(Pass &pass, Layer &l);
    uint32_t fused_counts(uint32_t pos0, int n, uint32_t *w, uint32_t *sb, bool windowed) const;
    uint64_t attn_bytes_per_pos() const;   // scores, weights and partial sums, per position of the context
    uint32_t window_ = 0;
    // The window layers' passes count positions from the page where the window of the batch's
    // first query starts: a control buffer, page table and sub-batches of their own, so that
    // their kernels see a short context wherever the batch is.
    Buffer ctlw_, ptw_, subw_;
    std::vector<std::pair<Buffer, Buffer>> wcaches_;
    std::vector<uint32_t> wpage_ref_, wfree_;
    uint32_t wstride_ = 0;   // positions the window layers' caches hold
    uint64_t wpool_ = 0, seq_clock_ = 0;   // the same as wanted before the context is sized
    static constexpr uint32_t k_window_pool = 48 * 1024;   // that many by default: a dozen conversations' windows, or older pages
    static constexpr uint32_t k_window_pool_df =
        32 * 1024;   // with a drafter, whose caches are half as large as all of Muse Glimmer's window layers': the same memory
    static constexpr uint32_t k_draft_short = 8;
    static constexpr int k_window_keep = 65536;   // a sequence keeps a window each so many positions (a place to branch off)
    Buffer indw_, ind2w_;
    uint32_t win_lo(uint32_t first_pos) const { return window_ == 0 || first_pos + 1 <= window_ ? 0 : (first_pos + 1 - window_) / page_ * page_; }
    int batch_ = 1, batch_cap_ = 8, q_batch_ = 1;   // tokens per batch; allocated capacity; queries scored together
    uint32_t part_stride_ = 0;
    uint32_t attn_cap_tiles_ = 1;   // tiles of 16 queries whose scores and partial sums fit at the full context (matrix-instruction attention)
    // Wave size of the single-token kernels for quantised matrices. Everything else runs in waves
    // of 32 (see Device::pipeline for why); these read memory 3 to 5% faster in waves of 64, and
    // on the undervolted card that broke the denser kernels they stayed bit-identical over twenty
    // runs of a 1,513-token prompt (they wait for memory most of the time). 0 leaves the choice
    // to GFX_WAVE.
    static uint32_t wave_single() { return env(Env::WAVE) ? 0u : 64u; }
    bool wmma_ = false;   // device has the matrix instructions and they are allowed
    bool attn_wmma_ = false;   // attention of a batch on them as well (half-precision cache; attn_score_w / attn_vsum_w)
    static constexpr uint32_t k_attn_tile = 16;   // queries scored together there
    // Room for partial sums, in pages times tiles of 16 queries: a whole batch of 256 up to 65,536
    // positions, 16 queries at a million. More sub-batches than one leave the card waiting for the
    // last workgroups of each.
    static constexpr uint32_t k_fuse_sums = 1040;
    uint32_t fuse_cap_ = 0;
    static constexpr uint32_t k_fuse_jobs = 2048;   // chunks in a pass, at most
    uint32_t fuse_chunk_ = 16;   // pages times tiles of 16 queries whose scores are in memory at a time
    static constexpr uint32_t k_fuse_dims = 2;   // blocks of 16 dimensions per workgroup of attn_vsum1_s
    static constexpr uint32_t k_fuse_step = 2;   // tiles of 16 positions that attn_vsum1_s loads together
    static constexpr uint32_t k_fuse_pad =
        80;   // a row of one query's scores is longer than the context by that: rows a multiple of 4 KiB apart share cache sets
    static constexpr uint32_t k_attn_hpw = 2;   // query heads per workgroup of attn_vsum_w
    // Query heads per workgroup of attn_score_w: all that share a key head, up to 6; 16 in groups of 8.
    uint32_t attn_heads_w() const { return std::min<uint32_t>((uint32_t)(d_.n_head / d_.n_head_kv), 8); }
    // Query heads per workgroup of the single query's value sum: all that share a value head, up to
    // 8; of more, two, which then take 32 positions a step (attn_vsum1_32; attn_vsum.comp).
    uint32_t vsum_heads1() const {
        const uint32_t G = (uint32_t)(d_.n_head / d_.n_head_kv);
        return G > 8 && G % 2 == 0 ? 2 : G;
    }
    bool wmma_emu_ = false;   // testing: run that path with the matrix calls emulated
    std::vector<uint32_t> wmma_ok_;   // tensor types whose kernel passed the on-device check
    std::string wmma_report_;
    std::map<int64_t, std::unique_ptr<Program>> programs_;   // by number of tokens (plus k_all_logits for the variant with every token's logits)
    static constexpr int k_top = 1 << 16, k_wide = 1 << 17, k_dense = 1 << 18, k_no_logits = 1 << 19, k_all_logits = 1 << 20, k_far = 1 << 21,
                         k_attn_subs = 1 << 24,
                         k_guess_max = 16;   // k_far: times q4_far's 0 to 4; k_attn_subs: times the number of attention sub-batches
    std::vector<float> logits_;
    uint64_t weight_bytes_ = 0, state_bytes_ = 0;
    uint64_t cache_bytes_ = 0;   // the paged caches, all layers
    // Experts in system memory, for a model whose weights do not fit on the card. Every layer's
    // expert buffer keeps its first experts on the card and the rest in system memory (one buffer,
    // sparse binding), in proportion to its size, so that the kernels stay as they are and read
    // what is in system memory over the bus when a token picks such an expert.
    uint64_t exp_total_ = 0, exp_seen_ = 0;   // bytes of all expert buffers, and of those allocated so far
    uint64_t exp_host_total_ = 0, exp_host_done_ = 0;   // of them to put, and put, in system memory
    // Sets exp_host_total_ before the experts are loaded: `experts` is their size, `other` what
    // else must be on the card (the rest of the weights, the context, the reserve).
    void plan_expert_offload(uint64_t experts, uint64_t other);
    Buffer alloc_experts(uint64_t bytes);
};

}   // namespace gfx
