// The vision towers of Qwen 4 and Muse Glimmer 1.5: what turns an image into the embeddings the language model reads in
// place of its image tokens, and how those tokens are placed.
//
// The tower comes in a file of its own (a "projector" GGUF, as llama.cpp's converter writes it,
// architecture "clip", projector type "qwen3vl_merger"). It is the Qwen3-VL vision transformer:
//   - The image is resized so both sides are multiples of 32 pixels (smart_resize: the aspect
//     ratio kept, the pixel count between two limits), normalised, and cut into patches of 16 x 16
//     pixels. A patch's embedding is a linear map of its 768 values; the map is a 3-D convolution
//     over two frames of a video, and a still image is both frames.
//   - A learned position embedding on a 48 x 48 grid, resampled bilinearly to the image's grid of
//     patches, is added.
//   - 27 transformer blocks: layer norms with a bias, attention of every patch to every patch with
//     a two-dimensional rotary encoding (a head's first half rotated by the patch's row, its second
//     half by its column), and a GELU feed-forward.
//   - The merger: a layer norm, then each 2 x 2 square of patches side by side (4 x 1152 values)
//     through two linear maps to one embedding of the language model's width. An image of
//     W x H pixels is (W / 32) * (H / 32) tokens.
// The patches are kept in the merger's order throughout (each 2 x 2 square's four in a row,
// squares row by row), so the merger's input is consecutive rows.
//
// Muse Glimmer 1.5's tower ("muse-glimmer-1.5") differs in this:
//   - Patches of 14 x 14 pixels; the image is stretched to a whole number of 28-pixel squares, at
//     most 1,024 of them unless asked for more, and never enlarged (Lanczos).
//   - 50 blocks, after a layer norm of the patches. Three of four attend only within windows of
//     32 x 32 patches; every fourth and the last to the whole image. The rotary encoding turns
//     neighbouring values (2i, 2i + 1) of a head, its first half by the patch's column, its second
//     by the row, both counted from 1. GELU is the exact one.
//   - The position embedding is a 32 x 32 grid, resampled with pixel centres aligned.
//   - The merger puts the four patches' values of a channel side by side, and has three maps
//     without a bias.
//   - Two frames of a video are one input of the patch convolution (core/video.h). They are resized
//     to whole squares of 56 pixels, at most 256 of them, and after the blocks each 2 x 2 patches
//     are averaged, so that a token covers 4 x 4.
//   - An image's tokens are ordinary positions of the text (<|image_start|>, tokens, <|image_end|>).
// The towers keep its patches window by window (vision_windows), so a window's are consecutive.
//
// In Qwen 4's token stream an image is <|vision_start|>, one token per embedding, <|vision_end|>. The
// language model's rotary encoding has three positions per token (time, row, column, "M-RoPE"):
// text has the same number in all three, an image's tokens share the time of its first token and
// count rows and columns from it, and the text after an image continues at the largest of them
// plus one. So an image of 20 x 15 tokens takes 300 places in the cache but advances the position
// by only 20.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>

#include "gguf.h"
#include "image.h"

namespace gfx {

class ThreadPool;

struct VisionLayer {
    const TensorInfo *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;
    const TensorInfo *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *k_b = nullptr, *v_w = nullptr, *v_b = nullptr;   // Muse: apart
    const TensorInfo *qkv_w = nullptr, *qkv_b = nullptr, *out_w = nullptr, *out_b = nullptr;
    const TensorInfo *up_w = nullptr, *up_b = nullptr, *down_w = nullptr, *down_b = nullptr;
};

struct VisionDesc {
    bool muse = false;          // Muse Glimmer 1.5's tower
    int window = 0;             // the side of an attention window in patches (0: every block attends to the whole image)
    int default_tokens = 2048;  // most tokens per image unless told otherwise
    // Whether block il attends to the whole image.
    bool global(int il) const { return !window || (il + 1) % 4 == 0 || il + 1 == n_layer; }
    int n_embd = 0, n_head = 0, head_dim = 0, n_ff = 0, n_layer = 0;
    int patch = 0, merge = 0, out_dim = 0, pos_side = 0;   // pos_side: the learned position grid is pos_side x pos_side
    float eps = 1e-6f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, std[3] = {0.5f, 0.5f, 0.5f};
    float rope_base = 10000.0f;
    // Pixel limits of the resize (the model's image processor: 65,536 to 16,777,216).
    int64_t min_pixels = 65536, max_pixels = 16777216;
    const TensorInfo *patch_w0 = nullptr, *patch_w1 = nullptr, *patch_b = nullptr, *pos_embd = nullptr;
    const TensorInfo *pre_ln_w = nullptr, *pre_ln_b = nullptr, *mm1_w = nullptr;   // Muse
    const TensorInfo *post_ln_w = nullptr, *post_ln_b = nullptr;
    const TensorInfo *mm0_w = nullptr, *mm0_b = nullptr, *mm2_w = nullptr, *mm2_b = nullptr;
    std::vector<VisionLayer> layers;

    int patch_values() const { return 3 * patch * patch; }    // a patch's inputs, per frame
    static constexpr int k_video_tokens = 256, k_video_pool = 2;   // Muse: most tokens per pair of frames; patches averaged, each way
    int unit() const { return patch * merge; }                 // the side of the square one token covers, in pixels
};

bool is_vision(const GGUF &g);
// Throws std::runtime_error naming what is missing or unexpected.
VisionDesc describe_vision(const GGUF &g);

// The size an image is resized to (smart_resize of the model's image processor): both sides
// multiples of desc.unit(), the aspect ratio about the same, the pixel count within the limits.
// max_tokens > 0 lowers the upper limit to that many tokens.
void vision_size(const VisionDesc &d, int w, int h, int max_tokens, int &out_w, int &out_h, int pool = 1);

// An image made ready for the tower.
struct VisionInput {
    int gw = 0, gh = 0;              // tokens across and down; the patches are (merge * pool * gw) x (merge * pool * gh)
    int pool = 1;                    // a video's: 2 x 2 patches are averaged before the merger
    std::vector<float> patches;      // [n_patches()][patch_values()], in the merger's order; channel, row, column within
    std::vector<float> second;       // the second frame's (empty: a still image, which is both)
    int n_tokens() const { return gw * gh; }
    int n_patches(int merge) const { return n_tokens() * merge * merge * pool * pool; }
};
// Resize (bicubic, Muse: Lanczos, as PIL resamples), normalise and cut into patches.
VisionInput vision_prepare(const VisionDesc &d, const Image &img, int max_tokens);
// The same for two frames of a video of the same size (Muse).
VisionInput vision_prepare_pair(const VisionDesc &d, const Image &first, const Image &second, int max_tokens);
// Bicubic (or Lanczos) resampling of 8-bit RGB as PIL does it (its fixed-point coefficients, horizontal pass
// first, each pass rounded to 8 bits); exposed for tests.
Image resize_bicubic(const Image &src, int w, int h, bool lanczos = false);

// The learned position embedding resampled to a grid of pw x ph patches (bilinear, corners
// aligned), in the merger's order: [pw * ph][n_embd]. `table` is the pos_side^2 x n_embd grid.
std::vector<float> vision_pos_embd(const VisionDesc &d, const float *table, int pw, int ph);
// The rotary angles of every patch, in the merger's order: [n_patches][head_dim / 2] as
// (cos, sin) pairs, for pairs (i, i + head_dim / 2) of a head (Muse: 2i, 2i + 1).
std::vector<float> vision_rotations(const VisionDesc &d, int pw, int ph);
// The order in which a tower with windows keeps an image's 2 x 2 squares: window after window.
struct VisionWindows {
    std::vector<int> square;           // place in that order -> place in the merger's order
    std::vector<int> first, last;      // per place: the squares [first, last) of its window
    // Rows of `per` values per square, from the merger's order into this one, and back.
    void apply(std::vector<float> &rows, size_t per) const;
    void undo(std::vector<float> &rows, size_t per) const;
};
VisionWindows vision_windows(const VisionDesc &d, int gw, int gh);
// A video's averaged patches in the merger's order: which 2 x 2 square each is the average of.
std::vector<int> vision_pool_order(const VisionInput &in);

// The tower on the CPU: scalar, single precision, for checking the GPU's (and for machines
// without one). Weights are decoded from the file once, on first use.
class VisionRef {
  public:
    VisionRef(const GGUF &g, const VisionDesc &d, int n_threads);
    ~VisionRef();
    // [n_tokens][out_dim]
    std::vector<float> encode(const VisionInput &in);
    // The residual after block `layer` (0-based; -1: the input to the first block), [n_patches][n_embd],
    // of the last encode(): for locating a difference.
    std::vector<float> trace(int layer) const { return layer + 1 < (int)trace_.size() ? trace_[layer + 1] : std::vector<float>{}; }
    void keep_trace(bool on) { keep_trace_ = on; }

  private:
    const float *full(const TensorInfo *t);
    // y[t][rows] = W x[t] + b for T inputs of W's column count
    void linear(const TensorInfo *w, const TensorInfo *b, const float *x, float *y, int T);
    void layer_norm(const float *x, const TensorInfo *w, const TensorInfo *b, float *y, int T, int n);

    VisionDesc d_;
    std::unique_ptr<ThreadPool> pool_;
    std::vector<std::pair<const TensorInfo *, std::vector<float>>> decoded_;
    bool keep_trace_ = false;
    std::vector<std::vector<float>> trace_;
};

// ---- Images in a token stream ----
//
// An image token is a negative number that names the image (a slot) and the token's index in it:
// -2 - (slot << 14 | index); -1 is the engines' mark for a token they do not know. The engines turn it into the image token's id (<|image_pad|>, which
// the n-gram embedding hashes) and its embedding; everything that compares token streams (the
// server's reuse of processed context) tells two images apart by their slots, as long as one
// slot is never given to two different images.
constexpr int k_media_index_bits = 14;   // up to 16,384 tokens per image
constexpr int k_media_max_tokens = 1 << k_media_index_bits;
constexpr int k_media_max_slots = (1 << (31 - k_media_index_bits)) - 1;
inline bool is_media(int32_t t) { return t <= -2; }
inline int32_t media_token(int slot, int index) { return -2 - (int32_t)(((uint32_t)slot << k_media_index_bits) | (uint32_t)index); }
inline int media_slot(int32_t t) { return (int)((uint32_t)(-2 - (int64_t)t) >> k_media_index_bits); }
inline int media_index(int32_t t) { return (int)((uint32_t)(-2 - (int64_t)t) & (k_media_max_tokens - 1)); }

// Where the engines find what an image token stands for.
class MediaSource {
  public:
    virtual ~MediaSource() = default;
    // Tokens across and down; false if the slot is unknown.
    virtual bool grid(int slot, int &gw, int &gh) const = 0;
    // The embeddings of the slot's tokens, [gw * gh][n_embd of the language model]; computed if
    // they have to be. Valid until the next call.
    virtual const float *rows(int slot) = 0;
};

// The images of a program: each distinct image (by its file's bytes) gets a slot once, and its
// embeddings are computed when an engine first asks for them and kept while they fit in
// `cache_bytes` (the least recently used go first, and are computed again if asked for again).
// The resized pixels are kept as well, up to `source_bytes`; a server registers a conversation's
// images again with every request, which brings back what was let go. Safe to use from several
// threads; only rows() lets anything go, so a pointer it returned stays valid until the next rows().
class ImageStore : public MediaSource {
  public:
    using Encoder = std::function<std::vector<float>(const VisionInput &)>;
    ImageStore(const VisionDesc &d, Encoder encode, int max_tokens, uint64_t cache_bytes = 512ull << 20, uint64_t source_bytes = 1ull << 30);
    // The slot of an image file's bytes (PNG or JPEG): decoded and resized the first time only.
    // Throws std::runtime_error if it cannot be decoded.
    int add(const uint8_t *data, size_t n);
    // Two frames of a video, which are one input; slot >= 0: the pixels of that one again.
    int add_pair(const Image &first, const Image &second, int slot = -1);
    int add(const Image &img);   // pixels that did not come from a file: a slot of their own every time
    // The tokens that stand for the image in a token stream (media_token).
    std::vector<int32_t> tokens(int slot) const;
    bool grid(int slot, int &gw, int &gh) const override;
    bool kept(int slot) const;   // its pixels or its embeddings are still here (else add() it again)
    const float *rows(int slot) override;
    int max_tokens() const { return max_tokens_; }
    double encode_seconds() const { return encode_s_; }   // spent in the encoder so far

  private:
    struct Entry {
        int gw = 0, gh = 0;
        Image pixels, second;       // resized; empty once let go; second: a pair's
        size_t bytes() const { return pixels.rgb.size() + second.rgb.size(); }
        std::vector<float> embd;    // empty until asked for, or once let go
        uint64_t used = 0;
    };
    int put(Image resized, uint64_t key, bool keyed, Image second = {});
    void trim(int keep);

    VisionDesc d_;
    Encoder encode_;
    int max_tokens_;
    uint64_t cache_bytes_, source_bytes_, clock_ = 0;
    double encode_s_ = 0;
    std::vector<Entry> slots_;
    std::unordered_map<uint64_t, int> by_key_;
    mutable std::mutex mu_;
};

class Tokenizer;
// What a prompt has where an image goes: <|image_pad|> (Qwen 4) or <|patch|> (Muse Glimmer); -1: neither.
int32_t image_pad_token(const Tokenizer &tok);
// Each `pad` of ids, in order, becomes the tokens of the next of `slots`; throws if the counts differ.
void expand_media(std::vector<int32_t> &ids, int32_t pad, const std::vector<int> &slots, const ImageStore &store);
void expand_media(std::vector<int32_t> &ids, int32_t pad, const std::vector<std::vector<int32_t>> &media);   // the same with the tokens of each

// The three rotary positions of a token (time, row, column).
struct RopePos {
    int32_t t = 0, h = 0, w = 0;
    bool operator==(const RopePos &) const = default;
};
// The position of `token`, which follows `prev` at position `prev_pos` (has_prev false: the first
// token of a stream). Throws std::runtime_error for image tokens out of order or of an unknown slot.
RopePos rope_next(const MediaSource *media, bool has_prev, int32_t prev, RopePos prev_pos, int32_t token);
// The angle multipliers of rotary pair i (of rope_dim / 2) take which position: the interleaved
// sections of M-RoPE (sections[0..2] pairs for time, row and column, interleaved t, h, w, t, ...);
// without sections every pair takes the time, which is the token's index for text.
// 0: time, 1: row, 2: column.
int rope_component(const int sections[3], int pair);

}  // namespace gfx
