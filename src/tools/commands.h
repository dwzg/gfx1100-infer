// gfxi: the commands (one group per source file) and what they share.
#pragma once
#include <chrono>
#include <memory>
#include <string>

#include "core/gguf.h"
#include "core/tokenizer.h"
#include "core/vision.h"
#include "engine/gpu_model.h"
#include "vk/vk.h"

// Every command takes the arguments after its name and returns the process's exit code.
int cmd_info(int argc, char **argv);
int cmd_plan(int argc, char **argv);
int cmd_dequant(int argc, char **argv);
int cmd_dequant_raw(int argc, char **argv);
int cmd_tokenize(int argc, char **argv);
int cmd_render(int argc, char **argv);
int cmd_parse_reply(int argc, char **argv);
int cmd_devices(int argc, char **argv);
int cmd_kernels(int argc, char **argv);
int cmd_run(int argc, char **argv);
int cmd_chat(int argc, char **argv);
int cmd_serve(int argc, char **argv);
int cmd_compare(int argc, char **argv);
int cmd_test_context(int argc, char **argv);
int cmd_test_guess(int argc, char **argv);
int cmd_test_top(int argc, char **argv);
int cmd_test_take(int argc, char **argv);
int cmd_test_wmma_zero(int argc, char **argv);
int cmd_test_mtp(int argc, char **argv);
int cmd_test_draft(int argc, char **argv);
int cmd_test_repeat(int argc, char **argv);
int cmd_test_vision(int argc, char **argv);
int cmd_test_matvec(int argc, char **argv);
int cmd_bench(int argc, char **argv);
int cmd_switches(int argc, char **argv);

// The engine for a model file, with its context sized as asked (n_ctx 0: the model's default; -1: all that fits).
std::unique_ptr<gfx::GpuModel> make_engine(gfx::Device &dev, const gfx::GGUF &g, int n_ctx, bool kv8, double reserve_gib, int batch, bool wmma = true,
                                           int mtp = 0,   // GpuModel::k_mtp_off, _on, _auto
                                           const gfx::GGUF *drafter = nullptr);   // a DFlash2 file, to stay open as long as the engine
double seconds_since(std::chrono::steady_clock::time_point t0);

// The vision tower of a command (--mmproj): its file, the tower on the card or on the CPU, and the
// store of images whose tokens go into prompts. Load it before the language model, so the
// context that model sizes to the card's free memory leaves the tower's memory alone.
namespace gfx {
class GpuVision;
}
struct VisionSide {
    gfx::GGUF g;
    gfx::VisionDesc d;
    std::unique_ptr<gfx::GpuVision> gpu;
    std::unique_ptr<gfx::VisionRef> ref;
    std::unique_ptr<gfx::ImageStore> store;
    ~VisionSide();
};
constexpr int k_default_image_tokens = 0;   // the tower's own: Qwen 4 2048, Muse Glimmer 1024
// Models that see images, given their vision file.
inline bool sees_images(const gfx::GGUF &g) { return g.architecture == "muse-glimmer" || gfx::is_qwen4(g); }
// What a prompt has for an image, and whether one says where its images go.
std::string image_markup(const gfx::Tokenizer &tok);
bool has_image_place(const std::string &prompt);
// dev null: on the CPU. n_embd: the language model's width, which the tower must produce.
// min_tokens > 0: images smaller than that many tokens are enlarged to it (the model's processor: 64).
std::unique_ptr<VisionSide> load_vision(const std::string &path, gfx::Device *dev, int max_tokens, int threads, int n_embd, int min_tokens = 0);
// Each <|image_pad|> of ids, in order, becomes the tokens of the next of `slots`.
void expand_images(std::vector<int32_t> &ids, const gfx::Tokenizer &tok, const std::vector<int> &slots, const gfx::ImageStore &store);
std::vector<uint8_t> read_file_bytes(const std::string &path);
// The text of an argument: the argument itself, or the content of the file after an '@'.
std::string read_arg_text(const char *arg);
