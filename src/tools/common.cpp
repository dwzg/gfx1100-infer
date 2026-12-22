// gfxi: what the commands share.
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>
#include <tuple>
#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/env.h"
#include "core/chat.h"
#include "core/gguf.h"
#include "core/inkling.h"
#include "core/nemochonk.h"
#include "core/qwen4.h"
#include "core/lookup.h"
#include "core/model.h"
#include "core/quant.h"
#include "core/threads.h"
#include "core/ref.h"
#include "core/sampler.h"
#include "core/unicode.h"
#include "engine/context.h"
#include "engine/gpu_model.h"
#include "engine/gpu_vision.h"
#include "engine/pack.h"
#include "server/prompt.h"
#include "server/reply.h"
#include "server/server.h"
#include "vk/vk.h"
#include "core/tokenizer.h"

#include "tools/commands.h"

using namespace gfx;

// Memory plan: what the model needs on the GPU and how much context fits. Works on a header-only
// download too, since it only needs tensor shapes and types.
// The GPU engine for whichever architecture the file holds.
std::unique_ptr<GpuModel> make_engine(Device &dev, const GGUF &g, int n_ctx, bool kv8, double reserve_gib, int batch, bool wmma, int mtp, const GGUF *drafter) {
    const uint64_t reserve = (uint64_t)(reserve_gib * 1073741824.0);
    if (batch <= 0)
        batch = is_inkling(g)     ? GpuModel::k_default_batch_ink
                : is_qwen4(g)     ? GpuModel::k_default_batch_q4
                : is_nemochonk(g) ? GpuModel::k_default_batch_nm
                                  : GpuModel::k_default_batch;   // not given
    if (drafter && (is_inkling(g) || is_qwen4(g) || is_nemochonk(g))) throw std::runtime_error("--draft: a drafter works with Muse Glimmer only");
    if (is_inkling(g)) return std::make_unique<GpuModel>(dev, g, describe_inkling(g), n_ctx, kv8, reserve, batch, wmma);
    if (is_qwen4(g)) return std::make_unique<GpuModel>(dev, g, describe_qwen4(g), n_ctx, kv8, reserve, batch, wmma, mtp);
    if (is_nemochonk(g)) return std::make_unique<GpuModel>(dev, g, describe_nemochonk(g), n_ctx, kv8, reserve, batch, wmma);
    const ModelDesc d = describe_model(g);
    if (drafter) {
        const DflashDesc dd = describe_dflash(*drafter, d);
        return std::make_unique<GpuModel>(dev, g, d, n_ctx, false, kv8, reserve, batch, wmma, &dd);
    }
    return std::make_unique<GpuModel>(dev, g, d, n_ctx, false, kv8, reserve, batch, wmma);
}

double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

std::string read_arg_text(const char *arg) {
    if (arg[0] != '@') return arg;
    FILE *f = fopen(arg + 1, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + (arg + 1));
    std::string s;
    char buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, r);
    fclose(f);
    return s;
}

VisionSide::~VisionSide() = default;

std::unique_ptr<VisionSide> load_vision(const std::string &path, Device *dev, int max_tokens, int threads, int n_embd, int min_tokens) {
    auto v = std::make_unique<VisionSide>();
    v->g.open(path);
    v->d = describe_vision(v->g);
    if (min_tokens > 0) v->d.min_pixels = (int64_t)min_tokens * v->d.unit() * v->d.unit();
    if (v->d.out_dim != n_embd)
        throw std::runtime_error("the vision file makes embeddings of " + std::to_string(v->d.out_dim) + " values, the model reads " + std::to_string(n_embd));
    if (max_tokens <= 0) max_tokens = v->d.default_tokens;
    ImageStore::Encoder enc;
    if (dev) {
        v->gpu = std::make_unique<GpuVision>(*dev, v->g, v->d, max_tokens);
        enc = [g = v->gpu.get()](const VisionInput &in) { return g->encode(in); };
    } else {
        v->ref = std::make_unique<VisionRef>(v->g, v->d, threads);
        enc = [r = v->ref.get()](const VisionInput &in) { return r->encode(in); };
    }
    v->store = std::make_unique<ImageStore>(v->d, enc, max_tokens);
    return v;
}

void expand_images(std::vector<int32_t> &ids, const Tokenizer &tok, const std::vector<int> &slots, const ImageStore &store) {
    const int32_t pad = image_pad_token(tok);
    if (pad < 0) throw std::runtime_error("this model's vocabulary has no token for images");
    expand_media(ids, pad, slots, store);
}

std::string image_markup(const Tokenizer &tok) {
    return tok.find("<|image_pad|>") >= 0 ? "<|vision_start|><|image_pad|><|vision_end|>" : "<|image_start|><|patch|><|image_end|>";
}
bool has_image_place(const std::string &prompt) { return prompt.find("<|image_pad|>") != std::string::npos || prompt.find("<|patch|>") != std::string::npos; }

std::vector<uint8_t> read_file_bytes(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint8_t> b;
    uint8_t buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + r);
    fclose(f);
    return b;
}
