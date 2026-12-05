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
std::unique_ptr<GpuModel> make_engine(Device &dev, const GGUF &g, int n_ctx, bool kv8, double reserve_gib, int batch, bool wmma, bool mtp) {
    const uint64_t reserve = (uint64_t)(reserve_gib * 1073741824.0);
    if (batch <= 0)
        batch = is_inkling(g) ? GpuModel::k_default_batch_ink : is_qwen4(g) ? GpuModel::k_default_batch_q4 : GpuModel::k_default_batch;   // not given
    if (is_inkling(g)) return std::make_unique<GpuModel>(dev, g, describe_inkling(g), n_ctx, kv8, reserve, batch, wmma);
    if (is_qwen4(g)) return std::make_unique<GpuModel>(dev, g, describe_qwen4(g), n_ctx, kv8, reserve, batch, wmma, mtp);
    return std::make_unique<GpuModel>(dev, g, describe_model(g), n_ctx, false, kv8, reserve, batch, wmma);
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
