// gfxi: command-line front end.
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

#include "core/chat.h"
#include "core/gguf.h"
#include "core/inkling.h"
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

using namespace gfx;

static int cmd_info(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: gfxi info <model.gguf> [--tensors]\n"); return 2; }
    bool show_tensors = argc > 1 && !strcmp(argv[1], "--tensors");
    GGUF g; g.open(argv[0]);
    printf("file          %s (%.2f GB)\n", argv[0], g.file_size / 1e9);
    printf("architecture  %s\n", g.architecture.c_str());
    printf("name          %s\n", g.get_str("general.name").c_str());
    for (const auto &[k, v] : g.meta) {
        if (k.rfind(g.architecture + ".", 0) != 0) continue;
        if (v.type == M_STR) printf("  %-48s %.*s\n", k.c_str(), (int)v.s.size(), v.s.data());
        else if (v.type == M_ARR) {
            printf("  %-48s [%" PRIu64 "]", k.c_str(), v.count);
            if (v.elem_type != M_STR) for (uint64_t i = 0; i < v.count && i < 32; i++) printf(" %g", v.arr_float(i));
            printf("\n");
        } else if (v.type == M_F32 || v.type == M_F64) printf("  %-48s %g\n", k.c_str(), v.f);
        else printf("  %-48s %" PRId64 "\n", k.c_str(), v.i);
    }
    std::map<std::string, std::pair<uint64_t, uint64_t>> by_type;  // name -> (bytes, elems)
    for (const auto &t : g.tensors) { auto &e = by_type[type_info(t.type)->name]; e.first += t.nbytes; e.second += t.nelems; }
    printf("tensors       %zu\n", g.tensors.size());
    for (const auto &[name, e] : by_type)
        printf("  %-8s %8.3f GB  %8.2f M params\n", name.c_str(), e.first / 1e9, e.second / 1e6);
    for (const auto &t : g.tensors)
        if (!type_info(t.type)->decodable && t.type != T_I8 && t.type != T_I16 && t.type != T_I32 && t.type != T_I64 && t.type != T_F64)
            { printf("UNSUPPORTED weight encoding %s in tensor %s\n", type_info(t.type)->name, t.name.c_str()); break; }
    if (show_tensors)
        for (const auto &t : g.tensors) {
            std::string dims;
            for (uint64_t d : t.dims) dims += (dims.empty() ? "" : " x ") + std::to_string(d);
            printf("  %-52s %-8s [%s]\n", t.name.c_str(), type_info(t.type)->name, dims.c_str());
        }
    return 0;
}

// Memory plan: what the model needs on the GPU and how much context fits. Works on a header-only
// download too, since it only needs tensor shapes and types.
// The GPU engine for whichever architecture the file holds.
static std::unique_ptr<GpuModel> make_engine(Device &dev, const GGUF &g, int n_ctx, bool kv8, double reserve_gib, int batch, bool wmma = true) {
    const uint64_t reserve = (uint64_t)(reserve_gib * 1073741824.0);
    if (batch <= 0) batch = is_inkling(g) ? GpuModel::k_default_batch_ink : GpuModel::k_default_batch;   // not given
    if (is_inkling(g)) return std::make_unique<GpuModel>(dev, g, describe_inkling(g), n_ctx, kv8, reserve, batch, wmma);
    return std::make_unique<GpuModel>(dev, g, describe_model(g), n_ctx, false, kv8, reserve, batch, wmma);
}

// Memory plan for an Inkling 2 model.
static int plan_inkling(const GGUF &g, double vram, double reserve) {
    InklingDesc d = describe_inkling(g);
    const double GiB = 1073741824.0;
    uint64_t native = 0, small = 0;
    auto matrix = [&](const TensorInfo *t) {
        const PackFormat *pf = pack_format(t->type);
        const uint64_t rows = t->nelems / t->dim(0);
        if (pf && t->dim(0) % pf->sb_cols == 0) native += (t->dim(0) / pf->sb_cols) * pf->sb_words * 4 * ((rows + 63) / 64 * 64);
        else native += t->nelems * 2;
    };
    for (const InklingLayer &l : d.layers) {
        for (const TensorInfo *t : {l.wq, l.wk, l.wv, l.wo, l.wgate, l.rel, l.gate_up, l.down}) matrix(t);
        for (const TensorInfo *t : {l.sink, l.q_clip, l.rel_clip, l.rel_bias, l.k_conv, l.v_conv, l.attn_conv, l.ffn_conv, l.attn_norm, l.q_norm, l.k_norm, l.v_norm, l.k_taps, l.v_taps,
                                    l.attn_query, l.ffn_query, l.ffn_norm, l.router, l.router_bias, l.gate_up_scale, l.down_scale, l.msg_query, l.ctrl_down[0], l.ctrl_down[1], l.ctrl_down[2],
                                    l.ctrl_down[3], l.ctrl_gain[0], l.ctrl_gain[1], l.ctrl_gain[2], l.ctrl_gain[3], l.ctrl_forget[0], l.ctrl_forget[1], l.ctrl_forget[2], l.ctrl_forget[3]})
            if (t) small += t->nelems * 4;
    }
    matrix(d.output);
    const uint64_t weights = native + small, kv16 = GpuModel::bytes_per_token(d, false), kv8 = GpuModel::bytes_per_token(d, true);
    const int windows = d.n_slots() - d.n_full_slots();
    auto fixed = [&](uint64_t per_token_full) { return (uint64_t)windows * (per_token_full / d.n_full_slots()) * (d.window + 64) + (uint64_t)d.n_slots() * d.conv_channels() * (d.n_conv - 1) * 4; };
    printf("model            %s (%s), %d layers in %d cache slots, %d of them with a context-length cache\n", d.name.c_str(), g.architecture.c_str(), d.n_layer, d.n_slots(), d.n_full_slots());
    printf("weights on GPU   %.2f GiB  (%d experts per layer, %d used per token)\n", weights / GiB, d.n_expert, d.n_expert_used);
    printf("embedding table  stays on the CPU (%.2f GiB in the file)\n", d.tok_embd->nbytes / GiB);
    printf("fixed state      %.2f GiB half precision, %.2f GiB 8-bit  (sliding-window caches of %d slots, independent of context)\n", fixed(kv16) / GiB, fixed(kv8) / GiB, windows);
    printf("cache per token  %.1f KiB half precision, %.1f KiB 8-bit\n", kv16 / 1024.0, kv8 / 1024.0);
    printf("budget           %.1f GiB GPU memory, %.2f GiB kept free for the desktop and driver\n", vram, reserve);
    const double base = (vram - reserve) * GiB - (double)weights - 0.35 * GiB;   // 0.35 GiB working buffers
    const double free16 = base - (double)fixed(kv16), free8 = base - (double)fixed(kv8);
    if (free8 <= 0) { printf("does not fit: weights alone exceed the budget by %.2f GiB\n", -free8 / GiB); return 1; }
    auto capped = [&](double f, uint64_t per) { long v = f > 0 ? (long)(f / per) : 0; return d.n_ctx_train > 0 && v > d.n_ctx_train ? (long)d.n_ctx_train : v; };
    printf("context that fits  %ld tokens (half-precision cache), %ld tokens (8-bit cache); the model was trained for %d\n", capped(free16, kv16), capped(free8, kv8), d.n_ctx_train);
    return 0;
}

static int cmd_plan(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: gfxi plan <model.gguf> [--vram GiB] [--reserve GiB] [--ctx N]\n"); return 2; }
    double vram = 24.0, reserve = 0.75; long ctx = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--vram") vram = atof(next());
        else if (a == "--reserve") reserve = atof(next());
        else if (a == "--ctx") ctx = atol(next());
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0], true);
    if (is_inkling(g)) return plan_inkling(g, vram, reserve);
    ModelDesc d = describe_model(g);
    const double GiB = 1073741824.0;
    // Weights that live on the GPU: every matrix the forward pass multiplies by, in its native layout
    // where one exists and as half precision otherwise. The embedding table stays on the CPU unless
    // it doubles as the output projection.
    uint64_t native = 0, fallback = 0, small = 0; std::map<std::string, uint64_t> fb_types;
    auto add = [&](const TensorInfo *t) {
        if (!t) return;
        if (t->dims.size() < 2 || t->dim(1) == 1) { small += t->nelems * 4; return; }
        const PackFormat *pf = pack_format(t->type);
        if (pf && t->dim(0) % pf->sb_cols == 0) native += (t->dim(0) / pf->sb_cols) * pf->sb_words * 4 * ((t->dim(1) + 63) / 64 * 64);
        else { fallback += t->nelems * 2; fb_types[type_info(t->type)->name] += t->nelems * 2; }
    };
    for (const LayerDesc &l : d.layers)
        for (const TensorInfo *t : {l.attn_norm, l.ffn_norm, l.wq, l.wk, l.wv, l.wo, l.bq, l.bk, l.bv, l.bo, l.q_norm, l.k_norm, l.wqkv, l.wz, l.conv, l.dt_bias,
                                    l.ssm_a, l.wbeta, l.walpha, l.ssm_norm, l.ssm_out, l.ffn_gate, l.ffn_up, l.ffn_down}) add(t);
    add(d.output_norm); add(d.output);
    uint64_t weights = native + fallback + small, rec = d.recurrent_state_bytes();
    uint64_t kv16 = GpuModel::bytes_per_token(d, false), kv8 = GpuModel::bytes_per_token(d, true);
    printf("model            %s (%s), %d layers, %d with a context-length cache\n", d.name.c_str(), d.arch_name.c_str(), d.n_layer, d.n_attn_layers());
    printf("weights on GPU   %.2f GiB  (native layouts %.2f, half-precision fallback %.2f)\n", weights / GiB, native / GiB, fallback / GiB);
    for (auto &[n, b] : fb_types) if (b > 0.005 * GiB) printf("                 fallback: %s tensors take %.2f GiB as half precision\n", n.c_str(), b / GiB);
    if (d.output != d.tok_embd) printf("embedding table  stays on the CPU (%.2f GiB in the file)\n", d.tok_embd->nbytes / GiB);
    printf("fixed state      %.2f GiB  (linear-attention layers, independent of context)\n", rec / GiB);
    printf("cache per token  %.1f KiB half precision, %.1f KiB 8-bit\n", kv16 / 1024.0, kv8 / 1024.0);
    double freeb = (vram - reserve) * GiB - (double)weights - (double)rec - 0.25 * GiB;  // 0.25 GiB working buffers
    printf("budget           %.1f GiB GPU memory, %.2f GiB kept free for the desktop and driver\n", vram, reserve);
    if (freeb <= 0) { printf("does not fit: weights alone exceed the budget by %.2f GiB\n", -freeb / GiB); return 1; }
    long max16 = (long)(freeb / kv16), max8 = (long)(freeb / kv8);
    auto capped = [&](long v) { return d.n_ctx_train > 0 && v > d.n_ctx_train ? d.n_ctx_train : v; };
    printf("context that fits  %ld tokens (half-precision cache), %ld tokens (8-bit cache); the model was trained for %d\n", capped(max16), capped(max8), d.n_ctx_train);
    if (d.n_ctx_train > 0 && max8 > d.n_ctx_train) printf("                   (memory alone would allow %ld / %ld; the trained limit caps it)\n", max16, max8);
    if (ctx > 0) printf("at %ld tokens      cache %.2f GiB half precision / %.2f GiB 8-bit -> %s\n", ctx, ctx * (double)kv16 / GiB, ctx * (double)kv8 / GiB,
                        ctx <= max16 ? "fits either way" : ctx <= max8 ? "fits with the 8-bit cache only" : "does not fit");
    // Bytes the GPU must read per generated token: all weights once, plus the cache once.
    double per_tok = (double)weights + (double)rec * 2;
    printf("memory read per token  %.2f GiB of weights and state, plus the filled cache (%.1f KiB per token of context)\n", per_tok / GiB, kv16 / 1024.0);
    for (long c : {4096L, 32768L, 131072L, 262144L})
        if (c <= max8) printf("  bandwidth ceiling at %6ld tokens of context: %5.1f tok/s (half-precision cache), %5.1f tok/s (8-bit), for 960 GB/s\n", c,
                              960e9 / (per_tok + (double)c * kv16), 960e9 / (per_tok + (double)c * kv8));
    return 0;
}

// Decode one tensor to raw little-endian float32 (used by the test-suite to compare decoders).
static int cmd_dequant(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gfxi dequant <model.gguf> <tensor> <out.f32> [max_elems]\n"); return 2; }
    GGUF g; g.open(argv[0]);
    const TensorInfo *t = g.tensor(argv[1]);
    if (!t) { fprintf(stderr, "no tensor named %s\n", argv[1]); return 1; }
    const TypeInfo *ti = type_info(t->type);
    uint64_t n = t->nelems;
    if (argc > 3) { uint64_t mx = strtoull(argv[3], nullptr, 10); mx -= mx % ti->block_elems; if (mx < n) n = mx; }
    std::vector<float> out(n);
    if (!dequantize(t->type, t->data, out.data(), n)) { fprintf(stderr, "no decoder for %s\n", ti->name); return 1; }
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(out.data(), 4, n, f) != n) { perror(argv[2]); return 1; }
    fclose(f);
    return 0;
}

// Decode raw block data of a given type id (test helper for encodings without a small test model).
static int cmd_dequant_raw(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gfxi dequant-raw <type-id> <in.bin> <out.f32>\n"); return 2; }
    uint32_t type = (uint32_t)atoi(argv[0]);
    const TypeInfo *ti = type_info(type);
    if (!ti) { fprintf(stderr, "unknown type id\n"); return 1; }
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
    std::vector<uint8_t> in; uint8_t buf[65536]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) in.insert(in.end(), buf, buf + r);
    fclose(f);
    uint64_t nb = in.size() / ti->block_bytes, n = nb * ti->block_elems;
    std::vector<float> out(n);
    if (!dequantize(type, in.data(), out.data(), n)) { fprintf(stderr, "no decoder for %s\n", ti->name); return 1; }
    f = fopen(argv[2], "wb");
    if (!f || fwrite(out.data(), 4, n, f) != n) { perror(argv[2]); return 1; }
    fclose(f);
    return 0;
}

static double seconds_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

static std::string read_arg_text(const char *arg) {
    if (arg[0] != '@') return arg;
    FILE *f = fopen(arg + 1, "rb"); if (!f) throw std::runtime_error(std::string("cannot open ") + (arg + 1));
    std::string s; char buf[65536]; size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, r);
    fclose(f); return s;
}

static int cmd_tokenize(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gfxi tokenize <model.gguf> <text | @file> [--no-special]\n"); return 2; }
    GGUF g; g.open(argv[0]);
    Tokenizer tok(g);
    bool special = !(argc > 2 && !strcmp(argv[2], "--no-special"));
    std::vector<int32_t> ids = tok.encode(read_arg_text(argv[1]), false, special);
    for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? " " : "", ids[i]);
    printf("\n");
    return 0;
}

static int cmd_run(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi run <model.gguf> -p <prompt | @file> [-n tokens] [--chat [--system S] [--no-think]] [--temp T] [--top-k K] [--top-p P]\n"
                        "                [--seed S] [--ctx N|max] [--reserve GiB] [--threads N] [--device gpu|cpu|<name>] [--kv8] [--batch N] [--logits out.f32]\n"
                        "                [--save-state file] [--load-state file]   keep / reuse a processed prompt\n"
                        "                [--lookup N]   guess the next tokens where the last N repeat something in the context (GPU; same output, faster on copied text)\n");
        return 2;
    }
    std::string prompt, logits_path, save_path, load_path, system_prompt, device = "gpu"; bool think = true; int n_predict = 64, n_ctx = 0, threads = (int)std::thread::hardware_concurrency(); bool chat = false, kv8 = false, ctx_max = false; double reserve_gib = 0.25; int batch = 0, lookup_n = 0;
    SamplerParams sp; sp.temperature = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "-p") prompt = read_arg_text(next());
        else if (a == "-n") n_predict = atoi(next());
        else if (a == "--chat") chat = true;
        else if (a == "--system") system_prompt = read_arg_text(next());
        else if (a == "--no-think") think = false;
        else if (a == "--temp") sp.temperature = (float)atof(next());
        else if (a == "--top-k") sp.top_k = atoi(next());
        else if (a == "--top-p") sp.top_p = (float)atof(next());
        else if (a == "--seed") sp.seed = strtoull(next(), nullptr, 10);
        else if (a == "--ctx") { std::string v = next(); if (v == "max") ctx_max = true; else n_ctx = atoi(v.c_str()); }
        else if (a == "--reserve") reserve_gib = atof(next());
        else if (a == "--threads") threads = atoi(next());
        else if (a == "--logits") logits_path = next();
        else if (a == "--device") device = next();
        else if (a == "--kv8") kv8 = true;
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--save-state") save_path = next();
        else if (a == "--load-state") load_path = next();
        else if (a == "--lookup") lookup_n = atoi(next());
        else throw std::runtime_error("unknown option " + a);
    }
    if ((!save_path.empty() || !load_path.empty()) && device == "cpu") throw std::runtime_error("saved contexts need the GPU path");
    GGUF g; g.open(argv[0]);
    const bool inkling = is_inkling(g);
    ModelDesc desc; InklingDesc idesc;
    if (inkling) { idesc = describe_inkling(g); desc.name = idesc.name; } else desc = describe_model(g);
    Tokenizer tok(g);
    if (chat && inkling) {
        // Inkling's own message format: a system note sets the thinking effort, the model opens its reply itself.
        prompt = (system_prompt.empty() ? "" : "<|message_system|><|content_text|>" + system_prompt + "<|end_message|>") +
                 "<|message_system|><|content_text|>Thinking effort level: " + (think ? "0.9" : "0") + "<|end_message|><|message_user|><|content_text|>" + prompt + "<|end_message|>";
    } else if (chat) {
        ChatFormat cf = detect_chat_format(g);
        if (!cf.supported) throw std::runtime_error("this model's chat template (" + cf.name + ") is not supported; pass the full prompt with -p instead");
        prompt = (system_prompt.empty() ? "" : cf.message("system", system_prompt)) + cf.message("user", prompt) + cf.reply_start(think);
    }
    // When continuing a saved context the prompt is appended to it, so no start-of-text token.
    std::vector<int32_t> ids = tok.encode(prompt, load_path.empty(), true);
    if (ids.empty() && load_path.empty()) throw std::runtime_error("the prompt is empty");
    if (n_ctx <= 0 && !load_path.empty()) ctx_max = true;
    if (n_ctx <= 0) n_ctx = (int)ids.size() + n_predict + 1;
    std::unique_ptr<RefModel> ref; std::unique_ptr<InklingRef> iref; std::unique_ptr<Device> dev; std::unique_ptr<GpuModel> gpu;
    std::function<const std::vector<float> &(const int32_t *, int)> eval;
    if (inkling && device == "cpu") {
        fprintf(stderr, "[reference CPU path] %s: %d layers in %d cache slots (%d attend to everything), %d of %d experts per token, %d prompt tokens\n", idesc.name.c_str(), idesc.n_layer,
                idesc.n_slots(), idesc.n_full_slots(), idesc.n_expert_used, idesc.n_expert, (int)ids.size());
        iref = std::make_unique<InklingRef>(g, idesc, n_ctx, threads);
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return iref->eval(t, n); };
    } else if (device == "cpu") {
        fprintf(stderr, "[reference CPU path] %s: %d layers (%d full attention), %d prompt tokens\n", desc.name.c_str(), desc.n_layer, desc.n_attn_layers(), (int)ids.size());
        ref = std::make_unique<RefModel>(g, desc, n_ctx, threads);
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return ref->eval(t, n); };
    } else {
        dev = std::make_unique<Device>(device == "gpu" ? "" : device);
        fprintf(stderr, "[%s] loading %s ...\n", dev->caps().name.c_str(), desc.name.c_str());
        gpu = make_engine(*dev, g, ctx_max ? 0 : n_ctx, kv8, reserve_gib, batch);
        if (dev->caps().coop_matrix) fprintf(stderr, "[matrix instructions verified for: %s]\n", gpu->wmma_report().empty() ? "(disabled)" : gpu->wmma_report().c_str());
        if ((int)ids.size() >= gpu->n_ctx()) throw std::runtime_error("the prompt (" + std::to_string(ids.size()) + " tokens) does not fit the context (" + std::to_string(gpu->n_ctx()) + ")");
        fprintf(stderr, "[%s] weights %.2f GiB, context %d tokens (%s cache, %.2f GiB), %zu dispatches and %zu sync points per token, %d prompt tokens\n", dev->caps().name.c_str(),
                gpu->weight_bytes() / 1073741824.0, gpu->n_ctx(), kv8 ? "8-bit" : "half-precision", gpu->state_bytes() / 1073741824.0, gpu->dispatches_per_token(), gpu->barriers_per_token(), (int)ids.size());
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return gpu->eval(t, n); };
    }
    Sampler sampler(sp);
    std::vector<int32_t> history;
    if (!load_path.empty()) {
        auto tl = std::chrono::steady_clock::now();
        history = gpu->load_state(load_path);
        fprintf(stderr, "[restored %d tokens of context from %s in %.1f s]\n", gpu->n_past(), load_path.c_str(), seconds_since(tl));
        if (gpu->n_past() + (int)ids.size() >= gpu->n_ctx()) throw std::runtime_error("the saved context plus the prompt does not fit the context");
    }
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> *logits = ids.empty() ? &gpu->logits() : &eval(ids.data(), (int)ids.size());
    auto t1 = std::chrono::steady_clock::now();
    if (!save_path.empty()) {
        history.insert(history.end(), ids.begin(), ids.end());
        gpu->save_state(save_path, history);
        fprintf(stderr, "[saved %d tokens of context to %s]\n", gpu->n_past(), save_path.c_str());
    }
    if (!logits_path.empty()) {
        FILE *f = fopen(logits_path.c_str(), "wb");
        if (!f || fwrite(logits->data(), 4, logits->size(), f) != logits->size()) throw std::runtime_error("cannot write " + logits_path);
        fclose(f);
    }
    std::string pending; int n_gen = 0, n_guessed = 0, n_right = 0, n_guesses = 0;
    auto emit = [&](int32_t t) {
        pending += tok.piece(t);
        size_t ok = utf8_complete_prefix(pending);
        fwrite(pending.data(), 1, ok, stdout); fflush(stdout); pending.erase(0, ok);
        n_gen++;
    };
    // Speculative decoding by lookup (see core/lookup.h): the sampler is asked for every token
    // in the same order as without it, so the text is the same.
    Lookup lookup(lookup_n);
    const bool guessing = lookup_n > 0 && gpu && gpu->guess_max() > 1;
    if (guessing) { for (int32_t t : history) lookup.push(t); if (save_path.empty()) for (int32_t t : ids) lookup.push(t); }
    const int nv = (int)logits->size();
    int run_len = 4;   // tokens per guess: 4, then twice as many after every guess that held, up to what the engine takes
    for (int32_t t = sampler.sample(logits->data(), nv); n_gen < n_predict && !tok.is_eog(t);) {
        emit(t);
        if (n_gen >= n_predict) break;
        int32_t group[16] = {t};
        int n = 1;
        if (guessing) {
            n += lookup.guess(t, group + 1, std::min(run_len, gpu->guess_max()) - 1);
            for (int i = 1; i < n; i++) if (tok.is_eog(group[i]) || n_gen + i > n_predict) { n = i; break; }
            lookup.push(t);
        }
        if (n == 1) { t = sampler.sample(eval(&t, 1).data(), nv); continue; }
        std::vector<int32_t> out;
        const int kept = gpu->eval_guess(group, n, [&](const float *lg) { return sampler.sample(lg, nv); }, out);
        n_guesses++; n_guessed += n - 1; n_right += kept - 1;
        lookup.result(kept - 1, n - 1);
        for (int i = 1; i < kept; i++) { emit(group[i]); lookup.push(group[i]); }
        run_len = kept == n ? std::min(2 * run_len, gpu->guess_max()) : 4;
        t = out[kept - 1];
    }
    if (guessing) fprintf(stderr, "[lookup: %d guesses of %d tokens in all, %d right]\n", n_guesses, n_guessed, n_right);
    fwrite(pending.data(), 1, pending.size(), stdout); printf("\n");
    auto t2 = std::chrono::steady_clock::now();
    double pre = std::chrono::duration<double>(t1 - t0).count(), gen = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "[prompt %d tokens in %.2f s, generated %d tokens in %.2f s (%.2f tok/s)]\n", (int)ids.size(), pre, n_gen, gen, n_gen > 1 ? (n_gen - 1) / gen : 0.0);
    return 0;
}

// Interactive chat: one line of input per turn, the context is kept between turns.
static int cmd_chat(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi chat <model.gguf> [--system S] [--no-think] [-n max reply tokens] [--ctx N|max] [--reserve GiB] [--kv8]\n"
                        "                 [--temp T] [--top-k K] [--top-p P] [--seed S] [--batch N] [--device name]\n"
                        "                 [--load-state file]   start from a saved context (for example a long document)\n");
        return 2;
    }
    GGUF g; g.open(argv[0]);
    const bool inkling = is_inkling(g);
    const std::string model_name = g.get_str("general.name");
    Tokenizer tok(g);
    ChatFormat cf = detect_chat_format(g);
    if (!cf.supported && !inkling) throw std::runtime_error("this model's chat template (" + cf.name + ") is not supported");
    const ChatTemplate tmpl = ChatTemplate::detect(g);   // used to read Inkling's replies
    std::string system_prompt, device, load_path; bool think = true, kv8 = false, ctx_max = false; int n_reply = 2048, n_ctx = 8192, batch = 0; double reserve_gib = 0.25;
    // Sampling defaults: what the model file recommends, if it says.
    SamplerParams sp;
    sp.temperature = (float)g.get_float("general.sampling.temp", 0.7); sp.top_k = (int)g.get_int("general.sampling.top_k", 20); sp.top_p = (float)g.get_float("general.sampling.top_p", 0.8);
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--system") system_prompt = read_arg_text(next());
        else if (a == "--no-think") think = false;
        else if (a == "-n") n_reply = atoi(next());
        else if (a == "--ctx") { std::string v = next(); if (v == "max") ctx_max = true; else n_ctx = atoi(v.c_str()); }
        else if (a == "--reserve") reserve_gib = atof(next());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--temp") sp.temperature = (float)atof(next());
        else if (a == "--top-k") sp.top_k = atoi(next());
        else if (a == "--top-p") sp.top_p = (float)atof(next());
        else if (a == "--seed") sp.seed = strtoull(next(), nullptr, 10);
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--load-state") { load_path = next(); ctx_max = true; }
        else throw std::runtime_error("unknown option " + a);
    }
    Device dev(device);
    fprintf(stderr, "[%s] loading %s ...\n", dev.caps().name.c_str(), model_name.c_str());
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, ctx_max ? 0 : n_ctx, kv8, reserve_gib, batch);
    GpuModel &gpu = *engine;
    if (dev.caps().coop_matrix) fprintf(stderr, "[matrix instructions verified for: %s]\n", gpu.wmma_report().empty() ? "(disabled)" : gpu.wmma_report().c_str());
    Sampler sampler(sp);
    bool first = true;
    if (!load_path.empty()) { gpu.load_state(load_path); first = false; fprintf(stderr, "[restored %d tokens of context]\n", gpu.n_past()); }
    fprintf(stderr, "[context %d tokens, %s cache; temperature %.2f, top-k %d, top-p %.2f; end input (Ctrl-D) to quit]\n", gpu.n_ctx(), kv8 ? "8-bit" : "half-precision",
            sp.temperature, sp.top_k, sp.top_p);
    bool reply_open = false;   // the previous reply still needs its closing marker
    std::string line;
    for (;;) {
        fprintf(stderr, "\n> "); fflush(stderr);
        line.clear();
        int ch; while ((ch = getchar()) != EOF && ch != '\n') line += (char)ch;
        if (ch == EOF && line.empty()) break;
        if (line.empty()) continue;
        std::string text;
        if (inkling) {
            // Inkling's messages: a system note sets the thinking effort; the model opens its reply itself.
            text = reply_open ? "<|content_model_end_sampling|>" : "";
            if (first) text += (system_prompt.empty() ? "" : "<|message_system|><|content_text|>" + system_prompt + "<|end_message|>") +
                               "<|message_system|><|content_text|>Thinking effort level: " + (think ? "0.9" : "0") + "<|end_message|>";
            text += "<|message_user|><|content_text|>" + line + "<|end_message|>";
        } else {
            text = reply_open ? cf.reply_end() : "";
            if (first && !system_prompt.empty()) text += cf.message("system", system_prompt);
            text += cf.message("user", line) + cf.reply_start(think);
        }
        std::vector<int32_t> ids = tok.encode(text, first && !inkling, true);
        first = false;
        if (gpu.n_past() + (int)ids.size() + 1 >= gpu.n_ctx()) { fprintf(stderr, "[the context is full: %d of %d tokens used]\n", gpu.n_past(), gpu.n_ctx()); break; }
        auto t0 = std::chrono::steady_clock::now();
        const std::vector<float> *logits = &gpu.eval(ids.data(), (int)ids.size());
        double t_prompt = seconds_since(t0);
        std::string pending; int n_gen = 0;
        auto t1 = std::chrono::steady_clock::now();
        // Inkling's reply is a series of typed messages; show their text, with the reasoning marked.
        ReplyParser parser(tmpl, Json::array(), false);
        std::vector<ReplyEvent> events;
        auto show = [&] {
            for (const ReplyEvent &e : events) {
                if (e.kind == ReplyEvent::ThinkingStart) fputs("[thinking] ", stdout);
                else if (e.kind == ReplyEvent::ThinkingDelta || e.kind == ReplyEvent::TextDelta) fwrite(e.text.data(), 1, e.text.size(), stdout);
                else if (e.kind == ReplyEvent::ToolStart) printf("[tool call %s] ", e.text.c_str());
                else if (e.kind == ReplyEvent::ToolDelta) fwrite(e.text.data(), 1, e.text.size(), stdout);
                else if (e.kind == ReplyEvent::BlockStop) fputc('\n', stdout);
            }
            events.clear(); fflush(stdout);
        };
        while (n_gen < n_reply && gpu.n_past() + 1 < gpu.n_ctx()) {
            int32_t t = sampler.sample(logits->data(), (int)logits->size());
            if (tok.is_eog(t)) break;
            if (inkling) { parser.feed(tok.piece(t), events); show(); }
            else {
                pending += tok.piece(t);
                size_t ok = utf8_complete_prefix(pending);
                fwrite(pending.data(), 1, ok, stdout); fflush(stdout); pending.erase(0, ok);
            }
            logits = &gpu.eval(&t, 1); n_gen++;
        }
        if (inkling) { parser.finish(true, events); show(); }
        else { fwrite(pending.data(), 1, pending.size(), stdout); printf("\n"); fflush(stdout); }
        reply_open = true;
        fprintf(stderr, "[%d prompt tokens in %.2f s, %d reply tokens at %.1f tok/s, context %d / %d]\n", (int)ids.size(), t_prompt, n_gen,
                n_gen ? n_gen / seconds_since(t1) : 0.0, gpu.n_past(), gpu.n_ctx());
    }
    return 0;
}

// Run the GPU engine and the CPU reference on the same tokens and report how closely they agree.
static int cmd_compare(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: gfxi compare <model.gguf> [-p prompt] [-n extra tokens] [--device name] [--tol T] [--kv8] [--skip N] [--batch N] [--all-experts] [--follow [--guess]]\n"); return 2; }
    std::string prompt = "The quick brown fox jumps over the lazy dog. In 1969, humans first", device; int n_extra = 8; double tol = 0.05; bool fp16 = false, kv8 = false, all_experts = false, follow = false, guess = false; int skip = 0, batch = GpuModel::k_default_batch;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "-p") prompt = read_arg_text(next());
        else if (a == "-n") n_extra = atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--tol") tol = atof(next());
        else if (a == "--fp16") fp16 = true;
        else if (a == "--kv8") kv8 = true;
        else if (a == "--skip") skip = atoi(next());   // start at this position, over an all-zero cache
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--all-experts") all_experts = true;   // Inkling: upload every expert, not only those the reference picked
        else if (a == "--follow") follow = true;             // Inkling: the reference takes the experts the device chose
        else if (a == "--guess") guess = true;               // with --follow: the prompt goes in as guesses (eval_guess), every other one wrong somewhere
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0]);
    if (is_inkling(g)) {
        // The reference runs first: it also tells which experts the test needs on the device, so
        // that a machine without room for all of them (they stay unwritten) can run the test.
        InklingDesc idesc = describe_inkling(g);
        Tokenizer tok(g);
        std::vector<int32_t> ids = tok.encode(prompt, false, true);
        const int n_ctx = skip + (int)ids.size() + n_extra + 1;
        InklingRef ref(g, idesc, n_ctx, (int)std::thread::hardware_concurrency());
        if (skip > 0) ref.skip_to(skip);
        if (follow) {
            // The device goes first and the reference takes its experts, token by token and cache
            // slot by cache slot: where two experts score almost alike the two would otherwise
            // part ways over a difference in the last bit and be compared on different computations.
            Device dev(device);
            GpuModel gpu(dev, g, idesc, n_ctx, kv8, 256ull << 20, batch, true, [&](int, int) { return true; });
            gpu.trace_experts(true);
            if (skip > 0) gpu.skip_to(skip);
            printf("device %s, model %s, %s cache, %zu prompt tokens + %d generated from position %d; the reference follows the device's choice of experts\n", dev.caps().name.c_str(), idesc.name.c_str(),
                   kv8 ? "8-bit" : "half-precision", ids.size(), n_extra, skip);
            double worst = 0; int mismatches = 0, steps = 0;
            std::vector<float> lg, r;
            auto judge = [&](size_t step) {
                double num = 0, den = 0, maxd = 0;
                for (size_t i = 0; i < r.size(); i++) { double d = (double)lg[i] - r[i]; num += d * d; den += (double)r[i] * r[i]; maxd = std::max(maxd, std::fabs(d)); }
                int32_t ar = (int32_t)(std::max_element(r.begin(), r.end()) - r.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                double rel = std::sqrt(num / std::max(den, 1e-30));
                printf("  step %2zu: relative error %.2e, max abs diff %.4f, top token %s (%s)\n", step, rel, maxd, ar == ag ? "same" : "DIFFERENT", tok.piece(ar).c_str());
                worst = std::max(worst, rel); mismatches += ar != ag; steps++;
            };
            const int bsz = std::max(1, std::min(batch, gpu.batch()));
            if (guess) {
                // The prompt as guesses of 2 tokens up to as many as the engine takes; every other
                // one has a wrong token somewhere, is cut there and taken back. Judged after each.
                if (gpu.guess_max() < 2) throw std::runtime_error("this engine takes no guesses");
                const int32_t nv = (int32_t)gpu.logits().size();
                for (size_t done = 0, k = 0; done < ids.size(); k++) {
                    const int n = (int)std::min<size_t>(2 + k % (gpu.guess_max() - 1), ids.size() - done), bad = k % 2 ? 1 + (int)(k / 2) % std::max(1, n - 1) : n;
                    std::vector<int32_t> group(ids.begin() + done, ids.begin() + done + n), out;
                    if (bad < n) group[bad] = (group[bad] + 1) % nv;
                    size_t at = done;
                    const int kept = gpu.eval_guess(group.data(), n, [&](const float *) { ++at; return at < ids.size() ? ids[at] : (int32_t)-1; }, out);
                    if (kept != std::min(bad, n)) { printf("FAIL: a guess of %d tokens wrong at %d kept %d\n", n, bad, kept); return 1; }
                    lg = gpu.logits();
                    for (int i = 0; i < kept; i++) { ref.force_experts(gpu.experts_of(i)); r = ref.eval(&ids[done + i], 1); }
                    done += kept;
                    judge(k);
                }
            } else {
                for (size_t done = 0; done < ids.size();) {
                    const int take = (int)std::min<size_t>(bsz, ids.size() - done);
                    lg = gpu.eval(ids.data() + done, take);
                    for (int i = 0; i < take; i++) { ref.force_experts(gpu.experts_of(i)); r = ref.eval(&ids[done + i], 1); }
                    done += take;
                }
                judge(0);
            }
            for (int i = 0; i < n_extra; i++) {
                int32_t t = (int32_t)(std::max_element(r.begin(), r.end()) - r.begin());
                lg = gpu.eval(&t, 1);
                ref.force_experts(gpu.experts_of(0)); r = ref.eval(&t, 1);
                judge((size_t)i + 1);
            }
            bool ok = worst <= tol && mismatches == 0;
            printf("%s: worst relative error %.2e (tolerance %.2e), %d top-token mismatches in %d steps\n", ok ? "PASS" : "FAIL", worst, tol, mismatches, steps);
            return ok ? 0 : 1;
        }
        std::vector<std::vector<float>> want;
        std::vector<int32_t> extra;
        std::vector<std::vector<bool>> used(idesc.n_layer, std::vector<bool>(idesc.n_expert, false));
        auto note = [&] { for (int sl = 0; sl < idesc.n_slots(); sl++) for (int e : ref.last_experts()[sl]) used[idesc.slot_layer(sl)][e] = true; };
        std::vector<std::pair<float, int>> gaps;   // per step: the narrowest expert choice of the reference
        for (size_t i = 0; i < ids.size(); i++) { const std::vector<float> &l = ref.eval(&ids[i], 1); note(); if (i + 1 == ids.size()) want.push_back(l); }
        { int sl; float gp = ref.take_closest_gap(&sl); gaps.push_back({gp, sl}); }
        for (int i = 0; i < n_extra; i++) {
            int32_t t = (int32_t)(std::max_element(want.back().begin(), want.back().end()) - want.back().begin());
            extra.push_back(t);
            want.push_back(ref.eval(&t, 1)); note();
            int sl; float gp = ref.take_closest_gap(&sl); gaps.push_back({gp, sl});
        }
        { float g0 = 1e30f; for (auto &gp : gaps) g0 = std::min(g0, gp.first);
          printf("narrowest expert choice of the reference: a margin of %.2e in the routing score (per step:", g0);
          for (auto &gp : gaps) printf(" %.1e@%d", gp.first, gp.second);
          printf(")\n"); }
        size_t n_used = 0;
        for (auto &l : used) for (bool b : l) n_used += b;
        Device dev(device);
        printf("reference done; %zu of %d expert slots are needed on the device\n", n_used, idesc.n_layer * idesc.n_expert);
        GpuModel gpu(dev, g, idesc, n_ctx, kv8, 256ull << 20, batch, true, [&](int layer, int e) { return all_experts || used[layer][e]; });
        if (skip > 0) gpu.skip_to(skip);
        printf("device %s, model %s, weights on device %.2f GiB (allocated), %s cache, %zu prompt tokens + %d generated from position %d, %zu dispatches and %zu sync points per token\n", dev.caps().name.c_str(),
               idesc.name.c_str(), gpu.weight_bytes() / 1073741824.0, kv8 ? "8-bit" : "half-precision", ids.size(), n_extra, skip, gpu.dispatches_per_token(), gpu.barriers_per_token());
        double worst = 0; int mismatches = 0;
        for (size_t step = 0; step < want.size(); step++) {
            const std::vector<float> &lg = step == 0 ? gpu.eval(ids.data(), (int)ids.size()) : gpu.eval(&extra[step - 1], 1);
            const std::vector<float> &r = want[step];
            double num = 0, den = 0, maxd = 0;
            for (size_t i = 0; i < r.size(); i++) { double d = (double)lg[i] - r[i]; num += d * d; den += (double)r[i] * r[i]; maxd = std::max(maxd, std::fabs(d)); }
            int32_t ar = (int32_t)(std::max_element(r.begin(), r.end()) - r.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
            double rel = std::sqrt(num / std::max(den, 1e-30));
            printf("  step %2zu: relative error %.2e, max abs diff %.4f, top token %s (%s)\n", step, rel, maxd, ar == ag ? "same" : "DIFFERENT", tok.piece(ar).c_str());
            worst = std::max(worst, rel); mismatches += ar != ag;
        }
        bool ok = worst <= tol && mismatches == 0;
        printf("%s: worst relative error %.2e (tolerance %.2e), %d top-token mismatches in %zu steps\n", ok ? "PASS" : "FAIL", worst, tol, mismatches, want.size());
        return ok ? 0 : 1;
    }
    ModelDesc desc = describe_model(g);
    Tokenizer tok(g);
    std::vector<int32_t> ids = tok.encode(prompt, true, true);
    int n_ctx = skip + (int)ids.size() + n_extra + 1;
    Device dev(device);
    GpuModel gpu(dev, g, desc, n_ctx, fp16, kv8, 256ull << 20, batch);
    printf("weights on device: %.3f GiB\n", gpu.weight_bytes() / 1073741824.0);
    if (!gpu.wmma_report().empty()) printf("matrix-instruction kernels verified for: %s\n", gpu.wmma_report().c_str());
    RefModel ref(g, desc, n_ctx, (int)std::thread::hardware_concurrency());
    if (skip > 0) { gpu.skip_to(skip); ref.skip_to(skip); }
    printf("device %s, model %s, %zu prompt tokens + %d generated, starting at position %d\n", dev.caps().name.c_str(), desc.name.c_str(), ids.size(), n_extra, skip);
    double worst = 0; int mismatches = 0, steps = 0;
    auto step = [&](const int32_t *t, int n) -> int32_t {
        const std::vector<float> &lr = ref.eval(t, n), &lg = gpu.eval(t, n);
        double num = 0, den = 0, maxd = 0;
        for (size_t i = 0; i < lr.size(); i++) { double d = (double)lg[i] - lr[i]; num += d * d; den += (double)lr[i] * lr[i]; maxd = std::max(maxd, std::fabs(d)); }
        int32_t ar = (int32_t)(std::max_element(lr.begin(), lr.end()) - lr.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        double rel = std::sqrt(num / std::max(den, 1e-30));
        printf("  step %2d: relative error %.2e, max abs diff %.4f, top token %s\n", steps, rel, maxd, ar == ag ? "same" : "DIFFERENT");
        worst = std::max(worst, rel); mismatches += ar != ag; steps++;
        return ar;
    };
    int32_t t = step(ids.data(), (int)ids.size());
    for (int i = 0; i < n_extra; i++) t = step(&t, 1);
    bool ok = worst <= tol && mismatches == 0;
    printf("%s: worst relative error %.2e (tolerance %.2e), %d top-token mismatches in %d steps\n", ok ? "PASS" : "FAIL", worst, tol, mismatches, steps);
    return ok ? 0 : 1;
}

// The conversation cache with an Inkling model: short conversations that continue, branch and
// return, each checked against processing the same tokens from scratch on a second engine. The
// CPU reference runs first to pick the tokens and to tell which experts must be on the device.
static int test_context_inkling(const GGUF &g, const std::string &device, bool kv8, double tol) {
    InklingDesc idesc = describe_inkling(g);
    Tokenizer tok(g);
    auto enc = [&](const std::string &t) { return tok.encode(t, false, true); };
    const std::string sys = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>";
    const std::string a1 = sys + "<|message_user|><|content_text|>Name a prime number.<|end_message|>";
    const std::string reply = "<|message_model|><|content_text|>Seven.<|end_message|><|content_model_end_sampling|>";
    const std::string a2 = a1 + reply + "<|message_user|><|content_text|>And another one?<|end_message|>";
    const std::string side = a1 + reply + "<|message_user|><|content_text|>Give this chat a short title.<|end_message|>";
    const std::string b1 = sys + "<|message_user|><|content_text|>Say hello in French.<|end_message|>";
    struct Step { const char *what; std::vector<int32_t> prompt; int n_push; int min_reuse; std::vector<int32_t> pushed; };
    const int sys_n = (int)enc(sys).size(), a1_n = (int)enc(a1).size();
    std::vector<Step> steps = {
        {"first conversation", enc(a1), 2, 0, {}},
        {"its next turn", enc(a2), 1, sys_n, {}},
        {"side request branching off the first turn", enc(side), 1, a1_n, {}},
        {"the conversation continues without the side request", enc(a2), 1, a1_n, {}},
        {"second conversation with the same beginning", enc(b1), 1, sys_n, {}},
        {"back to the first conversation", enc(a2), 0, a1_n, {}},
    };
    size_t longest = 0;
    for (auto &st : steps) longest = std::max(longest, st.prompt.size() + st.n_push);
    const int n_ctx = (int)longest + 8;
    std::vector<std::vector<bool>> used(idesc.n_layer, std::vector<bool>(idesc.n_expert, false));
    {
        InklingRef ref(g, idesc, n_ctx, (int)std::thread::hardware_concurrency());
        auto note = [&] { for (int sl = 0; sl < idesc.n_slots(); sl++) for (int e : ref.last_experts()[sl]) used[idesc.slot_layer(sl)][e] = true; };
        for (auto &st : steps) {
            ref.reset();
            const std::vector<float> *l = nullptr;
            for (int32_t t : st.prompt) { l = &ref.eval(&t, 1); note(); }
            for (int i = 0; i < st.n_push; i++) {
                int32_t t = (int32_t)(std::max_element(l->begin(), l->end()) - l->begin());
                st.pushed.push_back(t);
                l = &ref.eval(&t, 1); note();
            }
        }
    }
    printf("reference done\n"); fflush(stdout);
    Device dev(device);
    setenv("GFX_PAGE", "64", 0);
    auto want = [&](int layer, int e) { return (bool)used[layer][e]; };
    size_t n_used = 0;
    for (auto &l : used) for (bool x : l) n_used += x;
    printf("%zu of %d expert slots are needed on the device\n", n_used, idesc.n_layer * idesc.n_expert); fflush(stdout);
    // One engine (two would not fit this test's machine): first every step from scratch, then
    // the same steps through the conversation cache.
    GpuModel gpu(dev, g, idesc, 192, kv8, 256ull << 20, 8, true, want);
    std::vector<std::vector<std::vector<float>>> scratch_logits(steps.size());
    for (size_t i = 0; i < steps.size(); i++) {
        gpu.reset();
        scratch_logits[i].push_back(gpu.eval(steps[i].prompt.data(), (int)steps[i].prompt.size()));
        for (int32_t t : steps[i].pushed) scratch_logits[i].push_back(gpu.eval(&t, 1));
    }
    ContextCache::Options opt; opt.min_gap = 6; opt.leave_gap = 6; opt.max_checkpoints = 3; opt.max_conversations = 4;
    ContextCache cc(gpu, opt);
    printf("model %s on %s, %s cache, %d pages of %d positions, %.0f MiB of state per checkpoint\n", idesc.name.c_str(), dev.caps().name.c_str(), kv8 ? "8-bit" : "half-precision", gpu.pages_total(),
           gpu.page_size(), gpu.state_size() / 1048576.0);
    int failed = 0;
    for (size_t i = 0; i < steps.size(); i++) {
        Step &st = steps[i];
        ContextCache::Result r = cc.prepare(st.prompt, {sys_n});
        double worst = 0;
        auto compare = [&](const std::vector<float> &got, const std::vector<float> &ref_l) {
            double num = 0, den = 0;
            for (size_t k = 0; k < ref_l.size(); k++) { double d = (double)got[k] - ref_l[k]; num += d * d; den += (double)ref_l[k] * ref_l[k]; }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        };
        compare(cc.logits(), scratch_logits[i][0]);
        for (size_t k = 0; k < st.pushed.size(); k++) {
            if (!cc.push(st.pushed[k])) throw std::runtime_error("push failed");
            compare(cc.logits(), scratch_logits[i][k + 1]);
        }
        const bool ok = worst <= tol && r.reused >= st.min_reuse && r.reused + r.evaluated == (int)st.prompt.size();
        printf("  %-52s %4zu tokens, %4d reused, %4d processed, error %.1e  %s   [%s, %d checkpoints]\n", st.what, st.prompt.size(), r.reused, r.evaluated, worst, ok ? "ok" : "FAILED",
               cc.summary().c_str(), cc.checkpoints());
        fflush(stdout);
        failed += !ok;
    }
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

// Conversation cache self-test: a series of prompts that continue, branch off, return to and
// crowd out each other, each checked against processing the same prompt from scratch.
static int cmd_test_context(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: gfxi test-context <model.gguf> [--device name] [--kv8] [--ctx N] [--tol T]\n"); return 2; }
    std::string device; bool kv8 = false; int n_ctx = 1024; double tol = 2e-3;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--device") device = next();
        else if (a == "--kv8") kv8 = true;
        else if (a == "--ctx") n_ctx = atoi(next());
        else if (a == "--tol") tol = atof(next());
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0]);
    if (is_inkling(g)) return test_context_inkling(g, device, kv8, tol);
    ModelDesc desc = describe_model(g);
    Tokenizer tok(g);
    Device dev(device);
    setenv("GFX_PAGE", "64", 0);   // small pages, so that this short test crosses many of them
    GpuModel plain(dev, g, desc, n_ctx, false, kv8, 256ull << 20, 8), cached(dev, g, desc, n_ctx, false, kv8, 256ull << 20, 8);
    ContextCache::Options opt; opt.min_gap = 24; opt.leave_gap = 24; opt.max_checkpoints = 2; opt.max_conversations = 3;
    ContextCache cc(cached, opt);
    printf("model %s on %s, %s cache, %d pages of %d positions, linear-attention state: %s\n", desc.name.c_str(), dev.caps().name.c_str(), kv8 ? "8-bit" : "half-precision",
           cached.pages_total(), cached.page_size(), cached.has_recurrent_state() ? "yes" : "no");

    auto enc = [&](const std::string &t) { return tok.encode(t, false, true); };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t> &b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    const std::vector<int32_t> sys = enc("<|im_start|>system\nYou are a careful assistant. Answer briefly, name your sources, and say so when you are not sure. "
                                         "The user works on graphics drivers, compilers and numerical code, mostly in C++ and Rust, and prefers plain technical language.<|im_end|>\n");
    const std::vector<int32_t> a1 = cat(sys, enc("<|im_start|>user\nWhy is the sky blue during the day but red at sunset? Explain the physics in a few sentences, "
                                                 "and mention which wavelengths are scattered the most and why the path length through the air matters.<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> a2 = cat(a1, enc("Shorter wavelengths scatter more strongly off air molecules, so blue light reaches the eye from all directions.<|im_end|>\n"
                                                "<|im_start|>user\nAnd why are clouds white, when they are made of the same water that makes the sea look blue?<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> a3 = cat(a2, enc("Cloud droplets are much larger than the wavelength of light, so they scatter all colours about equally.<|im_end|>\n<|im_start|>user\nThanks. One more: why is the "
                                                "night sky dark if there are so many stars in every direction?<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> side = cat(a2, enc("Clouds scatter all colours alike.<|im_end|>\n<|im_start|>user\nSuggest a short title for this conversation.<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> b1 = cat(sys, enc("<|im_start|>user\nList the files in the current directory and tell me which of them were changed today, newest first.<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> c1 = enc("<|im_start|>user\nWrite a haiku about the first snow of the winter falling on a quiet harbour town at dawn, and then explain the image you chose.<|im_end|>\n<|im_start|>assistant\n");
    std::vector<int32_t> a_long = a3;
    while ((int)a_long.size() < n_ctx - 90) a_long = cat(a_long, enc("The quick brown fox jumps over the lazy dog, again and again, while the rain keeps falling on the old tin roof. "));
    const int sys_end = (int)sys.size();

    int failed = 0;
    auto check = [&](const char *what, const std::vector<int32_t> &prompt, int expect_min_reuse, int n_push, int expect_max_reuse = 1 << 30) {
        ContextCache::Result r = cc.prepare(prompt, {sys_end});
        std::vector<float> got = cc.logits();
        plain.reset();
        std::vector<float> want = plain.eval(prompt.data(), (int)prompt.size());
        double worst = 0; bool same_top = true;
        auto compare = [&] {
            double num = 0, den = 0;
            for (size_t i = 0; i < want.size(); i++) { double d = (double)got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
            same_top &= std::max_element(got.begin(), got.end()) - got.begin() == std::max_element(want.begin(), want.end()) - want.begin();
        };
        compare();
        for (int i = 0; i < n_push; i++) {
            int32_t t = (int32_t)(std::max_element(want.begin(), want.end()) - want.begin());
            if (!cc.push(t)) throw std::runtime_error("push failed");
            got = cc.logits(); want = plain.eval(&t, 1);
            compare();
        }
        const bool ok = worst <= tol && same_top && r.reused >= expect_min_reuse && r.reused <= expect_max_reuse && r.reused + r.evaluated == (int)prompt.size();
        printf("  %-52s %4zu tokens, %4d reused, %4d processed, error %.1e  %s   [%s, %d checkpoints]\n", what, prompt.size(), r.reused, r.evaluated, worst, ok ? "ok" : "FAILED",
               cc.summary().c_str(), cc.checkpoints());
        failed += !ok;
    };
    const bool rec = cached.has_recurrent_state();
    check("first conversation", a1, 0, 3);
    check("its next turn (generated text replaced)", a2, sys_end, 2);
    check("side request branching off the last turn", side, sys_end, 2);
    check("the conversation continues without the side request", a3, rec ? sys_end : (int)a2.size() - 1, 2);
    check("second conversation with the same system prompt", b1, sys_end, 2);
    check("unrelated conversation", c1, 0, 2);
    check("back to the first conversation", a3, sys_end, 1);
    check("the same prompt again", a3, rec ? sys_end : (int)a3.size() - 1, 0);
    check("a prompt that needs most of the context", a_long, sys_end, 2);
    int shared = 0;   // what it has in common with the conversation that is still there
    while (shared < (int)b1.size() && b1[shared] == a1[shared]) shared++;
    check("second conversation after being crowded out", b1, 0, 1, rec ? sys_end : shared);
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

// Messages API server (for Claude Code and other clients of that API).
static int cmd_serve(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--model-id NAME]\n"
                        "                  [--ctx N|max] [--reserve GiB] [--kv8] [--batch N] [--device name]\n"
                        "                  [--think auto|on|off] [--effort low|medium|high] [--drop-thinking]\n"
                        "                  [--temp T] [--top-k K] [--top-p P] [--client-sampling]\n"
                        "                  [--conversations N] [--checkpoints N] [--prompt-cache DIR] [--log-prompts] [--dump-requests DIR]\n"
                        "                  [--lookup N]   guess the next tokens where the last N repeat something in the context (default 4, 0: off)\n");
        return 2;
    }
    ServerOptions so; so.sampling.temperature = 0.6f; so.sampling.top_k = 20; so.sampling.top_p = 0.95f;
    std::string device; int n_ctx = 0, batch = 0; bool kv8 = false; double reserve_gib = 0.25;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--host") so.host = next();
        else if (a == "--port") so.port = atoi(next());
        else if (a == "--api-key") so.api_key = next();
        else if (a == "--model-id") so.model_id = next();
        else if (a == "--ctx") { std::string v = next(); n_ctx = v == "max" ? 0 : atoi(v.c_str()); }
        else if (a == "--reserve") reserve_gib = atof(next());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--think") { so.think = next(); if (so.think != "auto" && so.think != "on" && so.think != "off") throw std::runtime_error("--think takes auto, on or off"); }
        else if (a == "--effort") { so.effort = next(); if (so.effort != "low" && so.effort != "medium" && so.effort != "high") throw std::runtime_error("--effort takes low, medium or high"); }
        else if (a == "--drop-thinking") so.keep_thinking = false;
        else if (a == "--temp") so.sampling.temperature = (float)atof(next());
        else if (a == "--top-k") so.sampling.top_k = atoi(next());
        else if (a == "--top-p") so.sampling.top_p = (float)atof(next());
        else if (a == "--client-sampling") so.client_sampling = true;
        else if (a == "--conversations") so.cache.max_conversations = std::max(1, atoi(next()));
        else if (a == "--checkpoints") so.cache.max_checkpoints = std::max(1, atoi(next()));
        else if (a == "--log-prompts") so.log_prompts = true;
        else if (a == "--dump-requests") so.dump_dir = next();
        else if (a == "--prompt-cache") so.cache.store_dir = next();
        else if (a == "--prompt-cache-min") so.cache.store_min_tokens = std::max(1, atoi(next()));
        else if (a == "--lookup") so.lookup = std::max(0, atoi(next()));
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0]);
    const std::string model_name = g.get_str("general.name");
    Tokenizer tok(g);
    ChatTemplate tmpl = ChatTemplate::detect(g);
    if (!tmpl.supported) throw std::runtime_error("cannot serve this model: " + tmpl.problem);
    if (so.model_id == "local") {
        std::string path = argv[0];
        size_t slash = path.find_last_of('/'), dot = path.rfind(".gguf");
        so.model_id = path.substr(slash == std::string::npos ? 0 : slash + 1, dot == std::string::npos ? std::string::npos : dot - (slash == std::string::npos ? 0 : slash + 1));
    }
    Device dev(device);
    fprintf(stderr, "[%s] loading %s ...\n", dev.caps().name.c_str(), model_name.c_str());
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, n_ctx, kv8, reserve_gib, batch);
    GpuModel &gpu = *engine;
    if (dev.caps().coop_matrix) fprintf(stderr, "[matrix instructions verified for: %s]\n", gpu.wmma_report().empty() ? "(disabled)" : gpu.wmma_report().c_str());
    fprintf(stderr, "[%s] weights %.2f GiB, context %d tokens in %d pages (%s cache, %.2f GiB)\n", dev.caps().name.c_str(), gpu.weight_bytes() / 1073741824.0, gpu.n_ctx(), gpu.pages_total(),
            kv8 ? "8-bit" : "half-precision", gpu.state_bytes() / 1073741824.0);
    fprintf(stderr, "[chat format: %s]\n", tmpl.describe().c_str());
    if (gpu.has_recurrent_state())
        fprintf(stderr, "[each checkpoint of the state outside the paged caches takes %.0f MiB of main memory; up to %d conversations with %d checkpoints each are kept]\n", gpu.state_size() / 1048576.0,
                so.cache.max_conversations, so.cache.max_checkpoints + 2);
    // The context is shared by every conversation the server keeps (the main one, side requests,
    // subagents), so the window announced to the client leaves some of it free.
    const int window = gpu.n_ctx() - std::max(std::min(16384, gpu.n_ctx() / 4), gpu.n_ctx() / 8);
    fprintf(stderr, "\nTo use this server from Claude Code, start it with these settings (in the shell, or in the \"env\" block of ~/.claude/settings.json):\n"
                    "  ANTHROPIC_BASE_URL=http://%s:%d\n  ANTHROPIC_AUTH_TOKEN=%s\n  ANTHROPIC_MODEL=%s\n  ANTHROPIC_DEFAULT_HAIKU_MODEL=%s\n  CLAUDE_CODE_SUBAGENT_MODEL=%s\n"
                    "  CLAUDE_CODE_MAX_CONTEXT_TOKENS=%d\n  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n\n",
            so.host == "0.0.0.0" || so.host == "::" ? "127.0.0.1" : so.host.c_str(), so.port, so.api_key.empty() ? "local" : "<the --api-key value>", so.model_id.c_str(), so.model_id.c_str(),
            so.model_id.c_str(), window);
    return serve(gpu, tok, tmpl, so);
}

// Print the prompt a Messages API request turns into (for checking the chat formatting).
static int cmd_render(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gfxi render <model.gguf> <request.json> [--think] [--effort E] [--drop-thinking] [--tokens]\n"); return 2; }
    RenderOptions ro; bool tokens = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--think") ro.thinking = true;
        else if (a == "--effort" && i + 1 < argc) ro.effort = argv[++i];
        else if (a == "--drop-thinking") ro.keep_thinking = false;
        else if (a == "--tokens") tokens = true;
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0], true);
    ChatTemplate tmpl = ChatTemplate::detect(g);
    if (!tmpl.supported) throw std::runtime_error(tmpl.problem);
    Json req = Json::parse(read_arg_text((std::string("@") + argv[1]).c_str()));
    Prompt p = render_prompt(tmpl, req, ro);
    if (!tokens) { std::string t = p.text(); fwrite(t.data(), 1, t.size(), stdout); return 0; }
    Tokenizer tok(g);
    MarkedText all;
    for (const Prompt::Piece &piece : p.pieces) all.append(piece.text);
    all.append(p.reply_prefix);
    for (int32_t id : tok.encode(all.s, false, true, &all.literal)) printf("%d\n", id);
    return 0;
}

// Feed text to the reply parser in pieces of the given size and print the events (for tests).
static int cmd_parse_reply(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: gfxi parse-reply <model.gguf> <request.json> <reply.txt> [--chunk N] [--reasoning] [--cut]\n"); return 2; }
    size_t chunk = 7; bool reasoning = false, cut = false;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--chunk" && i + 1 < argc) chunk = (size_t)atoi(argv[++i]);
        else if (a == "--reasoning") reasoning = true;
        else if (a == "--cut") cut = true;
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0], true);
    ChatTemplate tmpl = ChatTemplate::detect(g);
    Json req = Json::parse(read_arg_text((std::string("@") + argv[1]).c_str()));
    std::string text = read_arg_text((std::string("@") + argv[2]).c_str());
    std::vector<std::string> stops;
    for (const Json &s : req["stop_sequences"].items()) stops.push_back(s.str());
    ReplyParser parser(tmpl, req["tools"], reasoning, stops);
    std::vector<ReplyEvent> ev;
    for (size_t i = 0; i < text.size() && !parser.stopped(); i += chunk) parser.feed(std::string_view(text).substr(i, chunk), ev);
    parser.finish(!cut, ev);
    static const char *names[] = {"thinking_start", "thinking_delta", "text_start", "text_delta", "tool_start", "tool_delta", "stop"};
    Json list = Json::array();
    for (const ReplyEvent &e : ev) list.push(Json::object().set("event", names[e.kind]).set("text", e.text));
    printf("%s\n", Json::object().set("events", list).set("blocks", parser.blocks()).set("stopped", parser.stopped()).set("body", render_assistant_body(tmpl, parser.blocks(), true).s).dump().c_str());
    return 0;
}

static int cmd_devices() {
    auto names = Device::list_devices();
    if (names.empty()) { printf("no Vulkan devices found\n"); return 1; }
    for (size_t i = 0; i < names.size(); i++) printf("%zu: %s\n", i, names[i].c_str());
    Device dev;
    const DeviceCaps &c = dev.caps();
    printf("\nselected: %s (driver %s)\n", c.name.c_str(), c.driver.c_str());
    printf("  GPU memory            %.1f GiB, %.1f GiB free right now\n", c.vram_bytes / 1073741824.0, dev.vram_free() / 1073741824.0);
    printf("  wave size             %u (selectable %u..%u: %s)\n", c.subgroup_size, c.min_subgroup, c.max_subgroup, c.subgroup_size_control ? "yes" : "no");
    printf("  matrix instructions   %s\n", c.coop_matrix ? "yes (VK_KHR_cooperative_matrix)" : "no");
    printf("  packed integer dot    %s\n", c.int_dot_4x8_mixed_accel ? "yes, hardware accelerated" : c.int_dot ? "supported, not accelerated" : "no");
    printf("  largest buffer bind   %.2f GiB\n", c.max_storage_range / 1073741824.0);
    return 0;
}

// Device benchmark: achievable memory bandwidth, the throughput of each quantised matvec kernel
// relative to it, and the fixed cost of a dispatch. With a model: tokens per second.
static int cmd_bench(int argc, char **argv) {
    std::string device, model; uint64_t mib = 2048; uint32_t wave = 0; int n_tokens = 512, batch = GpuModel::k_default_batch, n_ctx_opt = 0, skip = 0; bool kv8 = false, no_wmma = false, profile = false, wmma_sweep = false, shapes = false, each_logits = false;
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--device") device = next();
        else if (a == "--mib") mib = strtoull(next(), nullptr, 10);
        else if (a == "--wave") wave = (uint32_t)atoi(next());
        else if (a == "-n") n_tokens = atoi(next());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--no-wmma") no_wmma = true;
        else if (a == "--tile") setenv("GFX_TILE", next(), 1);   // tokens per workgroup in the batched kernels: 2 or 4
        else if (a == "--profile") profile = true;
        else if (a == "--wmma") wmma_sweep = true;
        else if (a == "--shapes") shapes = true;
        else if (a == "--each-logits") each_logits = true;
        else if (a == "--ctx") n_ctx_opt = atoi(next());
        else if (a == "--skip") skip = atoi(next());
        else model = a;
    }
    Device dev(device);
    const DeviceCaps &c = dev.caps();
    printf("device %s (driver %s), kernels built for wave size %s\n", c.name.c_str(), c.driver.c_str(), wave ? std::to_string(wave).c_str() : "default");
    if (!model.empty()) {
        GGUF g; g.open(model);
        int n_ctx = n_ctx_opt > 0 ? n_ctx_opt : skip + 4 * n_tokens + 2 * batch + 64;
        auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<GpuModel> engine = make_engine(dev, g, n_ctx, kv8, 0.25, batch, !no_wmma);
        GpuModel &gpu = *engine;
        printf("%s: loaded in %.1f s, weights %.2f GiB, %zu dispatches and %zu sync points per token\n", g.get_str("general.name").c_str(), seconds_since(t0),
               gpu.weight_bytes() / 1073741824.0, gpu.dispatches_per_token(), gpu.barriers_per_token());
        if (dev.caps().coop_matrix) printf("matrix-instruction kernels verified for: %s\n", gpu.wmma_report().empty() ? "(disabled)" : gpu.wmma_report().c_str());
        std::vector<int32_t> toks(n_tokens);
        for (int i = 0; i < n_tokens; i++) toks[i] = (int32_t)((1000003ull * (i + 1)) % (uint64_t)gpu.logits().size());
        // Prompt speed: whole batches.
        int np = std::max(1, n_tokens / gpu.batch()) * gpu.batch();
        if (np <= n_tokens && gpu.batch() > 1) {
            gpu.set_logits_every_batch(each_logits);
            gpu.eval(toks.data(), gpu.batch()); gpu.reset();   // warm-up: builds the batch program
            if (skip > 0) gpu.skip_to(skip);
            t0 = std::chrono::steady_clock::now();
            gpu.eval(toks.data(), np);
            double dt = seconds_since(t0);
            printf("prompt speed:     %.1f tok/s  (%d tokens in batches of %d%s)\n", np / dt, np, gpu.batch(), skip > 0 ? (", " + std::to_string(skip) + " tokens deep, where batches may be cut shorter").c_str() : "");
            gpu.reset();
        }
        // Generation speed: one token per submission.
        int ng = std::min(n_tokens, 34);
        if (skip > 0) gpu.skip_to(skip);
        for (int i = 0; i < 8; i++) gpu.eval(toks.data() + i % 2, 1);   // warm-up; the card also needs a moment to raise its clocks
        t0 = std::chrono::steady_clock::now();
        for (int i = 2; i < ng; i++) gpu.eval(toks.data() + i, 1);
        double dt = seconds_since(t0) / (ng - 2);
        printf("generation speed: %.2f ms per token = %.1f tok/s  (reads %.2f GiB per token -> %.0f GB/s effective)\n", dt * 1e3, 1.0 / dt,
               gpu.weight_bytes() / 1073741824.0, gpu.weight_bytes() / dt / 1e9);
        if (profile) {
            // Every dispatch as its own submission, timed until it has finished.
            auto run_profile = [&](const char *what, int n_eval, int n_each) {
                dev.set_profile(true); gpu.clear_programs(); dev.profile_clear();
                gpu.eval(toks.data(), n_each); dev.profile_clear();
                for (int i = 0; i < n_eval; i++) gpu.eval(toks.data() + i * n_each % std::max(1, n_tokens - n_each), n_each);
                dev.set_profile(false); gpu.clear_programs();
                const double ovh = dev.profile_overhead();
                double total = 0, total_net = 0;
                for (auto &e : dev.profile()) { total += e.seconds; total_net += e.seconds - e.count * ovh; }
                printf("\nprofile, %s: %.2f ms per pass in %s separate submissions (%.1f us each when empty); net of that %.2f ms\n", what, total / n_eval * 1e3,
                       "its dispatches as", ovh * 1e6, total_net / n_eval * 1e3);
                printf("  %-34s %7s %10s %10s %7s\n", "step", "calls", "ms/pass", "net ms", "share");
                for (auto &e : dev.profile()) {
                    const double net = (e.seconds - e.count * ovh) / n_eval * 1e3;
                    printf("  %-34s %7.0f %10.3f %10.3f %6.1f%%\n", e.name.c_str(), (double)e.count / n_eval, e.seconds / n_eval * 1e3, net, 100.0 * net * n_eval / 1e3 / total_net);
                }
            };
            run_profile("generation (one token)", 8, 1);
            if (gpu.batch() > 1 && gpu.batch() <= n_tokens) { gpu.reset(); if (skip > 0) gpu.skip_to(skip); run_profile(("prompt (batch of " + std::to_string(gpu.batch()) + ")").c_str(), 2, gpu.batch()); }
        }
        return 0;
    }
    // Kernel-level measurements on random data. Every timed submission is a few milliseconds:
    // the card needs sustained load to raise its clocks (a first, cold measurement reads about
    // half), and the kernel driver resets the GPU if one submission runs for more than 2 s.
    auto time_program = [&](Program &p) {
        p.finish();
        auto t0 = std::chrono::steady_clock::now();
        while (seconds_since(t0) < 0.3) p.run();
        t0 = std::chrono::steady_clock::now();
        int n = 0;
        do { p.run(); n++; } while (seconds_since(t0) < 0.5);
        return seconds_since(t0) / n;
    };
    const uint64_t limit = std::min<uint64_t>(c.max_storage_range, mib << 20);
    const uint32_t stride = 16384;
    Buffer y = dev.alloc(128ull << 20), dummy = dev.alloc(256); dev.fill_zero(dummy); dev.fill_zero(y);
    // 1. dispatch + sync overhead
    {
        Buffer xs = dev.alloc(256), x = dev.alloc(4096); dev.fill_zero(x);
        Program p(dev); uint32_t nb = 16; const int reps = 2000;
        for (int i = 0; i < reps; i++) p.dispatch(dev.pipeline("blocksum"), {R(x), W(xs)}, &nb, sizeof nb, 1);   // each rewrites xs -> one sync point each
        printf("dispatch + sync point: %.2f us each;  an empty submission: %.1f us\n", time_program(p) / reps * 1e6, dev.profile_overhead() * 1e6);
    }
    // 2. bandwidth roofline
    uint32_t planes = (uint32_t)(limit / (stride * 4ull));
    uint64_t bytes = (uint64_t)planes * stride * 4;
    Buffer big = dev.alloc(bytes);
    {
        std::vector<uint32_t> rnd(1 << 22); uint32_t s = 99;
        for (uint64_t off = 0; off < bytes; off += rnd.size() * 4) {
            for (auto &v : rnd) { s = s * 1664525u + 1013904223u; v = s; }
            dev.upload(big.sub(off, std::min<uint64_t>(rnd.size() * 4, bytes - off)), rnd.data(), std::min<uint64_t>(rnd.size() * 4, bytes - off));
        }
    }
    double roof = 0;
    {
        struct { uint32_t n_planes, stride; } pc{planes, stride};
        Program p(dev);
        for (int i = 0; i < 4; i++) p.dispatch(dev.pipeline("memread", {}, wave), {R(big), W(y)}, &pc, sizeof pc, stride / 64);
        roof = bytes * 4.0 / time_program(p) / 1e9;
        printf("memory read, one wave per 64 rows, 4 loads in flight each: %.0f GB/s  (%llu MiB, %u rows)\n", roof, (unsigned long long)(bytes >> 20), stride);
    }
    // 2b. the matrix instruction on its own: registers only, every unit busy
    if (c.coop_matrix && !no_wmma) {
        std::vector<uint16_t> hv(1024); { uint32_t s = 5; for (auto &v : hv) { s = s * 1664525u + 1013904223u; v = fp32_to_fp16(((s >> 8) & 0xFFFF) / 32768.0f - 1.0f); } }
        Buffer bh = dev.alloc(hv.size() * 2);
        dev.upload(bh, hv.data(), hv.size() * 2);
        printf("matrix instruction alone (16x16x16 tiles in registers), 10^12 multiply-adds per second:");
        for (uint32_t waves : {192u, 384u, 1536u, 6144u}) for (uint32_t n_acc : {2u, 16u}) {
            if (waves != 1536u && n_acc != 16u) continue;
            const uint32_t iters = 262144 / n_acc * 192 / waves * 4;
            struct { uint32_t iters, n_acc; } pk{iters, n_acc};
            Program p(dev);
            p.dispatch(dev.pipeline("wmma_peak", {}, 32), {R(bh), W(y)}, &pk, sizeof pk, waves);
            printf("  %u waves x %u accumulators: %.1f", waves, n_acc, (double)waves * iters * n_acc * 4096.0 / time_program(p) / 1e12);
        }
        printf("\n");
    }
    // 3. the matrix kernels, on matrices of the shapes a large model has
    const uint32_t NT = 32, max_cols = 17408, NT_MAX = 256;
    std::vector<float> xv((size_t)NT_MAX * max_cols), xsv(xv.size() / 16); std::vector<uint16_t> xhv(xv.size());
    { uint32_t s = 7; for (auto &v : xv) { s = s * 1664525u + 1013904223u; v = ((s >> 8) & 0xFFFF) / 32768.0f - 1.0f; } }
    for (size_t i = 0; i < xsv.size(); i++) { float t = 0; for (int k = 0; k < 16; k++) t += xv[16 * i + k]; xsv[i] = t; }
    for (size_t i = 0; i < xv.size(); i++) xhv[i] = fp32_to_fp16(xv[i]);
    Buffer x = dev.alloc(xv.size() * 4), xs = dev.alloc(xsv.size() * 4), xh = dev.alloc(xhv.size() * 2 + 2ull * GpuModel::k_hpad * NT_MAX + 4);
    dev.upload(x, xv.data(), xv.size() * 4); dev.upload(xs, xsv.data(), xsv.size() * 4); dev.upload(xh, xhv.data(), xhv.size() * 2);
    struct Shape { uint32_t rows, cols; };
    const Shape wide{34816, 5120}, tall{5120, 17408};
    printf("\nmatrix kernels; one token: GB/s of weights read. %u tokens: 10^12 multiply-adds per second (27B model: tok/s = that * 36.6)\n", NT);
    printf("  %-7s | %11s %11s | %11s %11s %11s\n", "format", "1 tok 34816", "1 tok 5120", "32 tok, t=4", "32 tok, t=2", "128 tok, mat");
    printf("  %-7s | %11s %11s | %11s %11s %11s\n", "", "x5120", "x17408", "5120x17408", "5120x17408", "5120x17408");
    for (uint32_t type : {(uint32_t)T_Q4_K, (uint32_t)T_Q5_K, (uint32_t)T_Q6_K, (uint32_t)T_IQ4_XS, (uint32_t)T_Q8_0, (uint32_t)T_Q3_K, (uint32_t)T_IQ4_NL, (uint32_t)T_NVFP4}) {
        const PackFormat *pf = pack_format(type);
        std::string base = pf->kernel + 6;
        auto one = [&](Shape sh, uint32_t segs = 1) {
            uint32_t n_sb = sh.cols / pf->sb_cols, st = (sh.rows + 63) / 64 * 64;
            uint64_t used = (uint64_t)n_sb * pf->sb_words * st * 4;
            if (used > bytes) return 0.0;
            const uint32_t seg_sb = segs > 1 ? (n_sb + segs - 1) / segs : 0;
            if (seg_sb) segs = (n_sb + seg_sb - 1) / seg_sb;
            struct { uint32_t n_sb, stride, n_rows, row0, flags; float p0, p1; uint32_t seg_sb, y_stride; } pc{n_sb, st, sh.rows, 0, 0, 0, 0, seg_sb, st};
            // A different part of the buffer each time, more than the card's 96 MB cache apart:
            // in a model no weight is read twice within a token.
            const uint64_t step = (used + 255) / 256 * 256; const int reps = (int)std::min<uint64_t>(bytes / step, 16);
            Program p(dev);
            for (int i = 0; i < reps; i++) p.dispatch(dev.pipeline(pf->kernel, {}, wave), {R(big.sub(i * step, used)), R(x), R(xs), W(y), R(dummy)}, &pc, sizeof pc, st / 64, segs);
            return used * (double)reps / time_program(p) / 1e9;
        };
        // `wg`: rows per workgroup; `tile`: tokens per workgroup; `segs`: column segments (matrix-instruction kernels)
        auto many = [&](const std::string &kernel, Shape sh, uint32_t nt, uint32_t tile, bool half, uint32_t wg = 64, uint32_t sub = 0, uint32_t segs = 1, uint32_t flags = 0) {
            uint32_t n_sb = sh.cols / pf->sb_cols, st = (sh.rows + 63) / 64 * 64;
            const uint32_t xst = sh.cols + (half && !getenv("GFX_NO_HPAD") ? GpuModel::k_hpad : 0u);   // token rows of the input as the engine lays them out
            uint64_t used = (uint64_t)n_sb * pf->sb_words * st * 4;
            if (used > bytes) return 0.0;
            const uint32_t n_ch = sh.cols / 64, seg_ch = segs > 1 ? (n_ch + segs - 1) / segs : 0;
            if (seg_ch) segs = (n_ch + seg_ch - 1) / seg_ch;
            struct { uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch, seg_stride; } pc{n_sb, st, sh.rows, 0, flags, nt, xst, sh.cols / 16, sh.rows, seg_ch, nt * sh.rows};
            const uint64_t step = (used + 255) / 256 * 256; const int reps = (int)std::min<uint64_t>(bytes / step, 8);
            Program p(dev);
            for (int i = 0; i < reps; i++)
                p.dispatch(dev.pipeline(kernel, {}, sub ? sub : wave), {R(big.sub(i * step, used)), R(half ? xh : x), R(xs), W(y), R(dummy)}, &pc, sizeof pc, (sh.rows + wg - 1) / wg, (nt + tile - 1) / tile, segs);
            return (double)sh.rows * sh.cols * nt * reps / time_program(p) / 1e12;
        };
        if (shapes) {
            // shapes of a 27B model's matrices by tokens and column segments: 10^12 multiply-adds per second
            if (type != (uint32_t)T_Q5_K) continue;
            const uint32_t G = GpuModel::k_wmma_group;
            for (Shape sh : {Shape{5120, 6144}, Shape{5120, 17408}, Shape{10240, 5120}, Shape{6144, 5120}, Shape{34816, 5120}})
                for (uint32_t nt : {128u, 256u}) {
                    printf("  %5u rows x %5u cols, %3u tok, segments:", sh.rows, sh.cols, nt);
                    for (uint32_t sg : {1u, 2u, 4u, 8u, 16u}) if ((uint64_t)sg * nt * sh.rows * 4 <= (128ull << 20)) printf("  %2u: %5.1f", sg, many("wmma" + base, sh, nt, G, true, 32, 32, sg));
                    printf("\n"); fflush(stdout);
                }
            continue;
        }
        if (wmma_sweep) {
            printf("  %-7s matrix instructions, 5120x17408:", type_info(type)->name);
            const uint32_t G = GpuModel::k_wmma_group;
            for (uint32_t nt : {16u, 32u, 64u, 128u}) printf("  %u tok: %.1f", nt, many("wmma" + base, tall, nt, G, true, 32, 32));
            printf("  | %u tok, columns split over n:", G);
            for (uint32_t sg : {2u, 4u, 8u}) printf("  %u: %.1f", sg, many("wmma" + base, tall, G, G, true, 32, 32, sg));
            printf("  | 34816x5120, %u tok: %.1f", G, many("wmma" + base, wide, G, G, true, 32, 32));
            // ms for one pass over the wide matrix: whole kernel, without the multiplying, without the decode
            const double macs = (double)wide.rows * wide.cols * G / 1e9;
            printf("  | ms per pass: all %.2f, decode only %.2f, multiply only %.2f; 16 tok: all %.2f, decode only %.2f\n", macs / many("wmma" + base, wide, G, G, true, 32, 32),
                   macs / many("wmma" + base, wide, G, G, true, 32, 32, 1, 32), macs / many("wmma" + base, wide, G, G, true, 32, 32, 1, 16),
                   macs / 8 / many("wmma" + base, wide, 16, G, true, 32, 32), macs / 8 / many("wmma" + base, wide, 16, G, true, 32, 32, 1, 32));
            fflush(stdout);
            continue;
        }
        double a = one(wide), b = one(tall), m4 = many("matmat" + base, tall, NT, 4, false), m2 = many("matmat2" + base, tall, NT, 2, false);
        double wm = c.coop_matrix && !no_wmma ? many("wmma" + base, tall, 128, GpuModel::k_wmma_group, true, 32, 32) : 0.0;
        printf("  %-7s | %11.0f %11.0f | %11.2f %11.2f %11.2f\n", type_info(type)->name, a, b, m4, m2, wm);
        fflush(stdout);
    }
    return 0;
}

// Check guessed tokens (GpuModel::eval_guess) against plain evaluation: a stream of tokens is
// evaluated one at a time, and again in groups whose guesses are right up to a varying point.
// The logits given for every token, and the engine's state afterwards (seen through the tokens
// that follow), must agree.
static int cmd_test_guess(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: gfxi test-guess <model.gguf> [--kv8] [--device name]\n"); return 2; }
    std::string device; bool kv8 = false;
    for (int i = 1; i < argc; i++) { std::string a = argv[i]; if (a == "--kv8") kv8 = true; else if (a == "--device" && i + 1 < argc) device = argv[++i]; else throw std::runtime_error("unknown option " + a); }
    GGUF g; g.open(argv[0]);
    Device dev(device);
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, 256, kv8, 0.25, 128);
    GpuModel &gpu = *engine;
    const int nv = (int)gpu.logits().size(), n_tok = 40;
    if (gpu.guess_max() < 2) { printf("this model's engine takes no guesses\n"); return 0; }
    std::vector<int32_t> toks(n_tok + 1);
    for (int i = 0; i <= n_tok; i++) toks[i] = (int32_t)((1000003ull * (i + 1)) % (uint64_t)nv);
    std::vector<std::vector<float>> want;
    for (int i = 0; i < n_tok; i++) want.push_back(gpu.eval(&toks[i], 1));
    auto rel = [&](const float *a, const std::vector<float> &b) {
        double e = 0, n = 0;
        for (int i = 0; i < nv; i++) { double d = (double)a[i] - b[i]; e += d * d; n += (double)b[i] * b[i]; }
        return std::sqrt(e / std::max(n, 1e-30));
    };
    gpu.reset();
    double worst = 0; int groups = 0, wrong = 0, failed = 0;
    for (int i = 0, k = 0; i < n_tok; k++) {
        // group sizes 2..guess_max in turn; every other group has a wrong guess at a varying place
        const int n = std::min(2 + k % (gpu.guess_max() - 1), n_tok - i), bad = k % 2 ? 1 + (k / 2) % std::max(1, n - 1) : n;
        std::vector<int32_t> group(toks.begin() + i, toks.begin() + i + n), out;
        if (bad < n) { group[bad] = (group[bad] + 1) % nv; wrong++; }
        int at = i;
        const int kept = gpu.eval_guess(group.data(), n, [&](const float *lg) { worst = std::max(worst, rel(lg, want[at])); return toks[++at]; }, out);
        const int expect = std::min(bad, n);
        if (kept != expect || (int)out.size() != kept || gpu.n_past() != i + kept) { printf("FAIL group at %d: %d tokens, guess wrong at %d: kept %d, expected %d (sequence length %d)\n", i, n, bad, kept, expect, gpu.n_past()); failed++; }
        worst = std::max(worst, rel(gpu.logits().data(), want[i + kept - 1]));
        i += kept; groups++;
    }
    const double tol = kv8 ? 2e-2 : 5e-3;
    printf("%s %d tokens in %d groups, %d with a wrong guess: worst relative logit error against one token at a time %.2e (tolerance %.0e)\n",
           failed || worst > tol ? "FAIL" : "ok  ", n_tok, groups, wrong, worst, tol);
    return failed || worst > tol ? 1 : 0;
}

// The same batch from an empty context, several times in one process: every run must leave the
// same bits in the linear-attention state and the logits. Nothing in the engine is random, so a
// difference is a kernel that read or computed something wrong; where it is and what it looks
// like (one value, one bit, a run of lanes) says something about the cause.
static int cmd_test_repeat(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: gfxi test-repeat <model.gguf> [--batch N] [--tokens N | -p <text | @file>] [--runs K] [--kv8] [--device name]\n"); return 2; }
    std::string device, prompt; bool kv8 = false; int batch = GpuModel::k_default_batch, runs = 8, n_tokens = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--kv8") kv8 = true; else if (a == "--device") device = next(); else if (a == "--batch") batch = atoi(next()); else if (a == "--runs") runs = atoi(next());
        else if (a == "--tokens") n_tokens = atoi(next()); else if (a == "-p") prompt = read_arg_text(next()); else throw std::runtime_error("unknown option " + a);
    }
    GGUF g; g.open(argv[0]);
    std::vector<int32_t> text;
    if (!prompt.empty()) { Tokenizer tok(g); text = tok.encode(prompt, true, true); n_tokens = (int)text.size(); }
    if (n_tokens <= 0) n_tokens = batch;
    Device dev(device);
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, n_tokens + 64, kv8, 0.25, batch);
    GpuModel &gpu = *engine;
    const int nv = (int)gpu.logits().size();
    std::vector<int32_t> toks(n_tokens);
    for (int i = 0; i < n_tokens; i++) toks[i] = text.empty() ? (int32_t)((1000003ull * (i + 1)) % (uint64_t)nv) : text[i];
    std::vector<uint8_t> ref, st;
    std::map<uint64_t, int> sums;      // checksum of a run's state and logits -> how many runs had it
    int bad_runs = 0;
    for (int r = 0; r < runs; r++) {
        gpu.reset();
        gpu.eval(toks.data(), n_tokens);
        gpu.state_save(st);
        { uint64_t h = 1469598103934665603ull; const uint64_t *w = (const uint64_t *)st.data(); for (size_t i = 0; i < st.size() / 8; i++) h = (h ^ w[i]) * 1099511628211ull; sums[h]++; }
        if (r == 0) { ref = st; continue; }
        const size_t n = st.size() / 4, n_state = (st.size() - 4 * (size_t)nv) / 4;
        const uint32_t *a = (const uint32_t *)ref.data(), *b = (const uint32_t *)st.data();
        size_t diff_state = 0, diff_logits = 0, first = n, last = 0; int shown = 0;
        for (size_t i = 0; i < n; i++) if (a[i] != b[i]) { (i < n_state ? diff_state : diff_logits)++; first = std::min(first, i); last = i; }
        if (diff_state + diff_logits == 0) continue;
        bad_runs++;
        printf("run %d: %zu of %zu state values and %zu of %d logits differ from run 0; first at value %zu, last at %zu\n", r, diff_state, n_state, diff_logits, nv, first, last);
        for (size_t i = 0; i < n_state && shown < 6; i++) if (a[i] != b[i]) {
            float fa, fb; memcpy(&fa, &a[i], 4); memcpy(&fb, &b[i], 4);
            printf("    value %zu: %.9g against %.9g (bits differ: %08x)\n", i, fa, fb, a[i] ^ b[i]); shown++;
        }
    }
    // The result most runs agree on, and how many did not (the first run may be the odd one).
    uint64_t mode = 0; int most = 0;
    for (auto &kv : sums) if (kv.second > most) { most = kv.second; mode = kv.first; }
    printf("%s %d runs of %d tokens in batches of %d: %d distinct results, %d runs with the most common one (checksum %016llx, to compare between processes)\n",
           sums.size() > 1 ? "FAIL" : "ok  ", runs, n_tokens, batch, (int)sums.size(), most, (unsigned long long)mode);
    (void)bad_runs;
    return bad_runs ? 1 : 0;
}

// Check the kernels of one weight format against the scalar decoder, on raw block data of the
// given type laid out as a matrix with n_in columns and random input vectors: the single-vector
// kernel, the batched kernel, and the matrix-instruction kernel (emulated, and real where the
// device has the instructions).
static int cmd_test_matvec(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gfxi test-matvec <type-id> <blocks.bin> <n_in> [--device name]\n       gfxi test-matvec <type-id> <model.gguf> [--device name]   (rows of the model's first matrix of that type)\n"); return 2; }
    uint32_t type = (uint32_t)atoi(argv[0]), n_in = 0;
    std::string device, src = argv[1];
    for (int i = 2; i < argc; i++) { if (!strcmp(argv[i], "--device") && i + 1 < argc) device = argv[++i]; else n_in = (uint32_t)atoi(argv[i]); }
    const TypeInfo *ti = type_info(type); const PackFormat *pf = pack_format(type);
    if (!ti || !pf) { fprintf(stderr, "type has no native GPU layout\n"); return 1; }
    std::vector<uint8_t> in;
    if (src.size() > 5 && src.substr(src.size() - 5) == ".gguf") {
        GGUF g; g.open(src);
        const TensorInfo *best = nullptr;
        for (const TensorInfo &t : g.tensors) if (t.type == type && t.dims.size() == 2 && t.dim(0) % 256 == 0 && t.dim(1) >= 64 && t.data && (!best || t.dim(0) < best->dim(0))) best = &t;
        if (!best) { printf("     %-7s no matrix of this type in the model\n", ti->name); return 0; }
        n_in = (uint32_t)best->dim(0);
        const uint64_t row_bytes = (uint64_t)n_in / ti->block_elems * ti->block_bytes, rows = std::min<uint64_t>(best->dim(1) / 64 * 64, 192);
        in.assign(best->data, best->data + rows * row_bytes);
    } else {
        FILE *f = fopen(src.c_str(), "rb"); if (!f) { perror(src.c_str()); return 1; }
        uint8_t buf[65536]; size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) in.insert(in.end(), buf, buf + r);
        fclose(f);
    }
    if (n_in == 0 || n_in % pf->sb_cols) { fprintf(stderr, "n_in must be a multiple of %u\n", pf->sb_cols); return 1; }
    const uint32_t NT = 168, NT_CAP = 176;   // tokens: more than one workgroup of the matrix kernels (128), and not a whole number of 16-token tiles
    uint64_t row_bytes = (uint64_t)n_in / ti->block_elems * ti->block_bytes;
    uint32_t rows = (uint32_t)(in.size() / row_bytes) / 16 * 16, stride = (rows + 63) / 64 * 64;
    if (rows == 0) { fprintf(stderr, "not enough data for 16 rows\n"); return 1; }
    std::vector<float> x((size_t)NT_CAP * n_in), xs((size_t)NT_CAP * n_in / 16), want((size_t)NT * rows), wrow(n_in), got((size_t)NT * rows);
    std::vector<uint16_t> xh(x.size());
    uint32_t seed = 12345;
    for (size_t i = 0; i < (size_t)NT * n_in; i++) { seed = seed * 1664525u + 1013904223u; x[i] = ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f; }
    for (size_t b = 0; b < xs.size(); b++) { float t = 0; for (int i = 0; i < 16; i++) t += x[16 * b + i]; xs[b] = t; }
    for (size_t i = 0; i < x.size(); i++) xh[i] = fp32_to_fp16(x[i]);
    ThreadPool pool(std::thread::hardware_concurrency());
    pool.run(rows, [&](size_t row) {
        std::vector<float> wr(n_in);
        dequantize(type, in.data() + row * row_bytes, wr.data(), n_in);
        for (uint32_t t = 0; t < NT; t++) {
            double acc = 0; const float *xt = &x[(size_t)t * n_in];
            for (uint32_t i = 0; i < n_in; i++) acc += (double)wr[i] * xt[i];
            want[(size_t)t * rows + row] = (float)acc;
        }
    });
    Device dev(device);
    uint64_t words = (uint64_t)(n_in / pf->sb_cols) * pf->sb_words * stride;
    std::vector<uint32_t> packed(words);
    pack_rows(*pf, in.data(), n_in, 0, rows, stride, packed.data());
    const uint32_t max_segs = 4;
    Buffer bw = dev.alloc(words * 4), bx = dev.alloc(x.size() * 4), bxs = dev.alloc(xs.size() * 4), bxh = dev.alloc(xh.size() * 2 + 4), by = dev.alloc((uint64_t)max_segs * NT_CAP * rows * 4), dummy = dev.alloc(256);
    Buffer bsum = dev.alloc((uint64_t)NT_CAP * rows * 4);
    dev.upload(bw, packed.data(), words * 4); dev.upload(bx, x.data(), x.size() * 4); dev.upload(bxs, xs.data(), xs.size() * 4); dev.upload(bxh, xh.data(), xh.size() * 2); dev.fill_zero(dummy);
    Buffer bt;
    if (pf->needs_table) { uint32_t count; const uint32_t *data = pack_table(*pf, &count); bt = dev.alloc(count * 4ull); dev.upload(bt, data, count * 4ull); }
    const uint32_t n_sb = n_in / pf->sb_cols, n_ch = n_in / 64;
    std::string base = pf->kernel + 6;   // "matvec_x" -> "_x"
    int failed = 0;
    // mode 0: one vector; 1: batched, `tile` tokens per workgroup; 2: matrix path, `wg` rows per workgroup.
    // segs > 1 splits the columns over that many workgroups and sums the partial results.
    auto check = [&](const char *what, const std::string &kernel, int mode, uint32_t tile, double tol, uint32_t wg = 64, uint32_t sub = 0, uint32_t segs = 1) {
        dev.fill_zero(by); dev.fill_zero(bsum);
        std::vector<Binding> binds{R(bw), R(mode == 2 ? bxh : bx), R(bxs), W(by), R(dummy)};
        if (bt.valid()) binds.push_back(R(bt));
        Program p(dev);
        const uint32_t n_tok = mode == 0 ? 1 : NT, n_res = n_tok * rows;
        uint32_t part_stride = 0;
        if (mode == 0) {
            const uint32_t seg_sb = segs > 1 ? (n_sb + segs - 1) / segs : 0;
            if (seg_sb) segs = (n_sb + seg_sb - 1) / seg_sb;
            part_stride = rows;
            struct { uint32_t n_sb, stride, n_rows, row0, flags; float p0, p1; uint32_t seg_sb, y_stride; } p1{n_sb, stride, rows, 0, 0, 0, 0, seg_sb, part_stride};
            p.dispatch(dev.pipeline(kernel), binds, &p1, sizeof p1, stride / 64, segs);
        } else {
            // the unit of a segment: super-blocks for the portable kernels, 64-column chunks for the matrix path
            const uint32_t units = mode == 1 ? n_sb : n_ch, seg_ch = segs > 1 ? (units + segs - 1) / segs : 0;
            if (seg_ch) segs = (units + seg_ch - 1) / seg_ch;
            part_stride = NT_CAP * rows;
            struct { uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch, seg_stride; } pb{n_sb, stride, rows, 0, 0, NT, n_in, n_in / 16, rows, seg_ch, part_stride};
            p.dispatch(dev.pipeline(kernel, {}, sub), binds, &pb, sizeof pb, (rows + wg - 1) / wg, (NT + tile - 1) / tile, segs);
        }
        Buffer res = by;
        if (segs > 1) {
            struct { uint32_t n, segs, stride; } ps{n_res, segs, part_stride};
            p.dispatch(dev.pipeline("psum"), {R(by), W(bsum)}, &ps, sizeof ps, (n_res + 63) / 64);
            res = bsum;
        }
        p.finish(); p.run();
        dev.download(res, got.data(), n_res * 4ull);
        double err = 0, norm = 0;
        for (size_t i = 0; i < n_res; i++) { double d = (double)got[i] - want[i]; err += d * d; norm += (double)want[i] * want[i]; }
        double rel = std::sqrt(err / std::max(norm, 1e-30));
        bool ok = rel < tol;
        printf("%s %-7s %-44s %u rows x %u columns, relative error %.2e\n", ok ? "ok  " : "FAIL", ti->name, what, rows, n_in, rel);
        failed += !ok;
    };
    check("single vector", pf->kernel, 0, 1, 1e-4);
    if (n_sb >= 3) check("single vector, columns in 3 segments", pf->kernel, 0, 1, 1e-4, 64, 0, 3);
    check("batched (168 vectors, 4 per workgroup)", "matmat" + base, 1, 4, 1e-4);
    check("batched (168 vectors, 2 per workgroup)", "matmat2" + base, 1, 2, 1e-4);
    if (n_sb >= 3) check("batched, columns in 3 segments", "matmat" + base, 1, 4, 1e-4, 64, 0, 3);
    if (n_in % 256 == 0) {
        // half-precision weights and inputs: expect about 1e-3
        check("matrix path, emulated", "wmmaemu" + base, 2, GpuModel::k_wmma_group, 5e-3, 32);
        if (n_ch >= 3) check("matrix path, emulated, columns in 3 segments", "wmmaemu" + base, 2, GpuModel::k_wmma_group, 5e-3, 32, 0, 3);
        if (dev.caps().coop_matrix) {
            check("matrix instructions", "wmma" + base, 2, GpuModel::k_wmma_group, 5e-3, 32, 32);
            if (n_ch >= 3) check("matrix instructions, columns in 3 segments", "wmma" + base, 2, GpuModel::k_wmma_group, 5e-3, 32, 32, 3);
        } else printf("     %-7s matrix instructions          skipped: the device does not have them\n", ti->name);
    }
    return failed ? 1 : 0;
}

// Build every kernel on the selected device and report what the driver compiled it to.
static int cmd_kernels(int argc, char **argv) {
    std::string only, device; bool code = false; uint32_t subgroup = 0; std::vector<uint32_t> spec;
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--code") code = true;
        else if (a == "--wave") subgroup = (uint32_t)atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--spec") { for (char *t = strtok((char *)next(), ","); t; t = strtok(nullptr, ",")) spec.push_back((uint32_t)atoi(t)); }
        else only = a;
    }
    Device dev(device);
    printf("device %s (driver %s)\n", dev.caps().name.c_str(), dev.caps().driver.c_str());
    int failed = 0;
    for (const ShaderBlob &b : all_shaders()) {
        if (!only.empty() && only != b.name) continue;
        if (!strncmp(b.name, "wmma_", 5) && !dev.caps().coop_matrix) { printf("== %s: skipped (the device has no cooperative-matrix support)\n", b.name); continue; }
        // Kernels whose workgroup size is a specialization constant need one to compile.
        std::vector<uint32_t> sp = spec;
        if (sp.empty() && (!strcmp(b.name, "attn_prep") || !strncmp(b.name, "dn_", 3))) sp = {128};
        try {
            std::string info = dev.describe_pipeline(b.name, sp, subgroup, code);
            dev.pipeline(b.name, sp, subgroup);
            printf("== %s: ok\n%s", b.name, info.c_str());
        } catch (const std::exception &e) { printf("== %s: FAILED: %s\n", b.name, e.what()); failed++; }
    }
    return failed ? 1 : 0;
}

int main(int argc, char **argv) {
    try {
        if (argc >= 2 && !strcmp(argv[1], "info")) return cmd_info(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "plan")) return cmd_plan(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "dequant")) return cmd_dequant(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "run")) return cmd_run(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "chat")) return cmd_chat(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "compare")) return cmd_compare(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "test-context")) return cmd_test_context(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "serve")) return cmd_serve(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "render")) return cmd_render(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "parse-reply")) return cmd_parse_reply(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "devices")) return cmd_devices();
        if (argc >= 2 && !strcmp(argv[1], "kernels")) return cmd_kernels(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "bench")) return cmd_bench(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "test-matvec")) return cmd_test_matvec(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "test-guess")) return cmd_test_guess(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "test-repeat")) return cmd_test_repeat(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "tokenize")) return cmd_tokenize(argc - 2, argv + 2);
        if (argc >= 2 && !strcmp(argv[1], "dequant-raw")) return cmd_dequant_raw(argc - 2, argv + 2);
        fprintf(stderr, "usage: gfxi <command> ...\n  info <model.gguf> [--tensors]   show model metadata and weight encodings\n"
                        "  plan <model.gguf> [--vram GiB]  GPU memory needed and how much context fits\n"
                        "  run <model.gguf> -p <prompt>    generate text\n"
                        "  chat <model.gguf>               interactive chat, one line per turn\n"
                        "  serve <model.gguf>              Messages API server, for Claude Code and other clients of that API\n"
                        "  devices                         list Vulkan devices and the features this engine uses\n"
                        "  compare <model.gguf>            check the GPU engine against the CPU reference\n"
                        "  bench                           kernel throughput on random data (--wmma: the matrix-instruction kernels by tokens and column segments; --shapes: by matrix shape; GFX_NO_HPAD=1: input rows a whole number of pages apart)\n"
                        "  bench <model.gguf>              prompt and generation tok/s (--batch N, --kv8, --skip N: at a depth of N tokens, --profile: time per kernel, --no-wmma, --each-logits: logits after every batch, as llama-bench computes them)\n"
                        "  test-matvec <type> <model.gguf> check the matrix kernels of a weight format against the scalar decoder, on the model's own weights\n"
                        "  test-guess <model.gguf>         check guessed tokens (speculative decoding) against one token at a time\n"
                        "  test-repeat <model.gguf>        the same batch several times: the state and logits must come out bit-identical (--batch N, --tokens N, --runs K)\n"
                        "  kernels [name] [--code]         compile every kernel on the device; --code prints the machine code\n"
                        "  tokenize <model.gguf> <text|@file>  print token ids\n");
        return 2;
    } catch (const std::exception &e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
