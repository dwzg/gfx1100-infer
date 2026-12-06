// gfxi: looking at models, devices and kernels without running a model.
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

int cmd_info(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi info <model.gguf> [--tensors]\n");
        return 2;
    }
    bool show_tensors = argc > 1 && !strcmp(argv[1], "--tensors");
    GGUF g;
    g.open(argv[0]);
    printf("file          %s (%.2f GB)\n", argv[0], g.file_size / 1e9);
    printf("architecture  %s\n", g.architecture.c_str());
    printf("name          %s\n", g.get_str("general.name").c_str());
    for (const auto &[k, v] : g.meta) {
        if (k.rfind(g.architecture + ".", 0) != 0) continue;
        if (v.type == M_STR) printf("  %-48s %.*s\n", k.c_str(), (int)v.s.size(), v.s.data());
        else if (v.type == M_ARR) {
            printf("  %-48s [%" PRIu64 "]", k.c_str(), v.count);
            if (v.elem_type != M_STR)
                for (uint64_t i = 0; i < v.count && i < 32; i++) printf(" %g", v.arr_float(i));
            printf("\n");
        } else if (v.type == M_F32 || v.type == M_F64) printf("  %-48s %g\n", k.c_str(), v.f);
        else printf("  %-48s %" PRId64 "\n", k.c_str(), v.i);
    }
    std::map<std::string, std::pair<uint64_t, uint64_t>> by_type;  // name -> (bytes, elems)
    for (const auto &t : g.tensors) {
        auto &e = by_type[type_info(t.type)->name];
        e.first += t.nbytes;
        e.second += t.nelems;
    }
    printf("tensors       %zu\n", g.tensors.size());
    for (const auto &[name, e] : by_type) printf("  %-8s %8.3f GB  %8.2f M params\n", name.c_str(), e.first / 1e9, e.second / 1e6);
    for (const auto &t : g.tensors)
        if (!type_info(t.type)->decodable && t.type != T_I8 && t.type != T_I16 && t.type != T_I32 && t.type != T_I64 && t.type != T_F64) {
            printf("UNSUPPORTED weight encoding %s in tensor %s\n", type_info(t.type)->name, t.name.c_str());
            break;
        }
    if (show_tensors)
        for (const auto &t : g.tensors) {
            std::string dims;
            for (uint64_t d : t.dims) dims += (dims.empty() ? "" : " x ") + std::to_string(d);
            printf("  %-52s %-8s [%s]\n", t.name.c_str(), type_info(t.type)->name, dims.c_str());
        }
    return 0;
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
        for (const TensorInfo *t : {l.sink,         l.q_clip,       l.rel_clip,       l.rel_bias,       l.k_conv,         l.v_conv,        l.attn_conv,
                                    l.ffn_conv,     l.attn_norm,    l.q_norm,         l.k_norm,         l.v_norm,         l.k_taps,        l.v_taps,
                                    l.attn_query,   l.ffn_query,    l.ffn_norm,       l.router,         l.router_bias,    l.gate_up_scale, l.down_scale,
                                    l.msg_query,    l.ctrl_down[0], l.ctrl_down[1],   l.ctrl_down[2],   l.ctrl_down[3],   l.ctrl_gain[0],  l.ctrl_gain[1],
                                    l.ctrl_gain[2], l.ctrl_gain[3], l.ctrl_forget[0], l.ctrl_forget[1], l.ctrl_forget[2], l.ctrl_forget[3]})
            if (t) small += t->nelems * 4;
    }
    matrix(d.output);
    const uint64_t weights = native + small, kv16 = GpuModel::bytes_per_token(d, false), kv8 = GpuModel::bytes_per_token(d, true);
    const int windows = d.n_slots() - d.n_full_slots();
    auto fixed = [&](uint64_t per_token_full) {
        return (uint64_t)windows * (per_token_full / d.n_full_slots()) * (d.window + 64) + (uint64_t)d.n_slots() * d.conv_channels() * (d.n_conv - 1) * 4;
    };
    printf("model            %s (%s), %d layers in %d cache slots, %d of them with a context-length cache\n", d.name.c_str(), g.architecture.c_str(), d.n_layer,
           d.n_slots(), d.n_full_slots());
    printf("weights on GPU   %.2f GiB  (%d experts per layer, %d used per token)\n", weights / GiB, d.n_expert, d.n_expert_used);
    printf("embedding table  stays on the CPU (%.2f GiB in the file)\n", d.tok_embd->nbytes / GiB);
    printf("fixed state      %.2f GiB half precision, %.2f GiB 8-bit  (sliding-window caches of %d slots, independent of context)\n", fixed(kv16) / GiB,
           fixed(kv8) / GiB, windows);
    printf("cache per token  %.1f KiB half precision, %.1f KiB 8-bit\n", kv16 / 1024.0, kv8 / 1024.0);
    printf("budget           %.1f GiB GPU memory, %.2f GiB kept free for the desktop and driver\n", vram, reserve);
    const double base = (vram - reserve) * GiB - (double)weights - 0.35 * GiB;   // 0.35 GiB working buffers
    const double free16 = base - (double)fixed(kv16), free8 = base - (double)fixed(kv8);
    if (free8 <= 0) {
        printf("does not fit: weights alone exceed the budget by %.2f GiB\n", -free8 / GiB);
        return 1;
    }
    auto capped = [&](double f, uint64_t per) {
        long v = f > 0 ? (long)(f / per) : 0;
        return d.n_ctx_train > 0 && v > d.n_ctx_train ? (long)d.n_ctx_train : v;
    };
    printf("context that fits  %ld tokens (half-precision cache), %ld tokens (8-bit cache); the model was trained for %d\n", capped(free16, kv16),
           capped(free8, kv8), d.n_ctx_train);
    return 0;
}

// Qwen 4: every matrix of the forward pass is on the GPU except the embedding table and the
// n-gram table, which stay on the CPU (rows of both are decoded there for each token).
static int plan_qwen4(const GGUF &g, double vram, double reserve) {
    Qwen4Desc d = describe_qwen4(g);
    const double GiB = 1073741824.0;
    uint64_t weights = 0, fallback = 0, state = 0;
    auto add = [&](const TensorInfo *t) {
        if (!t) return;
        const uint64_t rows = t->nelems / t->dim(0);
        const PackFormat *pf = pack_format(t->type);
        if (t->dims.size() < 2 || rows == 1) weights += t->nelems * 4;
        else if (pf && t->dim(0) % pf->sb_cols == 0)
            weights += (t->dim(0) / pf->sb_cols) * pf->sb_words * 4 * ((t->dim(1) + 63) / 64 * 64) * (rows / t->dim(1));
        else {
            weights += t->nelems * 2;
            fallback += t->nelems * 2;
        }
    };
    auto mixer = [&](const Qwen4Mixer &m) {
        for (const TensorInfo *t : {m.norm, m.down, m.inject, m.down_inject, m.up}) add(t);
    };
    for (const Qwen4Layer &l : d.layers) {
        mixer(l.attn_mix);
        mixer(l.ffn_mix);
        for (const TensorInfo *t : {l.wq,
                                    l.wk,
                                    l.wv,
                                    l.wqkv,
                                    l.wo,
                                    l.q_norm,
                                    l.k_norm,
                                    l.idx_q,
                                    l.idx_k,
                                    l.idx_q_norm,
                                    l.idx_k_norm,
                                    l.dn_qkv,
                                    l.dn_z,
                                    l.dn_qkvz,
                                    l.conv,
                                    l.dt_bias,
                                    l.ssm_a,
                                    l.dn_beta,
                                    l.dn_alpha,
                                    l.dn_beta_alpha,
                                    l.ssm_norm,
                                    l.ssm_out,
                                    l.ple_key,
                                    l.ple_value,
                                    l.ple_norm_key,
                                    l.ple_norm_query,
                                    l.ple_norm_conv,
                                    l.ple_conv,
                                    l.router,
                                    l.gate_exps,
                                    l.up_exps,
                                    l.gate_up_exps,
                                    l.down_exps,
                                    l.shexp_gate_inp,
                                    l.shexp_gate,
                                    l.shexp_up,
                                    l.shexp_down,
                                    l.ffn_gate,
                                    l.ffn_up,
                                    l.ffn_down})
            add(t);
    }
    mixer(d.head_mix);
    add(d.output);
    for (const Qwen4Layer &l : d.layers)
        if (l.recurrent) state += 4ull * d.dn_v_heads * d.dn_head_dim * d.dn_head_dim + 4ull * d.dn_conv_dim() * (d.dn_conv - 1);
    if (d.ple_layer >= 0) state += 4ull * (d.ple_conv - 1) * d.ple_ngram * d.n_embd * d.n_stream;
    const uint64_t kv16 = GpuModel::bytes_per_token(d, false), kv8 = GpuModel::bytes_per_token(d, true);
    printf("model            %s (%s), %d layers, %d with a context-length cache (%d sparse)\n", d.name.c_str(), g.architecture.c_str(), d.n_layer,
           d.n_attn_layers(), (int)std::count_if(d.layers.begin(), d.layers.end(), [](const Qwen4Layer &l) { return !l.recurrent && l.compress > 0; }));
    printf("weights on GPU   %.2f GiB  (%d experts per layer, %d used per token; half-precision fallback %.2f)\n", weights / GiB, d.n_expert, d.n_expert_used,
           fallback / GiB);
    printf("stays on the CPU embedding table %.2f GiB, n-gram table %.2f GiB (in the file)\n", d.tok_embd->nbytes / GiB,
           d.ple_table ? d.ple_table->nbytes / GiB : 0.0);
    printf("fixed state      %.2f GiB  (linear-attention layers and the n-gram history, independent of context)\n", state / GiB);
    printf("cache per token  %.1f KiB half precision, %.1f KiB 8-bit (with the sparse attention's indexer keys)\n", kv16 / 1024.0, kv8 / 1024.0);
    printf("budget           %.1f GiB GPU memory, %.2f GiB kept free for the desktop and driver\n", vram, reserve);
    // 0.35 GiB working buffers, and what is allocated on first use (batches of 256; a guess copies the fixed state)
    const double base = (vram - reserve) * GiB - (double)weights - (double)state - 0.35 * GiB - (double)GpuModel::first_use_bytes(256, d.n_vocab, state);
    if (base <= 0) {
        printf("does not fit: weights alone exceed the budget by %.2f GiB\n", -base / GiB);
        return 1;
    }
    auto capped = [&](uint64_t per) {
        long v = (long)(base / per);
        return d.n_ctx_train > 0 && v > d.n_ctx_train ? (long)d.n_ctx_train : v;
    };
    printf("context that fits  %ld tokens (half-precision cache), %ld tokens (8-bit cache); the model was trained for %d\n", capped(kv16), capped(kv8),
           d.n_ctx_train);
    return 0;
}

int cmd_plan(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi plan <model.gguf> [--vram GiB] [--reserve GiB] [--ctx N]\n");
        return 2;
    }
    double vram = 24.0, reserve = 0.75;
    long ctx = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--vram") vram = atof(next());
        else if (a == "--reserve") reserve = atof(next());
        else if (a == "--ctx") ctx = atol(next());
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0], true);
    if (is_inkling(g)) return plan_inkling(g, vram, reserve);
    if (is_qwen4(g)) return plan_qwen4(g, vram, reserve);
    ModelDesc d = describe_model(g);
    const double GiB = 1073741824.0;
    // Weights that live on the GPU: every matrix the forward pass multiplies by, in its native layout
    // where one exists and as half precision otherwise. The embedding table stays on the CPU unless
    // it doubles as the output projection.
    uint64_t native = 0, fallback = 0, small = 0;
    std::map<std::string, uint64_t> fb_types;
    auto add = [&](const TensorInfo *t) {
        if (!t) return;
        if (t->dims.size() < 2 || t->dim(1) == 1) {
            small += t->nelems * 4;
            return;
        }
        const PackFormat *pf = pack_format(t->type);
        if (pf && t->dim(0) % pf->sb_cols == 0) native += (t->dim(0) / pf->sb_cols) * pf->sb_words * 4 * ((t->dim(1) + 63) / 64 * 64);
        else {
            fallback += t->nelems * 2;
            fb_types[type_info(t->type)->name] += t->nelems * 2;
        }
    };
    for (const LayerDesc &l : d.layers)
        for (const TensorInfo *t :
             {l.attn_norm, l.ffn_norm, l.wq,   l.wk,      l.wv,    l.wo,    l.bq,     l.bk,       l.bv,      l.bo,       l.q_norm, l.k_norm,
              l.wqkv,      l.wz,       l.conv, l.dt_bias, l.ssm_a, l.wbeta, l.walpha, l.ssm_norm, l.ssm_out, l.ffn_gate, l.ffn_up, l.ffn_down})
            add(t);
    add(d.output_norm);
    add(d.output);
    uint64_t weights = native + fallback + small, rec = d.recurrent_state_bytes();
    uint64_t kv16 = GpuModel::bytes_per_token(d, false), kv8 = GpuModel::bytes_per_token(d, true);
    printf("model            %s (%s), %d layers, %d with a context-length cache\n", d.name.c_str(), d.arch_name.c_str(), d.n_layer, d.n_attn_layers());
    printf("weights on GPU   %.2f GiB  (native layouts %.2f, half-precision fallback %.2f)\n", weights / GiB, native / GiB, fallback / GiB);
    for (auto &[n, b] : fb_types)
        if (b > 0.005 * GiB) printf("                 fallback: %s tensors take %.2f GiB as half precision\n", n.c_str(), b / GiB);
    if (d.output != d.tok_embd) printf("embedding table  stays on the CPU (%.2f GiB in the file)\n", d.tok_embd->nbytes / GiB);
    printf("fixed state      %.2f GiB  (linear-attention layers, independent of context)\n", rec / GiB);
    printf("cache per token  %.1f KiB half precision, %.1f KiB 8-bit\n", kv16 / 1024.0, kv8 / 1024.0);
    // 0.25 GiB working buffers, and what is allocated on first use (batches of 256; a guess copies the fixed state)
    double freeb = (vram - reserve) * GiB - (double)weights - (double)rec - 0.25 * GiB - (double)GpuModel::first_use_bytes(256, d.n_vocab, rec);
    printf("budget           %.1f GiB GPU memory, %.2f GiB kept free for the desktop and driver\n", vram, reserve);
    if (freeb <= 0) {
        printf("does not fit: weights alone exceed the budget by %.2f GiB\n", -freeb / GiB);
        return 1;
    }
    long max16 = (long)(freeb / kv16), max8 = (long)(freeb / kv8);
    auto capped = [&](long v) { return d.n_ctx_train > 0 && v > d.n_ctx_train ? d.n_ctx_train : v; };
    printf("context that fits  %ld tokens (half-precision cache), %ld tokens (8-bit cache); the model was trained for %d\n", capped(max16), capped(max8),
           d.n_ctx_train);
    if (d.n_ctx_train > 0 && max8 > d.n_ctx_train) printf("                   (memory alone would allow %ld / %ld; the trained limit caps it)\n", max16, max8);
    if (ctx > 0)
        printf("at %ld tokens      cache %.2f GiB half precision / %.2f GiB 8-bit -> %s\n", ctx, ctx * (double)kv16 / GiB, ctx * (double)kv8 / GiB,
               ctx <= max16  ? "fits either way"
               : ctx <= max8 ? "fits with the 8-bit cache only"
                             : "does not fit");
    // Bytes the GPU must read per generated token: all weights once, plus the cache once.
    double per_tok = (double)weights + (double)rec * 2;
    printf("memory read per token  %.2f GiB of weights and state, plus the filled cache (%.1f KiB per token of context)\n", per_tok / GiB, kv16 / 1024.0);
    for (long c : {4096L, 32768L, 131072L, 262144L})
        if (c <= max8)
            printf("  bandwidth ceiling at %6ld tokens of context: %5.1f tok/s (half-precision cache), %5.1f tok/s (8-bit), for 960 GB/s\n", c,
                   960e9 / (per_tok + (double)c * kv16), 960e9 / (per_tok + (double)c * kv8));
    return 0;
}

// Decode one tensor to raw little-endian float32 (used by the test-suite to compare decoders).
int cmd_dequant(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: gfxi dequant <model.gguf> <tensor> <out.f32> [max_elems]\n");
        return 2;
    }
    GGUF g;
    g.open(argv[0]);
    const TensorInfo *t = g.tensor(argv[1]);
    if (!t) {
        fprintf(stderr, "no tensor named %s\n", argv[1]);
        return 1;
    }
    const TypeInfo *ti = type_info(t->type);
    uint64_t n = t->nelems;
    if (argc > 3) {
        uint64_t mx = strtoull(argv[3], nullptr, 10);
        mx -= mx % ti->block_elems;
        if (mx < n) n = mx;
    }
    std::vector<float> out(n);
    if (!dequantize(t->type, t->data, out.data(), n)) {
        fprintf(stderr, "no decoder for %s\n", ti->name);
        return 1;
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f || fwrite(out.data(), 4, n, f) != n) {
        perror(argv[2]);
        return 1;
    }
    fclose(f);
    return 0;
}

// Decode raw block data of a given type id (test helper for encodings without a small test model).
int cmd_dequant_raw(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: gfxi dequant-raw <type-id> <in.bin> <out.f32>\n");
        return 2;
    }
    uint32_t type = (uint32_t)atoi(argv[0]);
    const TypeInfo *ti = type_info(type);
    if (!ti) {
        fprintf(stderr, "unknown type id\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    std::vector<uint8_t> in;
    uint8_t buf[65536];
    size_t r;
    while ((r = fread(buf, 1, sizeof buf, f)) > 0) in.insert(in.end(), buf, buf + r);
    fclose(f);
    uint64_t nb = in.size() / ti->block_bytes, n = nb * ti->block_elems;
    std::vector<float> out(n);
    if (!dequantize(type, in.data(), out.data(), n)) {
        fprintf(stderr, "no decoder for %s\n", ti->name);
        return 1;
    }
    f = fopen(argv[2], "wb");
    if (!f || fwrite(out.data(), 4, n, f) != n) {
        perror(argv[2]);
        return 1;
    }
    fclose(f);
    return 0;
}

int cmd_tokenize(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: gfxi tokenize <model.gguf> <text | @file> [--no-special]\n");
        return 2;
    }
    GGUF g;
    g.open(argv[0]);
    Tokenizer tok(g);
    bool special = !(argc > 2 && !strcmp(argv[2], "--no-special"));
    std::vector<int32_t> ids = tok.encode(read_arg_text(argv[1]), false, special);
    for (size_t i = 0; i < ids.size(); i++) printf("%s%d", i ? " " : "", ids[i]);
    printf("\n");
    return 0;
}

// Print the prompt a Messages API request turns into (for checking the chat formatting).
int cmd_render(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: gfxi render <model.gguf> <request.json> [--think] [--effort E] [--drop-thinking] [--tokens]\n");
        return 2;
    }
    RenderOptions ro;
    bool tokens = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--think") ro.thinking = true;
        else if (a == "--effort" && i + 1 < argc) ro.effort = argv[++i];
        else if (a == "--drop-thinking") ro.keep_thinking = false;
        else if (a == "--tokens") tokens = true;
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0], true);
    ChatTemplate tmpl = ChatTemplate::detect(g);
    if (!tmpl.supported) throw std::runtime_error(tmpl.problem);
    Json req = Json::parse(read_arg_text((std::string("@") + argv[1]).c_str()));
    Prompt p = render_prompt(tmpl, req, ro);
    if (!tokens) {
        std::string t = p.text();
        fwrite(t.data(), 1, t.size(), stdout);
        return 0;
    }
    Tokenizer tok(g);
    MarkedText all;
    for (const Prompt::Piece &piece : p.pieces) all.append(piece.text);
    all.append(p.reply_prefix);
    for (int32_t id : tok.encode(all.s, false, true, &all.literal)) printf("%d\n", id);
    return 0;
}

// Feed text to the reply parser in pieces of the given size and print the events (for tests).
int cmd_parse_reply(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: gfxi parse-reply <model.gguf> <request.json> <reply.txt> [--chunk N] [--reasoning] [--cut]\n");
        return 2;
    }
    size_t chunk = 7;
    bool reasoning = false, cut = false;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--chunk" && i + 1 < argc) chunk = (size_t)atoi(argv[++i]);
        else if (a == "--reasoning") reasoning = true;
        else if (a == "--cut") cut = true;
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0], true);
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
    printf("%s\n", Json::object()
                       .set("events", list)
                       .set("blocks", parser.blocks())
                       .set("stopped", parser.stopped())
                       .set("body", render_assistant_body(tmpl, parser.blocks(), true).s)
                       .dump()
                       .c_str());
    return 0;
}

int cmd_devices(int, char **) {
    auto names = Device::list_devices();
    if (names.empty()) {
        printf("no Vulkan devices found\n");
        return 1;
    }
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

// Build every kernel on the selected device and report what the driver compiled it to.
int cmd_kernels(int argc, char **argv) {
    std::string only, device;
    bool code = false;
    uint32_t subgroup = 0;
    std::vector<uint32_t> spec;
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--code") code = true;
        else if (a == "--wave") subgroup = (uint32_t)atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--spec") {
            for (char *t = strtok((char *)next(), ","); t; t = strtok(nullptr, ",")) spec.push_back((uint32_t)atoi(t));
        } else only = a;
    }
    Device dev(device);
    printf("device %s (driver %s)\n", dev.caps().name.c_str(), dev.caps().driver.c_str());
    int failed = 0;
    for (const ShaderBlob &b : all_shaders()) {
        if (!only.empty() && only != b.name) continue;
        if (!strncmp(b.name, "wmma_", 5) && !dev.caps().coop_matrix) {
            printf("== %s: skipped (the device has no cooperative-matrix support)\n", b.name);
            continue;
        }
        // Kernels whose workgroup size is a specialization constant need one to compile.
        std::vector<uint32_t> sp = spec;
        if (sp.empty() && (!strcmp(b.name, "attn_prep") || !strncmp(b.name, "dn_", 3))) sp = {128};
        try {
            std::string info = dev.describe_pipeline(b.name, sp, subgroup, code);
            dev.pipeline(b.name, sp, subgroup);
            printf("== %s: ok\n%s", b.name, info.c_str());
        } catch (const std::exception &e) {
            printf("== %s: FAILED: %s\n", b.name, e.what());
            failed++;
        }
    }
    return failed ? 1 : 0;
}

// The environment switches (core/env.h), and the GFX_* variables that are set.
int cmd_switches(int, char **) {
    for (int e = 0; e < (int)Env::count_; e++) {
        const EnvSwitch &s = env_switch((Env)e);
        const char *v = env((Env)e);
        printf("%-22s %-9s %s%s%s%s\n", s.name, s.kind, s.doc, v ? "  [set: " : "", v ? v : "", v ? "]" : "");
    }
    return 0;
}
