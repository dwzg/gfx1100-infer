// gfxi: speed measurements.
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

// Device benchmark: achievable memory bandwidth, the throughput of each quantised matvec kernel
// relative to it, and the fixed cost of a dispatch. With a model: tokens per second.
int cmd_bench(int argc, char **argv) {
    std::string device, model, text;
    uint64_t mib = 2048;
    uint32_t wave = 0;
    int n_tokens = 512, batch = GpuModel::k_default_batch, n_ctx_opt = 0, skip = 0;
    bool deep = false;
    bool blocks = false;
    bool kv8 = false, no_wmma = false, profile = false, wmma_sweep = false, shapes = false, each_logits = false;
    int guess = 0;
    bool mtp = false, timeline = false;
    std::string draft_file;
    int top = -1;
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--device") device = next();
        else if (a == "--mib") mib = strtoull(next(), nullptr, 10);
        else if (a == "--wave") wave = (uint32_t)atoi(next());
        else if (a == "-n") n_tokens = atoi(next());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--no-wmma") no_wmma = true;
        else if (a == "--tile") setenv("GFX_TILE", next(), 1);   // tokens per workgroup in the batched kernels: 2 or 4
        else if (a == "--profile") profile = true;
        else if (a == "--timeline") profile = timeline = true;   // the same table from the device's clock inside one submission
        else if (a == "--wmma") wmma_sweep = true;
        else if (a == "--shapes") shapes = true;
        else if (a == "--each-logits") each_logits = true;
        else if (a == "--guess" && i + 1 < argc) guess = atoi(argv[++i]);   // the time of a guess of N tokens (eval_guess), all right and wrong from the second
        else if (a == "--mtp") mtp = true;   // Qwen 4: with the model's prediction block loaded, which every pass then runs too
        else if (a == "--draft") draft_file = next();   // Muse Glimmer: with a DFlash2 drafter, which every pass then feeds
        else if (a == "--blocks") blocks = true;   // Qwen 4: how far the queries of the last batch agree on the blocks they attend to
        else if (a == "--ctx") n_ctx_opt = atoi(next());
        else if (a == "--skip") skip = atoi(next());
        // The K blocks of 64 logits a sampler with K candidates reads go to the host (GpuModel::top_blocks). Default: 1, what
        // `gfxi run` asks for, where the engine can; 0: all the logits.
        else if (a == "--top" && i + 1 < argc) top = atoi(argv[++i]);
        else if (a == "--deep") deep = true;   // generation in the context the prompt left (with --text: a real one), not in an empty one
        else if (a == "--text") text = read_arg_text((std::string("@") + next()).c_str());   // tokens of this file instead of the arbitrary ones
        else model = a;
    }
    Device dev(device);
    const DeviceCaps &c = dev.caps();
    printf("device %s (driver %s), kernels built for wave size %s\n", c.name.c_str(), c.driver.c_str(), wave ? std::to_string(wave).c_str() : "default");
    if (!model.empty()) {
        GGUF g, draft_g;
        g.open(model);
        if (!draft_file.empty()) draft_g.open(draft_file);
        int n_ctx = n_ctx_opt > 0 ? n_ctx_opt : skip + 4 * n_tokens + 2 * batch + 64;
        auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<GpuModel> engine = make_engine(dev, g, n_ctx, kv8, 0.25, batch, !no_wmma, mtp, draft_file.empty() ? nullptr : &draft_g);
        GpuModel &gpu = *engine;
        if (top > gpu.top_max()) throw std::runtime_error("--top: this model's passes send at most " + std::to_string(gpu.top_max()) + " blocks of logits");
        gpu.top_blocks(top < 0 ? std::min(1, gpu.top_max()) : top);
        printf("%s: loaded in %.1f s, weights %.2f GiB, %zu dispatches and %zu sync points per token\n", g.get_str("general.name").c_str(), seconds_since(t0),
               gpu.weight_bytes() / 1073741824.0, gpu.dispatches_per_token(), gpu.barriers_per_token());
        if (dev.caps().coop_matrix)
            printf("matrix-instruction kernels verified for: %s\n", gpu.wmma_report().empty() ? "(disabled)" : gpu.wmma_report().c_str());
        std::vector<int32_t> toks(n_tokens);
        for (int i = 0; i < n_tokens; i++) toks[i] = (int32_t)((1000003ull * (i + 1)) % (uint64_t)gpu.logits().size());
        if (!text.empty()) {
            // Text matters for a mixture of experts: its tokens share experts, arbitrary ones do not.
            const std::vector<int32_t> ids = Tokenizer(g).encode(text, true, true);
            if (ids.empty()) throw std::runtime_error("--text: no tokens");
            for (int i = 0; i < n_tokens; i++) toks[i] = ids[i % ids.size()];
        }
        // Prompt speed: whole batches.
        int np = std::max(1, n_tokens / gpu.batch()) * gpu.batch();
        if (np <= n_tokens && gpu.batch() > 1) {
            gpu.set_logits_every_batch(each_logits);
            gpu.eval_view(toks.data(), gpu.batch());
            gpu.reset();   // warm-up: builds the batch program
            if (skip > 0) gpu.skip_to(skip);
            t0 = std::chrono::steady_clock::now();
            if (blocks) gpu.trace_experts(true);
            gpu.eval_view(toks.data(), np);
            double dt = seconds_since(t0);
            printf("prompt speed:     %.1f tok/s  (%d tokens in batches of %d%s)\n", np / dt, np, gpu.batch(),
                   skip > 0 ? (", " + std::to_string(skip) + " tokens deep, where batches may be cut shorter").c_str() : "");
            if (blocks) {
                // The last batch: per sparse layer, the blocks a query chose, those any query of a tile of 16
                // chose, those any query of the batch chose, and the groups of 8 blocks a tile touches.
                const int nb = gpu.batch();
                std::vector<std::vector<std::vector<int>>> of(nb);
                for (int i = 0; i < nb; i++) of[i] = gpu.blocks_of(i);
                uint64_t sum = 1469598103934665603ull;   // of every query's choice in every layer: the same for another way of choosing
                for (int i = 0; i < nb; i++)
                    for (const auto &layer : of[i]) {
                        sum = (sum ^ layer.size()) * 1099511628211ull;
                        for (int b : layer) sum = (sum ^ (uint64_t)b) * 1099511628211ull;
                    }
                printf("blocks chosen in the last batch (%d queries ending at position %d; checksum %016llx):\n", nb, np, (unsigned long long)sum);
                for (size_t il = 0; il < of[0].size(); il++) {
                    if (of[nb - 1][il].empty()) continue;
                    double per_q = 0, per_tile = 0, groups = 0;
                    int tiles = 0;
                    std::vector<char> all;
                    for (int t0 = 0; t0 < nb; t0 += 16, tiles++) {
                        std::vector<char> u;
                        for (int i = t0; i < std::min(nb, t0 + 16); i++) {
                            per_q += of[i][il].size();
                            for (int b : of[i][il]) {
                                if ((size_t)b >= u.size()) u.resize(b + 1, 0);
                                u[b] = 1;
                            }
                        }
                        if (u.size() > all.size()) all.resize(u.size(), 0);
                        for (size_t b = 0; b < u.size(); b++) {
                            per_tile += u[b];
                            all[b] |= u[b];
                        }
                        for (size_t b = 0; b < u.size(); b += 8) {
                            bool any = false;
                            for (size_t j = b; j < std::min(u.size(), b + 8); j++) any |= u[j] != 0;
                            groups += any;
                        }
                    }
                    size_t n_all = 0;
                    for (char c : all) n_all += c;
                    printf("  layer %2zu: %.0f per query, %.0f per tile of 16 queries (%.0f groups of 8 blocks), %zu in the batch, of %zu blocks\n", il,
                           per_q / nb, per_tile / tiles, groups / tiles, n_all, all.size());
                    // where in the context the choices fall: by fifths, oldest first, and the newest 4,096 positions
                    double fifth[5] = {0, 0, 0, 0, 0}, recent = 0, first[3] = {0, 0, 0}, total = 0;
                    for (int i = 0; i < nb; i++)
                        for (int b : of[i][il]) {
                            const double at = std::min(1.0, (4.0 * b + 2) / std::max(1, np));
                            fifth[std::min(4, (int)(at * 5))]++;
                            recent += 4 * b + 4096 >= np;
                            for (int k = 0; k < 3; k++) first[k] += 4 * b < (4096 << (2 * k));
                            total++;
                        }
                    if (total > 0)
                        printf("            by fifths of the context, oldest first: %.0f %.0f %.0f %.0f %.0f %%; in the newest 4,096 positions %.0f %%, in the "
                               "oldest 4,096 / 16,384 / 65,536 %.0f / %.0f / %.0f %%\n",
                               100 * fifth[0] / total, 100 * fifth[1] / total, 100 * fifth[2] / total, 100 * fifth[3] / total, 100 * fifth[4] / total,
                               100 * recent / total, 100 * first[0] / total, 100 * first[1] / total, 100 * first[2] / total);
                }
            }
            if (!deep) gpu.reset();
        }
        // Generation speed: one token per submission.
        int ng = std::min(n_tokens, 34);
        if (skip > 0) gpu.skip_to(skip);
        for (int i = 0; i < 8; i++) gpu.eval_view(toks.data() + i % 2, 1);   // warm-up; the card also needs a moment to raise its clocks
        t0 = std::chrono::steady_clock::now();
        for (int i = 2; i < ng; i++) gpu.eval_view(toks.data() + i, 1);
        double dt = seconds_since(t0) / (ng - 2);
        // A mixture of experts reads a few of its experts per token, so its weights' size says nothing about the memory's rate.
        if (is_inkling(g) || is_qwen4(g)) printf("generation speed: %.2f ms per token = %.1f tok/s\n", dt * 1e3, 1.0 / dt);
        else
            printf("generation speed: %.2f ms per token = %.1f tok/s  (reads %.2f GiB per token -> %.0f GB/s effective)\n", dt * 1e3, 1.0 / dt,
                   gpu.weight_bytes() / 1073741824.0, gpu.weight_bytes() / dt / 1e9);
        if (guess > 1 && guess <= gpu.guess_max() && (int)toks.size() > guess + 1) {
            std::vector<int32_t> out;
            const int32_t nv = (int32_t)gpu.logits().size();
            for (int wrong = 0; wrong < 2; wrong++) {
                const int rounds = 24;
                double sum = 0;
                for (int r = -4; r < rounds; r++) {
                    const int j = (r + 4) % ((int)toks.size() - guess - 1);
                    int k = 0;
                    auto t1 = std::chrono::steady_clock::now();
                    const int kept = gpu.eval_guess(&toks[j], guess, [&](const LogitView &) { return wrong ? (toks[j + 1] + 1) % nv : toks[j + ++k]; }, out);
                    if (r >= 0) sum += seconds_since(t1);
                    if (kept != (wrong ? 1 : guess)) throw std::runtime_error("the guess kept " + std::to_string(kept) + " tokens");
                }
                printf("a guess of %d tokens, %s: %.2f ms\n", guess, wrong ? "wrong from the second" : "all right", sum / rounds * 1e3);
            }
        }
        if (gpu.has_draft()) {
            // The prediction block's guess for the token after the next, as generation asks for it:
            // one small pass, and the largest of its logits.
            const int rounds = 64;
            for (int whole = 0; whole < 2; whole++) {
                double sum = 0;
                for (int r = -8; r < rounds; r++) {
                    auto t1 = std::chrono::steady_clock::now();
                    const int32_t tk = toks[(r + 8) % (int)toks.size()];
                    volatile int32_t best = whole ? argmax(gpu.draft(tk), (int)gpu.logits().size()) : gpu.draft_top(tk);
                    (void)best;
                    if (r >= 0) sum += seconds_since(t1);
                }
                printf("the block's guess%s: %.2f ms\n", whole ? ", from the whole projection" : "", sum / rounds * 1e3);
            }
        }
        if (gpu.has_drafter()) {
            for (int brief = 0; brief < 2; brief++) {
                const int rounds = 64;
                double sum = 0;
                for (int r = -8; r < rounds; r++) {
                    auto t1 = std::chrono::steady_clock::now();
                    (void)gpu.draft_lattice(toks[(r + 8) % (int)toks.size()], brief);
                    const double a = seconds_since(t1);
                    if (r >= 0) sum += a;
                }
                printf("a drafter's %s block: %.2f ms\n", brief ? "short" : "whole", sum / rounds * 1e3);
            }
        }
        if (profile) {
            // Every dispatch as its own submission, timed until it has finished.
            auto run_profile = [&](const char *what, int n_eval, int n_each, bool draft = false) {
                dev.set_profile(!timeline);
                dev.set_timeline(timeline);
                gpu.clear_programs();
                dev.profile_clear();
                auto one = [&](int i) {
                    if (draft) (void)gpu.draft_lattice(toks[i]);
                    else gpu.eval_view(toks.data() + i * n_each % std::max(1, n_tokens - n_each), n_each);
                };
                one(0);
                dev.profile_clear();
                for (int i = 0; i < n_eval; i++) one(i);
                dev.set_profile(false);
                dev.set_timeline(false);
                gpu.clear_programs();
                const double ovh = timeline ? 0 : dev.profile_overhead();
                double total = 0, total_net = 0;
                for (auto &e : dev.profile()) {
                    total += e.seconds;
                    total_net += e.seconds - e.count * ovh;
                }
                printf("\nprofile, %s: %.2f ms per pass in %s separate submissions (%.1f us each when empty); net of that %.2f ms\n", what,
                       total / n_eval * 1e3, timeline ? "one submission, by the device's clock; not" : "its dispatches as", ovh * 1e6,
                       total_net / n_eval * 1e3);
                printf("  %-34s %7s %10s %10s %7s\n", "step", "calls", "ms/pass", "net ms", "share");
                for (auto &e : dev.profile()) {
                    const double net = (e.seconds - e.count * ovh) / n_eval * 1e3;
                    printf("  %-34s %7.0f %10.3f %10.3f %6.1f%%\n", e.name.c_str(), (double)e.count / n_eval, e.seconds / n_eval * 1e3, net,
                           100.0 * net * n_eval / 1e3 / total_net);
                }
            };
            run_profile("generation (one token)", 8, 1);
            if (gpu.has_drafter()) run_profile("a drafter's block", 8, 1, true);
            if (gpu.batch() > 1 && gpu.batch() <= n_tokens) {
                gpu.reset();
                if (skip > 0) gpu.skip_to(skip);
                run_profile(("prompt (batch of " + std::to_string(gpu.batch()) + ")").c_str(), 2, gpu.batch());
            }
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
        do {
            p.run();
            n++;
        } while (seconds_since(t0) < 0.5);
        return seconds_since(t0) / n;
    };
    const uint64_t limit = std::min<uint64_t>(c.max_storage_range, mib << 20);
    const uint32_t stride = 16384;
    Buffer y = dev.alloc(128ull << 20), dummy = dev.alloc(256);
    dev.fill_zero(dummy);
    dev.fill_zero(y);
    // 1. dispatch + sync overhead
    {
        Buffer xs = dev.alloc(256), x = dev.alloc(4096);
        dev.fill_zero(x);
        Program p(dev);
        uint32_t nb = 16;
        const int reps = 2000;
        for (int i = 0; i < reps; i++) p.dispatch(dev.pipeline("blocksum"), {R(x), W(xs)}, &nb, sizeof nb, 1);   // each rewrites xs -> one sync point each
        printf("dispatch + sync point: %.2f us each;  an empty submission: %.1f us\n", time_program(p) / reps * 1e6, dev.profile_overhead() * 1e6);
    }
    // 2. bandwidth roofline
    uint32_t planes = (uint32_t)(limit / (stride * 4ull));
    uint64_t bytes = (uint64_t)planes * stride * 4;
    Buffer big = dev.alloc(bytes);
    {
        std::vector<uint32_t> rnd(1 << 22);
        uint32_t s = 99;
        for (uint64_t off = 0; off < bytes; off += rnd.size() * 4) {
            for (auto &v : rnd) {
                s = s * 1664525u + 1013904223u;
                v = s;
            }
            dev.upload(big.sub(off, std::min<uint64_t>(rnd.size() * 4, bytes - off)), rnd.data(), std::min<uint64_t>(rnd.size() * 4, bytes - off));
        }
    }
    double roof = 0;
    {
        struct {
            uint32_t n_planes, stride;
        } pc{planes, stride};
        Program p(dev);
        for (int i = 0; i < 4; i++) p.dispatch(dev.pipeline("memread", {}, wave), {R(big), W(y)}, &pc, sizeof pc, stride / 64);
        roof = bytes * 4.0 / time_program(p) / 1e9;
        printf("memory read, one wave per 64 rows, 4 loads in flight each: %.0f GB/s  (%llu MiB, %u rows)\n", roof, (unsigned long long)(bytes >> 20), stride);
    }
    // 2b. the matrix instruction on its own: registers only, every unit busy
    if (c.coop_matrix && !no_wmma) {
        std::vector<uint16_t> hv(1024);
        {
            uint32_t s = 5;
            for (auto &v : hv) {
                s = s * 1664525u + 1013904223u;
                v = fp32_to_fp16(((s >> 8) & 0xFFFF) / 32768.0f - 1.0f);
            }
        }
        Buffer bh = dev.alloc(hv.size() * 2);
        dev.upload(bh, hv.data(), hv.size() * 2);
        printf("matrix instruction alone (16x16x16 tiles in registers), 10^12 multiply-adds per second:");
        for (uint32_t waves : {192u, 384u, 1536u, 6144u})
            for (uint32_t n_acc : {2u, 16u}) {
                if (waves != 1536u && n_acc != 16u) continue;
                const uint32_t iters = 262144 / n_acc * 192 / waves * 4;
                struct {
                    uint32_t iters, n_acc;
                } pk{iters, n_acc};
                Program p(dev);
                p.dispatch(dev.pipeline("wmma_peak", {}, 32), {R(bh), W(y)}, &pk, sizeof pk, waves);
                printf("  %u waves x %u accumulators: %.1f", waves, n_acc, (double)waves * iters * n_acc * 4096.0 / time_program(p) / 1e12);
            }
        printf("\n");
    }
    // 3. the matrix kernels, on matrices of the shapes a large model has
    const uint32_t NT = 32, max_cols = 17408, NT_MAX = 256;
    std::vector<float> xv((size_t)NT_MAX * max_cols), xsv(xv.size() / 16);
    std::vector<uint16_t> xhv(xv.size());
    {
        uint32_t s = 7;
        for (auto &v : xv) {
            s = s * 1664525u + 1013904223u;
            v = ((s >> 8) & 0xFFFF) / 32768.0f - 1.0f;
        }
    }
    for (size_t i = 0; i < xsv.size(); i++) {
        float t = 0;
        for (int k = 0; k < 16; k++) t += xv[16 * i + k];
        xsv[i] = t;
    }
    for (size_t i = 0; i < xv.size(); i++) xhv[i] = fp32_to_fp16(xv[i]);
    Buffer x = dev.alloc(xv.size() * 4), xs = dev.alloc(xsv.size() * 4), xh = dev.alloc(xhv.size() * 2 + 2ull * GpuModel::k_hpad * NT_MAX + 4);
    dev.upload(x, xv.data(), xv.size() * 4);
    dev.upload(xs, xsv.data(), xsv.size() * 4);
    dev.upload(xh, xhv.data(), xhv.size() * 2);
    struct Shape {
        uint32_t rows, cols;
    };
    const Shape wide{34816, 5120}, tall{5120, 17408};
    printf("\nmatrix kernels; one token: GB/s of weights read. %u tokens: 10^12 multiply-adds per second (27B model: tok/s = that * 36.6)\n", NT);
    printf("  %-7s | %11s %11s | %11s %11s %11s\n", "format", "1 tok 34816", "1 tok 5120", "32 tok, t=4", "32 tok, t=2", "128 tok, mat");
    printf("  %-7s | %11s %11s | %11s %11s %11s\n", "", "x5120", "x17408", "5120x17408", "5120x17408", "5120x17408");
    for (uint32_t type : {(uint32_t)T_Q4_K, (uint32_t)T_Q5_K, (uint32_t)T_Q6_K, (uint32_t)T_IQ4_XS, (uint32_t)T_Q8_0, (uint32_t)T_Q3_K, (uint32_t)T_IQ4_NL,
                          (uint32_t)T_NVFP4, (uint32_t)T_MXFP4}) {
        const PackFormat *pf = pack_format(type);
        std::string base = pf->kernel + 6;
        auto one = [&](Shape sh, uint32_t segs = 1) {
            uint32_t n_sb = sh.cols / pf->sb_cols, st = (sh.rows + 63) / 64 * 64;
            uint64_t used = (uint64_t)n_sb * pf->sb_words * st * 4;
            if (used > bytes) return 0.0;
            const uint32_t seg_sb = segs > 1 ? (n_sb + segs - 1) / segs : 0;
            if (seg_sb) segs = (n_sb + seg_sb - 1) / seg_sb;
            struct {
                uint32_t n_sb, stride, n_rows, row0, flags;
                float p0, p1;
                uint32_t seg_sb, y_stride;
            } pc{n_sb, st, sh.rows, 0, 0, 0, 0, seg_sb, st};
            // A different part of the buffer each time, more than the card's 96 MB cache apart:
            // in a model no weight is read twice within a token.
            const uint64_t step = (used + 255) / 256 * 256;
            const int reps = (int)std::min<uint64_t>(bytes / step, 16);
            Program p(dev);
            for (int i = 0; i < reps; i++)
                p.dispatch(dev.pipeline(pf->kernel, {}, wave), {R(big.sub(i * step, used)), R(x), R(xs), W(y), R(dummy)}, &pc, sizeof pc, st / 64, segs);
            return used * (double)reps / time_program(p) / 1e9;
        };
        // `wg`: rows per workgroup; `tile`: tokens per workgroup; `segs`: column segments (matrix-instruction kernels)
        auto many = [&](const std::string &kernel, Shape sh, uint32_t nt, uint32_t tile, bool half, uint32_t wg = 64, uint32_t sub = 0, uint32_t segs = 1,
                        uint32_t flags = 0) {
            uint32_t n_sb = sh.cols / pf->sb_cols, st = (sh.rows + 63) / 64 * 64;
            const uint32_t xst = sh.cols + (half && !env(Env::NO_HPAD) ? GpuModel::k_hpad : 0u);   // token rows of the input as the engine lays them out
            uint64_t used = (uint64_t)n_sb * pf->sb_words * st * 4;
            if (used > bytes) return 0.0;
            const uint32_t n_ch = sh.cols / 64, seg_ch = segs > 1 ? (n_ch + segs - 1) / segs : 0;
            if (seg_ch) segs = (n_ch + seg_ch - 1) / seg_ch;
            struct {
                uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch, seg_stride;
            } pc{n_sb, st, sh.rows, 0, flags, nt, xst, sh.cols / 16, sh.rows, seg_ch, nt * sh.rows};
            const uint64_t step = (used + 255) / 256 * 256;
            const int reps = (int)std::min<uint64_t>(bytes / step, 8);
            Program p(dev);
            for (int i = 0; i < reps; i++)
                p.dispatch(dev.pipeline(kernel, {}, sub ? sub : wave), {R(big.sub(i * step, used)), R(half ? xh : x), R(xs), W(y), R(dummy)}, &pc, sizeof pc,
                           (sh.rows + wg - 1) / wg, (nt + tile - 1) / tile, segs);
            return (double)sh.rows * sh.cols * nt * reps / time_program(p) / 1e12;
        };
        if (shapes) {
            // shapes of a 27B model's matrices by tokens and column segments: 10^12 multiply-adds per second
            if (type != (uint32_t)T_Q5_K) continue;
            const uint32_t G = GpuModel::k_wmma_group;
            for (Shape sh : {Shape{5120, 6144}, Shape{5120, 17408}, Shape{10240, 5120}, Shape{6144, 5120}, Shape{34816, 5120}})
                for (uint32_t nt : {128u, 256u}) {
                    printf("  %5u rows x %5u cols, %3u tok, segments:", sh.rows, sh.cols, nt);
                    for (uint32_t sg : {1u, 2u, 4u, 8u, 16u})
                        if ((uint64_t)sg * nt * sh.rows * 4 <= (128ull << 20)) printf("  %2u: %5.1f", sg, many("wmma" + base, sh, nt, G, true, 32, 32, sg));
                    printf("\n");
                    fflush(stdout);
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
            printf("  | ms per pass: all %.2f, decode only %.2f, multiply only %.2f; 16 tok: all %.2f, decode only %.2f\n",
                   macs / many("wmma" + base, wide, G, G, true, 32, 32), macs / many("wmma" + base, wide, G, G, true, 32, 32, 1, 32),
                   macs / many("wmma" + base, wide, G, G, true, 32, 32, 1, 16), macs / 8 / many("wmma" + base, wide, 16, G, true, 32, 32),
                   macs / 8 / many("wmma" + base, wide, 16, G, true, 32, 32, 1, 32));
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
