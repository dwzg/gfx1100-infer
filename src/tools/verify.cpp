// gfxi: the engine against its CPU reference and against itself.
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

#include <unistd.h>

#include "core/env.h"
#include "core/chat.h"
#include "core/gguf.h"
#include "core/inkling.h"
#include "core/lookup.h"
#include "core/model.h"
#include "core/quant.h"
#include "core/threads.h"
#include "core/nemochonk.h"
#include "core/qwen4.h"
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

// Run the GPU engine and the CPU reference on the same tokens and report how closely they agree.
int cmd_compare(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi compare <model.gguf> [-p prompt] [-n extra tokens] [--device name] [--tol T] [--kv8] [--skip N] [--batch N] "
                        "[--all-experts] [--follow [--guess]] [--limit N] [--ctx N] [--mmproj vision.gguf --image FILE ...]\n");
        return 2;
    }
    std::string prompt = "The quick brown fox jumps over the lazy dog. In 1969, humans first", device;
    int n_extra = 8;
    double tol = 0.05;
    bool fp16 = false, kv8 = false, all_experts = false, follow = false, guess = false;
    int skip = 0, limit = 0, ctx = 0, batch = GpuModel::k_default_batch;
    std::string mmproj;
    std::vector<std::string> images;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "-p") prompt = read_arg_text(next());
        else if (a == "-n") n_extra = atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--tol") tol = atof(next());
        else if (a == "--fp16") fp16 = true;
        else if (a == "--kv8") kv8 = true;
        else if (a == "--skip") skip = atoi(next());   // start at this position, over an all-zero cache
        else if (a == "--limit") limit = atoi(next());   // only the first N tokens of the prompt
        else if (a == "--ctx") ctx = atoi(next());       // a context of at least N positions (buffers and sub-batches as in a longer run)
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--all-experts") all_experts = true;   // Inkling: upload every expert, not only those the reference picked
        else if (a == "--follow") follow = true;             // Inkling, Qwen 4: the reference takes the experts the device chose
        else if (a == "--guess") guess = true;               // with --follow: the prompt goes in as guesses (eval_guess), every other one wrong somewhere
        else if (a == "--mmproj") mmproj = next();            // Qwen 4: images, encoded on the CPU for both
        else if (a == "--image") images.push_back(next());
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0]);
    if (is_inkling(g)) {
        // The reference runs first: it also tells which experts the test needs on the device, so
        // that a machine without room for all of them (they stay unwritten) can run the test.
        InklingDesc idesc = describe_inkling(g);
        Tokenizer tok(g);
        std::vector<int32_t> ids = tok.encode(prompt, false, true);
        if (limit > 0 && ids.size() > (size_t)limit) ids.resize(limit);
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
            printf("device %s, model %s, %s cache, %zu prompt tokens + %d generated from position %d; the reference follows the device's choice of experts\n",
                   dev.caps().name.c_str(), idesc.name.c_str(), kv8 ? "8-bit" : "half-precision", ids.size(), n_extra, skip);
            double worst = 0;
            int mismatches = 0, steps = 0;
            std::vector<float> lg, r;
            auto judge = [&](size_t step) {
                double num = 0, den = 0, maxd = 0;
                for (size_t i = 0; i < r.size(); i++) {
                    double d = (double)lg[i] - r[i];
                    num += d * d;
                    den += (double)r[i] * r[i];
                    maxd = std::max(maxd, std::fabs(d));
                }
                int32_t ar = (int32_t)(std::max_element(r.begin(), r.end()) - r.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                double rel = std::sqrt(num / std::max(den, 1e-30));
                printf("  step %2zu: relative error %.2e, max abs diff %.4f, top token %s (%s)\n", step, rel, maxd, ar == ag ? "same" : "DIFFERENT",
                       tok.piece(ar).c_str());
                worst = std::max(worst, rel);
                mismatches += ar != ag;
                steps++;
            };
            const int bsz = std::max(1, std::min(batch, gpu.batch()));
            if (guess) {
                // The prompt as guesses of 2 tokens up to as many as the engine takes; every other
                // one has a wrong token somewhere, is cut there and taken back. Judged after each.
                if (gpu.guess_max() < 2) throw std::runtime_error("this engine takes no guesses");
                const int32_t nv = (int32_t)gpu.logits().size();
                for (size_t done = 0, k = 0; done < ids.size(); k++) {
                    const int n = (int)std::min<size_t>(2 + k % (gpu.guess_max() - 1), ids.size() - done),
                              bad = k % 2 ? 1 + (int)(k / 2) % std::max(1, n - 1) : n;
                    std::vector<int32_t> group(ids.begin() + done, ids.begin() + done + n), out;
                    if (bad < n) group[bad] = (group[bad] + 1) % nv;
                    size_t at = done;
                    const int kept = gpu.eval_guess(
                        group.data(), n,
                        [&](const LogitView &) {
                            ++at;
                            return at < ids.size() ? ids[at] : (int32_t)-1;
                        },
                        out);
                    if (kept != std::min(bad, n)) {
                        printf("FAIL: a guess of %d tokens wrong at %d kept %d\n", n, bad, kept);
                        return 1;
                    }
                    lg = gpu.logits();
                    for (int i = 0; i < kept; i++) {
                        ref.force_experts(gpu.experts_of(i));
                        r = ref.eval(&ids[done + i], 1);
                    }
                    done += kept;
                    judge(k);
                }
            } else {
                for (size_t done = 0; done < ids.size();) {
                    const int take = (int)std::min<size_t>(bsz, ids.size() - done);
                    lg = gpu.eval(ids.data() + done, take);
                    for (int i = 0; i < take; i++) {
                        ref.force_experts(gpu.experts_of(i));
                        r = ref.eval(&ids[done + i], 1);
                    }
                    done += take;
                }
                judge(0);
            }
            for (int i = 0; i < n_extra; i++) {
                int32_t t = (int32_t)(std::max_element(r.begin(), r.end()) - r.begin());
                lg = gpu.eval(&t, 1);
                ref.force_experts(gpu.experts_of(0));
                r = ref.eval(&t, 1);
                judge((size_t)i + 1);
            }
            bool ok = worst <= tol && mismatches == 0;
            printf("%s: worst relative error %.2e (tolerance %.2e), %d top-token mismatches in %d steps\n", ok ? "PASS" : "FAIL", worst, tol, mismatches,
                   steps);
            return ok ? 0 : 1;
        }
        std::vector<std::vector<float>> want;
        std::vector<int32_t> extra;
        std::vector<std::vector<bool>> used(idesc.n_layer, std::vector<bool>(idesc.n_expert, false));
        auto note = [&] {
            for (int sl = 0; sl < idesc.n_slots(); sl++)
                for (int e : ref.last_experts()[sl]) used[idesc.slot_layer(sl)][e] = true;
        };
        std::vector<std::pair<float, int>> gaps;   // per step: the narrowest expert choice of the reference
        for (size_t i = 0; i < ids.size(); i++) {
            const std::vector<float> &l = ref.eval(&ids[i], 1);
            note();
            if (i + 1 == ids.size()) want.push_back(l);
        }
        {
            int sl;
            float gp = ref.take_closest_gap(&sl);
            gaps.push_back({gp, sl});
        }
        for (int i = 0; i < n_extra; i++) {
            int32_t t = (int32_t)(std::max_element(want.back().begin(), want.back().end()) - want.back().begin());
            extra.push_back(t);
            want.push_back(ref.eval(&t, 1));
            note();
            int sl;
            float gp = ref.take_closest_gap(&sl);
            gaps.push_back({gp, sl});
        }
        {
            float g0 = 1e30f;
            for (auto &gp : gaps) g0 = std::min(g0, gp.first);
            printf("narrowest expert choice of the reference: a margin of %.2e in the routing score (per step:", g0);
            for (auto &gp : gaps) printf(" %.1e@%d", gp.first, gp.second);
            printf(")\n");
        }
        size_t n_used = 0;
        for (auto &l : used)
            for (bool b : l) n_used += b;
        Device dev(device);
        printf("reference done; %zu of %d expert slots are needed on the device\n", n_used, idesc.n_layer * idesc.n_expert);
        GpuModel gpu(dev, g, idesc, n_ctx, kv8, 256ull << 20, batch, true, [&](int layer, int e) { return all_experts || used[layer][e]; });
        if (skip > 0) gpu.skip_to(skip);
        printf("device %s, model %s, weights on device %.2f GiB (allocated), %s cache, %zu prompt tokens + %d generated from position %d, %zu dispatches and "
               "%zu sync points per token\n",
               dev.caps().name.c_str(), idesc.name.c_str(), gpu.weight_bytes() / 1073741824.0, kv8 ? "8-bit" : "half-precision", ids.size(), n_extra, skip,
               gpu.dispatches_per_token(), gpu.barriers_per_token());
        double worst = 0;
        int mismatches = 0;
        for (size_t step = 0; step < want.size(); step++) {
            const std::vector<float> &lg = step == 0 ? gpu.eval(ids.data(), (int)ids.size()) : gpu.eval(&extra[step - 1], 1);
            const std::vector<float> &r = want[step];
            double num = 0, den = 0, maxd = 0;
            for (size_t i = 0; i < r.size(); i++) {
                double d = (double)lg[i] - r[i];
                num += d * d;
                den += (double)r[i] * r[i];
                maxd = std::max(maxd, std::fabs(d));
            }
            int32_t ar = (int32_t)(std::max_element(r.begin(), r.end()) - r.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
            double rel = std::sqrt(num / std::max(den, 1e-30));
            printf("  step %2zu: relative error %.2e, max abs diff %.4f, top token %s (%s)\n", step, rel, maxd, ar == ag ? "same" : "DIFFERENT",
                   tok.piece(ar).c_str());
            worst = std::max(worst, rel);
            mismatches += ar != ag;
        }
        bool ok = worst <= tol && mismatches == 0;
        printf("%s: worst relative error %.2e (tolerance %.2e), %d top-token mismatches in %zu steps\n", ok ? "PASS" : "FAIL", worst, tol, mismatches,
               want.size());
        return ok ? 0 : 1;
    }
    // Qwen 4 has a CPU reference of its own (and no skip_to: its n-gram embedding needs the tokens).
    const bool qwen4 = is_qwen4(g), nemo = is_nemochonk(g);
    if (qwen4 && (skip > 0 || fp16)) throw std::runtime_error("--skip and --fp16 are not available for Qwen 4");
    if (nemo && (skip > 0 || fp16 || guess || !mmproj.empty())) throw std::runtime_error("Mistral 5 Nano: none of --skip, --fp16, --guess, --mmproj yet");
    ModelDesc desc;
    Qwen4Desc qdesc;
    NemoDesc ndesc;
    if (qwen4) {
        qdesc = describe_qwen4(g);
        desc.name = qdesc.name;
    } else if (nemo) {
        ndesc = describe_nemochonk(g);
        desc.name = ndesc.name;
    } else desc = describe_model(g);
    Tokenizer tok(g);
    if (!images.empty() && (!sees_images(g) || mmproj.empty())) throw std::runtime_error("--image needs a Qwen 4 or Muse Glimmer model and --mmproj");
    if (!images.empty() && guess) throw std::runtime_error("--guess does not take images (guesses are sampled tokens, never an image's)");
    if (!images.empty() && !has_image_place(prompt))
        for (size_t i = 0; i < images.size(); i++) prompt = image_markup(tok) + prompt;
    std::vector<int32_t> ids = tok.encode(prompt, true, true);
    // The images' embeddings from the CPU reference of the tower, the same for both: what is
    // compared is the language model.
    std::unique_ptr<VisionSide> vis;
    if (!mmproj.empty()) {
        vis = load_vision(mmproj, nullptr, k_default_image_tokens, (int)std::thread::hardware_concurrency(), qwen4 ? qdesc.n_embd : desc.n_embd);
        std::vector<int> slots;
        for (const std::string &f : images) {
            const std::vector<uint8_t> b = read_file_bytes(f);
            slots.push_back(vis->store->add(b.data(), b.size()));
        }
        expand_images(ids, tok, slots, *vis->store);
    }
    if (limit > 0 && ids.size() > (size_t)limit) ids.resize(limit);
    int n_ctx = std::max(ctx, skip + (int)ids.size() + n_extra + 1);
    Device dev(device);
    std::unique_ptr<GpuModel> gpu_ptr = qwen4  ? std::make_unique<GpuModel>(dev, g, qdesc, n_ctx, kv8, 256ull << 20, batch)
                                        : nemo ? std::make_unique<GpuModel>(dev, g, ndesc, n_ctx, kv8, 256ull << 20, batch)
                                               : std::make_unique<GpuModel>(dev, g, desc, n_ctx, fp16, kv8, 256ull << 20, batch);
    GpuModel &gpu = *gpu_ptr;
    printf("weights on device: %.3f GiB\n", gpu.weight_bytes() / 1073741824.0);
    if (!gpu.wmma_report().empty()) printf("matrix-instruction kernels verified for: %s\n", gpu.wmma_report().c_str());
    std::unique_ptr<RefModel> ref;
    std::unique_ptr<Qwen4Ref> qref;
    std::unique_ptr<NemoRef> nref;
    if (qwen4) qref = std::make_unique<Qwen4Ref>(g, qdesc, n_ctx, (int)std::thread::hardware_concurrency());
    if (nemo) nref = std::make_unique<NemoRef>(g, ndesc, n_ctx, (int)std::thread::hardware_concurrency());
    if (!qwen4 && !nemo) ref = std::make_unique<RefModel>(g, desc, n_ctx, (int)std::thread::hardware_concurrency());
    if (vis) {
        if (qref) qref->set_media(vis->store.get());
        else if (ref) ref->set_media(vis->store.get());
        gpu.set_media(vis->store.get());
    }
    if (skip > 0) {
        gpu.skip_to(skip);
        ref->skip_to(skip);
    }
    printf("device %s, model %s, %zu prompt tokens + %d generated, starting at position %d, %zu dispatches per token\n", dev.caps().name.c_str(),
           desc.name.c_str(), ids.size(), n_extra, skip, gpu.dispatches_per_token());
    double worst = 0;
    int mismatches = 0, steps = 0;
    auto step = [&](const int32_t *t, int n) -> int32_t {
        const std::vector<float> &lr = qwen4 ? qref->eval(t, n) : nemo ? nref->eval(t, n) : ref->eval(t, n), &lg = gpu.eval(t, n);
        double num = 0, den = 0, maxd = 0;
        for (size_t i = 0; i < lr.size(); i++) {
            double d = (double)lg[i] - lr[i];
            num += d * d;
            den += (double)lr[i] * lr[i];
            maxd = std::max(maxd, std::fabs(d));
        }
        int32_t ar = (int32_t)(std::max_element(lr.begin(), lr.end()) - lr.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        double rel = std::sqrt(num / std::max(den, 1e-30));
        printf("  step %2d: relative error %.2e, max abs diff %.4f, top token %s\n", steps, rel, maxd, ar == ag ? "same" : "DIFFERENT");
        worst = std::max(worst, rel);
        mismatches += ar != ag;
        steps++;
        return ar;
    };
    int32_t t;
    // --follow: the reference takes the device's choices of experts (and Qwen 4's of blocks) for token i of the last batch, then a step.
    auto follow_eval = [&](const int32_t *t, int i) -> const std::vector<float> & {
        if (nemo) {
            nref->force_experts(gpu.experts_of(i));
            return nref->eval(t, 1);
        }
        qref->force_experts(gpu.experts_of(i));
        qref->force_blocks(gpu.blocks_of(i));
        return qref->eval(t, 1);
    };
    if ((qwen4 || nemo) && follow) {
        // The device first, a batch at a time, then the reference with the experts the device gave
        // each token: where a choice is near a tie the two otherwise part ways, and what is
        // compared after that is two different computations.
        gpu.trace_experts(true);
        // `quiet`: an intermediate batch of a long prompt, printed only if it is the worst so far.
        auto judge = [&](const std::vector<float> &lr, const std::vector<float> &lg, bool quiet = false) {
            double num = 0, den = 0, maxd = 0;
            for (size_t i = 0; i < lr.size(); i++) {
                double d = (double)lg[i] - lr[i];
                num += d * d;
                den += (double)lr[i] * lr[i];
                maxd = std::max(maxd, std::fabs(d));
            }
            int32_t ar = (int32_t)(std::max_element(lr.begin(), lr.end()) - lr.begin()), ag = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
            double rel = std::sqrt(num / std::max(den, 1e-30));
            int gl;
            const float gp = nemo ? nref->take_closest_gap(&gl) : qref->take_closest_gap(&gl), bg = nemo ? 1e30f : qref->take_closest_block_gap();
            if (!quiet || rel > worst || ar != ag) {
                printf("  step %2d: relative error %.2e, max abs diff %.4f, top token %s; the reference's narrowest expert choice %.1e (layer %d)", steps, rel,
                       maxd, ar == ag ? "same" : "DIFFERENT", gp, gl);
                if (bg < 1e29f) printf(", block choice %.1e", bg);
                printf("\n");
            }
            worst = std::max(worst, rel);
            mismatches += ar != ag;
            steps++;
            return ar;
        };
        const std::vector<float> *lr = nullptr;
        if (guess) {
            // The prompt as guesses of 2 tokens up to as many as the engine takes; every other one
            // has a wrong token somewhere, is cut there and taken back. The reference follows the
            // kept tokens; judged after each group (what the engine is left with: the logits
            // after the last kept token, and a state that the next group builds on).
            if (gpu.guess_max() < 2) throw std::runtime_error("this engine takes no guesses");
            const int32_t nv = (int32_t)gpu.logits().size();
            for (size_t done = 0, k = 0; done < ids.size(); k++) {
                const int n = (int)std::min<size_t>(2 + k % (gpu.guess_max() - 1), ids.size() - done), bad = k % 2 ? 1 + (int)(k / 2) % std::max(1, n - 1) : n;
                std::vector<int32_t> group(ids.begin() + done, ids.begin() + done + n), out;
                if (bad < n) group[bad] = (group[bad] + 1) % nv;
                size_t at = done;
                const int kept = gpu.eval_guess(
                    group.data(), n,
                    [&](const LogitView &) {
                        ++at;
                        return at < ids.size() ? ids[at] : (int32_t)-1;
                    },
                    out);
                if (kept != std::min(bad, n)) {
                    printf("FAIL: a guess of %d tokens wrong at %d kept %d\n", n, bad, kept);
                    return 1;
                }
                for (int i = 0; i < kept; i++) { lr = &follow_eval(&ids[done + i], i); }
                done += kept;
                t = judge(*lr, gpu.logits(), done < ids.size());
            }
        }
        for (size_t done = guess ? ids.size() : 0; done < ids.size();) {
            const int take = (int)std::min<size_t>(gpu.batch_limit((int)done), ids.size() - done);
            const std::vector<float> lg = gpu.eval(ids.data() + done, take);
            for (int i = 0; i < take; i++) { lr = &follow_eval(&ids[done + i], i); }
            done += take;
            t = judge(*lr, lg, done < ids.size() && ids.size() > 16 * (size_t)take);   // the last token of every batch
        }
        for (int i = 0; i < n_extra; i++) {
            const std::vector<float> lg = gpu.eval(&t, 1);
            t = judge(follow_eval(&t, 0), lg);
        }
    } else {
        t = step(ids.data(), (int)ids.size());
        for (int i = 0; i < n_extra; i++) t = step(&t, 1);
    }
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
    struct Step {
        const char *what;
        std::vector<int32_t> prompt;
        int n_push;
        int min_reuse;
        std::vector<int32_t> pushed;
    };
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
        auto note = [&] {
            for (int sl = 0; sl < idesc.n_slots(); sl++)
                for (int e : ref.last_experts()[sl]) used[idesc.slot_layer(sl)][e] = true;
        };
        for (auto &st : steps) {
            ref.reset();
            const std::vector<float> *l = nullptr;
            for (int32_t t : st.prompt) {
                l = &ref.eval(&t, 1);
                note();
            }
            for (int i = 0; i < st.n_push; i++) {
                int32_t t = (int32_t)(std::max_element(l->begin(), l->end()) - l->begin());
                st.pushed.push_back(t);
                l = &ref.eval(&t, 1);
                note();
            }
        }
    }
    printf("reference done\n");
    fflush(stdout);
    Device dev(device);
    setenv("GFX_PAGE", "64", 0);
    auto want = [&](int layer, int e) { return (bool)used[layer][e]; };
    size_t n_used = 0;
    for (auto &l : used)
        for (bool x : l) n_used += x;
    printf("%zu of %d expert slots are needed on the device\n", n_used, idesc.n_layer * idesc.n_expert);
    fflush(stdout);
    // One engine (two would not fit this test's machine): first every step from scratch, then
    // the same steps through the conversation cache.
    GpuModel gpu(dev, g, idesc, 192, kv8, 256ull << 20, 8, true, want);
    std::vector<std::vector<std::vector<float>>> scratch_logits(steps.size());
    for (size_t i = 0; i < steps.size(); i++) {
        gpu.reset();
        scratch_logits[i].push_back(gpu.eval(steps[i].prompt.data(), (int)steps[i].prompt.size()));
        for (int32_t t : steps[i].pushed) scratch_logits[i].push_back(gpu.eval(&t, 1));
    }
    ContextCache::Options opt;
    opt.min_gap = 6;
    opt.leave_gap = 6;
    opt.max_checkpoints = 3;
    opt.max_conversations = 4;
    ContextCache cc(gpu, opt);
    printf("model %s on %s, %s cache, %d pages of %d positions, %.0f MiB of state per checkpoint\n", idesc.name.c_str(), dev.caps().name.c_str(),
           kv8 ? "8-bit" : "half-precision", gpu.pages_total(), gpu.page_size(), gpu.state_size() / 1048576.0);
    int failed = 0;
    for (size_t i = 0; i < steps.size(); i++) {
        Step &st = steps[i];
        ContextCache::Result r = cc.prepare(st.prompt, {sys_n});
        double worst = 0;
        auto compare = [&](const std::vector<float> &got, const std::vector<float> &ref_l) {
            double num = 0, den = 0;
            for (size_t k = 0; k < ref_l.size(); k++) {
                double d = (double)got[k] - ref_l[k];
                num += d * d;
                den += (double)ref_l[k] * ref_l[k];
            }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        };
        compare(cc.logits(), scratch_logits[i][0]);
        for (size_t k = 0; k < st.pushed.size(); k++) {
            if (!cc.push(st.pushed[k])) throw std::runtime_error("push failed");
            compare(cc.logits(), scratch_logits[i][k + 1]);
        }
        const bool ok = worst <= tol && r.reused >= st.min_reuse && r.reused + r.evaluated == (int)st.prompt.size();
        printf("  %-52s %4zu tokens, %4d reused, %4d processed, error %.1e  %s   [%s, %d checkpoints]\n", st.what, st.prompt.size(), r.reused, r.evaluated,
               worst, ok ? "ok" : "FAILED", cc.summary().c_str(), cc.checkpoints());
        fflush(stdout);
        failed += !ok;
    }
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

// Conversation cache self-test: a series of prompts that continue, branch off, return to and
// crowd out each other, each checked against processing the same prompt from scratch.
int cmd_test_context(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi test-context <model.gguf> [--device name] [--kv8] [--ctx N] [--tol T] [--top K] [--batch N] [--history]\n"
                        "  --top K: the engine sends the K blocks of logits a sampler reads; all the logits are then fetched when asked for\n"
                        "  --batch N: the engine's batch (default 8; from 17 on, prompts take the matrix instructions where the device has them)\n"
                        "  --history: only the last check, that a conversation's logits do not depend on what the cache held before, with a batch of 19\n");
        return 2;
    }
    std::string device;
    bool kv8 = false;
    int n_ctx = 1024, top_k = 0, batch = 0;
    bool history = false;
    double tol = 2e-3;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--device") device = next();
        else if (a == "--kv8") kv8 = true;
        else if (a == "--ctx") n_ctx = atoi(next());
        else if (a == "--tol") tol = atof(next());
        else if (a == "--top") top_k = atoi(next());
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--history") history = true;
        else throw std::runtime_error("unknown option " + a);
    }
    if (batch <= 0) batch = history ? 19 : 8;
    GGUF g;
    g.open(argv[0]);
    if (is_inkling(g)) return test_context_inkling(g, device, kv8, tol);
    const bool qwen4 = is_qwen4(g);
    ModelDesc desc;
    Qwen4Desc qdesc;
    if (qwen4) {
        qdesc = describe_qwen4(g);
        desc.name = qdesc.name;
    } else desc = describe_model(g);
    Tokenizer tok(g);
    Device dev(device);
    setenv("GFX_PAGE", "64", 0);   // small pages, so that this short test crosses many of them
    auto make = [&] {
        return qwen4 ? std::make_unique<GpuModel>(dev, g, qdesc, n_ctx, kv8, 256ull << 20, batch)
                     : std::make_unique<GpuModel>(dev, g, desc, n_ctx, false, kv8, 256ull << 20, batch);
    };
    // One engine (two copies of a large model's weights would not fit some machines): first every
    // prompt from scratch, then the same prompts through the conversation cache.
    std::unique_ptr<GpuModel> gpu_p = make();
    GpuModel &gpu = *gpu_p;
    printf("model %s on %s, %s cache, %d pages of %d positions, linear-attention state: %s\n", desc.name.c_str(), dev.caps().name.c_str(),
           kv8 ? "8-bit" : "half-precision", gpu.pages_total(), gpu.page_size(), gpu.has_recurrent_state() ? "yes" : "no");
    fflush(stdout);

    auto enc = [&](const std::string &t) { return tok.encode(t, false, true); };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t> &b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const std::vector<int32_t> sys =
        enc("<|im_start|>system\nYou are a careful assistant. Answer briefly, name your sources, and say so when you are not sure. "
            "The user works on graphics drivers, compilers and numerical code, mostly in C++ and Rust, and prefers plain technical language.<|im_end|>\n");
    const std::vector<int32_t> a1 = cat(
        sys, enc("<|im_start|>user\nWhy is the sky blue during the day but red at sunset? Explain the physics in a few sentences, "
                 "and mention which wavelengths are scattered the most and why the path length through the air matters.<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> a2 =
        cat(a1, enc("Shorter wavelengths scatter more strongly off air molecules, so blue light reaches the eye from all directions.<|im_end|>\n"
                    "<|im_start|>user\nAnd why are clouds white, when they are made of the same water that makes the sea look "
                    "blue?<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> a3 = cat(a2, enc("Cloud droplets are much larger than the wavelength of light, so they scatter all colours about "
                                                "equally.<|im_end|>\n<|im_start|>user\nThanks. One more: why is the "
                                                "night sky dark if there are so many stars in every direction?<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> side = cat(
        a2,
        enc("Clouds scatter all colours alike.<|im_end|>\n<|im_start|>user\nSuggest a short title for this conversation.<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> b1 = cat(sys, enc("<|im_start|>user\nList the files in the current directory and tell me which of them were changed today, "
                                                 "newest first.<|im_end|>\n<|im_start|>assistant\n"));
    const std::vector<int32_t> c1 = enc("<|im_start|>user\nWrite a haiku about the first snow of the winter falling on a quiet harbour town at dawn, and then "
                                        "explain the image you chose.<|im_end|>\n<|im_start|>assistant\n");
    std::vector<int32_t> a_long = a3;
    while ((int)a_long.size() < n_ctx - 90)
        a_long = cat(a_long, enc("The quick brown fox jumps over the lazy dog, again and again, while the rain keeps falling on the old tin roof. "));
    const int sys_end = (int)sys.size();

    struct Check {
        const char *what;
        std::vector<int32_t> prompt;
        int min_reuse, n_push, max_reuse;
        std::vector<std::vector<float>> want;   // from scratch: the prompt's logits, then each pushed token's
    };
    const bool rec = gpu.has_recurrent_state();
    int shared = 0;   // what the second conversation has in common with the first, which is still there at the end
    while (shared < (int)b1.size() && b1[shared] == a1[shared]) shared++;
    const int any = 1 << 30;
    std::vector<Check> checks = {
        {"first conversation", a1, 0, 3, any, {}},
        {"its next turn (generated text replaced)", a2, sys_end, 2, any, {}},
        {"side request branching off the last turn", side, sys_end, 2, any, {}},
        {"the conversation continues without the side request", a3, rec ? sys_end : (int)a2.size() - 1, 2, any, {}},
        {"second conversation with the same system prompt", b1, sys_end, 2, any, {}},
        {"unrelated conversation", c1, 0, 2, any, {}},
        {"back to the first conversation", a3, sys_end, 1, any, {}},
        {"the same prompt again", a3, rec ? sys_end : (int)a3.size() - 1, 0, any, {}},
        {"a prompt that needs most of the context", a_long, sys_end, 2, any, {}},
        {"second conversation after being crowded out", b1, 0, 1, rec ? sys_end : shared, {}},
    };
    auto top = [](const std::vector<float> &l) { return (int32_t)(std::max_element(l.begin(), l.end()) - l.begin()); };
    if (history) checks.clear();
    for (Check &c : checks) {
        gpu.reset();
        c.want.push_back(gpu.eval(c.prompt.data(), (int)c.prompt.size()));
        for (int i = 0; i < c.n_push; i++) {
            int32_t t = top(c.want.back());
            c.want.push_back(gpu.eval(&t, 1));
        }
    }
    gpu.reset();
    ContextCache::Options opt;
    opt.min_gap = 24;
    opt.leave_gap = 24;
    opt.max_checkpoints = 2;
    opt.max_conversations = 3;
    ContextCache cc(gpu, opt);
    cc.top_blocks(top_k);
    if (top_k > 0 && gpu.top_blocks() != top_k) printf("  (--top: this model's passes always send all the logits)\n");
    int failed = 0;
    for (const Check &c : checks) {
        ContextCache::Result r = cc.prepare(c.prompt, {sys_end});
        double worst = 0;
        bool same_top = true;
        // with --top: the view a sampler gets, before the logits are fetched for the comparison
        same_top &= argmax(cc.view()) == top(c.want[0]);
        auto compare = [&](const std::vector<float> &got, const std::vector<float> &want) {
            double num = 0, den = 0;
            for (size_t i = 0; i < want.size(); i++) {
                double d = (double)got[i] - want[i];
                num += d * d;
                den += (double)want[i] * want[i];
            }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
            same_top &= top(got) == top(want);
        };
        compare(cc.logits(), c.want[0]);
        for (int i = 0; i < c.n_push; i++) {
            if (!cc.push(top(c.want[i]))) throw std::runtime_error("push failed");
            same_top &= argmax(cc.view()) == top(c.want[i + 1]);
            compare(cc.logits(), c.want[i + 1]);
        }
        const bool ok = worst <= tol && same_top && r.reused >= c.min_reuse && r.reused <= c.max_reuse && r.reused + r.evaluated == (int)c.prompt.size();
        printf("  %-52s %4zu tokens, %4d reused, %4d processed, error %.1e  %s   [%s, %d checkpoints]\n", c.what, c.prompt.size(), r.reused, r.evaluated, worst,
               ok ? "ok" : "FAILED", cc.summary().c_str(), cc.checkpoints());
        fflush(stdout);
        failed += !ok;
    }
    // What a conversation computes may not depend on what the cache held before it: a long
    // conversation in a cache of zeros, and in one whose every page holds another's rows; its
    // logits bit for bit. With --history the batch is 19, so that the prompt takes the matrix
    // instructions and its batches end between two multiples of 16 positions: the batched value
    // sums run to the next one, multiplying what is there by weights of zero, and on this card
    // the sign of that shows in a sum's last bit. Half precision rounds it away all but once in
    // some thousand sums, so it takes the fifty batch ends of this prompt to see it (lab notes,
    // item 37).
    {
        const std::vector<int32_t> brief = cat(sys, enc("<|im_start|>user\nHello.<|im_end|>\n<|im_start|>assistant\n"));
        std::vector<int32_t> other = sys, probe = a_long;
        while ((int)other.size() < n_ctx - 90) other = cat(other, enc("Seven silver swans swam silently across the cold lake before the storm arrived. "));
        while (probe.size() % 4 == 0) probe.pop_back();
        std::vector<std::vector<float>> got;
        int reused[2] = {0, 0};
        for (int v = 0; v < 2; v++) {
            cc.clear();
            if (v) {
                cc.prepare(other, {sys_end});
                cc.clear();
            } else gpu.skip_to(0);   // (zeroes the caches)
            cc.prepare(brief, {sys_end});
            reused[v] = cc.prepare(probe, {sys_end}).reused;
            got.push_back(cc.logits());
        }
        const bool same = got[0].size() == got[1].size() && !memcmp(got[0].data(), got[1].data(), got[0].size() * sizeof(float));
        const bool ok = same && reused[0] == reused[1] && reused[0] >= sys_end;
        printf("  %-52s %4zu tokens, %4d reused, the logits %s  %s\n", "a conversation in an empty cache and in a used one", probe.size(), reused[0],
               same ? "the same bits" : "differ", ok ? "ok" : "FAILED");
        failed += !ok;
    }
    printf("%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

// Check guessed tokens (GpuModel::eval_guess) against plain evaluation: a stream of tokens is
// evaluated one at a time, and again in groups whose guesses are right up to a varying point.
// Qwen 4's multi-token-prediction block on a text: at every position the block's guess at the
// token after the next is compared with what the trunk says there once it has seen the next token
// (a guess is kept when the two agree), and with the text. On the card and in the CPU reference,
// whose logits must agree; --ref-only: the reference alone.
int cmd_test_mtp(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi test-mtp <model.gguf> -p <text | @file> [--from N] [--limit N] [--batch N] [--guess] [--ref-only] [--tol X]\n"
                        "                     [--logits file] [--device name]\n"
                        "  --from N: the first N tokens go in as a prompt (in batches of --batch), the comparison starts there\n"
                        "  --guess: the tokens are evaluated as guesses of two, right and wrong in turn (the block must come out the same)\n"
                        "  --logits file: the reference's logits of the block at the last position\n");
        return 2;
    }
    std::string text, device, logits_path;
    int from = 0, limit = 0, batch = 0;
    bool ref_only = false, guess_mode = false;
    double tol = 2e-2;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-p" && i + 1 < argc) text = read_arg_text(argv[++i]);
        else if (a == "--from" && i + 1 < argc) from = atoi(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit = atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = atoi(argv[++i]);
        else if (a == "--tol" && i + 1 < argc) tol = atof(argv[++i]);
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
        else if (a == "--ref-only") ref_only = true;
        else if (a == "--guess") guess_mode = true;
        else if (a == "--logits" && i + 1 < argc) logits_path = argv[++i];
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0]);
    if (!is_qwen4(g)) throw std::runtime_error("test-mtp is for Qwen 4 models");
    const Qwen4Desc d = describe_qwen4(g);
    Tokenizer tok(g);
    std::vector<int32_t> ids = tok.encode(text, true, true);
    if (limit > 0 && ids.size() > (size_t)limit) ids.resize(limit);
    if (ids.size() < 3 || (size_t)from + 2 > ids.size()) throw std::runtime_error("the text is too short");
    Qwen4Ref ref(g, d, (int)ids.size() + 1, (int)std::thread::hardware_concurrency());
    ref.set_mtp(true);
    std::unique_ptr<Device> dev;
    std::unique_ptr<GpuModel> gpu;
    if (!ref_only) {
        dev = std::make_unique<Device>(device);
        gpu = make_engine(*dev, g, ((int)ids.size() + 256) / 256 * 256, false, 0.25, batch, true, true);
        if (!gpu->has_draft()) throw std::runtime_error("the engine did not load a prediction block");
    }
    auto top = [](const float *l, size_t n) { return (int32_t)(std::max_element(l, l + n) - l); };
    auto rel = [](const float *a, const float *b, size_t n) {
        double num = 0, den = 0;
        for (size_t i = 0; i < n; i++) {
            num += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
            den += (double)b[i] * b[i];
        }
        return std::sqrt(num / std::max(den, 1e-30));
    };
    const size_t nv = (size_t)d.n_vocab;
    // The reference takes the experts and blocks the card chose, in the trunk and in the block:
    // near a tie the two choose differently, and then they no longer compute the same thing.
    if (gpu) gpu->trace_experts(true);
    for (int p0 = 0; p0 < from;) {
        const int nb = gpu ? std::min(from - p0, gpu->batch()) : from - p0;
        if (gpu) gpu->eval(&ids[p0], nb);
        for (int i = 0; i < nb; i++) {
            if (gpu) {
                ref.force_experts(gpu->experts_of(i));
                ref.force_blocks(gpu->blocks_of(i));
            }
            ref.eval(&ids[p0 + i], 1);
        }
        p0 += nb;
    }
    int n = 0, agree = 0, text_right = 0, trunk_right = 0, tops_differ = 0, round = 0, n_drafts = 0, n_coarse = 0, coarse_differ = 0, coarse_text = 0,
        exact_text = 0, top_wrong = 0;
    double worst = 0, worst_trunk = 0, sum = 0;
    for (size_t p = (size_t)from; p + 1 < ids.size(); p++) {
        std::vector<float> gd;
        if (gpu) {
            // the guess generation takes: from the projection's high bits
            const int32_t coarse_top = gpu->draft_top(ids[p]);
            std::vector<float> cl;
            if (gpu->draft_coarse()) {
                const float *c = gpu->draft(ids[p], true);
                cl.assign(c, c + nv);
            }
            const float *l = gpu->draft(ids[p]);
            gd.assign(l, l + nv);
            if (!cl.empty()) {
                // what draft_top has to give: of the largest coarse logit of every 256, the one whose logit is largest
                float best = -3e38f;
                bool is_cand = false;
                for (size_t g0 = 0; g0 < nv; g0 += 256) {
                    const size_t c = g0 + (size_t)argmax(cl.data() + g0, (int)std::min<size_t>(256, nv - g0));
                    best = std::max(best, l[c]);
                    is_cand |= (int32_t)c == coarse_top;
                }
                top_wrong += !is_cand || l[coarse_top] < best - 1e-4f * std::max(1.0f, std::fabs(best));
            }
            n_coarse++;
            coarse_differ += coarse_top != top(l, nv);
            coarse_text += coarse_top == ids[p + 1], exact_text += top(l, nv) == ids[p + 1];
            std::vector<int> ex, bl;
            gpu->draft_choices(ex, bl);
            ref.force_draft(ex, bl);
        }
        const std::vector<float> &rd = ref.draft(ids[p]);   // the block at the token after ids[p]
        const int32_t guess = top(rd.data(), nv);
        if (gpu) {
            const double e = rel(gd.data(), rd.data(), nv);
            worst = std::max(worst, e);
            sum += e;
            n_drafts++;
            tops_differ += top(gd.data(), nv) != guess;
        }
        if (!logits_path.empty() && p + 2 == ids.size()) {
            FILE *f = fopen(logits_path.c_str(), "wb");
            if (!f || fwrite(rd.data(), 4, nv, f) != nv) throw std::runtime_error("cannot write " + logits_path);
            fclose(f);
        }
        std::vector<float> gl;
        int kept = 1;
        if (gpu && guess_mode && p + 2 < ids.size()) {
            // A guess of two: the right token after this one, or a wrong one, in turn. The pass
            // runs the block for both, and a wrong guess is taken back; the drafts that follow
            // show whether the block's state came out right.
            const bool right = round++ % 2 == 0;
            const int32_t group[2] = {ids[p], right ? ids[p + 1] : (int32_t)((ids[p + 1] + 1) % (int32_t)nv)};
            std::vector<int32_t> out;
            int k = 0;
            kept = gpu->eval_guess(group, 2, [&](const LogitView &) { return ids[p + ++k]; }, out);
            if (kept != (right ? 2 : 1)) throw std::runtime_error("the guess kept " + std::to_string(kept) + " tokens");
            gl = gpu->logits();
        } else if (gpu) gl = gpu->eval(&ids[p], 1);
        const std::vector<float> *rlp = nullptr;
        for (int i = 0; i < kept; i++) {
            if (gpu) {
                ref.force_experts(gpu->experts_of(i));
                ref.force_blocks(gpu->blocks_of(i));
            }
            rlp = &ref.eval(&ids[p + i], 1);
        }
        const std::vector<float> &rl = *rlp;
        const int32_t trunk = top(rl.data(), nv);
        if (gpu) worst_trunk = std::max(worst_trunk, rel(gl.data(), rl.data(), nv));
        if (kept == 2) {
            p++;   // the next position was a right guess: no draft of its own to compare
            continue;
        }
        n++;
        agree += guess == trunk;
        text_right += guess == ids[p + 1];
        trunk_right += trunk == ids[p + 1];
    }
    printf("%d positions: the block's guess is the trunk's first choice at %d (%.1f%%), the text's token at %d (%.1f%%); the trunk's is the text's at %d "
           "(%.1f%%)\n",
           n, agree, 100.0 * agree / n, text_right, 100.0 * text_right / n, trunk_right, 100.0 * trunk_right / n);
    if (!gpu) return 0;
    if (gpu->draft_coarse())
        printf("the guess through the coarse projection is another token than from the whole at %d of %d positions; it is the text's token at %d, the whole's "
               "at %d; it is not the best of its candidates at %d\n",
               coarse_differ, n_coarse, coarse_text, exact_text, top_wrong);
    const bool ok = worst <= tol && top_wrong == 0;
    printf("%s: the block's logits on the card against the reference at %d positions: worst relative error %.2e, mean %.2e (tolerance %.0e), %d first choices "
           "differ; the trunk's worst %.2e\n",
           ok ? "PASS" : "FAIL", n_drafts, worst, sum / std::max(1, n_drafts), tol, tops_differ, worst_trunk);
    return ok ? 0 : 1;
}

// The logits given for every token, and the engine's state afterwards (seen through the tokens
// that follow), must agree.
// Check the logits' way to the host in parts (GpuModel::top_blocks): the blocks of 64 logits the
// card chooses and sends must be the ones the host's sampler chooses from all the logits
// (top_blocks in sampler.cpp), with the same logits in them. First on rows of logits made for
// it (equal maxima, equal logits everywhere, negative ones, both zeros, the largest in the last
// short block), then on the model's own: every token of a run one at a time and as guesses with
// a wrong token at each place, and the logits fetched afterwards must be those of a run that
// sent all of them.
int cmd_test_top(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi test-top <model.gguf> [--kv8] [--device name] [--tokens N]\n");
        return 2;
    }
    std::string device;
    bool kv8 = false;
    int n_tok = 24;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--kv8") kv8 = true;
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) n_tok = std::max(4, atoi(argv[++i]));
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0]);
    Device dev(device);
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, (n_tok + 257) / 256 * 256, kv8, 0.25, 0);
    GpuModel &gpu = *engine;
    if (gpu.top_max() == 0) {
        printf("ok   this model's passes always send all the logits: nothing to check\n");
        return 0;
    }
    const int nv = (int)gpu.logits().size(), gm = gpu.guess_max();
    int failed = 0, checked = 0;
    std::vector<int32_t> blk;
    std::vector<float> val;
    // the view against the host's choice from all the logits
    auto same = [&](const LogitView &v, const float *all, int k) {
        top_blocks(all, nv, k, blk, val);
        checked++;
        if (v.all || v.n_blocks != (int)blk.size()) return false;
        for (int i = 0; i < v.n_blocks; i++) {
            if (v.block[i] != blk[i]) return false;
            for (int j = 0; j < k_logit_block && blk[i] * k_logit_block + j < nv; j++)
                if (memcmp(&v.value[i * k_logit_block + j], &val[i * k_logit_block + j], 4) != 0) return false;
        }
        return true;
    };
    std::vector<int> ks;
    for (int k : {1, 2, 5, 20, gpu.top_max()})
        if (k <= gpu.top_max()) ks.push_back(k);
    uint64_t state = 99;
    auto rnd = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t)(state >> 33);
    };
    const char *kinds[] = {"random", "few values", "all equal", "negative and zeros", "the largest last", "rising", "falling", "equal maxima"};
    for (int k : ks) {
        gpu.top_blocks(k);
        std::vector<float> rows((size_t)gm * nv);
        for (int kind = 0; kind < 8; kind++) {
            for (int r = 0; r < gm; r++) {
                float *l = &rows[(size_t)r * nv];
                for (int i = 0; i < nv; i++) {
                    const uint32_t x = rnd();
                    l[i] = kind == 0   ? (float)(x % 2000000) / 50000.0f - 20.0f
                           : kind == 1 ? (float)(x % 7) - 3.0f
                           : kind == 2 ? 1.5f
                           : kind == 3 ? (x % 5 == 0 ? (x % 2 ? 0.0f : -0.0f) : -(float)(x % 1000) / 100.0f)
                           : kind == 4 ? (float)(x % 1000) / 100.0f
                           : kind == 5 ? (float)i * 1e-3f
                           : kind == 6 ? -(float)i * 1e-3f
                                       : (float)(x % 100) / 100.0f;
                }
                if (kind == 4) l[nv - 1 - r % std::min(nv, 8)] = 50.0f;
                if (kind == 7)
                    for (int i = 0; i < 3 * k + 5; i++) l[rnd() % nv] = 7.0f;   // more blocks with the largest than are taken
            }
            const std::vector<LogitView> v = gpu.top_of(rows.data(), gm);
            int bad = 0;
            for (int r = 0; r < gm; r++) bad += !same(v[r], &rows[(size_t)r * nv], k);
            if (bad) {
                printf("FAIL %d blocks, rows of %s: %d of %d rows differ from the host's choice\n", k, kinds[kind], bad, gm);
                failed++;
            }
        }
    }
    printf("%s the card's choice of blocks for %zu sizes, %d rows of 8 kinds each, against the host's\n", failed ? "FAIL" : "ok  ", ks.size(), gm);
    // The model's own logits. First all of them, for what the fetched ones must be.
    std::vector<int32_t> toks(n_tok);
    for (int i = 0; i < n_tok; i++) toks[i] = (int32_t)((i * 7919ull + 13) % nv);
    std::vector<std::vector<float>> want;
    gpu.top_blocks(0);
    gpu.reset();
    for (int i = 0; i < n_tok; i++) want.push_back(gpu.eval(&toks[i], 1));
    for (int k : {1, std::min(20, gpu.top_max())}) {
        gpu.top_blocks(k);
        gpu.reset();
        int bad_view = 0, bad_fetch = 0, bad_guess = 0, guesses = 0;
        for (int i = 0; i < n_tok; i++) {
            const LogitView v = gpu.eval_view(&toks[i], 1);
            std::vector<int32_t> vb(v.block, v.block + v.n_blocks);
            std::vector<float> vv(v.value, v.value + (size_t)v.n_blocks * k_logit_block);
            const LogitView copy{nv, nullptr, v.n_blocks, vb.data(), vv.data()};
            const std::vector<float> &all = gpu.logits();
            bad_fetch += memcmp(all.data(), want[i].data(), 4ull * nv) != 0;
            bad_view += v.all != nullptr || !same(copy, all.data(), k);
        }
        // guesses: the j-th token wrong, so that the view after the token before it is the last one
        // used, and the logits fetched afterwards are that position's
        gpu.reset();
        const int n = std::min(gm, n_tok);
        for (int wrong = 1; wrong <= n && n > 1; wrong++) {
            gpu.reset();
            std::vector<int32_t> group(toks.begin(), toks.begin() + n), out;
            if (wrong < n) group[wrong] = (group[wrong] + 1) % nv;
            std::vector<std::vector<int32_t>> gb;
            std::vector<std::vector<float>> gv;
            int at = 0;
            const int kept = gpu.eval_guess(
                group.data(), n,
                [&](const LogitView &v) {
                    gb.emplace_back(v.block, v.block + v.n_blocks);
                    gv.emplace_back(v.value, v.value + (size_t)v.n_blocks * k_logit_block);
                    at++;
                    return at < n_tok ? toks[at] : 0;
                },
                out);
            guesses++;
            const std::vector<float> &all = gpu.logits();
            const LogitView last{nv, nullptr, (int)gb[kept - 1].size(), gb[kept - 1].data(), gv[kept - 1].data()};
            if (kept != std::min(wrong, n) || !same(last, all.data(), k)) bad_guess++;
            // the positions before it: the largest logit must be where the single tokens had it
            for (int i = 0; i + 1 < kept; i++) {
                const LogitView v{nv, nullptr, (int)gb[i].size(), gb[i].data(), gv[i].data()};
                if (argmax(v) != argmax(want[i].data(), nv)) bad_guess++;
            }
        }
        const bool ok = bad_view == 0 && bad_fetch == 0 && bad_guess == 0;
        printf("%s %d blocks: %d tokens one at a time, %d views differ from the host's choice, %d fetched logits from a run that sent them all; "
               "%d guesses, %d differ\n",
               ok ? "ok  " : "FAIL", k, n_tok, bad_view, bad_fetch, guesses, bad_guess);
        failed += !ok;
    }
    return failed ? 1 : 0;
}

int cmd_test_guess(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi test-guess <model.gguf> [--kv8] [--device name] [--tokens N]\n"
                        "       gfxi test-guess <model.gguf> -p <text | @file> --at N [--group n]   the n tokens from position N of a text, three ways\n");
        return 2;
    }
    std::string device, text;
    bool kv8 = false;
    int n_tok = 40, at_pos = -1, group_n = 15;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--kv8") kv8 = true;
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) n_tok = std::max(2, atoi(argv[++i]));   // deeper: e.g. past where Qwen 4 starts choosing blocks
        else if (a == "-p" && i + 1 < argc) text = read_arg_text(argv[++i]);
        else if (a == "--at" && i + 1 < argc) at_pos = atoi(argv[++i]);
        else if (a == "--group" && i + 1 < argc) group_n = atoi(argv[++i]);
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0]);
    Device dev(device);
    if (at_pos >= 0) {
        // One place in a text, looked at closely: the tokens before it go in as a prompt, and the
        // group_n tokens from there on are evaluated from that same state as a batch, as a guess
        // one token longer whose last token is wrong, and one at a time. For a mixture of
        // experts the choices of the three are compared too: where they differ, so do the logits,
        // and that is the model, not the engine (lab notes, item 21).
        Tokenizer tok(g);
        const std::vector<int32_t> ids = tok.encode(text, true, true);
        if (group_n < 1 || (size_t)at_pos + group_n + 1 > ids.size()) throw std::runtime_error("the text is too short for --at and --group");
        std::unique_ptr<GpuModel> engine = make_engine(dev, g, (at_pos + group_n + 257) / 256 * 256, kv8, 0.25, 0);
        GpuModel &gpu = *engine;
        if (group_n + 1 > gpu.guess_max()) throw std::runtime_error("--group is at most one less than the engine's longest guess");
        bool moe = true;
        try {
            gpu.trace_experts(true);
        } catch (const std::exception &) { moe = false; }
        typedef std::vector<std::vector<int>> Chosen;   // by layer
        auto sorted = [](Chosen c) {
            for (auto &l : c) std::sort(l.begin(), l.end());
            return c;
        };
        const int32_t nv = (int32_t)gpu.logits().size();
        std::vector<float> lg[3];
        std::vector<Chosen> ex[3];
        const char *names[3] = {"a batch", "a guess with a wrong last token", "one at a time"};
        for (int way = 0; way < 3; way++) {
            gpu.reset();
            if (at_pos > 0) gpu.eval(ids.data(), at_pos);
            if (way == 0) {
                lg[way] = gpu.eval(&ids[at_pos], group_n);
                for (int i = 0; moe && i < group_n; i++) ex[way].push_back(sorted(gpu.experts_of(i)));
            } else if (way == 1) {
                std::vector<int32_t> group(ids.begin() + at_pos, ids.begin() + at_pos + group_n + 1), out;
                group[group_n] = (group[group_n] + 1) % nv;
                int at = at_pos;
                const int kept = gpu.eval_guess(group.data(), group_n + 1, [&](const LogitView &) { return ids[++at]; }, out);
                if (kept != group_n) throw std::runtime_error("the guess kept " + std::to_string(kept) + " tokens");
                lg[way] = gpu.logits();
                for (int i = 0; moe && i < group_n; i++) ex[way].push_back(sorted(gpu.experts_of(i)));
            } else {
                for (int i = 0; i < group_n; i++) {
                    lg[way] = gpu.eval(&ids[at_pos + i], 1);
                    if (moe) ex[way].push_back(sorted(gpu.experts_of(0)));
                }
            }
        }
        auto rel = [&](const std::vector<float> &a, const std::vector<float> &b) {
            double e = 0, n = 0;
            for (int i = 0; i < nv; i++) {
                const double d = (double)a[i] - b[i];
                e += d * d;
                n += (double)b[i] * b[i];
            }
            return std::sqrt(e / std::max(n, 1e-30));
        };
        printf("tokens %d to %d of %zu, the logits after the last:\n", at_pos, at_pos + group_n - 1, ids.size());
        for (int a = 0; a < 3; a++)
            for (int b = a + 1; b < 3; b++) {
                int differ = 0, first = -1;
                for (int i = 0; moe && i < group_n; i++)
                    for (size_t l = 0; l < ex[a][i].size(); l++)
                        if (ex[a][i][l] != ex[b][i][l]) {
                            differ++;
                            if (first < 0) first = i;
                        }
                printf("  %s against %s: relative difference %.2e", names[a], names[b], rel(lg[a], lg[b]));
                if (moe && differ) printf(", %d (token, layer) places with another choice of experts, the first at token %d", differ, first);
                else if (moe) printf(", the same experts everywhere");
                printf("\n");
            }
        return 0;
    }
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, std::max(256, (n_tok + 256) / 256 * 256), kv8, 0.25, 128);
    GpuModel &gpu = *engine;
    const int nv = (int)gpu.logits().size();
    if (gpu.guess_max() < 2) {
        printf("this model's engine takes no guesses\n");
        return 0;
    }
    std::vector<int32_t> toks(n_tok + 1);
    for (int i = 0; i <= n_tok; i++) toks[i] = (int32_t)((1000003ull * (i + 1)) % (uint64_t)nv);
    std::vector<std::vector<float>> want;
    for (int i = 0; i < n_tok; i++) want.push_back(gpu.eval(&toks[i], 1));
    auto rel = [&](const float *a, const std::vector<float> &b) {
        double e = 0, n = 0;
        for (int i = 0; i < nv; i++) {
            double d = (double)a[i] - b[i];
            e += d * d;
            n += (double)b[i] * b[i];
        }
        return std::sqrt(e / std::max(n, 1e-30));
    };
    gpu.reset();
    double worst = 0;
    int groups = 0, wrong = 0, failed = 0;
    for (int i = 0, k = 0; i < n_tok; k++) {
        // group sizes 2..guess_max in turn; every other group has a wrong guess at a varying place
        const int n = std::min(2 + k % (gpu.guess_max() - 1), n_tok - i), bad = k % 2 ? 1 + (k / 2) % std::max(1, n - 1) : n;
        std::vector<int32_t> group(toks.begin() + i, toks.begin() + i + n), out;
        if (bad < n) {
            group[bad] = (group[bad] + 1) % nv;
            wrong++;
        }
        int at = i;
        const int kept = gpu.eval_guess(
            group.data(), n,
            [&](const LogitView &lg) {
                worst = std::max(worst, rel(lg.all, want[at]));
                return toks[++at];
            },
            out);
        const int expect = std::min(bad, n);
        if (kept != expect || (int)out.size() != kept || gpu.n_past() != i + kept) {
            printf("FAIL group at %d: %d tokens, guess wrong at %d: kept %d, expected %d (sequence length %d)\n", i, n, bad, kept, expect, gpu.n_past());
            failed++;
        }
        worst = std::max(worst, rel(gpu.logits().data(), want[i + kept - 1]));
        i += kept;
        groups++;
    }
    const double tol = kv8 ? 2e-2 : 5e-3;
    printf("%s %d tokens in %d groups, %d with a wrong guess: worst relative logit error against one token at a time %.2e (tolerance %.0e)\n",
           failed || worst > tol ? "FAIL" : "ok  ", n_tok, groups, wrong, worst, tol);
    return failed || worst > tol ? 1 : 0;
}

// A DFlash2 drafter on the card against the plain version on the CPU, both given the card's rows
// of the model: the candidates of a block, their logits and the selector's gates, at several
// places in a text. Then the whole text in one pass (the matrix instructions) against the same.
int cmd_test_draft(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi test-draft <model.gguf> --draft F [-p TEXT|@FILE] [--tokens N] [--places N] [--device name]\n");
        return 2;
    }
    std::string text = "The quick brown fox jumps over the lazy dog.", file, device;
    int n_tok = 96, places = 3;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--draft" && i + 1 < argc) file = argv[++i];
        else if (a == "-p" && i + 1 < argc) text = read_arg_text(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) n_tok = std::max(1, atoi(argv[++i]));
        else if (a == "--places" && i + 1 < argc) places = std::max(1, atoi(argv[++i]));
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
        else throw std::runtime_error("unknown option " + a);
    }
    if (file.empty()) throw std::runtime_error("--draft is missing");
    GGUF g, dg;
    g.open(argv[0]);
    dg.open(file);
    const ModelDesc md = describe_model(g);
    const DflashDesc dd = describe_dflash(dg, md);
    Tokenizer tok(g);
    const std::vector<int32_t> ids = tok.encode(text, true, true);
    n_tok = std::min(n_tok, (int)ids.size() - 1);
    Device dev(device);
    std::unique_ptr<GpuModel> gpu = make_engine(dev, g, (2 * n_tok + 1024) / 256 * 256, false, 0.25, 0, true, 0, &dg);
    DflashRef ref(dd, md, (int)std::thread::hardware_concurrency());
    // relative differences of two lattices: the logits (of the candidates both have) and the gates
    auto compare = [&](const DflashLattice &a, const DflashLattice &b, int &shared, double &lg, double &gate) {
        double e = 0, s = 0, ge = 0, gs = 0;
        shared = 0;
        for (int t = 0; t < b.n; t++)
            for (int i = 0; i < dd.top_k; i++)
                for (int j = 0; j < dd.top_k; j++)
                    if (a.ids[(size_t)t * dd.top_k + i] == b.ids[(size_t)t * dd.top_k + j]) {
                        const double x = a.logit[(size_t)t * dd.top_k + i], y = b.logit[(size_t)t * dd.top_k + j];
                        shared++;
                        e += (x - y) * (x - y);
                        s += y * y;
                    }
        for (size_t i = 0; i < b.gate.size(); i++) {
            ge += ((double)a.gate[i] - b.gate[i]) * ((double)a.gate[i] - b.gate[i]);
            gs += (double)b.gate[i] * b.gate[i];
        }
        lg = std::sqrt(e / std::max(s, 1e-30));
        gate = std::sqrt(ge / std::max(gs, 1e-30));
    };
    auto show = [&](const DflashLattice &l, int32_t first) {
        std::string s;
        for (const DflashGuess &x : dflash_walk(dd, l, first)) s += tok.piece(x.token);
        for (char &c : s)
            if (c == '\n') c = '~';
        return s;
    };
    bool ok = true;
    auto report = [&](const char *what, int at, const DflashLattice &a, const DflashLattice &b) {
        int shared;
        double lg, gate;
        compare(a, b, shared, lg, gate);
        const bool good = shared >= b.n * dd.top_k * 9 / 10 && lg < 2e-2 && gate < 5e-2;
        ok = ok && good;
        printf("%s after %d tokens, %s: %d of %d candidates the same, logits %.1e apart, gates %.1e\n  card  %s\n  other %s\n", good ? "ok  " : "FAIL", at,
               what, shared, b.n * dd.top_k, lg, gate, show(a, ids[at]).c_str(), show(b, ids[at]).c_str());
    };
    const int step = std::min(8, gpu->guess_max());
    DflashLattice last;
    for (int at = 0, place = 1; at < n_tok;) {
        const int n = std::min(step, n_tok - at);
        gpu->eval(&ids[at], n);
        ref.inject(gpu->draft_rows(n).data(), n);
        at += n;
        if (at < (int64_t)n_tok * place / places) continue;
        place++;
        last = gpu->draft_lattice(ids[at]);
        report("the CPU's version", at, last, ref.draft(ids[at], last.n + 1));
    }
    const DflashLattice brief = gpu->draft_lattice(ids[n_tok], true);
    report("a shorter block against the CPU's", n_tok, brief, ref.draft(ids[n_tok], brief.n + 1));
    gpu->reset();
    gpu->eval(ids.data(), n_tok);
    const DflashLattice whole = gpu->draft_lattice(ids[n_tok]);
    report("one pass over them against steps", n_tok, whole, last);
    // The drafter's caches follow the conversation's: the same guess, to the bit, from a branch
    // whose origin went on, from a saved context, and about the same after wrong guesses.
    auto same = [&](const char *what, const DflashLattice &l) {
        const bool good = l.ids == whole.ids && l.logit == whole.logit && l.gate == whole.gate;
        ok = ok && good;
        printf("%s %s: %s\n", good ? "ok  " : "FAIL", what, good ? "the same guess" : "another guess");
    };
    const int branch = gpu->seq_fork(gpu->seq_selected(), n_tok);
    gpu->eval(ids.data(), std::min(n_tok, 200));
    gpu->seq_select(branch);
    same("a branch, after its origin went on", gpu->draft_lattice(ids[n_tok]));
    const std::string path = "/tmp/gfxi-test-draft-" + std::to_string(getpid());
    gpu->save_state(path, std::vector<int32_t>(ids.begin(), ids.begin() + n_tok));
    gpu->reset();
    gpu->eval(ids.data() + 1, std::min(n_tok, 300));
    gpu->load_state(path);
    unlink(path.c_str());
    same("a saved context, read again", gpu->draft_lattice(ids[n_tok]));
    if (n_tok > 40) {
        gpu->seq_truncate(n_tok - 40);
        for (int at = n_tok - 40; at < n_tok;) {
            std::vector<int32_t> g(ids.begin() + at, ids.begin() + std::min(n_tok, at + 5)), out;
            const int right = (int)g.size();
            while ((int)g.size() < 8) g.push_back(ids[0]);   // wrong from here on
            int k = at;
            at += gpu->eval_guess(g.data(), (int)g.size(), [&](const LogitView &) { return ++k < at + right ? ids[k] : -1; }, out);
        }
        report("going back 40 tokens and wrong guesses on the way", n_tok, gpu->draft_lattice(ids[n_tok]), whole);
    }
    return ok ? 0 : 1;
}

// The same batch from an empty context, several times in one process: every run must leave the
// same bits in the linear-attention state and the logits. Nothing in the engine is random, so a
// difference is a kernel that read or computed something wrong; where it is and what it looks
// like (one value, one bit, a run of lanes) says something about the cause.
int cmd_test_repeat(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi test-repeat <model.gguf> [--batch N] [--tokens N | -p <text | @file>] [--runs K] [--skip N] [--kv8] [--device name]\n");
        return 2;
    }
    std::string device, prompt;
    bool kv8 = false;
    int batch = GpuModel::k_default_batch, runs = 8, n_tokens = 0, skip = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--kv8") kv8 = true;
        else if (a == "--device") device = next();
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--runs") runs = atoi(next());
        else if (a == "--tokens") n_tokens = atoi(next());
        else if (a == "--skip") skip = atoi(next());   // at this position, over an all-zero cache (Qwen 4: every block scores the same)
        else if (a == "-p") prompt = read_arg_text(next());
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g;
    g.open(argv[0]);
    std::vector<int32_t> text;
    if (!prompt.empty()) {
        Tokenizer tok(g);
        text = tok.encode(prompt, true, true);
        n_tokens = (int)text.size();
    }
    if (n_tokens <= 0) n_tokens = batch;
    Device dev(device);
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, skip + n_tokens + 64, kv8, 0.25, batch);
    GpuModel &gpu = *engine;
    const int nv = (int)gpu.logits().size();
    std::vector<int32_t> toks(n_tokens);
    for (int i = 0; i < n_tokens; i++) toks[i] = text.empty() ? (int32_t)((1000003ull * (i + 1)) % (uint64_t)nv) : text[i];
    std::vector<uint8_t> ref, st;
    std::map<uint64_t, int> sums;      // checksum of a run's state and logits -> how many runs had it
    int bad_runs = 0;
    for (int r = 0; r < runs; r++) {
        gpu.reset();
        if (skip > 0) gpu.skip_to(skip);
        gpu.eval(toks.data(), n_tokens);
        gpu.state_save(st);
        {
            uint64_t h = 1469598103934665603ull;
            const uint64_t *w = (const uint64_t *)st.data();
            for (size_t i = 0; i < st.size() / 8; i++) h = (h ^ w[i]) * 1099511628211ull;
            sums[h]++;
        }
        if (r == 0) {
            ref = st;
            continue;
        }
        const size_t n = st.size() / 4, n_state = (st.size() - 4 * (size_t)nv) / 4;
        const uint32_t *a = (const uint32_t *)ref.data(), *b = (const uint32_t *)st.data();
        size_t diff_state = 0, diff_logits = 0, first = n, last = 0;
        int shown = 0;
        for (size_t i = 0; i < n; i++)
            if (a[i] != b[i]) {
                (i < n_state ? diff_state : diff_logits)++;
                first = std::min(first, i);
                last = i;
            }
        if (diff_state + diff_logits == 0) continue;
        bad_runs++;
        printf("run %d: %zu of %zu state values and %zu of %d logits differ from run 0; first at value %zu, last at %zu\n", r, diff_state, n_state, diff_logits,
               nv, first, last);
        for (size_t i = 0; i < n_state && shown < 6; i++)
            if (a[i] != b[i]) {
                float fa, fb;
                memcpy(&fa, &a[i], 4);
                memcpy(&fb, &b[i], 4);
                printf("    value %zu: %.9g against %.9g (bits differ: %08x)\n", i, fa, fb, a[i] ^ b[i]);
                shown++;
            }
    }
    // The result most runs agree on, and how many did not (the first run may be the odd one).
    uint64_t mode = 0;
    int most = 0;
    for (auto &kv : sums)
        if (kv.second > most) {
            most = kv.second;
            mode = kv.first;
        }
    printf("%s %d runs of %d tokens in batches of %d: %d distinct results, %d runs with the most common one (checksum %016llx, to compare between processes)\n",
           sums.size() > 1 ? "FAIL" : "ok  ", runs, n_tokens, batch, (int)sums.size(), most, (unsigned long long)mode);
    (void)bad_runs;
    return bad_runs ? 1 : 0;
}

// Check the kernels of one weight format against the scalar decoder, on raw block data of the
// given type laid out as a matrix with n_in columns and random input vectors: the single-vector
// kernel, the batched kernel, and the matrix-instruction kernel (emulated, and real where the
// device has the instructions).
int cmd_test_matvec(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: gfxi test-matvec <type-id> <blocks.bin> <n_in> [--device name]\n       gfxi test-matvec <type-id> <model.gguf> [--device name] "
                        "  (rows of the model's first matrix of that type)\n");
        return 2;
    }
    uint32_t type = (uint32_t)atoi(argv[0]), n_in = 0;
    std::string device, src = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) device = argv[++i];
        else n_in = (uint32_t)atoi(argv[i]);
    }
    const TypeInfo *ti = type_info(type);
    const PackFormat *pf = pack_format(type);
    if (!ti || !pf) {
        fprintf(stderr, "type has no native GPU layout\n");
        return 1;
    }
    std::vector<uint8_t> in;
    if (src.size() > 5 && src.substr(src.size() - 5) == ".gguf") {
        GGUF g;
        g.open(src);
        const TensorInfo *best = nullptr;
        for (const TensorInfo &t : g.tensors)
            if (t.type == type && t.dims.size() == 2 && t.dim(0) % 256 == 0 && t.dim(1) >= 64 && t.data && (!best || t.dim(0) < best->dim(0))) best = &t;
        if (!best) {
            printf("     %-7s no matrix of this type in the model\n", ti->name);
            return 0;
        }
        n_in = (uint32_t)best->dim(0);
        const uint64_t row_bytes = (uint64_t)n_in / ti->block_elems * ti->block_bytes, rows = std::min<uint64_t>(best->dim(1) / 64 * 64, 192);
        in.assign(best->data, best->data + rows * row_bytes);
    } else {
        FILE *f = fopen(src.c_str(), "rb");
        if (!f) {
            perror(src.c_str());
            return 1;
        }
        uint8_t buf[65536];
        size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) in.insert(in.end(), buf, buf + r);
        fclose(f);
    }
    if (n_in == 0 || n_in % pf->sb_cols) {
        fprintf(stderr, "n_in must be a multiple of %u\n", pf->sb_cols);
        return 1;
    }
    const uint32_t NT = 168, NT_CAP = 176;   // tokens: more than one workgroup of the matrix kernels (128), and not a whole number of 16-token tiles
    uint64_t row_bytes = (uint64_t)n_in / ti->block_elems * ti->block_bytes;
    uint32_t rows = (uint32_t)(in.size() / row_bytes) / 16 * 16, stride = (rows + 63) / 64 * 64;
    if (rows == 0) {
        fprintf(stderr, "not enough data for 16 rows\n");
        return 1;
    }
    std::vector<float> x((size_t)NT_CAP * n_in), xs((size_t)NT_CAP * n_in / 16), want((size_t)NT * rows), wrow(n_in), got((size_t)NT * rows);
    std::vector<uint16_t> xh(x.size());
    uint32_t seed = 12345;
    for (size_t i = 0; i < (size_t)NT * n_in; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
    for (size_t b = 0; b < xs.size(); b++) {
        float t = 0;
        for (int i = 0; i < 16; i++) t += x[16 * b + i];
        xs[b] = t;
    }
    for (size_t i = 0; i < x.size(); i++) xh[i] = fp32_to_fp16(x[i]);
    ThreadPool pool(std::thread::hardware_concurrency());
    pool.run(rows, [&](size_t row) {
        std::vector<float> wr(n_in);
        dequantize(type, in.data() + row * row_bytes, wr.data(), n_in);
        for (uint32_t t = 0; t < NT; t++) {
            double acc = 0;
            const float *xt = &x[(size_t)t * n_in];
            for (uint32_t i = 0; i < n_in; i++) acc += (double)wr[i] * xt[i];
            want[(size_t)t * rows + row] = (float)acc;
        }
    });
    Device dev(device);
    uint64_t words = (uint64_t)(n_in / pf->sb_cols) * pf->sb_words * stride;
    std::vector<uint32_t> packed(words);
    pack_rows(*pf, in.data(), n_in, 0, rows, stride, packed.data());
    const uint32_t max_segs = 4;
    Buffer bw = dev.alloc(words * 4), bx = dev.alloc(x.size() * 4), bxs = dev.alloc(xs.size() * 4), bxh = dev.alloc(xh.size() * 2 + 4),
           by = dev.alloc((uint64_t)max_segs * NT_CAP * rows * 4), dummy = dev.alloc(256);
    Buffer bsum = dev.alloc((uint64_t)NT_CAP * rows * 4);
    dev.upload(bw, packed.data(), words * 4);
    dev.upload(bx, x.data(), x.size() * 4);
    dev.upload(bxs, xs.data(), xs.size() * 4);
    dev.upload(bxh, xh.data(), xh.size() * 2);
    dev.fill_zero(dummy);
    Buffer bt;
    if (pf->needs_table) {
        uint32_t count;
        const uint32_t *data = pack_table(*pf, &count);
        bt = dev.alloc(count * 4ull);
        dev.upload(bt, data, count * 4ull);
    }
    const uint32_t n_sb = n_in / pf->sb_cols, n_ch = n_in / 64;
    std::string base = pf->kernel + 6;   // "matvec_x" -> "_x"
    int failed = 0;
    // mode 0: one vector; 1: batched, `tile` tokens per workgroup; 2: matrix path, `wg` rows per workgroup.
    // segs > 1 splits the columns over that many workgroups and sums the partial results.
    auto check = [&](const char *what, const std::string &kernel, int mode, uint32_t tile, double tol, uint32_t wg = 64, uint32_t sub = 0, uint32_t segs = 1) {
        dev.fill_zero(by);
        dev.fill_zero(bsum);
        std::vector<Binding> binds{R(bw), R(mode == 2 ? bxh : bx), R(bxs), W(by), R(dummy)};
        if (bt.valid()) binds.push_back(R(bt));
        Program p(dev);
        const uint32_t n_tok = mode == 0 ? 1 : NT, n_res = n_tok * rows;
        uint32_t part_stride = 0;
        if (mode == 0) {
            const uint32_t seg_sb = segs > 1 ? (n_sb + segs - 1) / segs : 0;
            if (seg_sb) segs = (n_sb + seg_sb - 1) / seg_sb;
            part_stride = rows;
            struct {
                uint32_t n_sb, stride, n_rows, row0, flags;
                float p0, p1;
                uint32_t seg_sb, y_stride;
            } p1{n_sb, stride, rows, 0, 0, 0, 0, seg_sb, part_stride};
            p.dispatch(dev.pipeline(kernel), binds, &p1, sizeof p1, stride / 64, segs);
        } else {
            // the unit of a segment: super-blocks for the portable kernels, 64-column chunks for the matrix path
            const uint32_t units = mode == 1 ? n_sb : n_ch, seg_ch = segs > 1 ? (units + segs - 1) / segs : 0;
            if (seg_ch) segs = (units + seg_ch - 1) / seg_ch;
            part_stride = NT_CAP * rows;
            struct {
                uint32_t n_sb, stride, n_rows, row0, flags, n_tokens, x_stride, xs_stride, y_stride, seg_ch, seg_stride;
            } pb{n_sb, stride, rows, 0, 0, NT, n_in, n_in / 16, rows, seg_ch, part_stride};
            p.dispatch(dev.pipeline(kernel, {}, sub), binds, &pb, sizeof pb, (rows + wg - 1) / wg, (NT + tile - 1) / tile, segs);
        }
        Buffer res = by;
        if (segs > 1) {
            struct {
                uint32_t n, segs, stride;
            } ps{n_res, segs, part_stride};
            p.dispatch(dev.pipeline("psum"), {R(by), W(bsum)}, &ps, sizeof ps, (n_res + 63) / 64);
            res = bsum;
        }
        p.finish();
        p.run();
        dev.download(res, got.data(), n_res * 4ull);
        double err = 0, norm = 0;
        for (size_t i = 0; i < n_res; i++) {
            double d = (double)got[i] - want[i];
            err += d * d;
            norm += (double)want[i] * want[i];
        }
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
    // a kernel for every tile size (an odd tile's last token goes alone)
    for (uint32_t tile : {3u, 5u, 6u, 7u, 8u, 16u}) {
        const std::string what = "batched (168 vectors, " + std::to_string(tile) + " per workgroup)";
        check(what.c_str(), "matmat" + std::to_string(tile) + base, 1, tile, 1e-4);
    }
    // two rows per lane, for the formats that have it
    if (strstr(" _q4_k _q5_k _q6_k _q8_0 _iq4_xs ", (" " + base + " ").c_str())) {
        check("batched, two rows per lane, 4 per workgroup", "matmat_r2" + base, 1, 4, 1e-4, 128);
        check("batched, two rows per lane, 3 per workgroup", "matmat3_r2" + base, 1, 3, 1e-4, 128);
        check("batched, two rows per lane, 16 per workgroup", "matmat16_r2" + base, 1, 16, 1e-4, 128);
        if (n_sb >= 3) check("batched, two rows per lane, 3 segments", "matmat_r2" + base, 1, 4, 1e-4, 128, 0, 3);
    }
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

// Qwen 4's choice of attention blocks (q4_idx_take with its three workgroup sizes, q4_idx_far
// with 2, 4 and 8 words of blocks a lane; the bitmap and the list of positions) on scores made
// for it, against the host: the n_top largest, of equal ones the lowest blocks first. Scores
// that all differ, scores of a few values (ties across the boundary), equal scores; from just
// more blocks than are taken to 262,144, with the sizes either side of where the engine
// changes kernels. No model needed. --time: microseconds per dispatch, each waited for.
int cmd_test_take(int argc, char **argv) {
    std::string device;
    bool timing = false;
    uint32_t only = 0;
    for (int i = 0; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = argv[++i];
        else if (a == "--time") timing = true;
        else if (a == "--blocks" && i + 1 < argc) only = (uint32_t)atoi(argv[++i]);
        else {
            fprintf(stderr, "usage: gfxi test-take [--device name] [--time] [--blocks N]\n");
            return 2;
        }
    }
    Device dev(device);
    const uint32_t kp = 4, n_top = 512, cap = 262144, ucap = (n_top * kp + kp + 1 + 63) / 64 * 64, pad = 0xFFFFFFFFu;
    struct {
        uint32_t heads, d, kp, n_top, rope_dim, page_shift, scr_stride, sel_stride;
        float eps, scale;
        uint32_t ucap;
    } ps{4, 128, kp, n_top, 64, 10, cap, 1 + cap / 32, 1e-6f, 1.0f, ucap};
    Buffer ctl = dev.alloc_host(64), scr = dev.alloc(4ull * cap), sel = dev.alloc(4ull * ps.sel_stride), list = dev.alloc(4ull * ucap), cnt = dev.alloc(64);
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<uint32_t> sizes = {513,   700,   7168,  8193,   20000,  32767,  32768,  32769,  40000, 61440,
                                   65535, 65536, 65537, 100000, 131071, 131072, 131073, 200000, 262144};
    if (only) sizes = {only};
    int failed = 0;
    for (uint32_t n_vis : sizes)
        for (int kind = 0; kind < 3; kind++) {
            // the scores: not negative, compared by their bits
            std::vector<float> v(n_vis);
            for (float &x : v) x = kind == 2 ? 3.25f : kind == 1 ? (float)(rng() % 7) * 0.5f : std::fabs(gauss(rng)) * 6.0f + (rng() % 5 == 0 ? 0.0f : 9.0f);
            if (kind == 1 && n_vis > 2000)   // few of the largest value, so that the boundary falls among equal ones lower down
                for (uint32_t i = 0; i < n_vis; i++)
                    if (v[i] == 3.0f && rng() % 50 != 0) v[i] = 2.5f;
            dev.upload(scr, v.data(), 4ull * n_vis);
            const uint32_t pos = n_vis * kp + 2;
            *(uint32_t *)ctl.mapped = pos;
            std::vector<uint32_t> order(n_vis);
            for (uint32_t i = 0; i < n_vis; i++) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return v[a] > v[b]; });
            const uint32_t nw = (n_vis + 31) / 32;
            std::vector<uint32_t> want_sel(1 + nw, 0), want_list;
            want_sel[0] = n_vis;
            for (uint32_t i = 0; i < n_top; i++) want_sel[1 + order[i] / 32] |= 1u << (order[i] % 32);
            for (uint32_t b = 0; b < n_vis; b++)
                if ((want_sel[1 + b / 32] >> (b % 32)) & 1)
                    for (uint32_t m = 0; m < kp; m++) want_list.push_back(b * kp + m);
            for (uint32_t p = n_vis * kp; p <= pos; p++) want_list.push_back(p);
            const uint32_t want_n = (uint32_t)want_list.size();
            while (want_list.size() % 32) want_list.push_back(pad);
            // q4_idx_take: one word a lane; q4_idx_far (far: 1): 2, 4 and 8, from n_top full lanes on
            for (int far = 0; far < 2; far++)
                for (uint32_t words : {1u, 2u, 4u, 8u}) {
                    if (n_vis > 32768 * words || (far ? words == 1 || n_vis < n_top * 32 * words : words > 1)) continue;
                    for (uint32_t lanes : {256u, 512u, 1024u}) {
                        if (((words > 1 || far) && lanes != 1024) || nw > lanes * words || (lanes < 1024 && nw * 2 <= lanes)) continue;
                        for (int with_list = 0; with_list < 2; with_list++) {
                            const std::string kernel =
                                std::string(far ? "q4_idx_far" : "q4_idx_take") + (words == 1 ? "" : std::to_string(words)) + (with_list ? "_l" : "");
                            const Pipeline *pl = dev.pipeline(kernel, far ? std::vector<uint32_t>{} : std::vector<uint32_t>{lanes});
                            std::vector<Binding> bind = {R(ctl), R(scr), W(sel)};
                            if (with_list) {
                                bind.push_back(W(list));
                                bind.push_back(W(cnt));
                            }
                            dev.fill_zero(sel);
                            dev.fill_zero(list);
                            Program p(dev);
                            p.dispatch(pl, bind, &ps, sizeof ps, 1);
                            p.finish();
                            p.run();
                            std::vector<uint32_t> got_sel(1 + nw), got_list(want_list.size());
                            uint32_t got_n = 0;
                            dev.download(sel, got_sel.data(), 4ull * got_sel.size());
                            bool ok = got_sel == want_sel;
                            if (with_list) {
                                dev.download(list, got_list.data(), 4ull * got_list.size());
                                dev.download(cnt, &got_n, 4);
                                ok = ok && got_n == want_n && got_list == want_list;
                            }
                            double us = 0;
                            if (timing) {
                                const int reps = 200;
                                Program t(dev);
                                for (int i = 0; i < reps; i++) t.dispatch(pl, bind, &ps, sizeof ps, 1);
                                t.finish();
                                auto t0 = std::chrono::steady_clock::now();
                                while (seconds_since(t0) < 0.2) t.run();
                                t0 = std::chrono::steady_clock::now();
                                int n = 0;
                                do {
                                    t.run();
                                    n++;
                                } while (seconds_since(t0) < 0.3);
                                us = seconds_since(t0) / n / reps * 1e6;
                            }
                            failed += !ok;
                            if (!ok || timing || only)
                                printf("%s %6u blocks, %s, %-16s %4u lanes%s\n", ok ? "ok  " : "FAIL", n_vis,
                                       kind == 0   ? "scores that differ"
                                       : kind == 1 ? "few values        "
                                                   : "equal scores      ",
                                       kernel.c_str(), lanes, timing ? (": " + std::to_string(us).substr(0, 5) + " us").c_str() : "");
                        }
                    }
                }
        }
    printf("%s: the choice of blocks against the host, %zu sizes from %u to %u blocks, three kinds of scores, every kernel that holds them\n",
           failed ? "FAIL" : "PASS", sizes.size(), sizes.front(), sizes.back());
    return failed ? 1 : 0;
}

// The card's matrix instruction and weights of zero. Batched attention multiplies a tile of 16
// positions' values by a tile of weights, of which those of positions a query does not see are
// zero. A sum should not depend on what a zero is multiplied by; on the RX 7900 XTX it does, in
// its last bit, and by the sign alone (lab notes, item 37). One product of 16x16 tiles, three
// columns of weights zero, and the values under them changed: zeros, the same values a thousand
// times larger, the same values negated, negative zeros. Reports; nothing to pass.
int cmd_test_wmma_zero(int argc, char **argv) {
    std::string device;
    int from = 13;   // the weights of positions from..15 are zero
    for (int i = 0; i < argc; i++)
        if (!strcmp(argv[i], "--device") && i + 1 < argc) device = argv[++i];
        else if (!strcmp(argv[i], "--from") && i + 1 < argc) from = std::clamp(atoi(argv[++i]), 1, 15);
    Device dev(device);
    if (!dev.caps().coop_matrix) {
        printf("skipped: the device has no matrix instructions\n");
        return 0;
    }
    std::mt19937 r(1);
    auto rnd = [&]() { return ((int)(r() % 65536) - 32768) / 32768.0f; };
    // wmma_peak.comp: A (weights: query, position) row-major, then two tiles B (values: position, dimension) column-major
    std::vector<uint16_t> h(768, 0);
    float under[16][16];
    for (int i = 0; i < 16; i++)
        for (int k = 0; k < from; k++) h[i * 16 + k] = fp32_to_fp16(rnd());
    for (int j = 0; j < 16; j++)
        for (int k = 0; k < 16; k++) {
            const float v = rnd();
            h[256 + j * 16 + k] = fp32_to_fp16(v);
            under[j][k] = v;
        }
    Buffer bh = dev.alloc(768 * 2), y = dev.alloc(256 * 4);
    const char *what[5] = {"as they are", "zeros", "a thousand times larger", "negated", "negative zeros"};
    float out[5][256];
    for (int v = 0; v < 5; v++) {
        for (int j = 0; j < 16; j++)
            for (int k = from; k < 16; k++) {
                const float u = under[j][k];
                h[256 + j * 16 + k] = v == 4 ? (uint16_t)0x8000 : fp32_to_fp16(v == 0 ? u : v == 1 ? 0.0f : v == 2 ? 1000.0f * u : -u);
            }
        dev.upload(bh, h.data(), 768 * 2);
        struct {
            uint32_t iters, n_acc;
        } pk{1, 2};
        Program p(dev);
        p.dispatch(dev.pipeline("wmma_peak", {}, 32), {R(bh), W(y)}, &pk, sizeof pk, 1);
        p.finish();
        p.run();
        dev.download(y, out[v], 256 * 4);
        if (!v) continue;
        int nd = 0;
        float worst = 0;
        for (int i = 0; i < 256; i++) {
            nd += memcmp(&out[0][i], &out[v][i], 4) != 0;
            worst = std::max(worst, std::fabs(out[0][i] - out[v][i]) / std::max(1e-30f, std::fabs(out[0][i])));
        }
        printf("the values under the weights of zero %-24s %3d of 256 sums differ, by at most %.1e of their size\n", (std::string(what[v]) + ":").c_str(), nd,
               worst);
    }
    return 0;
}
