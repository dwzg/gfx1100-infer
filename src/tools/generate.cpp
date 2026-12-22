// gfxi: run, chat and serve.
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
#include "core/video.h"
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

int cmd_run(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr,
                "usage: gfxi run <model.gguf> -p <prompt | @file> [-n tokens] [--chat [--system S] [--no-think] [--effort xhigh|high|low|off]]\n"
                "                [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N|max] [--reserve GiB] [--threads N]\n"
                "                [--device gpu|cpu|<name>] [--kv8] [--batch N] [--logits out.f32]\n"
                "                [--save-state file] [--load-state file]   keep / reuse a processed prompt\n"
                "                [--lookup N]   guess the next tokens where the last N repeat something in the context (GPU; same output, faster on copied "
                "text)\n"
                "                [--mtp | --no-mtp]  Qwen 4: guess the token after the next with the model's own prediction block (GPU; faster).\n"
                "                               Default: on where the context still fits beside the block (0.55 GiB)\n"
                "                [--draft F]    guess with a DFlash2 drafter, a small model of its own (Muse Glimmer; GPU; same output, faster)\n"
                "                [--near X]     report tokens whose two largest logits are closer than X\n"
                "                [--mmproj vision.gguf --image FILE ...] [--image-tokens N]   images (PNG or JPEG; Qwen 4, Muse Glimmer) before the prompt's "
                "text,\n"
                "                               or where it writes <|image_pad|> (Muse: <|patch|>); at most N tokens per image (default 2048,\n"
                "                               Muse Glimmer 1024)\n"
                "                [--video FILE ...]   videos (Muse Glimmer; needs ffmpeg): two frames a second, up to 256 tokens a second; before the text,\n"
                "                               or, after the images, where it writes <|vid_start|><|patch|><|vid_end|>\n"
                "                [--image-min-tokens N]   smaller images are enlarged to N tokens (default 64, the model's processor)\n"
                "                [--vision-cpu]  the vision tower on the CPU\n");
        return 2;
    }
    std::string prompt, logits_path, save_path, load_path, system_prompt, effort, device = "gpu";
    bool think = true;
    int n_predict = 64, n_ctx = 0, threads = (int)std::thread::hardware_concurrency();
    float near = 0;
    bool chat = false, kv8 = false, ctx_max = false;
    std::string mmproj;
    std::vector<std::string> images, videos;
    int image_tokens = k_default_image_tokens, image_min_tokens = 0;
    bool vision_cpu = false;
    std::string draft_file;
    double reserve_gib = 0.25;
    int batch = 0, lookup_n = 0;
    int mtp = GpuModel::k_mtp_auto;   // guesses from the model's own multi-token-prediction block (Qwen 4): where the memory allows, unless told
    SamplerParams sp;
    sp.temperature = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "-p") prompt = read_arg_text(next());
        else if (a == "-n") n_predict = atoi(next());
        else if (a == "--chat") chat = true;
        else if (a == "--system") system_prompt = read_arg_text(next());
        else if (a == "--no-think") think = false;
        else if (a == "--effort") {
            effort = next();
            check_effort(effort);
            think = effort != "off";
        } else if (a == "--temp") sp.temperature = (float)atof(next());
        else if (a == "--top-k") sp.top_k = atoi(next());
        else if (a == "--top-p") sp.top_p = (float)atof(next());
        else if (a == "--seed") sp.seed = strtoull(next(), nullptr, 10);
        else if (a == "--ctx") {
            std::string v = next();
            if (v == "max") ctx_max = true;
            else n_ctx = atoi(v.c_str());
        } else if (a == "--reserve") reserve_gib = atof(next());
        else if (a == "--threads") threads = atoi(next());
        else if (a == "--logits") logits_path = next();
        else if (a == "--device") device = next();
        else if (a == "--kv8") kv8 = true;
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--save-state") save_path = next();
        else if (a == "--load-state") load_path = next();
        else if (a == "--lookup") lookup_n = atoi(next());
        else if (a == "--draft") draft_file = next();
        else if (a == "--near") near = (float)atof(next());   // report tokens whose two largest logits are closer than this
        else if (a == "--mtp") mtp = GpuModel::k_mtp_on;
        else if (a == "--no-mtp") mtp = GpuModel::k_mtp_off;
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--image") images.push_back(next());
        else if (a == "--video") videos.push_back(next());
        else if (a == "--image-tokens") image_tokens = atoi(next());
        else if (a == "--image-min-tokens") image_min_tokens = atoi(next());
        else if (a == "--vision-cpu") vision_cpu = true;
        else throw std::runtime_error("unknown option " + a);
    }
    if ((!save_path.empty() || !load_path.empty()) && device == "cpu") throw std::runtime_error("saved contexts need the GPU path");
    GGUF g, draft_g;
    g.open(argv[0]);
    if (!draft_file.empty()) draft_g.open(draft_file);
    const bool inkling = is_inkling(g), qwen4 = is_qwen4(g), nemo = is_nemochonk(g);
    ModelDesc desc;
    InklingDesc idesc;
    Qwen4Desc qdesc;
    NemoDesc ndesc;
    if (nemo) {
        ndesc = describe_nemochonk(g);
        desc.name = ndesc.name;
    } else if (inkling) {
        idesc = describe_inkling(g);
        desc.name = idesc.name;
    } else if (qwen4) {
        qdesc = describe_qwen4(g);
        desc.name = qdesc.name;
    } else desc = describe_model(g);
    Tokenizer tok(g);
    if (!images.empty() && (mmproj.empty() || !sees_images(g)))
        throw std::runtime_error("--image needs a Qwen 4 or Muse Glimmer model and its vision file (--mmproj)");
    if (!videos.empty() && (mmproj.empty() || g.architecture != "muse-glimmer"))
        throw std::runtime_error("--video needs a Muse Glimmer model and its vision file (--mmproj)");
    // Images go where the prompt writes <|image_pad|>, or else before its text.
    if ((!images.empty() || !videos.empty()) && !has_image_place(prompt)) {
        std::string pads;
        for (size_t i = 0; i < images.size(); i++) pads += image_markup(tok);
        for (size_t i = 0; i < videos.size(); i++) pads += "<|vid_start|><|patch|><|vid_end|>";
        prompt = pads + prompt;
    }
    if (chat && inkling) {
        // Inkling's own message format: a system note sets the thinking effort, the model opens its reply itself.
        prompt = (system_prompt.empty() ? "" : "<|message_system|><|content_text|>" + system_prompt + "<|end_message|>") +
                 "<|message_system|><|content_text|>Thinking effort level: " + (think ? "0.9" : "0") + "<|end_message|><|message_user|><|content_text|>" +
                 prompt + "<|end_message|>";
    } else if (chat) {
        ChatFormat cf = detect_chat_format(g);
        if (!cf.supported) throw std::runtime_error("this model's chat template (" + cf.name + ") is not supported; pass the full prompt with -p instead");
        prompt = cf.start(system_prompt, think, effort) + cf.message("user", prompt) + cf.reply_start(think);
    }
    // When continuing a saved context the prompt is appended to it, so no start-of-text token.
    std::vector<int32_t> ids = tok.encode(prompt, load_path.empty(), true);
    if (ids.empty() && load_path.empty()) throw std::runtime_error("the prompt is empty");
    // The vision tower first, on the card before the language model (see VisionSide).
    std::unique_ptr<Device> dev;
    std::unique_ptr<VisionSide> vis;
    if (!mmproj.empty()) {
        if (device != "cpu") dev = std::make_unique<Device>(device == "gpu" ? "" : device);
        vis = load_vision(mmproj, vision_cpu ? nullptr : dev.get(), image_tokens, threads, qwen4 ? qdesc.n_embd : desc.n_embd, image_min_tokens);
        std::vector<std::vector<int32_t>> media;
        for (const std::string &f : images) {
            const std::vector<uint8_t> b = read_file_bytes(f);
            const int slot = vis->store->add(b.data(), b.size());
            media.push_back(vis->store->tokens(slot));
            int gw, gh;
            vis->store->grid(slot, gw, gh);
            fprintf(stderr, "[image %s: %d x %d tokens]\n", f.c_str(), gw, gh);
        }
        for (const std::string &f : videos) {
            const auto tv = std::chrono::steady_clock::now();
            media.push_back(video_tokens(f, tok, *vis->store));
            fprintf(stderr, "[video %s: %zu tokens, read in %.2f s]\n", f.c_str(), media.back().size(), seconds_since(tv));
        }
        const int32_t pad = image_pad_token(tok);
        if (pad < 0) throw std::runtime_error("this model's vocabulary has no token for images");
        expand_media(ids, pad, media);
    }
    if (n_ctx <= 0 && !load_path.empty()) ctx_max = true;
    if (n_ctx <= 0) n_ctx = (int)ids.size() + n_predict + 1;
    std::unique_ptr<RefModel> ref;
    std::unique_ptr<InklingRef> iref;
    std::unique_ptr<Qwen4Ref> qref;
    std::unique_ptr<NemoRef> nref;
    std::unique_ptr<GpuModel> gpu;
    std::function<const std::vector<float> &(const int32_t *, int)> eval;
    if (nemo && device == "cpu") {
        fprintf(stderr,
                "[reference CPU path] %s: %d blocks (%d attention, %d with experts), %d residual streams, %d of %d experts per token, %d prompt tokens\n",
                ndesc.name.c_str(), ndesc.n_layer, ndesc.n_attn_layers(), ndesc.n_moe_layers(), ndesc.n_stream, ndesc.n_expert_used, ndesc.n_expert,
                (int)ids.size());
        nref = std::make_unique<NemoRef>(g, ndesc, n_ctx, threads);
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return nref->eval(t, n); };
    } else if (qwen4 && device == "cpu") {
        fprintf(stderr, "[reference CPU path] %s: %d layers (%d attention), %d residual streams, %d of %d experts per token, %d prompt tokens\n",
                qdesc.name.c_str(), qdesc.n_layer, qdesc.n_attn_layers(), qdesc.n_stream, qdesc.n_expert_used, qdesc.n_expert, (int)ids.size());
        qref = std::make_unique<Qwen4Ref>(g, qdesc, n_ctx, threads);
        if (vis) qref->set_media(vis->store.get());
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return qref->eval(t, n); };
    } else if (inkling && device == "cpu") {
        fprintf(stderr, "[reference CPU path] %s: %d layers in %d cache slots (%d attend to everything), %d of %d experts per token, %d prompt tokens\n",
                idesc.name.c_str(), idesc.n_layer, idesc.n_slots(), idesc.n_full_slots(), idesc.n_expert_used, idesc.n_expert, (int)ids.size());
        iref = std::make_unique<InklingRef>(g, idesc, n_ctx, threads);
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return iref->eval(t, n); };
    } else if (device == "cpu") {
        fprintf(stderr, "[reference CPU path] %s: %d layers (%d full attention), %d prompt tokens\n", desc.name.c_str(), desc.n_layer, desc.n_attn_layers(),
                (int)ids.size());
        ref = std::make_unique<RefModel>(g, desc, n_ctx, threads);
        if (vis) ref->set_media(vis->store.get());
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return ref->eval(t, n); };
    } else {
        if (!dev) dev = std::make_unique<Device>(device == "gpu" ? "" : device);
        fprintf(stderr, "[%s] loading %s ...\n", dev->caps().name.c_str(), desc.name.c_str());
        gpu = make_engine(*dev, g, ctx_max ? 0 : n_ctx, kv8, reserve_gib, batch, true, mtp, draft_file.empty() ? nullptr : &draft_g);
        if (vis) gpu->set_media(vis->store.get());
        if (mtp == GpuModel::k_mtp_on && !gpu->has_draft()) fprintf(stderr, "[--mtp: this model has no multi-token-prediction block]\n");
        if (!gpu->draft_note().empty()) fprintf(stderr, "[%s]\n", gpu->draft_note().c_str());
        if (!gpu->nm_note().empty()) fprintf(stderr, "[%s]\n", gpu->nm_note().c_str());
        if (gpu->card_ctx() < gpu->n_ctx())
            fprintf(stderr, "[of the context, the caches of %d tokens are on the card (the newest) and of %d in system memory: slower the deeper]\n",
                    gpu->card_ctx(), gpu->n_ctx() - gpu->card_ctx());
        if (dev->caps().coop_matrix)
            fprintf(stderr, "[matrix instructions verified for: %s]\n", gpu->wmma_report().empty() ? "(disabled)" : gpu->wmma_report().c_str());
        if ((int)ids.size() >= gpu->n_ctx())
            throw std::runtime_error("the prompt (" + std::to_string(ids.size()) + " tokens) does not fit the context (" + std::to_string(gpu->n_ctx()) + ")");
        fprintf(stderr, "[%s] weights %.2f GiB, context %d tokens (%s cache, %.2f GiB), %zu dispatches and %zu sync points per token, %d prompt tokens\n",
                dev->caps().name.c_str(), gpu->weight_bytes() / 1073741824.0, gpu->n_ctx(), kv8 ? "8-bit" : "half-precision", gpu->state_bytes() / 1073741824.0,
                gpu->dispatches_per_token(), gpu->barriers_per_token(), (int)ids.size());
        eval = [&](const int32_t *t, int n) -> const std::vector<float> & { return gpu->eval(t, n); };
    }
    Sampler sampler(sp);
    // The logits as the sampler reads them: from the card only the blocks that hold its candidates
    // (two for --near's second largest), where the engine can send those.
    const std::vector<float> *cpu_logits = nullptr;
    auto eval_view = [&](const int32_t *t, int n) -> LogitView {
        if (gpu) return gpu->eval_view(t, n);
        cpu_logits = &eval(t, n);
        return {(int)cpu_logits->size(), cpu_logits->data()};
    };
    if (gpu) {
        const int need = sampler.blocks_needed() == 0 ? 0 : std::max(sampler.blocks_needed(), near > 0 ? 2 : 1);
        if (need > 0 && need <= gpu->top_max()) gpu->top_blocks(need);
    }
    std::vector<int32_t> history;
    if (!load_path.empty()) {
        auto tl = std::chrono::steady_clock::now();
        history = gpu->load_state(load_path);
        fprintf(stderr, "[restored %d tokens of context from %s in %.1f s]\n", gpu->n_past(), load_path.c_str(), seconds_since(tl));
        if (gpu->n_past() + (int)ids.size() >= gpu->n_ctx()) throw std::runtime_error("the saved context plus the prompt does not fit the context");
    }
    auto t0 = std::chrono::steady_clock::now();
    const LogitView first = ids.empty() ? gpu->view() : eval_view(ids.data(), (int)ids.size());
    auto t1 = std::chrono::steady_clock::now();
    if (vis && !(images.empty() && videos.empty())) fprintf(stderr, "[images encoded in %.2f s, part of the prompt's time]\n", vis->store->encode_seconds());
    if (!save_path.empty()) {
        history.insert(history.end(), ids.begin(), ids.end());
        gpu->save_state(save_path, history);
        fprintf(stderr, "[saved %d tokens of context to %s]\n", gpu->n_past(), save_path.c_str());
    }
    if (!logits_path.empty()) {
        const std::vector<float> &all = gpu ? gpu->logits() : *cpu_logits;
        FILE *f = fopen(logits_path.c_str(), "wb");
        if (!f || fwrite(all.data(), 4, all.size(), f) != all.size()) throw std::runtime_error("cannot write " + logits_path);
        fclose(f);
    }
    std::string pending;
    int n_gen = 0, n_guessed = 0, n_right = 0, n_guesses = 0;
    auto emit = [&](int32_t t) {
        pending += tok.piece(t);
        size_t ok = utf8_complete_prefix(pending);
        fwrite(pending.data(), 1, ok, stdout);
        fflush(stdout);
        pending.erase(0, ok);
        n_gen++;
    };
    // Speculative decoding by lookup (see core/lookup.h): the sampler is asked for every token
    // in the same order as without it, so the text is the same.
    Lookup lookup(lookup_n);
    const bool guessing = lookup_n > 0 && gpu && gpu->guess_max() > 1;
    if (guessing) {
        for (int32_t t : history) lookup.push(t);
        if (save_path.empty())
            for (int32_t t : ids) lookup.push(t);
    }
    // The same with the model's own guess, where lookup has none: the prediction block's first
    // choice for the token after the one just sampled, checked together with it.
    const bool drafting = gpu && gpu->has_draft() && gpu->guess_max() > 1;
    // Or with a drafter's guess, of several tokens, of which it says how many are worth checking.
    const bool drafter = gpu && gpu->has_drafter();
    int n_drafts = 0, n_drafts_right = 0, n_drafted = 0;
    int run_len = 4;   // tokens per guess: 4, then twice as many after every guess that held, up to what the engine takes
    // --near: where a text can go another way. A pass of several tokens rounds differently from a
    // pass of one, and of two logits this close either can be the larger.
    int n_picked = 0;
    auto pick = [&](const LogitView &lg) {
        const int32_t t = sampler.sample(lg);
        if (near > 0) {
            const int32_t a = argmax(lg);
            const float second = runner_up(lg, a);
            float la = 0;
            if (lg.all) la = lg.all[a];
            else
                for (int i = 0; i < lg.n_blocks; i++)
                    if (lg.block[i] == a / k_logit_block) la = lg.value[i * k_logit_block + a % k_logit_block];
            if (la - second < near) fprintf(stderr, "[near: token %d, the two largest logits %.4f and %.4f, %.1e apart]\n", n_picked, la, second, la - second);
        }
        n_picked++;
        return t;
    };
    for (int32_t t = pick(first); n_gen < n_predict && !tok.is_eog(t);) {
        emit(t);
        if (n_gen >= n_predict) break;
        int32_t group[16] = {t};
        int n = 1;
        if (guessing) {
            n += lookup.guess(t, group + 1, std::min(run_len, gpu->guess_max()) - 1);
            for (int i = 1; i < n; i++)
                if (tok.is_eog(group[i]) || n_gen + i > n_predict) {
                    n = i;
                    break;
                }
            lookup.push(t);
        }
        bool from_block = false;
        if (n == 1 && drafting && n_gen + 1 <= n_predict && gpu->n_past() + 2 <= gpu->n_ctx()) {
            group[1] = gpu->draft_top(t);
            if (!tok.is_eog(group[1])) {
                n = 2;
                from_block = true;
            }
        }
        if (n == 1 && drafter && n_gen + 1 <= n_predict && gpu->n_past() + 2 <= gpu->n_ctx()) {
            n += gpu->draft_tokens(t, group + 1, std::min(n_predict - n_gen, gpu->n_ctx() - gpu->n_past() - 1));
            for (int i = 1; i < n; i++)
                if (tok.is_eog(group[i])) n = i;
            from_block = n > 1;
        }
        if (n == 1) {
            t = pick(eval_view(&t, 1));
            continue;
        }
        std::vector<int32_t> out;
        const int kept = gpu->eval_guess(group, n, pick, out);
        if (from_block) {
            n_drafts++;
            n_drafted += n - 1;
            if (drafter) gpu->draft_result(kept - 1, n - 1);
            n_drafts_right += kept - 1;
            for (int i = 1; i < kept; i++) {
                emit(group[i]);
                lookup.push(group[i]);
            }
            t = out[kept - 1];
            continue;
        }
        n_guesses++;
        n_guessed += n - 1;
        n_right += kept - 1;
        lookup.result(kept - 1, n - 1);
        for (int i = 1; i < kept; i++) {
            emit(group[i]);
            lookup.push(group[i]);
        }
        run_len = kept == n ? std::min(2 * run_len, gpu->guess_max()) : 4;
        t = out[kept - 1];
    }
    if (guessing) fprintf(stderr, "[lookup: %d guesses of %d tokens in all, %d right]\n", n_guesses, n_guessed, n_right);
    if (drafter) fprintf(stderr, "[draft: %d guesses of %d tokens in all, %d right]\n", n_drafts, n_drafted, n_drafts_right);
    if (drafting) fprintf(stderr, "[mtp: %d guesses, %d right]\n", n_drafts, n_drafts_right);
    fwrite(pending.data(), 1, pending.size(), stdout);
    printf("\n");
    auto t2 = std::chrono::steady_clock::now();
    double pre = std::chrono::duration<double>(t1 - t0).count(), gen = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "[prompt %d tokens in %.2f s, generated %d tokens in %.2f s (%.2f tok/s)]\n", (int)ids.size(), pre, n_gen, gen,
            n_gen > 1 ? (n_gen - 1) / gen : 0.0);
    return 0;
}

// Interactive chat: one line of input per turn, the context is kept between turns.
int cmd_chat(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "usage: gfxi chat <model.gguf> [--system S] [--no-think] [--effort xhigh|high|low|off] [-n max reply tokens]\n"
                        "                 [--ctx N|max] [--reserve GiB] [--kv8]\n"
                        "                 [--temp T] [--top-k K] [--top-p P] [--seed S] [--batch N] [--device name]\n"
                        "                 [--load-state file]   start from a saved context (for example a long document)\n");
        return 2;
    }
    GGUF g;
    g.open(argv[0]);
    const bool inkling = is_inkling(g);
    const std::string model_name = g.get_str("general.name");
    Tokenizer tok(g);
    ChatFormat cf = detect_chat_format(g);
    if (!cf.supported && !inkling) throw std::runtime_error("this model's chat template (" + cf.name + ") is not supported");
    const ChatTemplate tmpl = ChatTemplate::detect(g);   // used to read Inkling's replies
    std::string system_prompt, effort, device, load_path;
    bool think = true, kv8 = false, ctx_max = false;
    int n_reply = 2048, n_ctx = 8192, batch = 0;
    double reserve_gib = 0.25;
    // Sampling defaults: what the model file recommends, if it says.
    SamplerParams sp;
    sp.temperature = (float)g.get_float("general.sampling.temp", 0.7);
    sp.top_k = (int)g.get_int("general.sampling.top_k", 20);
    sp.top_p = (float)g.get_float("general.sampling.top_p", 0.8);
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--system") system_prompt = read_arg_text(next());
        else if (a == "--no-think") think = false;
        else if (a == "--effort") {
            effort = next();
            check_effort(effort);
            think = effort != "off";
        } else if (a == "-n") n_reply = atoi(next());
        else if (a == "--ctx") {
            std::string v = next();
            if (v == "max") ctx_max = true;
            else n_ctx = atoi(v.c_str());
        } else if (a == "--reserve") reserve_gib = atof(next());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--temp") sp.temperature = (float)atof(next());
        else if (a == "--top-k") sp.top_k = atoi(next());
        else if (a == "--top-p") sp.top_p = (float)atof(next());
        else if (a == "--seed") sp.seed = strtoull(next(), nullptr, 10);
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--load-state") {
            load_path = next();
            ctx_max = true;
        } else throw std::runtime_error("unknown option " + a);
    }
    Device dev(device);
    fprintf(stderr, "[%s] loading %s ...\n", dev.caps().name.c_str(), model_name.c_str());
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, ctx_max ? 0 : n_ctx, kv8, reserve_gib, batch);
    GpuModel &gpu = *engine;
    if (dev.caps().coop_matrix)
        fprintf(stderr, "[matrix instructions verified for: %s]\n", gpu.wmma_report().empty() ? "(disabled)" : gpu.wmma_report().c_str());
    Sampler sampler(sp);
    if (const int need = sampler.blocks_needed(); need > 0 && need <= gpu.top_max()) gpu.top_blocks(need);
    bool first = true;
    if (!load_path.empty()) {
        gpu.load_state(load_path);
        first = false;
        fprintf(stderr, "[restored %d tokens of context]\n", gpu.n_past());
    }
    fprintf(stderr, "[context %d tokens, %s cache; temperature %.2f, top-k %d, top-p %.2f; end input (Ctrl-D) to quit]\n", gpu.n_ctx(),
            kv8 ? "8-bit" : "half-precision", sp.temperature, sp.top_k, sp.top_p);
    bool reply_open = false;   // the previous reply still needs its closing marker
    std::string line;
    for (;;) {
        fprintf(stderr, "\n> ");
        fflush(stderr);
        line.clear();
        int ch;
        while ((ch = getchar()) != EOF && ch != '\n') line += (char)ch;
        if (ch == EOF && line.empty()) break;
        if (line.empty()) continue;
        std::string text;
        if (inkling) {
            // Inkling's messages: a system note sets the thinking effort; the model opens its reply itself.
            text = reply_open ? "<|content_model_end_sampling|>" : "";
            if (first)
                text += (system_prompt.empty() ? "" : "<|message_system|><|content_text|>" + system_prompt + "<|end_message|>") +
                        "<|message_system|><|content_text|>Thinking effort level: " + (think ? "0.9" : "0") + "<|end_message|>";
            text += "<|message_user|><|content_text|>" + line + "<|end_message|>";
        } else {
            text = reply_open ? cf.reply_end() : "";
            if (first) text += cf.start(system_prompt, think, effort);
            text += cf.message("user", line) + cf.reply_start(think);
        }
        std::vector<int32_t> ids = tok.encode(text, first && !inkling, true);
        first = false;
        if (gpu.n_past() + (int)ids.size() + 1 >= gpu.n_ctx()) {
            fprintf(stderr, "[the context is full: %d of %d tokens used]\n", gpu.n_past(), gpu.n_ctx());
            break;
        }
        auto t0 = std::chrono::steady_clock::now();
        LogitView logits = gpu.eval_view(ids.data(), (int)ids.size());
        double t_prompt = seconds_since(t0);
        std::string pending;
        int n_gen = 0;
        auto t1 = std::chrono::steady_clock::now();
        // Inkling's and Muse's replies are series of messages, Mistral's marks its reasoning with control
        // tokens; show their text, with the reasoning marked.
        const bool parsed = inkling || cf.mistral || cf.muse;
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
            events.clear();
            fflush(stdout);
        };
        while (n_gen < n_reply && gpu.n_past() + 1 < gpu.n_ctx()) {
            int32_t t = sampler.sample(logits);
            if (tok.is_eog(t)) break;
            if (parsed) {
                parser.feed(tmpl.family == ChatTemplate::Family::Muse && tok.is_control(t) ? ReplyParser::marked(tok.piece(t)) : tok.piece(t), events);
                show();
            } else {
                pending += tok.piece(t);
                size_t ok = utf8_complete_prefix(pending);
                fwrite(pending.data(), 1, ok, stdout);
                fflush(stdout);
                pending.erase(0, ok);
            }
            logits = gpu.eval_view(&t, 1);
            n_gen++;
        }
        if (parsed) {
            parser.finish(true, events);
            show();
        } else {
            fwrite(pending.data(), 1, pending.size(), stdout);
            printf("\n");
            fflush(stdout);
        }
        reply_open = true;
        fprintf(stderr, "[%d prompt tokens in %.2f s, %d reply tokens at %.1f tok/s, context %d / %d]\n", (int)ids.size(), t_prompt, n_gen,
                n_gen ? n_gen / seconds_since(t1) : 0.0, gpu.n_past(), gpu.n_ctx());
    }
    return 0;
}

// Messages API server (for Claude Code and other clients of that API).
int cmd_serve(int argc, char **argv) {
    if (argc < 1) {
        fprintf(
            stderr,
            "usage: gfxi serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--model-id NAME]\n"
            "                  [--ctx N|max] [--reserve GiB] [--kv8] [--batch N] [--device name]\n"
            "                  [--think auto|on|off] [--effort low|medium|high|xhigh] [--drop-thinking]\n"
            "                  [--temp T] [--top-k K] [--top-p P] [--client-sampling]\n"
            "                  [--conversations N] [--checkpoints N] [--prompt-cache DIR] [--log-prompts] [--dump-requests DIR]\n"
            "                  [--think-budget N]  end a reply's reasoning after at most N tokens, so that the answer still fits\n"
            "                                 (always after three quarters of the request's max_tokens; 0: never)\n"
            "                  [--repeat-note N] [--repeat-stop N]  tool calls repeated with the same results at the end of a conversation:\n"
            "                                 from N times on the model is told (default 3), at N times the server answers in its place (default 10); 0: not\n"
            "                  [--idle-exit S]  exit after S seconds without a connection, to give the card back (for a service started on demand)\n"
            "                  [--lookup N]   guess the next tokens where the last N repeat something in the context (default 4, with --draft 12; 0: off)\n"
            "                  [--mtp | --no-mtp]  Qwen 4: where lookup has no guess, the model's own prediction block gives one (faster).\n"
            "                                 Default: on where at least 40,960 tokens of context are left beside the block\n"
            "                  [--mmproj vision.gguf] [--image-tokens N]  Qwen 4, Muse Glimmer: see the images of requests (PNG, JPEG), at most N tokens each "
            "(default "
            "2048)\n"
            "                  [--draft F]  guess with a DFlash2 drafter where lookup has no guess (Muse Glimmer; faster; about 1.7 GiB of the card)\n"
            "                  [--vision-cpu]  the vision tower on the CPU (slower; leaves the card's memory to the context)\n");
        return 2;
    }
    ServerOptions so;
    so.sampling.temperature = 0.6f;
    so.sampling.top_k = 20;
    so.sampling.top_p = 0.95f;
    std::string device;
    int n_ctx = 0, batch = 0, mtp = GpuModel::k_mtp_auto;
    bool kv8 = false;
    double reserve_gib = 0.25;
    std::string mmproj, draft_file;
    int image_tokens = k_default_image_tokens;
    bool vision_cpu = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--host") so.host = next();
        else if (a == "--port") so.port = atoi(next());
        else if (a == "--api-key") so.api_key = next();
        else if (a == "--model-id") so.model_id = next();
        else if (a == "--ctx") {
            std::string v = next();
            n_ctx = v == "max" ? 0 : atoi(v.c_str());
        } else if (a == "--reserve") reserve_gib = atof(next());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--batch") batch = atoi(next());
        else if (a == "--device") device = next();
        else if (a == "--think") {
            so.think = next();
            if (so.think != "auto" && so.think != "on" && so.think != "off") throw std::runtime_error("--think takes auto, on or off");
        } else if (a == "--effort") {
            so.effort = next();
            if (so.effort != "low" && so.effort != "medium" && so.effort != "high" && so.effort != "xhigh")
                throw std::runtime_error("--effort takes low, medium, high or xhigh");
        } else if (a == "--drop-thinking") so.keep_thinking = false;
        else if (a == "--temp") so.sampling.temperature = (float)atof(next());
        else if (a == "--top-k") so.sampling.top_k = atoi(next());
        else if (a == "--top-p") so.sampling.top_p = (float)atof(next());
        else if (a == "--client-sampling") so.client_sampling = true;
        else if (a == "--conversations") so.cache.max_conversations = std::max(1, atoi(next()));
        else if (a == "--checkpoints") so.cache.max_checkpoints = std::max(1, atoi(next()));
        else if (a == "--log-prompts") so.log_prompts = true;
        else if (a == "--idle-exit") so.idle_exit = std::max(0, atoi(next()));
        else if (a == "--repeat-note") so.repeat_note = std::max(0, atoi(next()));
        else if (a == "--repeat-stop") so.repeat_stop = std::max(0, atoi(next()));
        else if (a == "--think-budget") so.think_budget = std::max(0, atoi(next()));
        else if (a == "--dump-requests") so.dump_dir = next();
        else if (a == "--prompt-cache") so.cache.store_dir = next();
        else if (a == "--prompt-cache-min") so.cache.store_min_tokens = std::max(1, atoi(next()));
        else if (a == "--lookup") so.lookup = std::max(0, atoi(next()));
        else if (a == "--mtp") mtp = GpuModel::k_mtp_on;
        else if (a == "--no-mtp") mtp = GpuModel::k_mtp_off;
        else if (a == "--draft") draft_file = next();
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--image-tokens") image_tokens = atoi(next());
        else if (a == "--vision-cpu") vision_cpu = true;
        else throw std::runtime_error("unknown option " + a);
    }
    GGUF g, draft_g;
    g.open(argv[0]);
    if (!draft_file.empty()) draft_g.open(draft_file);
    const std::string model_name = g.get_str("general.name");
    Tokenizer tok(g);
    ChatTemplate tmpl = ChatTemplate::detect(g);
    if (!tmpl.supported) throw std::runtime_error("cannot serve this model: " + tmpl.problem);
    if (so.model_id == "local") {
        std::string path = argv[0];
        size_t slash = path.find_last_of('/'), dot = path.rfind(".gguf");
        so.model_id = path.substr(slash == std::string::npos ? 0 : slash + 1,
                                  dot == std::string::npos ? std::string::npos : dot - (slash == std::string::npos ? 0 : slash + 1));
    }
    Device dev(device);
    std::unique_ptr<VisionSide> vis;
    if (!mmproj.empty()) {
        const bool muse = tmpl.family == ChatTemplate::Family::Muse;
        if (!sees_images(g) || (tmpl.family != ChatTemplate::Family::Qwen4 && !muse))
            throw std::runtime_error("--mmproj: images are read for Qwen 4 and Muse Glimmer only");
        vis = load_vision(mmproj, vision_cpu ? nullptr : &dev, image_tokens, (int)std::thread::hardware_concurrency(),
                          muse ? describe_model(g).n_embd : describe_qwen4(g).n_embd);
        image_tokens = vis->store->max_tokens();
        so.images = vis->store.get();
        if (vision_cpu) fprintf(stderr, "[vision: %s, up to %d tokens per image, on the CPU]\n", vis->g.get_str("general.name").c_str(), image_tokens);
        else
            fprintf(stderr, "[vision: %s, up to %d tokens per image, %.2f GiB on the card]\n", vis->g.get_str("general.name").c_str(), image_tokens,
                    GpuVision::card_bytes(vis->d, image_tokens) / 1073741824.0);
    }
    fprintf(stderr, "[%s] loading %s ...\n", dev.caps().name.c_str(), model_name.c_str());
    std::unique_ptr<GpuModel> engine = make_engine(dev, g, n_ctx, kv8, reserve_gib, batch, true, mtp, draft_file.empty() ? nullptr : &draft_g);
    if (vis) engine->set_media(vis->store.get());
    so.mtp = engine->has_draft();
    so.drafter = engine->has_drafter();
    if (so.lookup < 0) so.lookup = so.drafter ? 12 : 4;
    GpuModel &gpu = *engine;
    if (dev.caps().coop_matrix)
        fprintf(stderr, "[matrix instructions verified for: %s]\n", gpu.wmma_report().empty() ? "(disabled)" : gpu.wmma_report().c_str());
    fprintf(stderr, "[%s] weights %.2f GiB, context %d tokens in %d pages (%s cache, %.2f GiB)\n", dev.caps().name.c_str(), gpu.weight_bytes() / 1073741824.0,
            gpu.n_ctx(), gpu.pages_total(), kv8 ? "8-bit" : "half-precision", gpu.state_bytes() / 1073741824.0);
    if (!gpu.draft_note().empty()) fprintf(stderr, "[%s]\n", gpu.draft_note().c_str());
    if (gpu.card_ctx() < gpu.n_ctx())
        fprintf(stderr,
                "[of the context, the caches of %d tokens are on the card (the newest of a conversation) and of %d in system memory: slower the deeper]\n",
                gpu.card_ctx(), gpu.n_ctx() - gpu.card_ctx());
    fprintf(stderr, "[chat format: %s]\n", tmpl.describe().c_str());
    if (gpu.has_recurrent_state())
        fprintf(
            stderr,
            "[each checkpoint of the state outside the paged caches takes %.0f MiB of main memory; up to %d conversations with %d checkpoints each are kept]\n",
            gpu.state_size() / 1048576.0, so.cache.max_conversations, so.cache.max_checkpoints + 2);
    // The context is shared by every conversation the server keeps (the main one, side requests,
    // subagents), so the window announced to the client leaves some of it free.
    const int window = gpu.n_ctx() - std::max(std::min(16384, gpu.n_ctx() / 4), gpu.n_ctx() / 8);
    fprintf(stderr,
            "\nTo use this server from Claude Code, start it with these settings (in the shell, or in the \"env\" block of ~/.claude/settings.json):\n"
            "  ANTHROPIC_BASE_URL=http://%s:%d\n  ANTHROPIC_AUTH_TOKEN=%s\n  ANTHROPIC_MODEL=%s\n  ANTHROPIC_DEFAULT_HAIKU_MODEL=%s\n  "
            "CLAUDE_CODE_SUBAGENT_MODEL=%s\n"
            "  CLAUDE_CODE_MAX_CONTEXT_TOKENS=%d\n  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n\n",
            so.host == "0.0.0.0" || so.host == "::" ? "127.0.0.1" : so.host.c_str(), so.port, so.api_key.empty() ? "local" : "<the --api-key value>",
            so.model_id.c_str(), so.model_id.c_str(), so.model_id.c_str(), window);
    return serve(gpu, tok, tmpl, so);
}
