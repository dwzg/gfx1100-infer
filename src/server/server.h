// HTTP server speaking the Anthropic Messages API (POST /v1/messages with streaming, token
// counting, model listing), so that clients written for that API - Claude Code in particular -
// can use a local model.
#pragma once
#include <string>

#include "core/sampler.h"
#include "engine/context.h"
#include "prompt.h"

namespace gfx {

class GpuModel;
class Tokenizer;
class ImageStore;

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;              // if set, requests must present it (x-api-key or Authorization: Bearer)
    std::string model_id = "local";   // the name /v1/models reports
    std::string think = "auto";       // "auto": reason when the request enables thinking; "on"; "off"
    std::string effort;               // "low" / "medium" / "high" / "xhigh"; empty: as the request asks
    bool keep_thinking = true;        // see RenderOptions
    SamplerParams sampling;           // used unless client_sampling and the request sets its own
    bool client_sampling = false;
    int default_max_tokens = 4096;
    bool log_prompts = false;         // write every prompt and reply to stderr
    std::string dump_dir;             // if set, every /v1/messages request body is written there (for debugging a client)
    ContextCache::Options cache;
    bool mtp = false;   // speculative decoding: where lookup has no guess, the first choice of the model's multi-token-prediction block (Qwen 4)
    bool drafter = false;   // the same with a DFlash2 drafter's guesses, several tokens long (Muse Glimmer)
    // Speculative decoding: guess the next tokens where the last `lookup` repeat something in the
    // context (0: off). -1: 4, or 12 beside a drafter, whose guesses are better than what follows
    // a short match, but which sees only the end of the context.
    int lookup = -1;
    // Reasoning tokens after which the server writes the end of the reasoning itself, so that the reply's answer still
    // fits: three quarters of the request's max_tokens, at most this many if positive; 0: never. A request's own thinking budget lowers it.
    int think_budget = -1;
    // Steps repeated at the end of a conversation (core/chat.h, trailing_repeat): from repeat_note times on the model is
    // told so in a note after the last tool result; at repeat_stop times the server answers in its place. 0: not.
    int repeat_note = 3, repeat_stop = 10;
    int idle_exit = 0;   // seconds without a connection after which the server exits, giving the card back (0: never)
    ImageStore *images = nullptr;   // the model sees images (Qwen 4 with its vision tower)
};

// Serves until interrupted (SIGINT / SIGTERM) or idle for opt.idle_exit seconds. Returns a process exit code.
int serve(GpuModel &model, const Tokenizer &tok, const ChatTemplate &tmpl, const ServerOptions &opt);

}   // namespace gfx
