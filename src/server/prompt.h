// Turns a Messages API request into the prompt the model was trained on, and a reply back into
// the canonical text of an assistant message.
//
// Models ship their chat format as a Jinja template. Rather than interpreting it, the formats in
// use are recognised from the template (ChatML with tool calls written either as JSON or as
// <function=...><parameter=...> blocks) and the fixed text around the tool list is read out of it.
#pragma once
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/json.h"

namespace gfx {

class GGUF;

struct ChatTemplate {
    bool supported = false;
    std::string problem;                    // why not, if not supported
    // ChatML: <|im_start|>role ... <|im_end|> (Qwen and many others). Inkling: its own typed messages,
    // <|message_ROLE|><|content_KIND|> ... <|end_message|>. Qwen 4: ChatML with a first system turn
    // that sets the reasoning effort, replies written <think>...</think> without line breaks, and
    // a tool turn per tool result. Mistral (Mistral 5 Nano; mistral_common's tokenizer v15):
    // [SYSTEM_PROMPT]...[/SYSTEM_PROMPT], [INST]...[/INST], replies [THINK]...[/THINK]text, tool
    // calls [TOOL_CALLS]name[ARGS]{...}, results [TOOL_RESULTS]...[/TOOL_RESULTS]. Muse (Muse
    // Glimmer): messages <|start|>role[ to=recipient]<|message|>...<|eot|>, the reply a series of
    // them to "self" (reasoning), "commentary" or "user" (text) or a tool (an <atem:function_calls>
    // block), each but the last ended by <|eom|>; results <|start|>tool name<|message|><tool_output>.
    enum class Family { ChatML, Inkling, Qwen4, Mistral, Muse } family = Family::ChatML;
    std::string body_end;                   // text that ends a reply and is part of the message itself (Inkling's end-of-sampling token)
    enum class ToolStyle { Json, Xml } tool_style = ToolStyle::Json;
    bool tools_first = false;               // the tool list comes before the system text
    bool trim = false;                      // message text is trimmed
    bool reasoning = false;                 // the model writes <think>...</think> before answering
    bool think_open = false;                // the prompt itself opens <think> when reasoning is on
    std::string tools_head, tools_tail;     // text before / after the tool list
    std::string effort_high, effort_low;    // reasoning-effort instructions, if the template has any
    std::string default_system;             // the system text the template supplies when a request has none
    std::string think_end = "</think>";     // what ends the reasoning (the server writes it when the budget runs out)
    std::string text_open;                  // what opens the reply's text, if anything does (Muse: a message to the user)
    std::string identity, cutoff;           // Muse: the first line of its system message, its knowledge cutoff
    std::string describe() const;

    static ChatTemplate from_text(const std::string &jinja);
    static ChatTemplate detect(const GGUF &g);
};

// Text assembled from markup and quoted material. The quoted ranges are tokenised as plain text,
// so a file that contains "<|im_end|>" cannot end a message.
struct MarkedText {
    std::string s;
    std::vector<std::pair<size_t, size_t>> literal;
    MarkedText &markup(std::string_view t) {
        s += t;
        return *this;
    }
    MarkedText &quote(std::string_view t) {
        if (t.empty()) return *this;
        if (!literal.empty() && literal.back().second == s.size()) literal.back().second += t.size();
        else literal.emplace_back(s.size(), s.size() + t.size());
        s += t;
        return *this;
    }
    MarkedText &append(const MarkedText &o) {
        for (auto [b, e] : o.literal) literal.emplace_back(b + s.size(), e + s.size());
        s += o.s;
        return *this;
    }
};

struct RenderOptions {
    bool thinking = false;          // let the model reason before answering
    std::string effort;             // "low", "medium", "high" or "xhigh" (empty: the template's default)
    // Keep the reasoning of every earlier assistant message in the prompt. This keeps the prompt
    // of a growing conversation append-only, which is what lets processed context be reused.
    bool keep_thinking = true;
    // The model sees images (Qwen 4 with its vision tower): an image block becomes
    // <|vision_start|><|image_pad|><|vision_end|> where it is, and the block goes into its piece's
    // `images`; the server puts the image's tokens in place of the pad. Otherwise it is a note that
    // says the image cannot be seen.
    bool images = false;
};

struct Prompt {
    // The prompt in order. A `body` piece is the text of an earlier assistant message between
    // "<|im_start|>assistant\n" and "<|im_end|>": the server substitutes the exact tokens the
    // model generated for it when it still has them.
    struct Piece {
        MarkedText text;
        bool body = false;
        std::vector<const Json *> images;   // its image blocks in order, one per <|image_pad|> (they point into the request)
    };
    std::vector<Piece> pieces;
    bool has_system = false;        // pieces[0] is the system message
    size_t tools_bytes = 0;         // bytes of pieces[0] up to the end of the tool list (0: not applicable)
    size_t mark_pieces = 0;         // the ends of this many leading pieces are worth a checkpoint (Inkling: tools, system text)
    MarkedText reply_prefix;        // how the reply's body starts (already part of the prompt)
    std::string fed_to_parser;      // the part of reply_prefix the reply parser must see (a forced tool call)
    // The reply starts with one of these and then recipient_end (Muse, tool_choice "any").
    std::vector<std::string> recipients;
    std::string recipient_end;
    bool starts_reasoning = false;  // the reply starts inside <think>
    std::string text() const;
};

// Whether the reply must not call a tool: `tool_choice` none, or the last message asks for text
// only the way Claude Code does when it compacts a conversation ("Do NOT call any tools"), with all
// its tools still in the request. The prompt stays the same either way (and so does its cache).
bool tools_forbidden(const Json &request);

// Throws std::runtime_error on malformed requests.
Prompt render_prompt(const ChatTemplate &t, const Json &request, const RenderOptions &o);
// Canonical body of an assistant message with these content blocks (thinking, text, tool_use).
MarkedText render_assistant_body(const ChatTemplate &t, const Json &content, bool with_reasoning);

}  // namespace gfx
