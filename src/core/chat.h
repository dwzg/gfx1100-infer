// Chat prompt formatting. Models ship a Jinja template; rather than interpreting it, the known
// formats are recognised from it and produced directly.
#pragma once
#include <string>

namespace gfx {

class GGUF;
class Json;

struct ChatFormat {
    bool supported = false;   // ChatML-style templates (<|im_start|>role ... <|im_end|>) and Mistral's
    bool think_tag = false;   // the template opens the reply with <think> (reasoning models)
    bool effort = false;      // Qwen 4: a first system turn sets the reasoning effort; <think> without newlines
    bool mistral = false;     // Mistral ([INST] turns, model settings with the effort; the reply opens [THINK] itself)
    bool muse = false;        // Muse (<|start|>role<|message|>...<|eot|>; the reply writes its own recipients)
    std::string name;
    std::string identity, cutoff;   // Muse: the first line of its system message, its knowledge cutoff (from the template)

    // What opens a conversation: the reasoning effort, if the format has one, then the system
    // prompt, if there is one. effort is xhigh, high, low or off; empty means high. With thinking
    // off it is always off.
    std::string start(const std::string &system, bool thinking, const std::string &effort = "") const;
    // One complete message.
    std::string message(const std::string &role, const std::string &content) const;
    // What follows the last message to make the model answer. With thinking off, reasoning models
    // get an empty reasoning block so they answer directly.
    std::string reply_start(bool thinking) const;
    // What closes a reply before the next message.
    std::string reply_end() const;
};

// The end of a Messages API conversation, read as steps (the tool calls of an assistant message
// and the results that came back): the last `period` steps have now been made `times` times in
// a row, with the same calls and the same results. A model that copies its last step from the
// context does this without end: 262 times the same grep, or two calls in turn. times < 2: the
// end repeats nothing. Reasoning, text and the ids of the calls are not compared, and a result's
// lines count in any order.
struct Repeat {
    int period = 0, times = 0;
};
Repeat trailing_repeat(const Json &messages, int max_period = 4);
// The messages with a note for the model after the last tool results, saying so.
Json with_repeat_note(const Json &messages, Repeat r);

// Whether a chat template's text is Qwen 4's format: a system turn that opens with the
// reasoning effort. The official template writes the level as a variable; rewritten ones that
// fine-tunes ship say it as plain text at the start of the turn.
bool is_qwen4_template(const std::string &chat_template);

// Muse's system message, the text between <|start|>system<|message|> and <|eot|>: identity,
// knowledge cutoff, today's date, the system prompt, the tool definitions, the reasoning strength
// (effort low, medium, high or xhigh; anything else is xhigh, the template's default, and without
// thinking it is low), the recipients a message may have (first_tool: the first tool's name).
std::string muse_system(const ChatFormat &f, const std::string &system, const std::string &tool_defs, const std::string &first_tool, bool thinking,
                        const std::string &effort);

ChatFormat detect_chat_format(const GGUF &g);
ChatFormat detect_chat_format(const std::string &chat_template);   // from the template's text

// The reasoning effort levels the Qwen 4 format knows; throws for any other.
void check_effort(const std::string &effort);

}  // namespace gfx
