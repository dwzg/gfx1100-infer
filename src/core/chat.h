// Chat prompt formatting. Models ship a Jinja template; rather than interpreting it, the known
// formats are recognised from it and produced directly.
#pragma once
#include <string>

namespace gfx {

class GGUF;

struct ChatFormat {
    bool supported = false;   // only ChatML-style templates (<|im_start|>role ... <|im_end|>) so far
    bool think_tag = false;   // the template opens the reply with <think> (reasoning models)
    bool effort = false;      // Qwen 4: a first system turn sets the reasoning effort; <think> without newlines
    std::string name;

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

// Whether a chat template's text is Qwen 4's format: a system turn that opens with the
// reasoning effort. The official template writes the level as a variable; rewritten ones that
// fine-tunes ship say it as plain text at the start of the turn.
bool is_qwen4_template(const std::string &chat_template);

ChatFormat detect_chat_format(const GGUF &g);
ChatFormat detect_chat_format(const std::string &chat_template);   // from the template's text

// The reasoning effort levels the Qwen 4 format knows; throws for any other.
void check_effort(const std::string &effort);

}  // namespace gfx
