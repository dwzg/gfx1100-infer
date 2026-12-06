#include "chat.h"

#include "gguf.h"

#include <stdexcept>

namespace gfx {

ChatFormat detect_chat_format(const GGUF &g) { return detect_chat_format(g.get_str("tokenizer.chat_template")); }

bool is_qwen4_template(const std::string &t) {
    if (t.find("Reasoning effort is set to ' + ") != std::string::npos) return true;
    // as text, or in a string literal with the line break written out
    return t.find("<|im_start|>system\nReasoning effort is set to ") != std::string::npos ||
           t.find("<|im_start|>system\\nReasoning effort is set to ") != std::string::npos;
}

ChatFormat detect_chat_format(const std::string &t) {
    ChatFormat f;
    if (t.find("<|im_start|>") != std::string::npos) {
        f.supported = true;
        f.name = "chatml";
        if (is_qwen4_template(t)) {
            // Qwen 4: <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n first, and
            // replies written <think>reasoning</think>answer. (Qwen 3.8's template has the same
            // words as fixed sentences inside its system message, and is not this format.)
            f.name = "qwen4";
            f.effort = true;
            f.think_tag = true;
        } else f.think_tag = t.find("<think>\\n") != std::string::npos && t.find("enable_thinking") != std::string::npos;
    } else {
        f.name = t.empty() ? "none" : "unrecognised";
    }
    return f;
}

void check_effort(const std::string &effort) {
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off")
        throw std::runtime_error("unknown reasoning effort '" + effort + "' (xhigh, high, low or off)");
}

std::string ChatFormat::start(const std::string &system, bool thinking, const std::string &level) const {
    std::string s;
    if (effort) s = message("system", "Reasoning effort is set to " + (!thinking ? std::string("off") : level.empty() ? std::string("high") : level) + ".");
    if (!system.empty()) s += message("system", system);
    return s;
}
std::string ChatFormat::message(const std::string &role, const std::string &content) const { return "<|im_start|>" + role + "\n" + content + "<|im_end|>\n"; }
std::string ChatFormat::reply_start(bool thinking) const {
    std::string s = "<|im_start|>assistant\n";
    if (effort) s += thinking ? "<think>" : "<think></think>";
    else if (think_tag) s += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return s;
}
std::string ChatFormat::reply_end() const { return "<|im_end|>\n"; }

}  // namespace gfx
