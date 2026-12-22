#include "chat.h"

#include "gguf.h"
#include "json.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <stdexcept>
#include <vector>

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
    } else if (t.find("[INST]") != std::string::npos && t.find("[MODEL_SETTINGS]") != std::string::npos && t.find("[THINK]") != std::string::npos) {
        f.supported = true;
        f.name = "mistral";
        f.mistral = true;
        f.effort = true;
    } else if (t.find("<|start|>") != std::string::npos && t.find("<|message|>") != std::string::npos && t.find("<atem:function_calls>") != std::string::npos) {
        f.supported = true;
        f.name = "muse";
        f.muse = true;
        f.effort = true;
        // the template's identity line and knowledge cutoff, as it writes them
        auto quoted_after = [&](const std::string &key) {
            size_t a = t.find(key);
            if (a == std::string::npos) return std::string();
            a += key.size();
            const size_t b = t.find('\'', a);
            return b == std::string::npos ? std::string() : t.substr(a, b - a);
        };
        f.identity = quoted_after("namespace(parts=['");
        f.cutoff = quoted_after("cutoff_date | default('");
    } else {
        f.name = t.empty() ? "none" : "unrecognised";
    }
    return f;
}

namespace {

// A tool result for comparing: its lines in sorted order. The same search over a directory tree
// gives its lines in another order from one call to the next, and is still the same result.
std::string result_key(const Json &content) {
    auto lines = [](const std::string &text) {
        std::vector<std::string> l;
        for (size_t at = 0; at <= text.size();) {
            size_t end = std::min(text.find('\n', at), text.size());
            l.push_back(text.substr(at, end - at));
            at = end + 1;
        }
        std::sort(l.begin(), l.end());
        std::string s;
        for (const std::string &x : l) s += x + '\n';
        return s;
    };
    if (content.is_string()) return lines(content.str());
    std::string s;
    for (const Json &b : content.items()) s += b["type"].str() == "text" ? lines(b["text"].str()) : b.dump_sorted();
    return s;
}

}   // namespace

Repeat trailing_repeat(const Json &messages, int max_period) {
    // One string per step; an empty one where the conversation does something else (the user
    // speaks, the model answers without a call), which no repetition reaches across.
    std::vector<std::string> steps;
    const std::vector<Json> &m = messages.items();
    for (size_t i = 0; i < m.size(); i++) {
        if (m[i]["role"].str() == "assistant") {
            std::string calls;
            for (const Json &b : m[i]["content"].items())
                if (b["type"].str() == "tool_use") calls += b["name"].str() + '\0' + b["input"].dump_sorted() + '\0';
            std::string results;
            bool spoke = false;
            if (!calls.empty() && i + 1 < m.size() && m[i + 1]["role"].str() == "user") {
                for (const Json &b : m[i + 1]["content"].items()) {
                    if (b["type"].str() == "tool_result") results += result_key(b["content"]) + (b["is_error"].boolean() ? "\1" : "\0");
                    // text beside the results is the client's (reminders it adds), unless it comes without any
                }
                spoke = results.empty();
                if (!spoke) i++;
            }
            steps.push_back(calls.empty() || results.empty() || spoke ? std::string() : calls + '\2' + results);
        } else steps.push_back(std::string());
    }
    Repeat best;
    const int n = (int)steps.size();
    for (int p = 1; p <= max_period && 2 * p <= n; p++) {
        bool whole = true;
        for (int k = 0; k < p; k++) whole &= !steps[n - 1 - k].empty();
        if (!whole) break;
        int times = 1;
        while ((times + 1) * p <= n) {
            bool same = true;
            for (int k = 0; k < p && same; k++) same = steps[n - 1 - k] == steps[n - 1 - k - times * p];
            if (!same) break;
            times++;
        }
        if (times >= 2 && times * p > best.times * best.period) best = {p, times};
    }
    return best;
}

Json with_repeat_note(const Json &messages, Repeat r) {
    const std::vector<Json> &m = messages.items();
    if (m.empty() || r.times < 2) return messages;
    std::string note = "<system-reminder>\n";
    if (r.period == 1) note += "The last " + std::to_string(r.times) + " tool calls were identical and returned the same result each time.";
    else
        note += "The last " + std::to_string(r.period * r.times) + " tool calls are the same " + std::to_string(r.period) + " calls made " +
                std::to_string(r.times) + " times over, with the same results each time.";
    note += " Calling again will return the same again, so do not repeat: work with the results you have, take a different step, or say what blocks you. "
            "(This note is from the server that runs the model, not from the user.)\n</system-reminder>";
    Json content = Json::array();
    const Json &old = m.back()["content"];
    if (old.is_string()) content.push(Json::object().set("type", "text").set("text", old.str()));
    else
        for (const Json &b : old.items()) content.push(b);
    content.push(Json::object().set("type", "text").set("text", note));
    Json last = m.back();
    last.set("content", std::move(content));
    Json out = Json::array();
    for (size_t i = 0; i + 1 < m.size(); i++) out.push(m[i]);
    out.push(std::move(last));
    return out;
}

void check_effort(const std::string &effort) {
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off")
        throw std::runtime_error("unknown reasoning effort '" + effort + "' (xhigh, high, low or off)");
}

std::string muse_system(const ChatFormat &f, const std::string &system, const std::string &tool_defs, const std::string &first_tool, bool thinking,
                        const std::string &effort) {
    std::vector<std::string> parts;
    if (!f.identity.empty()) parts.push_back(f.identity);
    if (!f.cutoff.empty()) parts.push_back("Knowledge cutoff: " + f.cutoff + ".");
    {
        char date[32];
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
        localtime_r(&now, &tm);
        std::strftime(date, sizeof date, "%Y-%m-%d", &tm);
        parts.push_back(std::string("Current date: ") + date + ".");
    }
    if (!system.empty()) parts.push_back(system);
    if (!tool_defs.empty()) parts.push_back(tool_defs);
    std::string lower = system;
    for (char &c : lower) c = (char)std::tolower((unsigned char)c);
    if (lower.find("reasoning strength:") == std::string::npos) {
        const char *n = !thinking || effort == "low" || effort == "off" ? "8" : effort == "medium" ? "32" : effort == "high" ? "256" : "512";
        parts.push_back(std::string("Reasoning strength: ") + n + ".");
    }
    std::string r = "Use the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the "
                    "user before or between tool calls.\n";
    std::string list = "\"self\", \"commentary\", ";
    if (!tool_defs.empty()) {
        r += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        list += "\"[func_name] (e.g., " + first_tool + ")\", ";
    }
    r += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's "
         "reply; do not use for pre-tool updates or partial responses.\n";
    parts.push_back(r + "\n# Valid recipients: " + list + "\"user\".");
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) out += (i ? "\n\n" : "") + parts[i];
    return out;
}

std::string ChatFormat::start(const std::string &system, bool thinking, const std::string &level) const {
    if (muse) return "<|start|>system<|message|>" + muse_system(*this, system, "", "", thinking, level) + "<|eot|>";
    if (mistral) {
        // no level without reasoning: the least
        const char *l = !thinking || level == "low" || level == "off" ? "low" : level == "xhigh" ? "max" : "high";
        return (system.empty() ? std::string() : "[SYSTEM_PROMPT]" + system + "[/SYSTEM_PROMPT]") + "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + l +
               "\"}[/MODEL_SETTINGS]";
    }
    std::string s;
    if (effort) s = message("system", "Reasoning effort is set to " + (!thinking ? std::string("off") : level.empty() ? std::string("high") : level) + ".");
    if (!system.empty()) s += message("system", system);
    return s;
}
std::string ChatFormat::message(const std::string &role, const std::string &content) const {
    if (muse) return role == "assistant" ? content + "<|eot|>" : "<|start|>" + role + "<|message|>" + content + "<|eot|>";
    if (mistral)
        return role == "system" ? "[SYSTEM_PROMPT]" + content + "[/SYSTEM_PROMPT]" : role == "assistant" ? content + "</s>" : "[INST]" + content + "[/INST]";
    return "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
}
std::string ChatFormat::reply_start(bool thinking) const {
    if (muse) return "<|start|>assistant";   // the model writes its recipient: "self" to reason
    if (mistral) return "";
    std::string s = "<|im_start|>assistant\n";
    if (effort) s += thinking ? "<think>" : "<think></think>";
    else if (think_tag) s += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    return s;
}
std::string ChatFormat::reply_end() const { return muse ? "<|eot|>" : mistral ? "</s>" : "<|im_end|>\n"; }

}  // namespace gfx
