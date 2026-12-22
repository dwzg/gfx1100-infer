#include "prompt.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/chat.h"
#include "core/gguf.h"

namespace gfx {

namespace {

// String literals of a Jinja template, in order, with where they are.
struct Literal {
    size_t begin, end;
    std::string text;
};

std::vector<Literal> jinja_literals(const std::string &s) {
    std::vector<Literal> out;
    for (size_t i = 0; i + 1 < s.size();) {
        if (s[i] != '{' || (s[i + 1] != '{' && s[i + 1] != '%' && s[i + 1] != '#')) {
            i++;
            continue;
        }
        const char close = s[i + 1] == '{' ? '}' : s[i + 1];
        i += 2;
        while (i + 1 < s.size() && !(s[i] == close && s[i + 1] == '}')) {
            if (close != '#' && (s[i] == '\'' || s[i] == '"')) {
                const char q = s[i];
                Literal lit{i, 0, {}};
                for (i++; i < s.size() && s[i] != q; i++) {
                    if (s[i] != '\\' || i + 1 >= s.size()) {
                        lit.text += s[i];
                        continue;
                    }
                    char c = s[++i];
                    lit.text += c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c;
                }
                lit.end = ++i;
                out.push_back(std::move(lit));
            } else i++;
        }
        i += 2;
    }
    return out;
}

std::string_view strip(std::string_view s, std::string_view chars = " \t\n\r\v\f") {
    size_t b = s.find_first_not_of(chars);
    if (b == std::string_view::npos) return {};
    return s.substr(b, s.find_last_not_of(chars) - b + 1);
}

const char *k_hermes_head = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
                            "<tools></tools> XML tags:\n<tools>";
const char *k_hermes_tail =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
// What Qwen 4's own template writes around the tool list.
const char *k_qwen4_head = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
                           "<tools></tools> XML tags:\n<tools>\n";
const char *k_qwen4_tail = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
                           "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

// What stands in for a block this server cannot give the model: it says that the content is not
// there. With a bare "[image]" Qwen 4 described a picture it had never seen, shapes and colours.
const char *unseen(const std::string &type) {
    if (type == "image")
        return "[An image is attached here. This model cannot see images, so what it shows is unknown: say that, and do not describe or guess it.]";
    if (type == "video")
        return "[A video is attached here. This model cannot see videos, so what it shows is unknown: say that, and do not describe or guess it.]";
    if (type == "document")
        return "[A document is attached here (a PDF, for example). This model cannot read attached documents, so its content is unknown: say that, and do not "
               "guess it.]";
    return "";
}

// A tool that Anthropic's servers run by themselves (web search, web fetch, code execution): the
// request names its type and gives no schema, and nothing here could run it.
bool server_run_tool(const Json &tool) {
    const std::string &type = tool["type"].str();
    if (tool["input_schema"].is_object()) return false;
    for (const char *kind : {"web_search", "web_fetch", "code_execution"})
        if (type.compare(0, strlen(kind), kind) == 0) return true;
    return false;
}

}   // namespace

bool tools_forbidden(const Json &req) {
    if (req["tool_choice"]["type"].str() == "none") return true;
    const auto &messages = req["messages"].items();
    if (messages.empty() || messages.back()["role"].str() != "user") return false;
    const Json &content = messages.back()["content"];
    if (content.is_string()) return content.str().find("Do NOT call any tools") != std::string::npos;
    for (const Json &b : content.items())
        if (b["type"].str() == "text" && b["text"].str().find("Do NOT call any tools") != std::string::npos) return true;
    return false;
}

namespace {

// Text of a content value: a string, or the text blocks of an array (other block types are named).
std::string plain_text(const Json &content, const char *sep) {
    if (content.is_string()) return content.str();
    std::string out;
    auto add = [&](std::string_view t) {
        if (!out.empty()) out += sep;
        out += t;
    };
    for (const Json &b : content.items()) {
        const std::string &type = b["type"].str();
        if (type == "text") add(b["text"].str());
        else if (type == "image" || type == "document" || type == "video") add(unseen(type));
    }
    return out;
}

// A tool as the chat templates expect it (the OpenAI function format), written as JSON.
std::string tool_definition(const Json &tool) {
    Json fn = Json::object();
    fn.set("name", tool["name"]);
    if (tool.has("description")) fn.set("description", tool["description"]);
    fn.set("parameters", tool["input_schema"]);
    return Json::object().set("type", "function").set("function", std::move(fn)).dump(true);
}

const char *k_image_markup = "<|vision_start|><|image_pad|><|vision_end|>";
const char *k_muse_image_markup = "<|image_start|><|patch|><|image_end|>", *k_muse_video_markup = "<|vid_start|><|patch|><|vid_end|>";

// Content blocks as the model reads them: text blocks a line apart, as quoted text, and with
// `images` an image where it is (the official encoding puts it between the texts as it is,
// without a line break); without, a note that it cannot be seen.
struct ContentWriter {
    MarkedText out;
    std::vector<const Json *> *images;
    const char *markup = k_image_markup;
    bool text_last = false;
    void text(std::string_view t) {
        if (text_last) out.quote("\n");
        out.quote(t);
        text_last = text_last || !t.empty();   // a line between texts, not after an empty first one
    }
    void block(const Json &b) {
        const std::string &type = b["type"].str();
        if (type == "text") text(b["text"].str());
        else if (type == "image" && images) {
            // PNG and JPEG as base64; for the rest a note that it cannot be seen (a URL is not fetched).
            const Json &src = b["source"];
            const std::string &mt = src["media_type"].str();
            if (src["type"].str() == "base64" && (mt == "image/png" || mt == "image/jpeg" || mt == "image/jpg")) {
                out.markup(markup);
                images->push_back(&b);
                text_last = false;
            } else
                text("[An image is attached here " +
                     (src["type"].str() == "base64" ? "in a format this server cannot read (" + (mt.empty() ? std::string("unnamed") : mt) + ")"
                                                    : std::string("by URL, which this server does not fetch")) +
                     ", so what it shows is unknown: say that, and do not describe or guess it.]");
        } else if (type == "video" && images && markup == k_muse_image_markup && b["source"]["type"].str() == "base64") {
            out.markup(k_muse_video_markup);   // an addition to the Messages API, which has no videos
            images->push_back(&b);
            text_last = false;
        } else if (type == "image" || type == "document" || type == "video") text(unseen(type));
    }
};

// Text of a tool result. A result can name tools whose definitions were held back until now
// (deferred loading); their definitions are written out, since this is where the model learns them.
MarkedText result_marked(const Json &content, const Json &tools, std::vector<const Json *> *images, const char *markup = k_image_markup) {
    ContentWriter w{MarkedText(), images, markup};
    if (content.is_string()) {
        w.out.quote(content.str());
        return w.out;
    }
    auto add = [&](std::string_view t) { w.text(t); };
    for (const Json &b : content.items()) {
        const std::string &type = b["type"].str();
        if (type == "text" || type == "image" || type == "document" || type == "video") w.block(b);
        else if (type == "tool_reference") {
            bool found = false;
            for (const Json &tool : tools.items())
                if (tool["name"].str() == b["tool_name"].str() && tool["input_schema"].is_object()) {
                    add("This function can be called from now on:\n" + tool_definition(tool));
                    found = true;
                    break;
                }
            if (!found) add("(no function named " + b["tool_name"].str() + " is available)");
        }
    }
    return w.out;
}

std::string result_text(const Json &content, const Json &tools) { return result_marked(content, tools, nullptr).s; }

struct Parts {
    std::string reasoning, text;
    std::vector<const Json *> calls;
};
Parts split_assistant(const Json &content) {
    Parts p;
    if (content.is_string()) {
        p.text = content.str();
        return p;
    }
    for (const Json &b : content.items()) {
        const std::string &type = b["type"].str();
        if (type == "thinking") {
            if (!p.reasoning.empty()) p.reasoning += "\n";
            p.reasoning += b["thinking"].str();
        } else if (type == "text") {
            if (!p.text.empty() && !b["text"].str().empty()) p.text += "\n\n";
            p.text += b["text"].str();
        } else if (type == "tool_use") p.calls.push_back(&b);
    }
    return p;
}

}  // namespace

ChatTemplate ChatTemplate::from_text(const std::string &jinja) {
    ChatTemplate t;
    if (jinja.find("<|message_user|>") != std::string::npos && jinja.find("<|content_text|>") != std::string::npos &&
        jinja.find("<|end_message|>") != std::string::npos) {
        t.supported = true;
        t.family = Family::Inkling;
        t.reasoning = true;
        t.body_end = "<|content_model_end_sampling|>";
        return t;
    }
    if (jinja.find("<|start|>") != std::string::npos && jinja.find("<|message|>") != std::string::npos &&
        jinja.find("<atem:function_calls>") != std::string::npos) {
        t.supported = true;
        t.family = Family::Muse;
        t.reasoning = true;
        t.body_end = "<|eot|>";
        t.think_end = "<|eom|><|start|>assistant";
        t.text_open = " to=user<|message|>";
        const ChatFormat f = detect_chat_format(jinja);
        t.identity = f.identity;
        t.cutoff = f.cutoff;
        return t;
    }
    if (jinja.find("[INST]") != std::string::npos && jinja.find("[/INST]") != std::string::npos && jinja.find("[TOOL_CALLS]") != std::string::npos &&
        jinja.find("[THINK]") != std::string::npos && jinja.find("[MODEL_SETTINGS]") != std::string::npos) {
        t.supported = true;
        t.family = Family::Mistral;
        t.reasoning = true;
        t.body_end = "</s>";
        t.think_end = "[/THINK]";
        return t;
    }
    if (jinja.find("<|im_start|>") == std::string::npos) {
        t.problem = "only ChatML-style chat templates (<|im_start|>role ... <|im_end|>) are supported";
        return t;
    }
    t.supported = true;
    t.trim = jinja.find("|trim") != std::string::npos || jinja.find("| trim") != std::string::npos;
    t.reasoning = jinja.find("<think>") != std::string::npos;
    t.tool_style = jinja.find("<function=") != std::string::npos ? ToolStyle::Xml : ToolStyle::Json;
    const std::vector<Literal> lits = jinja_literals(jinja);
    for (size_t i = 0; i < lits.size(); i++) {
        const Literal &l = lits[i];
        if (l.text == "<think>\n") t.think_open = true;
        if (t.tools_head.empty() && l.text.find("# Tools") != std::string::npos && l.text.find("<tools>") != std::string::npos) {
            t.tools_head = l.text;
            // The tool list precedes the system text unless that text is written first.
            size_t open = jinja.rfind("<|im_start|>system", l.begin);
            t.tools_first = open == std::string::npos || jinja.substr(open, l.begin - open).find("content") == std::string::npos;
        } else if (t.tools_tail.empty() && !t.tools_head.empty() && l.text.find("</tools>") != std::string::npos) {
            // This literal and the ones written right after it, up to the next statement.
            size_t stop = jinja.find("{%", l.end);
            for (size_t k = i; k < lits.size() && lits[k].begin < stop; k++) t.tools_tail += lits[k].text;
            const std::string end = "<|im_end|>\n";
            if (t.tools_tail.size() >= end.size() && t.tools_tail.compare(t.tools_tail.size() - end.size(), end.size(), end) == 0)
                t.tools_tail.resize(t.tools_tail.size() - end.size());
        }
        {
            const std::string open = "<|im_start|>system\n", close = "<|im_end|>\n";
            if (l.text.size() > open.size() + close.size() && l.text.compare(0, open.size(), open) == 0 &&
                l.text.compare(l.text.size() - close.size(), close.size(), close) == 0)
                t.default_system = l.text.substr(open.size(), l.text.size() - open.size() - close.size());
        }
        if (l.text.find("Reasoning effort is set to xhigh") == 0 || l.text.find("Reasoning effort is set to high") == 0) t.effort_high = l.text;
        if (l.text.find("Reasoning effort is set to low") == 0) t.effort_low = l.text;
    }
    if (jinja.find("<|im_start|>tool") != std::string::npos && is_qwen4_template(jinja)) {
        t.family = Family::Qwen4;
        t.reasoning = true;
        t.think_open = false;
        t.tool_style = ToolStyle::Xml;
    }
    if (t.family == Family::Qwen4 && (t.tools_head.empty() || t.tools_tail.empty())) {
        // A rewritten template (fine-tunes ship them) with the tool text outside any string: the
        // model is still Qwen 4, so the tools are described as its own template describes them.
        t.tools_head = k_qwen4_head;
        t.tools_tail = k_qwen4_tail;
    }
    if (t.tools_head.empty() || t.tools_tail.empty()) {
        // The template says nothing about tools: describe them the common (Hermes) way.
        t.tools_head = k_hermes_head;
        t.tools_tail = k_hermes_tail;
        t.tool_style = ToolStyle::Json;
        t.tools_first = false;
    }
    return t;
}

ChatTemplate ChatTemplate::detect(const GGUF &g) {
    if (!g.has("tokenizer.chat_template")) {
        ChatTemplate t;
        t.problem = "the model file has no chat template";
        return t;
    }
    return from_text(g.get_str("tokenizer.chat_template"));
}

std::string ChatTemplate::describe() const {
    if (!supported) return "unsupported (" + problem + ")";
    if (family == Family::Inkling) return "Inkling messages, tool calls as JSON, reasoning with effort levels";
    if (family == Family::Qwen4) return "Qwen 4 (ChatML with tool turns), tool calls as <function=...> blocks, reasoning with effort levels";
    if (family == Family::Muse) return "Muse (messages to recipients), tool calls as <atem:function_calls> blocks, reasoning with strength levels";
    if (family == Family::Mistral)
        return "Mistral ([INST] turns, model settings), tool calls as [TOOL_CALLS] with JSON arguments, reasoning with effort levels";
    std::string d = "ChatML, tool calls as ";
    d += tool_style == ToolStyle::Xml ? "<function=...> blocks" : "JSON";
    d += reasoning ? ", reasoning" : ", no reasoning";
    if (!effort_high.empty()) d += " with effort levels";
    return d;
}

std::string Prompt::text() const {
    std::string out;
    for (const Piece &p : pieces) out += p.text.s;
    return out + reply_prefix.s;
}

// One tool call in Inkling's notation: {"name":NAME,"args":{...}} with the arguments in order of their names.
static std::string inkling_call(const std::string &name, const Json &input) {
    std::string out = "{\"name\":";
    json_quote(out, name);
    out += ",\"args\":{";
    std::vector<const Json::Member *> args;
    for (const Json::Member &a : input.members()) args.push_back(&a);
    std::sort(args.begin(), args.end(), [](const Json::Member *x, const Json::Member *y) { return x->first < y->first; });
    for (size_t i = 0; i < args.size(); i++) {
        if (i) out += ',';
        json_quote(out, args[i]->first);
        out += ':';
        args[i]->second.dump_to(out, false);
    }
    return out + "}}";
}

// Muse's template breaks "<|" and the media placeholders in the text it is given ("< |"), because
// it makes one string of everything. Here quoted text is tokenised as plain text and cannot become
// a control token, so it stays as it is: with the space, the model saw and wrote a file's "<|"
// wrong, and its edits did not match. A header has no line breaks; an attribute has its markup
// characters escaped.
static std::string muse_esc_header(std::string_view s) {
    std::string out(s);
    for (char &c : out)
        if (c == '\r' || c == '\n') c = ' ';
    return out;
}
static std::string muse_esc_attr(std::string_view s) {
    std::string out;
    for (char c : muse_esc_header(s)) switch (c) {
            case '&': out += "&amp;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            default: out += c;
        }
    return out;
}

// One call as Muse writes it: <atem:function_calls><atem:invoke name=...> with a parameter per
// argument, strings as they are and everything else as JSON.
static void muse_call(MarkedText &m, const std::string &name, const Json &input) {
    m.markup("<atem:function_calls>\n<atem:invoke name=\"").quote(muse_esc_attr(name)).markup("\">\n");
    for (const Json::Member &a : input.members()) {
        m.markup("<atem:parameter name=\"").quote(muse_esc_attr(a.first)).markup("\">");
        const Json &v = a.second;
        if (v.is_bool()) m.quote(v.boolean() ? "true" : "false");
        else if (v.is_null()) m.quote("null");
        else if (v.is_string()) m.quote(v.str());
        else m.quote(v.dump(!v.is_number()));
        m.markup("</atem:parameter>\n");
    }
    m.markup("</atem:invoke>\n</atem:function_calls>");
}

MarkedText render_assistant_body(const ChatTemplate &t, const Json &content, bool with_reasoning) {
    Parts p = split_assistant(content);
    MarkedText m;
    if (t.family == ChatTemplate::Family::Muse) {
        // Messages after the "<|start|>assistant" the prompt ends with: the reasoning to "self",
        // then the text to "commentary" before calls or to "user" without them, one message per
        // call; the last ends the turn.
        bool first = true;
        auto open = [&](const std::string &recipient) {
            m.markup(first ? " to=" : "<|start|>assistant to=").quote(muse_esc_header(recipient)).markup("<|message|>");
            first = false;
        };
        const bool think = with_reasoning && !p.reasoning.empty();
        if (think) {
            open("self");
            m.quote(p.reasoning).markup("<|eom|>");
        }
        if (!p.calls.empty()) {
            if (!p.text.empty()) {
                open("commentary");
                m.quote(p.text).markup("<|eom|>");
            }
            for (size_t i = 0; i < p.calls.size(); i++) {
                open((*p.calls[i])["name"].str());
                muse_call(m, (*p.calls[i])["name"].str(), (*p.calls[i])["input"]);
                if (i + 1 < p.calls.size()) m.markup("<|eom|>");
            }
        } else if (!p.text.empty() || !think) {
            open("user");
            m.quote(p.text);
        } else {
            // reasoning alone: that message ends the turn (the template would end it with <|eom|>)
            m.s.resize(m.s.size() - strlen("<|eom|>"));
        }
        return m.markup(t.body_end);
    }
    if (t.family == ChatTemplate::Family::Inkling) {
        if (!p.reasoning.empty()) m.markup("<|message_model|><|content_thinking|>").quote(p.reasoning).markup("<|end_message|>");
        if (!p.text.empty() || (p.calls.empty() && p.reasoning.empty())) m.markup("<|message_model|><|content_text|>").quote(p.text).markup("<|end_message|>");
        for (const Json *call : p.calls)
            m.markup("<|message_model|>")
                .quote((*call)["name"].str())
                .markup("<|content_invoke_tool_json|>")
                .quote(inkling_call((*call)["name"].str(), (*call)["input"]))
                .markup("<|end_message|>");
        return m.markup(t.body_end);
    }
    if (t.family == ChatTemplate::Family::Mistral) {
        // [THINK]reasoning[/THINK]text[TOOL_CALLS]name[ARGS]{...}..., the end of the turn; text
        // without reasoning loses its trailing spaces (mistral_common's normaliser).
        const bool think = with_reasoning && !p.reasoning.empty();
        if (think) m.markup("[THINK]").quote(p.reasoning).markup("[/THINK]");
        std::string_view text = p.text;
        if (!think) text = text.substr(0, text.find_last_not_of(' ') == std::string_view::npos ? 0 : text.find_last_not_of(' ') + 1);
        m.quote(text);
        for (const Json *call : p.calls) {
            const Json &input = (*call)["input"];
            m.markup("[TOOL_CALLS]").quote((*call)["name"].str()).markup("[ARGS]").quote(input.is_object() ? input.dump(true) : "{}");
        }
        return m.markup(t.body_end);
    }
    if (t.family == ChatTemplate::Family::Qwen4) {
        // <think>reasoning</think>text<tool_call>... with no line breaks between them; the
        // reasoning block stays, empty, when the reasoning is left out.
        m.markup("<think>");
        if (with_reasoning) m.quote(strip(p.reasoning));
        m.markup("</think>").quote(strip(p.text));
        for (const Json *call : p.calls) {
            m.markup("<tool_call>\n<function=").quote((*call)["name"].str()).markup(">\n");
            for (const Json::Member &arg : (*call)["input"].members())
                m.markup("<parameter=")
                    .quote(arg.first)
                    .markup(">\n")
                    .quote(arg.second.is_string() ? arg.second.str() : arg.second.dump(true))
                    .markup("\n</parameter>\n");
            m.markup("</function>\n</tool_call>");
        }
        return m;
    }
    with_reasoning &= t.reasoning;
    if (t.tool_style == ChatTemplate::ToolStyle::Xml) {
        const std::string_view text = strip(p.text);
        if (with_reasoning) m.markup("<think>\n").quote(strip(p.reasoning)).markup("\n</think>\n\n");
        m.quote(text);
        for (size_t i = 0; i < p.calls.size(); i++) {
            const Json &call = *p.calls[i];
            m.markup(i > 0          ? "\n<tool_call>\n<function="
                     : text.empty() ? "<tool_call>\n<function="
                                    : "\n\n<tool_call>\n<function=")
                .quote(call["name"].str())
                .markup(">\n");
            for (const Json::Member &arg : call["input"].members())
                m.markup("<parameter=")
                    .quote(arg.first)
                    .markup(">\n")
                    .quote(arg.second.is_string() ? arg.second.str() : arg.second.dump(true))
                    .markup("\n</parameter>\n");
            m.markup("</function>\n</tool_call>");
        }
        return m;
    }
    std::string_view text = t.trim ? strip(p.text) : std::string_view(p.text);
    const std::string_view reasoning = strip(p.reasoning, "\n");
    if (with_reasoning && !strip(reasoning).empty()) {
        m.markup("<think>\n").quote(reasoning).markup("\n</think>\n\n");
        text = text.substr(std::min(text.find_first_not_of('\n'), text.size()));
    }
    m.quote(text);
    for (size_t i = 0; i < p.calls.size(); i++) {
        const Json &call = *p.calls[i];
        if (i > 0 || !text.empty()) m.markup("\n");
        const Json &input = call["input"];
        m.markup("<tool_call>\n{\"name\": \"")
            .quote(call["name"].str())
            .markup("\", \"arguments\": ")
            .quote(input.is_object() ? input.dump(true) : "{}")
            .markup("}\n</tool_call>");
    }
    return m;
}

// Inkling's format: a tool declaration, then typed messages. A system note sets the thinking
// effort before the first message that is not a system message; the model opens its reply itself.
static Prompt render_inkling(const ChatTemplate &t, const Json &req, const RenderOptions &o) {
    const Json &messages = req["messages"];
    Prompt out;
    const std::string &choice = req["tool_choice"]["type"].str();
    Json specs = Json::array();
    if (choice != "none")
        for (const Json &tool : req["tools"].items()) {
            if (!tool["input_schema"].is_object() || tool["name"].str().empty() || tool["defer_loading"].boolean(false)) continue;
            specs.push(Json::object()
                           .set("description", tool["description"].is_string() ? tool["description"] : Json(""))
                           .set("name", tool["name"])
                           .set("parameters", tool["input_schema"])
                           .set("type", "function"));
        }
    const bool have_tools = !specs.items().empty();
    if (have_tools)
        out.pieces.push_back(
            {MarkedText().markup("<|message_system|>tool_declare<|content_xml|>").quote(specs.dump_sorted()).markup("<|end_message|>"), false});
    std::string sys;
    const Json &system = req["system"];
    if (system.is_string()) sys = system.str();
    else
        for (const Json &b : system.items()) {
            const std::string &text = b["text"].str();
            if (b["type"].str() != "text" || text.empty() || text.compare(0, 27, "x-anthropic-billing-header:") == 0) continue;
            if (!sys.empty()) sys += "\n\n";
            sys += text;
        }
    if (!sys.empty()) out.pieces.push_back({MarkedText().markup("<|message_system|><|content_text|>").quote(sys).markup("<|end_message|>"), false});
    out.mark_pieces = out.pieces.size();
    const bool forced = have_tools && (choice == "any" || choice == "tool");
    const char *level = !o.thinking || forced ? "0" : o.effort == "low" ? "0.2" : o.effort == "medium" ? "0.7" : "0.9";
    const MarkedText effort = MarkedText().markup("<|message_system|><|content_text|>Thinking effort level: ").markup(level).markup("<|end_message|>");
    bool effort_done = false;

    // The name of the tool each result belongs to.
    auto tool_name = [&](const std::string &id) -> std::string {
        for (const Json &m : messages.items())
            if (m["role"].str() == "assistant")
                for (const Json &b : m["content"].items())
                    if (b["type"].str() == "tool_use" && b["id"].str() == id) return b["name"].str();
        return {};
    };
    const size_t n = messages.items().size();
    const bool prefill = messages.items()[n - 1]["role"].str() == "assistant";
    for (size_t i = 0; i < n; i++) {
        const Json &msg = messages.items()[i];
        const std::string &role = msg["role"].str();
        const Json &content = msg["content"];
        if (role != "system" && !effort_done) {
            out.pieces.push_back({effort, false});
            effort_done = true;
        }
        if (role == "assistant") {
            if (i == n - 1) break;
            out.pieces.push_back({render_assistant_body(t, content, true), true});
        } else if (role == "user" || role == "system") {
            const char *open = role == "user" ? "<|message_user|><|content_text|>" : "<|message_system|><|content_text|>";
            if (content.is_string()) {
                out.pieces.push_back({MarkedText().markup(open).quote(content.str()).markup("<|end_message|>"), false});
                continue;
            }
            for (const Json &b : content.items()) {
                const std::string &type = b["type"].str();
                if (type == "tool_result")
                    out.pieces.push_back({MarkedText()
                                              .markup("<|message_tool|>")
                                              .quote(tool_name(b["tool_use_id"].str()))
                                              .markup("<|content_text|>")
                                              .quote(result_text(b["content"], req["tools"]))
                                              .markup("<|end_message|>"),
                                          false});
                else if (type == "text" || type == "image" || type == "document" || type == "video")
                    out.pieces.push_back({MarkedText().markup(open).quote(type == "text" ? b["text"].str() : unseen(type)).markup("<|end_message|>"), false});
            }
        } else throw std::runtime_error("messages." + std::to_string(i) + ".role: expected \"user\" or \"assistant\"");
    }
    if (!effort_done) out.pieces.push_back({effort, false});
    if (prefill) {
        Parts p = split_assistant(messages.items()[n - 1]["content"]);
        out.reply_prefix.markup("<|message_model|><|content_text|>").quote(p.text);
        out.fed_to_parser = "<|message_model|><|content_text|>";
    } else if (forced) {
        const std::string &name = req["tool_choice"]["name"].str();
        if (choice == "tool" && !name.empty()) {
            std::string head = "<|message_model|>" + name + "<|content_invoke_tool_json|>{\"name\":";
            json_quote(head, name);
            head += ",\"args\":";
            out.reply_prefix.markup(head);
            out.fed_to_parser = head;
        } else {
            out.reply_prefix.markup("<|message_model|>");
            out.fed_to_parser = "<|message_model|>";
        }
    }
    return out;
}

// The system text of a request: its system field, without Claude Code's billing note.
static std::string request_system(const Json &req) {
    const Json &system = req["system"];
    if (system.is_string()) return system.str();
    std::string sys;
    for (const Json &b : system.items()) {
        const std::string &text = b["text"].str();
        // Claude Code's first system block is a billing note that changes with every request.
        if (b["type"].str() != "text" || text.empty() || text.compare(0, 27, "x-anthropic-billing-header:") == 0) continue;
        if (!sys.empty()) sys += "\n\n";
        sys += text;
    }
    return sys;
}

// Qwen 4: a system turn with the reasoning effort and the tool list, the request's system text as
// a system turn of its own, then the messages, with a tool turn for each tool result. Replies are
// written <think>reasoning</think>answer; with reasoning off the prompt closes the block itself.
static Prompt render_qwen4(const ChatTemplate &t, const Json &req, const RenderOptions &o) {
    const Json &messages = req["messages"];
    Prompt out;
    const std::string &choice = req["tool_choice"]["type"].str();
    std::vector<std::string> tool_defs;
    if (choice != "none")
        for (const Json &tool : req["tools"].items()) {
            if (!tool["input_schema"].is_object() || tool["name"].str().empty() || tool["defer_loading"].boolean(false)) continue;
            tool_defs.push_back(tool_definition(tool));
        }
    const bool forced = !tool_defs.empty() && (choice == "any" || choice == "tool");
    // The effort follows the request, not a forced tool call, so that the system turn (and the
    // processed context behind it) stays the same from one request to the next.
    const char *level = !o.thinking ? "off" : o.effort == "low" ? "low" : o.effort == "xhigh" ? "xhigh" : "high";
    MarkedText sys;
    sys.markup("<|im_start|>system\nReasoning effort is set to ").markup(level).markup(".");
    if (!tool_defs.empty()) {
        sys.markup("\n\n").markup(t.tools_head);
        for (const std::string &def : tool_defs) sys.quote(def).markup("\n");
        sys.markup(t.tools_tail);
        out.tools_bytes = sys.s.size();
    }
    sys.markup("<|im_end|>\n");
    const std::string text = request_system(req);
    if (!text.empty()) sys.markup("<|im_start|>system\n").quote(text).markup("<|im_end|>\n");
    out.pieces.push_back({std::move(sys), false});
    out.has_system = true;

    const size_t n = messages.items().size();
    size_t last_query = 0;   // without keep_thinking, reasoning is shown only after the last user turn
    for (size_t i = 0; i < n; i++) {
        const Json &msg = messages.items()[i];
        if (msg["role"].str() != "user") continue;
        bool only_results = msg["content"].is_array() && !msg["content"].items().empty();
        for (const Json &b : msg["content"].items()) only_results &= b["type"].str() == "tool_result";
        if (!only_results) last_query = i;
    }
    const bool prefill = messages.items()[n - 1]["role"].str() == "assistant";
    const Json *calls = nullptr;   // the content of the last assistant message, whose calls the results answer
    for (size_t i = 0; i < n; i++) {
        const Json &msg = messages.items()[i];
        const std::string &role = msg["role"].str();
        const Json &content = msg["content"];
        if (role == "assistant") {
            if (i == n - 1) break;   // continued below
            out.pieces.push_back({MarkedText().markup("<|im_start|>assistant\n"), false});
            out.pieces.push_back({render_assistant_body(t, content, o.keep_thinking || i > last_query), true});
            out.pieces.push_back({MarkedText().markup("<|im_end|>\n"), false});
            calls = &content;
        } else if (role == "user" || role == "system") {
            if (content.is_string()) {
                out.pieces.push_back({MarkedText().markup("<|im_start|>" + role + "\n").quote(content.str()).markup("<|im_end|>\n"), false});
                continue;
            }
            // The tool results first, each a turn of its own in the order of the calls they
            // answer (as the template orders them when every id is known), then the rest as one turn.
            std::vector<std::pair<size_t, const Json *>> results;
            bool known = true;
            std::vector<const Json *> rest_images;
            ContentWriter rest{MarkedText(), o.images ? &rest_images : nullptr};
            for (const Json &b : content.items()) {
                const std::string &type = b["type"].str();
                if (type == "tool_result") {
                    size_t at = 0, k = 0;
                    bool found = false;
                    if (calls)
                        for (const Json &c : calls->items()) {
                            if (c["type"].str() != "tool_use") continue;
                            if (!found && c["id"].str() == b["tool_use_id"].str()) at = k, found = true;
                            k++;
                        }
                    known &= found;
                    results.emplace_back(at, &b);
                } else if (type == "text" || type == "image" || type == "document" || type == "video") {
                    if (type == "text" && b["text"].str().empty()) continue;
                    rest.block(b);
                }
            }
            if (known) std::stable_sort(results.begin(), results.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            for (const auto &r : results) {
                Prompt::Piece piece;
                piece.text.markup("<|im_start|>tool\n")
                    .append(result_marked((*r.second)["content"], req["tools"], o.images ? &piece.images : nullptr))
                    .markup("\n<|im_end|>\n");
                out.pieces.push_back(std::move(piece));
            }
            if (!rest.out.s.empty() || results.empty())
                out.pieces.push_back(
                    {MarkedText().markup("<|im_start|>" + role + "\n").append(rest.out).markup("<|im_end|>\n"), false, std::move(rest_images)});
        } else throw std::runtime_error("messages." + std::to_string(i) + ".role: expected \"user\" or \"assistant\"");
    }

    out.pieces.push_back({MarkedText().markup("<|im_start|>assistant\n"), false});
    if (prefill) {
        Parts p = split_assistant(messages.items()[n - 1]["content"]);
        out.reply_prefix.markup("<think></think>").quote(p.text);
    } else if (forced) {
        const std::string &name = req["tool_choice"]["name"].str();
        std::string call = "<tool_call>\n<function=";
        if (choice == "tool" && !name.empty()) call += name + ">\n";
        out.reply_prefix.markup("<think></think>").markup(call);
        out.fed_to_parser = call;
    } else if (o.thinking) {
        out.reply_prefix.markup("<think>");
        out.starts_reasoning = true;
    } else {
        out.reply_prefix.markup("<think></think>");
    }
    return out;
}

// Mistral (tokenizer v15, as Mistral 5 Nano's template writes it): the system text, then before
// the first user turn the tool list and the model settings (the reasoning effort: low, high or
// max), the turns, tool results in the order of the calls they answer. The reply follows the
// last turn directly and opens its reasoning itself.
static Prompt render_mistral(const ChatTemplate &t, const Json &req, const RenderOptions &o) {
    const Json &messages = req["messages"];
    Prompt out;
    const std::string &choice = req["tool_choice"]["type"].str();
    std::vector<std::string> tool_defs;
    if (choice != "none")
        for (const Json &tool : req["tools"].items()) {
            if (!tool["input_schema"].is_object() || tool["name"].str().empty() || tool["defer_loading"].boolean(false)) continue;
            Json fn = Json::object();
            fn.set("name", tool["name"]);
            fn.set("description", tool["description"].is_string() ? tool["description"] : Json(""));
            fn.set("parameters", tool["input_schema"]);
            tool_defs.push_back(Json::object().set("type", "function").set("function", std::move(fn)).dump(true));
        }
    const bool forced = !tool_defs.empty() && (choice == "any" || choice == "tool");
    // There is no level without reasoning: with it off, the least.
    const char *level = !o.thinking || o.effort == "low" ? "low" : o.effort == "xhigh" || o.effort == "max" ? "max" : "high";
    MarkedText head;
    head.markup("<s>");
    const std::string sys = request_system(req);
    if (!sys.empty()) head.markup("[SYSTEM_PROMPT]").quote(sys).markup("[/SYSTEM_PROMPT]");
    if (!tool_defs.empty()) {
        head.markup("[AVAILABLE_TOOLS][");
        for (size_t i = 0; i < tool_defs.size(); i++) {
            if (i) head.markup(", ");
            head.quote(tool_defs[i]);
        }
        head.markup("][/AVAILABLE_TOOLS]");
    }
    head.markup("[MODEL_SETTINGS]{\"reasoning_effort\": \"").markup(level).markup("\"}[/MODEL_SETTINGS]");
    out.pieces.push_back({std::move(head), false});
    out.has_system = true;

    const size_t n = messages.items().size();
    const bool prefill = messages.items()[n - 1]["role"].str() == "assistant";
    const Json *calls = nullptr;   // the content of the last assistant message, whose calls the results answer
    std::string last_role;         // turns of one role in a row are one turn, their texts a blank line apart
    for (size_t i = 0; i < n; i++) {
        const Json &msg = messages.items()[i];
        const std::string &role = msg["role"].str();
        const Json &content = msg["content"];
        if (role == "assistant") {
            if (i == n - 1) break;   // continued below
            out.pieces.push_back({render_assistant_body(t, content, true), true});
            calls = &content;
            last_role = role;
        } else if (role == "user" || role == "system") {
            std::vector<std::pair<size_t, const Json *>> results;
            bool known = true;
            std::string text;
            if (content.is_string()) text = content.str();
            else
                for (const Json &b : content.items()) {
                    const std::string &type = b["type"].str();
                    if (type == "tool_result") {
                        size_t at = 0, k = 0;
                        bool found = false;
                        if (calls)
                            for (const Json &c : calls->items()) {
                                if (c["type"].str() != "tool_use") continue;
                                if (!found && c["id"].str() == b["tool_use_id"].str()) at = k, found = true;
                                k++;
                            }
                        known &= found;
                        results.emplace_back(at, &b);
                    } else if (type == "text" || type == "image" || type == "document" || type == "video") {
                        // a line between texts, as the other formats write them
                        const std::string piece = type == "text" ? b["text"].str() : unseen(type);
                        if (piece.empty()) continue;
                        if (!text.empty()) text += "\n";
                        text += piece;
                    }
                }
            if (known) std::stable_sort(results.begin(), results.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            for (const auto &r : results)
                out.pieces.push_back(
                    {MarkedText().markup("[TOOL_RESULTS]").quote(result_text((*r.second)["content"], req["tools"])).markup("[/TOOL_RESULTS]"), false});
            if (!results.empty()) last_role = "tool";
            if (!text.empty() || results.empty()) {
                MarkedText turn;
                if (last_role == "user" && !out.pieces.empty() && !out.pieces.back().body) {
                    // the turn before was this role's too: one turn ([INST]a\n\nb[/INST])
                    MarkedText &prev = out.pieces.back().text;
                    const std::string close = "[/INST]";
                    if (prev.s.size() >= close.size() && prev.s.compare(prev.s.size() - close.size(), close.size(), close) == 0) {
                        prev.s.resize(prev.s.size() - close.size());
                        prev.quote("\n\n").quote(text).markup(close);
                        continue;
                    }
                }
                turn.markup("[INST]").quote(text).markup("[/INST]");
                out.pieces.push_back({std::move(turn), false});
                last_role = "user";
            }
        } else throw std::runtime_error("messages." + std::to_string(i) + ".role: expected \"user\" or \"assistant\"");
    }
    if (prefill) {
        Parts p = split_assistant(messages.items()[n - 1]["content"]);
        out.reply_prefix.quote(p.text);
    } else if (forced) {
        const std::string &name = req["tool_choice"]["name"].str();
        std::string call = "[TOOL_CALLS]";
        if (choice == "tool" && !name.empty()) call += name + "[ARGS]";
        out.reply_prefix.markup(call);
        out.fed_to_parser = call;
    }
    return out;
}

// Muse: a system message (identity, knowledge cutoff, date, the request's system text, the tools,
// the reasoning strength, the recipients a message may have), then a message per user turn and
// per tool result. Every assistant message starts after a "<|start|>assistant" at the end of the
// piece before it, where the model writes the rest of the header itself.
static const char *k_muse_tools_head =
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
    "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are "
    "not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n";
static const char *k_muse_tools_tail =
    "\n\n"
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per "
    "message) in consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
    "`example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
    "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "Tool Use Constraints:\n"
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same "
    "assistant turn, one per message.";

static void replace_all(std::string &s, std::string_view from, std::string_view to) {
    for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
}

static Prompt render_muse(const ChatTemplate &t, const Json &req, const RenderOptions &o) {
    const Json &messages = req["messages"];
    Prompt out;
    const std::string &choice = req["tool_choice"]["type"].str();
    std::vector<const Json *> tools;
    if (choice != "none")
        for (const Json &tool : req["tools"].items())
            if (tool["input_schema"].is_object() && !tool["name"].str().empty() && !tool["defer_loading"].boolean(false)) tools.push_back(&tool);

    std::string sys = request_system(req);
    for (auto [from, to] : {std::pair{"Reasoning effort", "Reasoning strength"},
                            {"Reasoning Effort", "Reasoning Strength"},
                            {"reasoning effort", "reasoning strength"},
                            {"REASONING EFFORT", "REASONING STRENGTH"}})
        replace_all(sys, from, to);
    std::string defs;
    if (!tools.empty()) {
        defs = k_muse_tools_head;
        defs += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const Json *tool : tools) {
            const Json &schema = (*tool)["input_schema"];
            std::string params;
            if (schema.members().empty()) params = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
            else {
                params = schema.dump(true);
                if (!schema.has("additionalProperties")) params.insert(params.size() - 1, ", \"additionalProperties\": false");
            }
            defs += "\n{\"name\": " + Json((*tool)["name"].str()).dump(true) +
                    ", \"description\": " + Json((*tool)["description"].is_string() ? (*tool)["description"].str() : "").dump(true) +
                    ", \"parameters\": " + params + "}";
        }
        defs = std::string(strip(defs + k_muse_tools_tail));
    }
    ChatFormat f;
    f.identity = t.identity;
    f.cutoff = t.cutoff;
    MarkedText head;
    head.markup("<|begin_of_text|><|start|>system<|message|>")
        .quote(muse_system(f, sys, defs, tools.empty() ? std::string() : muse_esc_header((*tools[0])["name"].str()), o.thinking,
                           o.effort == "max" ? "xhigh" : o.effort))
        .markup("<|eot|>");
    out.pieces.push_back({std::move(head), false});
    out.has_system = true;

    const size_t n = messages.items().size();
    const bool prefill = messages.items()[n - 1]["role"].str() == "assistant";
    const Json *calls = nullptr;   // the content of the last assistant message, whose calls the results answer
    auto name_of = [&](const std::string &id) {
        if (calls)
            for (const Json &c : calls->items())
                if (c["type"].str() == "tool_use" && c["id"].str() == id) return c["name"].str();
        return id;   // as the template does without a call of that id
    };
    for (size_t i = 0; i < n; i++) {
        const Json &msg = messages.items()[i];
        const std::string &role = msg["role"].str();
        const Json &content = msg["content"];
        if (role == "assistant") {
            if (i == n - 1) break;   // continued below
            if (out.pieces.back().body) out.pieces.push_back({MarkedText(), false});
            out.pieces.back().text.markup("<|start|>assistant");
            out.pieces.push_back({render_assistant_body(t, content, o.keep_thinking), true});
            calls = &content;
        } else if (role == "user" || role == "system") {
            Prompt::Piece turn;
            ContentWriter text{MarkedText(), o.images ? &turn.images : nullptr, k_muse_image_markup};
            bool results = false;
            if (content.is_string()) text.text(content.str());
            else
                for (const Json &b : content.items()) {
                    const std::string &type = b["type"].str();
                    if (type == "tool_result") {
                        Prompt::Piece piece;
                        const std::string name = name_of(b["tool_use_id"].str());
                        MarkedText r;
                        r.markup("<|start|>tool ").quote(muse_esc_header(name)).markup("<|message|><tool_output name=\"").quote(muse_esc_attr(name));
                        r.markup("\">\n").append(result_marked(b["content"], req["tools"], o.images ? &piece.images : nullptr, k_muse_image_markup));
                        r.markup("\n</tool_output><|eot|>");
                        piece.text = std::move(r);
                        out.pieces.push_back(std::move(piece));
                        results = true;
                    } else if (type == "text" || type == "image" || type == "document" || type == "video") {
                        if (type != "text" || !b["text"].str().empty()) text.block(b);
                    }
                }
            if (!text.out.s.empty() || !results) {
                turn.text.markup(role == "system" ? "<|start|>system<|message|>" : "<|start|>user<|message|>").append(text.out).markup("<|eot|>");
                out.pieces.push_back(std::move(turn));
            }
        } else throw std::runtime_error("messages." + std::to_string(i) + ".role: expected \"user\" or \"assistant\"");
    }
    if (out.pieces.back().body) out.pieces.push_back({MarkedText(), false});
    out.pieces.back().text.markup("<|start|>assistant");
    if (prefill) {
        Parts p = split_assistant(messages.items()[n - 1]["content"]);
        out.reply_prefix.markup(t.text_open).quote(p.text);
        out.fed_to_parser = t.text_open;
    } else if (choice == "tool" && !tools.empty() && !req["tool_choice"]["name"].str().empty()) {
        const std::string &name = req["tool_choice"]["name"].str();
        MarkedText call;
        call.markup(" to=")
            .quote(muse_esc_header(name))
            .markup("<|message|><atem:function_calls>\n<atem:invoke name=\"")
            .quote(muse_esc_attr(name))
            .markup("\">\n");
        out.fed_to_parser = call.s;
        out.reply_prefix = std::move(call);
    } else if (choice == "any" && !tools.empty()) {
        // The reply goes to one of the tools; which one, the server lets the model choose.
        out.reply_prefix.markup(" to=");
        out.fed_to_parser = " to=";
        for (const Json *tool : tools) out.recipients.push_back((*tool)["name"].str());
        out.recipient_end = "<|message|>";
    }
    return out;
}

Prompt render_prompt(const ChatTemplate &t, const Json &req, const RenderOptions &o) {
    if (!t.supported) throw std::runtime_error("chat template not supported: " + t.problem);
    if (!req["messages"].is_array() || req["messages"].items().empty()) throw std::runtime_error("messages: at least one message is required");
    // A request whose only tools are ones Anthropic's servers run asks for just that (Claude Code's
    // WebSearch sends one with the search tool alone): answered here, the model would write search
    // results from memory. Beside other tools such a tool is left out, like any without a schema.
    if (const auto &tools = req["tools"].items(); !tools.empty() && std::all_of(tools.begin(), tools.end(), server_run_tool))
        throw std::runtime_error("tools: " + tools[0]["type"].str() +
                                 " is run by Anthropic's servers, and this server has no such tool (it has no web access and runs no code)");
    if (t.family == ChatTemplate::Family::Inkling) return render_inkling(t, req, o);
    if (t.family == ChatTemplate::Family::Qwen4) return render_qwen4(t, req, o);
    if (t.family == ChatTemplate::Family::Mistral) return render_mistral(t, req, o);
    if (t.family == ChatTemplate::Family::Muse) return render_muse(t, req, o);
    const Json &messages = req["messages"];
    if (!messages.is_array() || messages.items().empty()) throw std::runtime_error("messages: at least one message is required");
    const bool xml = t.tool_style == ChatTemplate::ToolStyle::Xml;
    Prompt out;

    // ---- System message: instructions and tool definitions ----
    std::string sys = request_system(req);
    const Json &system = req["system"];
    // Leading system-role messages belong to the system text as well.
    size_t first = 0;
    for (; first < messages.items().size() && messages.items()[first]["role"].str() == "system"; first++) {
        std::string more = plain_text(messages.items()[first]["content"], "\n");
        if (!sys.empty() && !more.empty()) sys += "\n\n";
        sys += more;
    }
    if (sys.empty() && first == 0 && !system.is_string() && system.items().empty()) sys = t.default_system;
    const std::string_view sys_text = t.trim ? strip(sys) : std::string_view(sys);

    const std::string &choice = req["tool_choice"]["type"].str();
    std::vector<std::string> tool_defs;
    if (choice != "none")
        for (const Json &tool : req["tools"].items()) {
            if (!tool["input_schema"].is_object() || tool["name"].str().empty()) continue;   // server-side tools cannot run here
            if (tool["defer_loading"].boolean(false)) continue;                               // shown when a tool result refers to it
            tool_defs.push_back(tool_definition(tool));
        }
    const bool forced = !tool_defs.empty() && (choice == "any" || choice == "tool");
    const bool thinking = o.thinking && t.reasoning && !forced;
    std::string effort;
    if (thinking) effort = o.effort == "low" ? t.effort_low : o.effort == "medium" ? "" : t.effort_high;

    if (!tool_defs.empty() || !sys_text.empty() || !effort.empty()) {
        MarkedText m;
        m.markup("<|im_start|>system\n");
        if (!tool_defs.empty()) {
            if (!t.tools_first && !sys_text.empty()) m.quote(sys_text).markup(t.tools_head[0] == '\n' ? "" : "\n\n");
            if (t.tools_first && !effort.empty()) m.markup(effort).markup("\n\n");
            m.markup(t.tools_head);
            for (const std::string &def : tool_defs) m.markup("\n").quote(def);
            m.markup(t.tools_tail);
            if (t.tools_first) {
                out.tools_bytes = m.s.size();
                if (!sys_text.empty()) m.markup("\n\n").quote(sys_text);
            }
        } else {
            if (!effort.empty()) m.markup(effort).markup(sys_text.empty() ? "" : "\n\n");
            m.quote(sys_text);
        }
        m.markup("<|im_end|>\n");
        out.pieces.push_back({std::move(m), false});
        out.has_system = true;
    }

    // ---- Conversation ----
    const size_t n = messages.items().size();
    // Without keep_thinking, reasoning is only shown for the assistant messages after the last
    // real user message, as the templates do.
    size_t last_query = 0;
    for (size_t i = first; i < n; i++) {
        const Json &msg = messages.items()[i];
        if (msg["role"].str() != "user") continue;
        bool only_results = msg["content"].is_array() && !msg["content"].items().empty();
        for (const Json &b : msg["content"].items()) only_results &= b["type"].str() == "tool_result";
        if (!only_results) last_query = i;
    }
    const bool prefill = messages.items()[n - 1]["role"].str() == "assistant";
    for (size_t i = first; i < n; i++) {
        const Json &msg = messages.items()[i];
        const std::string &role = msg["role"].str();
        const Json &content = msg["content"];
        if (role == "assistant") {
            if (i == n - 1) break;   // continued below
            out.pieces.push_back({MarkedText().markup("<|im_start|>assistant\n"), false});
            out.pieces.push_back({render_assistant_body(t, content, o.keep_thinking || i > last_query), true});
            out.pieces.push_back({MarkedText().markup("<|im_end|>\n"), false});
        } else if (role == "user") {
            // Tool results form one turn; any other content of the message is a turn of its own.
            MarkedText results;
            std::string text;
            auto flush_text = [&] {
                if (text.empty()) return;
                out.pieces.push_back(
                    {MarkedText().markup("<|im_start|>user\n").quote(t.trim ? strip(text) : std::string_view(text)).markup("<|im_end|>\n"), false});
                text.clear();
            };
            auto flush_results = [&] {
                if (results.s.empty()) return;
                MarkedText m;
                m.markup("<|im_start|>user").append(results).markup("<|im_end|>\n");
                out.pieces.push_back({std::move(m), false});
                results = MarkedText();
            };
            if (content.is_string()) text = content.str();
            else
                for (const Json &b : content.items()) {
                    const std::string &type = b["type"].str();
                    if (type == "tool_result") {
                        flush_text();
                        const std::string body = result_text(b["content"], req["tools"]);
                        results.markup("\n<tool_response>\n").quote(t.trim ? strip(body) : std::string_view(body)).markup("\n</tool_response>");
                    } else {
                        std::string piece = type == "text" ? b["text"].str() : unseen(type);
                        if (piece.empty()) continue;
                        flush_results();
                        if (!text.empty()) text += "\n";
                        text += piece;
                    }
                }
            flush_results();
            flush_text();
            if (content.is_string() && content.str().empty()) out.pieces.push_back({MarkedText().markup("<|im_start|>user\n<|im_end|>\n"), false});
        } else if (role == "system") {
            const std::string body = plain_text(content, "\n");
            out.pieces.push_back(
                {MarkedText().markup("<|im_start|>system\n").quote(t.trim ? strip(body) : std::string_view(body)).markup("<|im_end|>\n"), false});
        } else {
            throw std::runtime_error("messages." + std::to_string(i) + ".role: expected \"user\" or \"assistant\"");
        }
    }

    // ---- Start of the reply ----
    out.pieces.push_back({MarkedText().markup("<|im_start|>assistant\n"), false});
    const char *no_think = t.reasoning ? "<think>\n\n</think>\n\n" : "";
    if (prefill) {
        Parts p = split_assistant(messages.items()[n - 1]["content"]);
        out.reply_prefix.markup(no_think).quote(p.text);
    } else if (forced) {
        const std::string &name = req["tool_choice"]["name"].str();
        std::string call = xml ? "<tool_call>\n<function=" : "<tool_call>\n{\"name\": \"";
        if (choice == "tool" && !name.empty()) call += name + (xml ? ">\n" : "\", \"arguments\": ");
        out.reply_prefix.markup(no_think).markup(call);
        out.fed_to_parser = call;
    } else if (thinking) {
        if (t.think_open) {
            out.reply_prefix.markup("<think>\n");
            out.starts_reasoning = true;
        }
    } else {
        out.reply_prefix.markup(no_think);
    }
    return out;
}

}  // namespace gfx
