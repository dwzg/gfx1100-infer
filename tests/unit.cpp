// Unit tests of the parts that need neither a model nor a GPU: the JSON value, the lookup of
// guesses, and the weight decoders' block sizes. Run by CTest (`ctest --test-dir build`).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/chat.h"
#include "core/env.h"
#include "core/json.h"
#include "core/lookup.h"
#include "core/sampler.h"
#include "core/gguf.h"
#include "core/safetensors.h"

using namespace gfx;

namespace {

int g_failed = 0, g_checked = 0;
void check(bool ok, const char *what, int line) {
    g_checked++;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAILED line %d: %s\n", line, what);
    }
}
#define CHECK(cond) check((cond), #cond, __LINE__)

bool parse_fails(const char *text) {
    try {
        Json::parse(text);
    } catch (const std::runtime_error &) { return true; }
    return false;
}

void test_json() {
    // A document comes back the way it went in: key order and number spelling are kept.
    const std::string doc = R"({"b":1,"a":[1.50,true,null,"x\ny"],"n":-0.0,"big":12345678901234567890})";
    CHECK(Json::parse(doc).dump() == doc);
    CHECK(Json::parse(" { \"k\" : [ 1 , 2 ] } ").dump() == R"({"k":[1,2]})");
    CHECK(Json::parse(R"({"k":[1,2]})").dump(true) == R"({"k": [1, 2]})");
    CHECK(Json::parse(R"({"b":1,"a":{"d":1,"c":2}})").dump_sorted() == R"({"a":{"c":2,"d":1},"b":1})");

    const Json j = Json::parse(R"({"s":"text","i":42,"f":2.5,"t":true,"a":[1,2,3],"o":{"x":null}})");
    CHECK(j.is_object() && j.members().size() == 6);
    CHECK(j["s"].str() == "text" && j["i"].integer() == 42 && j["f"].number() == 2.5 && j["t"].boolean());
    CHECK(j["a"].items().size() == 3 && j["a"].items()[2].integer() == 3);
    CHECK(j["o"]["x"].is_null() && j.has("o") && !j.has("missing"));
    // Lenient readers: a missing member or another type gives the default.
    CHECK(j["missing"].is_null() && j["missing"].str().empty() && j["s"].integer(7) == 7 && j["i"].str().empty());

    // Escapes, both ways.
    CHECK(Json::parse(R"("a\"b\\c\/d\u0041\u00e9\ud83d\ude00")").str() == "a\"b\\c/dA\xC3\xA9\xF0\x9F\x98\x80");
    std::string quoted;
    json_quote(quoted, "tab\there \"quoted\" \x01");
    CHECK(Json::parse(quoted).str() == "tab\there \"quoted\" \x01");
    quoted.clear();
    json_quote(quoted, "bad \xFF byte");   // not UTF-8: replaced, and still a valid document
    CHECK(Json::parse(quoted).str() == "bad \xEF\xBF\xBD byte");
    // The parser replaces such bytes as well: two names that differ in them only are one member,
    // as they would be once written (found by fuzz_json).
    CHECK(Json::parse("\"\xFF \xC3\xA9 \xE2\x82\"").str() == "\xEF\xBF\xBD \xC3\xA9 \xEF\xBF\xBD\xEF\xBF\xBD");
    const Json same = Json::parse("{\"\xFF\":6,\"\xB6\":7}");
    CHECK(same.members().size() == 1 && same.dump() == Json::parse(same.dump()).dump());

    // Building.
    Json o = Json::object();
    o.set("n", 1).set("list", Json::array().push(1).push("two"));
    o.set("n", 2);   // replaces
    CHECK(o.dump() == R"({"n":2,"list":[1,"two"]})");

    for (const char *bad : {"", "{", "[1,]", "{\"a\":}", "{\"a\" 1}", "tru", "\"unterminated", "[1 2]", "{} x", "\"\\u12\"", "01"}) CHECK(parse_fails(bad));
}

void test_lookup() {
    // A passage that occurred before is guessed once its first tokens recur, and followed on.
    Lookup lk(4);
    std::vector<int32_t> passage;
    for (int32_t t = 100; t < 140; t++) passage.push_back(t);
    for (int32_t t : passage) lk.push(t);
    for (int32_t t = 500; t < 520; t++) lk.push(t);   // something else in between
    int32_t out[16];
    // The passage begins again: nothing to go by for the first three tokens (min_match is 4).
    for (int i = 0; i < 3; i++) {
        CHECK(lk.guess(passage[i], out, 16) == 0);
        lk.push(passage[i]);
    }
    int n = lk.guess(passage[3], out, 16);
    CHECK(n == 16);
    bool follows = true;
    for (int i = 0; i < n; i++) follows = follows && out[i] == passage[4 + i];
    CHECK(follows);
    // All of it was right: the passage is followed without a new match.
    lk.push(passage[3]);
    for (int i = 0; i < 15; i++) lk.push(out[i]);
    lk.result(16, 16);
    n = lk.guess(out[15], out, 8);
    CHECK(n == 8 && out[0] == passage[20]);
    // Text with nothing to copy gives no guess.
    Lookup fresh(4);
    for (int32_t t = 0; t < 50; t++) fresh.push(t);
    CHECK(fresh.guess(50, out, 16) == 0);
    // The number of tokens asked for is respected.
    Lookup small(2);
    for (int32_t t : {1, 2, 3, 4, 5, 1}) small.push(t);
    CHECK(small.guess(2, out, 2) == 2 && out[0] == 3 && out[1] == 4);
}

void test_env() {
    // Every switch has a name, a kind and a description, and no name twice.
    for (int a = 0; a < (int)Env::count_; a++) {
        const EnvSwitch &s = env_switch((Env)a);
        CHECK(std::string(s.name).rfind("GFX_", 0) == 0 && s.kind[0] && s.doc[0]);
        for (int b = 0; b < a; b++) CHECK(std::string(s.name) != env_switch((Env)b).name);
    }
}

void test_quant_types() {
    // Block sizes of the weight formats, as the GGUF format defines them.
    struct {
        uint32_t type;
        const char *name;
        uint32_t elems, bytes;
    } want[] = {
        {2, "Q4_0", 32, 18},    {8, "Q8_0", 32, 34},    {11, "Q3_K", 256, 110}, {12, "Q4_K", 256, 144},
        {13, "Q5_K", 256, 176}, {14, "Q6_K", 256, 210}, {20, "IQ4_NL", 32, 18}, {23, "IQ4_XS", 256, 136},
    };
    for (const auto &w : want) {
        const TypeInfo *t = type_info(w.type);
        CHECK(t && std::string(t->name) == w.name && t->block_elems == w.elems && t->block_bytes == w.bytes);
    }
    CHECK(type_info(9999) == nullptr);
}

// The chat format is told from the template's text. Qwen 3.8's and Qwen 4's templates both speak
// of a "Reasoning effort": the first as sentences inside its system message, the second as a
// system turn of its own with the level as a variable, and only the second is the Qwen 4 format.
// Steps repeated at the end of a conversation: one call over and over, two calls in turn; not
// across a message of the user's, not with another result, and reasoning or ids do not count.
void test_repeat() {
    auto step = [](const std::string &cmd, const std::string &result, int id, const std::string &thought = "") {
        return std::string(R"({"role":"assistant","content":[)") + (thought.empty() ? "" : R"({"type":"thinking","thinking":")" + thought + R"("},)") +
               R"({"type":"tool_use","id":"t)" + std::to_string(id) + R"(","name":"Bash","input":{"command":")" + cmd + R"("}}]},)" +
               R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t)" + std::to_string(id) + R"(","content":")" + result + R"("}]})";
    };
    auto conv = [](const std::vector<std::string> &parts) {
        std::string s = R"([{"role":"user","content":"Find it."})";
        for (const std::string &p : parts) s += "," + p;
        return Json::parse(s + "]");
    };
    Repeat r = trailing_repeat(conv({step("ls", "a", 1), step("grep x", "none", 2), step("grep x", "none", 3, "hm"), step("grep x", "none", 4)}));
    CHECK(r.period == 1 && r.times == 3);
    r = trailing_repeat(conv({step("a", "1", 1), step("b", "2", 2), step("a", "1", 3), step("b", "2", 4), step("a", "1", 5), step("b", "2", 6)}));
    CHECK(r.period == 2 && r.times == 3);
    r = trailing_repeat(conv({step("a", "1", 1), step("a", "1", 2), step("a", "1", 3), step("a", "1", 4), step("a", "1", 5), step("a", "1", 6)}));
    CHECK(r.period == 1 && r.times == 6);
    CHECK(trailing_repeat(conv({step("a", "1", 1), step("a", "2", 2), step("a", "3", 3)})).times < 2);   // a poll whose answer changes
    CHECK(trailing_repeat(conv({step("a", "1", 1), step("b", "1", 2), step("c", "1", 3)})).times < 2);
    CHECK(trailing_repeat(conv({step("a", "1", 1), step("a", "1", 2), R"({"role":"assistant","content":[{"type":"text","text":"Done."}]})"})).times < 2);
    r = trailing_repeat(conv({step("a", "1", 1), step("a", "1", 2), R"({"role":"assistant","content":"x"},{"role":"user","content":"again"})",
                              step("a", "1", 3), step("a", "1", 4)}));
    CHECK(r.period == 1 && r.times == 2);
    // text the client puts beside a result does not hide the repetition
    const std::string with_text =
        R"({"role":"assistant","content":[{"type":"tool_use","id":"t9","name":"Bash","input":{"command":"a"}}]},)"
        R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t9","content":"1"},{"type":"text","text":"<system-reminder>todo</system-reminder>"}]})";
    r = trailing_repeat(conv({step("a", "1", 1), step("a", "1", 2), with_text}));
    CHECK(r.period == 1 && r.times == 3);
    const Json noted = with_repeat_note(conv({step("a", "1", 1), step("a", "1", 2), step("a", "1", 3)}), {1, 3});
    const Json &last = noted.items().back()["content"];
    CHECK(noted.items().size() == 7 && last.items().size() == 2 && last.items()[0]["type"].str() == "tool_result");
    CHECK(last.items()[1]["text"].str().find("The last 3 tool calls were identical") != std::string::npos);
    CHECK(trailing_repeat(noted).times == 3);   // the note itself changes nothing
    // a search whose lines come in another order is the same result
    r = trailing_repeat(conv({step("grep -r", "a.rs:1\\nb.rs:2", 1), step("grep -r", "b.rs:2\\na.rs:1", 2), step("grep -r", "a.rs:1\\nb.rs:2", 3)}));
    CHECK(r.period == 1 && r.times == 3);
}

void test_chat_format() {
    auto detect = [](const std::string &tmpl) { return detect_chat_format(tmpl); };
    const ChatFormat q38 = detect("{%- if enable_thinking %}{%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully.' %}"
                                  "{%- endif %}{{- '<|im_start|>assistant\\n' }}{{- '<think>\\n' }}");
    CHECK(q38.supported && q38.name == "chatml" && q38.think_tag && !q38.effort);
    CHECK(q38.start("", false).empty() && q38.start("S", true) == "<|im_start|>system\nS<|im_end|>\n");
    CHECK(q38.reply_start(true) == "<|im_start|>assistant\n<think>\n" && q38.reply_start(false) == "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    const ChatFormat q4 =
        detect("{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}{{- '<|im_start|>assistant\\n' -}}{{- '<think>' -}}");
    CHECK(q4.supported && q4.name == "qwen4" && q4.effort);
    CHECK(q4.start("", false) == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    CHECK(q4.start("", true, "low") == "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n");
    CHECK(q4.reply_start(true) == "<|im_start|>assistant\n<think>" && q4.reply_start(false) == "<|im_start|>assistant\n<think></think>");
    // a rewritten template, as fine-tunes of Qwen 4 ship them: the effort line as text at the start of the system turn
    const ChatFormat q4r = detect("{%- if messages[0]['role'] == 'system' -%}\n<|im_start|>system\n{{ messages[0]['content'] }}{%- else "
                                  "-%}\n<|im_start|>system\nReasoning effort is set to high.\n"
                                  "{%- endif -%}<|im_end|>{%- if add_generation_prompt %}\n<|im_start|>assistant\n<think>\n{%- endif %}");
    CHECK(q4r.supported && q4r.name == "qwen4" && q4r.effort);
    CHECK(!detect("{{ bos_token }}{% for m in messages %}[INST]{% endfor %}").supported);
}

}  // namespace

// The sampler finds its candidates through the largest logit of every block of 64: against the
// plain way (sort the whole vocabulary), and the most likely token against std::max_element,
// with equal logits among the largest.
static void test_sampler() {
    const int n = 5000;
    uint64_t state = 12345;
    auto rnd = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t)(state >> 33);
    };
    for (int round = 0; round < 200; round++) {
        std::vector<float> l(n);
        for (auto &v : l) v = (float)(rnd() % 20000) / 1000.0f - 10.0f;
        for (int i = 0; i < 12; i++) l[rnd() % n] = 11.0f + (float)(rnd() % 4);   // equal ones at the top
        CHECK(gfx::argmax(l.data(), n) == (int32_t)(std::max_element(l.begin(), l.end()) - l.begin()));
        gfx::SamplerParams p;
        p.temperature = 0.8f;
        p.top_k = 1 + (int)(rnd() % 12);
        p.top_p = round % 2 ? 0.9f : 1.0f;
        p.seed = round;
        // the plain way, with the same order among equal logits (the lower token first)
        std::vector<std::pair<float, int32_t>> c(n);
        for (int i = 0; i < n; i++) c[i] = {l[i], i};
        std::sort(c.begin(), c.end(), [](const auto &a, const auto &b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        c.resize(p.top_k);
        const float mx = c[0].first;
        double sum = 0;
        for (auto &e : c) sum += e.first = std::exp((e.first - mx) / p.temperature);
        if (p.top_p < 1.0f) {
            double acc = 0;
            size_t cut = c.size();
            for (size_t i = 0; i < c.size(); i++)
                if ((acc += c[i].first / sum) >= p.top_p) {
                    cut = i + 1;
                    break;
                }
            c.resize(cut);
            sum = 0;
            for (auto &e : c) sum += e.first;
        }
        std::mt19937_64 rng(p.seed);
        const double r = std::uniform_real_distribution<double>(0.0, sum)(rng);
        double acc = 0;
        int32_t want = c.back().second;
        for (auto &e : c)
            if (r < (acc += e.first)) {
                want = e.second;
                break;
            }
        CHECK(gfx::Sampler(p).sample(l.data(), n) == want);
        // The same from the blocks of 64 that hold the largest logits, as the card sends them:
        // as many blocks as candidates, or more; the largest and the second largest from two.
        if (round % 5 == 0) l[n - 1 - rnd() % 8] = 20.0f;   // the largest in the last, short block
        std::vector<int32_t> blk;
        std::vector<float> val;
        for (int extra = 0; extra < 3; extra++) {
            gfx::top_blocks(l.data(), n, p.top_k + 3 * extra, blk, val);
            const gfx::LogitView v{n, nullptr, (int)blk.size(), blk.data(), val.data()};
            CHECK(gfx::Sampler(p).sample(v) == gfx::Sampler(p).sample(l.data(), n));
            CHECK(gfx::argmax(v) == gfx::argmax(l.data(), n));
        }
        gfx::top_blocks(l.data(), n, 2, blk, val);
        const gfx::LogitView two{n, nullptr, (int)blk.size(), blk.data(), val.data()}, all{n, l.data()};
        const int32_t a = gfx::argmax(two);
        CHECK(a == gfx::argmax(all) && gfx::runner_up(two, a) == gfx::runner_up(all, a));
        gfx::SamplerParams greedy;
        greedy.temperature = 0;
        CHECK(gfx::Sampler(greedy).sample(two) == a && gfx::Sampler(greedy).blocks_needed() == 1 && gfx::Sampler(p).blocks_needed() == p.top_k);
        // A banned token is never drawn; the draw is then the one from the logits without it, from
        // all of them or from the blocks (one more per banned token), greedy or not.
        gfx::SamplerParams pb = p, gb = greedy;
        pb.banned = gb.banned = {a};
        std::vector<float> without = l;
        without[a] = -3e38f;
        gfx::top_blocks(l.data(), n, pb.top_k + 1, blk, val);
        const gfx::LogitView vb{n, nullptr, (int)blk.size(), blk.data(), val.data()};
        const int32_t want_b = gfx::Sampler(p).sample(without.data(), n);
        CHECK(gfx::Sampler(pb).sample(vb) == want_b && gfx::Sampler(pb).sample(l.data(), n) == want_b && want_b != a);
        gfx::top_blocks(l.data(), n, 2, blk, val);
        const gfx::LogitView gv{n, nullptr, (int)blk.size(), blk.data(), val.data()};
        CHECK(gfx::Sampler(gb).sample(gv) == gfx::argmax(without.data(), n) && gfx::Sampler(gb).sample(l.data(), n) == gfx::argmax(without.data(), n));
        CHECK(gfx::Sampler(pb).blocks_needed() == p.top_k + 1 && gfx::Sampler(gb).blocks_needed() == 2);
    }
}

void test_safetensors() {
    const auto file = [](const std::string &header, size_t data) {
        std::vector<uint8_t> f(8 + header.size() + data);
        const uint64_t n = header.size();
        memcpy(f.data(), &n, 8);
        memcpy(f.data() + 8, header.data(), n);
        return f;
    };
    const auto fails = [](const std::vector<uint8_t> &f) {
        try {
            SafeTensors::parse(f.data(), f.size());
        } catch (const std::runtime_error &) { return true; }
        return false;
    };
    auto f =
        file(R"({"__metadata__":{"a":"b"},"h":{"dtype":"BF16","shape":[2,1],"data_offsets":[0,4]},"f":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})", 8);
    const uint16_t bf[2] = {0x3FC0, 0xC000};   // 1.5, -2
    const float one = 0.25f;
    memcpy(f.data() + f.size() - 8, bf, 4);
    memcpy(f.data() + f.size() - 4, &one, 4);
    const auto t = SafeTensors::parse(f.data(), f.size());
    CHECK(t.size() == 2 && t.at("h").elems() == 2 && t.at("h").at(0) == 1.5f && t.at("h").at(1) == -2.0f && t.at("f").at(0) == 0.25f);
    uint16_t half[2];
    t.at("h").to_f16(half, 0, 2);
    CHECK(half[0] == 0x3E00 && half[1] == 0xC000);
    CHECK(fails({1, 2, 3}));
    CHECK(fails({255, 255, 255, 255, 255, 255, 255, 255, 0}));   // a header longer than the file
    CHECK(fails(file(R"({"h":{"dtype":"F16","shape":[2],"data_offsets":[0,8]}})", 8)));                       // size and shape
    CHECK(fails(file(R"({"h":{"dtype":"F16","shape":[4],"data_offsets":[4,12]}})", 8)));                      // past the end
    CHECK(fails(file(R"({"h":{"dtype":"F16","shape":[4294967296,4294967296,2],"data_offsets":[0,0]}})", 8)));   // overflow
    CHECK(fails(file(R"({"h":{"dtype":"F16","shape":[-1],"data_offsets":[0,2]}})", 8)));
    CHECK(fails(file(R"({"h":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}})", 8)));
}

int main() {
    test_safetensors();
    test_sampler();
    test_chat_format();
    test_repeat();
    test_json();
    test_lookup();
    test_env();
    test_quant_types();
    printf("%d checks, %d failed\n", g_checked, g_failed);
    return g_failed ? 1 : 0;
}
