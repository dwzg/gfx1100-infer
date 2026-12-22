// Unit tests of the parts that need neither a model nor a GPU: the JSON value, the lookup of
// guesses, the weight decoders' block sizes and the image decoders. Run by CTest (`ctest --test-dir build`).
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
#include "core/image.h"
#include "core/video.h"
#include "core/vision.h"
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

// The image decoders. The files are small ones made with cjpeg (JPEG) and Python's zlib (PNG); the
// expected pixels are what `djpeg -dct int` and ImageMagick (alpha over white) make of them,
// hashed with FNV-1a.
const char *const kPngDynamic = // 6x5 RGBA, all five filters, a dynamic Huffman block
    "iVBORw0KGgoAAAANSUhEUgAAAAYAAAAFCAYAAABmWJ3mAAAAe0lEQVR42g3KvQqFIACG4c4PONV0XESnEBt0EHQyFKEWQWhpyDm6/zv4ju/6vMPQG8cRjDEopVbnHHLOeBFCQCnFPM+LtRYpJdRa"
    "7/c0TRBC/LTWCCGglHJc14VPvwcpJbz32Pd97YDWGr6ccxhjEGNctm3DeZ54nuf+A62hJ2HLqy3wAAAAAElFTkSuQmCC";
const char *const kPngInterlaced = // 9x7 RGB, Adam7
    "iVBORw0KGgoAAAANSUhEUgAAAAkAAAAHCAIAAAEi/sChAAAAsklEQVR42hWOIW4DQQxFPy0JCI00ClhgErqkI4UELHSpT1CwB7AKSkODBls5QYBpuPGgpbmBD1DQCXjggSc9AMiBDmBQu6UdUQEf"
    "Xm1x2wBG5Ul5cV6Tb++g5qq5eV4yHyiAAA3ooym8F54bS+dfFJvE1mbe7Q8lZ8l7y13PH4BQ6KPSXuigNDU6Oc2dzknLe6booeos+qW6Nr263rs+U8dLoMSphkhcNbzFy2PX4zPj+x+ZkE2liX30"
    "ywAAAABJRU5ErkJggg==";
const char *const kPngPalette = // 5x3, two-bit palette indices, tRNS
    "iVBORw0KGgoAAAANSUhEUgAAAAUAAAADAgMAAAAmWC1rAAAADFBMVEX/AAAA/wAAAP8KFB4iiCkEAAAAA3RSTlMAgP/s97MYAAAAEUlEQVR42mOQdmB40sAQzwAACdMCH7sTaZAAAAAASUVORK5C"
    "YII=";
const char *const kJpegBaseline = // 13x11, 2x2 chroma subsampling
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09P"
    "T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0//wAARCAALAA0DASIAAhEBAxEB/8QAFgABAQEAAAAAAAAAAAAAAAAAAwQF/8QAHxAAAgEEAgMAAAAAAAAAAAAA"
    "AQIEAAMRIRIiM0HB/8QAFAEBAAAAAAAAAAAAAAAAAAAABf/EAB0RAAEEAgMAAAAAAAAAAAAAAAEAAgMEERITInH/2gAMAwEAAhEDEQA/AAlyIMvy45DR67NHGjc1Y2irLnXrFZ0tFtyUKDBz9q+M"
    "SqddZAJoqSy9oBjOETJtRPGO3q//2Q==";
const char *const kJpegProgressive = // 13x11, 2x1 chroma subsampling, ten scans
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09P"
    "T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0//wgARCAALAA0DASEAAhEBAxEB/8QAFgABAQEAAAAAAAAAAAAAAAAAAwIE/8QAFgEBAQEAAAAAAAAAAAAAAAAA"
    "BAAD/9oADAMBAAIQAxAAAAE5wJnc9//EABYQAQEBAAAAAAAAAAAAAAAAAAIAIf/aAAgBAQABBQJIKJliN//EABoRAAICAwAAAAAAAAAAAAAAAAABAhEDBBL/2gAIAQMBAT8BwulUzaS7P//EABkR"
    "AAMAAwAAAAAAAAAAAAAAAAABAwIhMf/aAAgBAgEBPwF1c+GW0f/EABYQAQEBAAAAAAAAAAAAAAAAACEAEP/aAAgBAQAGPwJjf//EABkQAQADAQEAAAAAAAAAAAAAAAEAESFhcf/aAAgBAQABPyHt"
    "vJYOEhAqYMn/2gAMAwEAAgADAAAAEOf/xAAXEQEBAQEAAAAAAAAAAAAAAAABABFB/9oACAEDAQE/ED50bAX/xAAXEQEBAQEAAAAAAAAAAAAAAAABABEx/9oACAECAQE/EDRXJobf/8QAGRABAAMB"
    "AQAAAAAAAAAAAAAAAQARQSHB/9oACAEBAAE/EMnTjpl8djmVHM037G4rBZ//2Q==";
const char *const kJpegGrayRestart = // 13x11 grayscale, a restart marker after every block
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//wAALCAALAA0BAREA/8QAFgABAQEA"
    "AAAAAAAAAAAAAAAAAwQF/8QAHxAAAgEEAgMAAAAAAAAAAAAAAQIEAAMRIRIiM0HB/90ABAAC/9oACAEBAAA/AAlyIMvy45DR67NHGjc1Y2irLnXrFf/Qw5aLbkoUGDn7V8YlU66yATX/2Q==";

static uint64_t fnv1a(const std::vector<uint8_t> &b) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const uint8_t x : b) h = (h ^ x) * 0x100000001b3ull;
    return h;
}

// The decoder's message, or "" when it decodes.
static std::string image_error(const std::vector<uint8_t> &f, uint64_t max_pixels = 64ull << 20) {
    try {
        decode_image(f.data(), f.size(), max_pixels);
    } catch (const std::runtime_error &e) { return e.what(); }
    return "";
}

static bool base64_fails(std::string_view s) {
    try {
        base64_decode(s);
    } catch (const std::runtime_error &) { return true; }
    return false;
}

// A PNG from unfiltered rows (filter byte included), in one stored deflate block. CRCs and the
// Adler sum are left zero: the decoder does not check them.
static std::vector<uint8_t> png_file(uint32_t w, uint32_t h, int ctype, int depth, const std::vector<uint8_t> &rows) {
    std::vector<uint8_t> f = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    const auto u32 = [&](uint32_t v) {
        for (int s = 24; s >= 0; s -= 8) f.push_back((uint8_t)(v >> s));
    };
    const auto chunk = [&](const char *type, const std::vector<uint8_t> &d) {
        u32((uint32_t)d.size());
        f.insert(f.end(), type, type + 4);
        f.insert(f.end(), d.begin(), d.end());
        u32(0);
    };
    std::vector<uint8_t> ihdr = {(uint8_t)(w >> 24),
                                 (uint8_t)(w >> 16),
                                 (uint8_t)(w >> 8),
                                 (uint8_t)w,
                                 (uint8_t)(h >> 24),
                                 (uint8_t)(h >> 16),
                                 (uint8_t)(h >> 8),
                                 (uint8_t)h,
                                 (uint8_t)depth,
                                 (uint8_t)ctype,
                                 0,
                                 0,
                                 0};
    chunk("IHDR", ihdr);
    const uint16_t n = (uint16_t)rows.size();
    std::vector<uint8_t> z = {0x78, 0x01, 0x01, (uint8_t)n, (uint8_t)(n >> 8), (uint8_t)~n, (uint8_t)(~n >> 8)};
    z.insert(z.end(), rows.begin(), rows.end());
    z.insert(z.end(), 4, 0);
    chunk("IDAT", z);
    chunk("IEND", {});
    return f;
}

void test_image() {
    struct Case {
        const char *b64, *format;
        int w, h;
        uint64_t hash;
        int x, y;
        uint8_t r, g, b;
        int tail;   // how many of the last bytes may be missing
    };
    const Case cases[] = {
        {kPngDynamic, "png", 6, 5, 0x43cc55f555afbbf2ull, 2, 1, 226, 226, 226, 16},
        {kPngInterlaced, "png", 9, 7, 0x12e94c06b3ee684full, 2, 1, 60, 40, 18, 16},
        {kPngPalette, "png", 5, 3, 0xd5a852a675eaa902ull, 2, 1, 127, 255, 127, 16},   // green at half alpha over white
        {kJpegBaseline, "jpeg", 13, 11, 0x7a1b8b1abda6592eull, 2, 1, 65, 213, 117, 2},
        {kJpegProgressive, "jpeg", 13, 11, 0xd37b2067dadb6008ull, 2, 1, 53, 220, 114, 0},
        {kJpegGrayRestart, "jpeg", 13, 11, 0xd41d1fe22db5eb6dull, 2, 1, 158, 158, 158, 2},
    };
    for (const Case &c : cases) {
        const std::vector<uint8_t> f = base64_decode(c.b64);
        CHECK(image_format(f.data(), f.size()) == c.format);
        Image im;
        try {
            im = decode_image(f.data(), f.size());
        } catch (const std::runtime_error &e) { fprintf(stderr, "%s: %s\n", c.format, e.what()); }
        CHECK(im.w == c.w && im.h == c.h && im.rgb.size() == (size_t)c.w * c.h * 3);
        CHECK(fnv1a(im.rgb) == c.hash);
        const size_t p = ((size_t)c.y * c.w + c.x) * 3;
        CHECK(im.rgb.size() > p + 2 && im.rgb[p] == c.r && im.rgb[p + 1] == c.g && im.rgb[p + 2] == c.b);
        // Any prefix either decodes or is refused. Only the end may be missing: the last CRC and
        // IEND of a PNG, the end marker of a sequential JPEG (a progressive one may lack scans).
        int refused = 0;
        for (size_t n = 0; n < f.size(); n++) refused += !image_error(std::vector<uint8_t>(f.begin(), f.begin() + n)).empty();
        CHECK(refused == (int)f.size() - c.tail);
    }
    CHECK(image_error(base64_decode(kPngPalette), 14).find("too large") != std::string::npos);   // 15 pixels

    // EXIF orientation 6 (turned a quarter to the left): the picture comes out turned back.
    {
        const std::vector<uint8_t> plain = base64_decode(kJpegBaseline);
        const uint8_t app1[] = {0xFF, 0xE1, 0, 34,   'E', 'x', 'i', 'f', 0, 0, 'M', 'M', 0, 42, 0, 0, 0, 8,
                                0,    1,    1, 0x12, 0,   3,   0,   0,   0, 1, 0,   6,   0, 0,  0, 0, 0, 0};
        std::vector<uint8_t> turned = plain;
        turned.insert(turned.begin() + 2, app1, app1 + sizeof(app1));
        const Image a = decode_image(plain.data(), plain.size()), b = decode_image(turned.data(), turned.size());
        bool same = b.w == a.h && b.h == a.w;
        for (int y = 0; same && y < b.h; y++)
            for (int x = 0; x < b.w; x++) same = same && memcmp(&b.rgb[((size_t)y * b.w + x) * 3], &a.rgb[((size_t)(a.h - 1 - x) * a.w + y) * 3], 3) == 0;
        CHECK(same);
    }

    // PNGs built here: a stored block, 16-bit samples reduced to their high byte, gray with alpha.
    {
        const std::vector<uint8_t> f = png_file(2, 1, 2, 16, {0, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xFF, 0xFF, 0, 0, 0x80, 0x01});
        const Image im = decode_image(f.data(), f.size());
        CHECK(im.w == 2 && im.h == 1 && im.rgb == std::vector<uint8_t>({0x12, 0x56, 0x9A, 0xFF, 0x00, 0x80}));
        const std::vector<uint8_t> ga = png_file(3, 1, 4, 8, {0, 10, 255, 10, 0, 10, 128});
        CHECK(decode_image(ga.data(), ga.size()).rgb == std::vector<uint8_t>({10, 10, 10, 255, 255, 255, 132, 132, 132}));
    }
    CHECK(image_error(png_file(1, 1, 2, 8, {5, 1, 2, 3})).find("filter") != std::string::npos);
    CHECK(image_error(png_file(1, 2, 2, 8, {0, 1, 2, 3})).find("truncated") != std::string::npos);
    CHECK(!image_error(png_file(1, 1, 2, 3, {0, 1})).empty());                              // bit depth 3
    CHECK(!image_error(png_file(0, 1, 2, 8, {0})).empty());                                  // no width
    CHECK(image_error(png_file(100000, 100000, 2, 8, {0})).find("too large") != std::string::npos);
    {
        std::vector<uint8_t> f = png_file(1, 1, 2, 8, {0, 1, 2, 3});
        f[41] = 0x00;   // the zlib header: not deflate
        CHECK(image_error(f).find("zlib") != std::string::npos);
    }

    // What is refused, and says why.
    {
        std::vector<uint8_t> f = base64_decode(kJpegBaseline);
        size_t sof = 2;
        while (sof + 1 < f.size() && !(f[sof] == 0xFF && f[sof + 1] == 0xC0)) sof++;
        std::vector<uint8_t> g = f;
        g[sof + 1] = 0xC9;
        CHECK(image_error(g).find("arithmetic") != std::string::npos);
        g = f, g[sof + 4] = 12;
        CHECK(image_error(g).find("12-bit") != std::string::npos);
        g = f, g[sof + 9] = 4;
        CHECK(image_error(g).find("CMYK") != std::string::npos);
        g = f, g[sof + 5] = g[sof + 6] = 0;   // height 0: a DNL marker would give it
        CHECK(image_error(g).find("DNL") != std::string::npos);
        g.assign(f.begin(), f.end() - 40);
        CHECK(image_error(g).find("truncated") != std::string::npos);
    }
    const char gif[] = "GIF89a\x01\x00\x01\x00", webp[] = "RIFF\x10\x00\x00\x00WEBPVP8 ";
    CHECK(image_error(std::vector<uint8_t>(gif, gif + sizeof(gif) - 1)) == "GIF images are not supported");
    CHECK(image_error(std::vector<uint8_t>(webp, webp + sizeof(webp) - 1)) == "WebP images are not supported");
    CHECK(!image_error({'B', 'M', 0, 0}).empty() && !image_error({}).empty() && image_format(nullptr, 0).empty());

    // base64
    const auto text = [](std::string_view s) {
        const std::vector<uint8_t> v = base64_decode(s);
        return std::string(v.begin(), v.end());
    };
    CHECK(text("TWFu") == "Man" && text("TWE=") == "Ma" && text("TWE") == "Ma" && text("TQ==") == "M" && text("TQ") == "M" && text("").empty());
    CHECK(text(" TW\r\nFu\tYQ== ") == "Mana" && text("+/+/") == "\xFB\xFF\xBF");
    for (const char *bad : {"TWF*", "T", "TQ=a", "TQ===", "TWFuT", "TW-u", "TW_u", "TWFu\x80"}) CHECK(base64_fails(bad));
}

// Images as tokens (core/vision.h): the ids, the rotary positions Hugging Face's get_rope_index
// gives, the sizes smart_resize picks, and the store's reuse and letting go.
void test_vision() {
    for (int slot : {0, 1, 77, k_media_max_slots - 1})
        for (int index : {0, 1, 300, k_media_max_tokens - 1}) {
            const int32_t t = media_token(slot, index);
            CHECK(is_media(t) && t <= -2 && media_slot(t) == slot && media_index(t) == index);
        }
    CHECK(!is_media(0) && !is_media(-1) && !is_media(248056));

    VisionDesc d;
    d.patch = 16;
    d.merge = 2;
    d.out_dim = 4;
    int w, h;
    vision_size(d, 256, 192, 2048, w, h);   // 49,152 pixels: enlarged to at least 65,536, each side rounded up (smart_resize)
    CHECK(w == 320 && h == 224);
    vision_size(d, 4000, 3000, 300, w, h);   // at most 300 tokens
    CHECK(w % 32 == 0 && h % 32 == 0 && (w / 32) * (h / 32) <= 300 && (w / 32) * (h / 32) > 250);
    vision_size(d, 640, 480, 2048, w, h);   // a multiple of 32 within the limits stays
    CHECK(w == 640 && h == 480);

    // Muse Glimmer: stretched to whole squares of 28, never enlarged; windows of 16 x 16 squares.
    VisionDesc u;
    u.muse = true;
    u.patch = 14;
    u.merge = 2;
    u.window = 32;
    u.n_layer = 50;
    u.default_tokens = 1024;
    vision_size(u, 600, 400, 0, w, h);
    CHECK(w == 21 * 28 && h == 14 * 28);
    vision_size(u, 1500, 900, 0, w, h);
    CHECK(w == 41 * 28 && h == 24 * 28);
    vision_size(u, 10, 10, 0, w, h);
    CHECK(w == 28 && h == 28);
    vision_size(u, 6000, 40, 0, w, h);
    CHECK(w >= 28 && h >= 28 && (w / 28) * (h / 28) <= 1024);
    CHECK(!u.global(0) && !u.global(2) && u.global(3) && u.global(47) && !u.global(48) && u.global(49));
    const VisionWindows vw = vision_windows(u, 21, 18);
    CHECK(vw.square.size() == 21 * 18 && vw.square[16] == 21 && vw.square[256] == 16);
    CHECK(vw.first[255] == 0 && vw.last[255] == 256 && vw.first[256] == 256 && vw.last[256] == 256 + 5 * 16 && vw.last.back() == 21 * 18);
    std::vector<float> there(21 * 18 * 2);
    for (size_t i = 0; i < there.size(); i++) there[i] = (float)i;
    const std::vector<float> before = there;
    vw.apply(there, 2);
    CHECK(there != before && there[32] == 42.0f);
    vw.undo(there, 2);
    CHECK(there == before);

    // Videos: whole squares of 56 pixels, at most 256; the averaged squares in the merger's order.
    vision_size(u, 1280, 720, 0, w, h, 2);
    CHECK(w % 56 == 0 && h % 56 == 0 && (w / 56) * (h / 56) <= 256 && (w / 56) * (h / 56) > 200);
    vision_size(u, 1280, 720, 400, w, h, 2);
    CHECK((w / 56) * (h / 56) <= 100);
    VisionInput vi;
    vi.gw = 3, vi.gh = 2, vi.pool = 2;
    const std::vector<int> po = vision_pool_order(vi);
    CHECK(po.size() == 24 && po[0] == 0 && po[1] == 1 && po[2] == 6 && po[3] == 7 && po[4] == 2 && po[12] == 12 && po[23] == 23);
    CHECK(video_frames(1, 30) == std::vector<int>({0}) && video_frames(2, 30) == std::vector<int>({0, 1}));
    CHECK(video_frames(300, 30).size() == 20 && video_frames(300, 30).back() == 299 && video_frames(300, 30)[1] == 15 && video_frames(300, 30)[2] == 31);
    CHECK(video_frames(100000, 25).size() == 600 && video_frames(90, 30).size() == 6 && video_frames(110, 30).size() == 6);
    {
        VisionDesc t = u;
        t.n_embd = 4;
        int pairs = 0;
        ImageStore vs(
            t,
            [&](const VisionInput &in) {
                pairs += in.pool == 2 && !in.second.empty() && in.patches != in.second;
                return std::vector<float>((size_t)in.n_tokens() * t.out_dim);
            },
            1024);
        const Image black{112, 56, std::vector<uint8_t>(112 * 56 * 3, 0)}, white{112, 56, std::vector<uint8_t>(112 * 56 * 3, 255)};
        const int slot = vs.add_pair(black, white);
        CHECK(vs.tokens(slot).size() == 2 && vs.add_pair(black, white) != slot && vs.add_pair(white, black, slot) == slot);
        vs.rows(slot);
        CHECK(pairs == 1);
    }

    int encoded = 0;
    auto fake = [&](const VisionInput &in) {
        encoded++;
        std::vector<float> e((size_t)in.n_tokens() * 4);
        for (size_t i = 0; i < e.size(); i++) e[i] = (float)(i / 4) + 0.5f;   // a token's rows hold its index
        return e;
    };
    ImageStore store(d, fake, 2048, 1);   // keeps the embeddings of one image at most
    Image a{64, 32, std::vector<uint8_t>(64 * 32 * 3, 200)}, b{32, 96, std::vector<uint8_t>(32 * 96 * 3, 10)};
    const int sa = store.add(a), sb = store.add(b);
    int gw, gh;
    CHECK(sa != sb && store.grid(sa, gw, gh) && gw * gh >= 64 && gw == 2 * gh);
    CHECK(store.tokens(sb).size() == (size_t)[&] {
        store.grid(sb, gw, gh);
        return gw * gh;
    }());
    CHECK(encoded == 0);   // on first use only
    CHECK(store.rows(sa)[4 * 5] == 5.5f && encoded == 1);
    store.rows(sa);
    CHECK(encoded == 1);
    store.rows(sb);   // a's embeddings go
    CHECK(encoded == 2 && store.kept(sa));
    store.rows(sa);
    CHECK(encoded == 3);
    CHECK(!store.grid(99, gw, gh) && !store.kept(99));

    // Positions: text, then image a (gw x gh), then text again after its larger side.
    store.grid(sa, gw, gh);
    std::vector<int32_t> ids = {11, 12, 248056, 13};
    expand_media(ids, 248056, {sa}, store);
    CHECK((int)ids.size() == 3 + gw * gh && ids[2] == media_token(sa, 0) && ids.back() == 13);
    std::vector<RopePos> pos;
    for (size_t i = 0; i < ids.size(); i++) pos.push_back(rope_next(&store, i > 0, i ? ids[i - 1] : 0, i ? pos.back() : RopePos{}, ids[i]));
    CHECK(pos[0] == (RopePos{0, 0, 0}) && pos[1] == (RopePos{1, 1, 1}));
    CHECK(pos[2] == (RopePos{2, 2, 2}) && pos[3] == (RopePos{2, 2, 3}));
    CHECK(pos[2 + gw] == (RopePos{2, 3, 2}) && pos[1 + gw * gh] == (RopePos{2, 2 + gh - 1, 2 + gw - 1}));
    CHECK(pos.back() == (RopePos{2 + std::max(gw, gh), 2 + std::max(gw, gh), 2 + std::max(gw, gh)}));
    bool threw = false;
    try {
        rope_next(&store, true, 12, pos[1], media_token(sa, 1));   // an image entered past its first token
    } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    threw = false;
    try {
        std::vector<int32_t> two = {248056, 248056};
        expand_media(two, 248056, {sa}, store);
    } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    // Which rotary pairs take which position: [11, 11, 10] sections, interleaved t h w.
    const int sec[3] = {11, 11, 10};
    CHECK(rope_component(sec, 0) == 0 && rope_component(sec, 1) == 1 && rope_component(sec, 2) == 2 && rope_component(sec, 30) == 0);
    CHECK(rope_component(sec, 29) == 2 && rope_component(sec, 31) == 1 && rope_component(sec, 32) == 0);

    // Lookup never guesses an image's token.
    Lookup lk(2);
    for (int32_t t : {5, 6, media_token(0, 0), 7, 5}) lk.push(t);
    int32_t out[8];
    CHECK(lk.guess(6, out, 8) == 0);
}

int main() {
    test_vision();
    test_image();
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
