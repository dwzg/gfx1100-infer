#include "video/keyframes.h"
#include "core/quant.h"
#include "video/pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>

namespace gfx {

namespace {
constexpr uint32_t k_pad = 64;    // unused elements after a token's row (common.glsl: H_PAD)
constexpr uint32_t k_tile = 64;   // vid_linear computes 64 tokens x 64 rows at a time
constexpr uint32_t k_dim = 3072, k_hidden = 14336, k_heads = 24, k_head = 128, k_depth = 30, k_latent = 48, k_text = 512, k_text_dim = 4096, k_freq = 256;
constexpr uint32_t k_xs = k_dim + k_pad, k_qs = 3 * k_dim + k_pad, k_hs = k_hidden + k_pad, k_ss = k_heads * k_text + k_pad;   // elements per token
constexpr uint32_t k_context = 4, k_window_rows = 22, k_window_cols = 40;   // what a token sees
constexpr double k_time = 1000;   // the one step starts from pure noise

uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
uint32_t groups(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }

std::vector<float> values(const SafeTensor &t) {
    std::vector<float> v(t.elems());
    t.to_f32(v.data(), 0, v.size());
    return v;
}
// A layer of the model on one vector
std::vector<float> apply(const SafeTensors &m, const std::string &name, const std::vector<float> &x) {
    const auto w = values(m.get(name + ".weight"));
    auto y = values(m.get(name + ".bias"));
    if (w.size() != x.size() * y.size()) throw std::runtime_error(name + ": unexpected size");
    for (size_t r = 0; r < y.size(); r++) {
        double sum = 0;
        for (size_t c = 0; c < x.size(); c++) sum += (double)w[r * x.size() + c] * x[c];
        y[r] += (float)sum;
    }
    return y;
}
void silu(std::vector<float> &v) {
    for (float &x : v) x /= 1 + std::exp(-x);
}
// Value c of a token in tiles of 16 tokens x 16 values
size_t tiled(size_t token, size_t c, size_t stride) { return token / 16 * 16 * stride + c / 16 * 256 + token % 16 * 16 + c % 16; }
// cosine and sine of position / 10000^(i / pairs)
std::vector<float> angles(uint32_t n, uint32_t pairs) {
    std::vector<float> v;
    for (uint32_t p = 0; p < n; p++)
        for (uint32_t i = 0; i < pairs; i++) {
            const double a = p * std::pow(10000.0, -(double)i / pairs);
            v.insert(v.end(), {(float)std::cos(a), (float)std::sin(a)});
        }
    return v;
}
}  // namespace

struct RelayKeyframes::Impl {
    Device &dev;
    const SafeTensors &model;
    const uint32_t rows, cols, factor, stride;   // of the small frames; their pixels per value of a latent
    const uint32_t high = groups(rows, 2 * stride), wide = groups(cols, 2 * stride);   // tokens, each 2 x 2 values of a latent
    const uint32_t tiles_wide = groups(wide, 4), tiles = groups(high, 4) * tiles_wide, tokens = up(tiles * 16, k_tile);

    struct Linear {
        uint32_t in = 0, out = 0;
        Buffer w, bias;
    };
    struct Block {
        Linear qkv, out, cross_q, cross_out, up, down;
        Buffer norms, cross_norm, before[3], last;   // weights of wan_heads, wan_rms; parameters of wan_norm
        Buffer text_k, text_v;                       // per head, as matrices for vid_linear
    };
    std::vector<Block> blocks{k_depth};
    Linear conv1, conv2, project, patch, head;
    Buffer norm1, norm2, start, finish;
    Buffer host_picture, picture, host_noise, noise, patches, features, unfolded, host_out, out;
    Buffer y, n, qkv, heads, hidden, scores, keys, values_, time, space;
    std::vector<Buffer> x;                            // the residual stream of every key frame
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<Program>> programs;   // by stage and key frame
    uint32_t time_room = 0;

    Buffer upload(const void *data, uint64_t bytes) {
        Buffer b = dev.alloc(bytes);
        dev.upload(b, data, bytes);
        return b;
    }
    Buffer upload(const std::vector<float> &v) { return upload(v.data(), v.size() * 4); }
    Buffer matrix(uint64_t n, uint64_t stride) { return dev.alloc(up((uint32_t)n, k_tile) * stride * 2); }

    // One matrix of the rows of several
    Linear linear(const std::vector<std::string> &names) {
        Linear l;
        std::vector<uint16_t> w;
        std::vector<float> bias;
        for (const std::string &name : names) {
            SafeTensor t = model.get(name + ".weight");
            const bool conv = t.shape.size() == 4 && t.shape[2] == 3;
            if (t.shape.size() == 5) t.shape = {t.shape[0], t.elems() / t.shape[0]};   // 2 x 2 pixels: channel by channel
            const auto part = conv ? pack_conv33(t) : pack_linear(t);
            w.insert(w.end(), part.begin(), part.end());
            const auto b = pack_bias(model.get(name + ".bias"));
            bias.insert(bias.end(), b.begin(), b.end());
            l.out += (uint32_t)t.shape[0];
        }
        l.in = (uint32_t)(w.size() / l.out);
        l.w = upload(w.data(), w.size() * 2);
        l.bias = upload(bias);
        return l;
    }
    // gates, factors and offsets per channel, from 1 and 0 where nothing is given
    Buffer params(const float *gate, const float *factor, const float *offset, float one = 1) {
        std::vector<float> p(3 * k_dim);
        for (uint32_t c = 0; c < k_dim; c++) {
            p[c] = gate ? gate[c] : 1;
            p[k_dim + c] = factor ? one + factor[c] : 1;
            p[2 * k_dim + c] = offset ? offset[c] : 0;
        }
        return upload(p);
    }

    struct Recorder {
        Impl &m;
        Program &p;
        void linear(const std::string &label, const Linear &l, const Buffer &from, uint32_t xs, const Buffer &to, uint32_t ys, uint64_t n) {
            p.label(label);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{l.in / 16, xs, ys, 1, 0, 0, 0};
            p.dispatch(m.dev.pipeline("vid_linear_tiled", {}, 32), {R(l.w), R(from), W(to), R(l.bias)}, &pc, sizeof pc, groups(l.out, k_tile),
                       groups(n, k_tile));
        }
        void norm(const Buffer &x, const Buffer &params, bool add, bool normalise) {
            const struct {
                uint32_t stride, flags;
            } pc{k_xs, (add ? 1u : 0u) | (normalise ? 2u : 0u)};
            p.dispatch(m.dev.pipeline("wan_norm", {}, 64), {add ? W(x) : R(x), R(m.y), normalise ? W(m.n) : R(m.n), R(params)}, &pc, sizeof pc, m.tokens);
        }
        void rms(const Buffer &x, uint32_t stride, uint32_t width, const Buffer &weights, bool act, uint64_t n) {
            const struct {
                uint32_t stride, c4, act;
            } pc{stride, width / 4, act};
            p.dispatch(m.dev.pipeline("wan_rms", {}, 64), {W(x), R(weights)}, &pc, sizeof pc, (uint32_t)std::min<uint64_t>(n, 1024), groups(n, 1024));
        }
        void act(const char *kernel, const Buffer &b, uint32_t stride, uint32_t width, uint64_t n) {
            const struct {
                uint32_t stride, width;
            } pc{stride, width};
            p.dispatch(m.dev.pipeline(kernel, {}, 64), {W(b)}, &pc, sizeof pc, width / 16, groups(n, 16));
        }
        // The small frame and the noise to tokens
        void enter(const Buffer &x) {
            const uint32_t zoom = m.factor == 4 ? 4 : 1, unit = 4 * m.factor, wide = 2 * m.wide, high = 2 * m.high, width = m.conv1.in;
            p.copy(m.host_picture, m.picture);
            p.copy(m.host_noise, m.noise);
            p.label("enter");
            const struct {
                uint32_t pic_rows, pic_cols, rows, cols, zoom, unit, stride;
            } pc{m.rows, m.cols, high * m.stride, wide * m.stride, zoom, unit, width + k_pad};
            p.dispatch(m.dev.pipeline("wan_patch"), {R(m.picture), W(m.patches)}, &pc, sizeof pc, wide, high, 3);
            linear("lq_proj.conv1", m.conv1, m.patches, width + k_pad, m.features, m.conv1.out + k_pad, (uint64_t)high * wide);
            rms(m.features, m.conv1.out + k_pad, m.conv1.out, m.norm1, false, (uint64_t)high * wide);
            const uint32_t c4 = m.conv1.out / 4, cols = up(m.wide, 4);
            const struct {
                uint32_t c4, rows, cols, ss, stride, wide, ts, blocks, pic_rows, pic_cols;
            } up{c4, high, wide, m.conv1.out + k_pad, 2, cols, m.conv2.in + k_pad, 1, 0, 0};
            p.dispatch(m.dev.pipeline("relay_unfold", {}, 64), {R(m.features), W(m.unfolded)}, &up, sizeof up, groups((uint64_t)cols * c4, 64),
                       gfx::up(m.high, 4));
            linear("lq_proj.conv2", m.conv2, m.unfolded, m.conv2.in + k_pad, m.y, k_xs, m.tokens);
            rms(m.y, k_xs, k_dim, m.norm2, true, m.tokens);
            linear("lq_proj.out_proj", m.project, m.y, k_xs, x, k_xs, m.tokens);
            linear("patch_embedding", m.patch, m.noise, m.patch.in + k_pad, m.y, k_xs, m.tokens);
            norm(x, m.start, true, false);
        }
        void block(const Block &b, const Buffer &x, uint32_t frame) {
            norm(x, b.before[0], false, true);
            linear("attn1.to_qkv", b.qkv, m.n, k_xs, m.qkv, k_qs, m.tokens);
            const uint64_t plane = (uint64_t)m.tiles * 16 * k_xs * 2;
            const uint32_t slot = frame % k_context, planes = std::min(frame + 1, k_context);
            const struct {
                uint32_t wide, qs, ks, frame;
            } hp{m.tiles_wide, k_qs, k_xs, frame};
            p.dispatch(m.dev.pipeline("wan_heads", {}, 64),
                       {W(m.qkv), W(m.keys.sub(slot * plane, plane)), W(m.values_.sub(slot * plane, plane)), R(b.norms), R(m.time), R(m.space)}, &hp, sizeof hp,
                       m.tiles * 16);
            struct {
                uint32_t rows, cols, planes, clamped, window[4], first[4], qs, ks, os;
                float scale;
            } wp{m.high, m.wide, planes, 1, {}, {}, k_qs, k_xs, k_xs, 1 / std::sqrt((float)k_head)};
            for (uint32_t j = 0; j < planes; j++) {
                wp.window[j] = std::min(k_window_rows, m.high) | std::min(k_window_cols, m.wide) << 16;
                wp.first[j] = (frame - j) % k_context * m.tiles;
            }
            p.dispatch(m.dev.pipeline("vid_window_128x1", {}, 32), {R(m.qkv), R(m.keys), R(m.values_), W(m.heads)}, &wp, sizeof wp, m.tiles, k_heads);
            linear("attn1.to_out", b.out, m.heads, k_xs, m.y, k_xs, m.tokens);

            norm(x, b.before[1], true, true);
            linear("attn2.to_q", b.cross_q, m.n, k_xs, m.qkv, k_xs, m.tokens);
            rms(m.qkv, k_xs, k_dim, b.cross_norm, false, m.tokens);
            // a batch of products, one per head, whose columns are side by side
            p.label("attn2");
            const uint32_t head = k_head * 16, part = k_text * 16, each = k_text * k_head;
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } score{k_head / 16, k_xs, k_ss, 0, each, head, part}, sum{k_text / 16, k_ss, k_xs, 0, each, part, head};
            p.dispatch(m.dev.pipeline("vid_linear_tiled", {}, 32), {R(b.text_k), R(m.qkv), W(m.scores), R(m.patch.bias)}, &score, sizeof score, k_text / k_tile,
                       m.tokens / k_tile, k_heads);
            const uint32_t ss = k_ss;
            p.dispatch(m.dev.pipeline("wan_soft", {}, 64), {W(m.scores)}, &ss, 4, m.tokens, k_heads);
            p.dispatch(m.dev.pipeline("vid_linear_tiled", {}, 32), {R(b.text_v), R(m.scores), W(m.heads), R(m.patch.bias)}, &sum, sizeof sum, k_head / k_tile,
                       m.tokens / k_tile, k_heads);
            linear("attn2.to_out", b.cross_out, m.heads, k_xs, m.y, k_xs, m.tokens);

            norm(x, b.before[2], true, true);
            linear("ffn.0", b.up, m.n, k_xs, m.hidden, k_hs, m.tokens);
            act("relay_gelu", m.hidden, k_hs, k_hidden, m.tokens);
            linear("ffn.2", b.down, m.hidden, k_hs, m.y, k_xs, m.tokens);
            norm(x, b.last, true, false);
        }
        void leave(const Buffer &x) {
            norm(x, m.finish, false, true);
            linear("proj_out", m.head, m.n, k_xs, m.out, m.head.out + k_pad, m.tokens);
            p.copy(m.out, m.host_out);
        }
    };

    // The text's keys and values for every block, which never change
    void read_text() {
        const SafeTensor &prompt = model.get("prompt_embeds");
        if (prompt.elems() != (uint64_t)k_text * k_text_dim) throw std::runtime_error("prompt_embeds: unexpected size");
        std::vector<uint16_t> text((size_t)k_text * (k_text_dim + k_pad)), line(k_text_dim);
        for (uint32_t t = 0; t < k_text; t++) {
            prompt.to_f16(line.data(), (uint64_t)t * k_text_dim, k_text_dim);
            for (uint32_t c = 0; c < k_text_dim; c++) text[tiled(t, c, k_text_dim + k_pad)] = line[c];
        }
        const std::string e = "condition_embedder.text_embedder.linear_";
        const Linear first = linear({e + "1"}), second = linear({e + "2"});
        const Buffer input = upload(text.data(), text.size() * 2), middle = matrix(k_text, k_xs), context = matrix(k_text, k_xs);
        {
            Program p(dev);
            Recorder rec{*this, p};
            rec.linear(e + "1", first, input, k_text_dim + k_pad, middle, k_xs, k_text);
            rec.act("relay_gelu", middle, k_xs, k_dim, k_text);
            rec.linear(e + "2", second, middle, k_xs, context, k_xs, k_text);
            p.finish();
            p.run();
        }
        // The matrices are needed once: every block's go to the same memory.
        Linear once;
        const Buffer result = matrix(k_text, 2 * k_dim + k_pad);
        std::unique_ptr<Program> p;
        std::vector<uint16_t> got(result.size / 2), k(k_text * k_dim), v(k.size());
        for (uint32_t i = 0; i < k_depth; i++) {
            const std::string a = "blocks." + std::to_string(i) + ".attn2.";
            std::vector<uint16_t> w = pack_linear(model.get(a + "to_k.weight"));
            std::vector<float> b = pack_bias(model.get(a + "to_k.bias"));
            const auto w2 = pack_linear(model.get(a + "to_v.weight"));
            const auto b2 = pack_bias(model.get(a + "to_v.bias"));
            w.insert(w.end(), w2.begin(), w2.end());
            b.insert(b.end(), b2.begin(), b2.end());
            if (!p) {
                once = {k_dim, 2 * k_dim, dev.alloc(w.size() * 2), dev.alloc(b.size() * 4)};
                p = std::make_unique<Program>(dev);
                Recorder{*this, *p}.linear(a, once, context, k_xs, result, 2 * k_dim + k_pad, k_text);
                p->finish();
            }
            dev.upload(once.w, w.data(), w.size() * 2);
            dev.upload(once.bias, b.data(), b.size() * 4);
            p->run();
            dev.download(result, got.data(), result.size);
            const auto weight = values(model.get(a + "norm_k.weight"));
            for (uint32_t t = 0; t < k_text; t++) {
                const auto at = [&](uint32_t c) { return fp16_to_fp32(got[tiled(t, c, 2 * k_dim + k_pad)]); };
                double sum = 0;
                for (uint32_t c = 0; c < k_dim; c++) sum += (double)at(c) * at(c);
                const double s = 1 / std::sqrt(sum / k_dim + 1e-6) / std::sqrt((double)k_head);
                for (uint32_t c = 0; c < k_dim; c++) {
                    const uint32_t h = c / k_head * k_text * k_head, d = c % k_head;
                    k[h + tiled(t, d, k_head)] = fp32_to_fp16((float)(at(c) * s * weight[c]));
                    v[h + tiled(d, t, k_text)] = got[tiled(t, k_dim + c, 2 * k_dim + k_pad)];
                }
            }
            blocks[i].text_k = upload(k.data(), k.size() * 2);
            blocks[i].text_v = upload(v.data(), v.size() * 2);
        }
    }

    Impl(Device &d, const SafeTensors &mo, uint32_t r, uint32_t c, uint32_t f) : dev(d), model(mo), rows(r), cols(c), factor(f), stride(16 / std::max(f, 1u)) {
        if ((f != 2 && f != 4) || !r || !c || r > 8192 || c > 8192 || (uint64_t)high * wide > 16384)
            throw std::runtime_error(std::to_string(c) + " x " + std::to_string(r) + " pixels times " + std::to_string(f) + " are not supported");
        // what the one time step makes of every layer's parameters
        std::vector<float> e(k_freq);
        for (uint32_t i = 0; i < k_freq / 2; i++) {
            const double a = k_time * std::pow(10000.0, -(double)i / (k_freq / 2));
            e[i] = (float)std::cos(a);
            e[k_freq / 2 + i] = (float)std::sin(a);
        }
        const std::string te = "condition_embedder.time_";
        e = apply(model, te + "embedder.linear_1", e);
        silu(e);
        e = apply(model, te + "embedder.linear_2", e);
        auto six = e;
        silu(six);
        six = apply(model, te + "proj", six);

        conv1 = linear({"lq_proj.conv1"});
        conv2 = linear({"lq_proj.conv2"});
        project = linear({"lq_proj.out_proj"});
        patch = linear({"patch_embedding"});
        head = linear({"proj_out"});
        norm1 = upload(values(model.get("lq_proj.norm1.weight")));
        norm2 = upload(values(model.get("lq_proj.norm2.weight")));
        if (conv1.in != 48 * factor * factor) throw std::runtime_error("these weights are not those for a factor of " + std::to_string(factor));
        start = params(nullptr, nullptr, nullptr);
        auto last = values(model.get("scale_shift_table"));
        for (uint32_t i = 0; i < 2 * k_dim; i++) last[i] += e[i % k_dim];
        finish = params(nullptr, &last[k_dim], &last[0]);
        read_text();
        for (uint32_t i = 0; i < k_depth; i++) {
            const std::string b = "blocks." + std::to_string(i) + ".";
            Block &to = blocks[i];
            auto s = values(model.get(b + "scale_shift_table"));   // offset, factor, gate of the attention; the same of the ffn
            for (size_t j = 0; j < s.size(); j++) s[j] += six[j];
            to.before[0] = params(nullptr, &s[k_dim], &s[0]);
            to.before[1] = params(&s[2 * k_dim], values(model.get(b + "norm2.weight")).data(), values(model.get(b + "norm2.bias")).data(), 0);
            to.before[2] = params(nullptr, &s[4 * k_dim], &s[3 * k_dim]);
            to.last = params(&s[5 * k_dim], nullptr, nullptr);
            auto norms = values(model.get(b + "attn1.norm_q.weight"));
            const auto second = values(model.get(b + "attn1.norm_k.weight"));
            norms.insert(norms.end(), second.begin(), second.end());
            to.norms = upload(norms);
            to.cross_norm = upload(values(model.get(b + "attn2.norm_q.weight")));
            to.qkv = linear({b + "attn1.to_q", b + "attn1.to_k", b + "attn1.to_v"});
            to.out = linear({b + "attn1.to_out.0"});
            to.cross_q = linear({b + "attn2.to_q"});
            to.cross_out = linear({b + "attn2.to_out.0"});
            to.up = linear({b + "ffn.net.0.proj"});
            to.down = linear({b + "ffn.net.2"});
        }
        dev.release_stage();

        const uint64_t latents = 4ull * high * wide;
        picture = dev.alloc(up(rows * cols * 6, 4));
        host_picture = dev.alloc_host(picture.size);
        noise = matrix(tokens, patch.in + k_pad);
        host_noise = dev.alloc_host(noise.size);
        memset(host_noise.mapped, 0, host_noise.size);
        patches = matrix(latents, conv1.in + k_pad);
        features = matrix(latents, conv1.out + k_pad);
        unfolded = matrix(tokens, conv2.in + k_pad);
        for (Buffer *b : {&y, &n, &heads}) *b = matrix(tokens, k_xs);
        qkv = matrix(tokens, k_qs);
        hidden = matrix(tokens, k_hs);
        scores = matrix(tokens, k_ss);
        for (Buffer *b : {&keys, &values_}) *b = matrix((uint64_t)k_context * tiles * 16, k_xs);
        out = matrix(tokens, head.out + k_pad);
        host_out = dev.alloc_host(out.size);
        space = upload(angles(up(std::max(high, wide), 4), 21));
        time = upload(angles(k_frames, 22));
    }
    static constexpr uint32_t k_frames = 1024;

    Program &program(uint32_t stage, uint32_t frame) {
        auto &p = programs[{stage, frame}];
        if (!p) {
            p = std::make_unique<Program>(dev);
            Recorder rec{*this, *p};
            if (!stage) rec.enter(x[frame]);
            else if (stage <= k_depth) rec.block(blocks[stage - 1], x[frame], frame);
            else rec.leave(x[frame]);
            p->finish();
        }
        return *p;
    }
};

RelayKeyframes::RelayKeyframes(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, uint32_t factor)
    : impl_(std::make_unique<Impl>(dev, model, rows, cols, factor)) {}
RelayKeyframes::~RelayKeyframes() = default;
uint32_t RelayKeyframes::latent_rows() const { return impl_->high * 2; }
uint32_t RelayKeyframes::latent_cols() const { return impl_->wide * 2; }
size_t RelayKeyframes::tap_index(uint32_t row, uint32_t col, uint32_t c) const {
    return tiled(((size_t)(row / 4) * impl_->tiles_wide + col / 4) * 16 + row % 4 * 4 + col % 4, c, k_xs);
}

std::vector<float> RelayKeyframes::latents(const std::vector<const uint16_t *> &frames, uint64_t seed, const float *noise) {
    Impl &m = *impl_;
    const uint32_t n = (uint32_t)frames.size(), rows = latent_rows(), cols = latent_cols();
    if (n > Impl::k_frames) throw std::runtime_error("too many key frames at once");
    const size_t each = (size_t)rows * cols * k_latent;
    std::vector<float> z(n * each);
    if (noise) std::copy_n(noise, z.size(), z.data());
    else {
        std::mt19937_64 random(seed);
        const auto uniform = [&] { return (double)((random() >> 11) + 1) / 9007199254740992.0; };   // above 0, up to 1
        for (size_t i = 0; i < z.size(); i += 2) {   // Box-Muller: the same on every machine
            const double r = std::sqrt(-2 * std::log(uniform())), a = 2 * M_PI * uniform();
            z[i] = (float)(r * std::cos(a));
            z[i + 1] = (float)(r * std::sin(a));
        }
    }
    while (m.x.size() < n) m.x.push_back(m.matrix(m.tokens, k_xs));
    const auto token = [&](uint32_t r, uint32_t c) { return ((size_t)(r / 4) * m.tiles_wide + c / 4) * 16 + r % 4 * 4 + c % 4; };
    const auto done = [&](const std::string &layer, uint32_t f) {
        if (after_layer) after_layer(layer, f, m.x[f]);
    };
    for (uint32_t f = 0; f < n; f++) {
        memcpy(m.host_picture.mapped, frames[f], (size_t)m.rows * m.cols * 6);
        uint16_t *to = (uint16_t *)m.host_noise.mapped;
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t c = 0; c < cols; c++)
                for (uint32_t i = 0; i < k_latent; i++)
                    to[tiled(token(r / 2, c / 2), i * 4 + r % 2 * 2 + c % 2, m.patch.in + k_pad)] =
                        fp32_to_fp16(z[f * each + ((size_t)r * cols + c) * k_latent + i]);
        m.program(0, f).run();
        done("start", f);
    }
    // Layer by layer through all frames: so only four frames' keys and values are ever kept.
    for (uint32_t i = 0; i < k_depth; i++)
        for (uint32_t f = 0; f < n; f++) {
            m.program(1 + i, f).run();
            done("block." + std::to_string(i), f);
        }
    for (uint32_t f = 0; f < n; f++) {
        m.program(1 + k_depth, f).run();
        const uint16_t *from = (const uint16_t *)m.host_out.mapped;
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t c = 0; c < cols; c++)
                for (uint32_t i = 0; i < k_latent; i++)
                    z[f * each + ((size_t)r * cols + c) * k_latent + i] -=
                        fp16_to_fp32(from[tiled(token(r / 2, c / 2), (r % 2 * 2 + c % 2) * k_latent + i, m.head.out + k_pad)]);
    }
    return z;
}

}  // namespace gfx
