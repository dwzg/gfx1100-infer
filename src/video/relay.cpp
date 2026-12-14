#include "video/relay.h"
#include "core/quant.h"
#include "video/pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace gfx {

namespace {
constexpr uint32_t k_pad = 64;     // unused elements after a token's row (common.glsl: H_PAD)
constexpr uint32_t k_tile = 64;    // vid_linear computes 64 tokens x 64 rows at a time
constexpr uint32_t k_dim = 512, k_hidden = 1408, k_head = 1024, k_latent = 48, k_depth = 10;
constexpr uint32_t k_qs = 768 + k_pad, k_ks = 128 + k_pad, k_xs = k_dim + k_pad;   // elements per token
constexpr uint32_t k_planes = 4;   // of keys and values per block: two key frames, then this frame and the one before by turns

uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
uint32_t groups(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }
struct Pixels {
    uint32_t rows, cols;
    uint64_t count() const { return (uint64_t)rows * cols; }
};
}  // namespace

struct RelayDecoder::Impl {
    Device &dev;
    const SafeTensors &model;
    const uint32_t rows, cols, factor, stride;       // of the small frames; their pixels per token
    const uint32_t high = up(groups(rows, stride), 2), wide = up(groups(cols, stride), 2);   // tokens
    const uint32_t tiles_wide = groups(wide, 4), tiles = groups(high, 4) * tiles_wide, tokens = up(tiles * 16, k_tile);
    const bool match, want_taps;

    struct Linear {
        uint32_t in, out;
        bool biased;
        Buffer w, bias;
    };
    std::map<std::string, Linear> linears;
    std::map<std::string, Buffer> small;
    std::vector<Tap> taps;
    Buffer picture, host_picture, latent, host_latent, result, host_result[2], mean, blurred;
    Buffer unfolded, features[2], x, y, n, hidden, qkv, heads;
    Buffer keys[k_depth], values[k_depth], turns, back;
    std::unique_ptr<Program> condition[2], video[2][2];   // by slot; by parity and whether nothing came before
    uint64_t key_count = 0, frame_count = 0;

    Buffer upload(const void *data, uint64_t bytes) {
        Buffer b = dev.alloc(bytes);
        dev.upload(b, data, bytes);
        return b;
    }
    Buffer matrix(uint64_t n, uint64_t stride) { return dev.alloc(up((uint32_t)n, k_tile) * stride * 2); }

    // One matrix of the rows of several
    const Linear &linear(const std::vector<std::string> &names) {
        auto [it, fresh] = linears.try_emplace(names[0] + "/" + std::to_string(names.size()) + names.back());
        Linear &l = it->second;
        if (!fresh) return l;
        std::vector<uint16_t> tiles;
        std::vector<float> bias;
        for (const std::string &name : names) {
            const SafeTensor &w = model.get(name + ".weight");
            const auto t = w.shape.size() == 4 && w.shape[2] == 3 ? pack_conv33(w) : pack_linear(w);
            tiles.insert(tiles.end(), t.begin(), t.end());
            l.out += (uint32_t)w.shape[0];
            l.biased = model.has(name + ".bias");
            if (!l.biased) continue;
            const auto b = pack_bias(model.get(name + ".bias"));
            bias.insert(bias.end(), b.begin(), b.end());
        }
        l.in = (uint32_t)(tiles.size() / l.out);
        l.w = upload(tiles.data(), tiles.size() * 2);
        if (!l.biased) bias.resize(16);
        l.bias = upload(bias.data(), bias.size() * 4);
        return l;
    }
    // Two small tensors in single precision behind one another; the second may be missing
    const Buffer &pair(const std::string &a, const std::string &b, uint32_t each) {
        auto [it, fresh] = small.try_emplace(a);
        if (!fresh) return it->second;
        std::vector<float> v(2 * each);
        const auto read = [&](const std::string &name, float *to) {
            if (model.get(name).elems() != each) throw std::runtime_error(name + ": not " + std::to_string(each) + " values");
            model.get(name).to_f32(to, 0, each);
        };
        read(a, v.data());
        if (!b.empty()) read(b, v.data() + each);
        return it->second = upload(v.data(), v.size() * 4);
    }

    struct Recorder {
        Impl &m;
        Program &p;

        void act(const char *kernel, const Buffer &b, uint32_t stride, uint32_t width, uint64_t n) {
            const struct {
                uint32_t stride, width;
            } pc{stride, width};
            p.dispatch(m.dev.pipeline(kernel, {}, 64), {W(b)}, &pc, sizeof pc, width / 16, groups(n, 16));
        }
        void linear(const std::vector<std::string> &names, const Buffer &from, const Buffer &to, uint64_t n) {
            const Linear &l = m.linear(names);
            p.label(names[0]);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{l.in / 16, l.in + k_pad, l.out + k_pad, l.biased, 0, 0, 0};
            p.dispatch(m.dev.pipeline("vid_linear_tiled", {}, 32), {R(l.w), R(from), W(to), R(l.bias)}, &pc, sizeof pc, groups(l.out, k_tile),
                       groups(n, k_tile));
        }
        void norm(int mode, const std::string &name, const std::string &embedding = "") {
            p.label(name);
            const Buffer &w = mode == 3 ? m.small.begin()->second : m.pair(name, embedding, k_dim);
            const uint32_t stride = k_xs;
            p.dispatch(m.dev.pipeline("relay_norm_" + std::to_string(mode), {}, 64),
                       {mode == 2 ? R(m.x) : W(m.x), mode == 2 ? R(m.x) : R(m.y), mode == 0 || mode == 3 ? R(m.n) : W(m.n), R(w)}, &stride, 4, m.tokens);
        }
        void tap(const std::string &layer, bool condition) {
            if (!m.want_taps) return;
            Buffer *b = nullptr;
            for (Tap &t : m.taps)
                if (t.layer == layer) b = &t.buf;
            if (!b) b = &m.taps.emplace_back(Tap{layer, condition, m.dev.alloc(m.x.size)}).buf;
            p.copy(m.x, *b);
        }
        // The blocks of the network on what is in x. slot: where its keys and values go; the planes it looks at.
        void blocks(bool video, uint32_t slot, const std::vector<uint32_t> &planes) {
            const std::string layer = video ? "video." : "condition.";
            for (uint32_t i = 0; i < k_depth; i++) {
                const std::string b = "backbone.blocks." + std::to_string(i) + ".", a = b + "attention.", kind = video ? "" : "condition_";
                norm(i ? 1 : 2, b + "attention_norm.weight");
                if (i) tap(layer + std::to_string(i - 1), !video);
                linear({a + "query", a + kind + "key", a + kind + "value"}, m.n, m.qkv, m.tokens);
                const uint64_t plane = (uint64_t)m.tiles * 16 * k_ks * 2;
                const Buffer k = m.keys[i].sub(slot * plane, plane), v = m.values[i].sub(slot * plane, plane);
                const struct {
                    uint32_t wide, qs, ks;
                } hp{m.tiles_wide, k_qs, k_ks};
                p.dispatch(m.dev.pipeline("relay_heads", {}, 64),
                           {W(m.qkv), W(k), W(v), R(m.pair(a + "key_norm.weight", a + "value_norm.weight", 64)), R(m.turns)}, &hp, sizeof hp, m.tiles);
                struct {
                    uint32_t rows, cols, planes, clamped, window[4], first[4], qs, ks, os;
                    float scale;
                } wp{m.high, m.wide, (uint32_t)planes.size(), 0, {}, {}, k_qs, k_ks, k_xs, .125f};
                for (size_t j = 0; j < planes.size(); j++) {
                    wp.window[j] = planes[j] < 2 ? 48 | 48 << 16 : 24 | 24 << 16;
                    wp.first[j] = planes[j] * m.tiles;
                }
                p.dispatch(m.dev.pipeline("vid_window_64x2", {}, 32), {R(m.qkv), R(m.keys[i]), R(m.values[i]), W(m.heads)}, &wp, sizeof wp, m.tiles, 4);
                if (video) p.dispatch(m.dev.pipeline("relay_turn", {}, 64), {W(k), R(m.back)}, &k_ks, 4, groups(m.tiles, 2));
                linear({a + "output"}, m.heads, m.y, m.tokens);
                norm(1, b + "feed_forward_norm.weight");
                linear({b + "feed_forward.gate_up_proj"}, m.n, m.hidden, m.tokens);
                act("relay_gate", m.hidden, 2 * k_hidden + k_pad, k_hidden, m.tokens);
                down(b + "feed_forward.down");
            }
            norm(3, "last");
            tap(layer + std::to_string(k_depth - 1), !video);
        }
        // The gate leaves its result in the first half of rows twice as long.
        void down(const std::string &name) {
            const Linear &l = m.linear({name});
            p.label(name);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{l.in / 16, 2 * k_hidden + k_pad, k_xs, 0, 0, 0, 0};
            p.dispatch(m.dev.pipeline("vid_linear_tiled", {}, 32), {R(l.w), R(m.hidden), W(m.y), R(l.bias)}, &pc, sizeof pc, groups(l.out, k_tile),
                       m.tokens / k_tile);
        }
        void unfold(const char *kernel, const Buffer &from, uint32_t c4, Pixels in, uint32_t ss, uint32_t step, Pixels out, bool blocks) {
            const struct {
                uint32_t c4, rows, cols, ss, stride, wide, ts, blocks, pic_rows, pic_cols;
            } pc{c4, in.rows, in.cols, ss, step, out.cols, up(9 * 4 * c4, 16) + k_pad, blocks, m.rows, m.cols};
            p.dispatch(m.dev.pipeline(kernel, {}, 64), {R(from), W(m.unfolded)}, &pc, sizeof pc, groups((uint64_t)out.cols * c4, 64), out.rows);
        }
        void encode() {   // the small picture to a token for each of its stride x stride pixels
            const std::string e = "lr_encoder.layers.";
            const Pixels full{m.high * m.stride, m.wide * m.stride}, half{full.rows / 2, full.cols / 2}, quarter{full.rows / 4, full.cols / 4};
            p.copy(m.host_picture, m.picture);
            p.label(e);
            unfold("relay_unfold_picture", m.picture, 1, full, 0, 2, half, false);
            linear({e + "0"}, m.unfolded, m.features[0], half.count());
            unfold("relay_unfold", m.features[0], 16, half, 64 + k_pad, 2, quarter, false);
            linear({e + "2"}, m.unfolded, m.features[1], quarter.count());
            unfold("relay_unfold", m.features[1], 32, quarter, 128 + k_pad, m.stride / 4, {up(m.high, 4), up(m.wide, 4)}, true);
            linear({e + "4"}, m.unfolded, m.features[0], m.tokens);
            act("relay_silu", m.features[0], 128 + k_pad, 128, m.tokens);
            linear({e + "6"}, m.features[0], m.y, m.tokens);
            norm(0, "lr_encoder.norm.weight", "video_type_embedding");
        }
        void finish(uint32_t parity) {
            linear({"spatial_head.0"}, m.x, m.hidden, m.tokens);
            act("relay_silu", m.hidden, k_head + k_pad, k_head, m.tokens);
            linear({"residual_projection"}, m.hidden, m.qkv, m.tokens);
            const struct {
                uint32_t rows, cols, factor, wide, stride;
            } pc{m.rows, m.cols, m.factor, m.tiles_wide, k_qs};
            if (m.match) {
                const struct {
                    uint32_t rows, cols, wide, stride;
                } mp{groups(m.rows * m.factor, 16), groups(m.cols * m.factor, 16), m.tiles_wide, k_qs};
                p.dispatch(m.dev.pipeline("relay_mean", {}, 64), {R(m.qkv), W(m.mean)}, &mp, sizeof mp, mp.cols, mp.rows);
                p.dispatch(m.dev.pipeline("relay_blur", {}, 64), {R(m.mean), W(m.blurred)}, &mp, sizeof mp, mp.cols, mp.rows);
                p.dispatch(m.dev.pipeline("relay_out_matched"), {R(m.picture), R(m.qkv), W(m.result), R(m.blurred)}, &pc, sizeof pc, m.wide, m.high);
            } else p.dispatch(m.dev.pipeline("relay_out"), {R(m.picture), R(m.qkv), W(m.result)}, &pc, sizeof pc, m.wide, m.high);
            p.copy(m.result, m.host_result[parity]);
        }
    };

    Impl(Device &d, const SafeTensors &mo, uint32_t r, uint32_t c, uint32_t f, bool ma, bool t)
        : dev(d), model(mo), rows(r), cols(c), factor(f), stride(16 / std::max(f, 1u)), match(ma), want_taps(t) {
        if ((f != 2 && f != 4) || !r || !c || r * f > 8192 || c * f > 8192 || tokens > 65535)   // workgroups in a row
            throw std::runtime_error(std::to_string(c) + " x " + std::to_string(r) + " pixels times " + std::to_string(f) + " are not supported");
        const uint64_t pixels = (uint64_t)rows * cols * 6, half = (uint64_t)high * stride / 2 * (wide * stride / 2);
        picture = dev.alloc(up((uint32_t)pixels, 4));
        host_picture = dev.alloc_host(picture.size);
        latent = matrix(tokens, k_latent + k_pad);
        host_latent = dev.alloc_host(latent.size);
        memset(host_latent.mapped, 0, host_latent.size);
        result = dev.alloc(pixels * factor * factor);
        if (match)
            for (Buffer *b : {&mean, &blurred}) *b = dev.alloc((uint64_t)high * wide * 16);
        for (Buffer &b : host_result) b = dev.alloc_host(result.size);
        unfolded = dev.alloc(
            std::max<uint64_t>({up((uint32_t)half, k_tile) * (48ull + k_pad), up((uint32_t)half / 4, k_tile) * (576ull + k_pad), tokens * (1152ull + k_pad)}) *
            2);
        features[0] = dev.alloc(std::max<uint64_t>(up((uint32_t)half, k_tile) * (64ull + k_pad), tokens * (128ull + k_pad)) * 2);
        features[1] = matrix(half / 4, 128 + k_pad);
        for (Buffer *b : {&x, &y, &n, &heads}) *b = matrix(tokens, k_xs);
        hidden = matrix(tokens, 2 * k_hidden + k_pad);
        qkv = matrix(tokens, k_qs);
        for (uint32_t i = 0; i < k_depth; i++)
            for (Buffer *b : {&keys[i], &values[i]}) *b = matrix((uint64_t)k_planes * tiles * 16, k_ks);
        // cosine and sine of position / 10000^(i / pairs)
        const auto angles = [](int first, int n, int pairs) {
            std::vector<float> v;
            for (int p = first; p < first + n; p++)
                for (int i = 0; i < pairs; i++) {
                    const double a = p * std::pow(10000.0, -(double)i / pairs);
                    v.insert(v.end(), {(float)std::cos(a), (float)std::sin(a)});
                }
            return v;
        };
        const auto places = angles(0, (int)up(std::max(high, wide), 4), 12), before = angles(-1, 1, 8);
        turns = upload(places.data(), places.size() * 4);
        back = upload(before.data(), before.size() * 4);

        for (uint32_t slot = 0; slot < 2; slot++) {
            condition[slot] = std::make_unique<Program>(dev);
            Recorder rec{*this, *condition[slot]};
            rec.p.copy(host_latent, latent);
            rec.linear({"condition_encoder.projection"}, latent, y, tokens);
            rec.norm(0, "condition_encoder.norm.weight", "condition_type_embedding");
            rec.blocks(false, slot, {slot});
            rec.p.finish();
        }
        for (uint32_t parity = 0; parity < 2; parity++)
            for (uint32_t fresh = 0; fresh < 2; fresh++) {
                auto &p = video[parity][fresh] = std::make_unique<Program>(dev);
                Recorder rec{*this, *p};
                rec.encode();
                rec.tap("encoder", false);
                rec.blocks(true, 2 + parity, fresh ? std::vector<uint32_t>{0, 1, 2 + parity} : std::vector<uint32_t>{0, 1, 3 - parity, 2 + parity});
                rec.finish(parity);
                p->finish();
            }
        dev.release_stage();
    }
};

RelayDecoder::RelayDecoder(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, uint32_t factor, bool match, bool taps)
    : impl_(std::make_unique<Impl>(dev, model, rows, cols, factor, match, taps)) {}
RelayDecoder::~RelayDecoder() = default;
uint32_t RelayDecoder::latent_rows() const { return impl_->high; }
uint32_t RelayDecoder::latent_cols() const { return impl_->wide; }
const std::vector<RelayDecoder::Tap> &RelayDecoder::taps() const { return impl_->taps; }

namespace {
// Value c of the token at row, col: blocks of 4 x 4 tokens, tiles of 16 tokens x 16 values
size_t place(uint32_t tiles_wide, uint32_t row, uint32_t col, uint32_t c, uint32_t stride) {
    return ((size_t)(row / 4) * tiles_wide + col / 4) * 16 * stride + c / 16 * 256 + (row % 4 * 4 + col % 4) * 16 + c % 16;
}
}  // namespace

size_t RelayDecoder::tap_index(uint32_t row, uint32_t col, uint32_t c) const { return place(impl_->tiles_wide, row, col, c, k_xs); }

void RelayDecoder::keyframe(const float *latent) {
    Impl &m = *impl_;
    uint16_t *to = (uint16_t *)m.host_latent.mapped;
    for (uint32_t r = 0; r < m.high; r++)
        for (uint32_t c = 0; c < m.wide; c++)
            for (uint32_t i = 0; i < k_latent; i++) to[place(m.tiles_wide, r, c, i, k_latent + k_pad)] = fp32_to_fp16(*latent++);
    m.condition[m.key_count++ & 1]->run();
}

const uint16_t *RelayDecoder::frame(const uint16_t *rgb, bool fresh) {
    Impl &m = *impl_;
    memcpy(m.host_picture.mapped, rgb, (size_t)m.rows * m.cols * 6);
    const uint64_t parity = m.frame_count++ & 1;
    m.video[parity][fresh]->run();
    return (const uint16_t *)m.host_result[parity].mapped;
}

}  // namespace gfx
