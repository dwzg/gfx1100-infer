#include "video/vae.h"
#include "video/pack.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

namespace gfx {

namespace {
constexpr uint32_t k_pad = 64;                  // unused elements after a row of a matrix (common.glsl: H_PAD)
constexpr uint32_t k_tile = 64;                 // vid_linear computes 64 tokens x 64 rows at a time
constexpr uint64_t k_band_bytes = 75ull << 20;  // of a band's transformed pixels: they should stay in the cache (96 MiB)
constexpr uint64_t k_pair_bytes = 88ull << 20;  // the same for two frames at once, with the products
constexpr uint64_t k_affine_bytes = 2 * 512 * 4;   // per frame: vid_source.glsl, AFFINE_NEXT
constexpr uint64_t k_parts_bytes = 1025ull * 64 * 8;
constexpr uint32_t k_queries = 2048;            // attention queries whose scores are held at a time
constexpr double k_soft_scale = 16;             // vid_soft.comp

uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
uint32_t groups(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }

struct Plane {
    uint32_t rows, cols;
    uint32_t pixels() const { return rows * cols; }
};
enum Source { RAW = 0, NORM = 1, SHUFFLE = 2, NORM_ONLY = 3, PICTURE = 4 };   // vid_source.glsl

// What the two halves have in common: weights, caches, scratch memory, and how the layers are recorded.
struct Net {
    Device &dev;
    const SafeTensors &model;
    const std::string side;   // of the names in the model's file
    Plane lv[4];   // the latent's size, and after each of the three upsamplings
    bool want_taps;

    struct Conv {
        uint32_t in, out, room;   // room: output channels in whole tiles
        Buffer w, bias, cache[2];
    };
    struct Linear {
        uint32_t in, out;
        Buffer w, bias;
    };
    std::map<std::string, Conv> convs;
    std::map<std::string, Linear> linears;
    std::map<std::string, Buffer> norms;

    struct Down {
        uint32_t in, out, frames;
        Buffer w, bias, cache;
    };
    std::map<std::string, Down> downs;

    Buffer affine, parts, wino_t, wino_p;
    Buffer attn_in, query, key, value, key_tiles, value_tiles, scores;

    struct Step {
        std::unique_ptr<Program> first, next[2];   // what the two of `next` differ in is up to the stage
    };
    uint64_t count = 0;   // of latents decoded, or frames encoded
    std::vector<VaeTap> taps;

    Net(Device &d, const SafeTensors &m, const char *s, uint32_t rows, uint32_t cols, bool t) : dev(d), model(m), side(s), want_taps(t) {
        for (uint32_t i = 0; i < 4; i++) lv[i] = {rows << i, cols << i};
        if (!rows || !cols || lv[0].pixels() > 65535)
            throw std::runtime_error("latents of " + std::to_string(rows) + " x " + std::to_string(cols) + " are not supported");
        affine = alloc(2 * k_affine_bytes);
        parts = alloc(2 * k_parts_bytes);
        wino_t = alloc(k_band_bytes);
        wino_p = alloc(k_band_bytes);
        const uint64_t tokens = up(lv[0].pixels(), k_tile);
        for (Buffer *b : {&attn_in, &query, &key, &value, &key_tiles, &value_tiles}) *b = alloc(tokens * 512 * 2);
        scores = alloc(k_queries * (tokens + k_pad) * 2);
    }
    // One or two frames, with room for the whole tiles vid_linear writes.
    uint64_t plane_bytes(int level, uint64_t chans, uint64_t frames = 1) const { return (frames * lv[level].pixels() + k_tile) * chans * 2; }
    Buffer plane(int level, uint64_t chans, uint64_t frames = 1) { return alloc(plane_bytes(level, chans, frames)); }

    // Memory that does not fit would not fail: the driver would put it into system memory, and every
    // frame would crawl over the bus. What a program that has just ended held takes the driver a moment to free.
    Buffer alloc(uint64_t bytes) {
        const uint64_t need = bytes + (256ull << 20);
        for (int i = 0; i < 40 && dev.vram_free() < need; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (dev.vram_free() < need)
            throw std::runtime_error("not enough free memory on the card: " + std::to_string(dev.allocated_bytes() >> 20) + " MiB taken, " +
                                     std::to_string(dev.vram_free() >> 20) + " MiB free, more needed");
        return dev.alloc(bytes);
    }
    Buffer upload(const void *data, uint64_t bytes) {
        Buffer b = alloc(bytes);
        dev.upload(b, data, bytes);
        return b;
    }
    const Conv &conv(const std::string &name, Plane p, bool pair) {
        auto [it, fresh] = convs.try_emplace(name);
        Conv &c = it->second;
        if (!fresh) return c;
        const SafeTensor &w = model.get(side + name + ".weight"), &b = model.get(side + name + ".bias");
        const auto packed = pack_wino44(w, k_tile, pair);
        c.in = up((uint32_t)w.shape[1], 16);
        c.out = up((uint32_t)w.shape[0], 4);
        c.room = up(c.out, k_tile);
        c.w = upload(packed.data(), packed.size() * 2);
        std::vector<float> bias(c.out);
        b.to_f32(bias.data(), 0, b.elems());
        c.bias = upload(bias.data(), bias.size() * 4);
        for (Buffer &h : c.cache) h = alloc((uint64_t)p.pixels() * c.in * 2);
        return c;
    }
    // The rows [first, first + n) of every `step` rows; n = 0: the whole matrix.
    const Linear &linear(const std::string &name, uint32_t first = 0, uint32_t n = 0, uint32_t step = 0, double scale = 1, double bias_scale = 1) {
        auto [it, fresh] = linears.try_emplace(name + "/" + std::to_string(first));
        Linear &l = it->second;
        if (!fresh) return l;
        const SafeTensor &w = model.get(side + name + ".weight"), &b = model.get(side + name + ".bias");
        if (!n) n = step = (uint32_t)w.shape[0];
        std::vector<uint16_t> tiles;
        std::vector<float> bias;
        for (uint32_t r = first; r < w.shape[0]; r += step) {
            const auto t = pack_linear(w, r, n, scale);
            const auto f = pack_bias(b, r, n, bias_scale);
            tiles.insert(tiles.end(), t.begin(), t.end());
            bias.insert(bias.end(), f.begin(), f.end());
        }
        l.in = (uint32_t)w.shape[1];
        l.out = (uint32_t)(bias.size() / 16);
        l.w = upload(tiles.data(), tiles.size() * 2);
        l.bias = upload(bias.data(), bias.size() * 4);
        return l;
    }
    const Down &down(const std::string &name, Plane p) {
        auto [it, fresh] = downs.try_emplace(name);
        Down &c = it->second;
        if (!fresh) return c;
        const SafeTensor &w = model.get(side + name + ".weight");
        const auto packed = pack_unfold(w);
        const auto bias = pack_bias(model.get(side + name + ".bias"));
        c.in = (uint32_t)w.shape[1];
        c.out = (uint32_t)w.shape[0];
        c.frames = (uint32_t)w.shape[2];
        c.w = upload(packed.data(), packed.size() * 2);
        c.bias = upload(bias.data(), bias.size() * 4);
        if (c.frames > 1) c.cache = alloc((uint64_t)p.pixels() * c.in * 2);
        return c;
    }
    const Buffer &norm(const std::string &name) {
        auto [it, fresh] = norms.try_emplace(name);
        if (fresh) {
            const SafeTensor &w = model.get(side + name + ".weight"), &b = model.get(side + name + ".bias");
            const uint64_t n = w.elems();
            std::vector<float> v(2 * n);
            w.to_f32(v.data(), 0, n);
            b.to_f32(v.data() + n, 0, n);
            it->second = upload(v.data(), v.size() * 4);
        }
        return it->second;
    }

    // Records the layers of a stage. Most stages compute two frames at a time, one after the other in memory.
    // The first frame of all stands in for those before it, so the first pair is that frame twice.
    struct Recorder {
        Net &m;
        Program &p;
        int stage;
        bool first;       // nothing came before
        int frames = 2;
        int parity = 0;   // of a frame by itself: which half of a cache is the older
        int slot = 0;     // the first of `frames` in a pair

        // Frame k of the pair by itself, for layers that have no memory for two.
        Recorder single(int k) const { return {m, p, stage, first && !k, 1, k, k}; }

        const Pipeline *kernel(const std::string &name, uint32_t wave = 64) { return m.dev.pipeline(name, {}, wave); }
        static Buffer cut(const Buffer &b, Plane at, uint32_t chans, int k = 0, int n = 1) {
            const uint64_t bytes = (uint64_t)at.pixels() * chans * 2;
            return b.sub(k * bytes, n * bytes);
        }
        Buffer affine(int k) const { return m.affine.sub(k * k_affine_bytes, k_affine_bytes); }

        void tap(const std::string &layer, const Buffer &x, Plane at, uint32_t chans, int n = 0) {
            if (!m.want_taps) return;
            if (!n) n = frames;
            const Buffer from = cut(x, at, chans, 0, n);
            auto t = std::find_if(m.taps.begin(), m.taps.end(), [&](const VaeTap &t) { return t.layer == m.side + layer; });
            if (t == m.taps.end()) t = m.taps.insert(t, VaeTap{m.side + layer, stage, 0, from.size / n / 2, m.dev.alloc(2 * from.size / n)});
            t->frames = std::max(t->frames, slot + n);
            p.copy(from, t->buf.sub(slot * t->elems * 2, from.size));
        }

        // Factor and offset per channel for vid_source.glsl, from the sums over x in 32 groups.
        void normalise(const std::string &name, const Buffer &x, Plane at, uint32_t chans) {
            p.label(name);
            const uint32_t span = up(std::max(at.pixels() / 512, 64u), 64), n = groups(at.pixels(), span);
            const struct {
                uint32_t chans, pixels, n;
            } sum{chans, at.pixels(), span}, stat{chans, at.pixels(), n};
            for (int k = 0; k < frames; k++) {
                const Buffer parts = m.parts.sub(k * k_parts_bytes, k_parts_bytes);
                p.dispatch(kernel("vid_norm_sum"), {R(cut(x, at, chans, k)), W(parts)}, &sum, sizeof sum, n);
                p.dispatch(kernel("vid_norm_stat", 32), {R(parts), R(m.norm(name)), W(affine(k))}, &stat, sizeof stat, 1);
            }
        }
        // Rows of frame k of src
        void store(int source, const Buffer &src, const Buffer &dst, Plane at, uint32_t chans, uint32_t row0, uint32_t rows, int k = 0) {
            const struct {
                uint32_t chans, cols, row0;
            } pc{chans, at.cols, row0};
            p.dispatch(kernel("vid_store_" + std::to_string(source)), {R(cut(src, at, source == PICTURE ? 4 : chans, k)), R(affine(k)), W(dst)}, &pc, sizeof pc,
                       groups((uint64_t)at.cols * chans / 4, 64), rows);
        }

        // A 3x3x3 convolution whose newest frame comes from x by way of `source`; its size `at` is that of
        // y. With `residual`, y already holds what the result is added to.
        void conv(const std::string &name, Source source, const Buffer &x, const Buffer &y, Plane at, bool residual = false) {
            const bool pair = frames == 2;
            const Conv &c = m.conv(name, at, pair);
            p.label(name);
            const uint32_t from = source == PICTURE ? 4 : c.in;
            const Buffer src = cut(x, at, from, 0, frames), &older = c.cache[parity], &newer = c.cache[1 - parity];
            if (first)
                for (const Buffer &h : c.cache) store(source, x, h, at, c.in, 0, at.rows);
            // Bands of block rows, small enough for the cache. The frames of the cache are replaced by the
            // newest as soon as no band needs their rows any more.
            const uint32_t wide = groups(at.cols, 4), high = groups(at.rows, 4), ts = (pair ? 4 : 3) * c.in + k_pad, ps = c.room + k_pad;
            const auto room_for = [&](uint64_t bytes, uint64_t elems) { return (uint32_t)((bytes / (36 * 2 * elems) - k_tile) / wide); };
            uint32_t most = room_for(k_band_bytes, std::max(ts, frames * ps));
            if (!most) throw std::runtime_error("frames this wide are not supported");
            if (pair) most = std::clamp(room_for(k_pair_bytes, ts + 2 * ps), 1u, most);
            const uint32_t bands = groups(high, most);
            uint32_t stored = 0;
            for (uint32_t b = 0; b < bands; b++) {
                const uint32_t begin = high * b / bands, end = high * (b + 1) / bands, blocks = (end - begin) * wide, room = up(blocks, k_tile);
                const struct {
                    uint32_t cin, cols, rows, row0, ts, tz, next;
                } in{c.in, at.cols, at.rows, begin * 4, ts, room * ts, at.pixels() * from / 4};
                p.dispatch(kernel((pair ? "vid_wino_in2_" : "vid_wino_in_") + std::to_string(source)),
                           {R(src), R(pair ? m.affine : affine(0)), R(older), R(newer), W(m.wino_t)}, &in, sizeof in, groups((uint64_t)wide * c.in / 4, 64),
                           end - begin, pair ? 4 : 3);
                if (pair) {
                    const struct {
                        uint32_t col_tiles, xs, ys, wz, xz, yz;
                    } mul{c.in / 16, ts, ps, c.room * 4 * c.in, room * ts, room * ps};
                    p.dispatch(kernel("vid_pair", 32), {R(c.w), R(m.wino_t), W(m.wino_p)}, &mul, sizeof mul, c.room / 64, room / 32, 36);
                } else {
                    const struct {
                        uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
                    } mul{3 * c.in / 16, ts, ps, 0, c.room * 3 * c.in, room * ts, room * ps};
                    p.dispatch(kernel("vid_linear_tiled", 32), {R(c.w), R(m.wino_t), W(m.wino_p), R(c.bias)}, &mul, sizeof mul, c.room / k_tile, room / k_tile,
                               36);
                }
                const uint32_t until = b + 1 == bands ? at.rows : end * 4 - 1;
                for (int k = 0; k < frames; k++) store(source, x, pair ? c.cache[k] : older, at, c.in, stored, until - stored, k);
                stored = until;
                const struct {
                    uint32_t cout, cols, rows, row0, ps, pz, add;
                } out{c.out, at.cols, at.rows, begin * 4, ps, frames * room * ps, residual};
                for (int k = 0; k < frames; k++) {
                    const uint64_t skip = 2ull * k * room * ps;
                    const Buffer dst = cut(y, at, c.out, k);
                    p.dispatch(kernel("vid_wino_out"), {R(m.wino_p.sub(skip, m.wino_p.size - skip)), W(dst), R(c.bias), R(dst)}, &out, sizeof out,
                               groups((uint64_t)wide * c.out / 4, 64), end - begin);
                }
            }
        }

        // A 3x3 convolution with stride 2 of the two frames x, of size `at`, to y; or a 3x3x3 one with stride 2
        // over time as well, which makes one frame of the two and the one before them.
        void down(const std::string &name, const Buffer &x, const Buffer &y, Plane at) {
            const Down &c = m.down(name + ".conv", at);
            p.label(name);
            const Plane half{at.rows / 2, at.cols / 2};
            const bool time = c.frames > 1;
            if (time && first) store(RAW, x, c.cache, at, c.in, 0, at.rows);
            const uint32_t cols = c.frames * 9 * c.in, ts = cols + k_pad, most = (uint32_t)((k_band_bytes / 2 / ts - k_tile) / half.cols);
            if (!most) throw std::runtime_error("frames this wide are not supported");
            for (int k = time ? 1 : 0; k < 2; k++) {
                const Buffer newest = cut(x, at, c.in, k), newer = cut(x, at, c.in, 0), older = time ? c.cache : newer;
                const uint64_t skip = time ? 0 : (uint64_t)k * half.pixels();
                for (uint32_t row = 0; row < half.rows; row += most) {
                    const uint32_t rows = std::min(most, half.rows - row), tiles = groups((uint64_t)rows * half.cols, k_tile);
                    const struct {
                        uint32_t cin, cols, rows, row0, ts, frames;
                    } in{c.in, at.cols, at.rows, row, ts, c.frames};
                    p.dispatch(kernel("vid_unfold"), {R(newest), R(older), R(newer), W(m.wino_t)}, &in, sizeof in, groups((uint64_t)half.cols * c.in / 4, 64),
                               rows, c.frames);
                    const struct {
                        uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
                    } mul{cols / 16, ts, c.out, 1, 0, 0, 0};
                    p.dispatch(kernel("vid_linear_tiled_x", 32),
                               {R(c.w), R(m.wino_t), W(y.sub((skip + (uint64_t)row * half.cols) * c.out * 2, (uint64_t)tiles * k_tile * c.out * 2)), R(c.bias)},
                               &mul, sizeof mul, c.out / k_tile, tiles);
                }
            }
            tap(name, y, half, c.out, time ? 1 : 2);
            if (time) store(RAW, x, c.cache, at, c.in, 0, at.rows, 1);
        }

        // tokens x l.in -> tokens x l.out
        void linear(const std::string &label, const Linear &l, const Buffer &x, const Buffer &y, uint32_t tokens) {
            p.label(label);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{l.in / 16, l.in, l.out, 1, 0, 0, 0};
            const uint64_t room = up(tokens, k_tile);
            p.dispatch(kernel("vid_linear", 32), {R(l.w), R(x.sub(0, room * l.in * 2)), W(y.sub(0, room * l.out * 2)), R(l.bias)}, &pc, sizeof pc,
                       l.out / k_tile, (uint32_t)(room / k_tile));
        }

        // In place on x, `in` = `out` channels; h: room for a frame.
        void resnet(const std::string &name, const Buffer &x, const Buffer &h, Plane at, uint32_t chans) {
            normalise(name + ".norm1", x, at, chans);
            conv(name + ".conv1", NORM, x, h, at);
            normalise(name + ".norm2", h, at, chans);
            conv(name + ".conv2", NORM, h, x, at, true);
            tap(name, x, at, chans);
        }
        // From x with `in` channels to y with `out`.
        void resnet(const std::string &name, const Buffer &x, const Buffer &y, const Buffer &h, Plane at, uint32_t in, uint32_t out) {
            normalise(name + ".norm1", x, at, in);
            conv(name + ".conv1", NORM, x, h, at);
            linear(name, m.linear(name + ".conv_shortcut"), x, y, frames * at.pixels());
            normalise(name + ".norm2", h, at, out);
            conv(name + ".conv2", NORM, h, y, at, true);
            tap(name, y, at, out);
        }
        // x, frames of size `at`, to y, twice as large; the expansion, 4 pixels' channels for each of x, goes to u.
        // With `doubled`, x is one frame and becomes two: each has its own half of the expansion.
        void upsample(const std::string &name, const Buffer &x, const Buffer &u, const Buffer &y, Plane at, uint32_t chans, bool doubled) {
            for (int k = 0; k < (doubled ? 2 : 1); k++) {
                const Linear &l = m.linear(name + ".upscale_conv", doubled && !first ? k * chans : 0, chans, doubled ? 2 * chans : chans);
                const uint64_t skip = (uint64_t)k * at.pixels() * l.out * 2;
                linear(name, l, x, u.sub(skip, u.size - skip), doubled ? at.pixels() : frames * at.pixels());
            }
            const Plane big{at.rows * 2, at.cols * 2};
            conv(name + ".conv", SHUFFLE, u, y, big);
            tap(name, y, big, chans);
        }

        // Every pixel of a frame looks at every other: one head of 512 channels.
        void attention(const std::string &name, const Buffer &x, Plane at) {
            const uint32_t c = 512, n = at.pixels(), room = up(n, k_tile);
            normalise(name + ".group_norm", x, at, c);
            store(NORM_ONLY, x, m.attn_in, at, c, 0, at.rows);
            const double s = 1 / std::sqrt((double)c);
            linear(name, m.linear(name + ".to_q", 0, 0, 0, s, s), m.attn_in, m.query, n);
            linear(name, m.linear(name + ".to_k"), m.attn_in, m.key, n);
            linear(name, m.linear(name + ".to_v"), m.attn_in, m.value, n);
            const struct {
                uint32_t chans, tokens, room;
            } tile{c, n, room};
            p.dispatch(kernel("vid_tile_rows"), {R(m.key), W(m.key_tiles)}, &tile, sizeof tile, c / 64, room);
            p.dispatch(kernel("vid_tile_cols"), {R(m.value), W(m.value_tiles)}, &tile, sizeof tile, c / 64, room);
            const Linear &out = m.linear(name + ".to_out.0", 0, 0, 0, 1 / k_soft_scale);
            for (uint32_t q = 0; q < n; q += k_queries) {
                const uint32_t here = std::min(n - q, k_queries), tiles = groups(here, k_tile);
                const uint64_t at_q = (uint64_t)q * c * 2, bytes = (uint64_t)tiles * k_tile * c * 2;
                struct {
                    uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
                } mul{c / 16, c, room + k_pad, 0, 0, 0, 0};
                p.dispatch(kernel("vid_linear", 32), {R(m.key_tiles), R(m.query.sub(at_q, bytes)), W(m.scores), R(out.bias)}, &mul, sizeof mul, room / k_tile,
                           tiles);
                const struct {
                    uint32_t keys, room, stride;
                } soft{n, room, room + k_pad};
                p.dispatch(kernel("vid_soft"), {W(m.scores)}, &soft, sizeof soft, here);
                mul = {room / 16, room + k_pad, c, 0, 0, 0, 0};
                p.dispatch(kernel("vid_linear", 32), {R(m.value_tiles), R(m.scores), W(m.attn_in.sub(at_q, bytes)), R(out.bias)}, &mul, sizeof mul, c / k_tile,
                           tiles);
            }
            linear(name, out, m.attn_in, m.query, n);
            const uint32_t stride = at.cols * c;
            p.dispatch(kernel("vid_add"), {R(cut(m.query, at, c)), W(cut(x, at, c))}, &stride, 4, stride / 4 / 64, at.rows);
            tap(name, x, at, c);
        }
    };
};
}  // namespace

struct VaeDecoder::Impl : Net {
    Buffer latent, host_latent, frame, host_frame;
    Buffer x0, h0, x1, h1, heap;
    Step steps[3];   // next: of the first stage by the latent's parity, of the last by which frame of x1 it starts with

    struct Stages : Recorder {
        Impl &m;
        Stages(Impl &impl, const Recorder &r) : Recorder(r), m(impl) {}
        void low() {   // a latent
            const Plane at = m.lv[0];
            p.copy(m.host_latent, m.latent);
            conv("conv_in", RAW, m.latent, m.x0, at);
            tap("conv_in", m.x0, at, 512);
            resnet("mid_block.resnets.0", m.x0, m.h0, at, 512);
            attention("mid_block.attentions.0", m.x0, at);
            resnet("mid_block.resnets.1", m.x0, m.h0, at, 512);
            for (const char *r : {"0", "1", "2"}) resnet(std::string("up_blocks.0.resnets.") + r, m.x0, m.h0, at, 512);
        }
        void middle() {   // becomes two frames
            upsample("up_blocks.0.upsamplers.0", m.x0, m.h1, m.x1, m.lv[0], 512, true);
            for (const char *r : {"0", "1", "2"}) resnet(std::string("up_blocks.1.resnets.") + r, m.x1, m.h1, m.lv[1], 512);
        }
        // A part of the heap in units: two frames of the level below the last with 256 channels, or one of the last with 128
        Buffer at(int first_unit, int units) const {
            const uint64_t unit = m.heap.size / 5 / 256 * 256;
            return m.heap.sub(first_unit * unit, units * unit);
        }
        void high(int which) {   // and each of those two again
            const Buffer out = at(0, 2), x2 = at(4, 1);
            upsample("up_blocks.1.upsamplers.0", cut(m.x1, m.lv[1], 512, which), at(0, 2), at(2, 2), m.lv[1], 512, true);
            resnet("up_blocks.2.resnets.0", at(2, 2), x2, at(0, 1), m.lv[2], 512, 256);
            resnet("up_blocks.2.resnets.1", x2, at(0, 1), m.lv[2], 256);
            resnet("up_blocks.2.resnets.2", x2, at(0, 1), m.lv[2], 256);
            // At the full size two frames with 256 channels, and what comes of them, are too much at once. The second
            // frame's overwrite its input.
            for (int k = 0; k < 2; k++) {
                Recorder one = single(k);
                const Buffer big = at(2 + k, 2);
                one.upsample("up_blocks.2.upsamplers.0", cut(x2, m.lv[2], 256, k), at(k, 2), big, m.lv[2], 256, false);
                one.resnet("up_blocks.3.resnets.0", big, cut(out, m.lv[3], 128, k), at(1 + k, 1), m.lv[3], 256, 128);
            }
            resnet("up_blocks.3.resnets.1", out, at(2, 2), m.lv[3], 128);
            resnet("up_blocks.3.resnets.2", out, at(2, 2), m.lv[3], 128);
            normalise("conv_norm_out", out, m.lv[3], 128);
            conv("conv_out", NORM, out, m.frame, m.lv[3]);
            p.copy(m.frame, m.host_frame);
        }
    };

    Impl(Device &d, const SafeTensors &m, uint32_t rows, uint32_t cols, bool t) : Net(d, m, "decoder.", rows, cols, t) {
        latent = plane(0, 16);
        host_latent = dev.alloc_host(latent.size);
        x0 = plane(0, 512);
        h0 = plane(0, 512);
        x1 = plane(1, 512, 2);
        h1 = plane(1, 512, 2);
        heap = alloc(5 * up(plane_bytes(2, 512), 256));
        frame = plane(3, 4, 2);
        host_frame = dev.alloc_host(frame.size);
        for (int stage = 0; stage < 3; stage++)
            for (int kind = 0; kind < 3; kind++) {
                if (stage == 1 && kind == 2) continue;
                auto p = std::make_unique<Program>(dev);
                Stages r(*this, stage ? Recorder{*this, *p, stage, kind == 0} : Recorder{*this, *p, stage, kind == 0, 1, kind == 2});
                stage == 0 ? r.low() : stage == 1 ? r.middle() : r.high(kind == 2);
                p->finish();
                (kind == 0 ? steps[stage].first : steps[stage].next[kind - 1]) = std::move(p);
            }
        dev.release_stage();
    }
};

VaeDecoder::VaeDecoder(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, bool taps)
    : impl_(std::make_unique<Impl>(dev, model, rows, cols, taps)) {}
VaeDecoder::~VaeDecoder() = default;
const std::vector<VaeTap> &VaeDecoder::taps() const { return impl_->taps; }

void VaeDecoder::decode(const uint16_t *latent, const std::function<void(const uint16_t *)> &frame) {
    Impl &m = *impl_;
    memcpy(m.host_latent.mapped, latent, (size_t)m.lv[0].pixels() * 16 * 2);
    const uint64_t n = m.count++;
    const auto run = [&](int stage, uint64_t which) {
        (n ? m.steps[stage].next[which] : m.steps[stage].first)->run();
        if (after_stage) after_stage(stage, !n);
    };
    run(0, n & 1);
    run(1, 0);
    for (int i = 0; i < (n ? 2 : 1); i++) {   // the first latent is a single frame
        run(2, i);
        for (int k = 0; k < (n ? 2 : 1); k++) frame((const uint16_t *)m.host_frame.mapped + k * (size_t)m.lv[3].pixels() * 4);
    }
}

struct VaeEncoder::Impl : Net {
    Buffer frame, host_frame, latent, host_latent;
    Buffer x3, h3, x2, y2, h2, x1, y1, h1, x0, h0;
    Step steps[3];   // next: of the first stage by which frame of x1 it makes, of the last by the latent's parity

    struct Stages : Recorder {
        Impl &m;
        Stages(Impl &impl, const Recorder &r) : Recorder(r), m(impl) {}

        void high(int which) {   // two frames become one
            const Plane big = m.lv[3], at = m.lv[2];
            p.copy(m.host_frame, m.frame);
            conv("conv_in", PICTURE, m.frame, m.x3, big);
            tap("conv_in", m.x3, big, 128);
            for (const char *r : {"0", "1"}) resnet(std::string("down_blocks.0.resnets.") + r, m.x3, m.h3, big, 128);
            down("down_blocks.0.downsamplers.0", m.x3, m.x2, big);
            resnet("down_blocks.1.resnets.0", m.x2, m.y2, m.h2, at, 128, 256);
            resnet("down_blocks.1.resnets.1", m.y2, m.h2, at, 256);
            const uint64_t skip = which * (uint64_t)m.lv[1].pixels() * 256 * 2;
            down("down_blocks.1.downsamplers.0", m.y2, m.x1.sub(skip, m.x1.size - skip), at);
        }
        void middle() {   // and two of those one
            const Plane at = m.lv[1];
            if (first) p.copy(cut(m.x1, at, 256), cut(m.x1, at, 256, 1));
            resnet("down_blocks.2.resnets.0", m.x1, m.y1, m.h1, at, 256, 512);
            resnet("down_blocks.2.resnets.1", m.y1, m.h1, at, 512);
            down("down_blocks.2.downsamplers.0", m.y1, m.x0, at);
        }
        void low() {
            const Plane at = m.lv[0];
            for (const char *r : {"0", "1"}) resnet(std::string("down_blocks.3.resnets.") + r, m.x0, m.h0, at, 512);
            resnet("mid_block.resnets.0", m.x0, m.h0, at, 512);
            attention("mid_block.attentions.0", m.x0, at);
            resnet("mid_block.resnets.1", m.x0, m.h0, at, 512);
            normalise("conv_norm_out", m.x0, at, 512);
            conv("conv_out", NORM, m.x0, m.latent, at);
            tap("conv_out", m.latent, at, 32);
            p.copy(m.latent, m.host_latent);
        }
    };

    Impl(Device &d, const SafeTensors &m, uint32_t rows, uint32_t cols, bool t) : Net(d, m, "encoder.", rows, cols, t) {
        frame = plane(3, 4, 2);
        host_frame = dev.alloc_host(frame.size);
        latent = plane(0, 32);
        host_latent = dev.alloc_host(latent.size);
        for (Buffer *b : {&x3, &h3}) *b = plane(3, 128, 2);
        x2 = plane(2, 128, 2);
        for (Buffer *b : {&y2, &h2}) *b = plane(2, 256, 2);
        x1 = plane(1, 256, 2);
        for (Buffer *b : {&y1, &h1}) *b = plane(1, 512, 2);
        for (Buffer *b : {&x0, &h0}) *b = plane(0, 512);
        for (int stage = 0; stage < 3; stage++)
            for (int kind = 0; kind < 3; kind++) {
                if (stage == 1 && kind == 2) continue;
                auto p = std::make_unique<Program>(dev);
                Stages r(*this, stage < 2 ? Recorder{*this, *p, stage, kind == 0} : Recorder{*this, *p, stage, kind == 0, 1, kind == 2});
                stage == 0 ? r.high(kind == 2) : stage == 1 ? r.middle() : r.low();
                p->finish();
                (kind == 0 ? steps[stage].first : steps[stage].next[kind - 1]) = std::move(p);
            }
        dev.release_stage();
    }
};

VaeEncoder::VaeEncoder(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols, bool taps)
    : impl_(std::make_unique<Impl>(dev, model, rows, cols, taps)) {}
VaeEncoder::~VaeEncoder() = default;
const std::vector<VaeTap> &VaeEncoder::taps() const { return impl_->taps; }

const uint16_t *VaeEncoder::encode(const uint16_t *frame) {
    Impl &m = *impl_;
    const size_t elems = (size_t)m.lv[3].pixels() * 4;
    const uint64_t n = m.count++;
    uint16_t *pair = (uint16_t *)m.host_frame.mapped;
    if (!n || n & 1) memcpy(pair, frame, elems * 2);
    if (n & 1) return nullptr;   // waits for the second frame of its pair
    memcpy(pair + elems, frame, elems * 2);
    const auto run = [&](int stage, uint64_t which) {
        (n ? m.steps[stage].next[which] : m.steps[stage].first)->run();
        if (after_stage) after_stage(stage, !n);
    };
    run(0, n / 2 % 2 ? 0 : 1);
    if (n % 4) return nullptr;
    run(1, 0);
    run(2, n / 4 % 2);
    return (const uint16_t *)m.host_latent.mapped;
}

}  // namespace gfx
