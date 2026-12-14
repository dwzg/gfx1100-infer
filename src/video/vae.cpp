#include "video/vae.h"
#include "video/pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace gfx {

namespace {
constexpr uint32_t k_pad = 64;                  // unused elements after a row of a matrix (common.glsl: H_PAD)
constexpr uint32_t k_tile = 64;                 // vid_linear_4x4 computes 64 tokens x 64 rows at a time
constexpr uint64_t k_band_bytes = 75ull << 20;  // of a band's transformed pixels: they should stay in the cache (96 MiB)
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
        Buffer w, bias, cache[2];
    };
    std::map<std::string, Down> downs;

    Buffer affine, parts, wino_t, wino_p;
    Buffer attn_in, query, key, value, key_tiles, value_tiles, scores;

    struct Step {
        std::unique_ptr<Program> first, next[2];   // next: by the frame's parity, which half of a cache is the older
    };
    uint64_t count[3] = {};   // frames a stage has seen
    std::vector<VaeTap> taps;

    Net(Device &d, const SafeTensors &m, const char *s, uint32_t rows, uint32_t cols, bool t) : dev(d), model(m), side(s), want_taps(t) {
        for (uint32_t i = 0; i < 4; i++) lv[i] = {rows << i, cols << i};
        if (!rows || !cols || lv[0].pixels() > 65535)
            throw std::runtime_error("latents of " + std::to_string(rows) + " x " + std::to_string(cols) + " are not supported");
        affine = alloc(2 * 512 * 4);
        parts = alloc(1025ull * 64 * 8);
        wino_t = alloc(k_band_bytes);
        wino_p = alloc(k_band_bytes);
        const uint64_t tokens = up(lv[0].pixels(), k_tile);
        for (Buffer *b : {&attn_in, &query, &key, &value, &key_tiles, &value_tiles}) *b = alloc(tokens * 512 * 2);
        scores = alloc(k_queries * (tokens + k_pad) * 2);
    }
    // A frame, with room for the whole tiles vid_linear writes.
    Buffer plane(int level, uint64_t chans) { return alloc(((uint64_t)lv[level].pixels() + k_tile) * chans * 2); }

    // Memory that does not fit would not fail: the driver would put it into system memory, and every
    // frame would crawl over the bus.
    Buffer alloc(uint64_t bytes) {
        if (dev.vram_free() < bytes + (256ull << 20))
            throw std::runtime_error("not enough free memory on the card: " + std::to_string(dev.allocated_bytes() >> 20) + " MiB taken, " +
                                     std::to_string(dev.vram_free() >> 20) + " MiB free, more needed");
        return dev.alloc(bytes);
    }
    Buffer upload(const void *data, uint64_t bytes) {
        Buffer b = alloc(bytes);
        dev.upload(b, data, bytes);
        return b;
    }
    const Conv &conv(const std::string &name, Plane p) {
        auto [it, fresh] = convs.try_emplace(name);
        Conv &c = it->second;
        if (!fresh) return c;
        const SafeTensor &w = model.get(side + name + ".weight"), &b = model.get(side + name + ".bias");
        const auto packed = pack_wino44(w, k_tile);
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
        for (Buffer &h : c.cache) h = alloc(c.frames > 1 ? (uint64_t)p.pixels() * c.in * 2 : 4);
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

    struct Recorder {
        Net &m;
        Program &p;
        int stage, parity;
        bool first;

        const Pipeline *kernel(const std::string &name, uint32_t wave = 64) { return m.dev.pipeline(name, {}, wave); }
        static Buffer cut(const Buffer &b, Plane at, uint32_t chans) { return b.sub(0, (uint64_t)at.pixels() * chans * 2); }

        void tap(const std::string &layer, const Buffer &x, Plane at, uint32_t chans) {
            if (!m.want_taps) return;
            const Buffer from = cut(x, at, chans);
            auto t = std::find_if(m.taps.begin(), m.taps.end(), [&](const VaeTap &t) { return t.layer == m.side + layer; });
            if (t == m.taps.end()) t = m.taps.insert(t, VaeTap{m.side + layer, stage, from.size / 2, m.dev.alloc(from.size)});
            p.copy(from, t->buf.sub(0, from.size));
        }

        void normalise(const std::string &name, const Buffer &x, Plane at, uint32_t chans) {
            p.label(name);
            const uint32_t span = up(std::max(at.pixels() / 512, 64u), 64), n = groups(at.pixels(), span);
            const struct {
                uint32_t chans, pixels, n;
            } sum{chans, at.pixels(), span}, stat{chans, at.pixels(), n};
            p.dispatch(kernel("vid_norm_sum"), {R(cut(x, at, chans)), W(m.parts)}, &sum, sizeof sum, n);
            p.dispatch(kernel("vid_norm_stat", 32), {R(m.parts), R(m.norm(name)), W(m.affine)}, &stat, sizeof stat, 1);
        }
        void store(int source, const Buffer &src, const Buffer &dst, Plane at, uint32_t chans, uint32_t row0, uint32_t rows) {
            const struct {
                uint32_t chans, cols, row0;
            } pc{chans, at.cols, row0};
            p.dispatch(kernel("vid_store_" + std::to_string(source)), {R(src), R(m.affine), W(dst)}, &pc, sizeof pc, groups((uint64_t)at.cols * chans / 4, 64),
                       rows);
        }

        // A 3x3x3 convolution whose newest frame comes from x by way of `source`; its size `at` is that of
        // y. With `residual`, y already holds what the result is added to.
        void conv(const std::string &name, Source source, const Buffer &x, const Buffer &y, Plane at, bool residual = false) {
            const Conv &c = m.conv(name, at);
            p.label(name);
            const Buffer src = cut(x, at, source == PICTURE ? 4 : c.in), dst = cut(y, at, c.out), &older = c.cache[parity], &newer = c.cache[1 - parity];
            if (first)   // nothing came before: the first frame stands in for the two before it
                for (const Buffer &h : c.cache) store(source, src, h, at, c.in, 0, at.rows);
            // Bands of block rows, small enough for the cache. The older frame of the cache is replaced by
            // the newest as soon as no band needs its rows any more.
            const uint32_t wide = groups(at.cols, 4), high = groups(at.rows, 4), ts = 3 * c.in + k_pad, ps = c.room + k_pad;
            const uint64_t line = 36ull * 2 * std::max(ts, ps);
            const uint32_t most = (uint32_t)((k_band_bytes / line - k_tile) / wide);
            if (!most) throw std::runtime_error("frames this wide are not supported");
            const uint32_t bands = groups(high, most);
            uint32_t stored = 0;
            for (uint32_t b = 0; b < bands; b++) {
                const uint32_t begin = high * b / bands, end = high * (b + 1) / bands, blocks = (end - begin) * wide, room = up(blocks, k_tile);
                const struct {
                    uint32_t cin, cols, rows, row0, ts, tz;
                } in{c.in, at.cols, at.rows, begin * 4, ts, room * ts};
                p.dispatch(kernel("vid_wino_in_" + std::to_string(source)), {R(src), R(m.affine), R(older), R(newer), W(m.wino_t)}, &in, sizeof in,
                           groups((uint64_t)wide * c.in / 4, 64), end - begin, 3);
                const struct {
                    uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
                } mul{3 * c.in / 16, ts, ps, 0, c.room * 3 * c.in, room * ts, room * ps};
                p.dispatch(kernel("vid_linear_4x4", 32), {R(c.w), R(m.wino_t), W(m.wino_p), R(c.bias)}, &mul, sizeof mul, c.room / k_tile, room / k_tile, 36);
                const uint32_t until = b + 1 == bands ? at.rows : end * 4 - 1;
                store(source, src, older, at, c.in, stored, until - stored);
                stored = until;
                const struct {
                    uint32_t cout, cols, rows, row0, ps, pz, add;
                } out{c.out, at.cols, at.rows, begin * 4, ps, room * ps, residual};
                p.dispatch(kernel("vid_wino_out"), {R(m.wino_p), W(dst), R(c.bias), R(dst)}, &out, sizeof out, groups((uint64_t)wide * c.out / 4, 64),
                           end - begin);
            }
        }

        // A 3x3 or 3x3x3 convolution with stride 2 from x, of size `at`, to y. The latter has an output for
        // every other frame only; for those between it just keeps x.
        void down(const std::string &name, const Buffer &x, const Buffer &y, Plane at) {
            const Down &c = m.down(name + ".conv", at);
            p.label(name);
            const Buffer src = cut(x, at, c.in), &older = c.cache[parity], &newer = c.cache[1 - parity];
            if (c.frames > 1 && first)
                for (const Buffer &h : c.cache) store(RAW, src, h, at, c.in, 0, at.rows);
            if (c.frames == 1 || !parity) {
                const Plane half{at.rows / 2, at.cols / 2};
                const uint32_t cols = c.frames * 9 * c.in, ts = cols + k_pad, most = (uint32_t)((k_band_bytes / 2 / ts - k_tile) / half.cols);
                if (!most) throw std::runtime_error("frames this wide are not supported");
                for (uint32_t row = 0; row < half.rows; row += most) {
                    const uint32_t rows = std::min(most, half.rows - row), tiles = groups((uint64_t)rows * half.cols, k_tile);
                    const struct {
                        uint32_t cin, cols, rows, row0, ts, frames;
                    } in{c.in, at.cols, at.rows, row, ts, c.frames};
                    p.dispatch(kernel("vid_unfold"), {R(src), R(older), R(newer), W(m.wino_t)}, &in, sizeof in, groups((uint64_t)half.cols * c.in / 4, 64),
                               rows, c.frames);
                    const struct {
                        uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
                    } mul{cols / 16, ts, c.out, 1, 0, 0, 0};
                    p.dispatch(kernel("vid_linear_4x4", 32),
                               {R(c.w), R(m.wino_t), W(y.sub((uint64_t)row * half.cols * c.out * 2, (uint64_t)tiles * k_tile * c.out * 2)), R(c.bias)}, &mul,
                               sizeof mul, c.out / k_tile, tiles);
                }
                tap(name, y, half, c.out);
            }
            if (c.frames > 1) store(RAW, src, older, at, c.in, 0, at.rows);
        }

        // tokens x l.in -> tokens x l.out
        void linear(const std::string &label, const Linear &l, const Buffer &x, const Buffer &y, uint32_t tokens) {
            p.label(label);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{l.in / 16, l.in, l.out, 1, 0, 0, 0};
            const uint64_t room = up(tokens, k_tile);
            p.dispatch(kernel("vid_linear_4x4", 32), {R(l.w), R(x.sub(0, room * l.in * 2)), W(y.sub(0, room * l.out * 2)), R(l.bias)}, &pc, sizeof pc,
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
            linear(name, m.linear(name + ".conv_shortcut"), x, y, at.pixels());
            normalise(name + ".norm2", h, at, out);
            conv(name + ".conv2", NORM, h, y, at, true);
            tap(name, y, at, out);
        }
        // x, a frame of size `at`, to y, twice as large; the expansion, 4 pixels' channels for each of x, goes to u.
        void upsample(const std::string &name, const Buffer &x, const Buffer &u, const Buffer &y, Plane at, uint32_t chans, int phase, int phases) {
            const Linear &l = m.linear(name + ".upscale_conv", phase * chans, chans, phases * chans);
            linear(name, l, x, u, at.pixels());
            const Plane big{at.rows * 2, at.cols * 2};
            conv(name + ".conv", SHUFFLE, u, y, big);
            tap(name, y, big, chans);
        }

        // Every pixel of a frame looks at every other: one head of 512 channels.
        void attention(const std::string &name, const Buffer &x, Plane at) {
            const uint32_t c = 512, n = at.pixels(), room = up(n, k_tile);
            normalise(name + ".group_norm", x, at, c);
            store(NORM_ONLY, cut(x, at, c), m.attn_in, at, c, 0, at.rows);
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
                p.dispatch(kernel("vid_linear_4x4", 32), {R(m.key_tiles), R(m.query.sub(at_q, bytes)), W(m.scores), R(out.bias)}, &mul, sizeof mul,
                           room / k_tile, tiles);
                const struct {
                    uint32_t keys, room, stride;
                } soft{n, room, room + k_pad};
                p.dispatch(kernel("vid_soft"), {W(m.scores)}, &soft, sizeof soft, here);
                mul = {room / 16, room + k_pad, c, 0, 0, 0, 0};
                p.dispatch(kernel("vid_linear_4x4", 32), {R(m.value_tiles), R(m.scores), W(m.attn_in.sub(at_q, bytes)), R(out.bias)}, &mul, sizeof mul,
                           c / k_tile, tiles);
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
    Buffer x0, h0, x1, h1, area[2];
    Step steps[3][2];   // [stage][phase of the upsampling it starts with]

    struct Stages : Recorder {
        Impl &m;
        Stages(Impl &impl, Program &p, int stage, int parity, bool first) : Recorder{impl, p, stage, parity, first}, m(impl) {}
        void low() {
            const Plane at = m.lv[0];
            p.copy(m.host_latent, m.latent);
            conv("conv_in", RAW, m.latent, m.x0, at);
            tap("conv_in", m.x0, at, 512);
            resnet("mid_block.resnets.0", m.x0, m.h0, at, 512);
            attention("mid_block.attentions.0", m.x0, at);
            resnet("mid_block.resnets.1", m.x0, m.h0, at, 512);
            for (const char *r : {"0", "1", "2"}) resnet(std::string("up_blocks.0.resnets.") + r, m.x0, m.h0, at, 512);
        }
        void middle(int phase) {
            upsample("up_blocks.0.upsamplers.0", m.x0, m.h1, m.x1, m.lv[0], 512, phase, 2);
            for (const char *r : {"0", "1", "2"}) resnet(std::string("up_blocks.1.resnets.") + r, m.x1, m.h1, m.lv[1], 512);
        }
        void high(int phase) {
            const Buffer &a = m.area[0], &b = m.area[1];
            upsample("up_blocks.1.upsamplers.0", m.x1, a, b, m.lv[1], 512, phase, 2);
            // half an area holds a frame of this level with 512 channels, or two with 256
            const Buffer a1 = a.sub(a.size / 2 / 256 * 256, a.size - a.size / 2 / 256 * 256),
                         b1 = b.sub(b.size / 2 / 256 * 256, b.size - b.size / 2 / 256 * 256);
            resnet("up_blocks.2.resnets.0", b, a, a1, m.lv[2], 512, 256);
            resnet("up_blocks.2.resnets.1", a, a1, m.lv[2], 256);
            resnet("up_blocks.2.resnets.2", a, a1, m.lv[2], 256);
            upsample("up_blocks.2.upsamplers.0", a, b, a, m.lv[2], 256, 0, 1);
            resnet("up_blocks.3.resnets.0", a, b, b1, m.lv[3], 256, 128);
            resnet("up_blocks.3.resnets.1", b, b1, m.lv[3], 128);
            resnet("up_blocks.3.resnets.2", b, b1, m.lv[3], 128);
            normalise("conv_norm_out", b, m.lv[3], 128);
            conv("conv_out", NORM, b, m.frame, m.lv[3]);
            p.copy(m.frame, m.host_frame);
        }
    };

    Impl(Device &d, const SafeTensors &m, uint32_t rows, uint32_t cols, bool t) : Net(d, m, "decoder.", rows, cols, t) {
        latent = plane(0, 16);
        host_latent = dev.alloc_host(latent.size);
        x0 = plane(0, 512);
        h0 = plane(0, 512);
        x1 = plane(1, 512);
        h1 = plane(1, 512);
        for (Buffer &a : area) a = plane(3, 256);   // everything from the second upsampling on
        frame = plane(3, 4);
        host_frame = dev.alloc_host(frame.size);
        for (int stage = 0; stage < 3; stage++)
            for (int phase = 0; phase < (stage ? 2 : 1); phase++)
                for (int kind = phase ? 1 : 0; kind < 3; kind++) {   // the first frame of all has only the first phase
                    auto p = std::make_unique<Program>(dev);
                    Stages r(*this, *p, stage, kind == 2, kind == 0);
                    stage == 0 ? r.low() : stage == 1 ? r.middle(phase) : r.high(phase);
                    p->finish();
                    (kind == 0 ? steps[stage][phase].first : steps[stage][phase].next[kind - 1]) = std::move(p);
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
    const bool first = m.count[0] == 0;
    const auto run = [&](int stage, int phase) {
        Net::Step &s = m.steps[stage][phase];
        (first ? s.first : s.next[m.count[stage] & 1])->run();
        m.count[stage]++;
        if (after_stage) after_stage(stage);
    };
    run(0, 0);
    for (int i = 0; i < (first ? 1 : 2); i++) {   // the first frame is not doubled
        run(1, i);
        for (int j = 0; j < (first ? 1 : 2); j++) {
            run(2, j);
            frame((const uint16_t *)m.host_frame.mapped);
        }
    }
}

struct VaeEncoder::Impl : Net {
    Buffer frame, host_frame, latent, host_latent;
    Buffer x3, h3, x2, y2, h2, x1, y1, h1, x0, h0;
    Step steps[3];

    struct Stages : Recorder {
        Impl &m;
        Stages(Impl &impl, Program &p, int stage, int parity, bool first) : Recorder{impl, p, stage, parity, first}, m(impl) {}

        void high() {   // every frame
            const Plane big = m.lv[3], at = m.lv[2];
            p.copy(m.host_frame, m.frame);
            conv("conv_in", PICTURE, m.frame, m.x3, big);
            tap("conv_in", m.x3, big, 128);
            for (const char *r : {"0", "1"}) resnet(std::string("down_blocks.0.resnets.") + r, m.x3, m.h3, big, 128);
            down("down_blocks.0.downsamplers.0", m.x3, m.x2, big);
            resnet("down_blocks.1.resnets.0", m.x2, m.y2, m.h2, at, 128, 256);
            resnet("down_blocks.1.resnets.1", m.y2, m.h2, at, 256);
            down("down_blocks.1.downsamplers.0", m.y2, m.x1, at);
        }
        void middle() {   // every second
            const Plane at = m.lv[1];
            resnet("down_blocks.2.resnets.0", m.x1, m.y1, m.h1, at, 256, 512);
            resnet("down_blocks.2.resnets.1", m.y1, m.h1, at, 512);
            down("down_blocks.2.downsamplers.0", m.y1, m.x0, at);
        }
        void low() {   // every fourth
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
        frame = plane(3, 4);
        host_frame = dev.alloc_host(frame.size);
        latent = plane(0, 32);
        host_latent = dev.alloc_host(latent.size);
        for (Buffer *b : {&x3, &h3}) *b = plane(3, 128);
        x2 = plane(2, 128);
        for (Buffer *b : {&y2, &h2}) *b = plane(2, 256);
        x1 = plane(1, 256);
        for (Buffer *b : {&y1, &h1}) *b = plane(1, 512);
        for (Buffer *b : {&x0, &h0}) *b = plane(0, 512);
        for (int stage = 0; stage < 3; stage++)
            for (int kind = 0; kind < 3; kind++) {
                auto p = std::make_unique<Program>(dev);
                Stages r(*this, *p, stage, kind == 2, kind == 0);
                stage == 0 ? r.high() : stage == 1 ? r.middle() : r.low();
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
    memcpy(m.host_frame.mapped, frame, (size_t)m.lv[3].pixels() * 4 * 2);
    for (int stage = 0; stage < 3; stage++) {
        const uint64_t n = m.count[stage]++;
        (n ? m.steps[stage].next[n & 1] : m.steps[stage].first)->run();
        if (after_stage) after_stage(stage);
        if (stage < 2 && n & 1) return nullptr;   // the next stage waits for the second frame of a pair
    }
    return (const uint16_t *)m.host_latent.mapped;
}

}  // namespace gfx
