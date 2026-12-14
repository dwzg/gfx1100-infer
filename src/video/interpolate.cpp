#include "video/interpolate.h"
#include "core/quant.h"
#include "video/pack.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace gfx {

namespace {
constexpr uint32_t k_pad = 64;    // unused elements after a token's row (common.glsl: H_PAD)
constexpr uint32_t k_tile = 64;   // vid_linear computes 64 tokens x 64 rows at a time
constexpr uint32_t k_blocks = 5, k_layers = 8, k_scales[k_blocks] = {16, 8, 4, 2, 1};
constexpr uint32_t k_first = 16, k_inputs = 28;                          // channels that go into the first block and the others
constexpr uint32_t k_block_stride = 256 + k_pad, k_feature_stride = 64 + k_pad;   // rife.glsl

uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }
uint32_t groups(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }
std::vector<float> values(const SafeTensor &t) {
    std::vector<float> v(t.elems());
    t.to_f32(v.data(), 0, v.size());
    return v;
}
}  // namespace

struct Interpolator::Impl {
    Device &dev;
    const SafeTensors &model;
    const uint32_t pic_rows, pic_cols, rows = up(pic_rows, 64), cols = up(pic_cols, 64);

    // A convolution as a product with the 9 pixels under the filter, 4 x c4 channels each
    struct Conv {
        uint32_t c4, in, out;   // columns and rows of the matrix
        Buffer w, bias;
    };
    struct Block {
        Conv down[2], layers[k_layers], last;
        Buffer beta[k_layers], result;
    };
    Conv encode[4];
    Block blocks[k_blocks];
    struct Frame {
        Buffer rgb, image, features;
        std::unique_ptr<Program> load;
    } frames[2];
    Buffer host_rgb, input, unfolded, half, x, y, flow, result, host_result[2];
    std::map<std::tuple<uint32_t, uint32_t, float>, std::unique_ptr<Program>> programs;   // by the older frame, the result's memory and time
    uint64_t puts = 0, results = 0;

    Buffer upload(const void *data, uint64_t bytes) {
        Buffer b = dev.alloc(bytes);
        dev.upload(b, data, bytes);
        return b;
    }
    // weight(row, tap, channel): tap 0 to 8 of the 3 x 3 pixels
    Conv conv(uint32_t in, uint32_t out, const std::function<float(uint32_t, uint32_t, uint32_t)> &weight, const std::function<float(uint32_t)> &bias) {
        Conv c{groups(in, 4), 0, up(out, k_tile), {}, {}};
        c.in = up(9 * 4 * c.c4, 16);
        std::vector<uint16_t> w((size_t)c.in * c.out);
        std::vector<float> b((size_t)c.out * 16);
        for (uint32_t r = 0; r < out; r++) {
            for (uint32_t k = 0; k < 9; k++)
                for (uint32_t i = 0; i < in; i++) {
                    const uint32_t col = k * 4 * c.c4 + i;
                    w[((size_t)(r / 16) * (c.in / 16) + col / 16) * 256 + r % 16 * 16 + col % 16] = fp32_to_fp16(weight(r, k, i));
                }
            for (uint32_t line = 0; line < 16; line++) b[r / 16 * 256 + line * 16 + r % 16] = bias(r);
        }
        c.w = upload(w.data(), w.size() * 2);
        c.bias = upload(b.data(), b.size() * 4);
        return c;
    }
    Conv conv(const std::string &name) {
        const SafeTensor &t = model.get(name + ".weight");
        if (t.shape.size() != 4 || t.shape[2] != 3 || t.shape[3] != 3) throw std::runtime_error(name + ": not a 3x3 filter");
        const uint32_t out = (uint32_t)t.shape[0], in = (uint32_t)t.shape[1];
        const auto w = values(t), b = values(model.get(name + ".bias"));
        return conv(in, out, [&](uint32_t r, uint32_t k, uint32_t i) { return w[((size_t)r * in + i) * 9 + k]; }, [&](uint32_t r) { return b[r]; });
    }
    // A transposed 4x4 convolution with stride 2: every 2 x 2 pixels that come out depend on 3 x 3 that go in. For the row of
    // the matrix `place` gives the channel and the pixel, 0 or 1 down and right.
    struct Place {
        int channel;   // -1: none
        uint32_t down, right;
    };
    Conv transposed(const std::string &name, uint32_t out, const std::function<Place(uint32_t)> &place) {
        const SafeTensor &t = model.get(name + ".weight");
        if (t.shape.size() != 4 || t.shape[2] != 4 || t.shape[3] != 4) throw std::runtime_error(name + ": not a 4x4 filter");
        const uint32_t in = (uint32_t)t.shape[0], chans = (uint32_t)t.shape[1];
        const auto w = values(t), b = values(model.get(name + ".bias"));
        return conv(
            in, out,
            [&](uint32_t r, uint32_t k, uint32_t i) {
                const Place p = place(r);
                const int y = (int)p.down + 1 - 2 * ((int)k / 3 - 1), x = (int)p.right + 1 - 2 * ((int)k % 3 - 1);
                return p.channel < 0 || y < 0 || y > 3 || x < 0 || x > 3 ? 0.f : w[((size_t)i * chans + p.channel) * 16 + y * 4 + x];
            },
            [&](uint32_t r) { return place(r).channel < 0 ? 0.f : b[place(r).channel]; });
    }

    struct Recorder {
        Impl &m;
        Program &p;
        // `from`: tokens of `ss` elements, rows x cols of them; every `step`-th pixel comes out
        void conv(const char *unfold, const Conv &c, const Buffer &from, uint32_t ss, uint32_t rows, uint32_t cols, uint32_t step, const Buffer &to,
                  uint32_t ys) {
            const uint32_t high = rows / step, wide = cols / step, stride = c.in + k_pad;
            const struct {
                uint32_t c4, rows, cols, ss, stride, wide, ts, blocks, pic_rows, pic_cols;
            } up{c.c4, rows, cols, ss, step, wide, stride, 0, 0, 0};
            p.dispatch(m.dev.pipeline(unfold, {}, 64), {R(from), W(m.unfolded)}, &up, sizeof up, groups((uint64_t)wide * c.c4, 64), high);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{c.in / 16, stride, ys, 1, 0, 0, 0};
            p.dispatch(m.dev.pipeline("vid_linear_tiled", {}, 32), {R(c.w), R(m.unfolded), W(to), R(c.bias)}, &pc, sizeof pc, c.out / k_tile,
                       groups((uint64_t)high * wide, k_tile));
        }
        void load(Frame &f) {
            p.label("load");
            p.copy(m.host_rgb, f.rgb);
            const struct {
                uint32_t pic_rows, pic_cols, rows, cols;
            } pc{m.pic_rows, m.pic_cols, m.rows, m.cols};
            p.dispatch(m.dev.pipeline("rife_pad"), {R(f.rgb), W(f.image)}, &pc, sizeof pc, m.cols / 8, m.rows / 8);
            const uint32_t high = m.rows / 2, wide = m.cols / 2, s = 64 + k_pad;
            conv("rife_unfold_frame", m.encode[0], f.image, 0, m.rows, m.cols, 2, m.half, s);
            conv("rife_unfold_leaky", m.encode[1], m.half, s, high, wide, 1, m.x, s);
            conv("rife_unfold_leaky", m.encode[2], m.x, s, high, wide, 1, m.half, s);
            conv("rife_unfold_leaky", m.encode[3], m.half, s, high, wide, 1, f.features, k_feature_stride);
        }
        void between(const Frame &older, const Frame &newer, float time, const Buffer &host) {
            for (uint32_t i = 0; i < k_blocks; i++) {
                const Block &b = m.blocks[i];
                p.label("block " + std::to_string(i));
                const uint32_t scale = k_scales[i], rows = m.rows / scale, cols = m.cols / scale;
                const struct {
                    uint32_t rows, cols, scale, scale_before;
                    float time;
                } in{m.rows, m.cols, scale, i ? k_scales[i - 1] : 0, time};
                std::vector<Binding> sees{R(older.image), R(newer.image), R(older.features), R(newer.features), W(m.input)};
                if (i) sees.insert(sees.end(), {R(m.flow), R(m.blocks[i - 1].result)});
                p.dispatch(m.dev.pipeline(i ? "rife_in" : "rife_in_first"), sees, &in, sizeof in, groups(cols, 8), groups(rows, 8));
                const uint32_t s1 = b.down[0].out + k_pad, s = b.down[1].out + k_pad, n = rows / 4 * (cols / 4);
                conv("rife_unfold", b.down[0], m.input, 32, rows, cols, 2, m.half, s1);
                conv("rife_unfold_leaky", b.down[1], m.half, s1, rows / 2, cols / 2, 2, m.x, s);
                p.dispatch(m.dev.pipeline("rife_res_first", {}, 64), {W(m.x)}, &s, 4, b.down[1].out / 16, groups(n, 16));
                for (uint32_t j = 0; j < k_layers; j++) {
                    conv("rife_unfold", b.layers[j], m.x, s, rows / 4, cols / 4, 1, m.y, s);
                    p.dispatch(m.dev.pipeline("rife_res", {}, 64), {W(m.x), R(m.y), R(b.beta[j])}, &s, 4, b.down[1].out / 16, groups(n, 16));
                }
                conv("rife_unfold", b.last, m.x, s, rows / 4, cols / 4, 1, b.result, k_block_stride);
                const struct {
                    uint32_t rows, cols, scale, first;
                } add{m.rows, m.cols, scale, !i};
                p.dispatch(m.dev.pipeline("rife_flow"), {R(b.result), W(m.flow)}, &add, sizeof add, m.cols / 8, m.rows / 8);
            }
            const struct {
                uint32_t pic_rows, pic_cols, rows, cols;
            } pc{m.pic_rows, m.pic_cols, m.rows, m.cols};
            p.dispatch(m.dev.pipeline("rife_out"), {R(older.rgb), R(newer.rgb), R(m.flow), R(m.blocks[k_blocks - 1].result), W(m.result)}, &pc, sizeof pc,
                       groups(m.pic_cols, 8), groups(m.pic_rows, 8));
            p.copy(m.result, host);
        }
    };

    Impl(Device &d, const SafeTensors &mo, uint32_t r, uint32_t c) : dev(d), model(mo), pic_rows(r), pic_cols(c) {
        if (r < 64 || c < 64 || r > 8192 || c > 8192 || (uint64_t)rows * cols / 4 > 65535ull * k_tile)   // workgroups in a row

            throw std::runtime_error("frames of " + std::to_string(c) + " x " + std::to_string(r) + " are not supported");
        for (uint32_t i = 0; i < 3; i++) encode[i] = conv("encode.cnn" + std::to_string(i));
        // 4 features for each of 2 x 2 pixels
        encode[3] = transposed("encode.cnn3", 16, [](uint32_t row) { return Place{(int)(row % 4), row / 8, row / 4 % 2}; });
        uint64_t most = 0, wide = 0;
        const uint64_t half_tokens = up(rows / 2 * (cols / 2), k_tile);
        for (const Conv &e : encode) most = std::max<uint64_t>(most, half_tokens * (e.in + k_pad));
        for (uint32_t i = 0; i < k_blocks; i++) {
            const std::string n = "blocks." + std::to_string(i) + ".";
            Block &b = blocks[i];
            b.down[0] = conv(n + "conv0.0.0");
            b.down[1] = conv(n + "conv0.1.0");
            if (b.down[0].c4 * 4 != (i ? k_inputs : k_first)) throw std::runtime_error("not a model of RIFE 4.25 or 4.26");
            for (uint32_t j = 0; j < k_layers; j++) {
                const std::string l = n + "convblock." + std::to_string(j);
                b.layers[j] = conv(l + ".conv");
                auto beta = values(model.get(l + ".beta"));
                beta.resize(up((uint32_t)beta.size(), k_tile));
                b.beta[j] = upload(beta.data(), beta.size() * 4);
            }
            // 16 values for each of 4 x 4 pixels, 13 in use: 2 x 2 pixels of the convolution, each 2 x 2 of the frame
            b.last = transposed(n + "lastconv.0", 256, [](uint32_t row) {
                const uint32_t c = row % 16, py = row / 64, px = row / 16 % 4;
                return c < 13 ? Place{(int)(c * 4 + py % 2 * 2 + px % 2), py / 2, px / 2} : Place{-1, 0, 0};
            });
            const uint64_t size = (uint64_t)rows / k_scales[i] * (cols / k_scales[i]);
            const uint64_t t2 = up((uint32_t)(size / 4), k_tile), t4 = up((uint32_t)(size / 16), k_tile);
            most = std::max({most, t2 * (b.down[0].in + k_pad), t4 * (b.down[1].in + k_pad), t4 * (b.layers[0].in + k_pad)});
            wide = std::max({wide, t2 * (b.down[0].out + k_pad), t4 * (b.down[1].out + k_pad)});
            b.result = dev.alloc(t4 * k_block_stride * 2);
        }
        wide = std::max<uint64_t>(wide, half_tokens * (64 + k_pad));
        dev.release_stage();
        const uint64_t pixels = (uint64_t)rows * cols, rgb = up(pic_rows * pic_cols * 6, 4);
        host_rgb = dev.alloc_host(rgb);
        for (Frame &f : frames) {
            f.rgb = dev.alloc(rgb);
            f.image = dev.alloc(pixels * 8);
            f.features = dev.alloc(half_tokens * k_feature_stride * 2);
        }
        input = dev.alloc(up((uint32_t)pixels, 16) * 64ull);
        unfolded = dev.alloc(most * 2);
        for (Buffer *b : {&half, &x, &y}) *b = dev.alloc(wide * 2);
        flow = dev.alloc(pixels * 16);
        result = dev.alloc(rgb);
        for (Buffer &b : host_result) b = dev.alloc_host(rgb);
        for (Frame &f : frames) {
            f.load = std::make_unique<Program>(dev);
            Recorder{*this, *f.load}.load(f);
            f.load->finish();
        }
    }
};

Interpolator::Interpolator(Device &dev, const SafeTensors &model, uint32_t rows, uint32_t cols) : impl_(std::make_unique<Impl>(dev, model, rows, cols)) {}
Interpolator::~Interpolator() = default;

void Interpolator::put(const uint16_t *rgb) {
    Impl &m = *impl_;
    memcpy(m.host_rgb.mapped, rgb, (size_t)m.pic_rows * m.pic_cols * 6);
    m.frames[m.puts++ & 1].load->run();
}

const uint16_t *Interpolator::between(float time) {
    Impl &m = *impl_;
    if (m.puts < 2) throw std::runtime_error("between: there is no second frame");
    const uint32_t older = m.puts & 1, to = m.results++ & 1;
    auto &p = m.programs[{older, to, time}];
    if (!p) {
        p = std::make_unique<Program>(m.dev);
        Impl::Recorder{m, *p}.between(m.frames[older], m.frames[older ^ 1], time, m.host_result[to]);
        p->finish();
    }
    p->run();
    return (const uint16_t *)m.host_result[to].mapped;
}

float Interpolator::value(int block, uint32_t row, uint32_t col, uint32_t c) {
    Impl &m = *impl_;
    const uint32_t unit = block < 0 ? 2 : 4, each = block < 0 ? 4 : 16, stride = block < 0 ? k_feature_stride : k_block_stride;
    const uint32_t wide = m.cols / (block < 0 ? 1 : k_scales[block]) / unit, token = row / unit * wide + col / unit,
                   at = (row % unit * unit + col % unit) * each + c;
    static std::map<int, std::vector<uint16_t>> kept;   // a test asks for all of one block after the other
    auto &v = kept[block];
    if (v.empty()) {
        const Buffer &b = block < 0 ? m.frames[m.puts & 1].features : m.blocks[block].result;
        v.resize(b.size / 2);
        m.dev.download(b, v.data(), b.size);
    }
    return fp16_to_fp32(v[(size_t)(token / 16) * 16 * stride + at / 16 * 256 + token % 16 * 16 + at % 16]);
}

}  // namespace gfx
