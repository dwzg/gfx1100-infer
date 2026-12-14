// gfxv: video super-resolution on the engine's Vulkan layer. So far SeedVR2's autoencoder.
#include "core/quant.h"
#include "core/safetensors.h"
#include "video/bench.h"
#include "video/interpolate.h"
#include "video/keyframes.h"
#include "video/pack.h"
#include "video/relay.h"
#include "video/vae.h"
#include "vk/vk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <sstream>
#include <map>
#include <random>

using namespace gfx;

namespace {

double time_program(Program &p) {
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    auto t0 = clock::now();
    while (since(t0) < 0.3) p.run();
    t0 = clock::now();
    int n = 0;
    do {
        p.run();
        n++;
    } while (since(t0) < 0.6);
    return since(t0) / n;
}

// The matrix kernel on the model's own weights: sampled results against double precision, and its speed.
int test_linear(const char *path, uint32_t tokens) {
    SafeTensors model(path);
    Device dev;
    printf("%s, %u tokens\n", dev.caps().name.c_str(), tokens);
    bool ok = true;
    uint32_t found = 0;
    for (const char *name : {"blocks.0.attn.proj_out.vid", "blocks.0.mlp.vid.proj_in", "blocks.0.mlp.vid.proj_out",   // SeedVR2
                             "blocks.0.attn1.to_q", "blocks.0.ffn.net.0.proj", "blocks.0.ffn.net.2"}) {              // ReCaVSR
        if (!model.has(std::string(name) + ".weight")) continue;
        found++;
        const SafeTensor &w = model.get(std::string(name) + ".weight"), &b = model.get(std::string(name) + ".bias");
        const uint32_t rows = (uint32_t)w.shape[0], cols = (uint32_t)w.shape[1], pad = 64;
        const uint32_t room = (tokens + 319) / 320 * 320, room_rows = (rows + 639) / 640 * 640;
        std::vector<uint16_t> xs((size_t)room * (cols + pad));
        std::mt19937 rnd(7);
        std::normal_distribution<float> normal;
        for (auto &v : xs) v = fp32_to_fp16(normal(rnd));
        const auto wp = pack_linear(w);
        const auto bp = pack_bias(b);
        // the kernels compute whole tiles: rows past the matrix read these zeros
        Buffer bw = dev.alloc((uint64_t)room_rows * cols * 2), bb = dev.alloc(room_rows * 64ull), bx = dev.alloc(xs.size() * 2),
               by = dev.alloc((uint64_t)room * (room_rows + pad) * 2);
        dev.fill_zero(bw);
        dev.fill_zero(bb);
        dev.upload(bw, wp.data(), wp.size() * 2);
        dev.upload(bb, bp.data(), bp.size() * 4);
        dev.upload(bx, xs.data(), xs.size() * 2);
        printf("%s  %u x %u\n", name, rows, cols);
        const uint32_t xs_row = cols + pad, ys = room_rows + pad;
        // where value c of token t is, with `stride` elements per token
        const auto at = [](bool tiled, uint64_t t, uint64_t c, uint64_t stride) {
            return tiled ? t / 16 * 16 * stride + c / 16 * 256 + t % 16 * 16 + c % 16 : t * stride + c;
        };
        const struct {
            const char *name;
            bool tiled_x, tiled_y;
            uint32_t tokens, band;   // of a group; groups of rows side by side, 0: all
        } kernels[] = {{"vid_linear", false, false, 64, 0},
                       {"vid_linear_tiled_x", true, false, 64, 0},
                       {"vid_linear_tiled", true, true, 64, 0},
                       {"vid_linear_tiled_5x4", true, true, 80, 24}};
        for (const auto &k : kernels) {
            std::vector<uint16_t> in(xs.size());
            for (uint32_t t = 0; t < tokens; t++)
                for (uint32_t c = 0; c < cols; c++) in[at(k.tiled_x, t, c, xs_row)] = xs[(size_t)t * xs_row + c];
            dev.upload(bx, in.data(), in.size() * 2);
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{cols / 16, xs_row, ys, 1, 0, 0, 0};
            const uint32_t groups = (rows + 63) / 64, band = groups % std::max(k.band, 1u) ? 0 : k.band;
            Program p(dev);
            p.dispatch(dev.pipeline(k.name, {band}, 32), {R(bw), R(bx), W(by), R(bb)}, &pc, sizeof pc, band ? band : groups, (tokens + k.tokens - 1) / k.tokens,
                       band ? groups / band : 1);
            p.finish();
            const double s = time_program(p);
            std::vector<uint16_t> y((size_t)room * ys);
            dev.download(by, y.data(), y.size() * 2);
            double worst = 0, sum = 0, ref2 = 0;
            for (int i = 0; i < 400; i++) {
                const uint32_t t = i < 4 ? tokens - 1 - i : rnd() % tokens, r = i < 4 ? rows - 1 - i : rnd() % rows;
                double want = b.at(r);
                for (uint32_t c = 0; c < cols; c++) want += (double)w.at((uint64_t)r * cols + c) * fp16_to_fp32(xs[(size_t)t * xs_row + c]);
                const double d = fp16_to_fp32(y[at(k.tiled_y, t, r, ys)]) - want;
                worst = std::max(worst, std::fabs(d));
                sum += d * d;
                ref2 += want * want;
            }
            const double rel = std::sqrt(sum / ref2);
            ok &= rel < 1e-3;
            printf("  %-22s %6.2f ms  %5.1f x 10^12 multiply-adds/s   relative error %.1e, largest %.1e\n", k.name, s * 1e3,
                   (double)tokens * rows * cols / s / 1e12, rel, worst);
        }
    }
    if (!found) throw std::runtime_error("no layer of SeedVR2 or ReCaVSR in this file");
    puts(ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

// The window attention on queries, keys and values saved from a model, against the exact result: for each
// "<name>" the tensors "<name>.q" (1 x rows x columns x heads x dimensions), ".k" and ".v" (frames x rows x
// columns x heads x dimensions), ".out" as ".q" and ".windows" (frames x 2).
int test_window(const char *path) {
    SafeTensors file(path);
    Device dev;
    printf("%s\n", dev.caps().name.c_str());
    bool ok = true;
    for (const auto &[key, q] : file.all()) {
        if (!key.ends_with(".q")) continue;
        const std::string name = key.substr(0, key.size() - 2);
        const SafeTensor &k = file.get(name + ".k"), &v = file.get(name + ".v"), &want = file.get(name + ".out"), &win = file.get(name + ".windows");
        const uint32_t rows = (uint32_t)q.shape[1], cols = (uint32_t)q.shape[2], heads = (uint32_t)q.shape[3], dims = (uint32_t)q.shape[4];
        const uint32_t planes = (uint32_t)k.shape[0], kv_heads = (uint32_t)k.shape[3], pad = 64, wide = (cols + 3) / 4, tiles = (rows + 3) / 4 * wide;
        // tokens in blocks of 4 x 4, in tiles of 16 tokens x 16 dimensions
        const auto laid_out = [&](const SafeTensor &t, uint32_t frames, uint32_t width, bool by_dim) {
            std::vector<uint16_t> out((size_t)frames * tiles * 16 * (width + pad)), in(t.elems());
            t.to_f16(in.data(), 0, in.size());
            for (uint32_t f = 0; f < frames; f++)
                for (uint32_t y = 0; y < rows; y++)
                    for (uint32_t x = 0; x < cols; x++) {
                        const size_t tile = f * tiles + y / 4 * wide + x / 4, in_tile = y % 4 * 4 + x % 4;
                        for (uint32_t c = 0; c < width; c++) {
                            const size_t at = tile * 16 * (width + pad) + c / 16 * 256;
                            out[at + (by_dim ? c % 16 * 16 + in_tile % 2 * 8 + in_tile / 2 : in_tile * 16 + c % 16)] =
                                in[(((size_t)f * rows + y) * cols + x) * width + c];
                        }
                    }
            return out;
        };
        const auto buffer = [&](const std::vector<uint16_t> &d) {
            Buffer b = dev.alloc(d.size() * 2);
            dev.upload(b, d.data(), d.size() * 2);
            return b;
        };
        const uint32_t width = heads * dims, kv_width = kv_heads * dims;
        Buffer bq = buffer(laid_out(q, 1, width, false)), bk = buffer(laid_out(k, planes, kv_width, false)), bv = buffer(laid_out(v, planes, kv_width, true)),
               bo = dev.alloc((uint64_t)tiles * 16 * (width + pad) * 2);
        struct {
            uint32_t rows, cols, planes, clamped, window[4], first[4], qs, ks, os;
            float scale;
        } pc{rows, cols, planes, dims == 128, {}, {}, width + pad, kv_width + pad, width + pad, 1 / std::sqrt((float)dims)};
        double macs = 0;
        for (uint32_t p = 0; p < planes; p++) {
            const int wh = (int)win.at(p * 2), ww = (int)win.at(p * 2 + 1);
            pc.window[p] = wh | ww << 16;
            pc.first[p] = p * tiles;
            const auto seen = [&](int size, int w) {
                double n = 0;
                for (int i = 0; i < size; i++) n += pc.clamped ? w : std::min(i - w / 2 + w, size) - std::max(i - w / 2, 0);
                return n;
            };
            macs += seen((int)rows, wh) * seen((int)cols, ww) * width * 2;
        }
        printf("%s: %u x %u tokens, %u heads x %u, %u frames of keys, %.1f x 10^9 multiply-adds\n", name.c_str(), rows, cols, heads, dims, planes, macs / 1e9);
        {
            const uint32_t nh = dims == 128 ? 1 : 2;
            const std::string kernel = "vid_window_" + std::to_string(dims) + "x" + std::to_string(nh);
            dev.fill_zero(bo);
            Program p(dev);
            p.dispatch(dev.pipeline(kernel, {}, 32), {R(bq), R(bk), R(bv), W(bo)}, &pc, sizeof pc, tiles, heads / nh);
            p.finish();
            const double s = time_program(p);
            std::vector<uint16_t> got(bo.size / 2);
            dev.download(bo, got.data(), bo.size);
            double diff = 0, sum = 0, worst = 0;
            for (uint32_t y = 0; y < rows; y++)
                for (uint32_t x = 0; x < cols; x++)
                    for (uint32_t c = 0; c < width; c++) {
                        const size_t tile = y / 4 * wide + x / 4, in_tile = y % 4 * 4 + x % 4;
                        const double w = want.at(((uint64_t)y * cols + x) * width + c),
                                     d = fp16_to_fp32(got[tile * 16 * (width + pad) + c / 16 * 256 + in_tile * 16 + c % 16]) - w;
                        diff += d * d, sum += w * w, worst = std::max(worst, std::isfinite(d) ? std::fabs(d) : HUGE_VAL);
                    }
            const double rel = std::sqrt(diff / sum);
            ok &= rel < 1e-3;
            printf("  %-18s %6.2f ms  %5.1f x 10^12 multiply-adds/s   relative error %.1e, largest %.1e\n", kernel.c_str(), s * 1e3, macs / s / 1e12, rel,
                   worst);
        }
    }
    puts(ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

void print_profile(const Device &dev) {
    double total = 0;
    for (const auto &e : dev.profile()) total += e.seconds;
    std::map<std::string, Device::ProfileEntry> kernels;
    for (const auto &e : dev.profile()) {
        auto &k = kernels[e.name.substr(e.name.rfind(' ') + 1)];
        k.count += e.count;
        k.seconds += e.seconds;
    }
    for (const auto &[name, k] : kernels)
        fprintf(stderr, "%8.1f ms %5.1f%% %7llu x %s\n", k.seconds * 1e3, 100 * k.seconds / total, (unsigned long long)k.count, name.c_str());
    fprintf(stderr, "\n");
    int n = 0;
    for (const auto &e : dev.profile())
        if (n++ < 40) fprintf(stderr, "%8.1f ms %5.1f%% %7llu x %s\n", e.seconds * 1e3, 100 * e.seconds / total, (unsigned long long)e.count, e.name.c_str());
}

// The layers of the autoencoder against what PyTorch computed in single precision. The reference has every
// layer's output under its name, frames x rows x columns x channels, beside "pixels", "latent" and "frames".
class LayerCheck {
  public:
    LayerCheck(Device &dev, const SafeTensors &ref) : dev_(dev), ref_(ref) {}
    void stage(const std::vector<VaeTap> &taps, int stage, bool first) {
        for (const VaeTap &t : taps) {
            if (t.stage != stage) continue;
            const uint64_t n = (first ? 1 : t.frames) * t.elems;
            Error &e = errors_[t.layer], now;
            std::vector<uint16_t> got(n);
            dev_.download(t.buf.sub(0, n * 2), got.data(), n * 2);
            std::vector<float> exact(n);
            ref_.get(t.layer).to_f32(exact.data(), e.seen, n);
            for (uint64_t i = 0; i < n; i++) now.add((double)fp16_to_fp32(got[i]) - exact[i], exact[i]);
            if (first) e.first = now.relative();
            e.seen += n;
            e.diff += now.diff;
            e.sum += now.sum;
            e.worst = std::max(e.worst, now.worst);
        }
    }
    bool report(const std::vector<VaeTap> &taps) {
        bool ok = true;
        printf("%-40s %10s %10s %10s\n", "relative error", "frame 0", "all", "largest");
        for (const VaeTap &t : taps) {
            const Error &e = errors_[t.layer];
            ok &= e.relative() < 1e-2 && e.seen == ref_.get(t.layer).elems();
            printf("%-40s %10.1e %10.1e %10.1e\n", t.layer.c_str(), e.first, e.relative(), e.worst);
        }
        return ok;
    }

  private:
    struct Error {
        double diff = 0, sum = 0, worst = 0, first = 0;
        uint64_t seen = 0;
        void add(double d, double exact) {
            diff += d * d;
            sum += exact * exact;
            worst = std::max(worst, std::isfinite(d) ? std::fabs(d) : HUGE_VAL);
        }
        double relative() const { return std::sqrt(diff / sum); }
    };
    Device &dev_;
    const SafeTensors &ref_;
    std::map<std::string, Error> errors_;
};

int test_decode(const char *path, const char *reference) {
    SafeTensors model(path), ref(reference);
    const SafeTensor &z = ref.get("latent"), &want = ref.get("frames");
    Device dev;
    VaeDecoder vae(dev, model, (uint32_t)z.shape[1], (uint32_t)z.shape[2], true);
    LayerCheck layers(dev, ref);
    vae.after_stage = [&](int stage, bool first) { layers.stage(vae.taps(), stage, first); };
    const uint64_t pixels = want.shape[1] * want.shape[2];
    uint64_t frames = 0;
    double diff = 0, worst = 0;
    std::vector<uint16_t> latent(z.elems() / z.shape[0]);
    for (uint64_t i = 0; i < z.shape[0]; i++) {
        z.to_f16(latent.data(), i * latent.size(), latent.size());
        vae.decode(latent.data(), [&](const uint16_t *got) {
            std::vector<float> exact(pixels * 3);
            want.to_f32(exact.data(), frames++ * exact.size(), exact.size());
            for (uint64_t k = 0; k < exact.size(); k++) {
                const double d = (double)fp16_to_fp32(got[k / 3 * 4 + k % 3]) - exact[k];
                diff += d * d;
                worst = std::max(worst, std::isfinite(d) ? std::fabs(d) : HUGE_VAL);
            }
        });
    }
    const double db = 10 * std::log10(4 * (double)(frames * pixels * 3) / diff);
    const bool ok = layers.report(vae.taps()) && frames == want.shape[0] && db > 55;
    printf("%llu frames: %.1f dB, largest difference %.2f of 255\n", (unsigned long long)frames, db, worst * 127.5);
    puts(ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

int test_encode(const char *path, const char *reference) {
    SafeTensors model(path), ref(reference);
    const SafeTensor &x = ref.get("pixels"), &z = ref.get("latent");
    Device dev;
    VaeEncoder vae(dev, model, (uint32_t)z.shape[1], (uint32_t)z.shape[2], true);
    LayerCheck layers(dev, ref);
    vae.after_stage = [&](int stage, bool first) { layers.stage(vae.taps(), stage, first); };
    const uint64_t pixels = x.shape[1] * x.shape[2], n = z.elems() / z.shape[0];
    std::vector<uint16_t> rgb(pixels * 3), rgbx(pixels * 4);
    uint64_t latents = 0;
    double diff = 0, sum = 0;
    for (uint64_t i = 0; i < x.shape[0]; i++) {
        x.to_f16(rgb.data(), i * rgb.size(), rgb.size());
        for (uint64_t k = 0; k < rgb.size(); k++) rgbx[k / 3 * 4 + k % 3] = rgb[k];
        const uint16_t *got = vae.encode(rgbx.data());
        if (!got) continue;
        std::vector<float> exact(n);
        z.to_f32(exact.data(), latents++ * n, n);
        for (uint64_t k = 0; k < n; k++) {
            const double d = (double)fp16_to_fp32(got[k / 16 * 32 + k % 16]) - exact[k];
            diff += d * d;
            sum += (double)exact[k] * exact[k];
        }
    }
    const double rel = std::sqrt(diff / sum);
    const bool ok = layers.report(vae.taps()) && latents == z.shape[0] && rel < 5e-3;
    printf("%llu latents: relative error %.1e\n", (unsigned long long)latents, rel);
    puts(ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

// RelayVSR's decoder against PyTorch in single precision: "input" and "frames" (frames x rows x columns x 3, 0 to
// 1), "latent" (key frames x rows x columns x 48) and the output of every layer, tokens x 512 per run of it.
int test_relay(const char *path, const char *reference) {
    SafeTensors model(path), ref(reference);
    const SafeTensor &in = ref.get("input"), &want = ref.get("frames"), &z = ref.get("latent");
    const uint32_t n = (uint32_t)in.shape[0], rows = (uint32_t)in.shape[1], cols = (uint32_t)in.shape[2], factor = (uint32_t)(want.shape[1] / rows);
    Device dev;
    RelayDecoder net(dev, model, rows, cols, factor, false, true);
    const uint32_t high = net.latent_rows(), wide = net.latent_cols();
    if (z.shape[1] != high || z.shape[2] != wide) throw std::runtime_error("the latent does not fit the picture");
    std::map<std::string, std::pair<double, double>> errors;
    uint64_t runs[2] = {};
    const auto check = [&](bool condition) {
        const uint64_t run = runs[condition]++;
        for (const auto &t : net.taps()) {
            if (t.condition != condition) continue;
            std::vector<uint16_t> got(t.buf.size / 2);
            dev.download(t.buf, got.data(), t.buf.size);
            std::vector<float> exact((size_t)high * wide * 512);
            ref.get(t.layer).to_f32(exact.data(), run * exact.size(), exact.size());
            std::vector<float> embedding(512);
            if (t.layer == "encoder") model.get("video_type_embedding").to_f32(embedding.data(), 0, 512);   // already added
            auto &[diff, sum] = errors[t.layer];
            for (size_t i = 0; i < exact.size(); i++) {
                const uint32_t token = (uint32_t)(i / 512), c = i % 512;
                const double e = exact[i] + embedding[c], d = fp16_to_fp32(got[net.tap_index(token / wide, token % wide, c)]) - e;
                diff += d * d, sum += e * e;
            }
        }
    };
    const auto key = [&](uint64_t i) {
        std::vector<float> l((size_t)high * wide * 48);
        z.to_f32(l.data(), i * l.size(), l.size());
        net.keyframe(l.data());
        check(true);
    };
    double diff = 0, worst = 0;
    key(0);
    for (uint32_t first = 0, k = 1; first + 1 < n; first += k_relay_interval, k++) {
        key(k);
        for (uint32_t f = first; f <= std::min(first + k_relay_interval, n - 1); f++) {
            std::vector<float> a((size_t)rows * cols * 3), b(a.size() * factor * factor);
            std::vector<uint16_t> rgb(a.size());
            in.to_f32(a.data(), f * a.size(), a.size());
            for (size_t i = 0; i < a.size(); i++) rgb[i] = (uint16_t)std::lround(a[i] * 65535);
            const uint16_t *got = net.frame(rgb.data(), f == first);
            check(false);
            if (first && f == first) continue;
            want.to_f32(b.data(), f * b.size(), b.size());
            for (size_t i = 0; i < b.size(); i++) {
                const double d = got[i] / 65535.0 - b[i];
                diff += d * d, worst = std::max(worst, std::fabs(d));
            }
        }
    }
    bool ok = true;
    for (const auto &[layer, e] : errors) {
        const double rel = std::sqrt(e.first / e.second);
        ok &= rel < 1e-2;
        printf("%-14s %8.1e\n", layer.c_str(), rel);
    }
    const double db = -10 * std::log10(diff / (double)want.elems());
    ok &= db > 55;
    printf("%u frames times %u: %.1f dB, largest difference %.2f of 255\n%s\n", n, factor, db, worst * 255, ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

// RelayVSR's large model against PyTorch in single precision: "input" (frames x rows x columns x 3, 0 to 1), "noise" and
// "latent" (key frames x rows x columns x 48), and after some layers all key frames' tokens x 3072.
int test_keyframes(const char *path, const char *reference) {
    SafeTensors model(path), ref(reference);
    const SafeTensor &in = ref.get("input"), &z = ref.get("latent"), &start = ref.get("noise");
    const uint32_t n = (uint32_t)in.shape[0], rows = (uint32_t)in.shape[1], cols = (uint32_t)in.shape[2], keys = (uint32_t)z.shape[0];
    const uint32_t factor = model.get("lq_proj.conv1.weight").shape[1] == 768 ? 4 : 2;
    const auto t0 = std::chrono::steady_clock::now();
    Device dev;
    RelayKeyframes net(dev, model, rows, cols, factor);
    printf("ready after %.1f s, %.1f GiB on the card\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
           (double)dev.allocated_bytes() / (1 << 30));
    if (z.shape[1] != net.latent_rows() || z.shape[2] != net.latent_cols()) throw std::runtime_error("the latent does not fit the picture");
    const uint32_t high = net.latent_rows() / 2, wide = net.latent_cols() / 2;
    std::vector<std::vector<uint16_t>> rgb(keys);
    std::vector<const uint16_t *> frames;
    for (uint32_t k = 0; k < keys; k++) {
        std::vector<float> a((size_t)rows * cols * 3);
        in.to_f32(a.data(), std::min(k * k_relay_interval, n - 1) * a.size(), a.size());
        for (float v : a) rgb[k].push_back((uint16_t)std::lround(v * 65535));
        frames.push_back(rgb[k].data());
    }
    bool ok = true;
    double diff = 0, sum = 0;
    net.after_layer = [&](const std::string &layer, uint32_t frame, const Buffer &x) {
        if (!ref.has(layer)) return;
        std::vector<uint16_t> got(x.size / 2);
        dev.download(x, got.data(), x.size);
        std::vector<float> exact((size_t)high * wide * 3072);
        ref.get(layer).to_f32(exact.data(), frame * exact.size(), exact.size());
        if (!frame) diff = sum = 0;
        for (size_t i = 0; i < exact.size(); i++) {
            const uint32_t token = (uint32_t)(i / 3072);
            const double d = fp16_to_fp32(got[net.tap_index(token / wide, token % wide, i % 3072)]) - exact[i];
            diff += d * d, sum += (double)exact[i] * exact[i];
        }
        if (frame + 1 == keys) printf("%-10s %8.1e\n", layer.c_str(), std::sqrt(diff / sum));
    };
    std::vector<float> noise(start.elems()), want(z.elems());
    start.to_f32(noise.data(), 0, noise.size());
    z.to_f32(want.data(), 0, want.size());
    const auto got = net.latents(frames, 0, noise.data());
    double d2 = 0, s2 = 0;
    for (size_t i = 0; i < want.size(); i++) d2 += std::pow(got[i] - want[i], 2), s2 += (double)want[i] * want[i];
    ok &= std::sqrt(d2 / s2) < 2e-2;
    printf("latents    %8.1e\n%s\n", std::sqrt(d2 / s2), ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

// RIFE against PyTorch in single precision: "input", pairs of frames x rows x columns x 3 from 0 to 1; "frames", for each
// pair those at 0.5 and 0.2; for the first of all "features" and "block.0" to "block.4", rows x columns x channels.
int test_interpolate(const char *path, const char *reference) {
    SafeTensors model(path), ref(reference);
    const SafeTensor &in = ref.get("input"), &want = ref.get("frames");
    const uint32_t rows = (uint32_t)in.shape[1], cols = (uint32_t)in.shape[2];
    Device dev;
    Interpolator net(dev, model, rows, cols);
    const size_t values = (size_t)rows * cols * 3;
    std::vector<float> a(values);
    std::vector<uint16_t> rgb(values);
    bool ok = true;
    for (uint32_t f = 0; f < want.shape[0]; f++) {
        if (f % 2 == 0)
            for (uint32_t k = 0; k < 2; k++) {
                in.to_f32(a.data(), (f + k) * values, values);
                for (size_t i = 0; i < values; i++) rgb[i] = (uint16_t)std::lround(a[i] * 65535);
                net.put(rgb.data());
            }
        const uint16_t *got = net.between(f % 2 ? .2f : .5f);
        if (!f)
            for (int b = -1; b < 5; b++) {
                const std::string name = b < 0 ? "features" : "block." + std::to_string(b);
                const SafeTensor &t = ref.get(name);
                double diff = 0, sum = 0;
                for (uint64_t i = 0; i < t.elems(); i++) {
                    const uint64_t c = t.shape[2], pixel = i / c;
                    const double e = t.at(i), d = net.value(b, (uint32_t)(pixel / t.shape[1]), (uint32_t)(pixel % t.shape[1]), (uint32_t)(i % c)) - e;
                    diff += d * d, sum += e * e;
                }
                printf("%-9s %8.1e\n", name.c_str(), std::sqrt(diff / sum));
                ok &= std::sqrt(diff / sum) < 2e-2;
            }
        want.to_f32(a.data(), f * values, values);
        double diff = 0, worst = 0;
        for (size_t i = 0; i < values; i++) {
            const double d = got[i] / 65535.0 - a[i];
            diff += d * d, worst = std::max(worst, std::fabs(d));
        }
        const double db = -10 * std::log10(diff / (double)values + 1e-20);
        printf("pair %u at %.1f: %.1f dB, largest difference %.2f of 255\n", f / 2, f % 2 ? .2 : .5, db, worst * 255);
        ok &= db > 50;
    }
    puts(ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}

// What `gfxv interpolate` writes, a line per frame: "a b t", the frame at t, 0 to below 1, from frame a of the input to
// frame b. With t = 0 it is a itself.
struct Between {
    uint64_t a, b;
    float t;
};

std::vector<Between> schedule(const char *path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error(std::string("cannot read ") + path);
    std::vector<Between> all;
    uint64_t in_use[2] = {0, 0};   // frames are read once and only two are kept: nothing before them, or between them
    for (std::string line; std::getline(file, line);) {
        std::istringstream words(line);
        Between f{};
        const bool read = (bool)(words >> f.a >> f.b >> f.t) && f.t >= 0 && f.t < 1 && (f.t == 0 || f.b > f.a);
        if (read && f.t == 0) f.b = f.a;
        const auto kept = [&](uint64_t n) { return n == in_use[0] || n >= in_use[1]; };
        if (!read || !kept(f.a) || !kept(f.b)) throw std::runtime_error(std::string(path) + ", line " + std::to_string(all.size() + 1) + ": " + line);
        if (f.a >= in_use[1] && f.a == f.b) in_use[0] = in_use[1] = f.a;
        else if (f.a != f.b) in_use[0] = f.a, in_use[1] = f.b;
        all.push_back(f);
    }
    if (all.empty()) throw std::runtime_error(std::string(path) + " is empty");
    return all;
}

// Frames of rows x columns in 16-bit RGB from stdin, those of the schedule to stdout
int interpolate(const char *path, uint32_t rows, uint32_t cols, const char *list, bool profile) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Between> frames = schedule(list);
    SafeTensors model(path);
    Device dev;
    dev.set_timeline(profile);
    Interpolator net(dev, model, rows, cols);
    const size_t values = (size_t)rows * cols * 3;
    constexpr uint64_t none = ~0ull;
    struct Held {
        uint64_t number = none;
        std::vector<uint16_t> rgb;
    } held[3];   // the two frames in use and one that may still be written
    for (Held &h : held) h.rgb.resize(values);
    std::future<bool> written;
    const uint16_t *writing = nullptr;
    const auto settle = [&] {
        if (written.valid() && !written.get()) throw std::runtime_error("write failed");
        writing = nullptr;
    };
    const auto write = [&](const uint16_t *frame) {
        settle();
        writing = frame;
        written = std::async(std::launch::async, [=] { return fwrite(frame, 2, values, stdout) == values; });
    };
    uint64_t read = 0;
    // Frame n of the input, without giving up frame `keep`
    const auto get = [&](uint64_t n, uint64_t keep) -> const uint16_t * {
        Held *to = nullptr;
        for (Held &h : held) {
            if (h.number == n) return h.rgb.data();
            const bool empty = h.number == none;
            if ((empty || h.number != keep) && h.rgb.data() != writing && (!to || empty || (to->number != none && h.number < to->number))) to = &h;
        }
        to->number = none;
        for (; read <= n; read++)
            if (fread(to->rgb.data(), 2, values, stdin) != values)
                throw std::runtime_error("the input ends after " + std::to_string(read) + " frames, frame " + std::to_string(n) + " is needed");
        to->number = n;
        return to->rgb.data();
    };
    uint64_t older = none, newer = none;   // on the card
    for (const Between &f : frames) {
        if (f.a == f.b) {
            write(get(f.a, none));
            continue;
        }
        if (older != f.a || newer != f.b) {
            const uint16_t *a = get(f.a, f.b), *b = get(f.b, f.a);
            if (newer != f.a) net.put(a);
            net.put(b);
            older = f.a, newer = f.b;
        }
        write(net.between(f.t));
    }
    settle();
    if (fflush(stdout)) throw std::runtime_error("write failed");
    while (fread(held[0].rgb.data(), 2, values, stdin) == values) read++;   // whoever writes them should not fail
    fprintf(stderr, "%zu frames from %llu in %.1f s, %.1f GiB on the card\n", frames.size(), (unsigned long long)read,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (double)dev.allocated_bytes() / (1 << 30));
    if (profile) print_profile(dev);
    return 0;
}

// RelayVSR through pipes: on stdin scenes, each the number of its frames (32 bits) and the frames, rows x columns in
// 16-bit RGB; on stdout the frames enlarged. The models stay on the card from scene to scene.
int relay(const char *large, const char *small, uint32_t rows, uint32_t cols, uint32_t factor, uint64_t seed, bool match, bool profile) {
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    auto t0 = clock::now();
    SafeTensors first(large), second(small);
    Device dev;
    dev.set_timeline(profile);
    RelayKeyframes keyframes(dev, first, rows, cols, factor);
    RelayDecoder decoder(dev, second, rows, cols, factor, match);
    const size_t values = (size_t)rows * cols * 3, out = values * factor * factor, each = (size_t)keyframes.latent_rows() * keyframes.latent_cols() * 48;
    fprintf(stderr, "ready after %.1f s, %.1f GiB on the card\n", since(t0), (double)dev.allocated_bytes() / (1 << 30));
    std::vector<uint16_t> scene;
    for (uint32_t n; fread(&n, 4, 1, stdin) == 1;) {
        if (!n || n > 100000) throw std::runtime_error("a scene of " + std::to_string(n) + " frames");
        scene.resize(n * values);
        if (fread(scene.data(), 2, scene.size(), stdin) != scene.size()) throw std::runtime_error("the input ends within a scene");
        std::vector<const uint16_t *> keys;
        for (uint32_t f = 0; f + 1 < n; f += k_relay_interval) keys.push_back(&scene[f * values]);
        keys.push_back(&scene[(n - 1) * values]);
        t0 = clock::now();
        const auto latents = keyframes.latents(keys, seed);
        const double large_time = since(t0);
        // Writing goes on while the card computes the next frame, whose memory is another.
        std::future<bool> written;
        const auto settle = [&] {
            if (written.valid() && !written.get()) throw std::runtime_error("write failed");
        };
        const auto emit = [&](uint32_t f, bool fresh) {
            const uint16_t *got = decoder.frame(&scene[f * values], fresh);
            settle();
            written = std::async(std::launch::async, [=] { return fwrite(got, 2, out, stdout) == out; });
        };
        decoder.keyframe(&latents[0]);
        for (uint32_t k = 1, f = 0; f < n; k++) {   // up to the next key frame, which also starts what follows it
            decoder.keyframe(&latents[std::min<size_t>(k, keys.size() - 1) * each]);
            const bool again = f != 0;
            if (again) decoder.frame(&scene[(f - 1) * values], true);
            for (const uint32_t end = std::min(n, k * k_relay_interval + 1), begin = f; f < end; f++) emit(f, !again && f == begin);
        }
        settle();
        if (fflush(stdout)) throw std::runtime_error("write failed");
        fprintf(stderr, "%u frames in %.1f s, %.1f of them for %zu key frames\n", n, since(t0), large_time, keys.size());
    }
    if (profile) print_profile(dev);
    return 0;
}

// Tensor "latent" (frames x rows x columns x 16) to frames x 8 rows x 8 columns x 3 half-precision values.
int decode(const char *path, const char *in, const char *out, bool profile) {
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    auto t0 = clock::now();
    SafeTensors model(path), file(in);
    const SafeTensor &z = file.get("latent");
    if (z.shape.size() != 4 || z.shape[3] != 16) throw std::runtime_error("latent: not frames x rows x columns x 16");
    Device dev;
    dev.set_timeline(profile);
    VaeDecoder vae(dev, model, (uint32_t)z.shape[1], (uint32_t)z.shape[2]);
    fprintf(stderr, "ready after %.1f s, %.1f GiB on the card\n", since(t0), (double)dev.allocated_bytes() / (1 << 30));
    FILE *f = !strcmp(out, "-") ? stdout : fopen(out, "wb");
    if (!f) throw std::runtime_error(std::string("cannot write ") + out);
    t0 = clock::now();
    double writing = 0;
    const uint64_t pixels = z.shape[1] * z.shape[2] * 64;
    std::vector<uint16_t> latent(z.elems() / z.shape[0]), rgb(pixels * 3);
    uint64_t frames = 0;
    for (uint64_t i = 0; i < z.shape[0]; i++) {
        z.to_f16(latent.data(), i * latent.size(), latent.size());
        vae.decode(latent.data(), [&](const uint16_t *got) {
            const auto t = clock::now();
            for (uint64_t k = 0; k < pixels; k++) memcpy(&rgb[k * 3], got + k * 4, 6);
            if (fwrite(rgb.data(), 2, rgb.size(), f) != rgb.size()) throw std::runtime_error("write failed");
            writing += since(t);
            frames++;
        });
    }
    if (f != stdout ? fclose(f) : fflush(f)) throw std::runtime_error("write failed");
    fprintf(stderr, "%llu frames in %.1f s, %.1f s of them writing\n", (unsigned long long)frames, since(t0), writing);
    if (profile) print_profile(dev);
    return 0;
}

// Frames of rows x columns x 3 half-precision values, about -1 to 1, to latents of rows / 8 x columns / 8 x 16.
int encode(const char *path, const char *in, uint32_t rows, uint32_t cols, const char *out, bool profile) {
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
    auto t0 = clock::now();
    if (rows % 8 || cols % 8) throw std::runtime_error("the picture's sides are not multiples of 8");
    SafeTensors model(path);
    Device dev;
    dev.set_timeline(profile);
    VaeEncoder vae(dev, model, rows / 8, cols / 8);
    fprintf(stderr, "ready after %.1f s, %.1f GiB on the card\n", since(t0), (double)dev.allocated_bytes() / (1 << 30));
    FILE *from = !strcmp(in, "-") ? stdin : fopen(in, "rb"), *to = !strcmp(out, "-") ? stdout : fopen(out, "wb");
    if (!from || !to) throw std::runtime_error(std::string("cannot open ") + (from ? out : in));
    t0 = clock::now();
    const uint64_t pixels = (uint64_t)rows * cols, n = pixels / 64 * 16;
    std::vector<uint16_t> rgb(pixels * 3), rgbx(pixels * 4), latent(n);
    uint64_t frames = 0, latents = 0;
    while (fread(rgb.data(), 2, rgb.size(), from) == rgb.size()) {
        for (uint64_t k = 0; k < pixels; k++) memcpy(&rgbx[k * 4], &rgb[k * 3], 6);
        frames++;
        const uint16_t *got = vae.encode(rgbx.data());
        if (!got) continue;
        for (uint64_t k = 0; k < pixels / 64; k++) memcpy(&latent[k * 16], got + k * 32, 32);
        if (fwrite(latent.data(), 2, n, to) != n) throw std::runtime_error("write failed");
        latents++;
    }
    if (to != stdout ? fclose(to) : fflush(to)) throw std::runtime_error("write failed");
    if (from != stdin) fclose(from);
    if (!frames || frames != latents * 4 - 3) throw std::runtime_error(std::to_string(frames) + " frames: not one and a multiple of four");
    fprintf(stderr, "%llu frames in %.1f s\n", (unsigned long long)frames, since(t0));
    if (profile) print_profile(dev);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc >= 3 && !strcmp(argv[1], "test-linear")) return test_linear(argv[2], argc > 3 ? (uint32_t)std::stoul(argv[3]) : 4080);
        if (argc == 3 && !strcmp(argv[1], "test-window")) return test_window(argv[2]);
        if ((argc == 6 || (argc == 7 && !strcmp(argv[6], "--profile"))) && !strcmp(argv[1], "interpolate"))
            return interpolate(argv[2], (uint32_t)std::stoul(argv[3]), (uint32_t)std::stoul(argv[4]), argv[5], argc == 7);
        if (argc >= 7 && !strcmp(argv[1], "relay")) {
            bool match = false, profile = false;
            uint64_t seed = 42;
            for (int i = 7; i < argc; i++) {
                if (!strcmp(argv[i], "--match")) match = true;
                else if (!strcmp(argv[i], "--profile")) profile = true;
                else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::stoull(argv[++i]);
                else throw std::runtime_error(std::string("unknown option ") + argv[i]);
            }
            return relay(argv[2], argv[3], (uint32_t)std::stoul(argv[4]), (uint32_t)std::stoul(argv[5]), (uint32_t)std::stoul(argv[6]), seed, match, profile);
        }
        if (argc == 4 && !strcmp(argv[1], "test-interpolate")) return test_interpolate(argv[2], argv[3]);
        if (argc == 4 && !strcmp(argv[1], "test-keyframes")) return test_keyframes(argv[2], argv[3]);
        if (argc == 4 && !strcmp(argv[1], "test-relay")) return test_relay(argv[2], argv[3]);
        if (argc == 2 && !strcmp(argv[1], "bench")) return bench_matrix();
        if (argc == 4 && !strcmp(argv[1], "test-decode")) return test_decode(argv[2], argv[3]);
        if (argc == 4 && !strcmp(argv[1], "test-encode")) return test_encode(argv[2], argv[3]);
        if (argc >= 7 && !strcmp(argv[1], "encode"))
            return encode(argv[2], argv[3], (uint32_t)std::stoul(argv[4]), (uint32_t)std::stoul(argv[5]), argv[6], argc > 7 && !strcmp(argv[7], "--profile"));
        if (argc >= 5 && !strcmp(argv[1], "decode")) return decode(argv[2], argv[3], argv[4], argc > 5 && !strcmp(argv[5], "--profile"));
        fprintf(stderr, "usage: gfxv encode <vae.safetensors> <frames.rgb16f | -> <rows> <columns> <latents.f16 | -> [--profile]\n"
                        "       gfxv decode <vae.safetensors> <latent.safetensors> <frames.rgb16f | -> [--profile]\n"
                        "       gfxv relay  <large.safetensors> <small.safetensors> <rows> <columns> <2 | 4> [--match] [--seed N] [--profile]\n"
                        "               stdin: scenes, each its number of frames (32 bits) and the frames in rgb48; stdout: the frames enlarged\n"
                        "       gfxv interpolate <rife.safetensors> <rows> <columns> <schedule> [--profile]\n"
                        "               stdin: frames in rgb48; stdout: a frame for each line \"a b t\" of the schedule, at t (0 to below 1)\n"
                        "               from frame a to frame b, counted from 0 and never going back; t = 0: frame a as it is\n"
                        "       gfxv test-interpolate <rife.safetensors> <reference.safetensors>\n"
                        "       gfxv test-keyframes <large.safetensors> <reference.safetensors>\n"
                        "       gfxv test-relay <decoder.safetensors> <reference.safetensors>\n"
                        "       gfxv test-encode | test-decode <vae.safetensors> <reference.safetensors>\n"
                        "       gfxv test-linear <transformer.safetensors> [tokens]\n"
                        "       gfxv test-window <attention.safetensors>\n"
                        "       gfxv bench    the matrix instruction's ceiling and how close the matrix kernels come to it\n"
                        "vae.safetensors: seedvr2_ema_vae_fp16.safetensors\n");
        return 2;
    } catch (const std::exception &e) {
        fprintf(stderr, "gfxv: %s\n", e.what());
        return 1;
    }
}
