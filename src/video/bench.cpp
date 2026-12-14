#include "video/bench.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

#include "core/quant.h"
#include "vk/vk.h"

using namespace gfx;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The card's clock (MHz) and power (W) while it exists, from the kernel driver's sensors.
class Sensors {
  public:
    Sensors() {
        uint64_t most = 0;   // the card with the most memory
        for (const auto &card : std::filesystem::directory_iterator("/sys/class/drm")) {
            const uint64_t size = read(card.path() / "device/mem_info_vram_total");
            if (size <= most) continue;
            for (const auto &h : std::filesystem::directory_iterator(card.path() / "device/hwmon")) dir_ = h.path(), most = size;
        }
        thread_ = std::thread([this] {
            while (!stop_) {
                const uint64_t f = read(dir_ / "freq1_input"), p = read(dir_ / "power1_average");
                if (on_ && f) clock_.push_back(f / 1e6), power_.push_back(p / 1e6);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }
    ~Sensors() { stop_ = true, thread_.join(); }
    void start() { clock_.clear(), power_.clear(), on_ = true; }
    void stop() {
        on_ = false;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    double clock() { return mean(clock_); }
    double power() { return mean(power_); }

  private:
    static uint64_t read(const std::filesystem::path &p) {
        uint64_t v = 0;
        std::ifstream(p) >> v;
        return v;
    }
    static double mean(const std::vector<double> &v) {
        double s = 0;
        for (double x : v) s += x;
        return v.empty() ? 0 : s / v.size();
    }
    std::filesystem::path dir_;
    std::vector<double> clock_, power_;
    std::atomic<bool> on_{false}, stop_{false};
    std::thread thread_;
};

// Runs p for two seconds to warm up and then four; `macs` multiply-adds each.
void measure(Sensors &s, Program &p, const std::string &name, double macs) {
    for (double t = now(); now() - t < 2;) p.run();
    s.start();
    const double t = now();
    int n = 0;
    while (now() - t < 4) p.run(), n++;
    const double rate = macs * n / (now() - t);
    s.stop();
    // 96 compute units of two SIMDs of 32 lanes
    printf("%-48s %5.1f x 10^12 multiply-adds/s   %4.0f MHz %4.0f W   %5.1f per SIMD and clock, %4.2f TMAC/s per W\n", name.c_str(), rate / 1e12, s.clock(),
           s.power(), rate / (192 * s.clock() * 1e6), rate / 1e12 / s.power());
    fflush(stdout);
}

}  // namespace

int bench_matrix() {
    Device dev;
    Sensors sensors;
    printf("%s\n", dev.caps().name.c_str());
    std::vector<uint16_t> v(1 << 19);
    std::mt19937 rnd(7);
    std::normal_distribution<float> normal;
    for (auto &e : v) e = fp32_to_fp16(normal(rnd));
    const auto filled = [&](uint64_t bytes) {
        Buffer b = dev.alloc((bytes + v.size() * 2 - 1) / (v.size() * 2) * v.size() * 2);
        for (uint64_t o = 0; o < b.size; o += v.size() * 2) dev.upload(b.sub(o, v.size() * 2), v.data(), v.size() * 2);
        return b;
    };
    // nothing a kernel does can be faster than this
    Buffer small = filled(1 << 20), sums = dev.alloc(64 << 20);
    for (const char *k : {"f16", "f16h", "bf16", "i8"}) {
        const std::string name = std::string("vid_peak_") + k;
        if (std::ranges::none_of(all_shaders(), [&](const ShaderBlob &b) { return b.name == name; })) {
            printf("instruction alone, %s: not built, the shader compiler does not know the type\n", k);
            continue;
        }
        const uint32_t iters = 4096, waves = 1536;
        Program p(dev);
        p.dispatch(dev.pipeline(name, {}, 32), {R(small), W(sums)}, &iters, 4, waves);
        p.finish();
        measure(sensors, p, std::string("instruction alone, ") + k, double(waves) * iters * 16 * 4096);
    }
    // the kernels: one product of SeedVR2's transformer, and 36 as a Winograd convolution of its decoder has them
    struct Shape {
        uint32_t batch, rows, cols, tokens;
    };
    Buffer w = filled(12288ull * 3072 * 2), x = filled(8320ull * (12288 + 64) * 2), y = dev.alloc(8320ull * (12800 + 64) * 2);
    for (const Shape &s :
         {Shape{1, 12288, 3072, 8320}, Shape{1, 3072, 12288, 8320}, Shape{36, 512, 1536, 640}, Shape{36, 256, 768, 1280}, Shape{36, 128, 384, 2240}})
        for (const char *k : {"vid_linear", "vid_linear_tiled", "vid_linear_tiled_5x4"}) {
            const uint32_t nt = strstr(k, "5x4") ? 80 : 64, groups = s.rows / 64, band = s.batch == 1 && strstr(k, "5x4") ? 24 : 0,
                           repeat = s.batch == 1 ? 1 : 8;
            const struct {
                uint32_t col_tiles, xs, ys, flags, wz, xz, yz;
            } pc{s.cols / 16, s.cols + 64, s.rows + 64, 0, s.rows * s.cols, s.tokens * (s.cols + 64), s.tokens * (s.rows + 64)};
            Program p(dev);
            for (uint32_t i = 0; i < repeat; i++)
                p.dispatch(dev.pipeline(k, {band}, 32), {R(w), R(x), W(y), R(small)}, &pc, sizeof pc, band ? band : groups, s.tokens / nt,
                           band ? groups / band : s.batch);
            p.finish();
            measure(sensors, p,
                    std::string(k) + "  " + std::to_string(s.batch) + " x " + std::to_string(s.rows) + " x " + std::to_string(s.cols) + " x " +
                        std::to_string(s.tokens),
                    double(repeat) * s.batch * s.rows * s.cols * (s.tokens / nt * nt));
        }
    // two frames of such a convolution at once; counted as the products of one frame after the other
    for (const Shape &s : {Shape{36, 512, 512, 384}, Shape{36, 256, 256, 704}, Shape{36, 128, 128, 1280}}) {
        const uint32_t xs = 4 * s.cols + 64, ys = s.rows + 64, repeat = 8;
        const struct {
            uint32_t col_tiles, xs, ys, wz, xz, yz;
        } pc{s.cols / 16, xs, ys, s.rows * 4 * s.cols, s.tokens * xs, s.tokens * ys};
        Program p(dev);
        for (uint32_t i = 0; i < repeat; i++)
            p.dispatch(dev.pipeline("vid_pair", {}, 32), {R(w), R(x), W(y)}, &pc, sizeof pc, s.rows / 64, s.tokens / 32, s.batch);
        p.finish();
        measure(sensors, p,
                "vid_pair  " + std::to_string(s.batch) + " x " + std::to_string(s.rows) + " x 2 x 3 x " + std::to_string(s.cols) + " x " +
                    std::to_string(s.tokens),
                double(repeat) * s.batch * s.rows * 6 * s.cols * s.tokens);
    }
    return 0;
}
