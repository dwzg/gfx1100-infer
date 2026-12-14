#include "video/pack.h"
#include "core/quant.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <thread>

namespace gfx {

namespace {
// body(first, end) over [0, n) on all threads
void parallel(uint64_t n, const std::function<void(uint64_t, uint64_t)> &body) {
    const uint64_t workers = std::clamp<uint64_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::thread> threads;
    for (uint64_t k = 0; k < workers; k++) threads.emplace_back([&, k] { body(n * k / workers, n * (k + 1) / workers); });
    for (auto &t : threads) t.join();
}

bool is_conv3(const SafeTensor &w) { return w.shape.size() == 5 && w.shape[2] == 3 && w.shape[3] == 3 && w.shape[4] == 3; }
}  // namespace

std::vector<uint16_t> pack_linear(const SafeTensor &w, uint64_t row0, uint64_t rows, double scale) {
    const uint64_t cols = w.shape.size() > 1 ? w.shape[1] : 0;
    if (!cols || w.elems() != w.shape[0] * cols) throw std::runtime_error("pack_linear: not a matrix");
    if (!rows) rows = w.shape[0];
    if (rows % 16 || cols % 16 || row0 + rows > w.shape[0]) throw std::runtime_error("pack_linear: the matrix has no whole tiles");
    std::vector<uint16_t> out(rows * cols);
    parallel(rows / 16, [&](uint64_t first, uint64_t end) {
        std::vector<uint16_t> line(cols);
        std::vector<float> wide(cols);
        for (uint64_t r = first * 16; r < end * 16; r++) {
            if (scale == 1) w.to_f16(line.data(), (row0 + r) * cols, cols);
            else {
                w.to_f32(wide.data(), (row0 + r) * cols, cols);
                for (uint64_t c = 0; c < cols; c++) line[c] = fp32_to_fp16((float)(wide[c] * scale));
            }
            uint16_t *tiles = out.data() + r / 16 * cols * 16 + r % 16 * 16;
            for (uint64_t c = 0; c < cols; c += 16) std::copy_n(line.data() + c, 16, tiles + c * 16);
        }
    });
    return out;
}

std::vector<float> pack_bias(const SafeTensor &b, uint64_t first, uint64_t n, double scale) {
    if (!n) n = b.elems();
    if (n % 16 || first + n > b.elems()) throw std::runtime_error("pack_bias: no whole tiles");
    std::vector<float> out(n * 16);
    for (uint64_t i = 0; i < n; i++)
        for (uint64_t line = 0; line < 16; line++) out[i / 16 * 256 + line * 16 + i % 16] = (float)(b.at(first + i) * scale);
    return out;
}

std::vector<uint16_t> pack_wino44(const SafeTensor &w, uint64_t row_tile, bool pair) {
    if (!is_conv3(w) || row_tile % 16) throw std::runtime_error("pack_wino44: not a 3x3x3 filter of whole tiles");
    const double a = std::sqrt(0.5), b = std::sqrt(2.0);
    const double g[6][3] = {{1, 0, 0}, {-1 / 1.5, -a / 1.5, -.5 / 1.5}, {-1 / 1.5, a / 1.5, -.5 / 1.5}, {1 / 6., b / 6, 2 / 6.}, {1 / 6., -b / 6, 2 / 6.},
                            {0, 0, 1}};
    const double single[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, both[4][3] = {{.5, .5, .5}, {.5, -.5, .5}, {1, 0, 0}, {0, 0, 1}};
    const uint64_t out = w.shape[0], room = (out + row_tile - 1) / row_tile * row_tile, have = w.shape[1], in = (have + 15) / 16 * 16,
                   cols = (pair ? 4 : 3) * in;
    std::vector<uint16_t> packed(36 * room * cols);
    parallel(out, [&](uint64_t first, uint64_t end) {
        for (uint64_t o = first; o < end; o++)
            for (uint64_t c = 0; c < cols; c++) {
                if (c % in >= have) continue;
                float all[27], f[9];
                w.to_f32(all, (o * have + c % in) * 27, 27);
                const double *time = pair ? both[c / in] : single[c / in];
                for (int i = 0; i < 9; i++) f[i] = (float)(time[0] * all[i] + time[1] * all[9 + i] + time[2] * all[18 + i]);
                for (uint64_t q = 0; q < 36; q++) {
                    double v = 0;
                    for (int i = 0; i < 9; i++) v += g[q / 6][i / 3] * g[q % 6][i % 3] * f[i];
                    packed[q * room * cols + (o / 16 * (cols / 16) + c / 16) * 256 + o % 16 * 16 + c % 16] = fp32_to_fp16((float)v);
                }
            }
    });
    return packed;
}

std::vector<uint16_t> pack_unfold(const SafeTensor &w) {
    if (w.shape.size() != 5 || w.shape[0] % 16 || w.shape[1] % 16 || w.shape[3] != 3 || w.shape[4] != 3)
        throw std::runtime_error("pack_unfold: not a 3x3 filter of whole tiles");
    const uint64_t out = w.shape[0], in = w.shape[1], taps = w.shape[2] * 9, cols = taps * in;
    std::vector<uint16_t> packed(out * cols);
    parallel(out, [&](uint64_t first, uint64_t end) {
        std::vector<uint16_t> g(taps);
        for (uint64_t o = first; o < end; o++)
            for (uint64_t i = 0; i < in; i++) {
                w.to_f16(g.data(), (o * in + i) * taps, taps);
                for (uint64_t k = 0; k < taps; k++) {
                    const uint64_t c = k * in + i;
                    packed[(o / 16 * (cols / 16) + c / 16) * 256 + o % 16 * 16 + c % 16] = g[k];
                }
            }
    });
    return packed;
}

std::vector<uint16_t> pack_conv33(const SafeTensor &w) {
    if (w.shape.size() != 4 || w.shape[0] % 16 || w.shape[2] != 3 || w.shape[3] != 3) throw std::runtime_error("pack_conv33: not a 3x3 filter of whole tiles");
    const uint64_t out = w.shape[0], in = w.shape[1], room = (in + 3) / 4 * 4, cols = (9 * room + 15) / 16 * 16;
    std::vector<uint16_t> packed(out * cols);
    for (uint64_t o = 0; o < out; o++)
        for (uint64_t i = 0; i < in; i++) {
            uint16_t g[9];
            w.to_f16(g, (o * in + i) * 9, 9);
            for (uint64_t k = 0; k < 9; k++) {
                const uint64_t c = k * room + i;
                packed[(o / 16 * (cols / 16) + c / 16) * 256 + o % 16 * 16 + c % 16] = g[k];
            }
        }
    return packed;
}

}  // namespace gfx
