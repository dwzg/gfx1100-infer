#include "cpu_experts.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace gfx {

namespace {
// Rows per item: of `up` (many rows of few columns) and of `down` (few rows of many columns).
constexpr uint32_t k_up_rows = 256, k_dn_rows = 64;

inline void relax() {
#ifdef __AVX2__
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// 2^(e - 127), halved for the doubled codes below (matvec_formats.glsl, e8m0_half)
inline float e8m0_half(uint32_t e) {
    const uint32_t b = e < 2 ? (0x00400000u >> (1 - e)) : ((e - 1) << 23);
    float f;
    memcpy(&f, &b, 4);
    return f;
}
}  // namespace

// The packed super-block of 64 columns: word 0 the two blocks' E8M0 scales (bytes 0 and 1),
// words 1..4 block 0, 5..8 block 1; in each, byte i of word k holds columns 4k + i (low nibble)
// and 4k + i + 16 (high nibble), E2M1 codes with the sign in bit 3. A lane of a vector is a row.
void mxfp4_rows(const uint32_t *w, uint32_t stride, uint32_t n_sb, uint32_t r0, uint32_t nr, const float *x, float *y) {
#ifdef __AVX2__
    alignas(32) float tot[256], acc[256];
    const uint32_t ng = nr / 8;
    for (uint32_t g = 0; g < ng; g++) _mm256_store_ps(tot + 8 * g, _mm256_setzero_ps());
    const __m256 lut = _mm256_setr_ps(0, 1, 2, 3, 4, 6, 8, 12);
    const __m256i sgn = _mm256_set1_epi32((int)0x80000000u), one = _mm256_set1_epi32(1), m8 = _mm256_set1_epi32(255);
    for (uint32_t s = 0; s < n_sb; s++) {
        const uint32_t *P = w + (size_t)s * 9 * stride + r0;
        for (uint32_t blk = 0; blk < 2; blk++) {
            for (uint32_t g = 0; g < ng; g++) _mm256_store_ps(acc + 8 * g, _mm256_setzero_ps());
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t *pl = P + (size_t)(1 + 4 * blk + k) * stride;
                const float *xc = x + 64 * s + 32 * blk + 4 * k;
                const __m256 xl0 = _mm256_broadcast_ss(xc + 0), xl1 = _mm256_broadcast_ss(xc + 1), xl2 = _mm256_broadcast_ss(xc + 2),
                             xl3 = _mm256_broadcast_ss(xc + 3);
                const __m256 xh0 = _mm256_broadcast_ss(xc + 16), xh1 = _mm256_broadcast_ss(xc + 17), xh2 = _mm256_broadcast_ss(xc + 18),
                             xh3 = _mm256_broadcast_ss(xc + 19);
                for (uint32_t g = 0; g < ng; g++) {
                    const __m256i v = _mm256_loadu_si256((const __m256i *)(pl + 8 * g));
                    __m256 a = _mm256_load_ps(acc + 8 * g);
                    // the code's magnitude from the low three bits (the permute reads no others), its sign from bit 3
#define GFX_NIB(sh, xv)                                                                                                                                        \
    {                                                                                                                                                          \
        __m256 val = _mm256_permutevar8x32_ps(lut, _mm256_srli_epi32(v, sh));                                                                                  \
        val = _mm256_xor_ps(val, _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(v, 28 - (sh)), sgn)));                                                 \
        a = _mm256_fmadd_ps(val, xv, a);                                                                                                                       \
    }
                    GFX_NIB(0, xl0)
                    GFX_NIB(4, xh0)
                    GFX_NIB(8, xl1)
                    GFX_NIB(12, xh1)
                    GFX_NIB(16, xl2)
                    GFX_NIB(20, xh2)
                    GFX_NIB(24, xl3)
                    GFX_NIB(28, xh3)
#undef GFX_NIB
                    _mm256_store_ps(acc + 8 * g, a);
                }
            }
            for (uint32_t g = 0; g < ng; g++) {
                const __m256i e = _mm256_and_si256(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)(P + 8 * g)), 8 * blk), m8);
                const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e, one), 23);
                const __m256i den = _mm256_srlv_epi32(_mm256_set1_epi32(0x00400000), _mm256_sub_epi32(one, _mm256_min_epu32(e, one)));
                const __m256 f = _mm256_castsi256_ps(_mm256_blendv_epi8(norm, den, _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e)));
                _mm256_store_ps(tot + 8 * g, _mm256_fmadd_ps(_mm256_load_ps(acc + 8 * g), f, _mm256_load_ps(tot + 8 * g)));
            }
        }
    }
    memcpy(y, tot, nr * 4);
#else
    static const float lut[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (uint32_t r = r0; r < r0 + nr; r++) {
        float t = 0;
        for (uint32_t s = 0; s < n_sb; s++)
            for (uint32_t blk = 0; blk < 2; blk++) {
                const float f = e8m0_half((w[(size_t)s * 9 * stride + r] >> (8 * blk)) & 255);
                float a = 0;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t v = w[((size_t)s * 9 + 1 + 4 * blk + k) * stride + r];
                    for (uint32_t i = 0; i < 4; i++) {
                        const uint32_t lo = (v >> (8 * i)) & 15, hi = (v >> (8 * i + 4)) & 15, c = 64 * s + 32 * blk + 4 * k + i;
                        a += (lo & 8 ? -lut[lo & 7] : lut[lo & 7]) * x[c] + (hi & 8 ? -lut[hi & 7] : lut[hi & 7]) * x[c + 16];
                    }
                }
                t += a * f;
            }
        y[r - r0] = t;
    }
#endif
}

CpuExperts::CpuExperts(int threads) {
    for (int i = 1; i < threads; i++) workers_.emplace_back([this] { loop(); });
}

CpuExperts::~CpuExperts() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto &t : workers_) t.join();
}

void CpuExperts::start(const Shape &shape, const float *x, const Slot *slots, int n) {
    if (shape.n_in % 64 || shape.ff % 64 || shape.n_out % 8) throw std::runtime_error("CpuExperts: unsupported shape");
    sh_ = shape;
    x_ = x;
    slots_.assign(slots, slots + n);
    if (h_.size() < (size_t)n * shape.ff) h_.resize((size_t)n * shape.ff);
    up_chunks_ = (shape.ff + k_up_rows - 1) / k_up_rows;
    dn_chunks_ = (shape.n_out + k_dn_rows - 1) / k_dn_rows;
    n_up_ = (uint32_t)n * up_chunks_;
    total_ = n_up_ + (uint32_t)n * dn_chunks_;
    up_done_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    next_.store((++job_ << 32) | ((uint64_t)total_ << 16), std::memory_order_release);
    gen_.fetch_add(1);
    if (sleeping_.load()) gen_.notify_all();
}

void CpuExperts::wait() {
    work();
    while (done_.load(std::memory_order_acquire) < total_) relax();
}

void CpuExperts::item(uint32_t i) {
    const Shape &s = sh_;
    if (i < n_up_) {
        const uint32_t sl = i / up_chunks_, r0 = (i % up_chunks_) * k_up_rows, nr = std::min(k_up_rows, s.ff - r0);
        float *h = h_.data() + (size_t)sl * s.ff + r0;
        mxfp4_rows(slots_[sl].up, s.up_stride, s.n_in / 64, r0, nr, x_, h);
        for (uint32_t j = 0; j < nr; j++) {
            const float r = std::max(s.clamp * std::tanh(h[j] / s.clamp), 0.0f);
            h[j] = r * r;
        }
        up_done_.fetch_add(1, std::memory_order_release);
    } else {
        // the down products read all of a slot's activations: they wait for the up products
        // (every item of those was taken before this one, by threads that are working on them)
        while (up_done_.load(std::memory_order_acquire) < n_up_) relax();
        const uint32_t j = i - n_up_, sl = j / dn_chunks_, r0 = (j % dn_chunks_) * k_dn_rows, nr = std::min(k_dn_rows, s.n_out - r0);
        mxfp4_rows(slots_[sl].down, s.dn_stride, s.ff / 64, r0, nr, h_.data() + (size_t)sl * s.ff, slots_[sl].out + r0);
    }
}

void CpuExperts::work() {
    for (;;) {
        // The item's job is the one whose number the word holds: its fields stay as they are
        // until all its items are done, this one too.
        const uint64_t v = next_.fetch_add(1, std::memory_order_acq_rel);
        const uint32_t i = (uint32_t)(v & 0xFFFF);
        if (i >= (uint32_t)((v >> 16) & 0xFFFF)) return;
        item(i);
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuExperts::loop() {
    uint32_t seen = gen_.load();
    for (;;) {
        // Spin while work comes often (a token's layers are a fraction of a millisecond
        // apart); sleep once none has come for a while.
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t spins = 0; gen_.load(std::memory_order_acquire) == seen; spins++) {
            relax();
            if ((spins & 1023) == 1023 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20)) {
                sleeping_.fetch_add(1);
                gen_.wait(seen);
                sleeping_.fetch_sub(1);
                t0 = std::chrono::steady_clock::now();
            }
        }
        seen = gen_.load(std::memory_order_acquire);
        if (stop_) return;
        work();
    }
}

}  // namespace gfx
