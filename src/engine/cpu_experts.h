// Experts of a mixture-of-experts layer on the CPU, for the ones a model keeps in system memory
// (GpuModel::alloc_experts): the processor reads its own memory about twice as fast as the card
// reads it over the bus (a Ryzen 9 5950X with DDR4-3600: 48 GB/s against 25), so for a single
// token the CPU computes those while the card computes the rest of the layer.
//
// The weights are read where the card reads them, in its packed layout (pack.h: word w of
// super-block s of row r at (s * sb_words + w) * stride + r), so they are in memory once. MXFP4
// only, so far.
#pragma once
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace gfx {

class CpuExperts {
  public:
    // n_in: the input's length (a multiple of 64); ff: the rows of `up` and the inputs of `down`
    // (a multiple of 64); n_out: the rows of `down`; strides: rows padded as the card's buffers
    // pad them. `clamp`: the activation relu(c * tanh(x / c))^2 (Mistral 5 Nano's).
    struct Shape {
        uint32_t n_in, ff, n_out, up_stride, dn_stride;
        float clamp;
    };
    struct Slot {
        const uint32_t *up, *down;   // the expert's matrices
        float *out;                  // n_out floats
    };
    explicit CpuExperts(int threads);
    ~CpuExperts();
    CpuExperts(const CpuExperts &) = delete;
    // Starts out = down * act(up * x) for every slot and returns; `x` and the slots must stay
    // valid until wait() returns.
    void start(const Shape &shape, const float *x, const Slot *slots, int n);
    // Works along until every slot is done.
    void wait();
    int threads() const { return (int)workers_.size() + 1; }

  private:
    void loop();
    void work();
    void item(uint32_t i);
    std::vector<std::thread> workers_;
    // the job (written before `next_` is, read after it)
    Shape sh_{};
    const float *x_ = nullptr;
    std::vector<Slot> slots_;
    std::vector<float> h_;   // the activations, [slot][ff]
    uint32_t up_chunks_ = 0, dn_chunks_ = 0, n_up_ = 0, total_ = 0;
    // (job number << 32) | (the job's items << 16) | the next item: an item taken is always one of
    // the job it was taken from (fewer than 65,536 items a job)
    std::atomic<uint64_t> next_{0};
    std::atomic<uint32_t> up_done_{0}, done_{0}, gen_{0}, sleeping_{0};
    std::atomic<bool> stop_{false};
    uint64_t job_ = 0;
};

// Rows [r0, r0 + nr) of a packed MXFP4 matrix times x (nr a multiple of 8, at most 256).
void mxfp4_rows(const uint32_t *w, uint32_t stride, uint32_t n_sb, uint32_t r0, uint32_t nr, const float *x, float *y);

}  // namespace gfx
