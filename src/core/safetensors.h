// Safetensors container reader (mmap-backed, zero-copy tensor access): how the video models are published.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace gfx {

struct SafeTensor {
    enum Type { F32, F16, BF16 } type;
    std::vector<uint64_t> shape;   // outermost dimension first
    const uint8_t *data = nullptr;
    uint64_t bytes = 0;
    uint64_t elems() const {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
    float at(uint64_t i) const;
    void to_f16(uint16_t *out, uint64_t first, uint64_t n) const;   // rounded to nearest even
    void to_f32(float *out, uint64_t first, uint64_t n) const;
};

class SafeTensors {
  public:
    explicit SafeTensors(const std::string &path);   // throws std::runtime_error on anything malformed
    ~SafeTensors();
    SafeTensors(const SafeTensors &) = delete;
    const SafeTensor &get(const std::string &name) const;   // throws if absent
    bool has(const std::string &name) const { return tensors_.count(name) != 0; }
    const std::map<std::string, SafeTensor> &all() const { return tensors_; }
    // The tensors of a header and the data that follows it, with every offset checked against `bytes`.
    static std::map<std::string, SafeTensor> parse(const uint8_t *file, uint64_t bytes);

  private:
    void *map_ = nullptr;
    uint64_t size_ = 0;
    std::map<std::string, SafeTensor> tensors_;
};

}  // namespace gfx
