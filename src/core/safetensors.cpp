#include "core/safetensors.h"
#include "core/json.h"
#include "core/quant.h"

#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gfx {

float SafeTensor::at(uint64_t i) const {
    if (type == F32) {
        float f;
        memcpy(&f, data + 4 * i, 4);
        return f;
    }
    uint16_t h;
    memcpy(&h, data + 2 * i, 2);
    if (type == F16) return fp16_to_fp32(h);
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

void SafeTensor::to_f16(uint16_t *out, uint64_t first, uint64_t n) const {
    if (type == F16) {
        memcpy(out, data + 2 * first, 2 * n);
        return;
    }
    for (uint64_t i = 0; i < n; i++) out[i] = fp32_to_fp16(at(first + i));
}

void SafeTensor::to_f32(float *out, uint64_t first, uint64_t n) const {
    for (uint64_t i = 0; i < n; i++) out[i] = at(first + i);
}

std::map<std::string, SafeTensor> SafeTensors::parse(const uint8_t *file, uint64_t bytes) {
    auto bad = [](const std::string &what) { throw std::runtime_error("safetensors: " + what); };
    if (bytes < 8) bad("file too short");
    uint64_t header;
    memcpy(&header, file, 8);
    if (header > bytes - 8) bad("header longer than the file");
    const uint8_t *data = file + 8 + header;
    const uint64_t room = bytes - 8 - header;
    const Json root = Json::parse(std::string_view((const char *)file + 8, header));
    if (!root.is_object()) bad("header is not an object");
    std::map<std::string, SafeTensor> out;
    for (const auto &[name, j] : root.members()) {
        if (name == "__metadata__") continue;
        SafeTensor t;
        const std::string &type = j["dtype"].str();
        if (type == "F32") t.type = SafeTensor::F32;
        else if (type == "F16") t.type = SafeTensor::F16;
        else if (type == "BF16") t.type = SafeTensor::BF16;
        else bad(name + " has the unsupported type '" + type + "'");
        uint64_t need = t.type == SafeTensor::F32 ? 4 : 2;
        for (const Json &d : j["shape"].items()) {
            const int64_t v = d.integer(-1);
            if (v < 0 || (v && need > room / (uint64_t)v)) bad(name + " has an impossible shape");
            need *= (uint64_t)v;
            t.shape.push_back((uint64_t)v);
        }
        const auto &offsets = j["data_offsets"].items();
        if (offsets.size() != 2) bad(name + " has no data_offsets");
        const int64_t lo = offsets[0].integer(-1), hi = offsets[1].integer(-1);
        if (lo < 0 || hi < lo || (uint64_t)hi > room) bad(name + " lies outside the file");
        if ((uint64_t)(hi - lo) != need) bad(name + ": shape and size disagree");
        t.data = data + lo;
        t.bytes = need;
        if (!out.emplace(name, std::move(t)).second) bad(name + " appears twice");
    }
    return out;
}

SafeTensors::SafeTensors(const std::string &path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        size_ = (uint64_t)st.st_size;
        map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    if (!map_ || map_ == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    try {
        tensors_ = parse((const uint8_t *)map_, size_);
    } catch (const std::exception &e) {
        munmap(map_, size_);
        throw std::runtime_error(path + ": " + e.what());
    }
}

SafeTensors::~SafeTensors() { munmap(map_, size_); }

const SafeTensor &SafeTensors::get(const std::string &name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("safetensors: no tensor named " + name);
    return it->second;
}

}  // namespace gfx
