// Fuzz target (libFuzzer): the image decoders, which read pictures sent over the network. Whatever
// decodes must have the size it claims; the input is also tried as base64 text.
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#include "core/image.h"

static void decode(const uint8_t *data, size_t size) {
    try {
        // A small limit keeps each run fast; the size checks themselves are the same.
        const gfx::Image im = gfx::decode_image(data, size, 1 << 20);
        if (im.w <= 0 || im.h <= 0 || (uint64_t)im.w * im.h > (1 << 20) || im.rgb.size() != (size_t)im.w * im.h * 3) abort();
    } catch (const std::runtime_error &) {}
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    (void)gfx::image_format(data, size);
    decode(data, size);
    try {
        const std::vector<uint8_t> raw = gfx::base64_decode(std::string_view((const char *)data, size));
        if (raw.size() > size) abort();
        decode(raw.data(), raw.size());
    } catch (const std::runtime_error &) {}
    return 0;
}
