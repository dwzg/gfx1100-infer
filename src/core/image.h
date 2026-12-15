// Image decoders for the pictures a request carries (PNG and JPEG, base64 in the JSON body), written
// here rather than taken from a library, and made for untrusted input: anything malformed, truncated
// or too large ends in a std::runtime_error with a short message, never in a crash or an allocation
// the caller did not allow.
//
// The pixels are meant to be the ones the model's reference preprocessing sees (Hugging Face
// transformers on top of PIL, which decodes JPEG with libjpeg-turbo). So the JPEG decoder repeats
// libjpeg's default arithmetic: the accurate integer inverse DCT, its "fancy" (triangular) chroma
// upsampling and its fixed-point YCbCr conversion; on ordinary files the result is the same to the
// bit. Transparency is laid over white, as transformers' convert_to_rgb does with PIL's
// alpha_composite, and the EXIF orientation is applied, as its load_image does with
// ImageOps.exif_transpose.
//
// What is refused: GIF, WebP and every other format; JPEG with arithmetic coding, lossless or
// hierarchical JPEG, 12-bit samples and four components (CMYK); images over max_pixels.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gfx {

// 8-bit RGB, rows top to bottom, w * h * 3 bytes.
struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
};

// "png", "jpeg", "gif" or "webp", told by the file's signature; "" for anything else.
std::string image_format(const uint8_t *data, size_t n);

// Decodes a PNG or a JPEG. Images of more than max_pixels pixels (width times height) are refused
// before anything of their size is allocated.
Image decode_image(const uint8_t *data, size_t n, uint64_t max_pixels = 64ull << 20);

// Standard base64 (RFC 4648: '+' and '/', the '=' padding optional); ASCII whitespace is skipped,
// any other character is an error.
std::vector<uint8_t> base64_decode(std::string_view s);

} // namespace gfx
