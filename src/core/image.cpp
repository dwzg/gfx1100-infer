#include "image.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace gfx {

namespace {

[[noreturn]] void fail(const std::string &msg) { throw std::runtime_error(msg); }

uint16_t be16(const uint8_t *p) { return (uint16_t)(p[0] << 8 | p[1]); }
uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

// Beyond this the sizes below could overflow; no caller wants such an image anyway.
constexpr uint64_t kHardPixelLimit = 1ull << 36;

void check_size(const char *fmt, uint64_t w, uint64_t h, uint64_t max_pixels) {
    if (w == 0 || h == 0) fail(std::string(fmt) + " image has no pixels (" + std::to_string(w) + "x" + std::to_string(h) + ")");
    if (w * h > max_pixels || w * h > kHardPixelLimit)
        fail("image is too large: " + std::to_string(w) + "x" + std::to_string(h) + " pixels, the limit is " + std::to_string(max_pixels));
}

// One channel laid over white, as PIL's Image.alpha_composite computes it (7 bits of extra precision,
// rounded divisions by 255) for a white, opaque background.
uint8_t over_white(uint32_t c, uint32_t a) {
    if (a == 0) return 255;
    const uint32_t t = (c * a + 255 * (255 - a)) * 128 + (0x80 << 7);
    return (uint8_t)((((t >> 8) + t) >> 8) >> 7);
}

// The orientation tag (0x0112) of an EXIF block (a TIFF header and its first directory); 1, the
// normal orientation, when there is none or it makes no sense.
int exif_orientation(const uint8_t *p, size_t n) {
    if (n < 8) return 1;
    bool le;
    if (p[0] == 'I' && p[1] == 'I') le = true;
    else if (p[0] == 'M' && p[1] == 'M') le = false;
    else return 1;
    const auto rd16 = [&](size_t o) -> uint32_t { return le ? (uint32_t)(p[o] | p[o + 1] << 8) : be16(p + o); };
    const auto rd32 = [&](size_t o) -> uint32_t { return le ? (rd16(o) | rd16(o + 2) << 16) : be32(p + o); };
    if (rd16(2) != 42) return 1;
    const uint64_t dir = rd32(4);
    if (dir + 2 > n) return 1;
    const uint32_t count = rd16(dir);
    for (uint32_t i = 0; i < count; i++) {
        const uint64_t e = dir + 2 + 12ull * i;
        if (e + 12 > n) break;
        if (rd16(e) != 0x0112) continue;
        uint32_t v;
        switch (rd16(e + 2)) {
            case 1: v = p[e + 8]; break;   // BYTE
            case 3: v = rd16(e + 8); break;   // SHORT, the type the standard gives it
            case 4: v = rd32(e + 8); break;   // LONG
            default: return 1;
        }
        return v >= 1 && v <= 8 ? (int)v : 1;
    }
    return 1;
}

// PIL's ImageOps.exif_transpose: the transposition that undoes orientation o.
Image apply_orientation(Image im, int o) {
    if (o <= 1 || o > 8) return im;
    const int W = im.w, H = im.h;
    const bool swap = o >= 5;
    Image out;
    out.w = swap ? H : W;
    out.h = swap ? W : H;
    out.rgb.resize(im.rgb.size());
    for (int y = 0; y < out.h; y++)
        for (int x = 0; x < out.w; x++) {
            int sx, sy;
            switch (o) {
                case 2: sx = W - 1 - x, sy = y; break;              // FLIP_LEFT_RIGHT
                case 3: sx = W - 1 - x, sy = H - 1 - y; break;      // ROTATE_180
                case 4: sx = x, sy = H - 1 - y; break;              // FLIP_TOP_BOTTOM
                case 5: sx = y, sy = x; break;                      // TRANSPOSE
                case 6: sx = y, sy = H - 1 - x; break;              // ROTATE_270 (a quarter turn clockwise)
                case 7: sx = W - 1 - y, sy = H - 1 - x; break;      // TRANSVERSE
                default: sx = W - 1 - y, sy = x; break;             // 8: ROTATE_90
            }
            memcpy(&out.rgb[((size_t)y * out.w + x) * 3], &im.rgb[((size_t)sy * W + sx) * 3], 3);
        }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Inflate (RFC 1951) inside a zlib stream (RFC 1950), for PNG.

// Bits least significant first. Past the end of the input it reads zeros, and fails as soon as one
// of those is consumed.
struct LsbBits {
    const uint8_t *p, *end;
    uint64_t buf = 0;
    int cnt = 0, phantom = 0;
    void refill() {
        while (cnt <= 56) {
            uint64_t byte = 0;
            if (p < end) byte = *p++;
            else phantom += 8;
            buf |= byte << cnt;
            cnt += 8;
        }
    }
    uint32_t peek(int n) {
        if (cnt < n) refill();
        return (uint32_t)(buf & ((1ull << n) - 1));
    }
    void skip(int n) {
        buf >>= n;
        cnt -= n;
        if (cnt < phantom) fail("PNG image data is truncated");
    }
    uint32_t get(int n) {
        if (n == 0) return 0;
        const uint32_t v = peek(n);
        skip(n);
        return v;
    }
};

// A canonical Huffman code: a table for codes of up to kFast bits, and a bitwise search for longer ones.
struct InfHuff {
    static constexpr int kFast = 10;
    uint16_t fast[1 << kFast];   // (length << 9) | symbol, 0: not in the table
    uint16_t count[16];
    uint16_t sym[320];
    void build(const uint8_t *lens, int n) {
        memset(fast, 0, sizeof(fast));
        memset(count, 0, sizeof(count));
        for (int i = 0; i < n; i++) count[lens[i]]++;
        count[0] = 0;
        int left = 1;
        for (int len = 1; len < 16; len++) {
            left = left * 2 - count[len];
            if (left < 0) fail("PNG image data is corrupt (bad Huffman code)");
        }
        uint16_t offs[16], next[16];
        offs[1] = 0;
        for (int len = 1; len < 15; len++) offs[len + 1] = (uint16_t)(offs[len] + count[len]);
        for (int i = 0; i < n; i++)
            if (lens[i]) sym[offs[lens[i]]++] = (uint16_t)i;
        int code = 0;
        for (int len = 1; len < 16; len++) {
            code = (code + count[len - 1]) << 1;
            next[len] = (uint16_t)code;
        }
        // count[0] is 0, so next[1] is 0 as the canonical code wants.
        for (int i = 0; i < n; i++) {
            const int len = lens[i];
            if (!len) continue;
            const int c = next[len]++;
            if (len > kFast) continue;
            int rev = 0;
            for (int b = 0; b < len; b++) rev |= ((c >> b) & 1) << (len - 1 - b);
            for (int k = rev; k < (1 << kFast); k += 1 << len) fast[k] = (uint16_t)(len << 9 | i);
        }
    }
    int decode(LsbBits &b) const {
        const uint32_t bits = b.peek(15);
        const uint16_t e = fast[bits & ((1 << kFast) - 1)];
        if (e) {
            b.skip(e >> 9);
            return e & 511;
        }
        int code = 0, first = 0, index = 0;
        for (int len = 1; len < 16; len++) {
            code |= (bits >> (len - 1)) & 1;
            const int c = count[len];
            if (code < first + c) {
                b.skip(len);
                return sym[index + code - first];
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        fail("PNG image data is corrupt (invalid Huffman code)");
    }
};

const uint16_t kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

// Inflates a zlib stream into exactly `want` bytes (what follows is ignored). The output never
// grows past what the input could expand to: deflate's best case is 258 bytes for two bits.
std::vector<uint8_t> inflate_zlib(const uint8_t *d, size_t n, uint64_t want) {
    if (n < 2) fail("PNG image data is truncated");
    const int cmf = d[0], flg = d[1];
    if ((cmf & 15) != 8 || (cmf >> 4) > 7 || (cmf * 256 + flg) % 31 != 0) fail("PNG image data is not a valid zlib stream");
    if (flg & 32) fail("PNG image data needs a preset dictionary");
    const uint64_t cap = std::min<uint64_t>(want, (uint64_t)n * 1032 + 1024);
    std::vector<uint8_t> out(cap);
    size_t o = 0;
    LsbBits b{d + 2, d + n};
    static const InfHuff *fixed = [] {
        static InfHuff lit[2];
        uint8_t lens[288];
        for (int i = 0; i < 288; i++) lens[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        lit[0].build(lens, 288);
        for (int i = 0; i < 32; i++) lens[i] = 5;
        lit[1].build(lens, 32);
        return lit;
    }();
    InfHuff dyn[2];
    bool last = false;
    while (!last && o < cap) {
        last = b.get(1);
        const int type = (int)b.get(2);
        if (type == 0) {
            b.get(b.cnt & 7);   // to the byte boundary
            const uint32_t len = b.get(16), nlen = b.get(16);
            if (len != (~nlen & 0xFFFF)) fail("PNG image data is corrupt (stored block length)");
            for (uint32_t i = 0; i < len && o < cap; i++) out[o++] = (uint8_t)b.get(8);
            continue;
        }
        if (type == 3) fail("PNG image data is corrupt (block type 3)");
        const InfHuff *lit = &fixed[0], *dist = &fixed[1];
        if (type == 2) {
            const int hlit = (int)b.get(5) + 257, hdist = (int)b.get(5) + 1, hclen = (int)b.get(4) + 4;
            if (hlit > 286 || hdist > 30) fail("PNG image data is corrupt (code counts)");
            static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            uint8_t cl[19] = {};
            for (int i = 0; i < hclen; i++) cl[order[i]] = (uint8_t)b.get(3);
            InfHuff clh;
            clh.build(cl, 19);
            uint8_t lens[320] = {};
            int i = 0;
            while (i < hlit + hdist) {
                const int s = clh.decode(b);
                if (s < 16) {
                    lens[i++] = (uint8_t)s;
                    continue;
                }
                int rep, val = 0;
                if (s == 16) {
                    if (i == 0) fail("PNG image data is corrupt (repeat without a length)");
                    val = lens[i - 1];
                    rep = 3 + (int)b.get(2);
                } else if (s == 17) rep = 3 + (int)b.get(3);
                else rep = 11 + (int)b.get(7);
                if (i + rep > hlit + hdist) fail("PNG image data is corrupt (code lengths overflow)");
                while (rep--) lens[i++] = (uint8_t)val;
            }
            if (!lens[256]) fail("PNG image data is corrupt (no end-of-block code)");
            dyn[0].build(lens, hlit);
            dyn[1].build(lens + hlit, hdist);
            lit = &dyn[0], dist = &dyn[1];
        }
        while (o < cap) {
            int s = lit->decode(b);
            if (s < 256) {
                out[o++] = (uint8_t)s;
                continue;
            }
            if (s == 256) break;
            s -= 257;
            if (s >= 29) fail("PNG image data is corrupt (length code)");
            const uint32_t len = kLenBase[s] + b.get(kLenExtra[s]);
            const int ds = dist->decode(b);
            if (ds >= 30) fail("PNG image data is corrupt (distance code)");
            const uint32_t dd = kDistBase[ds] + b.get(kDistExtra[ds]);
            if (dd > o) fail("PNG image data is corrupt (distance too far back)");
            const size_t end = std::min<uint64_t>(o + len, cap);
            const uint8_t *from = out.data() + o - dd;
            uint8_t *to = out.data() + o;
            for (size_t k = 0; k < end - o; k++) to[k] = from[k];
            o = end;
        }
    }
    if (o < want) fail("PNG image data is truncated");
    return out;
}

// ---------------------------------------------------------------------------------------------
// PNG

Image decode_png(const uint8_t *d, size_t n, uint64_t max_pixels) {
    size_t pos = 8;
    bool have_header = false, ended = false;
    uint32_t W = 0, H = 0;
    int depth = 0, ctype = 0, interlace = 0;
    uint8_t palette[256][3] = {};
    uint8_t palpha[256];
    memset(palpha, 255, sizeof(palpha));
    int npal = 0;
    bool has_key = false;
    uint32_t key[3] = {};
    std::vector<uint8_t> z;
    int orientation = 1;
    while (!ended) {
        if (n - pos < 8) {
            if (have_header && !z.empty()) break;   // no IEND: take what is there
            fail("PNG file is truncated");
        }
        const uint32_t len = be32(d + pos);
        const uint8_t *type = d + pos + 4;
        if (len > 0x7FFFFFFF || len > n - pos - 8) fail("PNG file is truncated");
        const uint8_t *c = d + pos + 8;
        pos += 8 + (size_t)len;
        pos += std::min<size_t>(4, n - pos);   // the CRC, not checked
        const auto is = [&](const char *t) { return memcmp(type, t, 4) == 0; };
        if (!have_header) {
            if (!is("IHDR") || len < 13) fail("PNG file does not start with a header chunk");
            W = be32(c), H = be32(c + 4);
            depth = c[8], ctype = c[9], interlace = c[12];
            if (W > 0x7FFFFFFF || H > 0x7FFFFFFF) fail("PNG image size is invalid");
            check_size("PNG", W, H, max_pixels);
            bool ok;
            switch (ctype) {
                case 0: ok = depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16; break;
                case 3: ok = depth == 1 || depth == 2 || depth == 4 || depth == 8; break;
                case 2:
                case 4:
                case 6: ok = depth == 8 || depth == 16; break;
                default: ok = false;
            }
            if (!ok) fail("PNG colour type " + std::to_string(ctype) + " with bit depth " + std::to_string(depth) + " is invalid");
            if (c[10] != 0 || c[11] != 0 || interlace > 1) fail("PNG header has an unknown compression, filter or interlace method");
            have_header = true;
        } else if (is("PLTE")) {
            if (len % 3 || len > 768) fail("PNG palette is invalid");
            npal = (int)len / 3;
            memcpy(palette, c, len);
        } else if (is("tRNS")) {
            if (ctype == 3) {
                for (uint32_t i = 0; i < len && i < 256; i++) palpha[i] = c[i];
            } else if (ctype == 0 && len >= 2) {
                has_key = true, key[0] = be16(c);
            } else if (ctype == 2 && len >= 6) {
                has_key = true, key[0] = be16(c), key[1] = be16(c + 2), key[2] = be16(c + 4);
            }
        } else if (is("IDAT")) {
            z.insert(z.end(), c, c + len);
        } else if (is("eXIf")) {
            if (len >= 6 && memcmp(c, "Exif\0\0", 6) == 0) orientation = exif_orientation(c + 6, len - 6);
            else orientation = exif_orientation(c, len);
        } else if (is("IEND")) {
            ended = true;
        }
    }
    if (z.empty()) fail("PNG file has no image data");
    if (ctype == 3 && npal == 0) fail("PNG palette image has no palette");

    const int channels = ctype == 0 || ctype == 3 ? 1 : ctype == 4 ? 2 : ctype == 2 ? 3 : 4;
    const int pixel_bits = channels * depth;
    const int fb = std::max(1, pixel_bits / 8);   // the filters' byte distance
    const auto row_bytes = [&](uint64_t w) { return (w * pixel_bits + 7) / 8; };
    struct Pass {
        int x0, y0, dx, dy;
    };
    static const Pass adam7[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
    static const Pass whole[1] = {{0, 0, 1, 1}};
    const Pass *passes = interlace ? adam7 : whole;
    const int npasses = interlace ? 7 : 1;
    const auto pass_size = [&](const Pass &p, uint64_t &pw, uint64_t &ph) {
        pw = W > (uint32_t)p.x0 ? (W - p.x0 + p.dx - 1) / p.dx : 0;
        ph = H > (uint32_t)p.y0 ? (H - p.y0 + p.dy - 1) / p.dy : 0;
    };
    uint64_t want = 0;
    for (int i = 0; i < npasses; i++) {
        uint64_t pw, ph;
        pass_size(passes[i], pw, ph);
        if (pw && ph) want += ph * (1 + row_bytes(pw));
    }
    std::vector<uint8_t> raw = inflate_zlib(z.data(), z.size(), want);
    z = std::vector<uint8_t>();

    Image im;
    im.w = (int)W, im.h = (int)H;
    im.rgb.resize((size_t)W * H * 3);
    static const uint8_t scale[17] = {0, 255, 85, 0, 17, 0, 0, 0, 1};
    uint8_t *data = raw.data();
    std::vector<uint8_t> zero_row;
    for (int pi = 0; pi < npasses; pi++) {
        const Pass &p = passes[pi];
        uint64_t pw, ph;
        pass_size(p, pw, ph);
        if (!pw || !ph) continue;
        const size_t rb = (size_t)row_bytes(pw);
        zero_row.assign(rb, 0);
        const uint8_t *prev = zero_row.data();
        for (uint64_t r = 0; r < ph; r++) {
            const int ft = data[0];
            uint8_t *row = data + 1;
            switch (ft) {
                case 0: break;
                case 1:
                    for (size_t i = fb; i < rb; i++) row[i] = (uint8_t)(row[i] + row[i - fb]);
                    break;
                case 2:
                    for (size_t i = 0; i < rb; i++) row[i] = (uint8_t)(row[i] + prev[i]);
                    break;
                case 3:
                    for (size_t i = 0; i < rb; i++) row[i] = (uint8_t)(row[i] + ((i >= (size_t)fb ? row[i - fb] : 0) + prev[i]) / 2);
                    break;
                case 4:
                    for (size_t i = 0; i < rb; i++) {
                        const int a = i >= (size_t)fb ? row[i - fb] : 0, b = prev[i], c = i >= (size_t)fb ? prev[i - fb] : 0;
                        const int pp = a + b - c, pa = std::abs(pp - a), pb = std::abs(pp - b), pc = std::abs(pp - c);
                        row[i] = (uint8_t)(row[i] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c));
                    }
                    break;
                default: fail("PNG image data is corrupt (filter type " + std::to_string(ft) + ")");
            }
            const auto sample = [&](uint64_t i) -> uint32_t {
                if (depth == 8) return row[i];
                if (depth == 16) return (uint32_t)row[2 * i] << 8 | row[2 * i + 1];
                const uint64_t bit = i * depth;
                return (row[bit >> 3] >> (8 - depth - (bit & 7))) & ((1u << depth) - 1);
            };
            const auto to8 = [&](uint32_t v) -> uint32_t { return depth == 16 ? v >> 8 : depth == 8 ? v : v * scale[depth]; };
            const uint64_t y = p.y0 + r * p.dy;
            for (uint64_t x = 0; x < pw; x++) {
                uint8_t *o = &im.rgb[((size_t)y * W + p.x0 + x * p.dx) * 3];
                switch (ctype) {
                    case 0: {
                        const uint32_t v = sample(x);
                        o[0] = o[1] = o[2] = has_key && v == key[0] ? 255 : (uint8_t)to8(v);
                        break;
                    }
                    case 2:   // A colour key on RGB is ignored: PIL keeps the image as RGB and transformers passes RGB through.
                        o[0] = (uint8_t)to8(sample(3 * x)), o[1] = (uint8_t)to8(sample(3 * x + 1)), o[2] = (uint8_t)to8(sample(3 * x + 2));
                        break;
                    case 3: {
                        const uint32_t v = sample(x);
                        if ((int)v < npal) {
                            const uint32_t a = palpha[v];
                            o[0] = over_white(palette[v][0], a), o[1] = over_white(palette[v][1], a), o[2] = over_white(palette[v][2], a);
                        } else o[0] = o[1] = o[2] = 0;
                        break;
                    }
                    case 4: o[0] = o[1] = o[2] = over_white(to8(sample(2 * x)), to8(sample(2 * x + 1))); break;
                    default: {
                        const uint32_t a = to8(sample(4 * x + 3));
                        o[0] = over_white(to8(sample(4 * x)), a), o[1] = over_white(to8(sample(4 * x + 1)), a), o[2] = over_white(to8(sample(4 * x + 2)), a);
                    }
                }
            }
            prev = row;
            data += 1 + rb;
        }
    }
    return apply_orientation(std::move(im), orientation);
}

// ---------------------------------------------------------------------------------------------
// JPEG (ITU T.81): baseline and progressive Huffman coding, following libjpeg-turbo's defaults.

// Zigzag position to natural position, with libjpeg's extra entries for corrupt run lengths.
const uint8_t kNatural[80] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,
                              6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
                              39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63};

// Bits most significant first, with the byte stuffing undone. It stops at a marker, reads zeros
// after it, and fails as soon as one of those is consumed.
struct MsbBits {
    const uint8_t *d;
    size_t n, pos;
    uint64_t buf = 0;
    int cnt = 0, phantom = 0;
    bool stopped = false;
    void refill() {
        while (cnt <= 56) {
            uint32_t byte = 0;
            bool real = false;
            if (!stopped && pos < n) {
                if (d[pos] != 0xFF) byte = d[pos++], real = true;
                else {
                    size_t q = pos + 1;
                    while (q < n && d[q] == 0xFF) q++;
                    if (q < n && d[q] == 0) byte = 0xFF, pos = q + 1, real = true;
                }
            }
            if (!real) stopped = true, phantom += 8;
            buf = buf << 8 | byte;
            cnt += 8;
        }
    }
    uint32_t peek(int k) {
        if (cnt < k) refill();
        return (uint32_t)(buf >> (cnt - k)) & ((1u << k) - 1);
    }
    void skip(int k) {
        cnt -= k;
        if (cnt < phantom) fail("JPEG image data is truncated or corrupt");
    }
    uint32_t get(int k) {
        if (k == 0) return 0;
        const uint32_t v = peek(k);
        skip(k);
        return v;
    }
    void reset() { buf = 0, cnt = 0, phantom = 0, stopped = false; }
};

int extend(uint32_t v, int s) { return s == 0 ? 0 : v < (1u << (s - 1)) ? (int)v - (1 << s) + 1 : (int)v; }

struct JHuff {
    bool defined = false;
    uint8_t look_len[512], look_sym[512];
    int32_t maxcode[18];
    int32_t valoffset[17];
    uint8_t vals[256];
    void build(const uint8_t *bits, const uint8_t *v, int total, bool dc) {
        memset(look_len, 0, sizeof(look_len));
        memcpy(vals, v, total);
        int code = 0, p = 0;
        for (int l = 1; l <= 16; l++) {
            valoffset[l] = p - code;
            for (int i = 0; i < bits[l - 1]; i++, p++, code++) {
                if (code >= (1 << l) - 1) fail("JPEG Huffman table is invalid");   // all ones is no code either
                if (l <= 9)
                    for (int k = code << (9 - l); k < (code + 1) << (9 - l); k++) look_len[k] = (uint8_t)l, look_sym[k] = v[p];
            }
            maxcode[l] = bits[l - 1] ? code - 1 : -1;
            code <<= 1;
        }
        maxcode[17] = 0x7FFFFFFF;
        if (dc)
            for (int i = 0; i < total; i++)
                if (v[i] > 15) fail("JPEG Huffman table is invalid");
        defined = true;
    }
    int decode(MsbBits &b) const {
        const uint32_t p = b.peek(16);
        const int look = (int)(p >> 7);
        if (look_len[look]) {
            b.skip(look_len[look]);
            return look_sym[look];
        }
        for (int l = 10; l <= 16; l++) {
            const int32_t code = (int32_t)(p >> (16 - l));
            if (code <= maxcode[l]) {
                b.skip(l);
                return vals[(code + valoffset[l]) & 255];
            }
        }
        fail("JPEG image data is corrupt (invalid Huffman code)");
    }
};

// The output range limit of libjpeg's inverse DCT: the descaled value taken modulo 1024 as a signed
// 10-bit number, shifted by 128 and clamped.
const std::array<uint8_t, 1024> kIdctLimit = [] {
    std::array<uint8_t, 1024> t{};
    for (int i = 0; i < 1024; i++) {
        const int s = i < 512 ? i : i - 1024;
        t[i] = (uint8_t)std::clamp(s + 128, 0, 255);
    }
    return t;
}();

// libjpeg's jpeg_idct_islow (jidctint.c), the accurate integer inverse DCT, for 8-bit samples.
void idct_islow(const int16_t *in, const uint16_t *q, uint8_t *out, size_t stride) {
    constexpr int CB = 13, P1 = 2;
    constexpr int64_t F0298 = 2446, F0390 = 3196, F0541 = 4433, F0765 = 6270, F0899 = 7373, F1175 = 9633, F1501 = 12299, F1847 = 15137, F1961 = 16069,
                      F2053 = 16819, F2562 = 20995, F3072 = 25172;
    const auto descale = [](int64_t x, int n) { return (x + (int64_t(1) << (n - 1))) >> n; };
    int32_t ws[64];
    for (int c = 0; c < 8; c++) {
        const auto deq = [&](int r) { return (int64_t)in[r * 8 + c] * q[r * 8 + c]; };
        if (!in[8 + c] && !in[16 + c] && !in[24 + c] && !in[32 + c] && !in[40 + c] && !in[48 + c] && !in[56 + c]) {
            const int32_t dc = (int32_t)(deq(0) * (1 << P1));
            for (int r = 0; r < 8; r++) ws[r * 8 + c] = dc;
            continue;
        }
        int64_t z2 = deq(2), z3 = deq(6);
        int64_t z1 = (z2 + z3) * F0541;
        int64_t tmp2 = z1 + z3 * -F1847, tmp3 = z1 + z2 * F0765;
        z2 = deq(0), z3 = deq(4);
        int64_t tmp0 = (z2 + z3) * (1 << CB), tmp1 = (z2 - z3) * (1 << CB);
        const int64_t tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
        tmp0 = deq(7), tmp1 = deq(5), tmp2 = deq(3), tmp3 = deq(1);
        z1 = tmp0 + tmp3, z2 = tmp1 + tmp2, z3 = tmp0 + tmp2;
        int64_t z4 = tmp1 + tmp3, z5 = (z3 + z4) * F1175;
        tmp0 *= F0298, tmp1 *= F2053, tmp2 *= F3072, tmp3 *= F1501;
        z1 *= -F0899, z2 *= -F2562, z3 *= -F1961, z4 *= -F0390;
        z3 += z5, z4 += z5;
        tmp0 += z1 + z3, tmp1 += z2 + z4, tmp2 += z2 + z3, tmp3 += z1 + z4;
        ws[0 * 8 + c] = (int32_t)descale(tmp10 + tmp3, CB - P1);
        ws[7 * 8 + c] = (int32_t)descale(tmp10 - tmp3, CB - P1);
        ws[1 * 8 + c] = (int32_t)descale(tmp11 + tmp2, CB - P1);
        ws[6 * 8 + c] = (int32_t)descale(tmp11 - tmp2, CB - P1);
        ws[2 * 8 + c] = (int32_t)descale(tmp12 + tmp1, CB - P1);
        ws[5 * 8 + c] = (int32_t)descale(tmp12 - tmp1, CB - P1);
        ws[3 * 8 + c] = (int32_t)descale(tmp13 + tmp0, CB - P1);
        ws[4 * 8 + c] = (int32_t)descale(tmp13 - tmp0, CB - P1);
    }
    for (int r = 0; r < 8; r++) {
        const int32_t *w = ws + r * 8;
        uint8_t *o = out + r * stride;
        const auto lim = [](int64_t x) { return kIdctLimit[(size_t)(x & 1023)]; };
        if (!w[1] && !w[2] && !w[3] && !w[4] && !w[5] && !w[6] && !w[7]) {
            memset(o, lim(descale(w[0], P1 + 3)), 8);
            continue;
        }
        int64_t z2 = w[2], z3 = w[6];
        int64_t z1 = (z2 + z3) * F0541;
        int64_t tmp2 = z1 + z3 * -F1847, tmp3 = z1 + z2 * F0765;
        int64_t tmp0 = ((int64_t)w[0] + w[4]) * (1 << CB), tmp1 = ((int64_t)w[0] - w[4]) * (1 << CB);
        const int64_t tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
        tmp0 = w[7], tmp1 = w[5], tmp2 = w[3], tmp3 = w[1];
        z1 = tmp0 + tmp3, z2 = tmp1 + tmp2, z3 = tmp0 + tmp2;
        int64_t z4 = tmp1 + tmp3, z5 = (z3 + z4) * F1175;
        tmp0 *= F0298, tmp1 *= F2053, tmp2 *= F3072, tmp3 *= F1501;
        z1 *= -F0899, z2 *= -F2562, z3 *= -F1961, z4 *= -F0390;
        z3 += z5, z4 += z5;
        tmp0 += z1 + z3, tmp1 += z2 + z4, tmp2 += z2 + z3, tmp3 += z1 + z4;
        constexpr int S = CB + P1 + 3;
        o[0] = lim(descale(tmp10 + tmp3, S));
        o[7] = lim(descale(tmp10 - tmp3, S));
        o[1] = lim(descale(tmp11 + tmp2, S));
        o[6] = lim(descale(tmp11 - tmp2, S));
        o[2] = lim(descale(tmp12 + tmp1, S));
        o[5] = lim(descale(tmp12 - tmp1, S));
        o[3] = lim(descale(tmp13 + tmp0, S));
        o[4] = lim(descale(tmp13 - tmp0, S));
    }
}

// libjpeg's YCbCr to RGB tables (jdcolor.c): 16-bit fixed point, rounded.
struct YccTables {
    int cr_r[256], cb_b[256];
    int32_t cr_g[256], cb_g[256];
    YccTables() {
        constexpr int SB = 16;
        constexpr int32_t half = 1 << (SB - 1);
        const auto fix = [](double x) { return (int32_t)(x * (1 << SB) + 0.5); };
        for (int i = 0; i < 256; i++) {
            const int x = i - 128;
            cr_r[i] = (fix(1.40200) * x + half) >> SB;
            cb_b[i] = (fix(1.77200) * x + half) >> SB;
            cr_g[i] = -fix(0.71414) * x;
            cb_g[i] = -fix(0.34414) * x + half;
        }
    }
};
const YccTables kYcc;

uint8_t clamp255(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

struct JComp {
    int id = 0, h = 1, v = 1, tq = 0;
    int bw = 0, bh = 0;   // blocks allocated: whole MCUs
    int cw = 0, ch = 0;   // samples that belong to the image (libjpeg's downsampled_width and height)
    bool latched = false;
    uint16_t q[64] = {};
    std::vector<int16_t> coef;   // progressive: all coefficients, natural order
    std::vector<uint8_t> plane;   // bw * 8 by bh * 8 samples
    int dc_pred = 0, td = 0, ta = 0;
};

class JpegDecoder {
  public:
    JpegDecoder(const uint8_t *d, size_t n, uint64_t max_pixels) : d_(d), n_(n), max_pixels_(max_pixels) {}
    Image run();

  private:
    void read_sof(const uint8_t *s, size_t len, int marker);
    void read_dht(const uint8_t *s, size_t len);
    void read_dqt(const uint8_t *s, size_t len);
    size_t read_sos(const uint8_t *s, size_t len, size_t pos);
    void restart(MsbBits &b);
    void block(MsbBits &b, JComp &c, int bx, int by);
    std::vector<uint8_t> upsample(const JComp &c) const;

    const uint8_t *d_;
    size_t n_;
    uint64_t max_pixels_;
    bool sof_ = false, progressive_ = false, allocated_ = false;
    int W_ = 0, H_ = 0, hmax_ = 1, vmax_ = 1, mcux_ = 0, mcuy_ = 0;
    std::vector<JComp> comps_;
    JHuff dc_[4], ac_[4];
    uint16_t qt_[4][64] = {};
    bool qt_defined_[4] = {};
    int ri_ = 0, scans_ = 0;
    bool jfif_ = false, adobe_ = false, exif_seen_ = false;
    int adobe_transform_ = -1, orientation_ = 1;
    // the scan in progress
    int ss_ = 0, se_ = 63, ah_ = 0, al_ = 0, eobrun_ = 0;
};

void JpegDecoder::read_sof(const uint8_t *s, size_t len, int marker) {
    if (sof_) fail("JPEG file has more than one frame");
    if (len < 6) fail("JPEG frame header is truncated");
    if (s[0] != 8) fail("JPEG images with " + std::to_string(s[0]) + "-bit samples are not supported");
    H_ = be16(s + 1), W_ = be16(s + 3);
    const int nf = s[5];
    if (H_ == 0) fail("JPEG images that give their height in a DNL marker are not supported");
    if (nf == 4) fail("CMYK JPEG images are not supported");
    if (nf != 1 && nf != 3) fail("JPEG images with " + std::to_string(nf) + " components are not supported");
    if (len < 6 + 3 * (size_t)nf) fail("JPEG frame header is truncated");
    check_size("JPEG", W_, H_, max_pixels_);
    comps_.resize(nf);
    for (int i = 0; i < nf; i++) {
        JComp &c = comps_[i];
        c.id = s[6 + 3 * i], c.h = s[7 + 3 * i] >> 4, c.v = s[7 + 3 * i] & 15, c.tq = s[8 + 3 * i];
        if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.tq > 3) fail("JPEG frame header is invalid");
        for (int j = 0; j < i; j++)
            if (comps_[j].id == c.id) fail("JPEG frame header names a component twice");
        hmax_ = std::max(hmax_, c.h), vmax_ = std::max(vmax_, c.v);
    }
    for (JComp &c : comps_) {
        if (hmax_ % c.h || vmax_ % c.v) fail("JPEG sampling factors are not supported");
        c.cw = (int)(((int64_t)W_ * c.h + hmax_ - 1) / hmax_);
        c.ch = (int)(((int64_t)H_ * c.v + vmax_ - 1) / vmax_);
    }
    mcux_ = (W_ + 8 * hmax_ - 1) / (8 * hmax_), mcuy_ = (H_ + 8 * vmax_ - 1) / (8 * vmax_);
    for (JComp &c : comps_) c.bw = mcux_ * c.h, c.bh = mcuy_ * c.v;
    progressive_ = marker == 0xC2;
    sof_ = true;
}

void JpegDecoder::read_dht(const uint8_t *s, size_t len) {
    while (len > 0) {
        if (len < 17) fail("JPEG Huffman table is truncated");
        const int tc = s[0] >> 4, th = s[0] & 15;
        if (tc > 1 || th > 3) fail("JPEG Huffman table is invalid");
        int total = 0;
        for (int i = 0; i < 16; i++) total += s[1 + i];
        if (total > 256 || len < 17 + (size_t)total) fail("JPEG Huffman table is invalid");
        (tc ? ac_ : dc_)[th].build(s + 1, s + 17, total, tc == 0);
        s += 17 + total, len -= 17 + total;
    }
}

void JpegDecoder::read_dqt(const uint8_t *s, size_t len) {
    while (len > 0) {
        const int pq = s[0] >> 4, tq = s[0] & 15;
        if (pq > 1 || tq > 3) fail("JPEG quantization table is invalid");
        const size_t need = 1 + 64 * (size_t)(pq + 1);
        if (len < need) fail("JPEG quantization table is truncated");
        for (int i = 0; i < 64; i++) qt_[tq][kNatural[i]] = pq ? be16(s + 1 + 2 * i) : s[1 + i];
        qt_defined_[tq] = true;
        s += need, len -= need;
    }
}

void JpegDecoder::restart(MsbBits &b) {
    b.reset();
    size_t p = b.pos;
    while (p + 1 < n_ && !(d_[p] == 0xFF && d_[p + 1] != 0 && d_[p + 1] != 0xFF)) p++;
    if (p + 1 >= n_ || d_[p + 1] < 0xD0 || d_[p + 1] > 0xD7) fail("JPEG image data is corrupt (a restart marker is missing)");
    b.pos = p + 2;
    for (JComp &c : comps_) c.dc_pred = 0;
    eobrun_ = 0;
}

void JpegDecoder::block(MsbBits &b, JComp &c, int bx, int by) {
    if (!progressive_) {
        int16_t blk[64] = {};
        const int s = dc_[c.td].decode(b);
        c.dc_pred = (int)((unsigned)c.dc_pred + (unsigned)extend(b.get(s), s));
        blk[0] = (int16_t)c.dc_pred;
        const JHuff &ac = ac_[c.ta];
        for (int k = 1; k < 64; k++) {
            const int rs = ac.decode(b), r = rs >> 4, sz = rs & 15;
            if (sz) {
                k += r;
                blk[kNatural[k]] = (int16_t)extend(b.get(sz), sz);
            } else {
                if (r != 15) break;
                k += 15;
            }
        }
        const size_t stride = (size_t)c.bw * 8;
        idct_islow(blk, c.q, &c.plane[(size_t)by * 8 * stride + (size_t)bx * 8], stride);
        return;
    }
    int16_t *coef = &c.coef[((size_t)by * c.bw + bx) * 64];
    if (ss_ == 0) {   // DC
        if (ah_ == 0) {
            const int s = dc_[c.td].decode(b);
            c.dc_pred = (int)((unsigned)c.dc_pred + (unsigned)extend(b.get(s), s));
            coef[0] = (int16_t)((unsigned)c.dc_pred << al_);
        } else if (b.get(1)) coef[0] = (int16_t)(coef[0] | (1 << al_));
        return;
    }
    const JHuff &ac = ac_[c.ta];
    if (ah_ == 0) {   // AC, first pass
        if (eobrun_ > 0) {
            eobrun_--;
            return;
        }
        for (int k = ss_; k <= se_; k++) {
            const int rs = ac.decode(b), r = rs >> 4, s = rs & 15;
            if (s) {
                k += r;
                coef[kNatural[k]] = (int16_t)((unsigned)extend(b.get(s), s) << al_);
            } else if (r == 15) {
                k += 15;
            } else {
                eobrun_ = (1 << r) + (int)b.get(r) - 1;
                break;
            }
        }
        return;
    }
    // AC, refinement (libjpeg's decode_mcu_AC_refine)
    const int p1 = 1 << al_, m1 = -p1;
    const auto refine = [&](int16_t &v) {
        if (b.get(1) && (v & p1) == 0) v = (int16_t)(v + (v >= 0 ? p1 : m1));
    };
    int k = ss_;
    if (eobrun_ == 0) {
        for (; k <= se_; k++) {
            const int rs = ac.decode(b);
            int r = rs >> 4, s = rs & 15;
            if (s) {   // s must be 1; libjpeg only warns when it is not
                s = b.get(1) ? p1 : m1;
            } else if (r != 15) {
                eobrun_ = (1 << r) + (int)b.get(r);
                break;
            }
            do {
                int16_t &v = coef[kNatural[k]];
                if (v != 0) refine(v);
                else if (--r < 0) break;
                k++;
            } while (k <= se_);
            if (s) coef[kNatural[k]] = (int16_t)s;
        }
    }
    if (eobrun_ > 0) {
        for (; k <= se_; k++) {
            int16_t &v = coef[kNatural[k]];
            if (v != 0) refine(v);
        }
        eobrun_--;
    }
}

size_t JpegDecoder::read_sos(const uint8_t *s, size_t len, size_t pos) {
    if (!sof_) fail("JPEG scan comes before the frame header");
    if (++scans_ > 100) fail("JPEG file has too many scans");
    if (len < 1) fail("JPEG scan header is truncated");
    const int ns = s[0];
    if (ns < 1 || ns > (int)comps_.size() || len < 4 + 2 * (size_t)ns) fail("JPEG scan header is invalid");
    JComp *sc[4];
    for (int i = 0; i < ns; i++) {
        const int id = s[1 + 2 * i];
        sc[i] = nullptr;
        for (JComp &c : comps_)
            if (c.id == id) sc[i] = &c;
        if (!sc[i]) fail("JPEG scan names an unknown component");
        for (int j = 0; j < i; j++)
            if (sc[j] == sc[i]) fail("JPEG scan names a component twice");
        sc[i]->td = s[2 + 2 * i] >> 4, sc[i]->ta = s[2 + 2 * i] & 15;
        if (sc[i]->td > 3 || sc[i]->ta > 3) fail("JPEG scan header is invalid");
    }
    ss_ = s[1 + 2 * ns], se_ = s[2 + 2 * ns], ah_ = s[3 + 2 * ns] >> 4, al_ = s[3 + 2 * ns] & 15;
    if (progressive_) {
        bool bad = ss_ == 0 ? se_ != 0 : (se_ < ss_ || se_ > 63 || ns != 1);
        if (ah_ != 0 && al_ != ah_ - 1) bad = true;
        if (al_ > 13) bad = true;
        if (bad) fail("JPEG progressive scan parameters are invalid");
    } else ss_ = 0, se_ = 63, ah_ = 0, al_ = 0;   // libjpeg ignores them in sequential mode
    if (ns > 1) {
        int blocks = 0;
        for (int i = 0; i < ns; i++) blocks += sc[i]->h * sc[i]->v;
        if (blocks > 10) fail("JPEG scan has too many blocks in a unit");
    }
    for (int i = 0; i < ns; i++) {
        JComp &c = *sc[i];
        const bool need_dc = ss_ == 0 && ah_ == 0, need_ac = !progressive_ || ss_ != 0;
        if ((need_dc && !dc_[c.td].defined) || (need_ac && !ac_[c.ta].defined)) fail("JPEG scan uses a Huffman table that is not defined");
        if (!c.latched) {
            if (!qt_defined_[c.tq]) fail("JPEG component uses a quantization table that is not defined");
            memcpy(c.q, qt_[c.tq], sizeof(c.q));
            c.latched = true;
        }
    }
    if (!allocated_) {
        for (JComp &c : comps_) {
            const size_t blocks = (size_t)c.bw * c.bh;
            if (progressive_) c.coef.assign(blocks * 64, 0);
            else c.plane.assign(blocks * 64, 128);   // what blocks no scan reaches decode to
        }
        allocated_ = true;
    }
    for (JComp &c : comps_) c.dc_pred = 0;
    eobrun_ = 0;
    MsbBits b{d_, n_, pos};
    uint64_t units_w, units_h;
    if (ns == 1) units_w = ((uint64_t)sc[0]->cw + 7) / 8, units_h = ((uint64_t)sc[0]->ch + 7) / 8;
    else units_w = mcux_, units_h = mcuy_;
    const uint64_t units = units_w * units_h;
    for (uint64_t u = 0; u < units; u++) {
        if (ri_ && u && u % ri_ == 0) restart(b);
        const int ux = (int)(u % units_w), uy = (int)(u / units_w);
        if (ns == 1) block(b, *sc[0], ux, uy);
        else
            for (int i = 0; i < ns; i++)
                for (int y = 0; y < sc[i]->v; y++)
                    for (int x = 0; x < sc[i]->h; x++) block(b, *sc[i], ux * sc[i]->h + x, uy * sc[i]->v + y);
    }
    return b.pos;
}

// One component at full size (W by H), upsampled as libjpeg-turbo does with do_fancy_upsampling:
// triangular for 2:1 horizontally (if more than two samples wide), 2:1 in both directions (the same)
// and 2:1 vertically; plain replication for every other factor.
std::vector<uint8_t> JpegDecoder::upsample(const JComp &c) const {
    const int hr = hmax_ / c.h, vr = vmax_ / c.v;
    const size_t stride = (size_t)c.bw * 8;
    const uint8_t *in = c.plane.data();
    std::vector<uint8_t> out((size_t)W_ * H_);
    const int dw = c.cw, dh = c.ch;
    std::vector<uint8_t> tmp((size_t)dw * 2 + 2);
    std::vector<int> sum((size_t)dw);
    const auto row = [&](int r) { return in + (size_t)std::clamp(r, 0, dh - 1) * stride; };
    if (hr == 1 && vr == 1) {
        for (int y = 0; y < H_; y++) memcpy(&out[(size_t)y * W_], row(y), W_);
    } else if (hr == 2 && vr == 1 && dw > 2) {
        for (int y = 0; y < H_; y++) {
            const uint8_t *p = row(y);
            tmp[0] = p[0];
            tmp[1] = (uint8_t)((p[0] * 3 + p[1] + 2) >> 2);
            for (int i = 1; i < dw - 1; i++) {
                const int v = p[i] * 3;
                tmp[2 * i] = (uint8_t)((v + p[i - 1] + 1) >> 2);
                tmp[2 * i + 1] = (uint8_t)((v + p[i + 1] + 2) >> 2);
            }
            tmp[2 * dw - 2] = (uint8_t)((p[dw - 1] * 3 + p[dw - 2] + 1) >> 2);
            tmp[2 * dw - 1] = p[dw - 1];
            memcpy(&out[(size_t)y * W_], tmp.data(), W_);
        }
    } else if (hr == 2 && vr == 2 && dw > 2) {
        for (int y = 0; y < H_; y++) {
            const int r = y / 2;
            const uint8_t *p0 = row(r), *p1 = row(y % 2 ? r + 1 : r - 1);
            for (int i = 0; i < dw; i++) sum[i] = p0[i] * 3 + p1[i];
            tmp[0] = (uint8_t)((sum[0] * 4 + 8) >> 4);
            tmp[1] = (uint8_t)((sum[0] * 3 + sum[1] + 7) >> 4);
            for (int i = 1; i < dw - 1; i++) {
                tmp[2 * i] = (uint8_t)((sum[i] * 3 + sum[i - 1] + 8) >> 4);
                tmp[2 * i + 1] = (uint8_t)((sum[i] * 3 + sum[i + 1] + 7) >> 4);
            }
            tmp[2 * dw - 2] = (uint8_t)((sum[dw - 1] * 3 + sum[dw - 2] + 8) >> 4);
            tmp[2 * dw - 1] = (uint8_t)((sum[dw - 1] * 4 + 7) >> 4);
            memcpy(&out[(size_t)y * W_], tmp.data(), W_);
        }
    } else if (hr == 1 && vr == 2) {
        for (int y = 0; y < H_; y++) {
            const int r = y / 2, bias = y % 2 ? 2 : 1;
            const uint8_t *p0 = row(r), *p1 = row(y % 2 ? r + 1 : r - 1);
            uint8_t *o = &out[(size_t)y * W_];
            for (int i = 0; i < W_; i++) o[i] = (uint8_t)((p0[i] * 3 + p1[i] + bias) >> 2);
        }
    } else {
        for (int y = 0; y < H_; y++) {
            const uint8_t *p = row(y / vr);
            uint8_t *o = &out[(size_t)y * W_];
            for (int x = 0; x < W_; x++) o[x] = p[x / hr];
        }
    }
    return out;
}

Image JpegDecoder::run() {
    size_t pos = 2;
    bool eoi = false;
    for (;;) {
        if (pos >= n_) break;
        if (d_[pos] != 0xFF) {   // stray bytes between segments, which libjpeg skips too
            pos++;
            continue;
        }
        while (pos < n_ && d_[pos] == 0xFF) pos++;
        if (pos >= n_) break;
        const int m = d_[pos++];
        if (m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;   // no segment
        if (m == 0xD9) {
            eoi = true;
            break;
        }
        if (m == 0xD8) fail("JPEG file is corrupt (a second start-of-image marker)");
        if (n_ - pos < 2) fail("JPEG file is truncated");
        const size_t len = be16(d_ + pos);
        if (len < 2) fail("JPEG file is corrupt (segment length)");
        if (len > n_ - pos) fail("JPEG file is truncated");
        const uint8_t *s = d_ + pos + 2;
        const size_t sl = len - 2;
        pos += len;
        switch (m) {
            case 0xC0:
            case 0xC1:
            case 0xC2: read_sof(s, sl, m); break;
            case 0xC3: fail("lossless JPEG images are not supported");
            case 0xC5:
            case 0xC6:
            case 0xC7: fail("hierarchical JPEG images are not supported");
            case 0xC9:
            case 0xCA:
            case 0xCB:
            case 0xCD:
            case 0xCE:
            case 0xCF: fail("JPEG images with arithmetic coding are not supported");
            case 0xC4: read_dht(s, sl); break;
            case 0xDB: read_dqt(s, sl); break;
            case 0xDD:
                if (sl < 2) fail("JPEG restart interval is truncated");
                ri_ = be16(s);
                break;
            case 0xDA: pos = read_sos(s, sl, pos); break;
            case 0xE0:
                if (sl >= 5 && memcmp(s, "JFIF", 5) == 0) jfif_ = true;
                break;
            case 0xE1:
                if (!exif_seen_ && sl >= 6 && memcmp(s, "Exif\0\0", 6) == 0) orientation_ = exif_orientation(s + 6, sl - 6), exif_seen_ = true;
                break;
            case 0xEE:
                if (sl >= 12 && memcmp(s, "Adobe", 5) == 0) adobe_ = true, adobe_transform_ = s[11];
                break;
            default: break;
        }
    }
    if (!sof_) fail("JPEG file has no frame header");
    if (!scans_) fail("JPEG file has no image data");
    // Without the end marker, a sequential image whose every component was in a scan is whole (PIL
    // takes it too); a progressive one may have lost scans, and PIL refuses it as truncated.
    if (!eoi && (progressive_ || std::any_of(comps_.begin(), comps_.end(), [](const JComp &c) { return !c.latched; }))) fail("JPEG file is truncated");
    if (progressive_) {
        for (JComp &c : comps_) {
            c.plane.resize((size_t)c.bw * c.bh * 64);
            const size_t stride = (size_t)c.bw * 8;
            const int bw = (c.cw + 7) / 8, bh = (c.ch + 7) / 8;
            for (int by = 0; by < bh; by++)
                for (int bx = 0; bx < bw; bx++)
                    idct_islow(&c.coef[((size_t)by * c.bw + bx) * 64], c.q, &c.plane[(size_t)by * 8 * stride + (size_t)bx * 8], stride);
            c.coef = std::vector<int16_t>();
        }
    }
    Image im;
    im.w = W_, im.h = H_;
    im.rgb.resize((size_t)W_ * H_ * 3);
    const size_t np = (size_t)W_ * H_;
    if (comps_.size() == 1) {
        const std::vector<uint8_t> g = upsample(comps_[0]);
        for (size_t i = 0; i < np; i++) im.rgb[3 * i] = im.rgb[3 * i + 1] = im.rgb[3 * i + 2] = g[i];
    } else {
        // libjpeg's jpeg_default_colorspace: a JFIF marker means YCbCr, then an Adobe marker decides,
        // then the component ids ('R', 'G', 'B' means RGB).
        bool rgb;
        if (jfif_) rgb = false;
        else if (adobe_) rgb = adobe_transform_ == 0;
        else rgb = comps_[0].id == 'R' && comps_[1].id == 'G' && comps_[2].id == 'B';
        const std::vector<uint8_t> a = upsample(comps_[0]), b = upsample(comps_[1]), c = upsample(comps_[2]);
        for (size_t i = 0; i < np; i++) {
            uint8_t *o = &im.rgb[3 * i];
            if (rgb) {
                o[0] = a[i], o[1] = b[i], o[2] = c[i];
                continue;
            }
            const int y = a[i], cb = b[i], cr = c[i];
            o[0] = clamp255(y + kYcc.cr_r[cr]);
            o[1] = clamp255(y + ((kYcc.cb_g[cb] + kYcc.cr_g[cr]) >> 16));
            o[2] = clamp255(y + kYcc.cb_b[cb]);
        }
    }
    return apply_orientation(std::move(im), orientation_);
}

} // namespace

std::string image_format(const uint8_t *d, size_t n) {
    if (n >= 8 && memcmp(d, "\x89PNG\r\n\x1a\n", 8) == 0) return "png";
    if (n >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) return "jpeg";
    if (n >= 6 && (memcmp(d, "GIF87a", 6) == 0 || memcmp(d, "GIF89a", 6) == 0)) return "gif";
    if (n >= 12 && memcmp(d, "RIFF", 4) == 0 && memcmp(d + 8, "WEBP", 4) == 0) return "webp";
    return "";
}

Image decode_image(const uint8_t *data, size_t n, uint64_t max_pixels) {
    const std::string f = image_format(data, n);
    if (f == "png") return decode_png(data, n, max_pixels);
    if (f == "jpeg") return JpegDecoder(data, n, max_pixels).run();
    if (f == "gif") fail("GIF images are not supported");
    if (f == "webp") fail("WebP images are not supported");
    if (n == 0) fail("the image is empty");
    fail("unknown image format (PNG and JPEG are supported)");
}

std::vector<uint8_t> base64_decode(std::string_view s) {
    std::vector<uint8_t> out;
    out.reserve(s.size() / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0, chars = 0, pad = 0;
    for (const char ch : s) {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+') v = 62;
        else if (ch == '/') v = 63;
        else if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v') continue;
        else if (ch == '=') {
            pad++;
            continue;
        } else fail("base64 data has an invalid character");
        if (pad) fail("base64 data continues after its padding");
        acc = (acc << 6 | (uint32_t)v) & 0xFFFFFF;
        bits += 6, chars++;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)(acc >> bits));
        }
    }
    if (chars % 4 == 1) fail("base64 data has an invalid length");
    if (pad && (pad > 2 || (chars + pad) % 4 != 0)) fail("base64 padding is invalid");
    return out;
}

} // namespace gfx
