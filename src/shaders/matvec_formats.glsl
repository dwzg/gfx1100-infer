// Included by matvec_q.comp: the decoders of the weight formats, one super-block of a lane's
// row(s) at a time, written against the accumulator operations of matvec_acc.glsl.
#if defined(FMT_IQ4_XS) || defined(FMT_IQ4_NL) || defined(FMT_NVFP4)
// 16-entry codebooks, stored biased so every entry is an unsigned byte.
float lut(uint c) {
#if defined(FMT_NVFP4)
    // E2M1 values doubled {0,1,2,3,4,6,8,12, -0,-1,-2,-3,-4,-6,-8,-12}, biased by +12
    const uint64_t lo = 0x181412100F0E0D0CUL, hi = 0x00040608090A0B0CUL;
#else
    // IQ4 non-linear levels {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}, biased by +127
    const uint64_t lo = 0x75695C4E3E2C1700UL, hi = 0xF0D8C4B4A5988C80UL;
#endif
#if (defined(FMT_IQ4_XS) || defined(FMT_IQ4_NL)) && !defined(LUT_SHIFT)
    // The 16 levels as a polynomial: degree 4 passes within 0.433 of every one of them, and
    // rounding gives them exactly (a byte to a float, four multiply-adds and a rounding, where
    // picking a byte out of two 64-bit constants was a compare, two selects, a 64-bit shift,
    // a mask and a conversion per weight).
    float x = float(c);
    return roundEven(fma(fma(fma(fma(0.0015860428102314472, x, 0.03108643926680088), x, -1.37192702293396), x, 24.173830032348633), x, 0.4329896867275238));
#else
    uint64_t t = (c & 8u) != 0u ? hi : lo;
    return float(uint(t >> ((c & 7u) * 8u)) & 0xFFu);
#endif
}
#if defined(BATCH) && defined(ROWS)
#if ROWS == 2
FT lut_r(WT c) { return FT(lut(c.x), lut(c.y)); }
#else
FT lut_r(WT c) { return FT(lut(c.x), lut(c.y), lut(c.z), lut(c.w)); }
#endif
FM lut4r(WT v) { return FM(lut_r(v & 0xFFu), lut_r((v >> 8) & 0xFFu), lut_r((v >> 16) & 0xFFu), lut_r(v >> 24)); }
void acc_dot16cr(inout ACC a, WT v0, WT v1, WT v2, WT v3, uint xb) { acc_mul16r(a, lut4r(v0), lut4r(v1), lut4r(v2), lut4r(v3), xb); }
#else
void acc_dot4c(inout ACC a, uint v, uint xb) { acc_mul4(a, vec4(lut(v & 0xFFu), lut((v >> 8) & 0xFFu), lut((v >> 16) & 0xFFu), lut(v >> 24)), xb); }
#ifdef TOK16
vec4 lut4(uint v) { return vec4(lut(v & 0xFFu), lut((v >> 8) & 0xFFu), lut((v >> 16) & 0xFFu), lut(v >> 24)); }
void acc_dot16c(inout ACC a, uint v0, uint v1, uint v2, uint v3, uint xb) { acc_mul16(a, lut4(v0), lut4(v1), lut4(v2), lut4(v3), xb); }
#endif
#endif
#endif

#if defined(FMT_Q4_K) || defined(FMT_Q5_K)
// 6-bit (scale, min) pair j from the 12 scale bytes held in words s0, s1, s2.
uvec2 scale_min(uint j, uint s0, uint s1, uint s2) {
    if (j < 4u) return uvec2((s0 >> (8u * j)) & 63u, (s1 >> (8u * j)) & 63u);
    uint jj = j - 4u;
    return uvec2(((s2 >> (8u * jj)) & 15u) | (((s0 >> (8u * jj + 6u)) & 3u) << 4),
                 ((s2 >> (8u * jj + 4u)) & 15u) | (((s1 >> (8u * jj + 6u)) & 3u) << 4));
}
#endif

#if defined(FMT_Q4_K) || defined(FMT_Q5_K)
#define SB 256u
#if defined(FMT_Q4_K)
#define NW 36u
#define QS0 4u
#else
#define NW 44u
#define QS0 12u
#endif
// words: 0 = d | dmin<<16, 1..3 = scales, [Q5_K: 4..11 = high bits,] then 32 words of nibbles
// (low nibble: first 32 columns of a pair of sub-blocks).   weight = d * scale * code - dmin * min
#if defined(BATCH) && defined(ROWS)
void scale_min_r(uint j, WT s0, WT s1, WT s2, out WT sc, out WT mn) {
    if (j < 4u) { sc = (s0 >> (8u * j)) & 63u; mn = (s1 >> (8u * j)) & 63u; return; }
    uint jj = j - 4u;
    sc = ((s2 >> (8u * jj)) & 15u) | (((s0 >> (8u * jj + 6u)) & 3u) << 4);
    mn = ((s2 >> (8u * jj + 4u)) & 15u) | (((s1 >> (8u * jj + 6u)) & 3u) << 4);
}
void superblock(uint xb, uint p_lo, uint p_hi) {
    WT w0 = LW(0u), s0 = LW(1u), s1 = LW(2u), s2 = LW(3u);
    FT d = HALF_LO(w0), dmin = HALF_HI(w0);
    uint sx = xb >> 4;
    for (uint g = p_lo; g < p_hi; g++) {
        WT sa, ma, sb_, mb;
        scale_min_r(2u * g, s0, s1, s2, sa, ma); scale_min_r(2u * g + 1u, s0, s1, s2, sb_, mb);
        FT fa = d * FT(sa), fb = d * FT(sb_), oa = -dmin * FT(ma), ob = -dmin * FT(mb);
        ACC a = acc_zero(), b = acc_zero();
        uint c0 = xb + 64u * g;
        for (uint hh = 0u; hh < 2u; hh++) {     // 16 columns of each of the two sub-blocks at a time
            WT va[4], vb[4];
            for (uint k = 0u; k < 4u; k++) {
                WT v = LW(QS0 + 8u * g + 4u * hh + k);
#if defined(FMT_Q4_K)
                va[k] = v & M4; vb[k] = (v >> 4) & M4;
#else
                WT h = LW(4u + 4u * hh + k);
                va[k] = (v & M4) | (((h >> (2u * g)) & 0x01010101u) << 4);
                vb[k] = ((v >> 4) & M4) | (((h >> (2u * g + 1u)) & 0x01010101u) << 4);
#endif
            }
            acc_dot16r(a, va[0], va[1], va[2], va[3], c0 + 16u * hh);
            acc_dot16r(b, vb[0], vb[1], vb[2], vb[3], c0 + 32u + 16u * hh);
        }
        acc_end(g_tot, fa, a);
        acc_end(g_tot, fb, b);
        acc_off32(g_tot, oa, sx + 4u * g);
        acc_off32(g_tot, ob, sx + 4u * g + 2u);
    }
}
#else
void superblock(uint xb, uint p_lo, uint p_hi) {
    vec2 dm = unpackHalf2x16(LW(0u));
    uint s0 = LW(1u), s1 = LW(2u), s2 = LW(3u), sx = xb >> 4;
    for (uint g = p_lo; g < p_hi; g++) {
        uvec2 ja = scale_min(2u * g, s0, s1, s2), jb = scale_min(2u * g + 1u, s0, s1, s2);
        float fa = dm.x * float(ja.x), fb = dm.x * float(jb.x), oa = -dm.y * float(ja.y), ob = -dm.y * float(jb.y);
        ACC a = acc_begin(fa, oa), b = acc_begin(fb, ob);
#ifdef TOK16
        uint va[8], vb[8], c0 = xb + 64u * g;
        for (uint k = 0u; k < 8u; k++) {
            uint v = LW(QS0 + 8u * g + k);
#if defined(FMT_Q4_K)
            va[k] = v & M4; vb[k] = (v >> 4) & M4;
#else
            uint h = LW(4u + k);
            va[k] = (v & M4) | (((h >> (2u * g)) & 0x01010101u) << 4);
            vb[k] = ((v >> 4) & M4) | (((h >> (2u * g + 1u)) & 0x01010101u) << 4);
#endif
        }
        acc_dot16(a, va[0], va[1], va[2], va[3], c0);       acc_dot16(a, va[4], va[5], va[6], va[7], c0 + 16u);
        acc_dot16(b, vb[0], vb[1], vb[2], vb[3], c0 + 32u); acc_dot16(b, vb[4], vb[5], vb[6], vb[7], c0 + 48u);
#else
        for (uint k = 0u; k < 8u; k++) {
            uint v = LW(QS0 + 8u * g + k), c = xb + 64u * g + 4u * k;
#if defined(FMT_Q4_K)
            acc_dot4(a, v & M4, c);
            acc_dot4(b, (v >> 4) & M4, c + 32u);
#else
            uint h = LW(4u + k);
            acc_dot4(a, (v & M4) | (((h >> (2u * g)) & 0x01010101u) << 4), c);
            acc_dot4(b, ((v >> 4) & M4) | (((h >> (2u * g + 1u)) & 0x01010101u) << 4), c + 32u);
#endif
        }
#endif
        acc_end(g_tot, fa, a);
        acc_end(g_tot, fb, b);
        acc_off32(g_tot, oa, sx + 4u * g);
        acc_off32(g_tot, ob, sx + 4u * g + 2u);
    }
}
#endif
#elif defined(FMT_Q6_K)
#define SB 256u
#define NW 53u
// words: 0..31 = low nibbles, 32..47 = high 2 bits, 48..51 = int8 scales, 52 = d.   weight = d * scale * (code - 32)
SCT scale8(uint idx) { return SCT(bitfieldExtract(IT(LW(48u + (idx >> 2))), int(8u * (idx & 3u)), 8)); }
void superblock(uint xb, uint p_lo, uint p_hi) {
    SCT d = HALF_LO(LW(52u));
    uint sx = xb >> 4;
    // Each half (n) holds four quarters of 32 columns; quarter q takes the low (q < 2) or high
    // nibbles of the first (q even) or second (q odd) 32 bytes, and bit pair q of the high bits.
    // Part P covers half n = P / 2 and its quarters q = 2 (P % 2) and the next: 64 columns.
    for (uint P = p_lo; P < p_hi; P++)
        for (uint is = 0u; is < 2u; is++)
            for (uint q = 2u * (P & 1u); q < 2u * (P & 1u) + 2u; q++) {
                uint n = P >> 1;
                uint si = 8u * n + is + 2u * q;       // scale / 16-column block index
                SCT f = d * scale8(si);
                ACC a = acc_begin(f, 0.0);
#ifdef TOK16
                WT cw[4];
#endif
                for (uint k4 = 0u; k4 < 4u; k4++) {
                    uint kk = 4u * is + k4;
#ifdef COARSE
                    // COARSE: the two high bits and the scales only, the low nibble taken as 7 or 8: two
                    // fifths of the bytes, for a product of which only the largest entries are wanted,
                    // to be computed exactly afterwards (Qwen 4's draft of the token after the next).
                    // Q5_K has one high bit; with it the draft lost more guesses than it saved time.
                    WT lo = WT(0x87878787u), h = LW(32u + 8u * n + kk);
#else
                    WT lo = LW(16u * n + 8u * (q & 1u) + kk), h = LW(32u + 8u * n + kk);
#endif
                    WT nib = q >= 2u ? (lo >> 4) & M4 : lo & M4;
#ifdef TOK16
                    cw[k4] = nib | (((h >> (2u * q)) & 0x03030303u) << 4);
#else
                    acc_dot4(a, nib | (((h >> (2u * q)) & 0x03030303u) << 4), xb + 128u * n + 32u * q + 4u * kk);
#endif
                }
#ifdef TOK16
                ACC_DOT16(a, cw[0], cw[1], cw[2], cw[3], xb + 128u * n + 32u * q + 16u * is);
#endif
                acc_end(g_tot, f, a); acc_bias(g_tot, f, sx + si);
            }
}
#elif defined(FMT_Q3_K)
#define SB 256u
#define NW 28u
// words: 0..7 = high bit masks, 8..23 = 2-bit codes, 24..26 = packed 6-bit scales, 27 = d.
// weight = d * (scale - 32) * (code - 4), code = low 2 bits + 4 * high bit
void superblock(uint xb, uint p_lo, uint p_hi) {
    float d = unpackHalf2x16(LW(27u)).x;
    uint a0 = LW(24u), a1 = LW(25u), tt = LW(26u), sx = xb >> 4;
    uint sw[4];
    sw[0] = (a0 & M4) | ((tt & 0x03030303u) << 4);          sw[1] = (a1 & M4) | (((tt >> 2) & 0x03030303u) << 4);
    sw[2] = ((a0 >> 4) & M4) | (((tt >> 4) & 0x03030303u) << 4); sw[3] = ((a1 >> 4) & M4) | (((tt >> 6) & 0x03030303u) << 4);
    for (uint P = p_lo; P < p_hi; P++)
        for (uint j = 2u * (P & 1u); j < 2u * (P & 1u) + 2u; j++)
            for (uint hh = 0u; hh < 2u; hh++) {
                uint n = P >> 1;
                uint is = 8u * n + 2u * j + hh;
                float f = d * float(int(BYTE(sw[is >> 2], is & 3u)) - 32);
                ACC a = acc_begin(f, 0.0);
#ifdef TOK16
                uint cw[4];
                for (uint k = 0u; k < 4u; k++) {
                    uint q = LW(8u + 8u * n + 4u * hh + k), hm = LW(4u * hh + k);
                    cw[k] = ((q >> (2u * j)) & 0x03030303u) | (((hm >> (4u * n + j)) & 0x01010101u) << 2);
                }
                acc_dot16(a, cw[0], cw[1], cw[2], cw[3], xb + 128u * n + 32u * j + 16u * hh);
#else
                for (uint k = 0u; k < 4u; k++) {
                    uint q = LW(8u + 8u * n + 4u * hh + k), hm = LW(4u * hh + k);
                    acc_dot4(a, ((q >> (2u * j)) & 0x03030303u) | (((hm >> (4u * n + j)) & 0x01010101u) << 2), xb + 128u * n + 32u * j + 16u * hh + 4u * k);
                }
#endif
                acc_end(g_tot, f, a); acc_bias(g_tot, f, sx + is);
            }
}
#elif defined(FMT_IQ4_XS)
#define SB 256u
#define NW 34u
// words: 0 = d | scales_h<<16, 1 = scales_l, 2..33 = nibbles.   weight = d * (ls - 32) * level[code]
void superblock(uint xb, uint p_lo, uint p_hi) {
    WT w0 = LW(0u), sl = LW(1u);
    uint sx = xb >> 4;
    SCT d = HALF_LO(w0);
    for (uint ib = 2u * p_lo; ib < 2u * p_hi; ib++) {
        WT ls = ((sl >> (4u * ib)) & 15u) | (((w0 >> (16u + 2u * ib)) & 3u) << 4);
        SCT f = d * SCT(IT(ls) - 32);
        ACC a = acc_begin(f, 0.0);
#ifdef TOK16
        WT v0 = LW(2u + 4u * ib), v1 = LW(3u + 4u * ib), v2 = LW(4u + 4u * ib), v3 = LW(5u + 4u * ib);
        ACC_DOT16C(a, v0 & M4, v1 & M4, v2 & M4, v3 & M4, xb + 32u * ib);
        ACC_DOT16C(a, (v0 >> 4) & M4, (v1 >> 4) & M4, (v2 >> 4) & M4, (v3 >> 4) & M4, xb + 32u * ib + 16u);
#else
        for (uint k = 0u; k < 4u; k++) {
            uint v = LW(2u + 4u * ib + k), c = xb + 32u * ib + 4u * k;
            acc_dot4c(a, v & M4, c); acc_dot4c(a, (v >> 4) & M4, c + 16u);
        }
#endif
        acc_end(g_tot, f, a); acc_bias32(g_tot, f, sx + 2u * ib);
    }
}
#elif defined(FMT_IQ4_NL) || defined(FMT_Q4_0)
#define SB 64u
#define NW 9u
// words: 0 = d0 | d1<<16, 1..4 = nibbles of block 0, 5..8 = nibbles of block 1
void superblock(uint xb, uint p_lo, uint p_hi) {
    vec2 dd = unpackHalf2x16(LW(0u));
    uint sx = xb >> 4;
    for (uint blk = 0u; blk < 2u; blk++) {
        ACC a = acc_begin(dd[blk], 0.0);
#ifdef TOK16
        uint v0 = LW(1u + 4u * blk), v1 = LW(2u + 4u * blk), v2 = LW(3u + 4u * blk), v3 = LW(4u + 4u * blk);
#if defined(FMT_IQ4_NL)
        acc_dot16c(a, v0 & M4, v1 & M4, v2 & M4, v3 & M4, xb + 32u * blk);
        acc_dot16c(a, (v0 >> 4) & M4, (v1 >> 4) & M4, (v2 >> 4) & M4, (v3 >> 4) & M4, xb + 32u * blk + 16u);
#else
        acc_dot16(a, v0 & M4, v1 & M4, v2 & M4, v3 & M4, xb + 32u * blk);
        acc_dot16(a, (v0 >> 4) & M4, (v1 >> 4) & M4, (v2 >> 4) & M4, (v3 >> 4) & M4, xb + 32u * blk + 16u);
#endif
#else
        for (uint k = 0u; k < 4u; k++) {
            uint v = LW(1u + 4u * blk + k), c = xb + 32u * blk + 4u * k;
#if defined(FMT_IQ4_NL)
            acc_dot4c(a, v & M4, c); acc_dot4c(a, (v >> 4) & M4, c + 16u);
#else
            acc_dot4(a, v & M4, c); acc_dot4(a, (v >> 4) & M4, c + 16u);
#endif
        }
#endif
        acc_end(g_tot, dd[blk], a);
        acc_bias32(g_tot, dd[blk], sx + 2u * blk);
    }
}
#elif defined(FMT_Q8_0)
#define SB 64u
#define NW 17u
// words: 0 = d0 | d1<<16, 1..8 = bytes of block 0 (biased by 128), 9..16 = bytes of block 1
void superblock(uint xb, uint p_lo, uint p_hi) {
    WT w0 = LW(0u);
    SCT d0 = HALF_LO(w0), d1 = HALF_HI(w0);
    uint sx = xb >> 4;
    for (uint blk = 0u; blk < 2u; blk++) {
        SCT db = blk == 0u ? d0 : d1;
        ACC a = acc_begin(db, 0.0);
#ifdef TOK16
        ACC_DOT16(a, LW(1u + 8u * blk), LW(2u + 8u * blk), LW(3u + 8u * blk), LW(4u + 8u * blk), xb + 32u * blk);
        ACC_DOT16(a, LW(5u + 8u * blk), LW(6u + 8u * blk), LW(7u + 8u * blk), LW(8u + 8u * blk), xb + 32u * blk + 16u);
#else
        for (uint k = 0u; k < 8u; k++) acc_dot4(a, LW(1u + 8u * blk + k), xb + 32u * blk + 4u * k);
#endif
        acc_end(g_tot, db, a); acc_bias32(g_tot, db, sx + 2u * blk);
    }
}
#elif defined(FMT_FP16)
#define SB 64u
#define NW 32u
// Half-precision weights, two to a word: nothing to decode.
void superblock(uint xb, uint p_lo, uint p_hi) {
    ACC a = acc_begin(1.0, 0.0);
    for (uint k = 0u; k < 16u; k++) acc_mul4(a, vec4(unpackHalf2x16(LW(2u * k)), unpackHalf2x16(LW(2u * k + 1u))), xb + 4u * k);
    acc_end(g_tot, 1.0, a);
}
#elif defined(FMT_NVFP4)
#define SB 64u
#define NW 9u
// words: 0 = four UE4M3 sub-block scales, 1..8 = nibbles (sub-block s: words 1+2s, 2+2s)
float ue4m3_half(uint b) {
    uint e = (b >> 3) & 15u, m = b & 7u;
    float v = e == 0u ? float(m) * (1.0 / 1024.0) : uintBitsToFloat(((e + 119u) << 23) | (m << 20));
    return (b == 0u || b == 0x7Fu) ? 0.0 : v;
}
// Four E2M1 codes, one per byte, to their doubled values biased by +12 (what lut() gives), all
// four at once: bit 3 is the sign, bits 2..1 the exponent e, bit 0 the mantissa b, and the
// magnitude is b for e = 0 and (2 + b) << (e - 1) otherwise. A dozen operations per word; the
// table took a 64-bit shift per code, more than the multiply-adds of a small tile.
uint e2m1x4(uint x) {
    const uint one = 0x01010101u;
    uint b = x & one, e1 = (x >> 1) & one, ge2 = (x >> 2) & one, sg = (x >> 3) & one;
    uint nz = (e1 | ge2) * 255u, t = 0x02020202u | b;
    uint m = (t & nz) | (b & ~nz);
    m += m & (ge2 * 255u);
    m += m & ((e1 & ge2) * 255u);
    return 0x0C0C0C0Cu + m - 2u * (m & (sg * 255u));
}
void superblock(uint xb, uint p_lo, uint p_hi) {
    uint w0 = LW(0u), sx = xb >> 4;
    for (uint s = 0u; s < 4u; s++) {
        float f = ue4m3_half(BYTE(w0, s));
        ACC a = acc_begin(f, 0.0);
#ifdef TOK16
        uint v0 = LW(1u + 2u * s), v1 = LW(2u + 2u * s);
        acc_dot16(a, e2m1x4(v0 & M4), e2m1x4(v1 & M4), e2m1x4((v0 >> 4) & M4), e2m1x4((v1 >> 4) & M4), xb + 16u * s);
#else
        for (uint k = 0u; k < 2u; k++) {
            uint v = LW(1u + 2u * s + k), c = xb + 16u * s + 4u * k;
            acc_dot4(a, e2m1x4(v & M4), c); acc_dot4(a, e2m1x4((v >> 4) & M4), c + 8u);
        }
#endif
        acc_end(g_tot, f, a); acc_bias(g_tot, f, sx + s);
    }
}
#elif defined(FMT_MXFP4)
#define SB 64u
#define NW 9u
// words: 0 = the two blocks' E8M0 scales (byte 0, byte 1), 1..4 = nibbles of block 0, 5..8 = of
// block 1 (as Q4_0: byte j holds weights j and j + 16). The codes are NVFP4's (e2m1x4).
// 2^(e - 127), halved for the doubled codes; e = 0 and 1 are below the normal range.
float e8m0_half(uint e) { return e < 2u ? uintBitsToFloat(0x00400000u >> (1u - e)) : uintBitsToFloat((e - 1u) << 23); }
uint e2m1x4(uint x) {
    const uint one = 0x01010101u;
    uint b = x & one, e1 = (x >> 1) & one, ge2 = (x >> 2) & one, sg = (x >> 3) & one;
    uint nz = (e1 | ge2) * 255u, t = 0x02020202u | b;
    uint m = (t & nz) | (b & ~nz);
    m += m & (ge2 * 255u);
    m += m & ((e1 & ge2) * 255u);
    return 0x0C0C0C0Cu + m - 2u * (m & (sg * 255u));
}
void superblock(uint xb, uint p_lo, uint p_hi) {
    uint w0 = LW(0u), sx = xb >> 4;
    for (uint blk = 0u; blk < 2u; blk++) {
        float f = e8m0_half(BYTE(w0, blk));
        ACC a = acc_begin(f, 0.0);
#ifdef TOK16
        uint v0 = LW(1u + 4u * blk), v1 = LW(2u + 4u * blk), v2 = LW(3u + 4u * blk), v3 = LW(4u + 4u * blk);
        acc_dot16(a, e2m1x4(v0 & M4), e2m1x4(v1 & M4), e2m1x4(v2 & M4), e2m1x4(v3 & M4), xb + 32u * blk);
        acc_dot16(a, e2m1x4((v0 >> 4) & M4), e2m1x4((v1 >> 4) & M4), e2m1x4((v2 >> 4) & M4), e2m1x4((v3 >> 4) & M4), xb + 32u * blk + 16u);
#else
        for (uint k = 0u; k < 4u; k++) {
            uint v = LW(1u + 4u * blk + k), c = xb + 32u * blk + 4u * k;
            acc_dot4(a, e2m1x4(v & M4), c); acc_dot4(a, e2m1x4((v >> 4) & M4), c + 16u);
        }
#endif
        acc_end(g_tot, f, a); acc_bias32(g_tot, f, sx + 2u * blk);
    }
}
#elif defined(FMT_IQ3_S) || defined(FMT_IQ3_XXS) || defined(FMT_IQ2_S) || defined(FMT_IQ2_XS) || defined(FMT_IQ2_XXS)
// Codebook formats: an index selects a group of unsigned magnitudes from a table, with a separate
// sign bit per weight.   weight = d * block_scale * (+-magnitude)
#define SB 256u
layout(binding = 5) readonly buffer BG { uint grid[]; };
float sgn(uint mag, uint bit) { return uintBitsToFloat(floatBitsToUint(float(mag)) ^ (bit << 31)); }
// Four magnitudes (bytes of m) with sign bits sg[0..3], times four consecutive inputs.
void acc_dot4s(inout ACC a, uint m, uint sg, uint xb) {
    acc_mul4(a, vec4(sgn(m & 0xFFu, sg & 1u), sgn((m >> 8) & 0xFFu, (sg >> 1) & 1u), sgn((m >> 16) & 0xFFu, (sg >> 2) & 1u), sgn(m >> 24, (sg >> 3) & 1u)), xb);
}
// Eight magnitudes from a table of 64-bit entries, stored as two words each.
void acc_dot8s(inout ACC a, uint idx, uint sg, uint xb) { acc_dot4s(a, grid[2u * idx], sg, xb); acc_dot4s(a, grid[2u * idx + 1u], sg >> 4, xb + 4u); }
// Sign byte for eight weights from its 7 stored bits: the eighth bit makes the parity even.
uint signs8(uint s7) { return s7 | ((uint(bitCount(s7)) & 1u) << 7); }

#if defined(FMT_IQ3_S)
#define NW 28u
// words: 0 = d, 1 = eight 4-bit scales, 2..3 = high index bits, 4..19 = index bytes, 20..27 = sign bytes; table: 512 x 4
void superblock(uint xb, uint p_lo, uint p_hi) {
    float d = unpackHalf2x16(LW(0u)).x;
    uint scales = LW(1u);
    for (uint ib = 2u * p_lo; ib < 2u * p_hi; ib++) {
        uint q0 = LW(4u + 2u * ib), q1 = LW(5u + 2u * ib), sgw = LW(20u + ib);
        uint qh = BYTE(LW(2u + (ib >> 2)), ib & 3u);
        float f = d * float(1u + 2u * ((scales >> (4u * ib)) & 15u));
        ACC a = acc_begin(f, 0.0);
        for (uint l = 0u; l < 4u; l++) {
            uint qw = l < 2u ? q0 : q1, sh = 2u * (l & 1u);
            uint i1 = BYTE(qw, sh) | ((qh << (8u - 2u * l)) & 256u), i2 = BYTE(qw, sh + 1u) | ((qh << (7u - 2u * l)) & 256u);
            uint sg = BYTE(sgw, l), c = xb + 32u * ib + 8u * l;
            acc_dot4s(a, grid[i1], sg, c); acc_dot4s(a, grid[i2], sg >> 4, c + 4u);
        }
        acc_end(g_tot, f, a);
    }
}
#elif defined(FMT_IQ3_XXS)
#define NW 25u
// words: 0 = d, 1..16 = index bytes, 17..24 = four 7-bit sign groups + 4-bit scale; table: 256 x 4
void superblock(uint xb, uint p_lo, uint p_hi) {
    float d = unpackHalf2x16(LW(0u)).x;
    for (uint ib = 2u * p_lo; ib < 2u * p_hi; ib++) {
        uint q0 = LW(1u + 2u * ib), q1 = LW(2u + 2u * ib), sas = LW(17u + ib);
        float f = d * 0.5 * (0.5 + float(sas >> 28));
        ACC a = acc_begin(f, 0.0);
        for (uint l = 0u; l < 4u; l++) {
            uint qw = l < 2u ? q0 : q1, sh = 2u * (l & 1u), sg = signs8((sas >> (7u * l)) & 127u), c = xb + 32u * ib + 8u * l;
            acc_dot4s(a, grid[BYTE(qw, sh)], sg, c); acc_dot4s(a, grid[BYTE(qw, sh + 1u)], sg >> 4, c + 4u);
        }
        acc_end(g_tot, f, a);
    }
}
#elif defined(FMT_IQ2_S)
#define NW 21u
// words: 0 = d, 1..8 = index bytes, 9..16 = sign bytes, 17..18 = high index bits, 19..20 = two 4-bit scales per 32 weights; table: 1024 x 8
void superblock(uint xb, uint p_lo, uint p_hi) {
    float d = unpackHalf2x16(LW(0u)).x;
    for (uint ib = 2u * p_lo; ib < 2u * p_hi; ib++) {
        uint qw = LW(1u + ib), sgw = LW(9u + ib), qh = BYTE(LW(17u + (ib >> 2)), ib & 3u), sc = BYTE(LW(19u + (ib >> 2)), ib & 3u);
        for (uint hf = 0u; hf < 2u; hf++) {
            float f = d * 0.25 * (0.5 + float((sc >> (4u * hf)) & 15u));
            ACC a = acc_begin(f, 0.0);
            for (uint l = 2u * hf; l < 2u * hf + 2u; l++)
                acc_dot8s(a, BYTE(qw, l) | ((qh << (8u - 2u * l)) & 0x300u), BYTE(sgw, l), xb + 32u * ib + 8u * l);
            acc_end(g_tot, f, a);
        }
    }
}
#elif defined(FMT_IQ2_XS)
#define NW 19u
// words: 0 = d, 1..16 = 16-bit codes (9-bit index, 7 sign bits), 17..18 = two 4-bit scales per 32 weights; table: 512 x 8
void superblock(uint xb, uint p_lo, uint p_hi) {
    float d = unpackHalf2x16(LW(0u)).x;
    for (uint ib = 2u * p_lo; ib < 2u * p_hi; ib++) {
        uint sc = BYTE(LW(17u + (ib >> 2)), ib & 3u);
        for (uint hf = 0u; hf < 2u; hf++) {
            uint qw = LW(1u + 2u * ib + hf);
            float f = d * 0.25 * (0.5 + float((sc >> (4u * hf)) & 15u));
            ACC a = acc_begin(f, 0.0);
            for (uint l = 0u; l < 2u; l++) {
                uint v = (qw >> (16u * l)) & 0xFFFFu;
                acc_dot8s(a, v & 511u, signs8(v >> 9), xb + 32u * ib + 16u * hf + 8u * l);
            }
            acc_end(g_tot, f, a);
        }
    }
}
#else
#define NW 17u
// IQ2_XXS words: 0 = d, then per 32 weights: four index bytes, and four 7-bit sign groups + 4-bit scale; table: 256 x 8
void superblock(uint xb, uint p_lo, uint p_hi) {
    float d = unpackHalf2x16(LW(0u)).x;
    for (uint ib = 2u * p_lo; ib < 2u * p_hi; ib++) {
        uint qw = LW(1u + 2u * ib), sas = LW(2u + 2u * ib);
        float f = d * 0.25 * (0.5 + float(sas >> 28));
        ACC a = acc_begin(f, 0.0);
        for (uint l = 0u; l < 4u; l++) acc_dot8s(a, BYTE(qw, l), signs8((sas >> (7u * l)) & 127u), xb + 32u * ib + 8u * l);
        acc_end(g_tot, f, a);
    }
}
#endif
#else
#error "no weight format selected"
#endif
