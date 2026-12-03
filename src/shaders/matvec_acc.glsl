// Included by matvec_q.comp: the accumulator operations the weight formats' decoders are written
// against, in the form each kernel variant needs (one sum per row, one per token of a tile, two
// rows per lane, or decoded weights for the matrix instructions).
// The format code below is written against these operations:
//   ACC a = acc_begin(f, o)        start a block whose weights are f * (code - CODE_BIAS) + o
//   acc_dot4 / acc_mul4(a, ...)    four codes of the block, for four consecutive columns
//   acc_end(g_tot, f, a)           finish the block
//   acc_off16 / acc_off32          the block's constant term, o or -CODE_BIAS * f, over 16 / 32 columns
#ifdef WMMA
float g_tot;                       // unused; keeps the format code identical
ACC acc_begin(float f, float o) { return Enc(f, o - CODE_BIAS * f); }
// Emit four finished weights for columns xb..xb+3 of this lane's row.
void acc_mul4(inout ACC a, vec4 c, uint xb) {
    wbuf[(g_lrow + xb - g_col0) >> 2] = f16vec4(c * a.f + a.o);
}
void acc_dot4(inout ACC a, uint v, uint xb) { acc_mul4(a, vec4(float(v & 0xFFu), float((v >> 8) & 0xFFu), float((v >> 16) & 0xFFu), float(v >> 24)), xb); }
void acc_end(inout float tot, float f, ACC a) {}
void acc_off16(inout float tot, float k, uint b) {}
void acc_off32(inout float tot, float k, uint b) {}
void acc_bias(inout float tot, float f, uint b) {}
void acc_bias32(inout float tot, float f, uint b) {}
#else
ACC g_tot;                         // the row's running result

#if defined(BATCH) && defined(ROWS)
ACC acc_zero() { ACC a; FOR_T A(a) = FT(0.0); return a; }
#else
ACC acc_zero() { ACC a; FOR_T A(a) = 0.0; return a; }
#endif
ACC acc_begin(SCT f, float o) { return acc_zero(); }
// a += four weights (already floats) times four consecutive inputs
#ifdef VLOAD
void acc_mul4(inout ACC a, vec4 f, uint xb) { FOR_T A(a) += dot(f, X4(xb)); }
#elif !(defined(BATCH) && defined(ROWS))
void acc_mul4(inout ACC a, vec4 f, uint xb) { FOR_T A(a) += f.x * X(xb) + f.y * X(xb + 1u) + f.z * X(xb + 2u) + f.w * X(xb + 3u); }
#endif
// four byte-packed unsigned codes
#if !(defined(BATCH) && defined(ROWS))
void acc_dot4(inout ACC a, uint v, uint xb) { acc_mul4(a, vec4(float(v & 0xFFu), float((v >> 8) & 0xFFu), float((v >> 16) & 0xFFu), float(v >> 24)), xb); }
#endif
#ifdef TOK16
// a += sixteen weights times sixteen consecutive inputs, for two tokens at a time: four sums
// that do not wait for one another, and 32 inputs in scalar registers.
#define P4I(f) float p = f.x * x[i0], q = f.x * x[i1], r = f.y * x[i0 + 1u], s = f.y * x[i1 + 1u]; \
               p += f.z * x[i0 + 2u]; q += f.z * x[i1 + 2u]; r += f.w * x[i0 + 3u]; s += f.w * x[i1 + 3u];
#define P4(f, k) p += f.x * x[i0 + k]; q += f.x * x[i1 + k]; r += f.y * x[i0 + k + 1u]; s += f.y * x[i1 + k + 1u]; \
                 p += f.z * x[i0 + k + 2u]; q += f.z * x[i1 + k + 2u]; r += f.w * x[i0 + k + 3u]; s += f.w * x[i1 + k + 3u];
#ifdef XTILE
// The expert tiles take four tokens at a time, 64 inputs in scalar registers: each pair of
// tokens is a trip to the scalar loads' cache and back, and a workgroup's time is the sum of
// those trips (1,152 of them for a tile of 16 and 2,304 columns: 850 us, with the card not busy).
#define Q4I(f) float p = f.x * x[i0], q = f.x * x[i1], r = f.x * x[i2], s = f.x * x[i3]; \
               p += f.y * x[i0 + 1u]; q += f.y * x[i1 + 1u]; r += f.y * x[i2 + 1u]; s += f.y * x[i3 + 1u]; \
               p += f.z * x[i0 + 2u]; q += f.z * x[i1 + 2u]; r += f.z * x[i2 + 2u]; s += f.z * x[i3 + 2u]; \
               p += f.w * x[i0 + 3u]; q += f.w * x[i1 + 3u]; r += f.w * x[i2 + 3u]; s += f.w * x[i3 + 3u];
#define Q4(f, k) p += f.x * x[i0 + k]; q += f.x * x[i1 + k]; r += f.x * x[i2 + k]; s += f.x * x[i3 + k]; \
                 p += f.y * x[i0 + k + 1u]; q += f.y * x[i1 + k + 1u]; r += f.y * x[i2 + k + 1u]; s += f.y * x[i3 + k + 1u]; \
                 p += f.z * x[i0 + k + 2u]; q += f.z * x[i1 + k + 2u]; r += f.z * x[i2 + k + 2u]; s += f.z * x[i3 + k + 2u]; \
                 p += f.w * x[i0 + k + 3u]; q += f.w * x[i1 + k + 3u]; r += f.w * x[i2 + k + 3u]; s += f.w * x[i3 + k + 3u];
void acc_mul16(inout ACC a, vec4 f0, vec4 f1, vec4 f2, vec4 f3, uint xb) {
    for (uint t = 0u; t < T; t += 4u) {
        uint i0 = XOFF(t) + xb, i1 = XOFF(t + 1u) + xb, i2 = XOFF(t + 2u) + xb, i3 = XOFF(t + 3u) + xb;
        Q4I(f0) Q4(f1, 4u) Q4(f2, 8u) Q4(f3, 12u)
        a[t] += p; a[t + 1u] += q; a[t + 2u] += r; a[t + 3u] += s;
    }
}
#else
// An odd tile's last token, alone.
#define S4I(f) float p = f.x * x[i0], r = f.y * x[i0 + 1u]; p += f.z * x[i0 + 2u]; r += f.w * x[i0 + 3u];
#define S4(f, k) p += f.x * x[i0 + k]; r += f.y * x[i0 + k + 1u]; p += f.z * x[i0 + k + 2u]; r += f.w * x[i0 + k + 3u];
void acc_mul16(inout ACC a, vec4 f0, vec4 f1, vec4 f2, vec4 f3, uint xb) {
    for (uint t = 0u; t < (T & ~1u); t += 2u) {
        uint i0 = XOFF(t) + xb, i1 = XOFF(t + 1u) + xb;
        P4I(f0) P4(f1, 4u) P4(f2, 8u) P4(f3, 12u)
        a[t] += p + r; a[t + 1u] += q + s;
    }
#ifdef TODD
    {
        uint i0 = XOFF(T - 1u) + xb;
        S4I(f0) S4(f1, 4u) S4(f2, 8u) S4(f3, 12u)
        a[T - 1u] += p + r;
    }
#endif
}
#endif
vec4 bytes4(uint v) { return vec4(float(v & 0xFFu), float((v >> 8) & 0xFFu), float((v >> 16) & 0xFFu), float(v >> 24)); }
#if defined(BATCH) && defined(ROWS)
// The same for the rows of a lane: f[c] are the weights of column c.
#define P4RI(f) FT p = f[0] * x[i0], q = f[0] * x[i1], r = f[1] * x[i0 + 1u], s = f[1] * x[i1 + 1u]; \
                p += f[2] * x[i0 + 2u]; q += f[2] * x[i1 + 2u]; r += f[3] * x[i0 + 3u]; s += f[3] * x[i1 + 3u];
#define P4R(f, k) p += f[0] * x[i0 + k]; q += f[0] * x[i1 + k]; r += f[1] * x[i0 + k + 1u]; s += f[1] * x[i1 + k + 1u]; \
                  p += f[2] * x[i0 + k + 2u]; q += f[2] * x[i1 + k + 2u]; r += f[3] * x[i0 + k + 3u]; s += f[3] * x[i1 + k + 3u];
FM bytes4r(WT v) { return FM(FT(v & 0xFFu), FT((v >> 8) & 0xFFu), FT((v >> 16) & 0xFFu), FT(v >> 24)); }
#define S4RI(f) FT p = f[0] * x[i0], r = f[1] * x[i0 + 1u]; p += f[2] * x[i0 + 2u]; r += f[3] * x[i0 + 3u];
#define S4R(f, k) p += f[0] * x[i0 + k]; r += f[1] * x[i0 + k + 1u]; p += f[2] * x[i0 + k + 2u]; r += f[3] * x[i0 + k + 3u];
void acc_mul16r(inout ACC a, FM f0, FM f1, FM f2, FM f3, uint xb) {
    for (uint t = 0u; t < (T & ~1u); t += 2u) {
        uint i0 = XOFF(t) + xb, i1 = XOFF(t + 1u) + xb;
        P4RI(f0) P4R(f1, 4u) P4R(f2, 8u) P4R(f3, 12u)
        a[t] += p + r; a[t + 1u] += q + s;
    }
#ifdef TODD
    {
        uint i0 = XOFF(T - 1u) + xb;
        S4RI(f0) S4R(f1, 4u) S4R(f2, 8u) S4R(f3, 12u)
        a[T - 1u] += p + r;
    }
#endif
}
void acc_dot16r(inout ACC a, WT v0, WT v1, WT v2, WT v3, uint xb) { acc_mul16r(a, bytes4r(v0), bytes4r(v1), bytes4r(v2), bytes4r(v3), xb); }
#endif
void acc_dot16(inout ACC a, uint v0, uint v1, uint v2, uint v3, uint xb) { acc_mul16(a, bytes4(v0), bytes4(v1), bytes4(v2), bytes4(v3), xb); }
#endif
void acc_end(inout ACC y_, SCT s, ACC a) { FOR_T A(y_) += s * A(a); }
// a += k * (sum of x over the 16-column block b)      /  over the 32 columns starting at block b
void acc_off16(inout ACC a, SCT k, uint b) { FOR_T A(a) += k * XS(b); }
void acc_off32(inout ACC a, SCT k, uint b) { FOR_T A(a) += k * (XS(b) + XS(b + 1u)); }
// Remove the code bias of a block whose scale is f: a -= CODE_BIAS * f * (block sum of x)
void acc_bias(inout ACC a, SCT f, uint b) { acc_off16(a, -CODE_BIAS * f, b); }
void acc_bias32(inout ACC a, SCT f, uint b) { acc_off32(a, -CODE_BIAS * f, b); }
#endif
