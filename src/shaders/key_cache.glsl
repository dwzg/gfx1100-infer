// Where a word of the key cache is. The cache is ordered by plane, [kv head][plane][position]
// (a plane: one word of every position's row), so that a wave of neighbouring positions reads
// neighbouring words. KSH (specialisation constant 1) interleaves 2^KSH planes:
// [plane / 2^KSH][position][plane % 2^KSH]. Qwen 4's sparse attention reads blocks of four
// positions that the indexer chose: by plane a block is 16 bytes of each plane's 64-byte line,
// with four planes interleaved it is one line of each four planes.
// Expects pc.stride, the positions a plane has room for.
layout(constant_id = 1) const uint KSH = 0u;
#define KIX(plane, at) ((((plane) >> KSH) * (pc.stride << KSH)) + ((at) << KSH) + ((plane) & ((1u << KSH) - 1u)))
