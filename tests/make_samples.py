#!/usr/bin/env python3
"""Write files of raw weight blocks for the tests that need no model file.

usage: make_samples.py <directory> [rows]

For each quantised format, random bytes are valid blocks: every bit pattern decodes. Blocks whose
half-precision scale fields happen to be infinite, not a number or huge are dropped, using the gguf
package's decoder to tell, and the rest are written to <directory>/q_<type id>.bin, enough for
<rows> rows of 5120 columns (default 64). tests/test_quant.py --raw then compares gfxi's decoders
with the gguf package on them, and `gfxi test-matvec` the GPU kernels with the scalar decoder.
"""
import os, sys
import numpy as np
import gguf
from gguf import GGMLQuantizationType as QT

COLS = 5120
TYPES = [QT.Q4_0, QT.Q8_0, QT.Q3_K, QT.Q4_K, QT.Q5_K, QT.Q6_K, QT.IQ2_XXS, QT.IQ2_XS, QT.IQ2_S, QT.IQ3_XXS, QT.IQ3_S, QT.IQ4_NL, QT.IQ4_XS, QT.MXFP4]

def main():
    out_dir, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(20261203)
    for qt in TYPES:
        elems, size = gguf.GGML_QUANT_SIZES[qt]
        need = rows * COLS // elems
        kept = np.empty((0, size), dtype=np.uint8)
        try:
            while kept.shape[0] < need:
                blocks = rng.integers(0, 256, size=(2 * need, size), dtype=np.uint8)
                with np.errstate(all="ignore"):
                    w = np.asarray(gguf.quants.dequantize(blocks.reshape(-1), qt), dtype=np.float32).reshape(2 * need, elems)
                sane = np.isfinite(w).all(axis=1) & (np.abs(w).max(axis=1) < 1e4)
                kept = np.concatenate([kept, blocks[sane]])
        except NotImplementedError:
            print(f"skip {qt.name}: the gguf package has no decoder for it")
            continue
        path = os.path.join(out_dir, f"q_{int(qt)}.bin")
        kept[:need].tofile(path)
        print(f"{qt.name}: {need} blocks -> {path}")

if __name__ == "__main__":
    main()
