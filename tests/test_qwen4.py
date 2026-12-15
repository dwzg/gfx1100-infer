#!/usr/bin/env python3
"""Qwen 4 without a model file: a tiny random model, checked against an independent forward pass.

usage: test_qwen4.py <path to gfxi> [work directory] [--gpu]

Writes a small Qwen 4 ("qwen4exp") model with random weights as a GGUF file, in the layout
llama.cpp's converter gives the real one (tensor names, keys, the folded norm weights), once whole
and once split into two parts. Then it compares the logits of `gfxi run --device cpu` (the C++
reference, one token at a time) with a forward pass written here in NumPy, over the whole sequence
at once, following the graph llama.cpp builds (src/models/qwen4exp.cpp at the commit that added
Qwen 4, 74e7f44, and the cache's choice of blocks in llama-memory-hybrid-idx.cpp).

The model is small but keeps every part of the real one: four residual streams, delta-net and
attention layers, sparse attention (with a budget of two blocks of four, so prompts of a few dozen
tokens already choose), the n-gram embedding with its end-of-text cut, experts with a shared
expert, and each of the merged tensors llama.cpp may write in some layers and not in others.
Needs only numpy.

With --gpu it also writes a second tiny model, with the sizes the GPU kernels need (heads of 64,
delta-net heads of 128, widths that are multiples of 64, Q8_0 experts and attention matrices), and checks the GPU engine
against the C++ reference on it with `gfxi compare` (on any Vulkan device; GFX_DEVICE picks one),
in batches, one token at a time and with the 8-bit cache.
"""
import math, os, struct, subprocess, sys, tempfile
import numpy as np

# ---------------------------------------------------------------- a GGUF writer (numpy only)

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
T_F32, T_F16, T_Q8_0, T_Q6_K = 0, 1, 8, 14


def q8_0(a):
    """The Q8_0 encoding of the rows of a (a multiple of 32 wide): bytes, and the values they decode to."""
    blocks = a.reshape(-1, 32).astype(np.float32)
    d = (np.abs(blocks).max(axis=1) / 127).astype(np.float16)
    inv = np.where(d.astype(np.float32) > 0, 1 / np.maximum(d.astype(np.float32), 1e-30), 0)
    qs = np.clip(np.round(blocks * inv[:, None]), -127, 127).astype(np.int8)
    raw = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    raw[:, :2] = d.view(np.uint8).reshape(-1, 2)
    raw[:, 2:] = qs.view(np.uint8)
    return raw.tobytes(), (qs.astype(np.float32) * d.astype(np.float32)[:, None]).reshape(a.shape)


class Coded(np.ndarray):
    """Decoded values that carry the bytes they were decoded from (raw)."""


def q6_k(a):
    """A Q6_K encoding of the rows of a (a multiple of 256 wide): the values it decodes to, with the bytes as .raw.
    Blocks of 256: 128 bytes of low nibbles, 64 of high bit pairs, 16 scales, one half-precision factor."""
    w = a.reshape(-1, 16, 16).astype(np.float32)                    # [block][sub-block][16]
    s = np.abs(w).max(axis=2) / 31                                  # a sub-block's step
    d = (s.max(axis=1) / 127).astype(np.float16)
    df = np.maximum(d.astype(np.float32), 1e-30)[:, None]
    sc = np.clip(np.round(s / df), 1, 127).astype(np.int8)
    code = (np.clip(np.round(w / (df * sc)[:, :, None]), -32, 31) + 32).astype(np.uint8).reshape(-1, 2, 4, 32)   # [block][half][quarter][l]
    raw = np.zeros((code.shape[0], 210), dtype=np.uint8)
    for n in range(2):
        for q in range(4):
            c = code[:, n, q, :]
            lo = slice(64 * n + 32 * (q & 1), 64 * n + 32 * (q & 1) + 32)
            raw[:, lo] |= (c & 15) << (4 if q >= 2 else 0)
            raw[:, 128 + 32 * n:128 + 32 * n + 32] |= (c >> 4) << (2 * q)
    raw[:, 192:208] = sc.view(np.uint8)
    raw[:, 208:] = d.view(np.uint8).reshape(-1, 2)
    dec = ((code.reshape(-1, 16, 16).astype(np.float32) - 32) * (d.astype(np.float32)[:, None] * sc)[:, :, None]).reshape(a.shape).view(Coded)
    dec.raw = raw.tobytes()
    return dec


def _str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _value(t, v):
    fmt = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", BOOL: "?", U64: "Q", I64: "q", F64: "d"}
    if t == STR:
        return _str(v)
    if t == ARR:
        et, items = v
        return struct.pack("<IQ", et, len(items)) + b"".join(_value(et, x) for x in items)
    return struct.pack("<" + fmt[t], v)


def write_gguf(path, kv, tensors, align=32):
    """kv: list of (key, type, value); tensors: list of (name, numpy array in GGUF order reversed, type)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, t, v in kv:
        head += _str(k) + struct.pack("<I", t) + _value(t, v)
    blobs, offset = [], 0
    for name, a, tt in tensors:
        data = a.raw if tt == T_Q6_K else q8_0(a)[0] if tt == T_Q8_0 else np.ascontiguousarray(a, dtype=np.float32 if tt == T_F32 else np.float16).tobytes()
        dims = list(reversed(a.shape))
        head += _str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", tt, offset)
        pad = (-len(data)) % align
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    head += b"\0" * ((-len(head)) % align)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)


# ---------------------------------------------------------------- the tiny model

ARCH = "qwen4exp"
N_EMBD, N_LAYER, N_HEAD, N_HEAD_KV, HEAD_DIM, ROPE_DIM, ROPE_BASE = 64, 8, 4, 2, 32, 8, 10000.0
DN_S, DN_HK, DN_HV, DN_CONV = 16, 2, 4, 4
HC, RANK = 4, 8
IDX_H, IDX_D, IDX_TOP, KPOOL = 2, 16, 8, 4
N_EXP, N_USED, FF_EXP, FF_SH = 8, 2, 32, 32
PLE_LAYER, NGRAM, PER_NGRAM, PLE_CONV = 1, 3, 2, 4
PLE_HEADS = (NGRAM - 1) * PER_NGRAM
PLE_HD = N_EMBD // PLE_HEADS
PLE_VOCAB = [97, 89, 83, 79]
PLE_OFFSET = [0, 97, 186, 269]
EPS = 1e-6
RECURRENT = [(i + 1) % 4 != 0 for i in range(N_LAYER)]
EXPERT_TYPE = T_F16
ATTN_TYPE = T_F16   # of the attention's separate query, key and value matrices


def configure_gpu():
    """The sizes of the model for the GPU check (see the head of the file)."""
    global N_EMBD, HEAD_DIM, ROPE_DIM, DN_S, RANK, IDX_H, IDX_D, N_EXP, N_USED, FF_EXP, FF_SH, PLE_HD, EXPERT_TYPE, ATTN_TYPE
    N_EMBD, HEAD_DIM, ROPE_DIM, DN_S, RANK = 256, 64, 16, 128, 16
    IDX_H, IDX_D = 4, 64
    N_EXP, N_USED, FF_EXP, FF_SH = 16, 4, 64, 64
    PLE_HD = N_EMBD // PLE_HEADS
    EXPERT_TYPE = T_Q8_0
    # Q8_0: a single token's products are then recorded beside the indexer's steps, the query's in pieces
    ATTN_TYPE = T_Q8_0


SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def byte_alphabet():
    """GPT-2's printable stand-ins for the 256 byte values."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for _, c in sorted(zip(bs, cs))]


VOCAB = byte_alphabet() + SPECIALS
N_VOCAB = len(VOCAB)
EOS = VOCAB.index("<|endoftext|>")


VISION_SPECIALS = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
SECTIONS = [2, 1, 1]   # rotary pairs by time, row and column (rope.dimension_sections), interleaved t h w t ...


def make_model(seed=20261204, mtp=False, vision=False):
    """mtp: with a multi-token-prediction block, one more (attention) layer and its own tensors, after the trunk's.
    vision: with the image tokens in the vocabulary (after the others) and the n-gram id of an image."""
    vocab = VOCAB + (VISION_SPECIALS if vision else [])
    rng = np.random.default_rng(seed)
    W = {}   # name -> (array, type); arrays shaped as numpy sees them (outermost first)

    def mat(name, n_out, n_in, t=T_F16, scale=1.0):
        a = (rng.standard_normal((n_out, n_in)) * scale / np.sqrt(n_in)).astype(np.float32)
        if t == T_F16:
            a = a.astype(np.float16).astype(np.float32)
        if t == T_Q8_0:
            a = q8_0(a)[1]
        W[name] = (a, t)

    def experts(name, *shape, scale):
        a = rng.standard_normal(shape).astype(np.float16).astype(np.float32) / scale
        if EXPERT_TYPE == T_Q8_0:
            a = q8_0(a)[1]
        W[name] = (a, EXPERT_TYPE)

    def vec(name, n, base=1.0, scale=0.1):
        W[name] = ((base + scale * rng.standard_normal(n)).astype(np.float32), T_F32)

    hc_dim = HC * N_EMBD
    W["token_embd.weight"] = (rng.standard_normal((len(vocab), N_EMBD)).astype(np.float16).astype(np.float32), T_F16)
    mat("output.weight", len(vocab), N_EMBD)
    if mtp and N_EMBD % 256 == 0:
        # Q6_K, as the real file's: the engine then takes the block's guess through a coarse projection
        W["output.weight"] = (q6_k(W["output.weight"][0]), T_Q6_K)
    vec("output_hc_norm.weight", hc_dim)
    mat("output_hc_down.weight", RANK, hc_dim)
    mat("output_hc_up.weight", hc_dim, RANK)
    rows = PLE_OFFSET[-1] + PLE_VOCAB[-1] + 5   # the converter may pad the table
    W["per_layer_token_embd.weight"] = (rng.standard_normal((rows, PLE_HD)).astype(np.float16).astype(np.float32), T_F16)

    conv_dim = 2 * DN_S * DN_HK + DN_S * DN_HV
    recurrent = RECURRENT + ([False] if mtp else [])
    for il in range(len(recurrent)):
        p = f"blk.{il}."
        merged = il % 2 == 0   # the merged tensors in even layers, the separate ones in odd layers
        for blk in ("hc_attn", "hc_ffn"):
            vec(p + blk + "_norm.weight", hc_dim)
            mat(p + blk + "_up.weight", hc_dim, RANK)
            if merged:
                mat(p + blk + "_down_inject.weight", RANK + HC, hc_dim)
            else:
                mat(p + blk + "_down.weight", RANK, hc_dim)
                mat(p + blk + "_inject.weight", HC, hc_dim)
        if recurrent[il]:
            if merged:
                mat(p + "attn_qkv_gate.weight", conv_dim + DN_S * DN_HV, N_EMBD)
                mat(p + "ssm_beta_alpha.weight", 2 * DN_HV, N_EMBD)
            else:
                mat(p + "attn_qkv.weight", conv_dim, N_EMBD)
                mat(p + "attn_gate.weight", DN_S * DN_HV, N_EMBD)
                mat(p + "ssm_beta.weight", DN_HV, N_EMBD)
                mat(p + "ssm_alpha.weight", DN_HV, N_EMBD)
            W[p + "ssm_conv1d.weight"] = ((0.5 * rng.standard_normal((conv_dim, DN_CONV))).astype(np.float32), T_F32)
            vec(p + "ssm_dt.bias", DN_HV, 0.0, 0.5)
            W[p + "ssm_a"] = ((-np.exp(0.5 * rng.standard_normal(DN_HV))).astype(np.float32), T_F32)
            vec(p + "ssm_norm.weight", DN_S)
            mat(p + "ssm_out.weight", N_EMBD, DN_S * DN_HV)
        else:
            q_out, kv_out = N_HEAD * HEAD_DIM * 2, N_HEAD_KV * HEAD_DIM
            if il == 3:
                mat(p + "attn_qkv.weight", q_out + 2 * kv_out, N_EMBD)
            else:
                mat(p + "attn_q.weight", q_out, N_EMBD, ATTN_TYPE)
                mat(p + "attn_k.weight", kv_out, N_EMBD, ATTN_TYPE)
                mat(p + "attn_v.weight", kv_out, N_EMBD, ATTN_TYPE)
            mat(p + "attn_output.weight", N_EMBD, N_HEAD * HEAD_DIM)
            vec(p + "attn_q_norm.weight", HEAD_DIM)
            vec(p + "attn_k_norm.weight", HEAD_DIM)
            mat(p + "indexer.q_proj.weight", IDX_H * IDX_D, N_EMBD, scale=3.0)
            mat(p + "indexer.k_proj.weight", IDX_D, N_EMBD, scale=3.0)
            vec(p + "indexer.q_norm.weight", IDX_D)
            vec(p + "indexer.k_norm.weight", IDX_D)
        if il == PLE_LAYER:
            mat(p + "ple_key.weight", hc_dim, N_EMBD)
            mat(p + "ple_value.weight", N_EMBD, N_EMBD)
            vec(p + "ple_norm_key.weight", hc_dim)
            vec(p + "ple_norm_query.weight", hc_dim)
            vec(p + "ple_norm_conv.weight", hc_dim)
            W[p + "ple_conv1d.weight"] = ((0.5 * rng.standard_normal((hc_dim, PLE_CONV))).astype(np.float32), T_F32)
        mat(p + "ffn_gate_inp.weight", N_EXP, N_EMBD, T_F32, scale=3.0)
        if merged:
            experts(p + "ffn_gate_up_exps.weight", N_EXP, 2 * FF_EXP, N_EMBD, scale=8)
        else:
            experts(p + "ffn_gate_exps.weight", N_EXP, FF_EXP, N_EMBD, scale=8)
            experts(p + "ffn_up_exps.weight", N_EXP, FF_EXP, N_EMBD, scale=8)
        experts(p + "ffn_down_exps.weight", N_EXP, N_EMBD, FF_EXP, scale=6)
        vec(p + "ffn_gate_inp_shexp.weight", N_EMBD, 0.0, 0.3)
        mat(p + "ffn_gate_shexp.weight", FF_SH, N_EMBD)
        mat(p + "ffn_up_shexp.weight", FF_SH, N_EMBD)
        mat(p + "ffn_down_shexp.weight", N_EMBD, FF_SH)

    if mtp:
        p = f"blk.{N_LAYER}.nextn."
        mat(p + "eh_proj.weight", N_EMBD, 2 * N_EMBD)
        vec(p + "enorm.weight", N_EMBD)
        vec(p + "hnorm.weight", hc_dim)
        vec(p + "hc_head_norm.weight", hc_dim)
        mat(p + "hc_head_down.weight", RANK, hc_dim)
        mat(p + "hc_head_up.weight", hc_dim, RANK)
    mult = [int(x) for x in rng.integers(1 << 40, 1 << 45, size=NGRAM)]
    kv = [
        ("general.architecture", STR, ARCH),
        ("general.name", STR, "tiny-qwen4-test"),
        ("general.alignment", U32, 32),
        (f"{ARCH}.block_count", U32, len(recurrent)),
        (f"{ARCH}.nextn_predict_layers", U32, 1 if mtp else 0),
        (f"{ARCH}.context_length", U32, 4096),
        (f"{ARCH}.embedding_length", U32, N_EMBD),
        (f"{ARCH}.attention.head_count", U32, N_HEAD),
        (f"{ARCH}.attention.head_count_kv", U32, N_HEAD_KV),
        (f"{ARCH}.attention.key_length", U32, HEAD_DIM),
        (f"{ARCH}.attention.value_length", U32, HEAD_DIM),
        (f"{ARCH}.attention.layer_norm_rms_epsilon", F32, EPS),
        (f"{ARCH}.rope.freq_base", F32, ROPE_BASE),
        (f"{ARCH}.rope.dimension_count", U32, ROPE_DIM),
        (f"{ARCH}.rope.dimension_sections", ARR, (I32, SECTIONS + [0])),
        (f"{ARCH}.full_attention_interval", U32, 4),
        (f"{ARCH}.ssm.conv_kernel", U32, DN_CONV),
        (f"{ARCH}.ssm.state_size", U32, DN_S),
        (f"{ARCH}.ssm.group_count", U32, DN_HK),
        (f"{ARCH}.ssm.time_step_rank", U32, DN_HV),
        (f"{ARCH}.ssm.inner_size", U32, DN_S * DN_HV),
        (f"{ARCH}.hyper_connection.count", U32, HC),
        (f"{ARCH}.hyper_connection.low_rank", U32, RANK),
        (f"{ARCH}.attention.indexer.head_count", U32, IDX_H),
        (f"{ARCH}.attention.indexer.key_length", U32, IDX_D),
        (f"{ARCH}.attention.indexer.top_k", U32, IDX_TOP),
        (f"{ARCH}.attention.compress_ratios", ARR, (U32, [0 if r else KPOOL for r in recurrent])),
        (f"{ARCH}.expert_count", U32, N_EXP),
        (f"{ARCH}.expert_used_count", U32, N_USED),
        (f"{ARCH}.expert_feed_forward_length", U32, FF_EXP),
        (f"{ARCH}.expert_shared_feed_forward_length", U32, FF_SH),
        (f"{ARCH}.ple.layers", ARR, (U32, [PLE_LAYER])),
        (f"{ARCH}.ple.ngram_size", U32, NGRAM),
        (f"{ARCH}.ple.heads_per_ngram", U32, PER_NGRAM),
        (f"{ARCH}.ple.conv_kernel", U32, PLE_CONV),
        (f"{ARCH}.ple.eos_token_id", U32, EOS),
        (f"{ARCH}.ple.layer_multipliers", ARR, (U64, mult)),
        (f"{ARCH}.ple.head_offsets", ARR, (U64, PLE_OFFSET)),
        (f"{ARCH}.ple.head_vocab_sizes", ARR, (U64, PLE_VOCAB)),
        (f"{ARCH}.embedding_length_per_layer_input", U32, PLE_HD),
        ("tokenizer.ggml.model", STR, "gpt2"),
        ("tokenizer.ggml.pre", STR, "qwen4"),
        ("tokenizer.ggml.tokens", ARR, (STR, vocab)),
        ("tokenizer.ggml.token_type", ARR, (I32, [1] * 256 + [3] * (len(vocab) - 256))),
        ("tokenizer.ggml.merges", ARR, (STR, [])),
        ("tokenizer.ggml.eos_token_id", U32, VOCAB.index("<|im_end|>")),
    ]
    if vision:
        kv.append((f"{ARCH}.ple.image_token_id", U32, vocab.index("<|image_pad|>")))
    return W, kv, mult


def save(W, kv, path, parts=1):
    tensors = [(k, a, t) for k, (a, t) in W.items()]
    if parts == 1:
        write_gguf(path, kv, tensors)
        return path
    # as llama.cpp's gguf-split: the metadata in the first part, the tensors spread over the parts
    base = path[:-5]
    cut = len(tensors) // 2
    names = []
    for i, chunk in enumerate([tensors[:cut], tensors[cut:]]):
        split = [("split.no", U16, i), ("split.count", U16, 2), ("split.tensors.count", I32, len(tensors))]
        name = f"{base}-{i + 1:05d}-of-00002.gguf"
        write_gguf(name, (kv if i == 0 else []) + split, chunk)
        names.append(name)
    return names[0]


# ---------------------------------------------------------------- the forward pass, after llama.cpp's graph

def rms(x, w=None):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return y if w is None else y * w


silu = lambda x: x / (1 + np.exp(-x))
sigm = lambda x: 1 / (1 + np.exp(-x))


def rope(x, pos):
    """x [..., T, heads, dim] with pos [T]: neox pairs (i, i + ROPE_DIM/2) of the leading ROPE_DIM dimensions.
    With pos [T, 3] (time, row, column: an image's tokens), pair i turns by the one Hugging Face's
    apply_interleaved_mrope gives it: the row for i = 1, 4, ... below 3 SECTIONS[1], the column for
    i = 2, 5, ... below 3 SECTIONS[2], else the time."""
    half = ROPE_DIM // 2
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim == 2:
        which = [1 if i % 3 == 1 and i < 3 * SECTIONS[1] else 2 if i % 3 == 2 and i < 3 * SECTIONS[2] else 0 for i in range(half)]
        pos = pos[:, which]
    else:
        pos = pos[:, None]
    theta = pos * ROPE_BASE ** (-2.0 * np.arange(half) / ROPE_DIM)
    c, s = np.cos(theta)[:, None, :], np.sin(theta)[:, None, :]
    y = x.copy()
    x0, x1 = x[..., :half], x[..., half:ROPE_DIM]
    y[..., :half] = x0 * c - x1 * s
    y[..., half:ROPE_DIM] = x0 * s + x1 * c
    return y


def get(W, name):
    return W[name][0].astype(np.float64) if name in W else None


def hc_mix(W, res, prefix, inject=True):
    T = res.shape[0]
    xn = rms(res, get(W, prefix + "_norm.weight").reshape(HC, N_EMBD)).reshape(T, HC * N_EMBD)
    if prefix + "_down_inject.weight" in W:
        lo_inj = xn @ get(W, prefix + "_down_inject.weight").T / HC
        lo, inj = lo_inj[:, :RANK], lo_inj[:, RANK:]
    else:
        lo = xn @ get(W, prefix + "_down.weight").T / HC
        inj = xn @ get(W, prefix + "_inject.weight").T / HC if inject else None
    gate = silu(lo) @ get(W, prefix + "_up.weight").T
    mixed = (xn * sigm(gate)).reshape(T, HC, N_EMBD).mean(axis=1)
    return mixed, inj


def hc_combine(res, out, inj):
    return res + out[:, None, :] * (2 * sigm(inj))[:, :, None]


def ngram_rows(tokens, mult):
    rows = []
    for i, tok in enumerate(tokens):
        ctx, cut = [tok], False
        for s in range(1, NGRAM):
            t = tokens[i - s] if i - s >= 0 and not cut else -1
            cut = cut or t < 0 or t == EOS
            ctx.append(EOS if cut else t)
        r = []
        for n in range(2, NGRAM + 1):
            mixed = (ctx[0] * mult[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * mult[j]) & 0xFFFFFFFFFFFFFFFF
            for g in range(PER_NGRAM):
                h = (n - 2) * PER_NGRAM + g
                r.append(mixed % PLE_VOCAB[h] + PLE_OFFSET[h])
        rows.append(r)
    return np.array(rows)


def ple(W, res, tokens, mult, il):
    p = f"blk.{il}."
    T = len(tokens)
    emb = get(W, "per_layer_token_embd.weight")[ngram_rows(tokens, mult)].reshape(T, PLE_HEADS * PLE_HD)
    key = rms((emb @ get(W, p + "ple_key.weight").T).reshape(T, HC, N_EMBD), get(W, p + "ple_norm_key.weight").reshape(HC, N_EMBD))
    value = emb @ get(W, p + "ple_value.weight").T
    query = rms(res, get(W, p + "ple_norm_query.weight").reshape(HC, N_EMBD))
    s = (key * query).sum(-1) / np.sqrt(N_EMBD)
    gate = sigm(np.sign(s) * np.sqrt(np.clip(np.abs(s), 1e-6, None)))
    gated = value[:, None, :] * gate[:, :, None]
    normed = rms(gated, get(W, p + "ple_norm_conv.weight").reshape(HC, N_EMBD)).reshape(T, HC * N_EMBD)
    # out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k) * dilation], zeros before the start
    w = get(W, p + "ple_conv1d.weight")   # [channel, K]
    out = np.zeros_like(normed)
    for k in range(PLE_CONV):
        shift = (PLE_CONV - 1 - k) * NGRAM
        if shift < T:
            out[shift:] += normed[: T - shift] * w[:, k]
    return res + gated + silu(out).reshape(T, HC, N_EMBD)


def delta_net(W, h, il):
    p = f"blk.{il}."
    T = h.shape[0]
    conv_dim, vdim = 2 * DN_S * DN_HK, DN_S * DN_HV
    conv_dim += vdim
    if p + "attn_qkv_gate.weight" in W:
        qkvz = h @ get(W, p + "attn_qkv_gate.weight").T
        mixed, z = qkvz[:, :conv_dim], qkvz[:, conv_dim:]
    else:
        mixed, z = h @ get(W, p + "attn_qkv.weight").T, h @ get(W, p + "attn_gate.weight").T
    if p + "ssm_beta_alpha.weight" in W:
        ba = h @ get(W, p + "ssm_beta_alpha.weight").T
        beta, alpha = ba[:, :DN_HV], ba[:, DN_HV:]
    else:
        beta, alpha = h @ get(W, p + "ssm_beta.weight").T, h @ get(W, p + "ssm_alpha.weight").T
    beta = sigm(beta)
    g = np.log1p(np.exp(alpha + get(W, p + "ssm_dt.bias"))) * get(W, p + "ssm_a")
    w = get(W, p + "ssm_conv1d.weight")
    conv = np.zeros_like(mixed)
    for k in range(DN_CONV):
        shift = DN_CONV - 1 - k
        if shift < T:
            conv[shift:] += mixed[: T - shift] * w[:, k]
    conv = silu(conv)
    kd = DN_S * DN_HK
    q = conv[:, :kd].reshape(T, DN_HK, DN_S)
    k = conv[:, kd : 2 * kd].reshape(T, DN_HK, DN_S)
    v = conv[:, 2 * kd :].reshape(T, DN_HV, DN_S)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + EPS)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + EPS)
    S = np.zeros((DN_HV, DN_S, DN_S))   # S[h][i][j]: key dimension i, value dimension j
    out = np.zeros((T, DN_HV, DN_S))
    for t in range(T):
        for hv in range(DN_HV):
            qh, kh = q[t, hv % DN_HK], k[t, hv % DN_HK]   # ggml repeats the key heads, it does not interleave them
            S[hv] *= np.exp(g[t, hv])
            delta = (v[t, hv] - kh @ S[hv]) * beta[t, hv]
            S[hv] += np.outer(kh, delta)
            out[t, hv] = (qh @ S[hv]) / np.sqrt(DN_S)
    out = rms(out, get(W, p + "ssm_norm.weight")) * sigm(z.reshape(T, DN_HV, DN_S))
    return out.reshape(T, vdim) @ get(W, p + "ssm_out.weight").T


def qsa_mask(W, h, il, pos=None):
    """The positions each query attends to: llama.cpp's build_qsa_sel with the cache's block layout."""
    p = f"blk.{il}."
    T = h.shape[0]
    pos = np.arange(T) if pos is None else pos
    k_raw = h @ get(W, p + "indexer.k_proj.weight").T
    n_pool = T // KPOOL
    pooled = rms(k_raw[: n_pool * KPOOL].reshape(n_pool, KPOOL, IDX_D).mean(axis=1), get(W, p + "indexer.k_norm.weight"))
    pooled = rope(pooled[:, None, :], pos[: n_pool * KPOOL : KPOOL])[:, 0, :]   # rotated to the block's first position
    q = rms((h @ get(W, p + "indexer.q_proj.weight").T).reshape(T, IDX_H, IDX_D), get(W, p + "indexer.q_norm.weight"))
    q = rope(q, pos)
    score = np.maximum(np.einsum("thd,bd->thb", q, pooled), 0).sum(1) / np.sqrt(IDX_D)
    n_top = min(n_pool, IDX_TOP // KPOOL)
    mask = np.full((T, T), -np.inf)
    for t in range(T):
        visible = (t + 1) // KPOOL   # blocks that end at or before the token
        s = np.where(np.arange(n_pool) < visible, score[t], -np.inf)
        for b in np.argsort(-s, kind="stable")[:n_top]:
            if np.isfinite(s[b]):
                mask[t, b * KPOOL : (b + 1) * KPOOL] = 0
        for k in range((t + 1) % KPOOL):   # the token's unfinished block
            mask[t, t - k] = 0
    return mask


def attention(W, h, il, pos=None):
    p = f"blk.{il}."
    T = h.shape[0]
    pos = np.arange(T) if pos is None else pos
    q_out, kv_out = N_HEAD * HEAD_DIM * 2, N_HEAD_KV * HEAD_DIM
    if p + "attn_qkv.weight" in W:
        qkv = h @ get(W, p + "attn_qkv.weight").T
        qf, k, v = qkv[:, :q_out], qkv[:, q_out : q_out + kv_out], qkv[:, q_out + kv_out :]
    else:
        qf, k, v = h @ get(W, p + "attn_q.weight").T, h @ get(W, p + "attn_k.weight").T, h @ get(W, p + "attn_v.weight").T
    qf = qf.reshape(T, N_HEAD, 2 * HEAD_DIM)
    q, gate = qf[..., :HEAD_DIM], qf[..., HEAD_DIM:]
    q = rope(rms(q, get(W, p + "attn_q_norm.weight")), pos)
    k = rope(rms(k.reshape(T, N_HEAD_KV, HEAD_DIM), get(W, p + "attn_k_norm.weight")), pos)
    v = v.reshape(T, N_HEAD_KV, HEAD_DIM)
    mask = qsa_mask(W, h, il, pos)
    out = np.zeros((T, N_HEAD, HEAD_DIM))
    for hh in range(N_HEAD):
        kv = hh // (N_HEAD // N_HEAD_KV)
        a = q[:, hh] @ k[:, kv].T / np.sqrt(HEAD_DIM) + mask
        a = np.exp(a - a.max(-1, keepdims=True))
        out[:, hh] = (a / a.sum(-1, keepdims=True)) @ v[:, kv]
    out = out * sigm(gate)
    return out.reshape(T, N_HEAD * HEAD_DIM) @ get(W, p + "attn_output.weight").T


def moe(W, h, il):
    p = f"blk.{il}."
    T = h.shape[0]
    logits = h @ get(W, p + "ffn_gate_inp.weight").T
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    out = np.zeros((T, N_EMBD))
    down = get(W, p + "ffn_down_exps.weight")
    if p + "ffn_gate_up_exps.weight" in W:
        gu = get(W, p + "ffn_gate_up_exps.weight")
        gate, up = gu[:, :FF_EXP], gu[:, FF_EXP:]
    else:
        gate, up = get(W, p + "ffn_gate_exps.weight"), get(W, p + "ffn_up_exps.weight")
    for t in range(T):
        sel = np.argsort(-probs[t], kind="stable")[:N_USED]
        w = probs[t, sel] / max(probs[t, sel].sum(), 6.103515625e-5)
        for e, we in zip(sel, w):
            out[t] += we * (down[e] @ (silu(gate[e] @ h[t]) * (up[e] @ h[t])))
    shared = (silu(h @ get(W, p + "ffn_gate_shexp.weight").T) * (h @ get(W, p + "ffn_up_shexp.weight").T)) @ get(W, p + "ffn_down_shexp.weight").T
    return out + shared * sigm(h @ get(W, p + "ffn_gate_inp_shexp.weight"))[:, None]


def forward(W, tokens, mult, streams=False, images=None):
    """images: (rows, pos) for a prompt with images: an embedding row where an image's token is (None
    elsewhere; tokens holds <|image_pad|> there, which the n-gram embedding reads) and the positions [T, 3]."""
    T = len(tokens)
    emb = get(W, "token_embd.weight")[tokens]
    pos = None
    if images:
        rows, pos = images
        emb = np.array([r if r is not None else e for r, e in zip(rows, emb)])
    res = np.repeat(emb[:, None, :], HC, axis=1)
    for il in range(N_LAYER):
        if il == PLE_LAYER:
            res = ple(W, res, tokens, mult, il)
        h, inj = hc_mix(W, res, f"blk.{il}.hc_attn")
        res = hc_combine(res, delta_net(W, h, il) if RECURRENT[il] else attention(W, h, il, pos), inj)
        h, inj = hc_mix(W, res, f"blk.{il}.hc_ffn")
        res = hc_combine(res, moe(W, h, il), inj)
    if streams:
        return res   # [T, HC, N_EMBD]: what the prediction block reads, one position back
    h, _ = hc_mix(W, res, "output_hc", inject=False)
    return h @ get(W, "output.weight").T   # [T, vocab]


def mtp_logits(W, tokens, mult):
    """The multi-token-prediction block: at each position, its logits for the token after the next."""
    il, p = N_LAYER, f"blk.{N_LAYER}.nextn."
    res = forward(W, tokens, mult, streams=True)
    before = np.concatenate([np.zeros_like(res[:1]), res[:-1]])   # the trunk's streams one position back; nothing at the start
    e = rms(get(W, "token_embd.weight")[tokens], get(W, p + "enorm.weight"))
    h = rms(before, get(W, p + "hnorm.weight").reshape(HC, N_EMBD))
    x = np.concatenate([np.repeat(e[:, None, :], HC, axis=1), h], axis=-1) @ get(W, p + "eh_proj.weight").T
    h, inj = hc_mix(W, x, f"blk.{il}.hc_attn")
    x = hc_combine(x, attention(W, h, il), inj)
    h, inj = hc_mix(W, x, f"blk.{il}.hc_ffn")
    x = hc_combine(x, moe(W, h, il), inj)
    h, _ = hc_mix(W, x, p + "hc_head", inject=False)
    return h @ get(W, "output.weight").T


# ---------------------------------------------------------------- images: a tiny vision tower and where its tokens sit

# Qwen 4's tower is Qwen3-VL's (llama.cpp's mmproj "qwen3vl_merger"); this one is small, with the same parts.
# Its card kernels take heads of 72 (as the real one's) and widths that are multiples of 64 only, so the GPU
# check has a tower of eight such heads.
V_LAYERS, V_PATCH, V_SIDE, V_EPS = 2, 4, 4, 1e-6
V_UNIT = 2 * V_PATCH   # the side of a token's square of pixels (2 x 2 patches merged)
V_SIZES = {False: (32, 2, 48), True: (576, 8, 96)}   # card kernels -> (width, heads, feed-forward width)


def make_vision(out_dim, card=False, seed=20261215):
    """The tower's weights in the mmproj's layout and names, and its metadata."""
    V_EMBD, V_HEADS, V_FF = V_SIZES[card]
    rng = np.random.default_rng(seed)
    V = {}

    def t(name, shape, scale, kind=T_F16, base=0.0):
        a = (base + scale * rng.standard_normal(shape)).astype(np.float32)
        V[name] = (a.astype(np.float16).astype(np.float32) if kind == T_F16 else a, kind)

    n, P = V_EMBD, V_PATCH
    t("v.patch_embd.weight", (n, 3, P, P), 0.2)
    t("v.patch_embd.weight.1", (n, 3, P, P), 0.2)
    t("v.patch_embd.bias", (n,), 0.1, T_F32)
    t("v.position_embd.weight", (V_SIDE * V_SIDE, n), 0.5)
    for il in range(V_LAYERS):
        p = f"v.blk.{il}."
        for norm in ("ln1", "ln2"):
            t(p + norm + ".weight", (n,), 0.1, T_F32, 1.0)
            t(p + norm + ".bias", (n,), 0.1, T_F32)
        t(p + "attn_qkv.weight", (3 * n, n), 1 / np.sqrt(n))
        t(p + "attn_qkv.bias", (3 * n,), 0.1, T_F32)
        t(p + "attn_out.weight", (n, n), 1 / np.sqrt(n))
        t(p + "attn_out.bias", (n,), 0.1, T_F32)
        t(p + "ffn_up.weight", (V_FF, n), 1 / np.sqrt(n))
        t(p + "ffn_up.bias", (V_FF,), 0.1, T_F32)
        t(p + "ffn_down.weight", (n, V_FF), 1 / np.sqrt(V_FF))
        t(p + "ffn_down.bias", (n,), 0.1, T_F32)
    t("v.post_ln.weight", (n,), 0.1, T_F32, 1.0)
    t("v.post_ln.bias", (n,), 0.1, T_F32)
    t("mm.0.weight", (4 * n, 4 * n), 1 / np.sqrt(4 * n))
    t("mm.0.bias", (4 * n,), 0.1, T_F32)
    t("mm.2.weight", (out_dim, 4 * n), 1 / np.sqrt(4 * n))
    t("mm.2.bias", (out_dim,), 0.1, T_F32)
    kv = [
        ("general.architecture", STR, "clip"),
        ("general.name", STR, "tiny-qwen4-vision-test"),
        ("general.alignment", U32, 32),
        ("clip.has_vision_encoder", BOOL, True),
        ("clip.projector_type", STR, "qwen3vl_merger"),
        ("clip.vision.embedding_length", U32, n),
        ("clip.vision.attention.head_count", U32, V_HEADS),
        ("clip.vision.feed_forward_length", U32, V_FF),
        ("clip.vision.block_count", U32, V_LAYERS),
        ("clip.vision.patch_size", U32, P),
        ("clip.vision.spatial_merge_size", U32, 2),
        ("clip.vision.projection_dim", U32, out_dim),
        ("clip.vision.attention.layer_norm_epsilon", F32, V_EPS),
        ("clip.vision.image_min_pixels", U32, V_UNIT * V_UNIT),   # small images stay as they are
        ("clip.vision.image_mean", ARR, (F32, [0.5, 0.5, 0.5])),
        ("clip.vision.image_std", ARR, (F32, [0.5, 0.5, 0.5])),
    ]
    return V, kv


def layer_norm(x, w, b):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + V_EPS) * w + b


def vision_forward(V, img, heads=2):
    """img [H, W, 3] uint8, of a size the tower takes as it is: its embeddings [gh * gw, out], row by row.
    After Hugging Face transformers (Qwen2VLImageProcessor, Qwen3VLVisionModel), written from there."""
    g = lambda name: get(V, name)
    H, Wd = img.shape[:2]
    n = V["v.post_ln.weight"][0].shape[0]
    P, M, hd, V_HEADS = V_PATCH, 2, n // heads, heads
    gh, gw = H // P, Wd // P   # in patches
    # The processor: rescale and normalise, a still image is two frames, then cut as its reshape and transpose do.
    x = ((img.astype(np.float64) / 255) - 0.5) / 0.5
    frames = np.repeat(x.transpose(2, 0, 1)[None], 2, axis=0)   # [temporal 2, C, H, W]
    p = frames.reshape(1, 2, 3, gh // M, M, P, gw // M, M, P).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh * gw, 3 * 2 * P * P)
    # The patch embedding: a convolution over (C, T, P, P), its two temporal kernels stored apart.
    conv = np.stack([g("v.patch_embd.weight"), g("v.patch_embd.weight.1")], axis=2)   # [n, C, T, P, P]
    h = p @ conv.reshape(n, -1).T + g("v.patch_embd.bias")
    # The learned positions, resampled (fast_pos_embed_interpolate), in the merged order.
    hi, wi = np.linspace(0, V_SIDE - 1, gh), np.linspace(0, V_SIDE - 1, gw)
    hf, wf = hi.astype(int), wi.astype(int)
    hc_, wc = np.minimum(hf + 1, V_SIDE - 1), np.minimum(wf + 1, V_SIDE - 1)
    dh, dw = hi - hf, wi - wf
    table = g("v.position_embd.weight")
    pe = sum(table[(a[:, None] * V_SIDE + b[None, :]).ravel()] * (wa[:, None] * wb[None, :]).ravel()[:, None]
             for a, wa in ((hf, 1 - dh), (hc_, dh)) for b, wb in ((wf, 1 - dw), (wc, dw)))
    h = h + pe.reshape(gh // M, M, gw // M, M, n).transpose(0, 2, 1, 3, 4).reshape(-1, n)
    # 2-D rotary embedding (rot_pos_emb): the first quarter of a head's pairs turn by the row, the next by the column.
    rows = np.arange(gh)[:, None].repeat(gw, 1).reshape(gh // M, M, gw // M, M).transpose(0, 2, 1, 3).ravel()
    cols = np.arange(gw)[None, :].repeat(gh, 0).reshape(gh // M, M, gw // M, M).transpose(0, 2, 1, 3).ravel()
    inv = 1.0 / 10000 ** (np.arange(0, hd // 2, 2) / (hd // 2))
    ang = np.concatenate([rows[:, None] * inv, cols[:, None] * inv], axis=1)
    ang = np.concatenate([ang, ang], axis=1)   # [patches, hd]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    rot = lambda q: q * cos + np.concatenate([-q[..., hd // 2:], q[..., : hd // 2]], axis=-1) * sin
    gelu_tanh = lambda u: 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u ** 3)))
    T = h.shape[0]
    for il in range(V_LAYERS):
        b = f"v.blk.{il}."
        qkv = (layer_norm(h, g(b + "ln1.weight"), g(b + "ln1.bias")) @ g(b + "attn_qkv.weight").T + g(b + "attn_qkv.bias")).reshape(T, 3, V_HEADS, hd)
        q, k, v = rot(qkv[:, 0]), rot(qkv[:, 1]), qkv[:, 2]
        a = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd)
        a = np.exp(a - a.max(-1, keepdims=True))
        o = np.einsum("hts,shd->thd", a / a.sum(-1, keepdims=True), v).reshape(T, n)
        h = h + o @ g(b + "attn_out.weight").T + g(b + "attn_out.bias")
        u = gelu_tanh(layer_norm(h, g(b + "ln2.weight"), g(b + "ln2.bias")) @ g(b + "ffn_up.weight").T + g(b + "ffn_up.bias"))
        h = h + u @ g(b + "ffn_down.weight").T + g(b + "ffn_down.bias")
    # The merger: a norm per patch, four patches side by side, two maps with the exact GELU between them.
    m = layer_norm(h, g("v.post_ln.weight"), g("v.post_ln.bias")).reshape(-1, 4 * n) @ g("mm.0.weight").T + g("mm.0.bias")
    m = 0.5 * m * (1 + np.vectorize(math.erf)(m / np.sqrt(2)))
    return m @ g("mm.2.weight").T + g("mm.2.bias")


def write_png(path, img):
    """8-bit RGB, unfiltered."""
    import zlib
    H, Wd = img.shape[:2]
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\0" + img[y].tobytes() for y in range(H))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", Wd, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def with_images(ids, pad, grids, embeds):
    """Each <|image_pad|> of ids becomes its image's tokens (as many as its grid has): the token
    list (the pad again there, which the n-gram embedding reads), the embedding rows and the
    positions of Hugging Face's get_rope_index. An image's tokens are at (start, start + row,
    start + column); the text after it goes on at start + its larger side."""
    tokens, rows, pos, nxt, k = [], [], [], 0, 0
    for t in ids:
        if t != pad:
            tokens.append(t), rows.append(None), pos.append((nxt, nxt, nxt))
            nxt += 1
            continue
        (gw, gh), e = grids[k], embeds[k]
        k += 1
        for r in range(gh):
            for c in range(gw):
                tokens.append(pad), rows.append(e[r * gw + c]), pos.append((nxt, nxt + r, nxt + c))
        nxt += max(gw, gh)
    return tokens, (rows, np.array(pos))


IMAGES = {"wide": (16, 24), "tall": (32, 16)}   # (height, width) in pixels: 3 x 2 and 2 x 4 tokens
BIG = {"big": (80, 96)}   # 12 x 10 tokens, 480 patches: the card's attention in several chunks of 64


def make_images(work, seed=7, sizes=IMAGES):
    rng = np.random.default_rng(seed)
    out = {}
    for name, (h, w) in sizes.items():
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        path = os.path.join(work, f"{name}.png")
        write_png(path, img)
        out[name] = (path, img)
    return out


def check_images(gfxi, work):
    """The tower on the CPU against vision_forward, and the C++ reference's logits for a prompt with
    two images against forward() with the positions of with_images."""
    failed = 0
    W, kv, mult = make_model(vision=True)
    model = save(W, kv, os.path.join(work, "tiny-qwen4-vision.gguf"))
    V, vkv = make_vision(N_EMBD)
    mmproj = os.path.join(work, "tiny-mmproj.gguf")
    write_gguf(mmproj, vkv, [(k, a, t) for k, (a, t) in V.items()])
    imgs = make_images(work)
    embeds, grids = [], []
    for name, (path, img) in imgs.items():
        out = os.path.join(work, f"{name}.embd")
        subprocess.run([gfxi, "test-vision", mmproj, "--image", path, "--no-gpu", "--threads", "2", "--save", out], check=True, capture_output=True)
        got, want = np.fromfile(out, dtype=np.float32).reshape(-1, N_EMBD), vision_forward(V, img)
        err = np.abs(got - want).max() / np.abs(want).max()
        ok = got.shape == want.shape and err < 1e-4
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} the vision tower, image {img.shape[1]} x {img.shape[0]}: {len(want)} tokens, relative error {err:.2e}")
        embeds.append(want)
        grids.append((img.shape[1] // V_UNIT, img.shape[0] // V_UNIT))
    # The tower of the card's sizes, on an image of several attention chunks (the GPU check runs it on the device).
    Vc, vkvc = make_vision(N_EMBD, card=True)
    mmproj_card = os.path.join(work, "tiny-mmproj-card.gguf")
    write_gguf(mmproj_card, vkvc, [(k, a, t) for k, (a, t) in Vc.items()])
    path, img = make_images(work, sizes=BIG)["big"]
    out = os.path.join(work, "big.embd")
    subprocess.run([gfxi, "test-vision", mmproj_card, "--image", path, "--no-gpu", "--threads", "2", "--save", out], check=True, capture_output=True)
    got, want = np.fromfile(out, dtype=np.float32).reshape(-1, N_EMBD), vision_forward(Vc, img, heads=V_SIZES[True][1])
    err = np.abs(got - want).max() / np.abs(want).max()
    ok = got.shape == want.shape and err < 1e-4
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} the vision tower with heads of 72, image {img.shape[1]} x {img.shape[0]}: {len(want)} tokens, relative error {err:.2e}")
    text = "<|im_start|>user\nLook:<|vision_start|><|image_pad|><|vision_end|> and<|vision_start|><|image_pad|><|vision_end|>, then say.<|im_end|>"
    path = os.path.join(work, "prompt.txt")
    with open(path, "w") as f:
        f.write(text)
    ids = [int(x) for x in subprocess.run([gfxi, "tokenize", model, "@" + path], check=True, capture_output=True, text=True).stdout.split()]
    pad = len(VOCAB) + VISION_SPECIALS.index("<|image_pad|>")
    tokens, images = with_images(ids, pad, grids, embeds)
    out = os.path.join(work, "logits.bin")
    cmd = [gfxi, "run", model, "--device", "cpu", "-p", "@" + path, "-n", "1", "--temp", "0", "--logits", out, "--threads", "2", "--mmproj", mmproj]
    for name in IMAGES:
        cmd += ["--image", imgs[name][0]]
    subprocess.run(cmd, check=True, capture_output=True)
    got, want = np.fromfile(out, dtype=np.float32), forward(W, tokens, mult, images=images)[-1]
    err = np.abs(got - want).max() / np.abs(want).max()
    ok = err < 2e-4 and np.argmax(got) == np.argmax(want)
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} a prompt with two images: {len(tokens)} tokens, relative logit error {err:.2e}")
    # Without the positions by row and column (every token one on): must be told apart.
    flat = forward(W, tokens, mult, images=(images[0], np.repeat(np.arange(len(tokens))[:, None], 3, 1)))[-1]
    apart = np.abs(flat - want).max() / np.abs(want).max()
    ok = apart > 100 * max(err, 1e-6)
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} the same with positions one after another differs: by {apart:.2e}")
    return failed


# ---------------------------------------------------------------- the checks

def gfxi_logits(gfxi, model, text, work):
    path = os.path.join(work, "prompt.txt")
    with open(path, "w") as f:
        f.write(text)
    ids = [int(x) for x in subprocess.run([gfxi, "tokenize", model, "@" + path], check=True, capture_output=True, text=True).stdout.split()]
    out = os.path.join(work, "logits.bin")
    # the one token it generates is a random byte: the output is not text
    subprocess.run([gfxi, "run", model, "--device", "cpu", "-p", "@" + path, "-n", "1", "--temp", "0", "--logits", out, "--threads", "2"],
                   check=True, capture_output=True)
    return ids, np.fromfile(out, dtype=np.float32)


def check_gpu(gfxi, work):
    """The GPU engine against the C++ reference, on a model of the sizes its kernels take."""
    configure_gpu()
    W, kv, mult = make_model()
    path = save(W, kv, os.path.join(work, "tiny-qwen4-gpu.gguf"))
    Wm, kvm, _ = make_model(mtp=True)
    path_mtp = save(Wm, kvm, os.path.join(work, "tiny-qwen4-gpu-mtp.gguf"))
    text = "The quick brown fox jumps over the lazy dog; it then naps in the warm sun<|endoftext|>and wakes up."
    # A prompt with two images (their embeddings from the tower's CPU reference, the same for both sides).
    Wv, kvv, _ = make_model(vision=True)
    path_v = save(Wv, kvv, os.path.join(work, "tiny-qwen4-gpu-vision.gguf"))
    V, vkv = make_vision(N_EMBD)
    mmproj = os.path.join(work, "tiny-mmproj-gpu.gguf")
    write_gguf(mmproj, vkv, [(k, a, t) for k, (a, t) in V.items()])
    imgs = make_images(work)
    Vc, vkvc = make_vision(N_EMBD, card=True)
    mmproj_card = os.path.join(work, "tiny-mmproj-card.gguf")
    write_gguf(mmproj_card, vkvc, [(k, a, t) for k, (a, t) in Vc.items()])
    big = make_images(work, sizes=BIG)["big"][0]
    text_v = "Look:<|vision_start|><|image_pad|><|vision_end|> and<|vision_start|><|image_pad|><|vision_end|>; the quick brown fox jumps over the lazy dog."
    with_imgs = ["--mmproj", mmproj] + [a for name in IMAGES for a in ("--image", imgs[name][0])]
    failed = 0
    runs = {
        # the vision tower's kernels against its CPU reference, on an image of several of their tiles
        "the vision tower on the device against its CPU reference": ["test-vision", mmproj_card, "--image", big, "--tol", "1e-3", "--threads", "4"],
        # images: the rotary positions by row and column, the embedding rows in place of tokens, the n-gram id, and the
        # attention blocks' keys turned to their first token's positions
        "GPU engine against the reference, a prompt with images, in batches": ["compare", path_v, "-p", text_v, "-n", "4", "--tol", "1e-3", "--batch", "16", "--follow"] + with_imgs,
        "GPU engine against the reference, a prompt with images, one token at a time": ["compare", path_v, "-p", text_v, "-n", "2", "--tol", "1e-3", "--batch", "1", "--follow"] + with_imgs,
        # (2e-3: a text prompt of this length is at 9e-4 in one batch, as the matrix instructions round)
        "GPU engine against the reference, a prompt with images, one large batch": ["compare", path_v, "-p", text_v, "-n", "4", "--tol", "2e-3", "--batch", "128", "--follow"] + with_imgs,
        # --follow: the reference takes the device's choices of experts and of attention blocks. The
        # random weights leave some of them near a tie (a block chosen by a margin of 2e-4), and
        # which way such a tie falls depends on the kernels' rounding.
        "GPU engine against the reference, in batches": ["compare", path, "-p", text, "-n", "6", "--tol", "1e-3", "--batch", "16", "--follow"],
        # one batch of the whole prompt: on a card with the matrix instructions, their kernels (the weights', the experts', and the
        # attention's, which score the positions a tile of queries chose between them); then with the attention scoring every position
        # and masking, as it does on the real model while a context is no longer than three times the indexer's budget
        "GPU engine against the reference, one large batch": ["compare", path, "-p", text, "-n", "6", "--tol", "1e-3", "--batch", "128", "--follow"],
        "GPU engine against the reference, one large batch, every position scored": (
            ["compare", path, "-p", text, "-n", "6", "--tol", "1e-3", "--batch", "128", "--follow"], {"GFX_Q4_NO_GATHER": "1"}),
        "GPU engine against the reference, one token at a time": ["compare", path, "-p", text, "-n", "6", "--tol", "1e-3", "--batch", "1", "--follow"],
        "GPU engine against the reference, 8-bit cache": ["compare", path, "-p", text, "-n", "6", "--tol", "3e-3", "--kv8", "--follow"],
        "GPU engine against the reference, the prompt as guesses": ["compare", path, "-p", text, "-n", "2", "--tol", "1e-3", "--follow", "--guess"],
        "guessed tokens against one token at a time": ["test-guess", path],
        # the multi-token-prediction block of a model that has one: its logits at every position, after a prompt in batches, and
        # with the tokens evaluated as guesses, right and wrong in turn
        "prediction block against the reference, one token at a time": ["test-mtp", path_mtp, "-p", text, "--tol", "1e-3"],
        "prediction block against the reference, after a prompt in batches": ["test-mtp", path_mtp, "-p", text, "--tol", "1e-3", "--from", "60", "--batch", "16"],
        "prediction block against the reference, after one large batch": ["test-mtp", path_mtp, "-p", text, "--tol", "1e-3", "--from", "80", "--batch", "128"],
        "prediction block against the reference, tokens as guesses": ["test-mtp", path_mtp, "-p", text, "--tol", "1e-3", "--guess"],
        "conversation cache (continuing, branching, returning)": ["test-context", path],
        # the logits' way to the host in parts: the blocks of 64 the card chooses for a sampler against the host's choice from
        # all the logits; and the conversation cache with them, whose saved states fetch the logits from the card
        "the blocks of logits sent to a sampler, against all the logits": ["test-top", path],
        "conversation cache, with only a sampler's blocks of logits sent": ["test-context", path, "--top", "20"],
        # a context of which only some pages are on the card: with two of the sixteen counted so, the pages of old positions
        # and of the conversations not in use are moved to the others all the time
        "conversation cache, pages moving off the card": (["test-context", path], {"GFX_CARD_PAGES": "2"}),
        # the choice of attention blocks at depths the tiny model does not reach: every kernel of it on scores made for
        # it, against the host (no model needed)
        "the choice of attention blocks, 513 to 262,144 blocks, against the host": ["test-take"],
        # a conversation's logits in a cache of zeros and in one that another conversation filled: the same bits (what
        # shows on the real models, where the prompt's batches run on the matrix instructions; here the check itself runs)
        "a conversation in an empty cache and in a used one": ["test-context", path, "--history"],
    }
    for what, cmd in runs.items():
        cmd, env = cmd if isinstance(cmd, tuple) else (cmd, {})
        r = subprocess.run([gfxi] + cmd, capture_output=True, text=True, env={**os.environ, **env})
        if cmd[0] == "test-vision" and "needs a device with matrix instructions" in r.stderr:
            print(f"skip {what}: the device has no cooperative matrices (the CI runners' Mesa CPU driver, for one)")
            continue
        ok = r.returncode == 0
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {(r.stdout.strip().splitlines() or [r.stderr.strip()])[-1]}")
        if not ok:
            print(r.stdout + r.stderr)
    # The prediction block when nobody says: gfxi run loads it where the context fits beside it (always, at this size) and
    # guesses with it; --no-mtp leaves it out.
    for what, extra, want in (("the prediction block by default in gfxi run", [], True), ("gfxi run --no-mtp", ["--no-mtp"], False)):
        r = subprocess.run([gfxi, "run", path_mtp, "-p", text, "-n", "12", "--temp", "0"] + extra, capture_output=True, text=True, errors="replace")   # random weights: any bytes
        ok = r.returncode == 0 and ("prediction block loaded" in r.stderr) == want and ("[mtp:" in r.stderr) == want
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {'loaded and used' if '[mtp:' in r.stderr else 'not loaded'}")
        if not ok:
            print(r.stdout + r.stderr)
    # A context that does not fit on the card has the caches of its older positions in system memory, in the same
    # buffers (sparse binding). Forced here: the logits after 9,733 tokens with 8,192 positions on the card must be
    # the bits of a run with all of them there. (A driver without sparse binding ignores the switch.) 9,733: nineteen
    # batches of 512 and one of 5, which is small enough to go by lists of positions as single tokens do.
    long_text = os.path.join(work, "long.txt")
    with open(long_text, "w") as f:
        f.write(("The quick brown fox jumps over the lazy dog; it then naps in the warm sun and wakes up. " * 120)[:9733])
    # The same run with the choice of blocks without the kernel for queries that see many blocks (q4_idx_far), with
    # two and eight words of blocks a lane of it, and by the kernel that takes over beyond them: the same bits again.
    outs, split = [], False
    for env in ({}, {"GFX_TIER_CARD": "8192"}, {"GFX_Q4_NO_FAR": "1"}, {"GFX_Q4_FAR_WIDE": "2"}, {"GFX_Q4_FAR_WIDE": "8"}, {"GFX_Q4_PICK_SCAN": "1"}):
        out = os.path.join(work, f"long{len(outs)}.bin")
        r = subprocess.run([gfxi, "run", path, "-p", "@" + long_text, "-n", "1", "--temp", "0", "--ctx", "16384", "--batch", "512", "--logits", out],
                           capture_output=True, text=True, errors="replace", env={**os.environ, **env})
        split |= "in system memory" in r.stderr
        outs.append(open(out, "rb").read() if r.returncode == 0 and os.path.exists(out) else None)
    ok = outs[0] is not None and outs[0] == outs[1]
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} a context partly in system memory, the same logits after 9,733 tokens: "
          f"{'2 of 10 pages moved off the card' if split else 'no sparse binding on this driver, nothing moved'}")
    ok = outs[0] is not None and all(o == outs[0] for o in outs[2:])
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} the choice of blocks in registers, with two and eight words a lane and by the scan, the same logits after 9,733 tokens")
    return failed


def main():
    gpu = "--gpu" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--gpu"]
    gfxi = args[0]
    work = args[1] if len(args) > 1 else tempfile.mkdtemp(prefix="gfxi-qwen4-")
    os.makedirs(work, exist_ok=True)
    W, kv, mult = make_model()
    whole = save(W, kv, os.path.join(work, "tiny-qwen4.gguf"))
    split = save(W, kv, os.path.join(work, "tiny-qwen4-split.gguf"), parts=2)
    # For tests/compare_llamacpp.py: llama.cpp (at 74e7f44) loads a fused attn_qkv but its graph
    # reads only attn_q, attn_k and attn_v, so this copy has them separate.
    W2 = dict(W)
    for name in [n for n in W if n.endswith("attn_qkv.weight") and n.replace("attn_qkv", "attn_output") in W]:
        a, t = W2.pop(name)
        q_out, kv_out = N_HEAD * HEAD_DIM * 2, N_HEAD_KV * HEAD_DIM
        p = name[: -len("attn_qkv.weight")]
        W2[p + "attn_q.weight"], W2[p + "attn_k.weight"], W2[p + "attn_v.weight"] = (a[:q_out], t), (a[q_out:q_out + kv_out], t), (a[q_out + kv_out:], t)
    save(W2, kv, os.path.join(work, "tiny-qwen4-llamacpp.gguf"))

    texts = {
        "short (dense attention)": "Hello, world.",
        "block boundary": "The quick brown fox jumps over the lazy dog!",
        "sparse attention, a tail of 3": "The quick brown fox jumps over the lazy dog; it then naps in the warm sun.",
        "end-of-text in the n-gram window": "first part<|endoftext|>second part, and a little more text to choose from.",
    }
    failed = 0
    for what, text in texts.items():
        ids, got = gfxi_logits(gfxi, whole, text, work)
        if what.startswith("end-of-text"):
            assert EOS in ids, "the prompt should hold an end-of-text token"
        want = forward(W, ids, mult)[-1]
        err = np.abs(got - want).max() / np.abs(want).max()
        ok = err < 2e-4 and np.argmax(got) == np.argmax(want)
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {len(ids)} tokens, relative logit error {err:.2e}")
    _, a = gfxi_logits(gfxi, whole, texts["block boundary"], work)
    _, b = gfxi_logits(gfxi, split, texts["block boundary"], work)
    same = np.array_equal(a, b)
    failed += not same
    print(f"{'ok  ' if same else 'FAIL'} the model split into two parts gives the same logits")
    # The multi-token-prediction block, in a model that has one: the C++ reference's logits of the block at the last position.
    Wm, kvm, multm = make_model(mtp=True)
    with_block = save(Wm, kvm, os.path.join(work, "tiny-qwen4-mtp.gguf"))
    for what in ("block boundary", "sparse attention, a tail of 3"):
        path = os.path.join(work, "prompt.txt")
        with open(path, "w") as f:
            f.write(texts[what])
        ids = [int(x) for x in subprocess.run([gfxi, "tokenize", with_block, "@" + path], check=True, capture_output=True, text=True).stdout.split()]
        out = os.path.join(work, "mtp.bin")
        subprocess.run([gfxi, "test-mtp", with_block, "-p", "@" + path, "--ref-only", "--logits", out], check=True, capture_output=True)
        got, want = np.fromfile(out, dtype=np.float32), mtp_logits(Wm, ids[:-1], multm)[-1]
        err = np.abs(got - want).max() / np.abs(want).max()
        ok = err < 2e-4 and np.argmax(got) == np.argmax(want)
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} prediction block, {what}: {len(ids)} tokens, relative logit error {err:.2e}")
    failed += check_images(gfxi, work)
    if gpu:
        failed += check_gpu(gfxi, work)
    print("all passed" if not failed else f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
