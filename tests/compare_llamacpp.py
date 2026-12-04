#!/usr/bin/env python3
"""Compares gfxi with llama.cpp on a real model file: the token ids of each text, and the logits
of its last position (both evaluate the ids gfxi's tokenizer gives).

    tests/compare_llamacpp.py <gfxi> <llama_logits> <model.gguf> [--device cpu|gpu] [--threads N]
                              [--max-kl K] <text | @file> ...

llama_logits is tests/llamacpp/llama_logits.cpp built against llama.cpp (see that file). A
quantised model is not expected to agree exactly: llama.cpp rounds the activations to 8 bits for
its quantised dot products, which gfxi does not. The script reports the relative logit error,
the KL divergence of gfxi's distribution from llama.cpp's and the top tokens; it fails when the
token ids differ or the divergence exceeds --max-kl (default 0.05).
"""
import os, subprocess, sys, tempfile

import numpy as np


def softmax(x):
    p = np.exp(x - x.max())
    return p / p.sum()


def main():
    args = sys.argv[1:]
    opts = {'--device': 'cpu', '--threads': str(os.cpu_count() or 4), '--max-kl': '0.05'}
    texts = []
    i = 3
    while i < len(args):
        if args[i] in opts:
            opts[args[i]] = args[i + 1]
            i += 2
        else:
            texts.append(args[i])
            i += 1
    if len(args) < 4 or not texts:
        print(__doc__)
        return 2
    gfxi, llama, model = args[:3]
    work = tempfile.mkdtemp(prefix='gfxi-vs-llama-')
    failed = 0
    for k, text in enumerate(texts):
        if text.startswith('@'):
            with open(text[1:], encoding='utf-8') as f:
                text = f.read()
        prompt = os.path.join(work, 'prompt.txt')
        with open(prompt, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
        ids = subprocess.run([gfxi, 'tokenize', model, '@' + prompt], check=True, capture_output=True, text=True).stdout.split()
        theirs = subprocess.run([llama, 'tokens', model, prompt], check=True, capture_output=True, text=True).stdout.split()
        ids_path, a_path, b_path = (os.path.join(work, n) for n in ('ids.txt', 'gfxi.f32', 'llama.f32'))
        with open(ids_path, 'w') as f:
            f.write(' '.join(ids))
        subprocess.run([gfxi, 'run', model, '--device', opts['--device'], '-p', '@' + prompt, '-n', '1', '--temp', '0', '--logits', a_path,
                        '--threads', opts['--threads']], check=True, capture_output=True)
        subprocess.run([llama, 'logits', model, ids_path, b_path, opts['--threads']], check=True, capture_output=True)
        a, b = np.fromfile(a_path, dtype=np.float32), np.fromfile(b_path, dtype=np.float32)
        pa, pb = softmax(a.astype(np.float64)), softmax(b.astype(np.float64))
        kl = float(np.sum(pb * (np.log(pb + 1e-300) - np.log(pa + 1e-300))))
        err = float(np.abs(a - b).max() / np.abs(b).max())
        top_a, top_b = np.argsort(-a)[:5].tolist(), np.argsort(-b)[:5].tolist()
        ok = ids == theirs and kl <= float(opts['--max-kl'])
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} text {k + 1}: {len(ids)} tokens{'' if ids == theirs else ' (llama.cpp: other token ids)'}, "
              f"relative logit error {err:.2e}, KL {kl:.2e}, top token {top_a[0]} p={pa[top_a[0]]:.3f} (llama.cpp {top_b[0]} p={pb[top_b[0]]:.3f}), "
              f"top 5 {'same' if top_a == top_b else f'{top_a} / {top_b}'}")
    print('all passed' if not failed else f'{failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
