#!/usr/bin/env python3
"""Compare two raw decode-logit dumps written by ds4-bench.

Each dump is the concatenation of float32 logit rows, one row per decode
step, as written with DS4_BENCH_DECODE_LOGITS_HASH=1 and
DS4_BENCH_DECODE_LOGITS_DUMP=<file>.  Run both arms on the same prompt with
--teacher-forced-decode so every step scores the same token sequence.

Reports KL(base || cand) per step (mean, p99, max), top-1 agreement and the
number of bit-identical rows.  Exit status 1 with --require-identical when
any row differs.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def load_rows(path: str, vocab: int) -> np.ndarray:
    data = np.fromfile(path, dtype='<f4')
    if data.size == 0 or data.size % vocab:
        raise ValueError(f'{path}: {data.size} floats is not a positive multiple of vocab {vocab}')
    return data.reshape(-1, vocab)


def log_softmax(rows: np.ndarray) -> np.ndarray:
    x = rows.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def compare(base: np.ndarray, cand: np.ndarray) -> dict:
    if base.shape != cand.shape:
        raise ValueError(f'shape mismatch: base {base.shape}, candidate {cand.shape}')
    if not (np.isfinite(base).all() and np.isfinite(cand).all()):
        raise ValueError('non-finite logits in a dump')
    lp, lq = log_softmax(base), log_softmax(cand)
    kl = (np.exp(lp) * (lp - lq)).sum(axis=1).clip(min=0.0)  # clip float64 rounding below zero
    return {
        'steps': base.shape[0],
        'identical_rows': int((base.view(np.uint32) == cand.view(np.uint32)).all(axis=1).sum()),
        'top1_agree': float((base.argmax(axis=1) == cand.argmax(axis=1)).mean()),
        'kl_mean': float(kl.mean()),
        'kl_p99': float(np.percentile(kl, 99)),
        'kl_max': float(kl.max()),
    }


def self_test() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(16, 1000)).astype(np.float32)
    same = compare(base, base.copy())
    assert same['identical_rows'] == 16 and same['top1_agree'] == 1.0 and same['kl_max'] == 0.0, same
    noisy = base + rng.normal(scale=0.5, size=base.shape).astype(np.float32)
    diff = compare(base, noisy)
    assert diff['identical_rows'] == 0 and diff['kl_mean'] > 0.0, diff
    try:
        compare(base, base[:8])
    except ValueError:
        pass
    else:
        raise AssertionError('shape mismatch not rejected')
    print('self-test ok')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Compare two raw ds4-bench decode-logit dumps.')
    ap.add_argument('base', nargs='?')
    ap.add_argument('candidate', nargs='?')
    ap.add_argument('--vocab', type=int, help='logits per row (ds4_engine_vocab_size)')
    ap.add_argument('--require-identical', action='store_true', help='exit 1 unless every row is bit-identical')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not (args.base and args.candidate and args.vocab and args.vocab > 0):
        ap.error('base, candidate and a positive --vocab are required')
    r = compare(load_rows(args.base, args.vocab), load_rows(args.candidate, args.vocab))
    print(' '.join(f'{k}={v:.6g}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()))
    if args.require_identical and r['identical_rows'] != r['steps']:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
