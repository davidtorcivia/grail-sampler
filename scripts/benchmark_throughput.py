#!/usr/bin/env python3
"""Reproducible per-token overhead benchmark for GRAIL & GRAIL-SC across CUDA, Apple MPS, CPU, and MLX.

Examples:
    python scripts/benchmark_throughput.py --backend torch --vocab 151936 --steps 120
    python scripts/benchmark_throughput.py --backend mlx --vocab 248077 --steps 120
"""
from __future__ import annotations

import argparse
import statistics
import time


class _BenchTokenizer:
    eos_token_id = 0

    def __init__(self, vocab_size: int):
        words = [
            " the", " apple", " orchard", " layer", " memory", " cache", " yeast", " bread",
            " manifestation", " paradigm", " drops", " hangs", " however", " not", " merely",
            "ing", "ed", ".", ",", ";", ":", "—", "\n", "—", " By", "|",
        ]
        self._vocab = {"<eos>": 0}
        for i in range(1, vocab_size):
            w = words[i % len(words)]
            self._vocab[w if i < len(words) else f" tok{i}"] = i
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2, 3, 4]


def bench_torch(vocab_size: int, steps: int, warmup: int, proj_dim: int, device_arg: str) -> None:
    import torch
    from grail_sampler import GrailConfig, GrailLogitsProcessor, GrailSCConfig, GrailSCLogitsProcessor

    if device_arg == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = device_arg
    device = torch.device(dev)
    tok = _BenchTokenizer(vocab_size)
    lm_w = torch.randn(vocab_size, 256, dtype=torch.float16, device=device)

    def _sync() -> None:
        if dev == "cuda":
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()

    proc = GrailLogitsProcessor(tok, lm_w, prompt_text="apple orchard cache", cfg=GrailConfig.goldilocks(), device=device, proj_dim=proj_dim)
    sc = GrailSCLogitsProcessor(tok, lm_w, prompt_text="apple orchard cache", cfg=GrailSCConfig.stock_technical(), device=device, proj_dim=proj_dim)

    z = torch.randn(vocab_size, dtype=torch.float32, device=device)
    z[1] = 4.0
    z[2] = 3.2
    zn = torch.randn(vocab_size, dtype=torch.float32, device=device)
    zn[1] = 5.0
    zn[3] = 3.5

    # Warmup
    for i in range(warmup):
        proc._transform_1d(z)
        proc._ingest_last_token((i % 20) + 1)
        sc.step_logits(z, zn)
        sc.ingest((i % 20) + 1)
    _sync()

    t_grail = []
    for i in range(steps):
        t0 = time.perf_counter()
        _ = proc._transform_1d(z)
        proc._ingest_last_token((i % 20) + 1)
        _sync()
        t_grail.append((time.perf_counter() - t0) * 1000.0)

    t_sc = []
    for i in range(steps):
        t0 = time.perf_counter()
        _ = sc.step_logits(z, zn)
        sc.ingest((i % 20) + 1)
        _sync()
        t_sc.append((time.perf_counter() - t0) * 1000.0)

    print(f"Backend: PyTorch ({dev}) | V={vocab_size:,} | proj_dim={proj_dim} FP16 | steps={steps}")
    print(f"  GrailLogitsProcessor   : mean={statistics.mean(t_grail):.2f} ms/tok | median={statistics.median(t_grail):.2f} ms/tok")
    print(f"  GrailSCLogitsProcessor : mean={statistics.mean(t_sc):.2f} ms/tok | median={statistics.median(t_sc):.2f} ms/tok")


def bench_mlx(vocab_size: int, steps: int, warmup: int, proj_dim: int) -> None:
    import mlx.core as mx
    import numpy as np
    from grail_sampler import GrailConfig, GrailSCConfig, GrailSCSampler, GrailSampler

    tok = _BenchTokenizer(vocab_size)
    lm_norm = mx.random.normal((vocab_size, proj_dim)).astype(mx.float16)
    mx.eval(lm_norm)

    g_s = GrailSampler(tok, lm_norm, eos_ids={0})
    sc_s = GrailSCSampler(tok, lm_norm, eos_ids={0})
    cfg_g = GrailConfig.goldilocks()
    cfg_sc = GrailSCConfig.stock_technical()
    st_g = g_s._new_state()
    st_sc = sc_s._new_state()
    rng = np.random.default_rng(42)

    z = mx.random.normal((vocab_size,)).astype(mx.float32)
    zn = mx.random.normal((vocab_size,)).astype(mx.float32)
    mx.eval(z, zn)

    for _ in range(warmup):
        nxt, surp = g_s._sample_step(z, st_g, None, cfg_g, rng)
        g_s._update_state(st_g, nxt, surp, cfg_g.colon_semi_cooldown_steps)
        nxt2, surp2, llr2 = sc_s._sample_step(z, zn, st_sc, None, cfg_sc)
        sc_s._update_state(st_sc, nxt2, surp2, llr2, cfg_sc.colon_semi_cooldown_steps)

    t_g = []
    for _ in range(steps):
        t0 = time.perf_counter()
        nxt, surp = g_s._sample_step(z, st_g, None, cfg_g, rng)
        g_s._update_state(st_g, nxt, surp, cfg_g.colon_semi_cooldown_steps)
        t_g.append((time.perf_counter() - t0) * 1000.0)

    t_sc = []
    for _ in range(steps):
        t0 = time.perf_counter()
        nxt2, surp2, llr2 = sc_s._sample_step(z, zn, st_sc, None, cfg_sc)
        sc_s._update_state(st_sc, nxt2, surp2, llr2, cfg_sc.colon_semi_cooldown_steps)
        t_sc.append((time.perf_counter() - t0) * 1000.0)

    print(f"Backend: MLX (Metal) | V={vocab_size:,} | proj_dim={proj_dim} FP16 | steps={steps}")
    print(f"  GrailSampler   : mean={statistics.mean(t_g):.2f} ms/tok | median={statistics.median(t_g):.2f} ms/tok")
    print(f"  GrailSCSampler : mean={statistics.mean(t_sc):.2f} ms/tok | median={statistics.median(t_sc):.2f} ms/tok")


def main() -> None:
    p = argparse.ArgumentParser(description="Reproducible per-token overhead benchmark for GRAIL & GRAIL-SC.")
    p.add_argument("--backend", choices=("torch", "mlx"), default="torch")
    p.add_argument("--device", default="auto", help="PyTorch device: auto, cuda, mps, cpu.")
    p.add_argument("--vocab", type=int, default=151936)
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--warmup", type=int, default=15)
    args = p.parse_args()
    if args.backend == "torch":
        bench_torch(args.vocab, args.steps, args.warmup, args.proj_dim, args.device)
    else:
        bench_mlx(args.vocab, args.steps, args.warmup, args.proj_dim)


if __name__ == "__main__":
    main()
