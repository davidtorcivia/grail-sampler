#!/usr/bin/env python3
"""Apple Silicon MLX (`mlx-lm`) integration for GRAIL and GRAIL-SC with KV-cache rollback.

Requirements:
    pip install -e ".[mlx]" mlx-lm

Examples:
    python examples/mlx_grail_demo.py --model mlx-community/Qwen3-4B-Instruct-2507-4bit --mode grail
    python examples/mlx_grail_demo.py --model mlx-community/Qwen3-4B-Instruct-2507-4bit --mode grail-sc
"""
from __future__ import annotations

import argparse
from typing import Any

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

from grail_sampler import (
    DEFAULT_NEG_RLHF_SYSTEM,
    GrailConfig,
    GrailSCConfig,
    GrailSampler,
    GrailSCSampler,
    auto_document_frame,
    dequant_lm_head_norm,
)


def snapshot_mlx_cache(cache: list[Any]) -> list[dict[str, Any]]:
    """Bit-exact snapshot for KVCache, RotatingKVCache, and hybrid DeltaNet ArraysCache."""
    snap: list[dict[str, Any]] = []
    for c in cache:
        entry: dict[str, Any] = {"offset": int(getattr(c, "offset", 0))}
        if hasattr(c, "keys") and hasattr(c, "values"):
            entry["kind"] = "kv"
            entry["keys"] = c.keys
            entry["values"] = c.values
            if hasattr(c, "_idx"):
                entry["_idx"] = int(c._idx)
        elif hasattr(c, "cache"):
            entry["kind"] = "arr"
            entry["cache"] = tuple(c.cache)
        else:
            entry["kind"] = "state"
            entry["state"] = tuple(c.state)
        snap.append(entry)
    return snap


def restore_mlx_cache(cache: list[Any], snap: list[dict[str, Any]]) -> None:
    """Restore an MLX cache snapshot in-place (<0.5 ms)."""
    for c, e in zip(cache, snap):
        if hasattr(c, "offset"):
            c.offset = e["offset"]
        if e["kind"] == "kv":
            c.keys = e["keys"]
            c.values = e["values"]
            if "_idx" in e and hasattr(c, "_idx"):
                c._idx = e["_idx"]
        elif e["kind"] == "arr":
            c.cache = list(e["cache"])
        else:
            c.state = list(e["state"])


def _get_lm_and_head(model: Any):
    lm = model.language_model if hasattr(model, "language_model") else model
    head = lm.lm_head if getattr(lm, "lm_head", None) is not None else lm.model.embed_tokens
    return lm, head


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRAIL / GRAIL-SC on Apple Silicon MLX.")
    parser.add_argument("--model", required=True, help="Local path or HuggingFace MLX model ID")
    parser.add_argument("--mode", choices=["grail", "grail-sc"], default="grail")
    parser.add_argument(
        "--prompt",
        default="Write a technical essay explaining why B-trees still beat LSM-trees on read-heavy workloads.",
    )
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tok = mlx_load(args.model)
    lm, head = _get_lm_and_head(model)
    lm_norm = dequant_lm_head_norm(head)
    eos_ids = {int(tok.eos_token_id)} if getattr(tok, "eos_token_id", None) is not None else set()

    pos_text = auto_document_frame(args.prompt, style="notes")
    pos_ids = tok.encode(pos_text, add_special_tokens=False)

    if args.mode == "grail":
        sampler = GrailSampler(tok, lm_norm, eos_ids)
        cache = make_prompt_cache(lm)

        def step_fn(t2d: mx.array) -> mx.array:
            z = lm(t2d, cache=cache)[0, -1].astype(mx.float32)
            mx.eval(z)
            return z

        res = sampler.generate(
            pos_ids,
            args.prompt,
            step_fn,
            lambda: snapshot_mlx_cache(cache),
            lambda snap, _nd: restore_mlx_cache(cache, snap),
            cfg=GrailConfig.goldilocks(),
            seed=args.seed,
            max_new=args.max_tokens,
        )
    else:
        neg_text = tok.apply_chat_template(
            [
                {"role": "system", "content": DEFAULT_NEG_RLHF_SYSTEM},
                {"role": "user", "content": args.prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        neg_ids = tok.encode(neg_text, add_special_tokens=False)
        sampler = GrailSCSampler(tok, lm_norm, eos_ids)
        c_pos = make_prompt_cache(lm)
        c_neg = make_prompt_cache(lm)

        def step_p(t2d: mx.array) -> mx.array:
            z = lm(t2d, cache=c_pos)[0, -1].astype(mx.float32)
            mx.eval(z)
            return z

        def step_n(t2d: mx.array) -> mx.array:
            z = lm(t2d, cache=c_neg)[0, -1].astype(mx.float32)
            mx.eval(z)
            return z

        res = sampler.generate(
            pos_ids,
            neg_ids,
            args.prompt,
            step_p,
            step_n,
            lambda: (snapshot_mlx_cache(c_pos), snapshot_mlx_cache(c_neg)),
            lambda snap, _nd: (restore_mlx_cache(c_pos, snap[0]), restore_mlx_cache(c_neg, snap[1])),
            cfg=GrailSCConfig.stock_technical(),
            seed=args.seed,
            max_new=args.max_tokens,
        )

    print(res["text"])
    print(f"\n--- {res['words']} words | {res['tok_s']} tok/s | >5n={res['rare5_pct']}% | s={res['surp_mean']} ---")


if __name__ == "__main__":
    main()
