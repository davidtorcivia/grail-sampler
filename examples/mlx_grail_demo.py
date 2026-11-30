#!/usr/bin/env python3
"""Apple Silicon MLX (`mlx-lm`) integration for GRAIL, Batched B=2 GRAIL-SC, and Batched B=4 GRAIL-SMC.

Requirements:
    pip install -e ".[mlx]" mlx-lm

Examples:
    python examples/mlx_grail_demo.py --model mlx-community/Qwen3-4B-Instruct-2507-4bit --mode grail
    python examples/mlx_grail_demo.py --model mlx-community/Qwen3-4B-Instruct-2507-4bit --mode grail-sc
    python examples/mlx_grail_demo.py --model mlx-community/Qwen3-4B-Instruct-2507-4bit --mode grail-smc --proj-dim 128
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
    GrailSampler,
    GrailSCConfig,
    GrailSCSampler,
    GrailSMCSampler,
    auto_document_frame,
    dequant_lm_head_norm,
    make_batched_sc_stepper,
    restore_mlx_cache,
    snapshot_mlx_cache,
)


def _get_lm_and_head(model: Any):
    lm = model.language_model if hasattr(model, "language_model") else model
    head = lm.lm_head if getattr(lm, "lm_head", None) is not None else lm.model.embed_tokens
    return lm, head


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRAIL / Batched B=2 GRAIL-SC / Batched B=4 GRAIL-SMC on MLX.")
    parser.add_argument("--model", required=True, help="Local path or HuggingFace MLX model ID")
    parser.add_argument("--mode", choices=["grail", "grail-sc", "grail-smc"], default="grail")
    parser.add_argument("--proj-dim", type=int, default=None, help="Optional JL projection dim (e.g. 128 -> ~64 MB)")
    parser.add_argument("--particles", type=int, default=4, help="Particle count B for grail-smc")
    parser.add_argument(
        "--prompt",
        default="Write a technical essay explaining why B-trees still beat LSM-trees on read-heavy workloads.",
    )
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tok = mlx_load(args.model)
    lm, head = _get_lm_and_head(model)
    lm_norm = dequant_lm_head_norm(head, dtype=mx.float16, proj_dim=args.proj_dim)
    eos_ids = {int(tok.eos_token_id)} if getattr(tok, "eos_token_id", None) is not None else set()

    pos_text = auto_document_frame(args.prompt, style="notes")
    pos_ids = tok.encode(pos_text, add_special_tokens=False)

    if args.mode == "grail":
        sampler = GrailSampler(tok, lm_norm, eos_ids)
        cache = make_prompt_cache(lm)

        def step_fn(t2d: mx.array) -> mx.array:
            return lm(t2d, cache=cache)[0, -1].astype(mx.float32)

        res = sampler.generate(
            pos_ids,
            args.prompt,
            step_fn,
            lambda: snapshot_mlx_cache(cache),
            lambda snap, _nd: restore_mlx_cache(cache, snap, _nd),
            cfg=GrailConfig.goldilocks(),
            seed=args.seed,
            max_new=args.max_tokens,
        )
    elif args.mode == "grail-smc":
        base_sampler = GrailSampler(tok, lm_norm, eos_ids)
        smc = GrailSMCSampler(base_sampler)
        res = smc.generate(
            lm,
            pos_ids,
            args.prompt,
            cfg=GrailConfig.goldilocks(),
            n_particles=args.particles,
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
        # Single batched B=2 forward pass (~1.6x-2.1x faster than sequential streams!)
        zp0, zn0, step_both, snap_fn, rollback_fn = make_batched_sc_stepper(lm, pos_ids, neg_ids)
        res = sampler.generate(
            pos_ids,
            neg_ids,
            args.prompt,
            None,
            None,
            snap_fn,
            rollback_fn,
            cfg=GrailSCConfig.stock_technical(),
            seed=args.seed,
            max_new=args.max_tokens,
            step_both=step_both,
            prefilled=(zp0, zn0),
        )

    print(res["text"])
    print(f"\n--- {res['words']} words | {res['tok_s']} tok/s | >5n={res['rare5_pct']}% | s={res['surp_mean']} ---")


if __name__ == "__main__":
    main()
