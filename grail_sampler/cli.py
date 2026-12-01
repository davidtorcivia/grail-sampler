"""Zero-friction CLI (`grail-demo`) for side-by-side min_p vs GRAIL sampling on MLX or PyTorch."""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time


def _run_mlx(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    from . import (
        GrailConfig,
        GrailSCConfig,
        GrailSCSampler,
        GrailSampler,
        antithesis_count,
        build_cross_frame_prompts,
        build_inturn_contrast_prompts,
        dequant_lm_head_norm,
        make_batched_grail_stepper,
        make_batched_sc_stepper,
        make_draft_sc_stepper,
        stem_echo_score,
    )

    print(f"Loading MLX model: {args.model} ...", flush=True)
    model, tok = mlx_load(args.model)
    lm = model.language_model if hasattr(model, "language_model") else model
    eos_ids: set[int] = set()
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, int) and raw_eos >= 0:
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos if isinstance(x, int) and x >= 0)
    unk_id = getattr(tok, "unk_token_id", None)
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for s_tok in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>", "<turn|>", "<|turn>", "<|eot_id|>"):
        tid = vocab.get(s_tok) if vocab else tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            eos_ids.add(tid)

    emb = lm.lm_head if getattr(lm, "lm_head", None) is not None else lm.model.embed_tokens
    lm_norm = dequant_lm_head_norm(emb, dtype=mx.float16, proj_dim=args.proj_dim)

    title = args.title or args.prompt.strip().split("\n")[0][:72]
    if args.mode == "cross-frame":
        _, pos_ids, neg_ids = build_cross_frame_prompts(
            tok, args.prompt, title_hint=title, neg_style="chat_textbook"
        )
    elif args.mode == "in-turn":
        pos_ids, neg_ids = build_inturn_contrast_prompts(tok, args.prompt, title_hint=title)
    else:
        pos_ids = list(tok.encode(f"{title}\n\n", add_special_tokens=False))
        bos_id = getattr(tok, "bos_token_id", None)
        if isinstance(bos_id, int) and bos_id >= 0 and (not pos_ids or pos_ids[0] != bos_id):
            pos_ids = [bos_id] + pos_ids
        neg_ids = []

    if args.compare_minp:
        mx.random.seed(args.seed)
        t0 = time.perf_counter()
        c = make_prompt_cache(lm)
        z = lm(mx.array([pos_ids], dtype=mx.int32), cache=c)[0, -1].astype(mx.float32)
        mx.eval(z)
        out = []
        for _ in range(args.max_tokens):
            zt = z / 0.8
            tm = mx.max(zt)
            zf = mx.where(zt >= tm + mx.log(mx.array(0.05)), zt, -mx.inf)
            nxt_mx = mx.random.categorical(zf)
            mx.eval(nxt_mx)
            nxt = int(nxt_mx.item())
            if nxt in eos_ids:
                break
            out.append(nxt)
            z = lm(mx.array([[nxt]], dtype=mx.int32), cache=c)[0, -1].astype(mx.float32)
            mx.async_eval(z)
        dt = time.perf_counter() - t0
        base_txt = tok.decode(out, skip_special_tokens=True).strip()
        print(f"\n=== BASELINE min_p ({len(out)/max(dt,1e-6):.1f} tok/s | {len(base_txt.split())}w | stem_echo={stem_echo_score(base_txt):.3f} | anti={antithesis_count(base_txt)}) ===")
        print(base_txt)

    if args.mode in ("cross-frame", "in-turn"):
        sc_s = GrailSCSampler(tok, lm_norm, eos_ids=eos_ids)
        cfg = dataclasses.replace(
            GrailSCConfig.stock_technical(),
            opening_alpha_boost=0.45,
            opening_alpha_steps=28,
            use_llr_fork=(not args.no_fork),
        )
        if args.draft_model:
            print(f"Loading MLX draft model: {args.draft_model} ...", flush=True)
            d_model, d_tok = mlx_load(args.draft_model)
            d_lm = d_model.language_model if hasattr(d_model, "language_model") else d_model
            if args.mode == "cross-frame":
                _, _, d_neg_ids = build_cross_frame_prompts(
                    d_tok, args.prompt, title_hint=title, neg_style="chat_textbook"
                )
            else:
                _, d_neg_ids = build_inturn_contrast_prompts(d_tok, args.prompt, title_hint=title)
            zp0, zn0, sb, sn, rb = make_draft_sc_stepper(
                lm, tok, pos_ids, d_lm, d_tok, d_neg_ids, sparse_draft=True,
            )
        else:
            zp0, zn0, sb, sn, rb = make_batched_sc_stepper(lm, pos_ids, neg_ids)
        res = sc_s.generate(
            pos_ids, neg_ids, args.prompt, None, None, sn, rb,
            cfg=cfg, seed=args.seed, max_new=args.max_tokens, title_hint=title,
            step_both=sb, prefilled=(zp0, zn0),
        )
    else:
        g_s = GrailSampler(tok, lm_norm, eos_ids=eos_ids)
        cfg_g = dataclasses.replace(GrailConfig.goldilocks(), use_basin_fork=(not args.no_fork))
        z0, step_fn, snap_fn, rb_fn = make_batched_grail_stepper(lm, pos_ids)
        res = g_s.generate(
            pos_ids, args.prompt, step_fn, snap_fn, rb_fn,
            cfg=cfg_g, seed=args.seed, max_new=args.max_tokens, title_hint=title,
            prefilled=z0,
        )

    txt = res["text"]
    print(f"\n=== GRAIL ({args.mode} | {res['tok_s']:.1f} tok/s | {res['words']}w | >5n={res['rare5_pct']:.1f}% | stem_echo={stem_echo_score(txt):.3f} | anti={antithesis_count(txt)}) ===")
    print(txt)


def _run_torch(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import (
        GrailConfig,
        GrailLogitsProcessor,
        GrailSCConfig,
        antithesis_count,
        build_cross_frame_prompts,
        build_inturn_contrast_prompts,
        generate_draft_sc,
        generate_sc,
        stem_echo_score,
    )

    print(f"Loading HuggingFace model: {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if dev == "cuda" else (torch.float16 if dev == "mps" else torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev)
    model.eval()
    title = args.title or args.prompt.strip().split("\n")[0][:72]

    if args.mode == "cross-frame":
        _, pos_ids, neg_ids = build_cross_frame_prompts(
            tok, args.prompt, title_hint=title, neg_style="chat_textbook"
        )
    elif args.mode == "in-turn":
        pos_ids, neg_ids = build_inturn_contrast_prompts(tok, args.prompt, title_hint=title)
    else:
        pos_ids = list(tok.encode(f"{title}\n\n", add_special_tokens=False))
        bos_id = getattr(tok, "bos_token_id", None)
        if isinstance(bos_id, int) and bos_id >= 0 and (not pos_ids or pos_ids[0] != bos_id):
            pos_ids = [bos_id] + pos_ids
        neg_ids = []

    if args.compare_minp:
        in_ids = torch.tensor([pos_ids], dtype=torch.long, device=model.device)
        torch.manual_seed(args.seed)
        t0 = time.perf_counter()
        out_b = model.generate(
            input_ids=in_ids, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=args.max_tokens
        )
        dt = time.perf_counter() - t0
        n_b = out_b.shape[1] - in_ids.shape[1]
        base_txt = tok.decode(out_b[0][in_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"\n=== BASELINE ({n_b/max(dt,1e-6):.1f} tok/s | {len(base_txt.split())}w | stem_echo={stem_echo_score(base_txt):.3f} | anti={antithesis_count(base_txt)}) ===")
        print(base_txt)

    if args.mode in ("cross-frame", "in-turn"):
        cfg_sc = dataclasses.replace(
            GrailSCConfig.stock_technical(),
            opening_alpha_boost=0.45,
            opening_alpha_steps=28,
        )
        if args.draft_model:
            print(f"Loading HuggingFace draft model: {args.draft_model} ...", flush=True)
            d_tok = AutoTokenizer.from_pretrained(args.draft_model)
            try:
                d_model = AutoModelForCausalLM.from_pretrained(args.draft_model, dtype=dtype).to(dev)
            except TypeError:
                d_model = AutoModelForCausalLM.from_pretrained(args.draft_model, torch_dtype=dtype).to(dev)
            d_model.eval()
            if args.mode == "cross-frame":
                _, _, d_neg_ids = build_cross_frame_prompts(
                    d_tok, args.prompt, title_hint=title, neg_style="chat_textbook"
                )
            else:
                _, d_neg_ids = build_inturn_contrast_prompts(d_tok, args.prompt, title_hint=title)
            res = generate_draft_sc(
                model, tok, pos_ids, d_model, d_tok, d_neg_ids, args.prompt,
                cfg=cfg_sc, max_new_tokens=args.max_tokens, proj_dim=args.proj_dim, seed=args.seed,
                sparse_draft=True,
            )
        else:
            res = generate_sc(
                model, tok, pos_ids, neg_ids, args.prompt,
                cfg=cfg_sc, max_new_tokens=args.max_tokens, proj_dim=args.proj_dim, seed=args.seed,
            )
        g_txt = res["text"]
        print(f"\n=== GRAIL ({args.mode} | {res['tok_s']:.1f} tok/s | {res['words']}w | >5n={res['rare5_pct']:.1f}% | stem_echo={res['stem_echo']:.3f} | anti={antithesis_count(g_txt)}) ===")
        print(g_txt)
        return

    in_ids = torch.tensor([pos_ids], dtype=torch.long, device=model.device)
    proc = GrailLogitsProcessor(
        tokenizer=tok,
        lm_head_weight=model.get_output_embeddings().weight,
        prompt_text=args.prompt,
        cfg=GrailConfig.goldilocks(),
        proj_dim=args.proj_dim,
    )
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    out_g = model.generate(
        input_ids=in_ids, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
        logits_processor=[proc], max_new_tokens=args.max_tokens,
    )
    dt = time.perf_counter() - t0
    n_g = out_g.shape[1] - in_ids.shape[1]
    g_txt = tok.decode(out_g[0][in_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"\n=== GRAIL ({n_g/max(dt,1e-6):.1f} tok/s | {len(g_txt.split())}w | stem_echo={stem_echo_score(g_txt):.3f} | anti={antithesis_count(g_txt)}) ===")
    print(g_txt)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="grail-demo", description="Side-by-side min_p vs GRAIL sampler CLI.")
    parser.add_argument("--model", required=True, help="Local path or HuggingFace repo ID.")
    parser.add_argument("--draft-model", default="", help="Optional smaller draft model for sparse draft-contrast (MLX or PyTorch).")
    parser.add_argument("--prompt", required=True, help="Topic or prompt to generate.")
    parser.add_argument("--title", default="", help="Optional document title header.")
    parser.add_argument("--backend", choices=("auto", "mlx", "torch"), default="auto")
    parser.add_argument("--mode", choices=("grail", "cross-frame", "in-turn"), default="cross-frame")
    parser.add_argument("--max-tokens", type=int, default=380)
    parser.add_argument("--proj-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fork", action="store_true", help="Disable opening fork for maximum throughput.")
    parser.add_argument("--compare-minp", action="store_true", help="Also run a standard min_p baseline first.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    backend = args.backend
    if backend == "auto":
        try:
            import mlx.core  # noqa: F401
            backend = "mlx"
        except ImportError:
            backend = "torch"

    if backend == "mlx":
        _run_mlx(args)
    else:
        _run_torch(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
