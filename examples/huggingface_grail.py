#!/usr/bin/env python3
"""HuggingFace Transformers integration for single-stream GRAIL and batched B=2 GRAIL-SC.

Requirements:
    pip install -e ".[torch]" transformers

Examples:
    python examples/huggingface_grail.py --model Qwen/Qwen3-4B-Instruct-2507 --mode grail
    python examples/huggingface_grail.py --model Qwen/Qwen3-4B-Instruct-2507 --mode grail-sc
"""
from __future__ import annotations

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grail_sampler import (
    GrailConfig,
    GrailLogitsProcessor,
    GrailSCConfig,
    auto_document_frame,
    build_cross_frame_prompts,
    generate_sc,
)


def _load_model(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if dev == "cuda" else (torch.float16 if dev == "mps" else torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(dev)
    model.eval()
    return model, tok


def run_grail(model_id: str, prompt: str, max_new_tokens: int = 512) -> str:
    """Single-stream GRAIL via standard `model.generate(..., logits_processor=[proc])`."""
    model, tok = _load_model(model_id)

    doc_prompt = auto_document_frame(prompt, style="notes")
    inputs = tok(doc_prompt, return_tensors="pt").to(model.device)

    lm_head = model.get_output_embeddings()
    lm_weight = lm_head.weight if lm_head is not None else None

    proc = GrailLogitsProcessor(
        tokenizer=tok,
        lm_head_weight=lm_weight,
        prompt_text=prompt,
        cfg=GrailConfig.goldilocks(),
    )

    with torch.inference_mode():
        # Pass temperature=1.0, top_p=1.0, top_k=0 so HF generation_config defaults never re-clip GRAIL's tail.
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            logits_processor=[proc],
            max_new_tokens=max_new_tokens,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def run_grail_sc(model_id: str, prompt: str, max_new_tokens: int = 512) -> str:
    """Batched B=2 Cross-Frame GRAIL-SC via `generate_sc()` (CPU, CUDA, and Apple MPS)."""
    model, tok = _load_model(model_id)
    _, pos_ids, neg_ids = build_cross_frame_prompts(tok, prompt, neg_style="chat_textbook")
    res = generate_sc(
        model,
        tok,
        pos_ids,
        neg_ids,
        prompt_text=prompt,
        cfg=GrailSCConfig.stock_technical(),
        max_new_tokens=max_new_tokens,
    )
    return res["text"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRAIL / GRAIL-SC with HuggingFace Transformers.")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--mode", choices=["grail", "grail-sc"], default="grail")
    parser.add_argument(
        "--prompt",
        default="Write a technical essay explaining why B-trees still beat LSM-trees on read-heavy workloads.",
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    fn = run_grail if args.mode == "grail" else run_grail_sc
    print(fn(args.model, args.prompt, max_new_tokens=args.max_tokens))


if __name__ == "__main__":
    main()
