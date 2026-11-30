#!/usr/bin/env python3
"""HuggingFace Transformers integration for single-stream GRAIL and dual-stream GRAIL-SC.

Requirements:
    pip install -e ".[torch]" transformers accelerate

Examples:
    python examples/huggingface_grail.py --model Qwen/Qwen3-4B-Instruct-2507 --mode grail
    python examples/huggingface_grail.py --model Qwen/Qwen3-4B-Instruct-2507 --mode grail-sc
"""
from __future__ import annotations

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grail_sampler import (
    DEFAULT_NEG_RLHF_SYSTEM,
    GrailConfig,
    GrailLogitsProcessor,
    GrailSCConfig,
    GrailSCLogitsProcessor,
    auto_document_frame,
)


def run_grail(model_id: str, prompt: str, max_new_tokens: int = 512) -> str:
    """Single-stream GRAIL via standard `model.generate(..., logits_processor=[proc])`."""
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

    # Role-free document header bypasses chat-role support collapse (Law 5).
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
    """Dual-stream self-contrastive GRAIL-SC (0 MB extra weights, synchronized KV caches)."""
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

    pos_text = auto_document_frame(prompt, style="notes")
    neg_text = tok.apply_chat_template(
        [
            {"role": "system", "content": DEFAULT_NEG_RLHF_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

    pos_ids = tok(pos_text, return_tensors="pt").input_ids.to(model.device)
    neg_ids = tok(neg_text, return_tensors="pt").input_ids.to(model.device)

    lm_head = model.get_output_embeddings()
    sc = GrailSCLogitsProcessor(
        tokenizer=tok,
        lm_head_weight=lm_head.weight if lm_head is not None else None,
        prompt_text=prompt,
        cfg=GrailSCConfig.stock_technical(),
    )

    eos_ids = {tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set(tok.eos_token_id or [])
    generated: list[int] = []

    with torch.inference_mode():
        out_p = model(input_ids=pos_ids, use_cache=True)
        out_n = model(input_ids=neg_ids, use_cache=True)
        kv_p, kv_n = out_p.past_key_values, out_n.past_key_values
        z_p, z_n = out_p.logits[0, -1], out_n.logits[0, -1]

        for _ in range(max_new_tokens):
            z_out, _jsd_gate = sc.step_logits(z_p, z_n)
            nxt = int(torch.distributions.Categorical(logits=z_out).sample().item())
            if nxt in eos_ids:
                break
            generated.append(nxt)
            sc.ingest(nxt)

            step_tok = torch.tensor([[nxt]], device=model.device, dtype=torch.long)
            out_p = model(input_ids=step_tok, past_key_values=kv_p, use_cache=True)
            out_n = model(input_ids=step_tok, past_key_values=kv_n, use_cache=True)
            kv_p, kv_n = out_p.past_key_values, out_n.past_key_values
            z_p, z_n = out_p.logits[0, -1], out_n.logits[0, -1]

    return tok.decode(generated, skip_special_tokens=True)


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
