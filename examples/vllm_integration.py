"""vLLM integration for GRAIL (supports both vLLM V0 `SamplingParams` and vLLM V1 `LogitsProcessor`).

Requirements:
    pip install -e ".[torch]" vllm

Usage (vLLM V0 / offline `LLM.generate`):

    from vllm import LLM, SamplingParams
    from examples.vllm_integration import VllmGrailLogitsProcessor
    from grail_sampler import GrailConfig

    llm = LLM(model="Qwen/Qwen3-4B-Instruct-2507")
    tok = llm.get_tokenizer()
    prompt = "Why B-Trees Still Beat LSM-Trees on Read-Heavy Workloads\\n\\n"

    # Extract lm_head weight once if running in-process (optional; pass None for pure token/stem mode)
    proc = VllmGrailLogitsProcessor(tok, prompt_text=prompt, cfg=GrailConfig.goldilocks())
    params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        min_p=0.0,
        max_tokens=1024,
        logits_processors=[proc],
    )
    outputs = llm.generate([prompt], params)

Usage (vLLM V1 batch engine):
    Register `VllmV1GrailLogitsProcessor` via `--logits-processors examples.vllm_integration:VllmV1GrailLogitsProcessor`
    and enable per-request with `extra_args={"grail_preset": "goldilocks"}` in `SamplingParams`.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

from grail_sampler import GrailConfig, GrailLogitsProcessor


class VllmGrailLogitsProcessor:
    """Per-request vLLM V0 `LogitsProcessor` wrapper around `GrailLogitsProcessor`.

    Supports both vLLM's 2-arg `(token_ids, logits)` and 3-arg
    `(prompt_token_ids, output_token_ids, logits)` calling conventions.
    """

    def __init__(
        self,
        tokenizer: Any,
        lm_head_weight: torch.Tensor | None = None,
        prompt_text: str = "",
        cfg: GrailConfig | None = None,
        device: torch.device | str | None = None,
    ):
        self.proc = GrailLogitsProcessor(
            tokenizer=tokenizer,
            lm_head_weight=lm_head_weight,
            prompt_text=prompt_text,
            cfg=cfg or GrailConfig.goldilocks(),
            device=device,
        )
        self._seen_generated = 0

    def __call__(self, *args: Any) -> torch.Tensor:
        if len(args) == 2:
            token_ids, logits = args
            prompt_ids: Sequence[int] = ()
            gen_ids: Sequence[int] = token_ids
        elif len(args) == 3:
            prompt_ids, gen_ids, logits = args
        else:
            raise TypeError(f"Expected 2 or 3 arguments from vLLM, got {len(args)}")

        # Ingest only newly emitted tokens since the last step.
        if self.proc._prompt_len is None:
            self.proc._prompt_len = len(prompt_ids)
        while self._seen_generated < len(gen_ids):
            self.proc._ingest_last_token(int(gen_ids[self._seen_generated]))
            self._seen_generated += 1

        return self.proc._transform_1d(logits)


class VllmV1GrailLogitsProcessor:
    """Batch-aware vLLM V1 `LogitsProcessor` adapter (`update_state` + `apply`).

    Compatible with `vllm.v1.sample.logits_processor.LogitsProcessor` without importing vLLM
    at module load time. Pass `extra_args={"grail_preset": "goldilocks"}` on a request's
    `SamplingParams` to activate GRAIL for that request inside a shared V1 engine batch.
    """

    def __init__(self, vllm_config: Any, device: torch.device, is_pin_memory: bool = False):
        model_name = getattr(getattr(vllm_config, "model_config", None), "tokenizer", None) or getattr(
            getattr(vllm_config, "model_config", None), "model", ""
        )
        if model_name:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(model_name)
        else:
            self.tok = None
        self.device = device
        self.req_procs: dict[int, GrailLogitsProcessor] = {}
        self.req_outputs: dict[int, Sequence[int]] = {}
        self.req_seen: dict[int, int] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: Any) -> None:
        if batch_update is None:
            return
        for index in getattr(batch_update, "removed", ()):
            self.req_procs.pop(index, None)
            self.req_outputs.pop(index, None)
            self.req_seen.pop(index, None)

        for index, params, prompt_ids, output_ids in getattr(batch_update, "added", ()):
            extra = getattr(params, "extra_args", None) or {}
            preset = extra.get("grail_preset")
            if not preset or self.tok is None:
                self.req_procs.pop(index, None)
                self.req_outputs.pop(index, None)
                self.req_seen.pop(index, None)
                continue
            cfg = (
                GrailConfig.stock_technical()
                if preset == "stock_technical"
                else GrailConfig.minimal_goldilocks()
                if preset == "minimal_goldilocks"
                else GrailConfig.goldilocks()
            )
            prompt_text = self.tok.decode(list(prompt_ids), skip_special_tokens=True)
            proc = GrailLogitsProcessor(self.tok, prompt_text=prompt_text, cfg=cfg, device=self.device)
            proc._prompt_len = len(prompt_ids)
            self.req_procs[index] = proc
            self.req_outputs[index] = output_ids
            self.req_seen[index] = len(output_ids)

        for src, dst, direction in getattr(batch_update, "moved", ()):
            if str(direction).endswith("SWAP"):
                p_src, p_dst = self.req_procs.pop(src, None), self.req_procs.pop(dst, None)
                o_src, o_dst = self.req_outputs.pop(src, None), self.req_outputs.pop(dst, None)
                s_src, s_dst = self.req_seen.pop(src, None), self.req_seen.pop(dst, None)
                if p_src is not None:
                    self.req_procs[dst] = p_src
                    if o_src is not None:
                        self.req_outputs[dst] = o_src
                    if s_src is not None:
                        self.req_seen[dst] = s_src
                if p_dst is not None:
                    self.req_procs[src] = p_dst
                    if o_dst is not None:
                        self.req_outputs[src] = o_dst
                    if s_dst is not None:
                        self.req_seen[src] = s_dst
            else:
                if src in self.req_procs:
                    self.req_procs[dst] = self.req_procs.pop(src)
                    self.req_outputs[dst] = self.req_outputs.pop(src, ())
                    self.req_seen[dst] = self.req_seen.pop(src, 0)
                else:
                    self.req_procs.pop(dst, None)
                    self.req_outputs.pop(dst, None)
                    self.req_seen.pop(dst, None)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.req_procs:
            return logits
        out = logits.clone()
        for row_idx, proc in list(self.req_procs.items()):
            if proc is not None and 0 <= row_idx < out.shape[0]:
                out_ids = self.req_outputs.get(row_idx, ())
                seen = self.req_seen.get(row_idx, 0)
                while seen < len(out_ids):
                    proc._ingest_last_token(int(out_ids[seen]))
                    seen += 1
                self.req_seen[row_idx] = seen
                out[row_idx] = proc._transform_1d(out[row_idx])
        return out
