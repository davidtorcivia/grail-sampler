"""SGLang integration for GRAIL (`CustomLogitProcessor` adapter).

Requirements:
    pip install -e ".[torch]" sglang

Usage (SGLang offline `Engine` or OpenAI server with `--enable-custom-logit-processor`):

    import sglang as sgl
    from examples.sglang_integration import SglangGrailLogitProcessor

    llm = sgl.Engine(
        model_path="Qwen/Qwen3-4B-Instruct-2507",
        enable_custom_logit_processor=True,
    )
    out = llm.generate(
        ["Why B-Trees Still Beat LSM-Trees on Read-Heavy Workloads\\n\\n"],
        sampling_params={
            "temperature": 1.0,
            "top_p": 1.0,
            "max_new_tokens": 1024,
            "custom_params": {
                "__req_id": "req-1",
                "preset": "goldilocks",
                "model_name": "Qwen/Qwen3-4B-Instruct-2507",
            },
        },
        custom_logit_processor=SglangGrailLogitProcessor().to_str(),
    )
"""
from __future__ import annotations

from typing import Any

import torch

from grail_sampler import GrailConfig, GrailLogitsProcessor

try:
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor as _BaseLogitProcessor
except ImportError:  # Allow importing & unit-testing without sglang installed
    class _BaseLogitProcessor:  # type: ignore[no-redef]
        def __call__(self, logits: torch.Tensor, custom_param_list: list[dict[str, Any]]) -> torch.Tensor:
            raise NotImplementedError


class SglangGrailLogitProcessor(_BaseLogitProcessor):
    """Per-request stateful GRAIL processor for SGLang's `CustomLogitProcessor` hook."""

    def __init__(self, tokenizer: Any | None = None):
        super().__init__()
        self._tok = tokenizer
        self._procs: dict[str, GrailLogitsProcessor] = {}

    def _get_tokenizer(self, model_name: str) -> Any:
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(model_name)
        return self._tok

    def _get_or_create(self, params: dict[str, Any], device: torch.device, vocab_size: int) -> GrailLogitsProcessor | None:
        req_id = str(params.get("__req_id") or params.get("req_id") or "")
        if not req_id:
            return None
        proc = self._procs.get(req_id)
        if proc is None:
            preset = params.get("preset", "goldilocks")
            cfg = (
                GrailConfig.stock_technical()
                if preset == "stock_technical"
                else GrailConfig.minimal_goldilocks()
                if preset == "minimal_goldilocks"
                else GrailConfig.goldilocks()
            )
            tok = self._get_tokenizer(params.get("model_name", ""))
            proc = GrailLogitsProcessor(
                tokenizer=tok,
                lm_head_weight=None,
                prompt_text=params.get("prompt_text", ""),
                cfg=cfg,
                device=device,
                vocab_size=vocab_size,
            )
            self._procs[req_id] = proc
        return proc

    def __call__(self, logits: torch.Tensor, custom_param_list: list[dict[str, Any]]) -> torch.Tensor:
        out = logits.clone()
        for row_idx, params in enumerate(custom_param_list):
            if not params:
                continue
            proc = self._get_or_create(params, out.device, int(out.shape[-1]))
            if proc is None:
                continue
            last_tok = params.get("last_token_id")
            if last_tok is not None:
                proc._ingest_last_token(int(last_tok))
            out[row_idx] = proc._transform_1d(out[row_idx])
        return out
