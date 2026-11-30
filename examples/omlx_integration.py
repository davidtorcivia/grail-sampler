"""oMLX server integration for GRAIL (`omlx/scheduler.py` logits-processor hook).

oMLX executes per-request `logits_processors` with the mlx-lm signature:
    logits = processor(tokens, logits)

When GRAIL is attached in `omlx/scheduler.py`, pair it with a passthrough sampler
(`temp=1.0, top_p=1.0, min_p=0.0, top_k=0`) so oMLX does not re-truncate GRAIL's
unclipped word-boundary tail or distort MTP speculative acceptance.

1. Per-model activation in `~/.omlx/grail_models.json`:

    {
      "enabled_models": [
        "artaud-ink2m-v3-tech-rl130",
        "Qwen3.6-35B-A3B"
      ],
      "preset": "goldilocks"
    }

2. Wire `OmlxGrailLogitsProcessor` into `omlx/scheduler.py`:

    _grail_proc = self._maybe_make_grail_processor(sampling_params, request)
    if _grail_proc is not None:
        logits_processors.append(_grail_proc)
        sampler = omlx_make_shared_sampler(temp=1.0, top_p=1.0, min_p=0.0, top_k=0)

3. Query any GRAIL-enabled model over oMLX's standard OpenAI-compatible API:

    curl http://127.0.0.1:8000/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model": "artaud-ink2m-v3-tech-rl130", "temperature": 1.0, "messages": [...]}'
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

from grail_sampler import GrailConfig


def load_omlx_grail_config(
    model_name: str,
    config_path: str | pathlib.Path = "~/.omlx/grail_models.json",
) -> GrailConfig | None:
    """Return a `GrailConfig` if `model_name` is enabled in `~/.omlx/grail_models.json`."""
    path = pathlib.Path(config_path).expanduser()
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    enabled = set(data.get("enabled_models", []))
    if model_name not in enabled:
        return None

    preset = data.get("preset", "goldilocks")
    if preset == "minimal_goldilocks":
        cfg = GrailConfig.minimal_goldilocks()
    elif preset == "stock_technical":
        cfg = GrailConfig.stock_technical()
    else:
        cfg = GrailConfig.goldilocks()

    # Optional per-model field overrides in grail_models.json
    overrides = data.get("overrides", {}).get(model_name, {})
    for k, v in overrides.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


class OmlxGrailLogitsProcessor:
    """Adapter exposing GRAIL to oMLX's `(tokens, logits) -> logits` processor chain.

    Works with either MLX arrays (`mlx.core.array`) or PyTorch tensors so the same adapter
    can be unit-tested on CPU without Metal and deployed directly inside oMLX on Apple Silicon.
    """

    def __init__(
        self,
        tokenizer: Any,
        lm_head_weight: Any = None,
        prompt_text: str = "",
        cfg: GrailConfig | None = None,
    ):
        import numpy as np
        import torch
        from grail_sampler import GrailLogitsProcessor

        if lm_head_weight is not None and not isinstance(lm_head_weight, torch.Tensor):
            if type(lm_head_weight).__module__.startswith("mlx"):
                import mlx.core as mx
                lm_head_weight = lm_head_weight.astype(mx.float32)
            w_tensor = torch.from_numpy(np.asarray(lm_head_weight, dtype=np.float32))
        else:
            w_tensor = lm_head_weight

        self._torch = torch
        self._np = np
        self._proc = GrailLogitsProcessor(
            tokenizer=tokenizer,
            lm_head_weight=w_tensor,
            prompt_text=prompt_text,
            cfg=cfg or GrailConfig.goldilocks(),
            device="cpu",
        )

    def reset(self) -> None:
        self._proc.reset()

    def __call__(self, tokens: Any, logits: Any) -> Any:
        """Transform `(tokens, logits)` in oMLX's decode loop, preserving array type & shape."""
        is_mlx = type(logits).__module__.startswith("mlx")
        orig_ndim = len(logits.shape)

        tok_list = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        if tok_list and isinstance(tok_list[0], list):
            tok_list = tok_list[0]
        input_ids = self._torch.tensor([tok_list], dtype=torch.long if (torch := self._torch) else None)

        if is_mlx:
            import mlx.core as mx
            logits_np = self._np.asarray(logits.astype(mx.float32), dtype=self._np.float32)
        else:
            logits_np = self._np.asarray(logits, dtype=self._np.float32)
        logits_2d = logits_np[None, :] if orig_ndim == 1 else logits_np
        scores = self._torch.from_numpy(logits_2d)

        out_scores = self._proc(input_ids, scores).numpy()
        out_arr = out_scores[0] if orig_ndim == 1 else out_scores

        if is_mlx:
            import mlx.core as mx
            return mx.array(out_arr, dtype=logits.dtype)
        return out_arr
