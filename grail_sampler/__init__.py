"""GRAIL: Geometric Riemannian Anti-Echo & Long-Horizon Decoding (0 MB, 0 Model Hooks).

Model-agnostic, logit-space prose & creativity sampler for any autoregressive LLM.
Supports both PyTorch / HuggingFace (`GrailLogitsProcessor`, `GrailSCLogitsProcessor`)
and Apple Silicon MLX (`GrailSampler`, `GrailSCSampler`) without requiring both backends
to be installed.
"""
from __future__ import annotations

__version__ = "0.6.0"

from .common import (
    DEFAULT_NEG_RLHF_SYSTEM,
    GrailConfig,
    GrailSCConfig,
    antithesis_count,
    auto_document_frame,
    self_echo_score,
    stem_echo_score,
)

__all__ = [
    "__version__",
    "DEFAULT_NEG_RLHF_SYSTEM",
    "GrailConfig",
    "GrailLogitsProcessor",
    "GrailSCConfig",
    "GrailSCLogitsProcessor",
    "GrailSampler",
    "GrailSCSampler",
    "antithesis_count",
    "auto_document_frame",
    "dequant_lm_head_norm",
    "self_echo_score",
    "stem_echo_score",
]


def __getattr__(name: str):
    """Lazily expose PyTorch and MLX backends so installs need only one framework."""
    if name in ("GrailLogitsProcessor", "GrailSCLogitsProcessor"):
        from . import torch_processor
        return getattr(torch_processor, name)
    if name in ("GrailSampler", "dequant_lm_head_norm"):
        from . import mlx_grail
        return getattr(mlx_grail, name)
    if name == "GrailSCSampler":
        from . import mlx_grail_sc
        return mlx_grail_sc.GrailSCSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
