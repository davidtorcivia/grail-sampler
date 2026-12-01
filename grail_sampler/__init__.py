"""GRAIL: Geometric Riemannian Anti-Echo & Long-Horizon Decoding.

Model-agnostic, logit-space prose & creativity sampler for any autoregressive LLM.
Supports both PyTorch / HuggingFace (`GrailLogitsProcessor`, `GrailSCLogitsProcessor`)
and Apple Silicon MLX (`GrailSampler`, `GrailSCSampler`, `GrailSMCSampler`) without
requiring both backends to be installed.
"""
from __future__ import annotations

__version__ = "0.14.0"

from .common import (
    ABSTRACT_OPENER_RE,
    BYLINE_META_PUNCT,
    BYLINE_META_WORDS,
    DEFAULT_NEG_RLHF_SYSTEM,
    DUAL_NEG_TEXTBOOK_SYSTEM,
    OPENER_CLASSES,
    OPENER_WORD_TO_CLASS,
    REASONING_CONTROL_TOKENS,
    WEB_ARTIFACT_RE,
    GrailConfig,
    GrailSCConfig,
    antithesis_count,
    auto_document_frame,
    bimodal_mud_boost,
    bimodal_spine_temp,
    build_cross_frame_prompts,
    build_inturn_contrast_prompts,
    self_echo_score,
    stem_echo_score,
    surprisal_psd_metrics,
)

__all__ = [
    "__version__",
    "ABSTRACT_OPENER_RE",
    "BYLINE_META_PUNCT",
    "BYLINE_META_WORDS",
    "DEFAULT_NEG_RLHF_SYSTEM",
    "DUAL_NEG_TEXTBOOK_SYSTEM",
    "OPENER_CLASSES",
    "OPENER_WORD_TO_CLASS",
    "REASONING_CONTROL_TOKENS",
    "WEB_ARTIFACT_RE",
    "GrailConfig",
    "GrailLogitsProcessor",
    "GrailSCConfig",
    "GrailSCLogitsProcessor",
    "GrailSampler",
    "GrailSCSampler",
    "GrailSMCSampler",
    "antithesis_count",
    "auto_document_frame",
    "bimodal_mud_boost",
    "bimodal_spine_temp",
    "build_cross_frame_prompts",
    "build_inturn_contrast_prompts",
    "dequant_lm_head_norm",
    "generate_draft_sc",
    "generate_sc",
    "make_batched_grail_stepper",
    "make_batched_sc_stepper",
    "make_draft_sc_stepper",
    "merge_mlx_caches",
    "restore_mlx_cache",
    "self_echo_score",
    "snapshot_mlx_cache",
    "stem_echo_score",
    "surprisal_psd_metrics",
]


def __getattr__(name: str):
    """Lazily expose PyTorch and MLX backends so installs need only one framework."""
    if name in ("GrailLogitsProcessor", "GrailSCLogitsProcessor", "generate_sc", "generate_draft_sc"):
        from . import torch_processor
        return getattr(torch_processor, name)
    if name in ("GrailSampler", "dequant_lm_head_norm", "make_batched_grail_stepper"):
        from . import mlx_grail
        return getattr(mlx_grail, name)
    if name in ("GrailSCSampler", "make_batched_sc_stepper", "make_draft_sc_stepper", "merge_mlx_caches", "snapshot_mlx_cache", "restore_mlx_cache"):
        from . import mlx_grail_sc
        return getattr(mlx_grail_sc, name)
    if name == "GrailSMCSampler":
        from . import mlx_smc
        return mlx_smc.GrailSMCSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
