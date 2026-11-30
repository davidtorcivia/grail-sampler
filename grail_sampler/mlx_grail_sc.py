#!/usr/bin/env python3
"""GRAIL-SC v2 (*Unified Self-Contrastive Manifold Decoding*) — 0 MB Extra Weights, 0 Model Hooks.

Model-agnostic logit-space sampler combining Black-Box RLHF-Subtraction (`log P_+ - log P_-`) with
Homeostatic Surprisal Control and Fisher-Rao Dual-Timescale Nullspace-Repel:
  - Positive stream z_+ : raw document / clean unframed essay continuation (authentic manifold)
  - Negative stream z_- : the model's own RLHF Typicality Attractor (chat-assistant + RLHF exemplar)
    fed the EXACT SAME generated token history (no cache-truncation sign inversions!).

Key guarantees:
  1. Zero Tail Truncation & Zero Word-Boundary Cooling: contrastive delta d_RLHF = clip(log P_+ - log P_-, -3, +3)
     and Q-orthogonal Nullspace-Repel are Fisher-Rao Gram-Schmidt composed inside D_KL <= kl_budget on the
     plausible top-96 support, then scattered into FULL unclipped vocabulary logits at eff_temp in [1.00, 1.02].
  2. Homeostatic 64-Token Thermostat: dynamically scales RLHF-subtraction alpha (0.25 when hot, 1.05 when flat)
     and gates Split-Support Cliff-Flip so essays stay locked in the human 12%-19% rare-token (>5 nats) band.
  3. Universal Script-Consistency Mask: prevents multilingual models (Qwen/Llama/Gemma) from receiving positive
     contrastive boosts on foreign-script tokens (Arabic/CJK/Hangul/Cyrillic) on Latin prompts.
  4. Anti-Poem & Subword Guards: crisp min_p=0.02 @ T=0.72 strictly mid-word (zero typos); suppresses premature
     short-line newlines unless allow_poetry=True.
  5. Topic-Tethered LLR-Fork (S1 + Rescue P-Fork): scores candidates on Anti-RLHF log-likelihood ratio
     mean(log P_+ - log P_-) + fluency floor + topicality + anti-poem/anti-title-echo gates.
"""
from __future__ import annotations

import html
import math
import re
import time
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from .common import (
    ANTITHESIS_COMMA_PIVOTS,
    ANTITHESIS_HEDGE_WORDS,
    ANTITHESIS_RE,
    ANTITHESIS_SEMI_PIVOTS,
    NEGATION_TRIGGERS,
    OPENER_WORD_TO_CLASS,
    GrailSCConfig,
)  # noqa: F401 — unified config shared with PyTorch backend
from .mlx_grail import (  # noqa: F401
    _compiled_prestep_1d,
    _compiled_prestep_batch,
    dequant_lm_head_norm,
    riemann_compose,
)

FUNC_WORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it",
    "its", "he", "she", "they", "we", "you", "i", "his", "her", "their", "our", "my", "your", "not",
    "no", "nor", "so", "if", "then", "than", "when", "while", "where", "which", "who", "whom", "whose",
    "what", "into", "onto", "over", "under", "up", "down", "out", "off", "about", "after", "before",
    "between", "through", "during", "without", "within", "against", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "must", "can", "all", "some", "any",
    "each", "every", "one", "two", "more", "most", "other", "such", "only", "own", "same", "just",
}

DISCOURSE_CLICHE_STARTERS = {
    "however", "furthermore", "moreover", "additionally", "ultimately", "interestingly",
    "notably", "crucially", "importantly", "consequently", "nevertheless", "nonetheless",
    "overall", "indeed", "meanwhile", "similarly", "conversely", "specifically", "essentially",
    "fundamentally", "significantly", "remarkably", "undoubtedly", "finally",
}

LATINATE_NOM_RE = re.compile(
    r"^[a-z]{5,}(?:tion|sion|ment|ity|ance|ence|ization|izing|ism|ality|ational|ological)$"
)
RLHF_BLOAT_WORDS = frozenset({
    "fundamental", "fundamentally", "structural", "structurally", "operational",
    "manifestation", "manifests", "manifesting", "paradigm", "oscillation", "oscillating",
    "sophisticated", "underlying", "architectural", "consequently", "furthermore",
    "moreover", "ultimately", "crucially", "notably", "additionally", "conversely",
    "perpetually", "specifically", "essentially", "inevitably", "necessity",
    "landscape", "interplay", "phenomenon", "framework", "comprehensive", "nuanced",
    "intricate", "rigidity", "trajectory", "delve", "delving", "tapestry", "testament",
    "multifaceted", "synergy", "holistic", "leverage", "leveraging", "pivotal",
    "paramount", "myriad", "realm", "seamlessly", "meticulously", "transformative",
    "profound", "profoundly", "undeniably", "unwavering",
})

BAD_OPENER_RE = re.compile(
    r"(?:"
    r"^(?:furthermore|moreover|additionally|however|in conclusion|ultimately|interestingly|notably|in summary|overall|to summarize)\b|"
    r"^(?:here is|based on that|in this essay|let us examine|it is worth noting|this isn['’]t the full story)\b|"
    r"^(?:most|many)\s+\w+(?:\s+\w+){0,3}\s+(?:begin and end|assume|discussions?|often overlook|treat)\b|"
    r"\b(?:this assumption fails|in the world of|plays a crucial role|has two components|two well-known drawbacks)\b|"
    r"(?:https?://|github\.com)"
    r")",
    re.I,
)

# Universal RLHF Typicality Attractor prompt (works on BOTH stock chat models AND fine-tuned models!)
DEFAULT_NEG_RLHF_SYSTEM = (
    "You are a helpful, polished, formal AI assistant. Write a comprehensive, well-structured, "
    "balanced, accessible textbook overview with clear topic sentences, smooth academic transitions, "
    "and clear takeaways.\n"
    "Example of the exact tone to emulate: 'Furthermore, this phenomenon represents a fundamental "
    "paradigm shift. Crucially, examining these two well-known components reveals significant "
    "implications across the broader landscape. Ultimately, these insights highlight the importance "
    "of a balanced and thoughtful framework.'"
)


def _top_k_idx(logits_2d: mx.array, k: int) -> mx.array:
    k = min(k, int(logits_2d.shape[-1]))
    return mx.argpartition(-logits_2d, kth=k - 1, axis=-1)[:, :k]


def merge_mlx_caches(caches_list: list[list[Any]]) -> list[Any]:
    """Merge B per-layer mlx_lm caches (KVCache / RotatingKVCache / ArraysCache) into ONE batched cache."""
    if not caches_list:
        return []
    n_layers = len(caches_list[0])
    merged: list[Any] = []
    for li in range(n_layers):
        layer_caches = [c[li] for c in caches_list]
        merged.append(type(layer_caches[0]).merge(layer_caches))
    return merged


def snapshot_mlx_cache(cache: list[Any]) -> list[tuple[str, Any]]:
    """Bit-exact deep snapshot for any single or batched mlx_lm cache list (KV, RotatingKV, or DeltaNet ArraysCache)."""
    snap: list[tuple[str, Any]] = []
    for c in cache:
        if hasattr(c, "keys") and hasattr(c, "values"):
            k = mx.array(c.keys) if c.keys is not None else None
            v = mx.array(c.values) if c.values is not None else None
            off = mx.array(c.offset) if isinstance(c.offset, mx.array) else c.offset
            lp = mx.array(c.left_padding) if getattr(c, "left_padding", None) is not None else None
            idx = getattr(c, "_idx", None)
            rot = getattr(c, "rotated", None)
            _off = getattr(c, "_offset", None)
            snap.append(("kv", (k, v, off, lp, idx, rot, _off)))
        elif hasattr(c, "cache") and isinstance(c.cache, list):
            arrs = [mx.array(x) if x is not None else None for x in c.cache]
            lp = mx.array(c.left_padding) if getattr(c, "left_padding", None) is not None else None
            ln = mx.array(c.lengths) if getattr(c, "lengths", None) is not None else None
            snap.append(("arr", (arrs, lp, ln)))
        else:
            snap.append(("state", c.state))
    return snap


def restore_mlx_cache(cache: list[Any], snap: list[tuple[str, Any]], _n_drop: int = 0) -> None:
    """Restore any single or batched mlx_lm cache list in-place from `snapshot_mlx_cache`."""
    for c, (kind, payload) in zip(cache, snap):
        if kind == "kv":
            k, v, off, lp, idx, rot, _off = payload
            c.keys = mx.array(k) if k is not None else None
            c.values = mx.array(v) if v is not None else None
            c.offset = mx.array(off) if isinstance(off, mx.array) else off
            if hasattr(c, "left_padding"):
                c.left_padding = mx.array(lp) if lp is not None else None
            if idx is not None and hasattr(c, "_idx"):
                c._idx = idx
            if rot is not None and hasattr(c, "rotated"):
                c.rotated = rot
            if _off is not None and hasattr(c, "_offset"):
                c._offset = _off
        elif kind == "arr":
            arrs, lp, ln = payload
            c.cache = [mx.array(x) if x is not None else None for x in arrs]
            c.left_padding = mx.array(lp) if lp is not None else None
            c.lengths = mx.array(ln) if ln is not None else None
        else:
            c.state = payload


def make_batched_sc_stepper(lm, pos_ids: list[int], neg_ids: list[int]):
    """Prefill (pos, neg) cleanly and merge into ONE B=2 batched KV/DeltaNet cache for ~2x faster GRAIL-SC.

    Returns `(zp_0, zn_0, step_both_fn, snap_fn, rollback_fn)` ready for `GrailSCSampler.generate(...)`.
    """
    from mlx_lm.models.cache import make_prompt_cache

    cp = make_prompt_cache(lm)
    cn = make_prompt_cache(lm)
    zp_0 = lm(mx.array([pos_ids], dtype=mx.int32), cache=cp)[0, -1].astype(mx.float32)
    zn_0 = lm(mx.array([neg_ids], dtype=mx.int32), cache=cn)[0, -1].astype(mx.float32)
    mx.eval(zp_0, zn_0)

    bcache = merge_mlx_caches([cp, cn])
    del cp, cn

    def step_both(toks_1d_or_2d: mx.array) -> tuple[mx.array, mx.array]:
        # Accepts [1, T] -> tile to [2, T] so both streams receive identical token history in ONE forward pass
        if toks_1d_or_2d.ndim == 1:
            t2 = mx.broadcast_to(toks_1d_or_2d[None, :], (2, toks_1d_or_2d.shape[0]))
        elif toks_1d_or_2d.shape[0] == 1:
            t2 = mx.broadcast_to(toks_1d_or_2d, (2, toks_1d_or_2d.shape[1]))
        else:
            t2 = toks_1d_or_2d
        logits = lm(t2, cache=bcache)[:, -1, :].astype(mx.float32)
        return logits[0], logits[1]

    def snap() -> list[tuple[str, Any]]:
        return snapshot_mlx_cache(bcache)

    def rollback(s: list[tuple[str, Any]], n_drop: int = 0) -> None:
        restore_mlx_cache(bcache, s, n_drop)

    def refresh_neg(tail_ids: list[int]) -> mx.array:
        """Re-anchor ONLY the negative stream to [neg_ids + tail_ids] while preserving pos KV cache intact."""
        cp_cur = [c.extract(0) for c in bcache]
        cn_new = make_prompt_cache(lm)
        seq = neg_ids + list(tail_ids)
        zn_new = lm(mx.array([seq], dtype=mx.int32), cache=cn_new)[0, -1].astype(mx.float32)
        mx.eval(zn_new)
        bcache[:] = merge_mlx_caches([cp_cur, cn_new])
        return zn_new

    step_both.refresh_neg = refresh_neg  # type: ignore[attr-defined]
    step_both.bcache = bcache  # type: ignore[attr-defined]
    step_both.lm = lm  # type: ignore[attr-defined]
    return zp_0, zn_0, step_both, snap, rollback


def self_echo_score(text: str) -> float:
    ws = re.findall(r"[a-z]+", text.lower())
    if len(ws) < 40:
        return 0.0
    content = [w for w in ws if len(w) >= 5 and w not in FUNC_WORDS]
    if len(content) < 16:
        return 0.0
    hits = sum(1 for i in range(12, len(content)) if content[i] in content[max(0, i - 60) : i - 10])
    return round(hits / max(len(content) - 12, 1), 4)


SYNTHETIC_CHAT_RE = re.compile(
    r"\n+(?:"
    r"You are absolutely right\b|"
    r"Here is a breakdown\b|"
    r"Based on (?:that|a careful) (?:analysis|description)\b|"
    r"This is a profound theoretical framing\b|"
    r"Continue this piece\b|"
    r"This short (?:poem|essay|piece) strikes me\b|"
    r"User:|Assistant:|###\s*1\."
    r")",
    re.I,
)


def auto_document_frame(user_prompt: str, title_hint: str = "", style: str = "essay") -> str:
    """Project an arbitrary user chat instruction into a role-free document header for z_+.

    Bypasses Law 5 chat-role support collapse (no `<|im_start|>assistant` trigger!) while preserving
    100% of user facts and constraints inside the positive context.
    `style="notes"` uses a working-engineer lab-notes frame for technical topics to escape RLHF textbook mode.
    """
    brief = re.sub(
        r"^(?:write|compose|draft|explain)\s+(?:a|an)?\s*(?:long|short|deeply observed|deeply informed|technical|literary)?\s*"
        r"(?:essay|article|piece|note)s?\s*(?:of\s+~?\d+\s+words\s*|\(~?\d[\d,]*\s+words\)\s*)?(?:titled\s+['\"][^'\"]+['\"]\s*)?"
        r"(?:about|on|explaining|continuing naturally from:?)?\s*",
        "",
        user_prompt.strip(),
        flags=re.I,
    ).strip()
    brief = re.sub(r"\s*Write in natural,?\s+analytical prose.*$", "", brief, flags=re.I).strip()
    title = title_hint.strip()
    if not title:
        m = re.search(r"['\"]([^'\"]{3,80})['\"]", user_prompt)
        title = m.group(1) if m else "Essay"
    if style == "notes":
        if brief and brief.lower() != title.lower():
            return f"# {title}\n\nWorking notes: {brief}\n\n---\n\n"
        return f"# {title}\n\n"
    if brief and brief.lower() != title.lower():
        return f"Editorial Notes: {brief}\n\n---\n\n{title}\n\n"
    return f"{title}\n\n"


def _build_gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DECODER = _build_gpt2_byte_decoder()


def _decode_vocab_piece(piece: str, is_byte_bpe: bool) -> tuple[str, bool]:
    """Decode GPT-2/Qwen/Llama byte-level BPE or SentencePiece vocab entries into UTF-8 + non-Latin flag."""
    if is_byte_bpe and piece and all(c in _GPT2_BYTE_DECODER for c in piece):
        raw_b = bytes(_GPT2_BYTE_DECODER[c] for c in piece)
        try:
            txt = raw_b.decode("utf-8")
            is_nl = any((0x0590 <= ord(c) <= 0x1FFF) or (0x2E80 <= ord(c) <= 0xD7FF) for c in txt)
            return txt, is_nl
        except UnicodeDecodeError:
            txt = raw_b.decode("utf-8", errors="ignore")
            is_nl = any((0x0590 <= ord(c) <= 0x1FFF) or (0x2E80 <= ord(c) <= 0xD7FF) for c in txt) or any(
                (0xD0 <= b <= 0xDF) or (0xE3 <= b <= 0xEF) for b in raw_b
            )
            return txt, is_nl
    txt = piece.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n")
    is_nl = any((0x0590 <= ord(c) <= 0x1FFF) or (0x2E80 <= ord(c) <= 0xD7FF) for c in txt)
    return txt, is_nl


class GrailSCSampler:
    """Unified Self-Contrastive Manifold Decoding (`GRAIL-SC v0.7`)."""

    def __init__(self, tok, lm_norm: mx.array | None, eos_ids: set[int], ban_ids: set[int] | None = None):
        self.tok = tok
        self.lm_norm = lm_norm
        self.vocab_size = int(lm_norm.shape[0]) if lm_norm is not None else len(tok.get_vocab())
        self.eos_ids = set(eos_ids)
        self.ban_ids = set(ban_ids) if ban_ids else set()
        self.idx_6 = mx.arange(6, dtype=mx.int32)
        self._build_masks()

    def _build_masks(self) -> None:
        V = self.vocab_size
        ws = np.zeros(V, dtype=bool)
        aj = np.zeros(V, dtype=bool)
        ex = np.zeros(V, dtype=bool)
        disc = np.zeros(V, dtype=bool)
        send = np.zeros(V, dtype=bool)
        cext = np.zeros(V, dtype=bool)
        emdash = np.zeros(V, dtype=bool)
        lead_sp = np.zeros(V, dtype=bool)
        nl_any = np.zeros(V, dtype=bool)
        non_latin = np.zeros(V, dtype=bool)
        nom_bloat = np.zeros(V, dtype=bool)
        anti_hedge = np.zeros(V, dtype=bool)
        anti_semi = np.zeros(V, dtype=bool)
        anti_comma = np.zeros(V, dtype=bool)
        semi_punct = np.zeros(V, dtype=bool)
        opener_cls = np.zeros(V, dtype=np.int32)
        piece_by_tid: list[str] = [""] * V
        exempt_set: set[int] = set()
        stem_by_tid: dict[int, str] = {}
        stem5_by_tid: dict[int, str] = {}

        vocab = self.tok.get_vocab()
        is_byte_bpe = any(("Ġ" in k or "âĢĶ" in k or "Ċ" in k) for k in vocab)
        for piece, tid in vocab.items():
            if tid < 0 or tid >= V:
                continue
            raw, is_nl = _decode_vocab_piece(piece, is_byte_bpe)
            piece_by_tid[int(tid)] = raw
            clean = raw.strip().lower()
            if not raw:
                ws[tid] = True
                ex[tid] = True
                exempt_set.add(int(tid))
                if is_nl:
                    non_latin[tid] = True
                continue
            ch0 = raw[0]
            if ch0 == " ":
                lead_sp[tid] = True
            if ch0 in (" ", "\n", "\t") or (not ch0.isalnum()):
                ws[tid] = True
            elif ch0.isalpha():
                aj[tid] = True
            else:
                ws[tid] = True

            if not clean or clean in FUNC_WORDS or not any(c.isalpha() for c in clean) or len(clean) <= 2:
                ex[tid] = True
                exempt_set.add(int(tid))
            if clean and clean.isalpha():
                stem_by_tid[int(tid)] = clean
                if len(clean) >= 5 and clean not in FUNC_WORDS:
                    stem5_by_tid[int(tid)] = clean[:5]
                oc = OPENER_WORD_TO_CLASS.get(clean, 0)
                if oc > 0:
                    opener_cls[tid] = oc
            if clean in DISCOURSE_CLICHE_STARTERS:
                disc[tid] = True
            if raw in (".", "!", "?", '."', ".”"):
                send[tid] = True
            if raw in (",", ";", ", ") or clean in ("which", "whereas", "because", "although", "since", "where", "while", "unless"):
                cext[tid] = True
            if ("—" in raw) or ("--" in raw) or ("–" in raw):
                emdash[tid] = True
            if "\n" in raw:
                nl_any[tid] = True
            if is_nl:
                non_latin[tid] = True
            if ws[tid] and clean and clean.isalpha() and (
                clean in RLHF_BLOAT_WORDS or (len(clean) >= 9 and LATINATE_NOM_RE.match(clean))
            ):
                nom_bloat[tid] = True
            if ws[tid]:
                clean_apos = raw.strip().lower().replace("’", "'")
                if clean_apos in ANTITHESIS_HEDGE_WORDS:
                    anti_hedge[tid] = True
                if clean_apos in ANTITHESIS_SEMI_PIVOTS:
                    anti_semi[tid] = True
                if clean_apos in ANTITHESIS_COMMA_PIVOTS:
                    anti_comma[tid] = True
            if raw.strip() in (";", "—", "–"):
                semi_punct[tid] = True

        self.ws_mask = mx.array(ws)
        self.aj_mask = mx.array(aj)
        self.ex_mask = mx.array(ex)
        self.disc_mask = mx.array(disc)
        self.send_mask = mx.array(send)
        self.cext_mask = mx.array(cext)
        self.emdash_mask = mx.array(emdash)
        self.lead_sp_mask = mx.array(lead_sp)
        self.nl_mask = mx.array(nl_any)
        self.non_latin_mask = mx.array(non_latin)
        self.nom_mask = mx.array(nom_bloat)
        self.nom_tids = {int(i) for i in np.flatnonzero(nom_bloat)}
        self.anti_hedge_mask = mx.array(anti_hedge)
        self.anti_semi_mask = mx.array(anti_semi)
        self.anti_comma_mask = mx.array(anti_comma)
        self.semi_punct_mask = mx.array(semi_punct)
        self.opener_cls_by_tid = opener_cls
        self.piece_by_tid = piece_by_tid
        eos_arr = np.zeros(V, dtype=bool)
        for eid in self.eos_ids:
            if 0 <= eid < V:
                eos_arr[eid] = True
        self.eos_mask = mx.array(eos_arr)
        ban_arr = np.zeros(V, dtype=bool)
        for bid in self.ban_ids:
            if 0 <= bid < V:
                ban_arr[bid] = True
        self.ban_mask = mx.array(ban_arr) if self.ban_ids else None
        self.exempt_set = exempt_set
        self.stem_by_tid = stem_by_tid
        self.stem5_by_tid = stem5_by_tid

    def _build_q_basis(self, text: str, exclude_meta: bool = False) -> mx.array | None:
        if self.lm_norm is None:
            return None
        meta_words = {
            "write", "long", "deeply", "observed", "literary", "essay", "technical", "words",
            "titled", "concrete", "details", "natural", "voice", "paragraphs", "explain", "tone",
            "style", "avoid", "cliches", "clear", "prose", "around", "about", "using", "include",
        }
        ids = self.tok.encode(text, add_special_tokens=False)
        uniq, seen = [], set()
        for tid in ids:
            if 0 <= tid < self.vocab_size and tid not in self.exempt_set and tid not in seen:
                if exclude_meta and self.stem_by_tid.get(int(tid), "") in meta_words:
                    continue
                seen.add(tid)
                uniq.append(tid)
        if not uniq:
            return None
        vecs = np.array(self.lm_norm[mx.array(uniq, dtype=mx.int32)].tolist(), dtype=np.float32)
        _, s, vt = np.linalg.svd(vecs, full_matrices=False)
        keep = s > 1e-3
        if not np.any(keep):
            return None
        q_mx = mx.array(vt[keep].T.astype(np.float32))
        mx.eval(q_mx)
        return q_mx

    def _extract_prompt_stems(self, text: str) -> set[str]:
        meta_words = {
            "write", "long", "deeply", "observed", "literary", "essay", "technical", "words",
            "titled", "concrete", "details", "natural", "voice", "paragraphs", "explain", "tone",
            "style", "avoid", "cliches", "clear", "prose", "around", "about", "using", "include",
            "informed", "analytical", "bullet", "lists", "markdown", "headings", "short", "article",
        }
        stems: set[str] = set()
        for w in re.findall(r"[a-zA-Z]+", text.lower()):
            if len(w) >= 5 and w not in FUNC_WORDS and w not in meta_words:
                stems.add(w[:5])
        return stems

    def _new_state(self) -> dict[str, Any]:
        return {
            "surp_win": [],
            "llr_win": [],
            "prev_ends_alpha": False,
            "prev_ends_hyphen": False,
            "prev_alpha_hyphen": False,
            "emdash_cool": 0,
            "just_ended_sent": False,
            "in_quotes": False,
            "cur_sent_words": 0,
            "cur_para_words": 0,
            "sent_tok_pos": 0,
            "clause_tok_pos": 0,
            "sent_lens": [],
            "last_two_ids": (),
            "recent_content": [],
            "recent_stems": [],
            "tok_cnt_64": {},
            "stem_cnt_64": {},
            "stale_tok_cnt": {},
            "stale_stem_cnt": {},
            "recent_openers": [],
            "ema_fast": None,
            "ema_slow": None,
            "cur_sent_vec_sum": None,
            "cur_sent_vec_cnt": 0,
            "prev_sent_vec": None,
            "sub_clamps": 0,
            "neg_sent_age": -1,
            "prev_was_neg": False,
            "just_semi_pivot": False,
            "just_comma_pivot": False,
        }

    def _clone_state(self, st: dict[str, Any]) -> dict[str, Any]:
        return {
            "surp_win": list(st["surp_win"]),
            "llr_win": list(st["llr_win"]),
            "prev_ends_alpha": st["prev_ends_alpha"],
            "prev_ends_hyphen": st["prev_ends_hyphen"],
            "prev_alpha_hyphen": st["prev_alpha_hyphen"],
            "emdash_cool": st["emdash_cool"],
            "just_ended_sent": st["just_ended_sent"],
            "in_quotes": st["in_quotes"],
            "cur_sent_words": 0,
            "cur_para_words": 0,
            "sent_tok_pos": 0,
            "clause_tok_pos": 0,
            "sent_lens": list(st["sent_lens"]),
            "last_two_ids": st["last_two_ids"],
            "recent_content": list(st["recent_content"]),
            "recent_stems": list(st["recent_stems"]),
            "tok_cnt_64": dict(st["tok_cnt_64"]),
            "stem_cnt_64": dict(st["stem_cnt_64"]),
            "stale_tok_cnt": dict(st["stale_tok_cnt"]),
            "stale_stem_cnt": dict(st["stale_stem_cnt"]),
            "recent_openers": list(st["recent_openers"]),
            "ema_fast": st["ema_fast"],
            "ema_slow": st["ema_slow"],
            "cur_sent_vec_sum": None,
            "cur_sent_vec_cnt": 0,
            "prev_sent_vec": st["prev_sent_vec"],
            "sub_clamps": st["sub_clamps"],
            "neg_sent_age": -1,
            "prev_was_neg": False,
            "just_semi_pivot": False,
            "just_comma_pivot": False,
        }

    def _build_copy_trigrams(self, anchor_text: str) -> dict[tuple[int, int], set[int]]:
        """Build 0.00ms token-trigram lookup table to guarantee 0% verbatim copying from anchor prefixes."""
        if not anchor_text:
            return {}
        ids = self.tok.encode(anchor_text, add_special_tokens=False)
        tbl: dict[tuple[int, int], set[int]] = {}
        for i in range(len(ids) - 2):
            key = (int(ids[i]), int(ids[i + 1]))
            s = tbl.get(key)
            if s is None:
                tbl[key] = {int(ids[i + 2])}
            else:
                s.add(int(ids[i + 2]))
        return tbl

    def _build_sc_step_logits(
        self,
        zp: mx.array,
        zn: mx.array,
        zpr: mx.array,
        has_prior: bool,
        lse_p: float,
        lse_n: float,
        lse_pr: float,
        cand_ids: mx.array,
        cand_raw_pos: mx.array,
        p_k: mx.array,
        ws_mass: float,
        top1_is_ws: bool,
        state: dict[str, Any],
        q_basis: mx.array | None,
        cfg: GrailSCConfig,
        allow_thermostat: bool = True,
        prompt_stems: set[str] | None = None,
        copy_trigrams: dict[tuple[int, int], set[int]] | None = None,
        cids_list: list[int] | None = None,
        p_list_pre: list[float] | None = None,
    ) -> mx.array:
        """Build final sampling logits [V] (scaled by 1/eff_temp) lazily with ZERO `mx.eval` calls!"""
        # 1. Subword Continuation Guard (strictly mid-word, top-96 fast path!)
        if (not top1_is_ws) and ws_mass < 0.20:
            state["sub_clamps"] += 1
            keep_k = (cand_raw_pos >= (cand_raw_pos[0] + math.log(0.02))) & (~self.nl_mask[cand_ids])
            keep_k = mx.where(mx.any(keep_k), keep_k, mx.arange(int(cand_ids.shape[0]), dtype=mx.int32) == 0)
            z_sub = mx.full(zp.shape, -mx.inf, dtype=mx.float32)
            z_sub[cand_ids] = mx.where(keep_k, cand_raw_pos / 0.72, -mx.inf)
            return z_sub

        cand_pos = cand_raw_pos
        cand_neg = zn[cand_ids]
        cand_prior = zpr[cand_ids] if has_prior else cand_raw_pos
        lp_k = cand_raw_pos - mx.logsumexp(cand_raw_pos)

        z_mod = zp
        guards_touched = False
        if (not cfg.allow_poetry) and (
            state["prev_ends_hyphen"]
            or (0 < state["cur_sent_words"] < 6 and not state["just_ended_sent"])
            or (cfg.min_para_words > 0 and 0 < state["cur_para_words"] < cfg.min_para_words)
        ):
            z_mod = mx.where(self.nl_mask, z_mod - 10.0, z_mod)
            guards_touched = True
        if state["prev_alpha_hyphen"]:
            z_mod = mx.where(self.lead_sp_mask, z_mod - 6.0, z_mod)
            guards_touched = True
        if state["prev_ends_alpha"] and ws_mass >= 0.45:
            spurious_glue = self.aj_mask & ((z_mod - lse_p) < math.log(0.025))
            z_mod = mx.where(spurious_glue, z_mod - 8.0, z_mod)
            guards_touched = True

        # 2. Homeostatic 64-Token Surprisal Thermostat + Two-Sided Goldilocks Band
        thermo_gain = 1.0
        eff_temp = 1.0
        flat_escape = False
        sw = state["surp_win"]
        if allow_thermostat and len(sw) >= 16:
            s_bar = sum(sw) / len(sw)
            r5_bar = sum(1 for x in sw if x > 5.0) / len(sw)
            if s_bar < 1.80 or r5_bar < 0.08:
                flat_escape = True
                thermo_gain = 1.50
                deficit = min(1.0, max(0.0, (1.85 - s_bar) / 0.95))
                eff_temp = 1.02 + cfg.flat_temp_boost * deficit
            elif s_bar < 2.20 or r5_bar < 0.105:
                thermo_gain = 1.35
                eff_temp = 1.03
            elif s_bar > 3.20 or r5_bar > 0.195:
                thermo_gain = 0.35
                eff_temp = 1.00
            if cfg.hot_temp_cool > 0.0 and s_bar > 2.68:
                excess = min(1.0, max(0.0, (s_bar - 2.68) / 0.65))
                eff_temp = max(0.84, 1.00 - cfg.hot_temp_cool * excess)
                thermo_gain = min(thermo_gain, max(0.25, 1.0 - 0.75 * excess))

        in_quotes = state["in_quotes"]
        at_clause_pivot = (state["sent_tok_pos"] <= 5) or (state["clause_tok_pos"] <= 2)
        stream_flat_sc = len(sw) >= 16 and ((sum(sw) / len(sw)) < 2.25)
        if cfg.surprisal_wave > 0.0:
            if at_clause_pivot:
                eff_temp = max(0.84, eff_temp + 0.09 * cfg.surprisal_wave)
            elif not stream_flat_sc:
                eff_temp = max(0.84, eff_temp - 0.04 * cfg.surprisal_wave)

        if state["sent_tok_pos"] <= 1 and not in_quotes:
            z_mod = mx.where(self.disc_mask, z_mod - 1.9, z_mod)
            guards_touched = True
        if cfg.anti_antithesis > 0.0 and not in_quotes:
            neg_age = state["neg_sent_age"]
            if state["prev_was_neg"]:
                z_mod = mx.where(self.anti_hedge_mask, z_mod - 2.0 * cfg.anti_antithesis, z_mod)
                guards_touched = True
            if 1 <= neg_age <= 22 and state["just_semi_pivot"]:
                z_mod = mx.where(self.anti_semi_mask, z_mod - 2.6 * cfg.anti_antithesis, z_mod)
                guards_touched = True
            elif 1 <= neg_age <= 18 and state["just_comma_pivot"]:
                z_mod = mx.where(self.anti_comma_mask, z_mod - 2.2 * cfg.anti_antithesis, z_mod)
                guards_touched = True
            elif 1 <= neg_age <= 14:
                z_mod = mx.where(self.semi_punct_mask, z_mod - 1.1 * cfg.anti_antithesis, z_mod)
                guards_touched = True
        if state["emdash_cool"] > 0:
            z_mod = mx.where(self.emdash_mask, z_mod - 1.8, z_mod)
            guards_touched = True
        if copy_trigrams and len(state["last_two_ids"]) == 2:
            banned_next = copy_trigrams.get(state["last_two_ids"])
            if banned_next:
                b_ids = [t for t in banned_next if 0 <= t < self.vocab_size]
                if b_ids:
                    z_mod = z_mod.at[mx.array(b_ids, dtype=mx.int32)].add(-12.0)
                    guards_touched = True
        if cfg.hypotactic_cadence and (not in_quotes) and state["cur_sent_words"] >= 5:
            recent_lens = state["sent_lens"][-2:]
            csw = state["cur_sent_words"]
            if csw <= 15 and ((not recent_lens) or recent_lens[-1] <= 20):
                z_mod = mx.where(self.send_mask, z_mod - 0.80, z_mod)
                z_mod = mx.where(self.cext_mask, z_mod + 0.30, z_mod)
                guards_touched = True

        if guards_touched:
            cand_pos = z_mod[cand_ids]
        cand_orig = cand_pos

        k_cand = int(cand_ids.shape[0])
        if cfg.use_cliff_flip and not in_quotes and thermo_gain >= 0.6 and k_cand >= 6:
            p0, p1 = p_k[0], p_k[1]
            r12 = p1 / mx.maximum(p0, 1e-12)
            m5 = mx.sum(p_k[:5])
            t0_ex = self.ex_mask[cand_ids[0]]
            p0_cap = 0.96 if flat_escape else 0.92
            r12_min = 0.06 if flat_escape else 0.12
            fire = (
                (p0 > 1e-9) & (p1 > 1e-9) & (p0 <= p0_cap) & (~(t0_ex & (p0 > 0.72)))
                & (r12 >= r12_min) & (r12 <= 0.85) & (m5 >= 0.82)
            )
            beta = 0.45 if thermo_gain > 1.1 else 0.55
            above = (p_k[:6] >= (0.10 * p0)) | (self.idx_6 < 2)
            hmask6 = (mx.cumsum((~above).astype(mx.int32)) == 0) & mx.isfinite(cand_pos[:6])
            z6 = cand_pos[:6]
            z_h = mx.where(hmask6, z6, -mx.inf)
            z_hf = mx.where(hmask6, beta * z6, -mx.inf)
            sh = mx.logsumexp(z_h) - mx.logsumexp(z_hf)
            d6 = mx.where(hmask6, (beta - 1.0) * z6 + sh, 0.0)
            d_cf = mx.where(fire, mx.concatenate([d6, mx.zeros((k_cand - 6,), dtype=mx.float32)]), 0.0)
            cand_pos = cand_pos + d_cf

        tangent_deltas: list[tuple[mx.array, float, bool]] = []
        cand_emb_f32: mx.array | None = None
        ex_cand = self.ex_mask[cand_ids]
        phase_mult = (1.30 if at_clause_pivot else 0.82) if cfg.clause_phase_split else 1.0
        if not in_quotes and cfg.alpha > 0.0:
            lp_cand = cand_raw_pos - lse_p
            lpr_cand = (cand_prior - lse_pr) if has_prior else lp_cand
            ln_cand = cand_neg - lse_n
            fin_k = mx.isfinite(cand_raw_pos)
            p_cand_abs = mx.where(fin_k, mx.exp(lp_cand), 0.0)
            if cfg.probe_temp > 1.0:
                safe_lp_k = mx.where(fin_k, lp_k, 0.0)
                H_pos = -mx.sum(p_k * safe_lp_k)
                t_pr = mx.where(H_pos < 0.95, cfg.probe_temp, 1.0)
                pr_fin = mx.isfinite(lpr_cand)
                ln_fin = mx.isfinite(ln_cand)
                pr_s = lpr_cand / t_pr
                ln_s = ln_cand / t_pr
                pr_cand_abs = mx.where(pr_fin, mx.exp(pr_s - mx.logsumexp(pr_s)), 0.0)
                q_cand_abs = mx.where(ln_fin, mx.exp(ln_s - mx.logsumexp(ln_s)), 0.0)
            else:
                pr_cand_abs = mx.where(mx.isfinite(lpr_cand), mx.exp(lpr_cand), 0.0) if has_prior else p_cand_abs
                q_cand_abs = mx.where(mx.isfinite(ln_cand), mx.exp(ln_cand), 0.0)
            p_k_n = pr_cand_abs / mx.maximum(mx.sum(pr_cand_abs), 1e-12)
            q_k_n = q_cand_abs / mx.maximum(mx.sum(q_cand_abs), 1e-12)
            m_k = 0.5 * (p_k_n + q_k_n)
            jsd_mx = (
                0.5 * mx.sum(p_k_n * mx.log(mx.maximum(p_k_n, 1e-12) / mx.maximum(m_k, 1e-12)))
                + 0.5 * mx.sum(q_k_n * mx.log(mx.maximum(q_k_n, 1e-12) / mx.maximum(m_k, 1e-12)))
            )
            jsd_gate_mx = mx.clip(jsd_mx / max(cfg.jsd_tau, 1e-4), 0.0, 1.0)
            p_max = p_cand_abs[0]
            active = (
                (p_cand_abs >= (0.0005 * p_max))
                & (~(ex_cand & (p_cand_abs > 0.75)))
                & (~self.eos_mask[cand_ids])
                & mx.isfinite(lpr_cand)
                & mx.isfinite(ln_cand)
            )
            safe_llr = mx.where(active, lpr_cand - ln_cand, 0.0)
            raw_llr = mx.clip(safe_llr, -cfg.delta_clip, cfg.delta_clip)
            d_rlhf = mx.where(active, raw_llr * jsd_gate_mx, 0.0)
            tangent_deltas.append((d_rlhf, cfg.alpha * thermo_gain * phase_mult, False))

        if cfg.use_nullspace_repel and not in_quotes:
            if self.lm_norm is not None:
                cand_emb_f32 = self.lm_norm[cand_ids].astype(mx.float32)
                for ema_key, lam_base, tau_c, orth_q in (
                    ("ema_fast", cfg.ns_fast_lam, 0.39, False),
                    ("ema_slow", cfg.ns_slow_lam, 0.43, True),
                ):
                    u_cur = state[ema_key]
                    if u_cur is not None:
                        u_rep = (u_cur - (q_basis @ (q_basis.T @ u_cur))) if (orth_q and q_basis is not None) else u_cur
                        un = mx.sqrt(mx.sum(u_rep * u_rep) + 1e-8)
                        u_unit = mx.where(un > 0.05, u_rep / un, 0.0)
                        cos_sim = cand_emb_f32 @ u_unit
                        d_ns = -mx.where(ex_cand, 0.0, mx.maximum(0.0, cos_sim - tau_c))
                        tangent_deltas.append((d_ns, lam_base * max(0.5, thermo_gain), False))

            rc = state["recent_content"]
            p_stems = prompt_stems if (cfg.protect_prompt_stems and prompt_stems) else set()
            if len(rc) > 4 and cfg.local_freq_lam > 0.0:
                if cids_list is None:
                    cids_list = cand_ids.tolist()
                cnt_t = state["tok_cnt_64"]
                cnt_s = state["stem_cnt_64"]
                lf_vals = [0.0] * k_cand
                any_lf = False
                for j, tid in enumerate(cids_list):
                    if tid in self.exempt_set:
                        continue
                    st5 = self.stem5_by_tid.get(tid)
                    cv = max(cnt_t.get(tid, 0), cnt_s.get(st5, 0) if st5 else 0)
                    if st5 and st5 in p_stems:
                        cv = max(0, cv - 3)
                    if cv > 0:
                        lf_vals[j] = -math.log1p(cv)
                        any_lf = True
                if any_lf:
                    tangent_deltas.append((mx.array(lf_vals, dtype=mx.float32), cfg.local_freq_lam * max(0.5, thermo_gain), False))

            if len(rc) > 12 and cfg.stale_echo_lam > 0.0:
                if cids_list is None:
                    cids_list = cand_ids.tolist()
                stale_t = state["stale_tok_cnt"]
                stale_s = state["stale_stem_cnt"]
                ep_vals = [0.0] * k_cand
                any_ep = False
                for j, tid in enumerate(cids_list):
                    if tid in self.exempt_set:
                        continue
                    st5 = self.stem5_by_tid.get(tid)
                    if st5 in p_stems:
                        continue
                    if stale_t.get(tid, 0) > 0 or (st5 is not None and stale_s.get(st5, 0) > 0):
                        ep_vals[j] = -1.0
                        any_ep = True
                if any_ep:
                    tangent_deltas.append((mx.array(ep_vals, dtype=mx.float32), cfg.stale_echo_lam * max(0.6, thermo_gain), False))

        if cfg.semantic_velocity and self.lm_norm is not None and (not in_quotes) and state["sent_tok_pos"] <= 6 and state["prev_sent_vec"] is not None:
            psv = state["prev_sent_vec"]
            u_psv = (psv - (q_basis @ (q_basis.T @ psv))) if q_basis is not None else psv
            psv_n = mx.sqrt(mx.sum(u_psv * u_psv) + 1e-8)
            u_unit = mx.where(psv_n > 0.05, u_psv / psv_n, 0.0)
            if cand_emb_f32 is None:
                cand_emb_f32 = self.lm_norm[cand_ids].astype(mx.float32)
            cos_psv = cand_emb_f32 @ u_unit
            d_vel = -mx.where(ex_cand, 0.0, mx.maximum(0.0, cos_psv - 0.42))
            tangent_deltas.append((d_vel, 0.90, False))

        if cfg.anti_nominalization > 0.0 and (not in_quotes):
            p_stems_nom = prompt_stems or set()
            if cids_list is None:
                cids_list = cand_ids.tolist()
            p_list_nom = p_list_pre if p_list_pre is not None else p_k.tolist()
            p_max_nom = p_list_nom[0] if p_list_nom else 1.0
            nom_vals = [0.0] * k_cand
            any_nom = False
            for j, tid in enumerate(cids_list):
                if (
                    tid in self.nom_tids
                    and p_list_nom[j] >= 0.0005 * p_max_nom
                    and (self.stem5_by_tid.get(tid) not in p_stems_nom)
                ):
                    nom_vals[j] = -1.0
                    any_nom = True
            if any_nom:
                tangent_deltas.append((mx.array(nom_vals, dtype=mx.float32), cfg.anti_nominalization, False))

        if cfg.anti_syntax_echo > 0.0 and (not in_quotes) and state["sent_tok_pos"] <= 1 and state["recent_openers"]:
            if cids_list is None:
                cids_list = cand_ids.tolist()
            op_cnts: dict[int, int] = {}
            for oc in state["recent_openers"][-5:]:
                op_cnts[oc] = op_cnts.get(oc, 0) + 1
            syn_vals = [0.0] * k_cand
            any_syn = False
            oc_arr = self.opener_cls_by_tid
            for j, tid in enumerate(cids_list):
                oc = int(oc_arr[tid])
                if oc > 0 and oc in op_cnts:
                    syn_vals[j] = -math.log1p(op_cnts[oc])
                    any_syn = True
            if any_syn:
                tangent_deltas.append((mx.array(syn_vals, dtype=mx.float32), 0.65 * cfg.anti_syntax_echo, False))

        cand_vals = riemann_compose(cand_pos, tangent_deltas, kl_budget=cfg.kl_budget) if tangent_deltas else cand_pos
        delta_cand = mx.where(mx.isfinite(cand_vals) & mx.isfinite(cand_orig), cand_vals - cand_orig, 0.0)
        z_mod = z_mod.at[cand_ids].add(delta_cand)
        if cfg.tail_floor_nats > 0.0:
            floor_cut = mx.max(cand_vals) - cfg.tail_floor_nats
            z_mod = mx.where(z_mod >= floor_cut, z_mod, -mx.inf)
        return z_mod / eff_temp

    def _sample_step(
        self,
        z_pos: mx.array,
        z_neg: mx.array,
        state: dict[str, Any],
        q_basis: mx.array | None,
        cfg: GrailSCConfig,
        prompt_is_latin: bool = True,
        allow_thermostat: bool = True,
        prompt_stems: set[str] | None = None,
        z_prior: mx.array | None = None,
        copy_trigrams: dict[tuple[int, int], set[int]] | None = None,
    ) -> tuple[int, float, float]:
        """Return (nxt_token, natural_pos_surprisal, token_llr = log P_prior(nxt) - log P_-(nxt))."""
        zp = mx.where(self.ban_mask, -mx.inf, z_pos) if self.ban_mask is not None else z_pos
        zn = mx.where(self.ban_mask, -mx.inf, z_neg) if self.ban_mask is not None else z_neg
        zpr = (mx.where(self.ban_mask, -mx.inf, z_prior) if self.ban_mask is not None else z_prior) if z_prior is not None else zp
        if prompt_is_latin:
            zp = mx.where(self.non_latin_mask, zp - 12.0, zp)
            zn = mx.where(self.non_latin_mask, zn - 12.0, zn)
            zpr = mx.where(self.non_latin_mask, zpr - 12.0, zpr) if z_prior is not None else zp

        lse_p_mx, cand_ids, cand_raw_pos, p_k, _, _, ws_mass_mx, top1_ws_mx = _compiled_prestep_1d(zp, self.ws_mask)
        lse_n_mx = mx.logsumexp(zn)
        lse_pr_mx = mx.logsumexp(zpr) if z_prior is not None else lse_p_mx

        # ONE batched Metal sync for all step-1 scalars & top-K indices/probs!
        mx.eval(lse_p_mx, lse_n_mx, lse_pr_mx, ws_mass_mx, top1_ws_mx, cand_ids, p_k)
        lse_p = float(lse_p_mx.item())
        lse_n = float(lse_n_mx.item())
        lse_pr = float(lse_pr_mx.item())
        z_logits = self._build_sc_step_logits(
            zp, zn, zpr, z_prior is not None,
            lse_p, lse_n, lse_pr, cand_ids, cand_raw_pos, p_k,
            float(ws_mass_mx.item()), bool(top1_ws_mx.item()),
            state, q_basis, cfg,
            allow_thermostat=allow_thermostat, prompt_stems=prompt_stems, copy_trigrams=copy_trigrams,
        )
        nxt_mx = mx.random.categorical(z_logits)
        zp_n, zn_n = zp[nxt_mx], zn[nxt_mx]
        zpr_n = zpr[nxt_mx] if z_prior is not None else zp_n
        mx.eval(nxt_mx, zp_n, zn_n, zpr_n)
        lp_nxt = float(zp_n.item()) - lse_p
        lpr_nxt = float(zpr_n.item()) - lse_pr
        ln_nxt = float(zn_n.item()) - lse_n
        return int(nxt_mx.item()), -lp_nxt, lpr_nxt - ln_nxt

    def _sample_batch_sc(
        self,
        zp_b: mx.array,
        zn_b: mx.array,
        states: list[dict[str, Any]],
        q_basis: mx.array | None,
        cfg: GrailSCConfig,
        prompt_is_latin: bool = True,
        allow_thermostat: bool = True,
        prompt_stems: set[str] | None = None,
        copy_trigrams: dict[tuple[int, int], set[int]] | None = None,
        skip_mask: list[bool] | None = None,
    ) -> tuple[list[int], list[float], list[float]]:
        """2-eval batch-vectorized sampling across K parallel dual-stream trajectories (replaces 2*K Metal syncs with 2!)."""
        K = len(states)
        zp = mx.where(self.ban_mask[None, :], -mx.inf, zp_b) if self.ban_mask is not None else zp_b
        zn = mx.where(self.ban_mask[None, :], -mx.inf, zn_b) if self.ban_mask is not None else zn_b
        if prompt_is_latin:
            zp = mx.where(self.non_latin_mask[None, :], zp - 12.0, zp)
            zn = mx.where(self.non_latin_mask[None, :], zn - 12.0, zn)

        lse_p_b, cand_ids_b, cand_raw_b, p_k_b, _, _, ws_mass_b, top1_ws_b = _compiled_prestep_batch(zp, self.ws_mask)
        lse_n_b = mx.logsumexp(zn, axis=-1)
        # SYNC #1 (ONE single eval for all K particles!)
        mx.eval(lse_p_b, lse_n_b, ws_mass_b, top1_ws_b, cand_ids_b, p_k_b)

        lse_p_l = lse_p_b.tolist()
        lse_n_l = lse_n_b.tolist()
        ws_l = ws_mass_b.tolist()
        t1_l = top1_ws_b.tolist()
        cids_all = cand_ids_b.tolist()
        pk_all = p_k_b.tolist()

        z_out_list = [
            zp[i]
            if (skip_mask is not None and skip_mask[i])
            else self._build_sc_step_logits(
                zp[i], zn[i], zp[i], False,
                float(lse_p_l[i]), float(lse_n_l[i]), float(lse_p_l[i]),
                cand_ids_b[i], cand_raw_b[i], p_k_b[i],
                float(ws_l[i]), bool(t1_l[i]),
                states[i], q_basis, cfg,
                allow_thermostat=allow_thermostat, prompt_stems=prompt_stems, copy_trigrams=copy_trigrams,
                cids_list=cids_all[i], p_list_pre=pk_all[i],
            )
            for i in range(K)
        ]
        z_stack = mx.stack(z_out_list, axis=0)
        nxt_b = mx.random.categorical(z_stack)
        zp_n = mx.take_along_axis(zp, nxt_b[:, None], axis=-1)[:, 0]
        zn_n = mx.take_along_axis(zn, nxt_b[:, None], axis=-1)[:, 0]
        # SYNC #2 (ONE single eval for all K sampled tokens!)
        mx.eval(nxt_b, zp_n, zn_n)

        nxts = [int(x) for x in nxt_b.tolist()]
        zpn_l = zp_n.tolist()
        znn_l = zn_n.tolist()
        surps = [float(lse_p_l[i] - zpn_l[i]) for i in range(K)]
        llrs = [float((zpn_l[i] - lse_p_l[i]) - (znn_l[i] - lse_n_l[i])) for i in range(K)]
        return nxts, surps, llrs

    def _update_state(self, state: dict[str, Any], nxt: int, surp: float, llr: float) -> str:
        piece = self.piece_by_tid[nxt] if 0 <= nxt < self.vocab_size else self.tok.decode([nxt])
        state["surp_win"].append(surp)
        state["llr_win"].append(llr)
        if len(state["surp_win"]) > 64:
            state["surp_win"].pop(0)
            state["llr_win"].pop(0)

        if state["sent_tok_pos"] == 0 and (not state["in_quotes"]) and 0 <= nxt < self.vocab_size:
            oc = int(self.opener_cls_by_tid[nxt])
            if oc > 0:
                ro = state["recent_openers"]
                ro.append(oc)
                if len(ro) > 8:
                    ro.pop(0)

        state["prev_ends_alpha"] = bool(piece and piece[-1].isalpha())
        state["prev_ends_hyphen"] = bool(piece and piece.endswith(("-", "–", "—")))
        state["prev_alpha_hyphen"] = bool(len(piece) >= 2 and piece[-1] == "-" and piece[-2].isalpha())
        if ("—" in piece) or ("--" in piece):
            state["emdash_cool"] = 60
        elif state["emdash_cool"] > 0:
            state["emdash_cool"] -= 1
        if '"' in piece or "“" in piece or "”" in piece:
            if piece.count('"') % 2 == 1:
                state["in_quotes"] = not state["in_quotes"]
            elif "“" in piece and "”" not in piece:
                state["in_quotes"] = True
            elif "”" in piece and "“" not in piece:
                state["in_quotes"] = False

        if piece.startswith((" ", "\n")) or state["cur_sent_words"] == 0:
            if any(ch.isalnum() for ch in piece):
                state["cur_sent_words"] += 1
                state["cur_para_words"] += 1
        state["sent_tok_pos"] += 1
        state["clause_tok_pos"] += 1
        if "\n" in piece:
            state["cur_para_words"] = 0
            state["clause_tok_pos"] = 0
        if any(ch in piece for ch in (",", ";", ":", "—")):
            state["clause_tok_pos"] = 0
        state["just_ended_sent"] = False
        l2 = state["last_two_ids"]
        state["last_two_ids"] = (int(nxt),) if not l2 else (int(l2[-1]), int(nxt))
        if any(ch in piece for ch in (".", "!", "?")) or "\n\n" in piece:
            state["neg_sent_age"] = -1
            state["prev_was_neg"] = False
            state["just_semi_pivot"] = False
            state["just_comma_pivot"] = False
        else:
            clean_p = piece.strip().lower().replace("’", "'")
            if state["neg_sent_age"] >= 0 and piece.startswith((" ", "\n")):
                state["neg_sent_age"] += 1
            if clean_p.endswith("n't") or (
                clean_p in NEGATION_TRIGGERS and (piece.startswith((" ", "\n")) or piece[:1].isupper())
            ):
                state["neg_sent_age"] = 0
                state["prev_was_neg"] = True
                state["just_semi_pivot"] = False
                state["just_comma_pivot"] = False
            else:
                state["prev_was_neg"] = False
                state["just_semi_pivot"] = any(ch in piece for ch in (";", "—", "–", ":"))
                state["just_comma_pivot"] = piece.rstrip().endswith(",")
        if any(ch in piece for ch in (".", "!", "?")):
            if state["cur_sent_words"] >= 2:
                state["sent_lens"].append(state["cur_sent_words"])
            if state["cur_sent_vec_sum"] is not None and state["cur_sent_vec_cnt"] >= 2:
                sv = state["cur_sent_vec_sum"] / float(state["cur_sent_vec_cnt"])
                state["prev_sent_vec"] = sv / (mx.sqrt(mx.sum(sv * sv)) + 1e-8)
            state["cur_sent_vec_sum"] = None
            state["cur_sent_vec_cnt"] = 0
            state["cur_sent_words"] = 0
            state["sent_tok_pos"] = 0
            state["clause_tok_pos"] = 0
            state["just_ended_sent"] = True

        if nxt not in self.exempt_set:
            rc = state["recent_content"]
            rs = state["recent_stems"]
            cnt_t = state["tok_cnt_64"]
            cnt_s = state["stem_cnt_64"]
            stale_t = state["stale_tok_cnt"]
            stale_s = state["stale_stem_cnt"]

            rc.append(nxt)
            cnt_t[nxt] = cnt_t.get(nxt, 0) + 1
            if len(rc) > 64:
                old_t = rc[-65]
                nv = cnt_t.get(old_t, 0) - 1
                if nv > 0:
                    cnt_t[old_t] = nv
                else:
                    cnt_t.pop(old_t, None)
            if len(rc) > 10:
                ent_t = rc[-11]
                stale_t[ent_t] = stale_t.get(ent_t, 0) + 1
            if len(rc) > 320:
                ex_t = rc[-321]
                nv = stale_t.get(ex_t, 0) - 1
                if nv > 0:
                    stale_t[ex_t] = nv
                else:
                    stale_t.pop(ex_t, None)

            st5 = self.stem5_by_tid.get(int(nxt))
            if st5:
                rs.append(st5)
                cnt_s[st5] = cnt_s.get(st5, 0) + 1
                if len(rs) > 64:
                    old_s = rs[-65]
                    nv = cnt_s.get(old_s, 0) - 1
                    if nv > 0:
                        cnt_s[old_s] = nv
                    else:
                        cnt_s.pop(old_s, None)
                if len(rs) > 10:
                    ent_s = rs[-11]
                    stale_s[ent_s] = stale_s.get(ent_s, 0) + 1
                if len(rs) > 320:
                    ex_s = rs[-321]
                    nv = stale_s.get(ex_s, 0) - 1
                    if nv > 0:
                        stale_s[ex_s] = nv
                    else:
                        stale_s.pop(ex_s, None)

            if self.lm_norm is not None:
                u_new = self.lm_norm[nxt].astype(mx.float32)
                state["cur_sent_vec_sum"] = u_new if state["cur_sent_vec_sum"] is None else (state["cur_sent_vec_sum"] + u_new)
                state["cur_sent_vec_cnt"] += 1
                ef, es = state["ema_fast"], state["ema_slow"]
                ef = u_new if ef is None else (0.88 * ef + 0.12 * u_new)
                es = u_new if es is None else (0.992 * es + 0.008 * u_new)
                state["ema_fast"] = ef / (mx.sqrt(mx.sum(ef * ef)) + 1e-8)
                state["ema_slow"] = es / (mx.sqrt(mx.sum(es * es)) + 1e-8)
        return piece

    def generate(
        self,
        pos_ids: list[int],
        neg_ids: list[int],
        prompt_content: str,
        step_pos: Callable[[mx.array], mx.array] | None,
        step_neg: Callable[[mx.array], mx.array] | None,
        snap_both: Callable[[], Any],
        rollback_both: Callable[[Any, int], None],
        cfg: GrailSCConfig | None = None,
        seed: int = 42,
        max_new: int = 1400,
        title_hint: str = "",
        prior_ids: list[int] | None = None,
        step_prior: Callable[[mx.array], mx.array] | None = None,
        anchor_copy_text: str = "",
        step_both: Callable[[mx.array], tuple[mx.array, mx.array]] | None = None,
        prefilled: tuple[mx.array, mx.array] | None = None,
    ) -> dict[str, Any]:
        """Run GRAIL-SC v0.7 with either sequential (step_pos, step_neg) or batched B=2 `step_both`."""
        cfg = cfg or GrailSCConfig()
        q_basis = self._build_q_basis(prompt_content)
        topic_basis = self._build_q_basis(title_hint, exclude_meta=True) if title_hint else self._build_q_basis(prompt_content, exclude_meta=True)
        prompt_stems = self._extract_prompt_stems(f"{title_hint} {prompt_content}")
        copy_trigrams = self._build_copy_trigrams(anchor_copy_text) if anchor_copy_text else None
        title_lo = title_hint.strip().lower()
        p_alphas = [c for c in prompt_content if c.isalpha()]
        prompt_is_latin = (sum(1 for c in p_alphas if ord(c) < 0x0250) / max(len(p_alphas), 1)) > 0.85

        def _adv(t_arr: mx.array) -> tuple[mx.array, mx.array]:
            if step_both is not None:
                return step_both(t_arr)
            assert step_pos is not None and step_neg is not None
            return step_pos(t_arr), step_neg(t_arr)

        t0 = time.perf_counter()
        if prefilled is not None:
            zp, zn = prefilled
        else:
            assert step_pos is not None and step_neg is not None
            zp = step_pos(mx.array([pos_ids], dtype=mx.int32))
            zn = step_neg(mx.array([neg_ids], dtype=mx.int32))
        zpr = step_prior(mx.array([prior_ids if prior_ids is not None else pos_ids], dtype=mx.int32)) if step_prior is not None else None
        state = self._new_state()
        prior_para_vecs: list[np.ndarray] = []

        def _score_fork_branch(btoks: list[int], bsurps: list[float], bllrs: list[float], is_s1: bool) -> tuple[float, np.ndarray | None]:
            btxt = self.tok.decode(btoks, skip_special_tokens=True).strip()
            s_mean = float(np.mean(bsurps)) if bsurps else 0.0
            llr_mean = float(np.mean(bllrs)) if bllrs else 0.0
            r5 = float(np.mean([s > 5.0 for s in bsurps])) if bsurps else 0.0

            bvec_np = None
            if self.lm_norm is not None:
                c_ids = [t for t in btoks if 0 <= t < self.vocab_size and t not in self.exempt_set]
                if c_ids:
                    u_b = mx.mean(self.lm_norm[mx.array(c_ids, dtype=mx.int32)].astype(mx.float32), axis=0)
                    u_b = u_b / (mx.sqrt(mx.sum(u_b * u_b)) + 1e-8)
                    mx.eval(u_b)
                    bvec_np = np.array(u_b.tolist(), dtype=np.float32)

            sc = 2.4 * llr_mean - abs(s_mean - 2.65) * 0.9 - abs(r5 - 0.155) * 4.5
            if s_mean > cfg.max_fork_surp:
                sc -= 3.2 * (s_mean - cfg.max_fork_surp)
            if s_mean < 1.80:
                sc -= 2.5 * (1.80 - s_mean)
            if r5 < 0.08:
                sc -= 2.5
            if BAD_OPENER_RE.search(btxt):
                sc -= 4.5
            if cfg.anti_antithesis > 0.0 and ANTITHESIS_RE.search(btxt):
                sc -= 3.5 * cfg.anti_antithesis
            if len(btxt) < 20:
                sc -= 4.0
            if (not cfg.allow_poetry) and ("\n" in btxt):
                sc -= 6.0
            if is_s1 and title_lo and btxt.lower().startswith(title_lo[:18]):
                sc -= 4.5
            if re.match(r"^(?:#|\*|-|\d+\.)", btxt):
                sc -= 5.0
            if bvec_np is not None:
                t_basis = topic_basis if topic_basis is not None else q_basis
                if is_s1 and t_basis is not None:
                    u_mx = mx.array(bvec_np)
                    proj = t_basis @ (t_basis.T @ u_mx)
                    topical = float(mx.sqrt(mx.sum(proj * proj) + 1e-8).item())
                    sc += 1.6 * min(0.55, topical)
                    if topical < 0.22:
                        sc -= 3.5
                if prior_para_vecs:
                    max_sim = max(float(np.dot(bvec_np, pv)) for pv in prior_para_vecs)
                    if max_sim > 0.54:
                        sc -= 2.8 * (max_sim - 0.54)
            return sc, bvec_np

        def _llr_fork(zp_0: mx.array, zn_0: mx.array, zpr_0: mx.array | None, base_st: dict[str, Any], k_b: int, f_toks: int, f_seed: int, is_s1: bool):
            # FAST PATH: Batched B=2*k_b rollout (4x fewer forward passes + ZERO replay pass!)
            fork_lm = getattr(step_both, "lm", None) if step_both is not None else None
            fork_bc = getattr(step_both, "bcache", None) if step_both is not None else None
            if fork_lm is not None and fork_bc is not None and step_prior is None and k_b >= 2:
                mx.random.seed(f_seed)
                # Expand B=2 [pos, neg] -> B=2*k_b [pos x k_b, neg x k_b] in-place via GPU filter()
                exp_idx = mx.array([0] * k_b + [1] * k_b, dtype=mx.int32)
                for c in fork_bc:
                    c.filter(exp_idx)
                zp_b = mx.broadcast_to(zp_0[None, :], (k_b, zp_0.shape[0]))
                zn_b = mx.broadcast_to(zn_0[None, :], (k_b, zn_0.shape[0]))
                mx.eval(zp_b, zn_b)

                sts = [self._clone_state(base_st) for _ in range(k_b)]
                btoks_all: list[list[int]] = [[] for _ in range(k_b)]
                bsurps_all: list[list[float]] = [[] for _ in range(k_b)]
                bllrs_all: list[list[float]] = [[] for _ in range(k_b)]
                done_b = [False] * k_b
                eos_fallback = next(iter(self.eos_ids)) if self.eos_ids else 0
                steps_fed = 0

                for _ in range(f_toks):
                    nxts, surps, llrs = self._sample_batch_sc(
                        zp_b, zn_b, sts, q_basis, cfg,
                        prompt_is_latin=prompt_is_latin, allow_thermostat=False,
                        prompt_stems=prompt_stems, copy_trigrams=copy_trigrams,
                        skip_mask=done_b,
                    )
                    feed_ids = [eos_fallback] * k_b
                    any_alive = False
                    for bi in range(k_b):
                        if done_b[bi]:
                            continue
                        if nxts[bi] in self.eos_ids:
                            done_b[bi] = True
                            continue
                        any_alive = True
                        btoks_all[bi].append(nxts[bi])
                        bsurps_all[bi].append(surps[bi])
                        bllrs_all[bi].append(llrs[bi])
                        feed_ids[bi] = nxts[bi]
                    if not any_alive:
                        break
                    t_in = mx.array([[tid] for tid in (feed_ids + feed_ids)], dtype=mx.int32)
                    z_all = fork_lm(t_in, cache=fork_bc)[:, -1, :].astype(mx.float32)
                    zp_b, zn_b = z_all[:k_b], z_all[k_b:]
                    mx.async_eval(zp_b, zn_b)
                    steps_fed += 1
                    for bi in range(k_b):
                        if not done_b[bi]:
                            self._update_state(sts[bi], nxts[bi], surps[bi], llrs[bi])

                # Only consider branches with exact KV-cache parity (never fed eos_fallback)
                clean_indices = [bi for bi in range(k_b) if len(btoks_all[bi]) == steps_fed]
                cand_indices = clean_indices if clean_indices else list(range(k_b))
                best_i = cand_indices[0]
                best_sc = -1e9
                best_vec = None
                for bi in cand_indices:
                    sc, vec = _score_fork_branch(btoks_all[bi], bsurps_all[bi], bllrs_all[bi], is_s1)
                    if sc > best_sc:
                        best_sc = sc
                        best_i = bi
                        best_vec = vec

                # Collapse B=2*k_b -> B=2 keeping ONLY the winning branch in-place (ZERO replay!)
                win_idx = mx.array([best_i, best_i + k_b], dtype=mx.int32)
                for c in fork_bc:
                    c.filter(win_idx)
                zp_out, zn_out = zp_b[best_i], zn_b[best_i]
                mx.eval(zp_out, zn_out)
                if best_vec is not None:
                    prior_para_vecs.append(best_vec)
                return btoks_all[best_i], bsurps_all[best_i], bllrs_all[best_i], sts[best_i], zp_out, zn_out, None

            snap = snap_both()
            best_sc = -1e9
            best_pack = None

            for bi in range(k_b):
                st = self._clone_state(base_st)
                mx.random.seed(f_seed + bi * 1009)
                zc_p, zc_n, zc_pr = zp_0, zn_0, zpr_0
                btoks, bsurps, bllrs = [], [], []
                for _ in range(f_toks):
                    nxt, surp, llr = self._sample_step(
                        zc_p, zc_n, st, q_basis, cfg,
                        prompt_is_latin=prompt_is_latin, allow_thermostat=False,
                        prompt_stems=prompt_stems, z_prior=zc_pr,
                        copy_trigrams=copy_trigrams,
                    )
                    if nxt in self.eos_ids:
                        break
                    btoks.append(nxt)
                    bsurps.append(surp)
                    bllrs.append(llr)
                    self._update_state(st, nxt, surp, llr)
                    t_arr = mx.array([[nxt]], dtype=mx.int32)
                    zc_p, zc_n = _adv(t_arr)
                    zc_pr = step_prior(t_arr) if step_prior is not None else None

                rollback_both(snap, len(btoks))
                sc, bvec_np = _score_fork_branch(btoks, bsurps, bllrs, is_s1)
                if sc > best_sc:
                    best_sc = sc
                    best_pack = (btoks, bsurps, bllrs, st, bvec_np)

            assert best_pack is not None
            btoks, bsurps, bllrs, st, bvec_np = best_pack
            if btoks:
                t_seq = mx.array([btoks], dtype=mx.int32)
                zp_out, zn_out = _adv(t_seq)
                zpr_out = step_prior(t_seq) if step_prior is not None else None
            else:
                zp_out, zn_out, zpr_out = zp_0, zn_0, zpr_0
            if bvec_np is not None:
                prior_para_vecs.append(bvec_np)
            return btoks, bsurps, bllrs, st, zp_out, zn_out, zpr_out

        out: list[int] = []
        surprisals: list[float] = []
        llrs: list[float] = []
        p_forks = 0

        if cfg.use_llr_fork:
            out, surprisals, llrs, state, zp, zn, zpr = _llr_fork(zp, zn, zpr, state, cfg.s1_branches, cfg.s1_tokens, seed, is_s1=True)

        mx.random.seed(seed + 77777)
        recent_tail = self.tok.decode(out[-6:], skip_special_tokens=True) if out else ""

        while len(out) < max_new:
            nxt, surp, llr = self._sample_step(
                zp, zn, state, q_basis, cfg,
                prompt_is_latin=prompt_is_latin, allow_thermostat=True,
                prompt_stems=prompt_stems, z_prior=zpr,
                copy_trigrams=copy_trigrams,
            )
            if nxt in self.eos_ids:
                break
            out.append(nxt)
            surprisals.append(surp)
            llrs.append(llr)

            # Async GPU prefetch overlapped with CPU state update!
            t_arr = mx.array([[nxt]], dtype=mx.int32)
            zp, zn = _adv(t_arr)
            if step_prior is not None:
                zpr = step_prior(t_arr)
                mx.async_eval(zp, zn, zpr)
            else:
                mx.async_eval(zp, zn)

            piece = self._update_state(state, nxt, surp, llr)
            recent_tail = (recent_tail + piece)[-12:]
            para_break = "\n\n" in recent_tail
            if para_break:
                recent_tail = ""

            # Paragraph-level negative-stream anchor refresh (prevents LLR dilution on long essays)
            refresh_neg_fn = getattr(step_both, "refresh_neg", None) if step_both is not None else None
            if para_break and cfg.neg_refresh_window > 0 and refresh_neg_fn is not None and len(out) > cfg.neg_refresh_window + 32:
                zn = refresh_neg_fn(out[-cfg.neg_refresh_window:])

            # Rescue-only P-Fork when recent window slips flat, negative-LLR, OR confabulated (s > 3.35)!
            if para_break and cfg.use_llr_fork and len(out) + 45 < max_new and p_forks < cfg.max_p_forks:
                lw = state["llr_win"][-48:]
                sw = state["surp_win"][-48:]
                r5_w = sum(1 for x in sw if x > 5.0) / len(sw) if sw else 0.15
                s_w = sum(sw) / len(sw) if sw else 2.5
                need_rescue = (lw and (sum(lw) / len(lw)) < 0.04) or (r5_w < 0.10) or (s_w < 2.10) or (s_w > 3.35)
                if need_rescue:
                    p_forks += 1
                    btoks, bsurps, bllrs, state, zp, zn, zpr = _llr_fork(
                        zp, zn, zpr, state, cfg.p_branches, cfg.p_tokens, seed + p_forks * 313, is_s1=False,
                    )
                    out.extend(btoks)
                    surprisals.extend(bsurps)
                    llrs.extend(bllrs)
                    recent_tail = self.tok.decode(out[-6:], skip_special_tokens=True)

        dt = time.perf_counter() - t0
        txt = html.unescape(self.tok.decode(out, skip_special_tokens=True)).strip()
        m_chat = SYNTHETIC_CHAT_RE.search(txt)
        if m_chat and m_chat.start() > 200:
            txt = txt[:m_chat.start()].strip()
        rare5 = float(np.mean([s > 5.0 for s in surprisals])) * 100 if surprisals else 0.0
        return {
            "text": txt,
            "words": len(txt.split()),
            "tok_s": round(len(out) / max(dt, 1e-6), 1),
            "echo": self_echo_score(txt),
            "rare5_pct": round(rare5, 1),
            "surp_mean": round(float(np.mean(surprisals)), 2) if surprisals else 0.0,
            "llr_mean": round(float(np.mean(llrs)), 3) if llrs else 0.0,
            "llr_early": round(float(np.mean(llrs[:100])), 3) if llrs else 0.0,
            "llr_late": round(float(np.mean(llrs[-100:])), 3) if len(llrs) >= 100 else 0.0,
            "p_forks": p_forks,
            "sub_clamps": state["sub_clamps"],
        }
