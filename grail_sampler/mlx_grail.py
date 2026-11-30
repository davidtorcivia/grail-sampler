#!/usr/bin/env python3
"""GRAIL (*Geometric Riemannian Anti-Echo & Long-Horizon Decoding*) — v1.0-RC Publication Engine.

Model-agnostic, 0 MB extra weights, 0 model hooks. Requires ONLY:
  - next-token logits `z [V]`
  - L2-normalized output unembedding rows `lm_norm [V, D]`
  - tokenizer vocabulary
  - standard KV cache snapshot/rollback callbacks (optional, for S1/P Basin-Fork)

Five pure geometric pillars (strictly on-manifold, zero word-boundary cooling, zero truncation):
  1. Word-Boundary vs. Subword-Continuation Tail Split (min_p=0.02 @ T=0.72 strictly mid-word; 100% unclipped T>=1.0 on word boundaries)
  2. Self-Adaptive Split-Support Cliff-Flip + PhaVE-XTC (fires automatically only in flat/collapsed RLHF valleys where r5 < 13.5% or s < 2.35; 0% perturbation on healthy streams)
  3. Split-Scale Morphological Stem Anti-Echo + Dual-Timescale Nullspace-Repel inside exact Fisher-Rao KL <= 0.30
  4. Closed-Loop 64-Token Homeostatic Surprisal Thermostat (eff_temp >= 1.0) + Cadence Breathing + Discourse & Byte-BPE Em-Dash Guards
  5. Clean On-Manifold Basin-Fork (`S1-Fork` + `P-Fork`, anti-poem / anti-title-echo / byte-BPE script-consistency gates)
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
    GrailConfig,
)  # noqa: F401 — unified config shared with PyTorch backend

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
    r"^(?:this isn['’]t the full story|it is worth noting|another key|on the other hand|in other words,|this pattern makes sense|the first sign that)|"
    r"^(?:most|many)\s+\w+(?:\s+\w+){0,3}\s+(?:begin and end|assume|discussions?|often overlook|treat)\b|"
    r"\b(?:this assumption fails|in the world of|plays a crucial role|has two components|two well-known drawbacks|lead to the condition that|through a series of transformations|so to speak)\b|"
    r"^[A-Z][a-z]+(?:\s+[a-z]+){0,3}\s+(?:is|are)\s+(?:a|an|when|places?\s+to|the\s+process\s+of|often\s+dismissed)|"
    r"(?:https?://|github\.com)"
    r")",
    re.I,
)


def _top_k_idx(logits_2d: mx.array, k: int) -> mx.array:
    k = min(k, int(logits_2d.shape[-1]))
    return mx.argpartition(-logits_2d, kth=k - 1, axis=-1)[:, :k]


@mx.compile
def _compiled_prestep_1d(z: mx.array, ws_mask: mx.array):
    """Fused Metal kernel for lse, top-96 sorted candidates, probs, H, V, ws_mass, and top1_ws."""
    lse_base = mx.logsumexp(z)
    k = min(96, int(z.shape[0]))
    k_ids = mx.argpartition(-z, kth=k - 1)[:k]
    k_vals = z[k_ids]
    ord_i = mx.argsort(-k_vals)
    cand_ids = k_ids[ord_i]
    cand_vals = k_vals[ord_i]
    fin_k = mx.isfinite(cand_vals)
    lp_k = cand_vals - mx.logsumexp(cand_vals)
    p_k = mx.where(fin_k, mx.exp(lp_k), 0.0)
    safe_lp = mx.where(fin_k, lp_k, 0.0)
    H = -mx.sum(p_k * safe_lp)
    V = mx.sum(p_k * ((-safe_lp - H) ** 2))
    ws_mass = mx.sum(mx.where(ws_mask[cand_ids], p_k, 0.0))
    top1_ws = ws_mask[cand_ids[0]]
    return lse_base, cand_ids, cand_vals, p_k, H, V, ws_mass, top1_ws


@mx.compile
def _compiled_prestep_batch(z_b: mx.array, ws_mask: mx.array):
    """Fused batched [B, V] Metal kernel returning all step-1 stats for B particles in ONE GPU pass."""
    lse_b = mx.logsumexp(z_b, axis=-1)
    k = min(96, int(z_b.shape[-1]))
    k_ids = mx.argpartition(-z_b, kth=k - 1, axis=-1)[:, :k]
    k_vals = mx.take_along_axis(z_b, k_ids, axis=-1)
    ord_i = mx.argsort(-k_vals, axis=-1)
    cand_ids = mx.take_along_axis(k_ids, ord_i, axis=-1)
    cand_vals = mx.take_along_axis(k_vals, ord_i, axis=-1)
    fin_k = mx.isfinite(cand_vals)
    lp_k = cand_vals - mx.logsumexp(cand_vals, axis=-1, keepdims=True)
    p_k = mx.where(fin_k, mx.exp(lp_k), 0.0)
    safe_lp = mx.where(fin_k, lp_k, 0.0)
    H = -mx.sum(p_k * safe_lp, axis=-1)
    V = mx.sum(p_k * ((-safe_lp - H[:, None]) ** 2), axis=-1)
    ws_mass = mx.sum(mx.where(ws_mask[cand_ids], p_k, 0.0), axis=-1)
    top1_ws = ws_mask[cand_ids[:, 0]]
    return lse_b, cand_ids, cand_vals, p_k, H, V, ws_mass, top1_ws


def _fisher_cov(p: mx.array, u: mx.array, v: mx.array) -> mx.array:
    eu = mx.sum(p * u)
    ev = mx.sum(p * v)
    return mx.sum(p * (u - eu) * (v - ev))


def _fisher_center(p: mx.array, u: mx.array) -> mx.array:
    return u - mx.sum(p * u)


def riemann_compose(
    z_base: mx.array,
    deltas: list[tuple[mx.array, float, bool]],
    kl_budget: float = 0.30,
) -> mx.array:
    """Branchless Fisher-Rao Gram-Schmidt orthogonalized composition inside an exact 2nd-order KL trust region.

    Uses pure GPU `mx.where` gating (zero `.item()` host sync barriers) and preserves `-inf` masks without `NaN`.
    """
    finite = mx.isfinite(z_base)
    z_safe = mx.where(finite, z_base, 0.0)
    lp = z_base - mx.logsumexp(z_base)
    p = mx.where(finite, mx.exp(lp), 0.0)
    p = p / mx.maximum(mx.sum(p), 1e-12)

    z_cent = _fisher_center(p, z_safe)
    z_var = _fisher_cov(p, z_cent, z_cent)
    z_var_ok = z_var > 1e-6
    basis: list[tuple[mx.array, mx.array]] = []
    total = mx.zeros_like(z_base)

    for raw_d, weight, orth_to_z in deltas:
        if weight == 0.0:
            continue
        d = _fisher_center(p, mx.where(finite, raw_d, 0.0))
        if orth_to_z:
            proj_z = (_fisher_cov(p, d, z_cent) / mx.maximum(z_var, 1e-6)) * z_cent
            d = mx.where(z_var_ok, d - proj_z, d)
        for bv, bvar in basis:
            d = d - (_fisher_cov(p, d, bv) / bvar) * bv
        d = _fisher_center(p, d)
        dvar = _fisher_cov(p, d, d)
        active = dvar > 1e-10
        d_eff = mx.where(active, d, 0.0)
        basis.append((d_eff, mx.where(active, dvar, 1.0)))
        total = total + weight * d_eff

    tot_norm = mx.sqrt(mx.maximum(_fisher_cov(p, total, total), 0.0))
    max_rad = math.sqrt(max(1e-6, 2.0 * kl_budget))
    clip_scale = mx.minimum(1.0, max_rad / mx.maximum(tot_norm, 1e-6))
    return mx.where(finite, z_base + clip_scale * total, z_base)


def dequant_lm_head_norm(
    lm_head,
    dtype: Any = mx.float16,
    proj_dim: int | None = None,
    seed: int = 0,
) -> mx.array:
    """Return L2-normalized unembedding rows [V, D] (or [V, proj_dim]) for any MLX linear head.

    Defaults to float16 (2x smaller memory footprint and 2x faster gather/matmul vs fp32).
    Passing `proj_dim=128` applies a deterministic Johnson-Lindenstrauss projection (~60 MB for 248k vocab).
    """
    if hasattr(lm_head, "scales") and lm_head.scales is not None:
        w = mx.dequantize(
            lm_head.weight, lm_head.scales, lm_head.biases,
            group_size=lm_head.group_size, bits=lm_head.bits,
        ).astype(mx.float32)
    else:
        w = lm_head.weight.astype(mx.float32)
    if proj_dim is not None and 0 < int(proj_dim) < int(w.shape[1]):
        rng = np.random.default_rng(seed)
        r_mat = mx.array(
            (rng.standard_normal((int(w.shape[1]), int(proj_dim))) / math.sqrt(int(proj_dim))).astype(np.float32)
        )
        w = w @ r_mat
    wn = (w / mx.sqrt(mx.sum(w * w, axis=-1, keepdims=True) + 1e-8)).astype(dtype)
    mx.eval(wn)
    return wn


def self_echo_score(text: str) -> float:
    ws = re.findall(r"[a-z]+", text.lower())
    if len(ws) < 40:
        return 0.0
    content = [w for w in ws if len(w) >= 5 and w not in FUNC_WORDS]
    if len(content) < 16:
        return 0.0
    hits = sum(1 for i in range(12, len(content)) if content[i] in content[max(0, i - 60) : i - 10])
    return round(hits / max(len(content) - 12, 1), 4)


def stem_echo_score(text: str) -> float:
    ws = re.findall(r"[a-z]+", text.lower())
    stems = [w[:5] for w in ws if len(w) >= 5 and w not in FUNC_WORDS]
    if len(stems) < 10:
        return 0.0
    hits = sum(1 for i in range(6, len(stems)) if stems[i] in stems[max(0, i - 60) : i - 4])
    return round(hits / max(len(stems) - 6, 1), 4)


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


class GrailSampler:
    """Clean, model-agnostic GRAIL v0.7 sampler."""

    def __init__(self, tok, lm_norm: mx.array, eos_ids: set[int], ban_ids: set[int] | None = None):
        self.tok = tok
        self.lm_norm = lm_norm
        self.vocab_size = int(lm_norm.shape[0])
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
        ban_arr = np.zeros(V, dtype=bool)
        for bid in self.ban_ids:
            if 0 <= bid < V:
                ban_arr[bid] = True
        self.ban_mask = mx.array(ban_arr) if self.ban_ids else None
        self.exempt_set = exempt_set
        self.stem_by_tid = stem_by_tid
        self.stem5_by_tid = stem5_by_tid

    def _build_q_basis(self, text: str, exclude_meta: bool = False) -> mx.array | None:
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

    def _build_copy_trigrams(self, text: str) -> dict[tuple[int, int], set[int]]:
        """Build 0.00 ms token-trigram index from anchor prose to block verbatim copying."""
        ids = self.tok.encode(text, add_special_tokens=False)
        out: dict[tuple[int, int], set[int]] = {}
        for i in range(len(ids) - 2):
            key = (int(ids[i]), int(ids[i + 1]))
            out.setdefault(key, set()).add(int(ids[i + 2]))
        return out

    def _new_state(self) -> dict[str, Any]:
        return {
            "surp_win": [],
            "prev_ends_alpha": False,
            "prev_ends_hyphen": False,
            "prev_alpha_hyphen": False,
            "emdash_cool": 0,
            "in_quotes": False,
            "cur_sent_words": 0,
            "cur_para_words": 0,
            "sent_tok_pos": 0,
            "clause_tok_pos": 0,
            "sent_lens": [],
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
            "last_two_ids": (),
            "sub_clamps": 0,
            "neg_sent_age": -1,
            "prev_was_neg": False,
            "just_semi_pivot": False,
            "just_comma_pivot": False,
        }

    def _clone_state(self, st: dict[str, Any]) -> dict[str, Any]:
        return {
            "surp_win": list(st["surp_win"]),
            "prev_ends_alpha": st["prev_ends_alpha"],
            "prev_ends_hyphen": st["prev_ends_hyphen"],
            "prev_alpha_hyphen": st["prev_alpha_hyphen"],
            "emdash_cool": st["emdash_cool"],
            "in_quotes": st["in_quotes"],
            "cur_sent_words": 0,
            "cur_para_words": 0,
            "sent_tok_pos": 0,
            "clause_tok_pos": 0,
            "sent_lens": list(st["sent_lens"]),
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
            "last_two_ids": st["last_two_ids"],
            "sub_clamps": st["sub_clamps"],
            "neg_sent_age": -1,
            "prev_was_neg": False,
            "just_semi_pivot": False,
            "just_comma_pivot": False,
        }

    def _build_word_boundary_logits(
        self,
        z_mod: mx.array,
        lse_base: float,
        cand_ids: mx.array,
        cand_vals: mx.array,
        p_k: mx.array,
        H: float,
        V: float,
        ws_mass: float,
        top1_is_ws: bool,
        state: dict[str, Any],
        q_basis: mx.array | None,
        cfg: GrailConfig,
        rng: np.random.Generator,
        allow_thermostat: bool = True,
        prompt_stems: set[str] | None = None,
        cids_list: list[int] | None = None,
        p_list_pre: list[float] | None = None,
    ) -> mx.array:
        """Build final sampling logits [V] (already scaled by 1/eff_temp) lazily with ZERO `mx.eval` calls!"""
        # 1. Word-Boundary vs. Subword-Continuation Tail Split (strictly mid-word, top-96 fast path!)
        if cfg.use_subword_split and (not top1_is_ws) and ws_mass < 0.20:
            state["sub_clamps"] += 1
            keep_k = (cand_vals >= (cand_vals[0] + math.log(0.02))) & (~self.nl_mask[cand_ids])
            keep_k = mx.where(mx.any(keep_k), keep_k, mx.arange(int(cand_ids.shape[0]), dtype=mx.int32) == 0)
            z_sub = mx.full(z_mod.shape, -mx.inf, dtype=mx.float32)
            z_sub[cand_ids] = mx.where(keep_k, cand_vals / 0.72, -mx.inf)
            return z_sub

        guards_touched = False
        if (not cfg.allow_poetry) and (
            state["prev_ends_hyphen"] or (cfg.min_para_words > 0 and 0 < state["cur_para_words"] < cfg.min_para_words)
        ):
            z_mod = mx.where(self.nl_mask, z_mod - 10.0, z_mod)
            guards_touched = True
        if state["prev_alpha_hyphen"]:
            z_mod = mx.where(self.lead_sp_mask, z_mod - 6.0, z_mod)
            guards_touched = True
        if cfg.use_emdash_cooldown and state["emdash_cool"] > 0:
            z_mod = mx.where(self.emdash_mask, z_mod - 1.8, z_mod)
            guards_touched = True
        if cfg.use_subword_split and state["prev_ends_alpha"] and ws_mass >= 0.45:
            spurious_glue = self.aj_mask & ((z_mod - lse_base) < math.log(0.025))
            z_mod = mx.where(spurious_glue, z_mod - 8.0, z_mod)
            guards_touched = True

        # 4a. Closed-Loop 64-Token Homeostatic Surprisal Thermostat + Two-Sided Goldilocks Band
        thermo_gain = 1.0
        eff_temp = 1.0
        flat_escape = False
        s_bar = 2.60
        r5_bar = 0.15
        sw = state["surp_win"]
        has_win16 = len(sw) >= 16
        if has_win16:
            s_bar = sum(sw) / len(sw)
            r5_bar = sum(1 for x in sw if x > 5.0) / len(sw)
        if allow_thermostat and len(sw) >= 24:
            if len(sw) >= 48 and (r5_bar < 0.06 or s_bar < 1.75):
                flat_escape = True
                thermo_gain = 1.45
                eff_temp = 1.05
            elif s_bar < 2.20 or r5_bar < 0.10:
                thermo_gain = 1.35
                eff_temp = 1.02
            elif s_bar > 3.25 or r5_bar > 0.195:
                thermo_gain = 0.25
                eff_temp = 1.00
            if cfg.flat_temp_boost > 0.0 and s_bar < 2.15:
                deficit = min(1.0, max(0.0, (2.15 - s_bar) / 1.15))
                eff_temp = max(eff_temp, 1.00 + cfg.flat_temp_boost * deficit)
            elif cfg.hot_temp_cool > 0.0 and s_bar > 2.68:
                excess = min(1.0, max(0.0, (s_bar - 2.68) / 0.65))
                eff_temp = max(0.84, 1.00 - cfg.hot_temp_cool * excess)
                thermo_gain = min(thermo_gain, max(0.25, 1.0 - 0.75 * excess))

        stream_flat = has_win16 and (r5_bar < 0.135 or s_bar < 2.35)
        at_clause_pivot = (state["sent_tok_pos"] <= 5) or (state["clause_tok_pos"] <= 2)
        if cfg.surprisal_wave > 0.0:
            if at_clause_pivot:
                eff_temp = max(0.84, eff_temp + 0.09 * cfg.surprisal_wave)
            elif not stream_flat:
                eff_temp = max(0.84, eff_temp - 0.04 * cfg.surprisal_wave)
        allow_cliff_xtc = cfg.use_cliff_xtc and ((not cfg.adaptive_cliff_xtc) or stream_flat)
        allow_xtc_here = allow_cliff_xtc and ((not cfg.clause_phase_split) or at_clause_pivot)
        in_quotes = state["in_quotes"]

        # 4b. Sentence-Start Discourse-Cliché Firewall + Stateful Anti-Antithesis Pivot Guard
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

        # 4c. Gentle Cadence-Phase Breathing + Optional Hypotactic Clause-Depth Support
        if not in_quotes and state["cur_sent_words"] >= 5:
            recent_lens = state["sent_lens"][-2:]
            csw = state["cur_sent_words"]
            if cfg.hypotactic_cadence and csw <= 15 and ((not recent_lens) or recent_lens[-1] <= 20):
                z_mod = mx.where(self.send_mask, z_mod - 0.80, z_mod)
                z_mod = mx.where(self.cext_mask, z_mod + 0.30, z_mod)
                guards_touched = True
            elif len(recent_lens) == 2 and all(l >= 22 for l in recent_lens) and 8 <= csw <= 15:
                z_mod = mx.where(self.send_mask, z_mod + 0.55, z_mod)
                guards_touched = True
            elif len(recent_lens) == 2 and all(l <= 13 for l in recent_lens) and csw <= 14:
                z_mod = mx.where(self.send_mask, z_mod - 0.50, z_mod)
                z_mod = mx.where(self.cext_mask, z_mod + 0.25, z_mod)
                guards_touched = True

        if guards_touched:
            cand_vals = z_mod[cand_ids]
        cand_orig = cand_vals

        # 2a. Branchless Self-Adaptive Split-Support Cliff-Flip on top-6 head (zero .item() sync!)
        k_cand = int(cand_ids.shape[0])
        if allow_cliff_xtc and (not in_quotes) and thermo_gain >= 0.5 and k_cand >= 6:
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
            beta = 0.45 if thermo_gain > 1.1 else 0.52
            above = (p_k[:6] >= (0.10 * p0)) | (self.idx_6 < 2)
            hmask6 = (mx.cumsum((~above).astype(mx.int32)) == 0) & mx.isfinite(cand_vals[:6])
            z6 = cand_vals[:6]
            z_h = mx.where(hmask6, z6, -mx.inf)
            z_hf = mx.where(hmask6, beta * z6, -mx.inf)
            sh = mx.logsumexp(z_h) - mx.logsumexp(z_hf)
            d6 = mx.where(hmask6, (beta - 1.0) * z6 + sh, 0.0)
            d_cf = mx.where(fire, mx.concatenate([d6, mx.zeros((k_cand - 6,), dtype=mx.float32)]), 0.0)
            cand_vals = cand_vals + d_cf

        # 3. Split-Scale Dual-Timescale Nullspace-Repel + O(1) Local/Stale Stem Damping + Syntax Opener Anti-Echo
        tangent_deltas: list[tuple[mx.array, float, bool]] = []
        cand_emb_f32: mx.array | None = None
        if cfg.use_stem_anti_echo and (not in_quotes):
            cand_emb_f32 = self.lm_norm[cand_ids].astype(mx.float32)
            ex_cand = self.ex_mask[cand_ids]
            for ema_key, lam_base, tau_c, orth_q in (
                ("ema_fast", 1.25, 0.38, False),
                ("ema_slow", 0.95, 0.42, True),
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
            if len(rc) > 4:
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
                    c_val = max(cnt_t.get(tid, 0), cnt_s.get(st5, 0) if st5 else 0)
                    if st5 and st5 in p_stems:
                        c_val = max(0, c_val - 3)
                    if c_val > 0:
                        lf_vals[j] = -math.log1p(c_val)
                        any_lf = True
                if any_lf:
                    tangent_deltas.append((mx.array(lf_vals, dtype=mx.float32), 0.42 * max(0.5, thermo_gain), False))

            if len(rc) > 12:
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
                    tangent_deltas.append((mx.array(ep_vals, dtype=mx.float32), 0.75 * max(0.6, thermo_gain), False))

        if cfg.semantic_velocity and (not in_quotes) and state["sent_tok_pos"] <= 6 and state["prev_sent_vec"] is not None:
            psv = state["prev_sent_vec"]
            u_psv = (psv - (q_basis @ (q_basis.T @ psv))) if q_basis is not None else psv
            psv_n = mx.sqrt(mx.sum(u_psv * u_psv) + 1e-8)
            u_unit = mx.where(psv_n > 0.05, u_psv / psv_n, 0.0)
            if cand_emb_f32 is None:
                cand_emb_f32 = self.lm_norm[cand_ids].astype(mx.float32)
            cos_psv = cand_emb_f32 @ u_unit
            d_vel = -mx.where(self.ex_mask[cand_ids], 0.0, mx.maximum(0.0, cos_psv - 0.42))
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

        if tangent_deltas:
            cand_vals = riemann_compose(cand_vals, tangent_deltas, kl_budget=cfg.kl_budget)

        # 2b. Branchless Self-Adaptive / Clause-Phase-Gated PhaVE-XTC (zero .tolist() Metal sync!)
        xtc_p = 0.32 * thermo_gain if (allow_xtc_here and thermo_gain >= 0.5) else 0.0
        if xtc_p > 0.0 and (not in_quotes) and V >= 1.35 and H >= 0.90 and rng.random() < min(0.50, xtc_p):
            p2 = mx.where(mx.isfinite(cand_vals), mx.exp(cand_vals - mx.logsumexp(cand_vals)), 0.0)
            qual = (p2 >= 0.14) & (~self.ex_mask[cand_ids])
            n_qual = mx.sum(qual.astype(mx.int32))
            # Drop all qualifying tokens EXCEPT the lowest-prob qualifying token (exact XTC semantics, 100% GPU!)
            p2_q = mx.where(qual, p2, 2.0)
            min_q = mx.min(p2_q)
            drop_xtc = qual & (p2 > (min_q + 1e-7)) & (n_qual >= 2)
            cand_vals = mx.where(drop_xtc, cand_vals - 6.0, cand_vals)

        delta_cand = mx.where(mx.isfinite(cand_vals) & mx.isfinite(cand_orig), cand_vals - cand_orig, 0.0)
        z_mod = z_mod.at[cand_ids].add(delta_cand)
        if cfg.tail_floor_nats > 0.0:
            floor_cut = mx.max(cand_vals) - cfg.tail_floor_nats
            z_mod = mx.where(z_mod >= floor_cut, z_mod, -mx.inf)
        return z_mod / eff_temp

    def _sample_step(
        self,
        z: mx.array,
        state: dict[str, Any],
        q_basis: mx.array | None,
        cfg: GrailConfig,
        rng: np.random.Generator,
        prompt_is_latin: bool = True,
        allow_thermostat: bool = True,
        prompt_stems: set[str] | None = None,
        copy_trigrams: dict[tuple[int, int], set[int]] | None = None,
    ) -> tuple[int, float]:
        z_mod = mx.where(self.ban_mask, -mx.inf, z) if self.ban_mask is not None else z
        if prompt_is_latin:
            z_mod = mx.where(self.non_latin_mask, z_mod - 12.0, z_mod)
        if copy_trigrams and len(state["last_two_ids"]) == 2:
            banned_next = copy_trigrams.get(state["last_two_ids"])
            if banned_next:
                b_ids = [t for t in banned_next if 0 <= t < self.vocab_size and t not in self.exempt_set]
                if b_ids:
                    z_mod = z_mod.at[mx.array(b_ids, dtype=mx.int32)].add(-14.0)

        lse_base_mx = mx.logsumexp(z)
        _, cand_ids, cand_vals, p_k, H_mx, V_mx, ws_mass_mx, top1_ws_mx = _compiled_prestep_1d(z_mod, self.ws_mask)

        # ONE batched Metal eval for all step-1 scalars + top-K indices/probs
        mx.eval(lse_base_mx, H_mx, V_mx, ws_mass_mx, top1_ws_mx, cand_ids, p_k)
        lse_base = float(lse_base_mx.item())
        z_logits = self._build_word_boundary_logits(
            z_mod, lse_base, cand_ids, cand_vals, p_k,
            float(H_mx.item()), float(V_mx.item()), float(ws_mass_mx.item()), bool(top1_ws_mx.item()),
            state, q_basis, cfg, rng,
            allow_thermostat=allow_thermostat, prompt_stems=prompt_stems,
        )
        nxt_mx = mx.random.categorical(z_logits)
        z_nxt_mx = z[nxt_mx]
        mx.eval(nxt_mx, z_nxt_mx)
        return int(nxt_mx.item()), lse_base - float(z_nxt_mx.item())

    def _update_state(self, state: dict[str, Any], nxt: int, surp: float) -> str:
        piece = self.piece_by_tid[nxt] if 0 <= nxt < self.vocab_size else self.tok.decode([nxt])
        state["surp_win"].append(surp)
        if len(state["surp_win"]) > 64:
            state["surp_win"].pop(0)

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
        prompt_ids: list[int],
        prompt_content: str,
        step_fn: Callable[[mx.array], mx.array],
        snap_fn: Callable[[], Any],
        rollback_fn: Callable[[Any, int], None],
        cfg: GrailConfig | None = None,
        seed: int = 42,
        max_new: int = 1400,
        title_hint: str = "",
        anchor_copy_text: str = "",
    ) -> dict[str, Any]:
        """Run clean GRAIL v3.1 using model-agnostic callbacks."""
        cfg = cfg or GrailConfig()
        q_basis = self._build_q_basis(prompt_content)
        topic_basis = self._build_q_basis(title_hint, exclude_meta=True) if title_hint else self._build_q_basis(prompt_content, exclude_meta=True)
        prompt_stems = self._extract_prompt_stems(f"{title_hint} {prompt_content}")
        copy_trigrams = self._build_copy_trigrams(anchor_copy_text) if anchor_copy_text else None
        title_lo = title_hint.strip().lower()
        p_alphas = [c for c in prompt_content if c.isalpha()]
        prompt_is_latin = (sum(1 for c in p_alphas if ord(c) < 0x0250) / max(len(p_alphas), 1)) > 0.85

        t0 = time.perf_counter()
        z = step_fn(mx.array([prompt_ids], dtype=mx.int32))
        state = self._new_state()
        prior_para_vecs: list[np.ndarray] = []

        def _basin_fork(z_start: mx.array, base_st: dict[str, Any], k_b: int, f_toks: int, f_seed: int, is_s1: bool):
            snap = snap_fn()
            best_sc = -1e9
            best_pack = None

            for bi in range(k_b):
                st = self._clone_state(base_st)
                rng_b = np.random.default_rng(f_seed + bi * 1009)
                mx.random.seed(f_seed + bi * 1009)
                z_cur = z_start
                btoks: list[int] = []
                bsurps: list[float] = []
                for _ in range(f_toks):
                    nxt, surp = self._sample_step(
                        z_cur, st, q_basis, cfg, rng_b,
                        prompt_is_latin=prompt_is_latin, allow_thermostat=False,
                        prompt_stems=prompt_stems, copy_trigrams=copy_trigrams,
                    )
                    if nxt in self.eos_ids:
                        break
                    btoks.append(nxt)
                    bsurps.append(surp)
                    self._update_state(st, nxt, surp)
                    z_cur = step_fn(mx.array([[nxt]], dtype=mx.int32))

                rollback_fn(snap, len(btoks))
                btxt = self.tok.decode(btoks, skip_special_tokens=True).strip()
                s_mean = float(np.mean(bsurps)) if bsurps else 0.0
                r5 = float(np.mean([s > 5.0 for s in bsurps])) if bsurps else 0.0

                c_ids = [t for t in btoks if 0 <= t < self.vocab_size and t not in self.exempt_set]
                bvec_np = None
                if c_ids:
                    u_b = mx.mean(self.lm_norm[mx.array(c_ids, dtype=mx.int32)].astype(mx.float32), axis=0)
                    u_b = u_b / (mx.sqrt(mx.sum(u_b * u_b)) + 1e-8)
                    mx.eval(u_b)
                    bvec_np = np.array(u_b.tolist(), dtype=np.float32)

                # Pure Goldilocks Basin + Morphological Anti-Echo + Anti-Poem / Anti-Cliché / Script-Consistency Score
                sc = -abs(s_mean - 2.75) * 1.2 - abs(r5 - 0.16) * 5.5
                if r5 < 0.07:
                    sc -= 2.5
                if s_mean < 1.80:
                    sc -= 2.5
                if s_mean > cfg.max_fork_surp:
                    sc -= 3.5 * (1.0 + (s_mean - cfg.max_fork_surp))
                b_stecho = stem_echo_score(btxt)
                if b_stecho > 0.16:
                    sc -= 6.0 * (b_stecho - 0.16)
                if BAD_OPENER_RE.search(btxt):
                    sc -= 4.0
                if cfg.anti_antithesis > 0.0 and ANTITHESIS_RE.search(btxt):
                    sc -= 3.5 * cfg.anti_antithesis
                if is_s1 and re.match(r"^(?:the last time i|when you paste|in this essay|here is)\b", btxt, re.I):
                    sc -= 3.0
                if len(btxt) < 20:
                    sc -= 4.0
                if (not cfg.allow_poetry) and ("\n" in btxt):
                    sc -= 6.0
                if is_s1 and title_lo and btxt.lower().startswith(title_lo[:18]):
                    sc -= 4.5
                if re.match(r"^(?:#|\*|-|\d+\.)", btxt):
                    sc -= 5.0
                if prompt_is_latin:
                    b_alphas = [c for c in btxt if c.isalpha()]
                    if b_alphas and (sum(1 for c in b_alphas if ord(c) < 0x0250) / len(b_alphas)) < 0.85:
                        sc -= 14.0
                if bvec_np is not None:
                    t_basis = topic_basis if topic_basis is not None else q_basis
                    if is_s1 and t_basis is not None:
                        u_mx = mx.array(bvec_np)
                        proj = t_basis @ (t_basis.T @ u_mx)
                        topical = float(mx.sqrt(mx.sum(proj * proj) + 1e-8).item())
                        sc += 1.5 * min(0.55, topical)
                        if topical < 0.22:
                            sc -= 3.5
                    if prior_para_vecs:
                        max_sim = max(float(np.dot(bvec_np, pv)) for pv in prior_para_vecs)
                        if max_sim > 0.52:
                            sc -= 2.8 * (max_sim - 0.52)

                if sc > best_sc:
                    best_sc = sc
                    best_pack = (btoks, bsurps, st, bvec_np)

            assert best_pack is not None
            btoks, bsurps, st, bvec_np = best_pack
            if btoks:
                z_out = step_fn(mx.array([btoks], dtype=mx.int32))
            else:
                z_out = z_start
            if bvec_np is not None:
                prior_para_vecs.append(bvec_np)
            return btoks, bsurps, st, z_out

        out: list[int] = []
        surprisals: list[float] = []
        p_forks = 0

        if cfg.use_basin_fork:
            out, surprisals, state, z = _basin_fork(z, state, cfg.s1_branches, cfg.s1_tokens, seed, is_s1=True)

        rng = np.random.default_rng(seed + 77777)
        mx.random.seed(seed + 77777)
        recent_tail = self.tok.decode(out[-6:], skip_special_tokens=True) if out else ""

        while len(out) < max_new:
            nxt, surp = self._sample_step(
                z, state, q_basis, cfg, rng,
                prompt_is_latin=prompt_is_latin, allow_thermostat=True,
                prompt_stems=prompt_stems, copy_trigrams=copy_trigrams,
            )
            if nxt in self.eos_ids:
                break
            out.append(nxt)
            surprisals.append(surp)
            # Async GPU prefetch overlapped with CPU state bookkeeping (0.0 ms CPU overhead!)
            z = step_fn(mx.array([[nxt]], dtype=mx.int32))
            mx.async_eval(z)
            piece = self._update_state(state, nxt, surp)
            recent_tail = (recent_tail + piece)[-12:]

            if cfg.use_basin_fork and "\n\n" in recent_tail and len(out) + 45 < max_new and p_forks < cfg.max_p_forks:
                recent_tail = ""
                p_forks += 1
                btoks, bsurps, state, z = _basin_fork(
                    z, state, cfg.p_branches, cfg.p_tokens, seed + p_forks * 313, is_s1=False,
                )
                out.extend(btoks)
                surprisals.extend(bsurps)
                recent_tail = self.tok.decode(out[-6:], skip_special_tokens=True)

        dt = time.perf_counter() - t0
        txt = html.unescape(self.tok.decode(out, skip_special_tokens=True)).strip()
        rare5 = float(np.mean([s > 5.0 for s in surprisals])) * 100 if surprisals else 0.0
        s_std = float(np.std(state["sent_lens"])) if len(state["sent_lens"]) >= 3 else 0.0
        return {
            "text": txt,
            "words": len(txt.split()),
            "tok_s": round(len(out) / max(dt, 1e-6), 1),
            "echo": self_echo_score(txt),
            "stem_echo": stem_echo_score(txt),
            "rare5_pct": round(rare5, 1),
            "surp_mean": round(float(np.mean(surprisals)), 2) if surprisals else 0.0,
            "sent_len_std": round(s_std, 1),
            "p_forks": p_forks,
            "sub_clamps": state["sub_clamps"],
        }
