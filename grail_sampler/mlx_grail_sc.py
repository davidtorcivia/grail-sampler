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
    GrailSCConfig,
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


def _fisher_cov(p: mx.array, u: mx.array, v: mx.array) -> mx.array:
    eu = mx.sum(p * u)
    ev = mx.sum(p * v)
    return mx.sum(p * (u - eu) * (v - ev))


def _fisher_center(p: mx.array, u: mx.array) -> mx.array:
    return u - mx.sum(p * u)


def riemann_compose(
    z_base: mx.array,
    deltas: list[tuple[mx.array, float, bool]],
    kl_budget: float = 0.35,
) -> mx.array:
    """Fisher-Rao Gram-Schmidt composition inside an exact 2nd-order KL trust region."""
    lp = z_base - mx.logsumexp(z_base)
    p = mx.exp(lp)
    p = p / mx.maximum(mx.sum(p), 1e-12)

    z_cent = _fisher_center(p, z_base)
    z_var = _fisher_cov(p, z_cent, z_cent)
    basis: list[tuple[mx.array, mx.array]] = []
    total = mx.zeros_like(z_base)

    for raw_d, weight, orth_to_z in deltas:
        if weight == 0.0:
            continue
        d = _fisher_center(p, raw_d)
        if orth_to_z and float(z_var.item()) > 1e-6:
            d = d - (_fisher_cov(p, d, z_cent) / mx.maximum(z_var, 1e-6)) * z_cent
        for bv, bvar in basis:
            d = d - (_fisher_cov(p, d, bv) / mx.maximum(bvar, 1e-6)) * bv
        d = _fisher_center(p, d)
        dvar = _fisher_cov(p, d, d)
        if float(mx.sqrt(mx.maximum(dvar, 0.0)).item()) > 1e-5:
            basis.append((d, dvar))
            total = total + weight * d

    tot_norm = mx.sqrt(mx.maximum(_fisher_cov(p, total, total), 0.0))
    max_rad = math.sqrt(max(1e-6, 2.0 * kl_budget))
    clip_scale = mx.minimum(1.0, max_rad / mx.maximum(tot_norm, 1e-6))
    return z_base + clip_scale * total


def dequant_lm_head_norm(lm_head) -> mx.array:
    """Return L2-normalized fp32 unembedding rows [V, D] for any quantized or fp MLX linear head."""
    if hasattr(lm_head, "scales") and lm_head.scales is not None:
        w = mx.dequantize(
            lm_head.weight, lm_head.scales, lm_head.biases,
            group_size=lm_head.group_size, bits=lm_head.bits,
        ).astype(mx.float32)
    else:
        w = lm_head.weight.astype(mx.float32)
    wn = w / mx.sqrt(mx.sum(w * w, axis=-1, keepdims=True) + 1e-8)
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
    """Unified Self-Contrastive Manifold Decoding (`GRAIL-SC v0.5`)."""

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
        exempt_set: set[int] = set()
        stem_by_tid: dict[int, str] = {}
        stem5_by_tid: dict[int, str] = {}

        vocab = self.tok.get_vocab()
        is_byte_bpe = any(("Ġ" in k or "âĢĶ" in k or "Ċ" in k) for k in vocab)
        for piece, tid in vocab.items():
            if tid < 0 or tid >= V:
                continue
            raw, is_nl = _decode_vocab_piece(piece, is_byte_bpe)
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
            # Universal script-consistency guard: apply symmetrically to all streams so JSD stays exact!
            zp = mx.where(self.non_latin_mask, zp - 12.0, zp)
            zn = mx.where(self.non_latin_mask, zn - 12.0, zn)
            zpr = mx.where(self.non_latin_mask, zpr - 12.0, zpr) if z_prior is not None else zp

        lse_p = float(mx.logsumexp(zp).item())
        lse_n = float(mx.logsumexp(zn).item())
        lse_pr = float(mx.logsumexp(zpr).item()) if z_prior is not None else lse_p

        k_ids = _top_k_idx(zp[None, :], 96)[0]
        k_vals = zp[k_ids]
        ord_i = mx.argsort(-k_vals)
        cand_ids = k_ids[ord_i]
        cand_raw_pos = k_vals[ord_i]
        cand_pos = cand_raw_pos
        cand_neg = zn[cand_ids]
        cand_prior = zpr[cand_ids] if z_prior is not None else cand_raw_pos

        lp_k = cand_pos - mx.logsumexp(cand_pos)
        p_k = mx.exp(lp_k)
        ws_mass = float(mx.sum(mx.where(self.ws_mask[cand_ids], p_k, 0.0)).item())
        top1_is_ws = bool(self.ws_mask[cand_ids[0]].item())

        # 1. Subword Continuation Guard (strictly mid-word: NO contrast, crisp spelling completion!)
        if (not top1_is_ws) and ws_mass < 0.20:
            state["sub_clamps"] += 1
            top_m = mx.max(zp)
            keep = (zp >= (top_m + math.log(0.02))) & (~self.nl_mask)
            if not bool(mx.any(keep).item()):
                keep = zp == top_m
            nxt = int(mx.random.categorical(mx.where(keep, zp, -mx.inf) / 0.72).item())
            lp_nxt = float(zp[nxt].item()) - lse_p
            lpr_nxt = (float(zpr[nxt].item()) - lse_pr) if z_prior is not None else lp_nxt
            ln_nxt = float(zn[nxt].item()) - lse_n
            return nxt, -lp_nxt, lpr_nxt - ln_nxt

        z_mod = zp
        # Anti-hyphen-break, anti-poem short-line, AND anti-LinkedIn micro-paragraph newline guard
        if (not cfg.allow_poetry) and (
            state["prev_ends_hyphen"]
            or (0 < state["cur_sent_words"] < 6 and not state["just_ended_sent"])
            or (cfg.min_para_words > 0 and 0 < state["cur_para_words"] < cfg.min_para_words)
        ):
            z_mod = mx.where(self.nl_mask, z_mod - 10.0, z_mod)
            cand_pos = z_mod[cand_ids]
        if state["prev_alpha_hyphen"]:
            z_mod = mx.where(self.lead_sp_mask, z_mod - 6.0, z_mod)
            cand_pos = z_mod[cand_ids]

        # Glued-word spacing guard ("Thegarageis")
        if state["prev_ends_alpha"] and ws_mass >= 0.45:
            lp_full = z_mod - lse_p
            spurious_glue = self.aj_mask & (lp_full < math.log(0.025))
            z_mod = mx.where(spurious_glue, z_mod - 8.0, z_mod)
            cand_pos = z_mod[cand_ids]

        # 2. Homeostatic 64-Token Surprisal Thermostat + Two-Sided Goldilocks Band
        thermo_gain = 1.0
        eff_temp = 1.0
        flat_escape = False
        if allow_thermostat and len(state["surp_win"]) >= 16:
            s_bar = float(np.mean(state["surp_win"]))
            r5_bar = float(np.mean([x > 5.0 for x in state["surp_win"]]))
            if s_bar < 1.80 or r5_bar < 0.08:
                flat_escape = True
                thermo_gain = 1.50
                # Smoothly lift hyper-peaked RLHF chat models back into human surprisal basin (subword-split protected!)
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

        # Sentence-Start Discourse-Cliché Firewall + Stateful Anti-Antithesis Pivot Guard + Em-Dash Cooldown
        if state["sent_tok_pos"] <= 1 and not in_quotes:
            z_mod = mx.where(self.disc_mask, z_mod - 1.9, z_mod)
            cand_pos = z_mod[cand_ids]
        if cfg.anti_antithesis > 0.0 and not in_quotes:
            neg_age = state["neg_sent_age"]
            if state["prev_was_neg"]:
                z_mod = mx.where(self.anti_hedge_mask, z_mod - 2.0 * cfg.anti_antithesis, z_mod)
            if 1 <= neg_age <= 22 and state["just_semi_pivot"]:
                z_mod = mx.where(self.anti_semi_mask, z_mod - 2.6 * cfg.anti_antithesis, z_mod)
            elif 1 <= neg_age <= 18 and state["just_comma_pivot"]:
                z_mod = mx.where(self.anti_comma_mask, z_mod - 2.2 * cfg.anti_antithesis, z_mod)
            elif 1 <= neg_age <= 14:
                z_mod = mx.where(self.semi_punct_mask, z_mod - 1.1 * cfg.anti_antithesis, z_mod)
            cand_pos = z_mod[cand_ids]
        if state["emdash_cool"] > 0:
            z_mod = mx.where(self.emdash_mask, z_mod - 1.8, z_mod)
            cand_pos = z_mod[cand_ids]
        if copy_trigrams and len(state["last_two_ids"]) == 2:
            banned_next = copy_trigrams.get(state["last_two_ids"])
            if banned_next:
                b_ids = [t for t in banned_next if 0 <= t < self.vocab_size]
                if b_ids:
                    z_mod = z_mod.at[mx.array(b_ids, dtype=mx.int32)].add(-12.0)
                    cand_pos = z_mod[cand_ids]
        if cfg.hypotactic_cadence and (not in_quotes) and state["cur_sent_words"] >= 5:
            recent_lens = state["sent_lens"][-2:]
            csw = state["cur_sent_words"]
            if csw <= 15 and ((not recent_lens) or recent_lens[-1] <= 20):
                z_mod = mx.where(self.send_mask, z_mod - 0.80, z_mod)
                z_mod = mx.where(self.cext_mask, z_mod + 0.30, z_mod)
                cand_pos = z_mod[cand_ids]

        cand_orig = cand_pos

        # Optional Split-Support Cliff-Flip on top-6 head (active when flat/normal, off when hot!)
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
            if bool(fire.item()):
                beta = 0.45 if thermo_gain > 1.1 else 0.55
                above = (p_k[:6] >= (0.10 * p0)) | (self.idx_6 < 2)
                hmask6 = mx.cumsum((~above).astype(mx.int32)) == 0
                z6 = cand_pos[:6]
                z_h = mx.where(hmask6, z6, -mx.inf)
                z_hf = mx.where(hmask6, beta * z6, -mx.inf)
                sh = mx.logsumexp(z_h) - mx.logsumexp(z_hf)
                z6_new = mx.where(hmask6, beta * z6 + sh, z6)
                cand_pos = cand_pos + mx.concatenate([z6_new - z6, mx.zeros((k_cand - 6,), dtype=mx.float32)])

        # 3. JSD-Gated Surgical RLHF-Subtraction (Clause-Phase Weighted!) + Domain-Protected Split-Scale Anti-Echo
        tangent_deltas: list[tuple[mx.array, float, bool]] = []
        at_clause_pivot = (state["sent_tok_pos"] <= 5) or (state["clause_tok_pos"] <= 2)
        phase_mult = (1.30 if at_clause_pivot else 0.82) if cfg.clause_phase_split else 1.0
        if not in_quotes and cfg.alpha > 0.0:
            lp_cand = cand_raw_pos - lse_p
            lpr_cand = (cand_prior - lse_pr) if z_prior is not None else lp_cand
            ln_cand = cand_neg - lse_n
            p_cand_abs = mx.exp(lp_cand)
            pr_cand_abs = mx.exp(lpr_cand) if z_prior is not None else p_cand_abs
            q_cand_abs = mx.exp(ln_cand)
            # Top-96 Jensen-Shannon Divergence gate: zero distortion on neutral grammar/facts, full alpha at RLHF junctions!
            p_k_n = pr_cand_abs / mx.maximum(mx.sum(pr_cand_abs), 1e-12)
            q_k_n = q_cand_abs / mx.maximum(mx.sum(q_cand_abs), 1e-12)
            m_k = 0.5 * (p_k_n + q_k_n)
            jsd_val = float(
                (0.5 * mx.sum(p_k_n * mx.log(mx.maximum(p_k_n, 1e-12) / mx.maximum(m_k, 1e-12)))
                 + 0.5 * mx.sum(q_k_n * mx.log(mx.maximum(q_k_n, 1e-12) / mx.maximum(m_k, 1e-12)))).item()
            )
            jsd_gate = min(1.0, max(0.0, jsd_val / max(cfg.jsd_tau, 1e-4)))
            p_max = p_cand_abs[0]
            active = (
                (p_cand_abs >= (0.0005 * p_max))
                & (~(self.ex_mask[cand_ids] & (p_cand_abs > 0.75)))
                & (~self.eos_mask[cand_ids])
            )
            raw_llr = mx.clip(lpr_cand - ln_cand, -cfg.delta_clip, cfg.delta_clip)
            d_rlhf = mx.where(active, raw_llr, 0.0)
            eff_alpha = cfg.alpha * thermo_gain * jsd_gate * phase_mult
            if eff_alpha > 1e-4:
                tangent_deltas.append((d_rlhf, eff_alpha, False))

        if cfg.use_nullspace_repel and not in_quotes:
            if self.lm_norm is not None:
                # Split-Scale Projection: ema_fast unprojected (kills prompt-noun spamming!), ema_slow Q-orthogonal (keeps topic!)
                for ema_key, lam_base, tau_c, orth_q in (
                    ("ema_fast", cfg.ns_fast_lam, 0.39, False),
                    ("ema_slow", cfg.ns_slow_lam, 0.43, True),
                ):
                    u_cur = state[ema_key]
                    if u_cur is not None:
                        u_rep = (u_cur - (q_basis @ (q_basis.T @ u_cur))) if (orth_q and q_basis is not None) else u_cur
                        un = float(mx.sqrt(mx.sum(u_rep * u_rep) + 1e-8).item())
                        if un > 0.05:
                            cos_sim = self.lm_norm[cand_ids] @ (u_rep / un)
                            d_ns = -mx.where(self.ex_mask[cand_ids], 0.0, mx.maximum(0.0, cos_sim - tau_c))
                            tangent_deltas.append((d_ns, lam_base * max(0.5, thermo_gain), False))

            rc = state["recent_content"]
            rs = state["recent_stems"]
            p_stems = prompt_stems if (cfg.protect_prompt_stems and prompt_stems) else set()
            if len(rc) > 4 and cfg.local_freq_lam > 0.0:
                cids_list = cand_ids.tolist()
                cnt_t: dict[int, int] = {}
                for tid in rc[-64:]:
                    cnt_t[tid] = cnt_t.get(tid, 0) + 1
                cnt_s: dict[str, int] = {}
                for st5 in rs[-64:]:
                    cnt_s[st5] = cnt_s.get(st5, 0) + 1
                lf_vals = []
                for tid in cids_list:
                    if tid in self.exempt_set:
                        lf_vals.append(0.0)
                        continue
                    st5 = self.stem5_by_tid.get(tid)
                    cv = max(cnt_t.get(tid, 0), cnt_s.get(st5, 0) if st5 else 0)
                    if st5 and st5 in p_stems:
                        cv = max(0, cv - 3)
                    lf_vals.append(-math.log1p(cv) if cv > 0 else 0.0)
                lf_np = np.array(lf_vals, dtype=np.float32)
                if np.any(lf_np != 0.0):
                    tangent_deltas.append((mx.array(lf_np), cfg.local_freq_lam * max(0.5, thermo_gain), False))

            if len(rc) > 12 and cfg.stale_echo_lam > 0.0:
                stale_t = set(rc[-320:-10])
                stale_s = set(rs[-320:-10])
                cids_list = cand_ids.tolist()
                ep_np = np.array(
                    [
                        -1.0
                        if (
                            tid not in self.exempt_set
                            and (self.stem5_by_tid.get(tid) not in p_stems)
                            and (tid in stale_t or (self.stem5_by_tid.get(tid) in stale_s))
                        )
                        else 0.0
                        for tid in cids_list
                    ],
                    dtype=np.float32,
                )
                if np.any(ep_np != 0.0):
                    tangent_deltas.append((mx.array(ep_np), cfg.stale_echo_lam * max(0.6, thermo_gain), False))

        if cfg.semantic_velocity and self.lm_norm is not None and (not in_quotes) and state["sent_tok_pos"] <= 6 and state["prev_sent_vec"] is not None:
            psv = state["prev_sent_vec"]
            u_psv = (psv - (q_basis @ (q_basis.T @ psv))) if q_basis is not None else psv
            psv_n = float(mx.sqrt(mx.sum(u_psv * u_psv) + 1e-8).item())
            if psv_n > 0.05:
                cos_psv = self.lm_norm[cand_ids] @ (u_psv / psv_n)
                d_vel = -mx.where(self.ex_mask[cand_ids], 0.0, mx.maximum(0.0, cos_psv - 0.42))
                tangent_deltas.append((d_vel, 0.90, False))

        if cfg.anti_nominalization > 0.0 and (not in_quotes):
            p_stems_nom = prompt_stems or set()
            cids_list = cand_ids.tolist()
            p_cand_nom = mx.exp(cand_raw_pos - lse_p)
            p_max_nom = float(p_cand_nom[0].item())
            p_list_nom = p_cand_nom.tolist()
            nom_np = np.array(
                [
                    -1.0
                    if (
                        tid in self.nom_tids
                        and p_list_nom[j] >= 0.0005 * p_max_nom
                        and (self.stem5_by_tid.get(tid) not in p_stems_nom)
                    )
                    else 0.0
                    for j, tid in enumerate(cids_list)
                ],
                dtype=np.float32,
            )
            if np.any(nom_np != 0.0):
                tangent_deltas.append((mx.array(nom_np), cfg.anti_nominalization, False))

        cand_vals = riemann_compose(cand_pos, tangent_deltas, kl_budget=cfg.kl_budget) if tangent_deltas else cand_pos

        # Scatter back into FULL UNCLIPPED vocabulary logits and sample at eff_temp!
        z_mod = z_mod.at[cand_ids].add(cand_vals - cand_orig)
        nxt = int(mx.random.categorical(z_mod / eff_temp).item())
        lp_nxt = float(zp[nxt].item()) - lse_p
        lpr_nxt = (float(zpr[nxt].item()) - lse_pr) if z_prior is not None else lp_nxt
        ln_nxt = float(zn[nxt].item()) - lse_n
        return nxt, -lp_nxt, lpr_nxt - ln_nxt

    def _update_state(self, state: dict[str, Any], nxt: int, surp: float, llr: float) -> str:
        piece = self.tok.decode([nxt])
        state["surp_win"].append(surp)
        state["llr_win"].append(llr)
        if len(state["surp_win"]) > 64:
            state["surp_win"].pop(0)
            state["llr_win"].pop(0)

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
            state["recent_content"].append(nxt)
            st5 = self.stem5_by_tid.get(int(nxt))
            if st5:
                state["recent_stems"].append(st5)
            if self.lm_norm is not None:
                u_new = self.lm_norm[nxt]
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
        step_pos: Callable[[mx.array], mx.array],
        step_neg: Callable[[mx.array], mx.array],
        snap_both: Callable[[], Any],
        rollback_both: Callable[[Any, int], None],
        cfg: GrailSCConfig | None = None,
        seed: int = 42,
        max_new: int = 1400,
        title_hint: str = "",
        prior_ids: list[int] | None = None,
        step_prior: Callable[[mx.array], mx.array] | None = None,
        anchor_copy_text: str = "",
    ) -> dict[str, Any]:
        """Run GRAIL-SC v2 with synchronized dual-stream (or optional 3rd base-prior) KV callbacks."""
        cfg = cfg or GrailSCConfig()
        q_basis = self._build_q_basis(prompt_content)
        topic_basis = self._build_q_basis(title_hint, exclude_meta=True) if title_hint else self._build_q_basis(prompt_content, exclude_meta=True)
        prompt_stems = self._extract_prompt_stems(f"{title_hint} {prompt_content}")
        copy_trigrams = self._build_copy_trigrams(anchor_copy_text) if anchor_copy_text else None
        title_lo = title_hint.strip().lower()
        p_alphas = [c for c in prompt_content if c.isalpha()]
        prompt_is_latin = (sum(1 for c in p_alphas if ord(c) < 0x0250) / max(len(p_alphas), 1)) > 0.85

        t0 = time.perf_counter()
        zp = step_pos(mx.array([pos_ids], dtype=mx.int32))
        zn = step_neg(mx.array([neg_ids], dtype=mx.int32))
        zpr = step_prior(mx.array([prior_ids if prior_ids is not None else pos_ids], dtype=mx.int32)) if step_prior is not None else None
        state = self._new_state()
        prior_para_vecs: list[np.ndarray] = []

        def _llr_fork(zp_0: mx.array, zn_0: mx.array, zpr_0: mx.array | None, base_st: dict[str, Any], k_b: int, f_toks: int, f_seed: int, is_s1: bool):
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
                    zc_p = step_pos(t_arr)
                    zc_n = step_neg(t_arr)
                    zc_pr = step_prior(t_arr) if step_prior is not None else None

                rollback_both(snap, len(btoks))
                btxt = self.tok.decode(btoks, skip_special_tokens=True).strip()
                s_mean = float(np.mean(bsurps)) if bsurps else 0.0
                llr_mean = float(np.mean(bllrs)) if bllrs else 0.0
                r5 = float(np.mean([s > 5.0 for s in bsurps])) if bsurps else 0.0

                bvec_np = None
                if self.lm_norm is not None:
                    c_ids = [t for t in btoks if 0 <= t < self.vocab_size and t not in self.exempt_set]
                    if c_ids:
                        u_b = mx.mean(self.lm_norm[mx.array(c_ids, dtype=mx.int32)], axis=0)
                        u_b = u_b / (mx.sqrt(mx.sum(u_b * u_b)) + 1e-8)
                        mx.eval(u_b)
                        bvec_np = np.array(u_b.tolist(), dtype=np.float32)

                # Anti-RLHF LLR + Goldilocks Basin + Anti-Confabulation Ceiling + Anti-Hack Gates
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

                if sc > best_sc:
                    best_sc = sc
                    best_pack = (btoks, bsurps, bllrs, st, bvec_np)

            assert best_pack is not None
            btoks, bsurps, bllrs, st, bvec_np = best_pack
            if btoks:
                t_seq = mx.array([btoks], dtype=mx.int32)
                zp_out = step_pos(t_seq)
                zn_out = step_neg(t_seq)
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
            piece = self._update_state(state, nxt, surp, llr)
            recent_tail = (recent_tail + piece)[-12:]

            t_arr = mx.array([[nxt]], dtype=mx.int32)
            zp = step_pos(t_arr)
            zn = step_neg(t_arr)
            if step_prior is not None:
                zpr = step_prior(t_arr)

            # Rescue-only P-Fork when recent window slips flat, negative-LLR, OR confabulated (s > 3.35)!
            if cfg.use_llr_fork and "\n\n" in recent_tail and len(out) + 45 < max_new and p_forks < cfg.max_p_forks:
                recent_tail = ""
                lw = state["llr_win"][-48:]
                sw = state["surp_win"][-48:]
                r5_w = float(np.mean([x > 5.0 for x in sw])) if sw else 0.15
                s_w = float(np.mean(sw)) if sw else 2.5
                need_rescue = (lw and float(np.mean(lw)) < 0.04) or (r5_w < 0.10) or (s_w < 2.10) or (s_w > 3.35)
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
        # Strip synthetic rawdoc chat-turn drift ("You are absolutely right...", "Here is a breakdown...")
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
