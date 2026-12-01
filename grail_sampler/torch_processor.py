"""Drop-in PyTorch / HuggingFace `LogitsProcessor` implementation of GRAIL and GRAIL-SC.

Usage with HuggingFace `transformers`:

    from grail_sampler import GrailConfig, GrailLogitsProcessor

    lm_weight = model.get_output_embeddings().weight
    proc = GrailLogitsProcessor(
        tokenizer,
        lm_weight,
        prompt_text=prompt,
        cfg=GrailConfig.goldilocks(),
    )
    out = model.generate(
        **inputs,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        logits_processor=[proc],
        max_new_tokens=1024,
    )

Zero extra model weights (0 MB), zero model hooks, works with any tokenizer and architecture.
"""
from __future__ import annotations

import math
import time
from typing import Any, Iterable

import torch

from .common import (
    ANTITHESIS_COMMA_PIVOTS,
    ANTITHESIS_HEDGE_WORDS,
    ANTITHESIS_SEMI_PIVOTS,
    BYLINE_META_PUNCT,
    BYLINE_META_WORDS,
    DEFAULT_NEG_RLHF_SYSTEM,
    DISCOURSE_CLICHE_STARTERS,
    FUNC_WORDS,
    LATINATE_NOM_RE,
    NEGATION_TRIGGERS,
    OPENER_WORD_TO_CLASS,
    REASONING_CONTROL_TOKENS,
    RLHF_BLOAT_WORDS,
    GrailConfig,
    GrailSCConfig,
    antithesis_count,
    auto_document_frame,
    bimodal_spine_temp,
    decode_vocab_piece,
    extract_prompt_stems,
    self_echo_score,
    stem_echo_score,
)


def _resolve_eos_ids(tokenizer: Any, eos_ids: Iterable[int] | None = None) -> set[int]:
    out: set[int] = set()
    if eos_ids is not None:
        out.update(int(x) for x in eos_ids if x is not None and int(x) >= 0)
    raw = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw, int) and raw >= 0:
        out.add(int(raw))
    elif isinstance(raw, (list, tuple, set)):
        out.update(int(x) for x in raw if isinstance(x, int) and x >= 0)
    return out


def _fisher_cov(p: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    eu = torch.sum(p * u)
    ev = torch.sum(p * v)
    return torch.sum(p * (u - eu) * (v - ev))


def _fisher_center(p: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return u - torch.sum(p * u)


def _normalize_lm_head_torch(
    lm_head_weight: torch.Tensor,
    device: torch.device,
    proj_dim: int | None = None,
    seed: int = 0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return L2-normalized [V, D] (or JL-projected [V, proj_dim]) unembedding rows on `device`."""
    w = lm_head_weight.detach().to(device=device, dtype=torch.float32)
    if proj_dim is not None and 0 < int(proj_dim) < int(w.shape[1]):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        r_mat = (torch.randn((int(w.shape[1]), int(proj_dim)), generator=gen, dtype=torch.float32) / math.sqrt(int(proj_dim))).to(device)
        w = w @ r_mat
    w = w / torch.clamp(torch.norm(w, dim=-1, keepdim=True), min=1e-8)
    if dtype is not None:
        w = w.to(dtype=dtype)
    return w


def _prestep_and_stats_torch(z_mod: torch.Tensor, ws_mask: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused top-k prestep returning `(cand_vals, cand_ids, finite_k, p_k, stats_4)`."""
    cand_vals, cand_ids = torch.topk(z_mod, k=k, largest=True, sorted=True)
    finite_k = torch.isfinite(cand_vals)
    lp_k = cand_vals - torch.logsumexp(cand_vals, dim=-1)
    zero = torch.zeros((), device=z_mod.device, dtype=z_mod.dtype)
    p_k = torch.where(finite_k, torch.exp(lp_k), zero)
    safe_lp = torch.where(finite_k, lp_k, zero)
    H_t = -torch.sum(p_k * safe_lp)
    V_t = torch.sum(p_k * ((-safe_lp - H_t) ** 2))
    ws_mass_t = torch.sum(torch.where(ws_mask[cand_ids], p_k, zero))
    top1_ws_t = ws_mask[cand_ids[0]].to(z_mod.dtype)
    stats_4 = torch.stack((H_t, V_t, ws_mass_t, top1_ws_t))
    return cand_vals, cand_ids, finite_k, p_k, stats_4


def _finalize_tail_torch(
    z_mod: torch.Tensor,
    cand_ids: torch.Tensor,
    cand_vals: torch.Tensor,
    tail_floor_nats: float,
    eff_temp: float,
    neg_inf: torch.Tensor,
) -> torch.Tensor:
    """Write modified top-k back into full unclipped logits, apply tail floor and temperature."""
    z_mod[cand_ids] = cand_vals
    if tail_floor_nats > 0.0:
        floor_cut = torch.max(cand_vals) - tail_floor_nats
        z_mod = torch.where(z_mod >= floor_cut, z_mod, neg_inf)
    return z_mod / eff_temp


def riemann_compose_torch(
    z_base: torch.Tensor,
    deltas: list[tuple[torch.Tensor, float, bool]],
    kl_budget: float = 0.30,
) -> torch.Tensor:
    """Gram-matrix vectorized Fisher-Rao Gram-Schmidt composition inside an exact 2nd-order KL trust region."""
    active_deltas = [(raw_d, float(w), orth) for raw_d, w, orth in deltas if w != 0.0]
    if not active_deltas:
        return z_base

    finite = torch.isfinite(z_base)
    has_fin = torch.any(finite)
    zeros = torch.zeros_like(z_base)
    z_safe_lse = torch.where(finite, z_base, torch.full_like(z_base, -1e9))
    lp = z_safe_lse - torch.logsumexp(z_safe_lse, dim=-1)
    p = torch.where(finite, torch.exp(lp), zeros)
    p = p / torch.clamp(torch.sum(p), min=1e-12)

    D = torch.stack([torch.where(finite, d, zeros) for d, _, _ in active_deltas], dim=0)
    D_c = D - (D @ p)[:, None]

    if any(orth for _, _, orth in active_deltas):
        z_safe = torch.where(finite, z_base, zeros)
        z_cent = _fisher_center(p, z_safe)
        z_var = _fisher_cov(p, z_cent, z_cent)
        z_var_ok = z_var > 1e-6
        cov_z = (D_c * p[None, :]) @ z_cent
        omask = torch.tensor([1.0 if orth else 0.0 for _, _, orth in active_deltas], device=z_base.device, dtype=z_base.dtype)[:, None]
        proj_z = omask * (cov_z / torch.clamp(z_var, min=1e-6))[:, None] * z_cent[None, :]
        D_c = torch.where(z_var_ok, D_c - proj_z, D_c)

    G = (D_c * p[None, :]) @ D_c.T
    M = int(G.shape[0])
    G_l = G.detach().cpu().tolist()
    C_l: list[list[float]] = []
    bvars_l: list[float] = []
    for i in range(M):
        ci = [0.0] * M
        ci[i] = 1.0
        for j in range(i):
            bv = bvars_l[j]
            if bv > 1e-10:
                cj = C_l[j]
                proj = 0.0
                for a in range(M):
                    ca = ci[a]
                    if ca != 0.0:
                        ga = G_l[a]
                        s_b = 0.0
                        for b in range(M):
                            cb = cj[b]
                            if cb != 0.0:
                                s_b += ga[b] * cb
                        proj += ca * s_b
                proj /= bv
                for a in range(M):
                    ci[a] -= proj * cj[a]
        var_i = 0.0
        for a in range(M):
            ca = ci[a]
            if ca != 0.0:
                ga = G_l[a]
                s_b = 0.0
                for b in range(M):
                    cb = ci[b]
                    if cb != 0.0:
                        s_b += ga[b] * cb
                var_i += ca * s_b
        if var_i > 1e-10:
            C_l.append(ci)
            bvars_l.append(var_i)
        else:
            C_l.append([0.0] * M)
            bvars_l.append(0.0)

    comb_l = [0.0] * M
    for i, (_, w, _) in enumerate(active_deltas):
        ci = C_l[i]
        for a in range(M):
            comb_l[a] += w * ci[a]
    tot_var = 0.0
    for a in range(M):
        ca = comb_l[a]
        if ca != 0.0:
            ga = G_l[a]
            for b in range(M):
                tot_var += ca * ga[b] * comb_l[b]
    tot_norm = math.sqrt(max(0.0, tot_var))
    max_rad = math.sqrt(max(1e-6, 2.0 * kl_budget))
    clip_scale = min(1.0, max_rad / max(tot_norm, 1e-6))
    comb_t = torch.tensor([c * clip_scale for c in comb_l], device=z_base.device, dtype=z_base.dtype)
    total = comb_t @ D_c
    out = torch.where(finite, z_base + total, z_base)
    return torch.where(has_fin, out, z_base)


class _VocabTables:
    """Precomputed vocabulary masks built once per tokenizer."""

    def __init__(self, tokenizer: Any, vocab_size: int, device: torch.device, eos_ids: set[int] | None = None):
        self.vocab_size = vocab_size
        ws = torch.zeros(vocab_size, dtype=torch.bool)
        aj = torch.zeros(vocab_size, dtype=torch.bool)
        ex = torch.zeros(vocab_size, dtype=torch.bool)
        disc = torch.zeros(vocab_size, dtype=torch.bool)
        send = torch.zeros(vocab_size, dtype=torch.bool)
        cext = torch.zeros(vocab_size, dtype=torch.bool)
        emdash = torch.zeros(vocab_size, dtype=torch.bool)
        colon_semi = torch.zeros(vocab_size, dtype=torch.bool)
        lead_sp = torch.zeros(vocab_size, dtype=torch.bool)
        nl_any = torch.zeros(vocab_size, dtype=torch.bool)
        non_latin = torch.zeros(vocab_size, dtype=torch.bool)
        nom_bloat = torch.zeros(vocab_size, dtype=torch.bool)
        anti_hedge = torch.zeros(vocab_size, dtype=torch.bool)
        anti_semi = torch.zeros(vocab_size, dtype=torch.bool)
        anti_comma = torch.zeros(vocab_size, dtype=torch.bool)
        semi_punct = torch.zeros(vocab_size, dtype=torch.bool)
        eos_mask = torch.zeros(vocab_size, dtype=torch.bool)
        control_mask = torch.zeros(vocab_size, dtype=torch.bool)
        byline_mask = torch.zeros(vocab_size, dtype=torch.bool)
        stem5_id = torch.zeros(vocab_size, dtype=torch.long)
        opener_cls = torch.zeros(vocab_size, dtype=torch.long)

        piece_by_tid: list[str] = [""] * vocab_size
        exempt_set: set[int] = set()
        stem5_by_tid: dict[int, str] = {}
        stem5_to_idx: dict[str, int] = {}
        nom_tids: set[int] = set()

        vocab = tokenizer.get_vocab()
        is_byte_bpe = any(("Ġ" in k or "âĢĶ" in k or "Ċ" in k) for k in vocab)
        for piece, tid in vocab.items():
            if tid < 0 or tid >= vocab_size:
                continue
            raw, is_nl = decode_vocab_piece(piece, is_byte_bpe)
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
                if len(clean) >= 5 and clean not in FUNC_WORDS:
                    st5 = clean[:5]
                    stem5_by_tid[int(tid)] = st5
                    sidx = stem5_to_idx.get(st5)
                    if sidx is None:
                        sidx = len(stem5_to_idx) + 1
                        stem5_to_idx[st5] = sidx
                    stem5_id[tid] = sidx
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
            if raw.strip() in (":", ";"):
                colon_semi[tid] = True
            if "\n" in raw:
                nl_any[tid] = True
            if is_nl:
                non_latin[tid] = True
            if bool(ws[tid].item()) and clean and clean.isalpha() and (
                clean in RLHF_BLOAT_WORDS or (len(clean) >= 9 and LATINATE_NOM_RE.match(clean))
            ):
                nom_bloat[tid] = True
                nom_tids.add(int(tid))
            if bool(ws[tid].item()):
                clean_apos = raw.strip().lower().replace("’", "'")
                if clean_apos in ANTITHESIS_HEDGE_WORDS:
                    anti_hedge[tid] = True
                if clean_apos in ANTITHESIS_SEMI_PIVOTS:
                    anti_semi[tid] = True
                if clean_apos in ANTITHESIS_COMMA_PIVOTS:
                    anti_comma[tid] = True
            if raw.strip() in (";", "—", "–"):
                semi_punct[tid] = True
            if (clean in BYLINE_META_WORDS) or (raw.strip() in BYLINE_META_PUNCT):
                byline_mask[tid] = True

        eos_set = eos_ids or set()
        for eid in eos_set:
            if 0 <= eid < vocab_size:
                eos_mask[eid] = True
        for ctrl_tok in REASONING_CONTROL_TOKENS:
            ctid = vocab.get(ctrl_tok)
            if isinstance(ctid, int) and 0 <= ctid < vocab_size and ctid not in eos_set:
                control_mask[ctid] = True

        self.ws_mask = ws.to(device)
        self.aj_mask = aj.to(device)
        self.ex_mask = ex.to(device)
        self.disc_mask = disc.to(device)
        self.send_mask = send.to(device)
        self.cext_mask = cext.to(device)
        self.emdash_mask = emdash.to(device)
        self.colon_semi_mask = colon_semi.to(device)
        self.lead_sp_mask = lead_sp.to(device)
        self.nl_mask = nl_any.to(device)
        self.non_latin_mask = non_latin.to(device)
        self.nom_mask = nom_bloat.to(device)
        self.anti_hedge_mask = anti_hedge.to(device)
        self.anti_semi_mask = anti_semi.to(device)
        self.anti_comma_mask = anti_comma.to(device)
        self.semi_punct_mask = semi_punct.to(device)
        self.eos_mask = eos_mask.to(device)
        self.control_mask = control_mask.to(device)
        self.byline_mask = byline_mask.to(device)
        self.has_control_ban = bool(torch.any(control_mask).item())
        self.stem5_id = stem5_id.to(device)
        self.opener_cls = opener_cls.to(device)
        self.opener_cls_cpu = opener_cls.tolist()
        self.n_stems = len(stem5_to_idx) + 1
        self.stem5_to_idx = stem5_to_idx
        self.piece_by_tid = piece_by_tid
        self.exempt_set = exempt_set
        self.stem5_by_tid = stem5_by_tid
        self.nom_tids = nom_tids

    def ensure_size(self, n: int) -> None:
        """Pad boolean/index masks when a model's padded lm_head exceeds tokenizer vocab size."""
        if n <= self.vocab_size:
            return
        pad_len = n - self.vocab_size
        dev = self.ws_mask.device
        pad = torch.zeros(pad_len, dtype=torch.bool, device=dev)
        for attr in (
            "ws_mask", "aj_mask", "ex_mask", "disc_mask", "send_mask", "cext_mask",
            "emdash_mask", "colon_semi_mask", "lead_sp_mask", "nl_mask", "non_latin_mask", "nom_mask",
            "anti_hedge_mask", "anti_semi_mask", "anti_comma_mask", "semi_punct_mask", "eos_mask", "control_mask",
            "byline_mask",
        ):
            setattr(self, attr, torch.cat([getattr(self, attr), pad], dim=0))
        pad_i = torch.zeros(pad_len, dtype=torch.long, device=dev)
        self.stem5_id = torch.cat([self.stem5_id, pad_i], dim=0)
        self.opener_cls = torch.cat([self.opener_cls, pad_i], dim=0)
        self.opener_cls_cpu.extend([0] * pad_len)
        self.piece_by_tid.extend([""] * pad_len)
        self.vocab_size = n


def _build_q_basis_torch(
    tokenizer: Any,
    lm_norm: torch.Tensor | None,
    vocab_size: int,
    exempt_set: set[int],
    device: torch.device,
    text: str,
) -> torch.Tensor | None:
    if lm_norm is None or not text:
        return None
    ids = tokenizer.encode(text, add_special_tokens=False)
    uniq, seen = [], set()
    for tid in ids:
        if 0 <= tid < vocab_size and tid not in exempt_set and tid not in seen:
            seen.add(tid)
            uniq.append(tid)
    if not uniq:
        return None
    vecs = lm_norm[torch.tensor(uniq, device=device, dtype=torch.long)].to(torch.float32)
    _, s, vh = torch.linalg.svd(vecs, full_matrices=False)
    keep = s > 1e-3
    if not bool(torch.any(keep).item()):
        return None
    return vh[keep].T.contiguous()


def _build_copy_trigrams_torch(tokenizer: Any, text: str) -> dict[tuple[int, int], set[int]]:
    if not text:
        return {}
    ids = tokenizer.encode(text, add_special_tokens=False)
    out: dict[tuple[int, int], set[int]] = {}
    for i in range(len(ids) - 2):
        out.setdefault((int(ids[i]), int(ids[i + 1])), set()).add(int(ids[i + 2]))
    return out


def _update_antithesis_state(st: dict[str, Any], piece: str) -> None:
    """Track clause negation & punctuation pivots for zero-latency antithesis suppression."""
    if any(ch in piece for ch in (".", "!", "?")) or "\n\n" in piece:
        st["neg_sent_age"] = -1
        st["prev_was_neg"] = False
        st["just_semi_pivot"] = False
        st["just_comma_pivot"] = False
        return
    clean_p = piece.strip().lower().replace("’", "'")
    if st["neg_sent_age"] >= 0 and piece.startswith((" ", "\n")):
        st["neg_sent_age"] += 1
    is_neg = clean_p.endswith("n't") or (
        clean_p in NEGATION_TRIGGERS and (piece.startswith((" ", "\n")) or piece[:1].isupper())
    )
    if is_neg:
        st["neg_sent_age"] = 0
        st["prev_was_neg"] = True
        st["just_semi_pivot"] = False
        st["just_comma_pivot"] = False
    else:
        st["prev_was_neg"] = False
        st["just_semi_pivot"] = any(ch in piece for ch in (";", "—", "–", ":"))
        st["just_comma_pivot"] = piece.rstrip().endswith(",")


def _apply_antithesis_guard_cand_torch(
    cand_vals: torch.Tensor,
    cand_ids: torch.Tensor,
    st: dict[str, Any],
    tbl: _VocabTables,
    strength: float,
) -> torch.Tensor:
    """Apply deterministic pre-Riemann syntax guard strictly on top-k candidate logits (O(k) vs O(V))."""
    if strength <= 0.0:
        return cand_vals
    neg_age = st["neg_sent_age"]
    if st["prev_was_neg"]:
        cand_vals = torch.where(tbl.anti_hedge_mask[cand_ids], cand_vals - 2.0 * strength, cand_vals)
    if 1 <= neg_age <= 22 and st["just_semi_pivot"]:
        cand_vals = torch.where(tbl.anti_semi_mask[cand_ids], cand_vals - 2.6 * strength, cand_vals)
    elif 1 <= neg_age <= 18 and st["just_comma_pivot"]:
        cand_vals = torch.where(tbl.anti_comma_mask[cand_ids], cand_vals - 2.2 * strength, cand_vals)
    elif 1 <= neg_age <= 14:
        cand_vals = torch.where(tbl.semi_punct_mask[cand_ids], cand_vals - 1.1 * strength, cand_vals)
    return cand_vals


def _build_prompt_stem_mask(tbl: _VocabTables, prompt_stems: set[str], device: torch.device) -> torch.Tensor:
    """Boolean tensor [V] marking every vocab token whose 5-char stem appears in `prompt_stems`."""
    m = torch.zeros(tbl.vocab_size, dtype=torch.bool)
    if prompt_stems:
        for tid, st5 in tbl.stem5_by_tid.items():
            if st5 in prompt_stems and 0 <= tid < tbl.vocab_size:
                m[tid] = True
    return m.to(device)


def _ensure_counter_size(st: dict[str, Any], prompt_stem_mask: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    """Pad per-token GPU counter tensors and prompt_stem_mask when a padded lm_head grows past vocab_size."""
    cur = int(st["tok_cnt_64"].numel())
    if n > cur:
        pad_i = torch.zeros(n - cur, dtype=torch.int32, device=device)
        st["tok_cnt_64"] = torch.cat([st["tok_cnt_64"], pad_i], dim=0)
        st["stale_tok_cnt"] = torch.cat([st["stale_tok_cnt"], pad_i], dim=0)
    if n > int(prompt_stem_mask.numel()):
        pad_b = torch.zeros(n - int(prompt_stem_mask.numel()), dtype=torch.bool, device=device)
        prompt_stem_mask = torch.cat([prompt_stem_mask, pad_b], dim=0)
    return prompt_stem_mask


def _update_content_counters_torch(st: dict[str, Any], tbl: _VocabTables, nxt: int) -> None:
    """O(1) sliding-window GPU counter updates for 64-tok local stem/token frequency & [-320,-10] stale echo."""
    rc = st["recent_content"]
    rs = st["recent_stem_ids"]
    rc.append(nxt)
    if 0 <= nxt < int(st["tok_cnt_64"].numel()):
        st["tok_cnt_64"][nxt] += 1
    if len(rc) > 64:
        old_t = rc[-65]
        if 0 <= old_t < int(st["tok_cnt_64"].numel()):
            st["tok_cnt_64"][old_t] -= 1
    if len(rc) > 10:
        ent_t = rc[-11]
        if 0 <= ent_t < int(st["stale_tok_cnt"].numel()):
            st["stale_tok_cnt"][ent_t] += 1
    if len(rc) > 320:
        ex_t = rc[-321]
        if 0 <= ex_t < int(st["stale_tok_cnt"].numel()):
            st["stale_tok_cnt"][ex_t] -= 1

    st5 = tbl.stem5_by_tid.get(int(nxt))
    if st5:
        st["recent_stems"].append(st5)
        sid = tbl.stem5_to_idx.get(st5, 0)
        if sid > 0:
            rs.append(sid)
            st["stem_cnt_64"][sid] += 1
            if len(rs) > 64:
                st["stem_cnt_64"][rs[-65]] -= 1
            if len(rs) > 10:
                st["stale_stem_cnt"][rs[-11]] += 1
            if len(rs) > 320:
                st["stale_stem_cnt"][rs[-321]] -= 1


class GrailLogitsProcessor:
    """Drop-in HuggingFace / PyTorch `LogitsProcessor` for single-stream GRAIL decoding.

    Compatible with `transformers.LogitsProcessor` (callable `(input_ids, scores) -> scores`).
    Pass `do_sample=True, temperature=1.0, top_p=1.0` to `model.generate(...)`.
    """

    def __init__(
        self,
        tokenizer: Any,
        lm_head_weight: torch.Tensor | None = None,
        prompt_text: str = "",
        cfg: GrailConfig | None = None,
        device: torch.device | str | None = None,
        anchor_copy_text: str = "",
        eos_ids: Iterable[int] | None = None,
        vocab_size: int | None = None,
        proj_dim: int | None = None,
        lm_dtype: torch.dtype | None = None,
        compile_kernels: bool = False,
    ):
        self.tok = tokenizer
        self.cfg = cfg or GrailConfig()
        self.device = torch.device(device) if device is not None else (
            lm_head_weight.device if lm_head_weight is not None else torch.device("cpu")
        )
        eff_lm_dtype = lm_dtype
        if eff_lm_dtype is None and proj_dim is not None and self.device.type != "cpu":
            eff_lm_dtype = torch.float16
        if lm_head_weight is not None:
            self.lm_norm: torch.Tensor | None = _normalize_lm_head_torch(
                lm_head_weight, self.device, proj_dim=proj_dim, dtype=eff_lm_dtype
            )
            self.vocab_size = int(self.lm_norm.shape[0])
        else:
            self.lm_norm = None
            self.vocab_size = int(vocab_size) if vocab_size is not None else len(tokenizer.get_vocab())

        resolved_eos = _resolve_eos_ids(tokenizer, eos_ids)
        self.tbl = _VocabTables(tokenizer, self.vocab_size, self.device, eos_ids=resolved_eos)
        self.q_basis = _build_q_basis_torch(
            tokenizer, self.lm_norm, self.vocab_size, self.tbl.exempt_set, self.device, prompt_text
        )
        self.prompt_stems = extract_prompt_stems(prompt_text)
        self.prompt_stem_mask = _build_prompt_stem_mask(self.tbl, self.prompt_stems, self.device)
        p_alphas = [c for c in prompt_text if c.isalpha()]
        self.prompt_is_latin = (not p_alphas) or (sum(1 for c in p_alphas if ord(c) < 0x0250) / len(p_alphas) > 0.85)
        self.idx_6 = torch.arange(6, device=self.device, dtype=torch.long)
        self._neg_inf = torch.tensor(float("-inf"), device=self.device, dtype=torch.float32)
        self._zero = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        self._idx_96 = torch.arange(96, device=self.device, dtype=torch.long)
        self._static_bias = self._make_static_bias()
        self._prestep_fn = _prestep_and_stats_torch
        self._finalize_fn = _finalize_tail_torch
        if compile_kernels and hasattr(torch, "compile"):
            try:
                self._prestep_fn = torch.compile(_prestep_and_stats_torch)
                self._finalize_fn = torch.compile(_finalize_tail_torch)
            except Exception:
                pass
        self.copy_trigrams = _build_copy_trigrams_torch(tokenizer, anchor_copy_text) or None
        self.rng = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self.reset()

    def _make_static_bias(self) -> torch.Tensor:
        bias = torch.zeros(self.tbl.vocab_size, dtype=torch.float32, device=self.device)
        if self.prompt_is_latin:
            bias = torch.where(self.tbl.non_latin_mask, bias - 12.0, bias)
        if self.tbl.has_control_ban:
            bias = torch.where(self.tbl.control_mask, self._neg_inf, bias)
        return bias

    def reset(self) -> None:
        self._prompt_len: int | None = None
        self._last_base_lp: torch.Tensor | None = None
        self.state: dict[str, Any] = {
            "surp_win": [],
            "prev_ends_alpha": False,
            "prev_ends_hyphen": False,
            "prev_alpha_hyphen": False,
            "emdash_cool": 0,
            "colon_semi_cool": 0,
            "in_quotes": False,
            "cur_sent_words": 0,
            "cur_para_words": 0,
            "sent_tok_pos": 0,
            "clause_tok_pos": 0,
            "sent_lens": [],
            "recent_content": [],
            "recent_stems": [],
            "recent_stem_ids": [],
            "tok_cnt_64": torch.zeros(self.tbl.vocab_size, dtype=torch.int32, device=self.device),
            "stem_cnt_64": torch.zeros(self.tbl.n_stems, dtype=torch.int32, device=self.device),
            "stale_tok_cnt": torch.zeros(self.tbl.vocab_size, dtype=torch.int32, device=self.device),
            "stale_stem_cnt": torch.zeros(self.tbl.n_stems, dtype=torch.int32, device=self.device),
            "recent_openers": [],
            "ema_fast": None,
            "ema_slow": None,
            "cur_sent_vec_sum": None,
            "cur_sent_vec_cnt": 0,
            "prev_sent_vec": None,
            "last_two_ids": (),
            "sub_clamps": 0,
            "total_steps": 0,
            "neg_sent_age": -1,
            "prev_was_neg": False,
            "just_semi_pivot": False,
            "just_comma_pivot": False,
        }

    def _ingest_last_token(self, nxt: int) -> None:
        surp = 2.5
        if self._last_base_lp is not None:
            z_prev, lse_prev = self._last_base_lp
            if 0 <= nxt < z_prev.numel():
                surp = float((lse_prev - z_prev[nxt]).item())
        st = self.state
        st["total_steps"] = st.get("total_steps", 0) + 1
        piece = self.tbl.piece_by_tid[nxt] if 0 <= nxt < len(self.tbl.piece_by_tid) else self.tok.decode([nxt])
        st["surp_win"].append(surp)
        if len(st["surp_win"]) > 64:
            st["surp_win"].pop(0)

        if st["sent_tok_pos"] == 0 and (not st["in_quotes"]) and 0 <= nxt < self.tbl.vocab_size:
            oc = self.tbl.opener_cls_cpu[nxt]
            if oc > 0:
                ro = st["recent_openers"]
                ro.append(oc)
                if len(ro) > 8:
                    ro.pop(0)

        st["prev_ends_alpha"] = bool(piece and piece[-1].isalpha())
        st["prev_ends_hyphen"] = bool(piece and piece.endswith(("-", "–", "—")))
        st["prev_alpha_hyphen"] = bool(len(piece) >= 2 and piece[-1] == "-" and piece[-2].isalpha())
        if ("—" in piece) or ("--" in piece):
            st["emdash_cool"] = self.cfg.emdash_cooldown_steps
        elif st["emdash_cool"] > 0:
            st["emdash_cool"] -= 1
        if self.cfg.colon_semi_cooldown_steps > 0:
            if (":" in piece) or (";" in piece):
                st["colon_semi_cool"] = self.cfg.colon_semi_cooldown_steps
            elif st["colon_semi_cool"] > 0:
                st["colon_semi_cool"] -= 1

        if '"' in piece or "“" in piece or "”" in piece:
            if piece.count('"') % 2 == 1:
                st["in_quotes"] = not st["in_quotes"]
            elif "“" in piece and "”" not in piece:
                st["in_quotes"] = True
            elif "”" in piece and "“" not in piece:
                st["in_quotes"] = False

        if piece.startswith((" ", "\n")) or st["cur_sent_words"] == 0:
            if any(ch.isalnum() for ch in piece):
                st["cur_sent_words"] += 1
                st["cur_para_words"] += 1
        st["sent_tok_pos"] += 1
        st["clause_tok_pos"] += 1
        if "\n" in piece:
            st["cur_para_words"] = 0
            st["clause_tok_pos"] = 0
        if any(ch in piece for ch in (",", ";", ":", "—")):
            st["clause_tok_pos"] = 0
        l2 = st["last_two_ids"]
        st["last_two_ids"] = (int(nxt),) if not l2 else (int(l2[-1]), int(nxt))
        _update_antithesis_state(st, piece)
        if any(ch in piece for ch in (".", "!", "?")):
            if st["cur_sent_words"] >= 2:
                st["sent_lens"].append(st["cur_sent_words"])
            if st["cur_sent_vec_sum"] is not None and st["cur_sent_vec_cnt"] >= 2:
                sv = st["cur_sent_vec_sum"] / float(st["cur_sent_vec_cnt"])
                st["prev_sent_vec"] = sv / torch.clamp(torch.norm(sv), min=1e-8)
            st["cur_sent_vec_sum"] = None
            st["cur_sent_vec_cnt"] = 0
            st["cur_sent_words"] = 0
            st["sent_tok_pos"] = 0
            st["clause_tok_pos"] = 0

        if nxt not in self.tbl.exempt_set:
            _update_content_counters_torch(st, self.tbl, nxt)
            if self.lm_norm is not None and 0 <= nxt < self.lm_norm.shape[0]:
                u_new = self.lm_norm[nxt].to(torch.float32)
                st["cur_sent_vec_sum"] = u_new if st["cur_sent_vec_sum"] is None else (st["cur_sent_vec_sum"] + u_new)
                st["cur_sent_vec_cnt"] += 1
                ef, es = st["ema_fast"], st["ema_slow"]
                ef = u_new if ef is None else (0.88 * ef + 0.12 * u_new)
                es = u_new if es is None else (0.992 * es + 0.008 * u_new)
                st["ema_fast"] = ef / torch.clamp(torch.norm(ef), min=1e-8)
                st["ema_slow"] = es / torch.clamp(torch.norm(es), min=1e-8)

    def _transform_1d(self, scores_1d: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        st = self.state
        z = scores_1d.to(device=self.device, dtype=torch.float32)
        if z.numel() > self.tbl.vocab_size:
            self.tbl.ensure_size(int(z.numel()))
            self.vocab_size = self.tbl.vocab_size
            self._static_bias = self._make_static_bias()
        self.prompt_stem_mask = _ensure_counter_size(st, self.prompt_stem_mask, int(z.numel()), self.device)
        lse_base = torch.logsumexp(z, dim=-1)
        self._last_base_lp = (z, lse_base)

        # Single fused static bias pass (replaces z.clone() + control_mask + non_latin_mask passes)
        z_mod = z + self._static_bias[: z.numel()]
        if cfg.min_tokens_before_eos > 0 and st.get("total_steps", 0) < cfg.min_tokens_before_eos:
            z_mod = torch.where(self.tbl.eos_mask[: z.numel()], self._neg_inf, z_mod)
        if self.copy_trigrams and len(st["last_two_ids"]) == 2:
            banned_next = self.copy_trigrams.get(st["last_two_ids"])
            if banned_next:
                for b_id in banned_next:
                    if 0 <= b_id < z_mod.numel() and b_id not in self.tbl.exempt_set:
                        z_mod[b_id] = z_mod[b_id] - 14.0

        k = min(96, int(z_mod.numel()))
        cand_vals, cand_ids, finite_k, p_k, stats_4 = self._prestep_fn(z_mod, self.tbl.ws_mask, k)
        H, V, ws_mass, top1_ws_f = stats_4.tolist()
        top1_is_ws = top1_ws_f > 0.5

        # 1. Word-Boundary vs. Subword-Continuation Tail Split
        if cfg.use_subword_split and (not top1_is_ws) and ws_mass < 0.20:
            st["sub_clamps"] += 1
            top_m = cand_vals[0]
            keep = (z_mod >= (top_m + math.log(cfg.subword_min_p))) & (~self.tbl.nl_mask[: z_mod.numel()])
            keep = torch.where(torch.any(keep), keep, z_mod == top_m)
            out_sub = torch.where(keep, z_mod / cfg.subword_temp, self._neg_inf)
            return out_sub.to(device=scores_1d.device, dtype=scores_1d.dtype)

        # Top-K-First Dynamic Masking: apply all dynamic penalties on the tiny [96] candidate slice (O(k) vs 8x O(V)!)
        if cfg.anti_byline_opener and st.get("total_steps", 0) < 5:
            cand_vals = torch.where(self.tbl.byline_mask[cand_ids], cand_vals - 5.0, cand_vals)
        if (not cfg.allow_poetry) and (
            st["prev_ends_hyphen"] or (cfg.min_para_words > 0 and 0 < st["cur_para_words"] < cfg.min_para_words)
        ):
            cand_vals = torch.where(self.tbl.nl_mask[cand_ids], cand_vals - 10.0, cand_vals)
        if st["prev_alpha_hyphen"]:
            cand_vals = torch.where(self.tbl.lead_sp_mask[cand_ids], cand_vals - 6.0, cand_vals)
        if cfg.use_emdash_cooldown and st["emdash_cool"] > 0:
            cand_vals = torch.where(self.tbl.emdash_mask[cand_ids], cand_vals - 1.8, cand_vals)
        if cfg.colon_semi_cooldown_steps > 0 and st["colon_semi_cool"] > 0 and not st["in_quotes"]:
            cand_vals = torch.where(self.tbl.colon_semi_mask[cand_ids], cand_vals - 1.5, cand_vals)
        if cfg.use_subword_split and st["prev_ends_alpha"] and ws_mass >= 0.45:
            lp_cand_glue = cand_vals - lse_base
            spurious_glue = self.tbl.aj_mask[cand_ids] & (lp_cand_glue < math.log(0.025))
            cand_vals = torch.where(spurious_glue, cand_vals - 8.0, cand_vals)

        # 2. Homeostatic 64-Token Thermostat + Two-Sided Goldilocks Band
        thermo_gain = 1.0
        eff_temp = 1.0
        flat_escape = False
        s_bar = 2.60
        r5_bar = 0.15
        has_win16 = len(st["surp_win"]) >= 16
        if has_win16:
            s_bar = sum(st["surp_win"]) / len(st["surp_win"])
            r5_bar = sum(1 for x in st["surp_win"] if x > 5.0) / len(st["surp_win"])
        if cfg.use_thermostat and len(st["surp_win"]) >= 24:
            if len(st["surp_win"]) >= 48 and (r5_bar < 0.06 or s_bar < 1.75):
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
        at_clause_pivot = (st["sent_tok_pos"] <= 5) or (st["clause_tok_pos"] <= 2)
        if cfg.surprisal_wave > 0.0:
            if at_clause_pivot:
                eff_temp = max(0.84, eff_temp + 0.09 * cfg.surprisal_wave)
            elif not stream_flat:
                eff_temp = max(0.84, eff_temp - 0.04 * cfg.surprisal_wave)
        if cfg.bimodal_spine_cool > 0.0:
            eff_temp = bimodal_spine_temp(eff_temp, cfg.bimodal_spine_cool, H, at_clause_pivot, st["surp_win"])
        allow_cf_xtc = (not cfg.adaptive_cliff_xtc) or stream_flat
        allow_xtc_here = allow_cf_xtc and ((not cfg.clause_phase_split) or at_clause_pivot)

        in_quotes = st["in_quotes"]
        if st["sent_tok_pos"] <= 1 and not in_quotes:
            cand_vals = torch.where(self.tbl.disc_mask[cand_ids], cand_vals - 1.9, cand_vals)
        if cfg.anti_antithesis > 0.0 and not in_quotes:
            cand_vals = _apply_antithesis_guard_cand_torch(cand_vals, cand_ids, st, self.tbl, cfg.anti_antithesis)

        if cfg.use_cadence and (not in_quotes) and st["cur_sent_words"] >= 5:
            recent_lens = st["sent_lens"][-2:]
            csw = st["cur_sent_words"]
            if cfg.hypotactic_cadence and csw <= 15 and ((not recent_lens) or recent_lens[-1] <= 20):
                cand_vals = torch.where(self.tbl.send_mask[cand_ids], cand_vals - 0.80, cand_vals)
                cand_vals = torch.where(self.tbl.cext_mask[cand_ids], cand_vals + 0.30, cand_vals)
            elif len(recent_lens) == 2 and all(l >= 22 for l in recent_lens) and 8 <= csw <= 15:
                cand_vals = torch.where(self.tbl.send_mask[cand_ids], cand_vals + 0.55, cand_vals)
            elif len(recent_lens) == 2 and all(l <= 13 for l in recent_lens) and csw <= 14:
                cand_vals = torch.where(self.tbl.send_mask[cand_ids], cand_vals - 0.50, cand_vals)
                cand_vals = torch.where(self.tbl.cext_mask[cand_ids], cand_vals + 0.25, cand_vals)

        # 3. Self-Adaptive Split-Support Cliff-Flip on top-6 head (branchless on GPU)
        if cfg.use_cliff_flip and allow_cf_xtc and (not in_quotes) and thermo_gain >= 0.5 and k >= 6:
            p0, p1 = p_k[0], p_k[1]
            r12 = p1 / torch.clamp(p0, min=1e-12)
            m5 = torch.sum(p_k[:5])
            t0_ex = self.tbl.ex_mask[cand_ids[0]]
            p0_cap = 0.96 if flat_escape else 0.92
            r12_min = 0.06 if flat_escape else 0.12
            fire = (
                (p0 > 1e-9) & (p1 > 1e-9) & (p0 <= p0_cap) & (~(t0_ex & (p0 > 0.72)))
                & (r12 >= r12_min) & (r12 <= 0.85) & (m5 >= 0.82)
            )
            beta = 0.45 if thermo_gain > 1.1 else 0.52
            above = (p_k[:6] >= (0.10 * p0)) | (self.idx_6 < 2)
            hmask6 = (torch.cumsum((~above).to(torch.int32), dim=0) == 0) & torch.isfinite(cand_vals[:6])
            z6 = cand_vals[:6]
            z_h = torch.where(hmask6, z6, self._neg_inf)
            z_hf = torch.where(hmask6, beta * z6, self._neg_inf)
            sh = torch.logsumexp(z_h, dim=0) - torch.logsumexp(z_hf, dim=0)
            z6_new = torch.where(fire & hmask6, beta * z6 + sh, z6)
            cand_vals = torch.cat([z6_new, cand_vals[6:]], dim=0)

        # 4. Vectorized GPU Split-Scale Stem Anti-Echo + Nullspace-Repel + Anti-Nominalization + Syntax Opener Anti-Echo
        tangent_deltas: list[tuple[torch.Tensor, float, bool]] = []
        ex_cand = self.tbl.ex_mask[cand_ids]
        if cfg.use_stem_anti_echo and (not in_quotes):
            if self.lm_norm is not None:
                valid_emb = cand_ids < self.lm_norm.shape[0]
                safe_cids = torch.where(valid_emb, cand_ids, torch.zeros_like(cand_ids))
                cand_emb = self.lm_norm[safe_cids].to(torch.float32)
                for ema_key, lam_base, tau_c, orth_q in (
                    ("ema_fast", 1.25, 0.38, False),
                    ("ema_slow", 0.95, 0.42, True),
                ):
                    u_cur = st[ema_key]
                    if u_cur is not None:
                        u_rep = (u_cur - (self.q_basis @ (self.q_basis.T @ u_cur))) if (orth_q and self.q_basis is not None) else u_cur
                        un = torch.norm(u_rep)
                        u_unit = torch.where(un > 0.05, u_rep / torch.clamp(un, min=1e-8), torch.zeros_like(u_rep))
                        cos_sim = cand_emb @ u_unit
                        d_ns = -torch.where(
                            ex_cand | (~valid_emb),
                            torch.zeros_like(cos_sim),
                            torch.clamp(cos_sim - tau_c, min=0.0),
                        )
                        tangent_deltas.append((d_ns, lam_base * max(0.5, thermo_gain), False))

            rc = st["recent_content"]
            cand_sids = self.tbl.stem5_id[cand_ids]
            cand_has_stem = cand_sids > 0
            cand_p_stem = self.prompt_stem_mask[cand_ids] if cfg.protect_prompt_stems else None
            if len(rc) > 4:
                tc = st["tok_cnt_64"][cand_ids]
                sc = torch.where(cand_has_stem, st["stem_cnt_64"][cand_sids], torch.zeros_like(tc))
                cv = torch.maximum(tc, sc)
                if cand_p_stem is not None:
                    cv = torch.where(cand_p_stem, torch.clamp(cv - 3, min=0), cv)
                cv = torch.where(ex_cand, torch.zeros_like(cv), cv)
                lf_t = -torch.log1p(cv.to(torch.float32))
                tangent_deltas.append((lf_t, 0.42 * max(0.5, thermo_gain), False))

            if len(rc) > 12:
                st_hit = (st["stale_tok_cnt"][cand_ids] > 0) | (cand_has_stem & (st["stale_stem_cnt"][cand_sids] > 0))
                if cand_p_stem is not None:
                    st_hit = st_hit & (~cand_p_stem)
                st_hit = st_hit & (~ex_cand)
                ep_t = torch.where(st_hit, torch.full_like(cand_vals, -1.0), torch.zeros_like(cand_vals))
                tangent_deltas.append((ep_t, 0.75 * max(0.6, thermo_gain), False))

        if cfg.semantic_velocity and self.lm_norm is not None and (not in_quotes) and st["sent_tok_pos"] <= 6 and st["prev_sent_vec"] is not None:
            psv = st["prev_sent_vec"]
            u_psv = (psv - (self.q_basis @ (self.q_basis.T @ psv))) if self.q_basis is not None else psv
            psv_n = torch.norm(u_psv)
            u_unit = torch.where(psv_n > 0.05, u_psv / torch.clamp(psv_n, min=1e-8), torch.zeros_like(u_psv))
            valid_emb = cand_ids < self.lm_norm.shape[0]
            safe_cids = torch.where(valid_emb, cand_ids, torch.zeros_like(cand_ids))
            cos_psv = self.lm_norm[safe_cids].to(torch.float32) @ u_unit
            d_vel = -torch.where(
                ex_cand | (~valid_emb),
                torch.zeros_like(cos_psv),
                torch.clamp(cos_psv - 0.42, min=0.0),
            )
            tangent_deltas.append((d_vel, 0.90, False))

        if cfg.anti_nominalization > 0.0 and (not in_quotes):
            nom_hit = (
                self.tbl.nom_mask[cand_ids]
                & (p_k >= (0.0005 * p_k[0]))
                & (~self.prompt_stem_mask[cand_ids])
            )
            nom_t = torch.where(nom_hit, torch.full_like(cand_vals, -1.0), torch.zeros_like(cand_vals))
            tangent_deltas.append((nom_t, cfg.anti_nominalization, False))

        if cfg.anti_syntax_echo > 0.0 and (not in_quotes) and st["sent_tok_pos"] <= 1 and st["recent_openers"]:
            op_w = torch.zeros(6, dtype=torch.float32, device=self.device)
            op_cnts: dict[int, int] = {}
            for oc in st["recent_openers"][-5:]:
                op_cnts[oc] = op_cnts.get(oc, 0) + 1
            for oc, cnt in op_cnts.items():
                if 0 < oc < 6:
                    op_w[oc] = -math.log1p(cnt)
            syn_t = op_w[self.tbl.opener_cls[cand_ids]]
            tangent_deltas.append((syn_t, 0.65 * cfg.anti_syntax_echo, False))

        if tangent_deltas:
            cand_vals = riemann_compose_torch(cand_vals, tangent_deltas, kl_budget=cfg.kl_budget)

        # 5. Self-Adaptive / Clause-Phase-Gated PhaVE-XTC (100% vectorized on GPU, zero .tolist())
        xtc_p = 0.32 * thermo_gain if (cfg.use_phave_xtc and allow_xtc_here and thermo_gain >= 0.5) else 0.0
        if xtc_p > 0.0 and (not in_quotes) and V >= 1.35 and H >= 0.90:
            if float(torch.rand(1, generator=self.rng).item()) < min(0.50, xtc_p):
                fin2 = torch.isfinite(cand_vals)
                p2 = torch.where(fin2, torch.exp(cand_vals - torch.logsumexp(cand_vals, dim=-1)), self._zero)
                elig = (p2 >= 0.14) & (~ex_cand)
                n_elig = torch.sum(elig)
                keep_idx = torch.argmin(torch.where(elig, p2, torch.full_like(p2, 2.0)))
                to_drop = elig & (self._idx_96[:k] != keep_idx) & (n_elig >= 2)
                cand_vals = torch.where(to_drop, cand_vals - 6.0, cand_vals)

        # Write modified top-k directly back into FULL UNCLIPPED vocabulary logits (preserves -inf without NaN!)
        out_f = self._finalize_fn(z_mod, cand_ids, cand_vals, cfg.tail_floor_nats, eff_temp, self._neg_inf)
        return out_f.to(device=scores_1d.device, dtype=scores_1d.dtype)

    def reset_turn(self, new_prompt_text: str | None = None) -> None:
        """Reset per-turn sentence/quote/antithesis state while preserving long-horizon anti-echo across chat turns."""
        self._prompt_len = None
        self._last_base_lp = None
        st = self.state
        st["total_steps"] = 0
        st["prev_ends_alpha"] = False
        st["prev_ends_hyphen"] = False
        st["prev_alpha_hyphen"] = False
        st["in_quotes"] = False
        st["cur_sent_words"] = 0
        st["cur_para_words"] = 0
        st["sent_tok_pos"] = 0
        st["clause_tok_pos"] = 0
        st["cur_sent_vec_sum"] = None
        st["cur_sent_vec_cnt"] = 0
        st["last_two_ids"] = ()
        st["neg_sent_age"] = -1
        st["prev_was_neg"] = False
        st["just_semi_pivot"] = False
        st["just_comma_pivot"] = False
        if new_prompt_text:
            self.q_basis = _build_q_basis_torch(
                self.tok, self.lm_norm, self.vocab_size, self.tbl.exempt_set, self.device, new_prompt_text
            )
            self.prompt_stems = extract_prompt_stems(new_prompt_text)
            self.prompt_stem_mask = _build_prompt_stem_mask(self.tbl, self.prompt_stems, self.device)

    def verify_draft_batch(
        self,
        target_logits_seq: torch.Tensor,
        draft_ids: list[int] | torch.Tensor,
        draft_probs_seq: torch.Tensor | None = None,
    ) -> tuple[list[int], int, int]:
        """Exact speculative / MTP verification against GRAIL's stateful target distribution.

        Given `target_logits_seq [K + 1, V]` from one parallel target forward pass and `K` speculative
        `draft_ids` (plus optional `draft_probs_seq [K, V]` from the drafter), performs exact
        Leviathan-et-al. rejection sampling sequentially through GRAIL's stateful logit processor,
        committing accepted tokens and sampling the corrected bonus token on first rejection (or at
        position `K` if all `K` draft tokens are accepted).

        Returns `(accepted_draft_ids, next_token_id, n_accepted)`.
        """
        d_ids = [int(x) for x in (draft_ids.tolist() if isinstance(draft_ids, torch.Tensor) else draft_ids)]
        k_steps = len(d_ids)
        assert target_logits_seq.ndim == 2 and target_logits_seq.shape[0] >= k_steps + 1
        accepted: list[int] = []
        for i in range(k_steps):
            z_grail = self._transform_1d(target_logits_seq[i])
            p_grail = torch.softmax(z_grail.to(torch.float32), dim=-1)
            tid = d_ids[i]
            p_t = float(p_grail[tid].item()) if 0 <= tid < p_grail.numel() else 0.0
            if draft_probs_seq is not None:
                q_dist = draft_probs_seq[i].to(device=p_grail.device, dtype=torch.float32)
                q_t = max(float(q_dist[tid].item()) if 0 <= tid < q_dist.numel() else 0.0, 1e-12)
                accept_prob = min(1.0, p_t / q_t)
            else:
                q_dist = None
                accept_prob = min(1.0, p_t)

            u = float(torch.rand(1, generator=self.rng).item())
            if u < accept_prob:
                accepted.append(tid)
                self._ingest_last_token(tid)
            else:
                # Sample exact residual distribution norm(max(0, p_grail - q_draft))
                if q_dist is not None:
                    res_p = torch.clamp(p_grail - q_dist, min=0.0)
                    rsum = float(torch.sum(res_p).item())
                    res_p = (res_p / rsum) if rsum > 1e-12 else p_grail
                else:
                    res_p = p_grail.clone()
                    if 0 <= tid < res_p.numel():
                        res_p[tid] = 0.0
                    rsum = float(torch.sum(res_p).item())
                    res_p = (res_p / rsum) if rsum > 1e-12 else p_grail
                bonus = int(torch.multinomial(res_p.cpu(), num_samples=1, generator=self.rng).item())
                self._ingest_last_token(bonus)
                return accepted, bonus, len(accepted)

        # All K draft tokens accepted: sample bonus token from position K
        z_last = self._transform_1d(target_logits_seq[k_steps])
        p_last = torch.softmax(z_last.to(torch.float32), dim=-1)
        bonus = int(torch.multinomial(p_last.cpu(), num_samples=1, generator=self.rng).item())
        self._ingest_last_token(bonus)
        return accepted, bonus, len(accepted)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[0] != 1:
            raise ValueError("GrailLogitsProcessor currently supports batch_size=1; instantiate one per stream.")
        if self._prompt_len is None:
            self._prompt_len = int(input_ids.shape[1])
        elif int(input_ids.shape[1]) > self._prompt_len:
            self._ingest_last_token(int(input_ids[0, -1].item()))
        out = scores.clone()
        out[0] = self._transform_1d(scores[0])
        return out


class GrailSCLogitsProcessor:
    """PyTorch processor for JSD-Gated Black-Box RLHF-Subtraction (`GRAIL-SC`).

    Given `(z_pos, z_neg)` (and optional `z_prior`) from two frames of the same model at step t,
    returns modified unclipped logits `z_out` inside an exact Fisher-Rao KL trust region around `z_pos`.

    Call `ingest(token_id)` after each sampled token to enable stateful thermostat, dual-timescale
    nullspace-repel, morphological stem anti-echo, semantic velocity, and em-dash cooldown.
    """

    def __init__(
        self,
        tokenizer: Any,
        lm_head_weight: torch.Tensor | None = None,
        prompt_text: str = "",
        cfg: GrailSCConfig | None = None,
        device: torch.device | str | None = None,
        anchor_copy_text: str = "",
        eos_ids: Iterable[int] | None = None,
        vocab_size: int | None = None,
        proj_dim: int | None = None,
        lm_dtype: torch.dtype | None = None,
        compile_kernels: bool = False,
    ):
        self.tok = tokenizer
        self.cfg = cfg or GrailSCConfig()
        self.device = torch.device(device) if device is not None else (
            lm_head_weight.device if lm_head_weight is not None else torch.device("cpu")
        )
        eff_lm_dtype = lm_dtype
        if eff_lm_dtype is None and proj_dim is not None and self.device.type != "cpu":
            eff_lm_dtype = torch.float16
        if lm_head_weight is not None:
            self.lm_norm: torch.Tensor | None = _normalize_lm_head_torch(
                lm_head_weight, self.device, proj_dim=proj_dim, dtype=eff_lm_dtype
            )
            self.vocab_size = int(self.lm_norm.shape[0])
        else:
            self.lm_norm = None
            self.vocab_size = int(vocab_size) if vocab_size is not None else len(tokenizer.get_vocab())

        resolved_eos = _resolve_eos_ids(tokenizer, eos_ids)
        self.tbl = _VocabTables(tokenizer, self.vocab_size, self.device, eos_ids=resolved_eos)
        self.q_basis = _build_q_basis_torch(
            tokenizer, self.lm_norm, self.vocab_size, self.tbl.exempt_set, self.device, prompt_text
        )
        self.prompt_stems = extract_prompt_stems(prompt_text)
        self.prompt_stem_mask = _build_prompt_stem_mask(self.tbl, self.prompt_stems, self.device)
        p_alphas = [c for c in prompt_text if c.isalpha()]
        self.prompt_is_latin = (not p_alphas) or (sum(1 for c in p_alphas if ord(c) < 0x0250) / len(p_alphas) > 0.85)
        self.idx_6 = torch.arange(6, device=self.device, dtype=torch.long)
        self._neg_inf = torch.tensor(float("-inf"), device=self.device, dtype=torch.float32)
        self._zero = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        self._static_bias = self._make_static_bias()
        self._prestep_fn = _prestep_and_stats_torch
        self._finalize_fn = _finalize_tail_torch
        if compile_kernels and hasattr(torch, "compile"):
            try:
                self._prestep_fn = torch.compile(_prestep_and_stats_torch)
                self._finalize_fn = torch.compile(_finalize_tail_torch)
            except Exception:
                pass
        self.copy_trigrams = _build_copy_trigrams_torch(tokenizer, anchor_copy_text) or None
        self.reset()

    def _make_static_bias(self) -> torch.Tensor:
        bias = torch.zeros(self.tbl.vocab_size, dtype=torch.float32, device=self.device)
        if self.prompt_is_latin:
            bias = torch.where(self.tbl.non_latin_mask, bias - 12.0, bias)
        if self.tbl.has_control_ban:
            bias = torch.where(self.tbl.control_mask, self._neg_inf, bias)
        return bias

    def reset(self) -> None:
        self._last_pos_lp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.state: dict[str, Any] = {
            "surp_win": [],
            "prev_ends_alpha": False,
            "prev_ends_hyphen": False,
            "prev_alpha_hyphen": False,
            "emdash_cool": 0,
            "colon_semi_cool": 0,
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
            "recent_stem_ids": [],
            "tok_cnt_64": torch.zeros(self.tbl.vocab_size, dtype=torch.int32, device=self.device),
            "stem_cnt_64": torch.zeros(self.tbl.n_stems, dtype=torch.int32, device=self.device),
            "stale_tok_cnt": torch.zeros(self.tbl.vocab_size, dtype=torch.int32, device=self.device),
            "stale_stem_cnt": torch.zeros(self.tbl.n_stems, dtype=torch.int32, device=self.device),
            "recent_openers": [],
            "ema_fast": None,
            "ema_slow": None,
            "cur_sent_vec_sum": None,
            "cur_sent_vec_cnt": 0,
            "prev_sent_vec": None,
            "sub_clamps": 0,
            "total_steps": 0,
            "neg_sent_age": -1,
            "prev_was_neg": False,
            "just_semi_pivot": False,
            "just_comma_pivot": False,
        }

    def reset_turn(self, new_prompt_text: str | None = None) -> None:
        """Reset per-turn sentence/quote/antithesis state while preserving long-horizon anti-echo across chat turns."""
        self._last_pos_lp = None
        st = self.state
        st["total_steps"] = 0
        st["prev_ends_alpha"] = False
        st["prev_ends_hyphen"] = False
        st["prev_alpha_hyphen"] = False
        st["just_ended_sent"] = False
        st["in_quotes"] = False
        st["cur_sent_words"] = 0
        st["cur_para_words"] = 0
        st["sent_tok_pos"] = 0
        st["clause_tok_pos"] = 0
        st["cur_sent_vec_sum"] = None
        st["cur_sent_vec_cnt"] = 0
        st["last_two_ids"] = ()
        st["neg_sent_age"] = -1
        st["prev_was_neg"] = False
        st["just_semi_pivot"] = False
        st["just_comma_pivot"] = False
        if new_prompt_text:
            self.q_basis = _build_q_basis_torch(
                self.tok, self.lm_norm, self.vocab_size, self.tbl.exempt_set, self.device, new_prompt_text
            )
            self.prompt_stems = extract_prompt_stems(new_prompt_text)
            self.prompt_stem_mask = _build_prompt_stem_mask(self.tbl, self.prompt_stems, self.device)

    def ingest(self, nxt: int) -> None:
        """Update rolling thermostat, anti-echo, and cadence state after sampling `nxt`."""
        surp = 2.5
        if self._last_pos_lp is not None:
            zp_prev, lsep_prev, cids_prev, craw_prev = self._last_pos_lp
            if 0 <= nxt < zp_prev.numel():
                hits = torch.nonzero(cids_prev == nxt, as_tuple=False)
                if hits.numel() > 0:
                    surp = float((lsep_prev - craw_prev[hits[0, 0]]).item())
                else:
                    surp = float((lsep_prev - zp_prev[nxt]).item())
        st = self.state
        st["total_steps"] = st.get("total_steps", 0) + 1
        piece = self.tbl.piece_by_tid[nxt] if 0 <= nxt < len(self.tbl.piece_by_tid) else self.tok.decode([nxt])
        st["surp_win"].append(surp)
        if len(st["surp_win"]) > 64:
            st["surp_win"].pop(0)

        if st["sent_tok_pos"] == 0 and (not st["in_quotes"]) and 0 <= nxt < self.tbl.vocab_size:
            oc = self.tbl.opener_cls_cpu[nxt]
            if oc > 0:
                ro = st["recent_openers"]
                ro.append(oc)
                if len(ro) > 8:
                    ro.pop(0)

        st["prev_ends_alpha"] = bool(piece and piece[-1].isalpha())
        st["prev_ends_hyphen"] = bool(piece and piece.endswith(("-", "–", "—")))
        st["prev_alpha_hyphen"] = bool(len(piece) >= 2 and piece[-1] == "-" and piece[-2].isalpha())
        if ("—" in piece) or ("--" in piece):
            st["emdash_cool"] = self.cfg.emdash_cooldown_steps
        elif st["emdash_cool"] > 0:
            st["emdash_cool"] -= 1
        if self.cfg.colon_semi_cooldown_steps > 0:
            if (":" in piece) or (";" in piece):
                st["colon_semi_cool"] = self.cfg.colon_semi_cooldown_steps
            elif st["colon_semi_cool"] > 0:
                st["colon_semi_cool"] -= 1

        if '"' in piece or "“" in piece or "”" in piece:
            if piece.count('"') % 2 == 1:
                st["in_quotes"] = not st["in_quotes"]
            elif "“" in piece and "”" not in piece:
                st["in_quotes"] = True
            elif "”" in piece and "“" not in piece:
                st["in_quotes"] = False

        if piece.startswith((" ", "\n")) or st["cur_sent_words"] == 0:
            if any(ch.isalnum() for ch in piece):
                st["cur_sent_words"] += 1
                st["cur_para_words"] += 1
        st["sent_tok_pos"] += 1
        st["clause_tok_pos"] += 1
        if "\n" in piece:
            st["cur_para_words"] = 0
            st["clause_tok_pos"] = 0
        if any(ch in piece for ch in (",", ";", ":", "—")):
            st["clause_tok_pos"] = 0
        st["just_ended_sent"] = False
        l2 = st["last_two_ids"]
        st["last_two_ids"] = (int(nxt),) if not l2 else (int(l2[-1]), int(nxt))
        _update_antithesis_state(st, piece)
        if any(ch in piece for ch in (".", "!", "?")):
            if st["cur_sent_words"] >= 2:
                st["sent_lens"].append(st["cur_sent_words"])
            if st["cur_sent_vec_sum"] is not None and st["cur_sent_vec_cnt"] >= 2:
                sv = st["cur_sent_vec_sum"] / float(st["cur_sent_vec_cnt"])
                st["prev_sent_vec"] = sv / torch.clamp(torch.norm(sv), min=1e-8)
            st["cur_sent_vec_sum"] = None
            st["cur_sent_vec_cnt"] = 0
            st["cur_sent_words"] = 0
            st["sent_tok_pos"] = 0
            st["clause_tok_pos"] = 0
            st["just_ended_sent"] = True

        if nxt not in self.tbl.exempt_set:
            _update_content_counters_torch(st, self.tbl, nxt)
            if self.lm_norm is not None and 0 <= nxt < self.lm_norm.shape[0]:
                u_new = self.lm_norm[nxt].to(torch.float32)
                st["cur_sent_vec_sum"] = u_new if st["cur_sent_vec_sum"] is None else (st["cur_sent_vec_sum"] + u_new)
                st["cur_sent_vec_cnt"] += 1
                ef, es = st["ema_fast"], st["ema_slow"]
                ef = u_new if ef is None else (0.88 * ef + 0.12 * u_new)
                es = u_new if es is None else (0.992 * es + 0.008 * u_new)
                st["ema_fast"] = ef / torch.clamp(torch.norm(ef), min=1e-8)
                st["ema_slow"] = es / torch.clamp(torch.norm(es), min=1e-8)

    def step_logits(
        self,
        z_pos: torch.Tensor,
        z_neg: torch.Tensor,
        z_prior: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Compute JSD-gated RLHF-subtracted logits and return `(z_out, jsd_gate)`."""
        cfg = self.cfg
        st = self.state
        zp = z_pos.to(device=self.device, dtype=torch.float32)
        zn = z_neg.to(device=self.device, dtype=torch.float32)
        zpr = z_prior.to(device=self.device, dtype=torch.float32) if z_prior is not None else zp

        n_tok = zp.numel()
        if n_tok > self.tbl.vocab_size:
            self.tbl.ensure_size(int(n_tok))
            self.vocab_size = self.tbl.vocab_size
            self._static_bias = self._make_static_bias()
        self.prompt_stem_mask = _ensure_counter_size(st, self.prompt_stem_mask, int(n_tok), self.device)

        sb = self._static_bias[:n_tok]
        zp = zp + sb
        zn = zn + sb
        zpr = (zpr + sb) if z_prior is not None else zp

        lse_p = torch.logsumexp(zp, dim=-1)
        lse_n = torch.logsumexp(zn, dim=-1)
        lse_pr = torch.logsumexp(zpr, dim=-1) if z_prior is not None else lse_p

        if cfg.min_tokens_before_eos > 0 and st.get("total_steps", 0) < cfg.min_tokens_before_eos:
            zp = torch.where(self.tbl.eos_mask[:n_tok], self._neg_inf, zp)

        k = min(96, int(n_tok))
        cand_raw_pos, cand_ids, finite_k, p_k, stats_4 = self._prestep_fn(zp, self.tbl.ws_mask, k)
        # Cache pre-mutation cand_raw_pos alongside zp so in-place scatter into z_mod never corrupts ingest() surprisal
        self._last_pos_lp = (zp, lse_p, cand_ids, cand_raw_pos)
        cand_neg = zn[cand_ids]
        cand_prior = zpr[cand_ids] if z_prior is not None else cand_raw_pos
        H_pos, _, ws_mass, top1_ws_f = stats_4.tolist()
        top1_is_ws = top1_ws_f > 0.5

        if (not top1_is_ws) and ws_mass < 0.20:
            st["sub_clamps"] += 1
            top_m = cand_raw_pos[0]
            keep = (zp >= (top_m + math.log(0.02))) & (~self.tbl.nl_mask[:n_tok])
            keep = torch.where(torch.any(keep), keep, zp == top_m)
            out_sub = torch.where(keep, zp / 0.72, self._neg_inf)
            return out_sub.to(device=z_pos.device, dtype=z_pos.dtype), 0.0

        # Top-K-First Dynamic Masking for GRAIL-SC (O(k) on [96] instead of 8x O(V) full-vocab sweeps!)
        z_mod = zp
        cand_pos = cand_raw_pos
        if cfg.anti_byline_opener and st.get("total_steps", 0) < 5:
            cand_pos = torch.where(self.tbl.byline_mask[cand_ids], cand_pos - 5.0, cand_pos)
        if (not cfg.allow_poetry) and (
            st["prev_ends_hyphen"]
            or (0 < st["cur_sent_words"] < 6 and not st["just_ended_sent"])
            or (cfg.min_para_words > 0 and 0 < st["cur_para_words"] < cfg.min_para_words)
        ):
            cand_pos = torch.where(self.tbl.nl_mask[cand_ids], cand_pos - 10.0, cand_pos)
        if st["prev_alpha_hyphen"]:
            cand_pos = torch.where(self.tbl.lead_sp_mask[cand_ids], cand_pos - 6.0, cand_pos)
        if st["prev_ends_alpha"] and ws_mass >= 0.45:
            lp_cand_glue = cand_pos - lse_p
            spurious_glue = self.tbl.aj_mask[cand_ids] & (lp_cand_glue < math.log(0.025))
            cand_pos = torch.where(spurious_glue, cand_pos - 8.0, cand_pos)

        # Two-Sided Goldilocks Surprisal Thermostat
        thermo_gain = 1.0
        eff_temp = 1.0
        flat_escape = False
        if len(st["surp_win"]) >= 16:
            s_bar = sum(st["surp_win"]) / len(st["surp_win"])
            r5_bar = sum(1 for x in st["surp_win"] if x > 5.0) / len(st["surp_win"])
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

        in_quotes = st["in_quotes"]
        if st["sent_tok_pos"] <= 1 and not in_quotes:
            cand_pos = torch.where(self.tbl.disc_mask[cand_ids], cand_pos - 1.9, cand_pos)
        if cfg.anti_antithesis > 0.0 and not in_quotes:
            cand_pos = _apply_antithesis_guard_cand_torch(cand_pos, cand_ids, st, self.tbl, cfg.anti_antithesis)
        if st["emdash_cool"] > 0:
            cand_pos = torch.where(self.tbl.emdash_mask[cand_ids], cand_pos - 1.8, cand_pos)
        if cfg.colon_semi_cooldown_steps > 0 and st["colon_semi_cool"] > 0 and not in_quotes:
            cand_pos = torch.where(self.tbl.colon_semi_mask[cand_ids], cand_pos - 1.5, cand_pos)
        if self.copy_trigrams and len(st["last_two_ids"]) == 2:
            banned_next = self.copy_trigrams.get(st["last_two_ids"])
            if banned_next:
                for b_id in banned_next:
                    if 0 <= b_id < n_tok:
                        cand_pos = torch.where(cand_ids == b_id, cand_pos - 12.0, cand_pos)
        if cfg.hypotactic_cadence and (not in_quotes) and st["cur_sent_words"] >= 5:
            recent_lens = st["sent_lens"][-2:]
            csw = st["cur_sent_words"]
            if csw <= 15 and ((not recent_lens) or recent_lens[-1] <= 20):
                cand_pos = torch.where(self.tbl.send_mask[cand_ids], cand_pos - 0.80, cand_pos)
                cand_pos = torch.where(self.tbl.cext_mask[cand_ids], cand_pos + 0.30, cand_pos)

        if cfg.use_cliff_flip and (not in_quotes) and thermo_gain >= 0.6 and k >= 6:
            p0, p1 = p_k[0], p_k[1]
            r12 = p1 / torch.clamp(p0, min=1e-12)
            m5 = torch.sum(p_k[:5])
            t0_ex = self.tbl.ex_mask[cand_ids[0]]
            p0_cap = 0.96 if flat_escape else 0.92
            r12_min = 0.06 if flat_escape else 0.12
            fire = (
                (p0 > 1e-9) & (p1 > 1e-9) & (p0 <= p0_cap) & (~(t0_ex & (p0 > 0.72)))
                & (r12 >= r12_min) & (r12 <= 0.85) & (m5 >= 0.82)
            )
            beta = 0.45 if thermo_gain > 1.1 else 0.55
            above = (p_k[:6] >= (0.10 * p0)) | (self.idx_6 < 2)
            hmask6 = (torch.cumsum((~above).to(torch.int32), dim=0) == 0) & torch.isfinite(cand_pos[:6])
            z6 = cand_pos[:6]
            z_h = torch.where(hmask6, z6, self._neg_inf)
            z_hf = torch.where(hmask6, beta * z6, self._neg_inf)
            sh = torch.logsumexp(z_h, dim=0) - torch.logsumexp(z_hf, dim=0)
            z6_new = torch.where(fire & hmask6, beta * z6 + sh, z6)
            cand_pos = torch.cat([z6_new, cand_pos[6:]], dim=0)

        tangent_deltas: list[tuple[torch.Tensor, float, bool]] = []
        jsd_gate = 0.0
        at_clause_pivot = (st["sent_tok_pos"] <= 5) or (st["clause_tok_pos"] <= 2)
        stream_flat_sc = len(st["surp_win"]) >= 16 and ((sum(st["surp_win"]) / len(st["surp_win"])) < 2.25)
        if cfg.surprisal_wave > 0.0:
            if at_clause_pivot:
                eff_temp = max(0.84, eff_temp + 0.09 * cfg.surprisal_wave)
            elif not stream_flat_sc:
                eff_temp = max(0.84, eff_temp - 0.04 * cfg.surprisal_wave)
        if cfg.bimodal_spine_cool > 0.0:
            eff_temp = bimodal_spine_temp(eff_temp, cfg.bimodal_spine_cool, H_pos, at_clause_pivot, st["surp_win"])
        phase_mult = (1.30 if at_clause_pivot else 0.82) if cfg.clause_phase_split else 1.0
        ex_cand = self.tbl.ex_mask[cand_ids]

        if (not in_quotes) and cfg.alpha > 0.0:
            lp_cand = cand_raw_pos - lse_p
            lpr_cand = (cand_prior - lse_pr) if z_prior is not None else lp_cand
            ln_cand = cand_neg - lse_n
            p_abs = torch.where(finite_k, torch.exp(lp_cand), self._zero)
            if cfg.probe_temp > 1.0:
                t_pr = cfg.probe_temp if H_pos < 0.95 else 1.0
                pr_fin = torch.isfinite(lpr_cand)
                ln_fin = torch.isfinite(ln_cand)
                pr_s = lpr_cand / t_pr
                ln_s = ln_cand / t_pr
                pr_abs = torch.where(pr_fin, torch.exp(pr_s - torch.logsumexp(pr_s, dim=-1)), self._zero)
                q_abs = torch.where(ln_fin, torch.exp(ln_s - torch.logsumexp(ln_s, dim=-1)), self._zero)
            else:
                pr_abs = torch.where(torch.isfinite(lpr_cand), torch.exp(lpr_cand), self._zero) if z_prior is not None else p_abs
                q_abs = torch.where(torch.isfinite(ln_cand), torch.exp(ln_cand), self._zero)
            p_n = pr_abs / torch.clamp(torch.sum(pr_abs), min=1e-12)
            q_n = q_abs / torch.clamp(torch.sum(q_abs), min=1e-12)
            m_n = 0.5 * (p_n + q_n)
            jsd = float((
                0.5 * torch.sum(p_n * torch.log(torch.clamp(p_n, min=1e-12) / torch.clamp(m_n, min=1e-12)))
                + 0.5 * torch.sum(q_n * torch.log(torch.clamp(q_n, min=1e-12) / torch.clamp(m_n, min=1e-12)))
            ).item())
            jsd_gate = min(1.0, max(0.0, jsd / max(cfg.jsd_tau, 1e-4)))
            active = (
                (p_abs >= (0.0005 * p_abs[0]))
                & (~(ex_cand & (p_abs > 0.75)))
                & (~self.tbl.eos_mask[cand_ids])
                & torch.isfinite(lpr_cand)
                & torch.isfinite(ln_cand)
            )
            safe_llr = torch.where(active, lpr_cand - ln_cand, self._zero)
            d_rlhf = torch.clamp(safe_llr, -cfg.delta_clip, cfg.delta_clip)
            if cfg.boost_min_p > 0.0:
                plaus_boost = p_abs >= (cfg.boost_min_p * p_abs[0])
                d_rlhf = torch.where((d_rlhf > 0.0) & (~plaus_boost), self._zero, d_rlhf)
            open_boost = (
                cfg.opening_alpha_boost * max(0.0, 1.0 - st.get("total_steps", 0) / max(cfg.opening_alpha_steps, 1))
                if cfg.opening_alpha_boost > 0.0
                else 0.0
            )
            eff_alpha = (cfg.alpha + open_boost) * thermo_gain * jsd_gate * phase_mult
            if eff_alpha > 1e-4:
                tangent_deltas.append((d_rlhf, eff_alpha, False))

        if cfg.use_nullspace_repel and (not in_quotes):
            if self.lm_norm is not None:
                valid_emb = cand_ids < self.lm_norm.shape[0]
                safe_cids = torch.where(valid_emb, cand_ids, torch.zeros_like(cand_ids))
                cand_emb = self.lm_norm[safe_cids].to(torch.float32)
                for ema_key, lam_base, tau_c, orth_q in (
                    ("ema_fast", cfg.ns_fast_lam, 0.39, False),
                    ("ema_slow", cfg.ns_slow_lam, 0.43, True),
                ):
                    u_cur = st[ema_key]
                    if u_cur is not None:
                        u_rep = (u_cur - (self.q_basis @ (self.q_basis.T @ u_cur))) if (orth_q and self.q_basis is not None) else u_cur
                        un = torch.norm(u_rep)
                        u_unit = torch.where(un > 0.05, u_rep / torch.clamp(un, min=1e-8), torch.zeros_like(u_rep))
                        cos_sim = cand_emb @ u_unit
                        d_ns = -torch.where(
                            ex_cand | (~valid_emb),
                            torch.zeros_like(cos_sim),
                            torch.clamp(cos_sim - tau_c, min=0.0),
                        )
                        tangent_deltas.append((d_ns, lam_base * max(0.5, thermo_gain), False))

            rc = st["recent_content"]
            cand_sids = self.tbl.stem5_id[cand_ids]
            cand_has_stem = cand_sids > 0
            cand_p_stem = self.prompt_stem_mask[cand_ids] if cfg.protect_prompt_stems else None
            if len(rc) > 4 and cfg.local_freq_lam > 0.0:
                tc = st["tok_cnt_64"][cand_ids]
                sc = torch.where(cand_has_stem, st["stem_cnt_64"][cand_sids], torch.zeros_like(tc))
                cv = torch.maximum(tc, sc)
                if cand_p_stem is not None:
                    cv = torch.where(cand_p_stem, torch.clamp(cv - 3, min=0), cv)
                cv = torch.where(ex_cand, torch.zeros_like(cv), cv)
                lf_t = -torch.log1p(cv.to(torch.float32))
                tangent_deltas.append((lf_t, cfg.local_freq_lam * max(0.5, thermo_gain), False))

            if len(rc) > 12 and cfg.stale_echo_lam > 0.0:
                st_hit = (st["stale_tok_cnt"][cand_ids] > 0) | (cand_has_stem & (st["stale_stem_cnt"][cand_sids] > 0))
                if cand_p_stem is not None:
                    st_hit = st_hit & (~cand_p_stem)
                st_hit = st_hit & (~ex_cand)
                ep_t = torch.where(st_hit, torch.full_like(cand_pos, -1.0), torch.zeros_like(cand_pos))
                tangent_deltas.append((ep_t, cfg.stale_echo_lam * max(0.6, thermo_gain), False))

        if cfg.semantic_velocity and self.lm_norm is not None and (not in_quotes) and st["sent_tok_pos"] <= 6 and st["prev_sent_vec"] is not None:
            psv = st["prev_sent_vec"]
            u_psv = (psv - (self.q_basis @ (self.q_basis.T @ psv))) if self.q_basis is not None else psv
            psv_n = torch.norm(u_psv)
            u_unit = torch.where(psv_n > 0.05, u_psv / torch.clamp(psv_n, min=1e-8), torch.zeros_like(u_psv))
            valid_emb = cand_ids < self.lm_norm.shape[0]
            safe_cids = torch.where(valid_emb, cand_ids, torch.zeros_like(cand_ids))
            cos_psv = self.lm_norm[safe_cids].to(torch.float32) @ u_unit
            d_vel = -torch.where(
                ex_cand | (~valid_emb),
                torch.zeros_like(cos_psv),
                torch.clamp(cos_psv - 0.42, min=0.0),
            )
            tangent_deltas.append((d_vel, 0.90, False))

        if cfg.anti_nominalization > 0.0 and (not in_quotes):
            p_cand_nom = torch.where(finite_k, torch.exp(cand_raw_pos - lse_p), self._zero)
            nom_hit = (
                self.tbl.nom_mask[cand_ids]
                & (p_cand_nom >= (0.0005 * p_cand_nom[0]))
                & (~self.prompt_stem_mask[cand_ids])
            )
            nom_t = torch.where(nom_hit, torch.full_like(cand_pos, -1.0), torch.zeros_like(cand_pos))
            tangent_deltas.append((nom_t, cfg.anti_nominalization, False))

        if cfg.anti_syntax_echo > 0.0 and (not in_quotes) and st["sent_tok_pos"] <= 1 and st["recent_openers"]:
            op_w = torch.zeros(6, dtype=torch.float32, device=self.device)
            op_cnts: dict[int, int] = {}
            for oc in st["recent_openers"][-5:]:
                op_cnts[oc] = op_cnts.get(oc, 0) + 1
            for oc, cnt in op_cnts.items():
                if 0 < oc < 6:
                    op_w[oc] = -math.log1p(cnt)
            syn_t = op_w[self.tbl.opener_cls[cand_ids]]
            tangent_deltas.append((syn_t, 0.65 * cfg.anti_syntax_echo, False))

        cand_vals = riemann_compose_torch(cand_pos, tangent_deltas, kl_budget=cfg.kl_budget) if tangent_deltas else cand_pos
        out_f = self._finalize_fn(z_mod, cand_ids, cand_vals, cfg.tail_floor_nats, eff_temp, self._neg_inf)
        return out_f.to(device=z_pos.device, dtype=z_pos.dtype), jsd_gate


def generate_sc(
    model: Any,
    tokenizer: Any,
    pos_ids: list[int],
    neg_ids: list[int],
    prompt_text: str,
    cfg: GrailSCConfig | None = None,
    max_new_tokens: int = 380,
    proj_dim: int = 128,
    seed: int | None = None,
    eos_ids: Iterable[int] | None = None,
    anchor_copy_text: str = "",
) -> dict[str, Any]:
    """One-line batched B=2 dual-stream GRAIL-SC generator for any PyTorch / HuggingFace CausalLM.

    Runs `(pos_ids, neg_ids)` in a single batched `B=2` forward pass using left-padded
    `attention_mask` + `past_key_values` (works on CPU, CUDA, and Apple MPS across Llama,
    Qwen, Gemma, Mistral, SmolLM, DeepSeek, and GPT-2).
    """
    import inspect

    cfg = cfg or GrailSCConfig.stock_technical()
    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)

    stop_ids = _resolve_eos_ids(tokenizer, eos_ids)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for s_tok in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<turn|>", "<|eot_id|>"):
        tid = vocab.get(s_tok) if vocab else (
            tokenizer.convert_tokens_to_ids(s_tok) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        )
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            stop_ids.add(tid)

    out_emb = model.get_output_embeddings()
    lm_weight = out_emb.weight if out_emb is not None else None
    sc = GrailSCLogitsProcessor(
        tokenizer=tokenizer,
        lm_head_weight=lm_weight,
        prompt_text=prompt_text,
        cfg=cfg,
        eos_ids=stop_ids,
        anchor_copy_text=anchor_copy_text,
        device=device,
        proj_dim=proj_dim,
    )

    rng = torch.Generator(device="cpu")
    if seed is not None:
        rng.manual_seed(int(seed))
    else:
        rng.seed()

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_id, int) or pad_id < 0:
        eos_fallback = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_fallback, (list, tuple)) and eos_fallback:
            eos_fallback = eos_fallback[0]
        pad_id = int(eos_fallback) if isinstance(eos_fallback, int) and eos_fallback >= 0 else 0

    lp, ln = len(pos_ids), len(neg_ids)
    l_max = max(lp, ln)
    p_pad = [pad_id] * (l_max - lp) + list(pos_ids)
    n_pad = [pad_id] * (l_max - ln) + list(neg_ids)
    m_pos = [0] * (l_max - lp) + [1] * lp
    m_neg = [0] * (l_max - ln) + [1] * ln

    batch_ids = torch.tensor([p_pad, n_pad], dtype=torch.long, device=device)
    attn_mask = torch.tensor([m_pos, m_neg], dtype=torch.long, device=device)
    ones_2x1 = torch.ones((2, 1), dtype=torch.long, device=device)

    fwd_params = inspect.signature(model.forward).parameters
    accepts_pos_ids = "position_ids" in fwd_params

    out_ids: list[int] = []
    surprisals: list[float] = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        prefill_kw: dict[str, Any] = {
            "input_ids": batch_ids,
            "attention_mask": attn_mask,
            "use_cache": True,
        }
        if accepts_pos_ids:
            prefill_kw["position_ids"] = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
        res = model(**prefill_kw)
        past = res.past_key_values
        zp = res.logits[0, -1]
        zn = res.logits[1, -1]

        for _ in range(int(max_new_tokens)):
            z_out, _ = sc.step_logits(zp, zn)
            probs = torch.softmax(z_out.to(torch.float32), dim=-1)
            nxt = int(torch.multinomial(probs.cpu(), num_samples=1, generator=rng).item())
            if nxt in stop_ids and len(out_ids) >= cfg.min_tokens_before_eos:
                break
            sc.ingest(nxt)
            out_ids.append(nxt)
            if sc.state["surp_win"]:
                surprisals.append(float(sc.state["surp_win"][-1]))

            step_ids = torch.tensor([[nxt], [nxt]], dtype=torch.long, device=device)
            attn_mask = torch.cat([attn_mask, ones_2x1], dim=1)
            step_kw: dict[str, Any] = {
                "input_ids": step_ids,
                "attention_mask": attn_mask,
                "past_key_values": past,
                "use_cache": True,
            }
            if accepts_pos_ids:
                step_kw["position_ids"] = attn_mask.sum(dim=-1, keepdim=True) - 1
            res = model(**step_kw)
            past = res.past_key_values
            zp = res.logits[0, -1]
            zn = res.logits[1, -1]

    dt = time.perf_counter() - t0
    try:
        txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    except TypeError:
        txt = tokenizer.decode(out_ids).strip()
    rare5 = (100.0 * sum(1 for s in surprisals if s > 5.0) / len(surprisals)) if surprisals else 0.0
    return {
        "text": txt,
        "token_ids": out_ids,
        "words": len(txt.split()),
        "tok_s": round(len(out_ids) / max(dt, 1e-6), 1),
        "rare5_pct": round(rare5, 1),
        "echo": self_echo_score(txt),
        "stem_echo": stem_echo_score(txt),
        "sub_clamps": sc.state["sub_clamps"],
    }


def generate_draft_sc(
    model_pos: Any,
    tok_pos: Any,
    pos_ids: list[int],
    model_neg: Any,
    tok_neg: Any,
    neg_ids: list[int],
    prompt_text: str,
    cfg: GrailSCConfig | None = None,
    max_new_tokens: int = 380,
    proj_dim: int = 128,
    seed: int | None = None,
    eos_ids: Iterable[int] | None = None,
    anchor_copy_text: str = "",
    sparse_draft: bool = True,
    max_skip_chunk: int = 2,
) -> dict[str, Any]:
    """Cross-size / cross-tokenizer zero-sync Sparse Draft-Contrast for PyTorch / HuggingFace.

    Runs `model_pos` at native `B = 1` speed while contrasting against a smaller instruct draft
    model `model_neg` (`log P_large_doc - alpha * log P_small_chat`). Automatically aligns shared
    vocabulary pieces when `tok_pos` and `tok_neg` differ and skips `model_neg` after non-exempt
    content tokens (flushing skipped tokens in one parallel forward pass at the next word/clause
    trigger, ~35% fewer draft passes with zero extra device syncs).
    """
    cfg = cfg or GrailSCConfig.stock_technical()

    def _model_dev(m: Any) -> torch.device:
        d = getattr(m, "device", None)
        if d is not None:
            return torch.device(d)
        try:
            return torch.device(next(m.parameters()).device)
        except StopIteration:
            return torch.device("cpu")

    dev_p = _model_dev(model_pos)
    dev_n = _model_dev(model_neg)

    stop_ids = _resolve_eos_ids(tok_pos, eos_ids)
    unk_id = getattr(tok_pos, "unk_token_id", None)
    vp_dict = tok_pos.get_vocab()
    vn_dict = tok_neg.get_vocab()
    for s_tok in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<turn|>", "<|eot_id|>"):
        tid = vp_dict.get(s_tok)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            stop_ids.add(tid)

    out_emb = model_pos.get_output_embeddings()
    lm_weight = out_emb.weight if out_emb is not None else None
    sc = GrailSCLogitsProcessor(
        tokenizer=tok_pos,
        lm_head_weight=lm_weight,
        prompt_text=prompt_text,
        cfg=cfg,
        eos_ids=stop_ids,
        anchor_copy_text=anchor_copy_text,
        device=dev_p,
        proj_dim=proj_dim,
    )

    rng = torch.Generator(device="cpu")
    if seed is not None:
        rng.manual_seed(int(seed))
    else:
        rng.seed()

    ex_pos_cpu = sc.tbl.ex_mask.detach().cpu().tolist()
    ws_pos_cpu = sc.tbl.ws_mask.detach().cpu().tolist()

    out_ids: list[int] = []
    surprisals: list[float] = []
    draft_calls = 0
    draft_skips = 0
    t0 = time.perf_counter()

    with torch.inference_mode():
        res_p = model_pos(input_ids=torch.tensor([pos_ids], dtype=torch.long, device=dev_p), use_cache=True)
        res_n = model_neg(input_ids=torch.tensor([neg_ids], dtype=torch.long, device=dev_n), use_cache=True)
        past_p = res_p.past_key_values
        past_n = res_n.past_key_values
        zp = res_p.logits[0, -1].to(dtype=torch.float32)
        zn_raw = res_n.logits[0, -1].to(device=dev_p, dtype=torch.float32)

        v_pos = int(zp.numel())
        v_neg = int(zn_raw.numel())
        same_tok = (v_pos == v_neg) and (len(vp_dict) == len(vn_dict)) and all(
            vn_dict.get(k) == i for k, i in list(vp_dict.items())[:256]
        )
        if same_tok:
            valid_map = None
            safe_map = None
            zn = zn_raw
        else:
            map_list = [-1] * v_pos
            for piece, pid in vp_dict.items():
                if 0 <= pid < v_pos:
                    nid = vn_dict.get(piece)
                    if nid is not None and 0 <= nid < v_neg:
                        map_list[pid] = nid
            map_t = torch.tensor(map_list, dtype=torch.long, device=dev_p)
            valid_map = map_t >= 0
            safe_map = torch.clamp(map_t, min=0)
            neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=dev_p)
            zn = torch.where(valid_map, zn_raw[safe_map], neg_inf)

        gen_pos_tail: list[int] = []
        synced_neg_tail: list[int] = []
        pending_pos: list[int] = []
        last_zn = zn

        def _map_zn(z_r: torch.Tensor) -> torch.Tensor:
            z_dev = z_r.to(device=dev_p, dtype=torch.float32)
            if same_tok:
                return z_dev
            assert valid_map is not None and safe_map is not None
            return torch.where(valid_map, z_dev[safe_map], neg_inf)

        def _decode_safe(tk: Any, ids: list[int]) -> str:
            try:
                return tk.decode(ids, skip_special_tokens=True)
            except TypeError:
                return tk.decode(ids)

        for _ in range(int(max_new_tokens)):
            z_out, _ = sc.step_logits(zp, zn)
            probs = torch.softmax(z_out.to(torch.float32), dim=-1)
            nxt = int(torch.multinomial(probs.cpu(), num_samples=1, generator=rng).item())
            if nxt in stop_ids and len(out_ids) >= cfg.min_tokens_before_eos:
                break
            sc.ingest(nxt)
            out_ids.append(nxt)
            if sc.state["surp_win"]:
                surprisals.append(float(sc.state["surp_win"][-1]))

            res_p = model_pos(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev_p),
                past_key_values=past_p,
                use_cache=True,
            )
            past_p = res_p.past_key_values
            zp = res_p.logits[0, -1].to(dtype=torch.float32)

            pending_pos.append(nxt)
            if (
                sparse_draft
                and len(pending_pos) < max_skip_chunk
                and 0 <= nxt < len(ex_pos_cpu)
                and (not ex_pos_cpu[nxt])
            ):
                draft_skips += 1
                zn = zp
                continue

            chunk = list(pending_pos)
            pending_pos.clear()
            draft_calls += 1
            if same_tok:
                res_n = model_neg(
                    input_ids=torch.tensor([chunk], dtype=torch.long, device=dev_n),
                    past_key_values=past_n,
                    use_cache=True,
                )
                past_n = res_n.past_key_values
                zn = res_n.logits[0, -1].to(device=dev_p, dtype=torch.float32)
                last_zn = zn
            else:
                gen_pos_tail.extend(chunk)
                full_txt = _decode_safe(tok_pos, gen_pos_tail)
                target_nids = tok_neg.encode(full_txt, add_special_tokens=False)
                lcp = 0
                lim = min(len(synced_neg_tail), len(target_nids))
                while lcp < lim and synced_neg_tail[lcp] == target_nids[lcp]:
                    lcp += 1
                if lcp == len(synced_neg_tail) and len(target_nids) > lcp:
                    delta = target_nids[lcp:]
                    res_n = model_neg(
                        input_ids=torch.tensor([delta], dtype=torch.long, device=dev_n),
                        past_key_values=past_n,
                        use_cache=True,
                    )
                    past_n = res_n.past_key_values
                    synced_neg_tail.extend(delta)
                    zn = _map_zn(res_n.logits[0, -1])
                    last_zn = zn
                elif lcp < len(synced_neg_tail):
                    tail_n = target_nids[-64:]
                    res_n = model_neg(
                        input_ids=torch.tensor([neg_ids + tail_n], dtype=torch.long, device=dev_n),
                        use_cache=True,
                    )
                    past_n = res_n.past_key_values
                    synced_neg_tail[:] = list(target_nids)
                    zn = _map_zn(res_n.logits[0, -1])
                    last_zn = zn
                else:
                    zn = last_zn

                if len(gen_pos_tail) > 56:
                    cut = 32
                    while cut < len(gen_pos_tail) - 12 and not (
                        0 <= gen_pos_tail[cut] < len(ws_pos_cpu) and ws_pos_cpu[gen_pos_tail[cut]]
                    ):
                        cut += 1
                    if cut < len(gen_pos_tail) - 8:
                        p_nids = tok_neg.encode(_decode_safe(tok_pos, gen_pos_tail[:cut]), add_special_tokens=False)
                        r_nids = tok_neg.encode(_decode_safe(tok_pos, gen_pos_tail[cut:]), add_special_tokens=False)
                        if p_nids + r_nids == synced_neg_tail:
                            del gen_pos_tail[:cut]
                            del synced_neg_tail[: len(p_nids)]

    dt = time.perf_counter() - t0
    txt = _decode_safe(tok_pos, out_ids).strip()
    rare5 = (100.0 * sum(1 for s in surprisals if s > 5.0) / len(surprisals)) if surprisals else 0.0
    skip_pct = round(100.0 * draft_skips / max(draft_calls + draft_skips, 1), 1)
    return {
        "text": txt,
        "token_ids": out_ids,
        "words": len(txt.split()),
        "tok_s": round(len(out_ids) / max(dt, 1e-6), 1),
        "draft_skip_pct": skip_pct,
        "rare5_pct": round(rare5, 1),
        "echo": self_echo_score(txt),
        "stem_echo": stem_echo_score(txt),
        "sub_clamps": sc.state["sub_clamps"],
    }
