"""Batched Continuous Trajectory-Level Fisher-Rao SMC Particle Filter for Apple Silicon MLX (`GRAIL-SMC`).

Because single-token LLM decode is memory-bandwidth bound, advancing `B = 4` parallel particles
in one batched forward pass costs only ~1.15x-1.25x the wall time of `B = 1` (instead of 4x).
At sentence-aligned checkpoints, particles are scored on a zero-extra-FLOP trajectory potential:
  - Goldilocks surprisal band & rare-tail target
  - Model-internal clause-start surprisal wave contrast (+0.97 nats in human prose)
  - Sentence-level surprisal burstiness & accumulated GRAIL-SC log-likelihood ratio (LLR)
  - Low morphological stem echo, zero antithesis, low colon/semicolon density, plain vocabulary
  - Optional front-loaded beam decay (`beam_collapse_at`) collapsing `B=4/6 -> B=1/2` after the
    opening 2-3 sentences for near-native throughput (`30-37 tok/s`).
"""
from __future__ import annotations

import html
import re
import time
import zlib
from typing import Any

import mlx.core as mx
import numpy as np

from .common import (
    ABSTRACT_OPENER_RE,
    LATINATE_NOM_RE,
    RLHF_BLOAT_WORDS,
    WEB_ARTIFACT_RE,
    GrailConfig,
    GrailSCConfig,
    antithesis_count,
    self_echo_score,
    stem_echo_score,
    surprisal_psd_metrics,
)
from .mlx_grail import BAD_OPENER_RE, GrailSampler
from .mlx_grail_sc import GrailSCSampler, SYNTHETIC_CHAT_RE, merge_mlx_caches


def _nom_rate(text: str) -> float:
    ws = re.findall(r"[a-z]+", text.lower())
    if len(ws) < 12:
        return 0.0
    hits = sum(1 for w in ws if w in RLHF_BLOAT_WORDS or (len(w) >= 9 and LATINATE_NOM_RE.match(w)))
    return hits / len(ws)


def _filter_mlx_cache(cache: list[Any], idx_mx: mx.array) -> None:
    """In-place GPU particle resampling across KVCache, BatchKVCache, RotatingKVCache, and ArraysCache."""
    for c in cache:
        c.filter(idx_mx)


def _extract_native_cache(cache: list[Any], idx: int) -> list[Any]:
    """Extract a native B=1 cache from a batched cache (zero BatchRotatingKVCache overhead)."""
    return [c.extract(idx) for c in cache]


class GrailSMCSampler:
    """Continuous Batched Trajectory-Level Fisher-Rao Particle Filter (`GRAIL-SMC` & `GRAIL-SC-SMC`)."""

    def __init__(self, sampler: GrailSampler | GrailSCSampler):
        self.sampler = sampler
        self.tok = sampler.tok

    def _compute_batch_seg_vecs(self, seg_toks_list: list[list[int]]) -> list[np.ndarray | None]:
        """Compute normalized segment embeddings for all active particles in a single Metal sync."""
        if self.sampler.lm_norm is None:
            return [None] * len(seg_toks_list)
        vecs_mx: list[mx.array | None] = []
        valid_mx: list[mx.array] = []
        for seg_toks in seg_toks_list:
            c_ids = [t for t in seg_toks if 0 <= t < self.sampler.vocab_size and t not in self.sampler.exempt_set]
            if c_ids:
                u_b = mx.mean(self.sampler.lm_norm[mx.array(c_ids, dtype=mx.int32)].astype(mx.float32), axis=0)
                u_b = u_b / (mx.sqrt(mx.sum(u_b * u_b)) + 1e-8)
                vecs_mx.append(u_b)
                valid_mx.append(u_b)
            else:
                vecs_mx.append(None)
        if valid_mx:
            mx.eval(*valid_mx)
        return [np.array(v.tolist(), dtype=np.float32) if v is not None else None for v in vecs_mx]

    def _score_segment(
        self,
        seg_toks: list[int],
        seg_surps: list[float],
        full_toks: list[int],
        seg_llrs: list[float] | None,
        is_first: bool,
        cfg: GrailConfig | GrailSCConfig,
        title_lo: str,
        topic_basis_np: np.ndarray | None,
        prior_seg_vecs: list[np.ndarray],
        seg_clause_starts: list[bool] | None = None,
        sent_surp_means: list[float] | None = None,
        precomputed_vec: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray | None]:
        btxt = self.tok.decode(seg_toks, skip_special_tokens=True).strip()
        ftxt = self.tok.decode(full_toks, skip_special_tokens=True).strip()
        s_mean = float(np.mean(seg_surps)) if seg_surps else 0.0
        s_std = float(np.std(seg_surps)) if len(seg_surps) >= 4 else 0.0
        r5 = float(np.mean([s > 5.0 for s in seg_surps])) if seg_surps else 0.0

        # Goldilocks surprisal mean + rare-tail target + bounded temporal burstiness - extreme glitch spikes
        sc = -abs(s_mean - 2.58) * 0.9 - abs(r5 - 0.155) * 4.5 + 0.35 * min(2.0, s_std)
        spikes = sum(1 for s in seg_surps if s > 9.5)
        if spikes > 0:
            sc -= 2.0 * spikes

        # Model-internal clause-start surprisal wave contrast (+0.97 nats in pre-2020 human prose)
        if seg_clause_starts and len(seg_clause_starts) == len(seg_surps):
            cs_s = [s for s, is_cs in zip(seg_surps, seg_clause_starts) if is_cs]
            mc_s = [s for s, is_cs in zip(seg_surps, seg_clause_starts) if not is_cs]
            if len(cs_s) >= 4 and len(mc_s) >= 6:
                wave_delta = float(np.mean(cs_s)) - float(np.mean(mc_s))
                if wave_delta > 0.0:
                    sc += 0.55 * min(1.25, wave_delta)
                elif wave_delta < -0.20:
                    sc -= 1.2 * min(1.5, abs(wave_delta + 0.20))

        # Sentence-level surprisal burstiness: alternate tight concrete bridges with vivid pivots
        if sent_surp_means and len(sent_surp_means) >= 3:
            s_burst = float(np.std(sent_surp_means[-6:]))
            if s_burst >= 0.30:
                sc += 0.50 * min(0.80, s_burst - 0.20)
            elif s_burst < 0.18:
                sc -= 0.65

        # Accumulated GRAIL-SC log-likelihood ratio (free neural contrast against generic AI prior)
        if seg_llrs:
            sc += 2.2 * float(np.mean(seg_llrs))
            nz_llrs = [x for x in seg_llrs if abs(x) > 1e-4]
            if len(nz_llrs) >= 6:
                pos_frac = sum(1 for x in nz_llrs if x > 0.05) / len(nz_llrs)
                sc += 0.80 * (pos_frac - 0.45)

        if s_mean > cfg.max_fork_surp:
            sc -= 3.2 * (s_mean - cfg.max_fork_surp)
        if s_mean < 1.80:
            sc -= 2.5 * (1.80 - s_mean)
        if r5 < 0.07:
            sc -= 2.2
        if BAD_OPENER_RE.search(btxt):
            sc -= 4.5
        if ABSTRACT_OPENER_RE.search(btxt):
            sc -= 5.5
        if WEB_ARTIFACT_RE.search(btxt):
            sc -= 6.0
        if cfg.anti_antithesis > 0.0:
            anti_n = antithesis_count(btxt)
            if anti_n > 0:
                sc -= 3.5 * cfg.anti_antithesis * anti_n
        if len(btxt) < 20:
            sc -= 4.0
        if (not cfg.allow_poetry) and is_first and ("\n" in btxt):
            sc -= 5.0
        if is_first and title_lo and btxt.lower().startswith(title_lo[:18]):
            sc -= 4.5
        if re.match(r"^(?:#|\*|-|\d+\.)", btxt):
            sc -= 5.0

        # Forensic trajectory hygiene: plain vocabulary, low colon/semicolon spam, sentence burstiness
        ws_b = re.findall(r"[A-Za-z']+", btxt)
        if len(ws_b) >= 16:
            wlen_b = sum(len(w) for w in ws_b) / len(ws_b)
            if wlen_b > 5.05:
                sc -= 3.0 * (wlen_b - 5.05)
        sents_b = [s.strip() for s in re.split(r"[.!?]+", btxt) if len(s.strip().split()) >= 3]
        if sents_b:
            cs_rate = (btxt.count(":") + btxt.count(";")) / len(sents_b)
            if cs_rate > 0.14:
                sc -= 2.2 * (cs_rate - 0.14) / 0.14
        if len(full_toks) >= 80:
            sents_f = [len(s.strip().split()) for s in re.split(r"[.!?]+", ftxt) if len(s.strip().split()) >= 3]
            if len(sents_f) >= 4:
                sstd_f = float(np.std(sents_f))
                if sstd_f >= 7.0:
                    sc += 0.45 * min(1.5, (sstd_f - 7.0) / 5.0)
                elif sstd_f < 4.0:
                    sc -= 0.75

        # Global trajectory anti-echo, information density (zlib), & nominalization hygiene
        if len(full_toks) >= 60:
            sc -= 3.8 * stem_echo_score(ftxt)
        b_bytes = btxt.encode("utf-8")
        if len(b_bytes) >= 80:
            cr = len(zlib.compress(b_bytes, 6)) / len(b_bytes)
            sc += 1.5 * (min(0.68, cr) - 0.56)
            if cr > 0.78:
                sc -= 4.0 * (cr - 0.78)
        if cfg.anti_nominalization > 0.0:
            nr = _nom_rate(btxt)
            if nr > 0.032:
                sc -= 28.0 * (nr - 0.032)

        bvec_np = precomputed_vec
        if bvec_np is None and self.sampler.lm_norm is not None:
            bvec_np = self._compute_batch_seg_vecs([seg_toks])[0]
        if bvec_np is not None:
            if is_first and topic_basis_np is not None:
                proj = topic_basis_np @ (topic_basis_np.T @ bvec_np)
                topical = float(np.sqrt(float(np.dot(proj, proj)) + 1e-8))
                sc += 1.6 * min(0.55, topical)
                if topical < 0.22:
                    sc -= 3.5
            if prior_seg_vecs:
                max_sim = max(float(np.dot(bvec_np, pv)) for pv in prior_seg_vecs)
                if max_sim > 0.56:
                    sc -= 2.8 * (max_sim - 0.56)

        return sc, bvec_np

    def generate(
        self,
        lm,
        prompt_ids: list[int],
        prompt_content: str,
        cfg: GrailConfig | None = None,
        n_particles: int = 4,
        resample_every: int = 48,
        sentence_align: bool = True,
        beam_collapse_at: int = 0,
        seed: int = 42,
        max_new: int = 1000,
        title_hint: str = "",
        anchor_copy_text: str = "",
    ) -> dict[str, Any]:
        """Run 1-sync pure-GPU batched B=n_particles continuous Fisher-Rao SMC decoding.

        When `beam_collapse_at > 0` (e.g. `110`), runs full `B = n_particles` SMC across the
        opening sentences and then extracts the winning native `B = 1` cache to finish the rest
        of the document at near-native single-stream throughput.
        """
        from mlx_lm.models.cache import make_prompt_cache

        assert isinstance(self.sampler, GrailSampler), "Use generate_sc() for GrailSCSampler."
        cfg = cfg or GrailConfig.goldilocks()
        B = max(2, int(n_particles))
        q_basis = self.sampler._build_q_basis(prompt_content)
        topic_basis = (
            self.sampler._build_q_basis(title_hint, exclude_meta=True)
            if title_hint
            else self.sampler._build_q_basis(prompt_content, exclude_meta=True)
        )
        topic_basis_np = None
        if topic_basis is not None:
            mx.eval(topic_basis)
            topic_basis_np = np.array(topic_basis.tolist(), dtype=np.float32)

        prompt_stems = self.sampler._extract_prompt_stems(f"{title_hint} {prompt_content}")
        prompt_stem_mask = self.sampler._build_prompt_stem_mask(prompt_stems)
        copy_trigrams = self.sampler._build_copy_trigrams(anchor_copy_text) if anchor_copy_text else None
        title_lo = title_hint.strip().lower()
        p_alphas = [c for c in prompt_content if c.isalpha()]
        prompt_is_latin = (sum(1 for c in p_alphas if ord(c) < 0x0250) / max(len(p_alphas), 1)) > 0.85

        t0 = time.perf_counter()
        c0 = make_prompt_cache(lm)
        z0 = lm(mx.array([prompt_ids], dtype=mx.int32), cache=c0)[0, -1].astype(mx.float32)
        mx.eval(z0)

        bcache = merge_mlx_caches([c0] * B)
        del c0
        z_batch = mx.broadcast_to(z0[None, :], (B, z0.shape[0]))
        mx.eval(z_batch)

        states = [self.sampler._new_state() for _ in range(B)]
        rngs = [np.random.default_rng(seed + i * 1009) for i in range(B)]
        toks_all: list[list[int]] = [[] for _ in range(B)]
        surps_all: list[list[float]] = [[] for _ in range(B)]
        cstart_all: list[list[bool]] = [[] for _ in range(B)]
        cur_sent_surps: list[list[float]] = [[] for _ in range(B)]
        sent_surp_means: list[list[float]] = [[] for _ in range(B)]
        seg_start = 0
        done = [False] * B
        prior_seg_vecs: list[np.ndarray] = []
        n_resamples = 0
        collapsed = False
        native_cache: list[Any] | None = None
        z_single: mx.array | None = None

        eos_pad = next(iter(self.sampler.eos_ids), 0)
        for step in range(max_new):
            if collapsed:
                if done[0]:
                    break
                assert native_cache is not None and z_single is not None
                mx.random.seed(seed + step * 37)
                nxt, surp = self.sampler._sample_step(
                    z_single,
                    states[0],
                    q_basis,
                    cfg,
                    rngs[0],
                    prompt_is_latin=prompt_is_latin,
                    allow_thermostat=True,
                    prompt_stem_mask=prompt_stem_mask,
                    copy_trigrams=copy_trigrams,
                )
                if nxt in self.sampler.eos_ids:
                    break
                z_single = lm(mx.array([[nxt]], dtype=mx.int32), cache=native_cache)[0, -1].astype(mx.float32)
                mx.async_eval(z_single)
                toks_all[0].append(nxt)
                surps_all[0].append(surp)
                self.sampler._update_state(states[0], nxt, surp, cfg.colon_semi_cooldown_steps)
                continue

            if all(done):
                break
            mx.random.seed(seed + step * 37)
            step_is_cs = [(states[bi]["sent_tok_pos"] <= 4 or states[bi]["clause_tok_pos"] <= 2) for bi in range(B)]
            nxts, step_surps = self.sampler._sample_batch(
                z_batch,
                states,
                q_basis,
                cfg,
                rngs,
                prompt_is_latin=prompt_is_latin,
                allow_thermostat=(step >= resample_every),
                prompt_stem_mask=prompt_stem_mask,
                copy_trigrams=copy_trigrams,
                skip_mask=done,
            )
            nxt_ids = [eos_pad] * B
            newly_emitted: list[int] = []
            for bi in range(B):
                if done[bi]:
                    continue
                nxt = nxts[bi]
                if nxt in self.sampler.eos_ids:
                    done[bi] = True
                    nxt_ids[bi] = nxt
                    continue
                nxt_ids[bi] = nxt
                newly_emitted.append(bi)

            if all(done):
                break

            t_in = mx.array([[tid] for tid in nxt_ids], dtype=mx.int32)
            z_batch = lm(t_in, cache=bcache)[:, -1, :].astype(mx.float32)
            mx.async_eval(z_batch)

            sent_ends = 0
            for bi in newly_emitted:
                toks_all[bi].append(nxt_ids[bi])
                surps_all[bi].append(step_surps[bi])
                cstart_all[bi].append(step_is_cs[bi])
                cur_sent_surps[bi].append(step_surps[bi])
                piece = self.sampler._update_state(states[bi], nxt_ids[bi], step_surps[bi], cfg.colon_semi_cooldown_steps)
                if any(ch in piece for ch in (".", "!", "?")):
                    sent_ends += 1
                    if len(cur_sent_surps[bi]) >= 4:
                        sent_surp_means[bi].append(float(np.mean(cur_sent_surps[bi])))
                    cur_sent_surps[bi] = []

            seg_len = (step + 1) - seg_start
            want_resample = (
                (seg_len >= resample_every + 20)
                or (seg_len >= resample_every and ((not sentence_align) or sent_ends >= 1))
            )
            if want_resample and (step + 1) < max_new - 16:
                seg_vecs = self._compute_batch_seg_vecs([toks_all[bi][seg_start:] for bi in range(B)])
                scores: list[tuple[float, int, np.ndarray | None]] = []
                for bi in range(B):
                    seg_t = toks_all[bi][seg_start:]
                    seg_s = surps_all[bi][seg_start:]
                    seg_cs = cstart_all[bi][seg_start:]
                    sc, vec = self._score_segment(
                        seg_t, seg_s, toks_all[bi], None,
                        is_first=(n_resamples == 0),
                        cfg=cfg, title_lo=title_lo,
                        topic_basis_np=topic_basis_np, prior_seg_vecs=prior_seg_vecs,
                        seg_clause_starts=seg_cs, sent_surp_means=sent_surp_means[bi],
                        precomputed_vec=seg_vecs[bi],
                    )
                    if done[bi] and len(toks_all[bi]) < max_new // 2:
                        sc -= 5.0
                    scores.append((sc, bi, vec))
                scores.sort(key=lambda x: -x[0])
                best_i = scores[0][1]
                n_resamples += 1
                seg_start = step + 1

                if beam_collapse_at > 0 and (step + 1) >= beam_collapse_at:
                    # Front-loaded beam decay: collapse to native B=1 cache for the rest of the essay
                    mx.eval(z_batch)
                    native_cache = _extract_native_cache(bcache, best_i)
                    z_single = z_batch[best_i]
                    mx.eval(z_single)
                    del bcache
                    states = [states[best_i]]
                    rngs = [rngs[best_i]]
                    toks_all = [toks_all[best_i]]
                    surps_all = [surps_all[best_i]]
                    done = [done[best_i]]
                    collapsed = True
                    continue

                second_i = scores[1][1] if (B >= 4 and scores[1][0] >= scores[0][0] - 0.75) else best_i
                keep_idx = [best_i] * (B - 1) + [second_i]
                idx_mx = mx.array(keep_idx, dtype=mx.int32)
                _filter_mlx_cache(bcache, idx_mx)
                z_batch = z_batch[idx_mx]
                mx.eval(z_batch)

                old_states = states
                old_toks = toks_all
                old_surps = surps_all
                old_cstart = cstart_all
                old_cur_s = cur_sent_surps
                old_smeans = sent_surp_means
                old_done = done
                states = [self.sampler._clone_state(old_states[k]) for k in keep_idx]
                for ni, k in enumerate(keep_idx):
                    states[ni]["cur_sent_words"] = old_states[k]["cur_sent_words"]
                    states[ni]["cur_para_words"] = old_states[k]["cur_para_words"]
                    states[ni]["sent_tok_pos"] = old_states[k]["sent_tok_pos"]
                    states[ni]["clause_tok_pos"] = old_states[k]["clause_tok_pos"]
                    states[ni]["cur_sent_vec_sum"] = old_states[k]["cur_sent_vec_sum"]
                    states[ni]["cur_sent_vec_cnt"] = old_states[k]["cur_sent_vec_cnt"]
                    states[ni]["neg_sent_age"] = old_states[k]["neg_sent_age"]
                    states[ni]["prev_was_neg"] = old_states[k]["prev_was_neg"]
                    states[ni]["just_semi_pivot"] = old_states[k]["just_semi_pivot"]
                    states[ni]["just_comma_pivot"] = old_states[k]["just_comma_pivot"]
                toks_all = [list(old_toks[k]) for k in keep_idx]
                surps_all = [list(old_surps[k]) for k in keep_idx]
                cstart_all = [list(old_cstart[k]) for k in keep_idx]
                cur_sent_surps = [list(old_cur_s[k]) for k in keep_idx]
                sent_surp_means = [list(old_smeans[k]) for k in keep_idx]
                done = [old_done[k] for k in keep_idx]
                if scores[0][2] is not None:
                    prior_seg_vecs.append(scores[0][2])

        if collapsed:
            best_bi = 0
        else:
            seg_vecs_f = self._compute_batch_seg_vecs([toks_all[bi][seg_start:] or toks_all[bi][-48:] for bi in range(B)])
            best_bi = max(
                range(B),
                key=lambda bi: self._score_segment(
                    toks_all[bi][seg_start:] or toks_all[bi][-48:],
                    surps_all[bi][seg_start:] or surps_all[bi][-48:],
                    toks_all[bi], None, is_first=False, cfg=cfg,
                    title_lo=title_lo, topic_basis_np=topic_basis_np, prior_seg_vecs=prior_seg_vecs,
                    seg_clause_starts=cstart_all[bi][seg_start:] or cstart_all[bi][-48:],
                    sent_surp_means=sent_surp_means[bi],
                    precomputed_vec=seg_vecs_f[bi],
                )[0],
            )
        out = toks_all[best_bi]
        surprisals = surps_all[best_bi]
        dt = time.perf_counter() - t0
        txt = html.unescape(self.tok.decode(out, skip_special_tokens=True)).strip()
        rare5 = float(np.mean([s > 5.0 for s in surprisals])) * 100 if surprisals else 0.0
        return {
            "text": txt,
            "words": len(txt.split()),
            "tok_s": round(len(out) / max(dt, 1e-6), 1),
            "echo": self_echo_score(txt),
            "stem_echo": stem_echo_score(txt),
            "anti": antithesis_count(txt),
            "rare5_pct": round(rare5, 1),
            "surp_mean": round(float(np.mean(surprisals)), 2) if surprisals else 0.0,
            "psd": surprisal_psd_metrics(surprisals),
            "n_particles": B,
            "resamples": n_resamples,
            "collapsed": collapsed,
            "sub_clamps": states[best_bi]["sub_clamps"],
        }

    def generate_sc(
        self,
        lm,
        pos_ids: list[int],
        neg_ids: list[int],
        prompt_content: str,
        cfg: GrailSCConfig | None = None,
        n_particles: int = 3,
        resample_every: int = 44,
        sentence_align: bool = True,
        beam_collapse_at: int = 0,
        collapse_to_single: bool = False,
        seed: int = 42,
        max_new: int = 1000,
        title_hint: str = "",
        anchor_copy_text: str = "",
    ) -> dict[str, Any]:
        """Run 1-sync pure-GPU batched B=2*n_particles Dual-Stream GRAIL-SC-SMC.

        When `beam_collapse_at > 0` (e.g. `110`), runs full `K = n_particles` dual-stream SMC
        over the opening sentences and then collapses in-place to `B = 2` batched `GRAIL-SC`
        (or native `B = 1` single-stream when `collapse_to_single=True`).
        """
        from mlx_lm.models.cache import make_prompt_cache

        assert isinstance(self.sampler, GrailSCSampler), "Use generate() for GrailSampler."
        cfg = cfg or GrailSCConfig.stock_technical()
        K = max(2, int(n_particles))
        q_basis = self.sampler._build_q_basis(prompt_content)
        topic_basis = (
            self.sampler._build_q_basis(title_hint, exclude_meta=True)
            if title_hint
            else self.sampler._build_q_basis(prompt_content, exclude_meta=True)
        )
        topic_basis_np = None
        if topic_basis is not None:
            mx.eval(topic_basis)
            topic_basis_np = np.array(topic_basis.tolist(), dtype=np.float32)

        prompt_stems = self.sampler._extract_prompt_stems(f"{title_hint} {prompt_content}")
        prompt_stem_mask = self.sampler._build_prompt_stem_mask(prompt_stems)
        copy_trigrams = self.sampler._build_copy_trigrams(anchor_copy_text) if anchor_copy_text else None
        title_lo = title_hint.strip().lower()
        p_alphas = [c for c in prompt_content if c.isalpha()]
        prompt_is_latin = (sum(1 for c in p_alphas if ord(c) < 0x0250) / max(len(p_alphas), 1)) > 0.85

        t0 = time.perf_counter()
        cp = make_prompt_cache(lm)
        cn = make_prompt_cache(lm)
        zp0 = lm(mx.array([pos_ids], dtype=mx.int32), cache=cp)[0, -1].astype(mx.float32)
        zn0 = lm(mx.array([neg_ids], dtype=mx.int32), cache=cn)[0, -1].astype(mx.float32)
        mx.eval(zp0, zn0)

        # Layout: indices 0..K-1 are positive streams, K..2K-1 are negative streams!
        bcache = merge_mlx_caches([cp] * K + [cn] * K)
        del cp, cn
        zp_batch = mx.broadcast_to(zp0[None, :], (K, zp0.shape[0]))
        zn_batch = mx.broadcast_to(zn0[None, :], (K, zn0.shape[0]))
        mx.eval(zp_batch, zn_batch)

        states = [self.sampler._new_state() for _ in range(K)]
        toks_all: list[list[int]] = [[] for _ in range(K)]
        surps_all: list[list[float]] = [[] for _ in range(K)]
        llrs_all: list[list[float]] = [[] for _ in range(K)]
        cstart_all: list[list[bool]] = [[] for _ in range(K)]
        cur_sent_surps: list[list[float]] = [[] for _ in range(K)]
        sent_surp_means: list[list[float]] = [[] for _ in range(K)]
        seg_start = 0
        done = [False] * K
        prior_seg_vecs: list[np.ndarray] = []
        n_resamples = 0
        collapsed_mode: str | None = None  # "sc" (B=2) or "single" (B=1 native)
        native_cache: list[Any] | None = None
        zp_1: mx.array | None = None
        zn_1: mx.array | None = None
        last_neg_refresh = 0

        eos_pad = next(iter(self.sampler.eos_ids), 0)
        for step in range(max_new):
            if collapsed_mode == "single":
                if done[0]:
                    break
                assert native_cache is not None and zp_1 is not None
                mx.random.seed(seed + step * 37)
                nxt, surp, llr = self.sampler._sample_step(
                    zp_1, zp_1, states[0], q_basis, cfg,
                    prompt_is_latin=prompt_is_latin, allow_thermostat=True,
                    prompt_stem_mask=prompt_stem_mask, copy_trigrams=copy_trigrams,
                )
                if nxt in self.sampler.eos_ids:
                    break
                zp_1 = lm(mx.array([[nxt]], dtype=mx.int32), cache=native_cache)[0, -1].astype(mx.float32)
                mx.async_eval(zp_1)
                toks_all[0].append(nxt)
                surps_all[0].append(surp)
                llrs_all[0].append(llr)
                self.sampler._update_state(states[0], nxt, surp, llr, cfg.colon_semi_cooldown_steps)
                continue

            if collapsed_mode == "sc":
                if done[0]:
                    break
                assert zp_1 is not None and zn_1 is not None
                mx.random.seed(seed + step * 37)
                nxt, surp, llr = self.sampler._sample_step(
                    zp_1, zn_1, states[0], q_basis, cfg,
                    prompt_is_latin=prompt_is_latin, allow_thermostat=True,
                    prompt_stem_mask=prompt_stem_mask, copy_trigrams=copy_trigrams,
                )
                if nxt in self.sampler.eos_ids:
                    break
                toks_all[0].append(nxt)
                surps_all[0].append(surp)
                llrs_all[0].append(llr)
                if (
                    cfg.neg_refresh_window > 0
                    and (len(toks_all[0]) - last_neg_refresh) >= cfg.neg_refresh_window
                    and len(toks_all[0]) + 16 < max_new
                ):
                    # Anchor-Refresh negative stream so cross-frame/RLHF contrast stays sharp late in the essay
                    last_neg_refresh = len(toks_all[0])
                    pos_c = _extract_native_cache(bcache, 0)
                    zp_1 = lm(mx.array([[nxt]], dtype=mx.int32), cache=pos_c)[0, -1].astype(mx.float32)
                    neg_c = make_prompt_cache(lm)
                    tail_ctx = toks_all[0][-32:]
                    zn_1 = lm(mx.array([neg_ids + tail_ctx], dtype=mx.int32), cache=neg_c)[0, -1].astype(mx.float32)
                    mx.eval(zp_1, zn_1)
                    bcache = merge_mlx_caches([pos_c, neg_c])
                else:
                    z_pair = lm(mx.array([[nxt], [nxt]], dtype=mx.int32), cache=bcache)[:, -1, :].astype(mx.float32)
                    zp_1, zn_1 = z_pair[0], z_pair[1]
                    mx.async_eval(zp_1, zn_1)
                self.sampler._update_state(states[0], nxt, surp, llr, cfg.colon_semi_cooldown_steps)
                continue

            if all(done):
                break
            mx.random.seed(seed + step * 37)
            step_is_cs = [(states[bi]["sent_tok_pos"] <= 4 or states[bi]["clause_tok_pos"] <= 2) for bi in range(K)]
            nxts, step_surps, step_llrs = self.sampler._sample_batch_sc(
                zp_batch,
                zn_batch,
                states,
                q_basis,
                cfg,
                prompt_is_latin=prompt_is_latin,
                allow_thermostat=(step >= resample_every),
                prompt_stem_mask=prompt_stem_mask,
                copy_trigrams=copy_trigrams,
                skip_mask=done,
            )
            nxt_ids = [eos_pad] * K
            newly_emitted: list[int] = []
            for bi in range(K):
                if done[bi]:
                    continue
                nxt = nxts[bi]
                if nxt in self.sampler.eos_ids:
                    done[bi] = True
                    nxt_ids[bi] = nxt
                    continue
                nxt_ids[bi] = nxt
                newly_emitted.append(bi)

            if all(done):
                break

            t_in = mx.array([[tid] for tid in (nxt_ids + nxt_ids)], dtype=mx.int32)
            z_all = lm(t_in, cache=bcache)[:, -1, :].astype(mx.float32)
            zp_batch = z_all[:K]
            zn_batch = z_all[K:]
            mx.async_eval(zp_batch, zn_batch)

            sent_ends = 0
            for bi in newly_emitted:
                toks_all[bi].append(nxt_ids[bi])
                surps_all[bi].append(step_surps[bi])
                llrs_all[bi].append(step_llrs[bi])
                cstart_all[bi].append(step_is_cs[bi])
                cur_sent_surps[bi].append(step_surps[bi])
                piece = self.sampler._update_state(states[bi], nxt_ids[bi], step_surps[bi], step_llrs[bi], cfg.colon_semi_cooldown_steps)
                if any(ch in piece for ch in (".", "!", "?")):
                    sent_ends += 1
                    if len(cur_sent_surps[bi]) >= 4:
                        sent_surp_means[bi].append(float(np.mean(cur_sent_surps[bi])))
                    cur_sent_surps[bi] = []

            seg_len = (step + 1) - seg_start
            want_resample = (
                (seg_len >= resample_every + 20)
                or (seg_len >= resample_every and ((not sentence_align) or sent_ends >= 1))
            )
            if want_resample and (step + 1) < max_new - 16:
                seg_vecs = self._compute_batch_seg_vecs([toks_all[bi][seg_start:] for bi in range(K)])
                scores: list[tuple[float, int, np.ndarray | None]] = []
                for bi in range(K):
                    sc, vec = self._score_segment(
                        toks_all[bi][seg_start:],
                        surps_all[bi][seg_start:],
                        toks_all[bi],
                        llrs_all[bi][seg_start:],
                        is_first=(n_resamples == 0),
                        cfg=cfg, title_lo=title_lo,
                        topic_basis_np=topic_basis_np, prior_seg_vecs=prior_seg_vecs,
                        seg_clause_starts=cstart_all[bi][seg_start:],
                        sent_surp_means=sent_surp_means[bi],
                        precomputed_vec=seg_vecs[bi],
                    )
                    if done[bi] and len(toks_all[bi]) < max_new // 2:
                        sc -= 5.0
                    scores.append((sc, bi, vec))
                scores.sort(key=lambda x: -x[0])
                best_i = scores[0][1]
                n_resamples += 1
                seg_start = step + 1

                if beam_collapse_at > 0 and (step + 1) >= beam_collapse_at:
                    mx.eval(zp_batch, zn_batch)
                    if collapse_to_single:
                        native_cache = _extract_native_cache(bcache, best_i)
                        zp_1 = zp_batch[best_i]
                        mx.eval(zp_1)
                        del bcache
                        collapsed_mode = "single"
                    else:
                        _filter_mlx_cache(bcache, mx.array([best_i, best_i + K], dtype=mx.int32))
                        zp_1 = zp_batch[best_i]
                        zn_1 = zn_batch[best_i]
                        mx.eval(zp_1, zn_1)
                        collapsed_mode = "sc"
                    states = [states[best_i]]
                    toks_all = [toks_all[best_i]]
                    surps_all = [surps_all[best_i]]
                    llrs_all = [llrs_all[best_i]]
                    done = [done[best_i]]
                    continue

                second_i = scores[1][1] if (K >= 3 and scores[1][0] >= scores[0][0] - 0.75) else best_i
                keep_k = [best_i] * (K - 1) + [second_i]
                full_idx = keep_k + [k + K for k in keep_k]
                _filter_mlx_cache(bcache, mx.array(full_idx, dtype=mx.int32))
                k_mx = mx.array(keep_k, dtype=mx.int32)
                zp_batch = zp_batch[k_mx]
                zn_batch = zn_batch[k_mx]
                mx.eval(zp_batch, zn_batch)

                old_states = states
                old_toks = toks_all
                old_surps = surps_all
                old_llrs = llrs_all
                old_cstart = cstart_all
                old_cur_s = cur_sent_surps
                old_smeans = sent_surp_means
                old_done = done
                states = [self.sampler._clone_state(old_states[k]) for k in keep_k]
                for ni, k in enumerate(keep_k):
                    states[ni]["cur_sent_words"] = old_states[k]["cur_sent_words"]
                    states[ni]["cur_para_words"] = old_states[k]["cur_para_words"]
                    states[ni]["sent_tok_pos"] = old_states[k]["sent_tok_pos"]
                    states[ni]["clause_tok_pos"] = old_states[k]["clause_tok_pos"]
                    states[ni]["cur_sent_vec_sum"] = old_states[k]["cur_sent_vec_sum"]
                    states[ni]["cur_sent_vec_cnt"] = old_states[k]["cur_sent_vec_cnt"]
                    states[ni]["neg_sent_age"] = old_states[k]["neg_sent_age"]
                    states[ni]["prev_was_neg"] = old_states[k]["prev_was_neg"]
                    states[ni]["just_semi_pivot"] = old_states[k]["just_semi_pivot"]
                    states[ni]["just_comma_pivot"] = old_states[k]["just_comma_pivot"]
                toks_all = [list(old_toks[k]) for k in keep_k]
                surps_all = [list(old_surps[k]) for k in keep_k]
                llrs_all = [list(old_llrs[k]) for k in keep_k]
                cstart_all = [list(old_cstart[k]) for k in keep_k]
                cur_sent_surps = [list(old_cur_s[k]) for k in keep_k]
                sent_surp_means = [list(old_smeans[k]) for k in keep_k]
                done = [old_done[k] for k in keep_k]
                if scores[0][2] is not None:
                    prior_seg_vecs.append(scores[0][2])

        if collapsed_mode is not None:
            best_bi = 0
        else:
            seg_vecs_f = self._compute_batch_seg_vecs([toks_all[bi][seg_start:] or toks_all[bi][-48:] for bi in range(K)])
            best_bi = max(
                range(K),
                key=lambda bi: self._score_segment(
                    toks_all[bi][seg_start:] or toks_all[bi][-48:],
                    surps_all[bi][seg_start:] or surps_all[bi][-48:],
                    toks_all[bi],
                    llrs_all[bi][seg_start:] or llrs_all[bi][-48:],
                    is_first=False, cfg=cfg,
                    title_lo=title_lo, topic_basis_np=topic_basis_np, prior_seg_vecs=prior_seg_vecs,
                    seg_clause_starts=cstart_all[bi][seg_start:] or cstart_all[bi][-48:],
                    sent_surp_means=sent_surp_means[bi],
                    precomputed_vec=seg_vecs_f[bi],
                )[0],
            )
        out = toks_all[best_bi]
        surprisals = surps_all[best_bi]
        llrs = llrs_all[best_bi]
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
            "stem_echo": stem_echo_score(txt),
            "anti": antithesis_count(txt),
            "rare5_pct": round(rare5, 1),
            "surp_mean": round(float(np.mean(surprisals)), 2) if surprisals else 0.0,
            "llr_mean": round(float(np.mean(llrs)), 3) if llrs else 0.0,
            "psd": surprisal_psd_metrics(surprisals),
            "n_particles": K,
            "resamples": n_resamples,
            "collapsed_mode": collapsed_mode,
            "sub_clamps": states[best_bi]["sub_clamps"],
        }
