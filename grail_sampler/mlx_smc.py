"""Batched Continuous Trajectory-Level Fisher-Rao SMC Particle Filter for Apple Silicon MLX (`GRAIL-SMC`).

Because single-token LLM decode is memory-bandwidth bound, advancing `B = 4` parallel particles
in one batched forward pass costs only ~1.15x-1.25x the wall time of `B = 1` (instead of 4x).
At regular sentence/segment checkpoints, particles are scored on a zero-weight trajectory potential
(Goldilocks surprisal band, temporal burstiness, low morphological stem echo, zero antithesis,
zero discourse clichés, and optional GRAIL-SC LLR) and resampled in-place on GPU via `cache.filter(...)`
across `KVCache`, `RotatingKVCache`, and hybrid DeltaNet `ArraysCache`.
"""
from __future__ import annotations

import html
import math
import re
import time
import zlib
from typing import Any

import mlx.core as mx
import numpy as np

from .common import (
    LATINATE_NOM_RE,
    RLHF_BLOAT_WORDS,
    GrailConfig,
    GrailSCConfig,
    antithesis_count,
    self_echo_score,
    stem_echo_score,
    surprisal_psd_metrics,
)
from .mlx_grail import BAD_OPENER_RE, GrailSampler, _compiled_prestep_batch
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


class GrailSMCSampler:
    """Continuous Batched Trajectory-Level Fisher-Rao Particle Filter (`GRAIL-SMC` & `GRAIL-SC-SMC`)."""

    def __init__(self, sampler: GrailSampler | GrailSCSampler):
        self.sampler = sampler
        self.tok = sampler.tok

    def _score_segment(
        self,
        seg_toks: list[int],
        seg_surps: list[float],
        full_toks: list[int],
        seg_llrs: list[float] | None,
        is_first: bool,
        cfg: GrailConfig | GrailSCConfig,
        title_lo: str,
        topic_basis: mx.array | None,
        prior_seg_vecs: list[np.ndarray],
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
        if seg_llrs:
            sc += 2.2 * float(np.mean(seg_llrs))
        if s_mean > cfg.max_fork_surp:
            sc -= 3.2 * (s_mean - cfg.max_fork_surp)
        if s_mean < 1.80:
            sc -= 2.5 * (1.80 - s_mean)
        if r5 < 0.07:
            sc -= 2.2
        if BAD_OPENER_RE.search(btxt):
            sc -= 4.5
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

        # Global trajectory anti-echo, information density (zlib), & nominalization hygiene
        if len(full_toks) >= 60:
            sc -= 3.8 * stem_echo_score(ftxt)
        b_bytes = btxt.encode("utf-8")
        if len(b_bytes) >= 80:
            cr = len(zlib.compress(b_bytes, 6)) / len(b_bytes)
            # Human prose sits around cr=0.58-0.68; repetitive AI compresses tighter (~0.48-0.55)
            sc += 1.5 * (min(0.68, cr) - 0.56)
            if cr > 0.78:
                sc -= 4.0 * (cr - 0.78)
        if cfg.anti_nominalization > 0.0:
            nr = _nom_rate(btxt)
            if nr > 0.032:
                sc -= 28.0 * (nr - 0.032)

        bvec_np = None
        if self.sampler.lm_norm is not None:
            c_ids = [t for t in seg_toks if 0 <= t < self.sampler.vocab_size and t not in self.sampler.exempt_set]
            if c_ids:
                u_b = mx.mean(self.sampler.lm_norm[mx.array(c_ids, dtype=mx.int32)].astype(mx.float32), axis=0)
                u_b = u_b / (mx.sqrt(mx.sum(u_b * u_b)) + 1e-8)
                mx.eval(u_b)
                bvec_np = np.array(u_b.tolist(), dtype=np.float32)
                if is_first and topic_basis is not None:
                    u_mx = mx.array(bvec_np)
                    proj = topic_basis @ (topic_basis.T @ u_mx)
                    topical = float(mx.sqrt(mx.sum(proj * proj) + 1e-8).item())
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
        seed: int = 42,
        max_new: int = 1000,
        title_hint: str = "",
        anchor_copy_text: str = "",
    ) -> dict[str, Any]:
        """Run batched B=n_particles continuous Fisher-Rao SMC decoding on single-stream `GrailSampler`."""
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
        prompt_stems = self.sampler._extract_prompt_stems(f"{title_hint} {prompt_content}")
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
        seg_start = 0
        done = [False] * B
        prior_seg_vecs: list[np.ndarray] = []
        n_resamples = 0

        eos_pad = next(iter(self.sampler.eos_ids), 0)
        for step in range(max_new):
            if all(done):
                break
            # 2-eval batch-vectorized sampling across all B particles (replaces 2*B Metal syncs with 2!)
            z_b = mx.where(self.sampler.ban_mask[None, :], -mx.inf, z_batch) if self.sampler.ban_mask is not None else z_batch
            if prompt_is_latin:
                z_b = mx.where(self.sampler.non_latin_mask[None, :], z_b - 12.0, z_b)
            if copy_trigrams:
                z_rows = []
                touched_ct = False
                for bi in range(B):
                    zr = z_b[bi]
                    if (not done[bi]) and len(states[bi]["last_two_ids"]) == 2:
                        banned_next = copy_trigrams.get(states[bi]["last_two_ids"])
                        if banned_next:
                            b_ids = [t for t in banned_next if 0 <= t < self.sampler.vocab_size and t not in self.sampler.exempt_set]
                            if b_ids:
                                zr = zr.at[mx.array(b_ids, dtype=mx.int32)].add(-14.0)
                                touched_ct = True
                    z_rows.append(zr)
                if touched_ct:
                    z_b = mx.stack(z_rows, axis=0)

            lse_b, cand_ids_b, cand_vals_b, p_k_b, H_b, V_b, ws_mass_b, top1_ws_b = _compiled_prestep_batch(
                z_b, self.sampler.ws_mask
            )
            # SYNC #1: ONE single eval for all B particles
            mx.eval(lse_b, H_b, V_b, ws_mass_b, top1_ws_b, cand_ids_b, p_k_b)

            lse_l = lse_b.tolist()
            H_l = H_b.tolist()
            V_l = V_b.tolist()
            ws_l = ws_mass_b.tolist()
            t1_l = top1_ws_b.tolist()
            cids_all = cand_ids_b.tolist()
            pk_all = p_k_b.tolist()

            z_out_list = [
                z_b[bi]
                if done[bi]
                else self.sampler._build_word_boundary_logits(
                    z_b[bi],
                    float(lse_l[bi]),
                    cand_ids_b[bi],
                    cand_vals_b[bi],
                    p_k_b[bi],
                    float(H_l[bi]),
                    float(V_l[bi]),
                    float(ws_l[bi]),
                    bool(t1_l[bi]),
                    states[bi],
                    q_basis,
                    cfg,
                    rngs[bi],
                    allow_thermostat=(step >= resample_every),
                    prompt_stems=prompt_stems,
                    cids_list=cids_all[bi],
                    p_list_pre=pk_all[bi],
                )
                for bi in range(B)
            ]
            mx.random.seed(seed + step * 37)
            nxt_b = mx.random.categorical(mx.stack(z_out_list, axis=0))
            z_n = mx.take_along_axis(z_b, nxt_b[:, None], axis=-1)[:, 0]
            # SYNC #2: ONE single eval for all B sampled tokens
            mx.eval(nxt_b, z_n)

            nxts = [int(x) for x in nxt_b.tolist()]
            zn_l = z_n.tolist()
            nxt_ids = [eos_pad] * B
            step_surps = [0.0] * B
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
                step_surps[bi] = float(lse_l[bi] - zn_l[bi])
                newly_emitted.append(bi)

            if all(done):
                break

            # Pipeline overlap: launch ONE batched B=n_particles GPU forward pass asynchronously
            # BEFORE updating CPU particle states!
            t_in = mx.array([[tid] for tid in nxt_ids], dtype=mx.int32)
            z_batch = lm(t_in, cache=bcache)[:, -1, :].astype(mx.float32)
            mx.async_eval(z_batch)

            for bi in newly_emitted:
                toks_all[bi].append(nxt_ids[bi])
                surps_all[bi].append(step_surps[bi])
                self.sampler._update_state(states[bi], nxt_ids[bi], step_surps[bi])

            seg_len = (step + 1) - seg_start
            if seg_len >= resample_every and (step + 1) < max_new - 16:
                scores: list[tuple[float, int, np.ndarray | None]] = []
                for bi in range(B):
                    seg_t = toks_all[bi][seg_start:]
                    seg_s = surps_all[bi][seg_start:]
                    sc, vec = self._score_segment(
                        seg_t, seg_s, toks_all[bi], None,
                        is_first=(n_resamples == 0),
                        cfg=cfg, title_lo=title_lo,
                        topic_basis=topic_basis, prior_seg_vecs=prior_seg_vecs,
                    )
                    if done[bi] and len(toks_all[bi]) < max_new // 2:
                        sc -= 5.0
                    scores.append((sc, bi, vec))
                scores.sort(key=lambda x: -x[0])
                best_i = scores[0][1]
                second_i = scores[1][1] if (B >= 4 and scores[1][0] >= scores[0][0] - 0.75) else best_i
                # Keep top-1 majority (3 copies) + optional close runner-up (1 copy) for diversity
                keep_idx = [best_i] * (B - 1) + [second_i]
                idx_mx = mx.array(keep_idx, dtype=mx.int32)
                _filter_mlx_cache(bcache, idx_mx)
                z_batch = z_batch[idx_mx]
                mx.eval(z_batch)

                # Clone states & histories from winners
                old_states = states
                old_toks = toks_all
                old_surps = surps_all
                old_done = done
                states = [self.sampler._clone_state(old_states[k]) for k in keep_idx]
                for ni, k in enumerate(keep_idx):
                    # Preserve mid-sentence counters cleanly across non-paragraph resamples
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
                done = [old_done[k] for k in keep_idx]
                if scores[0][2] is not None:
                    prior_seg_vecs.append(scores[0][2])
                seg_start = step + 1
                n_resamples += 1

        # Pick best final particle
        best_bi = max(
            range(B),
            key=lambda bi: self._score_segment(
                toks_all[bi][seg_start:] or toks_all[bi][-48:],
                surps_all[bi][seg_start:] or surps_all[bi][-48:],
                toks_all[bi], None, is_first=False, cfg=cfg,
                title_lo=title_lo, topic_basis=topic_basis, prior_seg_vecs=prior_seg_vecs,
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
        seed: int = 42,
        max_new: int = 1000,
        title_hint: str = "",
        anchor_copy_text: str = "",
    ) -> dict[str, Any]:
        """Run batched B=2*n_particles Dual-Stream GRAIL-SC-SMC (pos + neg for all particles in ONE forward pass!)."""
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
        prompt_stems = self.sampler._extract_prompt_stems(f"{title_hint} {prompt_content}")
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
        seg_start = 0
        done = [False] * K
        prior_seg_vecs: list[np.ndarray] = []
        n_resamples = 0

        eos_pad = next(iter(self.sampler.eos_ids), 0)
        for step in range(max_new):
            if all(done):
                break
            mx.random.seed(seed + step * 37)
            nxts, step_surps, step_llrs = self.sampler._sample_batch_sc(
                zp_batch,
                zn_batch,
                states,
                q_basis,
                cfg,
                prompt_is_latin=prompt_is_latin,
                allow_thermostat=(step >= resample_every),
                prompt_stems=prompt_stems,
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

            # Pipeline overlap: launch ONE batched B=2*K GPU forward pass asynchronously
            # BEFORE updating CPU particle states!
            t_in = mx.array([[tid] for tid in (nxt_ids + nxt_ids)], dtype=mx.int32)
            z_all = lm(t_in, cache=bcache)[:, -1, :].astype(mx.float32)
            zp_batch = z_all[:K]
            zn_batch = z_all[K:]
            mx.async_eval(zp_batch, zn_batch)

            for bi in newly_emitted:
                toks_all[bi].append(nxt_ids[bi])
                surps_all[bi].append(step_surps[bi])
                llrs_all[bi].append(step_llrs[bi])
                self.sampler._update_state(states[bi], nxt_ids[bi], step_surps[bi], step_llrs[bi])

            seg_len = (step + 1) - seg_start
            if seg_len >= resample_every and (step + 1) < max_new - 16:
                scores: list[tuple[float, int, np.ndarray | None]] = []
                for bi in range(K):
                    sc, vec = self._score_segment(
                        toks_all[bi][seg_start:],
                        surps_all[bi][seg_start:],
                        toks_all[bi],
                        llrs_all[bi][seg_start:],
                        is_first=(n_resamples == 0),
                        cfg=cfg, title_lo=title_lo,
                        topic_basis=topic_basis, prior_seg_vecs=prior_seg_vecs,
                    )
                    if done[bi] and len(toks_all[bi]) < max_new // 2:
                        sc -= 5.0
                    scores.append((sc, bi, vec))
                scores.sort(key=lambda x: -x[0])
                best_i = scores[0][1]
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
                done = [old_done[k] for k in keep_k]
                if scores[0][2] is not None:
                    prior_seg_vecs.append(scores[0][2])
                seg_start = step + 1
                n_resamples += 1

        best_bi = max(
            range(K),
            key=lambda bi: self._score_segment(
                toks_all[bi][seg_start:] or toks_all[bi][-48:],
                surps_all[bi][seg_start:] or surps_all[bi][-48:],
                toks_all[bi],
                llrs_all[bi][seg_start:] or llrs_all[bi][-48:],
                is_first=False, cfg=cfg,
                title_lo=title_lo, topic_basis=topic_basis, prior_seg_vecs=prior_seg_vecs,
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
            "sub_clamps": states[best_bi]["sub_clamps"],
        }
