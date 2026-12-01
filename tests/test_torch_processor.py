"""Unit tests for the drop-in PyTorch / HuggingFace GRAIL and GRAIL-SC processors."""
from __future__ import annotations

import math
import unittest

import torch

from grail_sampler import (
    GrailConfig,
    GrailLogitsProcessor,
    GrailSCConfig,
    GrailSCLogitsProcessor,
    auto_document_frame,
    self_echo_score,
    stem_echo_score,
)
from grail_sampler.torch_processor import riemann_compose_torch


class _DummyTokenizer:
    eos_token_id = 0

    def __init__(self):
        self._vocab = {
            "<eos>": 0,
            " the": 1,
            " layer": 2,
            " layers": 3,
            " Layer": 4,
            "ing": 5,
            "ed": 6,
            "—": 7,
            "\n": 8,
            " however": 9,
            " rar-": 10,
            " est": 11,
            "est": 12,
            "ـ": 13,              # Arabic tatweel U+0640
            "你好": 14,            # CJK
            " apple": 15,
            " orchard": 16,
            ".": 17,
            "ĠâĢĶ": 18,           # Byte-level BPE " —"
            "Ø¨ÙĬÙĨ": 19,         # Byte-level BPE Arabic "بين"
            "ÙĢ": 20,             # Byte-level BPE Arabic tatweel "ـ"
            " manifestation": 21, # Latinate nominalization / RLHF bloat (word-start)
            " quantization": 22,  # Latinate nominalization that may appear in prompt
            "tion": 23,           # Mid-word suffix (MUST NOT be flagged in nom_mask)
            " paradigm": 24,      # RLHF bloat word (word-start)
            " drops": 25,         # Plain concrete word
            " not": 26,
            " merely": 27,
            ";": 28,
            " it": 29,
            ",": 30,
            " but": 31,
            " hangs": 32,
            ":": 33,
        }
        self._inv = {v: k for k, v in self._vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int]) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = []
        for k, v in self._vocab.items():
            if k.strip() and k.strip().lower() in text.lower():
                out.append(v)
        return out or [1]


def test_riemann_kl_trust_region() -> None:
    torch.manual_seed(0)
    z = torch.randn(64)
    huge_delta = torch.randn(64) * 50.0
    z_new = riemann_compose_torch(z, [(huge_delta, 10.0, False)], kl_budget=0.30)
    p = torch.softmax(z, dim=0)
    q = torch.softmax(z_new, dim=0)
    kl = float(torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).item())
    assert kl < 0.60  # 2nd-order Fisher radius sqrt(2*0.30) bounds exact KL tightly


def test_subword_split_and_word_boundary_unclipped() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(tok, w, prompt_text="layer apple", cfg=GrailConfig())

    # Mid-word distribution: top-1 is subword continuation "ing" (id=5), ws_mass < 0.20
    scores_mid = torch.full((1, V), -12.0)
    scores_mid[0, 5] = 4.0   # "ing"
    scores_mid[0, 6] = -1.0  # "ed" (p/p_max < 0.02 -> should be masked to -inf)
    scores_mid[0, 8] = 2.0   # "\n" -> should be masked mid-word
    out_mid = proc(torch.tensor([[1, 2]]), scores_mid)
    assert math.isinf(float(out_mid[0, 8].item())) and float(out_mid[0, 8].item()) < 0
    assert math.isinf(float(out_mid[0, 6].item())) and float(out_mid[0, 6].item()) < 0
    assert proc.state["sub_clamps"] == 1

    # Word-boundary distribution: tail must remain finite (ZERO truncation!)
    scores_ws = torch.full((1, V), -8.0)
    scores_ws[0, 15] = 2.0  # " apple"
    scores_ws[0, 16] = 1.5  # " orchard"
    out_ws = proc(torch.tensor([[1, 2, 5]]), scores_ws)
    assert torch.all(torch.isfinite(out_ws[0]))
    # Literal AND byte-level BPE non-Latin tokens (13, 14, 19, 20) suppressed on Latin prompt
    for nl_id in (13, 14, 19, 20):
        assert float(out_ws[0, nl_id].item()) < float(scores_ws[0, nl_id].item()) - 5.0
    # Byte-level BPE em-dash token (18 = "ĠâĢĶ") detected in emdash_mask
    assert bool(proc.tbl.emdash_mask[18].item()) is True


def test_morphological_stem_anti_echo_and_guards() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(tok, w, prompt_text="apple orchard", cfg=GrailConfig())
    assert proc.tbl.stem5_by_tid[2] == "layer"
    assert proc.tbl.stem5_by_tid[3] == "layer"
    assert proc.tbl.stem5_by_tid[4] == "layer"

    # Simulate emitting " rar-" (id=10) -> leading space token " est" (id=11) penalized vs "est" (id=12)
    proc._prompt_len = 1
    proc._ingest_last_token(10)
    assert proc.state["prev_alpha_hyphen"] is True
    scores = torch.zeros((1, V))
    scores[0, 11] = 3.0
    scores[0, 12] = 3.0
    out = proc._transform_1d(scores[0])
    assert float(out[11].item()) < float(out[12].item()) - 3.0

    # Em-dash cooldown penalizes byte-level BPE "ĠâĢĶ" (id=18) too
    proc._ingest_last_token(7)
    assert proc.state["emdash_cool"] == 60
    scores_em = torch.zeros(V)
    scores_em[15] = 3.0
    scores_em[18] = 2.0
    out_em = proc._transform_1d(scores_em)
    assert float(out_em[18].item()) < 0.5


def test_adaptive_cliff_xtc_phase_gating() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(use_stem_anti_echo=False, use_phave_xtc=False, adaptive_cliff_xtc=True),
    )
    z = torch.full((V,), -6.0)
    z[15] = 3.0   # " apple"
    z[16] = 1.7   # " orchard"
    z[2] = 0.0    # " layer"

    # Vibrant stream -> adaptive Cliff-Flip stays OFF -> gap z[15]-z[16] unchanged
    proc.state["surp_win"] = [2.2] * 16 + [5.5] * 4
    out_vib = proc._transform_1d(z)
    assert abs(float(out_vib[15] - out_vib[16]) - 1.3) < 1e-4

    # Flat RLHF stream -> adaptive Cliff-Flip ACTIVATES -> gap narrows
    proc.state["surp_win"] = [1.5] * 20
    out_flat = proc._transform_1d(z)
    assert float(out_flat[15] - out_flat[16]) < 0.9


def test_two_sided_goldilocks_thermostat() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False,
            use_cliff_flip=False,
            use_phave_xtc=False,
            flat_temp_boost=0.20,
            hot_temp_cool=0.12,
        ),
    )
    z = torch.full((V,), -4.0)
    z[15] = 4.0
    z[16] = 2.0
    # Neutral window (s_bar=2.45, r5_bar=16.7%) -> eff_temp == 1.0 -> gap == 2.0
    proc.state["surp_win"] = [1.90] * 25 + [5.20] * 5
    out_mid = proc._transform_1d(z)
    assert abs(float(out_mid[15] - out_mid[16]) - 2.0) < 1e-4

    # Flat valley (s_bar=1.00) -> eff_temp == 1.20 -> gap shrinks to 2.0 / 1.20
    proc.state["surp_win"] = [1.00] * 30
    out_flat = proc._transform_1d(z)
    assert abs(float(out_flat[15] - out_flat[16]) - (2.0 / 1.20)) < 1e-3

    # Hot drift (s_bar=3.33) -> eff_temp == 0.88 -> gap sharpens to 2.0 / 0.88
    proc.state["surp_win"] = [3.33] * 30
    out_hot = proc._transform_1d(z)
    assert abs(float(out_hot[15] - out_hot[16]) - (2.0 / 0.88)) < 1e-3


def test_anti_nominalization_spectral_filter_and_prompt_exemption() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    # Prompt explicitly mentions "quantization" -> " quantization" (22) MUST be exempt!
    # " manifestation" (21) and " paradigm" (24) MUST be penalized; mid-word "tion" (23) MUST NOT be flagged.
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="Why four-bit quantization breaks attention",
        cfg=GrailConfig(
            use_stem_anti_echo=False,
            use_cliff_flip=False,
            use_phave_xtc=False,
            anti_nominalization=0.80,
        ),
    )
    assert 21 in proc.tbl.nom_tids
    assert 22 in proc.tbl.nom_tids
    assert 24 in proc.tbl.nom_tids
    assert 23 not in proc.tbl.nom_tids  # mid-word subword never marked
    assert 25 not in proc.tbl.nom_tids  # plain word never marked

    z = torch.full((V,), -6.0)
    z[21] = 2.5  # " manifestation" (non-prompt bloat)
    z[22] = 2.5  # " quantization" (prompt-exempt!)
    z[24] = 2.5  # " paradigm" (non-prompt bloat)
    z[25] = 2.5  # " drops" (plain word)
    out = proc._transform_1d(z)
    # Non-prompt nominalizations dropped relative to plain word AND prompt term
    assert float(out[21].item()) < float(out[25].item()) - 0.3
    assert float(out[24].item()) < float(out[25].item()) - 0.3
    # Prompt term (" quantization") stays equal to plain word (" drops")!
    assert abs(float(out[22].item()) - float(out[25].item())) < 1e-4


def test_grail_sc_jsd_gate_eos_and_stateful_ingest() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    sc = GrailSCLogitsProcessor(
        tok, w, prompt_text="four-bit quantization",
        cfg=GrailSCConfig(anti_nominalization=0.70, hot_temp_cool=0.12),
        anchor_copy_text="the apple orchard",
    )

    # Identical distributions without bloat -> JSD == 0 -> exact no-op on English tokens
    z = torch.full((V,), -6.0)
    z[15] = 3.0
    z[16] = 2.0
    z_out, gate = sc.step_logits(z, z.clone())
    assert gate < 1e-4
    assert abs(float(z_out[15].item()) - 3.0) < 1e-4

    # Divergent distributions -> EOS (id=0) exempt; token 15 boosted over token 16
    zp = torch.full((V,), -4.0)
    zn = torch.full((V,), -4.0)
    zp[0] = 2.5
    zn[0] = -3.0
    zp[15] = 3.0
    zn[15] = 0.0
    zp[16] = 0.5
    zn[16] = 3.0
    z_out2, gate2 = sc.step_logits(zp, zn)
    assert gate2 > 0.5
    assert float(z_out2[15].item() - z_out2[16].item()) > float(zp[15].item() - zp[16].item())

    # Stateful ingest: anchor-copy trigram blocker after [1 (" the"), 15 (" apple")] blocks 16 (" orchard")
    sc.ingest(1)
    sc.ingest(15)
    z3 = torch.full((V,), -4.0)
    z3[16] = 3.0
    z3[25] = 3.0
    z_out3, _ = sc.step_logits(z3, z3.clone())
    assert float(z_out3[16].item()) < float(z_out3[25].item()) - 8.0

    # Anti-nominalization inside GrailSCLogitsProcessor respects prompt exemption
    sc.reset()
    z4 = torch.full((V,), -6.0)
    z4[21] = 2.5  # " manifestation" (penalized)
    z4[22] = 2.5  # " quantization" (prompt-exempt)
    z4[25] = 2.5  # " drops" (plain)
    z_out4, _ = sc.step_logits(z4, z4.clone())
    assert float(z_out4[21].item()) < float(z_out4[25].item()) - 0.3
    assert abs(float(z_out4[22].item()) - float(z_out4[25].item())) < 1e-4


def test_level2_hypotactic_and_copy_blocker() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            hypotactic_cadence=True, semantic_velocity=True,
        ),
        anchor_copy_text="the apple orchard",
    )
    proc._prompt_len = 1
    proc._ingest_last_token(1)
    proc._ingest_last_token(15)
    z = torch.full((V,), -4.0)
    z[16] = 3.0  # " orchard" (3rd token of anchor trigram)
    z[2] = 3.0   # " layer" (clean)
    out = proc._transform_1d(z)
    assert float(out[16].item()) < float(out[2].item()) - 10.0

    proc.state["cur_sent_words"] = 7
    proc.state["last_two_ids"] = ()
    z2 = torch.full((V,), -4.0)
    z2[16] = 2.0
    z2[17] = 2.0  # "."
    out2 = proc._transform_1d(z2)
    assert float(out2[17].item()) < float(out2[16].item()) - 0.5


def test_neg_inf_preservation_padded_vocab_and_anti_nom_guard() -> None:
    tok = _DummyTokenizer()
    tok.eos_token_id = [0, 8]  # list-typed eos_token_id (e.g. Llama 3 / Gemma 4)
    V = len(tok.get_vocab())

    # 1. -inf logits from upstream HuggingFace LogitsProcessor must NEVER turn into NaN!
    proc = GrailLogitsProcessor(tok, lm_head_weight=None, prompt_text="apple orchard", cfg=GrailConfig.goldilocks())
    z_pad = torch.full((V + 16,), -4.0)  # Padded lm_head larger than tokenizer vocab
    z_pad[15] = 3.0
    z_pad[16] = 2.0
    z_pad[2] = float("-inf")
    z_pad[V + 5] = float("-inf")
    out = proc._transform_1d(z_pad)
    assert not bool(torch.any(torch.isnan(out)).item())
    assert math.isinf(float(out[2].item())) and float(out[2].item()) < 0
    assert math.isinf(float(out[V + 5].item())) and float(out[V + 5].item()) < 0

    # 2. GrailSCLogitsProcessor: -inf preserved AND anti_nominalization uses raw p_max even if top-1 is guarded ("\n")
    sc = GrailSCLogitsProcessor(
        tok, lm_head_weight=None, prompt_text="apple orchard",
        cfg=GrailSCConfig(anti_nominalization=0.70, min_para_words=35),
    )
    sc.state["cur_para_words"] = 5  # triggers -10.0 guard on "\n" (id=8)
    zp = torch.full((V + 8,), -10.0)
    zp[8] = 6.0             # "\n" is raw top-1 (will be guarded by -10.0 in z_mod)
    zp[15] = 1.0            # " apple"
    zp[21] = -5.0           # " manifestation" has raw p/p_max = exp(-11) << 0.0005 -> MUST NOT be penalized!
    zp[3] = float("-inf")
    z_out, _ = sc.step_logits(zp, zp.clone())
    assert not bool(torch.any(torch.isnan(z_out)).item())
    assert math.isinf(float(z_out[3].item())) and float(z_out[3].item()) < 0
    # Token 21 was far below 0.0005 * raw_p_max, so delta relative to -10.0 baseline should stay ~0
    assert abs(float(z_out[21].item()) - (-5.0)) < 1e-3


def test_anti_antithesis_state_machine_and_reset() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            anti_antithesis=1.0,
        ),
    )
    proc._prompt_len = 1

    # Stage 1: right after " not" (26) -> " merely" (27) penalized vs " drops" (25)
    proc._ingest_last_token(26)
    z1 = torch.full((V,), -6.0)
    z1[27] = 2.5  # " merely"
    z1[25] = 2.5  # " drops"
    out1 = proc._transform_1d(z1)
    assert float(out1[27].item()) < float(out1[25].item()) - 0.5

    # Stage 2: inside negated clause -> ";" (28) itself is mildly damped; after ";", " it" (29) is penalized vs " hangs" (32)
    proc._ingest_last_token(15)  # " apple" (neg_sent_age -> 1)
    z_semi = torch.full((V,), -6.0)
    z_semi[28] = 2.5  # ";"
    z_semi[25] = 2.5  # " drops"
    out_semi = proc._transform_1d(z_semi)
    assert float(out_semi[28].item()) < float(out_semi[25].item()) - 0.5

    proc._ingest_last_token(28)  # ";" (just_semi_pivot -> True)
    z2 = torch.full((V,), -6.0)
    z2[29] = 2.5  # " it"
    z2[32] = 2.5  # " hangs"
    out2 = proc._transform_1d(z2)
    assert float(out2[29].item()) < float(out2[32].item()) - 0.6

    # Stage 3: after negated clause + "," (30) -> " but" (31) penalized vs " drops" (25)
    proc._ingest_last_token(16)  # " orchard"
    proc._ingest_last_token(30)  # ","
    z3 = torch.full((V,), -6.0)
    z3[31] = 2.5  # " but"
    z3[25] = 2.5  # " drops"
    out3 = proc._transform_1d(z3)
    assert float(out3[31].item()) < float(out3[25].item()) - 0.5

    # Quote exemption: inside quotes, antithesis guard stays silent
    proc.state["in_quotes"] = True
    out_q = proc._transform_1d(z3)
    assert abs(float(out_q[31].item()) - float(out_q[25].item())) < 1e-4
    proc.state["in_quotes"] = False

    # Stage 4: after sentence end "." (17) -> state resets, "," + " but" is NOT penalized!
    proc._ingest_last_token(17)
    proc._ingest_last_token(15)
    proc._ingest_last_token(30)
    out4 = proc._transform_1d(z3)
    assert abs(float(out4[31].item()) - float(out4[25].item())) < 1e-4

    # Stage 5: explicit proc.reset() clears armed negation state completely
    proc._ingest_last_token(26)
    assert proc.state["prev_was_neg"] is True and proc.state["neg_sent_age"] == 0
    proc.reset()
    assert proc.state["prev_was_neg"] is False and proc.state["neg_sent_age"] == -1
    out_rst = proc._transform_1d(z1)
    assert abs(float(out_rst[27].item()) - float(out_rst[25].item())) < 1e-4

    # Regex counter parity (including uncontracted "does not X; it Y")
    from grail_sampler import antithesis_count
    assert antithesis_count("It does not circulate; it hangs.") == 1
    assert antithesis_count("The difference is not just software logic; it is silicon.") == 1
    assert antithesis_count("B-trees keep hot pages close together in RAM.") == 0


def test_presets_and_helpers() -> None:
    g_gold = GrailConfig.goldilocks()
    assert g_gold.flat_temp_boost == 0.20 and g_gold.hot_temp_cool == 0.12 and g_gold.adaptive_cliff_xtc is True
    g_min = GrailConfig.minimal_goldilocks()
    assert g_min.use_cliff_flip is False and g_min.use_phave_xtc is False
    g_st = GrailConfig.stock_technical()
    assert g_st.anti_nominalization > 0.0
    sc_st = GrailSCConfig.stock_technical()
    assert sc_st.anti_nominalization > 0.0 and sc_st.hot_temp_cool > 0.0

    doc = auto_document_frame("Write an essay titled 'Airport Lounges' about solitary gates.", "Airport Lounges")
    assert "Airport Lounges" in doc and "solitary gates" in doc
    notes = auto_document_frame("Write a technical essay titled 'KV-Cache' about RoPE phase.", "KV-Cache", style="notes")
    assert notes.startswith("# KV-Cache") and "Working notes:" in notes
    assert stem_echo_score("layer layers layering layer " * 10) > 0.8
    assert self_echo_score("short text") == 0.0


def test_v07_syntax_echo_surprisal_wave_proj_dim_and_psd() -> None:
    from grail_sampler import surprisal_psd_metrics

    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 32)
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            anti_syntax_echo=1.0, surprisal_wave=1.0,
        ),
        proj_dim=8,
    )
    # 1. Johnson-Lindenstrauss proj_dim=8 reduces [V, 32] -> [V, 8] with unit L2 row norms
    assert proc.lm_norm is not None and tuple(proc.lm_norm.shape) == (V, 8)
    norms = torch.norm(proc.lm_norm, dim=-1)
    assert torch.allclose(norms, torch.ones(V), atol=1e-4)

    # 2. anti_syntax_echo: open two sentences with " the" (id=1, DET), then verify " the" < " it" (id=29, PRON) at sent start
    proc._prompt_len = 1
    for _ in range(2):
        proc._ingest_last_token(1)   # " the" (sent_tok_pos==0 -> records DET)
        proc._ingest_last_token(15)  # " apple"
        proc._ingest_last_token(17)  # "." (resets sent_tok_pos to 0)
    z = torch.full((V,), -6.0)
    z[1] = 2.5   # " the" (DET, repeated 2x)
    z[29] = 2.5  # " it" (PRON, 0x)
    out_start = proc._transform_1d(z)
    assert float(out_start[1].item()) < float(out_start[29].item()) - 0.15

    # Quote exemption: inside quotes, anti_syntax_echo stays silent
    proc.state["in_quotes"] = True
    out_q = proc._transform_1d(z)
    assert abs(float(out_q[1].item()) - float(out_q[29].item())) < 1e-4
    proc.state["in_quotes"] = False

    # 3. surprisal_wave: clause pivot (sent_tok_pos==0 -> T=1.08) has smaller top-gap than mid-clause (pos=10 -> T=0.95)
    proc2 = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            use_cadence=False, use_thermostat=False, surprisal_wave=1.0,
        ),
    )
    zw = torch.full((V,), -6.0)
    zw[15] = 4.0
    zw[16] = 2.0
    out_pivot = proc2._transform_1d(zw)
    gap_pivot = float((out_pivot[15] - out_pivot[16]).item())
    proc2.state["sent_tok_pos"] = 10
    proc2.state["clause_tok_pos"] = 10
    out_mid = proc2._transform_1d(zw)
    gap_mid = float((out_mid[15] - out_mid[16]).item())
    assert gap_pivot < gap_mid - 0.15

    # 4. surprisal_psd_metrics: smooth wave has higher acf1 & low_high_ratio than alternating noise
    smooth_wave = [2.5 + 1.5 * math.sin(2 * math.pi * i / 16.0) for i in range(64)]
    alt_noise = [2.5 + (1.5 if i % 2 == 0 else -1.5) for i in range(64)]
    m_smooth = surprisal_psd_metrics(smooth_wave)
    m_alt = surprisal_psd_metrics(alt_noise)
    assert m_smooth["acf1"] > 0.7 and m_alt["acf1"] < -0.7
    assert m_smooth["low_high_ratio"] > m_alt["low_high_ratio"] * 10.0


def test_v08_tail_floor_and_probe_temp() -> None:
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)

    # 1. tail_floor_nats=9.5 preserves 5-9 nat Goldilocks tokens while masking >9.5 nat glitches to -inf
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            tail_floor_nats=9.5,
        ),
    )
    z = torch.full((V,), -12.0)  # 16 nats below top-1 -> masked
    z[15] = 4.0                  # top-1 (" apple")
    z[16] = -2.5                 # 6.5 nats below top-1 -> MUST stay finite!
    z[25] = -4.5                 # 8.5 nats below top-1 -> MUST stay finite!
    z[32] = -6.0                 # 10.0 nats below top-1 -> MUST be masked to -inf!
    out = proc._transform_1d(z)
    assert not bool(torch.any(torch.isnan(out)).item())
    assert math.isfinite(float(out[15].item()))
    assert math.isfinite(float(out[16].item()))
    assert math.isfinite(float(out[25].item()))
    assert math.isinf(float(out[32].item())) and float(out[32].item()) < 0

    # 2. probe_temp=1.25 equalizes JSD sensitivity in low-entropy peaks (H < 0.95) and stays -inf safe
    sc_base = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig(alpha=0.80, jsd_tau=0.20, probe_temp=1.0, tail_floor_nats=9.5),
    )
    sc_eq = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig(alpha=0.80, jsd_tau=0.20, probe_temp=1.25, tail_floor_nats=9.5),
    )
    zp = torch.full((V,), -12.0)
    zn = torch.full((V,), -12.0)
    zp[15] = 5.0   # sharp peak (H << 0.95)
    zn[15] = 5.0
    zp[16] = 2.0   # richer secondary option favored in pos vs neg
    zn[16] = -2.0
    zp[2] = float("-inf")
    zn[2] = float("-inf")
    out_b, g_b = sc_base.step_logits(zp, zn)
    out_e, g_e = sc_eq.step_logits(zp, zn)
    assert not bool(torch.any(torch.isnan(out_e)).item())
    assert math.isinf(float(out_e[2].item())) and float(out_e[2].item()) < 0
    assert g_e > g_b  # Temperature-equalized JSD gate wakes up faster in sharp RLHF peaks

    # 3. v0.9.0 preset, colon/semicolon cooldown, editorial frame, & web-artifact checks
    g_gold = GrailConfig.goldilocks()
    assert g_gold.tail_floor_nats == 9.5 and g_gold.anti_syntax_echo == 0.6 and g_gold.colon_semi_cooldown_steps == 28
    sc_st = GrailSCConfig.stock_technical()
    assert sc_st.tail_floor_nats == 9.5 and sc_st.probe_temp == 1.25 and sc_st.neg_refresh_window == 96 and sc_st.colon_semi_cooldown_steps == 28

    proc_cs = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            colon_semi_cooldown_steps=28,
        ),
    )
    proc_cs._prompt_len = 1
    proc_cs._ingest_last_token(33)  # ":" arms colon_semi_cool
    assert proc_cs.state["colon_semi_cool"] == 28
    z_cs = torch.full((V,), -6.0)
    z_cs[15] = 2.5   # " apple"
    z_cs[33] = 2.5   # ":"
    z_cs[28] = 2.5   # ";"
    out_cs = proc_cs._transform_1d(z_cs)
    assert float(out_cs[33].item()) < float(out_cs[15].item()) - 1.0
    assert float(out_cs[28].item()) < float(out_cs[15].item()) - 1.0

    from grail_sampler import WEB_ARTIFACT_RE
    assert WEB_ARTIFACT_RE.search("In the above animation, B-tree pages stay warm.") is not None
    assert WEB_ARTIFACT_RE.search("Rewrite the above abstract in CVPR style.") is not None
    assert WEB_ARTIFACT_RE.search("Boredom isn't quite like sleepiness.") is None
    ed = auto_document_frame("Explain B-tree locality.", "B-Tree Page Locality", style="editorial")
    assert ed == "B-Tree Page Locality\n\n"


def test_v010_cross_frame_control_ban_and_fp16_proj() -> None:
    from grail_sampler import REASONING_CONTROL_TOKENS, build_cross_frame_prompts

    class _CtrlTok(_DummyTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.bos_token_id = 99
            self._vocab["<bos>"] = 99
            self._vocab["<think>"] = 34
            self._vocab["<|im_start|>"] = 35

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    tok = _CtrlTok()
    pos_str, pos_ids, neg_ids = build_cross_frame_prompts(
        tok, "Explain wild yeast in sourdough.", title_hint="Wild Yeast in Hearth Bread"
    )
    assert pos_str == "Wild Yeast in Hearth Bread\n\n"
    assert pos_ids[0] == 99  # <bos> prepended automatically when tokenizer defines bos_token_id
    assert len(neg_ids) > 0
    assert "<think>" in REASONING_CONTROL_TOKENS

    V = 100
    w = torch.randn(V, 32)
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig.goldilocks(), proj_dim=16, lm_dtype=torch.float16,
    )
    assert proc.lm_norm is not None and proc.lm_norm.dtype == torch.float16 and proc.lm_norm.shape == (V, 16)
    z = torch.full((V,), -4.0)
    z[15] = 2.0
    z[34] = 8.0  # <think> must be masked to -inf
    z[35] = 8.0  # <|im_start|> must be masked to -inf
    out = proc._transform_1d(z)
    assert torch.isneginf(out[34]) and torch.isneginf(out[35])
    assert torch.isfinite(out[15])

    sc = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig.stock_technical(), proj_dim=16, lm_dtype=torch.float16,
    )
    assert sc.lm_norm is not None and sc.lm_norm.dtype == torch.float16
    out_sc, _ = sc.step_logits(z, z.clone())
    assert torch.isneginf(out_sc[34]) and torch.isneginf(out_sc[35])
    assert torch.isfinite(out_sc[15])


def test_v011_surge_dualfail_inturn_and_gram_riemann() -> None:
    from grail_sampler import (
        ABSTRACT_OPENER_RE,
        build_cross_frame_prompts,
        build_inturn_contrast_prompts,
    )

    class _ChatTok(_DummyTokenizer):
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return "\n".join(f"{m['role']}:{m['content']}" for m in msgs) + "\nassistant:"

    tok = _ChatTok()
    _, _, neg_chat = build_cross_frame_prompts(tok, "Explain B-trees.", title_hint="B-Trees", neg_style="chat")
    _, _, neg_dual = build_cross_frame_prompts(tok, "Explain B-trees.", title_hint="B-Trees", neg_style="chat_textbook")
    assert len(neg_dual) >= len(neg_chat)

    pos_it, neg_it = build_inturn_contrast_prompts(tok, "Explain B-trees.", title_hint="B-Trees")
    assert len(pos_it) > 0 and len(neg_it) > 0

    assert ABSTRACT_OPENER_RE.search("This paper reveals two hidden failures.") is not None
    assert ABSTRACT_OPENER_RE.search("We provide analytic bounds on perplexity.") is not None
    assert ABSTRACT_OPENER_RE.search("The low hum of the building exists just before you step inside.") is None

    # Opening Alpha Surge: step 0 applies larger contrastive shift than step 30 (after decay window)
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    sc = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig(alpha=0.60, opening_alpha_boost=0.50, opening_alpha_steps=20, kl_budget=1.5),
    )
    zp = torch.full((V,), -4.0)
    zn = torch.full((V,), -4.0)
    zp[15], zn[15] = 2.0, 0.0
    zp[16], zn[16] = 1.5, 3.0
    zp[2], zn[2] = 1.0, 1.0
    out_early, _ = sc.step_logits(zp, zn)
    gap_early = float((out_early[15] - out_early[16]).item())
    sc.state["total_steps"] = 30
    out_late, _ = sc.step_logits(zp, zn)
    gap_late = float((out_late[15] - out_late[16]).item())
    assert gap_early > gap_late + 0.05

    # Gram-matrix riemann_compose_torch handles duplicate & zero deltas without NaN
    z_r = torch.randn(32)
    d1, d2 = torch.randn(32), torch.randn(32)
    out_r = riemann_compose_torch(
        z_r, [(d1, 1.0, False), (2.0 * d1, 0.5, False), (torch.zeros(32), 0.7, False), (d2, 0.8, True)], kl_budget=0.25
    )
    assert torch.all(torch.isfinite(out_r))


def test_v012_reset_turn_verify_draft_batch_jinja_fallback_and_cli() -> None:
    from grail_sampler import build_cross_frame_prompts, build_inturn_contrast_prompts
    from grail_sampler.cli import build_parser

    # 1. reset_turn preserves long-horizon anti-echo memory (ema_slow, recent_content) while resetting sentence/quote state
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)
    proc = GrailLogitsProcessor(tok, w, prompt_text="apple orchard", cfg=GrailConfig.goldilocks())
    proc._prompt_len = 2
    proc._ingest_last_token(15)  # " apple"
    proc._ingest_last_token(16)  # " orchard"
    proc.state["in_quotes"] = True
    proc.state["cur_sent_words"] = 12
    proc.state["neg_sent_age"] = 3
    proc.state["just_semi_pivot"] = True
    assert proc.state["ema_slow"] is not None and len(proc.state["recent_content"]) >= 2

    proc.reset_turn(new_prompt_text="quantization layer")
    assert proc._prompt_len is None
    assert proc.state["in_quotes"] is False
    assert proc.state["cur_sent_words"] == 0
    assert proc.state["neg_sent_age"] == -1
    assert proc.state["just_semi_pivot"] is False
    assert proc.state["ema_slow"] is not None
    assert len(proc.state["recent_content"]) >= 2
    assert "quant" in proc.prompt_stems

    sc = GrailSCLogitsProcessor(tok, w, prompt_text="apple orchard", cfg=GrailSCConfig.stock_technical())
    sc.ingest(15)
    sc.ingest(16)
    sc.state["in_quotes"] = True
    sc.state["cur_sent_words"] = 9
    sc.reset_turn(new_prompt_text="quantization layer")
    assert sc.state["in_quotes"] is False
    assert sc.state["cur_sent_words"] == 0
    assert sc.state["ema_slow"] is not None
    assert len(sc.state["recent_content"]) >= 2

    # 2. verify_draft_batch: exact acceptance when draft matches peaked GRAIL target, rejection + bonus when mismatched
    proc_v = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False),
    )
    proc_v.rng.manual_seed(7)
    seq_logits = torch.full((4, V), -12.0)
    seq_logits[0, 15] = 8.0   # " apple"
    seq_logits[1, 16] = 8.0   # " orchard"
    seq_logits[2, 25] = 8.0   # " drops"
    seq_logits[3, 32] = 8.0   # " hangs"
    q_match = torch.softmax(seq_logits[:3], dim=-1)
    acc, bonus, n_acc = proc_v.verify_draft_batch(seq_logits, [15, 16, 25], draft_probs_seq=q_match)
    assert acc == [15, 16, 25] and n_acc == 3 and bonus == 32

    # Rejection case: draft proposes wrong token (id=24) with q=0.99 at step 1 -> rejected, residual samples id=16
    proc_v.reset()
    q_bad = torch.full((3, V), 1e-6)
    q_bad[0, 15] = 0.99
    q_bad[1, 24] = 0.99
    q_bad[2, 25] = 0.99
    q_bad = q_bad / q_bad.sum(dim=-1, keepdim=True)
    acc2, bonus2, n_acc2 = proc_v.verify_draft_batch(seq_logits, [15, 24, 25], draft_probs_seq=q_bad)
    assert acc2 == [15] and n_acc2 == 1 and bonus2 == 16

    # Deterministic draft (draft_probs_seq=None): rejected token must be excluded from residual distribution
    proc_v.reset()
    seq_det = torch.full((2, V), -12.0)
    seq_det[0, 15] = 0.0   # p ~ 0.0067
    seq_det[0, 16] = 5.0   # p ~ 0.9933
    seq_det[1, 25] = 8.0
    acc3, bonus3, n_acc3 = proc_v.verify_draft_batch(seq_det, [15], draft_probs_seq=None)
    assert acc3 == [] and n_acc3 == 0 and bonus3 == 16

    # 2b. GrailSCLogitsProcessor.ingest() must record exact pre-mutation zp surprisal (not post-scatter logits)
    sc_surp = GrailSCLogitsProcessor(tok, w, prompt_text="apple orchard", cfg=GrailSCConfig.stock_technical())
    zp_s = torch.full((V,), -4.0)
    zn_s = torch.full((V,), -4.0)
    zp_s[15], zn_s[15] = 3.0, -2.0
    zp_s[16], zn_s[16] = 2.5, 4.0
    sb = sc_surp._static_bias[:V]
    expected_surp = float((torch.logsumexp(zp_s + sb, dim=-1) - (zp_s + sb)[15]).item())
    sc_surp.step_logits(zp_s, zn_s)
    sc_surp.ingest(15)
    assert abs(sc_surp.state["surp_win"][-1] - expected_surp) < 1e-4

    # 3. Jinja TemplateError fallback when tokenizer rejects role='system'
    class _NoSystemTemplateTok(_DummyTokenizer):
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
            if any(m.get("role") == "system" for m in msgs):
                raise RuntimeError("System role not supported by template")
            return "[USER]" + msgs[0]["content"] + "[/USER]"

    ns_tok = _NoSystemTemplateTok()
    _, _, neg_ids = build_cross_frame_prompts(ns_tok, "Explain apple orchards", title_hint="Orchards", neg_style="chat_textbook")
    assert len(neg_ids) > 0
    pos_it, neg_it = build_inturn_contrast_prompts(ns_tok, "Explain apple orchards", title_hint="Orchards")
    assert len(pos_it) > 0 and len(neg_it) > 0

    # 4. CLI parser smoke test
    args = build_parser().parse_args([
        "--model", "Qwen3.6-35B",
        "--draft-model", "Qwen3-4B",
        "--prompt", "Explain B-trees.",
        "--compare-minp",
    ])
    assert args.model == "Qwen3.6-35B" and args.draft_model == "Qwen3-4B" and args.compare_minp is True


def test_v013_eos_guard_byline_guard_and_generate_sc() -> None:
    from types import SimpleNamespace
    from grail_sampler import generate_sc

    class _BylineTok(_DummyTokenizer):
        def __init__(self):
            super().__init__()
            self._vocab[" By"] = 34
            self._vocab["|"] = 35
            self._vocab[" Posted"] = 36
            self._inv[34] = " By"
            self._inv[35] = "|"
            self._inv[36] = " Posted"

    tok = _BylineTok()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)

    # 1. min_tokens_before_eos masks EOS until threshold is reached; anti_byline_opener suppresses By/Posted/| on steps 0..2
    proc = GrailLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailConfig(
            use_stem_anti_echo=False, use_cliff_flip=False, use_phave_xtc=False,
            min_tokens_before_eos=3, anti_byline_opener=True,
        ),
    )
    z = torch.full((V,), -4.0)
    z[0] = 6.0   # <eos>
    z[15] = 3.0  # " apple"
    z[34] = 3.0  # " By"
    z[35] = 3.0  # "|"
    z[36] = 3.0  # " Posted"
    out0 = proc._transform_1d(z)
    assert torch.isneginf(out0[0])
    assert float(out0[34].item()) < float(out0[15].item()) - 3.5
    assert float(out0[35].item()) < float(out0[15].item()) - 3.5
    assert float(out0[36].item()) < float(out0[15].item()) - 3.5

    # After 5 steps, EOS is finite again and byline penalty is OFF
    proc.state["total_steps"] = 5
    out5 = proc._transform_1d(z)
    assert torch.isfinite(out5[0])
    assert abs(float(out5[34].item()) - float(out5[15].item())) < 1e-3

    # Same on GrailSCLogitsProcessor
    sc = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig(min_tokens_before_eos=2, anti_byline_opener=True),
    )
    out_sc0, _ = sc.step_logits(z, z.clone())
    assert torch.isneginf(out_sc0[0])
    assert float(out_sc0[36].item()) < float(out_sc0[15].item()) - 3.5
    sc.state["total_steps"] = 2
    out_sc2, _ = sc.step_logits(z, z.clone())
    assert torch.isfinite(out_sc2[0])

    # 2. generate_sc() batched B=2 PyTorch helper with mismatched prompt lengths (len=2 vs len=5)
    class _MockCausalLM(torch.nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab_size, 16)
            self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def get_output_embeddings(self):
            return self.emb

        def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=True):
            self.calls.append((tuple(input_ids.shape), tuple(attention_mask.shape)))
            B, T = input_ids.shape
            logits = torch.full((B, T, V), -6.0)
            logits[0, -1, 15] = 4.0   # pos favors " apple"
            logits[0, -1, 16] = 2.0
            logits[1, -1, 16] = 4.0   # neg favors " orchard"
            logits[1, -1, 15] = 0.0
            new_past = (past_key_values or 0) + T
            return SimpleNamespace(logits=logits, past_key_values=new_past)

    mock_m = _MockCausalLM(V)
    res = generate_sc(
        mock_m, tok,
        pos_ids=[1, 15],
        neg_ids=[1, 2, 3, 4, 16],
        prompt_text="apple orchard",
        cfg=GrailSCConfig(min_tokens_before_eos=4, anti_byline_opener=True),
        max_new_tokens=6,
        proj_dim=16,
        seed=42,
    )
    assert len(res["token_ids"]) == 6
    assert mock_m.calls[0] == ((2, 5), (2, 5))   # left-padded prefill to max(2, 5) = 5
    assert mock_m.calls[1] == ((2, 1), (2, 6))   # batched B=2 decode step with attn_mask len 6
    assert "stem_echo" in res and "rare5_pct" in res and res["tok_s"] > 0


def test_v014_asymmetric_plausibility_gate_and_generate_draft_sc() -> None:
    from types import SimpleNamespace
    from grail_sampler import generate_draft_sc

    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    w = torch.randn(V, 16)

    # 1. Asymmetric plausibility gate (boost_min_p=0.05):
    # - Token 15 (" apple"): top-1 (p_max), penalized by neg -> negative suppression MUST fire
    # - Token 16 (" orchard"): plausible (p >= 0.05 * p_max), boosted by contrast -> positive boost MUST fire
    # - Token 25 (" drops"): implausible (p << 0.05 * p_max), neg is super low -> positive boost MUST be blocked!
    zp = torch.full((V,), -10.0)
    zn = torch.full((V,), -10.0)
    zp[15], zn[15] = 4.0, 6.0   # top-1 cliché (suppressed)
    zp[16], zn[16] = 2.0, -4.0  # plausible candidate (p ~ 0.13 * p_max -> boosted)
    zp[25], zn[25] = -2.0, -9.0 # implausible candidate (p ~ 0.0025 * p_max -> boost blocked!)
    zp[32], zn[32] = -2.0, -2.0 # neutral reference at same base logit as token 25

    sc_ungated = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig(alpha=1.0, jsd_tau=0.02, kl_budget=1.5, boost_min_p=0.0, use_nullspace_repel=False),
    )
    sc_gated = GrailSCLogitsProcessor(
        tok, w, prompt_text="apple orchard",
        cfg=GrailSCConfig(alpha=1.0, jsd_tau=0.02, kl_budget=1.5, boost_min_p=0.05, use_nullspace_repel=False),
    )
    out_u, _ = sc_ungated.step_logits(zp, zn)
    out_g, _ = sc_gated.step_logits(zp, zn)

    # Without gate, implausible token 25 gets boosted well above neutral token 32
    assert float((out_u[25] - out_u[32]).item()) > 0.5
    # With asymmetric gate, implausible token 25 stays equal to neutral token 32, while plausible 16 still beats 15 more!
    assert abs(float((out_g[25] - out_g[32]).item())) < 1e-3
    assert float((out_g[16] - out_g[15]).item()) > float((zp[16] - zp[15]).item()) + 0.5

    # 2. generate_draft_sc(): cross-tokenizer sparse draft-contrast with shifted vocab IDs
    class _ShiftedTok(_DummyTokenizer):
        def __init__(self):
            super().__init__()
            # Permute token IDs so same_tok is False
            items = list(self._vocab.items())
            self._vocab = {k: (V - 1 - v) for k, v in items}
            self._inv = {v: k for k, v in self._vocab.items()}

    tok_n = _ShiftedTok()

    class _MockSingleLM(torch.nn.Module):
        def __init__(self, vocab_size: int, fav_id: int):
            super().__init__()
            self.vocab_size = vocab_size
            self.emb = torch.nn.Embedding(vocab_size, 16)
            self.fav_id = fav_id
            self.n_calls = 0

        def get_output_embeddings(self):
            return self.emb

        def forward(self, input_ids, past_key_values=None, use_cache=True):
            self.n_calls += 1
            B, T = input_ids.shape
            logits = torch.full((B, T, self.vocab_size), -6.0)
            logits[:, -1, self.fav_id] = 4.0
            return SimpleNamespace(logits=logits, past_key_values=(past_key_values or 0) + T)

    m_pos = _MockSingleLM(V, fav_id=15)  # " apple" (content token -> triggers sparse skip on next step!)
    m_neg = _MockSingleLM(V, fav_id=tok_n.get_vocab()[" orchard"])
    res = generate_draft_sc(
        m_pos, tok, [1, 2],
        m_neg, tok_n, [tok_n.get_vocab()[" the"], tok_n.get_vocab()[" layer"]],
        prompt_text="apple orchard",
        cfg=GrailSCConfig(min_tokens_before_eos=4, boost_min_p=0.015),
        max_new_tokens=6,
        proj_dim=16,
        seed=42,
        sparse_draft=True,
        max_skip_chunk=2,
    )
    assert len(res["token_ids"]) == 6
    assert res["draft_skip_pct"] > 0.0
    assert m_neg.n_calls < m_pos.n_calls  # Sparse draft actually skipped draft forward passes!


def test_v015_bimodal_spine_cooling() -> None:
    """Verify bimodal spine-cooling helper and live PyTorch GRAIL & GRAIL-SC logit modulation."""
    from grail_sampler import bimodal_mud_boost, bimodal_spine_temp

    # 1. Helper unit invariants: mud detection + entropy/clause gating
    assert bimodal_mud_boost([2.5] * 10) == 0.0  # < 16 tokens -> 0.0
    crisp_bimodal = [0.4] * 14 + [6.0] * 6       # p50=0.4, cv=1.23 > 0.94 -> healthy bimodal
    unimodal_mud = [2.4, 2.6, 2.2, 2.8] * 5      # p50=2.5, low cv -> mud!
    assert bimodal_mud_boost(crisp_bimodal) == 0.0
    assert bimodal_mud_boost(unimodal_mud) == 1.0

    assert bimodal_spine_temp(1.0, 0.0, 1.2, False, unimodal_mud) == 1.0
    assert abs(bimodal_spine_temp(1.0, 1.0, 1.5, False, crisp_bimodal) - 0.76) < 1e-6
    assert abs(bimodal_spine_temp(1.0, 1.0, 1.5, False, unimodal_mud) - 0.72) < 1e-6
    assert abs(bimodal_spine_temp(1.0, 1.0, 2.8, False, crisp_bimodal) - 0.86) < 1e-6
    assert abs(bimodal_spine_temp(1.0, 1.0, 4.1, False, crisp_bimodal) - 1.00) < 1e-6
    assert abs(bimodal_spine_temp(1.0, 1.0, 1.5, True, crisp_bimodal) - 1.06) < 1e-6
    assert abs(bimodal_spine_temp(1.0, 1.0, 1.5, True, unimodal_mud) - 1.09) < 1e-6

    # 2. Live GrailLogitsProcessor: low-H mid-clause cools (widens margin), clause pivot warms (narrows margin)
    tok = _DummyTokenizer()
    V = len(tok.get_vocab())
    torch.manual_seed(0)
    lm_w = torch.randn(V, 16)
    logits = torch.full((1, V), -6.0)
    logits[0, 1] = 3.0   # " the" (word-start, peaked -> low entropy H < 2.4)
    logits[0, 2] = 1.8   # " layer"
    logits[0, 3] = 0.6   # " model"
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    cfg_off = GrailConfig(use_cliff_xtc=False, use_stem_anti_echo=False, use_thermostat=False, bimodal_spine_cool=0.0)
    cfg_on = GrailConfig(use_cliff_xtc=False, use_stem_anti_echo=False, use_thermostat=False, bimodal_spine_cool=1.0)

    # Mid-clause (sent_tok_pos=10, clause_tok_pos=6) -> cooling sharpens margin (out[1] - out[2])
    p_off = GrailLogitsProcessor(tok, lm_w, cfg=cfg_off)
    p_on = GrailLogitsProcessor(tok, lm_w, cfg=cfg_on)
    for p in (p_off, p_on):
        p.state["sent_tok_pos"] = 10
        p.state["clause_tok_pos"] = 6
    out_off = p_off(ids, logits.clone())[0]
    out_on = p_on(ids, logits.clone())[0]
    assert (out_on[1] - out_on[2]).item() > (out_off[1] - out_off[2]).item() + 0.25

    # Clause pivot (sent_tok_pos=1) -> warming narrows margin
    p_off2 = GrailLogitsProcessor(tok, lm_w, cfg=cfg_off)
    p_on2 = GrailLogitsProcessor(tok, lm_w, cfg=cfg_on)
    for p in (p_off2, p_on2):
        p.state["sent_tok_pos"] = 1
        p.state["clause_tok_pos"] = 1
    out_off2 = p_off2(ids, logits.clone())[0]
    out_on2 = p_on2(ids, logits.clone())[0]
    assert (out_on2[1] - out_on2[2]).item() < (out_off2[1] - out_off2[2]).item() - 0.04

    # 3. Live GrailSCLogitsProcessor with bimodal_spine_cool
    sc_off = GrailSCLogitsProcessor(
        tok, lm_w,
        cfg=GrailSCConfig(alpha=0.0, use_nullspace_repel=False, bimodal_spine_cool=0.0),
    )
    sc_on = GrailSCLogitsProcessor(
        tok, lm_w,
        cfg=GrailSCConfig(alpha=0.0, use_nullspace_repel=False, bimodal_spine_cool=1.0),
    )
    for p in (sc_off, sc_on):
        p.state["sent_tok_pos"] = 10
        p.state["clause_tok_pos"] = 6
    z_sc_off, _ = sc_off.step_logits(logits[0].clone(), logits[0].clone())
    z_sc_on, _ = sc_on.step_logits(logits[0].clone(), logits[0].clone())
    assert (z_sc_on[1] - z_sc_on[2]).item() > (z_sc_off[1] - z_sc_off[2]).item() + 0.25


class TestGrailTorchProcessor(unittest.TestCase):
    def test_riemann_kl_trust_region(self) -> None:
        test_riemann_kl_trust_region()

    def test_subword_split_and_word_boundary_unclipped(self) -> None:
        test_subword_split_and_word_boundary_unclipped()

    def test_morphological_stem_anti_echo_and_guards(self) -> None:
        test_morphological_stem_anti_echo_and_guards()

    def test_adaptive_cliff_xtc_phase_gating(self) -> None:
        test_adaptive_cliff_xtc_phase_gating()

    def test_two_sided_goldilocks_thermostat(self) -> None:
        test_two_sided_goldilocks_thermostat()

    def test_anti_nominalization_spectral_filter_and_prompt_exemption(self) -> None:
        test_anti_nominalization_spectral_filter_and_prompt_exemption()

    def test_grail_sc_jsd_gate_eos_and_stateful_ingest(self) -> None:
        test_grail_sc_jsd_gate_eos_and_stateful_ingest()

    def test_level2_hypotactic_and_copy_blocker(self) -> None:
        test_level2_hypotactic_and_copy_blocker()

    def test_neg_inf_preservation_padded_vocab_and_anti_nom_guard(self) -> None:
        test_neg_inf_preservation_padded_vocab_and_anti_nom_guard()

    def test_anti_antithesis_state_machine_and_reset(self) -> None:
        test_anti_antithesis_state_machine_and_reset()

    def test_presets_and_helpers(self) -> None:
        test_presets_and_helpers()

    def test_v07_syntax_echo_surprisal_wave_proj_dim_and_psd(self) -> None:
        test_v07_syntax_echo_surprisal_wave_proj_dim_and_psd()

    def test_v08_tail_floor_and_probe_temp(self) -> None:
        test_v08_tail_floor_and_probe_temp()

    def test_v010_cross_frame_control_ban_and_fp16_proj(self) -> None:
        test_v010_cross_frame_control_ban_and_fp16_proj()

    def test_v011_surge_dualfail_inturn_and_gram_riemann(self) -> None:
        test_v011_surge_dualfail_inturn_and_gram_riemann()

    def test_v012_reset_turn_verify_draft_batch_jinja_fallback_and_cli(self) -> None:
        test_v012_reset_turn_verify_draft_batch_jinja_fallback_and_cli()

    def test_v013_eos_guard_byline_guard_and_generate_sc(self) -> None:
        test_v013_eos_guard_byline_guard_and_generate_sc()

    def test_v014_asymmetric_plausibility_gate_and_generate_draft_sc(self) -> None:
        test_v014_asymmetric_plausibility_gate_and_generate_draft_sc()

    def test_v015_bimodal_spine_cooling(self) -> None:
        test_v015_bimodal_spine_cooling()


if __name__ == "__main__":
    unittest.main()
