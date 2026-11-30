# GRAIL and GRAIL-SC: Geometric Decoding Without Extra Weights

*Drafted by `artaud-ink2m-v3-tech-rl130` with `GRAIL` (`GrailConfig.goldilocks()`), lightly fact-checked against benchmark logs.*

---

## I. Why Uniform Cutoffs Fail and the Subword Tail Split

Standard sampling applies identical probability cutoffs to every position in every sequence: `temperature = 0.8`, `min_p = 0.05`, `top_p = 0.9`, applied uniformly across word boundaries and mid-word subword continuations alike. In practice, natural language sits in two completely opposite regimes, and a hard global threshold forces a compromise that is wrong in both places.

Inside a partially spelled word, sampling freedom is pure noise. Allowing rare continuation subwords produces spelling artifacts (`algoritm`), glued tokens (`Thegarageis`), and broken hyphen splits. At word boundaries, the exact opposite failure occurs: a hard `min_p = 0.05` cutoff caps achievable surprisal around `4.6` nats and discards the `>5`-nat tail that published prose hits on `18.3%` of tokens. You keep the frequent, mediocre words and quietly throw away the occasional surprising, exact one.

**GRAIL** (*Geometric Riemannian Anti-Echo and Long-Horizon Decoding*) splits the rule at every step with `0 MB` extra weights and `0` model hooks. When `argmax(z)` is a continuation subword and total word-start probability mass is below `0.20`, GRAIL clamps tightly (`min_p = 0.02` at `T = 0.72`, banning newlines) for crisp spelling. At word boundaries, it leaves the full vocabulary tail **100% unclipped**. Along the way, we caught a silent tokenizer bug in Step 68: GPT-2 byte-level BPE (used by `Qwen3`, `Llama`, and `Inkling-2`) serializes non-ASCII UTF-8 bytes—including em-dashes (`âĢĶ`) and Arabic or CJK fragments—into shifted Latin codepoints (`U+0100..U+0143`), so naive Unicode scans miss `100%` of them. Decoding the vocabulary through the exact inverse GPT-2 byte table once at startup (`0.4 s`) masked all `43,547` non-Latin and `249` em-dash tokens on `Qwen3` (`60,860` / `17` on `Inkling-2`) and drove foreign-script leaks to `0`.

![GRAIL & GRAIL-SC Pipeline](../assets/tail_split_architecture.svg)

---

## II. Fisher-Rao Anti-Echo Inside a KL Trust Region

Autoregressive repetition is the opposite failure mode from what naive repetition penalties handle cleanly. Penalizing repeated tokens globally forces a technical essay to forget its own subject or invent awkward synonyms for words like `layer` or `cache`. Leaving repetition unchecked lets attention loop over its own phrasing and morphological stems (`layer`, `layers`, `layering`).

GRAIL solves both sides using the model's own $L_2$-normalized unembedding matrix (zero extra parameters). It maintains a slow `250`-token semantic EMA projected orthogonal to the prompt's SVD subspace `Q_prompt`, ensuring the essay never drifts off topic across a `1,000`-word run. Paired with that is an unprojected `15`-token fast EMA, a `64`-token `5`-character morphological stem log-frequency damper, a lagged stale-echo penalty, and an optional sentence-to-sentence semantic velocity vector that repels the prior sentence's mean direction at each new sentence start—so even prompt nouns cannot be spammed inside a paragraph.

Rather than adding raw logit penalties linearly, GRAIL composes every active steering vector (anti-echo, semantic velocity, nominalization suppression, and contrastive deltas) via **Fisher-Rao Gram-Schmidt orthogonalization** inside an exact second-order KL trust region (`kl_budget` `0.24–0.35` nats) over the top-96 plausible support, then writes those top-96 logits back into the unclipped vocabulary. Because perturbations are scaled by Fisher covariance, syntactically forced tokens remain untouched while genuine lexical choices open cleanly.

---

## III. The Goldilocks Thermostat, Anti-Nominalization, and What Failed

Our `56`-essay leave-one-out ablation (Step 67) exposed a sharp phase split between model regimes. On a collapsed stock RLHF model like `Qwen3-4B`, `Cliff-Flip` and `PhaVE-XTC` are strictly required—removing them worsens `Desklib` by `+16.4` percentage points (`46.2% → 62.6%`). On an already-expressive unaligned model with `>15%` natural rare tokens (`Artaud v3`), firing XTC blindly injects noise; turning it off lifted `Mesmer` `2.9×` (`7.9% → 22.8%`) and dropped `Desklib` to `0.3%`. That split motivated `adaptive_cliff_xtc=True` (activating only inside flat valleys where rolling `r5 < 13.5%` or `s < 2.35`) and `clause_phase_split=True` (concentrating diversity at clause pivots rather than inside technical facts).

![Leave-One-Out Ablation](../assets/leave_one_out_ablation.svg)

In our Step 88 Goldilocks sweep (`24` × `900`-word essays on `Artaud v3-tech-RL130`), adding a two-sided closed-loop thermostat—gently lifting flat technical valleys (`flat_temp_boost=0.20` when rolling surprisal `s_bar < 2.15`, always protected by subword-split) while softly cooling hot literary passages (`hot_temp_cool=0.12` when `s_bar > 2.68`)—reached `4/4 Slop 1.000`, `4/4 anti = 0`, `0.7%` `Desklib`, `1.9%` `TMR0`, `1.6%` tech `ModB0`, and **`97.2%` peak `Mesmer` human**. Equally important was what failed: pushing `flat_temp_boost` to `0.32` or adding a `bursty_cadence` rule that forced alternating short sentences collapsed `Mesmer` from `54.9%` down to `1.7%–1.9%`, so we cut `bursty_cadence` completely from `grail_sampler`.

![Goldilocks Thermostat Sweep](../assets/goldilocks_thermostat_sweep.svg)

To tackle Latinate RLHF phrasing on stock technical models without typos, `v0.5.0` adds an opt-in, zero-latency **Anti-Nominalization Spectral Filter** (`anti_nominalization = 0.50`). Computed once over the vocabulary at init, it penalizes non-prompt word-start Latinate bloat (`-tion`, `-ment`, `-ity`, `paradigm`, `manifestation`, `furthermore`) inside the Fisher-Rao KL trust region while automatically exempting every `5`-character prompt stem so domain terms like `quantization` or `compaction` are never touched.

---

## IV. Black-Box RLHF Subtraction (`GRAIL-SC`), Benchmarks, and Honest Limits

When a stock model's own RLHF habits overpower single-stream logits, **GRAIL-SC** runs two synchronized contexts of the exact same weights (`0 MB` extra parameters): a clean positive frame (or role-free document header via `auto_document_frame`) and the model's own bare RLHF chat attractor. At each word boundary it subtracts `clip(log P_+ - log P_-, -3, +3)` gated by the top-96 Jensen-Shannon divergence `min(1, D_JS / tau)` with EOS exempt, composed inside the same Fisher-Rao KL trust region.

![Step 89 Clean Chat-Mode 3-Encoder Sweep](../assets/step89_stock_3encoder_sweep.svg)

Across five stock architectures (`0 MB` extra weights, `0` model hooks), the gains replicate cleanly:
- **Step 65 (`138` raw-document essays):** `GRAIL` and `GRAIL-SC` cut `Desklib` from `99.8% → 35.9%` on `Qwen3-4B`, `99.9% → 23.2%` on `SmolLM2-1.7B`, and `73.0% → 22.4%` on `Inkling-2-Mini`, while lifting `Qwen3.6-35B-A3B` `Mesmer` `24×` (`0.8% → 19.1%` mean, `81.7%` peak).
- **Step 89 (clean `enable_thinking=False` chat mode, zero war-story prompts):** `GRAIL-SC v0.5` on stock `Qwen3.6-35B-A3B` cut `Desklib` `95.2% → 24.3%`, `TMR0` `35.7% → 2.9%`, `ModernBERT` `98.8% → 3.9%`, and nominalizations `5.5% → 2.8%`—sweeping all three encoders on `798`-word B-trees (`4.3% / 1.6% / 1.4%`, `Slop 1.000`) and `794`-word KV-cache quantization (`0.6% / 1.5% / 5.8%`). Single-stream `GRAIL v0.5` ran at `26–28 tok/s` and swept all three encoders on stock `Gemma-4-12B-it` KV-cache (`7.8% / 1.5% / 2.5%`).

The honest boundary matters just as much as the wins: in chat mode on 2026 stock RLHF models, `GRAIL` and `GRAIL-SC` sweep all three encoder detectors while `Mesmer-9B` stays at `0.0%` due to chat-role support collapse and synthetic pretraining saturation. Pair `GRAIL` with role-free document framing (`auto_document_frame`) or prose-tuned weights (`Artaud v3` / `RL130`) and it clears all four detector architectures and hits **`100% HUMAN` on live Pangram 4.1 at `1,000+` words**. The [`grail-sampler`](../README.md) package shares a zero-dependency core across PyTorch and MLX and ships with drop-in adapters for **HuggingFace**, **MLX**, **oMLX**, **vLLM (V0 & V1)**, **llama.cpp**, and **SGLang**.
