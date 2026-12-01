# GRAIL and GRAIL-SC: Geometric Decoding Without Extra Weights

*Drafted by `Artaud` with `GRAIL` (`GrailConfig.goldilocks()`), fact-checked against benchmark logs.*

---

## I. Why Uniform Cutoffs Fail and the Subword Tail Split

Uniform cutoffs apply the same truncation to every token, regardless of whether it is a mid-word continuation or a word start. Inside a word, extra sampling freedom lets the model wander into misspellings (`algoritm`) and glued tokens (`Thegarageis`). At word boundaries, `min_p = 0.05` at `T = 0.8` imposes a surprisal ceiling near `4.6` nats and prunes the rare-word tail. Empirically, this cuts the fraction of tokens exceeding `5.0` nats of surprisal from `18.3%` in published books down to `0.0%–0.5%` across every stock checkpoint we tested.

**GRAIL** (*Geometric Riemannian Anti-Echo and Long-Horizon Decoding*) separates the rule by token type with zero extra weights and zero forward hooks. When the next token continues a subword (no leading space, word-start probability mass below `0.20`), GRAIL clamps tightly (`min_p = 0.02`, `T = 0.72`, newlines banned) so spelling stays intact. When the next token begins a word, GRAIL skips `min_p` and applies only a `9.5`-nat far-tail floor, keeping rare specific words reachable while masking extreme glitch tokens.

Byte-level BPE tokenizers (`Qwen3`, `Llama`, `Inkling-2`) serialize non-ASCII UTF-8 bytes as shifted Latin codepoints (`U+0100..U+0143`), so naive Unicode scans miss em-dashes and non-Latin fragments completely. Decoding the vocabulary once through the inverse GPT-2 byte table at startup (`0.4 s`) masks `43,547` non-Latin and `249` em-dash tokens on `Qwen3` (`60,860` / `17` on `Inkling-2`), driving foreign-script leaks to zero (`NL = 0`).

![GRAIL and GRAIL-SC Pipeline](../assets/tail_split_architecture.svg)

---

## II. Fisher-Rao Anti-Echo, Thermostat, Habit Guards, and What Failed

Naive per-token repetition penalties punish legitimate domain nouns globally, while unchecked attention repeats content words and 5-character morphological stems (`layer`, `layers`, `layering`) `2.15×` more often than published prose. GRAIL builds its anti-echo geometry directly from the model's own $L_2$-normalized unembedding matrix, projected to 128 dimensions in FP16 (`63.6 MB` for a 248k vocabulary, `32×` smaller than FP32). A slow 250-token exponential moving average orthogonalized against the prompt SVD subspace curbs long-horizon topical paraphrase without drifting off subject, paired with an unprojected 15-token fast EMA, 5-character stem counts, sentence-opener class damping, and prompt-exempt anti-nominalization. All signals are orthogonalized by Fisher-Rao Gram-Schmidt and rescaled inside a single KL trust region (`kl_budget = 0.24` nats).

A rolling 64-token surprisal thermostat raises word-start temperature gently when rolling mean surprisal drops below `2.15` nats and cools it when surprisal exceeds `2.68` nats. Stateful word-start masks damp contrastive antithesis triggers, repeated colons and semicolons (28-token cooldown), stock discourse openers, non-prompt nominalizations outside quotes, and premature EOS or byline headers, while disabling lexical penalties inside quoted speech.

![Leave-One-Out Ablation](../assets/leave_one_out_ablation.svg)

Two ideas failed cleanly in ablations and were removed from `grail_sampler`: pushing `flat_temp_boost` to `0.32` and forcing alternating short sentences (`bursty_cadence`) both collapsed `Mesmer-9B` human probability from `54.9%` down to `1.7%–1.9%`. Our leave-one-out ablation also exposed a phase split on `PhaVE-XTC`: removing it hurts collapsed RLHF models (`+16.4` pp Desklib on `Qwen3-4B`), while gating it off on already-expressive prose (`Artaud`, natural `>5`-nat mass `>= 15%`) lifts `Mesmer-9B` `2.9×` (`7.9% → 22.8%`). That finding motivated `adaptive_cliff_xtc = True`, activating XTC only inside flat valleys.

![Goldilocks Thermostat Sweep](../assets/goldilocks_thermostat_sweep.svg)

---

## III. Self-Contrastive `GRAIL-SC`, Tiny-Draft Sparse Contrast, and Runtime Speed

Logit-lens probes show chat-tuned checkpoints keep rich lexical entropy through `90%–98%` of network depth before collapsing the `>5`-nat tail `50×` (`Qwen3-4B`) to `107×` (`Gemma-4-12B-it`) in the final layers. **GRAIL-SC** counters this in logit space by subtracting an aligned chat or textbook reference stream (`log P_+ - alpha * log P_-`) gated by top-96 Jensen-Shannon divergence at `probe_temp = 1.25`. Re-anchoring the negative stream every 96 tokens at paragraph boundaries preserves late-essay contrast (`3.1×` higher late log-likelihood ratio on average, `10.7×` on long systems prose), and an **Asymmetric Plausibility Gate** (`boost_min_p = 0.015`) restricts positive boosts to tokens the target model already supports while leaving cliché suppression unrestricted.

![GRAIL Throughput and Memory](../assets/v07_speed_and_memory.svg)

On Apple Silicon MLX, single-sync GPU execution with a compiled finalizer puts single-stream **Standard `GRAIL`** at **`40.2 tok/s`** vs. `40.5 tok/s` for native `min_p` (**`99.3%` speed, `0.18 ms/tok` overhead**), and batched `B = 2` `GRAIL-SC` at **`33.9 tok/s`**. Pairing a 35B target with a tiny `0.6B` zero-sync sparse drafter (skipping ~35% of draft passes on syntactically forced continuations) reaches **`51.6 ± 1.0 tok/s`**, or **`39.2 tok/s`** with a `3×28` opening fork. On PyTorch MPS (`V = 151,936`), Top-K-First dynamic masking and Gram-matrix Fisher-Rao bring `GrailLogitsProcessor` to **`3.19 ms/tok`** (`-38.1%`) and `GrailSCLogitsProcessor` to **`3.70 ms/tok`**. The package depends only on `numpy`, lazy-loads PyTorch or MLX on demand, supports multi-turn `reset_turn()` and exact speculative `verify_draft_batch()`, and ships adapters for **HuggingFace**, **MLX**, **oMLX**, **vLLM (V0 & V1)**, **SGLang**, **`grail-demo` CLI**, and a zero-warning native C++17 **`llama.cpp`** header (`examples/llamacpp_grail_sampler.hpp`).

---

## IV. Three-Family Benchmarks, Fine-Tuned `Artaud`, and Honest Limits

On unmodified `Qwen3.6-35B-A3B` across 12 diverse domains (systems engineering, physical science, literary observation, essays), `Tiny-Draft + Plausibility + 3×28 S1 Fork` runs at **`39.2 tok/s`**, beats `min_p` **`10W–2L` (`83.3%`)** in position-balanced blind cross-family A/B preference, and scores **`9.2 / 9.2 / 7.1`** vs. `min_p`'s `7.6 / 8.9 / 5.5` on blind Accuracy / Coherence / Naturalness with **`0/12`** antithesis. On strictly chat-turn checkpoints, `In-Turn GRAIL-SC` beats `min_p` **`7W–1L`** on `Gemma-4-12B-it` (`35.0 tok/s`, Judge `8.9 / 9.0 / 8.9` with fork, ModernBERT `96.4% → 33.7%`, stem echo `0.250 → 0.144`) and **`8W–4L`** on `Meta-Llama-3.1-8B-Instruct` (`53.5 tok/s`, ModernBERT `98.7% → 22.5%`, stem echo `0.296 → 0.133`, `0/12` antithesis). Across **80 verifiable math and factual QA questions** (`Qwen3.6-35B` and `Llama-3.1-8B`), default `GRAIL` matches `min_p` identically at **`63/80` (`78.8%`)** overall and **`38/40` (`95.0%`)** on factual QA.

![9-Sampler Head-to-Head](../assets/baseline_head_to_head.svg)

Sampling in logit space reweights probability mass already inside the model's output distribution; it cannot manufacture support driven to zero during RLHF or synthetic pretraining. On stock chat checkpoints, GRAIL improves readability, repetition, blind preference, and encoder detector scores while weight-level habits remain bounded by the base model. When paired with a stylistically fine-tuned model (`Artaud`, trained from `Inkling-2-Mini`) whose distribution retains rare syntax and vocabulary, single-stream `GRAIL` sustains **`54.0 tok/s`**, cuts stem echo from `0.322 → 0.114` (`ModernBERT 98.7% → 1.4%`), and clears all four detectors simultaneously (`Desklib <1%`, `TMR <2%`, `ModernBERT <3%`, `Mesmer-9B` up to **`96.5%` human**, and **`100%` human** on live Pangram 4.1 past `1,000` words). See the [full paper](../paper/grail_paper.md) and [side-by-side transcripts](../samples/side_by_side_comparisons.md).
