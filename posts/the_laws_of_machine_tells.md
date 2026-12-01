# The Eight Laws of Machine Tells

*Drafted by `Artaud` with `GRAIL` (`GrailConfig.goldilocks()`), fact-checked against benchmark logs.*

---

## I. The Paper-Thin Exit Veneer and Specialist MoE Cliques

At the input distribution, published books and AI-generated prose were nearly indistinguishable (`4.802` vs. `4.627` nats per token, a gap of only `0.175` nats). Through layer 21 (`91%` of network depth in 24-layer `Inkling-2-Mini`), the distributions remained similar. Then inside Layer 22, the final MLP transition, the gap widened by `+0.640` nats: `69%` of the model's entire RLHF bias accumulated in one exit transition across all of its MoE experts combined. Our preliminary hypothesis had been that post-training reshaped the whole trunk, or that the pretrained model already preferred machine prose and RLHF simply sharpened it.

Probing showed that the pretrained literary weights were still almost entirely intact underneath a thin exit veneer. Although the final output distribution looked uniformly flattened, the internal composition changed abruptly at the exit, where different experts carried the pressure than in the earlier layers. When we calculated, for each expert, how often it fired on 16 canonical published books versus AI prose, the exit layers split cleanly into opposing cliques across completely different architectures. `Inkling-2-Mini` has 128 experts: `L22 E91` fired `1,237×` more often on AI than on books, and `E30` fired `1,006×` more often on AI, while inside the exact same layer `L22 E60` fired `63×` more often on books than AI (`E36`: `24×`, `E22`: `23×`). In `Qwen3.6-35B-A3B`, which has 256 experts and uses hybrid Gated-DeltaNet linear attention, `L37 E115` fired `606×` more often on books than AI while `L36 E194` fired `183×` more often on AI (`L38 E119`: `150×`). A `4 KB` zero-training router bias (`VELD`, `0.00 ms`) cut `Qwen3.6` self-echo by `41%` without touching a single trunk weight.

| Mechanistic Law | Primary Measurement | Architecture(s) Verified |
| :--- | :--- | :--- |
| **Law 1: Exit Veneer** | `L21 → L22` leaps `+0.640` nats (`69%` of total RLHF gap); `50×`–`107×` final-layer tail drop | `Inkling-2-Mini`, `Qwen3-4B`, `Gemma-4-12B-it` |
| **Law 2: Specialist MoE Cliques** | `L22 E91` `1,237×` AI vs. `E60` `63×` books; `L37 E115` `606×` books | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **Law 3: Autoregressive Self-Echo** | `2.15×` higher lagged `PMI_W16` (`0.8858` zero-training ROC-AUC) | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **Law 4: `min_p` Truncation Barrier** | `18.3%` tokens `>5` nats in books vs. `0.0%–0.5%` under `min_p=0.05` | All 5 tested families |
| **Law 5: First-Sentence Support Collapse** | `P(human) → 0.0%` by tokens `8–24`; `192` Bayes forks still `0.0%` | `Inkling-2-Mini`, `Gemma-4`, `Qwen3.6` |
| **Law 6: Attention-Horizon Decay** | Tokens `1–55` human, flips AI at `~56`; `1,277×` style/fact heads at `L17` | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **Law 7: Compilation-vs-Thought Asymmetry** | Compiling bullets trips Pangram; real-time discovery flips human | `Artaud`, `Qwen3.6-35B-A3B` |
| **Law 8: Cold-Start Vacuum & 2026 Base Saturation** | Zero-prefix CFG hits `0/28` Mesmer; raw `gemma-4-12B` Base writes FAQ | `Artaud`, `Gemma-4-12B` Base |

---

## II. Tail Truncation, Clause-Start Surprisal, and the Autoregressive Echo Chamber

Two of the strongest machine tells require inspecting only next-token likelihoods.

First, heavy-tailed surprisal (**Law 4**). Published books cross `5.0` nats of surprisal on `18.3%` of tokens, roughly once every `5.4` tokens. Under `T = 0.8` and `min_p = 0.05`, the cutoff caps candidate surprisal near `4.6` nats and drives `>5`-nat tokens to `0.0%–0.5%` across every stock model tested. Pre-2020 human technical essays also exhibit a `+0.97`-nat surprisal peak at clause starts (`3.69` nats at positions `0–2` versus `2.72` nats mid-clause), while `min_p` stays flat across every clause position.

Second, long-range contextual self-echo (**Law 3**). Measuring lagged pointwise mutual information over a `16`-to-`60`-word window shows that AI text repeats content words and 5-character stems `2.15×` more often than published books (`+1.977` vs. `+0.921` nats), separating AI from books at `0.8858` zero-training ROC-AUC in `Inkling-2-Mini` (`1.88×` in `Qwen3.6-35B-A3B`). Because the model re-ingests its own output at every step, removing the tail forces it to recycle high-probability patterns through induction-head reinforcement. Raising global temperature (`T = 1.3`) breaks mid-word spelling while leaving the echo loop active.

---

## III. Cross-Family Final-Layer Collapse and Two Negative Controls

Across two unrelated model families, logit-lens probes projecting intermediate hidden states through the final normalization layer and `lm_head` show the same abrupt collapse at the top of the stack. On 36-layer `Qwen3-4B-Instruct`, chat mode retains `13.9%` rare-token probability mass (`>5` nats) through layer 32, then drops `50×` to `0.28%` across layers 32–35 (document mode holds `16.3%`). On 48-layer `Gemma-4-12B-it`, chat mode holds `18.2%` tail mass through layer 46, then collapses `107×` to `0.17%` inside layer 47 alone (document mode holds `10.7%`).

![Cross-Family Final-Layer Tail Collapse and Clause-Start Surprisal Wave](../assets/layer_collapse_and_surprisal_wave.svg)

Two direct interventions failed as negative controls and ruled out simpler shortcuts. Zeroing the assistant/model role-header KV entries (`<|im_start|>assistant`, `<|turn>model`) after prefill left chat `Mesmer-9B` at `0.0%` on both `Qwen3.6` (DeltaNet + attention) and `Gemma-4` (pure attention), proving the chat prior has already diffused across the user-turn residual state before assistant generation starts. Bluntly damping the final-layer residual delta on `Gemma-4-12B-it` dropped encoder AI scores to `1.7%–2.4%`, yet verbatim inspection exposed multilingual token garbage (`sistema`, `bloques`, `struttura`, `leitura`). The final layer couples RLHF peak-sharpening directly with language alignment, making targeted logit-space contrastive subtraction (`GRAIL-SC`) necessary.

---

## IV. First-Sentence Collapse, Support Zeroing, and Attention-Horizon Decay

Our causal `Mesmer-9B` oscilloscope gave us our sharpest reading (**Law 5**). Stock chat models did not drift into AI voice gradually over a page. `P(human)` crashed straight to `0.0%` between token `8` and token `24`, inside the very first sentence, the moment the model echoed the prompt back as an explanatory thesis (`Δ = −2.80` nats).

To test whether that cliff was only a sampling artifact, we built a bit-exact cached replica of `Mesmer-9B` (`max_diff = 1e-5` against full forward passes) and applied Bayes' theorem directly at every word boundary, steering an untuned chat model straight toward the detector's own human distribution across `192` forks in `184` words. Even under oracle-guided Bayesian inversion, the output still scored `0.0%` human. Chat-role framing tokens (`<|system|>`, `<|user|>`, `<|assistant|>`) drive human-syntax probability near zero inside the candidate support. Because Bayesian reweighting is multiplicative over the base support, it cannot resurrect probability mass where the support is already zero: $0 \times \infty = 0$.

Stripping the chat template and prefilling the KV cache with `~1,700` words of published essays restored live human syntax (**Law 6**): `Desklib` fell from `95.8% → 34.9%`, and tokens `1–55` passed live Pangram 4.1 as human. Starting around token `56`, the model's newly generated text overtook the literary KV prefix in attention recency, pulling induction heads back into repetitive self-echo anaphora and flipping Pangram 4.1 (`96%` AI) and `ModernBERT` (`51.9% → 96.9%`) at the exact same sentence boundary. Probing attention heads across layers `L12–L23` showed why style and content can be separated cleanly: inside Layer 17 (`window = 0`, 24 heads), top style-cadence heads and top factual-retrieval heads split by **`1,277×`** (`1.532` vs. `0.0012`).

---

## V. Compilation vs. Thought and 2026 Synthetic Pretraining Saturation

**Law 7** (Compilation-vs-Thought Asymmetry) appeared when we drafted grounded technical essays. Whenever we handed a model pre-digested summary bullets to expand into prose, the compiled sentences triggered Pangram 4.1 even with a `3`-gram copy blocker and `11/11` Pangram-verified pre-2020 technical anchors. The instant the exact same generation stepped off the bullet list and reasoned forward through raw numbers in real time, Pangram flipped to human (`69%` to `100%` human on ML prose citing `Inkling-2-Mini`, `Qwen3.6`, `1,237×`, and `Mesmer-9B`). Maximizing mutual information with pre-digested prompt bullets forces low-surprisal semantic compression.

Finally, **Law 8** exposed the boundary of pure inference tricks. Zero-prefix LoRA CFG still scored `0/28` on `Mesmer-9B` because style heads had no prior prose context to attend to (Cold-Start KV Vacuum). Worse, when we stripped RLHF completely and prompted a raw 2026 12B base model (`gemma-4-12B`, zero post-training, zero chat template) on a systems topic, it spontaneously wrote *"In this blog post, we'll explore... Conclusion... FAQ Section"* (`0.0%` `Mesmer` human, `99.6%` `Desklib` AI). Synthetic 2023–2026 web explainers have propagated deeply enough into pretraining corpora that RLHF is no longer the sole source of machine voice. Decoding geometry alone (our [GRAIL and GRAIL-SC samplers](introducing_grail_and_grail_sc.md)) sweeps encoder detectors and wins blind cross-family preference across stock weights (`10W–2L` on `Qwen3.6`, `7W–1L` on `Gemma-4`, `8W–4L` on `Llama-3.1`) at `0 MB` extra weights, while clearing all four detectors on long essays requires preserving pre-2020 support in the prompt framing or the weights themselves (`Artaud + GRAIL`, `54.0 tok/s`, up to `96.5%` `Mesmer` human and `100%` Pangram 4.1).
