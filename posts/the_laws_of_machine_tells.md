# The Eight Laws of Machine Tells

## 1. The Exit Veneer

On 24-layer `Inkling-2-Mini` (30B MoE), the AI-versus-human logit-lens gap is only `0.175` nats at the input (`4.802` vs. `4.627` nats) and shows minimal separation through layers 1–21 (`91%` of depth). At layer 22, the final MLP transition, the gap jumps `+0.640` nats, capturing `69%` of the total RLHF style bias. Across three model families, the same exit-layer pattern recurs: `Qwen3-4B-Instruct` retains `13.9%` of its next-token mass above `5` nats through layer 32 (of 36), then drops `50×` to `0.28%` across layers 32–35 (document mode holds `16.3%`); `Gemma-4-12B-it` holds `18.2%` through layer 46 (of 48), then layer 47 alone drops it `107×` to `0.17%` (document mode holds `10.7%`). Bluntly damping that final-layer residual delta on `Gemma-4-12B-it` pushes encoder AI scores down to `1.7%–2.4%`, while corrupting English into multilingual leakage (*"sistema'buffer... bloques... velocidad... struttura... leitura"*), because the final layer couples RLHF peak-sharpening with language alignment.

![Cross-Family Final-Layer Tail Collapse and Clause-Start Surprisal Wave](../assets/layer_collapse_and_surprisal_wave.svg)

## 2. Specialist MoE Cliques

Measuring expert activation frequencies on 16 published books versus AI prose inside exit layers reveals sharp opposing factions within the same MoE layer. In `Inkling-2-Mini` (128 experts), `L22 E91` fires `1,237×` more often on AI than on books (`E30`: `1,006×`), against adjacent experts in the same layer that do the reverse: `L22 E60` fires `63×` more often on books than on AI (`E36`: `24×`; `E22`: `23×`). In `Qwen3.6-35B-A3B` (256 experts), the same split appears across exit layers: `L37 E115` activates `606×` more often on books, while `L36 E194` (`183×`) and `L38 E119` (`150×`) skew toward AI prose. Adding a `4 KB` zero-training router bias to those exit MoE layers reduces `Qwen3.6` self-echo by `41%` without altering any trunk weights.

## 3. Autoregressive Self-Echo

Autoregressive decoding repeatedly conditions each new token on the model's own recent output, so vocabulary, syntax, and phrasing reinforce themselves over the course of a generation. Across a 16-to-60-word lookback window, lagged pointwise mutual information (PMI) between content words and recurring 5-character morphological stems (`layer`, `layers`, `layering`) is `2.15×` higher in AI prose than in published books (`+1.977` versus `+0.921` nats). That single stem-echo feature separates AI prose from human books at `0.8858` ROC-AUC with zero training in `Inkling-2-Mini`, and recurs at `1.88×` in `Qwen3.6-35B-A3B`. Raising the global temperature to `T = 1.3` samples mid-word subword pieces, visibly corrupting spelling within words while leaving the phrase-level self-reinforcement loop intact.

## 4. The `min_p` Truncation Barrier

Published books exceed `5.0` nats of surprisal on `18.3%` of tokens, roughly once every `5.4` tokens. Pre-2020 human technical writing averages `+0.97` nats higher surprisal at clause starts (`3.69` nats at positions `0–2` vs. `2.72` nats mid-clause). Under standard `T = 0.8` sampling with `min_p = 0.05`, the probability cutoff caps candidate surprisal near `4.6` nats and pushes `>5`-nat token frequency down to `0.0%–0.5%` across all five model families tested, flattening the distribution across every clause position. Removing truncation globally causes spelling errors (`algoritm`) and awkward token concatenations (`Thegarageis`), because the filter treats mid-word subword continuations and word starts identically.

## 5. First-Sentence Support Collapse

Tracking causal `Mesmer-9B` human probability token by token on stock chat models shows that `P(human)` drops to `0.0%` between tokens `8` and `24`, inside the opening sentence, when the model paraphrases the user's prompt back as an explanatory thesis (`-2.80` nats). Sampling might in principle reweight mass back onto the human hypothesis, so we built a bit-exact cached replica of `Mesmer-9B` (`max diff = 1e-5`) and ran direct Bayesian importance reweighting across `192` forks in `184` words on an untuned chat model. The renormalized output still scored `0.0%` human. Zeroing the `<|im_start|>assistant` and `<|turn>model` role-header KV slots after prefill left chat `Mesmer` at `0.0%` human on both `Qwen3.6` and `Gemma-4`. Chat-role conditioning drives syntactic support for human prose near zero before any sampling occurs, leaving reweighting bounded by $0 \times \infty = 0$.

## 6. Attention-Horizon Decay

Stripping the chat template and prefilling the KV cache with `~1,700` words of published essays drops `Desklib` AI from `95.8%` to `34.9%` and produces human-passing `Pangram 4.1` text through token `55`. Around token `56`, the model's newly generated tokens overtake the literary prefix in attention recency. Induction heads that previously fired on the essay's rhythm begin firing on the model's own repetitive self-echo. `Pangram 4.1` flips to `96%` AI, and `ModernBERT` jumps from `51.9%` to `96.9%`, at the same sentence boundary. Probing attention heads in Layer 17 (`window = 0`, 24 heads) shows that heads specialize sharply by function: top style-cadence heads and top factual-retrieval heads separate by `1,277×` (`1.532` versus `0.0012`).

## 7. Compilation vs. Thought Asymmetry

When you give the model pre-digested summary bullets to expand into prose, it reliably trips `Pangram 4.1`, even with a 3-gram copy blocker and `11/11` Pangram-verified pre-2020 technical anchors in context. When the same model run steps off the bullet list and reasons forward from the raw numbers in real time, it flips to `69%–100%` human, even while citing `Inkling-2-Mini`, `Qwen3.6`, `1,237×`, and `Mesmer-9B`. Expanding pre-digested bullets puts the model into low-surprisal semantic compression where the destination of every clause is already fixed in the prompt.

## 8. Cold-Start Vacuum & 2026 Base Saturation

Zero-prefix LoRA CFG (with no pinned style anchor in context) still scores `0/28` on `Mesmer-9B` despite per-block rank adaptation, because style-cadence attention heads have no prior prose context to attend to. Removing RLHF and chat templates entirely no longer guarantees pre-2020 prose distributions either. Prompting a raw 2026 12B base model (`gemma-4-12B`, zero post-training, zero chat template) on a storage-engine topic spontaneously produced modern AI explainer scaffolding (*"In this blog post, we'll explore... Conclusion... FAQ Section"*), scoring `0.0%` `Mesmer` and `99.6%` `Desklib`. Synthetic 2023–2026 web explainers already sit inside standard pretraining corpora, so stripping post-training alone no longer recovers absent pre-2020 distributions.
