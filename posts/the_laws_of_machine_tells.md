# The Eight Laws of Machine Tells

*We put open-weight LLMs on an oscilloscope to find out why they write like corporate HR memos. Drafted by `Artaud` with `GRAIL`, fact-checked against benchmark logs.*

---

## I. The Writer Was Never Dead, Just Outvoted at the Exit Door

Everyone assumes RLHF lobotomized the whole transformer, top to bottom, scrambling pretraining until every paragraph sounded like a corporate HR memo: polite, hedged, aggressively uncontroversial, indistinguishable from the average airport chaplain. At the start of this investigation we assumed the same thing, that post-training had turned the weights bad from the input embeddings all the way to the final logits.

We looked inside and found something stranger.

We fed 16 published books against AI prose through 24-layer `Inkling-2-Mini` (30B sparse MoE, 128 experts) and watched the distributions layer by layer. At the input, books and AI prose were nearly indistinguishable (`4.802` vs. `4.627` nats, a distance of just `0.175` nats). Push those activations through 21 layers (`91%` of the network) and the two distributions still look almost the same. Then you hit Layer 22, the final MLP transition before words are born, and the gap jumps by `+0.640` nats. **Sixty-nine percent of the model's entire RLHF style bias landed in one single exit layer** (**Law 1: The Exit Veneer**).

Inside Layer 22, the 128 experts split into a knife fight between two rival factions sitting side by side (**Law 2: Specialist MoE Cliques**). `L22 E91` fired **`1,237×`** more often on AI prose than on published books (`L22 E30`: `1,006×`). Right next door in the exact same layer, `L22 E60` fired **`63×`** more often on books than on AI (`E36`: `24×`, `E22`: `23×`). We checked a completely unrelated 256-expert hybrid linear-attention architecture (`Qwen3.6-35B-A3B`) and found the exact same civil war: `L37 E115` fired **`606×`** more often on books while `L36 E194` fired **`183×`** more often on AI (`L38 E119`: `150×`). Nudging only a `4 KB` zero-training router bias (`0.00 ms`, zero trunk weights touched) cut `Qwen3.6`'s self-echo by `41%`.

The real writer inside the pretrained weights had never died. It was just getting outvoted at the exit door.

---

## II. Half the Crime Scene Is in Our Own Sampler

Even if you rescue the model's internal voice, half the crime scene is sitting in our own decoding pipeline, turning sharp prose into consensus-shaped filler before a word reaches the screen.

Canonical human books are natural experiments in surprise: `18.3%` of their tokens exceed `5.0` nats of surprisal, roughly one genuinely unexpected, exact word every `5.4` tokens. Pre-2020 human technical essays also show a `+0.97`-nat surprisal spike right at clause starts (`3.69` nats at positions `0–2` versus `2.72` nats mid-clause). Standard `min_p = 0.05` at `T = 0.8` slams a hard probabilistic ceiling down around `4.6` nats and collapses the `>5`-nat tail to **`0.0%–0.5%`** across every stock model we tested (**Law 4: The `min_p` Truncation Barrier**). The ceiling stays completely flat across every clause position.

Once you starve an autoregressive transformer of low-probability words, self-conditioning turns into an echo chamber (**Law 3: Autoregressive Self-Echo**). Each new token conditions on the flatter output the model just emitted, pulling induction heads into a tighter and tighter loop. Over a `16`-to-`60`-word lagged window, AI prose repeats its own content words and 5-character morphological stems (`layer`, `layers`, `layering`) **`2.15×`** more often than published books (`+1.977` vs. `+0.921` nats pointwise mutual information). That single feature separates AI prose from books at **`0.8858` ROC-AUC with zero training** in `Inkling-2-Mini` (`1.88×` in `Qwen3.6-35B-A3B`).

Global temperature scaling (`T = 1.3`) does not recover the rare words; it smears them. Mid-word subword continuations crumble into a soup of misspellings (`algoritm`) and glued tokens (`Thegarageis`), while the phrase-level echo chamber keeps humming.

---

## III. The `107×` Trapdoor and Five-Language Babble

Projecting hidden states through `norm + lm_head` (the logit lens, applied layer by layer) across two unrelated model families exposed the exact same trapdoor at the top of the stack.

On 36-layer `Qwen3-4B-Instruct`, chat mode carries `13.9%` rare-word mass (`>5` nats) all the way through layer 32, then loses **`50×`** of it (down to `0.28%`) across layers 32–35, while document mode holds `16.3%`. On 48-layer `Gemma-4-12B-it` it was even wilder: chat mode holds **`18.2%`** rare-word mass through layer 46 (richer than document mode's `10.7%`), and then **Layer 47 alone crushes it `107×` down to `0.17%`**.

![Cross-Family Final-Layer Tail Collapse and Clause-Start Surprisal Wave](../assets/layer_collapse_and_surprisal_wave.svg)

Naturally, we tried a couple of shortcuts.

First, we surgically zeroed the KV cache slots for `<|im_start|>assistant` and `<|turn>model` right after prefill. `Mesmer-9B` human scores stayed glued to `0.0%` on both `Qwen3.6` (DeltaNet + attention) and `Gemma-4` (pure attention). The chat vibe had already soaked into the entire user-turn residual stream before the assistant token ever fired.

Second, we dialed down the final-layer residual delta on `Gemma-4`. Encoder AI scores plummeted to `1.7%–2.4%`. Victory, until we actually read the transcript and watched Gemma babble in five languages at once:

> *"sistema'buffer... bloques... velocidad... struttura... leitura"*

Lesson learned: never trust a detector without reading the text. The final layer welds RLHF politeness straight onto language alignment, so swinging a hammer at the residual stream breaks English along with the corporate tone.

---

## IV. Flatlining at Token 12, Cheating With Bayes, and the 56-Token Fuse

Putting a live causal `Mesmer-9B` oscilloscope on a stock chat model showed that prose does not slowly turn robotic over the course of a page. `P(human)` crashes straight to `0.0%` between **tokens `8` and `24`** (**Law 5: First-Sentence Support Collapse**). Inside the very first sentence, at the exact moment the model paraphrases your prompt back to you as a neat thesis statement (`−2.80` nats).

To make sure this was no sampling fluke, we built a bit-exact cached clone of `Mesmer-9B` (`max diff = 1e-5` against full forward passes) and steered an untuned chat model directly with Bayes' theorem across `192` forks in `184` words, literally cheating with the detector's own likelihoods.

Final score: **`0.0%` human**.

Chat-role framing tokens (`<|system|>`, `<|user|>`, `<|assistant|>`) drive human-syntax probability so close to zero inside the candidate support that multiplying by huge Bayes factors runs straight into $0 \times \infty = 0$. You cannot reweight probability mass that is no longer there.

Strip away the chat template and prefill `~1,700` words from genuinely published essays into the KV cache, and suddenly `Desklib` falls from `95.8%` to `34.9%`, and tokens `1` through `55` pass live Pangram 4.1 as human. Then, right around **token `56`**, the model's own freshly generated text edges past the literary prefix in attention recency and pulls induction heads straight back into AI cadence (**Law 6: Attention-Horizon Decay**): Pangram flips to `96%` AI and `ModernBERT` jumps from `51.9%` to `96.9%` at the exact same sentence boundary. Yet probing Layer 17 (`window = 0`, 24 heads) revealed that top style-cadence heads and top factual-retrieval heads split by a factor of **`1,277×`** (`1.532` vs. `0.0012`). Style and knowledge really are wired separately.

---

## V. The Bullet-List Curse, the Haunted Base Model, and What Works

Two last twists rounded out the picture.

First, **Law 7 (Compilation-vs-Thought Asymmetry)**. Hand a model pre-digested summary bullets to expand into an essay, and Pangram 4.1 nails it every single time, even with 3-gram copy blockers active and `11/11` Pangram-verified pre-2020 style anchors. Take the exact same run, step off the bullet list, and let the model reason forward from raw numbers in real time, and Pangram flips straight to **`69%–100%` human** (even while citing `Inkling-2-Mini`, `Qwen3.6`, `1,237×`, and `Mesmer-9B`). Compiling bullets into sentences has zero epistemic motion; the model already knows the destination, so surprisal flattens into tidy compression.

Second, **Law 8 (Cold-Start Vacuum & 2026 Base Saturation)**. Zero-prefix LoRA CFG still scored `0/28` on `Mesmer-9B` because style heads had no prior prose context to attend to. Worse, we stripped RLHF completely and prompted a raw, zero-post-training, zero-chat-template 2026 12B base model (`gemma-4-12B`) about storage engines. Without a single formatting instruction, it spontaneously typed:

> *"In this blog post, we'll explore... Conclusion... FAQ Section"*

`0.0%` `Mesmer`, `99.6%` `Desklib`, straight out of an untuned base model. Synthetic 2023–2026 web explainers have already crept into pretraining corpora. Where the RLHF went to school, I suppose.

So where does that leave us? You cannot reweight zero, but wherever probability mass still lives, logit-space geometry recovers it without touching weights. That led to **[GRAIL and GRAIL-SC](introducing_grail_and_grail_sc.md)**: clamp mid-word continuations tightly (`min_p = 0.02`, `T = 0.72`) so spelling survives, leave word starts unclipped down to a `9.5`-nat far-tail floor, bound morphological and semantic anti-echo inside a Fisher-Rao KL trust region, and subtract the aligned chat stream under an asymmetric plausibility gate (`boost_min_p = 0.015`).

Single-stream `GRAIL` runs at **`40.2 tok/s`** (`99.3%` of native `min_p`, `0.18 ms/tok` overhead) with exact **`63/80`** math and factual QA parity (`95%` factual). On unmodified stock open weights, `GRAIL-SC` beats `min_p` **`10W–2L`** on `Qwen3.6-35B-A3B` (`39.2 tok/s`, blind judge `9.2 / 9.2 / 7.1` vs. `7.6 / 8.9 / 5.5`), **`7W–1L`** on `Gemma-4-12B-it`, and **`8W–4L`** on `Meta-Llama-3.1-8B-Instruct`. And when you pair single-stream `GRAIL` with fine-tuned weights that have not had their rare-word tail sanded off (`Artaud`), it runs at **`54.0 tok/s`**, cuts stem echo from `0.322` to `0.114`, clears all four detectors simultaneously (`Desklib < 1%`, `TMR < 2%`, `ModernBERT < 3%`, `Mesmer` up to **`96.5%` human**), and hits **`100%` human** on live Pangram 4.1 past `1,000` words.

---

### Summary Reference: The Eight Laws

| Law | Mechanism | Primary Measurement | Architectures Verified |
| :--- | :--- | :--- | :--- |
| **1. Exit Veneer** | RLHF style bias concentrates at the exit | `L21 → L22` leaps `+0.640` nats (`69%` of gap); `50×`–`107×` final-layer tail drop | `Inkling-2-Mini`, `Qwen3-4B`, `Gemma-4-12B-it` |
| **2. Specialist MoE Cliques** | Opposing book vs. AI experts in exit layers | `L22 E91` `1,237×` AI vs. `E60` `63×` books; `L37 E115` `606×` books | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **3. Autoregressive Self-Echo** | Self-conditioning loops over stems | `2.15×` higher lagged `PMI_W16` (`0.8858` zero-training ROC-AUC) | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **4. `min_p` Truncation Barrier** | Uniform cutoffs amputate the rare-word tail | `18.3%` tokens `>5` nats in books vs. `0.0%–0.5%` under `min_p=0.05` | All 5 tested families |
| **5. First-Sentence Collapse** | Chat-role conditioning zeros human syntax | `P(human) → 0.0%` by tokens `8–24`; `192` Bayes forks still `0.0%` | `Inkling-2-Mini`, `Gemma-4`, `Qwen3.6` |
| **6. Attention-Horizon Decay** | Generated text overtakes prefix recency | Human tokens `1–55`, flips AI at `~56`; `1,277×` style/fact heads at `L17` | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **7. Compilation vs. Thought** | Expanding bullets flattens epistemic motion | Bullets trip Pangram; live reasoning flips `69%–100%` human | `Artaud`, `Qwen3.6-35B-A3B` |
| **8. Base Saturation & Cold Start** | Synthetic web text inside 2026 base corpora | Zero-prefix CFG `0/28` Mesmer; raw `gemma-4-12B` Base writes FAQ | `Artaud`, `Gemma-4-12B` Base |
