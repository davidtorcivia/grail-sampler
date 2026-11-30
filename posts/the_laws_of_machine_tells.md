# The Eight Laws of Machine Tells

*Drafted by `artaud-ink2m-v3-tech-rl130` with `GRAIL` (`GrailConfig.goldilocks()`), lightly fact-checked against lab logs.*

---

## I. The Paper-Thin Exit Veneer and Specialist MoE Cliques

At the input distribution, published books and AI-generated prose were nearly indistinguishable (`4.802` vs. `4.627` nats per token, a gap of only `0.175` nats). Through layer 21 (`91%` of network depth in 24-layer `Inkling-2-Mini`), the distributions remained similar. Then inside Layer 22, the final MLP transition, the gap widened by `+0.640` nats—`69%` of the model's entire RLHF bias accumulated in one single exit transition across all of its MoE experts combined. Our preliminary hypothesis had been that post-training reshaped the whole trunk, or that the pretrained model already preferred machine prose and RLHF simply sharpened it.

Probing showed that the pretrained literary weights were still almost entirely intact underneath a paper-thin exit veneer. Although the final output distribution looked uniformly flattened, the internal composition changed abruptly at the exit: different experts carried the pressure than in the earlier layers. When we calculated, for each expert, how often it fired on 16 canonical published books versus AI prose, the exit layers split cleanly into opposing cliques across completely different architectures. `Inkling-2-Mini` has 128 experts: `L22 E91` fired `1,237×` more often on AI than on books, and `E30` fired `1,006×` more often on AI, while inside the exact same layer `L22 E60` fired `63×` more often on books than AI (`E36`: `24×`, `E22`: `23×`). In `Qwen3.6-35B-A3B`, which has 256 experts and uses hybrid Gated-DeltaNet linear attention, `L37 E115` fired `606×` more often on books than AI while `L36 E194` fired `183×` more often on AI (`L38 E119`: `150×`). A `4 KB` zero-training router bias (`VELD`, `0.00 ms`) cut `Qwen3.6` self-echo by `41%` without touching a single trunk weight.

| Mechanistic Law | Primary Measurement | Architecture(s) Verified |
| :--- | :--- | :--- |
| **Law 1 — Exit Veneer** | `L21 → L22` leaps `+0.640` nats (`69%` of total RLHF gap) | `Inkling-2-Mini` (30B) |
| **Law 2 — Specialist MoE Cliques** | `L22 E91` `1,237×` AI vs `E60` `63×` books; `L37 E115` `606×` books | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **Law 3 — Autoregressive Self-Echo** | `2.15×` higher lagged `PMI_W16` (`0.8858` zero-training ROC-AUC) | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **Law 4 — `min_p` Truncation Barrier** | `18.3%` tokens `>5` nats in books vs `0.0%–0.5%` under `min_p=0.05` | All 5 tested families |
| **Law 5 — First-Sentence Support Collapse** | `P(human) → 0.0%` by tokens `8–24`; `192` Bayes forks still `0.0%` | `Inkling-2-Mini`, `Gemma-4`, `Qwen3.6` |
| **Law 6 — Attention-Horizon Decay** | Tokens `1–55` human, flips AI at `~56`; `1,277×` style/fact heads at `L17` | `Inkling-2-Mini`, `Qwen3.6-35B-A3B` |
| **Law 7 — Compilation-vs-Thought Asymmetry** | Compiling bullets trips Pangram; real-time discovery flips human | `Artaud`, `Qwen3.6-35B-A3B` |
| **Law 8 — Cold-Start Vacuum & 2026 Base Saturation** | Zero-prefix CFG hits `0/28` Mesmer; raw `gemma-4-12B` Base writes FAQ | `Artaud`, `Gemma-4-12B` Base |

---

## II. Tail Truncation and the Autoregressive Echo Chamber

Two of the strongest machine tells do not require inspecting hidden states at all—only next-token likelihoods.

First, heavy-tailed surprisal (**Law 4**). Across canonical published books, `18.3%` of tokens exceed `5.0` nats of surprisal, roughly one genuinely unexpected word every `5.4` tokens. Standard samplers—`T = 0.8` with `min_p = 0.05`—deterministically cap the surviving candidate set around `4.6` nats and zero out anything above it. Across every stock model we benchmarked, `min_p = 0.05` collapses the `>5`-nat tail to `0.0%–0.5%`, leaving long stretches of locally fluent, tightly concentrated filler below `4.5` nats. The prose remains grammatical and articulate, yet systematically stripped of the low-probability lexical turns that give real essays weight.

Second, long-range contextual self-echo (**Law 3**). Measuring lagged pointwise mutual information across a `16`-to-`60`-word window reveals that AI prose repeats its own content words and morphological stems `2.15×` more often than published books (`+1.977` vs. `+0.921` nats), separating AI from human books at `0.8858` ROC-AUC with zero training in `Inkling-2-Mini` (and `1.88×` in `Qwen3.6-35B-A3B`). Naive temperature scaling (`T = 1.3`) does not fix this: raising global temperature corrupts spelling inside mid-word subwords while leaving the autoregressive echo loop intact.

---

## III. First-Sentence Collapse, Support Zeroing, and Attention-Horizon Decay

Our causal `Mesmer-9B` oscilloscope gave us our most striking reading (**Law 5**). Stock chat models did not drift into AI voice gradually over the course of a page. Instead, `P(human)` crashed straight to `0.0%` between token `8` and token `24`—inside the very first sentence, the moment the model echoed the prompt back as a tidy explanatory thesis (`Δ = −2.80` nats).

To test whether that cliff was merely a sampling artifact, we built a bit-exact cached replica of `Mesmer-9B` (`max_diff = 1e-5` against full forward passes) and applied Bayes' theorem directly at every word boundary—steering an untuned chat model straight toward the detector's own human distribution across `192` forks in `184` words. Even under exact oracle-guided Bayesian inversion, the output still scored `0.0%` human. That result made the **Support-Collapse Theorem** unavoidable: chat-role framing tokens (`<|system|>`, `<|user|>`, `<|assistant|>`) crush human-syntax probability near zero inside the candidate support. Because any Bayesian reweighting is multiplicative over the base support, it cannot resurrect probability mass where the support is already zero: $0 \times \infty = 0$.

Stripping the chat template and prefilling the KV cache with `~1,700` words of published essays restored live human syntax (**Law 6**): `Desklib` fell from `95.8% → 34.9%`, and tokens `1–55` passed live Pangram 4.1 as human. Then, starting around token `56`, the model's own newly generated text overtook the literary KV prefix in attention recency, pulling induction heads back into repetitive self-echo anaphora and flipping Pangram 4.1 (`96%` AI) and `ModernBERT` (`51.9% → 96.9%`) at the exact same sentence boundary. Probing attention heads across layers `L12–L23` revealed why style and content can be decoupled cleanly: inside Layer 17 (`window = 0`, 24 heads), top style-cadence heads and top factual-retrieval heads split by a factor of **`1,277×`** (`1.532` vs. `0.0012`).

---

## IV. Compilation vs. Thought and 2026 Synthetic Pretraining Saturation

**Law 7**—the Compilation-vs-Thought Asymmetry—emerged when we tried to write grounded technical essays. Whenever we handed a model pre-digested summary bullets to expand into prose, the compiled sentences triggered Pangram 4.1 even with a `3`-gram copy blocker and `11/11` Pangram-verified pre-2020 technical anchors. The instant the exact same generation stepped off the bullet list and reasoned forward through raw numbers in real time, Pangram flipped to human (`69%` to `100%` human on hard ML prose citing `Inkling-2-Mini`, `Qwen3.6`, `1,237×`, and `Mesmer-9B`). Maximizing mutual information with pre-digested prompt bullets forces low-surprisal semantic compression—confident compilation mode with zero epistemic motion.

Finally, **Law 8** and our Step 85 base-model falsification test exposed the boundary of pure inference tricks. Zero-prefix LoRA CFG still scored `0/28` on `Mesmer-9B` because style heads had no prior prose context to attend to (Cold-Start KV Vacuum). Worse, when we stripped RLHF completely and prompted a raw 2026 12B base model (`gemma-4-12B`, zero post-training, zero chat template) on a systems topic, it spontaneously wrote *"In this blog post, we'll explore... Conclusion... FAQ Section"* (`0.0%` `Mesmer` human, `99.6%` `Desklib` AI). Synthetic 2023–2026 web explainers have now propagated deeply enough into pretraining corpora that RLHF is no longer the exclusive source of machine voice. Decoding geometry alone—our [GRAIL and GRAIL-SC samplers](introducing_grail_and_grail_sc.md)—can sweep encoder detectors across stock models at `0 MB` extra weights, while clearing deep autoregressive detectors on long technical essays requires restoring pre-2020 support in the prompt framing or the weights themselves.
