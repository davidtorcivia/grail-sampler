# GRAIL & GRAIL-SC: Geometric Riemannian Anti-Echo and Self-Contrastive Decoding for Long-Horizon LLM Prose

**David Torcivia**  
*November 2026*  
**Code:** [github.com/davidtorcivia/grail-sampler](https://github.com/davidtorcivia/grail-sampler)

---

## Abstract

Standard autoregressive truncation samplers (`top_p`, `min_p`, temperature scaling) apply a uniform probability threshold across all decoding positions. Across five model families and four calibrated neural detectors, we show that uniform truncation induces two opposing failure modes: hard cutoffs (`min_p = 0.05`) cap per-token surprisal at $\approx 4.6$ nats—collapsing the $>5$-nat rare-token tail from $18.3\%$ in published prose to $0.0\%\text{–}0.5\%$—while removing truncation causes spelling corruption on intra-word subwords and fails to suppress $2.15\times$ excessive long-range morphological self-echo. We introduce **GRAIL** (*Geometric Riemannian Anti-Echo and Long-Horizon Decoding*) and **GRAIL-SC** (*Self-Contrastive Manifold Decoding*), a model-agnostic, zero-extra-weight (`0 MB`), zero-hook logit-space decoding framework implemented identically for PyTorch/HuggingFace and Apple Silicon MLX. GRAIL decouples intra-word subword spelling from unclipped word-boundary lexical choice, composes split-scale unembedding anti-echo, sentence-to-sentence semantic velocity, prompt-exempt Latinate anti-nominalization, and JSD-gated black-box RLHF-subtraction ($\log P_+ - \log P_-$) via Fisher-Rao Gram-Schmidt orthogonalization inside a hard second-order KL trust region, and stabilizes long-horizon entropy with a two-sided Goldilocks surprisal thermostat. Across 138 raw-document essays on four stock architectures (`Qwen3-4B`, `SmolLM2-1.7B`, `Inkling-2-Mini`, `Qwen3.6-35B-A3B`), GRAIL and GRAIL-SC cut DeBERTa-v3 (`Desklib`) AI scores by $50\text{–}79$ percentage points, reduce morphological stem echo by $30\text{–}56\%$, and lift `Mesmer-9B` human probability $24\times$ on stock `Qwen3.6-35B-A3B` ($19.1\%$ mean; $81.7\%$ technical / $97.1\%$ literary peak). In clean chat mode (`enable_thinking=False`) on stock `Qwen3.6-35B-A3B`, `GRAIL-SC v0.5` drops `Desklib` from $95.2\% \to 24.3\%$, `TMR-RoBERTa` from $35.7\% \to 2.9\%$, and `ModernBERT` from $98.8\% \to 3.9\%$ (sweeping all three encoders to $4.3\% / 1.6\% / 1.4\%$ on $798$-word systems prose). Finally, we characterize the **Radon–Nikodym support-collapse boundary**: chat-role tokens and 2026 synthetic pretraining saturation can zero out human syntactic support before sampling begins, delineating the exact boundary between pure decoding geometry and weight-space intervention.

---

## 1. Introduction

Why does long-horizon prose from modern instruction-tuned language models read as mechanically uniform even at high parameter counts? Through mechanistic probing across sparse Mixture-of-Experts (`Inkling-2-Mini`, 30B/128 experts), hybrid linear-attention MoE (`Qwen3.6-35B-A3B`, 256 experts), and dense transformers (`Gemma-4-12B-it`, `Qwen3-4B`, `SmolLM2-1.7B`), we identify four decoding-accessible statistical distortions alongside deeper representational constraints:

1. **The `min_p` Truncation Barrier:** Canonical published books cross $5.0$ nats of surprisal ($-\log P(y_t \mid y_{<t}) > 5$) on $18.3\%$ of tokens (roughly once every $5.4$ tokens). Under `T = 0.8, min_p = 0.05`, the hard threshold deterministically zeroes out tokens above $\approx 4.6$ nats, reducing $>5$-nat frequency to $0.0\%\text{–}0.5\%$.
2. **Subword vs. Word-Boundary Conflation:** Simply removing truncation (`T = 1.0, top_p = 1.0`) restores the rare-token tail but applies the same dispersion to mid-word BPE continuations as to word starts, producing spelling artifacts (`algoritm`), glued words (`Thegarageis`), and hyphen-break glitches.
3. **Excessive Autoregressive Self-Echo:** Autoregressive attention repeats its own content words and 5-character morphological stems (`layer`, `layers`, `layering`) $2.15\times$ more often than published prose over a lagged $16\text{–}60$-word window ($+1.977$ vs. $+0.921$ nats PMI; $0.8858$ zero-training ROC-AUC).
4. **RLHF Typicality & Nominalization Drift:** Post-trained chat models concentrate probability on Latinate nominalizations (`manifestation`, `oscillation`, `operational`, `paradigm`) and discourse signposts (`Furthermore`, `Ultimately`), while entering the assistant chat-role token collapses initial $>5$-nat support from $15\text{–}20\%$ down to $0\text{–}3\%$.

`GRAIL` and `GRAIL-SC` address these four distortions purely in logit space—using only the model's next-token logits $z_t \in \mathbb{R}^{|V|}$, its tokenizer vocabulary, and (optionally) its own $L_2$-normalized unembedding matrix $W_{\text{norm}} \in \mathbb{R}^{|V| \times d}$—with **`0 MB` extra weights** and **`0` model hooks**.

![GRAIL and GRAIL-SC Pipeline](../assets/tail_split_architecture.svg)

---

## 2. Preliminaries: Fisher-Rao Geometry on the Top-$K$ Simplex

Let $z \in \mathbb{R}^K$ denote the top-$K$ plausible next-token logits ($K = 96$) with softmax distribution $p_i = \exp(z_i) / \sum_j \exp(z_j)$. Perturbing $z \mapsto z + \delta$ induces an exponential-family shift whose second-order Kullback–Leibler divergence is governed by the Fisher-Rao Riemannian inner product:

$$\langle u, v \rangle_{g_p} = \operatorname{Cov}_p(u, v) = \sum_{i=1}^K p_i \bigl(u_i - \mathbb{E}_p[u]\bigr)\bigl(v_i - \mathbb{E}_p[v]\bigr)$$

$$D_{\text{KL}}\bigl(p \,\|\, p_{z+\delta}\bigr) = \frac{1}{2} \|\delta\|_{g_p}^2 + O\bigl(\|\delta\|^3\bigr)$$

Naive additive logit penalties sum linearly across heuristics (repetition penalty + contrastive delta + stylistic bias), causing runaway KL spikes on uncertain tokens and grammar breakage on forced tokens. Instead, given a list of raw steering signals $\{(d^{(m)}, w_m)\}_{m=1}^M$, **Riemannian Gram-Schmidt Composition** centers each vector $\tilde{d}^{(m)} = d^{(m)} - \mathbb{E}_p[d^{(m)}]$, orthogonalizes it under $g_p$ against prior basis vectors $\{b^{(1)}, \dots, b^{(r)}\}$:

$$u^{(m)} = \tilde{d}^{(m)} - \sum_{j=1}^r \frac{\langle \tilde{d}^{(m)}, b^{(j)} \rangle_{g_p}}{\langle b^{(j)}, b^{(j)} \rangle_{g_p}} b^{(j)}$$

forms $\Delta = \sum_m w_m u^{(m)}$, and radially projects $\Delta$ into an explicit KL trust region of budget $\kappa = \texttt{kl\_budget}$:

$$z' = z + \min\!\left(1,\; \frac{\sqrt{2\kappa}}{\|\Delta\|_{g_p}}\right) \Delta$$

Two properties follow immediately:
1. **Syntactic Protection:** On a syntactically forced token ($p_0 \to 1$), $\operatorname{Var}_p(u) \to 0$, so Fisher-centered perturbations vanish naturally rather than corrupting grammar.
2. **Exact Non-Interference:** Writing $z'$ back strictly over the top-$K$ indices (`z_mod[cand_ids] = cand_vals`) leaves the remaining $|V| - K$ tail logits completely unclipped and preserves upstream `-inf` masks without `NaN`.

---

## 3. Single-Stream `GRAIL`

### 3.1 Word-Boundary vs. Subword-Continuation Tail Split
For every vocabulary entry, we precompute a boolean word-start mask $\mathcal{W}$ (leading space, newline, tab, or non-alphanumeric character) and an alphabetic-join mask $\mathcal{A}$. At step $t$, let $m_{\text{ws}} = \sum_{i \in \mathcal{W}} p_i$ over top-$K$.

- **Mid-word continuation** ($\text{argmax}(z) \notin \mathcal{W} \land m_{\text{ws}} < 0.20$): clamp tightly with $\texttt{min\_p} = 0.02$ at $T = 0.72$ and ban newline tokens. No anti-echo, contrastive, or temperature boosts fire inside a word.
- **Word boundary** (all other steps): keep the full vocabulary tail **100% unclipped**. When the previous token ended with an alphabetic character and $m_{\text{ws}} \ge 0.45$, suppress low-probability alphabetic joins ($p < 0.025$) by $-8.0$ logits to prevent glued words (`Thegarageis`).

**Exact Byte-Level BPE Vocabulary Decoding.** GPT-2, Qwen, Llama, and Inkling tokenizers serialize non-ASCII UTF-8 bytes as shifted Latin codepoints in `U+0100..U+0143` (e.g., `"—"` as `"âĢĶ"`, Arabic `"بين"` as `"Ø¨ÙĬÙĨ"`). Naive Unicode scans over `tok.get_vocab()` miss $100\%$ of non-Latin and em-dash tokens on these models. Decoding every vocabulary piece through the exact inverse GPT-2 byte table once at initialization ($\approx 0.4\text{ s}$) accurately masks `43,547` non-Latin and `249` em-dash tokens on `Qwen3` (`60,860` / `17` on `Inkling-2`), eliminating foreign-script leaks across all tested essays (`NL = 0`).

### 3.2 Split-Scale Morphological Stem Anti-Echo
Let $W_{\text{norm}} \in \mathbb{R}^{|V| \times d}$ be the $L_2$-normalized output embedding matrix and $Q_{\text{prompt}} \in \mathbb{R}^{d \times r}$ an orthonormal SVD basis of non-function prompt content tokens. For every non-function generated token $y_t$:

- **Slow document EMA** ($\tau_{\text{slow}} \approx 125\text{–}250$ tok, decay $0.992$): projected orthogonal to the prompt subspace, $u_{\text{slow}}^{\perp} = u_{\text{slow}} - Q_{\text{prompt}} Q_{\text{prompt}}^\top u_{\text{slow}}$, preventing thematic drift away from the prompt while repelling long-range self-paraphrase.
- **Fast local EMA** ($\tau_{\text{fast}} \approx 15$ tok, decay $0.88$) **+ 64-token 5-character morphological stem log-frequency damper** (`-log(1 + count(stem5))`) **+ stale-echo damper** (lag window $[-320, -10]$): left **unprojected** so even prompt nouns cannot loop verbatim within a single paragraph.
- **Semantic Velocity (optional):** At sentence starts (`sent_tok_pos <= 6`), repels the previous sentence's $Q_{\text{prompt}}$-orthogonal mean embedding vector, curbing adjacent-sentence paraphrase loops.

All vectors are composed inside `riemann_compose` under `kl_budget`.

### 3.3 Two-Sided Goldilocks Surprisal Thermostat (`v0.5.0`)
Tracking a rolling $64$-token window of raw base surprisals $\bar{s}_t$ and rare-token fraction $\bar{r}_{5,t} = \frac{1}{64}\sum \mathbb{1}[s > 5]$:

- **Lower bound (flat RLHF valley escape):** When $\bar{s}_t < 2.15$, smoothly lifts word-boundary sampling temperature:
  $$T_{\text{eff}} = \max\!\left(T_{\text{base}},\; 1.0 + \texttt{flat\_temp\_boost} \cdot \operatorname{clip}\!\left(\frac{2.15 - \bar{s}_t}{1.15}, 0, 1\right)\right)$$
  Because intra-word steps remain locked at $T = 0.72$, lifting $T_{\text{eff}}$ up to $1.20$ restores flat technical valleys without spelling errors.
- **Upper bound (surreal-drift ceiling):** When $\bar{s}_t > 2.68$ and $\texttt{hot\_temp\_cool} > 0$, softly cools:
  $$T_{\text{eff}} = \max\!\left(0.84,\; 1.0 - \texttt{hot\_temp\_cool} \cdot \operatorname{clip}\!\left(\frac{\bar{s}_t - 2.68}{0.65}, 0, 1\right)\right)$$
  and damps perturbation gain `thermo_gain`, locking long-horizon prose inside the human Goldilocks band without tail truncation.

### 3.4 Universal Prompt-Exempt Anti-Nominalization Filter (`v0.5.0`)
An acoustic comparison of 12 pre-2020 human technical essays ($99.5\%$ `Mesmer-9B` human at $1{,}000$ words) against stock `Gemma-4-12B-it` ($0.0\%$) revealed zero overlap in Latinate nominalization density ($1.1\%\text{–}3.1\%$ vs. $4.0\%\text{–}8.6\%$) and mean word length ($4.25\text{–}4.85$ vs. $5.06\text{–}5.63$). When `anti_nominalization > 0`, GRAIL adds a $-1.0$ Fisher-Rao tangent vector strictly on plausible ($p_{\text{raw}} \ge 5 \times 10^{-4} p_{\max}$) word-start tokens matching a curated RLHF-filler lexicon or `^[a-z]{5,}(tion|sion|ment|ity|ance|ence|ization|izing|ism|ality|ational|ological)$` ($\ge 9$ chars), **automatically exempting every 5-character stem appearing in the prompt** so domain terms (e.g., `quantization`, `compaction`) are never penalized.

### 3.5 Adaptive Cliff-Flip, Clause-Phase Split & Basin-Fork
- **Split-Support Cliff-Flip + Varentropy-Gated `PhaVE-XTC`:** Gently flattens narrow bimodal top-6 peaks while preserving head mass, and fires `PhaVE-XTC` only when varentropy $V \ge 1.35$ and entropy $H \ge 0.90$. With `adaptive_cliff_xtc=True`, both activate *only* inside flat valleys ($\bar{r}_5 < 13.5\%$ or $\bar{s} < 2.35$); with `clause_phase_split=True`, XTC fires only at sentence/clause pivots (`sent_tok_pos <= 5` or `clause_tok_pos <= 2`).
- **On-Manifold Basin-Fork (MLX):** Samples $4$ short branches ($44\text{–}56$ tok) at Sentence 1 and rescue-only $3$-branch forks at paragraph breaks using `<0.5 ms` bit-exact KV/DeltaNet cache rewind to escape bistable Sentence-1 AI valleys.

### 3.6 Stateful Anti-Antithesis Clause-Pivot Guard (`v0.6.0`) & Prompt Hygiene
Stock RLHF models frequently emit balanced contrastive templates (*"is not merely X; it is Y"*, *"does not X; it Ys"*), which are further amplified by "pink-elephant" negative system instructions (explicitly writing *"Avoid 'is not X; it is Y'"* primed $3$ opening antithesis hits on `Qwen3.6-35B-A3B` in Step 89, which dropped to $0$ when the instruction was removed in Step 91b). When `anti_antithesis > 0`, GRAIL tracks clause-level negation state outside quotation marks and applies a deterministic pre-Riemann syntax guard directly to word-boundary logits: damping contrastive hedges (`merely`, `just`, `simply`) immediately after a negation trigger (`-2.0`), semicolon/em-dash contrastive pivots (`; it`, `— rather`, `; instead`) (`-2.6`), comma contrastive pivots (`-2.2`), and semicolons/dashes inside negated clauses (`-1.1`), plus a `-3.5` branch-scoring penalty inside MLX Basin-Fork. Placing this guard alongside the discourse/em-dash syntax masks (rather than inside the KL-budgeted Fisher-Rao composition) prevents other tangent vectors from drowning it out while keeping it completely silent on clean prose (cutting `ModB0` from $87.5\% \to 5.8\%$ when an unprompted antithesis pivot fires in Step 91, and achieving $12/12$ `anti = 0` across all `v0.7.0` evaluations in Steps 92 and 94).

### 3.7 Throughput Optimizations, Syntactic-Opener Anti-Echo & Batched SMC (`v0.7.0`)
- **Branchless 2-Eval Hot Loop & `32×` Smaller `lm_norm`:** Replacing per-delta `.item()` host syncs inside `riemann_compose` and Cliff-Flip with branchless GPU `where` masks, replacing `O(320)` per-token dict rebuilds with `O(1)` sliding-window counters (fully GPU-vectorized via dense `stem5_id` tensors in PyTorch), using top-96 mid-word clamping, and storing `lm_norm` in FP16 (`1,017 MB`, $2\times$ smaller) or Johnson–Lindenstrauss `proj_dim=128` FP16 (`63.6 MB`, $32\times$ smaller than `2,034 MB` FP32) lifts single-stream `GRAIL` on Apple Silicon `Qwen3.6-35B-A3B` from $28.1 \to 38.9\text{ tok/s}$ ($88\%$ of `std_minp`'s $44.3\text{ tok/s}$).
- **Batched `B = 2` `GRAIL-SC` & Batched `B = 4` Continuous Trajectory SMC (`GrailSMCSampler`):** Because single-token decode is memory-bandwidth bound, merging `(pos, neg)` into a single `B = 2` batched cache across `KVCache`, `RotatingKVCache`, and hybrid DeltaNet `ArraysCache` (`make_batched_sc_stepper`) lifts `GRAIL-SC` from $15.6 \to 32.4\text{ tok/s}$ ($2.08\times$ vs `v0.5`, $1.60\times$ vs sequential `v0.7`). Extending the same native `.merge()` / `.filter()` GPU resampling to `B = 4` parallel trajectories (`GrailSMCSampler`, $19.7\text{ tok/s}$) turns GRAIL into a continuous trajectory-level Fisher-Rao particle filter that prunes single-token outlier spikes ($s > 9.5$ nats), discourse clichés, and antithesis in real time.
- **Syntactic-Opener Anti-Echo (`anti_syntax_echo`) & Clause-Phase Surprisal Wave (`surprisal_wave`):** Fisher-Rao damping of repeated sentence-opener grammatical classes (Determiner, Pronoun, Subordinator, Preposition, Adverb) over a $5$-sentence window, plus an optional clause-start exploration wave motivated by Step 93's $+0.97$-nat human clause-opener peak (kept opt-in at `0.0` by default to prevent overheating already-expressive raw-document streams).

### 3.8 Extreme-Tail Floor, Anchor-Refresh `GRAIL-SC`, Temperature-Equalized JSD & `98%`-Native Metal Execution (`v0.8.0`)
- **Extreme-Tail Floor (`tail_floor_nats = 9.5`):** While `min_p = 0.05` clips at $\approx 3.0\text{–}4.6$ nats and destroys the $5\text{–}9$ nat human tail, fully unbounded tails allow rare $>9.5$-nat tokens ($p < 7.5 \times 10^{-5}\, p_{\max}$) to inject isolated coherence glitches. Masking strictly below $\max(z_{\text{mod}}) - 9.5$ preserves $100\%$ of the $5\text{–}9$ nat Goldilocks human tail while eliminating extreme outlier spikes—lifting blind cross-family `Gemma-4-12B-it` judge Coherence by **$+2.0$ to $+2.5$ points** ($6.0 \to 8.0\text{–}8.5 / 10$, Step 95).
- **Anchor-Refresh `GRAIL-SC` (`neg_refresh_window = 96`) & Temperature-Equalized JSD (`probe_temp = 1.25`):** In long-horizon dual-stream decoding, feeding hundreds of shared generated tokens into both caches dilutes the negative prompt's contrastive prior (`llr_late` decayed to $0.10\text{–}0.21$ in Step 95). Periodically re-anchoring *only* the negative stream at paragraph boundaries to `[neg_prompt + last_96_tokens]` (leaving the positive KV cache untouched) lifts late-essay LLR **$3.1\times$ on average** ($0.206 \to 0.642$), **$3.6\times$ on long chat technical prose** ($0.103 \to 0.368$), and **$10.7\times$ on `tech_btrees`** ($0.136 \to 1.458$). Simultaneously, computing the JSD gate at `probe_temp = 1.25` whenever $H(P_+) < 0.95$ prevents sharp RLHF peaks from zeroing out the contrast gate.
- **`@mx.compile` + `mx.async_eval` Pipeline Overlap & Batched `B = 2k` S1/P-Fork:** Fusing top-96 selection/statistics under `@mx.compile`, overlapping CPU rolling-state updates behind asynchronous Metal forward passes (`mx.async_eval`), and expanding `GRAIL-SC`'s `B = 2` cache to `B = 2k` in-place via `cache.filter(...)` during S1/P-Fork (with zero replay pass) pushes single-stream `GRAIL v0.8` to **`38.9 tok/s`** (**`98.0%`** of bare `std_minp`'s `39.7 tok/s`, or **`0.52 ms/tok`** total overhead) and lifts full end-to-end `GRAIL-SC` (with S1/P-Fork + Anchor-Refresh) by **`+32%`** (`19.8 \to 26.1 tok/s`, Step 97). Batch-vectorizing `GrailSMCSampler` (`2` Metal syncs per step + `mx.async_eval`) reaches **`20.5 tok/s`** at `B = 4` (purely GPU MoE expert-bandwidth bound on 256-expert `Qwen3.6`) and **`18.2 tok/s`** for 6-stream `GRAIL-SC-SMC` (`K = 3, B = 6`).

### 3.9 1-Sync Pure-GPU MLX Execution, Batched `B = k` S1/P-Fork, Colon/Semicolon Cooldown & Sentence-Aligned Forensic SMC (`v0.9.0`)
- **1-Sync Pure-GPU Engine (`99.3%` of Native `std_minp`):** Replacing the remaining per-token Python `for j in range(96)` stem/nominalization/opener loops and `.tolist()` host copies with tiny GPU ring-buffer comparisons (`[96, 64]` and `[96, 310]` int32 broadcasts), a branchless mid-word/word-boundary split, and a zero-allocation `@mx.compile` finalizer collapses `GRAIL`, `GRAIL-SC`, and `GrailSMCSampler` to **1 single Metal `mx.eval` per token**—matching bare `std_minp`'s sync count. On Apple Silicon `Qwen3.6-35B-A3B` (`proj_dim=128`, `63.6 MB`), single-stream `GRAIL v0.9` reaches **`40.2 tok/s`** vs. `std_minp`'s **`40.5 tok/s`** (**`99.3%` native speed, `0.18 ms/tok` total overhead**); `make_batched_grail_stepper` preserves native `B = 1` caches (`KVCache`/`RotatingKVCache`) during decode and merges/extracts `B = k` on demand at S1/P-Fork checkpoints, lifting `GRAIL + Fork` by **`+43%`** (`23.4 \to 33.5 tok/s` on `Qwen3.6`; `31.8 tok/s` on dense `Gemma-4-12B-it`).
- **Forensic `Mesmer` Signal Alignment (`colon_semi_cooldown_steps = 28`, `WEB_ARTIFACT_RE`, Sentence-Aligned SMC):** Comparing stock `Qwen3.6` `Mesmer` wins ($\ge 40\%$, $n = 9$) against non-truncated losses ($< 5\%$, $n = 38$) revealed $2.3\times$ higher colon/semicolon density ($0.16$ vs. $0.07$/sentence), $+2.66\text{w}$ higher sentence-length std ($12.22$ vs. $9.57$), and $-0.21$ shorter mean word length ($4.71$ vs. $4.92$) in wins. Adding `colon_semi_cooldown_steps = 28`, `WEB_ARTIFACT_RE` filtering, and sentence-boundary resampling (snapping SMC resamples to `.!?` rather than cutting mid-sentence) pushes 100% stock `Qwen3.6-35B-A3B` on Step 94/95's exact 4 raw-doc prompts to **`29.3%` mean `Mesmer` (`GRAIL-SMC v0.9`, Judge `8.0/8.0/7.8`)** and **`24.8%` mean / `98.8%` peak `Mesmer` + `25.7%` Desklib + `2.7%` ModB0 + `0.201` stEcho + `0` anti + Judge `8.0/8.5/8.0` (`GRAIL-SC-SMC v0.9`)**, alongside a **`9 / 10 / 9`** 589-word chat systems sweep (`2.4% / 1.5% / 2.2%`, Step 100).
- **Rank-$k$ Final-Layer Subspace Probe (Step 98, Negative/Diagnostic Finding):** Calibrating the SVD of $\Delta h_{\text{chat}} - \Delta h_{\text{raw}}$ at the final layer confirmed that a single direction explains $85.8\%$ of the final-layer chat shift on `Qwen3.6` ($72.0\%$ on `Gemma-4`). Subtracting $0.8\,\overline{\Delta h}$ at `L39` on `Qwen3.6` lifted token-0 chat tail from $4.2\% \to 13.3\%$ and cut `chat_lit_boredom` `Desklib` ($100\% \to 33\%$) and `TMR0` ($98.6\% \to 4.5\%$) at `B = 1` (`33.2 tok/s`), yet chat `Mesmer` remained $0.0\%$ (and `Gemma-4` suffered token collapse)—confirming that chat-role attention persists across all earlier layers and establishing role-free framing + `GRAIL-SC` as the principled zero-hook solution.

---

## 4. Self-Contrastive `GRAIL-SC`

When the model's own RLHF typicality attractor dominates single-stream logits, **GRAIL-SC** runs two synchronized KV streams of the **exact same weights** (`0 MB` extra parameters):
- $P_+(y_t \mid x_+, y_{<t})$: clean author framing or role-free document header via `auto_document_frame` (bypassing Law 5 chat-role collapse).
- $P_-(y_t \mid x_-, y_{<t})$: the model's own bare default chat stream (or `DEFAULT_NEG_RLHF_SYSTEM`) fed the **identical** generated token history $y_{<t}$.

At each word boundary, GRAIL-SC computes the top-96 Jensen–Shannon divergence $D_{\text{JS}}(P_+ \| P_-)$ on raw pre-guard logits and gates the clamped log-likelihood ratio:

$$g_{\text{JS}} = \min\!\left(1,\; \frac{D_{\text{JS}}(P_+ \| P_-)}{\tau_{\text{JS}}}\right), \qquad d_{\text{RLHF}} = \mathbb{1}_{\text{active}} \cdot \operatorname{clip}\!\bigl(\log P_+ - \log P_-,\; -c,\; +c\bigr)$$

where $\mathbb{1}_{\text{active}}$ masks out `eos_mask`, ultra-low-probability tail noise ($p < 5 \times 10^{-4} p_{\max}$), and high-confidence function words ($p > 0.75$). Crucially, `d_RLHF` is composed inside the same Fisher-Rao KL trust region alongside split-scale anti-echo and `anti_nominalization`.

---

## 5. Experimental Setup

We evaluate across **four calibrated open-weight detector architectures** spanning four model families—**Mesmer-9B** (Qwen3.5-9B, $1.0000$ ROC-AUC on our calibration set), **Desklib** (DeBERTa-v3-large, $0.9784$ AUC), **TMR-RoBERTa** (hard-negative-mined RoBERTa, whitespace-normalized `TMR0`, $0.9353$ AUC), and **ModernBERT** (RAID+MAGE, whitespace-normalized `ModB0`, $0.9129$ AUC)—alongside **Slop** purity (higher better, $1.000$ = zero cliché hits), morphological stem echo (`stEcho`), nominalization rate (`nom%`), antithesis count (`anti`), non-Latin leak count (`NL`), and live **Pangram 4.1** checks on long-horizon ($1{,}000+$ word) essays.

---

## 6. Results

### 6.1 Cross-Architecture Stock LLM Benchmark (Step 65, 138 Essays)

![Cross-Architecture Stock Benchmark](../assets/cross_arch_benchmark.svg)

| Stock Model Architecture | Sampler | $n$ | Mesmer P(H) | Desklib AI% | TMR AI% | ModB AI% | >5n | stEcho | Slop | tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct` (Dense) | `std_minp` | 12 | 0.0% | 99.8% | 98.6% | 98.6% | 0.2% | 0.358 | 0.691 | 56.4 |
| `Qwen3-4B-Instruct` (Dense) | `raw_t10` | 12 | 0.1% | 80.9% | 98.5% | 98.8% | 10.7% | 0.230 | 0.645 | 54.5 |
| `Qwen3-4B-Instruct` (Dense) | **`GRAIL`** | 12 | 0.0% | **54.1%** | 98.4% | 98.7% | 11.8% | **0.183** | **0.745** | 33.4 |
| `Qwen3-4B-Instruct` (Dense) | **`GRAIL-SC`** | 6 | **0.5%** | **35.9%** | 98.4% | 98.7% | 12.9% | 0.218 | 0.557 | 19.8 |
| `SmolLM2-1.7B` (Llama) | `std_minp` | 12 | 0.0% | 99.9% | 98.5% | 98.9% | 0.5% | 0.497 | 0.708 | 110.8 |
| `SmolLM2-1.7B` (Llama) | **`GRAIL`** | 12 | 3.2% | **23.2%** | **89.5%** | **83.6%** | 24.8% | **0.156** | **0.904** | 59.9 |
| `Inkling-2-Mini` (Sparse MoE) | `std_minp` | 12 | 0.0% | 73.0% | 98.4% | 98.8% | 0.1% | 0.344 | 0.462 | 61.0 |
| `Inkling-2-Mini` (Sparse MoE) | **`GRAIL`** | 12 | 0.1% | **22.4%** | 98.0% | 96.8% | 13.1% | **0.150** | **0.825** | 34.4 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | `std_minp` | 6 | 0.0% | 99.5% | 98.6% | 98.8% | 0.0% | 0.303 | 0.697 | 49.5 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | **`GRAIL`** | 6 | 0.2% | **20.5%** | **97.9%** | 99.1% | 16.2% | **0.160** | 0.741 | 29.7 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | **`GRAIL-SC`** | 6 | **19.1%** | 20.8% | 98.0% | 99.0% | 18.2% | 0.186 | **0.864** | 17.9 |

With the Step 68 exact byte-level BPE decoder added, 100% stock `Qwen3.6-35B-A3B` + `GRAIL-SC` hit `81.7%` `Mesmer P(H)` and `11.4%` `Desklib` on technical `q_tech_3` (`NL = 0` across all 17 essays).

### 6.2 Clean Chat-Mode Stock Validation (`v0.5.0`, Step 89)

Testing `GRAIL v0.5` and `GRAIL-SC v0.5` inside standard `enable_thinking=False` chat mode across 2 technical + 1 literary ~750–800w prompts with zero war-story framing:

![Step 89 Clean Chat-Mode 3-Encoder Sweep](../assets/step89_stock_3encoder_sweep.svg)

| Stock Model | Sampler | tok/s | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | nom% | wLen | stEcho | NL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-12B-it` | `std_minp` | 43.0 | 97.2% | 65.6% | 98.7% | 0.0% | 5.1% | 5.08 | 0.250 | 0 |
| `Gemma-4-12B-it` | **`GRAIL v0.5`** | **26.1** | **57.3%** | **32.7%** | **37.3%** | 6.7% | **3.0%** | 4.81 | **0.139** | 0 |
| `Gemma-4-12B-it` | **`GRAIL-SC v0.5`** | 14.4 | 64.0% | 33.7% | 38.0% | 6.0% | **2.5%** | 4.82 | 0.151 | 0 |
| `Qwen3.6-35B-A3B` | `std_minp` | 42.9 | 95.2% | 35.7% | 98.8% | 0.0% | 5.5% | 5.30 | 0.178 | 0 |
| `Qwen3.6-35B-A3B` | **`GRAIL v0.5`** | **28.1** | **45.1%** | **3.4%** | **3.8%** | 9.7% | 3.4% | 5.09 | **0.115** | 0 |
| `Qwen3.6-35B-A3B` | **`GRAIL-SC v0.5`** | 15.6 | **24.3%** | **2.9%** | **3.9%** | 6.0% | **2.8%** | **4.85** | 0.128 | 0 |

On individual $750\text{–}798$-word systems essays, `Qwen3.6` + `GRAIL-SC v0.5` swept all three neural encoders (`real_tech_1`: `4.3% / 1.6% / 1.4%`, `Slop = 1.000`; `real_tech_2`: `0.6% / 1.5% / 5.8%`), while single-stream `Gemma-4` + `GRAIL v0.5` swept 3/3 on `real_tech_2` (`7.8% / 1.5% / 2.5%` at `26.7 tok/s`).

### 6.3 Leave-One-Out Ablation & Goldilocks Sweep (Steps 67 & 88)

![Leave-One-Out Ablation](../assets/leave_one_out_ablation.svg)

Our 56-essay leave-one-out ablation (Step 67) establishes that Subword Split ($13\times$ `Mesmer` drop when removed on `Artaud v3`), Stem Anti-Echo ($8\times$ `Mesmer` drop, $+27\text{–}41\%$ `stEcho`), and Basin-Fork ($+14.2\text{pp}$ `Desklib` on `Qwen3-4B`; $6.5\times$ `Desklib` on `Artaud v3`) are universally load-bearing. Crucially, `Cliff-Flip + PhaVE-XTC` exhibits a **phase-regime split**: removing it hurts collapsed stock RLHF (`Qwen3-4B` $+16.4\text{pp}$ `Desklib`), while gating it off on already-vibrant prose (`Artaud v3`, natural $>5\text{n} \ge 15\%$) lifts `Mesmer` $2.9\times$ ($7.9\% \to 22.8\%$) and cuts `Desklib` to $0.3\%$. This directly motivates `adaptive_cliff_xtc=True`.

![Goldilocks Thermostat Sweep](../assets/goldilocks_thermostat_sweep.svg)

In our 24-essay two-sided Goldilocks sweep (Step 88, `Artaud v3-tech-RL130`), `GrailConfig.goldilocks()` (`flat_temp_boost=0.20, hot_temp_cool=0.12, kl_budget=0.24, adaptive_cliff_xtc=True`) achieved `4/4 Slop = 1.000`, `4/4 anti = 0`, `Desklib = 0.7%`, `TMR0 = 1.9%`, Tech `ModB0 = 1.6%`, and peak `Mesmer = 97.2% HUMAN` (`long_lit_2`, $963\text{w}$). **Negative findings:** aggressive flat boost (`flat_temp_boost = 0.32`) and forced short-sentence period injection (`bursty_cadence`) collapsed `Mesmer` from $54.9\% \to 1.7\%\text{–}1.9\%$ via detectable local temperature/punctuation warps and were excluded from `grail_sampler`.

### 6.4 Long-Horizon Verification (`1,000+` Words & Live Pangram 4.1)
Paired with unaligned prose weights (`Artaud v3` / `v3-tech-RL130`), `GRAIL` sustains coherent $889\text{–}1{,}098$-word essays past Pangram 4.1's high-accuracy threshold:
- `Artaud v3` + `GRAIL` (`long_lit_2`, $1{,}098\text{w}$): **4/4 local sweep** (`Mesmer 47.3% H / Desklib 0.1% / TMR 1.4% / ModB 1.6% / Slop 1.000`) and **`100% HUMAN` on live Pangram 4.1**.
- `Artaud v3` + `GRAIL` (`long_lit_1`, $1{,}075\text{w}$): **`96% HUMAN` on live Pangram 4.1** (Step 64: `91.9%` `Mesmer HUMAN`).
- `Artaud v3-tech-RL130` + `GRAIL` (`real_tech_1`, $889\text{w}$, Step 86): **4/4 held-out technical sweep** (`Mesmer 54.8% H / Desklib 0.5% / TMR0 3.1% / ModB0 1.7% / Slop 1.000 / anti 0`).
- **100% Stock `Qwen3.6-35B-A3B` (`0 MB` extra weights, Step 92):** `GRAIL-SC v0.7` (`anti_syntax_echo=1.0, surprisal_wave=0.8`) achieved a **4/4 all-architecture stock sweep** on `raw_lit_boredom` (`Mesmer 95.8% H / Desklib 8.1% / TMR0 3.5% / ModB0 1.5% / anti 0 / Slop 1.000`), while Batched `B=2` `GRAIL-SC v0.7` in clean chat mode (`26.0 tok/s`) swept `Desklib 2.0% / TMR0 2.0% / ModB0 1.6% / anti 0 / Slop 1.000`.

### 6.5 Throughput, `v0.8.0` Breakthroughs & Head-to-Head vs. Published Baselines (Steps 94, 95 & 97)

![GRAIL v0.8 Throughput and Memory Optimization](../assets/v07_speed_and_memory.svg)

![Step 94 9-Sampler Head-to-Head](../assets/baseline_head_to_head.svg)

Evaluating $9$ baseline/v0.7 decoding algorithms (Step 94) and our `v0.8.0` upgrades (Step 95) on identical stock `Qwen3.6-35B-A3B` weights (`0 MB` extra weights) across the exact same $4$ raw-document prompts ($2$ technical, $2$ literary) alongside blind $1\text{–}10$ Accuracy / Coherence / Naturalness ratings from an independent model family (`Gemma-4-12B-it`):

| Sampler | Mesmer P(H) Mean (Peak) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | stEcho | Anti (4) | Judge Acc / Coh / Nat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (Nguyen et al. 2024) | 0.0% (0.0%) | 99.5% | 71.3% | 74.7% | 0.0% | 0.284 | 3 | 9.0 / 10.0 / 8.5 |
| `top_p` (Holtzman et al. 2020) | 0.0% (0.0%) | 99.7% | 95.2% | 75.2% | 1.2% | 0.348 | 2 | 9.5 / 9.5 / 9.2 |
| `DRY` (Repetition Penalty) | 0.0% (0.0%) | 94.3% | 71.6% | 50.4% | 0.0% | 0.309 | 3 | 7.5 / 9.2 / 7.8 |
| `Typical` (Meister et al. 2023) | 3.5% (14.0%) | 62.8% | 58.6% | 74.7% | 4.1% | 0.283 | 0 | 9.0 / 9.8 / 8.5 |
| `XTC` (Standalone) | 17.0% (67.9%) | 80.8% | 74.7% | 74.3% | 6.7% | 0.239 | 0 | 7.8 / 8.8 / 7.8 |
| `Eta` (Hewitt et al. 2022) | 18.9% (70.8%) | 73.6% | 65.5% | 3.3% | 12.7% | 0.242 | 0 | 8.0 / 9.0 / 8.8 |
| **`GRAIL v0.7`** (Single-Stream) | 7.8% (30.5%) | **29.0%** | **36.7%** | 41.3% | 17.1% | 0.231 | **0** | 6.0 / 5.2 / 5.2 |
| **`GRAIL-SC v0.7`** (Batched `B=2`) | 5.6% (21.9%) | **7.5%** | **2.6%** | **1.7%** | **18.0%** | **0.222** | **0** | 6.8 / 6.0 / 6.2 |
| **`GRAIL-SC v0.8`** (`tail_floor=9.5 + Anchor + probe_temp=1.25`) | **14.9% (55.1%)** | **17.6%** | **28.0%** | **1.8%** | 15.2% | 0.288 | **0** | **7.5 / 8.5 / 7.8** |
| **`GRAIL-SMC v0.7`** (Batched `B=4`) | 22.6% (87.3%) | 50.6% | 70.3% | 43.5% | 16.4% | 0.257 | **0** | 7.8 / 7.2 / 7.0 |
| **`GRAIL-SMC v0.9`** (Sentence-Aligned Forensic `B=4`) | **29.3% (89.6%)** | 62.4% | 76.4% | 74.1% | 14.6% | 0.238 | **0** | **8.0 / 8.0 / 7.8** |
| **`GRAIL-SC-SMC v0.9`** (Sentence-Aligned Forensic `K=3, B=6`) | **24.8% (98.8%)** | **25.7%** | 41.5% | **2.7%** | 11.8% | **0.201** | **0** | **8.0 / 8.5 / 8.0** |

*On the 589-word Chat Systems Essay (`chat_btrees_long`, Step 100), **`GRAIL-SC-SMC v0.9`** achieved **Judge `Acc=9 / Coh=10 / Nat=9`** while sweeping **`Desklib 2.4% | TMR0 1.5% | ModB0 2.2% | stEcho 0.137 | anti = 0`**; on `lit_boredom` (328w), it hit **`98.8%` `Mesmer-9B` HUMAN + `Desklib 1.5%` + `ModB0 5.1%` + Judge `9 / 9 / 9`**.*

Adding `tail_floor_nats = 9.5`, `probe_temp = 1.25`, and `neg_refresh_window = 96` in `GRAIL-SC v0.8` closes the blind-judge coherence gap ($6.0 \to 8.5 / 10$, $+2.5$ points; Naturalness $6.2 \to 7.8$) while nearly tripling `Mesmer-9B` ($5.6\% \to 14.9\%$, $55.1\%$ peak), sustaining $1.8\%$ `ModB0` and $0$ antithesis, and raising late-essay LLR $3.1\times$ on average ($10.7\times$ on `tech_btrees`). Meanwhile, `GRAIL-SC-SMC v0.8` (`K = 3, B = 6`) reaches **`88.2%` `Mesmer-9B` HUMAN** on literary prose (`2.2%` Desklib, `1.6%` ModB0, `anti = 0`, Judge `9/8/8`) with the lowest stem echo (`0.211`). In Step 97 throughput verification on `Qwen3.6-35B-A3B`, `@mx.compile` + `mx.async_eval` brings single-stream `GRAIL v0.8` to **`38.9 tok/s`** (**`98.0%`** of bare `std_minp`'s `39.7 tok/s`), Batched `B = 2` `GRAIL-SC` to **`32.1 tok/s`** (`80.9%`), and full end-to-end `GRAIL-SC` with Batched `B = 8` S1/P-Fork + Anchor-Refresh to **`26.1 tok/s`** (**`+32%`** over sequential-fork `19.8 tok/s`).

### 6.6 Cross-Family Mechanistic Diagnostics: Final-Layer Law-5 Collapse & Clause-Start Wave (Steps 93 & 96)

![Cross-Family Law 5 Collapse and Clause-Start Surprisal Wave](../assets/layer_collapse_and_surprisal_wave.svg)

1. **Cross-Family Confirmation of Final-Layer Law-5 Collapse:** Projecting intermediate hidden states through `norm + lm_head` confirms the exact same final-layer collapse mechanism across two unrelated model families:
   - **`Qwen3-4B-Instruct` (36 layers, Step 93):** Through Layer 32 ($89\%$ depth), `chat_assistant` retains rich lexical entropy ($H = 2.74$, $>5$-nat mass $= 13.89\%$ vs. $8.58\%$ for `raw_doc`). The final layers ($L = 32 \to 35$) collapse chat entropy $18\times$ ($2.74 \to 0.15$) and crush $>5$-nat mass **$50\times$** ($13.89\% \to 0.28\%$ vs. $16.26\%$ for `raw_doc`).
   - **`Gemma-4-12B-it` (48 layers, Step 96):** Through Layer 46 ($98\%$ depth), `chat_assistant` holds $H = 2.861$ and **$18.17\%$** $>5$-nat mass (even richer than `raw_doc`'s $17.44\%$). In **one single final layer ($L = 46 \to 47$)**, chat-RLHF crushes $>5$-nat mass **$107\times$** down to **$0.17\%$** ($H = 0.718$, $63\times$ below `raw_doc`'s $10.69\%$).
   - **Negative Control on Blunt Residual Damping (Step 96):** Attempting to invert final-layer collapse at `B = 1` via entropy-gated residual damping ($h_{L-3} + 0.65\,(h_L - h_{L-3})$ when $H_{L-3} > 1.80 \land H_L < 1.35$) dropped `Gemma-4-12B-it` `TMR0` from $98.0\% \to 2.4\%$ and `ModB0` from $98.7\% \to 1.7\%$, **but** verbatim inspection revealed severe multilingual and spacing leakage (*"sistema’buffer... bloques... velocidad... struttura... leitura"*). This demonstrates both that neural detectors can be fooled by broken prose unless audited verbatim and that the final layer couples RLHF peak-sharpening with language alignment—making targeted logit-space contrastive subtraction (`GRAIL-SC`) geometrically necessary.
2. **Clause-Position Surprisal Wave (Step 93):** Pre-2020 human technical essays ($n = 8$) exhibit a **$+0.97$-nat peak at clause starts** (`start_0_2 = 3.69` vs. `mid_3_8 = 2.72`, `late_9p = 2.76`). Stock `GRAIL-SC` matches pre-2020 human mean ($2.92$ vs. $2.88$), std ($3.16$ vs. $3.10$), and $>5$-nat rate ($22.6\%$ vs. $22.2\%$) within $1.1\%$, while `std_minp` stays $\approx 0.8\text{–}1.0$ nats too flat across all clause positions.
3. **Single-Stream Layer-Contrastive Probe (`GRAIL-DoLa`, Negative/Mixed Finding):** Contrasting final vs. premature layer logits ($\log P_L - \log P_{L-6}$) at `B = 1` improved `Qwen3-4B` technical prose (`Mesmer 0% → 6.4%`, `ModB0 99.1% → 8.9%`) but degraded literary prose (`Desklib 66.0% → 92.4%`), while reverse subtraction degraded both—confirming batched `B = 2` prompt-frame self-contrast (`GRAIL-SC`) as the more reliable general mechanism.

### 6.7 Cross-Frame Contrastive Decoding, Front-Loaded Beam Decay (`Fast-SMC`), & 12-Prompt Generalization (Steps 101–102b)

To move beyond 4-prompt means and directly subtract multi-layer chat-RLHF collapse in logit space, we evaluated **Cross-Frame `GRAIL-SC`** ($\log P(x \mid \text{doc}) - \alpha \log P(x \mid \text{chat\_assistant})$, `build_cross_frame_prompts`), **Front-Loaded Beam Decay (`Fast-SMC` / `Fast-SC-SMC`, `beam_collapse_at = 100`)**, and **Model-Internal Trajectory Scoring** (clause-start surprisal wave contrast, sentence-level surprisal burstiness, and LLR positive-token consistency) across **12 diverse prompts** (3 systems engineering, 3 physical science, 3 literary observation, 3 essays; 8 unseen) on unmodified `Qwen3.6-35B-A3B`, with blind cross-family `Gemma-4-12B-it` ratings and position-balanced A/B pairwise preference vs. `min_p`:

| Sampler (`Qwen3.6-35B-A3B`, 12 Prompts) | Speed | Mesmer Mean / Med (`>=50%`, Peak) | Desklib AI% (`<=20%`) | TMR AI% | ModBERT AI% | Stem Echo | Anti (12) | Judge Acc / Coh / Nat | Blind A/B vs. `min_p` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 48.2 tok/s | 0.0% / 0.0% (0/12, 0.0%) | 100.0% (0/12) | 97.7% | 86.7% | 0.325 | 5 | 7.6 / 8.9 / 5.5 | baseline |
| **`Fast-SMC`** (`B=4 -> B=1` at 100 tok) | **36.3 tok/s** | 0.6% / 0.2% (0/12, 2.1%) | 52.8% (5/12) | 71.0% | 49.0% | 0.192 | 2 | **8.1 / 8.4 / 5.8** | 7W–5L |
| **`Fast-SC-SMC`** (`B=6 -> B=2` at 100 tok) | **28.9 tok/s** | 29.3% / 5.6% (3/12, **99.6%**) | **44.9% (6/12)** | 64.5% | **21.8%** | **0.177** | 2 | 7.6 / 7.2 / 6.5 | 7W–5L |
| **`Cross-Frame GRAIL-SC`** (`B=2`, no fork) | **35.2 tok/s** | **47.0% / 35.6% (6/12, 99.4%)** | 53.9% (4/12) | **59.0%** | 32.7% | 0.197 | **0** | 7.1 / 7.2 / 6.3 | **8W–3L–1T** |
| **`Cross-Frame GRAIL-SC + Fork`** (`B=2 + B=8`) | **29.1 tok/s** | 33.0% / 0.2% (4/12, 96.0%) | 61.5% (3/12) | 66.8% | 30.7% | 0.185 | **0** | **8.4 / 8.2 / 7.2** | **8W–4L** |

Key findings from Steps 101–102b:
1. **Cross-Frame `GRAIL-SC` (`B = 2`, `35.2 tok/s`)** nearly doubles stock `Mesmer-9B` mean across 12 diverse domains (**`47.0%` mean / `35.6%` median, `6/12 >= 50%` human, `99.4%` peak**, e.g. `sci_sourdough` 4/4 sweep at `Mesmer 98.6% / Desklib 6.9% / TMR 3.3% / ModBERT 1.8% / Judge 9/9/9`) with **`0/12` antithesis** and an **`8W–3L–1T` (`73%` decisive)** blind cross-family A/B win rate over `min_p`. Adding the batched opening fork (`Cross-Frame GRAIL-SC + Fork`, `29.1 tok/s`) raises blind judge scores to **`8.4 / 8.2 / 7.2`** (`+0.8` Accuracy, `+1.7` Naturalness over `min_p`).
2. **Reasoning-Tag Guard:** Initial cross-frame runs exposed a `<think>` leak when the negative chat stream already closed `<think></think>`. Unconditionally banning `REASONING_CONTROL_TOKENS` (`<think>`, `</think>`, `<thought>`, `<|im_start|>`, etc.) eliminated the leak completely.
3. **Role-Token KV Masking Negative Control (Steps 101 & 102):** Zeroing KV entries for `<|im_start|>assistant` / `<|turn>model` headers (at step 0 or step 16) left chat-mode `Mesmer` at `0.0%` on both hybrid DeltaNet (`Qwen3.6`) and pure-attention (`Gemma-4-12B-it`) models, confirming that chat-mode alignment is distributed across the full user-turn residual state rather than localized in the final role-header KV slots.
4. **Cross-Family Raw-Doc Boundary Condition (`Gemma-4-12B-it`, Step 102b):** Strictly chat-turn instruction checkpoints like `Gemma-4-12B-it` fail to reliably continue bare document headers even under `min_p` (collapsing to 1–2 words or `thought` loops on 3/8 prompts even with `<bos>` prepended). Cross-Frame `GRAIL-SC` should therefore be used on base-capable instruct models (`Qwen3.6`, `Qwen3`, `Llama`), while strictly chat-turn models should use chat-mode `GRAIL` or same-frame `GRAIL-SC`.
5. **PyTorch MPS Top-K-First Dynamic Masking + Gram-Matrix Fisher-Rao Optimization (Steps 101, 103 & 104):** Collapsing host syncs into one stacked prestep read, replacing multi-pass static masks with one precomputed `_static_bias` tensor, moving all dynamic masks onto the `k = 96` candidate slice (Top-K-First masking), caching `(z, lse_base)` without full-vocab subtraction, vectorizing `PhaVE-XTC` on GPU, storing `JL-128` `lm_norm` in FP16, and solving Fisher-Rao Gram-Schmidt in $M \times M$ Gram-matrix space ($M \le 8$) reduced Apple MPS latency (`V = 151,936`) from `5.15 → 3.19 ms/tok` (`-38.1%`) for `GrailLogitsProcessor` and `5.84 → 3.70 ms/tok` (`-36.6%`) for `GrailSCLogitsProcessor`.
6. **Opening Alpha Surge, Dual-Failure Framing, Zero-Sync Sparse Draft-Contrast, Speculative Verification & Long-Horizon Hardening (Steps 103–104b):**
   - **Dual-Failure Negative Frame + Opening Alpha Surge (`+0.45` over 28 tokens) + Anti-Abstract LLR-Margin Fork (`31.0 tok/s`, 12 prompts, `Qwen3.6`):** Lifted blind cross-family `Gemma-4` ratings to **`8.6 / 8.3 / 8.2`** (`+1.0` Accuracy and `+2.7` Naturalness over `min_p`), **`9W–3L` A/B wins**, **`99.9%` peak `Mesmer-9B`** (`35.7%` mean), and lowered `Desklib` to `42.5%` (`5/12 <= 20%`). Restricting to an S1-only fork (`s1_tokens=40, max_p_forks=0`, `28.1 tok/s`) cut `ModernBERT` further to **`13.8%`** and `Desklib` to **`40.0%` (`6/12 <= 20%`)** (`9W–3L` A/B) and held long-horizon stem echo flat across halves (`0.171 → 0.161` vs. `0.313 → 0.375` drift on `min_p`; `TMR 2.4%`, `ModB 1.9%`, Judge `9/9/8`).
   - **Cross-Size / Cross-Tokenizer Draft-Contrast & Tiny-Draft Speed Breakthrough (`Qwen3.6-35B` vs. `Qwen3-0.6B-4bit` & `Qwen3-4B`, `make_draft_sc_stepper`, Steps 103–105):** Replacing the dense 4B drafter (`20.9 tok/s`) with zero-sync syntax-gated sparse skipping (`sparse_draft=True, max_skip_chunk=2`, skipping `35.8%` of draft forward passes with zero extra Metal syncs) plus a tiny `Qwen3-0.6B-4bit` drafter (~350 MB) and `min_tokens_before_eos=80` + `anti_byline_opener=True` reached **`42.5 tok/s` (88% of bare `min_p` speed, `+21%` faster than `B=2` self-contrast)** across the full **12-prompt suite** (`min 97w`, zero byline/short failures), sustaining **`45.6%` mean `Mesmer-9B` (`6/12 >= 50%`, `99.1%` peak, including `92.0%` on `tech_btrees` and `59.7%` on `tech_kvquant`)**, `Judge 8.1 / 7.2 / 7.1`, and **`7W–4L–1T`** blind A/B wins. With the 4B drafter across all 12 prompts (`23.7 tok/s`), `Mesmer-9B` held at `45.7%` (`40.6%` median, `6/12 >= 50%`), `Desklib` `47.3%` (`6/12 <= 20%`), `ModernBERT` `20.2%`, `stE 0.193`, and `0/12` antithesis.
   - **Three-Family Chat Validation (`Gemma-4-12B-it` & `Meta-Llama-3.1-8B-Instruct`, Steps 103 & 105):** On strictly chat-turn models, `In-Turn Prefill Contrast` (`build_inturn_contrast_prompts`) consistently beat `min_p` across both families: **`7W–1L` (`87.5%`)** on `Gemma-4-12B-it` (`n=8`, `35.0 tok/s`, Judge `8.9/9.0/8.9` with fork, `ModB 96.4% → 33.7%`, `stE 0.250 → 0.144`) and **`8W–4L` (`66.7%`)** on `Meta-Llama-3.1-8B-Instruct-4bit` (`n=12`, `53.5 tok/s`, `ModB 98.7% → 22.5%`, `Desklib 100.0% → 60.5%`, `TMR 96.1% → 57.4%`, `stE 0.296 → 0.133`, `0/12` antithesis, `min 275w`).
   - **Multi-Turn, Speculative/MTP, & One-Line PyTorch Dual-Stream / Draft-Contrast Support:** `reset_turn()` / `reset_turn_state()` resets per-turn sentence/quote/antithesis state while retaining long-horizon anti-echo memory; `verify_draft_batch()` implements exact Leviathan-et-al. rejection sampling over `[K+1, V]` parallel verification batches on both PyTorch and MLX (live-verified `4/4` acceptance on `Qwen3.6-35B-A3B`); and `generate_sc()` / `generate_draft_sc()` bring batched `B=2` and cross-tokenizer sparse draft-contrast to PyTorch CPU, CUDA, and MPS without `accelerate`.
   - **Asymmetric Plausibility Gate (`boost_min_p=0.015`), 3-Seed Confidence Intervals, Pareto S1 Fork, & Zero-Regression QA-80 (Step 106):** Gating positive contrastive boosts (`d_rlhf > 0`) to `p_pos >= 0.015 * p_max` while leaving cliché suppression (`d_rlhf < 0`) and the unclipped tail unrestricted yields: (i) **3-seed × 12-prompt (`n=36`) stability** for `Tiny-Draft 0.6B + Plausibility` at **`51.6 ± 1.0 tok/s`**, **`45.0 ± 2.9%` `Mesmer-9B`** (`17/36 >= 50%`, `99.9%` peak), **`49.2 ± 6.0%` `TMR`**, **`33.4 ± 3.6%` `ModBERT`**, `0.232 ± 0.017` stem echo, and `1` antithesis across 36 essays; (ii) combining with a lightweight **`3×28` S1 opening fork (`max_p_forks=0`)** sets the Pareto frontier at **`39.2 tok/s`**, **`Judge 9.2 / 9.2 / 7.1`** (beating `min_p`'s `7.6 / 8.9 / 5.5` on every axis), **`10W–2L` (`83.3%`)** blind A/B wins, `Desklib 39.2%`, `stE 0.185`, and `0/12` antithesis; and (iii) across **80 verifiable math & factual QA questions** (`40` on `Qwen3.6-35B`, `40` on `Llama-3.1-8B`), default `GRAIL` matches `min_p` identically at **`63/80` (`78.8%`)** overall and **`38/40` (`95.0%`)** on factual QA (zero accuracy regression).

---

## 7. Limitations: The Radon–Nikodym Support-Collapse Boundary

A central scientific finding of this work is what pure logit-space sampling **cannot** do alone:

1. **Law 5 (Chat-Role Support Collapse):** In Step 20, even exact token-level Bayesian inversion guided directly by `Mesmer-9B` across $192$ forks in $184$ words left an untuned chat model at $0.0\%$ human because chat-role conditioning crushes human-syntax support to $\approx 0$ ($0 \times \infty = 0$). In Step 89, clean chat mode (`enable_thinking=False`) swept all three encoder detectors on stock `Qwen3.6` and `Gemma-4`, yet `Mesmer-9B` stayed at $0.0\%$ until chat-role framing was stripped (`auto_document_frame` $\to 19.1\%$ mean; Cross-Frame `GRAIL-SC` $\to 47.0\%$ mean across 12 diverse domains on `Qwen3.6`).
2. **2026 Synthetic Pretraining Saturation (Step 85):** Evaluating a raw, zero-RLHF 2026 base model (`gemma-4-12B`) on a systems topic still spontaneously yielded *"In this blog post, we'll explore... Conclusion... FAQ Section"* ($0.0\%$ `Mesmer`, $99.6\%$ `Desklib`). Once synthetic 2023–2026 explainers saturate pretraining itself, no zero-weight reweighting of the support can synthesize absent pre-2020 prose distributions; restoring full 4/4 detector clearance on technical essays then requires weight-level restoration (`Artaud v3-tech-RL130`), which `GRAIL` amplifies cleanly.
3. **Dual-Stream & SMC Throughput:** With the 1-sync pure-GPU MLX engine, `@mx.compile` + `mx.async_eval` overlap, native-cache extraction, and Front-Loaded Beam Decay (`beam_collapse_at = 100`), single-stream `GRAIL` reaches $40.2\text{ tok/s}$ ($99.3\%$ of `min_p`), `GRAIL-SC` reaches $33.9\text{–}35.2\text{ tok/s}$ no-fork ($83.7\%$) and $27.1\text{–}29.1\text{ tok/s}$ with Batched `B = 8` opening fork, `Fast-SMC` (`B = 4 -> 1`) runs at $36.3\text{ tok/s}$ ($+77\%$ over full-length `B = 4` $20.5\text{ tok/s}$), and `Fast-SC-SMC` (`B = 6 -> 2`) runs at $28.9\text{ tok/s}$ ($+55\%$ over full-length `B = 6` $18.6\text{ tok/s}$).

---

## 8. Conclusion

Separating intra-word spelling constraints from unclipped word-boundary choice, composing geometric anti-echo and spectral filters inside a Fisher-Rao KL trust region, and stabilizing long-horizon surprisal with a two-sided Goldilocks thermostat yields substantial, reproducible improvements across every tested LLM architecture at `0 MB` extra weights and `0` model hooks. All code, unified PyTorch/MLX backends, engine integration examples (`HuggingFace`, `MLX`, `oMLX`, `vLLM`, `llama.cpp`, `SGLang`), unit tests, and benchmark data are open-sourced under the MIT license.

---

## References

- Amari, S. (2016). *Information Geometry and Its Applications*. Springer.
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). The Curious Case of Neural Text Degeneration. *ICLR*.
- Li, X. L., Holtzman, A., Fried, D., Liang, P., Eisner, J., Hashimoto, T., Zettlemoyer, L., & Lewis, M. (2023). Contrastive Decoding: Open-ended Text Generation as Optimization. *ACL*.
- Nguyen, M., Baker, A., Neo, C., Roush, A., Kirsch, A., & Shwartz-Ziv, R. (2024). Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs. *arXiv:2407.01082*.
- O'Brien, S., & Lewis, M. (2023). Contrastive Decoding Improves Reasoning in Large Language Models. *arXiv:2309.09117*.
- Shi, W., Han, X., Lewis, M., Tsvetkov, Y., Zettlemoyer, L., & Yih, W. (2024). Trusting Your Evidence: Hallucinate Less with Context-Aware Decoding. *NAACL*.
