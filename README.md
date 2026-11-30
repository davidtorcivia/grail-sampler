# GRAIL (`grail-sampler` v0.6.0)

**Geometric Riemannian Anti-Echo & Long-Horizon Decoding** — a drop-in, model-agnostic logit-space sampler (`0 MB` extra weights, `0` model hooks) for PyTorch/HuggingFace, Apple Silicon MLX, oMLX, vLLM, llama.cpp, and SGLang.

- **[Technical Paper (`paper/grail_paper.md`)](paper/grail_paper.md)** — Fisher-Rao trust-region math, ablations, and Radon–Nikodym support-collapse limits.
- **[Blog Post 1: The Eight Laws of Machine Tells](posts/the_laws_of_machine_tells.md)** — Written by `Artaud v3-tech-RL130` + `GRAIL`.
- **[Blog Post 2: Introducing GRAIL & GRAIL-SC](posts/introducing_grail_and_grail_sc.md)** — Written by `Artaud v3-tech-RL130` + `GRAIL`.
- **[Side-by-Side Unedited Samples](samples/side_by_side_comparisons.md)** — Verbatim `std_minp` vs. `GRAIL` / `GRAIL-SC` outputs beating `Mesmer-9B` and live `Pangram 4.1`.
- **[Engine Integrations (`examples/`)](examples/README.md)** — HuggingFace, MLX, oMLX, vLLM (V0 & V1), llama.cpp (Python & C++), and SGLang.

![GRAIL & GRAIL-SC Pipeline](assets/tail_split_architecture.svg)

---

## Headline Results & Selected Verbatim Examples

### Best Audited Clears (Beating `Mesmer-9B`, `Desklib`, `TMR`, `ModernBERT` & Live `Pangram 4.1`)

| Model + Sampler | Extra Weights | Domain | Words | Mesmer P(H) | Desklib AI% | TMR AI% | ModB AI% | Live Pangram 4.1 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `Qwen3.6-35B-A3B` + `std_minp` (baseline) | `0 MB` | Literary | 304 | 0.2% | 99.98% | 98.6% | 98.8% | — |
| **Stock `Qwen3.6-35B-A3B` + `GRAIL-SC`** | **`0 MB`** | Literary | 313 | **97.1% HUMAN** | **0.1%** | 98.1% | 98.7% | — |
| **Stock `Qwen3.6-35B-A3B` + `GRAIL-SC`** | **`0 MB`** | Technical | 368 | **81.7% HUMAN** | **11.4%** | 98.3% | 98.7% | — |
| **Stock `Qwen3.6-35B-A3B` + `GRAIL-SC` (Chat)** | **`0 MB`** | Technical | 794 | 0.0% *(Law 5)* | **0.6%** | **1.5%** | **5.8%** | — |
| **`Artaud v3` + `GRAIL`** | Prose-tuned | Literary | **1,098** | **47.3% HUMAN** | **0.1%** | **1.4%** | **1.6%** | **`100% HUMAN`** |
| **`Artaud v3-tech-RL` + `GRAIL`** | Prose-tuned | Literary | **918** | **99.2% HUMAN** | **0.3%** | **1.6%** | **1.7%** | — |
| **`Artaud v3-tech-RL` + `GRAIL`** | Prose-tuned | Technical | 157 | **87.4% HUMAN** | **0.5%** | **2.1%** | **1.5%** | — |
| **`Artaud v3-tech-RL130` + `GRAIL`** | Prose-tuned | Held-Out Tech | **889** | **54.8% HUMAN** | **0.5%** | **3.1%** | **1.7%** | — |

### 1. 100% Stock `Qwen3.6-35B-A3B` (`0 MB` Extra Weights): `0.2% → 97.1%` `Mesmer-9B` HUMAN

Same stock weights, same prompt (*The Uses of Boredom*, Step 65)—only the sampler changes:

- **`std_minp` (`T=0.8, min_p=0.05` — `Mesmer 0.2% H` | `Desklib 99.98% AI` | `>5n 0.0%`):**
  > *"But boredom is not a waste. It is a signal. When we are bored, our brain is looking for a different kind of stimulation and will seek out something more meaningful. Boredom is not the enemy of productivity. It is the soil in which it grows."*
- **`GRAIL-SC` (`0 MB` extra weights — `Mesmer 97.1% HUMAN` | `Desklib 0.1% AI` | `>5n 20.5%`):**
  > *"We fear empty time because we think it wastes us, that standing still quietly is cowardly, a moral failing – if we are not busy than we are deficient. But boredom opens up the imagination. Boredom is the force that drives the filthy child to make mud pie. It's what pulls the teenager away from the noisy house and seduces her by the spotless milk glass of the pond."*

### 2. Long-Horizon 4/4 Detector Sweeps (`918–1,098` Words) & Live `Pangram 4.1: 100% HUMAN`

- **`Artaud v3` + `GRAIL` (`1,098` words — Live Pangram 4.1 `100% HUMAN` | `Mesmer 47.3% H` | `Desklib 0.1%` | `TMR 1.4%` | `ModB 1.6%` | `Slop 1.000` | `anti 0`):**
  > *"The late Roman orator, better known as a satirist and champion of plain living, once defined drunkenness as a frigid error, intimating that there were many drunks who could go half a bottle of wine at one go without becoming intoxicated. So, too, the use of boredom is underestimated. On idle days her lubricating oil turns tragedy to farce. The drudge who takes up with boredom eventually begins laughing."*
- **`Artaud v3-tech-RL` + `GRAIL` (`918` words — Peak `Mesmer 99.2% HUMAN` | `Desklib 0.3%` | `TMR0 1.6%` | `ModB0 1.7%` | `Slop 1.000`):**
  > *"We do not think about boredom, because if we did we would not like the look of it in the eye. Boredom insists on itself in a corner, whispering (if it may be conceived of as speaking in strings of words) that a great, perhaps the greatest, realm of human possibility lies hidden from us."*

### 3. Held-Out Technical Systems 4/4 Sweep (`889` Words, Zero Antithesis)

- **`Artaud v3-tech-RL130` + `GRAIL` (`real_tech_1`, `889` words — `Mesmer 54.8% HUMAN` | `Desklib 0.5%` | `TMR0 3.1%` | `ModB0 1.7%` | `Slop 1.000` | `anti 0`):**
  > *"Databases are not the right tool for the job of developing your own schema. They were not designed to change frequently at runtime in a rapid fire type of way. They are suited for taking predefined, unchanging records and organizing them in an orderly fashion to allow users to easily find related information. The longer you wait to sort and organize data by key, the harder it becomes to insert and update records."*

*(Compare against stock `Qwen3.6` + `std_minp` on the exact same prompt: `Mesmer 0.0% H` | `Desklib 95.0% AI` | `ModB0 98.8% AI` — opening with `"is not merely a relic of legacy architecture but a testament to..."`)*

See **[`samples/side_by_side_comparisons.md`](samples/side_by_side_comparisons.md)** for full multi-paragraph side-by-side transcripts (including stock `Qwen3.6` `81.7%` Mesmer technical prose and `87.4%` Mesmer autoregressive self-echo prose).

---

## Why Standard Samplers Flatten Prose

Standard decoding (`T = 0.8, min_p = 0.05` or `top_p = 0.9`) uses a uniform cutoff at every token:
1. **Tail truncation:** `min_p = 0.05` caps per-token surprisal at ~`4.6 nats` (`0.0%–0.5%` tokens `>5 nats` vs. `18.3%` in published prose).
2. **Subword vs. word-boundary conflation:** Removing truncation restores the tail, but introduces spelling glitches (`algoritm`) and glued words (`Thegarageis`) on intra-word continuations.
3. **Self-echo & morphological looping:** Autoregressive attention repeats its own content stems `2.15×` more often than published prose (`stEcho 0.25–0.50` under `min_p = 0.05`).
4. **Chat-role support collapse (Law 5):** Entering the assistant chat role on stock RLHF models collapses `>5 nats` support from `15–20%` down to `0–3%` before token 1 is sampled.

`GRAIL` solves these strictly on next-token logits (`0 MB` extra weights, `0` hooks):
- **Word-Boundary vs. Subword-Continuation Tail Split:** Crisp spelling clamp (`min_p=0.02 @ T=0.72`) mid-word; **100% unclipped** word boundaries + inverse GPT-2 byte-BPE non-Latin & em-dash guards (`0` script leaks).
- **Split-Scale Morphological Stem Anti-Echo (Fisher-Rao `KL <= kl_budget`):** Slow 250-tok EMA orthogonal to prompt SVD subspace `Q_prompt` (zero topic drift); fast 15-tok EMA + 64-tok 5-char stem log-frequency damper unprojected (kills local noun loops).
- **Two-Sided Goldilocks Surprisal Thermostat:** Gently lifts flat RLHF valleys (`s_bar < 2.15`, `flat_temp_boost`) and cools overheated literary runs (`s_bar > 2.68`, `hot_temp_cool`).
- **Prompt-Exempt Anti-Nominalization Filter:** Optional word-start Fisher-Rao filter suppressing non-prompt Latinate bloat (`-tion/-ment/-ity`, `paradigm`, `manifestation`, `furthermore`) while exempting all prompt stems.
- **Stateful Anti-Antithesis Clause-Pivot Guard (`v0.6.0`):** Deterministic pre-Riemann syntax guard (`anti_antithesis=1.0`) that tracks negation clauses outside quotation marks and gently damps RLHF contrastive hedges (`not merely/just/simply`) and pivot templates (`; it`, `— rather`, `, instead`) without hurting clean prose.
- **Black-Box Self-Contrastive RLHF-Subtraction (`GRAIL-SC`):** JSD-gated `clip(log P_+ - log P_-, -3, +3)` using two frames of the exact same model, with `eos` exempt.

---

## Installation

`grail_sampler` shares a zero-dependency core (`common.py`) and lazily imports PyTorch or MLX so you only need the backend you use:

```bash
# PyTorch / HuggingFace / vLLM / llama-cpp-python / SGLang
pip install -e ".[torch]"

# Apple Silicon MLX / oMLX
pip install -e ".[mlx]"
```

---

## Quickstart

### PyTorch / HuggingFace (Single-Stream `GRAIL`)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from grail_sampler import GrailConfig, GrailLogitsProcessor

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", device_map="auto")

prompt = "Why B-Trees Still Beat LSM-Trees on Read-Heavy Workloads\n\n"
inputs = tok(prompt, return_tensors="pt").to(model.device)

proc = GrailLogitsProcessor(
    tokenizer=tok,
    lm_head_weight=model.get_output_embeddings().weight,
    prompt_text=prompt,
    cfg=GrailConfig.goldilocks(),
)

# Pass temperature=1.0, top_p=1.0, top_k=0 so generation_config defaults do not re-clip the tail.
out = model.generate(
    **inputs,
    do_sample=True,
    temperature=1.0,
    top_p=1.0,
    top_k=0,
    logits_processor=[proc],
    max_new_tokens=1024,
)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### PyTorch Dual-Stream `GRAIL-SC` (Stateful Loop)

```python
import torch
from grail_sampler import GrailSCConfig, GrailSCLogitsProcessor

sc = GrailSCLogitsProcessor(
    tokenizer=tok,
    lm_head_weight=model.get_output_embeddings().weight,
    prompt_text=user_prompt,
    cfg=GrailSCConfig.stock_technical(),
)

z_out, jsd_gate = sc.step_logits(z_pos, z_neg)
nxt = int(torch.distributions.Categorical(logits=z_out).sample().item())
sc.ingest(nxt)
```

### Presets

| Preset | Best For | Key Parameters |
| :--- | :--- | :--- |
| `GrailConfig.goldilocks()` | Universal single-stream (technical & literary) | `kl_budget=0.24`, `adaptive_cliff_xtc=True`, `clause_phase_split=True`, `semantic_velocity=True`, `flat_temp_boost=0.20`, `hot_temp_cool=0.12`, `anti_antithesis=1.0` |
| `GrailConfig.minimal_goldilocks()` | Already-expressive base or prose-tuned models | `kl_budget=0.16`, `use_cliff_xtc=False`, `flat_temp_boost=0.26`, `hot_temp_cool=0.12` |
| `GrailConfig.stock_technical()` | Stock RLHF chat models on long technical prose | `kl_budget=0.28`, `flat_temp_boost=0.18`, `hot_temp_cool=0.12`, `anti_nominalization=0.50`, `anti_antithesis=1.0`, `min_para_words=40` |
| `GrailSCConfig.stock_technical()` | Dual-stream self-contrastive stock RLHF technical prose | `alpha=0.85`, `jsd_tau=0.05`, `kl_budget=0.38`, `flat_temp_boost=0.20`, `hot_temp_cool=0.12`, `anti_nominalization=0.50`, `anti_antithesis=1.0` |

### Eliminating Contrastive `"not X; it is Y"` Antithesis (`v0.6.0` + Prompt Hygiene)

Contrastive RLHF templates (*"The difference is not just X; it is Y"*, *"It does not circulate; it hangs"*) come from **both** prompt framing and unguarded decoder pivots:

1. **Never use "pink-elephant" negative instructions:** Writing *"Avoid balanced antithesis ('is not X; it is Y')"* in a system prompt primes that exact pattern straight into attention. Removing that single sentence in our Step 91b A/B test on stock `Qwen3.6-35B-A3B` dropped opening antithesis hits from **`3 → 0`**. Describe the voice positively instead (*"Write plain, direct declarative sentences grounded in concrete mechanisms"*).
2. **Avoid binary `"X vs. Y"` adversarial prompts when you want natural exposition:** Prompts structured as *"Why X Still Beats Y"* invite `"not because of X, but because of Y"` thesis pivots.
3. **Bypass chat-role collapse when possible:** Using `auto_document_frame` (role-free document continuation) strips assistant-mode RLHF rhetoric and is what unlocks `81.7%–97.1%` `Mesmer-9B` human scores on 100% stock weights.
4. **Keep `anti_antithesis=1.0` enabled (default in `v0.6.0` presets):** When a stock model still fires an unprompted negation-to-pivot cliché outside quotation marks, `GRAIL`'s stateful pre-Riemann guard gently damps `not merely/just/simply` and `; it / — rather / , instead` pivots right on the logits—staying `100%` silent on clean prose while cutting `ModB0` from `87.5% → 5.8%` when an antithesis pivot attempts to fire (Step 91).

---

## Inference Engine Integrations

See [`examples/README.md`](examples/README.md) for the full matrix. All adapters are verified by unit tests in [`tests/test_examples.py`](tests/test_examples.py):

- **HuggingFace Transformers:** [`examples/huggingface_grail.py`](examples/huggingface_grail.py) (`GRAIL` & `GRAIL-SC`)
- **Apple Silicon MLX (`mlx-lm`):** [`examples/mlx_grail_demo.py`](examples/mlx_grail_demo.py) (with `<0.5 ms` KV/DeltaNet Basin-Fork rewind)
- **oMLX:** [`examples/omlx_integration.py`](examples/omlx_integration.py) (`OmlxGrailLogitsProcessor` + `~/.omlx/grail_models.json` + passthrough sampler)
- **vLLM (V0 & V1):** [`examples/vllm_integration.py`](examples/vllm_integration.py) (`VllmGrailLogitsProcessor` & batch-aware `VllmV1GrailLogitsProcessor`)
- **llama.cpp:** [`examples/llamacpp_integration.py`](examples/llamacpp_integration.py) (`LlamaCppGrailProcessor` for `llama-cpp-python` + native C++ `llama_sampler_i` plugin skeleton)
- **SGLang:** [`examples/sglang_integration.py`](examples/sglang_integration.py) (`SglangGrailLogitProcessor`)

---

## Benchmarks (`0 MB` Extra Weights, `0` Model Hooks)

### 1. Clean Chat-Mode Stock Validation (`v0.5.0`, Step 89, `enable_thinking=False`)

![Step 89 Clean Chat-Mode 3-Encoder Sweep](assets/step89_stock_3encoder_sweep.svg)

| Stock Model | Sampler | tok/s | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | nom% | wLen | stEcho | NL |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-12B-it` | `std_minp` (`T=0.8, min_p=0.05`) | 43.0 | 97.2% | 65.6% | 98.7% | 0.0% | 5.1% | 5.08 | 0.250 | 0 |
| `Gemma-4-12B-it` | **`GRAIL v0.5`** (single-stream) | **26.1** | **57.3%** | **32.7%** | **37.3%** | 6.7% | **3.0%** | 4.81 | **0.139** | 0 |
| `Gemma-4-12B-it` | **`GRAIL-SC v0.5`** (dual-stream) | 14.4 | 64.0% | 33.7% | 38.0% | 6.0% | **2.5%** | 4.82 | 0.151 | 0 |
| `Qwen3.6-35B-A3B` | `std_minp` (`T=0.8, min_p=0.05`) | 42.9 | 95.2% | 35.7% | 98.8% | 0.0% | 5.5% | 5.30 | 0.178 | 0 |
| `Qwen3.6-35B-A3B` | **`GRAIL v0.5`** (single-stream) | **28.1** | **45.1%** | **3.4%** | **3.8%** | 9.7% | 3.4% | 5.09 | **0.115** | 0 |
| `Qwen3.6-35B-A3B` | **`GRAIL-SC v0.5`** (dual-stream) | 15.6 | **24.3%** | **2.9%** | **3.9%** | 6.0% | **2.8%** | **4.85** | 0.128 | 0 |

- Standouts (clean chat mode, zero war-story framing): `Qwen3.6` + `GRAIL-SC v0.5` on `real_tech_1` (`798w`) hit **Desklib `4.3%` / TMR0 `1.6%` / ModB0 `1.4%` / Slop `1.000`**; `real_tech_2` (`794w`) hit **`0.6%` / `1.5%` / `5.8%`**; single-stream `Gemma-4` + `GRAIL v0.5` (`26.7 tok/s`) on `real_tech_2` (`750w`) hit **`7.8%` / `1.5%` / `2.5%`**.
- **Honest limit:** In chat-assistant mode on 2026 stock RLHF models, `GRAIL`/`GRAIL-SC` sweeps all three neural encoders while `Mesmer-9B` remains at `0.0%` due to Law 5 chat-role collapse and synthetic pretraining saturation. Stripping the chat role via `auto_document_frame` lifts stock `Qwen3.6` + `GRAIL-SC` to **`19.1%` mean / `81.7%` technical & `97.1%` literary peak `Mesmer P(H)`**, and running `GrailConfig.goldilocks()` on prose-tuned weights (`Artaud v3` / `RL130`) clears all 4 detectors (**`54.8%–99.2%` `Mesmer P(H)`**, **`100% HUMAN` on live Pangram 4.1 at `1,098` words**).

### 2. Cross-Architecture Stock LLM Benchmark (Step 65, 138 Essays, Raw Document Framing)

![Cross-Architecture Stock LLM Benchmark](assets/cross_arch_benchmark.svg)

| Stock Model Architecture | Sampler | n | Mesmer P(H) | Desklib AI% | TMR AI% | ModBERT AI% | >5 nats | stEcho | Slop | tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct` (Dense) | `std_minp` | 12 | 0.0% | 99.8% | 98.6% | 98.6% | 0.2% | 0.358 | 0.691 | 56.4 |
| `Qwen3-4B-Instruct` (Dense) | **`GRAIL`** | 12 | 0.0% | **54.1%** | 98.4% | 98.7% | 11.8% | **0.183** | **0.745** | 33.4 |
| `Qwen3-4B-Instruct` (Dense) | **`GRAIL-SC`** | 6 | **0.5%** | **35.9%** | 98.4% | 98.7% | 12.9% | 0.218 | 0.557 | 19.8 |
| `SmolLM2-1.7B` (Llama) | `std_minp` | 12 | 0.0% | 99.9% | 98.5% | 98.9% | 0.5% | 0.497 | 0.708 | 110.8 |
| `SmolLM2-1.7B` (Llama) | **`GRAIL`** | 12 | 3.2% | **23.2%** | **89.5%** | **83.6%** | 24.8% | **0.156** | **0.904** | 59.9 |
| `Inkling-2-Mini` (Sparse MoE) | `std_minp` | 12 | 0.0% | 73.0% | 98.4% | 98.8% | 0.1% | 0.344 | 0.462 | 61.0 |
| `Inkling-2-Mini` (Sparse MoE) | **`GRAIL`** | 12 | 0.1% | **22.4%** | 98.0% | 96.8% | 13.1% | **0.150** | **0.825** | 34.4 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | `std_minp` | 6 | 0.0% | 99.5% | 98.6% | 98.8% | 0.0% | 0.303 | 0.697 | 49.5 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | **`GRAIL`** | 6 | 0.2% | **20.5%** | **97.9%** | 99.1% | 16.2% | **0.160** | 0.741 | 29.7 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | **`GRAIL-SC`** | 6 | **19.1%** | 20.8% | 98.0% | 99.0% | 18.2% | 0.186 | **0.864** | 17.9 |

### 3. Leave-One-Out Ablation & Goldilocks Sweep (Steps 67 & 88)

![Leave-One-Out Ablation](assets/leave_one_out_ablation.svg)

![Goldilocks Thermostat Sweep](assets/goldilocks_thermostat_sweep.svg)

---

## Running Tests & Regenerating Charts

```bash
python -m unittest discover -s tests -v
python scripts/generate_charts.py
```

## License

MIT — see [LICENSE](LICENSE).
