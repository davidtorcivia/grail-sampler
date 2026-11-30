# GRAIL (`grail-sampler`)

**A drop-in sampler that makes LLM writing sound less like AI—at 99% of native decoding speed.**

Standard LLM samplers (`min_p`, `top_p`, `temperature`) flatten prose. They cut off the specific, lower-probability words that give human writing its texture, while letting models echo their own vocabulary and fall back on predictable AI phrasing (*"not merely X; it is Y"*, bloated `-tion` nouns, colon/semicolon spam).

**GRAIL** fixes these habits directly on next-token logits for PyTorch/HuggingFace, Apple Silicon MLX, oMLX, vLLM, llama.cpp, and SGLang.

### What It Does, Plainly

1. **Protects spelling mid-word, opens vocabulary at word starts:** Tightly constrains intra-word continuations so words never misspell or glue together, while keeping word starts unclipped (down to a far-tail floor so rare glitch tokens stay out).
2. **Breaks self-echo without drifting off topic:** Tracks recently generated words and 5-character stems, gently pushing the model away from repeating its own vocabulary and sentence openings while protecting terms from your prompt.
3. **Balances predictability like a thermostat:** Nudges overly flat, generic passages upward and cools down chaotic runs so prose stays concrete and coherent.
4. **Damps common AI phrasing tics:** Suppresses unprompted contrastive templates (*"not merely X; it is Y"*), excessive colons and semicolons, and stiff nominalizations (`-tion` / `-ment` / `-ity` bloat) outside quotes.
5. **Optional multi-stream modes for heavily aligned chat models:**
   - **`GRAIL-SC` (Self-Contrastive):** Contrasts your prompt against a generic corporate-AI prompt in a single batched `B = 2` forward pass (`84%` of native speed) to strip away canned assistant voice.
   - **`GRAIL-SMC` (Sentence-Aligned Beam):** Runs a small beam of candidates in parallel (`B = 4` or `K = 3` dual-stream) and keeps the cleanest, most natural sentences at punctuation boundaries.

![GRAIL & GRAIL-SC Pipeline](assets/tail_split_architecture.svg)

- **[Technical Paper](paper/grail_paper.md)** — Mathematical formulation (Fisher-Rao KL trust region), ablations, mechanistic layer analysis, and full benchmark tables.
- **[Essay 1: The Eight Laws of Machine Tells](posts/the_laws_of_machine_tells.md)** — Why standard decoding and RLHF chat templates flatten prose.
- **[Essay 2: Introducing GRAIL & GRAIL-SC](posts/introducing_grail_and_grail_sc.md)** — Architecture walkthrough and design trade-offs.
- **[Unedited Side-by-Side Samples](samples/side_by_side_comparisons.md)** — Full multi-paragraph transcripts comparing standard `min_p` against `GRAIL`, `GRAIL-SC`, and `GRAIL-SMC`.
- **[Engine Integrations](examples/README.md)** — Ready-to-run adapters for HuggingFace, MLX, oMLX, vLLM (V0 & V1), llama.cpp (Python & C++), and SGLang.

---

## Before & After Examples

Every example below runs on unmodified, publicly available open-weight models—only the sampler changes. Outputs are evaluated with four independent AI-text detectors (`Mesmer-9B` human probability, where **higher is better**, plus `Desklib`, `TMR`, and `ModernBERT` AI probability, where **lower is better**) and a blind cross-family `Gemma-4-12B-it` quality judge (1–10 Accuracy / Coherence / Naturalness).

### 1. Literary Essay (*The Uses of Boredom*) — Stock `Qwen3.6-35B-A3B`

- **Standard `min_p` (`T = 0.8, min_p = 0.05` — Mesmer `0.2%` Human | Desklib `99.98%` AI):**
  > *"But boredom is not a waste. It is a signal. When we are bored, our brain is looking for a different kind of stimulation and will seek out something more meaningful. Boredom is not the enemy of productivity. It is the soil in which it grows."*

- **`GRAIL-SC-SMC` (328 words — Mesmer `98.8%` Human | Desklib `1.5%` AI | ModernBERT `5.1%` AI | Blind Judge `9 / 9 / 9`):**
  > *"Boredom isn't quite like sleepiness. If you start to nod off, you may still try to stay awake, if you've got somewhere you need to be, someone you need to see, or only just a hotel room to get to before you can fall into a well-deserved slumber.*
  >
  > *The emotional discomfort of boredom is more like how uncomfortable it is at a party of which you disapprove, for moral or cultural reasons. You want to leave, but can't. You're just sitting there, staring at the walls, and counting the annoying little flashes of light. Or – as Samuel Johnson once did – sitting in an uninteresting conversation. 'I was desperate for a quarrel', he wrote, 'but nobody chose to give me the pleasure.'"*

### 2. Technical Systems Essay (B-Trees vs. LSM-Trees, Chat Mode) — Stock `Qwen3.6-35B-A3B`

- **Standard `min_p` (same topic — Desklib `95.0%` AI | ModernBERT `98.8%` AI):** opens with *"is not merely a relic of legacy architecture but a testament to..."*
- **`GRAIL-SC-SMC` (589 words — Desklib `2.4%` AI | TMR `1.5%` AI | ModernBERT `2.2%` AI | Blind Judge `9 / 10 / 9`):**
  > *"When you stare at a latency graph for a storage engine, you are mostly looking at where your CPU cycles die in hardware trenches. The difference between a B-tree index and a Log-Structured Merge-tree often boils down to how aggressively each system tries to keep data in random-access memory versus how far it has to dig into spinning rust or expensive NVMe drives to answer a simple query. A B-tree is a multi-level hierarchy of fixed-size pages, usually four kilobytes or eight kilobytes, arranged in a tree structure where internal nodes hold just pointers and search keys."*

### Selected Headline Runs (Unmodified Stock Models)

| Stock Model + Sampler | Prompt Style | Domain | Words | Mesmer P(Human) | Desklib AI% | TMR AI% | ModernBERT AI% | Blind Judge (Acc/Coh/Nat) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.6-35B-A3B` + `min_p` *(baseline)* | Document | Literary | 304 | 0.2% | 99.98% | 98.6% | 98.8% | — |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC-SMC`** (`K=3, B=6`) | Document | Literary | **328** | **98.8%** | **1.5%** | 88.6% | **5.1%** | **9 / 9 / 9** |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC`** *(4/4 sweep)* | Document | Literary | 209 | **95.8%** | **8.1%** | **3.5%** | **1.5%** | — |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC-SMC`** | Document | Literary | 320 | **88.2%** | **2.2%** | **15.3%** | **1.6%** | **9 / 8 / 8** |
| **`Qwen3.6-35B-A3B` + `GRAIL-SMC`** (`B=4`) | Document | Technical | 330 | **87.3%** | **3.5%** | 82.7% | **2.1%** | 7 / 4 / 6 |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC`** | Document | Technical | 368 | **81.7%** | **11.4%** | — | — | — |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC-SMC`** *(3/3 chat sweep)* | Chat | Technical | **589** | 0.0%* | **2.4%** | **1.5%** | **2.2%** | **9 / 10 / 9** |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC`** | Chat | Technical | **589** | 0.0%* | **4.1%** | **1.8%** | **1.7%** | **9 / 9 / 9** |
| **`Gemma-4-12B-it` + `GRAIL`** (single-stream) | Chat | Technical | **750** | 0.0%* | **7.8%** | **1.5%** | **2.5%** | — |

*\*In assistant chat mode, stock RLHF models collapse their rare-word tail in the final layers before token 1 is sampled (see [Final-Layer Chat Tail Collapse](#3-why-chat-mode-flattens-prose--clause-start-rhythm)). `GRAIL` clears the three encoder detectors in chat mode, while document-continuation framing (`auto_document_frame`) unlocks `81.7%–98.8%` `Mesmer-9B` scores.*

See **[`samples/side_by_side_comparisons.md`](samples/side_by_side_comparisons.md)** for full unedited transcripts.

---

## Installation

`grail_sampler` has a zero-dependency core and lazily imports PyTorch or MLX, so you only need the backend you run:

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

### PyTorch Dual-Stream `GRAIL-SC`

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

| Preset | Best For | Key Settings |
| :--- | :--- | :--- |
| `GrailConfig.goldilocks()` | Default single-stream (technical & literary) | `kl_budget=0.24`, `adaptive_cliff_xtc=True`, `flat_temp_boost=0.20`, `hot_temp_cool=0.12`, `anti_antithesis=1.0`, `anti_syntax_echo=0.6`, `tail_floor_nats=9.5`, `colon_semi_cooldown_steps=28` |
| `GrailConfig.minimal_goldilocks()` | Already-expressive or non-RLHF base models | `kl_budget=0.16`, `use_cliff_xtc=False`, `flat_temp_boost=0.26`, `hot_temp_cool=0.12`, `tail_floor_nats=9.5` |
| `GrailConfig.stock_technical()` | Stock RLHF chat models on long technical prose | `kl_budget=0.28`, `flat_temp_boost=0.18`, `hot_temp_cool=0.12`, `anti_nominalization=0.50`, `anti_antithesis=1.0`, `anti_syntax_echo=0.6`, `tail_floor_nats=9.5`, `colon_semi_cooldown_steps=28` |
| `GrailSCConfig.stock_technical()` | Dual-stream self-contrastive stock RLHF prose | `alpha=0.85`, `jsd_tau=0.05`, `probe_temp=1.25`, `neg_refresh_window=96`, `tail_floor_nats=9.5`, `colon_semi_cooldown_steps=28`, `anti_nominalization=0.50`, `anti_antithesis=1.0`, `anti_syntax_echo=0.6` |

### Prompt Hygiene

Prompt phrasing interacts strongly with logit-space sampling—especially on RLHF chat models:

1. **Skip negative "don't do X" rules:** Telling a model *"Avoid 'is not X; it is Y' phrasing"* or listing banned words puts those exact constructions into attention. Removing that single negative instruction dropped opening antithesis hits on `Qwen3.6-35B-A3B` from **3 → 0**. State the voice positively instead (*"Write plain, direct declarative sentences grounded in concrete mechanisms"*).
2. **Avoid binary `"X vs. Y"` framing for open exposition:** Adversarial titles (*"Why X Still Beats Y"*) push models into repetitive *"not because of X, but because of Y"* pivots. Frame around mechanisms, scenes, or trade-offs.
3. **Use document continuation when you can:** Role-free document framing (`auto_document_frame`) avoids assistant-mode tail collapse and unlocks `81.7%–98.8%` `Mesmer-9B` scores on unmodified models.
4. **Leave `anti_antithesis=1.0` enabled (default):** Acts as a quiet backstop when a model still fires unprompted `not merely/just/simply` or `; it / — rather` pivots outside quotes.

---

## Inference Engine Integrations

See [`examples/README.md`](examples/README.md) for full details. All adapters are covered by unit tests in [`tests/test_examples.py`](tests/test_examples.py):

- **HuggingFace Transformers:** [`examples/huggingface_grail.py`](examples/huggingface_grail.py) (`GRAIL` & `GRAIL-SC`)
- **Apple Silicon MLX (`mlx-lm`):** [`examples/mlx_grail_demo.py`](examples/mlx_grail_demo.py) (`GRAIL`, Batched `B=2` `GRAIL-SC`, Batched `B=4` `GRAIL-SMC`, `--proj-dim 128`)
- **oMLX:** [`examples/omlx_integration.py`](examples/omlx_integration.py) (`OmlxGrailLogitsProcessor` + `~/.omlx/grail_models.json` + passthrough sampler)
- **vLLM (V0 & V1):** [`examples/vllm_integration.py`](examples/vllm_integration.py) (`VllmGrailLogitsProcessor` & batch-aware `VllmV1GrailLogitsProcessor`)
- **llama.cpp:** [`examples/llamacpp_integration.py`](examples/llamacpp_integration.py) (`LlamaCppGrailProcessor` for `llama-cpp-python` + native C++ `llama_sampler_i` plugin skeleton)
- **SGLang:** [`examples/sglang_integration.py`](examples/sglang_integration.py) (`SglangGrailLogitProcessor`)

---

## Benchmarks

### 1. Throughput & Memory (Apple Silicon MLX, JL-128 Projection)

`GRAIL` runs its per-token updates directly on GPU with a single Metal sync per token (matching bare `min_p`), a compiled finalizer, on-demand batched opening forks (`make_batched_grail_stepper`), and a 128-dim random-projected semantic table (`63.6 MB` for a 248k vocabulary—32× smaller than FP32).

![GRAIL Throughput and Memory](assets/v07_speed_and_memory.svg)

| Mode (Apple Silicon, JL-128 `63.6–67.1 MB`) | `Qwen3.6-35B-A3B` (MoE) | `Gemma-4-12B-it` (Dense) | Notes |
| :--- | ---: | ---: | :--- |
| `min_p` (`T=0.8, min_p=0.05`) | 40.5 tok/s (100%) | 42.4 tok/s (100%) | Bare `mlx-lm` baseline |
| **`GRAIL`** (single-stream) | **40.2 tok/s (99.3%)** | **36.0 tok/s (84.9%)** | **`0.18 ms/tok` overhead** on `Qwen3.6` |
| **`GRAIL`** (+ batched `B=4` opening fork) | **33.5 tok/s (82.7%)** | **31.8 tok/s (75.0%)** | Native `B=1` KV cache; merges only at forks |
| **`GRAIL-SC`** (batched `B=2`) | **33.9 tok/s (83.7%)** | **32.0 tok/s (75.5%)** | Positive + contrastive stream in one pass |
| **`GRAIL-SC`** (`B=2` + batched `B=8` fork) | **27.1 tok/s (66.9%)** | **25.5 tok/s (60.1%)** | Anchor-refreshed dual stream + opening fork |
| **`GRAIL-SMC`** (sentence-aligned `B=4`) | **20.5 tok/s (50.6%)** | **24.1 tok/s (56.8%)** | 4 parallel trajectories (scales best on dense models) |
| **`GRAIL-SC-SMC`** (sentence-aligned `K=3, B=6`) | **18.6 tok/s (45.9%)** | **17.1 tok/s (40.3%)** | 3 dual-contrastive trajectories (6 streams) |

### 2. Head-to-Head vs. Published Samplers (Stock `Qwen3.6-35B-A3B`)

Mean across the same 4 document-continuation prompts (2 technical + 2 literary), judged blindly on 1–10 Accuracy / Coherence / Naturalness by `Gemma-4-12B-it`:

![9-Sampler Head-to-Head](assets/baseline_head_to_head.svg)

| Sampler (Identical Stock Weights) | Mesmer P(Human) Mean (Peak) | Desklib AI% | TMR AI% | ModernBERT AI% | Tail >5 nats | Stem Echo | Antithesis (4) | Judge Acc / Coh / Nat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (Nguyen et al. 2024) | 0.0% (0.0%) | 99.5% | 71.3% | 74.7% | 0.0% | 0.284 | 3 | 9.0 / 10.0 / 8.5 |
| `top_p` (Holtzman et al. 2020) | 0.0% (0.0%) | 99.7% | 95.2% | 75.2% | 1.2% | 0.348 | 2 | 9.5 / 9.5 / 9.2 |
| `DRY` (Repetition Penalty) | 0.0% (0.0%) | 94.3% | 71.6% | 50.4% | 0.0% | 0.309 | 3 | 7.5 / 9.2 / 7.8 |
| `Typical` (Meister et al. 2023) | 3.5% (14.0%) | 62.8% | 58.6% | 74.7% | 4.1% | 0.283 | 0 | 9.0 / 9.8 / 8.5 |
| `XTC` (Standalone) | 17.0% (67.9%) | 80.8% | 74.7% | 74.3% | 6.7% | 0.239 | 0 | 7.8 / 8.8 / 7.8 |
| `Eta` (Hewitt et al. 2022) | 18.9% (70.8%) | 73.6% | 65.5% | 3.3% | 12.7% | 0.242 | 0 | 8.0 / 9.0 / 8.8 |
| **`GRAIL-SC`** (Batched `B=2`, Anchor) | 14.9% (55.1%) | **17.6%** | **28.0%** | **1.8%** | 15.2% | 0.288 | **0** | 7.5 / 8.5 / 7.8 |
| **`GRAIL-SMC`** (Sentence-Aligned `B=4`) | **29.3% (89.6%)** | 62.4% | 76.4% | 74.1% | 14.6% | 0.238 | **0** | **8.0 / 8.0 / 7.8** |
| **`GRAIL-SC-SMC`** (Sentence-Aligned `K=3, B=6`) | **24.8% (98.8%)** | **25.7%** | 41.5% | **2.7%** | 11.8% | **0.201** | **0** | **8.0 / 8.5 / 8.0** |

- **`GRAIL-SC-SMC`** gives the best overall balance: **`98.8%` peak `Mesmer-9B` (`9 / 9 / 9` blind judge)**, **`25.7%` mean Desklib**, **`2.7%` mean ModernBERT**, **lowest stem echo (`0.201`)**, **0 antithesis**, and **`8.0 / 8.5 / 8.0`** blind judge scores (beating `DRY` and `XTC` on Accuracy & Naturalness while cutting Desklib 3.7× and ModernBERT 27× lower).
- **`GRAIL-SMC`** sets the highest mean **`Mesmer-9B` (`29.3%`, `89.6%` peak)** with **`8.0 / 8.0 / 7.8`** judge scores and `0` antithesis.
- **`GRAIL-SC` (`B=2` + `B=8` fork, `26–28 tok/s`)** reaches **`8.8 / 8.0 / 8.0`** blind judge on document prompts and **`9 / 10 / 9`** on a 592-word chat technical essay at **`28.1 tok/s`**.

### 3. Why Chat Mode Flattens Prose & Clause-Start Rhythm

![Final-Layer Chat Tail Collapse and Clause-Start Surprisal Wave](assets/layer_collapse_and_surprisal_wave.svg)

- **Chat-template tail collapse happens in the very last layers:** Logit-lens probes across two independent model families show the same mechanism:
  - **`Qwen3-4B-Instruct` (36 layers):** Through layer 32 (89% depth), chat mode still carries `13.9%` rare-word (`>5` nat) tail mass—richer than document mode (`8.6%`). Then layers 32→35 crush chat tail mass **50×** down to **`0.28%`** (vs. `16.3%` in document mode).
  - **`Gemma-4-12B-it` (48 layers):** Through layer 46 (98% depth), chat mode still holds `18.2%` tail mass. In **one single final layer (`L46 → L47`)**, RLHF alignment crushes tail mass **107×** down to **`0.17%`** (vs. `10.7%` in document mode).
  - Naive final-layer residual damping breaks language alignment (leaking foreign tokens and broken spacing), which is why `GRAIL-SC` subtracts the generic chat prior cleanly in logit space.
- **Clause-start surprisal wave:** Published human prose peaks **`+0.97 nats` higher at clause starts** (`3.69` vs. `2.72` mid-clause). `GRAIL-SC` matches human mean surprisal (`2.92` vs. `2.88`), spread (`3.16` vs. `3.10`), and `>5`-nat tail share (`22.6%` vs. `22.2%`) within `1.1%`.

### 4. Standard Chat-Mode Validation (`Gemma-4-12B-it` & `Qwen3.6-35B-A3B`)

![Standard Chat-Mode 3-Encoder Validation](assets/step89_stock_3encoder_sweep.svg)

| Stock Model | Sampler | Desklib AI% | TMR AI% | ModernBERT AI% | Tail >5 nats | Nominalizations | Avg Word Len | Stem Echo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-12B-it` | `min_p` (`T=0.8, min_p=0.05`) | 97.2% | 65.6% | 98.7% | 0.0% | 5.1% | 5.08 | 0.250 |
| `Gemma-4-12B-it` | **`GRAIL`** (single-stream) | **57.3%** | **32.7%** | **37.3%** | 6.7% | **3.0%** | 4.81 | **0.139** |
| `Gemma-4-12B-it` | **`GRAIL-SC`** (dual-stream) | 64.0% | 33.7% | 38.0% | 6.0% | **2.5%** | 4.82 | 0.151 |
| `Qwen3.6-35B-A3B` | `min_p` (`T=0.8, min_p=0.05`) | 95.2% | 35.7% | 98.8% | 0.0% | 5.5% | 5.30 | 0.178 |
| `Qwen3.6-35B-A3B` | **`GRAIL`** (single-stream) | **45.1%** | **3.4%** | **3.8%** | 9.7% | 3.4% | 5.09 | **0.115** |
| `Qwen3.6-35B-A3B` | **`GRAIL-SC`** (dual-stream) | **24.3%** | **2.9%** | **3.9%** | 6.0% | **2.8%** | **4.85** | 0.128 |

### 5. Cross-Architecture Benchmark (138 Essays, Document Framing)

![Cross-Architecture Stock Model Benchmark](assets/cross_arch_benchmark.svg)

| Stock Model | Sampler | Essays | Mesmer P(Human) | Desklib AI% | TMR AI% | ModernBERT AI% | Tail >5 nats | Stem Echo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct` (Dense) | `min_p` | 12 | 0.0% | 99.8% | 98.6% | 98.6% | 0.2% | 0.358 |
| `Qwen3-4B-Instruct` (Dense) | **`GRAIL`** | 12 | 0.0% | **54.1%** | 98.4% | 98.7% | 11.8% | **0.183** |
| `Qwen3-4B-Instruct` (Dense) | **`GRAIL-SC`** | 6 | **0.5%** | **35.9%** | 98.4% | 98.7% | 12.9% | 0.218 |
| `SmolLM2-1.7B` (Llama) | `min_p` | 12 | 0.0% | 99.9% | 98.5% | 98.9% | 0.5% | 0.497 |
| `SmolLM2-1.7B` (Llama) | **`GRAIL`** | 12 | 3.2% | **23.2%** | **89.5%** | **83.6%** | 24.8% | **0.156** |
| `Inkling-2-Mini` (Sparse MoE) | `min_p` | 12 | 0.0% | 73.0% | 98.4% | 98.8% | 0.1% | 0.344 |
| `Inkling-2-Mini` (Sparse MoE) | **`GRAIL`** | 12 | 0.1% | **22.4%** | 98.0% | 96.8% | 13.1% | **0.150** |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | `min_p` | 6 | 0.0% | 99.5% | 98.6% | 98.8% | 0.0% | 0.303 |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | **`GRAIL`** | 6 | 0.2% | **20.5%** | **97.9%** | 99.1% | 16.2% | **0.160** |
| `Qwen3.6-35B-A3B` (Hybrid MoE) | **`GRAIL-SC`** | 6 | **19.1%** | 20.8% | 98.0% | 99.0% | 18.2% | 0.186 |

### 6. Leave-One-Out Ablation

![Leave-One-Out Ablation](assets/leave_one_out_ablation.svg)

---

## Running Tests & Regenerating Charts

```bash
python -m unittest discover -s tests -v
python scripts/generate_charts.py
```

## License

MIT — see [LICENSE](LICENSE).
