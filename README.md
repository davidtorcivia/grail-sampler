# GRAIL (`grail-sampler` v0.9.0)

**Geometric Riemannian Anti-Echo & Long-Horizon Decoding** — a drop-in, model-agnostic logit-space sampler (`0 MB` extra weights, `0` model hooks, **`99.3%` native Metal throughput**) for PyTorch/HuggingFace, Apple Silicon MLX, oMLX, vLLM, llama.cpp, and SGLang.

- **[Technical Paper (`paper/grail_paper.md`)](paper/grail_paper.md)** — Fisher-Rao trust-region math, ablations, cross-family final-layer Law-5 collapse (`Qwen3-4B` `50×` & `Gemma-4-12B-it` `107×`), and 9-sampler + `v0.9` head-to-head.
- **[Blog Post 1: The Eight Laws of Machine Tells](posts/the_laws_of_machine_tells.md)** — Mechanistic breakdown of tail truncation, self-echo, and Law-5 chat collapse.
- **[Blog Post 2: Introducing GRAIL & GRAIL-SC](posts/introducing_grail_and_grail_sc.md)** — Architecture walkthrough and design tradeoffs.
- **[Side-by-Side Unedited Samples](samples/side_by_side_comparisons.md)** — Verbatim `std_minp` vs. `GRAIL` / `GRAIL-SC` / `GRAIL-SMC` outputs beating `Mesmer-9B`, `Desklib`, `TMR`, and `ModernBERT`.
- **[Engine Integrations (`examples/`)](examples/README.md)** — HuggingFace, MLX (`GRAIL`, Batched `B=2` `GRAIL-SC`, Batched `B=4` `GRAIL-SMC`), oMLX, vLLM (V0 & V1), llama.cpp (Python & C++), and SGLang.

![GRAIL & GRAIL-SC Pipeline](assets/tail_split_architecture.svg)

---

## Headline Results & Selected Verbatim Examples (`0 MB` Extra Weights, 100% Stock Open-Weight Models)

### Best Audited Stock-Model Clears (Beating `Mesmer-9B`, `Desklib`, `TMR`, and `ModernBERT`)

Every row below runs on **unmodified, publicly downloadable open weights (`0 MB` extra parameters, `0` model hooks)**:

| Stock Open-Weight Model + Sampler | Frame | Domain | Words | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | Blind Judge (Acc/Coh/Nat) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.6-35B-A3B` + `std_minp` *(baseline)* | Raw Doc | Literary | 304 | 0.2% | 99.98% | 98.6% | 98.8% | — |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC-SMC v0.9`** (`K=3, B=6`) | Raw Doc | Literary | **328** | **98.8% HUMAN** | **1.5%** | 88.6% | **5.1%** | **9 / 9 / 9** |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC`** *(4/4 Stock Sweep!)* | Raw Doc | Literary | 209 | **95.8% HUMAN** | **8.1%** | **3.5%** | **1.5%** | — |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC-SMC v0.8`** (`K=3, B=6`) | Raw Doc | Literary | 320 | **88.2% HUMAN** | **2.2%** | **15.3%** | **1.6%** | **9 / 8 / 8** |
| **`Qwen3.6-35B-A3B` + `GRAIL-SMC`** (`B=4`) | Raw Doc | Technical | 330 | **87.3% HUMAN** | **3.5%** | 82.7% | **2.1%** | 7 / 4 / 6 |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC`** | Raw Doc | Technical | 368 | **81.7% HUMAN** | **11.4%** | — | — | — |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC-SMC v0.9`** *(3/3 Chat Sweep!)* | Chat | Technical | **589** | 0.0% *(Law 5)* | **2.4%** | **1.5%** | **2.2%** | **9 / 10 / 9** |
| **`Qwen3.6-35B-A3B` + `GRAIL-SC v0.8`** (`sc_tf95_anchor`) | Chat | Technical | **589** | 0.0% *(Law 5)* | **4.1%** | **1.8%** | **1.7%** | **9 / 9 / 9** |
| **`Gemma-4-12B-it` + `GRAIL`** (`26.7 tok/s`, single-stream) | Chat | Technical | **750** | 0.0% *(Law 5)* | **7.8%** | **1.5%** | **2.5%** | — |

### 1. Stock `Qwen3.6-35B-A3B` (`0 MB`): `0.2% → 98.8%` `Mesmer-9B` HUMAN + Blind Judge `9 / 9 / 9`

Same unmodified stock weights, same topic (*The Uses of Boredom*)—only the sampler changes:

- **`std_minp` (`T=0.8, min_p=0.05` — `Mesmer 0.2% H` | `Desklib 99.98% AI` | `>5n 0.0%`):**
  > *"But boredom is not a waste. It is a signal. When we are bored, our brain is looking for a different kind of stimulation and will seek out something more meaningful. Boredom is not the enemy of productivity. It is the soil in which it grows."*
- **`GRAIL-SC-SMC v0.9` (`0 MB` extra weights, Step 100 — `328w` | `Mesmer 98.8% HUMAN` | `Desklib 1.5% AI` | `ModB0 5.1% AI` | `anti 0` | Blind Judge `9 / 9 / 9`):**
  > *"Boredom isn't quite like sleepiness. If you start to nod off, you may still try to stay awake, if you've got somewhere you need to be, someone you need to see, or only just a hotel room to get to before you can fall into a well-deserved slumber.*
  >
  > *The emotional discomfort of boredom is more like how uncomfortable it is at a party of which you disapprove, for moral or cultural reasons. You want to leave, but can't. You're just sitting there, staring at the walls, and counting the annoying little flashes of light. Or – as Samuel Johnson once did – sitting in an uninteresting conversation. 'I was desperate for a quarrel', he wrote, 'but nobody chose to give me the pleasure.'"*

### 2. Stock `Qwen3.6-35B-A3B` (`0 MB`): 4/4 Detector Sweep (`Mesmer 88.2%–95.8%`, `anti = 0`)

- **`GRAIL-SC` (`anti_syntax_echo`, Step 92 — `Mesmer 95.8% HUMAN` | `Desklib 8.1%` | `TMR0 3.5%` | `ModB0 1.5%` | `anti 0` | `Slop 1.000`):**
  > *"Boredom has its therapeutic, creative and epistemological functions. You cannot think, observe and share if you are constantly on the go, running (or scrolling) for the next dopamine hit. You need to give yourself time to be bored. Awkward moments, silence and boredom are crucial."*
- **`GRAIL-SC-SMC v0.8` (`K=3, B=6`, Step 95 — `Mesmer 88.2% HUMAN` | `Desklib 2.2%` | `TMR0 15.3%` | `ModB0 1.6%` | `anti 0` | Blind Judge `9 / 8 / 8`):**
  > *"Boredom—this iconic mental state of incomprehensible tedium and lachrymose sighing—has in recent years become a political issue. Last fall a New York Times article described how teachers are tempted to plug multimedia into bored students, how political debates monitor boredom in their audiences, and how CEOs spend the gobs of money available on just about anything to distract people from binging on smart phones."*

### 3. Stock `Qwen3.6-35B-A3B` (`0 MB`): 589-Word Chat Technical Essay — 3/3 Encoder Sweep + Blind Judge `9 / 10 / 9`

- **`GRAIL-SC-SMC v0.9` (Step 100 — `589w` | `Desklib 2.4%` | `TMR0 1.5%` | `ModB0 2.2%` | `stEcho 0.137` | `anti 0` | Blind Judge `9 / 10 / 9`):**
  > *"When you stare at a latency graph for a storage engine, you are mostly looking at where your CPU cycles die in hardware trenches. The difference between a B-tree index and a Log-Structured Merge-tree often boils down to how aggressively each system tries to keep data in random-access memory versus how far it has to dig into spinning rust or expensive NVMe drives to answer a simple query. A B-tree is a multi-level hierarchy of fixed-size pages, usually four kilobytes or eight kilobytes, arranged in a tree structure where internal nodes hold just pointers and search keys."*

*(Compare against stock `Qwen3.6` + `std_minp` on the same systems topic: `Desklib 95.0% AI` | `ModB0 98.8% AI` | `>5n 0.0%` — opening with `"is not merely a relic of legacy architecture but a testament to..."`)*

See **[`samples/side_by_side_comparisons.md`](samples/side_by_side_comparisons.md)** for full multi-paragraph side-by-side transcripts (including stock `Qwen3.6` `81.7%` Mesmer technical prose).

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
- **Stateful Anti-Antithesis, Colon/Semicolon Cooldown, Syntactic-Opener & Tail-Floor Guards (`v0.6.0`–`v0.9.0`):** Pre-Riemann clause-pivot guard (`anti_antithesis=1.0`) damps RLHF contrastive templates (`not merely/just/simply`, `; it`, `— rather`); `colon_semi_cooldown_steps=28` curbs excessive `:` / `;` spam (`2.3×` higher in AI losses); `anti_syntax_echo=0.6` damps repeated sentence-opener classes over a 5-sentence window; **`tail_floor_nats=9.5`** preserves 100% of the `5–9` nat Goldilocks tail while masking `>9.5`-nat glitch outliers (`+2.0` to `+2.5` blind cross-family judge Coherence!).
- **Anchor-Refreshed `GRAIL-SC` & Sentence-Aligned Forensic `GRAIL-SMC` (`v0.9.0`):** JSD-gated `clip(log P_+ - log P_-, -3, +3)` runs in **one batched `B = 2` forward pass (`33.9 tok/s` on `Qwen3.6`, `32.0 tok/s` on `Gemma-4`)** via `make_batched_sc_stepper`, with **`probe_temp=1.25`**, **`neg_refresh_window=96`** (`3.1×` mean / `10.7×` peak late-LLR retention), and **Batched `B = 2k` S1/P-Fork** (`27.1 tok/s`, `+37%` faster). `GrailSMCSampler` snaps resamples cleanly to sentence boundaries (`.!?`) with forensic web-artifact, plain-vocabulary, and burstiness scoring—pushing 100% stock `Qwen3.6-35B-A3B` to **`29.3%` mean `Mesmer` (`GRAIL-SMC`)** and **`98.8%` peak `Mesmer` + `9/9/9` blind judge (`GRAIL-SC-SMC`)**.
- **`99.3%` Native Metal Throughput & `32×` Smaller Unembedding (`v0.9.0`):** **1-Sync Pure-GPU MLX engine** (eliminating all 96-element Python loops & `.tolist()` stalls, matching bare `std_minp`'s 1 Metal sync/token!) + `@mx.compile` fused prestep/finalizer + `mx.async_eval` overlap + native-cache on-demand Batched `B = k` S1/P-Fork (`make_batched_grail_stepper`) + `proj_dim=128` FP16 (`63.6 MB`) push single-stream `GRAIL v0.9` to **`40.2 tok/s`** (**`99.3%`** of bare `std_minp`'s `40.5 tok/s` — **`0.18 ms/tok` overhead!**) and `GRAIL + Fork` to **`33.5 tok/s`** (**`+43%`** vs `v0.8`).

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
| `GrailConfig.goldilocks()` | Universal single-stream (technical & literary) | `kl_budget=0.24`, `adaptive_cliff_xtc=True`, `flat_temp_boost=0.20`, `hot_temp_cool=0.12`, `anti_antithesis=1.0`, `anti_syntax_echo=0.6`, `tail_floor_nats=9.5`, `colon_semi_cooldown_steps=28` |
| `GrailConfig.minimal_goldilocks()` | Already-expressive or non-RLHF base models | `kl_budget=0.16`, `use_cliff_xtc=False`, `flat_temp_boost=0.26`, `hot_temp_cool=0.12`, `tail_floor_nats=9.5` |
| `GrailConfig.stock_technical()` | Stock RLHF chat models on long technical prose | `kl_budget=0.28`, `flat_temp_boost=0.18`, `hot_temp_cool=0.12`, `anti_nominalization=0.50`, `anti_antithesis=1.0`, `anti_syntax_echo=0.6`, `tail_floor_nats=9.5`, `colon_semi_cooldown_steps=28` |
| `GrailSCConfig.stock_technical()` | Dual-stream self-contrastive stock RLHF prose | `alpha=0.85`, `jsd_tau=0.05`, `probe_temp=1.25`, `neg_refresh_window=96`, `tail_floor_nats=9.5`, `colon_semi_cooldown_steps=28`, `anti_nominalization=0.50`, `anti_antithesis=1.0`, `anti_syntax_echo=0.6` |

### Prompt Hygiene

Prompt framing interacts strongly with logit-space decoding—especially on stock RLHF chat models:

1. **Skip "pink-elephant" negative rules:** Telling a model *"Avoid balanced antithesis ('is not X; it is Y')"* or listing forbidden words puts those exact constructions into attention. Removing that single negative line in Step 91b dropped opening antithesis hits on stock `Qwen3.6-35B-A3B` from **`3 → 0`**. State the desired voice positively instead (*"Write plain, direct declarative sentences grounded in concrete mechanisms"*).
2. **Avoid binary `"X vs. Y"` framing for open exposition:** Adversarial thesis prompts (*"Why X Still Beats Y"*) push models into repetitive `"not because of X, but because of Y"` rhetorical pivots. Frame around concrete mechanisms, scenes, or trade-offs.
3. **Bypass chat-role collapse when possible:** Role-free document continuation (`auto_document_frame`) avoids Law 5 assistant-mode collapse and is what unlocks `81.7%–98.8%` `Mesmer-9B` human scores on 100% stock weights.
4. **Keep `anti_antithesis=1.0` on (default in `v0.6.0`):** Acts as a lightweight backstop when a model still fires unprompted `not merely/just/simply` or `; it / — rather` pivots outside quotes, staying silent on clean prose.

---

## Inference Engine Integrations

See [`examples/README.md`](examples/README.md) for the full matrix. All adapters are verified by unit tests in [`tests/test_examples.py`](tests/test_examples.py):

- **HuggingFace Transformers:** [`examples/huggingface_grail.py`](examples/huggingface_grail.py) (`GRAIL` & `GRAIL-SC`)
- **Apple Silicon MLX (`mlx-lm`):** [`examples/mlx_grail_demo.py`](examples/mlx_grail_demo.py) (`GRAIL`, Batched `B=2` `GRAIL-SC`, Batched `B=4` `GRAIL-SMC`, `--proj-dim 128`)
- **oMLX:** [`examples/omlx_integration.py`](examples/omlx_integration.py) (`OmlxGrailLogitsProcessor` + `~/.omlx/grail_models.json` + passthrough sampler)
- **vLLM (V0 & V1):** [`examples/vllm_integration.py`](examples/vllm_integration.py) (`VllmGrailLogitsProcessor` & batch-aware `VllmV1GrailLogitsProcessor`)
- **llama.cpp:** [`examples/llamacpp_integration.py`](examples/llamacpp_integration.py) (`LlamaCppGrailProcessor` for `llama-cpp-python` + native C++ `llama_sampler_i` plugin skeleton)
- **SGLang:** [`examples/sglang_integration.py`](examples/sglang_integration.py) (`SglangGrailLogitProcessor`)

---

## Benchmarks (`0 MB` Extra Weights, `0` Model Hooks)

### 1. Throughput & Memory Optimization (`v0.9.0`, Steps 99 & 100, Apple Silicon, JL-128 `63.6 MB`)

![GRAIL v0.9 1-Sync Pure-GPU Throughput and Memory](assets/v07_speed_and_memory.svg)

| Mode (Apple Silicon, JL-128 FP16 `63.6–67.1 MB`) | `Qwen3.6-35B-A3B` (MoE) | `Gemma-4-12B-it` (Dense) | Notes |
| :--- | ---: | ---: | :--- |
| `std_minp` (`T=0.8, min_p=0.05`) | 40.5 tok/s (100%) | 42.4 tok/s (100%) | Bare `mlx-lm` truncation baseline |
| **`GRAIL v0.9`** (1-Sync Pure-GPU, no-fork) | **40.2 tok/s (99.3%)** | **36.0 tok/s (84.9%)** | **`0.18 ms/tok` overhead** on `Qwen3.6` (`+38%` on Gemma-4 vs `v0.5`) |
| **`GRAIL v0.9`** (+ Batched `B=4` S1/P-Fork) | **33.5 tok/s (82.7%)** | **31.8 tok/s (75.0%)** | **`+43%` faster** vs `v0.8` sequential fork (`23.4 tok/s`) |
| **`GRAIL-SC v0.9`** (1-Sync Batched `B=2`, no-fork) | **33.9 tok/s (83.7%)** | **32.0 tok/s (75.5%)** | **`2.17×–2.22×` faster** vs `v0.5` (`15.6 / 14.4 tok/s`) |
| **`GRAIL-SC v0.9`** (`B=2` + Batched `B=8` Fork + Anchor) | **27.1 tok/s (66.9%)** | **25.5 tok/s (60.1%)** | **`+37%` faster** vs `v0.7` seq-fork (`19.8 tok/s`) |
| **`GRAIL-SMC v0.9`** (1-Sync Sentence-Aligned `B=4`) | **20.5 tok/s (50.6%)** | **24.1 tok/s (56.8%)** | 4 live trajectories (`B=4` scales better on dense models) |
| **`GRAIL-SC-SMC v0.9`** (1-Sync Sentence-Aligned `K=3, B=6`) | **18.6 tok/s (45.9%)** | **17.1 tok/s (40.3%)** | 6 simultaneous dual-contrastive streams |

### 2. `v0.9.0` Breakthroughs & Head-to-Head vs. Published Samplers (Steps 94, 95 & 100, Stock `Qwen3.6-35B-A3B`, `0 MB`)

Mean across the exact same 4 raw-doc prompts (2 technical + 2 literary), judged blindly on 1–10 Accuracy / Coherence / Naturalness by an independent model family (`Gemma-4-12B-it`):

![Step 94 9-Sampler Head-to-Head](assets/baseline_head_to_head.svg)

| Sampler (Identical Stock Weights) | Mesmer P(H) Mean (Peak) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | stEcho | Anti (4) | Judge Acc / Coh / Nat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (Nguyen et al. 2024) | 0.0% (0.0%) | 99.5% | 71.3% | 74.7% | 0.0% | 0.284 | 3 | 9.0 / 10.0 / 8.5 |
| `top_p` (Holtzman et al. 2020) | 0.0% (0.0%) | 99.7% | 95.2% | 75.2% | 1.2% | 0.348 | 2 | 9.5 / 9.5 / 9.2 |
| `DRY` (Repetition Penalty) | 0.0% (0.0%) | 94.3% | 71.6% | 50.4% | 0.0% | 0.309 | 3 | 7.5 / 9.2 / 7.8 |
| `Typical` (Meister et al. 2023) | 3.5% (14.0%) | 62.8% | 58.6% | 74.7% | 4.1% | 0.283 | 0 | 9.0 / 9.8 / 8.5 |
| `XTC` (Standalone) | 17.0% (67.9%) | 80.8% | 74.7% | 74.3% | 6.7% | 0.239 | 0 | 7.8 / 8.8 / 7.8 |
| `Eta` (Hewitt et al. 2022) | 18.9% (70.8%) | 73.6% | 65.5% | 3.3% | 12.7% | 0.242 | 0 | 8.0 / 9.0 / 8.8 |
| **`GRAIL v0.7`** (Single-Stream) | 7.8% (30.5%) | **29.0%** | **36.7%** | 41.3% | 17.1% | 0.231 | **0** | 6.0 / 5.2 / 5.2 |
| **`GRAIL-SC v0.7`** (Batched `B=2`) | 5.6% (21.9%) | **7.5%** | **2.6%** | **1.7%** | **18.0%** | 0.222 | **0** | 6.8 / 6.0 / 6.2 |
| **`GRAIL-SC v0.8`** (`tail_floor=9.5 + Anchor + probe_temp=1.25`) | 14.9% (55.1%) | **17.6%** | **28.0%** | **1.8%** | 15.2% | 0.288 | **0** | 7.5 / 8.5 / 7.8 |
| **`GRAIL-SMC v0.9`** (Sentence-Aligned Forensic `B=4`) | **29.3% (89.6%)** | 62.4% | 76.4% | 74.1% | 14.6% | 0.238 | **0** | **8.0 / 8.0 / 7.8** |
| **`GRAIL-SC-SMC v0.9`** (Sentence-Aligned Forensic `K=3, B=6`) | **24.8% (98.8%)** | **25.7%** | 41.5% | **2.7%** | 11.8% | **0.201** | **0** | **8.0 / 8.5 / 8.0** |

- **`GRAIL-SC-SMC v0.9` (`K=3, B=6`, Step 100)** delivers our strongest overall stock-model balance: **`98.8%` `Mesmer-9B` peak (`lit_boredom`, Judge `9 / 9 / 9`, `Desklib 1.5%`, `ModB0 5.1%`)**, **`25.7%` mean `Desklib`** (`0.4%` on `tech_btrees`, `2.1%` on `tech_kvquant`, `1.5%` on `lit_boredom`), **`2.7%` mean `ModB0`**, **lowest stem echo (`0.201`)**, **`0/5` antithesis**, and **blind judge `8.0 / 8.5 / 8.0`** (beating `DRY` and `XTC` on Accuracy & Naturalness while cutting `Desklib` `3.7×` and `ModB0` `27×` lower). On the 589-word chat systems essay (`chat_btrees_long`), it swept all three encoders (**`Desklib 2.4% | TMR0 1.5% | ModB0 2.2% | anti = 0`**) at **Judge `9 / 10 / 9`**!
- **`GRAIL-SMC v0.9` (`B=4`, Step 100)** sets a new **#1 `Mesmer-9B` mean (`29.3%`, `89.6%` lit peak, `26.9%` `tech_kvquant`)** across all tested samplers while lifting blind judge quality to **`8.0 / 8.0 / 7.8`** with `0` antithesis.
- **`GRAIL-SC v0.9` (`B=2` + Batched `B=8` Fork + Anchor, `26–28 tok/s`)** lifts raw-doc blind judge Accuracy to **`8.8 / 8.0 / 8.0`** (and **`9 / 10 / 9`** on the 592-word chat essay at **`28.1 tok/s`**).

### 3. Cross-Family Mechanistic Diagnostics: Final-Layer Law-5 Collapse & Clause-Start Wave (Steps 93 & 96)

![Cross-Family Law 5 Collapse and Clause-Start Surprisal Wave](assets/layer_collapse_and_surprisal_wave.svg)

- **Exact layer of Law 5 collapse confirmed across TWO independent model families:**
  - **`Qwen3-4B-Instruct` (36 layers, Step 93):** Up through `L=32` (`89%` depth), `chat_assistant` carries `H = 2.74` and **`13.89%`** `>5`-nat tail mass (richer than `raw_doc`'s `8.58%`). Then the final layers (`L=32 → 35`) collapse chat entropy `18×` (`2.74 → 0.15`) and crush `>5n` mass **`50×`** (`13.89% → 0.28%`, vs. `16.26%` for `raw_doc`).
  - **`Gemma-4-12B-it` (48 layers, Step 96):** Up through **`L=46` (`98%` depth)**, `chat_assistant` still holds `H = 2.861` and **`18.17%`** `>5n` mass (richer than `raw_doc`'s `17.44%`). Then in **ONE SINGLE FINAL LAYER (`L=46 → 47`)**, chat-RLHF slams `>5n` mass **`107×`** down to **`0.17%`** (`H = 0.718`, vs. `raw_doc`'s `10.69%`).
  - **Why logit-space `GRAIL-SC` beats naive final-layer damping (Step 96 negative control):** Directly damping the final residual (`h_{L-3} + 0.65 (h_L - h_{L-3})`) dropped `TMR0`/`ModB0` at `B=1` but leaked multilingual/spacing errors (*"sistema’buffer... bloques... struttura"*), proving the final layer couples RLHF peak-sharpening with language alignment—so targeted Fisher-Rao contrastive subtraction (`GRAIL-SC`) is geometrically necessary.
- **Clause-start surprisal wave (Step 93):** Pre-2020 human prose peaks **`+0.97 nats` higher at clause starts** (`3.69` vs `2.72` mid-clause). Stock `GRAIL-SC` matches human `mean` (`2.92` vs `2.88`), `std` (`3.16` vs `3.10`), and `>5n` (`22.6%` vs `22.2%`) within `1.1%`.

### 4. Clean Chat-Mode Stock Validation (`v0.5.0`, Step 89, `enable_thinking=False`)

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
- **Honest limit:** In chat-assistant mode on 2026 stock RLHF models, `GRAIL`/`GRAIL-SC`/`GRAIL-SC-SMC` sweeps all three neural encoders (`2.4% / 1.5% / 2.2%` on `589w` technical prose, Judge `9 / 10 / 9`) while `Mesmer-9B` remains at `0.0%` due to Law-5 final-layer chat-role collapse. Stripping the chat role via `auto_document_frame` lifts 100% stock `Qwen3.6` + `GRAIL-SC` / `GRAIL-SMC` to **`24.8%–29.3%` mean / `81.7%–87.3%` technical & `95.8%–98.8%` literary peak `Mesmer P(H)`**.

### 5. Cross-Architecture Stock LLM Benchmark (Step 65, 138 Essays, Raw Document Framing)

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

### 6. Leave-One-Out Ablation (Step 67)

![Leave-One-Out Ablation](assets/leave_one_out_ablation.svg)

---

## Running Tests & Regenerating Charts

```bash
python -m unittest discover -s tests -v
python scripts/generate_charts.py
```

## License

MIT — see [LICENSE](LICENSE).
