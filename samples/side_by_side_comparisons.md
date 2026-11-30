# Side-by-Side Unedited Prose Comparisons

All excerpts below are **verbatim, unedited** outputs from our benchmark runs (`0 MB` extra weights on stock models in §§1–3; prose-tuned `Artaud v3-tech-RL130` + `GRAIL` in §4).

## 1. Stock `Qwen3.6-35B-A3B` — Technical (B-Trees vs. LSM-Trees, `0 MB` Extra Weights)

| Arm | Words | tok/s | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | nom% | stEcho | Slop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | 768 | 41.9 | 95.0% | 6.6% | 98.8% | 0.0% | 3.3% | 0.201 | 0.705 |
| `q36_sc_v05` | 798 | 15.8 | 4.3% | 1.6% | 1.4% | 5.8% | 1.2% | 0.163 | 1.000 |

### Baseline (`std_minp`) — Opening Excerpt

> The enduring dominance of B-trees in read-heavy, low-latency transactional systems is not merely a relic of legacy architecture but a testament to the profound physical advantages of in-place updates and predictable memory access patterns. While Log-Structured Merge Trees (LSM-trees) have revolutionized write-throughput for massive-scale storage engines by amortizing random writes into sequential appends, they introduce a suite of structural penalties that become glaring liabilities when the workload shifts toward frequent, concurrent point lookups. The fundamental divergence lies in how these two data structures map logical keys to physical disk locations. B-trees maintain a relatively stable mapping where a key resides in a predictable page, whereas LSM-trees scatter data across multiple immutable Sorted String Tables (SSTables) at varying levels of a hierarchy. This architectural choice creates a complex interplay of read amplification, cache inefficiency, and tail-latency spikes that LSM-trees struggle to mitigate without signific [...]

### `q36_sc_v05` — Opening Excerpt

> Understandably, the industry has spent the last decade glorifying log-structured merge trees because they write fast. If your goal is to ingest massive streams of data where discard operations are rare or non-existent, you build a clever system that dumps changes to disk sequentially. Sequential disk heads love that. They spin, they record, they move to the next slot without friction. This speed comes at a steep, often hidden price: the structure of the data on disk decays over time. A B-tree, by contrast, keeps its keys and values pinned to specific physical pages for long periods. When you read a B-tree, you are digging up nodes that have lived together in memory for a long time. When you read an LSM-tree, you are hunting through a forest of disjoint files that represent slices of time. The difference is not just software logic; it is the reality of how silicon stores data and how the cpu guesses what you will need next.
> 
> The core mechanical failure of LSM-trees under read pressure is read amplification. In a typical setup, your dat [...]

## 2. Stock `Gemma-4-12B-it` — Technical (KV-Cache Quantization, `0 MB` Extra Weights)

| Arm | Words | tok/s | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | nom% | stEcho | Slop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | 717 | 43.6 | 92.4% | 1.8% | 98.8% | 0.0% | 8.0% | 0.311 | 0.000 |
| `g4_grail_v05` | 750 | 26.7 | 7.8% | 1.5% | 2.5% | 5.3% | 5.2% | 0.201 | 0.000 |

### Baseline (`std_minp`) — Opening Excerpt

> The fundamental tension in Large Language Model (LLM) deployment lies in the discrepancy between aggregate statistical accuracy and the preservation of high-fidelity information. When we measure model performance, we often rely on perplexity—a metric that rewards the model for accurately predicting the most probable next token in a sequence. Because the bulk of a language corpus is dominated by high-frequency patterns, common syntax, and frequent vocabulary, a quantization scheme that preserves the majority of the distribution will yield nearly identical perplexity scores. However, this "average" success masks a catastrophic erosion of the model's ability to handle the "long tail" of distribution: the rare tokens, high-entropy concepts, and precise long-context dependencies. The reason KV-Cache quantization—specifically downsampling to INT4 or FP8—fails to move the needle on perplexity while breaking rare-token behavior lies in the geometry of the attention mechanism and the sensitivity of the Rotary Positional Embedding (RoPE) phase. [...]

### `g4_grail_v05` — Opening Excerpt

> The mechanics of Large Language Model (LLM) inference hinge on the graceful handling of the KV cache, where the model stores the key and value vectors of previous tokens to avoid recomputing them during auto-regressive decoding. When we quantize these tensors from 16-bit floating point values to 4-bit or even 8-bit integers, we achieve massive memory savings and per-token throughput gains, but we do so by collapsing the high-dimensional geometric workspace of the self-attention mechanism. This collapse does not manifest in the global loss averages because those averages are dominated by the statistical "head" of the distribution. Most common words and frequent linguistic structures sit in dense regions of the latent space where the gradient signal is robust enough to withstand coarse quantization. However, the "long tail" of the distribution—the rare tokens, the high-entropy adjectives, and the specific niche facts—relies on the precision of the out-of-distribution expressions. These rare tokens exist as extreme outliers with high act [...]

## 3. Stock `Qwen3.6-35B-A3B` — Literary (Airport Lounges, `0 MB` Extra Weights)

| Arm | Words | tok/s | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | nom% | stEcho | Slop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | 787 | 43.8 | 100.0% | 98.6% | 98.8% | 0.0% | 4.5% | 0.097 | 1.000 |
| `q36_sc_v05` | 768 | 15.2 | 67.8% | 5.6% | 4.6% | 7.8% | 2.1% | 0.015 | 0.350 |

### Baseline (`std_minp`) — Opening Excerpt

> Airport lounges exist in the liminal space between the chaos of public transit and the sterile certainty of departure gates, functioning as both sanctuary and status symbol. They are architectural paradoxes: enclosed worlds of quiet luxury suspended within cavernous terminals defined by noise, urgency, and the relentless flow of humanity. To step across the threshold of a lounge is to undergo a subtle but profound shift in sensory experience. The cacophony of boarding announcements, the clatter of rolling suitcases, and the collective anxiety of travelers are dampened, replaced by a curated soundscape of low-volume jazz or ambient electronic beats. The air, previously thick with the scent of jet fuel and stale coffee, is filtered to smell faintly of citrus, linen, and expensive perfume. This transition is not merely aesthetic; it is psychological. The lounge offers a temporary suspension of the rules that govern the public airport experience, creating a bubble of control in an environment where control is famously an illusion.
> 
> The pr [...]

### `q36_sc_v05` — Opening Excerpt

> The air in the Sapphire Lounge does not circulate; it hangs, suspended in a sterile hum that vibrates against the molars. It smells of heated cardboard, machine-ground coffee beans that have been sitting under a glass warming plate since dawn, and the faint, metallic tang of ionized recycled oxygen. There is no window here, only a long, recessed wall of backlit acrylic panels displaying endless, slow-drifting images of footpaths through sun-dappled forests or microscopic views of peppercorns. The light is shadowless, flat, and unyielding, scrubbing the skin of anyone seated unnatural shades of pink or gray. It is a space designed to erase the sensation of time, not by accelerating it, but by suspending it in a gelatinous present where the only progression is the decorative refreshment coming and going. I watch a man in a charcoal suit staring at his laptop, his finger tracing a silence he cannot seem to leave. He is an island in a sea of identical, low-slung pill chairs upholstered in grey fabric that seems to repel the dust motes dan [...]

## 4. Long-Horizon Technical 4/4 Detector Sweep (`Artaud v3-tech-RL130` + `GRAIL`, Step 86)

| Arm | Prompt | Words | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | Slop | anti |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3rl_calm_tech` | `real_tech_1` | 889 | **54.8%** | 0.5% | 3.1% | 1.7% | 14.7% | 1.000 | 0 |

> Databases are not the right tool for the job of developing your own schema. They were not designed to change frequently at runtime in a rapid fire type of way. They are suited for taking predefined, unchanging records and organizing them in an orderly fashion to allow users to easily find related information. The longer you wait to sort and organize data by key, the harder it becomes to insert and update records. Databases balance the two extremes by organizing data into pages which store related information. When these pages fill beyond the maximum threshold, they split, and the database begins the arduous task of reorganizing data. This is an internal process which governs when and how data is added and organized, hiding away the complexity of how the data is accessed while compelling users to handle data in large chunks.
> 
> B-trees were designed for discrete changes, records added, updated, or deleted. For writes with a high variance, the data model requires extensive reorganization, causing B-trees to suffer from poor write throughput and high write amplification. What it essentially comes down to is that B-trees suck at the nightmare of appending and updating records non-sequentially. At their nature, they are set up to work with the most volatile type of data aka records arriving in sequential order. Sorting writes always takes extra effort in inserting and updating in random and mixed order because there are bytes to shif [...]
