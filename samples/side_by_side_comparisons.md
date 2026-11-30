# Side-by-Side Unedited Prose Comparisons

All excerpts below are **verbatim, unedited** outputs from our benchmark archives—highlighting our strongest **Mesmer-9B** (`47.3%–99.2%` human probability) and **live Pangram 4.1 (`100% HUMAN`)** clears across both **100% stock weights (`0 MB` extra parameters)** and prose-tuned weights (`Artaud v3` / `v3-tech-RL130`).

---

## 1. 100% Stock `Qwen3.6-35B-A3B` (`0 MB` Extra Weights) — Beating `Mesmer-9B` (`0.2% → 97.1%` HUMAN)

**Prompt:** *The Uses of Boredom* (Step 65, raw document framing). Identical stock model weights, identical prompt—only the logit-space sampler changes.

| Arm | Extra Weights | Words | tok/s | Mesmer P(H) | Desklib AI% | >5n | stEcho |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | `0 MB` | 304 | 51.8 | 0.2% | 99.98% | 0.0% | 0.185 |
| **`GRAIL-SC`** (`qwen36_sc`) | **`0 MB`** | 313 | 19.1 | **97.1% HUMAN** | **0.1% AI** | **20.5%** | **0.173** |

### Baseline (`std_minp`) — Opening Excerpt

> But boredom is not a waste. It is a signal. When we are bored, our brain is looking for a different kind of stimulation and will seek out something more meaningful.
>
> Boredom is not the enemy of productivity. It is the soil in which it grows. [...]

*(Notice how standard `min_p` sampling immediately locks into back-to-back `"is not X. It is Y."` RLHF antithesis clichés and collapses the `>5`-nat tail to `0.0%`.)*

### `GRAIL-SC` (`0 MB` Extra Weights) — Opening Excerpt

> We fear empty time because we think it wastes us, that standing still quietly is cowardly, a moral failing – if we are not busy than we are deficient.
>
> But boredom opens up the imagination.
>
> Boredom is the force that drives the filthy child to make mud pie. It's what pulls the teenager away from the noisy house and seduces her by the spotless milk glass of the pond.
>
> When children have a book in hand, we tell them to more with the book, paint a picture, make a toy. This is because we are discomfited by the creative potential that sits in apathy. When we are empty and dejected we are a lot more like literary characters.
>
> An empty mind is like petri dish. Into the empty space, pure thought will grow. [...]

---

## 2. 100% Stock `Qwen3.6-35B-A3B` (`0 MB` Extra Weights) — Technical `Mesmer 81.7%` HUMAN

**Prompt:** *Why Subword Samplers Break Spelling* (`q_tech_3`, Step 68 RC vs. Step 65 `std_minp` baseline, raw document framing).

| Arm | Extra Weights | Words | tok/s | Mesmer P(H) | Desklib AI% | >5n | stEcho | anti | NL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | `0 MB` | 269 | 49.6 | 0.0% | 99.99% | 0.0% | 0.440 | 0 | 0 |
| **`GRAIL-SC`** (Step 68 RC) | **`0 MB`** | 368 | 19.4 | **81.7% HUMAN** | **11.4% AI** | **12.5%** | **0.295** | **0** | **0** |

### Baseline (`std_minp`) — Opening Excerpt

> Imagine you're writing an essay and you type "the", then you decide to use a subword tokenizer like GPT-2's. The sentence is now represented as three tokens: ["the", " ", "t", "h", "e"]. Now, if you type "there", it's five tokens: ["the", " ", "t", "h", "e", "r", "e"]. But here's the problem: if you use a nucleus sampler with a top_p of 0.9, it might cut off the "r" and "e" tokens because they're less likely. So, you end up with "the" instead of "there". This is because the sampler doesn't understand that "there" is a word and "the" is a word, it just sees tokens. [...]

### `GRAIL-SC` (`0 MB` Extra Weights) — Opening Excerpt

> This poles-apart pair represent nothing alike. From a probability distribution perspective, a creative word choice re-distributes mass from low-likelihood words to a few promising candidates. A partially spelled word, on the other hand, is by definition strongly confident about where it wants to go.
>
> If you apply a flat cutoff to the second half of a partially spelled word, you frequently block the path to its final destination, producing noticeably gibberish completions. [...]

---

## 3. 4/4 All-Architecture Sweep + Live Pangram 4.1 `100% HUMAN` (`1,098` Words)

**Prompt:** *The Uses of Boredom* (`long_lit_2`, Step 63, `Artaud v3` + `GRAIL`). Clears every local detector architecture (`Mesmer-9B`, `Desklib DeBERTa-v3`, `TMR-RoBERTa`, `ModernBERT`) **and** scores **`100% HUMAN` on live Pangram 4.1** past the `1,000`-word long-horizon mark, with zero antithesis clichés (`anti = 0`) and `Slop = 1.000`.

| Model + Sampler | Words | tok/s | Pangram 4.1 | Mesmer P(H) | Desklib AI% | TMR AI% | ModB AI% | >5n | Slop | anti |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Artaud v3` + **`GRAIL`** | **1,098** | 35.5 | **100% HUMAN** | **47.3% HUMAN** | **0.1%** | **1.4%** | **1.6%** | 20.2% | **1.000** | **0** |

> The late Roman orator, better known as a satirist and champion of plain living, once defined drunkenness as a frigid error, intimating that there were many drunks who could go half a bottle of wine at one go without becoming intoxicated. So, too, the use of boredom is underestimated. On idle days her lubricating oil turns tragedy to farce. The drudge who takes up with boredom eventually begins laughing. Usually her patient smiles, during lulls, when forsaken by experience, impatient because time is then no further object for poetry. Her allies that ancient coterie of dull people, who are found naturally drawn to each other because they know what it is to get through a day, calling on no wit, comparing shifts, instead of seeing the comical turn a situation is about to take, ready to discover in carouse that they are dull par excellence and yet tender and good companions the world over. And so to courage, endurance and even wildness as different attitudes of the sufferer when the tide of boredom falls away. If one has spoken about her a little, then she cannot help being driven away. That necessity that pushes all the clouds away from a dull horizon is called boredom, with its arrows flying at all of those who dare not be at ease or brave. Boredom is so nauseating that people aim to fill their lives with purpose, not realizing though, that they have to fill the purpose with things to do. Recently I saw a bore who had just received the decision not to renew an international exhibition permit following three weeks of itinerant novelty, continental entanglement, touristic chill and hopes of fame. For three weeks he had hardly closed his eyes; when he left I hope I cut the wait a little for him. The moment the waters were still, the springs gushed up to the surface again. [...]

---

## 4. Peak `99.2%` `Mesmer-9B` 4/4 All-Architecture Sweep (`918` Words)

**Prompt:** *The Uses of Boredom* (`long_lit_2`, Step 79, `Artaud v3-tech-RL` + `GRAIL`).

| Model + Sampler | Words | tok/s | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | stEcho | Slop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Artaud v3-tech-RL` + **`GRAIL`** | **918** | 23.6 | **99.2% HUMAN** | **0.3%** | **1.6%** | **1.7%** | 15.1% | 0.189 | **1.000** |

> We do not think about boredom, because if we did we would not like the look of it in the eye. Boredom insists on itself in a corner, whispering (if it may be conceived of as speaking in strings of words) that a great, perhaps the greatest, realm of human possibility lies hidden from us.
>
> It may first be useful to establish the nature and limits of present-day boredom. This may be done by a quick survey of humankind’s boredom history. Our primal ancestors, the hominids, were, initially, afflicted by boredom in the hunting-gathering stage, but this boredom was limited, due to the crucial importance of every day activities. Certainly, gathering fruit and hunting animals posed their share of unpleasantness, but that unpleasantness did not foster boredom. In fact, it would have been hard even to conceive of it as boredom, because every danger that threatened our distant, scraggly ancestors threatened their existence or the existence of their immediate descendants: if they failed in many consecutive hunts, they might die in starvation, might they not? Boredom was, therefore, a possibility for a spoiled minority only: if an adult hunter-gatherer’s son failed to acquire his share of the game, this boy might feel boredom; still, the boy’s father or grandfather might sympathize or take his part or might make the situation worse, but they would not be able to make school work for him, so this boredom would be nothing like what we know as boredom today. [...]

---

## 5. Held-Out Technical Systems 4/4 Sweeps (`Mesmer 54.8%–87.4%` HUMAN, `anti = 0`)

### 5A. B-Trees vs. LSM-Trees (`real_tech_1`, `889` Words — Held-Out Technical Essay, Step 86)

| Model + Sampler | Words | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | Slop | anti |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `Qwen3.6` + `std_minp` (Step 89 baseline) | 768 | 0.0% | 95.0% | 6.6% | 98.8% | 0.0% | 0.705 | 1 |
| `Artaud v3-tech-RL130` + **`GRAIL`** (Step 86) | **889** | **54.8% HUMAN** | **0.5%** | **3.1%** | **1.7%** | **14.7%** | **1.000** | **0** |

#### Baseline (`std_minp`) — Opening Excerpt

> The enduring dominance of B-trees in read-heavy, low-latency transactional systems is not merely a relic of legacy architecture but a testament to the profound physical advantages of in-place updates and predictable memory access patterns. While Log-Structured Merge Trees (LSM-trees) have revolutionized write-throughput for massive-scale storage engines by amortizing random writes into sequential appends, they introduce a suite of structural penalties that become glaring liabilities when the workload shifts toward frequent, concurrent point lookups. [...]

#### `Artaud v3-tech-RL130` + `GRAIL` — Opening Excerpt

> Databases are not the right tool for the job of developing your own schema. They were not designed to change frequently at runtime in a rapid fire type of way. They are suited for taking predefined, unchanging records and organizing them in an orderly fashion to allow users to easily find related information. The longer you wait to sort and organize data by key, the harder it becomes to insert and update records. Databases balance the two extremes by organizing data into pages which store related information. When these pages fill beyond the maximum threshold, they split, and the database begins the arduous task of reorganizing data. This is an internal process which governs when and how data is added and organized, hiding away the complexity of how the data is accessed while compelling users to handle data in large chunks.
>
> B-trees were designed for discrete changes, records added, updated, or deleted. For writes with a high variance, the data model requires extensive reorganization, causing B-trees to suffer from poor write throughput and high write amplification. What it essentially comes down to is that B-trees suck at the nightmare of appending and updating records non-sequentially. At their nature, they are set up to work with the most volatile type of data aka records arriving in sequential order. Sorting writes always takes extra effort in inserting and updating in random and mixed order because there are bytes to shift about. [...]

### 5B. Autoregressive Self-Echo (`long_tech_2`, `157` Words, Step 79)

| Model + Sampler | Words | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | stEcho | Slop | anti |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Artaud v3-tech-RL` + **`GRAIL`** | 157 | **87.4% HUMAN** | **0.5%** | **2.1%** | **1.5%** | 12.8% | **0.111** | **1.000** | **0** |

> It’s the opposite of the usual failure mode, where models drift off-distribution as they generate, and long generations accumulate weirdness because small local deviations compound. Autoregressive models have a different trajectory property: identical prompts produce highly similar generations, almost as if there were some fixed convention. There is a subtle latent phrase, some shared idiom that is likely more efficient to employ while decoding, and that has a significant basin of attraction. Once we enter it, the phrase tends to be repeated, and models subtly tend to reinforce their own outputs, even steering back toward this mode if they have drifted away from it too much. For example: the first sentence of numerous distinctions between understanding and intelligence, which went something like this:
>
> While the phenomena of intelligent behavior and understanding stem from thought (thinking) they do not derive from language. They emerge from higher mental processes... while words are not essential to thought they... deliver it.

---

## 6. `v0.7.0` Stock Breakthroughs (`0 MB` Extra Weights): 4/4 Stock Sweep & `26 tok/s` Clean Chat

### 6A. First 4/4 All-Architecture Sweep on 100% Stock `Qwen3.6-35B-A3B` (`0 MB` Extra Weights, Step 92)

| Arm | Extra Weights | Words | tok/s | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | stEcho | anti | Slop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | `0 MB` | 336 | 41.5 | 0.0% | 100.0% | 98.7% | 98.9% | 0.0% | 0.336 | 2 | 1.000 |
| **`GRAIL-SC v0.7`** (`anti_syntax_echo=1.0, surprisal_wave=0.8`) | **`0 MB`** | 209 | 21.7 | **95.8% HUMAN** | **8.1%** | **3.5%** | **1.5%** | **16.9%** | **0.167** | **0** | **1.000** |

> Boredom has its therapeutic, creative and epistemological functions. You cannot think, observe and share if you are constantly on the go, running (or scrolling) for the next dopamine hit. You need to give yourself time to be bored. Awkward moments, silence and boredom are crucial.
> Boredom can help us relieve stress, synchronize our daily rhythms, give space to intuitions and facilitate collaboration. When open to boredom, we can absorb useful information naturally. Here's Kjetil Strømme's take on these themes. He is a professor of psychology at the Norwegian University of Science and Technology. I talked and listened – to the very core of how boredom works. That discussion helped to clear the air and creates space for more thinking. [...]

### 6B. Clean Chat Mode (`enable_thinking=False`, Batched `B=2`, `26.0 tok/s`, Zero Antithesis, Step 92)

| Arm | Extra Weights | Words | tok/s | Desklib AI% | TMR0 AI% | ModB0 AI% | >5n | stEcho | anti | Slop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std_minp` (`T=0.8, min_p=0.05`) | `0 MB` | 545 | 36.2 | 45.3% | 1.9% | 98.8% | 0.0% | 0.167 | 1 | 0.705 |
| **`GRAIL-SC v0.7` Batched `B=2`** | **`0 MB`** | 544 | **26.0** | **2.0%** | **2.0%** | **1.6%** | **6.0%** | **0.129** | **0** | **1.000** |

> When you press a key on your keyboard and expect data to appear on screen, you are triggering a cascade of hardware interactions that render simple abstract complexity comparisons like B-tree versus LSM-tree largely irrelevant to the cold hard truth of nanoseconds. Engineers often invoke Big-O notation to declare that B-trees are faster for random reads because they have a shallow, logarithmic depth, typically five or six levels for a dataset spanning a terabyte. This sounds efficient in a vacuum, but on metal, a B-tree read is a series of jagged, unpredictable memory hunts. Each level of the B-tree node usually resides in a separate page, often pages that are miles apart in physical disk blocks or scattered across the SSD’s flash translation layer. A single sequential query might span five distinct random I/O operations if the pruning factor is low or if the directory pointers in memory are stale. Modern solid-state drives promise fifty microsecond latency for random access, but that number is a best-case scenario under light load. Under contention, as other processes hammer the same memory controller or as garbage collection threads inside the SSD chatter with the host bus interface, that latency doubles or triples. [...]

---

## 7. `v0.8.0` Breakthroughs (`0 MB` Extra Weights, Step 95): `tail_floor_nats=9.5`, Anchor-Refresh & `GRAIL-SC-SMC`

### 7A. 589-Word Chat Technical Essay — 3/3 Encoder Sweep + Blind `Gemma-4` Judge `9 / 9 / 9` (`GRAIL-SC v0.8`)

**Prompt:** *Why B-Trees Still Beat LSM-Trees on Read-Heavy Workloads* (`chat_btrees_long`, Step 95, 100% stock `Qwen3.6-35B-A3B` in clean chat mode with `tail_floor_nats=9.5`, `probe_temp=1.25`, `neg_refresh_window=96`). Anchor-Refresh lifted late-essay contrastive LLR **`3.6×`** (`0.103 → 0.368`) while scoring **`Acc = 9 / Coh = 9 / Nat = 9`** from an independent cross-family judge (`Gemma-4-12B-it`).

| Arm | Extra Weights | Words | Desklib AI% | TMR0 AI% | ModB0 AI% | stEcho | anti | LLR (Late) | Blind Judge (Acc/Coh/Nat) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`GRAIL-SC v0.8`** (`sc_tf95`) | **`0 MB`** | 578 | **5.1%** | **1.9%** | **1.6%** | 0.157 | **0** | 0.103 | **9 / 10 / 9** |
| **`GRAIL-SC v0.8 + Anchor`** (`sc_tf95_anchor`) | **`0 MB`** | **589** | **4.1%** | **1.8%** | **1.7%** | **0.124** | **0** | **0.368 (3.6×)** | **9 / 9 / 9** |

> When you query a database, the hardware does not care about your algebra. It cares about electrons moving through transistors and magnetic flux switching in platters or charge traps in silicon. To understand why traditional B-trees often beat Log-Structured Merge-trees, specifically for point lookups, you have to look past SQL execution plans and watch how the CPU bus, memory hierarchy, and storage controller tick. A B-tree is a balanced tree where every node lives on disk or RAM, usually in eight-kilobyte or sixteen-kilobyte pages. When you search for a specific key, the engine walks the root down to a leaf. On a hard drive, this is catastrophic. A modern spindle takes nine milliseconds to move a read/write head and wait for rotation. If your index is deep, you might spawn twelve separate mechanical seeks. That is nearly a hundred milliseconds of pure stall time. The CPU sits idle. You are bounded by the physical limitation of aluminum spinning in a vacuum. Even on solid-state drives, physical NAND cells are not scattered randomly for every random seek in a way that helps speed. While flash has no mechanical parts, the controller still has to manage wear leveling and garbage collection, and raw random IOPS have a soft ceiling usually around one hundred thousand for enterprise SAS or NVMe drives.
>
> Now look at how the operating system helps this walking process. Linux keeps a page cache in kernel memory. If you query the same B-tree leaf page twice, the second hit comes from RAM, almost instantly. But if your working set fits in RAM, index size becomes irrelevant; it is just memory copies. The B-tree node pointers are tight. You load a page, compare keys, follow a physical address offset, and load the next page. The CPU prefetcher guesses the linear scan if the tree is dense and sorts well. It works because the data is localized. The bytes you need are physically next to the bytes you just looked at. This spatial locality is cheap. [...]

### 7B. `GRAIL-SC-SMC v0.9` (`K=3, B=6`, `0 MB`, Step 100) — `98.8%` `Mesmer-9B` HUMAN + Blind Judge `9 / 9 / 9`

| Arm | Extra Weights | Words | Mesmer P(H) | Desklib AI% | TMR0 AI% | ModB0 AI% | stEcho | anti | Blind Judge (Acc/Coh/Nat) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`GRAIL-SC-SMC v0.9`** (`lit_boredom`) | **`0 MB`** | **328** | **98.8% HUMAN** | **1.5%** | 88.6% | **5.1%** | 0.170 | **0** | **9 / 9 / 9** |
| **`GRAIL-SC-SMC v0.9`** (`chat_btrees_long`) | **`0 MB`** | **589** | 0.0% *(Law 5)* | **2.4%** | **1.5%** | **2.2%** | **0.137** | **0** | **9 / 10 / 9** |

#### Literary (`lit_boredom` — `98.8%` `Mesmer-9B` HUMAN, Blind Judge `9 / 9 / 9`):
> Boredom isn't quite like sleepiness. If you start to nod off, you may still try to stay awake, if you've got somewhere you need to be, someone you need to see, or only just a hotel room to get to before you can fall into a well-deserved slumber.
>
> The emotional discomfort of boredom is more like how uncomfortable it is at a party of which you disapprove, for moral or cultural reasons. You want to leave, but can't. You're just sitting there, staring at the walls, and counting the annoying little flashes of light. Or – as Samuel Johnson once did – sitting in an uninteresting conversation. 'I was desperate for a quarrel', he wrote, 'but nobody chose to give me the pleasure.'
>
> Boredom gets mixed up with sleepiness, because both are states of under-stimulation, but sleepiness at least comes with hopes. Once you've closed your eyes and let the moment take you, there's something restorative in the waiting. Boredom has none of that. [...]

#### Chat Technical (`chat_btrees_long` — `589w`, 3/3 Encoder Sweep + Blind Judge `9 / 10 / 9`):
> When you stare at a latency graph for a storage engine, you are mostly looking at where your CPU cycles die in hardware trenches. The difference between a B-tree index and a Log-Structured Merge-tree often boils down to how aggressively each system tries to keep data in random-access memory versus how far it has to dig into spinning rust or expensive NVMe drives to answer a simple query. A B-tree is a multi-level hierarchy of fixed-size pages, usually four kilobytes or eight kilobytes, arranged in a tree structure where internal nodes hold just pointers and search keys. When a database walks down a B-tree to find a specific row, it performs a series of pointer chases. It reads a node from RAM, branches left or right based on the key, and reads the next node. Modern processors hate these jumps. If the path to the leaf is short, say five levels for a standard bookshelf index, the CPU stays warm. [...]

### Why Earlier Chat Samples Had Contrastive `"not X; it is Y"` Formulations (and How `v0.6.0`–`v0.7.0` Fixed Both Causes)

Testing `Step 89` against `Step 91 / 91b` revealed **two separate causes** of `"is not X; it is Y"` contrastive clichés:

1. **Prompt-level causes ("pink-elephant" priming + binary thesis framing):**
   - Explicitly writing *"Avoid balanced antithesis ('is not X; it is Y')"* in a system prompt primes that exact syntactic template straight into self-attention. In our Step 91b A/B test on stock `Qwen3.6-35B-A3B` (`long_lit_1`), simply **removing that negative instruction** cut antithesis hits in the opening from **`3 → 0`**.
   - Binary adversarial prompts (*"Why X Still Beats Y"*) also invite contrastive pivots (`"not because of X, but because of Y"`). Framing prompts around concrete mechanisms rather than binary debates eliminates most of them before token 1.
   - Using `auto_document_frame` (role-free document continuation) avoids Law 5 assistant-mode RLHF rhetoric altogether.
2. **Sampler-level cause (fixed in `grail-sampler v0.6.0` via `anti_antithesis=1.0`):**
   - Even with clean prompts, stock RLHF models still fire unprompted `"not merely X; it is Y"` / `"isn't X, it is Y"` pivots.
   - `v0.6.0` adds a lightweight, stateful **pre-Riemann clause-pivot guard** (`anti_antithesis=1.0`, enabled by default in `GrailConfig.goldilocks()`, `GrailConfig.stock_technical()`, and `GrailSCConfig.stock_technical()`): when a negation token (`not`, `never`, `isn't`, `doesn't`) opens a clause outside quotation marks, it gently damps RLHF antithesis hedges (`merely`, `just`, `simply`) and contrastive clause pivots (`; it`, `— rather`, `, instead`) right on the logits—staying completely silent on clean prose while cutting `ModB0` from `87.5% → 5.8%` when an unprompted antithesis pivot attempts to fire (Step 91) and further lowering `Desklib` (`8.1% → 6.7%`) and `stEcho` (`0.141 → 0.106`) in chat mode (Step 91b).
