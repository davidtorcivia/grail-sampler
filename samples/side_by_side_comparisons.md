# Side-by-Side Unedited Prose Comparisons

Every pair below comes from the same unmodified open-weight model (`Qwen3.6-35B-A3B` or `Gemma-4-12B-it`) and prompt. Only the sampler changes. Detectors reported: `Mesmer-9B` P(Human) (**higher is better**), `Desklib`, `TMR`, and `ModernBERT` AI% (**lower is better**), plus blind cross-family ratings (1 to 10 Accuracy / Coherence / Naturalness).

---

## 1. Literary Essay: *The Uses of Boredom* (`Mesmer 98.8%` Human, Judge `9 / 9 / 9`)

| Sampler | Words | Mesmer P(Human) | Desklib AI% | TMR AI% | ModernBERT AI% | Stem Echo | Antithesis | Judge (Acc/Coh/Nat) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 325 | 0.0% | 100.0% | 98.7% | 98.9% | 0.217 | 2 | 9 / 10 / 8 |
| **`GRAIL-SC-SMC`** (`K=3, B=6`) | **328** | **98.8%** | **1.5%** | 88.6% | **5.1%** | **0.170** | **0** | **9 / 9 / 9** |

### Baseline (`min_p`)

> Boredom, often perceived as a negative state, can actually be a valuable tool in various aspects of life. In the workplace, it can serve as a catalyst for creativity and problem-solving. When employees are not overly stimulated or distracted, they may find themselves in a state of mind that allows for innovative thinking and the exploration of new ideas. This is because boredom can prompt individuals to seek out novel stimuli, leading them to experiment with different approaches or consider alternative solutions to challenges they face.

### `GRAIL-SC-SMC`

> Boredom isn't quite like sleepiness. If you start to nod off, you may still try to stay awake, if you've got somewhere you need to be, someone you need to see, or only just a hotel room to get to before you can fall into a well-deserved slumber.
>
> The emotional discomfort of boredom is more like how uncomfortable it is at a party of which you disapprove, for moral or cultural reasons. You want to leave, but can't. You're just sitting there, staring at the walls, and counting the annoying little flashes of light. Or – as Samuel Johnson once did – sitting in an uninteresting conversation. 'I was desperate for a quarrel', he wrote, 'but nobody chose to give me the pleasure.'
>
> Boredom gets mixed up with sleepiness, because both are states of under-stimulation, but sleepiness at least comes with hopes. Once you've closed your eyes and let the moment take you, there's something restorative in the waiting. Boredom has none of that.

---

## 2. Literary Essay: *The Uses of Boredom* (`GRAIL-SC`, `Mesmer 97.1%` Human, `Desklib 0.1%` AI)

| Sampler | Words | Mesmer P(Human) | Desklib AI% | Tail >5 nats | Stem Echo |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 304 | 0.2% | 99.98% | 0.0% | 0.185 |
| **`GRAIL-SC`** | **313** | **97.1%** | **0.1%** | **20.5%** | **0.173** |

### Baseline (`min_p`)

> But boredom is not a waste. It is a signal. When we are bored, our brain is looking for a different kind of stimulation and will seek out something more meaningful.
>
> Boredom is not the enemy of productivity. It is the soil in which it grows.

### `GRAIL-SC`

> We fear empty time because we think it wastes us, that standing still quietly is cowardly, a moral failing – if we are not busy than we are deficient.
>
> But boredom opens up the imagination.
>
> Boredom is the force that drives the filthy child to make mud pie. It's what pulls the teenager away from the noisy house and seduces her by the spotless milk glass of the pond.
>
> When children have a book in hand, we tell them to more with the book, paint a picture, make a toy. This is because we are discomfited by the creative potential that sits in apathy. When we are empty and dejected we are a lot more like literary characters.
>
> An empty mind is like petri dish. Into the empty space, pure thought will grow.

---

## 3. Science Prose: *Wild Yeast and Acid Balance in Hearth Bread* (`Mesmer 99.5%` Human, `33.7 tok/s`)

| Sampler | Speed | Words | Mesmer P(Human) | Desklib AI% | TMR AI% | ModernBERT AI% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 48.0 tok/s | 299 | 0.0% | 100.0% | 98.5% | 98.9% |
| **Cross-Frame `Fast-SC-SMC`** | **33.7 tok/s** | **307** | **99.5%** | **0.9%** | **2.7%** | **11.2%** |

### Baseline (`min_p`)

> Why? The answer is wild yeast.
>
> Wild yeast is the living organism that makes bread rise. It's also the source of the flavor and texture of hearth bread. Without wild yeast, a hearth bread would be a flat, dense cracker.
>
> But wild yeast is a fickle beast. It's sensitive to temperature and humidity. It's also sensitive to acid.
>
> Let's take a look at how acid impacts hearth bread.
>
> What is Wild Yeast?
>
> Wild yeast is a microorganism that lives in the air. It's also found on the surface of fruits and vegetables, and in the soil.

### Cross-Frame `Fast-SC-SMC`

> The problem lies mainly with wild yeast. Yeast, just like bacteria, varies from place to place. The species of yeast (and bacteria) vary from zone to zone, building to building, floor to floor, even within the same square foot. This being our fermenting medium, it offers a huge variance in speed and acidity at any given time in the mixing, fermentation, shaping and final bake of hearth bread (or any bread). Water is also a major factor for acid balance since it is never pure (think distilled vs filtered vs tap). In many parts of the country we are also handed a constant variable of seasonality with both microbially active spring water and environmental temperature influences.

---

## 4. Systems Engineering (Chat Mode): *B-Trees vs. LSM-Trees* (589 Words, 3/3 Encoder Sweep, Judge `9 / 9 / 9` & `9 / 10 / 9`)

| Sampler (Chat Mode) | Words | Desklib AI% | TMR AI% | ModernBERT AI% | Stem Echo | Antithesis | Judge (Acc/Coh/Nat) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 768 | 95.0% | 6.6% | 98.8% | 0.201 | 1 | — |
| **`GRAIL-SC`** (Anchor-Refreshed) | **589** | **4.1%** | **1.8%** | **1.7%** | **0.124** | **0** | **9 / 9 / 9** |
| **`GRAIL-SC-SMC`** (`K=3, B=6`) | **589** | **2.4%** | **1.5%** | **2.2%** | **0.137** | **0** | **9 / 10 / 9** |

### Baseline (`min_p`)

> The enduring dominance of B-trees in read-heavy, low-latency transactional systems is not merely a relic of legacy architecture but a testament to the profound physical advantages of in-place updates and predictable memory access patterns. While Log-Structured Merge Trees (LSM-trees) have revolutionized write-throughput for massive-scale storage engines by amortizing random writes into sequential appends, they introduce a suite of structural penalties that become glaring liabilities when the workload shifts toward frequent, concurrent point lookups.

### `GRAIL-SC` (Judge `9 / 9 / 9`)

> When you query a database, the hardware does not care about your algebra. It cares about electrons moving through transistors and magnetic flux switching in platters or charge traps in silicon. To understand why traditional B-trees often beat Log-Structured Merge-trees, specifically for point lookups, you have to look past SQL execution plans and watch how the CPU bus, memory hierarchy, and storage controller tick. A B-tree is a balanced tree where every node lives on disk or RAM, usually in eight-kilobyte or sixteen-kilobyte pages. When you search for a specific key, the engine walks the root down to a leaf. On a hard drive, this is catastrophic. A modern spindle takes nine milliseconds to move a read/write head and wait for rotation. If your index is deep, you might spawn twelve separate mechanical seeks. That is nearly a hundred milliseconds of pure stall time. The CPU sits idle. You are bounded by the physical limitation of aluminum spinning in a vacuum. Even on solid-state drives, physical NAND cells are not scattered randomly for every random seek in a way that helps speed. While flash has no mechanical parts, the controller still has to manage wear leveling and garbage collection, and raw random IOPS have a soft ceiling usually around one hundred thousand for enterprise SAS or NVMe drives.
>
> Now look at how the operating system helps this walking process. Linux keeps a page cache in kernel memory. If you query the same B-tree leaf page twice, the second hit comes from RAM, almost instantly. But if your working set fits in RAM, index size becomes irrelevant; it is just memory copies. The B-tree node pointers are tight. You load a page, compare keys, follow a physical address offset, and load the next page. The CPU prefetcher guesses the linear scan if the tree is dense and sorts well. It works because the data is localized. The bytes you need are physically next to the bytes you just looked at. This spatial locality is cheap.

### `GRAIL-SC-SMC` (Judge `9 / 10 / 9`)

> When you stare at a latency graph for a storage engine, you are mostly looking at where your CPU cycles die in hardware trenches. The difference between a B-tree index and a Log-Structured Merge-tree often boils down to how aggressively each system tries to keep data in random-access memory versus how far it has to dig into spinning rust or expensive NVMe drives to answer a simple query. A B-tree is a multi-level hierarchy of fixed-size pages, usually four kilobytes or eight kilobytes, arranged in a tree structure where internal nodes hold just pointers and search keys. When a database walks down a B-tree to find a specific row, it performs a series of pointer chases. It reads a node from RAM, branches left or right based on the key, and reads the next node. Modern processors hate these jumps. If the path to the leaf is short, say five levels for a standard bookshelf index, the CPU stays warm.

---

## 5. Technical Exposition: *Why Subword Samplers Break Spelling* (`Mesmer 81.7%` Human)

| Sampler | Words | Mesmer P(Human) | Desklib AI% | Tail >5 nats | Stem Echo |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 269 | 0.0% | 99.99% | 0.0% | 0.440 |
| **`GRAIL-SC`** | **368** | **81.7%** | **11.4%** | **12.5%** | **0.295** |

### Baseline (`min_p`)

> Imagine you're writing an essay and you type "the", then you decide to use a subword tokenizer like GPT-2's. The sentence is now represented as three tokens: ["the", " ", "t", "h", "e"]. Now, if you type "there", it's five tokens: ["the", " ", "t", "h", "e", "r", "e"]. But here's the problem: if you use a nucleus sampler with a top_p of 0.9, it might cut off the "r" and "e" tokens because they're less likely. So, you end up with "the" instead of "there". This is because the sampler doesn't understand that "there" is a word and "the" is a word, it just sees tokens.

### `GRAIL-SC`

> This poles-apart pair represent nothing alike. From a probability distribution perspective, a creative word choice re-distributes mass from low-likelihood words to a few promising candidates. A partially spelled word, on the other hand, is by definition strongly confident about where it wants to go.
>
> If you apply a flat cutoff to the second half of a partially spelled word, you frequently block the path to its final destination, producing noticeably gibberish completions.

---

## 6. Cross-Family Chat Prose (`Gemma-4-12B-it`): *The Sound of an Empty Parking Garage* (Judge `10 / 9 / 9`, `7W–1L` A/B)

| Sampler (`Gemma-4-12B-it`, Chat Mode) | Speed | Words | Desklib AI% | TMR AI% | ModernBERT AI% | Stem Echo | Blind `Qwen3.6` Judge |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 42.9 tok/s | 291 | 100.0% | 98.5% | 98.7% | 0.192 | 10 / 9 / 9 |
| **In-Turn `GRAIL-SC + Fork`** | **28.2 tok/s** | **307** | **77.2%** | **89.6%** | **38.4%** | **0.094** | **10 / 9 / 9** |

### Baseline (`min_p`)

> ## The Architecture of Solitude: A Study of the Nocturnal Parking Garage
>
> There is a specific category of liminality that exists only in the transition between utility and abandonment. It is the architecture of the "in-between"—the spaces designed for movement that are currently devoid of it. The parking garage at night is perhaps the most profound manifestation of this state. Stripped of the frantic commerce of the day, it transforms from a utilitarian vessel of transit into a cathedral of industrial solitude, defined by a peculiar geometry of light, acoustics, and an almost heavy, tactile stillness.

### In-Turn `GRAIL-SC + Fork`

> The low hum of the building exists just before you step inside, a dull vibration in the concrete and steel that feels like a held breath. Once the heavy door swings shut, the noise of the street—the hiss of tires on wet asphalt and the distant, rhythmic thrum of the highway—snaps into a different category. It stops being city noise and becomes a hollow resonance. In here, the air is thick and still, carrying a damp weight that smells of old rubber and old oil. Every drop of water from a leaky roof pipe hits the concrete with a flat, dry thud, the sound traveling across the wide bays...

---

## 7. Cross-Family Essay (`Gemma-4-12B-it`): *What Paper Road Atlases Taught You About Distance* (Judge `10 / 10 / 9`)

| Sampler (`Gemma-4-12B-it`, Chat Mode) | Speed | Words | Desklib AI% | TMR AI% | ModernBERT AI% | Stem Echo | Blind `Qwen3.6` Judge |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `min_p` (`T=0.8, min_p=0.05`) | 43.5 tok/s | 284 | 99.9% | 97.6% | 98.6% | 0.174 | 10 / 10 / 9 |
| **In-Turn `GRAIL-SC + Fork`** | **29.4 tok/s** | **316** | **71.4%** | **74.8%** | 97.1% | **0.102** | **10 / 10 / 9** |

### Baseline (`min_p`)

> The transition from the paper road map to the turn-by-turn GPS represents more than a technological leap in navigation; it marks a fundamental shift in human cognition. It is a move from "spatial literacy"—the ability to conceptualize the world as a cohesive, proportional whole—to "point-to-point" navigation, where the world is reduced to a series of immediate instructions. In moving from paper to pixels, we have gained unparalleled precision but lost a profound sense of geographical orientation.

### In-Turn `GRAIL-SC + Fork`

> To hold a large paper road map is to hold a giant, flat rumor of the world. When your thumb grazes the thick, matte page, you aren't just looking at a road; you are looking at the whole country at once. You see the way a river snakes through a valley for fifty miles, curving until it ducks behind a mountain range that turns gray and faded on the print. There was a physical intimacy in that kind of geography. To move your finger across a map was to perform a manual piece of surveying. You had to squint at tiny black lines to see if a town sat on a river or a main artery...
