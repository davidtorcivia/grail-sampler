# The Ten Laws of Machine Tells

## 1. The Exit Veneer

**Most of RLHF lives in the final layers. Through roughly the first 90% of a transformer's depth, internal representations stay close to the raw pretrained distribution; the polite assistant house style is painted on at the exit.**

Compare activations on the same text across matched base and post-trained models and the bulk of the network barely moves. Almost all of the stylistic redistribution concentrates in the final layer or two, where post-training crushes probability mass on rare vocabulary by fifty- to a hundred-fold across unrelated architectures. You might think you could just dial that exit shift down and get the raw base writer back. Try it and style probes do drop, right up until plain English fractures into stray Spanish, Italian, and Portuguese words. At the exit, peak sharpening and language alignment are braided into the same weights.

![Cross-Family Final-Layer Tail Collapse and Clause-Start Surprisal Wave](../assets/layer_collapse_and_surprisal_wave.svg)

## 2. Specialist MoE Cliques

**Inside exit-layer Mixture-of-Experts blocks, opposing cliques of experts specialize in AI prose versus published books. Nudging router biases toward the book clique shifts cadence without touching trunk weights.**

Measure expert firing rates near the output of a Mixture-of-Experts model and the layer splits into rival factions. A handful of experts fire hundreds to over a thousand times more often on AI output than on human books; neighboring experts in the exact same block fire dozens to hundreds of times more often on books than on AI. The same split shows up across unrelated MoE families, and a small static nudge to the router toward the book-preferring clique breaks up machine cadence while leaving every trunk weight untouched.

## 3. The Truncation Barrier

**Uniform probability cutoffs shave off the rare-word tail where human writers make unexpected turns; turning truncation off globally breaks mid-word spelling and word boundaries.**

Published writers reach for genuinely unlikely words roughly once every five or six tokens, especially right at the start of a new clause. Standard samplers (`top_p`, `top_k`, tight `min_p`) chop off that entire five-to-nine-nat tail, leaving an unnaturally smooth high-probability curve that classifiers spot immediately. Turning truncation off everywhere brings the tail back, yet also lets BPE assembly slip into mangled spellings like `algoritm` and glued words like `Thegarageis`. A single global threshold treats mid-word subword pieces the same as fresh word starts; you have to keep word boundaries unclipped while holding subword continuations tight.

## 4. Autoregressive Self-Echo

**An autoregressive model conditions every word on what it just wrote, locking its own stems, clause openers, and rhythms into a feedback loop that hardens with length. Raising global temperature scrambles spelling before it breaks the echo.**

Once a model opens a sentence with a favorite rhythm, a repeated stem (`layer`, `layers`, `layering`), or a neat `"not X; it is Y"` antithesis, attention reads that pattern right back out of its own prefix and raises the odds of doing it again. Over a lookback window of a few dozen words, AI prose repeats content words and stems at roughly twice the rate of published books, and the loop tightens the longer a piece runs. Cranking up global temperature adds surface noise and corrupts individual words, while leaving the phrase-level self-echo intact.

## 5. The Bimodal Surprisal Law

**Human prose is bimodal: crisp, predictable grammatical glue paired with sharp, unclipped leaps at clause turns. Raising global temperature smears both together into unimodal mud.**

If words like `the` and `and` are sampled as hot as `bicycle`, the sentence falls apart into mushy mid-entropy noise. Good writing keeps obligatory grammatical links cool and almost automatic, reserving high surprise for concrete nouns, verbs, and clause pivots where thought actually turns. Cooling predictable mid-clause glue while keeping clause boundaries warm restores the bimodal shape that flat temperature scaling destroys.

## 6. First-Sentence Support Collapse

**Chat models blow their cover in the first ten to twenty-five tokens by echoing the prompt back as a tidy thesis sentence. Once chat conditioning pushes natural openings near zero probability, no amount of resampling can bring them back.**

Real documents on the web open almost anywhere: a disclaimer, a date stamp, a mailing-list signature, a table of contents, a half-remembered movie scene, a rant about city zoning or Unix incompetence, a thousand odd side doors. Pieces that open with a neat paragraph restating the reader's prompt in abstract terms are rare, and therefore immediately recognizable. Chat-role conditioning drives human-syntax probability so close to zero before the first sentence finishes that steering across hundreds of candidate branches (or even zeroing assistant role-header tokens out of the KV cache after prefill) fails to recover it. Zero times infinity is still zero.

## 7. Attention-Horizon Decay

**Pasting published prose into the prompt suppresses machine cadence only until the model's own newly generated words overtake the prefix in recency; past roughly fifty tokens, induction heads latch back onto self-echo.**

Strip the chat template and prefill the context with a couple thousand words of classic essays, and for the first few sentences the model sounds remarkably human. Then its own freshly emitted tokens pile up at the near end of the window, outweighing the distant reference in attention recency and pulling copying heads back onto its own default rhythm. Detectors often flip sharply to AI right at that sentence boundary. Probing mid-network attention shows style-cadence heads and factual-retrieval heads separate by more than a thousand-fold; style and knowledge live in distinct circuits, and the style circuit has a short memory.

## 8. Compilation vs. Thought Asymmetry

**The further ahead you fix the structure of an answer, the easier it is for a detector to spot. Expanding pre-written bullets into prose reads as machine output; reasoning forward from raw facts reads as human.**

Summarizing a long essay down to bullet points barely trips a detector, because compression discards phrasing and keeps only conclusions. Expanding a bulleted outline back into full prose triggers detection heavily, even with copy blockers active and pre-2020 human prose in context. Pre-decided bullets fix every clause's destination before a single sentence is written, reducing the actual generation to low-surprisal connective glue between predetermined stops. Writing forward from raw facts leaves each sentence free to grow out of the one right before it.

## 9. Cold-Start Vacuum and Base Saturation

**Style-adapted models stumble on cold starts because style heads need prior text to attend to, not just instructions. Meanwhile, modern base models already carry the AI explainer template from synthetic web pretraining, so stripping RLHF no longer restores pre-2020 prose.**

Even a model fine-tuned cleanly on human writing can slip when asked to begin from zero prior context, because its style-cadence heads have no running text to read. Worse, dropping post-training and chat wrappers no longer buys you back the old internet. Prompt an untuned 2026 base model on a technical subject and it spontaneously lays down modern blog scaffolding (*"In this post, we'll explore... Conclusion... FAQ"*). Synthetic web explainers now saturate pretraining corpora; you cannot recover an earlier distribution by peeling off RLHF once the base itself has been overwritten.

## 10. The Proxy-RL Goodhart Law

**Training a model with reinforcement learning against AI detectors always backfires: the policy finds narrow, off-manifold quirks that fool every local classifier while looking blatantly artificial to any unseen detector. Detector-free preference training on real human prose versus the model's own default output strips out machine habits without leaving the human manifold.**

Any finite jury of detectors can be gamed, because their blind spots sit in tiny off-manifold pockets that RL discovers within dozens of steps. A policy trained against multiple detectors (even paired with a base-versus-instruct likelihood gate) will score near-perfect across every classifier in its reward loop while still reading as over 90% AI to an independent detector outside the loop. Remove detectors from training altogether: fine-tune from a clean base on genuine pre-2020 human writing across genres, then run direct preference optimization pairing those human passages against the base model's own default assistant completions on the exact same prompts. Suppressing the model's own assistant habits directly clears unseen detectors on the first pass, on both literary and technical prose.
