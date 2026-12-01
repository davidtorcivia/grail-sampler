# The Eight Laws of Machine Tells

## 1. The Exit Veneer

**Most of RLHF's bias lives in the final layers. The first 90% of the network is nearly neutral; the exit is where the behavior is installed.**

Comparing representations of the same source text across matched model families reveals that internal activations remain close to the raw text distribution through roughly the first 90% of network depth; the stylistic redistribution introduced by RLHF concentrates almost entirely in the final layer or two. Across unrelated architectures and tasks, this terminal phase produces a 50- to 100-fold reduction in word probability mass on rare vocabulary, a reduction largely absent in standard document-continuation pretraining. If you scale down the final-layer component of RLHF's learned distribution shift, you can fool style-classifier probes and large-scale evaluators, but doing so breaks fluent English into multilingual fragments with Spanish, Italian, and Portuguese words leaking into plain English prose. This shows that the peak-sharpening effect of RLHF is coupled directly to language alignment at the exit.

![Cross-Family Final-Layer Tail Collapse and Clause-Start Surprisal Wave](../assets/layer_collapse_and_surprisal_wave.svg)

## 2. Specialist MoE Cliques

**Inside exit-layer Mixture-of-Experts blocks, one clique of experts fires heavily on AI prose, while an opposing clique fires heavily on published human books. Nudging the router biases toward either clique shifts style without changing trunk weights.**

Measuring expert activation rates in exit-layer Mixture-of-Experts blocks reveals sharp opposing factions across writing types: a small set of experts fires hundreds to over a thousand times more often on AI prose than on published books, while adjacent experts in the same layer fire dozens to hundreds of times more often on published books than on AI. The same factions appear across unrelated Mixture-of-Experts architectures, and a tiny router bias toward the book-preferring experts sharply cuts the repetitive cadence of AI prose without altering any trunk weights.

## 3. Autoregressive Self-Echo

**Autoregressive models repeat their own recent output, so their word choices echo back on themselves at high rates. Raising the temperature stochastically breaks their spelling, and leaves that echo in the bones.**

Because each new token is conditioned on all the text the model has just produced, the vocabulary, syntax, and phrasing of an AI generation reinforce themselves as it goes. Across a medium-range lookback window of a few dozen words, AI prose repeats content words and word stems (`layer`, `layers`, `layering`, for example) at roughly twice the rate of published human books. This self-echo is at once the strongest stylometric signature of machine prose and, used adversarially, a reliable way to detect it. Raising the global temperature parameter does not eliminate self-echo, though it may corrupt the spelling of individual words; the reinforcement loop at the phrase level is robust to sampling noise.

## 4. The `min_p` Truncation Barrier

**Uniform probability cutoffs chop off the rare-word tail of natural language and flatten surprisal across clauses; removing truncation globally breaks mid-word spelling and word boundaries.**

Published books reach for genuinely surprising, low-probability words roughly once every five or six tokens, and human technical essays reliably spike in surprise at the start of new clauses relative to mid-clause position. Standard probability truncation (`min_p`, `top_p`, and their variants) slices off almost the entire rare-word tail across every modern model family we evaluated, flattening surprisal nearly uniformly across every clause position. Disabling truncation globally restores the heavy tail but also admits misspelled rare tokens like `algoritm`, and glued-together artifacts such as `Thegarageis`, because a single global cutoff treats mid-word subword pieces and genuine word-start candidates identically.

## 5. First-Sentence Support Collapse

**Once chat-role conditioning has driven human-syntax probability to nearly zero within the first sentence, resampling can no longer recover any probability mass because it no longer exists in the distribution.**

Tracking how human a stock chat model sounds token by token shows it giving itself away inside the first sentence, generally within the first ten to twenty-five tokens, right when it paraphrases the user's prompt as a neat thesis statement. Even attempting to steer an untuned chat model directly with a detector across hundreds of candidate branches still does not produce prose that passes as human. Zeroing the assistant role-header tokens out of the KV cache after prefill does not rescue it either. Chat-role conditioning presses human-syntax probability so close to zero before generation starts that any positive multiplicative reweighting still lands at zero: zero times infinity equals zero, no matter how large the boosting factor.

## 6. Attention-Horizon Decay

**Prefilling suppresses AI cadence only until newly generated tokens overtake the prefix in attention recency; past that point, induction heads re-engage and self-echo resumes, despite the separation of style and factual heads.**

Stripping the chat template and prefilling the context window with a couple thousand words of published essays sharply lowers AI detector scores and lets the model write naturally for roughly the first fifty tokens. Past that mark, the model's own newly generated text outweighs the literary prefix in attention recency, pulling induction heads off the essay's rhythm and back onto the model's own self-echo, so detectors flip sharply to AI at that exact sentence boundary. Probing mid-network attention shows that style-cadence heads and factual-retrieval heads separate by more than a thousand-fold; style and knowledge live in distinct circuits.

## 7. Compilation vs. Thought Asymmetry

**Expanding pre-written bullets into prose creates machine-detectable AI signatures because every clause's destination is predetermined. Forward reasoning from raw facts produces writing indistinguishable from human.**

Models reliably trigger AI detectors when asked to expand pre-written summary bullets into prose, even with n-gram copy blockers active and verified pre-2020 human writing samples in context. When the same model reasons forward from raw facts and measurements instead of expanding pre-written bullets, its output shifts strongly into human territory. Expanding pre-written text puts the model into low-surprisal, high-compression territory where the exact destination of every clause is already fixed by the prompt.

## 8. Cold-Start Vacuum & 2026 Base Saturation

**Style heads need more than instructions; they need prior prose they have actually read. Base models trained on recent web text already carry the AI explainer template, so the failure shows up even with no RLHF and no chat framing.**

Style-adapted models that start cold, with no prior prose in context, still fail badly because the style-cadence attention heads have no existing text to attend to. Removing RLHF and chat templates no longer guarantees pre-2020 writing distributions either. Prompting a raw, untuned 2026 base model on a technical topic spontaneously produces modern AI blog-post scaffolding (*"In this blog post, we'll explore... Conclusion... FAQ Section"*). Synthetic web explainers from the last few years are already in the pretraining corpora, so stripping post-training alone is no longer enough to recover distributions that the untrained base itself has overwritten.
