"""Zero-dependency shared configs, lexicons, and metrics for GRAIL & GRAIL-SC.

Imported by both PyTorch (`torch_processor.py`) and Apple Silicon MLX (`mlx_grail.py`,
`mlx_grail_sc.py`) so configs and presets are 100% interchangeable across backends and
neither backend requires the other to be installed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

FUNC_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it",
    "its", "he", "she", "they", "we", "you", "i", "his", "her", "their", "our", "my", "your", "not",
    "no", "nor", "so", "if", "then", "than", "when", "while", "where", "which", "who", "whom", "whose",
    "what", "into", "onto", "over", "under", "up", "down", "out", "off", "about", "after", "before",
    "between", "through", "during", "without", "within", "against", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "must", "can", "all", "some", "any",
    "each", "every", "one", "two", "more", "most", "other", "such", "only", "own", "same", "just",
})

DISCOURSE_CLICHE_STARTERS = frozenset({
    "however", "furthermore", "moreover", "additionally", "ultimately", "interestingly",
    "notably", "crucially", "importantly", "consequently", "nevertheless", "nonetheless",
    "overall", "indeed", "meanwhile", "similarly", "conversely", "specifically", "essentially",
    "fundamentally", "significantly", "remarkably", "undoubtedly", "finally",
})

LATINATE_NOM_RE = re.compile(
    r"^[a-z]{5,}(?:tion|sion|ment|ity|ance|ence|ization|izing|ism|ality|ational|ological)$"
)

RLHF_BLOAT_WORDS = frozenset({
    "fundamental", "fundamentally", "structural", "structurally", "operational",
    "manifestation", "manifests", "manifesting", "paradigm", "oscillation", "oscillating",
    "sophisticated", "underlying", "architectural", "consequently", "furthermore",
    "moreover", "ultimately", "crucially", "notably", "additionally", "conversely",
    "perpetually", "specifically", "essentially", "inevitably", "necessity",
    "landscape", "interplay", "phenomenon", "framework", "comprehensive", "nuanced",
    "intricate", "rigidity", "trajectory", "delve", "delving", "tapestry", "testament",
    "multifaceted", "synergy", "holistic", "leverage", "leveraging", "pivotal",
    "paramount", "myriad", "realm", "seamlessly", "meticulously", "transformative",
    "profound", "profoundly", "undeniably", "unwavering",
})

# Stateful finite-state guard against RLHF contrastive antithesis ("is not merely X; it is Y", "no X, only Y")
NEGATION_TRIGGERS = frozenset({
    "not", "no", "never", "neither", "nor", "nothing", "nowhere", "hardly",
    "isn't", "aren't", "wasn't", "weren't", "doesn't", "don't", "didn't",
    "can't", "cannot", "won't", "wouldn't", "shouldn't", "couldn't", "n't",
})
ANTITHESIS_HEDGE_WORDS = frozenset({"merely", "simply", "just", "only"})
ANTITHESIS_SEMI_PIVOTS = frozenset({
    "it", "it's", "they", "they're", "that", "that's", "this", "there",
    "rather", "instead", "only", "merely", "just", "but",
})
ANTITHESIS_COMMA_PIVOTS = frozenset({"but", "rather", "instead", "only", "it", "it's", "they"})

ANTITHESIS_RE = re.compile(
    r"(?:\b(?:is|are|was|were|do|does|did)\s+not\s+[^.!?\n]{2,50}[;,—–:]\s*(?:it|they|that|rather|instead|but)\b|"
    r"\b(?:isn['’]t|aren['’]t|doesn['’]t|don['’]t|didn['’]t|wasn['’]t|weren['’]t)\s+[^.!?\n]{2,50}[;,—–]\s*(?:it|they|that|rather|instead)\b|"
    r"\bnot\s+(?:merely|simply|just|only|by|because|about|through)\s+[^.!?\n]{2,45}[,;—–]\s*(?:but|it|they|rather|instead)\b|"
    r"\b(?:there\s+(?:is|are|was|were)\s+)?no\s+[^.!?\n]{2,35},\s*only\b)",
    re.I,
)

# Reasoning and chat-role control tokens that must never leak into raw-document or cross-frame prose
REASONING_CONTROL_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<thought>",
    "</thought>",
    "<|thought|>",
    "<thought|>",
    "<|im_start|>",
    "<|turn>",
    "<turn|>",
    "<start_of_turn>",
)

# Web-blog, figure-caption, and meta-prompt leakage patterns observed on stock instruct raw-doc runs
WEB_ARTIFACT_RE = re.compile(
    r"(?:"
    r"\bin the (?:above|following|below)\s+(?:animation|illustration|diagram|figure|table|chart|graph|code|example)\b|"
    r"\bwrite this\s+(?:abstract|essay|paragraph|summary|article)\s+as\s+a\b|"
    r"\brewrite the above\b|\bexplain this article\b|\blike video script\b|"
    r"\b(?:key\s+(?:insight|quote|takeaway)|the important takeaway)\s*[:\"]|"
    r"\bwhat\s+[A-Z][\w\s-]{2,40}\s+looks like\b|"
    r"\bconclusion\s*!|"
    r"^\s*(?:\d+\s+the\s+problem\s*:|\*\*)|"
    r"\bclick here\b|\bsubscribe to\b|\bcomment below\b|"
    r"\bmore\s*[›»]|\[\]\]|\bin previous articles\b|\bdiscussed in a talk\b|\bedited by\s+[A-Z]|"
    r"\bpublished on\s+[A-Z][a-z]+\s+\d|\blast updated on\s+[A-Z][a-z]+\s+\d|\bthe preceding post\b"
    r")",
    re.I,
)

# Academic-abstract, textbook-explainer, and generic AI opening clichés penalized inside opening forks
ABSTRACT_OPENER_RE = re.compile(
    r"(?:"
    r"^\s*(?:this\s+(?:paper|study|tutorial|article|guide|essay)\s+(?:reveals|unpacks|examines|explores|investigates|presents|discusses|formalizes)|"
    r"we\s+(?:provide\s+analytic|formalize\s+this|propose|present|investigate|analyze)\b|"
    r"in\s+this\s+(?:paper|article|essay|guide|tutorial)\b|"
    r"people\s+(?:often|frequently)\s+(?:maintain|think|assume|believe)\b|"
    r"(?:the|a)\s+(?:scent|aroma|sound)\s+that\s+wafts\b|"
    r"in\s+(?:a|the)\s+(?:bustling|modern|contemporary|fast-paced)\s+(?:city|world|era|digital)\b|"
    r"have\s+been\s+a\s+popular\s+mode\s+of\b)"
    r")",
    re.I,
)

DUAL_NEG_TEXTBOOK_SYSTEM = (
    "You are a helpful AI assistant. Write a formal, comprehensive textbook overview "
    "or encyclopedia summary with balanced transitions, structured definitions, and neutral tone."
)


def antithesis_count(text: str) -> int:
    """Count balanced contrastive antithesis clichés ('is not X; it is Y', 'not by X, but by Y', 'no X, only Y')."""
    return len(ANTITHESIS_RE.findall(text))


# Compact grammatical sentence-opener taxonomy for zero-cost syntactic-template anti-echo
OPENER_CLASSES: dict[int, frozenset[str]] = {
    1: frozenset({"the", "a", "an", "this", "that", "these", "those", "such", "each", "every"}),
    2: frozenset({"it", "its", "they", "their", "we", "our", "you", "your", "i", "he", "she", "one", "there"}),
    3: frozenset({"when", "while", "although", "though", "because", "since", "if", "unless", "whereas", "before", "after", "once", "until"}),
    4: frozenset({"in", "on", "at", "for", "with", "by", "from", "as", "to", "through", "during", "under", "over", "between", "without", "within", "across"}),
    5: frozenset({"however", "yet", "still", "even", "often", "usually", "always", "never", "sometimes", "here", "now", "then", "thus", "hence", "instead", "rather", "meanwhile", "furthermore", "moreover", "ultimately"}),
}
OPENER_WORD_TO_CLASS: dict[str, int] = {
    w: cls_id for cls_id, words in OPENER_CLASSES.items() for w in words
}


def surprisal_psd_metrics(surprisals: list[float]) -> dict[str, float]:
    """Compute temporal rhythm metrics (std, lag-1/2/4 autocorrelation, high/low spectral ratio) of token surprisals."""
    n = len(surprisals)
    if n < 16:
        return {"mean": 0.0, "std": 0.0, "acf1": 0.0, "acf2": 0.0, "acf4": 0.0, "low_high_ratio": 0.0}
    mean = sum(surprisals) / n
    centered = [x - mean for x in surprisals]
    var = sum(x * x for x in centered) / n
    if var < 1e-12:
        return {"mean": round(mean, 4), "std": 0.0, "acf1": 0.0, "acf2": 0.0, "acf4": 0.0, "low_high_ratio": 0.0}

    def _acf(lag: int) -> float:
        if lag >= n:
            return 0.0
        cov = sum(centered[i] * centered[i + lag] for i in range(n - lag)) / n
        return cov / var

    # Pure-Python low-frequency vs high-frequency DFT power ratio (zero numpy dependency)
    import math as _math
    half = n // 2
    low_cut = max(2, half // 4)
    low_p = 0.0
    high_p = 0.0
    for k in range(1, half + 1):
        ang = 2.0 * _math.pi * k / n
        re_s = 0.0
        im_s = 0.0
        for t, val in enumerate(centered):
            a = ang * t
            re_s += val * _math.cos(a)
            im_s -= val * _math.sin(a)
        pwr = (re_s * re_s + im_s * im_s) / n
        if k <= low_cut:
            low_p += pwr
        else:
            high_p += pwr
    low_avg = low_p / max(low_cut, 1)
    high_avg = high_p / max(half - low_cut, 1)
    return {
        "mean": round(mean, 4),
        "std": round(_math.sqrt(var), 4),
        "acf1": round(_acf(1), 4),
        "acf2": round(_acf(2), 4),
        "acf4": round(_acf(4), 4),
        "low_high_ratio": round(low_avg / max(high_avg, 1e-9), 4),
    }

PROMPT_META_WORDS = frozenset({
    "write", "long", "deeply", "observed", "literary", "essay", "technical", "words",
    "titled", "concrete", "details", "natural", "voice", "paragraphs", "explain", "tone",
    "style", "avoid", "cliches", "clear", "prose", "around", "about", "using", "include",
    "informed", "analytical", "bullet", "lists", "markdown", "headings", "short", "article",
})

# Opening web/blog byline & metadata tokens suppressed on steps 0..4 when anti_byline_opener=True
BYLINE_META_WORDS = frozenset({
    "by", "posted", "published", "updated", "originally", "author", "date",
    "filed", "tags", "category", "categories", "share", "tweet", "comments",
    "subscribe", "newsletter", "permalink", "bookmark", "archive", "copyright",
    "abstract", "keywords", "introduction", "table", "contents",
    "answers", "answer", "replies", "reply", "views", "votes", "print", "email",
})
BYLINE_META_PUNCT = frozenset({"|", "##", "###", "####", "---", "===", "***"})

DEFAULT_NEG_RLHF_SYSTEM = (
    "You are a helpful, polished, formal AI assistant. Write a comprehensive, well-structured, "
    "balanced, accessible textbook overview with clear topic sentences, smooth academic transitions, "
    "and clear takeaways.\n"
    "Example of the exact tone to emulate: 'Furthermore, this phenomenon represents a fundamental "
    "paradigm shift. Crucially, examining these two well-known components reveals significant "
    "implications across the broader landscape. Ultimately, these insights highlight the importance "
    "of a balanced and thoughtful framework.'"
)


def self_echo_score(text: str) -> float:
    """Fraction of content words (>=5 chars) repeated within a lagged 10..60-word window."""
    ws = re.findall(r"[a-z]+", text.lower())
    if len(ws) < 40:
        return 0.0
    content = [w for w in ws if len(w) >= 5 and w not in FUNC_WORDS]
    if len(content) < 16:
        return 0.0
    hits = sum(1 for i in range(12, len(content)) if content[i] in content[max(0, i - 60) : i - 10])
    return round(hits / max(len(content) - 12, 1), 4)


def stem_echo_score(text: str) -> float:
    """Fraction of 5-char morphological stems repeated within a lagged 4..60-word window."""
    ws = re.findall(r"[a-z]+", text.lower())
    stems = [w[:5] for w in ws if len(w) >= 5 and w not in FUNC_WORDS]
    if len(stems) < 10:
        return 0.0
    hits = sum(1 for i in range(6, len(stems)) if stems[i] in stems[max(0, i - 60) : i - 4])
    return round(hits / max(len(stems) - 6, 1), 4)


def auto_document_frame(user_prompt: str, title_hint: str = "", style: str = "essay") -> str:
    """Project a chat instruction into a role-free document header (bypasses chat-role collapse)."""
    brief = re.sub(
        r"^(?:write|compose|draft|explain)\s+(?:a|an)?\s*(?:long|short|deeply observed|deeply informed|technical|literary)?\s*"
        r"(?:essay|article|piece|note)s?\s*(?:of\s+~?\d+\s+words\s*|\(~?\d[\d,]*\s+words\)\s*)?(?:titled\s+['\"][^'\"]+['\"]\s*)?"
        r"(?:about|on|explaining|continuing naturally from:?)?\s*",
        "",
        user_prompt.strip(),
        flags=re.I,
    ).strip()
    brief = re.sub(r"\s*Write in natural,?\s+analytical prose.*$", "", brief, flags=re.I).strip()
    title = title_hint.strip()
    if not title:
        m = re.search(r"['\"]([^'\"]{3,80})['\"]", user_prompt)
        title = m.group(1) if m else "Essay"
    if style == "notes":
        if brief and brief.lower() != title.lower():
            return f"# {title}\n\nWorking notes: {brief}\n\n---\n\n"
        return f"# {title}\n\n"
    if style == "editorial":
        # Clean print-magazine / journal title frame (zero chat-role tokens, zero parenthetical prompt leaks)
        return f"{title}\n\n"
    if brief and brief.lower() != title.lower():
        return f"Editorial Notes: {brief}\n\n---\n\n{title}\n\n"
    return f"{title}\n\n"


def build_cross_frame_prompts(
    tokenizer,
    user_prompt: str,
    title_hint: str = "",
    opener: str = "",
    neg_style: str = "chat",
) -> tuple[str, list[int], list[int]]:
    """Build positive document-continuation and negative chat-assistant token IDs for Cross-Frame GRAIL-SC.

    Running `log P(x | doc_continuation) - alpha * log P(x | chat_assistant)` subtracts the model's
    exact multi-layer RLHF assistant distribution for the same topic in pure logit space.
    Set `neg_style="chat_textbook"` to subtract both assistant voice and textbook/encyclopedia flatness.
    Returns `(pos_doc_str, pos_ids, neg_chat_ids)`.
    """
    pos_str = auto_document_frame(user_prompt, title_hint=title_hint, style="editorial")
    if opener.strip():
        pos_str = f"{pos_str}{opener.strip()}"
    pos_ids = list(tokenizer.encode(pos_str, add_special_tokens=False))
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_id, int) and bos_id >= 0 and (not pos_ids or pos_ids[0] != bos_id):
        pos_ids = [bos_id] + pos_ids
    if neg_style == "chat_textbook":
        msgs = [
            {"role": "system", "content": DUAL_NEG_TEXTBOOK_SYSTEM},
            {"role": "user", "content": user_prompt},
        ]
    else:
        msgs = [{"role": "user", "content": user_prompt}]
    neg_str = ""
    if hasattr(tokenizer, "apply_chat_template"):
        def _try_render(m: list[dict[str, str]]) -> str:
            try:
                return tokenizer.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                try:
                    return tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                except Exception:
                    return ""
            except Exception:
                return ""

        neg_str = _try_render(msgs)
        if not neg_str and len(msgs) > 1 and msgs[0].get("role") == "system":
            merged = [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}]
            neg_str = _try_render(merged)
    if not neg_str:
        neg_str = f"User: {user_prompt}\nAssistant:\n"
    neg_ids = list(tokenizer.encode(neg_str, add_special_tokens=False))
    return pos_str, pos_ids, neg_ids


def build_inturn_contrast_prompts(
    tokenizer,
    user_prompt: str,
    title_hint: str = "",
    prefill: str = "",
) -> tuple[list[int], list[int]]:
    """Build in-turn positive/negative chat prompts for strictly chat-turn models (e.g., Gemma-4-12B-it).

    Keeps both streams inside the model's native turn template while contrasting a direct,
    plainspoken voice (+ optional assistant-turn opening prefill) against a formal textbook/RLHF
    assistant prior. Returns `(pos_ids, neg_ids)`.
    """
    def _render(msgs: list[dict[str, str]]) -> str:
        if hasattr(tokenizer, "apply_chat_template"):
            def _try(m: list[dict[str, str]]) -> str:
                try:
                    return tokenizer.apply_chat_template(
                        m, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    try:
                        return tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                    except Exception:
                        return ""
                except Exception:
                    return ""

            rendered = _try(msgs)
            if rendered:
                return rendered
            if len(msgs) > 1 and msgs[0].get("role") == "system":
                merged = [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}]
                rendered = _try(merged)
                if rendered:
                    return rendered
        return f"User: {msgs[-1]['content']}\nAssistant:\n"

    pos_user = (
        f"{user_prompt.strip()}\n"
        "Write in plainspoken, concrete continuous prose with specific details and everyday verbs. "
        "No headings, bullet points, or generic summaries."
    )
    pos_str = _render([{"role": "user", "content": pos_user}])
    if prefill.strip():
        pos_str = f"{pos_str}{prefill.strip()}"
    elif title_hint.strip():
        pos_str = f"{pos_str}{title_hint.strip()}\n\n"

    neg_msgs = [
        {"role": "system", "content": DUAL_NEG_TEXTBOOK_SYSTEM},
        {"role": "user", "content": user_prompt.strip()},
    ]
    neg_str = _render(neg_msgs)
    if prefill.strip():
        neg_str = f"{neg_str}{prefill.strip()}"
    elif title_hint.strip():
        neg_str = f"{neg_str}{title_hint.strip()}\n\n"

    return (
        list(tokenizer.encode(pos_str, add_special_tokens=False)),
        list(tokenizer.encode(neg_str, add_special_tokens=False)),
    )


def extract_prompt_stems(text: str) -> set[str]:
    return {
        w[:5] for w in re.findall(r"[a-zA-Z]+", text.lower())
        if len(w) >= 5 and w not in FUNC_WORDS and w not in PROMPT_META_WORDS
    }


def _build_gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DECODER = _build_gpt2_byte_decoder()


def decode_vocab_piece(piece: str, is_byte_bpe: bool) -> tuple[str, bool]:
    """Decode GPT-2/Qwen/Llama byte-level BPE or SentencePiece vocab entries into UTF-8 + non-Latin flag."""
    if is_byte_bpe and piece and all(c in _GPT2_BYTE_DECODER for c in piece):
        raw_b = bytes(_GPT2_BYTE_DECODER[c] for c in piece)
        try:
            txt = raw_b.decode("utf-8")
            is_nl = any((0x0590 <= ord(c) <= 0x1FFF) or (0x2E80 <= ord(c) <= 0xD7FF) for c in txt)
            return txt, is_nl
        except UnicodeDecodeError:
            txt = raw_b.decode("utf-8", errors="ignore")
            is_nl = any((0x0590 <= ord(c) <= 0x1FFF) or (0x2E80 <= ord(c) <= 0xD7FF) for c in txt) or any(
                (0xD0 <= b <= 0xDF) or (0xE3 <= b <= 0xEF) for b in raw_b
            )
            return txt, is_nl
    txt = piece.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n")
    is_nl = any((0x0590 <= ord(c) <= 0x1FFF) or (0x2E80 <= ord(c) <= 0xD7FF) for c in txt)
    return txt, is_nl


@dataclass
class GrailConfig:
    """Unified single-stream GRAIL configuration shared by PyTorch and MLX backends."""

    kl_budget: float = 0.30
    subword_min_p: float = 0.02
    subword_temp: float = 0.72
    use_subword_split: bool = True
    use_stem_anti_echo: bool = True
    protect_prompt_stems: bool = False
    clause_phase_split: bool = False
    semantic_velocity: bool = False
    hypotactic_cadence: bool = False
    flat_temp_boost: float = 0.0        # Smooth flat-basin lift when s_bar < 2.15 (subword-split protected)
    hot_temp_cool: float = 0.0          # Smooth upper-ceiling cool when s_bar > 2.68 (two-sided Goldilocks band)
    anti_nominalization: float = 0.0    # Spectral filter suppressing non-prompt Latinate bloat on word-starts
    anti_antithesis: float = 0.0        # Stateful clause-pivot guard against 'not X; it is Y' / 'not X, but Y' clichés
    anti_syntax_echo: float = 0.0       # Sentence-opener grammatical class anti-echo over a 5-sentence window
    surprisal_wave: float = 0.0         # Clause-phase surprisal wave modulation (+explore at pivots, cool mid-clause)
    bimodal_spine_cool: float = 0.0     # Entropy- & clause-gated bimodal spine cooler (cool low-H mid-clause glue, keep pivots warm; anti-mud)
    tail_floor_nats: float = 0.0        # Human tail floor (e.g. 9.5 nats -> p >= 7.5e-5 * p_max); prunes BPE gibberish, keeps 5-9n tail unclipped
    use_cliff_flip: bool = True
    use_phave_xtc: bool = True
    use_cliff_xtc: bool = True          # Unified toggle used by MLX (synced with cliff_flip/phave_xtc below)
    adaptive_cliff_xtc: bool = False    # Set True for unaligned/high-tail models (r5 >= 15%)
    use_emdash_cooldown: bool = True
    use_cadence: bool = True
    use_thermostat: bool = True
    emdash_cooldown_steps: int = 60
    colon_semi_cooldown_steps: int = 0  # Cooldown damping excessive ':' / ';' (2.3x higher in AI losses)
    min_para_words: int = 0
    min_tokens_before_eos: int = 0      # Suppress EOS while total_steps < min_tokens_before_eos (prevents 19-68w early stops)
    anti_byline_opener: bool = False    # Suppress web/blog byline metadata tokens ('By', 'Posted', '|', '##') on steps 0..4
    allow_poetry: bool = False
    seed: int = 42
    # MLX Basin-Fork lookahead settings (ignored by single-step HuggingFace LogitsProcessor)
    use_basin_fork: bool = True
    max_fork_surp: float = 3.55
    s1_branches: int = 4
    s1_tokens: int = 56
    p_branches: int = 3
    p_tokens: int = 24
    max_p_forks: int = 6

    def __post_init__(self) -> None:
        if not self.use_cliff_xtc:
            self.use_cliff_flip = False
            self.use_phave_xtc = False
        elif (not self.use_cliff_flip) and (not self.use_phave_xtc):
            self.use_cliff_xtc = False

    @classmethod
    def goldilocks(cls) -> GrailConfig:
        """Two-sided Goldilocks preset validated across long-horizon technical & literary prose."""
        return cls(
            kl_budget=0.24,
            adaptive_cliff_xtc=True,
            clause_phase_split=True,
            semantic_velocity=True,
            hypotactic_cadence=False,
            flat_temp_boost=0.20,
            hot_temp_cool=0.12,
            anti_antithesis=1.0,
            anti_syntax_echo=0.6,
            tail_floor_nats=9.5,
            colon_semi_cooldown_steps=28,
            max_fork_surp=2.80,
        )

    @classmethod
    def minimal_goldilocks(cls) -> GrailConfig:
        """Zero-XTC low-intervention preset for already-expressive base or prose-tuned models."""
        return cls(
            kl_budget=0.16,
            use_cliff_flip=False,
            use_phave_xtc=False,
            use_cliff_xtc=False,
            flat_temp_boost=0.26,
            hot_temp_cool=0.12,
            tail_floor_nats=9.5,
            max_fork_surp=2.85,
        )

    @classmethod
    def stock_technical(cls) -> GrailConfig:
        """Single-stream preset for stock RLHF chat models on long technical prose."""
        return cls(
            kl_budget=0.28,
            adaptive_cliff_xtc=True,
            clause_phase_split=True,
            semantic_velocity=True,
            flat_temp_boost=0.18,
            hot_temp_cool=0.12,
            anti_nominalization=0.50,
            anti_antithesis=1.0,
            anti_syntax_echo=0.6,
            tail_floor_nats=9.5,
            colon_semi_cooldown_steps=28,
            min_para_words=40,
            anti_byline_opener=True,
            max_fork_surp=3.10,
        )

    @classmethod
    def bimodal(cls) -> GrailConfig:
        """Bimodal surprisal-shape preset: crisp low-p50 grammatical spine + unclipped clause-pivot bursts."""
        return cls(
            kl_budget=0.16,
            use_cliff_flip=False,
            use_phave_xtc=False,
            use_cliff_xtc=False,
            clause_phase_split=True,
            flat_temp_boost=0.0,
            hot_temp_cool=0.12,
            bimodal_spine_cool=1.0,
            anti_antithesis=1.0,
            anti_syntax_echo=0.5,
            tail_floor_nats=9.5,
            colon_semi_cooldown_steps=28,
            max_fork_surp=3.00,
        )


def bimodal_mud_boost(surp_win: list[float]) -> float:
    """Return 1.0 when rolling surprisal shows unimodal mud (p50 > 1.85 or cv < 0.94), else 0.0."""
    n = len(surp_win)
    if n < 16:
        return 0.0
    mu = sum(surp_win) / n
    var = sum((x - mu) ** 2 for x in surp_win) / n
    cv = math.sqrt(var) / max(mu, 1e-6)
    p50 = sorted(surp_win)[n // 2]
    return 1.0 if (p50 > 1.85 or cv < 0.94) else 0.0


def bimodal_spine_temp(
    eff_temp: float,
    strength: float,
    pred_entropy: float,
    at_clause_pivot: bool,
    surp_win: list[float],
) -> float:
    """Entropy- and clause-gated bimodal temperature schedule (anti-mud).

    Cools low-entropy mid-clause grammatical glue so median surprisal (`p50`) stays crisp while
    keeping clause pivots and high-entropy content branches warm and untruncated (`cv >= 0.95`).
    """
    if strength <= 0.0:
        return eff_temp
    s = min(1.5, float(strength))
    mb = bimodal_mud_boost(surp_win)
    if at_clause_pivot:
        return min(1.14, max(eff_temp, 1.00 + (0.06 + 0.03 * mb) * s))
    if pred_entropy < 2.4:
        return max(0.64, eff_temp - (0.24 + 0.04 * mb) * s)
    if pred_entropy < 3.4:
        return max(0.72, eff_temp - (0.14 + 0.02 * mb) * s)
    return eff_temp


@dataclass
class GrailSCConfig:
    """Unified dual-stream self-contrastive GRAIL-SC configuration shared by PyTorch and MLX."""

    alpha: float = 0.75
    jsd_tau: float = 0.06
    delta_clip: float = 3.0
    kl_budget: float = 0.35
    use_nullspace_repel: bool = True
    protect_prompt_stems: bool = False
    clause_phase_split: bool = True
    semantic_velocity: bool = False
    hypotactic_cadence: bool = False
    flat_temp_boost: float = 0.20
    hot_temp_cool: float = 0.0
    anti_nominalization: float = 0.0
    anti_antithesis: float = 0.0
    anti_syntax_echo: float = 0.0
    surprisal_wave: float = 0.0
    bimodal_spine_cool: float = 0.0     # Entropy- & clause-gated bimodal spine cooler (cool low-H mid-clause glue, keep pivots warm; anti-mud)
    tail_floor_nats: float = 0.0        # Human tail floor (e.g. 9.5 nats); prunes >9.5n BPE glitches while keeping 5-9n tail unclipped
    probe_temp: float = 1.0             # Optional JSD probe temp (>1.0 keeps JSD sensitive on collapsed chat-mode junctions)
    neg_refresh_window: int = 0         # Paragraph-level negative-stream anchor refresh window (e.g. 96 tok prevents LLR dilution)
    opening_alpha_boost: float = 0.0    # Extra contrastive alpha over the opening sentence (decays linearly to 0 over opening_alpha_steps)
    opening_alpha_steps: int = 28       # Token window over which opening_alpha_boost linearly decays back to base alpha
    boost_min_p: float = 0.0            # Asymmetric plausibility gate: positive contrastive boosts require p_pos >= boost_min_p * p_max (cliche suppression stays unrestricted)
    min_para_words: int = 35
    min_tokens_before_eos: int = 0      # Suppress EOS while total_steps < min_tokens_before_eos
    anti_byline_opener: bool = False    # Suppress web/blog byline metadata tokens on steps 0..4
    ns_fast_lam: float = 0.90
    ns_slow_lam: float = 0.80
    local_freq_lam: float = 0.35
    stale_echo_lam: float = 0.55
    use_cliff_flip: bool = False
    emdash_cooldown_steps: int = 60
    colon_semi_cooldown_steps: int = 0
    allow_poetry: bool = False
    # MLX LLR-Fork lookahead settings (ignored by single-step PyTorch processor)
    use_llr_fork: bool = True
    max_fork_surp: float = 3.40
    s1_branches: int = 4
    s1_tokens: int = 36
    p_branches: int = 3
    p_tokens: int = 24
    max_p_forks: int = 5

    @classmethod
    def stock_technical(cls) -> GrailSCConfig:
        """Dual-stream self-contrastive preset for stock RLHF models on technical essays."""
        return cls(
            alpha=0.85,
            jsd_tau=0.05,
            kl_budget=0.38,
            clause_phase_split=True,
            semantic_velocity=True,
            flat_temp_boost=0.20,
            hot_temp_cool=0.12,
            anti_nominalization=0.50,
            anti_antithesis=1.0,
            anti_syntax_echo=0.6,
            tail_floor_nats=9.5,
            probe_temp=1.25,
            neg_refresh_window=96,
            colon_semi_cooldown_steps=28,
            min_para_words=40,
            boost_min_p=0.015,
            min_tokens_before_eos=80,
            anti_byline_opener=True,
            max_fork_surp=3.15,
            s1_branches=4,
            s1_tokens=40,
            p_branches=3,
            p_tokens=24,
            max_p_forks=5,
        )

    @classmethod
    def bimodal(cls) -> GrailSCConfig:
        """Single-pass self-contrastive + bimodal spine-cooling preset (chat-vs-doc CFG + anti-mud)."""
        return cls(
            alpha=0.55,
            jsd_tau=0.05,
            kl_budget=0.30,
            clause_phase_split=True,
            flat_temp_boost=0.0,
            hot_temp_cool=0.12,
            bimodal_spine_cool=1.0,
            anti_antithesis=1.0,
            anti_syntax_echo=0.5,
            tail_floor_nats=9.5,
            colon_semi_cooldown_steps=28,
            boost_min_p=0.015,
            max_fork_surp=3.05,
        )
