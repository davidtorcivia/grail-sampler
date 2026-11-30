"""Zero-dependency shared configs, lexicons, and metrics for GRAIL & GRAIL-SC.

Imported by both PyTorch (`torch_processor.py`) and Apple Silicon MLX (`mlx_grail.py`,
`mlx_grail_sc.py`) so configs and presets are 100% interchangeable across backends and
neither backend requires the other to be installed.
"""
from __future__ import annotations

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


def antithesis_count(text: str) -> int:
    """Count balanced contrastive antithesis clichés ('is not X; it is Y', 'not by X, but by Y', 'no X, only Y')."""
    return len(ANTITHESIS_RE.findall(text))

PROMPT_META_WORDS = frozenset({
    "write", "long", "deeply", "observed", "literary", "essay", "technical", "words",
    "titled", "concrete", "details", "natural", "voice", "paragraphs", "explain", "tone",
    "style", "avoid", "cliches", "clear", "prose", "around", "about", "using", "include",
    "informed", "analytical", "bullet", "lists", "markdown", "headings", "short", "article",
})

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
    if brief and brief.lower() != title.lower():
        return f"Editorial Notes: {brief}\n\n---\n\n{title}\n\n"
    return f"{title}\n\n"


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
    use_cliff_flip: bool = True
    use_phave_xtc: bool = True
    use_cliff_xtc: bool = True          # Unified toggle used by MLX (synced with cliff_flip/phave_xtc below)
    adaptive_cliff_xtc: bool = False    # Set True for unaligned/high-tail models (r5 >= 15%)
    use_emdash_cooldown: bool = True
    use_cadence: bool = True
    use_thermostat: bool = True
    emdash_cooldown_steps: int = 60
    min_para_words: int = 0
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
            min_para_words=40,
            max_fork_surp=3.10,
        )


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
    min_para_words: int = 35
    ns_fast_lam: float = 0.90
    ns_slow_lam: float = 0.80
    local_freq_lam: float = 0.35
    stale_echo_lam: float = 0.55
    use_cliff_flip: bool = False
    emdash_cooldown_steps: int = 60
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
            min_para_words=40,
            max_fork_surp=3.15,
            s1_branches=4,
            s1_tokens=40,
            p_branches=3,
            p_tokens=24,
            max_p_forks=5,
        )
