#!/usr/bin/env python3
"""Generate crisp, zero-dependency publication SVG charts for the GRAIL repository & paper.

All plotted metrics come directly from verified lab benchmark runs:
  - Step 65: 4-architecture stock LLM benchmark (138 essays, raw document framing)
  - Step 67: Leave-one-out ablation (56 essays, Qwen3-4B vs Artaud v3)
  - Step 88: Two-sided Goldilocks thermostat sweep (24 essays, Artaud v3-tech-RL130)
  - Step 89: Clean chat-mode stock benchmark (21 essays, Gemma-4-12B-it & Qwen3.6-35B-A3B)
"""
from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET

ASSETS_DIR = pathlib.Path(__file__).resolve().parent.parent / "assets"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

# High-contrast, colorblind-safe editorial palette
C_BG = "#FFFFFF"
C_BORDER = "#E2E8F0"
C_GRID = "#F1F5F9"
C_AXIS = "#94A3B8"
C_TEXT = "#0F172A"
C_MUTED = "#475569"
C_SLATE = "#94A3B8"     # baseline std_minp
C_AMBER = "#D97706"     # raw_t10 / warning
C_BLUE = "#2563EB"      # GRAIL single-stream
C_TEAL = "#0D9488"      # GRAIL-SC dual-stream
C_CORAL = "#DC2626"     # negative result / failure
C_VIOLET = "#7C3AED"    # accent


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">\n'
        f'  <rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>\n'
        f"{body}\n"
        "</svg>\n"
    )


def _save_svg(name: str, content: str) -> pathlib.Path:
    ET.fromstring(content)  # strict XML validation
    out = ASSETS_DIR / name
    out.write_text(content)
    return out


def make_cross_arch_chart() -> pathlib.Path:
    """Step 65: 4 Stock Architectures — Desklib AI% & Stem-Echo (stEcho) Reduction."""
    w, h = 920, 430
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{C_TEXT}">'
        'Cross-Architecture Stock LLM Benchmark (Step 65, 138 Essays, 0 MB Extra Weights)</text>'
    )
    parts.append(
        f'  <text x="32" y="58" font-family="{FONT}" font-size="12.5" fill="{C_MUTED}">'
        'Lower is better for both Desklib AI% and morphological stem repetition (stEcho). Raw document framing.</text>'
    )

    # Legend
    legend = [
        ("std_minp (T=0.8, min_p=0.05)", C_SLATE),
        ("raw_t10 (T=1.0 unclipped)", C_AMBER),
        ("GRAIL (single-stream)", C_BLUE),
        ("GRAIL-SC (self-contrastive)", C_TEAL),
    ]
    lx = 32
    for label, col in legend:
        parts.append(f'  <rect x="{lx}" y="72" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 18}" y="82.5" font-family="{FONT}" font-size="11.5" fill="{C_TEXT}">{_esc(label)}</text>')
        lx += len(label) * 6.8 + 36

    # Left panel: Desklib AI%
    p1_x, p1_y, p1_w, p1_h = 56, 114, 410, 240
    parts.append(f'  <text x="{p1_x}" y="104" font-family="{FONT}" font-size="13" font-weight="600" fill="{C_TEXT}">Desklib DeBERTa AI% (Lower is Better)</text>')
    for tick in (0, 25, 50, 75, 100):
        yy = p1_y + p1_h - (tick / 100.0) * p1_h
        parts.append(f'  <line x1="{p1_x}" y1="{yy:.1f}" x2="{p1_x + p1_w}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{p1_x - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{C_MUTED}">{tick}%</text>')
    parts.append(f'  <line x1="{p1_x}" y1="{p1_y + p1_h}" x2="{p1_x + p1_w}" y2="{p1_y + p1_h}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    models_dsk = [
        ("Qwen3-4B", [(99.8, C_SLATE), (80.9, C_AMBER), (54.1, C_BLUE), (35.9, C_TEAL)]),
        ("SmolLM2-1.7B", [(99.9, C_SLATE), (35.3, C_AMBER), (23.2, C_BLUE)]),
        ("Inkling-2-Mini", [(73.0, C_SLATE), (17.4, C_AMBER), (22.4, C_BLUE)]),
        ("Qwen3.6-35B", [(99.5, C_SLATE), (32.7, C_AMBER), (20.5, C_BLUE), (20.8, C_TEAL)]),
    ]
    gw = p1_w / len(models_dsk)
    bw = 17
    for idx, (mname, bars) in enumerate(models_dsk):
        cx = p1_x + idx * gw + gw / 2
        total_bw = len(bars) * (bw + 3) - 3
        bx0 = cx - total_bw / 2
        for bi, (val, col) in enumerate(bars):
            bh = (val / 100.0) * p1_h
            bx = bx0 + bi * (bw + 3)
            by = p1_y + p1_h - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
            parts.append(
                f'  <text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{C_TEXT}">{val:.0f}</text>'
            )
        parts.append(f'  <text x="{cx:.1f}" y="{p1_y + p1_h + 18}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="{C_TEXT}">{mname}</text>')

    # Right panel: Stem Echo (stEcho)
    p2_x, p2_y, p2_w, p2_h = 528, 114, 360, 240
    parts.append(f'  <text x="{p2_x}" y="104" font-family="{FONT}" font-size="13" font-weight="600" fill="{C_TEXT}">Morphological Stem Echo stEcho (Lower is Better)</text>')
    for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        yy = p2_y + p2_h - (tick / 0.55) * p2_h
        parts.append(f'  <line x1="{p2_x}" y1="{yy:.1f}" x2="{p2_x + p2_w}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{p2_x - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{C_MUTED}">{tick:.1f}</text>')
    parts.append(f'  <line x1="{p2_x}" y1="{p2_y + p2_h}" x2="{p2_x + p2_w}" y2="{p2_y + p2_h}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    models_echo = [
        ("Qwen3-4B", [(0.358, C_SLATE), (0.230, C_AMBER), (0.183, C_BLUE)]),
        ("SmolLM2-1.7B", [(0.497, C_SLATE), (0.129, C_AMBER), (0.156, C_BLUE)]),
        ("Inkling-2-Mini", [(0.344, C_SLATE), (0.213, C_AMBER), (0.150, C_BLUE)]),
        ("Qwen3.6-35B", [(0.303, C_SLATE), (0.099, C_AMBER), (0.160, C_BLUE)]),
    ]
    gw2 = p2_w / len(models_echo)
    bw2 = 19
    for idx, (mname, bars) in enumerate(models_echo):
        cx = p2_x + idx * gw2 + gw2 / 2
        total_bw = len(bars) * (bw2 + 3) - 3
        bx0 = cx - total_bw / 2
        for bi, (val, col) in enumerate(bars):
            bh = (val / 0.55) * p2_h
            bx = bx0 + bi * (bw2 + 3)
            by = p2_y + p2_h - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
            parts.append(
                f'  <text x="{bx + bw2/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.5" fill="{C_TEXT}">.{int(round(val*1000)):03d}</text>'
            )
        parts.append(f'  <text x="{cx:.1f}" y="{p2_y + p2_h + 18}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="600" fill="{C_TEXT}">{mname}</text>')

    parts.append(
        f'  <text x="32" y="408" font-family="{FONT}" font-size="11" fill="{C_MUTED}">'
        'Note: On Qwen3.6-35B-A3B, GRAIL-SC also lifted Mesmer-9B P(Human) 24x (0.8% -> 19.1% mean, 81.7% peak) at 0 MB extra weights.</text>'
    )
    return _save_svg("cross_arch_benchmark.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_step89_chart() -> pathlib.Path:
    """Step 89: Clean Chat-Mode 3-Encoder Sweep on 100% Stock Gemma-4-12B-it & Qwen3.6-35B-A3B."""
    w, h = 920, 420
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{C_TEXT}">'
        'Clean Chat-Mode Stock Validation (Step 89, enable_thinking=False, Zero War-Story Prompts)</text>'
    )
    parts.append(
        f'  <text x="32" y="58" font-family="{FONT}" font-size="12.5" fill="{C_MUTED}">'
        'Mean AI% across 3 encoders (Desklib, TMR0, ModB0) on ~750-800w essays. Lower is better.</text>'
    )

    legend = [
        ("std_minp (T=0.8, min_p=0.05)", C_SLATE),
        ("GRAIL v0.5 (single-stream, 26-28 tok/s)", C_BLUE),
        ("GRAIL-SC v0.5 (dual-stream, 14-16 tok/s)", C_TEAL),
    ]
    lx = 32
    for label, col in legend:
        parts.append(f'  <rect x="{lx}" y="72" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 18}" y="82.5" font-family="{FONT}" font-size="11.5" fill="{C_TEXT}">{_esc(label)}</text>')
        lx += len(label) * 6.7 + 34

    panels = [
        (
            "Gemma-4-12B-it (Dense 12B, 100% Stock)",
            56,
            [
                ("Desklib AI%", [97.2, 57.3, 64.0]),
                ("TMR0 AI%", [65.6, 32.7, 33.7]),
                ("ModB0 AI%", [98.7, 37.3, 38.0]),
            ],
            "nom%: 5.1% -> 2.5%  |  stEcho: 0.250 -> 0.139",
        ),
        (
            "Qwen3.6-35B-A3B (Hybrid MoE 35B, 100% Stock)",
            504,
            [
                ("Desklib AI%", [95.2, 45.1, 24.3]),
                ("TMR0 AI%", [35.7, 3.4, 2.9]),
                ("ModB0 AI%", [98.8, 3.8, 3.9]),
            ],
            "nom%: 5.5% -> 2.8%  |  stEcho: 0.178 -> 0.115",
        ),
    ]
    pw, ph, py = 384, 232, 118
    cols = [C_SLATE, C_BLUE, C_TEAL]
    for title, px, groups, footer in panels:
        parts.append(f'  <text x="{px}" y="106" font-family="{FONT}" font-size="13.5" font-weight="600" fill="{C_TEXT}">{_esc(title)}</text>')
        for tick in (0, 25, 50, 75, 100):
            yy = py + ph - (tick / 100.0) * ph
            parts.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            parts.append(f'  <text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{C_MUTED}">{tick}%</text>')
        parts.append(f'  <line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{C_AXIS}" stroke-width="1.2"/>')

        gw = pw / len(groups)
        bw = 26
        for gi, (gname, vals) in enumerate(groups):
            cx = px + gi * gw + gw / 2
            bx0 = cx - (3 * bw + 8) / 2
            for bi, val in enumerate(vals):
                bh = max(2.0, (val / 100.0) * ph)
                bx = bx0 + bi * (bw + 4)
                by = py + ph - bh
                parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{cols[bi]}"/>')
                parts.append(
                    f'  <text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" font-weight="600" fill="{C_TEXT}">{val:.1f}</text>'
                )
            parts.append(f'  <text x="{cx:.1f}" y="{py + ph + 18}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="{C_TEXT}">{gname}</text>')
        parts.append(f'  <text x="{px + pw/2:.1f}" y="{py + ph + 40}" text-anchor="middle" font-family="{MONO}" font-size="10.5" fill="{C_MUTED}">{_esc(footer)}</text>')

    parts.append(
        f'  <text x="32" y="405" font-family="{FONT}" font-size="11" fill="{C_MUTED}">'
        'Standouts: Qwen3.6 GRAIL-SC B-trees (798w) = 4.3% / 1.6% / 1.4% (Slop 1.000); Gemma-4 GRAIL v0.5 KV-cache (750w) = 7.8% / 1.5% / 2.5%.</text>'
    )
    return _save_svg("step89_stock_3encoder_sweep.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_ablation_chart() -> pathlib.Path:
    """Step 67: Leave-One-Out Ablation showing the adaptive_cliff_xtc phase-regime split."""
    w, h = 920, 410
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{C_TEXT}">'
        'Leave-One-Out Ablation (Step 67, 56 Essays): Why Cliff-Flip + XTC Must Be Adaptive</text>'
    )
    parts.append(
        f'  <text x="32" y="58" font-family="{FONT}" font-size="12.5" fill="{C_MUTED}">'
        'Removing one GRAIL pillar at a time on a collapsed stock RLHF model (left) vs. an unaligned high-tail prose model (right).</text>'
    )

    # Left horizontal bars: Qwen3-4B Desklib AI% (lower is better)
    lx, ly, lw, lh = 165, 102, 260, 235
    parts.append(f'  <text x="32" y="88" font-family="{FONT}" font-size="13" font-weight="600" fill="{C_TEXT}">Stock Qwen3-4B — Desklib AI% (Lower Better)</text>')
    qwen_rows = [
        ("full_grail", 46.2, C_BLUE, "Baseline"),
        ("no_subword_split", 44.3, C_SLATE, "Spelling glitches"),
        ("no_stem_anti_echo", 42.3, C_AMBER, "stEcho +27%"),
        ("no_basin_fork", 60.4, C_CORAL, "+14.2pp worse"),
        ("no_cliff_xtc", 62.6, C_CORAL, "+16.4pp worse"),
    ]
    rh = lh / len(qwen_rows)
    for i, (lbl, val, col, note) in enumerate(qwen_rows):
        yy = ly + i * rh + 8
        bw = (val / 75.0) * lw
        parts.append(f'  <text x="{lx - 10}" y="{yy + 18:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" fill="{C_TEXT}">{lbl}</text>')
        parts.append(f'  <rect x="{lx}" y="{yy:.1f}" width="{bw:.1f}" height="26" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{lx + bw + 6:.1f}" y="{yy + 17:.1f}" font-family="{MONO}" font-size="10.5" font-weight="600" fill="{C_TEXT}">{val:.1f}%</text>')
        parts.append(f'  <text x="{lx + bw + 48:.1f}" y="{yy + 17:.1f}" font-family="{FONT}" font-size="10" fill="{C_MUTED}">{note}</text>')

    # Right horizontal bars: Expressive Prose Model Mesmer P(Human)% (higher is better)
    rx, ry, rw, rh_tot = 600, 102, 165, 235
    parts.append(f'  <text x="488" y="88" font-family="{FONT}" font-size="13" font-weight="600" fill="{C_TEXT}">Expressive Prose Model (1,000w) — Mesmer P(Human)</text>')
    art_rows = [
        ("full_grail", 7.9, C_BLUE, "Dsk 2.3%"),
        ("no_subword_split", 0.6, C_CORAL, "13x drop!"),
        ("no_stem_anti_echo", 1.0, C_CORAL, "8x drop!"),
        ("no_basin_fork", 6.6, C_AMBER, "Dsk 14.9% (6.5x)"),
        ("no_cliff_xtc", 22.8, C_TEAL, "2.9x UP, Dsk 0.3%"),
    ]
    rh2 = rh_tot / len(art_rows)
    for i, (lbl, val, col, note) in enumerate(art_rows):
        yy = ry + i * rh2 + 8
        bw = max(4.0, (val / 28.0) * rw)
        parts.append(f'  <text x="{rx - 10}" y="{yy + 18:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{C_TEXT}">{lbl}</text>')
        parts.append(f'  <rect x="{rx}" y="{yy:.1f}" width="{bw:.1f}" height="26" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{rx + bw + 6:.1f}" y="{yy + 17:.1f}" font-family="{MONO}" font-size="10" font-weight="600" fill="{C_TEXT}">{val:.1f}%</text>')
        parts.append(f'  <text x="{rx + bw + 44:.1f}" y="{yy + 17:.1f}" font-family="{FONT}" font-size="9.8" fill="{C_MUTED}">{note}</text>')

    parts.append(
        f'  <rect x="32" y="352" width="856" height="40" rx="6" fill="#F8FAFC" stroke="{C_BORDER}"/>'
        f'  <text x="46" y="376" font-family="{FONT}" font-size="10.8" fill="{C_TEXT}">'
        '<tspan font-weight="700">Resolution (adaptive_cliff_xtc=True):</tspan> Fires Cliff-Flip + PhaVE-XTC only inside flat valleys (r5 &lt; 13.5% or s &lt; 2.35), capturing both regimes.</text>'
    )
    return _save_svg("leave_one_out_ablation.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_goldilocks_chart() -> pathlib.Path:
    """Step 88: Two-Sided Goldilocks Thermostat Sweep (winners vs negative findings)."""
    w, h = 920, 415
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="38" font-family="{FONT}" font-size="18" font-weight="700" fill="{C_TEXT}">'
        'Two-Sided Goldilocks Thermostat Sweep (Step 88, 24 x 900w Essays on Artaud v3-tech-RL130)</text>'
    )
    parts.append(
        f'  <text x="32" y="58" font-family="{FONT}" font-size="12.5" fill="{C_MUTED}">'
        'Comparing Literary Mesmer P(Human) (higher better) against Tech ModB0 AI% (lower better). Shows why flat &gt;= 0.32 and bursty_cadence were cut.</text>'
    )

    legend = [
        ("Literary Mesmer P(Human)% (Higher Better)", C_TEAL),
        ("Technical ModB0 AI% (Lower Better)", C_BLUE),
        ("Desklib AI% All-4 (Lower Better)", C_AMBER),
        ("Rejected Regimes (Mesmer Collapsed)", C_CORAL),
    ]
    lx = 32
    for label, col in legend:
        parts.append(f'  <rect x="{lx}" y="72" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 18}" y="82.5" font-family="{FONT}" font-size="11" fill="{C_TEXT}">{_esc(label)}</text>')
        lx += len(label) * 6.0 + 30

    px, py, pw, ph = 58, 108, 824, 226
    for tick in (0, 20, 40, 60):
        yy = py + ph - (tick / 65.0) * ph
        parts.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{C_MUTED}">{tick}%</text>')
    parts.append(f'  <line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    arms = [
        ("g1_calm_base", "flat=0, cool=0", 54.9, 50.3, 1.2, False, "Slop 0.71"),
        ("g2_noxtc", "flat=0.24, cool=0.12", 35.7, 14.0, 0.5, False, "Slop 0.75"),
        ("g3_goldilocks*", "flat=0.20, adXTC", 50.2, 1.6, 0.7, False, "Slop 1.00 ★"),
        ("g6_minimal*", "flat=0.26, noXTC", 35.7, 1.8, 0.3, False, "Slop 1.00 ★"),
        ("g4_hotfl (CUT)", "flat=0.32", 1.9, 1.5, 1.2, True, "Overheated"),
        ("g5_burst (CUT)", "bursty_cadence", 1.7, 1.5, 1.8, True, "Period tell"),
    ]
    gw = pw / len(arms)
    bw = 26
    for idx, (name, sub, mes_lit, modb_t, dsk, is_bad, tag) in enumerate(arms):
        cx = px + idx * gw + gw / 2
        if "*" in name:
            parts.append(f'  <rect x="{cx - gw/2 + 6:.1f}" y="{py}" width="{gw - 12:.1f}" height="{ph}" rx="6" fill="#F0FDFA" opacity="0.7"/>')
        elif is_bad:
            parts.append(f'  <rect x="{cx - gw/2 + 6:.1f}" y="{py}" width="{gw - 12:.1f}" height="{ph}" rx="6" fill="#FEF2F2" opacity="0.8"/>')

        bx0 = cx - (3 * bw + 8) / 2
        vals = [
            (mes_lit, C_CORAL if is_bad else C_TEAL),
            (modb_t, C_BLUE),
            (dsk, C_AMBER),
        ]
        for bi, (val, col) in enumerate(vals):
            bh = max(2.0, (val / 65.0) * ph)
            bx = bx0 + bi * (bw + 4)
            by = py + ph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(
                f'  <text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9" font-weight="600" fill="{C_TEXT}">{val:.1f}</text>'
            )
        parts.append(f'  <text x="{cx:.1f}" y="{py + ph + 17}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="700" fill="{C_CORAL if is_bad else C_TEXT}">{_esc(name)}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{py + ph + 32}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="{C_MUTED}">{_esc(sub)}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{py + ph + 46}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{C_TEAL if "*" in name else C_MUTED}">{_esc(tag)}</text>')

    parts.append(
        f'  <text x="32" y="402" font-family="{FONT}" font-size="11" fill="{C_MUTED}">'
        '★ Shipped as GrailConfig.goldilocks() (peak Mesmer 97.2% HUMAN, 4/4 Slop=1.000, 4/4 anti=0) and GrailConfig.minimal_goldilocks() (Desklib 0.3%).</text>'
    )
    return _save_svg("goldilocks_thermostat_sweep.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_architecture_svg() -> pathlib.Path:
    """Clean architectural schematic of the GRAIL & GRAIL-SC decoding step."""
    w, h = 920, 310
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="36" font-family="{FONT}" font-size="17" font-weight="700" fill="{C_TEXT}">'
        'GRAIL &amp; GRAIL-SC Logit-Space Pipeline (0 MB Extra Weights, 0 Model Hooks)</text>'
    )
    parts.append(
        f'  <text x="32" y="54" font-family="{FONT}" font-size="12" fill="{C_MUTED}">'
        'Operates strictly on next-token logits z_t and L2-normalized unembedding rows W_norm.</text>'
    )

    def box(x: int, y: int, bw: int, bh: int, fill: str, stroke: str, title: str, lines: list[str]) -> None:
        parts.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'  <text x="{x + 12}" y="{y + 22}" font-family="{FONT}" font-size="12" font-weight="700" fill="{C_TEXT}">{_esc(title)}</text>')
        for i, ln in enumerate(lines):
            parts.append(f'  <text x="{x + 12}" y="{y + 40 + i * 15}" font-family="{MONO}" font-size="10" fill="{C_MUTED}">{_esc(ln)}</text>')

    def arrow(x1: int, y1: int, x2: int, y2: int) -> None:
        parts.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2 - 6}" y2="{y2}" stroke="{C_AXIS}" stroke-width="1.8"/>')
        parts.append(f'  <polygon points="{x2},{y2} {x2 - 8},{y2 - 4} {x2 - 8},{y2 + 4}" fill="{C_AXIS}"/>')

    box(24, 78, 162, 112, "#F8FAFC", C_AXIS, "1. Raw Logits z_t", [
        "Script guard (BPE)",
        "3-gram copy guard",
        "Top-96 support",
        "ws_mass check",
    ])
    arrow(186, 134, 214, 134)

    # Branch top: Mid-word subword clamp
    box(214, 72, 206, 62, "#FEF3C7", C_AMBER, "2a. Mid-Word Continuation", [
        "not top1_ws & ws_mass<0.20",
        "min_p=0.02 @ T=0.72, no \\n",
    ])
    # Branch bottom: Word boundary unclipped
    box(214, 148, 206, 132, "#EFF6FF", C_BLUE, "2b. Word Boundary (Unclipped)", [
        "Goldilocks Thermostat:",
        " flat_boost (s<2.15)",
        " hot_cool   (s>2.68)",
        "Discourse & em-dash cool",
        "Adaptive Cliff-Flip",
        "Clause-phase weighting",
    ])
    arrow(420, 214, 448, 214)

    box(448, 78, 232, 202, "#F0FDFA", C_TEAL, "3. Fisher-Rao KL Trust Region", [
        "Gram-Schmidt over top-96:",
        "• d_RLHF: JSD(P+||P-) [SC]",
        "• ema_slow ⊥ Q_prompt",
        "• ema_fast + 5-char stem",
        "• semantic_velocity",
        "• anti_nominalization",
        "  (prompt-stem exempt)",
        "Scale to D_KL <= kl_budget",
    ])
    arrow(680, 179, 708, 179)

    box(708, 108, 188, 140, "#F5F3FF", C_VIOLET, "4. Unclipped Sample", [
        "z_mod[cand] = cand_vals",
        "(-inf safe, 0 truncation)",
        "Adaptive PhaVE-XTC",
        "Sample @ z_mod/eff_temp",
        "Update rolling state",
    ])

    return _save_svg("tail_split_architecture.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_speed_and_memory_chart() -> pathlib.Path:
    """Dual-panel chart: Step 99/100 v0.9.0 1-Sync Pure-GPU throughput & lm_norm memory footprint."""
    w, h = 920, 415
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="36" font-family="{FONT}" font-size="17" font-weight="700" fill="{C_TEXT}">'
        'GRAIL v0.9 1-Sync Pure-GPU Throughput &amp; Memory (Apple Silicon, JL-128)</text>'
    )
    parts.append(
        f'  <text x="32" y="55" font-family="{FONT}" font-size="11.5" fill="{C_MUTED}">'
        '1 Metal sync/tok + Zero-Alloc @mx.compile + Batched B=k S1/P-Fork (+43%) + JL-128 FP16 (63.6 MB, 32x smaller).</text>'
    )

    # Left panel: horizontal bar chart of tok/s
    lx, ly, lw, lh = 222, 86, 350, 275
    parts.append(f'  <text x="32" y="78" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{C_TEXT}">Decode Throughput (tok/s, Qwen3.6-35B-A3B)</text>')
    for tick in (0, 10, 20, 30, 40, 45):
        xx = lx + (tick / 45.0) * lw
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly}" x2="{xx:.1f}" y2="{ly + lh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly + lh + 16}" text-anchor="middle" font-family="{MONO}" font-size="10" fill="{C_MUTED}">{tick}</text>')
    parts.append(f'  <line x1="{lx}" y1="{ly}" x2="{lx}" y2="{ly + lh}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    speed_bars = [
        ("std_minp (baseline)", 40.5, C_MUTED, "100%"),
        ("GRAIL v0.9 (1-sync, no-fork)", 40.2, C_TEAL, "99.3%!"),
        ("GRAIL v0.9 (+B=4 Fork)", 33.5, "#059669", "+43% fork"),
        ("GRAIL-SC v0.9 (B=2)", 33.9, C_BLUE, "84% (2.2x)"),
        ("GRAIL-SC v0.9 (+B=8 Fork)", 27.1, "#2563EB", "+37% fork"),
        ("GRAIL-SMC v0.9 (B=4)", 20.5, C_VIOLET, "Q36 / 24.1 G4"),
        ("GRAIL-SC-SMC (K=3, B=6)", 18.6, C_AMBER, "6 str."),
        ("GRAIL-SC v0.5 (old seq)", 15.6, "#FCA5A5", "39%"),
    ]
    rh = lh / len(speed_bars)
    for i, (lbl, val, col, note) in enumerate(speed_bars):
        cy = ly + i * rh + rh / 2
        bw = (val / 45.0) * lw
        parts.append(f'  <text x="{lx - 8}" y="{cy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{C_TEXT}">{_esc(lbl)}</text>')
        parts.append(f'  <rect x="{lx}" y="{cy - 10:.1f}" width="{bw:.1f}" height="20" rx="4" fill="{col}"/>')
        parts.append(f'  <text x="{lx + bw + 6:.1f}" y="{cy + 4:.1f}" font-family="{MONO}" font-size="9.5" font-weight="600" fill="{C_TEXT}">{val:.1f} ({_esc(note)})</text>')

    # Right panel: lm_norm RAM footprint
    rx, ry, rw, rh_p = 682, 110, 208, 248
    parts.append(f'  <text x="{rx - 15}" y="78" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{C_TEXT}">lm_norm Footprint (248k vocab)</text>')
    for tick in (0, 500, 1000, 1500, 2000):
        yy = ry + rh_p - (tick / 2200.0) * rh_p
        parts.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{C_MUTED}">{tick}</text>')
    parts.append(f'  <line x1="{rx}" y1="{ry + rh_p}" x2="{rx + rw}" y2="{ry + rh_p}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    mem_bars = [
        ("FP32\n(v0.5)", 2034.2, C_CORAL, "2,034 MB"),
        ("FP16\n(v0.7+)", 1017.1, C_BLUE, "1,017 MB\n(2x)"),
        ("JL-128\nFP16", 63.6, C_TEAL, "63.6 MB\n(32x!)"),
    ]
    mw = rw / len(mem_bars)
    for i, (lbl, mb, col, tag) in enumerate(mem_bars):
        cx = rx + i * mw + mw / 2
        bh = max(6.0, (mb / 2200.0) * rh_p)
        by = ry + rh_p - bh
        parts.append(f'  <rect x="{cx - 22:.1f}" y="{by:.1f}" width="44" height="{bh:.1f}" rx="4" fill="{col}"/>')
        for li, tl in enumerate(tag.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{by - 14 + li * 11 if chr(10) in tag else by - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{C_TEXT}">{_esc(tl)}</text>')
        for li, ll in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{ry + rh_p + 15 + li * 12:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10" fill="{C_MUTED}">{_esc(ll)}</text>')

    return _save_svg("v07_speed_and_memory.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_layer_collapse_and_wave_chart() -> pathlib.Path:
    """Dual-panel mechanistic chart (Steps 93 & 96): Cross-family Final-Layer Law-5 collapse (Qwen3 + Gemma-4) + Clause-Start Wave."""
    w, h = 920, 410
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="36" font-family="{FONT}" font-size="17" font-weight="700" fill="{C_TEXT}">'
        'Cross-Family Law-5 Collapse (Steps 93 &amp; 96) &amp; Clause-Start Surprisal Wave</text>'
    )
    parts.append(
        f'  <text x="32" y="55" font-family="{FONT}" font-size="11.5" fill="{C_MUTED}">'
        'Left: Final-layer chat collapse hits Qwen3-4B (50x, L32→35) &amp; Gemma-4-12B (107x, L46→47). Right: +0.97-nat clause-start peak.</text>'
    )

    # Left panel: Cross-family normalized depth probe (60% -> 100% depth)
    px, py, pw, ph = 64, 96, 395, 224
    parts.append(f'  <text x="{px}" y="82" font-family="{FONT}" font-size="12" font-weight="700" fill="{C_TEXT}">Tail Mass (&gt;5 nats %) Across Final 40% of Layers</text>')
    for tick in (0, 25, 50, 75, 100):
        yy = py + ph - (tick / 100.0) * ph
        parts.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{C_MUTED}">{tick}%</text>')
    parts.append(f'  <line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    # Normalized depth x in [0.60, 1.00]
    def _pts_xy(pairs: list[tuple[float, float]]) -> str:
        out = []
        for d, v in pairs:
            xx = px + ((d - 0.60) / 0.40) * pw
            yy = py + ph - (min(100.0, v) / 100.0) * ph
            out.append(f"{xx:.1f},{yy:.1f}")
        return " ".join(out)

    # Qwen3-4B (36 layers: L22..L35 -> d = (L+1)/36)
    qwen_raw = [(23/36, 67.45), (27/36, 35.57), (29/36, 14.11), (31/36, 5.84), (33/36, 8.58), (35/36, 3.19), (1.0, 16.26)]
    qwen_chat = [(23/36, 76.80), (27/36, 43.03), (29/36, 46.63), (31/36, 19.03), (33/36, 13.89), (35/36, 5.19), (1.0, 0.28)]
    # Gemma-4-12B-it (48 layers: L30..L47 -> d = (L+1)/48)
    gem_raw = [(31/48, 89.45), (37/48, 74.04), (41/48, 8.11), (43/48, 7.06), (45/48, 31.14), (46/48, 18.70), (47/48, 17.44), (1.0, 10.69)]
    gem_chat = [(31/48, 20.62), (37/48, 8.22), (41/48, 4.85), (43/48, 7.49), (45/48, 8.44), (46/48, 16.94), (47/48, 18.17), (1.0, 0.17)]

    # Highlight final-10% collapse zone
    x90 = px + (0.30 / 0.40) * pw
    parts.append(f'  <rect x="{x90:.1f}" y="{py}" width="{px + pw - x90:.1f}" height="{ph}" fill="#FEF2F2" opacity="0.85"/>')

    for pts, col, dash, sw in (
        (qwen_raw, C_TEAL, "", "2.2"),
        (qwen_chat, C_CORAL, "6,3", "2.4"),
        (gem_raw, C_BLUE, "", "2.2"),
        (gem_chat, C_VIOLET, "3,2", "2.6"),
    ):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{_pts_xy(pts)}"/>')
        for d, v in pts:
            xx = px + ((d - 0.60) / 0.40) * pw
            yy = py + ph - (min(100.0, v) / 100.0) * ph
            parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.0" fill="{col}"/>')

    for dp in (60, 70, 80, 90, 100):
        xx = px + ((dp / 100.0 - 0.60) / 0.40) * pw
        parts.append(f'  <text x="{xx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{C_MUTED}">{dp}%</text>')
    parts.append(f'  <text x="{px + pw/2:.1f}" y="{py + ph + 30}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="{C_MUTED}">Normalized Model Depth (Final Layer = 100%)</text>')

    parts.append(f'  <text x="{px + pw - 6:.1f}" y="{py + 18:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{C_TEAL}">Qwen3 Raw L35: 16.3%</text>')
    parts.append(f'  <text x="{px + pw - 6:.1f}" y="{py + 32:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{C_BLUE}">Gemma-4 Raw L47: 10.7%</text>')
    parts.append(f'  <text x="{px + pw - 6:.1f}" y="{py + 48:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{C_CORAL}">Qwen3 Chat L35: 0.28% (50x drop)</text>')
    parts.append(f'  <text x="{px + pw - 6:.1f}" y="{py + 62:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" font-weight="700" fill="{C_VIOLET}">Gemma-4 Chat L47: 0.17% (107x!)</text>')

    # Right panel: Clause-position surprisal curve
    rx, ry, rw, rh = 532, 96, 356, 224
    parts.append(f'  <text x="{rx}" y="82" font-family="{FONT}" font-size="12" font-weight="700" fill="{C_TEXT}">Mean Surprisal (nats) by Clause Position</text>')
    for tick in (0, 1, 2, 3, 4):
        yy = ry + rh - (tick / 4.5) * rh
        parts.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{C_MUTED}">{tick}.0</text>')
    parts.append(f'  <line x1="{rx}" y1="{ry + rh}" x2="{rx + rw}" y2="{ry + rh}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    pos_groups = [
        ("Clause Start\n(tok 0–2)", [3.686, 2.711, 3.091]),
        ("Mid Clause\n(tok 3–8)", [2.718, 1.919, 2.799]),
        ("Late Clause\n(tok 9+)", [2.759, 2.229, 2.915]),
    ]
    series_cols = [
        ("Human (pre-2020)", C_TEAL),
        ("std_minp (stock)", C_CORAL),
        ("GRAIL-SC (stock)", C_BLUE),
    ]
    gw = rw / len(pos_groups)
    bw = 25
    for gi, (glbl, vals) in enumerate(pos_groups):
        cx = rx + gi * gw + gw / 2
        bx0 = cx - (3 * bw + 8) / 2
        for si, val in enumerate(vals):
            bh = (val / 4.5) * rh
            bx = bx0 + si * (bw + 4)
            by = ry + rh - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{series_cols[si][1]}"/>')
            parts.append(f'  <text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8.8" font-weight="600" fill="{C_TEXT}">{val:.2f}</text>')
        for li, ln in enumerate(glbl.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{ry + rh + 15 + li * 12}" text-anchor="middle" font-family="{FONT}" font-size="10" fill="{C_MUTED}">{_esc(ln)}</text>')

    # Legend at bottom
    lx = 64
    for lbl, col in series_cols:
        parts.append(f'  <rect x="{lx}" y="378" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 18}" y="388" font-family="{FONT}" font-size="11" fill="{C_TEXT}">{_esc(lbl)}</text>')
        lx += len(lbl) * 6.5 + 34

    return _save_svg("layer_collapse_and_surprisal_wave.svg", _svg_wrap(w, h, "\n".join(parts)))


def make_head_to_head_chart() -> pathlib.Path:
    """Step 94 9-sampler head-to-head comparison on 100% stock Qwen3.6-35B-A3B (0 MB extra weights)."""
    w, h = 920, 420
    parts: list[str] = []
    parts.append(
        f'  <text x="32" y="36" font-family="{FONT}" font-size="17" font-weight="700" fill="{C_TEXT}">'
        'Head-to-Head vs. Published Samplers (Step 94, Stock Qwen3.6-35B-A3B, 0 MB Extra Weights)</text>'
    )
    parts.append(
        f'  <text x="32" y="55" font-family="{FONT}" font-size="12" fill="{C_MUTED}">'
        'Mean across 4 prompts (2 technical + 2 literary). Lower AI% is better; higher Mesmer P(Human)% is better.</text>'
    )

    legend = [
        ("Desklib AI% (Lower Better)", C_BLUE),
        ("TMR0 AI% (Lower Better)", C_AMBER),
        ("ModB0 AI% (Lower Better)", C_VIOLET),
        ("Mesmer P(Human)% (Higher Better)", C_TEAL),
    ]
    lx = 32
    for label, col in legend:
        parts.append(f'  <rect x="{lx}" y="70" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 18}" y="80.5" font-family="{FONT}" font-size="11" fill="{C_TEXT}">{_esc(label)}</text>')
        lx += len(label) * 6.0 + 30

    px, py, pw, ph = 54, 102, 834, 240
    for tick in (0, 25, 50, 75, 100):
        yy = py + ph - (tick / 100.0) * ph
        parts.append(f'  <line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'  <text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{C_MUTED}">{tick}%</text>')
    parts.append(f'  <line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" stroke="{C_AXIS}" stroke-width="1.2"/>')

    # (name, dsk, tmr0, modb0, mes, highlight)
    arms = [
        ("min_p", 99.5, 71.3, 74.7, 0.0, False),
        ("top_p", 99.7, 95.2, 75.2, 0.0, False),
        ("DRY", 94.3, 71.6, 50.4, 0.0, False),
        ("Typical", 62.8, 58.6, 74.7, 3.5, False),
        ("XTC", 80.8, 74.7, 74.3, 17.0, False),
        ("Eta", 73.6, 65.5, 3.3, 18.9, False),
        ("GRAIL v0.7", 29.0, 36.7, 41.3, 7.8, True),
        ("GRAIL-SC*", 7.5, 2.6, 1.7, 5.6, True),
        ("GRAIL-SMC*", 50.6, 70.3, 43.5, 22.6, True),
    ]
    gw = pw / len(arms)
    bw = 16
    for idx, (name, dsk, tmr, modb, mes, hi) in enumerate(arms):
        cx = px + idx * gw + gw / 2
        if hi:
            parts.append(f'  <rect x="{cx - gw/2 + 4:.1f}" y="{py}" width="{gw - 8:.1f}" height="{ph}" rx="6" fill="#F0FDFA" opacity="0.75"/>')
        bx0 = cx - (4 * bw + 6) / 2
        for bi, (val, col) in enumerate(((dsk, C_BLUE), (tmr, C_AMBER), (modb, C_VIOLET), (mes, C_TEAL))):
            bh = max(2.0, (val / 100.0) * ph)
            bx = bx0 + bi * (bw + 2)
            by = py + ph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2.5" fill="{col}"/>')
            if val >= 7.0 or (hi and bi < 3) or bi == 3 and val >= 15.0:
                parts.append(f'  <text x="{bx + bw/2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-family="{MONO}" font-size="8" font-weight="600" fill="{C_TEXT}">{val:.0f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{py + ph + 17}" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="{"700" if hi else "500"}" fill="{C_TEXT if hi else C_MUTED}">{_esc(name)}</text>')

    parts.append(
        f'  <text x="32" y="396" font-family="{FONT}" font-size="10.2" fill="{C_MUTED}">'
        '* GRAIL-SC (B=2): 7.5% Dsk / 2.6% TMR0 / 1.7% ModB0 (&gt;5n=18%, 0 anti). GRAIL-SMC v0.9: 29.3% Mesmer mean; GRAIL-SC-SMC v0.9: 98.8% peak, Judge 8.0/8.5/8.0.</text>'
    )
    return _save_svg("baseline_head_to_head.svg", _svg_wrap(w, h, "\n".join(parts)))


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        make_architecture_svg(),
        make_cross_arch_chart(),
        make_step89_chart(),
        make_ablation_chart(),
        make_goldilocks_chart(),
        make_speed_and_memory_chart(),
        make_layer_collapse_and_wave_chart(),
        make_head_to_head_chart(),
    ]
    for f in files:
        print(f"Generated {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
