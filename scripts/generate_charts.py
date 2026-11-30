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

    # Right horizontal bars: Artaud v3 Mesmer P(Human)% (higher is better)
    rx, ry, rw, rh_tot = 625, 102, 235, 235
    parts.append(f'  <text x="495" y="88" font-family="{FONT}" font-size="13" font-weight="600" fill="{C_TEXT}">Artaud v3 (1,000w) — Mesmer P(Human) (Higher Better)</text>')
    art_rows = [
        ("full_grail", 7.9, C_BLUE, "Dsk 2.3%"),
        ("no_subword_split", 0.6, C_CORAL, "13x drop!"),
        ("no_stem_anti_echo", 1.0, C_CORAL, "8x drop!"),
        ("no_basin_fork", 6.6, C_AMBER, "Dsk 14.9% (6.5x)"),
        ("no_cliff_xtc", 22.8, C_TEAL, "2.9x UP! Dsk 0.3%"),
    ]
    rh2 = rh_tot / len(art_rows)
    for i, (lbl, val, col, note) in enumerate(art_rows):
        yy = ry + i * rh2 + 8
        bw = max(4.0, (val / 28.0) * rw)
        parts.append(f'  <text x="{rx - 10}" y="{yy + 18:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" fill="{C_TEXT}">{lbl}</text>')
        parts.append(f'  <rect x="{rx}" y="{yy:.1f}" width="{bw:.1f}" height="26" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{rx + bw + 6:.1f}" y="{yy + 17:.1f}" font-family="{MONO}" font-size="10.5" font-weight="600" fill="{C_TEXT}">{val:.1f}%</text>')
        parts.append(f'  <text x="{rx + bw + 46:.1f}" y="{yy + 17:.1f}" font-family="{FONT}" font-size="10" fill="{C_MUTED}">{note}</text>')

    parts.append(
        f'  <rect x="32" y="352" width="856" height="40" rx="6" fill="#F8FAFC" stroke="{C_BORDER}"/>'
        f'  <text x="48" y="376" font-family="{FONT}" font-size="11.5" fill="{C_TEXT}">'
        '<tspan font-weight="700">Resolution (adaptive_cliff_xtc=True):</tspan> Activates Cliff-Flip + PhaVE-XTC only inside flat valleys (r5 &lt; 13.5% or s &lt; 2.35), capturing both regimes automatically.</text>'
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


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        make_architecture_svg(),
        make_cross_arch_chart(),
        make_step89_chart(),
        make_ablation_chart(),
        make_goldilocks_chart(),
    ]
    for f in files:
        print(f"Generated {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
