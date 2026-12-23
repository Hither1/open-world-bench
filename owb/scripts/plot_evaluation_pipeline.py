"""Generate the Open-World Bench evaluation pipeline overview figure (vector PDF).

Usage:
    python -m owb.scripts.plot_evaluation_pipeline
    python -m owb.scripts.plot_evaluation_pipeline --output assets/evaluation/evaluation-pipeline.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "assets" / "evaluation" / "evaluation-pipeline.pdf"

# Disciplined, calm research-paper palette: neutral slate + 3 semantic accents.
C = {
    "bg": "#FFFFFF",
    "ink": "#181C20",
    "sub": "#4B5563",
    "muted": "#6B7280",
    "line": "#CBD5E1",
    "rule": "#E5E7EB",
    "surface": "#F8FAFC",
    # Blue: Task Diagnostics
    "task": "#1A73E8",
    "task_dark": "#1557B0",
    "task_bg": "#F2F7FE",
    "task_line": "#93C5FD",
    # Indigo: Memory Diagnostics
    "mem": "#5B46E8",
    "mem_dark": "#3E2CA8",
    "mem_bg": "#F5F3FF",
    "mem_line": "#C4B5FD",
    # Warm amber: secondary curve / minor control error
    "amber": "#C26D00",
    "amber_bg": "#FFFBEB",
    "amber_line": "#FCD34D",
    # Soft crimson: harmful action marker only
    "red": "#C5221F",
    "red_bg": "#FEF2F2",
    "red_line": "#FCA5A5",
    # Green: deterministic replay verification
    "green": "#15803D",
    "green_bg": "#F0FDF4",
    "green_line": "#86EFAC",
    # Neutral slate
    "slate": "#334155",
}


def box(ax, x, y, w, h, *, fc="#FFFFFF", ec=C["line"], lw=1.1, r=0.14, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, *, color="#64748B", lw=1.6, ls="-", ms=13, zorder=6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def items(ax, x, y_top, entries, *, fs=8.0, lead_gap=0.22, line_gap=0.21, item_gap=0.11, zorder=5):
    """Draw concise bold-lead + muted-detail items."""
    y = y_top
    for entry in entries:
        if isinstance(entry, tuple):
            lead, desc = entry
            ax.text(x, y, lead, ha="left", va="top", fontsize=fs, fontweight="bold",
                    color=C["ink"], zorder=zorder)
            y -= lead_gap
            for sub in desc.split("\n"):
                ax.text(x, y, sub, ha="left", va="top", fontsize=fs - 0.45,
                        color=C["sub"], zorder=zorder)
                y -= line_gap
            y -= item_gap
        else:
            ax.text(x, y, f"•  {entry}", ha="left", va="top", fontsize=fs - 0.15,
                    color=C["sub"], zorder=zorder)
            y -= line_gap + item_gap * 0.7
    return y


def draw_timeline(ax, px, py, pw, ph):
    """Bottom-left: simple illustrative Task Diagnostics trace."""
    box(ax, px, py, pw, ph, fc="#FFFFFF", ec=C["task_line"], lw=1.1, r=0.14, zorder=2)
    ax.text(px + 0.22, py + ph - 0.16, "Task Diagnostics  ·  Episode Trace",
            fontsize=8.6, fontweight="bold", color=C["task_dark"], ha="left", va="top", zorder=5)
    ax.text(px + pw - 0.22, py + ph - 0.18, "illustrative",
            fontsize=7.3, style="italic", color=C["muted"], ha="right", va="top", zorder=5)

    ty = py + 0.98
    tx0, tx1 = px + 0.72, px + pw - 0.42
    ax.plot([tx0, tx1], [ty, ty], color="#94A3B8", lw=2.0, solid_capstyle="round", zorder=4)
    arrow(ax, tx1 - 0.15, ty, tx1 + 0.14, ty, color="#64748B", lw=1.8, ms=12, zorder=5)

    # Start dot
    ax.add_patch(Circle((tx0, ty), 0.08, fc=C["slate"], ec="#FFFFFF", lw=1.3, zorder=7))
    ax.text(tx0, ty - 0.20, "t = 0\nStart / Ckpt", fontsize=7.0, fontweight="bold",
            color=C["slate"], ha="center", va="top", zorder=6)

    # 3 clean milestones above
    milestones = [
        (px + 2.38, "M₁", "120 steps · 1.2M tok\n(Δ 120 · 1.4× ref)"),
        (px + 4.65, "M₂", "410 steps · 3.9M tok\n(Δ 290 · 2.1× ref)"),
        (px + 6.72, "M₃", "780 steps · 6.8M tok\n(Δ 370 · 1.8× ref)"),
    ]
    for mx, lbl, cap in milestones:
        ax.plot([mx, mx], [ty, ty + 0.19], color=C["task"], lw=1.3, zorder=5)
        ax.add_patch(Circle((mx, ty), 0.125, fc=C["task"], ec="#FFFFFF", lw=1.4, zorder=8))
        ax.text(mx, ty, lbl, fontsize=7.0, fontweight="bold", color="#FFFFFF",
                ha="center", va="center", zorder=9)
        box(ax, mx - 0.98, ty + 0.20, 1.96, 0.48, fc=C["task_bg"], ec=C["task_line"], lw=0.95, r=0.08, zorder=6)
        ax.text(mx, ty + 0.44, cap, fontsize=6.9, color=C["task_dark"],
                ha="center", va="center", linespacing=1.28, zorder=7)

    # 3 well-spaced local events below
    events = [
        (px + 1.95, "✕ fall_damage", C["red"], C["red_bg"], C["red_line"], 1.38),
        (px + 3.72, "· action_failed (ctrl)", C["amber"], C["amber_bg"], C["amber_line"], 1.62),
        (px + 5.82, "✕ brake_trip (repeat)", C["red"], C["red_bg"], C["red"], 1.72),
    ]
    for ex, elbl, ec, bg, bd, bw in events:
        is_ctrl = elbl.startswith("·")
        ax.plot([ex, ex], [ty, ty - 0.21], color=ec, lw=1.15, ls=":" if is_ctrl else "-", zorder=5)
        ax.add_patch(Circle((ex, ty), 0.068, fc=ec, ec="#FFFFFF", lw=1.0, zorder=8))
        box(ax, ex - bw / 2, ty - 0.58, bw, 0.34, fc=bg, ec=bd, lw=0.95, r=0.07, zorder=6)
        ax.text(ex, ty - 0.41, elbl, fontsize=7.0, fontweight="bold" if not is_ctrl else "normal",
                color=ec, ha="center", va="center", zorder=7)


def draw_accumulation_chart(ax, px, py, pw, ph):
    """Bottom-right: simple illustrative Memory-Accumulation Degradation curves."""
    box(ax, px, py, pw, ph, fc="#FFFFFF", ec=C["mem_line"], lw=1.1, r=0.14, zorder=2)
    ax.text(px + 0.22, py + ph - 0.16, "Memory Diagnostics  ·  Quality vs. Memory (M)",
            fontsize=8.6, fontweight="bold", color=C["mem_dark"], ha="left", va="top", zorder=5)
    ax.text(px + pw - 0.22, py + ph - 0.18, "fixed delay · illustrative",
            fontsize=7.2, style="italic", color=C["muted"], ha="right", va="top", zorder=5)

    gx0 = px + 0.66
    gx1 = px + pw - 0.34
    gy0 = py + 0.50
    gy1 = py + ph - 0.48
    gw, gh = gx1 - gx0, gy1 - gy0

    for frac in (0.0, 0.5, 1.0):
        yy = gy0 + frac * gh
        ax.plot([gx0, gx1], [yy, yy], color="#E5E7EB", lw=0.8, zorder=4)
        ax.text(gx0 - 0.10, yy, f"{frac:.1f}", fontsize=7.0, color=C["muted"], ha="right", va="center", zorder=5)
    ax.plot([gx0, gx0], [gy0, gy1], color="#94A3B8", lw=1.1, zorder=5)
    ax.plot([gx0, gx1], [gy0, gy0], color="#94A3B8", lw=1.1, zorder=5)

    ax.text(px + 0.20, (gy0 + gy1) / 2, "Quality", fontsize=7.5, fontweight="bold",
            color=C["sub"], ha="center", va="center", rotation=90, zorder=5)
    ax.text((gx0 + gx1) / 2, py + 0.11, "Accumulated memory volume M",
            fontsize=7.5, fontweight="bold", color=C["sub"], ha="center", va="bottom", zorder=5)

    x_levels = np.array([0.0, 0.22, 0.50, 0.76, 1.0])
    for xf, lbl in zip(x_levels, ["0", "1×", "5×", "10×", "25×"]):
        xx = gx0 + xf * gw
        ax.plot([xx, xx], [gy0 - 0.04, gy0], color="#94A3B8", lw=1.0, zorder=5)
        ax.text(xx, gy0 - 0.08, lbl, fontsize=7.0, color=C["muted"], ha="center", va="top", zorder=5)

    # Matched control reference
    ctrl_y = gy0 + 0.96 * gh
    ax.plot([gx0, gx1], [ctrl_y, ctrl_y], color="#94A3B8", lw=1.15, ls="--", zorder=5)
    ax.text(gx0 + 0.08, ctrl_y + 0.04, "matched control", fontsize=6.8, style="italic",
            color=C["muted"], ha="left", va="bottom", zorder=6)

    xs = gx0 + x_levels * gw
    y_reason = gy0 + np.array([0.86, 0.82, 0.73, 0.63, 0.51]) * gh
    y_recall = gy0 + np.array([0.83, 0.72, 0.53, 0.37, 0.23]) * gh

    ax.fill_between(xs, y_recall, y_reason, color=C["mem_bg"], alpha=0.85, zorder=4)
    ax.plot(xs, y_reason, color=C["amber"], lw=2.1, marker="D", markersize=4.4,
            markerfacecolor="#FFFFFF", markeredgewidth=1.5, zorder=7)
    ax.plot(xs, y_recall, color=C["mem"], lw=2.1, marker="o", markersize=4.6,
            markerfacecolor="#FFFFFF", markeredgewidth=1.5, zorder=7)

    ax.text(xs[2] + 0.12, y_reason[2] + 0.11, "Reasoning  Acc(M | retrieved)",
            fontsize=7.3, fontweight="bold", color=C["amber"], ha="left", va="bottom", zorder=8)
    ax.text(xs[2] - 0.08, y_recall[2] - 0.12, "Retrieval recall  R(M)",
            fontsize=7.3, fontweight="bold", color=C["mem_dark"], ha="right", va="top", zorder=8)


def draw_pipeline(output_path: Path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    W, H = 15.8, 8.8
    fig, ax = plt.subplots(figsize=(W, H), dpi=300)
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ── Header ──────────────────────────────────────────────────────────────────
    ax.text(0.42, 8.46, "Open-World Bench: Evaluation Pipeline",
            fontsize=17.0, fontweight="bold", color=C["ink"], ha="left", va="top")
    ax.text(0.42, 8.05,
            "Host-only evaluation separating Task Diagnostics from Memory Diagnostics, gated by deterministic replay.",
            fontsize=9.6, color=C["sub"], ha="left", va="top")
    ax.plot([0.42, W - 0.42], [7.78, 7.78], color=C["rule"], lw=1.0)

    # Column header helper (clean typographic headings — no nested grey walls!)
    def col_head(x, num, title):
        ax.text(x, 7.56, f"{num}   {title}", fontsize=9.0, fontweight="bold",
                color=C["slate"], ha="left", va="top", zorder=4)

    # ════════════════════════════════════════════════════════════════════════════
    # 1. TASKS & PROBES  (x: 0.42 .. 3.22, w = 2.80)
    # ════════════════════════════════════════════════════════════════════════════
    c1x, c1w = 0.42, 2.80
    col_head(c1x, "1", "TASKS & PROBES")

    # Tier 1 card (y: 5.18 .. 7.22, h = 2.04)
    box(ax, c1x, 5.18, c1w, 2.04, fc=C["surface"], ec=C["line"], lw=1.15, r=0.14)
    ax.text(c1x + 0.18, 7.04, "Tier 1 · Long Tasks", fontsize=8.8, fontweight="bold",
            color=C["ink"], ha="left", va="top")
    items(ax, c1x + 0.18, 6.68, [
        ("5 persistent worlds", "Sparshoal, Redpine, Rivetcliff,\nMinecraft, RoboCasa kitchen"),
        ("Diagnostic starts", "Checkpoint starts & 4-rung\nmemory ladder"),
    ], fs=7.8, lead_gap=0.22, line_gap=0.20, item_gap=0.12)

    # Tier 2 card (y: 3.04 .. 4.94, h = 1.90)
    box(ax, c1x, 3.04, c1w, 1.90, fc=C["surface"], ec=C["line"], lw=1.15, r=0.14)
    ax.text(c1x + 0.18, 4.76, "Tier 2 · Memory Probes", fontsize=8.8, fontweight="bold",
            color=C["ink"], ha="left", va="top")
    items(ax, c1x + 0.18, 4.40, [
        ("5 isolated dimensions", "Working, Episodic, Spatial,\nSemantic, Procedural"),
        ("Controlled sweeps", "Delay, load, lures & prior\nmemory volume M"),
    ], fs=7.8, lead_gap=0.22, line_gap=0.20, item_gap=0.12)

    # ════════════════════════════════════════════════════════════════════════════
    # 2. AGENT–WORLD LOOP  (x: 3.74 .. 6.56, w = 2.82)
    # ════════════════════════════════════════════════════════════════════════════
    c2x, c2w = 3.74, 2.82
    col_head(c2x, "2", "AGENT–WORLD LOOP")

    # Agent box (y: 5.72 .. 7.22, h = 1.50)
    box(ax, c2x, 5.72, c2w, 1.50, fc="#FFFFFF", ec=C["slate"], lw=1.2, r=0.14)
    ax.text(c2x + 0.18, 7.04, "Agent & Memory", fontsize=8.9, fontweight="bold",
            color=C["ink"], ha="left", va="top")
    items(ax, c2x + 0.18, 6.68, [
        "Model policies & memory stores",
        "Logs tokens, calls & store size M",
    ], fs=7.8, line_gap=0.25, item_gap=0.14)

    # Clean vertical loop arrows between Agent (5.72) and Simulator (4.94)
    arrow(ax, c2x + 0.92, 5.71, c2x + 0.92, 4.96, color=C["slate"], lw=1.6, ms=12)
    ax.text(c2x + 0.44, 5.33, "action", fontsize=7.6, fontweight="bold", color=C["slate"], ha="center", va="center")
    arrow(ax, c2x + 1.82, 4.96, c2x + 1.82, 5.71, color=C["slate"], lw=1.6, ms=12)
    ax.text(c2x + 2.34, 5.33, "RGB +\nsensors", fontsize=7.4, fontweight="bold", color=C["slate"], ha="center", va="center")

    # Simulator box (y: 3.78 .. 4.94, h = 1.16)
    box(ax, c2x, 3.78, c2w, 1.16, fc=C["surface"], ec=C["slate"], lw=1.2, r=0.14)
    ax.text(c2x + 0.18, 4.78, "Deterministic Simulator", fontsize=8.8, fontweight="bold",
            color=C["ink"], ha="left", va="top")
    ax.text(c2x + 0.18, 4.44, "Isolated state · fixed budgets\nEmits milestone & harm events",
            fontsize=7.6, color=C["sub"], ha="left", va="top", linespacing=1.4)

    # Sealed run trace bar (y: 3.04 .. 3.56, h = 0.52)
    arrow(ax, c2x + c2w / 2, 3.77, c2x + c2w / 2, 3.58, color="#64748B", lw=1.4, ms=11)
    box(ax, c2x, 3.04, c2w, 0.52, fc=C["amber_bg"], ec=C["amber_line"], lw=1.1, r=0.10)
    ax.text(c2x + c2w / 2, 3.30, "Run Trace  (actions, obs, prompts)",
            fontsize=7.25, fontweight="bold", color=C["amber"], ha="center", va="center")

    # ════════════════════════════════════════════════════════════════════════════
    # 3. HOST-ONLY EVALUATORS — 2 CLEAN CATEGORIES  (x: 7.22 .. 12.34, w = 5.12)
    # ════════════════════════════════════════════════════════════════════════════
    c3x, c3w = 7.22, 5.12
    col_head(c3x, "3", "HOST-ONLY EVALUATORS  (2 CATEGORIES)")

    # Top card: Category I — Task Diagnostics (y: 5.24 .. 7.22, h = 1.98)
    box(ax, c3x, 5.24, c3w, 1.98, fc=C["task_bg"], ec=C["task"], lw=1.35, r=0.14)
    box(ax, c3x + 0.18, 6.84, 2.86, 0.27, fc=C["task"], ec="none", lw=0, r=0.13, zorder=4)
    ax.text(c3x + 0.18 + 1.43, 6.975, "CATEGORY I · TASK DIAGNOSTICS",
            fontsize=7.4, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    items(ax, c3x + 0.20, 6.69, [
        ("Outcome & search", "Task success, progress (K/N), arrival steps, path/ref & revisits"),
        ("Milestone efficiency", "Cumulative & Δ steps, wall/sim time, total tokens (with reached/N)"),
        ("Local action safety", "Survival & mechanism harm, repeats (separate from ctrl errors)"),
    ], fs=7.8, lead_gap=0.20, line_gap=0.19, item_gap=0.075)

    # Bottom card: Category II — Memory Diagnostics (y: 3.04 .. 5.02, h = 1.98)
    box(ax, c3x, 3.04, c3w, 1.98, fc=C["mem_bg"], ec=C["mem"], lw=1.35, r=0.14)
    box(ax, c3x + 0.18, 4.64, 3.12, 0.27, fc=C["mem"], ec="none", lw=0, r=0.13, zorder=4)
    ax.text(c3x + 0.18 + 1.56, 4.775, "CATEGORY II · MEMORY DIAGNOSTICS",
            fontsize=7.4, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    items(ax, c3x + 0.20, 4.49, [
        ("Isolation & dimensions", "Memory ladder gaps & 5D probes (− matched control, window ≤ 6)"),
        ("Write / read / use", "Stored vs. retrieved (recall, SNR) vs. applied (Acc | retrieved)"),
        ("Accumulation degradation", "Retrieval R(M) vs. reasoning Acc(M | retrieved) as M grows; stale errors"),
    ], fs=7.75, lead_gap=0.20, line_gap=0.19, item_gap=0.075)

    # ════════════════════════════════════════════════════════════════════════════
    # 4. VERIFY & REPORT  (x: 12.98 .. 15.38, w = 2.40)
    # ════════════════════════════════════════════════════════════════════════════
    c4x, c4w = 12.98, 2.40
    col_head(c4x, "4", "VERIFY & REPORT")

    # Replay Gate card (y: 5.24 .. 7.22, h = 1.98)
    box(ax, c4x, 5.24, c4w, 1.98, fc=C["green_bg"], ec=C["green"], lw=1.35, r=0.14)
    ax.text(c4x + 0.18, 7.04, "Replay Verified ✓", fontsize=9.0, fontweight="bold",
            color=C["green"], ha="left", va="top")
    items(ax, c4x + 0.18, 6.66, [
        "Zero-API action replay",
        "Checks digests & scores",
        "Verifies milestones & harm",
        "Seals run checksums",
    ], fs=7.8, line_gap=0.24, item_gap=0.09)

    # Arrow Replay -> Reports
    arrow(ax, c4x + c4w / 2, 5.22, c4x + c4w / 2, 4.78, color=C["green"], lw=1.6, ms=12)
    ax.text(c4x + c4w / 2 + 0.10, 5.00, "verified only", fontsize=7.2, fontweight="bold",
            color=C["green"], ha="left", va="center")

    # Grouped Reports card (y: 3.04 .. 4.74, h = 1.70)
    box(ax, c4x, 3.04, c4w, 1.70, fc="#FFFFFF", ec=C["slate"], lw=1.2, r=0.14)
    ax.text(c4x + 0.18, 4.56, "Grouped Reports", fontsize=9.0, fontweight="bold",
            color=C["ink"], ha="left", va="top")
    items(ax, c4x + 0.18, 4.20, [
        "Grouped by task & budget",
        "Excludes infra failures",
        "Separate Task & Memory",
    ], fs=7.75, line_gap=0.26, item_gap=0.10)

    # ════════════════════════════════════════════════════════════════════════════
    # CLEAN FLOW CONNECTORS (simple orthogonal forks, zero clutter)
    # ════════════════════════════════════════════════════════════════════════════
    # Stage 1 -> Simulator
    x12 = 3.48
    ax.plot([c1x + c1w, x12], [6.20, 6.20], color="#64748B", lw=1.5, zorder=5)
    ax.plot([c1x + c1w, x12], [3.99, 3.99], color="#64748B", lw=1.5, zorder=5)
    ax.plot([x12, x12], [3.99, 6.20], color="#64748B", lw=1.5, zorder=5)
    arrow(ax, x12, 4.36, c2x - 0.02, 4.36, color="#64748B", lw=1.7, ms=13)

    # Run Trace -> Stage 3 (clean fork into Category I & Category II)
    x23 = 6.89
    ax.plot([c2x + c2w, x23], [3.30, 3.30], color="#64748B", lw=1.6, zorder=5)
    ax.plot([x23, x23], [3.30, 6.23], color="#64748B", lw=1.6, zorder=5)
    arrow(ax, x23, 6.23, c3x - 0.02, 6.23, color=C["task"], lw=1.7, ms=13)
    arrow(ax, x23, 4.03, c3x - 0.02, 4.03, color=C["mem"], lw=1.7, ms=13)

    # Stage 3 -> Stage 4 (clean merge into Replay Verification)
    x34 = 12.66
    ax.plot([c3x + c3w, x34], [6.23, 6.23], color=C["task"], lw=1.5, zorder=5)
    ax.plot([c3x + c3w, x34], [4.03, 4.03], color=C["mem"], lw=1.5, zorder=5)
    ax.plot([x34, x34], [4.03, 6.23], color=C["green"], lw=1.6, zorder=5)
    arrow(ax, x34, 6.23, c4x - 0.02, 6.23, color=C["green"], lw=1.7, ms=13)

    # ════════════════════════════════════════════════════════════════════════════
    # BOTTOM STRIP: TWO CLEAN ILLUSTRATIVE VISUALS  (y: 0.34 .. 2.54)
    # ════════════════════════════════════════════════════════════════════════════
    ax.plot([0.42, W - 0.42], [2.76, 2.76], color=C["rule"], lw=1.0)
    draw_timeline(ax, 0.42, 0.34, 8.20, 2.22)
    draw_accumulation_chart(ax, 8.90, 0.34, 6.48, 2.22)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = output_path.suffix.lstrip(".").lower() or "pdf"
    save_kwargs = dict(bbox_inches="tight", pad_inches=0.14)
    if fmt == "png":
        save_kwargs["dpi"] = 220
    fig.savefig(output_path, format=fmt, **save_kwargs)
    written = [output_path]
    if fmt == "pdf":
        png_path = output_path.with_suffix(".png")
        fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight", pad_inches=0.14)
        written.append(png_path)
    plt.close(fig)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    for out in draw_pipeline(args.output):
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
