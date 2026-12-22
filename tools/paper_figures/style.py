"""Shared ICML 2027 visual theme and layout helpers for Open-World Bench figures.

Palette and typography are matched directly to
``open-world-bench/owb/scripts/plot_evaluation_pipeline.py`` so every figure in the
paper shares one cohesive, calm, colorblind-friendly visual identity.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Exact ICML two-column print widths (inches)
ICML_COL_W = 3.25
ICML_FULL_W = 6.75

# Core semantic palette (matched to plot_evaluation_pipeline.py)
C = {
    "bg": "#FFFFFF",
    "ink": "#181C20",
    "sub": "#4B5563",
    "muted": "#6B7280",
    "line": "#CBD5E1",
    "rule": "#E5E7EB",
    "surface": "#F8FAFC",
    # Blue: Task Diagnostics / Primary highlight
    "task": "#1A73E8",
    "task_dark": "#1557B0",
    "task_bg": "#F2F7FE",
    "task_line": "#93C5FD",
    # Indigo: Memory Diagnostics / Retrieval
    "mem": "#5B46E8",
    "mem_dark": "#3E2CA8",
    "mem_bg": "#F5F3FF",
    "mem_line": "#C4B5FD",
    # Warm amber: Reasoning / Secondary series
    "amber": "#C26D00",
    "amber_bg": "#FFFBEB",
    "amber_line": "#FCD34D",
    # Soft crimson: Harm / Error / Cliff
    "red": "#C5221F",
    "red_bg": "#FEF2F2",
    "red_line": "#FCA5A5",
    # Emerald green: Replay verified / Oracle / Perfect
    "green": "#15803D",
    "green_bg": "#F0FDF4",
    "green_line": "#86EFAC",
    # Supporting accents (colorblind-safe separation)
    "teal": "#0F766E",
    "teal_bg": "#F0FDFA",
    "teal_line": "#99F6E4",
    "plum": "#7E22CE",
    "rose": "#BE185D",
    "slate": "#334155",
    "slate_light": "#94A3B8",
}

# Consistent per-agent styles for calibration-v1 scripted agents
CALIBRATION_STYLES = {
    "perfect": {"label": "Perfect", "color": C["green"], "ls": "-", "marker": "o", "lw": 1.8},
    "window:24": {"label": "Window (24)", "color": C["task"], "ls": "-", "marker": "s", "lw": 1.7},
    "span:3": {"label": "Span (3)", "color": C["amber"], "ls": "--", "marker": "D", "lw": 1.6},
    "window:6": {"label": "Window (6)", "color": C["mem"], "ls": "-.", "marker": "^", "lw": 1.6},
    "none": {"label": "None (0)", "color": C["slate_light"], "ls": ":", "marker": "x", "lw": 1.5},
}

# Consistent per-method styles for OWB's 10 memory baseline arms
METHOD_STYLES = {
    "none": {"label": "No memory", "short": "None", "color": "#64748B", "marker": "o", "ls": ":"},
    "dc": {"label": "Dynamic Cheatsheet", "short": "DC", "color": "#1A73E8", "marker": "s", "ls": "-"},
    "ace": {"label": "ACE", "short": "ACE", "color": "#0284C7", "marker": "^", "ls": "--"},
    "rbank": {"label": "ReasoningBank", "short": "RBank", "color": "#5B46E8", "marker": "D", "ls": "-"},
    "amem": {"label": "A-MEM", "short": "A-MEM", "color": "#9333EA", "marker": "v", "ls": "-."},
    "mem0": {"label": "Mem0", "short": "Mem0", "color": "#C26D00", "marker": "P", "ls": "--"},
    "sash": {"label": "SASH", "short": "SASH", "color": "#0F766E", "marker": "X", "ls": "-"},
    "mirix": {"label": "MIRIX", "short": "MIRIX", "color": "#15803D", "marker": "h", "ls": "-"},
    "prolong": {"label": "PRO-LONG", "short": "PRO-LONG", "color": "#BE185D", "marker": "*", "ls": "-"},
    "vista": {"label": "VISTA", "short": "VISTA", "color": "#C5221F", "marker": "p", "ls": "-."},
}

DIMENSIONS = ("working", "episodic", "spatial", "semantic", "procedural")
DIMENSION_LABELS = {
    "working": "Working",
    "episodic": "Episodic",
    "spatial": "Spatial",
    "semantic": "Semantic",
    "procedural": "Procedural",
}

LADDER_RUNGS = (
    ("observation_only", "R0: Obs.\nOnly", C["slate"]),
    ("perception_oracle", "R1: Percep.\nOracle", C["task"]),
    ("perfect_recall", "R2: Perfect\nRecall", C["mem"]),
    ("goal_location", "R3: Goal\nLocation", C["green"]),
)


def apply_icml_style() -> None:
    """Configure global Matplotlib rcParams for crisp ICML vector PDFs."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Helvetica", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.facecolor": C["bg"],
        "figure.facecolor": C["bg"],
        "savefig.facecolor": C["bg"],
        "axes.edgecolor": C["line"],
        "axes.linewidth": 0.85,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelcolor": C["ink"],
        "xtick.color": C["sub"],
        "ytick.color": C["sub"],
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": C["rule"],
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "legend.fontsize": 7.0,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": C["rule"],
        "legend.framealpha": 0.94,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.2,
    })


def clean_axis(ax, *, ygrid: bool = True, xgrid: bool = False) -> None:
    """Apply clean publication axis framing (no top/right spines, light grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C["slate_light"])
    ax.spines["bottom"].set_color(C["slate_light"])
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, color=C["rule"], lw=0.7)
    if xgrid:
        ax.xaxis.grid(True, color=C["rule"], lw=0.7)


def draw_box(ax, x, y, w, h, *, fc="#FFFFFF", ec=C["line"], lw=1.0, r=0.10, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, x1, y1, x2, y2, *, color="#64748B", lw=1.3, ls="-", ms=10, zorder=6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def add_illustrative_badge(fig, text: str = "illustrative", *, y: float = -0.10, show: bool = False) -> None:
    """Optionally stamp an illustrative tag (disabled by default to keep figures clean)."""
    if not show:
        return
    fig.text(
        0.99, y, text,
        ha="right", va="top", fontsize=6.1, style="italic",
        color=C["muted"],
    )


def save_figure(fig, out_pdf: Path, *, png_dpi: int = 300, tight: bool = True) -> tuple[Path, Path]:
    """Save both vector PDF (for LaTeX) and 300-DPI PNG (for quick preview)."""
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png = out_pdf.with_suffix(".png")
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.04} if tight else {}
    fig.savefig(out_pdf, format="pdf", **kwargs)
    fig.savefig(out_png, format="png", dpi=png_dpi, **kwargs)
    plt.close(fig)
    return out_pdf, out_png
