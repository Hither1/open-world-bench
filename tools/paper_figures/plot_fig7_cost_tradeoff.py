"""Bonus Figure (Sec. 5.3): Tier-1 Milestone Progress vs. Compute & Memory Overhead.

Plots REAL replay-verified numbers from the Wildlands Task A seed-7 memory-baseline pilot
(GPT-6.1-Sol, 400 decisions / 10 h budget, documented in ``open-world-bench/README.md``),
or any multi-seed Tier-1 summary JSON matching ``scripts/schemas/tier1_summary_example.json``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loaders import DEFAULT_PAPER_FIGS_DIR, load_tier1_summary_json
from style import (
    C,
    ICML_FULL_W,
    METHOD_STYLES,
    apply_icml_style,
    clean_axis,
    save_figure,
)

DEFAULT_JSON = Path(__file__).resolve().parent / "schemas" / "tier1_summary_example.json"


def plot_fig7(data: dict, out_pdf: Path) -> tuple[Path, Path]:
    apply_icml_style()
    meta = data["meta"]
    runs = data["runs"]
    total_ms = int(meta.get("total_milestones", 12))

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(ICML_FULL_W, 2.42), dpi=300,
        gridspec_kw={"width_ratios": [1.12, 1.15], "wspace": 0.38},
    )

    # Panel (a): Milestones reached vs. Wall-clock hours (bubble size ~ agent input tokens)
    for r in runs:
        m = r["method"]
        st = METHOD_STYLES.get(m, {"short": m, "color": C["slate"], "marker": "o"})
        wall_h = r["wall_s"] / 3600.0
        ms = r["milestones"]
        tok_m = r["agent_tokens_m"]
        sz = 28 + 11.0 * tok_m
        ax_a.scatter(
            wall_h, ms, s=sz, color=st["color"], edgecolor="#FFFFFF", lw=0.9, alpha=0.92, zorder=4,
        )
        # Smart non-overlapping label offsets
        dx, dy, ha = 0.22, 0.14, "left"
        if wall_h > 8.0:
            dx, dy, ha = -0.25, 0.18, "right"
        elif m == "ace":
            dx, dy, ha = 0.20, -0.24, "left"
        elif m == "rbank":
            dx, dy, ha = 0.22, -0.18, "left"
        elif m == "none":
            dx, dy, ha = 0.0, 0.28, "center"
        lbl = f"{st.get('short', m)} ({tok_m:.1f}M)"
        if r.get("stop") == "wall time":
            lbl += "\n[10h cap @ 276 dec]"
        ax_a.text(wall_h + dx, ms + dy, lbl, fontsize=6.1, fontweight="bold",
                  color=st["color"], ha=ha, va="center", zorder=6)

    ax_a.axvline(10.0, color=C["red"], ls="--", lw=0.9, alpha=0.65, zorder=2)
    ax_a.text(9.85, 3.65, "10h cap", fontsize=5.8, color=C["red"], ha="right", va="top", style="italic")
    ax_a.set_xlim(0.5, 10.9)
    ax_a.set_ylim(0.3, 3.85)
    ax_a.set_yticks([1, 2, 3])
    ax_a.set_yticklabels([f"{k}/{total_ms}" for k in (1, 2, 3)])
    ax_a.set_xlabel("Wall-Clock Time (hours)")
    ax_a.set_ylabel("Milestones Reached")
    ax_a.set_title("(a) Progress vs. Wall Time (size ∝ tokens)", loc="left", pad=6)
    clean_axis(ax_a, ygrid=True, xgrid=True)

    # Panel (b): Auxiliary Memory LLM Calls (log-like / symlog bar chart)
    ordered = sorted(runs, key=lambda r: r["memory_calls"])
    ys = np.arange(len(ordered))
    for yi, r in enumerate(ordered):
        m = r["method"]
        st = METHOD_STYLES.get(m, {"short": m, "color": C["slate"]})
        calls = r["memory_calls"]
        # Use +1 display floor on symlog so 0 is cleanly labeled
        ax_b.barh(yi, calls, height=0.56, color=st["color"], alpha=0.88, edgecolor="#FFFFFF", lw=0.6, zorder=3)
        x_txt = max(calls, 1.0) * 1.18 if calls > 0 else 0.7
        ax_b.text(x_txt, yi, f"{calls:,d} calls  ({r['milestones']}/{total_ms})",
                  va="center", ha="left", fontsize=6.2, fontweight="bold", color=C["ink"])

    ax_b.set_xscale("symlog", linthresh=10)
    ax_b.set_xlim(0, 4200)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([METHOD_STYLES.get(r["method"], {}).get("short", r["method"]) for r in ordered],
                         fontweight="bold")
    ax_b.set_xlabel("Auxiliary Memory LLM Calls (symlog scale)")
    ax_b.set_title("(b) Memory-Loop Call Overhead", loc="left", pad=6)
    clean_axis(ax_b, ygrid=False, xgrid=True)

    return save_figure(fig, out_pdf, tight=True)


def main():
    p = argparse.ArgumentParser(description="Generate Tier-1 Progress vs. Memory Cost Figure.")
    p.add_argument("--input", type=Path, default=DEFAULT_JSON)
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig7_cost_tradeoff.pdf")
    args = p.parse_args()
    data = load_tier1_summary_json(args.input)
    pdf, png = plot_fig7(data, args.output)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
