"""Figure 5: Memory Ladder Gap Decomposition (Checkpoint Starts).

Decomposes failure on identical checkpoint starts across the four rungs:
  R0: observation_only  ->  R1: perception_oracle  (Perception gap Δ1-0)
  R1: perception_oracle ->  R2: perfect_recall     (Memory gap Δ2-1)
  R2: perfect_recall    ->  R3: goal_location      (Exploration gap Δ3-2)
  Residual at R3                                   (Post-arrival execution / procedure)

Reads real ``checkpoint-report.json`` (``--report-json``) or raw run directories
(``--ladder-runs``). Pass ``--demo`` for an illustrative template preview.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loaders import DEFAULT_PAPER_FIGS_DIR, load_ladder_data
from style import (
    C,
    ICML_FULL_W,
    LADDER_RUNGS,
    add_illustrative_badge,
    apply_icml_style,
    clean_axis,
    save_figure,
)

DEMO_LADDER = {
    "subtitle": "Illustrative checkpoint-start decomposition",
    "splits": {
        "known": {
            "observation_only":  {"next_rate": 0.14, "reach_rate": 0.28, "n": 18},
            "perception_oracle": {"next_rate": 0.25, "reach_rate": 0.42, "n": 18},
            "perfect_recall":    {"next_rate": 0.56, "reach_rate": 0.74, "n": 18},
            "goal_location":     {"next_rate": 0.78, "reach_rate": 0.94, "n": 18},
        },
        "unseen": {
            "observation_only":  {"next_rate": 0.08, "reach_rate": 0.18, "n": 12},
            "perception_oracle": {"next_rate": 0.17, "reach_rate": 0.30, "n": 12},
            "perfect_recall":    {"next_rate": 0.21, "reach_rate": 0.34, "n": 12},
            "goal_location":     {"next_rate": 0.72, "reach_rate": 0.91, "n": 12},
        },
    },
}


def plot_fig5(data: dict, out_pdf: Path, *, illustrative: bool = False) -> tuple[Path, Path]:
    apply_icml_style()
    splits = data["splits"]
    has_split = bool(splits.get("known")) and bool(splits.get("unseen"))
    primary_split = splits["known"] if has_split else splits["all"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(ICML_FULL_W, 2.55), dpi=300,
        gridspec_kw={"width_ratios": [1.22, 1.12], "wspace": 0.38},
    )

    rung_keys = [k for k, _, _ in LADDER_RUNGS]
    rung_labels = [lbl for _, lbl, _ in LADDER_RUNGS]
    rung_colors = [col for _, _, col in LADDER_RUNGS]

    # Panel (a): Next-milestone rate vs. Reach rate across rungs (with Δ gap brackets)
    xs = np.arange(len(rung_keys))
    next_vals = [primary_split.get(k, {}).get("next_rate", 0.0) for k in rung_keys]
    reach_vals = [primary_split.get(k, {}).get("reach_rate") for k in rung_keys]
    has_reach = any(v is not None for v in reach_vals)

    w = 0.34 if has_reach else 0.50
    for i, (nv, col) in enumerate(zip(next_vals, rung_colors)):
        x_next = xs[i] - w / 2 if has_reach else xs[i]
        ax_a.bar(
            x_next, nv, width=w * 0.92, color=col, edgecolor="#FFFFFF", lw=0.6,
            label="Next milestone done" if i == 0 else None, zorder=3,
        )
        ax_a.text(x_next, nv + 0.02, f"{nv:.2f}", ha="center", va="bottom",
                  fontsize=6.4, fontweight="bold", color=C["ink"])

        if has_reach and reach_vals[i] is not None:
            rv = reach_vals[i]
            x_reach = xs[i] + w / 2
            ax_a.bar(
                x_reach, rv, width=w * 0.92, color=col, alpha=0.30,
                edgecolor=col, lw=0.9, hatch="///",
                label="Site reached (arrival)" if i == 0 else None, zorder=3,
            )
            ax_a.text(x_reach, rv + 0.02, f"{rv:.2f}", ha="center", va="bottom",
                      fontsize=6.1, color=C["sub"])

    # Annotate Δ gaps between consecutive rungs on next-milestone rate
    gap_specs = [
        (0, 1, "Percep.\nΔ₁₋₀", C["task_dark"]),
        (1, 2, "Memory\nΔ₂₋₁", C["mem_dark"]),
        (2, 3, "Explor.\nΔ₃₋₂", C["green"]),
    ]
    for i0, i1, glbl, gcol in gap_specs:
        delta = next_vals[i1] - next_vals[i0]
        y_top = max(next_vals[i0], next_vals[i1],
                    (reach_vals[i0] or 0) if has_reach else 0,
                    (reach_vals[i1] or 0) if has_reach else 0)
        y_arc = min(y_top + 0.11, 1.07)
        x_mid = 0.5 * (xs[i0] + xs[i1])
        ax_a.annotate(
            f"{glbl}\n{delta:+.2f}",
            xy=(x_mid, y_arc), ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=gcol,
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=gcol, lw=0.75, alpha=0.95),
            zorder=7,
        )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(rung_labels, fontsize=6.6)
    ax_a.set_ylim(0.0, 1.18)
    ax_a.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_ylabel("Fraction of Checkpoint Starts")
    panel_a_title = "(a) Ladder Rungs (Known Segments)" if has_split else "(a) Ladder Rungs (All Segments)"
    ax_a.set_title(panel_a_title, loc="left", pad=6)
    clean_axis(ax_a, ygrid=True)
    if has_reach:
        ax_a.legend(loc="upper left", fontsize=6.3, frameon=True, handlelength=1.4)

    # Panel (b): Stacked gap attribution comparing Known vs. Unseen segments
    groups = [("Known /\nEarlier Op.", splits["known"]), ("Unseen\nSites", splits["unseen"])] if has_split else [("All\nStarts", splits["all"])]
    comp_specs = [
        ("Base (Obs. Only)", C["slate"]),
        ("Perception Gap (Δ₁₋₀)", C["task"]),
        ("Memory Gap (Δ₂₋₁)", C["mem"]),
        ("Exploration Gap (Δ₃₋₂)", C["green"]),
        ("Post-Arrival / Control", C["rule"]),
    ]

    gy = np.arange(len(groups))
    for gi, (glbl, gdict) in enumerate(groups):
        r0 = gdict.get("observation_only", {}).get("next_rate", 0.0)
        r1 = gdict.get("perception_oracle", {}).get("next_rate", r0)
        r2 = gdict.get("perfect_recall", {}).get("next_rate", r1)
        r3 = gdict.get("goal_location", {}).get("next_rate", r2)
        parts = [
            max(0.0, r0),
            max(0.0, r1 - r0),
            max(0.0, r2 - r1),
            max(0.0, r3 - r2),
            max(0.0, 1.0 - max(r0, r1, r2, r3)),
        ]
        left = 0.0
        for (clbl, ccol), val in zip(comp_specs, parts):
            ax_b.barh(
                gi, val, left=left, height=0.46,
                color=ccol, edgecolor="#FFFFFF", lw=0.7,
                label=clbl if gi == 0 else None, zorder=3,
            )
            if val >= 0.11:
                txt_col = C["ink"] if ccol == C["rule"] else "#FFFFFF"
                ax_b.text(left + val / 2, gi, f"{val*100:.0f}%",
                          ha="center", va="center", fontsize=6.5, fontweight="bold", color=txt_col, zorder=5)
            left += val

    ax_b.set_yticks(gy)
    ax_b.set_yticklabels([g[0] for g in groups], fontweight="bold", fontsize=7.0)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_b.set_xlabel("Share of Checkpoint Outcomes")
    ax_b.set_title("(b) Failure Attribution", loc="left", pad=6)
    clean_axis(ax_b, ygrid=False, xgrid=True)
    ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.25),
        ncol=2, frameon=False, fontsize=6.2, handlelength=1.2, columnspacing=0.8,
    )

    if illustrative:
        add_illustrative_badge(fig, y=-0.27)

    return save_figure(fig, out_pdf, tight=True)


def main():
    p = argparse.ArgumentParser(description="Generate Figure 5 (Memory Ladder Gap Decomposition).")
    p.add_argument("--report-json", type=Path, default=None, help="Path to checkpoint-report.json.")
    p.add_argument("--ladder-runs", type=Path, nargs="*", default=[], help="Raw checkpoint run directories.")
    p.add_argument("--demo", action="store_true", help="Render illustrative template preview.")
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig5_memory_ladder.pdf")
    args = p.parse_args()

    if args.report_json is not None or args.ladder_runs:
        data = load_ladder_data(report_json=args.report_json, run_dirs=args.ladder_runs or None)
        pdf, png = plot_fig5(data, args.output, illustrative=False)
    else:
        pdf, png = plot_fig5(DEMO_LADDER, args.output, illustrative=True)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
