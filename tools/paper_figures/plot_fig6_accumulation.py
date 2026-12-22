"""Figure 6: Memory Accumulation Degradation vs. Stored Memory Volume M.

Plots fixed-delay sweeps over accumulated memory volume M (e.g., 0, 1x, 5x, 10x, 25x):
  - Panel (a): Retrieval Recall R(M) vs. Conditional Reasoning Acc(M | retrieved)
               across memory methods, with matched-control ceiling.
  - Panel (b): Stale-belief & distractor-interference error rate as M grows.

Reads any JSON matching ``scripts/schemas/accumulation_example.json`` via ``--input``.
If omitted, renders ``scripts/schemas/accumulation_example.json`` with an illustrative badge.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loaders import DEFAULT_PAPER_FIGS_DIR, load_accumulation_json
from style import (
    C,
    ICML_FULL_W,
    METHOD_STYLES,
    add_illustrative_badge,
    apply_icml_style,
    clean_axis,
    save_figure,
)

DEFAULT_SCHEMA = Path(__file__).resolve().parent / "schemas" / "accumulation_example.json"


def plot_fig6(data: dict, out_pdf: Path) -> tuple[Path, Path]:
    apply_icml_style()
    meta = data.get("meta", {})
    methods = data["methods"]
    vol_labels = meta.get("volumes_label", ["0", "1×", "5×", "10×", "25×"])
    vol_labels = [v.replace("x", "×") for v in vol_labels]
    ctrl = meta.get("matched_control")
    illustrative = bool(meta.get("illustrative", False))

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(ICML_FULL_W, 2.50), dpi=300,
        gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.30},
    )

    xs = np.arange(len(vol_labels))

    # Panel (a): R(M) (solid circles) and Acc(M | retrieved) (dashed diamonds) per method
    if ctrl is not None:
        ax_a.axhline(ctrl, color=C["slate_light"], ls="--", lw=1.05, zorder=1)
        ax_a.text(xs[-1], ctrl + 0.015, f"matched control ({ctrl:.2f})",
                  ha="right", va="bottom", fontsize=6.0, style="italic", color=C["muted"])

    for mkey, mdata in methods.items():
        st = METHOD_STYLES.get(mkey, {"label": mdata.get("label", mkey), "short": mkey, "color": C["slate"], "marker": "o"})
        col = st["color"]
        rec = np.asarray(mdata["recall"], dtype=float)
        acc = np.asarray(mdata["acc_given_retrieved"], dtype=float)
        rec_se = np.asarray(mdata.get("recall_se", np.zeros_like(rec)), dtype=float)

        ax_a.plot(
            xs, rec, color=col, ls="-", marker=st["marker"], lw=1.7,
            markersize=4.0, markerfacecolor="#FFFFFF", markeredgewidth=1.2,
            label=st.get("short", mdata.get("label", mkey)), zorder=4,
        )
        if np.any(rec_se > 0):
            ax_a.fill_between(xs, np.clip(rec - rec_se, 0, 1), np.clip(rec + rec_se, 0, 1),
                              color=col, alpha=0.10, lw=0, zorder=2)

        ax_a.plot(
            xs, acc, color=col, ls=":", marker=None, lw=1.15, alpha=0.82, zorder=3,
        )

    # Style key inside Panel (a) distinguishing solid R(M) vs dotted Acc(M|retrieved)
    ax_a.plot([], [], color=C["ink"], ls="-", lw=1.6, marker="o", markersize=3.5,
              markerfacecolor="#FFFFFF", label="Solid: Recall R(M)")
    ax_a.plot([], [], color=C["ink"], ls=":", lw=1.2, label="Dotted: Acc(M | retr.)")

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(vol_labels)
    ax_a.set_ylim(0.0, 1.08)
    ax_a.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_xlabel("Accumulated Memory Volume M (fixed delay)")
    ax_a.set_ylabel("Quality Score")
    ax_a.set_title("(a) Recall R(M) vs. Reasoning", loc="left", pad=6)
    clean_axis(ax_a, ygrid=True)

    # Panel (b): Stale / interference error rate as M grows
    for mkey, mdata in methods.items():
        if "stale_error_rate" not in mdata:
            continue
        st = METHOD_STYLES.get(mkey, {"label": mdata.get("label", mkey), "short": mkey, "color": C["slate"], "marker": "o"})
        err = np.asarray(mdata["stale_error_rate"], dtype=float)
        ax_b.plot(
            xs, err, color=st["color"], ls="-", marker=st["marker"], lw=1.7,
            markersize=4.0, markerfacecolor="#FFFFFF", markeredgewidth=1.2, zorder=4,
        )

    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(vol_labels)
    ax_b.set_ylim(0.0, 0.62)
    ax_b.set_yticks([0.0, 0.15, 0.30, 0.45, 0.60])
    ax_b.set_yticklabels(["0%", "15%", "30%", "45%", "60%"])
    ax_b.set_xlabel("Accumulated Memory Volume M (fixed delay)")
    ax_b.set_ylabel("Stale / Interference Error Rate")
    ax_b.set_title("(b) Stale & Interference Errors", loc="left", pad=6)
    clean_axis(ax_b, ygrid=True)

    # Shared top legend
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.50, 1.10),
        ncol=min(len(labels), 7), frameon=False, fontsize=6.3,
        handlelength=1.5, columnspacing=0.85,
    )

    if illustrative:
        add_illustrative_badge(fig)

    return save_figure(fig, out_pdf, tight=True)


def main():
    p = argparse.ArgumentParser(description="Generate Figure 6 (Memory Accumulation Degradation).")
    p.add_argument("--input", type=Path, default=DEFAULT_SCHEMA, help="Path to accumulation sweep JSON.")
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig6_accumulation.pdf")
    args = p.parse_args()
    data = load_accumulation_json(args.input)
    pdf, png = plot_fig6(data, args.output)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
