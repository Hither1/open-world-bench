"""Figure 4: Parametric Knob Sweeps Across All Five Tier-2 Memory Dimensions.

Plots REAL verified ``calibration-v1`` sweeps (420 guided episodes, 2,100 scripted tests,
12 instances per knob level) from ``open-world-bench/assets/evaluation/memory-probes/calibration-v1/calibration.json``.
Optionally overlays verified neural memory-method runs passed via ``--probe-runs``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loaders import (
    DEFAULT_PAPER_FIGS_DIR,
    extract_calibration_sweep,
    load_calibration_json,
    load_verified_probe_runs,
    resolve_owb_root,
)
from style import (
    C,
    CALIBRATION_STYLES,
    ICML_FULL_W,
    METHOD_STYLES,
    apply_icml_style,
    clean_axis,
    save_figure,
)

PANELS = [
    ("working", "load", "(a) Working", "Code load (digits)", "span=3 cliff"),
    ("episodic", "delay", "(b) Episodic", "Travel delay (kf)", "window:24 decay"),
    ("spatial", "route", "(c) Spatial", "Route length (courts)", "win:6 > 6 kf"),
    ("semantic", "exposures", "(d) Semantic", "Demo exposures", "0 = carry only"),
    ("procedural", "steps", "(e) Procedural", "Procedure steps", "span=3 cliff"),
]

AGENT_ORDER = ["perfect", "window:24", "span:3", "window:6", "none"]


def plot_fig4(
    owb_root: Path,
    out_pdf: Path,
    *,
    probe_runs: list[Path] | None = None,
) -> tuple[Path, Path]:
    apply_icml_style()
    cal = load_calibration_json(owb_root)

    overlay_rows = load_verified_probe_runs(probe_runs) if probe_runs else []

    fig, axes = plt.subplots(
        1, 5, figsize=(ICML_FULL_W, 2.08), dpi=300, sharey=True,
        gridspec_kw={"wspace": 0.14},
    )

    for idx, (ax, (fam, knob, title, xlabel, note)) in enumerate(zip(axes, PANELS)):
        sweep = extract_calibration_sweep(cal, fam, knob)

        # Plot chance curve/line first (use uniform x-spacing for episodic delay so 0 & 8 don't crowd)
        ref_rows = sweep.get("perfect") or next(iter(sweep.values()))
        xs_num = [float(r["level"]) for r in ref_rows]
        use_ordinal = (fam == "episodic" and knob == "delay")
        x_map = {v: (float(i) if use_ordinal else v) for i, v in enumerate(xs_num)}
        xs_plot = [x_map[v] for v in xs_num]
        chances = [float(r["chance"]) for r in ref_rows if r.get("chance") is not None]
        if len(chances) == len(xs_num) and max(chances) > 0.02:
            ax.plot(xs_plot, chances, color=C["slate_light"], ls=":", lw=1.0, zorder=1,
                    label="Chance" if idx == 1 else None)

        # Plot scripted calibration agents (real data with ±1 SE shaded bands)
        for agent in AGENT_ORDER:
            rows = sweep.get(agent, [])
            if not rows:
                continue
            st = CALIBRATION_STYLES[agent]
            xs = np.array([x_map[float(r["level"])] for r in rows])
            ys = np.array([float(r["mean"]) for r in rows])
            ses = np.array([float(r.get("se", 0.0)) for r in rows])
            ax.plot(
                xs, ys,
                color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"],
                markersize=3.6, markerfacecolor="#FFFFFF", markeredgewidth=1.2,
                label=st["label"] if idx == 0 else None,
                zorder=4 if agent == "perfect" else 3,
            )
            if np.any(ses > 0):
                ax.fill_between(
                    xs, np.clip(ys - ses, 0, 1), np.clip(ys + ses, 0, 1),
                    color=st["color"], alpha=0.10, lw=0, zorder=2,
                )

        # Optional neural memory-method overlay from verified probe_runner directories
        if overlay_rows:
            methods = sorted({r["memory_method"] for r in overlay_rows if r["family"] == fam and not r["control"]})
            for m in methods:
                m_rows = [
                    r for r in overlay_rows
                    if r["family"] == fam and not r["control"] and r["memory_method"] == m
                    and knob in r["knobs"] and r["mean"] is not None
                ]
                m_rows.sort(key=lambda r: float(r["knobs"][knob]))
                if not m_rows:
                    continue
                mst = METHOD_STYLES.get(m, {"label": m, "color": C["ink"], "marker": "o", "ls": "-"})
                mx = [x_map.get(float(r["knobs"][knob]), float(r["knobs"][knob])) for r in m_rows]
                my = [float(r["mean"]) for r in m_rows]
                mse = [float(r["se"]) for r in m_rows]
                ax.errorbar(
                    mx, my, yerr=mse, color=mst["color"], ls="-", marker=mst["marker"],
                    lw=1.7, markersize=4.0, capsize=2.0,
                    label=mst.get("short", m) if idx == 0 else None, zorder=6,
                )

        # Clean panel-specific subtle callout
        if fam == "working":
            ax.axvline(3.5, color=C["amber"], ls="--", lw=0.8, alpha=0.65, zorder=2)
            ax.text(3.65, 0.56, note, fontsize=5.8, color=C["amber"], style="italic", ha="left", va="center")
        elif fam == "spatial":
            ax.axvline(1.5, color=C["mem"], ls="--", lw=0.8, alpha=0.65, zorder=2)
            ax.text(1.65, 0.42, note, fontsize=5.8, color=C["mem_dark"], style="italic", ha="left", va="center")
        elif fam == "semantic":
            ax.axvspan(-0.25, 0.35, color=C["amber_bg"], alpha=0.85, zorder=0)
            ax.text(0.05, 0.84, "0 exp.\n(carry\nonly)", fontsize=5.5, color=C["amber"], ha="center", va="center")
        elif fam == "procedural":
            ax.axvline(3.5, color=C["amber"], ls="--", lw=0.8, alpha=0.65, zorder=2)
            ax.text(3.62, 0.58, note, fontsize=5.8, color=C["amber"], style="italic", ha="left", va="center")

        ax.set_title(title, fontsize=7.8, pad=5)
        ax.set_xlabel(xlabel, fontsize=6.9)
        ax.set_xticks(xs_plot)
        ax.set_xticklabels([f"{int(v)}" for v in xs_num], fontsize=6.6)
        ax.set_ylim(-0.04, 1.08)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        clean_axis(ax, ygrid=True)
        if idx == 0:
            ax.set_ylabel("Primary Probe Score", fontsize=7.4)

    # Shared top legend
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)

    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.50, 1.09),
        ncol=min(len(labels), 6), frameon=False, fontsize=6.8,
        handlelength=1.8, columnspacing=1.1,
    )

    return save_figure(fig, out_pdf, tight=True)


def main():
    p = argparse.ArgumentParser(description="Generate Figure 4 (Tier-2 Parametric Knob Sweeps).")
    p.add_argument("--owb-root", type=Path, default=None)
    p.add_argument("--probe-runs", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig4_tier2_sweeps.pdf")
    args = p.parse_args()
    pdf, png = plot_fig4(resolve_owb_root(args.owb_root), args.output, probe_runs=args.probe_runs or None)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
