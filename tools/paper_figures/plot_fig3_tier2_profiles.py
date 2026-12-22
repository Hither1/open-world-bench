"""Figure 3: Five-Dimension Memory Profiles on Tier-2 Probes (memory-v1).

Supports three input modes:
  1. ``--source calibration`` (default): plots REAL verified ``calibration-v1`` data
     (controlled-memory scripted agents: perfect, window:24, span:3, window:6, none).
  2. ``--source runs --probe-runs DIR [DIR ...]``: scans replay-verified ``probe_runner``
     directories and plots model / memory-method 5D profiles + matched-control ceilings.
  3. ``--source template``: renders a clearly badged illustrative template preview for the
     paper's multi-baseline 5D comparison + matched-control gap layout.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_loaders import (
    DEFAULT_PAPER_FIGS_DIR,
    DEFAULT_PROBE_KNOBS,
    extract_calibration_defaults,
    load_calibration_json,
    load_verified_probe_runs,
    resolve_owb_root,
)
from style import (
    C,
    CALIBRATION_STYLES,
    DIMENSION_LABELS,
    DIMENSIONS,
    ICML_FULL_W,
    METHOD_STYLES,
    add_illustrative_badge,
    apply_icml_style,
    clean_axis,
    save_figure,
)

# Illustrative template values (ONLY used when --source template is explicitly requested)
TEMPLATE_PROFILES = {
    "none":    {"working": 0.72, "episodic": 0.22, "spatial": 0.08, "semantic": 0.34, "procedural": 0.14},
    "dc":      {"working": 0.78, "episodic": 0.56, "spatial": 0.42, "semantic": 0.62, "procedural": 0.48},
    "ace":     {"working": 0.75, "episodic": 0.48, "spatial": 0.35, "semantic": 0.58, "procedural": 0.44},
    "rbank":   {"working": 0.76, "episodic": 0.61, "spatial": 0.46, "semantic": 0.66, "procedural": 0.52},
    "amem":    {"working": 0.74, "episodic": 0.64, "spatial": 0.52, "semantic": 0.69, "procedural": 0.46},
    "mem0":    {"working": 0.73, "episodic": 0.54, "spatial": 0.48, "semantic": 0.60, "procedural": 0.40},
    "prolong": {"working": 0.84, "episodic": 0.78, "spatial": 0.74, "semantic": 0.80, "procedural": 0.68},
}
TEMPLATE_CONTROL = {"working": 0.96, "episodic": 0.94, "spatial": 0.92, "semantic": 0.95, "procedural": 0.90}
TEMPLATE_CHANCE = {"working": 0.0001, "episodic": 0.25, "spatial": 0.053, "semantic": 0.333, "procedural": 0.167}


def _plot_profiles(
    series_order: list[str],
    series_meta: dict[str, dict],
    scores: dict[str, dict[str, float]],
    ses: dict[str, dict[str, float]],
    chances: dict[str, float],
    controls: dict[str, float] | None,
    title_a: str,
    title_b: str,
    out_pdf: Path,
    *,
    illustrative: bool = False,
) -> tuple[Path, Path]:
    apply_icml_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(ICML_FULL_W, 2.55), dpi=300,
        gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.42},
    )

    n_dims = len(DIMENSIONS)
    n_ser = len(series_order)
    x = np.arange(n_dims)
    group_w = 0.78
    bar_w = group_w / n_ser

    # Panel (a): Grouped bar chart across 5 dimensions
    for idx, key in enumerate(series_order):
        meta = series_meta[key]
        offset = (idx - (n_ser - 1) / 2.0) * bar_w
        ys = [scores[key].get(d, np.nan) for d in DIMENSIONS]
        errs = [ses.get(key, {}).get(d, 0.0) for d in DIMENSIONS]
        ax_a.bar(
            x + offset, ys, width=bar_w * 0.90,
            color=meta["color"], edgecolor="#FFFFFF", linewidth=0.5,
            label=meta.get("short", meta["label"]),
            yerr=errs if any(e > 0 for e in errs) else None,
            error_kw={"elinewidth": 0.75, "capsize": 1.6, "ecolor": C["slate"]},
            zorder=3,
        )

    # Chance dashed bars & optional matched-control ceiling bars per dimension
    for i, d in enumerate(DIMENSIONS):
        ch = chances.get(d, 0.0)
        if ch > 0.01:
            ax_a.plot(
                [i - group_w / 2, i + group_w / 2], [ch, ch],
                color=C["slate"], ls=":", lw=1.0, zorder=5,
                label="Chance" if i == 1 else None,
            )
        if controls and d in controls and controls[d] is not None:
            ax_a.plot(
                [i - group_w / 2, i + group_w / 2], [controls[d], controls[d]],
                color=C["ink"], ls="--", lw=1.1, zorder=6,
                label="Matched control" if i == 0 else None,
            )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([DIMENSION_LABELS[d] for d in DIMENSIONS], fontweight="bold", fontsize=6.6)
    ax_a.set_ylim(0.0, 1.12)
    ax_a.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_ylabel("Primary Probe Score")
    ax_a.set_title(title_a, loc="left", pad=6)
    clean_axis(ax_a, ygrid=True)

    # Panel (b): Macro-mean score across the 5 dimensions (sorted horizontal lollipop / bar)
    macro_items = []
    for key in series_order:
        vals = [scores[key][d] for d in DIMENSIONS if d in scores[key] and not np.isnan(scores[key][d])]
        macro_items.append((key, float(np.mean(vals)) if vals else 0.0))
    macro_items.sort(key=lambda kv: kv[1])

    y_pos = np.arange(len(macro_items))
    for yi, (key, val) in enumerate(macro_items):
        col = series_meta[key]["color"]
        ax_b.barh(yi, val, height=0.58, color=col, alpha=0.88, edgecolor="#FFFFFF", lw=0.5, zorder=3)
        ax_b.text(
            min(val + 0.025, 0.99), yi, f"{val:.2f}",
            va="center", ha="left", fontsize=6.8, fontweight="bold", color=C["ink"],
        )

    if controls:
        ctrl_mean = float(np.mean([controls[d] for d in DIMENSIONS if d in controls and controls[d] is not None]))
        ax_b.axvline(ctrl_mean, color=C["ink"], ls="--", lw=1.0, zorder=5)
        ax_b.text(ctrl_mean - 0.03, 0.10, f"ctrl\n{ctrl_mean:.2f}",
                  ha="right", va="bottom", fontsize=6.0, style="italic", color=C["sub"],
                  bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.85))

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([series_meta[k].get("short", series_meta[k]["label"]) for k, _ in macro_items])
    ax_b.set_xlim(0.0, 1.14)
    ax_b.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xlabel("Macro Mean (5 Dimensions)")
    ax_b.set_title(title_b, loc="left", pad=6)
    clean_axis(ax_b, ygrid=False, xgrid=True)

    # Shared legend centered cleanly above both panels
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.50, 1.12),
        ncol=min(len(labels), 6), frameon=False, fontsize=6.5,
        handlelength=1.4, columnspacing=1.0,
    )

    if illustrative:
        add_illustrative_badge(fig)

    return save_figure(fig, out_pdf, tight=True)


def plot_fig3_calibration(owb_root: Path, out_pdf: Path) -> tuple[Path, Path]:
    cal = load_calibration_json(owb_root)
    defs = extract_calibration_defaults(cal)
    order = ["none", "window:6", "span:3", "window:24", "perfect"]
    scores = {a: {d: defs[a][d]["mean"] for d in DIMENSIONS} for a in order}
    ses = {a: {d: defs[a][d]["se"] for d in DIMENSIONS} for a in order}
    chances = {d: defs["perfect"][d]["chance"] for d in DIMENSIONS}
    return _plot_profiles(
        order, CALIBRATION_STYLES, scores, ses, chances, None,
        "(a) Controlled-Memory Calibration (n = 12)",
        "(b) Macro Mean (5D)",
        out_pdf, illustrative=False,
    )


def plot_fig3_runs(run_dirs: list[Path], out_pdf: Path) -> tuple[Path, Path]:
    rows = load_verified_probe_runs(run_dirs)
    if not rows:
        raise RuntimeError(f"No verified Tier-2 probe runs found under: {run_dirs}")

    # Filter to default knobs when multiple knob sweeps exist
    def _matches_default(r):
        expected = DEFAULT_PROBE_KNOBS.get(r["family"], {})
        return all(r["knobs"].get(k) == v for k, v in expected.items() if k in r["knobs"])

    filtered = [r for r in rows if _matches_default(r)] or rows
    methods = sorted({r["memory_method"] for r in filtered if not r["control"]},
                     key=lambda m: list(METHOD_STYLES).index(m) if m in METHOD_STYLES else 99)
    scores = {m: {} for m in methods}
    ses = {m: {} for m in methods}
    controls: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    for r in filtered:
        if r["mean"] is None:
            continue
        if r["control"]:
            controls[r["family"]].append(r["mean"])
        else:
            scores[r["memory_method"]][r["family"]] = r["mean"]
            ses[r["memory_method"]][r["family"]] = r["se"]

    ctrl_map = {d: float(np.mean(vs)) for d, vs in controls.items() if vs} or None
    meta = {
        m: METHOD_STYLES.get(m, {"label": m, "short": m, "color": C["slate"]})
        for m in methods
    }
    return _plot_profiles(
        methods, meta, scores, ses, TEMPLATE_CHANCE, ctrl_map,
        "(a) Tier-2 Memory Profiles (Verified Runs)",
        "(b) Macro Score vs. Control",
        out_pdf, illustrative=False,
    )


def plot_fig3_template(out_pdf: Path) -> tuple[Path, Path]:
    order = list(TEMPLATE_PROFILES.keys())
    ses = {m: {d: 0.04 for d in DIMENSIONS} for m in order}
    return _plot_profiles(
        order, METHOD_STYLES, TEMPLATE_PROFILES, ses, TEMPLATE_CHANCE, TEMPLATE_CONTROL,
        "(a) Tier-2 Five-Dimension Memory Profiles",
        "(b) Macro vs. Control",
        out_pdf, illustrative=True,
    )


def main():
    p = argparse.ArgumentParser(description="Generate Figure 3 (Tier-2 5D Memory Profiles).")
    p.add_argument("--source", choices=("calibration", "runs", "template"), default="calibration")
    p.add_argument("--owb-root", type=Path, default=None)
    p.add_argument("--probe-runs", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig3_tier2_profiles.pdf")
    args = p.parse_args()

    if args.source == "calibration":
        pdf, png = plot_fig3_calibration(resolve_owb_root(args.owb_root), args.output)
    elif args.source == "runs":
        pdf, png = plot_fig3_runs(args.probe_runs, args.output)
    else:
        pdf, png = plot_fig3_template(args.output)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
