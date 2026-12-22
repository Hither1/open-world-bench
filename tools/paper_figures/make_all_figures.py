"""One-command runner to generate all ICML 2027 Open-World Bench paper figures.

Usage:
    python scripts/make_all_figures.py
    python scripts/make_all_figures.py --owb-root ../open-world-bench --out-dir figs
    python scripts/make_all_figures.py --probe-runs ../open-world-bench/runs/probes-* \\
        --ladder-runs ../open-world-bench/runs/ladder-* \\
        --accum-json path/to/accumulation.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data_loaders import (
    DEFAULT_PAPER_FIGS_DIR,
    load_accumulation_json,
    load_ladder_data,
    load_tier1_summary_json,
    resolve_owb_root,
)
from plot_fig1_teaser import plot_fig1
from plot_fig2_pipeline import plot_fig2
from plot_fig3_tier2_profiles import plot_fig3_calibration, plot_fig3_runs, plot_fig3_template
from plot_fig4_tier2_sweeps import plot_fig4
from plot_fig5_memory_ladder import DEMO_LADDER, plot_fig5
from plot_fig6_accumulation import DEFAULT_SCHEMA as DEFAULT_ACCUM_JSON, plot_fig6
from plot_fig7_cost_tradeoff import DEFAULT_JSON as DEFAULT_TIER1_JSON, plot_fig7


def main():
    p = argparse.ArgumentParser(description="Build all Open-World Bench ICML 2027 figures.")
    p.add_argument("--owb-root", type=Path, default=None, help="Path to open-world-bench repo (defaults to this repo).")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_PAPER_FIGS_DIR, help="Output directory for PDF/PNG figures.")
    p.add_argument("--probe-runs", type=Path, nargs="*", default=[], help="Verified Tier-2 probe_runner run dirs.")
    p.add_argument("--ladder-report", type=Path, default=None, help="Path to checkpoint-report.json.")
    p.add_argument("--ladder-runs", type=Path, nargs="*", default=[], help="Raw checkpoint-start ladder run dirs.")
    p.add_argument("--accum-json", type=Path, default=None, help="Accumulation degradation sweep JSON.")
    p.add_argument("--tier1-json", type=Path, default=None, help="Tier-1 cost/progress summary JSON.")
    p.add_argument("--copy-pipeline-only", action="store_true", help="Copy existing evaluation-pipeline.pdf instead of re-running.")
    args = p.parse_args()

    owb_root = resolve_owb_root(args.owb_root)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    outputs = []

    # Fig 1: Teaser (REAL Cycles + native covers + 2-tier architecture)
    outputs.append(("Fig 1 (Teaser)", *plot_fig1(owb_root, out / "fig1_teaser.pdf")))

    # Fig 2: Evaluation Pipeline (REAL synced/regenerated from OWB)
    outputs.append(("Fig 2 (Pipeline)", *plot_fig2(owb_root, out / "fig2_pipeline.pdf", regenerate=not args.copy_pipeline_only)))

    # Fig 3: Tier-2 5D Profiles (REAL calibration-v1 + runs or template)
    outputs.append(("Fig 3a (Calibration 5D)", *plot_fig3_calibration(owb_root, out / "fig3_tier2_profiles_calibration.pdf")))
    if args.probe_runs:
        outputs.append(("Fig 3 (Verified Runs 5D)", *plot_fig3_runs(args.probe_runs, out / "fig3_tier2_profiles.pdf")))
    else:
        outputs.append(("Fig 3 (Template 5D)", *plot_fig3_template(out / "fig3_tier2_profiles.pdf")))

    # Fig 4: Tier-2 Parametric Knob Sweeps (REAL calibration-v1 + optional probe-runs overlay)
    outputs.append(("Fig 4 (Knob Sweeps)", *plot_fig4(owb_root, out / "fig4_tier2_sweeps.pdf", probe_runs=args.probe_runs or None)))

    # Fig 5: Memory Ladder Gap Decomposition (REAL runs/report if supplied, else illustrative template)
    if args.ladder_report or args.ladder_runs:
        ladder_data = load_ladder_data(report_json=args.ladder_report, run_dirs=args.ladder_runs or None)
        outputs.append(("Fig 5 (Memory Ladder)", *plot_fig5(ladder_data, out / "fig5_memory_ladder.pdf", illustrative=False)))
    else:
        outputs.append(("Fig 5 (Ladder Template)", *plot_fig5(DEMO_LADDER, out / "fig5_memory_ladder.pdf", illustrative=True)))

    # Fig 6: Accumulation Degradation (REAL JSON if supplied, else illustrative schema template)
    accum_path = args.accum_json or DEFAULT_ACCUM_JSON
    outputs.append(("Fig 6 (Accumulation)", *plot_fig6(load_accumulation_json(accum_path), out / "fig6_accumulation.pdf")))

    # Fig 7 (Bonus Sec 5.3): Tier-1 Progress vs. Cost Trade-Off (REAL Wildlands seed-7 pilot or custom JSON)
    tier1_path = args.tier1_json or DEFAULT_TIER1_JSON
    outputs.append(("Fig 7 (Cost Trade-off)", *plot_fig7(load_tier1_summary_json(tier1_path), out / "fig7_cost_tradeoff.pdf")))

    print("\nGenerated paper figures:")
    for name, pdf, png in outputs:
        print(f"  {name:24s} -> {pdf}  (+ .png)")


if __name__ == "__main__":
    main()
