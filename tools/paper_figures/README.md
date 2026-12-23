# Paper Figure Generation Scripts (ICML 2027)

All scripts share one cohesive visual identity (`scripts/style.py`, matched to
`open-world-bench/owb/scripts/plot_evaluation_pipeline.py`) and export both
true-vector PDFs (`pdf.fonttype = 42`, sized to exact ICML column/full widths)
and 300-DPI PNG previews into `figs/`.

## Quickstart

From the `open-world-bench` repository root (using an environment with `matplotlib`, `numpy`, and `Pillow`):

```bash
python tools/paper_figures/make_all_figures.py
```

By default, figures are written directly to `../-icml2027-Long-horizon-Embodied-Benchmark/figs/`
(override with `--out-dir PATH`).

## Figures & Real-Data Inputs

| Figure | Script | Default Data Source | Swap in Full Experimental Runs |
| --- | --- | --- | --- |
| **Fig. 1** (`fig1_teaser.pdf`) | `plot_fig1_teaser.py` | Archived Cycles 128-spp covers (Sparshoal Survey, Redpine Patrol and Rivetcliff Freight) + native Minecraft & RoboCasa covers (`assets/covers/`) | Automatic from `--owb-root`; writes `fig1_teaser.provenance.json` |
| **Fig. 2** (`fig2_pipeline.pdf`) | `plot_fig2_pipeline.py` | **Real** vector pipeline regenerated from `owb/scripts/plot_evaluation_pipeline.py` | Automatic (`--copy-only` to copy existing PDF) |
| **Fig. 3** (`fig3_tier2_profiles*.pdf`) | `plot_fig3_tier2_profiles.py` | **Real** `calibration-v1` (`fig3_tier2_profiles_calibration.pdf`) + badged template (`fig3_tier2_profiles.pdf`) | `--source runs --probe-runs runs/probes-*` |
| **Fig. 4** (`fig4_tier2_sweeps.pdf`) | `plot_fig4_tier2_sweeps.py` | **Real** `calibration-v1` (420 episodes / 2,100 scripted tests across all 5 dimensions) | `--probe-runs runs/probes-*` overlays neural methods on top |
| **Fig. 5** (`fig5_memory_ladder.pdf`) | `plot_fig5_memory_ladder.py` | Badged illustrative template | `--report-json runs/.../checkpoint-report.json` or `--ladder-runs runs/ladder-*` |
| **Fig. 6** (`fig6_accumulation.pdf`) | `plot_fig6_accumulation.py` | Illustrative template (`tools/paper_figures/schemas/accumulation_example.json`) | `--input path/to/accumulation.json` (set `"illustrative": false`) |
| **Fig. 7** (`fig7_cost_tradeoff.pdf`) | `plot_fig7_cost_tradeoff.py` | **Real** replay-verified Redpine Patrol Task A seed-7 pilot (`tools/paper_figures/schemas/tier1_summary_example.json`) | `--input path/to/tier1_summary.json` |

## Wiring Figures into LaTeX

Once real runs replace any badged template figures, swap `\placeholderfig{...}` in
`secs/{intro,protocol,exp}.tex` with:

```latex
\includegraphics[width=\textwidth]{figs/fig1_teaser.pdf}
```
