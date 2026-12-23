# Milestone figures

This collection includes archived survey, patrol and freight stills. The website omits stills from earlier builds. The task explorer
(`website/milestone_figures.py`) reads `<task>/<milestone>.webp`.

| Source | Milestones | How it was made |
| --- | ---: | --- |
| [`teyvat.json`](teyvat.json) | 26 | The verified seed-7 full-scale traces (`assets/evaluation/teyvat-campaign-v2/full-seed7`) are replayed, and every position, event and state digest is checked. At each milestone action, [`export_teyvat.py`](export_teyvat.py) exports the scene with a presentation camera framed on the agent and the milestone's entity. The camera avoids terrain, building colliders and pavilion roofs. Simulator state, digest and RNGs are asserted unchanged. [`render_teyvat.slurm`](render_teyvat.slurm) renders each scene with Blender 4.5.4 Cycles: OptiX, 128 samples, denoised, 1280 × 720. Pickups (lens, wards) show the action just before the item disappears. |
| [`recorded.json`](recorded.json) | 95 | [`extract_recorded.py`](extract_recorded.py) decodes one frame per milestone from existing recordings, with no re-rendering. Redpine Patrol and Rivetcliff Freight frames come from the earlier-version Cycles walkthroughs, taken 0.4 s before each chapter ends. Lemon-tart frames come from the continuous MuJoCo run at the step where each milestone latched (video time = step × 0.05 s / 6). |

Not covered: lemon tart `tools_restored` (not reached in the run), Mine Diamond
and Ender Dragon (no successful reference recording), and the proposed guest's
dessert task. The site states the reason for each.

Regenerate:

```bash
sbatch assets/milestones/render_teyvat.slurm NEW_DIR      # Cycles, GPU
python -B assets/milestones/export_teyvat.py --publish NEW_DIR
python assets/milestones/extract_recorded.py               # needs .cache/render-tools/ffmpeg
```

Sparshoal Survey replay needs the source files hashed in the trace manifests. Run it from a
frozen snapshot if the environment code is being edited.
