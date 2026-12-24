# Sparshoal Survey task walkthroughs

> **Archive note** — The survey, patrol and freight recordings show earlier builds. Their chapter titles and paths identify the recorded tasks. See the [current world guide](../../docs/world-identities.md).

Cycles walkthroughs of the three Sparshoal Survey tasks on the shared island, replayed from
the verified seed-7 reference traces in
`assets/evaluation/sparshoal-campaign-v2/full-seed7/`:

- [Frostfall Spire](frostfall-spire/walkthrough.mp4) — 77.8 s, 9 milestones
  ([settings and chapters](frostfall-spire/walkthrough.json))
- [Fivefold Cleansing](fivefold-cleansing/walkthrough.json) — 121.9 s, 17 milestones,
  published as two lossless keyframe parts
  ([part 1](fivefold-cleansing/walkthrough-part-01.mp4),
  [part 2](fivefold-cleansing/walkthrough-part-02.mp4); the single-file 111 MiB
  MP4 exceeds GitHub's 100 MB limit and remains local)
- [Zenith Archive](zenith-archive/walkthrough.mp4) — 143.8 s, 15 milestones
  ([settings and chapters](zenith-archive/walkthrough.json))

All three are Blender 4.5.4 Cycles on an OptiX GPU at 64 samples, native 1280 × 720,
rendered 2026-12-08 on island `sparshoal-shared-world-v2` with updated architecture,
foliage, and the finer presentation figure. They are 10× time-lapses: one frame per simulated second
at 10 fps, with each interact, attack and skill step held for 0.4 s and each
milestone for 1.5 s. The inset at the bottom right maps the whole
island and names its three regions (Blightroot Valley, the Frostfall massif,
the Zenith desert), with buildings, the task's sites, the route walked so far
and the character's position. The desert's sand tint is drawn on this inset
only; the policy's own map is unchanged. The camera is the policy's orbit view with its boom
shortened to 5 m, and the character's action poses are drawn for the video
only; policy observations are unchanged.

Each replay is checked action by action against the trace's recorded positions,
events and state digests. Use the matching historical revision to regenerate these videos.

```bash
sbatch --array=0-5 tools/slurm/render_sparshoal_walkthrough.slurm summit 6 CACHE
python -B -m owb.scripts.sparshoal_walkthrough assemble summit --cache CACHE --output videos/sparshoal/frostfall-spire
```

The former campaign titles identify the recorded assignments. For current
tasks, see the [survey guide](../../docs/sparshoal-long-horizon-tasks.md).
