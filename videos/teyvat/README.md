# Sparshoal Survey task walkthroughs

> **Archive note** — The survey, patrol and freight recordings show earlier builds. Their chapter titles and paths identify the recorded tasks. See the [current world guide](../../docs/world-identities.md).

Cycles walkthroughs of the two Sparshoal Survey tasks on the shared island, replayed from
the verified seed-7 reference traces in
`assets/evaluation/teyvat-campaign-v2/full-seed7/`:

- [Frostfall Spire](frostfall-spire/walkthrough.mp4) — 74.9 s, 9 milestones
  ([settings and chapters](frostfall-spire/walkthrough.json))
- [Fivefold Cleansing](fivefold-cleansing/walkthrough.mp4) — 121.8 s, 17 milestones
  ([settings and chapters](fivefold-cleansing/walkthrough.json))

Both are Blender 4.5.4 Cycles on an OptiX GPU at 64 samples, native 1280 × 720,
rendered 2026-12-05 on island `teyvat-shared-world-v2` with the finer presentation figure. They are 10× time-lapses: one frame per simulated second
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
sbatch --array=0-5 tools/slurm/render_teyvat_walkthrough.slurm summit 6 CACHE
python -B -m owb.scripts.teyvat_walkthrough assemble summit --cache CACHE --output videos/teyvat/frostfall-spire
```

Use `cleansing` and `videos/teyvat/fivefold-cleansing` for the second task. The
recordings remain available through the links above.
