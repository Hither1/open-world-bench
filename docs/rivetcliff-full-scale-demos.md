# Rivetcliff Freight campaign traces

The archived seed 7 runs cover The Fallen Observatory (15 milestones)
and The Three-Layer Lifeline (24 milestones). They used an earlier transport
system. See the [current task designs](rivetcliff-long-horizon-tasks.md)
and [freight mechanics](rivetcliff.md) before comparing runs.

The archive preserves both action logs, verification reports and rendering
records. The captioned videos and route maps have been retired. The procedures
below describe the original runs and require the matching simulator revision.

## World, creatures and skills

The full-scale worlds share the organic world code with Redpine Patrol
([`owb/world/organic.py`](../owb/world/organic.py)):

- **Trails and pads** follow rounded, gently meandering centre lines instead of
  axis-aligned rectangles; banks are graded to the trail. Grading only cuts
  natural blocks, so built ceilings, galleries and fixtures are preserved.
- **Water is always held by ground.** Canals sit below their banks with sealed
  walls, and every water block has solid or water beneath and beside it
  (asserted after a settling pass). Presentation renders smoothed water
  surfaces with a transmissive, absorbing Cycles shader.
- **Creatures** ([`owb/world/fauna.py`](../owb/world/fauna.py)): monster camps
  at least 40 m from every trail, wildlife herds, frogs on shores and fish in
  deep water. Most monsters rest in their dens by day and all come out after
  dusk; stalkers appear only at night.
- **Riding** ([`owb/sim/riding.py`](../owb/sim/riding.py)): calm a horse with
  fruit, mount it, and earn faster gaits with distance ridden (trot at 80 m,
  canter at 250 m, gallop on the horse's stamina). A bonded horse answers a
  `whistle` from up to 150 m on the same level by finding its own dry walking
  route. The reference rides long surface legs and whistles the horse over when
  it has been left behind (A: 4 rides, 4 whistles; B: 8 rides, 4 whistles).
- **Gliding**: besides the descent shaft, the reference steps off a sky-island
  edge and glides in open air to a surface landing connected to the next site,
  free-falling over the landing and opening the glider so it runs out of height
  there (B, after B19).
- **Fan striking is a skill**: in the organic worlds the first craft's cell
  (A02, B02) is mounted with only 12 charge, and every grid step of sailing
  spends charge; the reference charges it to at least 100 before boarding.
  Each `attack` on the fan adds 45 charge when it
  lands as the previous spin fades (0.5–1.5 s after the last strike), only 12
  from rest, and jams (−10) if struck too soon.
- **Apple trees** ([`owb/sim/orchard.py`](../owb/sim/orchard.py)) drop ripe
  apples on a deterministic schedule; striking a trunk shakes up to two loose.
  Apple trees also stand on the banks beside the trails. An apple restores half
  a heart (2 health). The reference keeps three apples for healing and for
  calming horses, shaking a nearby tree when it runs low.

## Ground-truth evidence

- Task A: [complete action log](../assets/demos/rivetcliff-campaign/task-a-seed-7/actions.jsonl),
  [run manifest](../assets/demos/rivetcliff-campaign/task-a-seed-7/reference-manifest.json),
  [independent replay verification](../assets/demos/rivetcliff-campaign/task-a-seed-7/verification.json),
  [per-frame provenance and timeline](../assets/demos/rivetcliff-campaign/task-a-seed-7/frame-records.json).
- Task B: [complete action log](../assets/demos/rivetcliff-campaign/task-b-seed-7/actions.jsonl),
  [run manifest](../assets/demos/rivetcliff-campaign/task-b-seed-7/reference-manifest.json),
  [independent replay verification](../assets/demos/rivetcliff-campaign/task-b-seed-7/verification.json),
  [per-frame provenance and timeline](../assets/demos/rivetcliff-campaign/task-b-seed-7/frame-records.json).

The [playback verification](../assets/demos/rivetcliff-campaign/playback-verification.json)
records all 4,793 decoded frames for A and 9,145 for B. The videos contain 557
and 1,170 distinct rendered replay states, respectively, held for the annotated
timelapse intervals. Per-frame records map each video interval to its source
steps, simulation digest, scene hash, and rendered-image hash.

Verification starts from a fresh reset and compares every action's before/after
position, events, reward, milestone-state digest, and final world-state digest.
Final success checks the original cargo's identity, position, installation, and
intact state, plus the required live station outputs. The videos are exported by
another checked replay. Scene export asserts that presentation leaves the
simulation digest unchanged. A further checked replay reviews the traveler’s
projected position and camera rays against collision geometry. It corrects
37 of A’s 557 views and 29 of B’s 1,170 views while proving that mesh arrays,
lighting, and simulation state are unchanged. See the [A camera audit](../assets/demos/rivetcliff-campaign/task-a-seed-7/camera-verification.json)
and [B camera audit](../assets/demos/rivetcliff-campaign/task-b-seed-7/camera-verification.json).

A uses a selected persistent return raft, a vault entrance, a flooded depths
route, a physical freight lift, a long surface return journey, and a separate
sky hoist. B stores the lamp kit and lock coupling in different regional caches,
restores three stations, encounters a physical bridge closure, and delivers to
one of two distinct commissioned refuge docks. Both use native character
movement, Ascend, and glider descents. There is no universal maintenance lift in
the full tasks.

## Recording contract

The approved format retains the entire task timeline with **labeled travel
timelapse**: walking at 16×, craft travel at 8×, slower mechanism sequences, and
short pauses for readable annotations. Frames sample actual replay states; the
source-step interval for every rendered frame is recorded. Every intermediate
action remains in the JSONL log. This is not a continuous real-time video.

Rendering uses **Blender 4.5.4 LTS Cycles, OptiX GPU, 1,280 × 720, 64 samples**
on an NVIDIA RTX PRO 6000 Blackwell Server Edition, with denoising, six light
bounces, shadows, water, and full botanical geometry. The final 1,600 × 900,
10 fps H.264 frame adds captions and a route map around the native scene;
it does not upscale it. The route map (`owb/render/route_map.py`) is a top-down voxel
map of the agent's current layer (depths, surface or sky), with the full route
faint, the travelled route in gold and numbered milestones; videos assembled
before December 3, 2026 show the earlier plain trail. The renderer refuses a CPU fallback. Exact settings and
source hashes are in the [A video manifest](../assets/demos/rivetcliff-campaign/task-a-seed-7/video-manifest.json)
and [B video manifest](../assets/demos/rivetcliff-campaign/task-b-seed-7/video-manifest.json).

Static terrain uses exact voxel surfaces with coplanar faces merged losslessly.
All regions, trees, and high-tier ground cover remain in the scene. Grass is
batched into fixed meshes without dropping any blade or changing its triangles;
prototype triangulation is checked before batching.
Static geometry is reused between frames; characters, cargo, craft, gates,
platforms, lighting, and camera follow the replay. Visual detail uses stable
world identity and does not consume the simulation RNG. Renderer/device metadata,
source hashes, per-frame state and image hashes, and final video decode checks
accompany the recordings.

## Scope and remaining research work

These are full-scale authored simulator tasks. Cargo craft have four
compatible mounts, rated flotation, charge, and steering through physical
waterways. They are not general welded rigid-body vehicles or a fluid simulation.
Heavy cargo has a grounded roller-cradle position ledger and parent identity.
Lifts and platforms use collision-backed grid motion; reversal has a bounded
recent trajectory and cannot rewind inventories or the whole world.

The broader design still calls for richer teaching demonstrations, carrier
capacity pressure, more varied held-out geometry and landmark correspondences,
broader construction alternatives, cargo-recovery coverage, flexible branch-order
validation, and paired memory experiments. The full reference itinerary covers
all milestones; general alternative-solution scoring and a model-agent interface
remain separate benchmark work. Standard clothing and a paraglider are provided
at reset. The original introductory `rivetcliff` environment remains unchanged.

The [compact mechanics testbed](rivetcliff-reference-demos.md) is retained for
regression checks. Its short routes and unfinished compact recordings are
separate from these full-scale demonstrations.

## Reproduce

Use fresh output directories. Collection and replay are headless; presentation
is a separate GPU job.

```bash
python -B -m owb.scripts.rivetcliff_campaign collect --task a --directory /tmp/rivetcliff-full-a
python -B -m owb.scripts.rivetcliff_campaign collect --task b --directory /tmp/rivetcliff-full-b
python -B -m owb.scripts.rivetcliff_campaign verify --task a --directory /tmp/rivetcliff-full-a
python -B -m owb.scripts.rivetcliff_campaign verify --task b --directory /tmp/rivetcliff-full-b
python -B -m owb.scripts.rivetcliff_campaign_video export --directory /tmp/rivetcliff-full-a --output /tmp/rivetcliff-scene-a
```

The repository's GPU job performs export, persistent Cycles rendering, and video
assembly for both verified seed-7 runs:

```bash
sbatch tools/slurm/render_rivetcliff_campaign.slurm
# After both recordings finish:
python -B -m owb.scripts.rivetcliff_campaign_index
```

For existing seed-7 exports in `.cache/rivetcliff-campaign/video-a` and
`video-b`, the parallel workflow reviews cameras and renders six disjoint
ranges. The camera job skips execution when no corrections are needed:

```bash
python -B -m owb.scripts.rivetcliff_campaign_camera --task a
python -B -m owb.scripts.rivetcliff_campaign_camera --task b
sbatch tools/slurm/render_rivetcliff_campaign_chunks.slurm
sbatch tools/slurm/render_rivetcliff_campaign_camera.slurm
# On this project’s allocated RTX partition:
# sbatch --account=YOUR_ACCOUNT --partition=kempner_rtx --constraint=rtx6000pro tools/slurm/render_rivetcliff_campaign_chunks.slurm
# After all main and corrected-camera chunks finish:
python -B -m owb.scripts.rivetcliff_campaign_merge
python -B -m owb.scripts.rivetcliff_campaign_frame_records
```

Chunk merging validates every state and image hash before encoding. The player
builder fully decodes both videos, verifies frame counts and hashes, and builds
the local milestone player. Cached renders are reusable only when source,
trace, state, settings, and image hashes match.

## Regenerating the videos

The walkthroughs are presentation renders of fixed, verified traces. To
re-render them with the current presentation code (for example after the
[presentation landscape](rendering.md#presentation-landscape) change), commit
the code and run the launcher from the repository root. It loads the
Blender helpers directly from `owb/render/`. Use traces collected and
verified against the matching simulator revision.

```bash
bash tools/slurm/regenerate_rivetcliff_campaign.sh
```

The script moves `.cache/rivetcliff-campaign` and the previous walkthroughs aside
(under `.cache/*-before-<timestamp>`), then submits a dependent chain:

1. `export_rivetcliff_campaign.slurm` replays each trace with full checks
   (positions, events, rewards, milestone digests), exports the scene
   snapshots, and reviews the camera for traveler visibility.
2. `render_rivetcliff_campaign_chunks.slurm` and
   `render_rivetcliff_campaign_camera.slurm` render with Blender 4.5.4 Cycles on OPTIX at
   64 samples, 1280×720.
3. `assemble_rivetcliff_campaign.slurm` (task A, then B) verifies every frame
   record, encodes the walkthrough, repackages frame records, and rebuilds the
   player index.

Copy the results to `videos/rivetcliff/rivetcliff-15-milestones.mp4` and
`videos/rivetcliff/rivetcliff-24-milestones.mp4`; these files exceed GitHub's size limit
and are not tracked. Run the export on the original toolchain: on other
platforms, such as Apple-silicon Macs with current NumPy, the milestone
digests have been observed to differ while positions, events, and rewards
still match. Export then stops instead of producing an unverified video.
