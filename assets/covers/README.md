# Environment covers

The island, mountain and freight covers are archived landscapes from earlier builds. The labels identify their current successors. See [world revisions](../../docs/world-identities.md).

Matching 16:9 covers for all five environments on the project website and GitHub
README. Each image comes from the actual environment. PNG originals and WebP
delivery copies retain their native pixel dimensions; none is upscaled.

| Environment | Cover | Tagline |
| --- | --- | --- |
| Sparshoal Survey | ![Sparshoal Survey](sparshoal-cover.png) | **Explore. Solve. Remember.** |
| Redpine Patrol | ![Redpine Patrol](redpine-cover.png) | **Explore. Survive. Remember.** |
| Rivetcliff Freight | ![Rivetcliff Freight](rivetcliff-cover.png) | **Build. Traverse. Remember.** |
| Minecraft | ![Minecraft](minecraft-cover.png) | **Gather. Craft. Remember.** |
| Mobile manipulation | ![Mobile manipulation](mobile-manipulation-cover.png) | **Navigate. Manipulate. Remember.** |

## Short descriptions

**Sparshoal Survey.** Explore an island world of quests, elemental puzzles, and combat. Remember clues, landmarks, and earlier discoveries to unlock new paths and complete distant objectives.

**Minecraft.** Gather resources, craft tools, and progress from basic survival to deep mining and exploration. Remember recipes, routes, and useful procedures across long journeys.

**Mobile manipulation.** Navigate a kitchen, handle ingredients and tools, and carry out cooking tasks. Remember object locations, recipe instructions, and appliance controls through cleanup.

**Redpine Patrol.** Explore a changing wilderness, manage supplies, and overcome environmental challenges. Remember landmarks, resources, and past discoveries to plan your next move.

**Rivetcliff Freight.** Traverse floating islands, surface landscapes, and underground depths. Build crossings, transport cargo, and reuse earlier discoveries to complete journeys across all three layers.

## Source and scope

| Cover | Actual scene | Renderer and output |
| --- | --- | --- |
| Sparshoal Survey | Sounding Bay pavilion on the shared island (`sparshoal-island-v3`, cleansing task at seed-7 reset; independent presentation camera). | Blender Cycles / OptiX, 1920 × 1080, 128 samples. |
| Redpine Patrol | Shared-mainland reference world (Task B at seed-7 reset; elevated 3/4 courtyard presentation camera). | Blender Cycles / OptiX, 1920 × 1080, 128 samples. |
| Rivetcliff Freight | Full-scale shared-mainland three-layer campaign (Task B at seed-7 reset; Sky archipelago presentation camera with full-world baked ground cover). | Blender Cycles / OptiX, 1920 × 1080, 128 samples. |
| Minecraft | Step 1 of a Mine Diamond from Scratch run, in the Overworld. | Native Minecraft client via MineStudio/MCU, 640 × 360; HUD retained. |
| Mobile manipulation | PandaOmron lemon-tart run at video timestamp 05:20. | Native MuJoCo recording, 1152 × 648 pixel crop from 1280 × 720. |

The descriptions introduce the environments as a whole. Each Cycles cover shows
one region or layer of its shared world (see [the gallery](../../docs/demos.md)
for additional views). The robot recording reaches 20/21 milestones and does not
complete the task. Covers do not claim task performance.

Minecraft and RoboCasa do not have a Cycles exporter in this repository. Their
covers are native captures, not Cycles renders. The Minecraft wire JPEG has its
red and blue channels reversed by the MCU encoder; extraction restores RGB order
using the same correction documented in the harness. No brightness adjustment or
retouching is applied. The kitchen crop is `(x=64, y=72, width=1152, height=648)`:
it removes the video caption and keeps a 16:9 scene without resampling.

## Files and use

- `*-cover.png`: full-size render/capture outputs. Keep the 16:9 aspect ratio.
- `*-cover.webp`: quality-92 website copies at the same dimensions.
- [copy.json](copy.json): names, descriptions, taglines, scope, and alt text.
- [manifest.json](manifest.json): renderer reports, cameras, extraction details,
  source/image hashes, and state-preservation checks.
- `sources/minecraft-step-0000001.jpg`: original MCU wire JPEG retained for
  reproducible decoding; use the decoded cover for display.

The PNGs omit local Blender file paths. All pixel data and renderer settings are preserved.

Keep names and descriptions in accessible HTML or Markdown beside the images.
The website uses them as video posters. Its separate cover and video captions
identify the different scenes. Minecraft is suitable for cards up to 640 pixels
wide; a larger native capture is needed for a full-width high-resolution hero.

## Cycles rendering and fidelity

Blender 4.5.4 LTS, Cycles / OptiX GPU, 128 samples, denoising enabled, 6 maximum
light bounces, AgX with Medium High Contrast, using each world's native Cycles
style exposure (`blender_scene.py` / `blender_campaign_baked.py`), opaque PNG.

Camera-only exports verify that simulator state and RNG are unchanged. The
agent, terrain, collisions, clock, and weather are not moved or edited, and no
actions are executed. Existing presentation-only horizon ridges remain
decorative. Exporters retain their usual visibility/detail rules.

From the repository root, choose new output directories:

```bash
sbatch assets/covers/render_sparshoal.slurm .cache/sparshoal-island-new   # cover + region stills
sbatch assets/covers/render.slurm .cache/redpine-rivetcliff-covers-new
python -B assets/covers/extract_native.py .cache/native-covers-new
```

The Slurm scripts each request one GPU (30 minutes; two hours for the four Sparshoal Survey views), preserve numeric
snapshots and editable `.blend` files, and refuse CPU fallback. Native extraction
uses FFmpeg and the original files already in the repository. Large Cycles scene
files stay in the local render cache. No simulator or observation code is changed.
