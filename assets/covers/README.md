# Environment covers

The three OWB covers show earlier builds. Their labels identify the [current worlds](../../docs/world-identities.md). The historical ZIP retains its original labels.

Matching 16:9 covers for all five environments on the project website and GitHub
README. Each image comes from the actual environment. PNG originals and WebP
delivery copies retain their native pixel dimensions; none is upscaled.

| Environment | Cover | Tagline |
| --- | --- | --- |
| Sparshoal Survey | ![Sparshoal Survey](teyvat-cover.png) | **Explore. Solve. Remember.** |
| Redpine Patrol | ![Redpine Patrol](wildlands-cover.png) | **Explore. Survive. Remember.** |
| Rivetcliff Freight | ![Rivetcliff Freight](skylands-cover.png) | **Build. Traverse. Remember.** |
| Minecraft | ![Minecraft](minecraft-cover.png) | **Gather. Craft. Remember.** |
| Mobile manipulation | ![Mobile manipulation](mobile-manipulation-cover.png) | **Navigate. Manipulate. Remember.** |

## Short descriptions

**Sparshoal Survey.** A gale is closing in on the fleet. Read the tide gauges at the inlet and jetty, tune two wind stations and combine their readings at the forecast desk. Carry the warning back to the coast radio.

**Minecraft.** Gather resources, craft tools, and progress from basic survival to deep mining and exploration. Remember recipes, routes, and useful procedures across long journeys.

**Mobile manipulation.** Navigate a kitchen, handle ingredients and tools, and carry out cooking tasks. Remember object locations, recipe instructions, and appliance controls through cleanup.

**Redpine Patrol.** A landslide has cut the road to Reedbank. Ride to the mountain intake, learn how to run its machinery and reopen the evacuation route before the valley floods.

**Rivetcliff Freight.** The freight network has failed. Rig a barge, send a cable car across a broken span and get the right cargo to a refuge three levels away.

## Source and scope

| Cover | Actual scene | Renderer and output |
| --- | --- | --- |
| Sparshoal Survey | A Blightroot Valley shrine on the one shared Sparshoal Survey island, cleansing task at its seed-7 reset; independent presentation camera. | Blender Cycles / OptiX, 1920 × 1080, 128 samples. |
| Redpine Patrol | Shared-mainland reference world (Task B at seed-7 reset; elevated 3/4 courtyard presentation camera). | Blender Cycles / OptiX, 1920 × 1080, 128 samples. |
| Rivetcliff Freight | Seed-7 reset of the introductory Aster Reach construction course, full-size variant. | Blender Cycles / OptiX, 1920 × 1080, 128 samples. |
| Minecraft | Step 1 of a Mine Diamond from Scratch run, in the Overworld. | Native Minecraft client via MineStudio/MCU, 640 × 360; HUD retained. |
| Mobile manipulation | PandaOmron lemon-tart run at video timestamp 05:20. | Native MuJoCo recording, 1152 × 648 pixel crop from 1280 × 720. |

The descriptions introduce the environments as a whole. The Rivetcliff Freight cover does
not depict its larger cargo/restoration campaigns, and the Sparshoal Survey cover shows one
region of the island (see [the gallery](../../docs/demos.md) for the others). The robot recording reaches 20/21
milestones and does not complete the task. Covers do not claim task performance.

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
- [covers.zip](covers.zip): all five covers in both formats, copy, and provenance.
- `sources/minecraft-step-0000001.jpg`: original MCU wire JPEG retained for
  reproducible decoding; use the decoded cover for display.

Keep names and descriptions in accessible HTML or Markdown beside the images.
The website uses them as video posters. Its separate cover and video captions
identify the different scenes. Minecraft is suitable for cards up to 640 pixels
wide; a larger native capture is needed for a full-width high-resolution hero.

## Cycles rendering and fidelity

Blender 4.5.4 LTS, Cycles / OptiX GPU, 128 samples, denoising enabled, 6 maximum
light bounces, AgX with Medium High Contrast, display exposure +0.65, opaque PNG.
The exposure is a display setting and does not change simulated lighting.

Camera-only exports verify that simulator state and RNG are unchanged. The
agent, terrain, collisions, clock, and weather are not moved or edited, and no
actions are executed. Existing presentation-only horizon ridges remain
decorative. Exporters retain their usual visibility/detail rules.

From the repository root, choose new output directories:

```bash
sbatch assets/covers/render_teyvat.slurm .cache/teyvat-island-new   # cover + region stills
sbatch assets/covers/render.slurm .cache/wildlands-skylands-covers-new
python -B assets/covers/extract_native.py .cache/native-covers-new
```

The Slurm scripts each request one GPU (30 minutes; two hours for the four Sparshoal Survey views), preserve numeric
snapshots and editable `.blend` files, and refuse CPU fallback. Native extraction
uses FFmpeg and the original files already in the repository. Large Cycles scene
files stay in the local render cache. No simulator or observation code is changed.
