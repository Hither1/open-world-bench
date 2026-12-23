# Demos and recordings

> **Archive.** The island, mountain and freight recordings and results here describe earlier builds. See the [current world guide](world-identities.md) before replaying or comparing runs.

### Videos

Each GIF is an 8-second, 480-pixel preview cut from the linked MP4; click it for
the full video. All runs are reference controllers or model lives, not
benchmark scores. More files and render settings are in [videos/](../videos/README.md).

| Rivetcliff Freight — Task B preview | Redpine Patrol — Task A preview |
| --- | --- |
| [![Rivetcliff Freight Task B preview clip](../assets/demos/readme/skylands.gif)](../videos/clips/skylands-b-preview-clip.mp4) | [![Redpine Patrol Task A preview clip](../assets/demos/readme/wildlands.gif)](../videos/clips/wildlands-a-preview-clip.mp4) |
| Milestones B01–B03 and B19–B20 of 24, 2 min 3 s. Privileged reference policy. Blender Cycles, OptiX, 64 spp. [MP4](../videos/clips/skylands-b-preview-clip.mp4) · [first person](../videos/clips/skylands-b-preview-clip-first-person.mp4) | Milestones A01–A05 and A09–A10 of 12, 52 s. Privileged reference controller. Blender Cycles, OptiX, 48 spp. [MP4](../videos/clips/wildlands-a-preview-clip.mp4) · [notes](../videos/wildlands/README.md) |
| **Lemon tart — mobile manipulation** | **Minecraft — Ender Dragon task** |
| [![PandaOmron lemon-tart run](../assets/demos/readme/lemon-tart.gif)](../videos/lemon-tart/lemon-tart-full.mp4) | [![Minecraft Ender Dragon task in The End](../assets/demos/readme/minecraft-ender-dragon.gif)](../videos/minecraft/ender-dragon-end-clip.mp4) |
| RoboCasa PandaOmron, one continuous run at 6×, 7 min 41 s, 20/21 milestones. The run fails after 6:41. MuJoCo's native renderer (no Cycles exporter). [MP4](../videos/lemon-tart/lemon-tart-full.mp4) · [notes](../videos/lemon-tart/README.md) | The End fight from one MFM life (Opus 5, diamond-kit diagnostic start). It destroys three end crystals using a recipe carried from the previous life, then the dragon strafes it; the dragon is not killed. Real Minecraft frames, 640×360 upscaled. [MP4](../videos/minecraft/ender-dragon-end-clip.mp4) · [notes](../videos/minecraft/README.md) |

The [Sparshoal Survey walkthroughs](../videos/teyvat/README.md) include the retired
Frostfall Spire task. The gallery below shows the shared island.

### Sparshoal Survey and Redpine Patrol — Blender renders

Sparshoal Survey and Redpine Patrol screenshots and recordings default to Blender Cycles,
with indirect lighting, cast shadows, reflective water, and smoother geometry.
The showcase images below use seed 7. Presentation renders use the live simulator
state; benchmark RGB observations retain their configured sensor renderer.
Blender failures are reported instead of silently falling back to CPU output.
Use `--renderer cpu` (or `--video-renderer cpu` for the benchmark runner) only
for an explicitly requested diagnostic render.

| Sparshoal Survey — Blender Cycles | Redpine Patrol — Blender Cycles |
| --- | --- |
| ![A Blightroot Valley shrine on the shared island](../assets/screenshots/teyvat-island-valley.png) | ![Redpine Patrol scene rendered in Blender](../assets/screenshots/wildlands-blender.png) |

Sparshoal Survey uses varied botanical meshes, irregular rocks, distinct structures, and
separate natural materials. The stills below show the shared island that all
three branching tasks use, each at its task's seed-7 reset with live fixtures;
only the presentation camera moves.

| Whole island (valley, massif, desert) | Zenith desert temple | Upper Frostfall massif |
| --- | --- | --- |
| ![The shared island from above the southern sea](../assets/screenshots/teyvat-island-overview.png) | ![A desert temple with watchtower and sealed archive door](../assets/screenshots/teyvat-island-desert.png) | ![The snowy upper massif with summit shards](../assets/screenshots/teyvat-island-summit.png) |

Blender 4.5.4 Cycles, OptiX (RTX PRO 6000 Blackwell), 128 samples, denoised,
1920 × 1080. Camera, state hashes, and source hashes are in
[teyvat-island-cycles.json](../assets/screenshots/teyvat-island-cycles.json); reproduce with
`sbatch assets/covers/render_teyvat.slurm NEW_OUTPUT_DIR`. At island scale the
relief is plain: each region keeps the simple terrain its task was designed on.

```bash
python -B -m owb.scripts.render_blender \
  --env teyvat wildlands --seed 7 --view showcase \
  --size 960 540 --samples 48 --blender /path/to/blender \
  --output /tmp/owb-blender-demo
```

Each export produces a PNG, an editable `.blend`, and a `.glb` for importing into
Godot. A live Godot backend and detailed authored character assets are future
work. See the [rendering guide](rendering.md) for setup, state capture,
and current limits.

### Rivetcliff Freight — construction demo

The agent grabs two beams, places them across the gap, walks over the completed
bridge, and activates the beacon. This seed-7 run uses the shared agent interface
and recorder: 30 decisions at 0.2 simulated seconds each, shown in a third-person
384 × 216 view. The policy is a scripted showcase of the introductory course.

![Rivetcliff Freight agent building a bridge and crossing to the beacon](../assets/demos/skylands.gif)

[Open the Rivetcliff Freight recording](../assets/demos/skylands.gif) ·
[Static preview](../assets/demos/skylands-preview.png) ·
[Controls and environment guide](skylands.md)

<details>
<summary>Reproduce the Rivetcliff Freight recording</summary>

After installing the `video` extra, run this from the repository root. Choose a
new output directory for each recording.

```python
from owb import make_env
from owb.bench import DemoPolicy, run_episode
from owb.env.skylands import default_config

cfg = default_config(small=True)
cfg.render_cfg.third_person = True
cfg.render_cfg.cam_distance = 5
cfg.render_cfg.cam_pitch_offset = -0.14
cfg.render_cfg.hud = True
cfg.sim_cfg.start_time = 0.38
with make_env("rivetcliff", native_config=cfg, image_size=(384, 216), max_steps=45) as env:
    run_episode(env, DemoPolicy(), seed=7,
                output_dir="/tmp/owb-skylands-readme-demo", video="gif")
```

</details>

