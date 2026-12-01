# Open-World Bench

**A benchmark for the memory of long-horizon embodied agents.**

Open-World Bench (OWB) evaluates whether an embodied agent can *remember* — across
hours of interaction, across sessions, and across changes to the world — the things it
has seen, learned, and been told. Most embodied benchmarks fit inside a single episode
and a single context window. OWB deliberately does not: tasks are designed so that the
information needed to act correctly was acquired long before it is needed, and must be
recalled, re-grounded, and acted upon.

## Environments

OWB bundles several open-world environments that span voxel crafting, large-scale
anime-styled 3D exploration, physics-driven puzzle traversal, and real-world robot
navigation. Each is a clean-room research environment inspired by the games below; no
game assets or code are redistributed.

| Wildlands | Skylands |
| --- | --- |
| [![Wildlands: forested cliffs, mountain landmarks, and turquoise water](assets/covers/wildlands-cover.png)](docs/wildlands.md) | [![Skylands: golden trees, floating islands, and a ruined arch across a construction gap](assets/covers/skylands-cover.png)](docs/skylands.md) |
| **Explore. Survive. Remember.** Explore a changing wilderness, manage supplies, and overcome environmental challenges. Remember landmarks, resources, and past discoveries to plan your next move. | **Build. Traverse. Remember.** Traverse floating islands, surface landscapes, and underground depths. Build crossings, transport cargo, and reuse earlier discoveries to complete journeys across all three layers. |

Cover views: Wildlands' procedural sandbox and Skylands' introductory Aster Reach
course, seed 7. Blender Cycles / OptiX, native 1920 × 1080, 128 samples.
[Assets, scope, and render settings](assets/covers/README.md).

| Environment | Inspired by | What it stresses |
| --- | --- | --- |
| `minecraft` | Minecraft | Open-ended crafting and building: deep tech trees, resource bookkeeping, base/landmark recall over very long horizons. |
| `teyvat` | Genshin Impact | Large anime-styled 3D island world: multi-stage quests, NPC dialogue, elemental interactions, long-range navigation and landmark memory. |
| `wildlands` | The Legend of Zelda: Breath of the Wild | Emergent physics and survival: shrine-style puzzles, weather and temperature, durable-vs-consumable resource tracking, exploration under partial maps. |
| `skylands` | The Legend of Zelda: Tears of the Kingdom | Vertical, three-layer worlds plus construction: combining parts into contraptions, reusing recipes discovered much earlier, sky/surface/depths cross-referencing. |
| `mobile_robot` | Real indoor/outdoor mobile robots | Grounded embodied navigation: continuous control, noisy sensing, semantic mapping, revisiting places and objects after long delays. The kitchen track is a RoboCasa PandaOmron lemon tart, specified in [docs/mobile-manipulation-tasks.md](docs/mobile-manipulation-tasks.md) and not yet wired into `owb.make_env`. |

[Teyvat branching campaigns](docs/teyvat-long-horizon-tasks.md) provide three
Genshin-inspired final goals: restore a snowy summit, cleanse five shrines and
defeat their sealed boss, or upgrade desert clearance and revisit ancient
archives. Use `owb.make_env("teyvat", task="cleansing", variant="full",
max_steps=40_000)`; tasks are `summit`, `cleansing`, and `desert`. The suite uses
persistent prerequisites and local clues, with no policy waypoint oracle.
[Native-action validation](docs/teyvat-campaign-validation.md) records feasibility
and independent replay separately from model or memory performance.

[Skylands long-horizon task designs](docs/skylands-long-horizon-tasks.md) outline
two campaigns with 15 and 24 milestones. The
[full-scale reference campaigns](docs/skylands-campaign-demos.md) now execute
57.9- and 124.4-minute journeys with independently verified action traces and a
[chaptered GPU Cycles video player](assets/demos/skylands-campaign/index.html).
Watch the Task B [preview clip](videos/clips/skylands-b-preview-clip.mp4)
([first person](videos/clips/skylands-b-preview-clip-first-person.mp4)); the
full walkthroughs exceed GitHub's file limit and are listed in
[videos/skylands](videos/skylands/README.md). A separate
[compact mechanics testbed](docs/skylands-reference-demos.md) supports regression checks.

## Evaluation results

Planned task success rates (%) for each model and environment. **—** means results
are pending; no benchmark success rates are reported yet. See the pilot below for
early milestone counts.

| Model | Minecraft | Teyvat | Wildlands | Skylands | Mobile robot |
| --- | --- | --- | --- | --- | --- |
| Opus5.5 | — | — | — | — | — |
| GPT-6-Astra | — | — | — | — | — |
| Gemini-4-Argon | — | — | — | — | — |

Published results will include the task suite/version, seeds, episode counts, and
action/model-call budgets used for comparison. Environments without a defined
task-success criterion will remain unscored.

### Pilot: memory baselines on Wildlands Task A

A first, single-seed pilot (2026-11-25) of agent-memory methods on the
[PRO-LONG harness](docs/prolong-baseline.md). All arms use GPT-6.1-Sol (Codex,
high effort) on Wildlands Task A, seed 7, with 12 milestones. *@ours* means the
method's memory updates are triggered by the database-memory cues instead of
its native schedule (after each milestone or each call). *rules* is the
database-memory store with rule-based cues.

| Arm | Milestones | Agent calls | Primitive actions | Wall (s) | Input tokens | Stop |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Control (no memory) | 4/12 | 196 | 3020 | 6767 | 6.1B | error |
| rules (database-memory) | **6/12** | 130 | 2618 | 3652 | 1.9B | death |
| [ReasoningBank](https://arxiv.org/abs/2509.25140) | **6/12** | 80 | 969 | 1870 | 0.49B | death |
| [ReasoningBank](https://arxiv.org/abs/2509.25140)@ours | 4/12 | 185 | 2740 | 6592 | 6.0B | error |
| [Mem0](https://arxiv.org/abs/2504.19413) | 4/12 | 63 | 717 | 2362 | 0.27B | death |
| [Mem0](https://arxiv.org/abs/2504.19413)@ours | **6/12** | 67 | 833 | 1734 | 0.31B | death |
| [ACE](https://arxiv.org/abs/2510.04618) | 5/12 | 84 | 1189 | 1906 | 0.63B | death |
| [ACE](https://arxiv.org/abs/2510.04618)@ours | 4/12 | 114 | 1318 | 4072 | 1.8B | death |
| [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952) | 4/12 | 58 | 827 | 6826 | 0.46B | error |
| [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952)@ours | 4/12 | 130 | 2150 | 6631 | 4.5B | death |
| [A-Mem](https://arxiv.org/abs/2502.12110) | 4/12 | 73 | 834 | 6668 | 0.48B | error |
| [A-Mem](https://arxiv.org/abs/2502.12110)@ours | 4/12 | 130 | 2034 | 5708 | 2.8B | death |

These numbers are preliminary and do not rank the methods:

- Each arm is a single run on a single seed, and all arms score 4 to 6 of 12.
- Arms did not use equal budgets. Most stopped early at the agent's first
  death. Runs that reached about 6,700 s wall time ended with
  `inference_or_interface_error`, so the control was also cut short.
- *error* is `inference_or_interface_error`; *death* is the agent dying.

Runs: `runs/base-wild-a-20261125{,-ace,-amem}/` (control in
`runs/prolong-base-20261125/wildlands-a/`), from OWB `ab7b3a9` and
database-memory `2fcc3eb`.

## Latest demos

### Videos

Each GIF is an 8-second, 480-pixel preview cut from the linked MP4; click it for
the full video. All runs are reference controllers or model lives, not
benchmark scores. More files and render settings are in [videos/](videos/README.md).

| Teyvat — full-scale Task B (draft) | Skylands — Task B preview |
| --- | --- |
| [![Teyvat full-scale Task B reference run](assets/demos/readme/teyvat.gif)](videos/teyvat/teyvat-fullscale-24-milestones.mp4) | [![Skylands Task B preview clip](assets/demos/readme/skylands.gif)](videos/clips/skylands-b-preview-clip.mp4) |
| 24 milestones on the 1,760 m island, seed 7, 4 min 50 s at 4× timelapse. Privileged reference controller. Blender Cycles, OptiX, 64 spp. [MP4](videos/teyvat/teyvat-fullscale-24-milestones.mp4) · [notes](videos/teyvat/README.md) | Milestones B01–B03 and B19–B20 of 24, 2 min 3 s. Privileged reference policy. Blender Cycles, OptiX, 64 spp. [MP4](videos/clips/skylands-b-preview-clip.mp4) · [first person](videos/clips/skylands-b-preview-clip-first-person.mp4) |
| **Wildlands — Task A preview** | **Lemon tart — mobile manipulation** |
| [![Wildlands Task A preview clip](assets/demos/readme/wildlands.gif)](videos/clips/wildlands-a-preview-clip.mp4) | [![PandaOmron lemon-tart run](assets/demos/readme/lemon-tart.gif)](videos/lemon-tart/lemon-tart-full.mp4) |
| Milestones A01–A05 and A09–A10 of 12, 52 s. Privileged reference controller. Blender Cycles, OptiX, 48 spp. [MP4](videos/clips/wildlands-a-preview-clip.mp4) · [notes](videos/wildlands/README.md) | RoboCasa PandaOmron, one continuous run at 6×, 7 min 41 s, 20/21 milestones. The run fails after 6:41. MuJoCo's native renderer (no Cycles exporter). [MP4](videos/lemon-tart/lemon-tart-full.mp4) · [notes](videos/lemon-tart/README.md) |
| **Minecraft — Ender Dragon task** | |
| [![Minecraft Ender Dragon task in The End](assets/demos/readme/minecraft-ender-dragon.gif)](videos/minecraft/ender-dragon-end-clip.mp4) | |
| The End fight from one MFM life (Opus 5, diamond-kit diagnostic start). It destroys three end crystals using a recipe carried from the previous life, then the dragon strafes it; the dragon is not killed. Real Minecraft frames, 640×360 upscaled. [MP4](videos/minecraft/ender-dragon-end-clip.mp4) · [notes](videos/minecraft/README.md) | |

### Teyvat and Wildlands — Blender renders

Teyvat and Wildlands screenshots and recordings default to Blender Cycles,
with indirect lighting, cast shadows, reflective water, and smoother geometry.
The showcase images below use seed 7. Presentation renders use the live simulator
state; benchmark RGB observations retain their configured sensor renderer.
Blender failures are reported instead of silently falling back to CPU output.
Use `--renderer cpu` (or `--video-renderer cpu` for the benchmark runner) only
for an explicitly requested diagnostic render.

| Teyvat — Blender Cycles | Wildlands — Blender Cycles |
| --- | --- |
| ![Teyvat scene rendered in Blender](assets/screenshots/teyvat-diverse-cycles.png) | ![Wildlands scene rendered in Blender](assets/screenshots/wildlands-blender.png) |

Teyvat now uses varied botanical meshes, irregular rocks, distinct relay
structures, and separate natural materials.

```bash
python -B -m owb.scripts.render_blender \
  --env teyvat wildlands --seed 7 --view showcase \
  --size 960 540 --samples 48 --blender /path/to/blender \
  --output /tmp/owb-blender-demo
```

Each export produces a PNG, an editable `.blend`, and a `.glb` for importing into
Godot. A live Godot backend and detailed authored character assets are future
work. See the [rendering guide](docs/rendering.md) for setup, state capture,
and current limits.

### Skylands — construction demo

The agent grabs two beams, places them across the gap, walks over the completed
bridge, and activates the beacon. This seed-7 run uses the shared agent interface
and recorder: 30 decisions at 0.2 simulated seconds each, shown in a third-person
384 × 216 view. The policy is a scripted showcase of the introductory course.

![Skylands agent building a bridge and crossing to the beacon](assets/demos/skylands.gif)

[Open the Skylands recording](assets/demos/skylands.gif) ·
[Static preview](assets/demos/skylands-preview.png) ·
[Controls and environment guide](docs/skylands.md)

<details>
<summary>Reproduce the Skylands recording</summary>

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
with make_env("skylands", native_config=cfg, image_size=(384, 216), max_steps=45) as env:
    run_episode(env, DemoPolicy(), seed=7,
                output_dir="/tmp/owb-skylands-readme-demo", video="gif")
```

</details>

## Why memory

Each environment contributes tasks along the same axes, so results are comparable
across them:

- **Spatial memory** — recall where a place, resource, or object was, and get back to it.
- **Episodic memory** — recall *what happened*: who said what, which door was opened,
  what a trial-and-error attempt already ruled out.
- **Procedural memory** — reuse a recipe, build, or route discovered many steps earlier.
- **Interference and staleness** — the world changes; the agent must notice that what it
  remembers is no longer true.
- **Cross-session persistence** — an episode is paused and resumed, or a task spans
  several episodes in the same world seed.

Tasks are evaluated on task success and on memory-specific probes (targeted queries
and detours that are only solvable with the right recollection), not on reward alone.

## Status

Early and under active construction. Wildlands (`owb/`) now connects voxel terrain,
rendering, traversal, weather, gathering, cooking, and survival in a runnable
Gymnasium environment. The anime-styled world lives in `open_world_bench/`.
Skylands adds a runnable layered construction course on the Wildlands simulator.
Task suites and baseline agents are still being filled in. APIs will change
without notice until a tagged release.

## Run the environments

### Try a GPT-6-Astra agent

The shared runner supports a vision policy that reads RGB observations and sensors,
keeps bounded episode-local memory, and chooses actions through the Responses API.
Set `OPENAI_API_KEY` in your environment, then run:

```bash
pip install -e ".[agent,video]"
python -B -m owb.scripts.benchmark --env skylands teyvat wildlands \
  --seed 7 --steps 12 --size 320 240 --policy openai --model gpt-6-astra \
  --max-model-calls 12 --video gif --output runs/astra-trial
```

This makes up to 12 paid model requests per environment and saves video, actions,
memory notes, latency, and token usage. It checks the observation/action loop;
longer runs are needed to evaluate task performance. See the
[embodied agent guide](docs/embodied-agent.md) for limits and evaluation details.
The guide also covers `--policy codex --codex-account-home /path/to/account` for
using a saved Codex login, including the local `roboharness04` account.
For Claude Opus 5.5 with your default Claude login, use `--policy claude
--claude-account-home ~/.claude --model claude-opus-5-5` with the same environment
and recording options. Gemini 4 Argon uses `--policy gemini --model gemini-4-argon`
with `--gemini-account-home ~/.gemini --gemini-account-email you@gmail.com` after
signing in to Gemini CLI with Google. All policies validate actions before stepping
the simulator.

### Shared and native interfaces

Use `owb.make_env("teyvat")` or `owb.make_env("wildlands")` for a shared agent
interface, mixed-environment batching, and recording. See the
[shared framework guide](docs/framework.md). `owb.make_env("skylands")` runs the
new construction course through the same interface (now schema version 3).
In every environment the agent can click a small map logo on screen to open a
[fog-of-war map of the whole world](docs/framework.md#world-map); regions it has
not explored stay in shadow.

```bash
python -B -m owb.scripts.benchmark --env skylands --seed 7 --steps 45 \
  --size 384 216 --policy demo --video gif --output /tmp/owb-skylands-demo
```

Record both with the same policy and recorder, using the presentation preset:

```bash
pip install -e ".[video]"
PYTHONDONTWRITEBYTECODE=1 python -m owb.scripts.benchmark \
  --env teyvat wildlands --seed 7 --steps 40 --size 384 216 \
  --policy demo --quality presentation --video gif \
  --output /tmp/owb-readme-demo
```

Each environment gets its own GIF, configuration, event log, and episode summary.
Choose a new output directory for another run; existing recordings are preserved.
Use `--quality fast` for lower-cost rendering.

The native Wildlands demo is also available:

```bash
python -m owb.scripts.wildlands --seed 7 --steps 100 --output /tmp/wildlands.ppm
python -m owb.scripts.wildlands --interactive --steps 3000
```

For agents, import `owb` and use `gymnasium.make("OpenWorldBench/Wildlands-Small-v0")`.
See [the Wildlands guide](docs/wildlands.md) for actions, observations, configuration,
terminal controls, and current limitations. Rendering runs on the CPU without a display.

## Installation

```bash
git clone <repo-url>
cd open-world-bench
pip install -e ".[gl,video,dev]"
```

Python 3.10+. Extras: `gl` (OpenGL rendering), `video` (episode recording),
`fast` (numba-accelerated world generation), `dev` (tests).

## Teyvat: party and elemental combat

The anime-styled environment runs headlessly with the NumPy renderer. Its default
party is Kestrel (ember), Maren (tide), and Wren (gale). Nym (frost), Vex (spark),
and Boro (stone) are also available; configure one to four slots with `PartyConfig`.
Each member keeps their own health, energy, skill cooldown, and burst cooldown when
swapped out. Basic attacks are physical; skills and bursts apply elements.

```python
import gymnasium as gym
import numpy as np
import open_world_bench  # registers the Gymnasium environments
from open_world_bench import PartyConfig

env = gym.make(
    "OpenWorldBench/Genshin-Small-v0",
    backend="soft",
    text_obs=True,
    party=PartyConfig(members=("maren", "kestrel", "wren")),
)
obs, info = env.reset(seed=7)

# Cast Maren's tide skill. Enemies within 6.5 m acquire a decaying tide aura.
action = {
    "move": np.zeros(2, dtype=np.float32),
    "look": np.zeros(2, dtype=np.float32),
    "buttons": np.array([0, 0, 0, 0, 0, 1, 0], dtype=np.int8),
    "swap": 0,
}
obs, reward, terminated, truncated, info = env.step(action)

# Switch to Kestrel and cast ember in the same step. A nearby soaked enemy
# in the forward attack cone triggers Steamburst.
action["swap"] = 2
obs, reward, terminated, truncated, info = env.step(action)
print(info["active_character"], info["event_details"])
env.close()
```

| Control | Meaning |
| --- | --- |
| `move`, `look` | Two floats each in `[-1, 1]`; camera-relative motion and camera rotation. |
| `buttons` | Seven bits: jump, sprint, interact, physical attack, climb, skill, burst. |
| `swap` | `0` keeps the active character; `1..N` selects a party slot. Swaps have a one-second cooldown. |
| `flat_actions=True` | Fifteen floats: move (2), look (2), buttons (7), swap requests (4). Buttons fire above zero; the largest positive valid-slot request wins. |

Controls execute in the order swap, movement/world update, interact, attack, skill,
burst. Attacks and abilities fire once per agent step, regardless of `action_repeat`.
Unavailable skills, bursts, or swaps do nothing. Bursts require 60 energy, earned
passively, on hits, and through reactions. Legacy five-button and nine-float inputs
remain accepted; `party=None` restores the original action and observation spaces.

Observations include `rgb`, `proprio`, `task`, and a 30-float `party` vector. The first
28 values contain four padded slots of seven values: active, health fraction,
energy fraction, skill cooldown readiness, burst cooldown readiness, element ID / 6,
and alive. The last two are shield strength / 100 and swap cooldown readiness.
Burst cooldown readiness alone does not imply sufficient energy. With
`text_obs=True`, `instruction` adds the current quest text. `info["party"]` reports
member summaries; `info["event_details"]` includes reaction names, damage, shield
breaks, swaps, and defeats. Event slot indices are zero-based.

All eight reactions are connected: Steamburst, Thaw, Glaciate, Conduit,
Shattercharge, Overpressure, Squall, and Encase. Reactions can splash damage,
freeze or stun enemies, spread auras, knock enemies back, or grant shields.
Beacon guards carry elemental shields. Downed characters automatically yield to
an alive party member; a party wipe revives the team at a waypoint by default.
With `WorldConfig(respawn_on_death=False)`, a wipe terminates the episode.

Character colors, floating enemy aura markers, shield rings, and short skill
effects appear in RGB observations. `env.unwrapped.render_hd()` also overlays party
health, energy, and skill readiness. Skills currently apply immediately; persistent
fields, travelling projectiles, and combat line-of-sight checks remain future work.

Run the combat and environment contract checks with:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider tests/test_combat.py
```

## License

MIT — see [LICENSE](LICENSE). Environments are original implementations; the games
listed above are referenced only to describe the setting each environment evokes, and
are trademarks of their respective owners.

## Citation

If you use Open-World Bench in your research, please cite:

```bibtex
@misc{openworldbench2026,
  title        = {Open-World Bench: Benchmarking Memory in Long-Horizon Embodied Agents},
  author       = {Su, Chloe and Du, Yilun},
  year         = {2026},
  howpublished = {\url{https://github.com/Hither1/open-world-bench}}
}
```
