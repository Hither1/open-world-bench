# Open-World Bench

**A benchmark for the memory of long-horizon embodied agents.**

Open-World Bench (OWB) evaluates whether an embodied agent can *remember* — across
hours of interaction, across sessions, and across changes to the world — the things it
has seen, learned, and been told. Most embodied benchmarks fit inside a single episode
and a single context window. OWB deliberately does not: tasks are designed so that the
information needed to act correctly was acquired long before it is needed, and must be
recalled, re-grounded, and acted upon.

## Quickstart

Python 3.10+. Run a short example without model credentials, Blender, or a display:

```bash
git clone https://github.com/Hither1/open-world-bench.git
cd open-world-bench
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
owb list
owb run --task skylands/bridge-v1 --policy demo --max-steps 45 --output runs/first-run
owb report runs/first-run
```

The run saves configuration, actions, a summary, and an independent replay check.
Use a new output directory for each run. The fixed bridge demo tests the interface;
it is not a learned baseline or a memory evaluation.

For an installation check across all three shared environments:

```bash
owb evaluate --suite smoke-v1 --output runs/smoke
```

[Installation, custom agents, suites, and replay](docs/release.md) ·
[Example agent](examples/random_agent.py) ·
[Shared API](docs/framework.md) · [Demo gallery](docs/demos.md) ·
[Teyvat combat](docs/teyvat-combat.md)

`core-v1` is a versioned **candidate** evaluation protocol; full multi-seed
validation is still required before a scored release. `owb list` distinguishes
compact courses from full-scale tasks. Minecraft and RoboCasa require
external setup and are not yet registered with the common CLI.

## Environments

OWB spans voxel crafting, large-scale 3D exploration, physics-driven traversal,
and robot manipulation. Teyvat, Wildlands, and Skylands are original research
simulators inspired by the games below. Minecraft runs the real game through
MineStudio; mobile manipulation uses a RoboCasa kitchen and PandaOmron robot.

| Teyvat | Minecraft | Mobile manipulation |
| --- | --- | --- |
| [![Teyvat island landscape](assets/covers/teyvat-cover.png)](docs/teyvat-long-horizon-tasks.md) | [![Minecraft forest and survival inventory](assets/covers/minecraft-cover.png)](docs/minecraft-long-horizon-tasks.md) | [![PandaOmron robot working in a kitchen](assets/covers/mobile-manipulation-cover.png)](docs/mobile-manipulation-tasks.md) |
| **Explore. Solve. Remember.** Explore an island world of quests, elemental puzzles, and combat. Remember clues, landmarks, and earlier discoveries to unlock new paths and complete distant objectives. | **Gather. Craft. Remember.** Gather resources, craft tools, and progress from basic survival to deep mining and exploration. Remember recipes, routes, and useful procedures across long journeys. | **Navigate. Manipulate. Remember.** Navigate a kitchen, handle ingredients and tools, and carry out cooking tasks. Remember object locations, recipe instructions, and appliance controls through cleanup. |

| Wildlands | Skylands |
| --- | --- |
| [![Wildlands: forested cliffs, mountain landmarks, and turquoise water](assets/covers/wildlands-cover.png)](docs/wildlands.md) | [![Skylands: golden trees, floating islands, and a ruined arch across a construction gap](assets/covers/skylands-cover.png)](docs/skylands.md) |
| **Explore. Survive. Remember.** Explore a changing wilderness, manage supplies, and overcome environmental challenges. Remember landmarks, resources, and past discoveries to plan your next move. | **Build. Traverse. Remember.** Traverse floating islands, surface landscapes, and underground depths. Build crossings, transport cargo, and reuse earlier discoveries to complete journeys across all three layers. |

Teyvat, Wildlands, and Skylands covers: seed 7, Blender Cycles / OptiX, native
1920 × 1080, 128 samples. Skylands shows the introductory Aster Reach course.
Minecraft: native 640 × 360 game capture. Mobile manipulation: a 1152 × 648 crop
from the MuJoCo recording. Neither native capture is upscaled or rendered in Cycles.
[Assets, scope, and render settings](assets/covers/README.md).

| Environment | Inspired by | What it stresses |
| --- | --- | --- |
| `minecraft` | Minecraft | Open-ended crafting and building: deep tech trees, resource bookkeeping, base/landmark recall over very long horizons. |
| `teyvat` | Genshin Impact | Large anime-styled 3D island world: multi-stage quests, NPC dialogue, elemental interactions, long-range navigation and landmark memory. |
| `wildlands` | The Legend of Zelda: Breath of the Wild | Emergent physics and survival: shrine-style puzzles, weather and temperature, durable-vs-consumable resource tracking, exploration under partial maps. |
| `skylands` | The Legend of Zelda: Tears of the Kingdom | Vertical, three-layer worlds plus construction: combining parts into contraptions, reusing recipes discovered much earlier, sky/surface/depths cross-referencing. |
| `mobile_robot` | Real indoor/outdoor mobile robots | Grounded embodied navigation: continuous control, noisy sensing, semantic mapping, revisiting places and objects after long delays. The kitchen track is a RoboCasa PandaOmron lemon tart, specified in [docs/mobile-manipulation-tasks.md](docs/mobile-manipulation-tasks.md) and not yet wired into `owb.make_env`. |

[Teyvat branching tasks](docs/teyvat-long-horizon-tasks.md) provide three
Genshin-inspired final goals: restore a snowy summit, cleanse five shrines and
defeat their sealed boss, or upgrade desert clearance and revisit ancient
archives. Use `owb.make_env("teyvat", task="cleansing", variant="full",
max_steps=40_000)`; tasks are `summit`, `cleansing`, and `desert`. The suite uses
persistent prerequisites and local clues, with no policy waypoint oracle.
[Native-action validation](docs/teyvat-branching-validation.md) records feasibility
and independent replay separately from model or memory performance.

[Skylands long-horizon task designs](docs/skylands-long-horizon-tasks.md) outline
two tasks with 15 and 24 milestones. The
[full-scale reference tasks](docs/skylands-full-scale-demos.md) now execute
57.9- and 124.4-minute journeys with independently verified action traces and a
[chaptered GPU Cycles video player](assets/demos/skylands-campaign/index.html).
Watch the Task B [preview clip](videos/clips/skylands-b-preview-clip.mp4)
([first person](videos/clips/skylands-b-preview-clip-first-person.mp4)); the
full walkthroughs exceed GitHub's file limit and are listed in
[videos/skylands](videos/skylands/README.md). A separate
[compact mechanics testbed](docs/skylands-reference-demos.md) supports regression checks.

Wildlands and the Skylands surface are set on [one shared mainland](docs/mainland.md):
the same coast, central heartland and surrounding regions, each at its own scale.

## Evaluation pipeline

[![Open-World Bench evaluation pipeline](assets/evaluation/evaluation-pipeline.png)](assets/evaluation/evaluation-pipeline.pdf)

OWB evaluates agents with host-only metrics sealed by deterministic action-log replay (`owb verify`), separating **Task Diagnostics** from **Memory Diagnostics** so end-to-end behaviour is never conflated with memory internals:

- **Task diagnostics** — task outcomes and search vs. execution (`search.json`), per-milestone efficiency (`milestones.json`: cumulative and Δ steps, wall/simulated time, and acting + memory tokens with survivorship-safe `reached/N`), and local action safety (`local_eval.json`: survival, resource, and mechanism harm plus repeated harm, kept separate from control errors).
- **Memory diagnostics** — [memory-ladder](docs/memory-ladder.md) gaps (perception, memory, exploration) and [Tier 2 per-dimension probes](docs/memory-dimensions.md) (working, episodic, spatial, semantic, procedural; score minus matched control with validity window ≤ 6), write/read/use attribution, and **accumulation degradation** (fixed-delay sweeps measuring whether retrieval recall `R(M)` and conditional reasoning `Acc(M | retrieved)` drop as accumulated memory volume `M` grows, alongside stale/interference errors).

Regenerate the figure ([PDF](assets/evaluation/evaluation-pipeline.pdf), [PNG](assets/evaluation/evaluation-pipeline.png)) with `python -m owb.scripts.plot_evaluation_pipeline`. See [docs/release.md](docs/release.md) for replay verification and grouped report commands (`owb report`).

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

### Pilot: memory baselines

A first, single-seed pilot (2026-12-01) runs each published method as released.
Each method keeps its own agent loop, its released code, and its own embeddings
and stores. Each places its memory in the prompt where its own agent does and
updates it at its own moments. For example, ReasoningBank
extracts a record after every task, and Mem0 adds to its store every turn.

All arms share OWB's per-decision model agent and episode runner. Each decision is
one primitive action chosen from the current image, the allowlisted sensors and
the six most recent steps. OWB's free-form memory note is removed, so the method's
memory is the only memory. *No memory* is the same agent with nothing added.

Every arm uses GPT-6.1-Sol (Codex, high effort), seed 7. Budgets: 400 decisions,
6000 primitive actions and 10 hours of wall time. The agent has three continues
after a death; a fourth death ends the episode. Every run's action log is
replay-verified.

Milestones reached per task (bold: best in column; *running*: not yet finished):

| Method | Wildlands Task A | Skylands Task A | Teyvat Frostfall Spire |
| --- | ---: | ---: | ---: |
| No memory | **3/12** | *running* | *running* |
| [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952) | **3/12** | *running* | *running* |
| [ReasoningBank](https://arxiv.org/abs/2509.25140) | 2/12 | *running* | *running* |
| [A-Mem](https://arxiv.org/abs/2502.12110) | 2/12 | *running* | *running* |
| [ACE](https://arxiv.org/abs/2510.04618) | 1/12 | *running* | *running* |
| [Mem0](https://arxiv.org/abs/2504.19413) | 1/12 | *running* | *running* |
| [PRO-LONG](https://github.com/alexisfox7/PRO-LONG) | | | |
| [VISTA](https://arxiv.org/abs/2610.02200) | | | |

Wildlands Task A run details:

| Method | Decisions | Primitive actions | Wall (s) | Agent input tokens | Memory LLM calls | Deaths | Stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| No memory | 400 | 2857 | 9140 | 6.0M | 0 | 2 | decisions |
| Dynamic Cheatsheet | 400 | 3468 | 12449 | 7.8M | 17 | 1 | decisions |
| ReasoningBank | 400 | 2291 | 11641 | 6.1M | 28 | 1 | decisions |
| A-Mem | 276 | 1895 | 36061 | 15.5M | 825 | 0 | wall time |
| ACE | 400 | 1367 | 8770 | 6.2M | 2 | 0 | decisions |
| Mem0 | 400 | 812 | 14500 | 6.0M | 399 | 0 | decisions |

These numbers are preliminary and do not rank the methods yet:

- *Agent input tokens* counts the acting model only. *Memory LLM calls* are the
  method's own calls to the same model. A-Mem makes about three per decision, so it
  reached the wall-time limit after 276 decisions.
- ACE curates its playbook only after a completed task, and it completed one, so
  it made only two memory calls.

Runs: `/n/netscratch/sham_lab/Lab/chloe00/mdb-runs/native-wildlands-a-20261201-65196248/`,
from OWB `05a9107` and database-memory `70e0010`, plus the uncommitted `mdb/native`
code archived in the run folder (Wildlands Task A). Skylands Task A and Teyvat
Frostfall Spire runs are in progress.
MIRIX and the VISTA harness are wired in and pending.

## Demos

See the [demo gallery](docs/demos.md) for videos, Cycles screenshots, render
settings, and reproduction commands. These demonstrations are separate from
benchmark scores.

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

Memory is evaluated in [two tiers](docs/memory-dimensions.md). Tier 1 is the
integrated long tasks. Tier 2 is short, generated probe families, one per
dimension (working, episodic, spatial, semantic, procedural), each with
difficulty knobs and a matched control (Wildlands so far, suite `memory-v1`).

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
using a saved Codex login, with the intended account profile.
For Claude Opus 5.5 with your default Claude login, use `--policy claude
--claude-account-home ~/.claude --model claude-opus-5-5` with the same environment
and recording options. Gemini 4 Argon uses `--policy gemini --model gemini-4-argon`
with `--gemini-account-home ~/.gemini --gemini-account-email you@gmail.com` after
signing in to Gemini CLI with Google. All policies validate actions before stepping
the simulator.

### Shared and native interfaces

Every runnable task uses one agent interface (schema version 4), with
mixed-environment batching and recording: `owb.make_env("teyvat", task="desert")`,
`owb.make_env("wildlands", task="task-a")`, `owb.make_env("skylands", task="task-b")`,
or a task id such as `owb.make_env("wildlands/task-a-v1")`. The Wildlands and
Skylands authored tasks add an object `target` control that Teyvat does not
have; `control_mask` reports it. See the [shared framework guide](docs/framework.md).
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

## License

MIT — see [LICENSE](LICENSE). Environments are original implementations; the games
listed above are referenced only to describe the setting each environment evokes, and
are trademarks of their respective owners.

## Citation

If you use Open-World Bench in your research, please cite:

```bibtex
@misc{openworldbench2026,
  title        = {Open-World Bench: Benchmarking Memory in Long-Horizon Embodied Agents},
  author       = {Su, Chloe and Tao, Yiran and Wu, Feiyang and Du, Yilun},
  year         = {2026},
  howpublished = {\url{https://github.com/Hither1/open-world-bench}}
}
```
