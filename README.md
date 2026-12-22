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
| `mobile_robot` | Real indoor/outdoor mobile robots | Grounded embodied navigation: continuous control, noisy sensing, semantic mapping, revisiting places and objects after long delays. The kitchen track has two RoboCasa PandaOmron tasks, the lemon tart and the guest dessert, both in `owb.make_env` and `core-v1` (see [Kitchen tasks](#kitchen-tasks-the-lemon-tart-and-the-new-guest-dessert)). |

[Teyvat branching tasks](docs/teyvat-long-horizon-tasks.md) provide two
Genshin-inspired final goals: cleanse five shrines and defeat their sealed boss,
or upgrade desert clearance and revisit ancient archives. Use
`owb.make_env("teyvat", task="cleansing", variant="full", max_steps=40_000)`;
tasks are `cleansing` and `desert` (`summit` was removed from the benchmark).
The suite uses persistent prerequisites and local clues, with no policy waypoint oracle.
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

### Kitchen tasks: the lemon tart and the new guest dessert

Two long tasks run in one fixed RoboCasa kitchen with the PandaOmron mobile manipulator.
The seed decides only where items lie, the hidden oven-knob order, the robot's start pose,
and (guest dessert) the guests and their orders. Status in full:
[docs/status-2026-12-12.md](docs/status-2026-12-12.md).

| | [Lemon tart](docs/mobile-manipulation-tasks.md) | [Guest dessert](docs/guest-dessert-task.md) (new) |
| --- | --- | --- |
| Task id | `mobile_manipulation/lemon-tart-v1` | `mobile_manipulation/guest-dessert-v1` |
| Milestones | 21 | 30, with a break after milestone 20 |
| What it asks | Bake a lemon tart from a recipe card, then put every ingredient and tool back where it came from | Find the living room, read four guests' name cards, bake four mini tarts with the fruit each guest ordered, serve each tart at the right seat after a break, then clean up |
| Memory it needs | Item homes, the oven-knob order found by trial and reused for the second bake | The same, plus who ordered what (the cards are gone after the break), exact fruit counts, the door route, and the knob order across the break |

**The guest dessert** spans three rooms joined by unsprung doors. The living room is behind a
different door on each seed. It uses 4 mini tart pans, 4 small saucepans, 3 lemons,
9 strawberries and 21 blueberries. At the break the name cards are cleared and the doors shut,
so the seat each guest ordered for has to be remembered (`seat_binding`). Scores include
`fruit_counts` (exact totals), the door route, `knob_memory` and restore/drop counts. The
working-memory probe `WM-GD1` is a candidate.

**Three action interfaces, each reported as its own information condition:**

- **`middle` (the new default for both tasks; condition `assisted_interactions`).** The model
  drives the base itself (move/turn) and names one interaction at a time on a target it can
  see and reach: `open`, `close`, `take`, `put`, `pour`, `cut`, `stir`, `tip`, `press`, `turn`,
  `slide`, plus `none` (which may repeat 1-30 times). Reach is 0.9 m for items and 1.0 m for
  fixtures, within ±60° and with a clear line. The environment carries out the interaction by
  rule and says what happened or why it was refused. There is no `goto` and no `read`: the
  model navigates and reads from the camera image. Guest-specific rules: doors move only by
  open/close, what is visible depends on the room, a name card is read once lifted, and seats
  and the fridge drawer are `put` targets.
  [Lemon middle](docs/middle-interface.md) · [guest middle](docs/guest-middle-interface.md).
- **`skills` (`assisted_skills`).** 17 object-level skills (18 for the guest, which adds `pass`),
  including `goto` and `read`, run by scripted controllers that read simulator poses.
- **native 12-D / `low_level` (`observation_only`).** Arm, torso, base and gripper control.

**Reference traces.** Every trace is replayed from reset in a fresh process and must match to
the last digit. All of them were re-verified on the merged code.

| Trace | Seeds | Size |
| --- | --- | --- |
| Lemon, middle oracle | 1, 7, 19, 23 (21/21 each) | 860-893 calls, 8,629-8,849 control steps |
| Lemon, skills oracle | 1, 7, 19, 23 (21/21 each) | about 100 skills, 57,918-63,165 control steps |
| Guest, middle oracle | 1, 7, 19, 23 (30/30 each) | 2,914-3,169 calls, 28,509-30,365 control steps |
| Guest, skills oracle | 1 (30/30) | 295 skills, 211,156 control steps |

Watch the guest middle oracle on seed 1:
[videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4](videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4)
(145 s, sped up).

**Budgets** are twice the largest verified oracle for every interface: lemon middle 1,786 calls /
3,276 decisions; guest middle 6,338 calls / 11,800 decisions; guest skills and native 105,578
decisions. **Checkpoint starts**: every middle trace has a bank of exact saved states, one per
milestone. `owb.make_env(..., checkpoint_bank=..., start_milestones=...)` starts at any milestone
in seconds, bit-identical to the uninterrupted run ([docs/checkpoint-starts.md](docs/checkpoint-starts.md)).

**Aligned with the other worlds.**
- Both tasks are registered in `owb/bench/tasks.py` and in `core-v1`.
- Both model runners (`owb.scripts.lemon_tart_model`, `owb.scripts.guest_dessert_model`) write
  `milestones.json` and per-milestone efficiency, as the Wildlands runner does.
- Every run gets an independent replay check.
- First-N pilots use the Wildlands/Skylands protocol (seed 7, 3 milestones, 200 calls, 1 h).
- Both tasks are in the tier-1 memory tables.

Not yet aligned:
- `local_eval` harm categories: the kitchen has no harm taxonomy yet.
- Memory-ladder conditions.
- `--start-milestone` in the model runners.
- Guest skills traces on seeds 7, 19 and 23 (in progress).
- The lemon middle oracle itself needs 246 calls for three milestones on seed 7, so a 200-call
  first-3 pilot cannot reach the third.

**Preliminary model pilots (2026-12-12, not results).** These were run on seed 7 with Claude
Fable 5.2 through a Claude Code login, capped at 100 calls each. The Codex login did not pass
its preflight.

| Pilot | Outcome | Replay |
| --- | --- | --- |
| Lemon middle | 1/21 (`butter_cut` at call 47), budget of 100 used | verified |
| Lemon low level | 0/21, budget of 100 used | verified |
| Lemon skills | stopped after 35 calls: over half the recent skill calls failed or were refused (under investigation) | — |
| Guest middle | 1/30 (`living_room_found`), stopped after 53 calls by transport failures (plan rate limit) | verified |
| Guest skills | not run | — |

## Evaluation pipeline

[![Open-World Bench evaluation pipeline](assets/evaluation/evaluation-pipeline.png)](assets/evaluation/evaluation-pipeline.pdf)

OWB evaluates agents with host-only metrics sealed by deterministic action-log replay (`owb verify`), separating **Task Diagnostics** from **Memory Diagnostics** so end-to-end behaviour is never conflated with memory internals:

- **Task diagnostics** — task outcomes and search vs. execution (`search.json`), per-milestone efficiency (`milestones.json`: cumulative and Δ steps, wall/simulated time, and acting + memory tokens with survivorship-safe `reached/N`), and local action safety (`local_eval.json`: survival, resource, and mechanism harm plus repeated harm, kept separate from control errors).
- **Memory diagnostics** — [memory-ladder](docs/memory-ladder.md) gaps (perception, memory, exploration) and [Tier 2 per-dimension probes](docs/memory-dimensions.md) (working, episodic, spatial, semantic, procedural; score minus matched control with validity window ≤ 6), write/read/use attribution, and **accumulation degradation** (fixed-delay sweeps measuring whether retrieval recall `R(M)` and conditional reasoning `Acc(M | retrieved)` drop as accumulated memory volume `M` grows, alongside stale/interference errors).

Regenerate the figure ([PDF](assets/evaluation/evaluation-pipeline.pdf), [PNG](assets/evaluation/evaluation-pipeline.png)) with `python -m owb.scripts.plot_evaluation_pipeline`. See [docs/release.md](docs/release.md) for replay verification and grouped report commands (`owb report`).

## Baselines

All published memory baselines live under `owb/bench/baselines/memory/` and share one memory-free
environment interface (`owb/bench/baselines/model_policy.py`), with no built-in self-edited memory
note and no cross-baseline dependencies. Run any method uniformly across environments with:

```bash
python -m owb.bench.baselines.memory --method <method> --world <wildlands|skylands|teyvat|lemon_tart|guest_dessert> \
  --seed 7 --account-home ~/.codex --output runs/<name>
```

| Method (`--method`) | Reference | Mechanism & update schedule | Implementation | Environments |
| --- | --- | --- | --- | --- |
| `none` | Control | No long-term memory; current frame + 6-step recent history only | [`owb/bench/baselines/memory/policy.py`](owb/bench/baselines/memory/policy.py) | All OWB envs |
| `dc` | [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952) | Cumulative cheatsheet prepended to prompts; curated after each task | [`owb/bench/baselines/memory/dc.py`](owb/bench/baselines/memory/dc.py) | All OWB envs + Minecraft |
| `ace` | [ACE](https://arxiv.org/abs/2510.04618) | Playbook injected per task; no-GT reflector + curator on completed tasks | [`owb/bench/baselines/memory/ace.py`](owb/bench/baselines/memory/ace.py) | All OWB envs + Minecraft |
| `rbank` | [ReasoningBank](https://arxiv.org/abs/2509.25140) | Top-1 embedded memory retrieval per task; LLM judge + extraction after each task | [`owb/bench/baselines/memory/rbank.py`](owb/bench/baselines/memory/rbank.py) | All OWB envs + Minecraft |
| `amem` | [A-MEM](https://arxiv.org/abs/2502.12110) | Zettelkasten linked note graph; retrieves & adds/evolves notes every decision | [`owb/bench/baselines/memory/amem.py`](owb/bench/baselines/memory/amem.py) | All OWB envs + Minecraft |
| `mem0` | [Mem0](https://arxiv.org/abs/2504.19413) | Vector-store memory (`qdrant` + HuggingFace embedder); `search` before / `add` after each decision | [`owb/bench/baselines/memory/mem0.py`](owb/bench/baselines/memory/mem0.py) | All OWB envs + Minecraft |
| `sash` | [SASH / Lumine 2](https://arxiv.org/abs/2612.02332) | Two-timescale visual/episodic reasoning rounds + sliding recent window with adaptive thinking | [`owb/bench/baselines/memory/sash.py`](owb/bench/baselines/memory/sash.py) | All OWB envs |
| `mirix` | [MIRIX](https://github.com/Mirix-AI/MIRIX) | Multi-session procedural skill server (Postgres + pgvector); retrieves skills per task, distills every 5 sessions | [`owb/bench/baselines/memory/mirix.py`](owb/bench/baselines/memory/mirix.py) | All OWB envs + Minecraft |
| `prolong` | [PRO-LONG](https://arxiv.org/abs/2607.20064) | Sandboxed coding-agent harness (`bwrap`) with append-only episode log, frames, workspace files, and batched plans | [`owb/bench/baselines/memory/prolong.py`](owb/bench/baselines/memory/prolong.py), [`owb/bench/baselines/prolong.py`](owb/bench/baselines/prolong.py) | All OWB envs |
| `vista` | [VISTA](https://arxiv.org/abs/2610.02200) | Containerized visual harness with `play`, `inspect`/`read_pixels`, `history`, and `GUIDE.md`/`WORKING.md` | [`owb/bench/baselines/memory/vista.py`](owb/bench/baselines/memory/vista.py), [`owb/bench/baselines/vista_course.py`](owb/bench/baselines/vista_course.py) | All OWB envs |

*Shared infrastructure:* [`model_policy.py`](owb/bench/baselines/model_policy.py) (memory-free base actor), [`shim.py`](owb/bench/baselines/memory/shim.py) (local OpenAI-compatible shim for method LLM/embedding calls), [`vendor.py`](owb/bench/baselines/memory/vendor.py) (pinned clone loader via `$OWB_BASELINES`), [`teyvat_model.py`](owb/bench/baselines/teyvat_model.py) (Teyvat campaign policy/runner), and [`minecraft.py`](owb/bench/baselines/memory/minecraft.py) (Minecraft chassis adapter).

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
The kitchen track has two RoboCasa tasks (lemon tart, guest dessert) with a middle
action interface as the default and verified reference traces for every interface
([status](docs/status-2026-12-12.md)).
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
