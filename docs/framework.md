# Shared environment and rollout framework

Every runnable task is built the same way and returns the same Gymnasium
interface: identical spaces, control conventions, capability masks, `info`
fields, and episode summaries. Adapters translate to and from the separate
simulators; native simulation code, rewards, and task definitions are unchanged.

```python
import owb

env = owb.make_env("redpine", task="task-a")   # environment + task name
env = owb.make_env("redpine/task-a-v1")        # the same env, by task id
env = owb.make_task("redpine/task-a-v1")       # the same env, at the task's recorded resolution
```

| Environment | Tasks (`task=`; first is the default) |
| --- | --- |
| `sparshoal` | `gale`, `meridian` |
| `redpine` | `survival` (open world), `task-a`, `task-b`, `probe-working`, `probe-episodic`, `probe-spatial`, `probe-semantic`, `probe-procedural` |
| `rivetcliff` | `bridge` (construction trial), `task-a`, `task-b` |
| `mobile_manipulation` | `lemon-tart`, `guest-dessert` (RoboCasa PandaOmron; needs robosuite and robocasa) |

`owb list` shows public IDs and scopes. `owb list --json` includes budgets, stored keys and world revisions. See the [migration guide](world-identities.md). Without `max_steps`, an
env runs for its task's budget (for example 14,000 decisions for Redpine Patrol
Task A). `info["task"]` and `info["episode"]["task"]` name the task.

Minecraft is listed by `owb.bench.environment_specs()` but is not wired in:
`make_env("minecraft")` raises with a pointer to its docs; it runs through MFM's
harness on the real game. `available_environments("character")` and
`available_environments("robot")` separate the character worlds from the robot.

The common interface is **schema version 6**. It appends ten commands to
`TASK_COMMANDS` (open, close, put, pour, cut, stir, tip, press, turn, slide) for the
lemon tart's middle interface, now its default (see [Robot control](#robot-control));
existing indices stay in place. In Rivetcliff Freight the former platform command slot now dispatches a cable car. Historical recordings require their original simulator revision. Version 5 added the `robot` control (a
robot's native continuous action, passed through) and the `robot_state`
modality for the mobile-manipulation lemon tart (see [Robot control](#robot-control)),
and lets `instruction` hold 4,096 characters. Version 4 added `target`, `option`, and
`vector` for the Redpine Patrol and Rivetcliff Freight authored tasks, their interaction
commands, and `control_mask` (see [Task controls](#task-controls)). Version 3
added `pointer` and `click` for the on-screen world map (see
[World map](#world-map)). Version 2 added construction commands, `part`,
`build_move`, `construction`, and `build_state`. Use `neutral_action()` to
initialize every field. Version 2, 3 and 4 actions without the later fields are
accepted with those fields at their neutral values (recordings too); version 1 action
dictionaries and recordings need the version 2 fields filled with zero.

## One pipeline

```python
import owb
from owb.bench import BenchmarkConfig, RandomPolicy, run_episode

config = BenchmarkConfig(seed=7, max_steps=100, image_size=(96, 72))
for name in owb.available_environments():  # each environment's default task
    with owb.make_env(name, config=config) as env:
        print(run_episode(env, RandomPolicy(), seed=7))
```

The common configuration sets task, seed, `small`/`full` variant, image size
`(width, height)`, decision limit, decision duration, and optional goal hints. Keyword
overrides work too: `owb.make_env("sparshoal", max_steps=100)`.

Decisions advance 0.2 simulated seconds by default: six Sparshoal Survey physics ticks or
two Redpine Patrol ticks. `decision_seconds` must be a positive integer multiple of
the native physics timestep. Death can end a decision early. Native movement
speeds, camera rates, and gameplay remain different.

Advanced settings use `native_config=owb.EnvConfig(...)` for the Redpine Patrol and
Rivetcliff Freight open worlds. Sparshoal Survey and the authored Redpine Patrol and Rivetcliff Freight tasks do not
accept a native configuration, because their worlds and settings are fixed; for
the authored tasks only image size, render quality, horizon, and decision
duration are applied, and the variant has no effect. The factory copies it; common
seed, resolution, horizon, timing, and required interface modes take precedence.
The variant selects defaults only without a native configuration. `env.native`
exposes the simulator for debugging.

`render_quality="presentation"` enables 2x supersampling and stronger terrain/
shadow sampling for policy observations. `"fast"` keeps lower-cost observations;
neither setting changes physics, tasks, or the output tensor shape. Sparshoal Survey uses
original procedural adventurer meshes, layered foliage, softer cel lighting,
atmospheric color, and fine outlines. It remains a CPU research renderer rather
than a production game engine with authored animation and materials.
User-facing Sparshoal Survey/Redpine Patrol recordings use Blender Cycles independently of
these sensor settings; see the [rendering guide](rendering.md).

## Controls

`neutral_action()` returns a new valid no-op dictionary. Controls are:

| Field | Meaning |
| --- | --- |
| `move` | float32 `[forward, right]` in `[-1, 1]`, relative to horizontal view direction. |
| `look` | float32 `[turn right, look up]` in `[-1, 1]`. |
| `buttons` | Six bits: jump, sprint, climb, glide, dive, crouch. |
| `command` | Index in `COMMANDS`: none, interact, attack, skill, burst, eat, cook, equip, stow, grab, place, rotate, ascend, then the authored-task commands (`TASK_COMMANDS`): inspect, operate, grip, drag, drop, install, pick, mount, turn_part, load, unload, drive, use, take, cache, retrieve, dispatch, cancel, haul, release, feed, ride, dismount, whistle, open, close, put, pour, cut, stir, tip, press, turn, slide. |
| `swap` | 0 keeps the character; 1–4 selects a party slot. |
| `slot` | Inventory slot 0–31. |
| `ingredients` | Five entries: 0 unused, 1–32 selects inventory slot 0–31. |
| `part`, `build_move` | Part ID 0–8 and three floats for grid manipulation in Rivetcliff Freight; see its guide. |
| `pointer`, `click` | Normalised screen point `[u, v]` in `[0, 1]` (u right, v down) and 0/1. A click on the map logo opens or closes the world map. |
| `target`, `option`, `vector` | Authored tasks only; see [Task controls](#task-controls). |
| `robot` | Robot tasks only: twelve float64 values in `[-1, 1]`; see [Robot control](#robot-control). |

`command_mask`, `button_mask`, `swap_mask`, and `control_mask` (over `target`,
`option`, `vector`, `robot`) describe backend support, not
current cooldown/proximity readiness. Unsupported but well-formed requests consume
a decision and emit `action_unavailable`; supported movement still executes.
Malformed actions fail before advancing. One command executes per decision.
Sparshoal Survey swaps before skill logic, and translates glide/dive requests to its jump
control only in the relevant movement states. Native APIs retain richer native
simultaneous-button combinations.

## Robot control

The lemon tart (`mobile_manipulation/lemon-tart-v1`) is a RoboCasa PandaOmron.
By default it uses the **middle interface** ([middle-interface.md](middle-interface.md)):
`move` (forward, right) and `look[0]` (turn, positive right) drive the base for one
0.2 s decision, and `command` (none, open, close, take, put, pour, cut, stir, tip,
press, turn, slide), `target` and `option` (0 up, 1 down, 2 out, 3 in) name one
interaction, which a rule carries out. `control_mask` is target and option;
buttons, `vector` and `robot` do nothing (`action_unavailable`). The decision budget
(`max_steps`) is twice the middle oracle's.

`native_config=LemonTartConfig(interface="native")` gives the robot's native 12-D
action instead, `robot`, which the adapter
passes to the controller unchanged: arm position and rotation deltas, torso,
base velocity, gripper and base mode (`ROBOT_ACTION_LAYOUT`; the table and the
controller's quirks are in [mobile-manipulation-tasks.md](mobile-manipulation-tasks.md#common-interface-owbmake_env)).
There `move`, `look`, buttons and commands do nothing, and `robot` does
nothing in the character worlds (`action_unavailable`). One decision holds the
action for `decision_seconds / 0.05` control steps (30,000 steps at most). Observations add
`robot_state` (`ROBOT_STATE_NAMES`); `proprio` reports the base's velocity, with
health and stamina at 1.

In the suite path, `owb.bench.evaluation.run_task(..., native_config=...)` passes the
same native config through (verify_task rebuilds it from `config.json`), and each run
records `information_condition` and `action_interface` from it: the default lemon tart is
`assisted_interactions` / `middle` (interactions are resolved by rule from simulator
state), the native control `native_observation` / `native`.

## Task controls

The Redpine Patrol and Rivetcliff Freight authored tasks (`task-a`, `task-b`, and the Redpine Patrol
probes) name the object an interaction acts on instead of resolving it from the
view. The instruction lists the controls in reach as `id:symbol`, for example
`Nearby controls 1:wave, 39:wave`. Send that id as `target` with an interaction
command such as `inspect`, `operate`, or `install`; the simulator still checks
reach and line of sight, so a target cannot be used from afar. `target=0` means
no target. Rivetcliff Freight adds `option` (0–3, for example a keypad digit or cargo
choice), and Redpine Patrol adds `vector` (a displacement in `[-1, 1]^3` for `drag`).

Sparshoal Survey has no such control: its interactions act on what is in front of the
character. This is a real difference between the tasks, and `control_mask`
reports it. A nonzero control the backend does not accept, or a `target` above
the task's range (255 in Redpine Patrol, 511 in Rivetcliff Freight), emits `action_unavailable`
and is ignored for that decision.

A native reference trace replays to the same final state digest through
`make_env` as through the native env (checked on Redpine Patrol Task A; translate the
native command index by name and put the native fifth button in `dive`).

## World map

Every `rgb` frame in Sparshoal Survey, Redpine Patrol, and Rivetcliff Freight shows a small map logo in
the top-right corner. Clicking it (`click=1`, `pointer` inside the logo) replaces
the view with a north-up map of the whole world: +x to the right, +z down, and
an arrow for the agent's position and heading. Regions the agent has not
explored are covered in shadow that reveals nothing about the terrain. Explored
ground is a disc around the agent's path, wider from high ground in Sparshoal Survey and
Redpine Patrol. Discovered Redpine Patrol landmarks appear as markers. Rivetcliff Freight keeps
separate depths, surface, and sky maps; tabs on the left of the open map switch
layers (sky at the top).

While the map is open the simulation is paused: each decision counts toward the
step budget, but no simulated time passes and other controls are ignored.
Clicking the logo again closes the map, and that step simulates normally. Any
other click does nothing. `info["map_open"]` and `info["explored_fraction"]`
report the state; events include `map_opened`, `map_closed`, and
`map_layer_selected`. The map is drawn at the observation resolution, so small
`image_size` values give a coarse map. Native APIs expose the same controls:
Redpine Patrol and Rivetcliff Freight `pointer`/`click` (plus a discrete `map` action), and Sparshoal Survey
`pointer`/`click` (flat vectors may append click and pointer). Disable it with
the native `world_map=False` option.

## Observations and batching

| Field | Common shape and semantics |
| --- | --- |
| `rgb` | uint8 `(height, width, 3)`. |
| `proprio` | `(12,)`: forward/right/up velocity in m/s, health/stamina fractions, grounded/airborne/swimming/climbing/gliding flags, time-of-day sine/cosine. |
| `instruction` | Up to 1024 printable characters: quest or local survival description. |
| `party` | `(30,)` Sparshoal Survey party state; see the [party layout](sparshoal-combat.md). |
| `inventory` | `(32, 16)` Redpine Patrol stacks; `owb.env.INVENTORY_COLUMNS` and `ITEM_IDS` define the vocabulary. |
| `survival` | `(8,)` Redpine Patrol weather/time state; names in `owb.env.SURVIVAL_NAMES`. |
| `minimap` | `(32, 32)` Redpine Patrol visited-cell map. |
| `goal` | `(15,)` Sparshoal Survey native objective vector; disabled by default. |
| `construction`, `build_state` | `(8,9)` locally observable parts and `(6,)` held cursor/layer state in Rivetcliff Freight. |
| `modality_mask` | Seven bits: party, inventory, survival, minimap, goal, construction, build_state. Unsupported modalities are zero-filled. |
| Capability masks | Commands, buttons, and party slots supported by the backend. |

Constants `PROPRIO_NAMES`, `MODALITIES`, `BUTTONS`, and `COMMANDS` are exported by
`owb.bench`. `include_goal_hint=True` explicitly enables oracle objective direction.
Common proprioception excludes absolute world coordinates. Native diagnostics in
`info["native"]` may contain privileged state; the runner gives policies only
observations. This interface alone does not establish a fair memory benchmark.

```python
import gymnasium as gym
import owb

envs = gym.vector.SyncVectorEnv([
    lambda: owb.make_env("sparshoal"),
    lambda: owb.make_env("redpine"),
])
try:
    obs, info = envs.reset(seed=7)
    # obs["rgb"]: (2, 72, 96, 3)
    obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
finally:
    envs.close()
```

Random space samples may include unsupported requests; useful policies should
honor masks. Returned arrays and info are detached from simulator state.

## Episodes and evaluation

Reset before stepping and after termination or truncation. Reusing a seed
reproduces trajectories and action-space samples; reset without a seed reuses the
last seed. Nonempty reset options are rejected.

Common info reports schema version, environment, task, seed, steps, simulated seconds,
decision duration, return, health, stamina, success, task progress, terminal flags,
termination reason, structured events, backend metrics, and native diagnostics.
Ended episodes include an `episode` summary. Success/death takes precedence over
a coincident time limit, so terminal flags are not both true.

Sparshoal Survey success means completing the task's final goal; respawn on death is disabled.
Redpine Patrol has no victory predicate, so success and task progress are `None`.
Rivetcliff Freight succeeds after building the crossing, reaching the far island, and
interacting with the beacon; its progress is 0, 0.5 (bridge), or 1 (success).
A time limit is truncation, not success. Metrics preserve quest counts versus
visited cells/landmarks. Rewards stay native; do not average them across backends
as if they represented equal task difficulty.

Use `success_defined` and `task_progress_defined` when aggregating vectorized
results. Some Gymnasium versions coerce `None` to `False` or `NaN` while batching;
these explicit validity flags preserve the distinction between an unsupported
metric and a failed task. They are also included in episode summaries.

Policies are callables receiving observations and may implement `reset(seed)` to
clear episode-local memory. The caller owns/closes the environment. `RandomPolicy`
is seeded and capability-aware. `DemoPolicy` demonstrates party skills,
gathering/cooking and traversal, or the fixed Rivetcliff Freight bridge course; it is not
a general task-solving baseline.

`OpenAIPolicy` in `owb.bench.baselines` uses RGB and named sensor observations to
choose structured actions with GPT-6-Astra. Run it with `--policy openai`; see the
[embodied agent guide](embodied-agent.md) for setup, request limits, and memory.
Policies may expose `metadata()` and `last_decision` for recorder diagnostics.
`ClaudePolicy` uses the same observation/action contract through a saved Claude
Code login; select `--policy claude --model claude-opus-5-5` and pass
`--claude-account-home` for the intended profile.
`GeminiPolicy` selects a saved Gemini CLI Google login; use `--policy gemini
--model gemini-4-argon`, `--gemini-account-home ~/.gemini`, and
`--gemini-account-email` to identify and verify the intended account.

## Recorded demos

See the [recording gallery](demos.md) for examples and renderer settings.

```bash
pip install -e ".[dev,video]"
PYTHONDONTWRITEBYTECODE=1 python -m owb.scripts.benchmark \
  --env sparshoal redpine --seed 7 --steps 60 --size 256 192 \
  --policy demo --video gif --output /tmp/owb-shared-demo
```

Sparshoal Survey and Redpine Patrol videos default to Blender Cycles at 960×540 and 48 samples.
Configure Blender using `--blender`, `OWB_BLENDER`, or the local configuration
described in the [rendering guide](rendering.md). `--video-size` and `--samples`
configure the video. `--size` and `--quality` configure policy observations.
An explicit `--video-renderer cpu` selects diagnostic CPU output. There is no
automatic fallback when Blender fails. Other worlds retain their native video
renderer until they have a Cycles scene exporter.

Each `ENV-SEED/` contains `config.json` (schema, common/native configurations,
actual seed, presentation renderer/settings, and field vocabularies), `trajectory.jsonl` (reset and action/reward/
event records with proprioception/instruction), `summary.json`, and optional
`episode.gif` or `episode.mp4`. Videos render the reset and decision states at
the configured decision interval. Cycles frames are presentation output, not a
copy of the policy's RGB observation. Existing run directories are never overwritten.
Omit `--video` for JSON-only recording. Python callers can use
`run_episode(..., output_dir=path, video="gif")`.

Logs are action/event traces, not full observation datasets or simulator
checkpoints. Reconstruct omitted tensors with the same code/dependency versions,
configuration, seed, and actions. GIF is intended for short previews; use MP4 with
the video extra for longer recordings.

## Adding another environment

Implement a native factory `(BenchmarkConfig, native_config)` and a `NativeAdapter`
subclass supplying control translation, physical state, observation projections,
capabilities, elapsed time, events, and task metrics. Register an `EnvironmentSpec`
using `register_environment()`. New backends can be implemented this
way without changing the recorder. Implemented names cannot be
silently replaced. New mechanics may require a new schema version rather than
reusing an existing action with different semantics.

Run contracts and native regressions with:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```
