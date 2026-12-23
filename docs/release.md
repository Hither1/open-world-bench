# Running and extending Open-World Bench

The public entry points are `owb` (equivalently `python -m owb`),
`owb.make_env(environment, task=...)` or `owb.make_env(task_id)`,
`owb.make_task(task_id, seed=...)`, and `owb.task_specs()`. All of them return
the shared [schema-6 interface](framework.md) for every task. Gymnasium
registrations and `python -m owb.scripts.*` commands remain supported, and the
native simulators (for example `owb.env.wildlands_reference.WildlandsReferenceEnv`)
stay importable for reference controllers and model baselines.

See the [world identities and migration guide](world-identities.md) for public task IDs, versioned records and archived runs.

## Install and check

```bash
git clone https://github.com/Hither1/open-world-bench.git
cd open-world-bench
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
owb list
owb run --task rivetcliff/bridge-v1 --policy demo --max-steps 45 --output runs/first-run
owb report runs/first-run
```

Python 3.10 or newer is required. The base install includes NumPy, SciPy, and
Gymnasium. No model credentials, display server, Blender, or video package is
needed for this check. Use a new output directory for every run. It contains
`config.json`, `actions.jsonl`, `summary.json`, and `verification.json`.
The fixed bridge demo is an interface demonstration, not a learned baseline.

Optional extras: `agent` for the OpenAI model policies, `video` for recordings,
`gl` for the OpenGL observation backend, `fast` for Numba, and `dev` for tests
and wheel builds. Install, for example, `python -m pip install -e '.[agent,video]'`.
Sparshoal Survey/Redpine Patrol presentation recordings continue to default to GPU Blender
Cycles. Native sensor frames are independent of presentation; see
[rendering.md](rendering.md). The new evaluator records actions and scores;
the existing recording commands create videos.

## Tasks and suites

`owb list --json` exposes task IDs, horizons, scopes, and approximate memory
requirements. The registry distinguishes introductory diagnostics, compact
reference courses, branching Sparshoal Survey tasks, and full-scale Rivetcliff Freight tasks.
It does not treat different course scales as equivalent difficulty.

```bash
owb evaluate --suite smoke-v1 --output runs/smoke
owb evaluate --suite core-v1 --agent examples.random_agent:Agent --dry-run --output runs/core
```

`smoke-v1` runs eight actions in each shared environment with seed 7. It checks
installation and integration, not memory performance. `core-v1` is a **candidate**
protocol with 24 runs across public seeds 7, 19 and 23. Each seed covers two
assignments each in Sparshoal Survey, Redpine Patrol and Rivetcliff Freight,
plus two mobile manipulation tasks. Its manifest is shipped in `owb/bench/suites/core-v1.json`. The
full horizons and reference feasibility across all these seeds must be validated
before publishing scores as a released benchmark. These are public evaluation
seeds, not a held-out test split.

Remove `--dry-run` to execute the candidate suite. Rivetcliff Freight tasks require
approximately 12 GB per environment; use a suitable compute node. Episodes and
their independent replays execute sequentially. A `--max-steps` override is a
diagnostic protocol, explicitly recorded and grouped separately in reports.
The runner preserves each environment's native recovery rules and records the
complete native configuration. It does not change terrain, collisions, or rewards.

Each agent call supplies one action. The limit counts both actions and agent
calls; arbitrary API requests inside an agent are not metered. Model-cost
comparisons need a separate model-call protocol. Existing model runners enforce
their documented request budgets and support checkpoint/oracle conditions; see
[embodied-agent.md](embodied-agent.md), [checkpoint-starts.md](checkpoint-starts.md),
and [memory-ladder.md](memory-ladder.md). Those protocols are distinct from this
full-episode native-observation suite.

## Bring an agent

[examples/random_agent.py](../examples/random_agent.py) is a complete runnable example:

```bash
owb run --task wildlands/task-a-v1 --agent examples.random_agent:Agent \
  --seed 7 --max-steps 20 --output runs/custom
```

An agent class accepts an `action_space`, implements `reset(seed)`, and is
callable with an observation. Its factory is imported from `module:Class`; the
module must be importable in the active Python environment. The example is
available from the source checkout; a wheel user can install their own module.
The runner creates a new agent and calls `reset` for every episode. Episode
memory should be cleared there. This is a Python integration contract, not a
sandbox for untrusted agents.

Policies receive detached observations and a copy of the action space, never
the environment or evaluator `info`. The generic runner passes the native
observation fields unchanged, including any task sensors defined by that backend;
this is not an assertion that all tasks have identical information content.
Action spaces differ between native courses and the shared interface. Use the
provided space, and consult [framework.md](framework.md) and the relevant task
guide. `demo` only supports shared-interface tasks; `random` supports every
registered task but is not a task-solving baseline.

## Replay and report

```bash
owb verify runs/first-run
owb report runs/first-run runs/custom --output runs/comparison.json
```

Replay checks source/dependency versions, action checksums, reset state, step
rewards and terminal flags, final state, and task score. It makes no agent/API
calls. Recordings from changed source or dependency versions require their
original environment. Reports check verification checksums and list failed,
unfinished, or modified runs as excluded; they do not turn infrastructure
failures into zero scores. Review the exclusions alongside success rates.

Groups preserve task, agent, action budget, information condition, memory/start
condition, suite manifest, and runtime provenance. Native rewards are never
averaged across tasks. Survival without a success predicate has a null success
rate. `owb report --json RUNS` includes full provenance; its default output is a
compact table. Legacy model runs still use `python -m owb.scripts.checkpoint_report RUNS`.

## Data and optional tracks

Package wheels include the small lemon-tart XML files. Large videos and
checkpoint banks are separate research artifacts, not installed with the package.
Set `OWB_DATA_HOME` for a writable data/cache directory (default:
`$XDG_CACHE_HOME/open-world-bench` or `~/.cache/open-world-bench`), or set
`OWB_CHECKPOINT_ROOT` directly. Explicit `--bank`/`--directory` paths also work.
Source checkouts retain their existing `assets/evaluation/checkpoint-bank`
location unless overridden. Source hashes and bank digests prevent stale data
from silently restoring on changed simulators.

```bash
export OWB_DATA_HOME=/path/to/benchmark-data
python -m owb.scripts.checkpoint_bank collect --world wildlands --task a --seed 7
```

Existing banks documented as stale must be recollected before use. No automatic
download is offered until compatible versioned bank archives are published.

Minecraft requires the external MCU/MineStudio setup described in
[minecraft-long-horizon-tasks.md](minecraft-long-horizon-tasks.md). The kitchen
track requires RoboCasa, RoboSuite, MuJoCo, and their assets; follow
[mobile-manipulation-tasks.md](mobile-manipulation-tasks.md). Their task/scoring
code is included, but these integrations are not registered with `owb run`.
Install them in their documented environments rather than assuming base OWB
installation supplies their engines. Their native rendering is not Cycles.

## Development and release checks

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/test_release.py tests/test_framework.py tests/test_minecraft_tasks.py tests/test_lemon_tart.py
python -m build
```

CI tests the public interface, package resources, and quickstart from an installed
wheel outside the checkout on Python 3.10 and 3.12. Tests may use inexpensive
sensor rendering. Full task replay, external engines, and GPU presentation
jobs require separate integration resources; they are not implied by a smoke pass.
The `checkpoint_bank` test marker identifies checks that require recollected,
compatible banks. CI excludes those two integration tests; run
`python -m pytest -m checkpoint_bank tests/test_wildlands_model.py` after collecting
the current Redpine Patrol A seed-7 bank.

Reusable evaluation code lives in `owb/bench`; compatibility commands stay in
`owb/scripts`. Cluster templates live in [tools/slurm](../tools/slurm/README.md).
Before tagging a scored release, validate the candidate suite at full horizons,
publish matching bank artifacts, and retain the exact runtime dependency versions
recorded in the validated results.

## Before distributing environments or media

- Review public names and descriptions in the paper, package, site, videos,
  figures and download archives. Where a legacy ID is needed to reproduce a
  result, identify it as an API or dataset key.
- Record the author, source, license or permission, and required notices for
  each distributed asset. Keep the scene and renderer manifests with captures.
  Check character designs, interface art, maps, quest text and audio as well
  as source files. Review the rights for each external contribution separately.
- Have the institution's IP team review close similarities and relevant patents
  in the intended release territories. Keep design influences documented.
- Check changes against the recorded benchmark. Version changes to simulation
  or policy inputs and validate the affected tasks and traces before reporting
  new results. Keep archived results tied to the versions that produced them.
