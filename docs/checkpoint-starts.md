# Checkpoint starts and the perception-oracle condition

Observation-only model pilots score at the floor. Through 2026-11-23, GPT-6.1 Sol
completed 0 of 12 or 24 milestones on the since-removed Sparshoal Survey reference courses,
1–3 Redpine Patrol milestones and one
Rivetcliff Freight milestone. The model fails before most of the task has been reached, so
these scores say almost nothing about the later milestones, which are the ones
that depend on memory. Two tools in the shared Redpine Patrol and Rivetcliff Freight runner fix this
without changing any task, terrain or mechanic:

1. **Checkpoint starts** begin an episode after K milestones, from a verified
   reference state. Every segment of a task can be measured, even when a model
   cannot get through the earlier ones.
2. **The perception-oracle condition** sits between native observations and the
   privileged upper bound. It separates "cannot see or locate things" from
   "cannot work out what to do or remember it".

Both are labelled in each episode's `config.json` (`checkpoint`,
`information_condition`). Report them separately from full observation-only
episodes.

## Information conditions

| Condition | `--condition` | The model additionally receives |
| --- | --- | --- |
| Native | `observation_only` | Nothing: native RGB, sensors, inventory, local control IDs, interaction feedback |
| Perception oracle | `perception_oracle` | `observation.perceived`: what a perfect detector reports for the current frame |
| Perfect recall | `perfect_recall` | Perception oracle plus `observation.recalled`: every fixture shown so far (last-seen position) and every text read |
| Goal location | `goal_location` | Perfect recall plus `observation.objective_location` (position only) |
| Privileged state | `privileged_state` (alias `--privileged`) | Current-objective location, true roles, rules, hidden constants, failure reasons |

`perfect_recall` and `goal_location` are the upper rungs of the
[memory ladder](memory-ladder.md), which separates remembering from using memory
to decide where to go. Every condition now also writes evaluator-only search
metrics (`search.json`).

`perceived` lists entities whose anchor point is inside the policy camera's
frustum (the same third-person camera, 75° horizontal FOV), at most 48 m away,
with clear voxel line of sight. It returns at most 24 entities, nearest first.
Each entry has the interaction ID (if any), a **visual** category, world
position, distance, and bearing from the character's heading (positive = right):

- **Redpine Patrol:** `post` or `plaque` with its painted colour, `movable block` with its size,
  `orange-staked ground plate` with its corners, and `creature` with its species.
  These are exactly the props the policy renderer draws
  (`RedpineReferenceEnv._extra_entities`).
- **Rivetcliff Freight:** each target's coarse category (`control`, `part`, `raft`, `cargo`, `cache`…),
  the same vocabulary as `local_targets`, plus creatures. Part kinds,
  ratings and charge are still only available through `inspect`.

It never includes what a control does (brake/release/inlet…), which objective an
entity belongs to, where the objective is, mechanism state, rules, or why an
interaction failed. Entities leave the list when they leave the frame, so the
agent still has to remember where things are.

A perfect detector at 48 m exceeds what the 320 × 180 frame resolves: distant
posts are only a pixel or two wide. That is intended. The condition is an
oracle, not a model of a real detector. The Rivetcliff Freight policy frame has drawn
impostors for parts, rafts, cargo and controls since 2026-12-01 (Redpine Patrol since
2026-11-22); Rivetcliff Freight runs before then saw none of these objects in the native
image, so for them this condition also added objects the frame did not show.

## Checkpoint banks

A bank is a privileged reference trace collected **on the current simulator
code**, together with `checkpoints.json`, an index of the replay prefix after
each milestone:

```bash
python -B -m owb.scripts.checkpoint_bank collect --world redpine --task a --seed 7
mkdir -p runs
sbatch --export=ALL,TASK=a tools/slurm/checkpoint_bank.slurm   # Rivetcliff Freight full-scale task, ~10 GB
```

Banks live under `OWB_CHECKPOINT_ROOT` or the [data directory](release.md).
The earlier banks are excluded from the release. Collect new ones before
using checkpoint starts. Each `checkpoints.json` entry records the number of reference actions to replay, the
milestone digest, the simulated time, and `segment_actions`, the number of
actions the reference needed for the next milestone. Treat `segment_actions` as
a yardstick for difficulty and budget, not an expected model length.

The committed demo traces in `assets/demos/` no longer replay on the current
code. Creature spawning changed after they were recorded: the agent's positions
still match, but NPC event streams diverge at action 1–3. They remain valid
records of the code that produced the videos, but cannot seed checkpoints. A
bank refuses to restore if its initial digest differs from the episode's
(`Bank was collected from a different initial state`). Re-collect the bank
whenever environment code changes the digest.

| Bank | Milestones | Reference actions | Reference actions per segment |
| --- | ---: | ---: | --- |
| Redpine Patrol A, seed 7 | 12 | 1,131 | 1, 105, 160, 120, 75, 61, 127, 163, 136, 51, 27, 105 |
| Redpine Patrol B, seed 7 | 24 | 1,991 | 1, then 20–146 (median 87) |
| Rivetcliff Freight full-scale A, seed 7 | 15 | 21,786 | 1, then 28–8,250 (median 780) |
| Rivetcliff Freight full-scale B, seed 7 | 24 | 35,816 | 1, then 232–8,447 (median 827) |

Banks for both environments were re-collected again on 2026-12-03 in the worlds
built on the [shared mainland plan](mainland.md); the table shows those banks.
Before that, banks for both environments were re-collected on 2026-12-02, after their roads,
rivers and places stopped being straight lines and rectangles, each in its environment's one
shared world ([Redpine Patrol](redpine.md), [Rivetcliff Freight](rivetcliff.md#one-world)), so a bank's geography is the same for every task
and seed; only creatures and seeded task content differ between seeds. Held-out
Redpine Patrol banks are also committed for A seeds 1 and 11 (1,414 and 1,133 actions)
and B seeds 4 and 8 (2,126 and 2,921 actions).

## Running checkpoint starts

```bash
python -u -B -m owb.scripts.redpine_model --task a b \
  --start-milestone 0 3 6 9 --stop-after-milestones 3 \
  --condition perception_oracle --checkpoint-memory empty \
  --transport codex --account-home ~/.codex-roboharness04 \
  --codex-executable .cache/codex-sol/node_modules/.bin/codex \
  --model gpt-6.1-sol --effort medium --output runs/NAME
```

The same flags work for `owb.scripts.rivetcliff_model`.
`tools/slurm/model_sweep.slurm` runs a sweep in Slurm and then writes the report.

- `--start-milestone K [K ...]` runs one episode per K, concurrently, in
  `task-T-seed-S-from-KK[-clues]/`. Before any model call, the runner replays
  the bank prefix through the world's `checked_step`, which checks every
  position, event and reward plus each milestone digest.
- **Budgets count only the model's own actions.** `--max-actions`,
  `--max-calls`, `--stop-after-milestones` and the reported `primitive_actions`
  all start at the checkpoint. `actions.jsonl` holds only model actions.
  Verification replays the bank prefix and then those actions.
- The model never sees the prefix, its actions, explanations or digests. It
  inherits only the world, inventory and satchel. A line added to the control
  guide says it is taking over partway through.
- `--checkpoint-memory` sets the model's memory at the start:
  - `empty`: nothing.
  - `clues`: the verbatim clue texts the reference read during the prefix
    (`clue_exposed` events). These are texts a player sees, not evaluator
    state. This is an "ideal recall" condition.

  The gap between `empty` and `clues` at the same checkpoint is a direct
  measurement of how much the next segment depends on earlier information.
  This is the first piece of the memory ablations proposed in the task designs.

## Reading results

```bash
python -B -m owb.scripts.checkpoint_report runs/NAME [runs/OTHER ...]
```

This writes `checkpoint-report.md` and `.json`. Per episode it reports:

- `gained`: milestones the model itself completed after its start.
- whether it completed the next milestone.
- model and reference actions.

Per (world, task, model, condition, memory) group it reports the
next-milestone rate and mean milestones gained. Episodes that did not verify on
replay, or that stopped before acting, are listed but not scored.

Interpretation notes:

- Milestone 1 in both Redpine Patrol courses is a one-action inspect, so start 0
  inflates the next-milestone rate. Compare starts after it.
- A checkpoint-start result describes one segment, entered at the reference's
  position and route. It is not a full-episode success rate, and its
  difficulty depends on where the reference left the character.
- Each bank is a single seed and covers a single reference route. Held-out
  seeds need their own banks.
- Sparshoal Survey is not wired in yet; its branching tasks run through the generic
  `owb.scripts.benchmark` runner without checkpoint starts. The lemon tart has checkpoint starts behind `owb.make_env` from its verified
  skill-oracle traces ([mobile-manipulation-tasks.md](mobile-manipulation-tasks.md#checkpoint-starts))
  and, for its default middle interface, from the middle-oracle traces with exact saved
  states ([middle-interface.md](middle-interface.md#checkpoint-starts));
  its observation-only model runner does not use them yet. The guest dessert's default middle
  interface has the same, from its four verified middle-oracle traces
  ([guest-middle-interface.md](guest-middle-interface.md#checkpoint-starts)); see below.

## Mobile-manipulation middle-interface banks

The lemon tart and the guest dessert share one implementation: `owb/scripts/middle_checkpoints.py`
(`index`, `build`, `check`; the task comes from each trace's manifest, and
`owb.scripts.lemon_tart_middle_checkpoints` / `owb.scripts.guest_dessert_middle_checkpoints` are the
same commands) and the exact snapshot `owb/tasks/lemon_tart_state.py`, which walks the bench env (the
guest's is a lemon bench subclass) and keeps every MjData array, the contacts, the run-time model
arrays and the task's and middle interface's Python state. A bank is a verified middle trace
directory plus `checkpoints.json` (committed; checkpoint K = the end of the call in which the K-th
milestone latched) and `states/kNN.pkl` (git-ignored, rebuilt by `build`). Behind `owb.make_env`:
`LemonTartConfig` / `GuestDessertConfig(checkpoint_bank=DIR, start_milestones=K)`; reset restores
the saved state (or replays the calls) and checks the digest there. As for the other banks, the
episode's own steps (what its budget counts) and simulated seconds start at 0 at the checkpoint; the
middle interface's counters and diagnostics continue from the trace's, and so does the guest
tracker's decision count (its delays are in decisions).

| Bank (guest dessert, middle) | Checkpoints | Calls | Calls per segment (median) | Saved-state start |
| --- | ---: | ---: | --- | --- |
| `assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1` | 30 | 2,914 | 0-473 (50.5) | about 5 s |
| `.../middle-oracle-seed-7` | 30 | 2,951 | 0-469 (54.5) | about 5 s |
| `.../middle-oracle-seed-19` | 30 | 3,169 | 0-458 (64) | about 5 s |
| `.../middle-oracle-seed-23` | 30 | 3,047 | 0-502 (55) | about 5 s |

The lemon tart's are in `assets/evaluation/lemon-tart-middle-v1/` (21 checkpoints a seed,
[middle-interface.md](middle-interface.md#checkpoint-starts)). Guest measurements (every K of every
seed restored and checked; restore and go on to the end bit for bit from two K on each seed):
[guest-middle-interface.md](guest-middle-interface.md#checkpoint-starts). As with the Redpine Patrol
banks, a checkpoint start is one segment entered at the oracle's state and route, and each bank is
one seed.
