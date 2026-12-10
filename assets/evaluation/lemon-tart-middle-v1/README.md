# Lemon tart middle-interface reference traces (v1)

Full-length runs of the middle oracle (`owb/scripts/lemon_tart_middle_oracle.py`) on the
21-milestone lemon tart (`mobile_manipulation/lemon-tart-v1`, the middle interface, schema 6)
from reset, in the fixed kitchen (`WORLD_SEED = 1`; the run seed draws the homes, the hidden
knob order and the start pose). The oracle acts only through the interface's public action:
base decisions (`move` = [forward, right], `look[0]` = turn, positive right, 0.2 s each,
repeat up to 30) and interactions (`command` + `target` + `option`). It plans with the
simulator, as the skill oracle does: it knows the homes and the knob order. Its sequence is
the skill oracle's `full_sequence` expanded into hold-then-act steps.

| directory | seed | milestones | model calls | decisions (base + interactions) | control steps | simulated s | recorded at |
|---|---|---|---|---|---|---|---|
| `middle-oracle-seed-1/` | 1 | 21/21 | 860 | 1,583 (1,437 + 146) | 8,629 | 431.95 | 315f6cf |
| `middle-oracle-seed-7/` | 7 (core) | 21/21 | 893 | 1,623 (1,477 + 146) | 8,789 | 439.95 | 315f6cf |
| `middle-oracle-seed-19/` | 19 (core) | 21/21 | 877 | 1,583 (1,437 + 146) | 8,629 | 431.95 | 315f6cf |
| `middle-oracle-seed-23/` | 23 (core) | 21/21 | 878 | 1,638 (1,492 + 146) | 8,849 | 442.95 | 315f6cf |

A model call is one action with its repeat count (the longest repeat used is 24-28).
Simulated seconds include the 0.5 s settle at reset (`info["simulated_seconds"]` from
`make_env` starts after it: 431.45 for seed 1). Every run has 0 refusals, 0 bumps, 0 wrong
opens, 0 knob resets, 0 unstable steps, 0 doors moved by contact and a maximum robot
penetration of 0 m.

The restore-memory diagnostics (evaluator-only, in `summary.json` under
`interface_evaluator`; decisions counted from 0). The restore trip opens at `tart_out`.
`first_home_approached` is the first storage door the base comes up to on that trip,
or opens before coming up to any (`by`). `first_requested_home` is the first open
command on a storage door in the tracker's restore window.

| seed | trip from | first_home_approached | first_requested_home |
|---|---|---|---|
| 1 | 1146 | 1147 `cab_main_main_group` (open), correct | 1147 `cab_main_main_group`, correct |
| 7 | 1120 | 1125 `cab_main_main_group` (approach), correct | 1139 `stack_1_main_group_2`, correct |
| 19 | 1120 | 1129 `cab_2_main_group` (approach), correct | 1137 `cab_2_main_group`, correct |
| 23 | 1186 | 1196 `stack_4_main_group_2` (approach), correct | 1202 `stack_4_main_group_2`, correct |

The traces were recorded again at 315f6cf after the review fixes, because those fixes
changed hashed sources. The actions, every digest and the milestones are identical to the
b7510d4 recording: only the diagnostics changed. In the b7510d4 summaries,
`first_home_approached` opened at `ingredients_out` and fired during the cooking, about
25 decisions in, on every seed. On seed 19 it scored the oracle as wrong.

Budgets (`owb/bench/baselines/lemon_tart_interact.BUDGET`) are twice the largest of the four:
calls 2 x 893 = 1,786; decisions 2 x 1,638 = 3,276 (also the task's `max_steps` for
`make_env`: `owb/bench/tasks.py` and `core-v1.json`); control steps 2 x 8,849 = 17,698.
The model runner's wall-clock cap is 12 h (`BUDGET["wall_seconds"]`). The oracle's wall time
is 0.64-0.73 s per call (553-639 s a run, four in parallel), so the cap allows about 22 s
per call for the model. `tests/test_lemon_tart_middle.py` checks these budgets against the
summaries here.

Each directory holds:

- `manifest.json`: task id, interface, schema version, seed, homes, knob order, how the
  env is built (`environment`) and replayed (`replay_environment`), the action and repeat
  rule, 4 control steps (0.2 s) per base decision, the budgets, the initial state digest,
  the code commit and the sha256 of the source files involved;
- `actions.jsonl.gz`: one row per model call: the stage, the common action (`move` and
  `look` float32-exact; `command` by name, its index is `owb.bench.framework.COMMANDS.index`;
  `target`, `option`), `repeat`, the decisions `executed` (a repeat stops on a milestone
  latch or the episode's end), the feedback, control steps, simulated time, the milestones
  done and the state digest (sha256 of time, qpos, qvel) after the call;
- `summary.json`: the result, when each milestone latched (call, decision, control step),
  counts per stage, the evaluator-only diagnostics, the final digest and the actions hash;
- `verification.json`: the replay check. The recorded common actions alone, sent from reset
  through `owb.make_env("mobile_manipulation/lemon-tart-v1", seed=S)` with the runner's
  repeat rule, give the same decisions executed, control steps, state digest and milestones
  after every call, the same final digest and `termination_reason` "success"; every base
  decision advanced exactly 0.2 s.

Re-check one (about 10 minutes on one CPU core):

```
MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_oracle --verify assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1
```

Record one again (about 10 minutes, then as long again for its replay):

```
MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_oracle --seed 1 --trace DIR
```

The video [lemon-tart-middle-seed-1.mp4](../../../videos/lemon-tart/middle/lemon-tart-middle-seed-1.mp4)
is seed 1 rendered by replay (`python -m owb.scripts.lemon_tart_middle_video`), with the
milestone times in the JSON next to it.

A replay is exact only against the same simulator build (MuJoCo, robosuite, RoboCasa) and the
recorded code: the source hashes in the manifest say which files have to match. These traces
show that the task can be done through the middle interface within its budget and that the
recorded actions replay through the common interface; they are not evidence of planning or
memory.

## Checkpoint banks

Each directory is also a checkpoint bank for the middle interface: `checkpoints.json`
(committed; written by `python -m owb.scripts.lemon_tart_middle_checkpoints index DIR`) lists
the state after each milestone (the end of the call in which it latched), and `states/kNN.pkl`
(git-ignored, about 1.8 MB each) are exact snapshots, rebuilt by
`python -m owb.scripts.lemon_tart_middle_checkpoints build DIR`. A checkpoint start:
`owb.make_env("mobile_manipulation/lemon-tart-v1", seed=S, native_config=LemonTartConfig(checkpoint_bank=DIR, start_milestones=K))`
([docs/middle-interface.md](../../../docs/middle-interface.md#checkpoint-starts)).
