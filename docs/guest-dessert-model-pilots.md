# Guest dessert model pilots

A model runner for the 30-milestone guest dessert ([task](guest-dessert-task.md)):
`owb/scripts/guest_dessert_model.py`. It is the [lemon tart's runner](lemon-tart-model-pilots.md)
for this task, with the same protocol, transports, logs and replay, and the same three action
interfaces, reported separately:

| `--interface` | Condition | What the model controls |
| --- | --- | --- |
| `middle` (default) | `assisted_interactions` | The base, decision by decision; one named interaction at a time on a listed target id, resolved by rule ([guest-middle-interface.md](guest-middle-interface.md)) |
| `low_level` | `observation_only` | Arm, torso, base and gripper primitives |
| `skills` | `assisted_skills` | The lemon tart's 17 object-level skills and `pass(door)`, run by the scripted controllers, which read simulator state |

The observation is the lemon tart's plus three text channels: the name card in the hand, the
room and the time of day (`guest_dessert_model.describe`, an allowlist). Guest-only options:
`--session-break` (end the run at the break: the first session of a two-session evaluation),
`--wm-window` (the agent's declared recent-context window, for `fruit_counts.wm_valid`),
`--door-control` (a matched control; diagnostic only) and `--transport scripted` (a built-in
scripted policy that calls no model, recorded as model `scripted`, for dry runs and tests).

## Full-task budgets

| `--interface` | Model calls | Decisions / primitives (`--max-actions`) | Control steps | Wall cap | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| `middle` | 6,338 | 11,800 decisions | 60,730 | 152,112 s (42 h) | `guest_dessert_interact.BUDGET`, 2x the largest middle oracle (seeds 1, 7, 19, 23; seed 19: 3,169 calls, 5,900 decisions, 30,365 control steps) |
| `skills` | 590 | 105,578 primitives | 422,312 | 50,400 s (14 h) | `guest_dessert_skills_full.BUDGET`, 2x the verified skill oracle (seed 1: 295 skills, 52,789 primitives, 211,156 control steps) |
| `low_level` | 200 | 105,578 primitives | 422,312 | 1 h | the native budget (`GUEST_DESSERT_NATIVE_BUDGET`, = the skills' primitives) with a 200-call pilot, as the lemon tart's low level |

The middle budget is the task's `max_steps` (`GUEST_DESSERT_BUDGET`, core-v1); the native 12-D
interface of `owb.make_env` (`GuestDessertConfig(interface="native")`) has 105,578 decisions
(`NATIVE_MAX_STEPS`). The skills budgets rest on one verified seed. The wall caps are safety
caps, set so that the counts end a run. A low-level call runs at most 30 primitives, so a
low-level run that is to reach the break (after milestone 20, which the skill oracle latches at
control step 148,125) needs `--max-calls` in the thousands, set explicitly.

```bash
MUJOCO_GL=egl python -u -B -m owb.scripts.guest_dessert_model --interface middle --seed 1 \
  --transport claude --account-home ~/.claude --model claude-fable-5-2 --effort medium \
  --timeout 120 --memory-chars 6000 --output runs/fable52-guest-dessert
```

## First-N pilots

The first-N protocol of the Redpine Patrol and Rivetcliff Freight model pilots
([Redpine Patrol](wildlands-model-pilots.md), [Rivetcliff Freight](skylands-model-pilots.md)): seed 7, 200
model calls, 6,000 primitive actions, one wall-clock hour, a 90 s timeout, 6,000 memory
characters, `--stop-after-milestones 3`. The episode ends with `milestone_target_reached`
after three milestones, and `config.json`'s scope says it was scored on the first three only.

```bash
MUJOCO_GL=egl python -u -B -m owb.scripts.guest_dessert_model --interface middle --seed 7 \
  --transport codex --account-home ~/.codex --executable ~/.local/bin/codex --model gpt-6.1-sol --effort medium \
  --max-calls 200 --max-actions 6000 --wall-seconds 3600 --timeout 90 --memory-chars 6000 \
  --stop-after-milestones 3 --output runs/sol-guest-dessert-first3
```

The flags mean what they mean for the lemon tart ([First-N pilots](lemon-tart-model-pilots.md#first-n-pilots)):
`--max-actions` counts middle decisions, low-level primitives (4 control steps each) or skill
control steps / 4; a middle `none` repeats up to 30 times and stops when a milestone latches,
the episode ends, the break comes or a budget runs out; a low-level repeat also stops when the
feedback changes; a skill runs once. The first three milestones are `living_room_found`,
`cards_read` and `back_in_kitchen` (the name cards in the living room). What they cost the
verified oracles: middle, seed 7, 164 calls, 305 decisions, 1,380 control steps
(`living_room_found` at call 36, `cards_read` at 142), inside 200 calls and 6,000 decisions;
skills, seed 1 (the only verified skills seed), 14 skills and 3,120 control steps. The
low-level interface has no oracle. Report first-N pilots apart from full-task runs.

## Per-milestone metrics, logs, replay

As for the lemon tart ([Per-milestone metrics](lemon-tart-model-pilots.md#per-milestone-metrics)):
`milestones.json` with each milestone's cumulative and delta steps (native control steps),
model decisions, wall and simulated seconds and tokens (`null` while the transport reports no
usage; the scripted transport is unmetered), `interface_actions`, and, for the middle
interface (seeds 1, 7, 19, 23) and the skills (seed 1), the step ratio to the oracle's segment.
`summary.json` adds `total_tokens`, `milestone_efficiency` and `milestone_trace`, and the
evaluator-only guest scores (`fruit_counts`, `door_return`, `seat_binding`, `knob_memory`,
the memory report). Verification replays the run from reset in a new environment (middle:
every decision through a fresh `GuestMiddleInterface`) and checks every logged digest, the
final digest, the milestones and the milestone trace; it writes `milestones_sha256`.

## Status

No model pilot has been run on the guest dessert (no paid model calls). The runner is tested
with fake and scripted clients only (`tests/test_guest_dessert_model_runner.py`,
`tests/test_kitchen_milestone_efficiency.py`: a client that replays the middle oracle's first
18 calls latches `living_room_found` at the oracle's control step 124, step ratio 1.0, and
stops with `milestone_target_reached`).
