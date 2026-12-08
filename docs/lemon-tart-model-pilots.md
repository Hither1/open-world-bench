# Lemon tart model pilots

A model runner for the 21-milestone lemon tart ([task](mobile-manipulation-tasks.md)).
It evaluates model actions, not the scripted controllers in `owb/scripts/lemon_tart_*.py`.
The protocol follows the [Wildlands model pilots](wildlands-model-pilots.md). There are three
action interfaces, and their results are reported separately.

| `--interface` | Condition | What the model controls |
| --- | --- | --- |
| `middle` (default) | `assisted_interactions` | The base, frame by frame; one named interaction at a time on a visible, reachable target, carried out by rule ([middle-interface.md](middle-interface.md)) |
| `low_level` | `observation_only` | Arm, torso, base and gripper primitives |
| `skills` | `assisted_skills` | Object-level skills run by the scripted controllers, which read simulator state |

```bash
MUJOCO_GL=egl python -u -B -m owb.scripts.lemon_tart_model \
  --transport claude --account-home ~/.claude --model claude-fable-5-2 --effort medium \
  --wall-seconds 3600 --timeout 120 --memory-chars 6000 --output runs/fable52-lemon-tart-pilot
```

The middle interface's call, decision and control-step budgets default to twice its
verified oracle (`lemon_tart_interact.BUDGET`); the low-level and skills interfaces keep
`--max-calls 200 --max-actions 5000`.

`--transport codex --account-home ~/.codex-roboharness04` and `--transport openai` use the
same policies. The Claude transport is `ClaudeClient` from
[embodied-agent.md](embodied-agent.md): Claude Code with tools, MCP and settings disabled,
and the exact model checked on every response.

## What the model gets (all interfaces)

- One RGB image per decision: three 256 × 256 views side by side, `robot0_agentview_left`,
  `robot0_agentview_right` (both fixed to the base, behind the arm) and `robot0_eye_in_hand`.
  MuJoCo's own offscreen renderer; RoboCasa has no Cycles exporter.
- The robot's own proprioception: gripper position and roll/pitch/yaw in the base frame,
  finger opening, gripper command, `holding`, torso height, and base odometry relative to
  the start pose.
- The fixed instruction from `LemonTart.instruction()`. It names no procedure and no knob order.
- `text.recipe`: the card's text while `read_recipe()` says the card is legible (in the
  gripper, or inside its home with that door open), otherwise `null`. The card itself
  says how to unlock the oven, that the knobs only turn up in one order the agent has to
  find by trying (never which), that a wrong turn sets all three back, and that they come
  down in reverse.
- `text.feedback`: what the robot felt, heard or saw happen during its last decision,
  generated automatically by `Senses` from the environment's own state and the fingers:
  the gripper closes on something / on nothing, the gripper opens, something slips out,
  a click as the oven unlocks, a click with no change, the oven door is locked, the oven
  door shuts with a click, a knob will not turn and all three oven knobs go back to off (or
  back on), the blade cuts through, and the
  fridge, dishwasher or oven door, a drawer or an overhead cabinet door opening or closing.
  Drawers and cabinets are not named. No phrase names a home, a milestone, the knob order
  or a threshold.
- Its own memory note (6,000 characters) and six recent text/proprio/action records.

It never gets object poses (off in the environment), fixture names of homes, `info`,
milestones, `evaluator_state()`, `wrong_opens`, or a simulator handle. `describe()` is an
explicit allowlist, and tests check that requests contain no milestone, home or fixture names.

## Middle interface (default)

The spec is [middle-interface.md](middle-interface.md). The model returns
`{move, turn, command, target, option, repeat, memory}`: with `command: "none"`, `move` and
`turn` drive the base for one 0.2 s decision (through `Control`, with a bumper); otherwise
one of open, close, take, put, pour, cut, stir, tip, press, turn, slide on one target id
from `targets.within_reach`, resolved by rule (reach, hand, lock and knob-order checks
first). It also gets `targets` in two tiers (`within_reach`, `in_view`) and
`proprio.holding`. A repeat (1–30, `none` only) stops early only when a milestone latches,
the episode ends or a budget runs out. Runs record `information_condition:
assisted_interactions` and `interactions_resolved_by_rule: true`. Verification re-runs the
recorded decisions through a fresh interface (the rule-applied changes are not native
actions) and compares the milestones and the final digest.

## Low-level interface

`arm_move` (up to 3 cm per axis in the robot frame), `arm_rotate` (up to 0.15 rad),
`torso` (up to 2 cm), `base` (velocity), `gripper` (`open`/`close`), `repeat` 1–30 and
`memory`. One primitive is 4 native control steps, 0.2 simulated seconds at 20 Hz.
`Control` turns a primitive into native 12-D PandaOmron actions from the robot's own
state only. It corrects the base controller's yaw sign error and holds the torso height.
A repeat stops early when a milestone latches or the feedback line changes.

## Assisted-skill interface

The observation also has `targets`: what is visible from where the robot stands, as
`"id: kind"`, for example `"28: drawer"`, `"9: tart pan"`, `"22: oven knob (left)"`. IDs are
opaque and stable for the episode. Visible means within 3.2 m of the base and an
unobstructed ray from one of the three cameras, so an item in a closed drawer is not listed.

Skills (`owb/bench/baselines/lemon_tart_skills.py`): `rotate` and `move` (free base motion),
`goto`, `open`, `close`, `read` (the recipe card, out and back into its open home),
`take` (to the counter), `put`, `pour`, `cut`, `add` (a cut half into a vessel or the fridge),
`stir`, `tip`, `press`, `turn` (a knob up or down), `slide` (the oven rack), `wait`.
Each does one thing. A skill refuses a target that is not visible, and take, put and read
refuse a closed container. Scripted routines that would open or close a door on their own
run with those actions disabled, so the model still chooses which door to open and when to
close it. The knob order is not built in: `turn` on a knob out of turn does not move it, and
the oven sets all three knobs back ("the knob would not turn up, and all three knobs went
back to off"); that is a wrong turn in `knob_memory`.
Refusals and failures come back in the feedback line as categories ("it is shut away",
"not in view from here", "the attempt did not work"). The scripted error is kept in the
run log only (`skill_error`).

The skills execute the scripted controllers, which read object and fixture poses, and
they are tuned to seed 1's layout (counter spots and stances). Runs record
`information_condition: assisted_skills`, `observation_only: false` and
`skills_read_simulator_state: true`. One decision is one skill; the action budget counts
native control steps (`--max-actions` × 4), and a skill that runs past it is cut off.

`owb.scripts.lemon_tart_skill_oracle` drives the skills in a correct order without a model
(visibility bypassed) to check execution. See Status.

## Budgets, logs, replay

Defaults for `low_level` and `skills`: 200 decisions, 5,000 primitives (20,000 control steps,
the pilot horizon) and one wall-clock hour; `middle` uses `lemon_tart_interact.BUDGET`
(1,786 calls, 3,276 decisions, 17,698 control steps, and a 12-hour wall-clock cap, set so
that the call budget, not the clock, ends a run). The Wildlands, Skylands and Teyvat pilots use 200 decisions, 6,000
primitives, one hour, a 90 s timeout, seed 7, and `--stop-after-milestones 3` for the
first-N pilots. Up to three consecutive transient transport failures are retried, each
counting against the decision budget. A failure before any action sets
`score_available=false`. `--stop-after-milestones N` ends at N milestones.

The folder `lemon-tart-<interface>-seed-N/` holds `config.json`, `control-guide.txt`, the
policy images, exact requests and responses, `actions.jsonl` with every native action
(float64, logged before `env.step`, which edits its argument in place), `summary.json`
with the milestones and the evaluator-only counts, and `verification.json`. Verification
rebuilds the environment, checks the initial digest, replays every native action, and
checks the digest at each milestone, the final digest and the milestone set.

## Status

Low-level: two smoke runs with `claude-fable-5-2` (3 and 6 decisions) confirmed account
access and the full loop; `runs/fable52-lemon-tart-smoke-02` replay-verifies. The first
smoke run does not: it was logged after `env.step` and is kept only as the record of that
bug. These are integration checks, not results.

Skills: the skill oracle (`owb.scripts.lemon_tart_skill_oracle`, a failed skill retried up
to twice as a model could) now latches all 21 milestones from reset in the fixed kitchen.
Its traces on seeds 7, 1 and 19 (and 23, see
[lemon-tart-status.md](lemon-tart-status.md)) replay-verify: the logged native actions alone
reach the same state digest after every skill and 21/21
([`assets/evaluation/lemon-tart-v1/`](../assets/evaluation/lemon-tart-v1/README.md)).
An earlier run (`runs/dev/skill-oracle-05.log`) stopped at 19 of 21, missing
`tools_washed` and `tools_restored`; the controller fixes since are listed in the status
file. These traces show that the skills can do the whole task; they say nothing about a
model. Whether an
item is on the oven or dishwasher rack is decided by contact with the rack. Sliding the
oven rack and turning knobs can brush a knob or the door, so the feedback line sometimes
said a knob will not turn, or the door is locked, when that was not the action. Since a
wrong turn resets all three knobs, only a knob held between both fingers and twisted
against its stop counts as one; a brush does not.
Skills: the skill oracle now reaches 21/21 from reset on seeds 1, 7, 19 and 23, and each
of those traces replay-verifies (they are the checkpoint banks in
`assets/evaluation/lemon-tart-v1/`; see [lemon-tart-status.md](lemon-tart-status.md)). The
earlier 19/21 (`runs/dev/skill-oracle-05.log`) missed `tools_washed` and `tools_restored`
because the scripted controller could not pick the bowl off the counter or the whisk and
saucepan off the rack; that is fixed. Whether an item is on the oven or dishwasher rack is
decided by contact with the rack. Since a wrong turn resets all three knobs, only a knob
held between both fingers and twisted against its stop counts as one; a brush does not.
A 12-decision `claude-fable-5-2` smoke run
(`runs/fable52-lemon-tart-skills-smoke-01`) opened the visible drawer, read the recipe,
put the card back and closed it (`recipe_stowed`), then took the fridge items and went to
the dishwasher; it replay-verifies (6,126 control steps). Successful skills now report
"<skill>: done"; in that run they reported nothing.

Seed 1 is the default because its homes were checked first with the scripted controller;
the skill oracle has since done seeds 7, 1, 19 and 23 in full. No model run beyond the
smoke runs above.
Seed 1 is the default.

Middle: the middle oracle (`python -m owb.scripts.lemon_tart_middle_oracle`) reaches 21/21
on seeds 1, 7, 19 and 23 through the same interface a model gets, and each run
replay-verifies through `make_env` (traces in `assets/evaluation/lemon-tart-middle-v1`;
860-893 calls, 1,583-1,638 decisions, 8,629-8,849 control steps; no refusals, bumps or doors moved by contact). The budgets are twice the
largest: 1,786 model calls, 3,276 decisions and 17,698 control steps. No model pilot has been run on it yet (no paid model calls).
