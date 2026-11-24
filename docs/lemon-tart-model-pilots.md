# Lemon tart model pilots

An observation-only model runner for the 21-milestone lemon tart
([task](mobile-manipulation-tasks.md)). It evaluates model actions, not the scripted
controllers in `owb/scripts/lemon_tart_*.py`, which read simulator state directly.
The protocol follows the [Wildlands model pilots](wildlands-model-pilots.md).

```bash
MUJOCO_GL=egl python -u -B -m owb.scripts.lemon_tart_model \
  --transport claude --account-home ~/.claude --model claude-fable-5-2 --effort medium \
  --max-calls 200 --max-actions 5000 --wall-seconds 3600 --timeout 120 \
  --memory-chars 6000 --output runs/fable52-lemon-tart-pilot
```

`--transport codex --account-home ~/.codex-roboharness04` and `--transport openai` use the
same policy. The Claude transport is `ClaudeClient` from
[embodied-agent.md](embodied-agent.md): Claude Code with tools, MCP and settings disabled,
and the exact model checked on every response.

## What the model gets

- One RGB image per decision: three 256 × 256 views side by side, `robot0_agentview_left`,
  `robot0_agentview_right` (both fixed to the base) and `robot0_eye_in_hand`. MuJoCo's own
  offscreen renderer; RoboCasa has no Cycles exporter.
- The robot's own proprioception: gripper position and roll/pitch/yaw in the base frame,
  finger opening, gripper command, `holding`, torso height, and base odometry relative to
  the start pose.
- The fixed instruction from `LemonTart.instruction()`. It names no procedure and no knob order.
- `text.recipe`: the card's text while `read_recipe()` says the card is legible (in the
  gripper, or inside its home with that door open), otherwise `null`.
- `text.feedback`: what the robot felt or heard during its last decision, generated
  automatically by `Senses` from the environment's own counters and the fingers. The
  phrases are: the gripper closes on something / on nothing, the gripper opens, something
  slips out, a click as the oven unlocks, a click with no change, the oven door is locked,
  the oven door shuts with a click, a knob will not turn further, the blade cuts through.
  No phrase names a home, a milestone, the knob order or a threshold.
- Its own memory note (6,000 characters) and six recent text/proprio/action records.

It does not get object poses (off in the environment), fixture names of homes, `info`,
milestones, `evaluator_state()`, `wrong_opens`, or a simulator handle. `describe()` is an
explicit allowlist and a test checks that no request contains milestone or home data.

## Actions

Low-level primitives only: `arm_move` (up to 3 cm per axis in the robot frame),
`arm_rotate` (up to 0.15 rad), `torso` (up to 2 cm), `base` (velocity), `gripper`
(`open`/`close`), `repeat` 1–30 and `memory`. One primitive is 4 native control steps,
0.2 simulated seconds at 20 Hz. `Control` turns a primitive into native 12-D PandaOmron
actions from the robot's own state only. It corrects the base controller's yaw sign
error and holds the torso height. It has no grasp, open or navigation skills.

A repeat stops early when a milestone latches or when the feedback line changes.
Simulated time pauses during inference.

## Budgets, logs, replay

Defaults are 200 decisions, 5,000 primitives (the 20,000-step pilot horizon) and one
wall-clock hour. Up to three consecutive transient transport failures are retried, each
counting against the decision budget. A failure before any action sets
`score_available=false`. `--stop-after-milestones N` ends at N milestones.

The folder `lemon-tart-seed-N/` holds `config.json`, `control-guide.txt`, the policy
images, exact requests and responses, `actions.jsonl` with every native action (float64,
logged before `env.step`, which edits its argument in place), `summary.json` with the
milestones and the evaluator-only counts, and `verification.json`. Verification rebuilds
the environment, checks the initial digest, replays every native action, and checks the
digest at each milestone, the final digest and the milestone set.

## Status

Two smoke runs with `claude-fable-5-2` (3 and 6 decisions) confirmed account access and
the full loop. `runs/fable52-lemon-tart-smoke-02` replay-verifies. The first smoke run
does not: it was logged after `env.step` and is kept only as the record of that bug.
These are integration checks, not results. Seed 1 is the default because its homes have
been checked with the scripted controller. Other seeds have not.
