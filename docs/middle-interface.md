# Lemon tart: the middle interface (the default)

The lemon tart has three action interfaces. The **middle** one is the default, both for the
model runner (`python -m owb.scripts.lemon_tart_model`) and for the common interface
(`owb.make_env("mobile_manipulation/lemon-tart-v1")`). The model drives the wheeled base
itself, frame by frame, and names one interaction at a time on a target it can see and
reach; a rule carries the interaction out. The design and the alternatives are in
[middle-interface-panel.md](middle-interface-panel.md); this page is the spec as built.

| Interface | Who moves the base | Who manipulates | Information condition | Where |
|---|---|---|---|---|
| `middle` (default) | the model (velocity, 0.2 s a decision) | a rule, per named interaction | `assisted_interactions` | `owb/bench/baselines/lemon_tart_interact.py` |
| `low_level` | the model | the model (end-effector deltas, gripper) | `observation_only` | `owb/scripts/lemon_tart_model.py` |
| `skills` | a skill (`goto`) | a skill | `assisted_skills` | `owb/bench/baselines/lemon_tart_skills.py` |

Every run records `action_interface`, `information_condition` and
`interactions_resolved_by_rule` in its `config.json` and summary. Middle results are not
comparable with low-level results: the manipulation is solved for the model.

## Action

`{move: [forward, right], turn, command, target, option, repeat, memory}` (`lti.schema()`,
`lti.decode()`):

- `move`, `turn` in [-1, 1]. With `command: "none"` they are a velocity command for the base,
  held for one decision of 0.2 simulated seconds (4 control steps of 0.05 s), through
  `lemon_tart_model.Control` with its yaw-sign fix. Full speed is about 0.13 m and 0.36 rad
  per decision. With any other command they are ignored and the base is held still.
- `command`, 12: none, open, close, take, put, pour, cut, stir, tip, press, turn, slide.
- `target`: an id from the listing (0-511).
- `option`: 0 up, 1 down (turn), 2 out, 3 in (slide); 0 otherwise.
- `repeat` 1-30, only for `none`. The runner repeats the action without a new model call and
  stops early only when a milestone latches, the episode ends or a budget runs out (not on
  feedback such as a bump).
- `memory`: the replacement note (6,000 characters), as in the other courses.

Two-object actions are hold-then-act: `take(X)` puts X in the hand; `put(Y)`, `pour(Y)`,
`tip(Y)` act with what is held; `cut` needs the knife held, `stir` the whisk. open, close,
take, press, turn and slide need an empty hand.

## Observation

`lti.describe()` is an allowlist: `text.feedback`, `text.recipe`, `proprio.base_odometry`,
`proprio.holding` ("id: kind" or null), `targets.within_reach`, `targets.in_view`,
`simulated_seconds`, plus the camera image (left base, right base, wrist, as in the low level).

- `within_reach`: an item within 0.9 m of the base centre (planar), a door, drawer, rack or
  knob within 1.0 m, within 60 degrees of straight ahead, with a clear camera ray to it.
  Only these can be acted on.
- `in_view`: the rest of what is seen: within 3.2 m (planar) of the base centre with a clear
  ray from one of the three cameras' positions (`robot0_agentview_left`,
  `robot0_agentview_right`, `robot0_eye_in_hand`). It is a line-of-sight test with no
  field-of-view check, so it can list things beside or behind the robot. It is a listing
  only.
- How this differs from Rivetcliff Freight, which also lists two tiers: there the second tier (6.0 m)
  can still be acted on for pick, mount, load, unload, drive, reverse and cancel, and neither
  Rivetcliff Freight nor Redpine Patrol limits the bearing (distance and line of sight only). In the lemon
  tart every interaction needs `within_reach`, which adds the +-60 degree bearing: the robot
  has to face what it manipulates. These were the decided defaults (two tiers, bearing on).
- Ids are `Targets` ids (stable per episode, shuffled per seed), plus one "counter" target
  appended after them. Each entry is only "id: kind" ("12: drawer", "3: egg cup"): no fixture
  names, homes or positions. Things inside a closed fridge, drawer, cabinet, dishwasher or
  oven are not listed; a carried thing is listed as held.
- `text.recipe` is the card's text while it is in the hand or lies in its open drawer or
  cabinet; there is no `read` command.

## Rules

Each interaction checks reach first, then the hand, then the target's own state, then applies
the change kinematically while physics runs, then lets the scene settle (still one decision):
turn 0.6 s, press 0.4 s, tip 1.5 s, pour 2.0 s, stir 1.2 s (1.0 s with the whisk standing head
down, then 0.2 s), refusal 0.2 s, everything else 1.0 s.

- **Unified refusal.** An unknown id, a target that is hidden, too far, behind the robot or
  occluded gets "<command>: out of reach or blocked from here". No refusal names a home.
- **Doors and drawers** move only by open/close. A drawer comes out 0.55 m (of its 0.6 m
  range) and what is in it rides along; the dishwasher's rack comes out as its door opens
  and goes in before it shuts; closing the oven slides its rack in first. The oven door is
  refused while locked ("the oven door is locked"); `press` on the button unlocks it. A door,
  drawer or rack that would end up more than 2 cm into the robot, or more than 6 mm into a
  loose thing, or that would be shut against the robot at all (a handle shut onto the hand is
  pulled open again as the robot backs away), is not moved ("something is in the way"); a
  moved one is left at rest. Puts
  into the fridge keep 8 cm clear behind its door (the door's own shelves).
- **take** attaches the thing to the gripper with its contents (grains, cut halves, lumps);
  it is carried kinematically, below the gripper site, with its contacts off. A thing inside
  the oven is out of reach while the rack is in.
- **put** chooses the spot inside the destination for the held thing: an open drawer, cabinet
  shelf, fridge shelf, the dishwasher rack (on its tines, or its raised cutlery tray), the
  oven rack (door open, rack out), a stove burner, the counter (the free spot nearest 0.55 m
  ahead of the base), or into the bowl or saucepan (a cut half upright on the cup's floor; the
  whisk or the knife laid in or across it). Any item may go into any open storage it fits in;
  spots are packed from the robot's left, nearest first, squared up with the robot and turned
  to take the least room across, never by home. A spot is used only if the thing, set down
  there (at most 4 cm above the surface found), overlaps nothing; up to 20 spots are tried,
  each ruling out its 5 cm neighbourhood. A full destination gives "no room there". After a
  put, the gripper is at least 0.3 m from the thing. What rests on a moving drawer or rack
  (or on something on it, such as a whisk across a bowl) moves with it.
- **pour** moves part of the held container's grains into the bowl, the saucepan or the
  tart pan (the skills' share; the assisted pour skill accepts the same three). Grains in the
  tart pan count for no milestone and travel with the pan when it is carried;
  **tip** empties the held vessel's contents onto the target; **cut** splits butter or lemon
  (knife held); **stir** stands the whisk head down in the target vessel.
- **turn** obeys the oven's knob order exactly as the skill does: a knob turns up only while
  `KnobOrder.free`, down only while `free_down`; otherwise `trip()` resets all three, with the
  skill's text ("the knob would not turn up, and all three knobs went back to off").
- **Bumper.** Before each base decision the commanded motion is tried on a copy of the
  state (base joints moved rigidly, MuJoCo collision detection, state put back exactly); a
  motion that would put the robot more than 3 mm deeper into a fixture or object is zeroed
  (the translation alone, or the turn alone, is kept if that part is clear), and the
  feedback says "the base stops: something is in the way".

Feedback is neutral ("open: done", "the hand is full", "nothing pours that way", "no room
there", ...) plus what the robot heard or saw change (the low level's Senses phrases: a door
opening, the oven's click, knobs going back).

## Evaluator-only diagnostics

`ui.evaluator()` (in the summary's `evaluator.interface` and in
`env.native.evaluator_state()["interface"]`, never in the observation): every open/close
request with its decision and refusal, and

- `first_door_requested`: the first open command on any storage door.
- `first_requested_home`: the first open command on a storage door in the tracker's restore
  window (after `ingredients_out`, before `ingredients_restored`, as `FlowTracker` counts
  `first_restore_open`), and whether an unreturned ingredient or the card belongs behind it.
- `first_home_approached` and `restore_trip_started`: on the restore trip, from `tart_out`
  (when the returns start; the window does not open at `ingredients_out`, because cooking
  passes the cabinets all the time) until `ingredients_restored`, the first storage door the
  base comes up to. The base has to come within 1.0 m of the door, and the door must then be
  within reach by the full rule (bearing and a clear camera ray). A door already that close
  when the trip began does not count until the base has left it behind, so turning on the
  spot is not an approach. Whether it is such a home is recorded too. A return made before
  `tart_out` shows only in `first_requested_home`.
- `door_moves`, each with its `cause` (interaction, or contact for any other door move), and
  `door_moves_by_contact`.

An open command on a storage door during the trip, made before any approach, also counts
as `first_home_approached` (`by: "open"`), because the base was already there. On seed 1 the
oracle's first return goes to the cabinet beside the oven, which was within reach distance
when the trip began. On the four reference traces both measures name a correct home:
approached at decision 1147 (open), 1125, 1129 and 1196, with the trip starting at 1146,
1120, 1120 and 1186 for seeds 1, 7, 19 and 23.

## Oracle, budgets, replay

`python -m owb.scripts.lemon_tart_middle_oracle --seed S --trace DIR` plays the whole task
through the same interface, with homes and the knob order read from the evaluator. It drives
along a lane and plans stances by probing the same reach, put and door rules the agent faces,
and it sends only common actions: `move`/`look` (float32, as the common action space holds
them) with a repeat of up to 30 for base motion, or a command on a target id. Its sequence is
the skill oracle's `full_sequence` expanded into hold-then-act steps. The verified traces are
in [assets/evaluation/lemon-tart-middle-v1](../assets/evaluation/lemon-tart-middle-v1/README.md)
(seed 1 rendered by replay: [video](../videos/lemon-tart/middle/lemon-tart-middle-seed-1.mp4)).

| Seed | Calls | Decisions (base + interactions) | Control steps | Simulated s | Milestones | Refused, bumped | Contact door moves | Replay |
|---|---|---|---|---|---|---|---|---|
| 1 | 860 | 1,583 (1,437 + 146) | 8,629 | 432.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |
| 7 | 893 | 1,623 (1,477 + 146) | 8,789 | 440.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |
| 19 | 877 | 1,583 (1,437 + 146) | 8,629 | 432.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |
| 23 | 878 | 1,638 (1,492 + 146) | 8,849 | 443.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |

No wrong opens, no unstable steps, and the evaluator's `max_robot_penetration_m` is 0 on
all four. A run takes 9-10 minutes of wall time (four in parallel on vector), and its replay
about as long again.

Budgets are twice the largest verified oracle (`lti.BUDGET`): 2 x 893 = 1,786 model calls,
2 x 1,638 = 3,276 decisions and 2 x 8,849 = 17,698 control steps. The model runner
uses them as `--max-calls`, `--max-actions` (decisions) and a control-step budget checked
between decisions; `make_env` uses the decision budget as the task's `max_steps`. The
runner's wall-clock cap for the middle interface is `BUDGET["wall_seconds"]`, 12 hours. That
is a safety cap, not a budget: 1,786 calls at 24 s each, which allows about 1.4 s of
simulation per call (twice the oracle's 0.64-0.73 s) and about 22 s for the model to answer. The
old one-hour default would have ended a run long before the call budget. The skills
interface's cap is 4 hours (`lemon_tart_skills.BUDGET`); the low-level interface keeps one hour.

A middle run is replayed by re-running its recorded decisions on the same seed (the
rule-applied changes are not native actions). The oracle's `--verify DIR` sends the recorded
common actions through `owb.make_env("mobile_manipulation/lemon-tart-v1")` with the runner's
repeat rule and compares the decisions executed, control steps, milestones and state digest
(time, qpos, qvel) after every call, and the final digest; the runner's `verification.json`
does the same through a fresh `MiddleInterface`. For this to hold bit for bit while
a planner looks ahead between decisions, every decision first brings positions up to date
from qpos (mj_forward) and puts back the solver's warm start from the end of the last
decision, every look-ahead restores qpos, qvel and the warm start, and a door's opening
angle is drawn from a fixed generator, not from the episode's `env.rng`.

## Common interface

`make_env("mobile_manipulation/lemon-tart-v1")` (schema 6) gives the middle interface: `move`,
`look[0]` (turn, positive right), `command` (the 12 above, by name in `COMMANDS`; ten were
appended to `TASK_COMMANDS` for schema 6), `target` and `option`. `control_mask` is target 1,
option 1, vector 0, robot 0; `command_mask` has the 12. One decision is one base decision or
one interaction. The instruction ends with "Holding: ... / Within reach: ... / In view: ...".
`info["native"]["feedback"]` has the feedback.

The robot's native 12-D control stays available:
`make_env(..., native_config=LemonTartConfig(interface="native"))` (robot 1, the rest 0, 30,000
steps), which replays the recorded reference traces. The suite path
(`owb.bench.evaluation.run_task`) reaches it with
`run_task(..., native_config=LemonTartConfig(interface="native"))`, up to that config's 30,000
steps; the config is kept in `config.json` (`native_config_override`) and `verify_task`
rebuilds it. `run_task` records `information_condition` from the native config:
`assisted_interactions` for the middle interface (as the model runner labels it) and
`native_observation` for the native control, plus `action_interface`. The core-v1 entry for
the lemon tart says `assisted_interactions`, so its results are reported apart from
native-observation runs.

`owb run --task mobile_manipulation/lemon-tart-v1 --lemon-interface {middle,native,skills}`
chooses the interface from the command line (default: the task's own, the middle interface):
`middle` and `native` become the `native_config` above; `skills` (`assisted_skills`) has no
common-action form and is refused with a pointer to its runner,
`python -m owb.scripts.lemon_tart_model --interface skills`.

### Budgets per interface

| Interface | Selected by | Budget | Source |
|---|---|---|---|
| middle (default) | `LemonTartConfig()` / `--interface middle` | 1,786 calls, 3,276 decisions (`max_steps`), 17,698 control steps, 12 h wall | 2x the largest middle oracle (`lti.BUDGET`) |
| skills | model runner `--interface skills` | 200 skill calls, 31,584 primitives (0.2 s), 126,330 control steps, 4 h wall | 2x the largest skill oracle: 100 skills (seed 19), 63,165 control steps (seed 23) (`lemon_tart_skills.BUDGET`) |
| native 12-D | `LemonTartConfig(interface="native")` | 30,000 decisions of 0.2 s (`NATIVE_MAX_STEPS`) | a cap, kept: no oracle has been recorded through the native interface |

The skills interface's calls count the skill oracle's composite steps (`full_sequence`);
a model also spends calls on goto, rotate and move, so 200 is tight for it. The old default
(200 calls, 5,000 primitives, so 20,000 control steps) stopped even the oracle a third of
the way through. The native cap stays at 30,000: no native oracle exists. The skill oracle's
63,165 control steps would be 15,792 decisions if its actions could be held for 0.2 s (they
change every control step), and twice that, 31,584, is close to the cap. The model runner's
`low_level` interface keeps 200 calls and 5,000 primitives.

### Checkpoint starts

Checkpoint starts work in both interfaces. Two kinds of bank:

- **Middle-oracle banks** (the default interface's own): the verified middle traces in
  `assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-S/` with `checkpoints.json`
  (committed) and `states/kNN.pkl` (git-ignored, about 1.8 MB each), built by
  `owb/scripts/lemon_tart_middle_checkpoints.py` (an entry to `owb/scripts/middle_checkpoints.py`,
  shared with the guest dessert since 2026-12-11). Checkpoint K is the end of the call in
  which the K-th milestone latched. Reset loads the saved exact snapshot
  (`owb/tasks/lemon_tart_state.py`): every MjData array as the last step left it, the
  contacts, the run-time model arrays and the task's and interface's Python state, so the
  episode goes on bit for bit as the uninterrupted oracle did. Without `states/` (or with
  `LemonTartConfig(checkpoint_replay=True)`) it replays the calls instead. Either way it
  checks the initial digest and the digest at the checkpoint, and
  `info["native"]["checkpoint"]["restored_by"]` says which. The middle interface's own
  counters and diagnostics continue from the trace's; the episode's steps and simulated
  seconds start at 0. Middle banks need the middle interface.
- **Skill-oracle banks** (`assets/evaluation/lemon-tart-v1/skill-oracle-seed-S`): the
  native prefix is replayed (slow), then the chosen interface takes over.

```bash
python -m owb.scripts.lemon_tart_middle_checkpoints index assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-*
python -m owb.scripts.lemon_tart_middle_checkpoints build assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1
python -m owb.scripts.lemon_tart_middle_checkpoints check DIR --milestones 5 15 [--calls N] [--replay]
```

`build` replays the trace once through `make_env`, checks every call and saves the 21
snapshots. Taking a snapshot only reads: the run that took them still ends in the trace's
final state. `check` starts through `make_env` and replays the rest of the trace against
it.

Measured on vector (seed 1, through `make_env`, shared machine under load): a saved-state
start takes about 7 s, build and reset included, at any K (K = 21: 7.1 s). Replaying the
middle calls takes 616 s (10 minutes) for K = 21. The old native-prefix replay from the skill-oracle bank
took 1,138 s (19 minutes) for K = 3 (13,738 control steps) and about 70 minutes for K = 21.
Checked: each seed's build matched its trace to the end after taking all 21 snapshots;
seed-1 starts at K = 5 and K = 15 replayed the remaining 614 and 264 calls to 21/21 with
every digest equal to the uninterrupted trace's; starts at K = 1 (60 calls), seed 7 K = 12,
seed 19 K = 8 and seed 23 K = 18 (40 calls each) matched too.
