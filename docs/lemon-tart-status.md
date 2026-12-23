# Lemon tart: status (branch yirantao/lt-align)

Running status of aligning the RoboCasa lemon tart (PandaOmron, 21 milestones,
`owb/tasks/lemon_tart_env.py` + `owb/tasks/lemon_tart_flow.py`) with the other OWB
environments. Updated 2026-12-08.

## 1. Reference traces (skill oracle, from reset)

Recorder and replay check: `python -m owb.scripts.lemon_tart_skill_oracle --seed S
--no-offscreen --trace DIR`, then `--verify DIR` (writes `DIR/verification.json`,
including the memory reports recomputed on replay). Committed traces are in
[`assets/evaluation/lemon-tart-v1/`](../assets/evaluation/lemon-tart-v1/README.md).

| Seed | Result | Control steps | Recorded at | Verified |
| --- | --- | ---: | --- | --- |
| 7 | 21/21 | 58,377 | 44541d8 | yes; also through `make_env` |
| 1 | 21/21 | 57,918 | 62b707c | yes |
| 19 | 21/21 | 61,214 | 21b535a | yes |
| 23 | 21/21 | 63,165 | 11c0a5c | yes |

Controller fixes for the fixed kitchen (each in its commit message): drawers open
0.58 m; items too close to a drawer wall are pushed clear first; the knife in a
drawer is gripped across the handle; cabinet knife and whisk lie front to back;
the turned sugar box is squared up before pouring; the whisk lifts straight off
the rack; the stir grip is biased so joint 7 does not hit its stop; the lemon-half
turn goes the way joint 7 allows; rack knife and whisk go back via
`stow_in_cabinet`; the cut turns the blade off the seam when the knife itself
would come down on a neighbour (seed 23: the tart pan's rim).

## 2. Merge of origin/main

Done (2ee2e18). One tracker (our `FlowTracker`; main's tracker and its unit tests
dropped), our task decisions kept, `wm_control` accepted as an alias of
`knob_control`, and `owb/scripts/lemon_tart_sensing_check.py` rewritten for the
21-milestone flow: passes on seeds 0-7.

## 3. Registration and the 12-D action

Done (11c0a5c). `mobile_manipulation/lemon-tart-v1` in `owb.make_env`, `owb list`,
`owb run` and `core-v1` (seeds 7, 19, 23). Schema 5: the `robot` control (the
native 12-D action, float64, passed through; layout in
[mobile-manipulation-tasks.md](mobile-manipulation-tasks.md#common-interface-owbmake_env)),
the `robot_state` modality, and `instruction` up to 4,096 characters. The seed-7
trace replays through `make_env` to the same digests and 21/21.

## 4. Checkpoint starts

Done (3b3c146). `checkpoints.json` beside each verified trace
(`owb.scripts.lemon_tart_checkpoints index`), restored by replay with digest
checks; behind `make_env` via `LemonTartConfig(checkpoint_bank=..., start_milestones=K)`.
Replay is slow (about 13 control steps a second): late checkpoints take over an hour.
Since then the middle interface has its own banks with exact saved states (section 7).

## 5. Memory-probe reporting

Done (3b3c146). `evaluator_state()` has `knob_memory`, `working_memory` (`WM-LT1`,
`WM-LT2` in the shared format) and `spatial_memory` (`wrong_opens`,
`first_open_correct`). The sensing check still passes on seeds 0-3 after this change
(21 milestones, no wrong opens).

## Review fixes

- Assisted skills: `put(item, fridge)` no longer refuses with "it does not belong in
  there" (which told the model where things do not live). The fridge takes any of the
  small items (egg cup, flour, sugar, butter, lemon) on the first free lower-shelf spot
  in one fixed order, whatever its home; tools, vessels, the tart pan and the card are
  refused alike on every seed ("the hand cannot set that down in there"); a full shelf
  is "no room there". Drawers, cabinets and the dishwasher already took any item.
  Checked in simulation on seed 7 (all five go in) and by
  `tests/test_lemon_tart_skills_fridge.py`.
- The 30,000-decision budget is 100 simulated minutes at 0.2 s (25 minutes only at
  0.05 s, below the oracle's control steps); budgets are unchanged, pending the user.

## Videos

`videos/lemon-tart/oracle/`: seeds 7, 1 and 19 at 6x, rendered by
`owb/scripts/lemon_tart_render_trace.py` from the verified traces (digest checked after
every skill). `lemon-tart-full.mp4` (20/21) is superseded.
## 6. Middle interface (the default)

Branch yirantao/middle-interface. Spec: [middle-interface.md](middle-interface.md); design
and alternatives: [middle-interface-panel.md](middle-interface-panel.md). The middle
interface (`owb/bench/baselines/lemon_tart_interact.py`) is now the default for the model
runner (`--interface middle`) and for `make_env` (schema 6); the native 12-D control is
`LemonTartConfig(interface="native")`, the low level `--interface low_level`.

Oracle (`python -m owb.scripts.lemon_tart_middle_oracle --seed S --trace DIR`), each run
replay-verified through `make_env` (the common interface: the recorded `move`/`look`/command
actions, digest and milestones checked after every call). Traces:
[assets/evaluation/lemon-tart-middle-v1](../assets/evaluation/lemon-tart-middle-v1/README.md);
seed 1 rendered by replay: [video](../videos/lemon-tart/middle/lemon-tart-middle-seed-1.mp4).

| Seed | Calls | Decisions (base + interactions) | Control steps | Simulated s | Milestones | Refused, bumped | Contact door moves | Replay |
|---|---|---|---|---|---|---|---|---|
| 1 | 860 | 1,583 (1,437 + 146) | 8,629 | 432.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |
| 7 | 893 | 1,623 (1,477 + 146) | 8,789 | 440.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |
| 19 | 877 | 1,583 (1,437 + 146) | 8,629 | 432.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |
| 23 | 878 | 1,638 (1,492 + 146) | 8,849 | 443.0 | 21/21 | 0, 0 | 0 | verified (every call + final) |

No wrong opens, no unstable steps, and the evaluator's `max_robot_penetration_m` is 0 on
all four. A run takes 9-10 minutes of wall time (four in parallel on vector), and its replay
about as long again.

Budgets (`lti.BUDGET`, twice the largest): 2 x 893 = 1,786 model calls, 2 x 1,638 = 3,276
decisions and 2 x 8,849 = 17,698 control steps. The task's `max_steps` in
`owb/bench/tasks.py` and `core-v1.json` is the decision budget.

Choices made while building it, beyond the panel's settled defaults:

- The counter is one extra target ("counter"), appended after the `Targets` ids; a put on
  it takes the free spot nearest 0.55 m ahead of the base.
- `put` of the whisk or the knife into the bowl or saucepan is allowed (the oracle washes
  the whisk lying in the bowl); the dishwasher's raised cutlery tray is a put surface.
- Spots inside storage are squared up with the robot and turned to the narrower side; at
  most 20 are tried, each physically (set down, released, checked for overlap).
- Every fixture's reach is 1.0 m (the panel had it for doors only); drawers come out 0.55 m.
- A door's opening angle is drawn from a fixed generator, and each decision restores the
  solver's warm start and refreshes positions from qpos, so a planner's look-ahead does not
  change the episode (needed for bit-exact replay).
- Fridge puts keep 8 cm clear behind the door; a door or drawer may not end up more than
  6 mm into a loose thing, nor be shut against the robot at all (seed 23's fridge handle was
  shut onto the gripper and pulled open again as the robot backed off).
- Stir settles 1.2 s (1.0 s head down, then 0.2 s).
- The bumper predicts by moving the base joints rigidly on a copy of the state.
- `pour` takes the bowl, the saucepan or the tart pan, the three the assisted pour skill
  accepts. In the skills interface a pour into the tart pan passes the check and then fails,
  because `vessel_geometry` finds no mesh in the authored tin. In the middle interface the
  grains go in, using the tin's authored frame, and travel with the pan.
- `in_view` is a listing only, and it is line of sight within 3.2 m from the three camera
  positions with no field-of-view check, so it can list things behind the robot. Rivetcliff Freight'
  second tier (6 m) can still be acted on, and neither Rivetcliff Freight nor Redpine Patrol limits the
  bearing.
- `first_home_approached` is measured on the restore trip, from `tart_out`. The base has to
  come within reach distance of the door, and the door must then be reachable by the full
  rule. A door already that close when the trip begins does not count, so turning on the
  spot is not an approach. The first version opened the window at `ingredients_out` and
  used distance and bearing only. It fired about 25 decisions into the cooking on every
  seed, and on seed 19 it scored the oracle as wrong. An open command on the trip before
  any approach also counts (`by: "open"`; on seed 1 the first return is beside the oven).
  On the re-recorded traces (315f6cf) it names a correct home on all four seeds. The
  actions, digests and milestones are identical to the b7510d4 recording.
- The model runner's wall-clock cap for the middle interface is 12 h
  (`BUDGET["wall_seconds"]`). The old one-hour default would have cut a run off long before
  its 1,786 calls.

Open: oracle wall time is about 10 minutes a seed (plus as long again for the replay).
`owb.bench.evaluation.run_task` records `assisted_interactions` and `action_interface`
for the default lemon tart and reaches the native control with `native_config`; `owb run`
has `--lemon-interface` (section 7).

## 7. Fast checkpoint starts, the interface flag, budgets

- **Exact checkpoint starts for the middle interface.** `owb/tasks/lemon_tart_state.py`
  (snapshot / restore, the guest dessert's version-3 checkpoints made generic: every MjData
  array, the contacts, run-time model arrays, and the Python state found by walking the
  object graph) and `owb/scripts/lemon_tart_middle_checkpoints.py` (index, build, check).
  `checkpoints.json` is committed beside each middle trace; `states/kNN.pkl` (21 a seed,
  about 36 MB a seed) are git-ignored and rebuilt by `build` (11-12 minutes a seed). A
  checkpoint start through `make_env` from a middle bank takes about 7 s at any K, against
  19 minutes for K = 3 and about 70 minutes for K = 21 with the old native replay
  (skill-oracle banks, still supported and unchanged). Without states, or with
  `checkpoint_replay=True`, a middle bank replays its calls (616 s for K = 21).
  Restore + continue is bit-identical to the uninterrupted trace: seed 1 from K = 5 and
  K = 15 to the end, plus spot checks on all four seeds
  ([middle-interface.md](middle-interface.md#checkpoint-starts)). The offscreen renderer does
  not change the lemon tart's reset (seed 7: 8355a95747c9 with and without it; a test), so
  the bank is built and restored with `make_env`'s own construction.
- **`owb run --lemon-interface {middle,native,skills}`** (`owb/cli.py`): middle and native
  become `native_config`; skills is refused with a pointer to the model runner, where it lives.
- **Budgets of the non-default interfaces**: skills 2x the skill oracle (200 calls, 31,584
  primitives, 126,330 control steps, 4 h wall; `lemon_tart_skills.BUDGET`, used by
  `lemon_tart_model.budgets`); native keeps its 30,000-decision cap (no native oracle exists).
  Table in [middle-interface.md](middle-interface.md#budgets-per-interface).

## Decisions taken without asking

The user asked for the recommended option to be taken without stopping to ask; these
were the choices:

- Seed 23's butter cut (the knife's handle came down on the tart pan's rim): turn the
  blade up to 30 degrees off the seam (inside the lenient cut rule's 45) rather than
  moving the butter's spot or flipping the knife end for end (58062b9). The other
  seeds' cuts never trigger the check, so their traces are unchanged.
- Checkpoint starts by replay of the reference trace, with digest checks, rather than
  restoring a saved simulator snapshot: the chef's snapshot does not carry the task's
  own state (oven lock, knob order found, the baker's progress), so a snapshot restore
  would need that state serialised too. Kept as a follow-up.
- The `robot` control is the native 12-D action passed through unchanged (float64, so
  the reference replays exactly), not a reduced or rescaled action.
- The fridge's spot order starts at the place the egg cup went before, so the skill
  oracle's own `put(egg, fridge)` moves exactly as it did and the recorded traces can be
  re-recorded unchanged; the order is the same for every item.
- `owb run` / the legacy CLI keep listing only the character environments for `--env`;
  the lemon tart is reached by task id.

## Not done / known issues

- Skill-oracle banks still restore by replay (states could be built for them with the same
  snapshot, about 70 minutes of replay per seed). Middle banks restore from saved states.
- `owb evaluate` has no interface flag (`owb run --lemon-interface` has); the skills
  interface runs only in the model runner.
- The observation-only model runner (`owb/scripts/lemon_tart_model.py`) still runs
  outside `make_env` and has no checkpoint starts. No paid model pilots were run.
- `owb run` / `owb evaluate` start from reset only (no checkpoint starts there).
- Seed 1 resumed segment: at skill 90 the saucepan was grabbed together with the
  whisk lying at the rack front (the clean seed-1 trace is unaffected).
- Pre-existing failures unrelated to the lemon tart: `test_gym_contract_and_seeded_replay`
  (gymnasium version), `test_combat`, `skylands_campaign_render`, `scene_export`.
