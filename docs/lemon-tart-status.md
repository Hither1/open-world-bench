# Lemon tart: status (branch yirantao/lt-align)

Running status of aligning the RoboCasa lemon tart (PandaOmron, 21 milestones,
`owb/tasks/lemon_tart_env.py` + `owb/tasks/lemon_tart_flow.py`) with the other OWB
environments. Updated 2026-12-07.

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

- Checkpoint restore by snapshot instead of replay (would make late checkpoints fast).
- The observation-only model runner (`owb/scripts/lemon_tart_model.py`) still runs
  outside `make_env` and has no checkpoint starts. No paid model pilots were run.
- `owb run` / `owb evaluate` start from reset only (no native config there).
- Seed 1 resumed segment: at skill 90 the saucepan was grabbed together with the
  whisk lying at the rack front (the clean seed-1 trace is unaffected).
- Pre-existing failures unrelated to the lemon tart: `test_gym_contract_and_seeded_replay`
  (gymnasium version), `test_combat`, `skylands_campaign_render`, `scene_export`.
