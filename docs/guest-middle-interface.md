# Guest dessert: the middle interface (the default)

The guest dessert gets the lemon tart's middle interface ([middle-interface.md](middle-interface.md)),
with the same command vocabulary, so that results on the two tasks line up. This page is the
port's design and its status. Everything not listed under "Generalised" is the lemon middle,
unchanged: the same code where the lemon middle factored it (`lemon_tart_interact.MiddleInterface`,
subclassed), the same constants.

| Interface | `GuestDessertConfig(interface=...)` | Information condition | Where |
|---|---|---|---|
| `middle` (default) | `"middle"` | `assisted_interactions` | `owb/bench/baselines/guest_dessert_interact.py`; model runner `--interface middle` (default; scripted transport only until the budgets are set) |
| `native` | `"native"` | `native_observation` | the 12-D PandaOmron action (selectable; model runner `--interface low_level`) |
| `skills` | (model runner only) | `assisted_skills` | `owb/bench/baselines/guest_dessert_skills_full.py` |

## Same as the lemon middle

- **Action** `{move, turn, command, target, option, repeat, memory}`; the 12 commands
  none, open, close, take, put, pour, cut, stir, tip, press, turn, slide; `option` 0 up, 1 down
  (turn), 2 out, 3 in (slide); `repeat` 1-30 for base motion only, stopping on a milestone, the
  episode's end or a budget; one decision = 0.2 s = 4 control steps.
- **Hold-then-act**: take(X) puts X in the hand; put/pour/tip act with what is held; cut needs the
  knife, stir the whisk; open, close, take, press, turn, slide need an empty hand.
- **Reach**: items 0.9 m, fixtures (doors, drawers, rack, knobs) 1.0 m, planar from the base
  centre, within +-60 degrees of the heading, a clear camera ray. `in_view`: 3.2 m, a clear ray from
  one of the three cameras, listing only. Unified refusal "<command>: out of reach or blocked
  from here"; no refusal names a home.
- **Rules**: settle times, the bumper (3 mm), the door/drawer guards (2 cm into the robot, 6 mm
  into a loose thing, never shut against the robot), the 8 cm fridge-door inset, kinematic carry
  with contacts off, the put packer (from the robot's left, nearest first, 20 tries, 5 cm
  exclusion, at most 4 cm above the surface, gripper 0.3 m clear after a put), knobs through
  `KnobOrder.free/free_down/trip()`, the oven lock and `press`.
- **Feedback** strings and **observation** allowlist: the lemon's, plus the guest's own text
  channels that the guest model policies already allow (`text.name_card`, `text.room`,
  `text.time_of_day`), applied by `guest_dessert_model.describe_middle` (`GuestMiddlePolicy`,
  run by `owb/scripts/guest_dessert_model.py --interface middle`). Ids are stable per episode, "id: kind" only (kinds as
  `guest_dessert_skills.item_kind`: "saucepan", "tart pan", "strawberry", never an index).
- **Accounting and budgets**: calls, decisions (base + interaction), control steps; budgets 2x
  the largest verified middle-oracle run; wall clock = budgeted calls x 24 s (a cap, not a budget).
- **Replay**: the oracle's `--verify` replays the common actions through
  `make_env("mobile_manipulation/guest-dessert-v1")` and matches every call's digest (time, qpos,
  qvel), milestones and decisions; the warm-start discipline of the lemon middle is inherited.
- **Milestones come from the task's own evaluator** (`GuestTracker`), on real sim state. The
  interface never writes a latch.

## Command mapping

| Milestones | Calls (per unit) |
|---|---|
| living_room_found, back_in_kitchen, living_room_returned | none (drive), open / close(room door) |
| cards_read | take(name card), then put(seat) at its own seat |
| recipe_stowed | open(drawer/cabinet), take(recipe card), put(that storage), close |
| ingredients_out, tools_out | open(fridge / fridge drawer / drawer / cabinet / dishwasher), take, put(counter), close |
| butter_cut, fruit_cut | take(knife), cut(butter / lemon / strawberry) |
| crusts_in_pans (x4) | take(flour), pour(bowl); take(sugar), pour(bowl); take(butter half), put(bowl); take(whisk), stir(bowl); take(bowl), tip(tart pan) |
| crusts_loaded, crusts_baked, knobs_zeroed, crusts_out (and the second bake) | press(button), open(oven door), slide(rack, out), take(tart pan), put(rack), slide(in), close; turn(knob, up/down) |
| fillings_mixed (x4) | pour egg and sugar into saucepan_j; put(saucepan) the butter half and the fruit pieces; stir(saucepan) |
| fillings_cooking, fillings_off_stove | take(saucepan), put(stove) / put(counter) |
| food_chilled, ingredients_restored, tools_washed, tools_restored | put(fridge), put(home storage), put(dishwasher), close / open |
| food_out, tarts_filled | take(pan / saucepan) out of the fridge, put(counter); take(saucepan_j), tip(tart pan) |
| saucepans_washed, saucepans_restored | put(dishwasher) in batches (3 + 1), put(drawer) |
| tarts_served | take(tart pan), put(seat) |

The break (fridge everything, doors shut, cards parked) is the task's own event; the interface
does nothing for it except keep its carry and pins consistent with what the env moved.

## Generalised (no new command; each because a guest step cannot be said otherwise)

1. **Indexed objects.** The lemon middle tests names (`name in CUPS`, `== "tart_pan"`); the guest
   has four saucepans, four tart pans, four butters and 33 fruit pieces. Every such test goes
   through one `kind_of(name)` hook (identity for the lemon tart, so its traces replay unchanged).
2. **Room doors** are targets ("door"), moved only by open / close (settled). Open swings the
   unsprung panel to the side away from the robot, to the lemon's guarded change (bumper and
   item guards), and leaves it at rest; close shuts it, refused if the robot is in the swing.
3. **Seats** are targets ("seat"; one per placemat, living room only). put(seat) sets a held tart
   pan on that placemat's centre, or a held name card on the seat's card spot (where the cards
   stand), by geometry; no home or order is involved. A seat is the only way to say "serve here".
4. **Name cards are pinched, not hung.** The task reads a card only between both finger pads and
   lifted 2 cm (spec step 2), so take(name card) closes the gripper on the card instead of the
   kinematic hang below the gripper; the card's contacts with the pads stay on. Everything else is
   carried as in the lemon tart.
5. **Pour amount.** The lemon pours the assisted skill's share; the guest's bags are poured in
   doses (4 flour, 8 sugar, 4 egg doses of `DOSE` grains), so one pour moves one dose, again the
   assisted pour skill's amount for this task.
6. **Several pieces in one vessel.** A filling takes 4 strawberry halves or 5 blueberries; put into a
   saucepan places each piece on the free floor spot of the cup (the lemon packer inside the cup),
   instead of the lemon's one half upright on the floor.
7. **Multi-vessel destinations** (2 x 2 tart pans on the rack, a row of four saucepans on the
   stovetop, eight vessels in the fridge, saucepans on the dishwasher rack and in their drawer):
   the lemon packer unchanged, with destination-specific candidate grids where the packer's
   general spots do not reach the measured slots (spec, Phase 2 as built: the rack has under 2 cm
   per gap).
8. **The fridge drawer** (the punnets) is a drawer target (open/close); fruit is taken piece by
   piece. A fruit can be put straight into a saucepan.

## Status (2026-12-10: seed-1 reference recorded and verified, 30/30)

Built (branch `yirantao/guest-middle`):
- `owb/bench/baselines/guest_dessert_interact.py`: `GuestMiddleInterface(MiddleInterface)` and its
  targets (`GuestTargetsFull`'s ids plus "counter"), the generalisations above. The lemon module gained
  only construction hooks (`_helpers`, `_make_targets`, `_make_diagnostics`) and a `gripper`
  attribute (default "open"); the lemon tart's behaviour is unchanged (seed-1 middle trace re-verified
  after that change; nothing in the lemon module changed since).
- `GuestDessertConfig(interface="middle")` is the default; `interface="native"` keeps the 12-D
  control and its 75,000-decision budget (`NATIVE_MAX_STEPS`, `tasks.GUEST_DESSERT_NATIVE_BUDGET`).
- `owb/scripts/guest_dessert_middle_oracle.py`: `GuestOracle(lemon Oracle)`, stages `rooms` ...
  `serve`, `--trace/--verify/--save-states/--resume/--start-stage/--stop-after`.
- Model runner `owb/scripts/guest_dessert_model.py --interface middle` (default) runs on the budgets
  below with every transport (the scripted-only refusal is gone; the budgets are enforced).
- `owb/scripts/guest_dessert_middle_video.py`: replay of the recorded actions only, in a fresh env,
  digest checked after every call.

**Reference traces** (`assets/evaluation/guest-dessert-middle-v1/`), one continuous run from reset each:

| seed | calls | decisions | base / interactions | control steps | simulated s | milestones | verify |
|---|---|---|---|---|---|---|---|
| 1 | 2950 | 5494 | 5092 / 402 | 28,693 | 1435.2 | 30/30, success | verified (2950 calls, 30 latches, final digest f13a76cf) |
| 7 | 2941 | 5597 | 5211 / 386 | 28,849 | 1443.0 | 30/30, success | verified (2941 calls, final digest f41c85ec) |

`--verify` replays `actions.jsonl.gz` from reset through `owb.make_env` in a fresh process and checks
every call's digest, decisions, control steps and milestones, every latch's call, decision, control
step and digest, and the final digest. Seed 1: 0 refusals, 1 bumper stop, max repeat 27, max robot
penetration 4.3 mm, 0 unstable steps; wall 1889 s to record. Evaluator (seed 1): success; fruit
`exact_total` true (lemon 1, strawberry 4, blueberry 5 = the need; `exact_at_first_use` false
only because the oracle fetches blueberries one at a time: at their first use 1 had left the fridge,
`staged` blueberry false, `refetches` blueberry 4; lemons and strawberries are staged and exact);
seat binding 4/4 correct, all first placements, no moves; door return: first door the living room
(`door_right`), 0 wrong opens; `fillings_match_orders` true; restore opens 3, 0 wrong.
Seed 7 ran the same oracle unchanged (not seed-specific): fruit exact_total true (lemon 1, strawberry 2,
blueberry 5; blueberries unstaged the same way, 4 refetches), seats 4/4 first time, first door the living room (`door_front`), 0 wrong opens.
Video: `videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4` (replay of the recorded actions
only, digest checked after every call; a frame every 10 control steps at 20 fps, 10x, 146 s, 18.6 MB).

**Budgets** (`guest_dessert_interact.BUDGET`, twice the larger of seeds 1 and 7, as the lemon tart's):
5900 calls, 11,194 decisions (= the task's `max_steps`, `owb/bench/tasks.py`, core-v1), 57,698
control steps, wall 141,600 s (24 s a call, a safety cap that does not bind before the calls).
The two trace manifests were written before `BUDGET` was set (their `budget` field was filled in
afterwards, `budget_note`); the actions and digests are the recorded ones. Both `verification.json`
files were re-run at 27714f8 (review fixes, 2026-12-10) under the shipped `max_steps` 11,194
(`common_max_steps`; they had been verified under the old 75,000 cap), with the verify-time commit
and source hashes (`verify_code_commit`, `verify_sources`) next to the record-time ones in the
manifest: seed 1 2950 calls / 5494 decisions / 28,693 steps, final f13a76cf, 2023 s; seed 7 2941 /
5597 / 28,849, final f41c85ec, 2075 s. `summary.json`'s `evaluator.fruit_counts` was refreshed from
them (`evaluator_note`): the recorded block kept a key, `taken`, that `fruit_counts` never had, so it
read null; it now keeps `taken_total`, `taken_at_first_use`, `staged` and `refetches`. The trace
test checks the verification is of the committed action log (sha256), its checked counts equal the
summary's and `common_max_steps` equals the budget.

What the stages after `ingredients` needed (2026-12-10):
- *Interface* (a rule refused something legitimate or broke): (1) `contents()` of a taken half_b
  (`butter_half_b`) looked up a cut flag only whole pieces have (KeyError at the first crust);
  (2) put on the oven rack: the generic packer put two tart pans diagonally and found the back row
  never flat (rays from the box top hit the oven's front frame, under which the back of the
  drawn-out rack stays), so only two or three pans fitted; the rack's corners now come first,
  probed from just above the pan (`_slot_candidates`, oven only); (3) put a piece into a cup: the
  piece's bottom, not its centre, has to be inside the rim, so a lemon half stacks on the butter
  half in the shallow (4.5 cm) saucepan. The lemon module is untouched.
- *Oracle*: the arm swept `butter_2` over on the counter while driving (call 831): a piece not
  upright is taken and put back before it is cut (the cut rule asks for it upright on a worktop,
  as the lemon's); a stance whose way in the bumper blocks gives way to the next; the dishwasher
  rack takes two saucepans, so two washes (washed = shut in the dishwasher), each batch straight
  home; the break shut the living-room door, so it is opened with the hand empty before serving.

Stage costs (seed 1, calls): rooms 139, recipe 15, tools 258, ingredients 473, cut 50, crusts 425,
bake_crusts 184, fillings 311, off_stove 35, before_break 284, afternoon_out 115, fill_tarts 23,
bake_tarts 183, saucepans 177, serve 278.

Living-room driving (oracle only, not a rule): the base turns only at a station on the open floor
between the doorway and the table, then slides (holonomic base) along side lanes probed clear with
6 cm to spare; turning beside the table or the walls hits them. Planning probes put the base at the
exact pose (Newton steps): one linear step is wrong for a large turn.

Open: a checkpoint bank for the middle trace (index at the first call after each latch, v3 state
pkls; not built: usage limit). Merged from yirantao/middle-interface (2026-12-10): the lemon tart's
exact middle checkpoint starts (`owb/tasks/lemon_tart_state.py`, a generic port of the guest's
version-3 checkpoints that also keeps the middle interface's Python state by walking the object
graph from the bench env, and `owb/scripts/lemon_tart_middle_checkpoints.py` index/build/check).
That is the mechanism a guest middle bank would reuse (the guest's own v3 checkpoints do not keep the
middle interface's held object, pins and counters); not refactored yet; more seeds (19, 23); model pilots (none run in this phase).

## Continue

    cd ~/long-horizon/owb-wt-guest-middle
    # verify a trace (fresh process; writes verification.json)
    MUJOCO_GL=egl PYTHONPATH=. ~/miniforge3/envs/robocasa/bin/python -m owb.scripts.guest_dessert_middle_oracle \
        --verify assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1
    # record another seed (from reset; verifies at the end)
    ...guest_dessert_middle_oracle --seed 19 --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-19
    # development: save the action prefix per stage, resume a stage from it (exact replay)
    ...guest_dessert_middle_oracle --seed 1 --save-states runs/gmo/s1 --stop-after ingredients
    ...guest_dessert_middle_oracle --seed 1 --resume runs/gmo/s1 --start-stage cut --save-states runs/gmo/s2
    # the video (replay only, digest per call)
    ...guest_dessert_middle_video --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1 \
        --out videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4 --every 10 --fps 20

A new seed with a larger count than 2950 calls / 5597 decisions / 28,849 control steps raises
`BUDGET` (2x the largest) and the task's `max_steps` with it (the trace test checks this).

Debugging aid used here: replay a prefix once in a long-lived process and `os.fork()` a child per
experiment (the parent keeps the state), so each try costs the stage, not the 10-minute replay.
