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

## Status (2026-12-08, work in progress)

Built (branch `yirantao/guest-middle`):
- `owb/bench/baselines/guest_dessert_interact.py`: `GuestMiddleInterface(MiddleInterface)` and its
  targets (`GuestTargetsFull`'s ids plus "counter"), the generalisations above. The lemon module gained
  only construction hooks (`_helpers`, `_make_targets`, `_make_diagnostics`) and a `gripper`
  attribute (default "open"); the lemon tart's behaviour is unchanged (seed-1 middle trace re-verified
  after the change, see the commit message).
- `GuestDessertConfig(interface="middle")` is the default; `interface="native"` keeps the 12-D
  control and its 75,000-decision budget (`NATIVE_MAX_STEPS`). `GuestDessertBenchEnv._step_middle`
  (no camera observable: the guest renders after the decision); `make_env` gives target/option
  controls through the lemon adapter.
- `owb/scripts/guest_dessert_middle_oracle.py`: `GuestOracle(lemon Oracle)`, stages `rooms` ...
  `serve`, `--trace/--verify/--save-states/--resume`; verify checks every call's digest, decisions,
  control steps and milestones, and every latch's call, decision, control step and digest.
- `tests/test_guest_dessert_middle.py` (10 pass, the trace test skips until the trace exists).
- Model runner: `owb/scripts/guest_dessert_model.py` has `--interface middle` (the default,
  `GuestMiddlePolicy` with `MIDDLE_GUIDE`, the lemon repeat rule, replay through a fresh
  `GuestMiddleInterface`). While `gdi.BUDGET` is unset, a middle run with a model transport is
  refused; `--transport scripted` runs it on the provisional task budget (labelled in config.json).

Review fixes (2026-12-08, after 1821a21): a carried flour, sugar or egg container lost all its
grains (grain sleep's (0, 0) contact flags saved at take, restored at the put after the carry had
woken them: they fell through the world, and every later pour was refused). `attach` now wakes the
grains in place first, and `prep.keep_awake` (the held container) keeps grain sleep off a carry.
`tip` stacks on a lump already in the pan instead of writing into it.

Checked on seed 1 so far (oracle; rooms .. tools in one run from reset, ingredients resumed from
that prefix): the door search, the four cards
(read through real pad contacts, put back with `moved` 0.0), `living_room_found`, `cards_read`,
`back_in_kitchen`, `recipe_stowed`; the tools stage moved knife, whisk, the four saucepans (all four
onto the stovetop row) and the tart pans to the counter; after the grain fix the ingredients stage
runs through (every pour moves a dose; `ingredients_out` latches at call 885, decision 1627, control
step 8444; prefix saved in `runs/gmo/s3`, digest f7da68112e42). Milestones latched: 6 of 30
(`living_room_found`, `cards_read`, `back_in_kitchen`, `recipe_stowed`, `tools_out`,
`ingredients_out`). The cut stage then stops at call 897: after cutting one butter, `cut butter_2`
is refused "it has to be out on a worktop" (`runs/gmo/run3.log`); not investigated yet. Rules seen working: room door open away from
the robot (-1.5 rad), pinch read, put(seat) for cards, put(stove) row, drawers.

Not done yet: the rest of the seed-1 trace (ingredients onward), `--verify` at 30/30, the budgets
(`gdi.BUDGET` is still None; the task's `max_steps` is still the provisional 75,000), the video
(`guest_dessert_middle_video.py`), the checkpoint bank for the middle trace.

Living-room driving (oracle only, not a rule): the base turns only at a station on the open floor
between the doorway and the table, then slides (holonomic base) along side lanes probed clear with
6 cm to spare; turning beside the table or the walls hits them. Planning probes put the base at the
exact pose (Newton steps): one linear step is wrong for a large turn.

## Continue

    cd ~/long-horizon/owb-wt-guest-middle
    MUJOCO_GL=egl PYTHONPATH=. ~/miniforge3/envs/robocasa/bin/python -m owb.scripts.guest_dessert_middle_oracle \
        --seed 1 --save-states runs/gmo/s1 --stop-after ingredients      # development, per stage
    # resume a stage from the saved prefix (exact replay):
    ...guest_dessert_middle_oracle --seed 1 --resume runs/gmo/s1 --start-stage ingredients --save-states runs/gmo/s2
    # next (after the grain fix): the cut stage from the saved ingredients prefix
    ...guest_dessert_middle_oracle --seed 1 --resume runs/gmo/s3 --start-stage cut --save-states runs/gmo/s4
    # final: one run from reset, then replay
    ...guest_dessert_middle_oracle --seed 1 --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1

Then: set `guest_dessert_interact.BUDGET` to 2x the trace (calls, decisions, control steps; wall =
calls x 24 s), `owb/bench/tasks.py` guest `max_steps` = the decision budget (keep 75,000 for native),
the core-v1 entry, drop the trace test's skip; adapt `lemon_tart_middle_video.py`.

Known risks ahead: wall time (planning probes are slow: about a minute per take-and-put in the
kitchen; cache stances or use one linear probe step near the counters' heading); the fridge holding
eight vessels and the 2 x 2 oven rack through the generic packer (fall back to the posed grids of
`guest_dessert_sensing_check.Bench.fridge_spots/oven_spots`, which are geometry, not homes); counter
room for eight vessels in the afternoon.
