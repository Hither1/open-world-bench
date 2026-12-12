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

## Status (2026-12-11: four seeds recorded and verified, 30/30; budgets from all four; checkpoint bank)

Built (branch `yirantao/guest-middle`):
- `owb/bench/baselines/guest_dessert_interact.py`: `GuestMiddleInterface(MiddleInterface)` and its
  targets (`GuestTargetsFull`'s ids plus "counter"), the generalisations above. The lemon module gained
  only construction hooks (`_helpers`, `_make_targets`, `_make_diagnostics`) and a `gripper`
  attribute (default "open"); the lemon tart's behaviour is unchanged (seed-1 middle trace re-verified
  after that change; nothing in the lemon module changed since).
- `GuestDessertConfig(interface="middle")` is the default; `interface="native"` keeps the 12-D
  control and its 105,578-decision budget (`NATIVE_MAX_STEPS`, `tasks.GUEST_DESSERT_NATIVE_BUDGET`: 2x the
  verified seed-1 skill oracle's 52,789 decisions of 4 control steps; 75,000 before 2026-12-12).
- `owb/scripts/guest_dessert_middle_oracle.py`: `GuestOracle(lemon Oracle)`, stages `rooms` ...
  `serve`, `--trace/--verify/--save-states/--resume/--start-stage/--stop-after`.
- Model runner `owb/scripts/guest_dessert_model.py --interface middle` (default) runs on the budgets
  below with every transport (the scripted-only refusal is gone; the budgets are enforced).
- `owb/scripts/guest_dessert_middle_video.py`: replay of the recorded actions only, in a fresh env,
  digest checked after every call.
- Checkpoint starts from the middle traces (below): `owb/scripts/guest_dessert_middle_checkpoints.py`
  (the shared `owb/scripts/middle_checkpoints.py`) and `GuestDessertConfig(checkpoint_bank=...,
  start_milestones=K)` behind `owb.make_env`.

**Reference traces** (`assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-S/`), one continuous
run from reset each, all four recorded by the same oracle (527477a) and verified at c2ea536:

| seed | living room | calls | decisions | base / interactions | control steps | simulated s | milestones | verify (fresh process) |
|---|---|---|---|---|---|---|---|---|
| 1 | `door_right` | 2914 | 5460 | 5061 / 399 | 28,509 | 1426.0 | 30/30, success | verified, final digest 1c2b620c, 2890 s |
| 7 | `door_front` | 2951 | 5601 | 5215 / 386 | 28,865 | 1443.8 | 30/30, success | verified, final digest b879c41f, 2833 s |
| 19 | `door_left` | 3169 | 5900 | 5495 / 405 | 30,365 | 1518.8 | 30/30, success | verified, final digest 00ef5eaa, 2752 s |
| 23 | `door_left` | 3047 | 5752 | 5344 / 408 | 29,821 | 1491.6 | 30/30, success | verified, final digest 4912cda2, 2978 s |

`--verify` replays `actions.jsonl.gz` from reset through `owb.make_env` in a fresh process and checks
every call's digest, decisions, control steps and milestones, every latch's call, decision, control
step and digest (30 latches each), and the final digest; every `verification.json` records
`common_max_steps` 11,800 (the shipped budget), `verify_code_commit` c2ea536, `verify_code_dirty`
false, and 0 base decisions off 0.2 s. All four: 0 refusals; bumper stops 0, 1, 1, 3; max repeat 25-27;
0 unstable steps; wall 2909-3287 s to record (four at once on a shared machine). Evaluator: success;
fruit `exact_total` true on every seed (seed 1 lemon 1, strawberry 4, blueberry 5; seed 7 1, 2, 5;
seed 19 1, 6, 0; seed 23 0, 6, 5 = the need); `exact_at_first_use` false wherever blueberries are
needed, only because the oracle fetches them one at a time (`staged` blueberry false, `refetches`
blueberry 4), true on seed 19 (no blueberry tart); seat binding 4/4 correct, all first placements, no
moves; door return: first door the living room's, 0 wrong opens; `fillings_match_orders` true;
restore opens 3, 0 wrong.

Stage costs (calls; seeds 1 / 7 / 19 / 23): rooms 149 / 167 / 190 / 187, recipe 15 / 18 / 24 / 28, tools
258 / 239 / 259 / 242, ingredients 473 / 469 / 458 / 502, cut 19 / 36 / 22 / 21, crusts 419 / 425 / 433 /
402, bake_crusts 184 / 183 / 184 / 184, fillings 310 / 242 / 361 / 379, off_stove 26 / 26 / 111 / 26,
before_break 273 / 294 / 319 / 273, afternoon_out 115 / 135 / 123 / 124, fill_tarts 22 each, bake_tarts
183 / 184 / 183 / 183, saucepans 177 / 198 / 178 / 177, serve 291 / 313 / 302 / 297.

Video: `videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4` (the re-recorded seed-1 trace;
replay of the recorded actions only, digest checked after every call; a frame every 10 control steps
at 20 fps, 10x) (2910 frames, 145.5 s, 18.6 MB; 2914 calls checked; re-rendered 2026-12-11).

What seeds 19 and 23 needed (2026-12-11; both oracle, no interface rule changed):
- *Replay divergence (seed 19).* The first seed-19 run failed in `serve`, and its action log did not
  replay: `--verify` diverged at call 1955 (a base decision in `off_stove`), while the oracle resumed
  from the same prefix reproduced the recording exactly. A diff of the full state (MjData, model,
  the Python state of env and interface; `lemon_tart_state`'s walk) between the end of one call and
  the start of the next found the cause: `put_slot`, the interface's planning aid, tries the put and
  then re-pins the load at the hand's carry pose with its velocity zeroed, which is not where the last
  decision left it. Inside a probe that is put back; the lemon oracle also calls it outside one (after
  `go` in `put_counter`, and as `approach`'s test), and when no slot was found there and a base
  decision followed, the recording went on from a state no replay sees. The guest oracle now calls
  `put_slot` with the state put back exactly (`GuestOracle._put_slot_and_back`); after the fix the
  same diff finds no state change between calls. Seeds 1 and 7 had verified because there every such
  call was followed by the put itself, which sets the load down anyway. The interface is
  unchanged (no agent command reaches `put_slot`).
- *Serving through `door_left`* (seeds 19 and 23, the first seeds whose living room is behind the
  left door): the turn to the far seat's heading was not clear at the turning station, so
  `turn_safely` turned 0.3 m nearer the doorway, and the slide from there into the side lane met the
  open door's panel (the slide is not a straight line, the base being faster sideways, so a straight
  line probed clear did not help). `around_table` now slides back to the station after the turn when
  the turn happened elsewhere. This changes seeds 1 and 7 too (from the rooms stage on), so they were
  recorded again with the same oracle: all four traces come from one oracle.
- `--resume` after `fillings` lost the leftover halves (they were kept on the oracle object); they are
  computed now.

**Budgets** (`guest_dessert_interact.BUDGET`, twice the largest of the four seeds per count, as the
lemon tart's; seed 19 is the largest in all three): 6338 calls, 11,800 decisions (= the task's
`max_steps`, `owb/bench/tasks.py` `GUEST_DESSERT_BUDGET`, core-v1), 60,730 control steps, wall
152,112 s (24 s a call, a safety cap that does not bind before the calls). Before: 5900 / 11,194 /
57,698 / 141,600 from seeds 1 and 7 of 2026-12-10. The four manifests were written under that earlier
budget (`budget_at_recording`); their `budget` field holds the shipped one (`budget_note`). The trace
test checks each verification is of the committed action log (sha256), its checked counts equal the
summary's, `common_max_steps` equals the budget and the budget is twice the largest.

Living-room driving (oracle only, not a rule): the base turns only at a station on the open floor
between the doorway and the table, then slides (holonomic base) along side lanes probed clear with
6 cm to spare; turning beside the table or the walls hits them. Planning probes put the base at the
exact pose (Newton steps): one linear step is wrong for a large turn.

### Checkpoint starts

The verified traces are also checkpoint banks, as the lemon tart's middle traces
([middle-interface.md](middle-interface.md#checkpoint-starts)), through the same code:
`owb/scripts/middle_checkpoints.py` (index/build/check, the task read from each trace's manifest;
`lemon_tart_middle_checkpoints` and `guest_dessert_middle_checkpoints` are its two entries) and
`owb/tasks/lemon_tart_state.py` (the exact snapshot; it walks the bench env, which for the guest is
a `LemonTartBenchEnv` subclass, so nothing guest-specific was needed). Checkpoint K is the end of the
call in which the K-th milestone latched (K = 0..30; two pairs latch in one call:
`fillings_cooking` with `fillings_mixed`, `ingredients_restored` with `food_chilled`).
`checkpoints.json` (committed) also records `has_offscreen_renderer: false`, the trace's construction,
which `GuestDessertBenchEnv._bank_offscreen` reads (the guest's reset state depends on it).
`states/kNN.pkl` are git-ignored (about 3.1 MB each, 30 per seed).

    GuestDessertConfig(checkpoint_bank="assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1",
                       start_milestones=20)

Reset checks the initial digest, restores the saved state (or replays the calls with
`checkpoint_replay=True` or without `states/`, the camera off) and checks the digest at the
checkpoint; `info["native"]["checkpoint"]` says how (`restored_by`). The middle interface's counters
continue from the trace's, and so does the decision count the tracker's delays are in (a middle start
does not restart it at 0, unlike a skill-oracle bank start); the episode's steps and simulated seconds
start at 0.

Measured on vector (2026-12-11, shared machine, several runs at once):
- `build` replayed each trace once through `make_env`, checked every call, saved 30 states
  (3.0-3.2 MB each, about 93 MB a seed) and matched the trace to its final digest: seed 1 3086 s,
  7 2974 s, 19 3015 s, 23 3302 s (four at once).
- `check --calls 2` at every K = 1..30 of every seed (120 starts): each restored by state, digest and
  milestones equal to the bank's, and the next two calls as the trace. Start through `make_env`
  (build, reset, restore, first observation): 4.1-8.3 s, median 5.0 s (the first start in a
  process about 7.5 s, then about 5 s, at any K).
- Restore and go on to the end of the trace, every call's digest and milestones equal to the
  uninterrupted run's, 30/30: seed 1 from K = 10 (1487 calls) and K = 22 (652), seed 7 from K = 13
  (1414) and K = 25 (595), seed 19 from K = 10 (1689) and K = 22 (664), seed 23 from K = 13 (1481)
  and K = 25 (558).
- The slow start (`checkpoint_replay=True`, the calls replayed through the middle interface with the
  camera off): seed 1 K = 5 (422 calls) 336 s, about 0.8 s a call, so a late K takes about 40 minutes.
- One fix to the shared snapshot: the vessel-geometry caches are keyed by the MjModel's `id()`,
  which is only good in the process that took the snapshot; restore re-keys them
  (`lemon_tart_state.MODEL_KEYED`). Without it seed 23 K = 9 (the bowl in the hand at
  `crusts_in_pans`, its contacts off) rebuilt the cache from a held vessel and failed; the other
  starts had matched only because the id happened to coincide.
- Tests: `tests/test_guest_dessert_middle_checkpoints.py` (the committed index is the trace's for
  each seed; one module for both tasks; a snapshot taken at K = 2 and restored through `make_env`, by
  state and by replay, goes on 40 calls as the trace, with the trace's decision count; a bank refuses
  another seed and needs its index; saved-state starts at seed 1 K = 20, seed 7 K = 27 and seed 23
  K = 9 match 20 calls, start under 60 s; the last skip without built states).

Open: model pilots on the middle interface (none run in this phase); the lemon module's own
`put_slot` has the same planning-aid side effect (its traces verify; its oracle is not changed here).

## Continue

    cd ~/long-horizon/owb-wt-guest-middle
    # verify a trace (fresh process; writes verification.json)
    MUJOCO_GL=egl PYTHONPATH=. ~/miniforge3/envs/robocasa/bin/python -m owb.scripts.guest_dessert_middle_oracle \
        --verify assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1
    # record another seed (from reset; verifies at the end; --no-verify, then --verify in a fresh process)
    ...guest_dessert_middle_oracle --seed 31 --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-31
    # development: save the action prefix per stage, resume a stage from it (exact replay)
    ...guest_dessert_middle_oracle --seed 1 --save-states runs/gmo/s1 --stop-after ingredients
    ...guest_dessert_middle_oracle --seed 1 --resume runs/gmo/s1 --start-stage cut --save-states runs/gmo/s2
    # the checkpoint bank: index (committed), build the states (git-ignored), check starts
    ...guest_dessert_middle_checkpoints index assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-*
    ...guest_dessert_middle_checkpoints build assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1
    ...guest_dessert_middle_checkpoints check assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1 \
        --milestones 10 22 [--calls N] [--replay]
    # the video (replay only, digest per call)
    ...guest_dessert_middle_video --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1 \
        --out videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4 --every 10 --fps 20

A new seed with a larger count than 3169 calls / 5900 decisions / 30,365 control steps raises
`BUDGET` (2x the largest) and the task's `max_steps` with it (the trace test checks this); then
re-verify every trace so its `verification.json` records the shipped `max_steps`.

Debugging aids used here: replay a prefix once and save an exact snapshot of the oracle (env and
interface through `lemon_tart_state`, plus the oracle's own fields), then load it into a fresh oracle
in seconds per experiment; and diff that full state between the end of one call and the start of the
next to find a planner's side effects (both were scratch scripts under `runs/`).
