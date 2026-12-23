# Middle interface: design panel verdict (2026-12-07)

Judge report, kept as written. The decided defaults are in docs/middle-interface.md.

JUDGE REPORT: a middle-level robot interface (read-only; nothing in either repo was edited)

## 1. Spot-checks on vector (lt-align @ 8df4a5f, guest-dessert @ a2d604a)

**Confirmed**
- Redpine Patrol lists controls only if they are reachable (`wildlands_reference.py:1322-1325`).
  - `_reachable` is 3.2 m from the eye, with a raycast that stops 0.35 m short of the target (`:862-866`).
  - Only `none` and `drag` may repeat (`wildlands_model.py:53-55, 148-149`).
- `Targets.visible`: VIEW_RANGE is 3.2 m from the base centre, plus an `mj_ray` from any of the three cameras with a 0.08 m margin (`lemon_tart_skills.py:38, 211-229`).
  - IDs come from fixed key lists (items, halves, fixtures, knobs, drawers, cabinets), so they are stable and do not encode homes.
- `KnobOrder.free`, `free_down` and `trip` exist (`lemon_tart_lock.py:151, 156, 264`).
- `HOLD_VMAX = 0.5` and `HOLD_HOP = 0.8` (`lemon_tart_full.py:1509-1510`).
- The `do_put` leak is real: `put(x, fridge)` for anything but the egg raises "it does not belong in there" (`lemon_tart_skills.py:763`).
- `Bench.move` carries grains, pieces and the uncut second half along with the object (`lemon_tart_sensing_check.py:151-171`).
- The guest-dessert doc says: "driving the base straight into a closed door pushes it open". `DOOR_PEEK` is 0.05 rad (`guest_dessert_world.py:104`). The guest oracle stopped at 7/30.
- Base speed (the `/tmp/stance_probe/speed.log` file, 2 s from rest):
  - lateral 1.0 gives 0.63 m/s, so about 0.13 m per 0.2 s decision;
  - turn 1.0 gives 1.81 rad/s;
  - 0.25 is inside the deadband.
  - The designers' turn rates disagree (1.18, 1.33 and 1.81 rad/s). Use about 0.13 m and 0.25–0.35 rad per decision.
- Drawer stance tolerance with no dock (`/tmp/stance_probe/drawer.log`):
  - OK at ±0.10 m lateral, −0.20 to +0.08 m depth, and ±0.15 rad;
  - fails at ±0.20 m lateral ("only opened 0.000") and at +0.30 rad.
- Seed-1 reference trace, recounted:
  - 99 skills: open 20, close 20, take 12, put 12, turn 12, pour 4, add 4, press 4, slide 4, cut 2, stir 2, tip 2, read 1.
  - 57,918 control steps, of which 15,043 (26%) move the base.
  - Mean control steps per skill: open 489, close 551, take 535, put 808, pour 846, stir 1,666, tip 1,111, turn 435.

**Wrong or overstated**
- **Measurement says the skills oracle stops at 19/21.** That is stale. The verified traces in `assets/evaluation/lemon-tart-v1` reach 21/21 on seeds 1, 7 and 19. Only the Status section of `docs/lemon-tart-model-pilots.md` still says 19/21, and that section is itself out of date.
- **Measurement gives put as 1,917 steps on average.** The verified seed-1 trace gives 808.
- **Measurement and game-parity say a repeat stops "when the feedback changes", and call that the Redpine Patrol rule.** Redpine Patrol stops a repeat only on a milestone, episode end or the budget. The lemon tart's low-level runner also stops on `heard` (`lemon_tart_model.py:283`). That is a defensible choice, but it is not parity.
- **Game-parity says the posed checks show milestones latch from directly set states.** True, but `lemon_tart_sensing_check` runs the per-step update *without stepping physics*. Rule-set states that then go through real physics (grains settling, lumps, "hand away") have not been demonstrated. Measurement's Risk 3 is right.
- **Physics-honest's "3.2 m listing matches Redpine Patrol" is a units error.**
  - In Redpine Patrol, 3.2 m is about 4.4 walking decisions.
  - For the robot, 3.2 m is about 25 decisions, and it covers most of the 5.5 m kitchen.
  - A reach-scaled radius (game-parity 0.6 m stance, measurement 0.9 m to the target) is the parity-correct number.

## 2. Ranking

| Criterion | game-parity A (kinematic) | measurement L1b (rules) | physics-honest A (docked) | docked variants (gp-B, ms-L1a) |
|---|---|---|---|---|
| 1. Comparability with the worlds | high | high | low (5–90 s per interaction, two-id tool use) | low |
| 2. Memory-probe validity | good | best (door bumper, `first_*_requested`, unified refusal, WM-GD1 delay note) | good (found the `belong` leak) | good, plus execution noise in `wrong_opens`, fruit `over` and doors |
| 3. Finishable within a sane budget | high | high | medium; guest blocked by the 7/30 oracle | medium/low |
| 4. Cost and risk | ~1.0–2.3k lines, one unproven spike | same | ~1.5k lines plus splitting bundled destination-aware grasps | ~1.5–2k lines plus debugging |

Overall: **measurement L1b ≈ game-parity A > physics-honest A > strict-stance B.**

## 3. Recommendation: "middle_rules" (rule-resolved interactions, model-driven base)

This combines game-parity A and measurement L1b, adds measurement's probe safeguards and physics-honest's leak fix, and is labelled `information_condition: assisted_interactions`.

**Action** `{base, command, target, option, repeat, memory}`
- `base` = [forward, left, turn] in [−1, 1], held for one 0.2 s decision (4 control steps).
  - It goes through `lemon_tart_model.Control` with the yaw-sign fix.
  - It is ignored when an interaction command is given.
  - The holding cap of 0.5 is optional; kinematic carry does not need it.
- `command`, 12 of them: none, open, close, take, put, pour, cut, stir, tip, press, turn, slide.
  - goto, move, rotate and pass are removed.
  - `add` becomes put(half → vessel).
  - `read` is dropped: the card text shows while the card is held. `recipe_stowed` already only needs `card_left` plus card home and shut (`lemon_tart_flow.py:701`).
- One `target` (0–511, the same `Targets` IDs). Two-object actions become hold-then-act, as in Rivetcliff Freight pick→mount:
  - take(X) puts X in the hand;
  - put(Y), pour(Y) and tip(Y) act with what is held;
  - cut needs the knife held, stir needs the whisk held.
- `option` 0–3: turn up/down, slide out/in.
- `repeat` 1–30, for `none` only. It stops on a milestone latch, episode end, the budget, or a bump, so listing changes do not stop it.

**Automation boundary**
- **Model:** all travel and heading, which target to act on and when, which container or worktop zone to use, door choice, and all ordering.
- **Automated:**
  - the arm tuck and carry pose while driving (`nav_carry_pose`, `guest_dessert_nav.py:564`);
  - the slot inside the chosen destination (`free_spot`, `rack_spot`, `cabinet_floor_spot`, `fit_in_box`, fridge, stove and oven slots, placemat centre);
  - a NavMap bumper (`free_at`, `:262`) that zeroes base commands that would collide. Room-door panels count as obstacles at their current angle, so doors move only by `open`/`close`.

**Reach and listing** (two tiers, as in Rivetcliff Freight)
- `within_reach`: base centre to target point ≤ 0.9 m (room-door handles 1.0 m), bearing within ±60°, and the camera ray clear.
  - This is about 0.3–0.5 m of slack over the FullChef stance gaps (0.35–0.65 m), roughly equal in decisions to Redpine Patrol' 3.2 m.
- `in_view`: the existing 3.2 m camera-ray set, as `id: kind`. This is a default-on open decision (see 5).
- Closed containers hide their contents.
- Reach is re-checked when the command runs.
- Any target that is not visible, is far, or is unknown gets the same refusal: "out of reach or blocked from here".

**Resolution**
- Rule checks run first: reach, open, hand state, `OvenLock`, and `KnobOrder.free` / `free_down` (else `trip()`, the same path and text as the skill).
- The state change is applied kinematically, reusing `Bench.move` / `place` / `_door` / `pour` (`POUR_SHARE`) / `stand_whisk_in` / `lump_into_pan` / `press_button` / `knob` / `prep._set_cut`.
- Held objects are attached to the gripper site together with their contents, with fixture contacts turned off.
- After `put`, the gripper retracts more than 0.25 m.
- Settle time while physics runs (still one decision each): turn 0.6 s, press 0.4 s, tip 1.5 s, pour 2.0 s, everything else 1.0 s, refusal 0.2 s.

**Feedback and leaks**
- Neutral categories only: shut away, already open/closed, hand full/empty, nothing pours that way, oven door locked, no room there, "<verb>: done".
- Remove the `belong` refusal: any item may go into any open storage it fits in.
- Slot choice never prefers the home.
- `describe()` stays an allowlist.
- Evaluator-only diagnostics: `first_home_approached`, `first_requested_home`, `first_door_requested`, and `door_moves.cause` (interaction or contact).
- WM-GD1 needs its delay re-measured per rung, because the delay now passes the 6-record window.

**Estimated calls and time**

| Task | Interactions | Calls | Simulated time | Budget (2× oracle) |
|---|---|---|---|---|
| Lemon tart | ~142–145 | ~300 (240–400) | ~250–500 s (~5–10k control steps) | 600 calls; raise the 200 default |
| Guest dessert | — | ~700–850 (600–1,000) | ~1,000 s (~20k steps) | ~1,400 calls |

These are estimates; the oracle in step 5 below replaces them.

**Steps and size** (new files only, about 2,000 lines in all)
1. **Spike (1 day), and gate everything on it.** With physics running: carry the flour bag with its grains 1 m, pour one dose and check the `crust_mixed` grain counts; stir to a lump; tip into the pan; knob, oven-door and rack states latch.
2. `owb/bench/baselines/lemon_tart_interact.py` (~900 lines): GUIDE, schema and decode, `MiddleTargets(Targets)`, `BaseDriver` (Control, carry pose, bumper), `Carry`, `RuleResolver`.
3. `--interface middle` in `owb/scripts/lemon_tart_model.py` (~80 lines).
4. A guest-dessert subclass (~300 lines): doors, seats, punnets that give one piece per take, `NavTargetsMixin` visibility through walls, diagnostics.
5. An oracle (~300 lines): `full_sequence` expanded into take/put, plus a base driver that uses NavMap `plan` / `nav_follow` through the same `base` primitive, with replay-verified traces. This replaces the estimates.
6. Tests (~300 lines): allowlist, unified refusal, no home-based refusal, knob parity, repeat rules.

## 4. Alternatives worth keeping

**Alt 1: "middle_docked", the physical cross-check**
- The same schema, reach gate and probe rules. Interactions run the FullChef arm routines under a docking gate:
  - the first `base_goto` may be at most 0.5 m and 45° away, otherwise the command is refused;
  - later `base_goto` calls must stay within 0.8 m of the dock, otherwise an internal error flags a routine that still needs splitting.
- take stops at the carry pose; put, pour, tip and stir start with the item already held. The splits needed are `lift_from_drawer`, `take_from_cabinet`, `fridge_take`, `grab_from_counter`, `pan_off_tray`, `_pour_held`, and the stir and tip picks.
- Cost: about 300–380 control steps per interaction (15–19 s).
- Lemon tart about 300 calls and about 60k steps (about 50–55 min wall time). Guest dessert about 800 calls and 140–160k steps, blocked until the guest oracle passes 7/30.
- Size: about 1.5k lines plus debugging.
- Main risk: grasps today depend on the destination (45° for a drawer, 30° for a cabinet), and the new start contexts have never been tuned.
- Value: L1a − L1b measures what manipulation failure costs.

**Alt 2: strict stance, held tools (physics-honest B)**
- No dock. A per-routine window, for example drawer ±0.08 m / ±0.12 rad, counter items and knobs ±0.15 m / ±0.25 rad.
- Lemon tart about 490 calls (420–650); guest dessert 1,300–1,500.
- Needs a stance-tolerance map over every routine × seeds 0–7 (~150-line script) before it is fair. The oven tray, dishwasher rack, cabinet and fridge sweeps are not yet measured.
- Keep it as a later, harder rung, not a first build.

## 5. Open decisions for the user
1. Should `in_view` be on by default (as in Rivetcliff Freight, easier driving) or a diagnostic only (as in Redpine Patrol, more navigation memory)?
2. Room doors: interaction only, with a bumper (recommended, cleaner `first_door_correct`), or physical base pushes as the guest doc allows?
3. Drop `read` (text shows while the card is held), or keep it as a 13th command?
4. Should a repeat stop on Senses feedback, as the lemon tart's low level does, or only on latch, end and budget, as Redpine Patrol does?
5. Budgets: 600 calls for the lemon tart and 1,400 for the guest dessert (2× the oracle), plus a common simulated-time cap?
6. Build Alt 1 now as a cross-check, or after the guest oracle is fixed?
7. Fix the stale Status section in `docs/lemon-tart-model-pilots.md`, which still says 19/21?

Evidence files on vector (outside the repos): `/tmp/stance_probe/{probe.py,speed.py,drawer.log,knob.log,knife.log,speed.log}` and `/tmp/claude_midprobe/probe{1..4}.py`. The reference traces are in `~/long-horizon/owb-wt-lt-align/assets/evaluation/lemon-tart-v1/`.