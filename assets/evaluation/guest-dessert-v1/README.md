# Guest dessert reference traces (v1)

Skill-oracle runs of the guest dessert task (RoboCasa kitchen plus three rooms, PandaOmron,
30 milestones) from reset, in the fixed kitchen (`WORLD_SEED = 1`), built without the
offscreen renderer (`--no-offscreen`; seed 1 resets to `b1486f7ffa20`).

The seed-1 reference trace: 30/30 milestones, `success` true.

| directory | seed | milestones | success | skill calls | control steps | simulated s | segments |
|---|---|---|---|---|---|---|---|
| `skill-oracle-seed-1/` | 1 | 30/30 | true | 278 (skills 0-278, 295 rows with retries) | 211156 | 10558 | 10 |

Seed 1 draws: the living room behind `door_right`; orders seat_0 blueberry, seat_1 strawberry, seat_2 lemon, seat_3 strawberry;
knob order function, time, temperature.

**Recorded segment by segment.** Each segment after the first went on from an exact (version 3)
checkpoint of the state at the end of the previous segment's last kept row (or, for the second,
from a replay of the first segment's rows with the skills' own state grafted on), with the
code of its own commit; rows before a segment are fixed by their logged actions. A version 3
restore is bit-identical, so the trace is the same as one continuous run; the replay check
below runs all its actions from reset in one process. Spec, Phase 6 development log, item 27.

| segment | rows | skills | from control step | code | dirty | start |
|---|---|---|---|---|---|---|
| 1 | 0-85 | 0-84 | 0 | `02fa288` | false | reset |
| 2 | 86-101 | 85-98 | 54134 | `4152410` | true | replayed rows 0-85 from reset (from row 80 on, after the exact checkpoint runs/merge_check/ck/r080.pkl), the skills' state grafted from runs/trace/ck_R15/s085.pkl |
| 3 | 102-103 | 99-100 | 65020 | `efde2db` | false | exact checkpoint runs/seg/ck_G1/s099.pkl (the state at the end of row 101) |
| 4 | 104-122 | 101-119 | 66238 | `c52bf14` | false | exact checkpoint runs/seg/ck_G2/s101.pkl (the state at the end of row 103) |
| 5 | 123-154 | 120-145 | 78736 | `ef2763f` | false | exact checkpoint runs/seg/ck_G3/s120.pkl (the state at the end of row 122) |
| 6 | 155-181 | 146-172 | 109105 | `f33e661` | false | exact checkpoint runs/seg/ck_G6/s146.pkl (the state at the end of row 154) |
| 7 | 182-182 | 173-173 | 131181 | `042f3e1` | false | exact checkpoint runs/seg/ck_G8/s173.pkl (the state at the end of row 181) |
| 8 | 183-192 | 174-179 | 131889 | `c840db6` | false | exact checkpoint runs/seg/ck_G9/s174.pkl (the state at the end of row 182) |
| 9 | 193-278 | 180-262 | 141103 | `60db9a2` | false | exact checkpoint runs/seg/ck_G10/s180.pkl (the state at the end of row 192) |
| 10 | 279-294 | 263-278 | 203403 | `546f37a` | false | exact checkpoint runs/seg/ck_G11/s263.pkl (the state at the end of row 278) |

The first segment is run R15 (from reset). The second (G1) was recorded with the tree dirty;
its source hashes in the manifest are those of commit f8a28f8, which committed that code.
The segments are, in order, the runs R15, G1, G2, G3, G6, G8, G9, G10, G11 and G12 (`runs/seg/` and `runs/trace/` on vector).
It ran the whole sequence; skill 169 (`leftovers`) found nothing to put away and logged no row, so there are 278 skill calls for skills 0-278.

Milestones latched, and the control step each latched at (checked again by the replay):

| milestone | control step |
|---|---|
| `living_room_found` | 241 |
| `cards_read` | 2529 |
| `back_in_kitchen` | 3036 |
| `recipe_stowed` | 3949 |
| `ingredients_out` | 63744 |
| `tools_out` | 15883 |
| `butter_cut` | 63744 |
| `fruit_cut` | 63744 |
| `crusts_in_pans` | 63744 |
| `crusts_loaded` | 68639 |
| `crusts_baked` | 70024 |
| `knobs_zeroed` | 71158 |
| `crusts_out` | 75507 |
| `fillings_mixed` | 120817 |
| `fillings_cooking` | 121969 |
| `fillings_off_stove` | 123853 |
| `food_chilled` | 140261 |
| `ingredients_restored` | 140261 |
| `tools_washed` | 144102 |
| `tools_restored` | 148125 |
| `food_out` | 156070 |
| `tarts_filled` | 168451 |
| `tarts_loaded` | 175252 |
| `tarts_baked` | 176645 |
| `knobs_zeroed_again` | 177779 |
| `tarts_out` | 181847 |
| `saucepans_washed` | 200851 |
| `saucepans_restored` | 203363 |
| `living_room_returned` | 205095 |
| `tarts_served` | 211156 |

Skills that failed and were retried: 84 `cut(strawberry_2)`, 86 `cut(strawberry_0)`, 86 `cut(strawberry_0)`, 122 `put(blueberry_2)`, 125 `put(blueberry_4)`, 135 `add(strawberry_2:0)`, 135 `add(strawberry_2:0)`, 136 `add(strawberry_2:1)`, 144 `stir(saucepan_2)`, 149 `add(butter_3:0)`, 175 `put(saucepan_1)`, 176 `put(saucepan_2)`, 176 `put(saucepan_2)`, 177 `put(saucepan_3)`, 208 `tip(saucepan_2)`, 208 `tip(saucepan_2)`, 213 `put(tart_pan)`.

The directory holds:

- `manifest.json`: task, seed, homes, knob order, doors, guests, env kwargs, action dimension
  (12), control rate, initial state digest, the segments (first row and skill, control step,
  start, code commit, dirty flag and the sha256 of the source files involved; the top-level
  `code_commit` and `sources` are the last segment's);
- `actions.jsonl.gz`: one row per skill call (or retry): the skill and its arguments, the
  feedback, and every native 12-D action it sent (float64), with the milestones and the state
  digest (sha256 of time, qpos, qvel) after it;
- `summary.json`: the result, where it stopped, the exact control step and the state digest of
  every latch, the final digest, the actions hash, the orders read from the cards and the
  evaluator's fruit, door and seat scores;
- `verification.json`: the replay check, in one new process from reset: the logged native actions alone reach the same state digest after every row (295 rows, 211156 control steps), the same milestones after every skill, the same latch steps and the same digest at each latch (`verified`: true).
- `checkpoints.json`: the checkpoint bank index (K = 0-30: reset and the end of each skill in
  which a milestone latched, with its action count, control step and digest). The states
  (`states/kNN.pkl`, 48 MB) are git-ignored; rebuild them with
  `python -m owb.scripts.guest_dessert_checkpoints build assets/evaluation/guest-dessert-v1/skill-oracle-seed-1`
  and check them with `... check ... --milestones 0 1 ... 30`.

Re-check it (about four hours on one CPU core at some 14 control steps a second; 4 h 9 min on vector):

```
MUJOCO_GL=egl PYTHONPATH=. python -m owb.scripts.guest_dessert_skill_oracle --no-offscreen --verify assets/evaluation/guest-dessert-v1/skill-oracle-seed-1
```

Video: rendered from the replay only (the digest checked after every row), on vector at `runs/video/guest-dessert-seed-1-FINAL.mp4` (114 MB, 14,107 frames, 470 s at 30 fps, a frame every 15 control steps; three renders joined, spec Phase 6 log item 44), with `guest-dessert-seed-1-FINAL.json` beside it (milestones and their control steps). Not in git.

A replay is exact only against the same simulator build (MuJoCo, robosuite, RoboCasa) and the
recorded code: the source hashes in the manifest say which files have to match. The trace shows
that the stages it covers can be done and replayed; it is not evidence of planning or memory.
Target visibility is bypassed, as in the lemon tart's oracle.
