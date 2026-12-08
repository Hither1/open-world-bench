# Guest dessert reference traces (v1)

Skill-oracle runs of the guest dessert task (RoboCasa kitchen plus three rooms, PandaOmron,
30 milestones) from reset, in the fixed kitchen (`WORLD_SEED = 1`).

**Not yet a full reference trace.** Spec plan row 6 asks for 30/30 milestones and `success`. The
trace here is the longest continuous run from reset so far, recorded with `--trace` and checked
by replay. It shows how far the oracle gets, and that its native actions alone reproduce it.

| directory | seed | milestones | success | skill calls | control steps | simulated s | recorded at |
|---|---|---|---|---|---|---|---|
| `skill-oracle-seed-1/` | 1 | 5/30 | false | 87 (skills 0-86, 92 rows with retries) | 56747 | 2838 | `02fa288` (clean tree: `code_dirty` false) |

Seed 1 draws: the living room behind `door_right`; orders seat_0 blueberry, seat_1 strawberry, seat_2 lemon, seat_3 strawberry;
knob order function, time, temperature.

The run (R15 on vector) took 65 min of wall time. It stopped at skill 86, `cut(strawberry_0)`, which still failed after 4 retries: "Failed: the knife is not on the counter: it is at [ 3.65  -0.661  0.011]".

Milestones latched, and the control step each latched at (checked again by the replay):

| milestone | control step |
|---|---|
| `living_room_found` | 241 |
| `cards_read` | 2529 |
| `back_in_kitchen` | 3036 |
| `recipe_stowed` | 3949 |
| `tools_out` | 15883 |

Skills that failed and were retried: 84 `cut(strawberry_2)`, 86 `cut(strawberry_0)`, 86 `cut(strawberry_0)`, 86 `cut(strawberry_0)`, 86 `cut(strawberry_0)`, 86 `cut(strawberry_0)`.

The directory holds:

- `manifest.json`: task, seed, homes, knob order, doors, guests, env kwargs, action dimension
  (12), control rate, initial state digest, code commit and the sha256 of the source files
  involved;
- `actions.jsonl.gz`: one row per skill call (or retry): the skill and its arguments, the
  feedback, and every native 12-D action it sent (float64), with the milestones and the state
  digest (sha256 of time, qpos, qvel) after it;
- `summary.json`: the result, where it stopped, the exact control step and the state digest of
  every latch, the final digest, the actions hash, the orders read from the cards and the
  evaluator's fruit, door and seat scores;
- `verification.json`: the replay check. The logged native actions alone, from reset in a new
  environment, reach the same state digest after every row (92 rows,
  56747 control steps), the same milestones after every skill, the same
  latch steps and the same digest at each latch (`verified`: true).

Re-check it (about an hour on one CPU core):

```
MUJOCO_GL=egl PYTHONPATH=. python -m owb.scripts.guest_dessert_skill_oracle --no-offscreen --verify assets/evaluation/guest-dessert-v1/skill-oracle-seed-1
```

Video: rendered from the replay only (`owb/scripts/guest_dessert_trace_video.py`, two robot
cameras, a frame every 15 control steps at 30 fps), with the state digest checked after every
row. At over 20 MB it is not in git: on vector at `runs/video/guest-dessert-seed-1-R15.mp4`.

A replay is exact only against the same simulator build (MuJoCo, robosuite, RoboCasa) and the
recorded code: the source hashes in the manifest say which files have to match. The trace shows
that the stages it covers can be done and replayed; it is not evidence of planning or memory.
Target visibility is bypassed, as in the lemon tart's oracle.
