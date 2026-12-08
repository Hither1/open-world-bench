# Lemon tart reference traces (v1)

Full-length skill-oracle runs of the lemon tart task (RoboCasa kitchen, PandaOmron,
21 milestones) from reset, in the fixed kitchen (`WORLD_SEED = 1`; the run seed draws the
homes, where each item lies in its home, the hidden knob order and the start pose).

| directory | seed | milestones | control steps | recorded at |
|---|---|---|---|---|
| `skill-oracle-seed-7/` | 7 (core) | 21/21 | 58377 | 44541d8 |
| `skill-oracle-seed-1/` | 1 | 21/21 | 57918 | 62b707c |
| `skill-oracle-seed-19/` | 19 (core) | 21/21 | 61214 | 21b535a |
| `skill-oracle-seed-23/` | 23 (core) | 21/21 | 63165 | 11c0a5c |

Each directory holds:

- `manifest.json`: task, seed, homes, knob order, env kwargs, action dimension (12), control
  rate, initial state digest, code commit and the sha256 of the source files involved;
- `actions.jsonl.gz`: one row per skill call (or retry): the skill and its arguments, the
  feedback, and every native 12-D action it sent, with the milestones and the state digest
  (sha256 of time, qpos, qvel) after it;
- `summary.json`: the result, the final digest and the actions hash;
- `verification.json`: the replay check: the logged native actions alone, from reset, reach
  the same state digest after every row and the same milestones;
- `checkpoints.json`: the checkpoint-start index (state after K milestones, by replay;
  `python -m owb.scripts.lemon_tart_checkpoints index DIR`, see
  [mobile-manipulation-tasks.md](../../../docs/mobile-manipulation-tasks.md#checkpoint-starts)).

Re-check one (about 50 minutes on one CPU core):

```
MUJOCO_GL=egl python -m owb.scripts.lemon_tart_skill_oracle --no-offscreen --verify assets/evaluation/lemon-tart-v1/skill-oracle-seed-7
```

A replay is exact only against the same simulator build (MuJoCo, robosuite, RoboCasa) and the
recorded code: the source hashes in the manifest say which files have to match. These traces
show that the task can be done and is replayable; they are not evidence of planning or memory.
