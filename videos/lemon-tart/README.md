# Lemon tart (mobile manipulation)

The current task is [mobile-manipulation-tasks.md](../../docs/mobile-manipulation-tasks.md).

- [oracle/](oracle/): the current task done in full, 21/21 milestones, `success` true, on seeds
  [7](oracle/lemon-tart-oracle-seed-7.mp4) (8:10), [1](oracle/lemon-tart-oracle-seed-1.mp4) (8:06) and
  [19](oracle/lemon-tart-oracle-seed-19.mp4) (8:33), at 6x, 960x540, MuJoCo's own renderer with a
  following camera. Each is a replay of the recorded native actions of the verified skill-oracle
  trace in [assets/evaluation/lemon-tart-v1/](../../assets/evaluation/lemon-tart-v1/README.md); the
  state digest was checked after every skill and the final digest matches the trace. The `.json`
  beside each video gives the video time of every milestone and skill, and the trace's code commit.
  Rendered by `owb/scripts/lemon_tart_render_trace.py`. These show that the task can be done by
  the scripted controllers; they are not evidence of planning or memory.

- **Superseded** by the oracle videos above: [lemon-tart-full.mp4](lemon-tart-full.mp4) is one continuous run of that procedure from `reset`, at 6x, 7 minutes 41 seconds, MuJoCo's own renderer. Log: [lemon-tart-full.json](lemon-tart-full.json), 20/21 milestones, `success` false.
- [middle/lemon-tart-middle-seed-1.mp4](middle/lemon-tart-middle-seed-1.mp4) is the middle
  interface (the default), seed 1, 21/21 milestones: the middle oracle's verified trace
  ([assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1](../../assets/evaluation/lemon-tart-middle-v1/README.md))
  rendered by replay with the state digest checked after every call. 960x540, 3x simulated
  time, 2 minutes 27 seconds, MuJoCo's own renderer. The base moves by the recorded
  decisions; interactions are applied by rule, so held things move with the tucked hand and
  the arm does not reach. Milestone times (control step, simulated and video seconds):
  [middle/lemon-tart-middle-seed-1.json](middle/lemon-tart-middle-seed-1.json).

- [lemon-tart-full.mp4](lemon-tart-full.mp4) is one continuous run of that procedure from `reset`, at 6x, 7 minutes 41 seconds, MuJoCo's own renderer. Log: [lemon-tart-full.json](lemon-tart-full.json), 20/21 milestones, `success` false.
  From 0:00 to about 6:07 are the first 19 milestones, through `ingredients_restored` at step 44087.
  From 6:07 to 6:41 the tools go into the dishwasher. `tools_washed` latches at step 48075, but the rack placement in this stretch was changed after the recording.
  After 6:41 the run fails: the whisk does not come off the rack, and the last caption says the run stopped. Do not treat that stretch as a result.

- [lemon-tart-reference.mp4](lemon-tart-reference.mp4) is an **older version**.
  The PandaOmron finishes the previous nine milestones with its own 12-dimensional
  actions: seed 1, 22402 control steps, shown at 4x. Summary:
  [lemon-tart-reference.json](lemon-tart-reference.json). It needs `--horizon 24000`;
  the default 20000-step limit cuts it off at 7/9. On-screen captions in this file
  are Chinese and describe those old milestones. Rendered with MuJoCo's native
  offscreen renderer: RoboCasa has no Cycles exporter.
- [State walkthrough](lemon-tart-state-walkthrough.mp4): poses written directly into
  the simulator for the same old milestones. Not robot actions. Captions are Chinese.
- [lemon-tart-mix.mp4](lemon-tart-mix.mp4): bowl, flour, and a sugar cube. The flour
  bag is one rigid body and nothing pours out. Seed 1, 4857 steps.
- [lemon-tart-mix-usable.mp4](lemon-tart-mix-usable.mp4), plus
  [flour](lemon-tart-usable-flour-pour.mp4), [sugar](lemon-tart-usable-sugar-pour.mp4),
  and [egg](lemon-tart-usable-egg-pour.mp4): grains pour. The same usable run
  also cuts the butter and the lemon. Captions are Chinese.
- [lemon-tart-oven-lock.mp4](lemon-tart-oven-lock.mp4) and
  [lemon-tart-oven-knobs.mp4](lemon-tart-oven-knobs.mp4): optional door lock and
  knob order. Captions are Chinese.
- [lemon-tart-tart-pan.png](lemon-tart-tart-pan.png): the metal tart pan used when
  `usable_ingredients=True`. The default task and the old reference video still use a plate.

