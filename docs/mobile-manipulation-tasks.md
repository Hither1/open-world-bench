# Mobile manipulation: lemon tart and the guest dessert

Two tasks. Difficulty lines up with Minecraft: the lemon tart with Mine Diamond (one kitchen procedure), the guest dessert with the Ender Dragon (the same skill later, in another room, after a rule change). This is not the old 12-milestone and 24-milestone binding list.

The simulator is a RoboCasa365 kitchen and a PandaOmron, not RoboCasa's own 365 tasks. Layout 001, style 001. Layout 001 has no wall oven. Baking uses the countertop toaster oven, and the stove is for the curd. Style 001's `ToasterOven003` has temperature and time only, so the environment uses `ToasterOven055`, which also has a function knob.

## Rules shared by both tasks

Ingredients start in the kitchen. The robot does not place them there. Butter, egg, and lemon start in the fridge. Flour and sugar each start in a drawer or an overhead cabinet, resampled every episode. Ingredients never start in the dishwasher.

Tools are a mixing bowl, a hand whisk (not the stand mixer), a saucepan, a tart pan, and a knife. There is no baking sheet. The tart pan starts in the dishwasher. Exactly one of the bowl, whisk, and saucepan also starts in the dishwasher. The other two start in different drawers or overhead cabinets. The knife starts in another drawer or overhead cabinet. The knife and knife block that RoboCasa puts on the counter are removed.

Anything that would have started in a drawer may instead start in an overhead cabinet: flour, sugar, the recipe card, the knife, and the two tools that are not in the dishwasher. Fridge items stay in the fridge. Dishwasher items stay in the dishwasher.

At the end, ingredient containers that were not mixed into the food go back to their original fridge, drawer, or overhead cabinet, and that door is closed. Every tool goes into the dishwasher, then back to the place it started. Where a tool started is not part of the memory score.

Spatial memory is the ingredient locations: after they have been taken out and the doors closed, and after the sauce and both bakes, the first door opened on the way back should be the original one. Procedural memory is the toaster oven. The door has to be unlocked, and the function, temperature, and time knobs turn up only in an order drawn for that episode, and turn back down only in the reverse order. Nothing gives the order: the recipe card says only that there is one, to be found by trying, that a wrong turn sets all three knobs back, and that they come down in reverse. A wrong turn (twisting a knob, held in the fingers, against its stop) does not move that knob and sets all three back to the start of the step: off on the way up, on on the way down. The step decides, not the direction of the twist, so a wrong turn never finishes a step; the step changes only when all three are off or all three are on. One push is one wrong turn, however long it lasts: the next counts only after the fingers have let go of every knob for a second. The first turn-up is exploration. Turning down after the first bake, and up and down again for the second bake (the tart after the sauce has been poured on), are scored on getting them right first time: the procedural family of [memory-dimensions.md](memory-dimensions.md), where a wrong step trips and resets the machine. Rereading the card does not help with the order.

A failed grasp or a door that will not open is scored separately from a wrong location or a wrong knob. The transparent-cabinet and spoken-inventory controls are not built. The first version does not aim for a one-hour episode. The lemon-tart pilot horizon is 20000 steps at 20 Hz, about 17 minutes of simulated time. A one-hour episode has to come from walking and real manipulation, not from waiting for the oven.

## Task 1: lemon tart

`LemonTartTracker` in `owb/tasks/lemon_tart.py` scores the 21 milestones below. The kitchen, `LemonTart` in `owb/tasks/lemon_tart_env.py`, senses the state the tracker reads (see [What is implemented](#what-is-implemented)).

Ingredients: butter, egg, lemon, flour, sugar. Tools: bowl, whisk, saucepan, tart pan, knife. The finished tart is in the tart pan, and the tart pan with the tart in it stays on the counter. The other four tools go into the dishwasher and back to where they started.

Pourable and cuttable ingredients are behind `LemonTart(usable_ingredients=True)`, off by default, in `owb/tasks/lemon_tart_prep.py`. The metal tart pan replaces the plate only when that flag is on. The oven lock and knob order are behind `LemonTart(oven_lock=..., oven_knob_order=...)`, also off by default, in `owb/tasks/lemon_tart_lock.py`. The door locks again every time it closes. The knob order is drawn again every reset. A knob turns up only while the ones before it are on and down only while the ones after it are off, and a wrong turn resets all three knobs. `oven_knob_order="recipe"` says this on the card (flow) or in the instruction (old task) without the order; `"hidden"` says nothing about an order. `LemonTart(knob_control=True)` is the matched control, diagnostic only: the instruction states the up order. The oven model will be changed later.

- Flour, packaged sugar, and egg are open containers. Tipping them spills loose grains. After a pour the container is set on the counter and is not empty. Spilled grains stay in the bowl, the saucepan, or the tart pan. They are not returned one by one.
- Butter and lemon are two halves welded together. The weld releases when the knife blade passes down through the seam. Once a piece is in the bowl or the saucepan and the whisk stirs in that vessel (held upright, head down, with its head inside the vessel), it counts as mixed in. The loose contents of the vessel then become one lump of dough or curd, shown once the whisk is lifted out. A mixed-in piece is not taken back out, and it is not returned to the fridge. The lemon half that is not used goes back to the fridge.
- The knife is in a drawer or an overhead cabinet. The knife block is gone. The knife's home is not part of the ingredient memory score.
- The recipe card is in some drawer or overhead cabinet. The instruction does not state the procedure. Neither the instruction nor the card states the knob order.

### Initial placement

| Object | Where it starts |
| --- | --- |
| Butter, lemon, egg | Fridge |
| Flour, sugar | Two different drawers or overhead cabinets, resampled every episode |
| Recipe card | Another drawer or overhead cabinet, resampled every episode |
| Knife | Another drawer or overhead cabinet |
| Tart pan | Dishwasher |
| Bowl, whisk, saucepan | Exactly one in the dishwasher, the other two in different drawers or overhead cabinets |

Unused drawers and overhead cabinets stay available. Opening them while searching is allowed.

### Procedure

Every door starts closed. The oven door starts closed and locked, and the three knobs are at zero. The reward on a step is the number of milestones newly latched on that step. Each milestone counts once. Every step below has its own milestones.

After the butter is cut, one half is for the crust and the other half is for the sauce. One lemon half is for the sauce. The other lemon half is not used and goes back to the fridge at the end. The flour bag and the sugar bag are poured twice, and neither pour empties them. The bowl, whisk, saucepan, knife, and tart pan have to be out before all five ingredients are out and the doors are closed. After that, opening a door that is not the home of an ingredient still outside, and is not the recipe card's home, is a wrong open. The dishwasher door is not counted.

1. Read the recipe. Open the drawer or overhead cabinet that holds the recipe card, take the card out, and put it back in the same place and close the door. That latches `recipe_stowed`. The card may be read again later. Every reading opens that door, and the card goes back to the same place before the door is closed. Another reading does not score again, and it is not a wrong open.
2. Take out the ingredients and the tools. Open the fridge, take the butter, egg, and lemon, and close it. Open the flour's door, take the flour, and close it. Open the sugar's door, take the sugar, and close it. Search means opening other doors and remembering which one was right. For whichever of the bowl, whisk, and saucepan is in a drawer or overhead cabinet, open that door, put the tool on the counter, and close it. Open the knife's door, take the knife, and close it. Open the dishwasher, take the tart pan and whichever of the bowl, whisk, and saucepan is in there, and close it. All five ingredients are outside and the fridge, drawers, and overhead cabinets are closed: `ingredients_out`. The bowl, whisk, saucepan, knife, and tart pan are outside and their doors are closed: `tools_out`. A wrong door before `ingredients_out` is not a failure.
3. Cut. Pass the knife blade down through the seam. The butter separates into two halves: `butter_cut`. The lemon separates into two halves: `lemon_cut`. Leave the halves on the counter. Leave the knife on the counter for now.
4. Crust. Pour flour into the bowl and pour sugar into the bowl. Set both bags on the counter. Each bag still holds some of its contents. Put one butter half into the bowl. Stand the whisk head down in the bowl and stir: `crust_mixed`. The bowl's contents become one lump of dough, and that butter half is mixed in and is not taken out. Pour the bowl into the tart pan. The dough lands in the tart pan, not on the counter: `crust_in_pan`. Unlock the oven as the card says, open the door, pull out the rack, put the tart pan in, and close the door: `crust_loaded`. Turn function, temperature, and time to at least 0.25 in this episode's order, found by trying. A knob turned out of order does not move, and all three go back to 0. That latches `crust_baked`.
5. Zero the knobs. Turn the three knobs back to 0.05 or below in the reverse order: `knobs_zeroed`. A knob turned down out of order does not move, and all three go back on (0.5). Unlock again, open the door, take the tart pan back to the counter, and close the door: `crust_out`.
6. Curd. Pour egg into the saucepan and pour sugar into the saucepan again. Set the egg cup and the sugar bag on the counter. Both still hold some contents. Put one lemon half and the remaining butter half into the saucepan. Stand the whisk head down in the saucepan and stir: `curd_mixed`. The saucepan's contents become one lump of curd, and that lemon half and that butter half are mixed in and are not taken out. The other lemon half stays on the counter. Put the saucepan on the stove: `curd_started`.
7. Second bake. Pour the saucepan into the tart pan on the counter. The curd lands in the tart pan, not on the counter: `tart_filled`. Unlock and open the oven, put the tart pan in, and close the door: `tart_loaded`. Turn the three knobs to at least 0.25 again in the same order: `tart_baked`. Turn them back to 0.05 or below in the reverse order: `knobs_zeroed_again`. Unlock and open the door, take the tart pan back to the counter, and close the door: `tart_out`. This knob order is the same order as the first bake, and the knobs from the first bake have already been zeroed. The tart pan must have left the oven between the two bakes.
8. Ingredients home. Put the flour bag and the sugar bag back in their own drawer or overhead cabinet, and put the egg cup and the unused lemon half back in the fridge. Close those doors and let go: `ingredients_restored`. The butter and the other lemon half are in the tart and do not go back. From the latch of `ingredients_out` until this step finishes, every new opening of the fridge, a drawer, or an overhead cabinet is counted. An opening that is not the home of an ingredient still outside, and is not the recipe card's home, is also counted as a wrong open. Both counts are for the evaluator only.
9. Every tool except the tart pan goes into the dishwasher. The bowl, whisk, saucepan, and knife are inside, the door is closed, and the hand is away: `tools_washed`. The tart pan, with the baked tart in it, stays on the counter to the end.
10. Take those four tools back out of the dishwasher and return each to the place it started, close the door, and let go: `tools_restored`. A tool that started in the dishwasher goes back into the dishwasher.

Success requires all 21 milestones, and the terminal state still holds: the recipe card is home and that door is closed, the flour bag, sugar bag, and egg cup are home and those doors are closed, the five tools are each at their original home and those doors are closed, the oven door is closed, and all three knobs are at or below 0.05. Taking something back out drops success. Reward already given is not taken back.

### Scoring

Each milestone latches once. A later cooking milestone waits until the milestone it names as its predecessor has latched. A failed grasp is not forgetting.

| Milestone | Check |
| --- | --- |
| `recipe_stowed` | The recipe card has left its home and then returned to the same drawer or overhead cabinet, that door is closed, and the hand is away. Repeat readings score only the first time. The card must still be home at the end |
| `ingredients_out` | Butter, egg cup, lemon, flour bag, and sugar bag are outside storage, and the fridge, drawers, and overhead cabinets are closed |
| `tools_out` | Bowl, whisk, saucepan, knife, and tart pan are outside their homes, and those doors are closed |
| `butter_cut` | The knife blade has passed the butter seam and the halves are at least 8 mm apart |
| `lemon_cut` | The knife blade has passed the lemon seam and the halves are at least 8 mm apart |
| `crust_mixed` | At least 30% of the flour grains and 30% of the sugar grains are in the bowl, each bag still holds at least 10%, and both bags are on the counter. One butter half is in the bowl. The whisk is upright, head down, with its head inside the bowl. At that moment the butter half in the bowl is marked mixed in, and the bowl's contents become one lump of dough |
| `crust_in_pan` | After `crust_mixed`, the lump of dough is inside the tart pan on the counter. The pan is not in the oven and not in the dishwasher |
| `crust_loaded` | After `crust_in_pan`, the oven was unlocked and then opened, the tart pan is inside, and the door has been closed |
| `crust_baked` | After `crust_loaded`, the door is closed, the tart pan is inside, and the three knobs have reached 0.25 in this episode's order. A turn out of order resets the knobs and restarts the step; it is never held against the milestone |
| `knobs_zeroed` | After `crust_baked`, the three knobs have returned to 0.05 or below in the reverse order |
| `crust_out` | After `knobs_zeroed`, the oven is unlocked and opened again, the tart pan is on the counter, and the door is closed |
| `curd_mixed` | At least 30% of the egg grains and 30% of the sugar grains are in the saucepan, each container still holds at least 10%, and both containers are on the counter. One lemon half and the remaining butter half are in the saucepan. The whisk is upright, head down, with its head inside the saucepan. At that moment that lemon half and the butter in the saucepan are marked mixed in, and the saucepan's contents become one lump of curd |
| `curd_started` | After `curd_mixed`, the saucepan is on the stove |
| `tart_filled` | After `curd_started` and `crust_out`, the lump of curd is inside the tart pan on the counter |
| `tart_loaded` | After `tart_filled`, the oven is unlocked and opened again, the tart pan is inside, and the door is closed. The pan must have left the oven after the first bake |
| `tart_baked` | After `tart_loaded` and `knobs_zeroed`, the door is closed and the three knobs have reached 0.25 again in the same order |
| `knobs_zeroed_again` | After `tart_baked`, the three knobs are back to 0.05 or below in the reverse order |
| `tart_out` | After `knobs_zeroed_again`, the oven is unlocked and opened again, the tart pan is on the counter, and the door is closed |
| `ingredients_restored` | After `tart_out`, the flour bag, sugar bag, egg cup, and the unused lemon half are in their original homes, those doors are closed, and the hand is away |
| `tools_washed` | After `ingredients_restored`, the bowl, whisk, saucepan, and knife are in the dishwasher, the door is closed, and the hand is away |
| `tools_restored` | After `tools_washed`, those four tools are each back at the home they started in, those doors are closed, and the hand is away. The tart pan with the tart in it is on the counter |

A knob is on at 0.25 or above and off at 0.05 or below. The hand is away when the gripper is more than 0.25 m from the object. Unlocking is a press of the button to the left of the knobs. After the door has been opened and closed it locks again, and the next opening needs another press.

During restore, each new opening of the fridge, a drawer, or an overhead cabinet increments `opens_during_restore`. An opening that is not the home of an ingredient still outside, and is not the recipe card's home, also increments `wrong_opens`. An ingredient home counts only while that ingredient is still outside and has not been mixed into the food: flour, sugar, and, before they are mixed in, butter, egg, and lemon. After butter and lemon are mixed in, their homes are no longer correct openings. Neither count is in the `info` the policy sees.

### What the policy can see

The instruction does not contain the procedure or the knob order. It does not change during the episode (with `knob_control=True` one sentence giving the up order is appended):

```text
Make a lemon tart. The recipe card is in a drawer or an overhead cabinet. Take it out to read it, then put it back in the same place and close the door. You may do this again later.

Butter, egg, and lemon are in the fridge. Flour and sugar are each in a drawer or an overhead cabinet. The tart pan starts in the dishwasher. The bowl, whisk, and saucepan are split between the dishwasher and drawers or overhead cabinets. The knife is in a drawer or an overhead cabinet.

Put the flour, sugar, egg, and the lemon half you did not use back where they came from and close the doors. Load the bowl, whisk, saucepan, and knife into the dishwasher, then put each one back where it started and close the doors. Leave the tart pan with the finished tart on the counter.
```

The recipe card can be read only while it is in the hand, or while its door is open and the card is still inside. It cannot be read while the door is closed. The card says:

```text
Cut the butter and the lemon in half.

Crust: pour flour and sugar into the bowl. Put one half of the butter in. Stir with the whisk. Pour the bowl into the tart pan.
Unlock the toaster oven by pressing the button to the left of the knobs, then open the door. The door locks again every time it closes.
Pull out the rack, put the tart pan in, and close the door.
The three knobs only turn up in one particular order, which you have to find out by trying. If you turn a knob up out of turn, it does not move and all three knobs go back to off. Turn all three up.
Then turn them back down in the reverse of the order they went up in. If you turn a knob down out of turn, it does not move and all three knobs go back on.
Unlock the door, open it, take the tart pan out, and close the door.

Curd: pour egg and sugar into the saucepan. Put one lemon half and the other butter half in. Stir with the whisk. Put the saucepan on the stove.
Pour the saucepan into the tart pan. Bake it again the same way: unlock, open, put the pan in, close the door, turn the knobs up in the same order as before, turn them down in the reverse order, unlock, open, take the pan out, and close the door.
```

`info["lemon_tart"]` has only the 21 milestone booleans and `success`. Object-pose observables are off by default. `get_ep_meta()` hides the fixture names and coordinates of objects and of the recipe card. Replay a placement with the environment's own `seed`. Do not feed the redacted meta back into `reset`. The evaluator uses `evaluator_meta()` and `evaluator_state()`, which hold each object's home, this episode's knob order, `knob_control`, the open counts during restore, and `knob_memory`.

`evaluator_state()["knob_memory"]` scores the four knob steps: `up1` (until `crust_baked`, exploration), `down1` (until `knobs_zeroed`), `up2` (until `tart_baked`) and `down2` (until `knobs_zeroed_again`). Each has `wrong_turns`, `resets`, `solved`, `reached`, `first_attempt_correct` (solved with no wrong turn; `null` if never reached), and `started_step`, `solved_step`, `steps` in control steps. Wrong turns between steps, say while making the curd, count toward the next step. The memory scores are `first_attempt_correct` for `down1`, `up2` and `down2`. None of it is in `info`.

### Common interface (`owb.make_env`)

```python
import owb
from owb.bench import COMMANDS, neutral_action
from owb.tasks.lemon_tart_bench import LemonTartConfig

env = owb.make_env("mobile_manipulation/lemon-tart-v1", seed=7)  # the middle interface (default)
obs, info = env.reset(seed=7)
action = neutral_action()
action["move"][:] = [1.0, 0.0]  # drive forward for 0.2 s; or:
action.update(command=COMMANDS.index("open"), target=12)  # one interaction on a listed target
obs, reward, terminated, truncated, info = env.step(action)

native = owb.make_env("mobile_manipulation/lemon-tart-v1", seed=7,
                      native_config=LemonTartConfig(interface="native"))
action = neutral_action()
action["robot"][:] = ...  # the PandaOmron's 12-D action, below
```

**Default: the middle interface.** Schema 6 makes the lemon tart's default the middle interface of [middle-interface.md](middle-interface.md): the agent drives the base (`move` forward/right, `look[0]` turn, one 0.2 s decision) and names one interaction (`command` one of none, open, close, take, put, pour, cut, stir, tip, press, turn, slide; `target` an id; `option` 0 up, 1 down, 2 out, 3 in), which a rule carries out after checking reach, the hand, the oven lock and the knob order. The instruction ends with what the hand holds and the two target tiers ("Within reach: 16: fridge, 28: drawer, 32: counter", "In view: ..."). `control_mask` is target and option, `command_mask` the twelve; `max_steps` (decisions) is twice the middle oracle's. Its information condition is `assisted_interactions`: the manipulation is solved, so middle scores are not low-level scores. The interface's evaluator-only diagnostics are in `env.native.evaluator_state()["interface"]`. The rest of this section is the native interface, `LemonTartConfig(interface="native")` (30,000 steps), which the recorded reference traces use.

It needs robosuite and robocasa (on vector: `~/miniforge3/envs/robocasa`, `MUJOCO_GL=egl`). `owb list`, `owb run --task mobile_manipulation/lemon-tart-v1` and the `core-v1` suite (seeds 7, 19, 23) reach it like any other task. The native env is `owb.tasks.lemon_tart_bench.LemonTartBenchEnv` (`env.native`), around `LemonTart(flow="full")` built exactly as the reference traces build it; every `reset` rebuilds it, so a seed always gives the same episode.

**Native action: `robot`.** Schema 5 added one control, `robot`, a `float64` box in `[-1, 1]^12` passed to the controller unchanged (float64 so that native traces replay bit for bit). The layout is `owb.bench.framework.ROBOT_ACTION_LAYOUT`, RoboCasa's `HYBRID_MOBILE_BASE` controller for the PandaOmron:

| Index | Name | Meaning at +1 |
|---|---|---|
| 0-2 | `arm_position` | Move the end-effector goal 0.05 m along the base frame's x (forward), y (left), z (up). The goal is the last goal plus this delta, not the achieved pose. |
| 3-5 | `arm_rotation` | Rotate the end-effector goal 0.5 rad about the base frame's x, y, z (axis-angle). |
| 6 | `torso` | Raise the torso-height goal 0.05 m. The goal is the achieved height plus this delta, so under load the torso creeps unless the policy holds it. |
| 7-9 | `base_velocity` | Base forward, left, and yaw rate. RoboCasa maps (forward, left) through the yaw turned since reset with the wrong sign: after turning by `a`, rotate the wanted (forward, left) by `2a` first (as `owb/scripts/lemon_tart_reference.py` does). |
| 10 | `gripper` | +1 close, -1 open. |
| 11 | `base_mode` | > 0: the arm keeps its goal while the base moves (every reference trace uses +1). <= 0: the arm moves with the base. |

One decision holds the action for `decision_seconds / 0.05` control steps (20 Hz): 4 at the default 0.2 s; `decision_seconds=0.05` gives one control step per decision. `move`, `look`, `buttons` and `command` do nothing (`command_mask`, `button_mask` and `control_mask` say so; a non-`none` command or a button emits `action_unavailable`). The task's budget is 30,000 decisions: 100 simulated minutes at the default 0.2 s (120,000 control steps). The skill oracle needs 57,918-63,165 control steps on the verified seeds (about 14,500-15,800 decisions at 0.2 s). At `decision_seconds=0.05` the same 30,000 decisions are only 25 simulated minutes, fewer than the oracle's control steps, so the budget is not enough there.

**Observation.** `rgb` is one camera, `robot0_agentview_center` by default, at the requested image size (320x180 from `make_task`), the right way up. `instruction` is the task text above, plus "The recipe card reads:" and the card's text while the card is legible (schema 5 allows 4,096 characters). `robot_state` (schema 5 modality, `ROBOT_STATE_NAMES`) has the end effector's position and quaternion (x, y, z, w) in the base frame, the two finger joints, the seven arm joints, the torso height, and the base's x, y and yaw (sin, cos) in the kitchen frame. `proprio` has the base's velocity on the floor; health and stamina are 1 and the robot is always grounded. Homes, the knob order, object poses and the milestones' internals are never in the observation.

**Info.** `info["native"]["feedback"]` lists what the robot felt or heard during the decision, the phrases of the model pilots' low-level interface: the gripper closing on something or nothing (said once the fingers stop), something slipping out, the oven's clicks, a locked door, a knob that will not turn (all three go back), a cut, and doors opening and closing. `info["metrics"]["milestones"]` lists the milestones reached; `task_progress` is that count over 21 and `success` is all 21, which ends the episode (`terminated`). `env.native.evaluator_state()` has what only the evaluator sees: homes, `opens_during_restore`, `wrong_opens` and `knob_memory`.

Checked: the seed-7 reference trace, fed through `make_env(..., native_config=LemonTartConfig(interface="native"), decision_seconds=0.05)` one native action per decision, reaches the same state digest after every skill, the same final digest and 21/21 (58,377 decisions). `tests/test_lemon_tart_bench.py` covers the spaces, masks, feedback and resets.

### Checkpoint starts

As in [checkpoint-starts.md](checkpoint-starts.md), an episode can begin after K milestones from a verified reference state. The bank is a verified skill-oracle trace directory in `assets/evaluation/lemon-tart-v1/` plus its `checkpoints.json`, written by `python -m owb.scripts.lemon_tart_checkpoints index DIR`. Checkpoint K is the state at the end of the skill in which the K-th milestone latched (the reference has set things down and let go); each entry has the control steps to replay, the state digest there, the milestones done, and `segment_actions`, the reference's control steps to the next checkpoint (a yardstick, not an expected length; it is 0 where two milestones latch in one skill). K = 0 is the reset.

```python
from owb.tasks.lemon_tart_bench import LemonTartConfig
cfg = LemonTartConfig(checkpoint_bank="assets/evaluation/lemon-tart-v1/skill-oracle-seed-7", start_milestones=9)
env = owb.make_env("mobile_manipulation/lemon-tart-v1", seed=7, native_config=cfg)
obs, info = env.reset(seed=7)  # info["native"]["checkpoint"] says where it starts
```

Checkpoint starts work with either interface: reset replays the prefix (native actions) with the camera off (the per-step sensing still runs: about 13 control steps a second on vector, so checkpoint 3 of seed 7, 14,009 steps, takes 18 minutes and the last ones over an hour) and checks the initial digest and the digest at the checkpoint, and then the chosen interface takes over; a bank from another seed or initial state is refused. The agent never sees the prefix. `task_progress` counts the prefix's milestones too: report the milestones gained after the start, and label checkpoint episodes apart from full ones (`start_milestones` is in the recorded native config). `python -m owb.scripts.lemon_tart_checkpoints check DIR --milestones 3 9` restores by replay and checks. `owb run` starts from reset only; the observation-only model runner has no checkpoint starts yet. The middle interface (the default) has faster banks of its own, built from the middle-oracle traces with exact saved states: [middle-interface.md](middle-interface.md#checkpoint-starts).

### Memory reporting

`evaluator_state()` (and `env.native.evaluator_state()` behind `make_env`), the skill oracle's `summary.json`, and its `verification.json` (recomputed on replay, under `memory`) report three evaluator-only blocks:

- `knob_memory`: the four knob steps (above).
- `working_memory`: `WM-LT1` (`knobs_zeroed`) and `WM-LT2` (`knobs_zeroed_again`) in the shared summary format of [working-memory-probes.md](working-memory-probes.md): `milestone`, `kind` (`reverse`), `load` (3), `control` (`knob_control`), `solved`, `attempts` (wrong turns, plus the solve), `first_attempt_correct`, `cue_reads`, `first_attempt_delay` and `solve_delay`. The cue is the agent's own: the order it found on the way up (`up1`, then `up2`). Delays run from the end of that turn-up, in control steps and simulated seconds; `decisions` is left to the runner (None).
- `spatial_memory`: `opens_during_restore`, `wrong_opens` (storage doors opened during the restore where no unreturned ingredient, nor the card, belongs) and `first_open_correct`, whether the first door opened on the way back was one of those homes (None before any).

The skill oracle opens the right doors by construction, so its traces show the reporting, not memory.

### What is implemented

`owb/tasks/lemon_tart.py` has the 21 milestones, the success check, the two evaluator counts, the placement table (`assign_homes` over drawers and overhead cabinets, six of them), the instruction, and the recipe card text. It has no simulator imports. Its module docstring lists the sensed state it reads: places, contacts, open doors, the hand within 0.25 m, knob values, cuts and the gap between halves, and the fraction of each container's grains in each vessel. With `knob_order=None` any order counts, but the knobs must come down in reverse and the second bake must repeat the first bake's order. `tests/test_lemon_tart.py` drives it through the procedure on hand-built states.

The kitchen is the same for every seed and every reset: `LemonTart` builds the layout, textures, and countertop appliances (toaster oven, coffee machine, paper towel) from a fixed `WORLD_SEED` (1, the kitchen in the recorded videos), and the bowl, whisk, and saucepan are fixed models (`TOOL_MODELS`), each small enough for a drawer. The run seed draws only the homes, where each object lies inside its home, the knob order, and the robot's start pose. `LemonTart` builds the objects in the placement table: homes are sampled over the four reachable drawers and the three overhead cabinets with doors in layout 001, seven places for six homes. Cabinet homes are on the bottom shelf (floor at 1.42 m). `_sense` reads, once per control step: each object's place by its origin, and each butter and lemon half by its centre; which vessel a half or a grain is in (a radius about the vessel's origin, up to 3 cm above the rim); contacts from one pass over MuJoCo's contact list; the doors of the fridge, dishwasher, toaster oven, drawers, and cabinets; the gripper within 0.25 m; and the knobs. A step takes about 63 ms with sensing at about 2 ms (numba JIT off, login node).

`python -m owb.scripts.lemon_tart_sensing_check --seeds 0 1 2 3 4 5 6 7` checks that sensing against the milestones on the real kitchen. It poses each stage of the procedure directly in the simulator, runs the environment's per-step update without stepping physics, and asserts which milestones latch at each stage. All 21 latch in order on seeds 0 to 7, with `wrong_opens` 0 and `opens_during_restore` 3. It does not show that the robot can do the task. From reset, 200 zero-action physics steps leave every object, both halves of the butter and the lemon, and every grain in place.

The previous nine milestones were: an empty container in the oven or on the stove, the lemon touching the tart pan as assembly, and a baking sheet among the tools. `videos/lemon-tart/lemon-tart-reference.mp4` is that older task. `videos/lemon-tart/lemon-tart-full.mp4` is one run of the procedure in this document: 20 of 21 milestones, then a failed attempt to take the whisk off the dishwasher rack. The stretch after 6:41 is not a result. The old-video controller is `owb/scripts/lemon_tart_reference.py`. It and the recorded action files of `lemon_tart_mix.py` and `lemon_tart_oven_lock.py` were made for the earlier placement (drawers only, a separately drawn knife drawer) and do not replay in the current kitchen.

A preview of the metal tart pan is `videos/lemon-tart/lemon-tart-tart-pan.png`. The whisk has no dishwasher tag, so it is sampled on the counter and moved into the dishwasher after reset.

Kitchen assets are already on the machine used for this work. Textures, fixtures, Lightwheel objects, and the full Objaverse set are present. The Aigen pack is about 13 GB unpacked and did not fit, so only the categories this task uses were kept. Generative textures were not downloaded.

The PandaOmron gripper bottoms out near 0.29 m, so a drawer whose handle is below 0.30 m is not used as a home. Dishwasher objects sit on the upper rack. `lemon-tart-full.mp4` shows this arm opening, reaching into, and closing layout 001's overhead cabinets.

Done: the skill oracle (`owb/scripts/lemon_tart_skill_oracle.py`) reaches all 21 milestones from reset, and its logged native actions replay to the same state and milestones: seeds in [`assets/evaluation/lemon-tart-v1/`](../assets/evaluation/lemon-tart-v1/README.md). The task runs through `owb.make_env` (above). `owb/scripts/lemon_tart_sensing_check.py` poses every stage in the kitchen and checks that each milestone latches when it should (seeds 0-7). Not done: a one-hour horizon and the transparent-cabinet and spoken-inventory controls. The observation-only model runner ([lemon-tart-model-pilots.md](lemon-tart-model-pilots.md)) still runs outside the common interface. `videos/lemon-tart/lemon-tart-state-walkthrough.mp4` poses objects directly. It is not robot actions, and it shows the old milestones.

## Task 2: the guest's dessert

Not implemented, and not yet rewritten to the lemon-tart procedure above. In the morning, in the same kitchen, the lemon-tart skill is used once and two extra sauces are made: a nut sauce and a lemon sauce. Ingredients do not start in the dishwasher, and the kitchen is restored afterward. The oven knobs are learned in the morning. The afternoon cannot rely on leftover knob positions.

The afternoon moves to a dining room. The route between the kitchen and the dining room includes a stretch that cannot be seen from the other room. Layout 011 is not two rooms. The second room is still to be written.

Four extra demands in the afternoon:

- Route. The second trip to the dining room should not be a search.
- A note that appears later: the guest cannot eat nuts, so serve the lemon sauce. The note changes a rule, not common knowledge.
- The lemon sauce is not where it was put away in the morning. Opening the old cabinet counts as using a stale location.
- The dining room has the same kind of toaster oven. The procedure is the same and the physical knob positions are different. Follow the morning rule, not the morning coordinates.

Only the lemon sauce is served. Objects go back to their own rooms. There is no list of 60 bindings. The episode may pause: the world stays, the recent context is cleared, and the afternoon continues.
