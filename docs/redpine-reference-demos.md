# Redpine Patrol reference traces

These seed 7 traces document compact versions of the [patrol tasks](redpine-long-horizon-tasks.md)
from an earlier build. Each log preserves every primitive action. The verification
reports describe independent replays on the original simulator revision.

| Course | Milestones | Actions | Evidence |
| --- | --- | --- | --- |
| A — The Frostbound Pass | 12/12 | 1,131 | [Log](../assets/demos/redpine-reference/task-a-seed-7/actions.jsonl) · [Replay](../assets/demos/redpine-reference/task-a-seed-7/verification.json) |
| B — The Valley Before the Storm | 24/24 | 1,991 | [Log](../assets/demos/redpine-reference/task-b-seed-7/actions.jsonl) · [Replay](../assets/demos/redpine-reference/task-b-seed-7/verification.json) |

The archive retains the [Task A rendering record](../assets/demos/redpine-reference/task-a-seed-7/summary.json).
The captioned videos and route maps have been retired.

## Working-memory probes

The compact courses implement the three Redpine Patrol probes of the
[working-memory contract](working-memory-probes.md) as extra physical
requirements of A07, B11 and B15 ([task notes](redpine-long-horizon-tasks.md#working-memory-probes)).
Positions are world coordinates (x east, y up, z south); y = 30 is chest height
at course level.

| Probe | Source (cue) | Use site | Straight line | Reference path from cue to first attempt | First-attempt delay |
| --- | --- | --- | ---: | --- | --- |
| `WM-WA07` | Dispatch board on the depot access road, (130.5, 30, 58.5) | Keypad on the locker at the end of the stores warehouse aisles, (119.05, 33.2, 63.5) | 12.9 m | 73.1 m on foot: about 12 m to the dock, a 3 m climb, about 61 m of aisles | 122 decisions, 24.4 s |
| `WM-WB11` | Yard manifest at the yard gate, (35.5, 30, 62.5) | Six numbered bays south of the archive court; doors at x 28.5–33.5, (·, 30, 107.05) | 44.8 m | 68.3 m on foot, by way of the yard office | 105 decisions, 21.0 s (solved at 109, 21.8 s) |
| `WM-WB15` | Weather board against the east face of the station base, (95.5, 30, 96.0) | Pitch dial on the deck, (92.6, 34.2, 95.4–96.6), beside the colour-tagged rotor | 5.1 m | 42.3 m including the B14 vent, launch and glide (4 m climb) | 64 decisions, 12.8 s |

Delays are measured from the most recent cue read to the first judged entry or
opened bay. In both seed-7 reference runs each cue was read once and every first
attempt was correct. The reference is a privileged controller, so these delays
describe the course layout, not agent performance.

What makes the use site out of sight:

- **Stores warehouse** (A07): a closed brick building with a plank roof on a
  three-block stone loading dock, x 104–120, z 56–64, floor at y = 32. Its only
  doorway is in the east wall at (120, 32, 57), above a ladder on the dock face;
  the rest of the dock face leads up the wall to the closed roof. Inside,
  floor-to-ceiling plank racks at z 58, 60 and 62, each open at one end, make four
  aisles from the doorway to the locker at the far end of the last one. The
  locker moved here from the open court.
- **Coupling store** (B11): a brick block at x 27–34, z 104–106. Its six plank
  bay doors face south, away from the manifest. Opening a bay removes its door
  voxel. Bay labels (`pump fittings`, `engine fittings`, `couplings`, each used
  twice) are assigned from the probe's layout generator, independently of the contents.
- **Wind deck** (B15): the dial and rotor stand on the raised deck. A two-block
  brick parapet along the deck's east edge (x 93, y 33–34, z 93–99) hides them
  from every spot within reading reach of the board. The blade-number-to-colour
  assignment is drawn from the probe's layout generator and is never the board's
  listing order.

`WM-WA07` stays above ten seconds for any legal traversal, because the horse cannot
cover the indoor part. A galloping horse moves at 3× walking speed (10.8 against 3.6 m/s), so a fully
rideable route that takes 20–25 s on foot could be ridden in about 8–9 s. Riders
cannot climb or operate fixtures, a jump (apex 1.44 m, plus 0.65 m step-up) cannot
clear the 3 m dock, and the horse's own route planner finds no way up. The lower
bound from the dispatch board, in 0.2-second decisions, is:

- 4 decisions to reach the dock: one to mount, then a straight gallop over the
  6.05 m from the edge of reading reach. Sprinting there instead takes 5.
- 5 decisions for the climb: jump until the rise slows to climb speed, then climb at 1.9 m/s (1.17 s).
- 46 decisions through the aisles: the taut shortest path of the agent's 0.35 m
  radius body around the rack ends is 58.1 m, at a sprint of 6.4 m/s.
- 4 decisions to key the code.

That totals 59 decisions, or 11.8 s, against 23.8 s for the walking reference. A speed-up meal
(×1.22 on walking, sprinting and riding, not on climbing) would lower the bound
to 10.2 s. Course A has no speed-up food.

The probes changed collision geometry and the A07, B11 and B15 mechanisms, so
the traces were re-collected. They were collected again on 2026-11-30 when both
courses moved into [one shared world](#world-creatures-and-skills). Course A
took 1,237 actions and course B 2,672. On the organic road network (2026-12-02)
course A takes 1,131 actions (226.2 simulated seconds) and course B 1,991
(398.2 seconds), both complete without a death; the probe table above gives the
current delays. The controller is `WorkingMemoryReferencePolicy` in
[`owb/scripts/redpine_reference.py`](../owb/scripts/redpine_reference.py).
It extends the unchanged base policy, parses each cue from the observation text
right after inspecting its source, and keeps the cue in its own memory. It also
climbs the stores dock and walks the warehouse aisles in and out.

```bash
python -m owb.scripts.redpine_reference --verify assets/evaluation/working-memory/redpine/task-a-seed-7
python -m owb.scripts.redpine_reference --verify assets/evaluation/working-memory/redpine/task-b-seed-7
```

Each `reference-manifest.json` records `working_memory` (the per-probe summary)
and `working_memory_layout` (positions, drawn content and cue text, evaluator-only).
`verification.json` repeats the summary from the independent replay.

## World, creatures and skills

The course is collision geometry, not presentation:

- **One world for every task and run.** Tasks A and B, the survival sandbox and
  both gym ids run in the same Redpine Patrol world: terrain, relief, river, roads,
  courtyards and every structure are built from one facility map (`FACILITIES`
  in [`owb/env/redpine_reference.py`](../owb/env/redpine_reference.py)) and
  a fixed `WORLD_SEED`, never the run seed or the task. The run seed places
  creatures and draws task content (clue values, probe codes). Each site holds one fixed facility
  (counterweight gate, thermal tower, flow manifold, kitchen, stores warehouse,
  coupling-bay store, wind deck, or courtyard), and a task only chooses which
  facilities its milestones use. A facility a task does not use stands idle (a
  closed gate, an unlit hearth, a dry manifold). Tasks still differ in mechanism
  state, control posts, cue boards, movable props (counterweight slabs,
  ingredients), start time, weather events and B's yard guard. A test checks
  that both tasks, the sandbox and different seeds reset to identical voxels,
  climate maps, roads and river.
  To share sites, A03 (thermal) and A04 (counterweight) swapped places to match
  B04 and B03, and B07's flow circuit moved from (108, 60) to (96, 60) beside
  the stores warehouse. These changes replace the earlier per-task worlds, so
  traces collected before 2026-11-30 do not replay.
- **Organic ground.** Roads meander between the same junctions with varying
  width; pads are irregular; earth banks slope into the natural terrain instead
  of vertical walls ([`owb/world/organic.py`](../owb/world/organic.py)). Two
  stretches stay straight because mechanisms are authored on exact cells: the
  flooded return road and the storm-bridge plank.
- **Water is held by ground.** Every water block must have ground or water
  below it and on all four sides; generation drains anything else and asserts
  containment. The flooded road is a shallow dip flush with the road (draining
  leaves mud), and a river runs from the northern hills to the sea, stepping
  down over rock sills and passing under three roads on earthen bridges.
- **Creatures.** Monsters camp around dens in lowland they cannot walk out of
  onto the course; by day most rest in their dens (one per camp keeps watch),
  and all come out after dusk, with stalkers only at night. Deer, boar, goats
  and birds graze the lowlands; fish keep to deeper water
  ([`owb/world/fauna.py`](../owb/world/fauna.py)). Courses start in the
  afternoon (A 0.66, B 0.55) so each crosses dusk; nights are cold, and the
  agent puts on a packed warm doublet.
- **Riding is a learnable skill** ([`owb/sim/riding.py`](../owb/sim/riding.py)).
  A horse must be calmed with fruit (`feed`) before it accepts a rider (`ride`);
  sprinting near an unbonded horse spooks it. Distance ridden unlocks faster
  gaits (walk, trot at 80 m, canter at 250 m, gallop on the horse's stamina).
  Mounted riders cannot climb, glide, swim or operate fixtures (`dismount`).
  Once bonded, a horse answers a `whistle` from up to 150 m away on the same
  level: it plans a dry walking route (hopping single-block steps) and
  canters to where the rider whistled, giving up if it is blocked.
- **Apple trees** ([`owb/sim/orchard.py`](../owb/sim/orchard.py)) drop ripe
  apples on a deterministic schedule; striking a trunk shakes up to two loose.
  An apple restores half a heart.

Riding and the orchard are opt-in environment features, so other environments
and their published traces are unchanged. Walkthroughs hold glide, riding and
dusk moments briefly in addition to the milestone checkpoints.

## What is physically executed

The reference controller uses the public action dictionary. It does not teleport
the actor, modify the terrain, or write completion flags. Local interactions
enforce proximity, visibility, prerequisite, and inventory checks.

Counterweights use native magnetic bodies, gravity, collision, and supported-mass
measurements. Held bodies do not count as supported loads. Incorrect release
trips the brake; authored gate/lift actuators change collision geometry only
after valid support and stable operation.

Thermal stages use native jumping, gliding, and landing, with authored updraft
fields controlled by the vent, heat, and safety state. The quarry shaft requires
cooling before ignition and launch. Flow is a discrete network with routing,
inlet interlocks, pressure trips, and stable-time checks, rather than a general
fluid simulation. Cooking uses native ingredients and food effects.

The storm physically removes the wooden bridge. The controller takes the stone
detour to the same depot. Final operation removes the flooded-road obstruction;
the agent then walks through that road and reports completion. Final success
also requires that the relevant machinery remains operational.

## Scope relative to the research design

Travel, regional geography, and the teaching fixtures are compact. The course
does not implement the full mountain/coast/tower geography, long retention
intervals, a separate animated teacher, varied transfer geometry/materials, or
controlled memory ablations. Some family-symbol and location cues are authored;
the oracle reads privileged state and cannot serve as a memory-learning result.

The traces demonstrate the intended **support/release**, **safe updraft**,
and **route-before-feed** procedures and their composition. A scientific memory
evaluation still needs the full-duration environment and comparisons between
memory conditions, held-out instances, and appropriate diagnostic baselines.

## Rendering and reproduction

For a new recording, collect and verify traces against the same simulator
revision. The [Slurm launcher](../tools/slurm/regenerate_redpine.sh) schedules
the Blender Cycles renders and assembly. For route diagrams, run
`python -B -m owb.scripts.route_maps --help` and select the matching trace.
