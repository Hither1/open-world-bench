# The three OWB worlds

## Sparshoal Survey

On the west coast of Sounding Bay, survey crews turn tide and wind readings
into warnings for the fishing fleet. The crew carries a chart pack and
telescope. Look for brass meters, field logbooks and radios. Semaphore arms mark coastal stations, striped staffs measure mountain snow and meridian circles stand beside the chart stations.

In **Sound the Gale**, the inlet and jetty feed different wind stations.
The forecast relies on both reports. In **Meridian Chart House**, cross the
flats to piece together five charts, tune the horizon relays and recover
the star atlas. A separate native exercise, **North Cap**, pairs pressure
logs with weather masts. [Assignment details](teyvat-long-horizon-tasks.md)

## Redpine Patrol

A mountain rescue crew keeps the passes open and the settlements below the
intake safe. Riders in red field coats carry radios and bedrolls. Thorn
runners, crag beetles and spore crabs inhabit the trails. Graduated gauges
track health and stamina.

**The Frostbound Pass** and **The Valley Before the Storm** ask the patrol to
remember maintenance procedures and adapt them when a route changes.
[Patrol guide](wildlands.md) · [Task designs](wildlands-long-horizon-tasks.md)

## Rivetcliff Freight

In Aster Reach, a freight crew connects aerial depots, surface yards and
deep workshops. Ochre coats and hard hats distinguish operators. A ringed
gyro marks the navigation core.

Build a barge for **The Fallen Observatory**. Restore three stations and
make a relief delivery in **The Three-Layer Lifeline**. Service lifts have
fixed stops. A cable car runs along its rail when dispatched and the
operator controls its brake. [Transport guide](skylands.md) · [Task designs](skylands-long-horizon-tasks.md)

## Running current tasks

```python
import owb

with owb.make_env("sparshoal", task="gale", variant="small") as env:
    observation, info = env.reset(seed=7)
```

`owb list` shows public IDs. Use those IDs with `owb run --task`,
`owb.make_task` or `owb.make_env`. The older keys still select the current
implementation. They also appear in native module names, Gymnasium IDs,
suite manifests and recording directories.

| Public ID | Stored task ID | World revision |
| --- | --- | --- |
| `sparshoal/gale-v1` | `teyvat/cleansing-v1` | `sparshoal-survey-v4` |
| `sparshoal/meridian-v1` | `teyvat/desert-v1` | `sparshoal-survey-v4` |
| `redpine/task-a-v1` and `redpine/task-b-v1` | `wildlands/task-a-v1` and `wildlands/task-b-v1` | `redpine-patrol-v1` |
| `rivetcliff/task-a-v1` and `rivetcliff/task-b-v1` | `skylands/task-a-v1` and `skylands/task-b-v1` | `rivetcliff-freight-v1` |

Native survey trace hashes retain their original internal suite and map identifiers.
New evaluator configurations store `task.id`, `task.public_id` and
`task.world_revision`. Compare like revisions, scales, seeds and budgets.
For historical replay use the simulator version and dependencies recorded
with the original run. The former platform command slot now means
`dispatch`. Replaying a historical action sequence against current code can
produce different behavior.

## Validation and media

Seed 7 reference runs completed and replayed the following episodes using
native actions. These checks establish feasibility for the listed runs only.

| Assignment | Scale | Milestones | Actions |
| --- | --- | ---: | ---: |
| Sound the Gale | Full | 17 | 3,159 |
| Sound the Gale | Compact | 17 | 920 |
| North Cap | Compact, native | 9 | 674 |
| Meridian Chart House | Compact | 24 | 3,022 |
| Redpine A | Compact | 12 | 1,876 |
| Rivetcliff B | Compact | 24 | 3,199 |

The archived covers and walkthroughs show earlier builds. New captures
should use Blender Cycles and preserve the verified scene and action trace.
Keep renderer settings with each capture. Headless replay and mesh checks
do not establish the appearance of a final frame.
