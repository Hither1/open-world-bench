# The three OWB worlds

## Sparshoal Survey

On the west coast of Sounding Bay, survey crews turn tide and wind readings
into warnings for the fishing fleet. The crew carries a chart pack and
telescope. Look for brass meters, field logbooks and radios. Semaphore arms mark coastal stations, striped staffs measure mountain snow and meridian circles stand beside the chart stations.

In **Sound the Gale**, the inlet and jetty feed different wind stations.
The forecast relies on both reports. In **Meridian Chart House**, cross the
flats to piece together five charts, tune the horizon relays and recover
the star atlas. A separate native exercise, **North Cap**, pairs pressure
logs with weather masts. [Assignment details](sparshoal-long-horizon-tasks.md)

## Redpine Patrol

A mountain rescue crew keeps the passes open and the settlements below the
intake safe. Riders in red field coats carry radios and bedrolls. Thorn
runners, crag beetles and spore crabs inhabit the trails. Graduated gauges
track health and stamina.

**The Frostbound Pass** and **The Valley Before the Storm** ask the patrol to
remember maintenance procedures and adapt them when a route changes.
[Patrol guide](redpine.md) · [Task designs](redpine-long-horizon-tasks.md)

## Rivetcliff Freight

In Aster Reach, a freight crew connects aerial depots, surface yards and
deep workshops. Ochre coats and hard hats distinguish operators. A ringed
gyro marks the navigation core.

Build a barge for **The Fallen Observatory**. Restore three stations and
make a relief delivery in **The Three-Layer Lifeline**. Service lifts have
fixed stops. A cable car runs along its rail when dispatched and the
operator controls its brake. [Transport guide](rivetcliff.md) · [Task designs](rivetcliff-long-horizon-tasks.md)

## Running current tasks

```python
import owb

with owb.make_env("sparshoal", task="gale", variant="small") as env:
    observation, info = env.reset(seed=7)
```

Use the same environment names and task IDs in `owb list`, suite manifests,
`owb run`, `owb.make_task`, `owb.make_env` and evaluation records.
For these worlds, `task.id` and `task.public_id` are identical.

| Task IDs | World revision |
| --- | --- |
| `sparshoal/gale-v1`, `sparshoal/meridian-v1` | `sparshoal-survey-v4` |
| `redpine/task-a-v1`, `redpine/task-b-v1` | `redpine-patrol-v1` |
| `rivetcliff/task-a-v1`, `rivetcliff/task-b-v1` | `rivetcliff-freight-v1` |

This is a breaking rename for native imports, Gymnasium registrations,
world keys and recording paths. Update scripts to use the current names.
Native survey slots are listed in the [assignment guide](sparshoal-long-horizon-tasks.md).
Procedural terrain and probe seeds are fixed independently of public labels.

Archive paths and labels have been updated for navigation. Archived source
hashes and state digests describe the original build. Use fresh runs for
current validation and compare like revisions, scales, seeds and budgets.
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
