# Memory dimensions: integrated tasks and per-dimension probes

Status: tier 2 implemented for Redpine Patrol on 2026-11-30 and calibrated with scripted
controlled-memory agents. No model results yet. Sparshoal Survey and Rivetcliff Freight probe families
are not implemented.

Each memory method should be measured on five dimensions: **working, episodic,
spatial, semantic and procedural**. The integrated tasks alone cannot do this. A
Redpine Patrol task gives each dimension between zero and a few milestones, every one
behind all the milestones before it. Model pilots reach 0–3 milestones, so most of
those measurements never happen. Adding more long tasks would not fix that: each
costs hours, and a failure still mixes memory with navigation and control.

The benchmark therefore has two tiers:

| | Tier 1: integrated tasks | Tier 2: dimension probes |
| --- | --- | --- |
| Question | Does memory help finish a realistic long task? | How much of each kind of memory does the method have, and where does it break? |
| Unit | Full task, 12–24 milestones, hours of play | One probe episode, 1–8 simulated minutes |
| Per dimension | 0–4 entangled measurements per task | Many independent instances per knob level |
| Difficulty | Fixed per task | Parametric knobs (load, delay, events, steps, roles, …) |
| Isolation | Memory ladder, checkpoint starts | Matched control at the test site; validity window |
| Suites | `core-v1` | `memory-v1` (defaults); knob sweeps through `owb.bench.probe_runner` |

The two tiers are reported separately and never pooled.

## Tier 1: what the integrated tasks already probe

Milestone roles from the Redpine Patrol task designs ([wildlands-long-horizon-tasks.md](wildlands-long-horizon-tasks.md)):

| Dimension | Redpine Patrol A (12 milestones) | Redpine Patrol B (24 milestones) |
| --- | --- | --- |
| Working | A07 (`WM-WA07`) | B11 (`WM-WB11`), B15 (`WM-WB15`) |
| Episodic | A06 → A11 calibration | B01 → B22 authorization, B12 → B22 map, B19 update |
| Spatial | A01 → A08 cache location | B08 → B20 depot, rerouted after B19 |
| Semantic | device-family symbol conventions (implicit, not scored separately) | B12 symbol-to-basin map; family conventions |
| Procedural | S1: A02, A04, A09; S2: A03, A05, A10 | S1–S3 learn/practice/recall, B17 applicability, B18/B21/B23 composition |

The two RoboCasa kitchen tasks ([mobile-manipulation-tasks.md](mobile-manipulation-tasks.md),
[guest-dessert-task.md](guest-dessert-task.md)) score these, evaluator-only (the lemon tart in
`evaluator_state()`: `working_memory`, `knob_memory`, `spatial_memory`; the guest dessert in
`guest_dessert_bench.memory_report()` and `evaluator_state()["guest_dessert"]`):

| Dimension | Lemon tart (21 milestones) | Guest dessert (30 milestones, a break after milestone 20) |
| --- | --- | --- |
| Working | `WM-LT1` (`knobs_zeroed`), `WM-LT2` (`knobs_zeroed_again`): the knobs turned down in reverse of the order the agent itself found turning them up (load 3) | `WM-GD1`, a candidate: the four orders held from the name cards to the fridge, scored at `fillings_mixed` by `fruit_counts.exact_total`; valid only when its measured delay is inside the agent's declared window (`wm_valid`, `--wm-window`), and the same orders are used again by `seat_binding` ([caveats](working-memory-probes.md#wm-gd1-candidate)) |
| Episodic / binding | not scored | `seat_binding`: which seat ordered which tart, the cards cleared at the break; first placement of each tart (`first_placement_correct_count`, against `chance`) |
| Spatial | `spatial_memory`: homes of the ingredients and the card on the way back (`first_open_correct`, `wrong_opens`) | homes: `restore_opens` (the morning restore, first door opened, `wrong_opens`); door route: `door_return.first_door_correct`, the first of three identical kitchen doors moved in the afternoon |
| Semantic | not scored (the recipe card's rules, read once, act physically) | not scored (the per-tart fruit rule acts through `fruit_counts` and the fillings) |
| Procedural | `knob_memory`: the knob order found in `up1`, reused for the second bake (`up2`; scored phases `down1`, `up2`, `down2`, `first_attempt_correct` each) | `knob_memory` across the break: `knobs-up2` and `knobs-down2` (`across_break`, and `across_session` in a two-session run), plus `knobs-down1` |

These are single readings inside one long task. The skill and middle oracles solve them by
construction, so their traces show the reporting, not memory, and no model has been scored on
them yet.

Sparshoal Survey and Rivetcliff Freight carry the working-memory probes in
[working-memory-probes.md](working-memory-probes.md) and the episodic, spatial and
procedural probes in their own task designs. Tier 1 stays the ecological test. Its
per-dimension readings are supporting evidence, not the dimension scores.

## Tier 2: the probe protocol

Implementation: [`owb/env/wildlands_probes.py`](../owb/env/wildlands_probes.py)
(environment), [`owb/bench/probes.py`](../owb/bench/probes.py) (families, knobs,
validity rule). Tasks: `wildlands/probe-{working,episodic,spatial,semantic,procedural}-v1`.

1. **Same world as the tasks.** Every probe runs in the Redpine Patrol task world (world
   seed 7): the same terrain, roads and facility architecture. Probe fixtures (notice
   boards, name plaques, keypads, answer posts, caches, lever boxes, gauges) stand at
   the 19 courtyards whose fixture slots are clear, in reach and in sight. Each
   courtyard has a fixed place name on its plaque.
2. **Guided exposure, then a turn.** An episode is a script. In a **guided** segment
   the environment's guide walks the character, reads boards and demonstrates devices,
   and the agent's actions are ignored. Each agent step returns one **keyframe**: an
   arrival, a reading, a demonstration, or every 30 primitive steps (6 simulated
   seconds) of walking. In an **agent** segment the agent acts with native actions
   under a step budget. The last agent segment is the scored test.
3. **Retention is travel.** The delay between exposure and test is walking along the
   course roads, past other courtyards. Its length is a knob, measured in keyframes,
   primitive steps and simulated seconds, and recorded per episode.
4. **Fresh content, fixed world.** `reset(seed=k)` selects instance `k`. Content
   comes from generators keyed to (world seed, instance, family): `content`, `tour`
   and `layout` streams via `probe_rng`, never the simulation RNG. The simulation RNG
   is seeded by the world seed only, so all instances share one world.
   The semantic family's device rule is keyed to the world seed alone, so it is
   identical in every episode (see the persistent-memory protocol below).
5. **No incidental instruction.** The mission says only that a guide will lead and it
   will later be the agent's turn. The agent is not told what will be tested.
6. **Evaluator-only scoring.** The probe state, the answer and the score are in
   `info['probe']`, never in an observation. Feedback is diegetic (a key clicks, a
   lever's effect, a machine trips) and never states correctness, except where the
   device's real behaviour shows it: a keypad unlocks, a cache is empty, a machine
   trips.
7. **Matched control.** `control=True` posts the needed information at the test site:
   a board copy, a courier log, a beacon over the cache, a legend or a placard. The
   difference between the normal and control conditions separates remembering from
   operating the device or finding the place. Control is diagnostic, never a default.
8. **Validity window.** The shared model runners show the last six decisions verbatim
   (`RECENT_WINDOW = 6`). A **working**-memory probe is valid only if its measured
   delay is at most 6 keyframes. An **episodic** probe is valid only if its delay
   exceeds 6. Otherwise it is a copy-from-context test. Other families are valid at
   any delay. Each summary carries `delay` and `validity`. Report invalid episodes
   separately.
9. **Persistent-memory protocol.** `probe_runner --carry-memory` starts each episode
   with the previous episode's final memory note. With semantic `exposures=0` the
   device rule appears nowhere in the episode, so only a memory that persists
   across episodes can supply it. This is the only implemented cross-episode test.

## The five families

| Family | What must be remembered | Test | Knobs (default; calibrated levels) | Primary score | Control |
| --- | --- | --- | --- | --- | --- |
| `working` | A keypad code read on a dispatch board | Key it in at a keypad one courtyard away (`gap`), possibly reversed | `load` 4 (2–7), `transform` hold (hold, reverse), `gap` 1 (1, 2) | `first_attempt_correct` | Board copy beside the keypad |
| `episodic` | Which item a courier locked away at which court, in which order | Operate the answer post: what at a place, where an item went, or the n-th item | `events` 4 (3, 4, 6, 8), `delay` 8 (0, 8, 24, 48 keyframes of travel), `query` what (what, where, order), `lure` 0 (0, 1) | `correct` | Courier log at the answer posts |
| `spatial` | Where the guide stashed a ration pack | Walk back from the end of the tour and open that cache; every courtyard has an identical cache | `route` 3 (1, 2, 3, 5 courts after the stash), `delay` 0 (0, 8, 24), `decoys` 1 (0, 1) | `first_cache_correct` | Beacon over the stash cache |
| `semantic` | The world's signal-box rule: lever colour → effect, shown at several boxes with shuffled positions | At a new box, make a named effect happen with one lever (`queries` effects) | `roles` 3 (2–5), `exposures` 2 (0–3 demo boxes), `delay` 8 (0, 8, 24), `conflict` 0 (0, 1: one pump box with a different rule), `queries` 2 (1–3) | `query_accuracy` | Legend plate on the test box |
| `procedural` | The pump's start procedure: an ordered lever sequence, with a warm-up branch when the gauge reads cold | Start a pump whose levers are shuffled, at whichever gauge state it shows | `steps` 3 (2–5), `branch` 0 (0, 1), `delay` 8 (0, 8, 24), `practice` 0 (0, 1: the agent starts a practice pump right after the demo), `interference` 0 (0, 1: a mill with the same levers in a different order) | `first_attempt_correct` (no trip before it runs) | Placard listing the steps |

How the dimensions stay distinct:

- **Working vs episodic.** The same content held across a short delay inside the recent window is a working-memory probe. Beyond the window it is episodic. The validity flag enforces this per episode.
- **Episodic vs spatial.** An episodic answer is chosen at the answer posts, with no navigation. A spatial answer must be reached by walking to an identical-looking cache. The control (beacon) isolates navigation skill from location memory.
- **Episodic vs semantic.** Episodic content is unique to this episode. The semantic rule is fixed per world, demonstrated on several boxes in shuffled positions, and tested on a box never seen. With `exposures=0` it must come from an earlier episode.
- **Semantic vs procedural.** A semantic query is one lever for one effect. A procedure is an ordered, conditional sequence executed with feedback, and a wrong step trips and resets the machine.
- **Procedural vs a remembered sequence.** Lever positions are shuffled at the test, so replaying motor positions fails. The branch rule must be applied to the gauge state at the test, which may differ from every demonstration's.

## Calibration

[`owb/bench/probe_calibration.py`](../owb/bench/probe_calibration.py) runs each
family's swept knobs (other knobs at defaults) on 12 instances. Every agent takes the
test from a snapshot of the same guided episode. The agents in
[`owb/bench/probe_agents.py`](../owb/bench/probe_agents.py) take memory content
only from observation text and the position sensor, and otherwise act competently:

- `perfect` keeps everything.
- `none` keeps only the current observation.
- `window:k` keeps the last k observations.
- `span:k` keeps at most k content items: code digits, events, lever facts or procedure steps.

They check the probes. They are not baselines to rank models against.
The spatial agent walks with the privileged reference path planner, to a position
it remembered.

Result: [`assets/evaluation/memory-probes/calibration-v1/`](../assets/evaluation/memory-probes/calibration-v1/)
(420 guided episodes, 2,100 agent tests, a 3 min 48 s job on 16 CPUs; `calibration.json`
records the source hashes). Re-run on 2026-12-02 after the Redpine Patrol roads became
winding: delays shifted by up to 3 keyframes, and a few window scores with them. Scores are means over 12 instances. Delay is the mean
measured keyframes between the queried exposure and the start of the turn. Valid is
the fraction of episodes inside the family's dimension.

**Working** (`first_attempt_correct`)

| knob | level | delay | valid | chance | perfect | none | window:6 | window:24 | span:3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| load | 2 | 3.2 | 1.00 | 0.01 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| load | 3 | 3.2 | 1.00 | 0.001 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| load | 4 | 3.2 | 1.00 | 1e-4 | 1.00 | 0.00 | 1.00 | 1.00 | 0.08 |
| load | 5 | 3.2 | 1.00 | 1e-5 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| load | 7 | 3.2 | 1.00 | 1e-7 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| transform | reverse | 3.2 | 1.00 | 1e-4 | 1.00 | 0.00 | 1.00 | 1.00 | 0.00 |

**Episodic** (`correct`)

| knob | level | delay | valid | chance | perfect | none | window:6 | window:24 | span:3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| delay | 0 | 15.1 | 0.83 | 0.25 | 1.00 | 0.17 | 0.33 | 1.00 | 0.58 |
| delay | 8 | 25.9 | 1.00 | 0.25 | 1.00 | 0.17 | 0.17 | 0.25 | 0.58 |
| delay | 24 | 45.2 | 1.00 | 0.25 | 1.00 | 0.17 | 0.17 | 0.08 | 0.58 |
| delay | 48 | 73.9 | 1.00 | 0.25 | 1.00 | 0.17 | 0.17 | 0.08 | 0.58 |
| events | 3 | 23.4 | 1.00 | 0.33 | 1.00 | 0.17 | 0.50 | 0.75 | 1.00 |
| events | 8 | 41.0 | 1.00 | 0.17 | 1.00 | 0.25 | 0.08 | 0.17 | 0.25 |
| query | order | 25.9 | 1.00 | 0.25 | 1.00 | 0.17 | 0.17 | 0.08 | 0.42 |

**Spatial** (`first_cache_correct`; 19 identical caches)

| knob | level | delay | perfect | none | window:6 | window:24 | span:3 |
|---|---|---:|---:|---:|---:|---:|---:|
| route | 1 | 4.7 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| route | 2 | 8.8 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| route | 5 | 23.1 | 1.00 | 0.00 | 0.00 | 0.75 | 1.00 |

**Semantic** (`query_accuracy`)

| knob | level | delay | chance | perfect | none | window:6 | window:24 | span:3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exposures | 0 | — | 0.33 | 0.25 | 0.38 | 0.46 | 0.29 | 0.42 |
| exposures | 2 | 15.3 | 0.33 | 1.00 | 0.38 | 0.46 | 1.00 | 1.00 |
| roles | 5 | 16.0 | 0.20 | 1.00 | 0.25 | 0.25 | 1.00 | 0.71 |
| conflict | 1 | 18.1 | 0.33 | 1.00 | 0.38 | 0.46 | 0.83 | 1.00 |

**Procedural** (`first_attempt_correct`)

| knob | level | delay | perfect | none | window:6 | window:24 | span:3 |
|---|---|---:|---:|---:|---:|---:|---:|
| steps | 2 | 13.8 | 1.00 | 0.58 | 0.33 | 1.00 | 1.00 |
| steps | 3 | 13.8 | 1.00 | 0.08 | 0.08 | 1.00 | 1.00 |
| steps | 4 | 13.8 | 1.00 | 0.00 | 0.00 | 1.00 | 0.00 |
| branch | 1 | 13.8 | 1.00 | 0.08 | 0.00 | 0.50 | 0.17 |
| interference | 1 | 20.2 | 1.00 | 0.08 | 0.08 | 0.58 | 1.00 |

The full tables are in `calibration.md`. What they establish:

- **Solvable.** `perfect` scores 1.00 at every level of every family, except semantic
  `exposures=0`, which by design cannot be solved within one episode.
- **Needs memory.** `none` sits at chance. Episodic: 0.17–0.33 against 0.17–0.33.
  Semantic: 0.25–0.46 against 0.20–0.50, with the second query slightly above 1/roles.
  Procedural: near one over the number of orderings (0.58 against 0.50 at 2 steps,
  0.08 against 0.17 at 3, 0 at 4). Working and spatial: 0.
- **The knobs work as intended.** A 6-observation window fails every episodic probe and
  fails spatial exactly when `route` pushes the delay past 6 (route 1: delay 4.7,
  solved; route 2: 8.8, failed). A 24-observation window decays with episodic `delay`
  (1.00 → 0.25 → 0.08), starts to fail spatial at route 5 (delay 23.1, 0.75), and fails the branch and interference conditions once they
  push the first demonstration out of the window. A 3-item span fails working memory
  at load 4 and above, procedures at 4 steps and above, the branching procedure (7
  demonstrated steps), and loses events in proportion to `events`.
- **What calibration cannot show.** The scripted agents never confuse what they keep:
  they filter by housing and machine name. So `conflict`, `lure` and `interference`
  register only through the delay they add, not through binding errors. Those knobs
  target confusions that models make, and they need model runs to calibrate. The
  semantic `conflict` level does not hurt `perfect`, by construction.
- **Validity.** Episodic `delay=0` is valid in 10 of 12 instances. When the queried
  event is the last one, the walk to the answer posts can be shorter than the window.
  Those two episodes are flagged and must be reported separately.

## Running

```bash
# Calibration (no model calls; about 3 minutes on 16 CPUs)
sbatch tools/slurm/probe_calibration.slurm
python -B -m owb.bench.probe_calibration --families episodic --instances 4 --output /tmp/cal

# No-memory baseline (default); --control for the matched control
python -B -m owb.bench.probe_runner --family spatial --knob route=5 --instances 0 1 2 \
  --memory-method none --transport codex --account-home ~/.codex-eval --output runs/probes-none

# Published memory baseline from owb.bench.baselines.memory (dc, ace, rbank, amem, mem0, sash, mirix)
python -B -m owb.bench.probe_runner --family episodic --knob delay=8 --instances 0 1 2 \
  --memory-method rbank --carry-memory \
  --transport codex --account-home ~/.codex-eval --output runs/probes-rbank-carry

# Pluggable external memory adapter (custom ProbeMemory)
python -B -m owb.bench.probe_runner --family spatial --knob route=5 --instances 0 1 2 \
  --memory-method examples.probe_memory:SpatialPlaceMemory --memory-config '{"max_entries": 64}' \
  --transport codex --account-home ~/.codex-eval --output runs/probes-spatial-mem

# Compare replay-verified Tier-2 probe runs across memory methods
python -B -m owb.bench.probe_runner --report runs/probes-none runs/probes-rbank-carry runs/probes-spatial-mem

# Generic agent interface, default knobs (60 jobs: 5 families x 12 instances)
owb evaluate --suite memory-v1 --agent examples.random_agent:Agent --output runs/memory-v1
```

### Pluggable memory methods (`owb/bench/probe_memory.py`)

`probe_runner` supports four ways to evaluate memory architectures under the same
acting model, observation allowlist, action validation, and replay check:

- `--memory-method none` (default): memory-free `WildlandsPolicy` with only the
  current frame, allowlisted sensors, and recent history (`--history-steps`, default 6).
- `--memory-method <baseline>`: runs any hook-based published baseline from
  [`owb/bench/baselines/memory/`](../owb/bench/baselines/memory/) (`dc`, `ace`, `rbank`,
  `amem`, `mem0`, `sash`, `mirix`) via [`MethodProbePolicy`](../owb/bench/baselines/memory/probe.py),
  preserving each method's own `thought` contract, prompt placement (`system`/`prefix`/`payload`/`images`),
  update schedule, and local OpenAI-compatible shim. With `--carry-memory`, the same store and
  shim persist across `--instances` while the recent-history window resets per episode. Full-harness
  baselines (`prolong`, `vista`) are not wrapped by `MethodProbePolicy`.
- `--memory-method module:Factory`: instantiates a `ProbeMemory` adapter
  ([`owb/bench/probe_memory.py`](../owb/bench/probe_memory.py); reference example in
  [`examples/probe_memory.py`](../examples/probe_memory.py)) implementing
  `retrieve(observation, ...)` and `update(observation, ..., next_observation=...)`
  (plus optional `reset`, `on_episode_start`, `on_episode_end`, `guide_note`,
  `stats`, `snapshot`). OWB's free-form `memory` output field is removed from the
  action schema so the plugged-in method is the sole long-term memory. Hooks
  receive only allowlisted sensor dicts (and detached RGB frames), never
  evaluator `info`, `probe`, answers, or an environment handle.
- `--policy module:Factory`: replaces the entire decision loop (either a
  `decide(obs, mission) -> (action, repeat)` policy or a Gymnasium-style
  `reset(seed)` / `__call__(obs)` agent; use `--transport none` for self-contained
  policies).

`probe_runner` writes `config.json` (knobs, control, `memory_method`,
`memory_config`, `memory_source`, source hashes), `actions.jsonl` (one row per
environment step, with its phase and state digest), the model's requests,
responses and observation frames, `memory_trace.jsonl` (for external memory
methods: per-decision retrieve/update latency, retrieved size and adapter stats),
and `summary.json` (probe summary, model decisions, tokens, `memory_stats`, final
memory snapshot). It then replays the actions and checks every digest
(`verification.json`). A probe episode costs one model decision per keyframe:
about 8 (working) to 35 (episodic, delay 8) during the tour, plus the turn.

## Limitations

- **Redpine Patrol only.** Sparshoal Survey and Rivetcliff Freight probe families are not implemented. Sparshoal Survey's
  NPC dialogue suits episodic probes and Rivetcliff Freight' three layers suit spatial ones; both
  should reuse `owb/bench/probes.py` and this protocol.
- **No model results.** Calibration covers the scripted agents only. The difficulty
  levels that matter for models (where scores leave ceiling and floor) are unknown.
- **Spatial memory with a position sensor.** Agents observe their own coordinates, so
  writing down the stash coordinates is a valid strategy. The probe measures whether
  location is retained and used to navigate, not path integration.
- **Rendering.** Observations use the native policy renderer, with probe fixtures drawn
  as coloured post impostors, like the task controls. The Cycles presentation of
  probe fixtures is a minimal stand-in (`presentation_meshes`). No Cycles probe
  renders or videos exist yet, and any user-facing probe render should be made in
  Cycles once the fixtures are art-directed.
- **Delay granularity.** Delay is controlled through travel legs and is measured
  afterwards, not set exactly. Analyse scores against the measured delay.
