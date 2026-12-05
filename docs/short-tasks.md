# Short tasks: train on short demonstrations, test on the long tasks

Status: design, 2026-12-04. Nothing is implemented. Wildlands comes first and
Skylands later. Teyvat is used only for evaluation.

## The question

Can an agent trained only on short multi-step demonstrations (2–6 milestones)
complete the long tasks (12 and 24 milestones in Wildlands, 15 and 24 in Skylands,
up to two hours of play)?

The long tasks stay test-only. There are only a few of them, each a single fixed
milestone sequence, so training on them directly would teach those sequences and
leave nothing to test. Short tasks are a source of training data. They are not a
scored tier, and they are not part of `core-v1` or `memory-v1`.

A positive result says that what the agent learns at short horizons carries over
to long ones. A negative result is still useful if the measurement shows where it
stops: at a dependency distance beyond anything seen in training, or earlier,
because of how much the agent has to hold at once (see [Measurement](#measurement)).

## What a short task is

A short task is a Wildlands course of 2–6 milestones. It is built from the same
milestone kinds (`clue`, `exchange`, `balance`, `thermal`, `flow`, `cool`,
`prepare`, `cook`, `report`) and the same facilities as tasks A and B, with fresh
content in every instance. Like every Wildlands task it runs in the one Wildlands
world (`WORLD_SEED` and `FACILITIES` in
[`owb/env/wildlands_reference.py`](../owb/env/wildlands_reference.py)). Every
facility is built in every episode, and the task only chooses which ones it uses.

### Templates

The long tasks are made from a small number of patterns. Each template is one
pattern at a small scale. Every pattern appears in training, so the test changes
length and not pattern.

| Template | Pattern in the long tasks | Short form |
| --- | --- | --- |
| `short-skill-v1` | Learn a skill at a training fixture, apply it later to a changed one (S1: A02 → A04 → A09; S2 and S3 in B) | Training fixture with feedback → one errand → transfer fixture with new masses, layout or weather |
| `short-retrieve-v1` | Read a landmark clue, find the place much later (A01 → A08) | Clue post → errands → open the matching cache among sites of the same kind |
| `short-carry-v1` | Obtain a unique part, install it elsewhere (A05 → A07 → A11, B10 → B15) | Exchange → errand → install |
| `short-code-v1` | Working-memory holds (`WM-WA07`, `WM-WB11`, `WM-WB15`) | Read a board → enter the code where the board can't be seen |
| `short-combine-v1` | Act on two facts learned at different places (A06 + A11; B01 + B12 → B22) | Two clue posts → configure one device |
| `short-update-v1` | A later notice replaces an earlier fact (B08 → B19 → B20) | Learn a site or route → update notice → act on the update |
| `short-reject-v1` | Turn down a familiar but unsafe procedure and use the alternative (B12 → B17) | Learn a safe band → meet an out-of-band fixture → cool it first |
| `short-mixed-v1` | Several obligations open at once | Two or three of the templates above, interleaved, 3–6 milestones |

The only Wildlands lift is at (52, 24), so every S1 training fixture is there.
S2 and S3 training fixtures can use any thermal or flow site.

### Knobs

| Knob | Short tasks | Long tasks |
| --- | --- | --- |
| Milestones | 2–6 | 12 (A), 24 (B) |
| Open obligations (facts held for a later milestone at once) | 1–3 | 5 or more in Task B between B12 and B22 |
| Errand length between learning a fact and using it | 0–3 courts | Up to most of the map |
| Dependency distance (decisions between learning and using a fact) | Measured; bounded by the template and knobs | Up to the whole task |
| Facts replaced by updates | 0–1 | Several in B |

Every dependency must lie outside the six-decision recent window that the shared
runners show verbatim (`RECENT_WINDOW` in [`owb/bench/probes.py`](../owb/bench/probes.py)).
The exception is `short-code-v1`, which is a working-memory test by design. This is
the same validity rule the probes use. It is measured per episode from the
solver's decisions, and episodes that fail it are recorded but excluded from
training.

### Content and the shared world

Content comes from a generator keyed to `('short', template, instance)`, as probe
content does (`probe_rng`). Content means: which facility of a kind a milestone
uses, weight masses, control-symbol meanings, codes, clue text, which cache and
which basin. It never comes from the simulation RNG, and never from the run seed
that draws the long tasks' content, so evaluation seeds 7, 1, 4, 8 and 11 cannot
collide with it. Clue text uses new wording. Short tasks never reuse the fixed
text of A01, A06 or the B clues.

Because the world is shared, training also teaches the map: the roads and where
each facility stands. That is accepted on purpose. The long tasks test memory of
what happened in the episode, in a world the agent may already know. The cost is
that long-task milestones whose memory content is a fixed place get easier in a
way that isn't memory: A01 → A08 (the cache description is fixed text), the
locker location in A06, and B08 → B20 (the depot). Those milestones are reported
separately.

To make short tasks teach "use the clue" rather than "the cache is at the central
court", each instance draws retrieve, carry and update sites from all eligible
facilities of the right kind. Teyvat has a different world and no short tasks, so
it is the test of transfer without map knowledge.

## Demonstrations

### Solver

`WildlandsReferencePolicy`
([`owb/bench/baselines/wildlands_reference.py`](../owb/bench/baselines/wildlands_reference.py))
already handles milestones by kind, but some branches are keyed to milestone IDs:

- the training demonstrations at A02/B02;
- the inspection steps at A03/B04 and B06/B07/B16/B17;
- the final inlet at B23.

The environment also keys several things to milestone IDs and the task letter:
the single-weight training lift, item transfers, clue text, prerequisites, the
hot plume at B18 and the working-memory probes.

The first step moves all of this into the milestone spec, for example `training`,
`inspect_first`, `gives`/`consumes`, `clue`, `hot`, `prereqs` and `probe`, and
writes tasks A and B as specs. The refactor must not change A or B:

- their reference traces must replay to the same final digests;
- the checkpoint banks' initial digests must still match.

After that, the same solver solves short tasks with no per-template code.
`WorkingMemoryReferencePolicy`
([`owb/scripts/wildlands_reference.py`](../owb/scripts/wildlands_reference.py))
covers the code fixtures.

The solver reads privileged state to choose actions. That is fine, because it
never writes anything into observations.

### Decisions, not primitive steps

The model acts in decisions: one primitive action plus `repeat` (1–30), and only
`none` and `drag` may repeat
([`owb/bench/baselines/wildlands_model.py`](../owb/bench/baselines/wildlands_model.py)).
The reference emits one primitive per step, and its steering changes every step,
so cutting its trace into decisions would lose information.

Instead, a decision-level wrapper runs the solver at decision granularity. It
picks the next action, holds steering until the planned heading changes by more
than a threshold or 30 steps pass, executes, and re-plans. Every demonstration is
then a sequence of valid model outputs, and the executed trace is replay-verified
in the usual way.

### Memory notes

Every model decision also outputs a memory note that replaces the previous one.
The solver has no notes. Notes generated from privileged state would teach the
model to state things it could not know. Notes therefore come from an
observation-only tracker, built like the probe calibration agents
([`owb/bench/probe_agents.py`](../owb/bench/probe_agents.py)), which take memory
only from observation text and the position sensor. The tracker:

- adds facts as they are observed: clue text, codes, control meanings shown by
  feedback, places with positions, parts held;
- drops a fact once the objective that needed it is complete (the objective change
  is visible in the observation);
- marks a fact superseded when an update replaces it;
- writes the note from a fixed, versioned template, under the runner's note limit
  (6,000 characters by default).

Dropping and replacing facts matters. In a short task the note never fills up, so
unless the demonstrations drop, replace and compress facts, they never show the
note management that the long tasks need.

A templated note is very regular, and the model may learn the template rather
than the content. Paraphrasing is left for later. Phase 1 uses the template.

### Mistakes and recovery

Long runs fail by drifting off course. Clean demonstrations never show recovery.
There are two ways to add it:

1. **Perturbed demonstrations.** At a set rate, inject a wrong lever, a wrong
   cache or a wrong turn, then let the solver recover. The injected decisions are
   masked out of the loss, and the recovery decisions are kept.
2. **DAgger (phase 2).** Run the trained model, label the states it reaches with
   the solver's decision, add them to the data and retrain. This needs a solver
   that works from any state the model reaches. The current one raises after
   1,500 steps on a single milestone and assumes route progress, so this needs
   checking.

## Record format

Each episode gets one directory containing:

- `config.json`: template, instance, knobs, code commit, solver version, note
  template version and information condition;
- `actions.jsonl` and `verification.json`: replay check, `actions_sha256` and
  final digest;
- `decisions.jsonl`: one row per decision, described below.

Each row of `decisions.jsonl` holds:

- `request`: exactly what the shared runner would send, built with the runner's
  own functions (`describe`, the six-decision history, mission, current note), so
  training prompts and evaluation prompts are identical;
- `image`: path to the policy frame (native renderer at 320 × 180, the same frame
  the model sees in evaluation);
- `target`: the action JSON, `repeat` and the memory note;
- `train`: false for injected mistakes;
- `labels`: evaluator-only fields, never in the request: milestone, open
  obligations, the facts needed next and whether the note holds them, and
  dependency distance.

Training images are policy observations, not presentation renders, so they use
the native renderer, as model evaluation does. Any user-facing preview or video
of a short task follows the project rule and uses Cycles.

## Experiment

### Training arms

All arms use the same model and the same number of training decisions.

| Arm | Training data |
| --- | --- |
| None | Nothing |
| Short | Short-task demonstrations, including perturbed ones |
| Short + DAgger | Short, plus solver labels on the model's own states (phase 2) |
| Long segments | Segments cut from tasks A and B, with content seeds other than the evaluation seeds |

The long-segments arm trains on the test tasks' structure. It is not
leakage-free. It shows how much designed short tasks give up compared with
training on the real thing.

### Evaluation sets

| Set | Milestones | Seen in training |
| --- | --- | --- |
| Held-out short tasks | 2–6 | Same templates, new instances |
| Mid-length tasks (`wildlands/mid-mixed-v1`) | 7–10 | No: longer, and more open obligations than any training task |
| Wildlands A and B | 12, 24 | No |
| Skylands A and B | 15, 24 | No: different mechanics (construction, layers) |
| Teyvat summit, cleansing, desert | Branching | No: different world |
| `memory-v1` probes | Single obligation | No: checks the per-dimension profile does not regress |

The main condition is `observation_only`. `perception_oracle` is a diagnostic
for when perception, not memory, is what fails.

### Measurement

1. **Milestones completed from the start**, with fixed budgets per task that are
   the same for every arm and recorded with the results.
2. **Per milestone from checkpoint starts** (the checkpoint bank): success on each
   milestone, grouped by its dependency distance, inside vs. beyond the longest
   distance seen in training. This is the main result: a curve of success against
   dependency distance, with the training maximum marked.
3. **Note recall at each use point**: whether the note held the fact the
   milestone needed, from the evaluator-only labels. This separates "never wrote
   it down" from "had it but didn't act on it".
4. **First-attempt correctness on transfer fixtures** (A04, A05, A09, A10, B13,
   B14, B16, B21).

Reading the results:

- Success that holds inside the training distance and drops beyond it is a
  horizon limit of what was learned.
- Failure on long-task milestones whose dependencies lie *inside* the training
  distance points to length itself: crowded notes, drift, several obligations at
  once.
- Map-confounded milestones (A01 → A08, A06, B08 → B20) are reported apart from
  the rest.

## Implementation order

1. **Refactor the milestone spec** in the reference environment and policy. Tasks
   A and B must replay to the same digests, and the checkpoint banks must match.
2. **Add the short-task environment.** `owb/env/wildlands_short.py`
   (`WildlandsShortTaskEnv(template, instance, knobs)`) and
   `owb/bench/short_tasks.py` (templates, knobs, validity). Register them as
   `short task` in `owb list` and keep them out of scored suites.
3. **Add the decision-level solver wrapper and the note tracker.**
4. **Calibrate, as for the probes.** For each template and knob level, run 12
   instances and record:
   - solver success and replay verification;
   - measured dependency distances and validity;
   - a no-memory scripted agent near chance and a perfect-memory one at 1.0, to
     show each template needs memory.
5. **Write the exporter** (`owb/scripts/export_short_tasks.py`) for the record
   format, and run it from a frozen code snapshot.
6. **Run a pilot batch** of about 1,000 instances, and read a sample of notes and
   decisions by hand before scaling up.
7. **Build the mid-length set**, then start the training runs.

For scale: the reference finishes Task A (12 milestones) in 1,131 primitive
actions and 226 simulated seconds. A 4-milestone short task should take a few
hundred primitive actions. Generation runs headless on CPU, and the only rendering
is policy frames at export.

## Open questions

1. What is being trained: the whole vision-language policy (assumed here), only
   the memory-writing step, or a memory method's own components?
2. Skylands short tasks would make Skylands an in-domain test. Its construction
   milestones need their own templates and solver.
3. Templated notes or paraphrased notes?
4. Should held-out short tasks also be reported as an in-distribution tier?
