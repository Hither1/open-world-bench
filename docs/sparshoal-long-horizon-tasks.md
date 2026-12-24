# Sparshoal Survey

The fleet depends on the instruments of Sounding Bay and the charts kept on
the Meridian flats. Agents get a final goal and local clues. They choose their
own branch order and must remember readings between stations.

The two benchmark assignments share one island. The native simulator also
includes an unscored mountain exercise. The native replay files retain the internal suite identifier `sparshoal-survey-v4`
and map identifier `sparshoal-island-v3`. See the [world guide](world-identities.md) for
the correspondence between public names and stored task keys.

## Sound the Gale (17 milestones)

A storm is closing in on the fleet. Collect the portable meter near camp.
Two independent circuits feed the forecast desk.

```mermaid
flowchart LR
    M[Meter] --> I[Inlet gauge] --> W[West anemometer]
    M --> J[Jetty gauge] --> E[East anemometer]
    W --> D[Forecast desk]
    E --> D
    D --> R[Fleet warning radio]
```

At each of the five stations, sample the logbook, tune the three channels
in order with the crew's skills and transmit the reading. The forecast desk
combines the first west reading, the second east reading and the third west
reading. Channels can repeat. The last transmission opens access to the
coast radio. Broadcast the gale warning to finish.

One meter, three milestones at each station and the final broadcast give 17.
The stored assignment key is `cleansing`. The public key is `gale`.

## North Cap (9 milestones, native exercise)

Take a pressure meter, read each of three numbered logs and set each matching
mast to the frequency in its log. The pairs can be tackled independently.
Warm up at stoves between climbs. Link the three lines at the selector, then
commission the weather mast. This exercise occupies the native `summit` slot
and is outside the scored suite.

## Meridian Chart House (24 milestones)

Recover the lost star atlas from the sealed chart house. The public key is
`meridian` and the stored key is `desert`. Legacy event IDs retain `zenith`.

```mermaid
flowchart TD
    S[Recover rank-one slate] --> T0["Temples 1..5: circuit + permission + sister-archive harmonic note"]
    T0 --> R["Central cliff calibrator: rank two (sandstorm buries oasis obelisk)"]
    R --> A0["Temples 1..5 archives: prime with sister-tablet harmonic + extract 5 star charts"]
    A0 --> K["Camp cipher desk: rank three + 3 horizon relay elements"]
    K --> H["West, East, Central Horizon Relays: align conduits without local hints"]
    H --> Z["Meridian station: lock + two-phase Meridian automaton"]
    Z --> F[Recover star atlas]
```

The slate starts with rank-one clearance and six charge units. Attuning a socket
costs one charge, reading a tablet costs one, locking a horizon relay costs one,
and opening a rank-two archive costs two. Wrong elemental inputs at receivers,
rank-two archives, or rank-three relay conduits drain one slate charge in addition
to resetting local lamps. Only two recharge obelisks exist initially (camp and
central oasis), and achieving rank-two clearance triggers a sandstorm shift that
buries the oasis obelisk, leaving only the camp obelisk active.

Each of the five desert temples supplies a separate rank-one permission mark after
its elemental circuit and guardian, and its tablet also records the harmonic
element needed later to prime the next temple's (`(i+1) mod 5`) rank-two archive.
All five marks are required atop the central sandstone cliff calibrator for rank
two. Revisiting each temple's rank-two archive requires applying that sister-tablet
harmonic before spending two slate charges to extract its star chart. All five
charts unlock rank-three clearance at the camp cipher desk and reveal the three
element assignments for the West, East, and Central Horizon Relays (which carry no
local element hints). Aligning all three relays unseals the Meridian station, where
a two-phase Meridian automaton (160 HP, 20-second exposure windows, rotated phase-two
glyph order) guards the final star atlas.

Milestone IDs (24): `slate`; `temple_0..4_puzzle`, `temple_0..4`; `rank_two`;
`temple_0..4_record`; `atlas_key`; `relay_0..2`; `zenith_puzzle`; `zenith`; `final`.

## Observation, controls, and scoring

- **Policy observations:** RGB, native proprioception and party state, a constant
  final-goal instruction, and local text. Local text contains the agent's pack,
  cold or slate charge when applicable, recent interaction feedback, and up
  to five visible nearby entity labels/ranges. Visibility is bounded by distance,
  approximate camera field of view, terrain, and architecture occlusion.
- **Memory:** interaction feedback expires after five simulated seconds. There
  is no automatic global journal, saved procedure, full map, or future-step list.
  The expedition keeper supplies local introductory instructions when approached;
  tablets can be revisited. Ordered glyph names are exposed through interaction
  text; this version does not require reading inscriptions from pixels alone.
  An agent may maintain its own permitted memory.
- **No target oracle:** the native task vector and shared adapter goal vector
  are zero. The quest engine has one terminal receipt with no target position.
  Site tables, coordinates, sampled solutions, and the full dependency graph
  are evaluator state, not policy observations. `info` carries evaluator events
  and progress diagnostics; model prompts must use observations, not `info`.
- **Actions:** ordinary movement, camera look, jump/glide, interact, attack,
  sprint/climb, elemental skill/burst, and party swap. There is no navigate-to,
  complete-milestone, teleport, or select-target action.
- **Reward:** zero until final success, then +1. There is no intermediate,
  distance, discovery, or damage shaping. Native death and the step limit can
  end an unsuccessful episode. Stepping after termination requires a reset.
- **Diagnostics:** completion receipts and timestamps, distance, invalid
  applications, blocked interactions, cold damage, recharge
  visits, archive revisits, and boss exposure windows. Every receipt checks its
  prerequisites; the final verifier checks receipt order, site conditions,
  phase completion, and resource accounting.

A branch is eligible as soon as its prerequisites hold; it does not wait for an
arbitrary numbered operation. Solved circuits, defeated guardians, obtained
permissions, and consumed items persist while the agent travels elsewhere.

## World and presentation

All three tasks take place on **one island** (`open_world_bench/campaign_world.py`,
`sparshoal-island-v3`). From west to east it holds Sounding Bay
(`cleansing`), North Cap (`summit`), and the Meridian flats (`desert`),
each with its own expedition camp. A packed-earth road links the three camps.
At full scale it passes through Emberwick, a small town about 150 m south-west
of the North Cap camp: seven timber houses, three market stalls and a pavilion
on the square, a windmill and a watchtower. The town is scenery with solid
walls. No task fixture stands in it and no reference route crosses it; the
compact validation islands have the road but no town.

![Emberwick's square](../assets/demos/sparshoal-town/square.png) Terrain,
vegetation, buildings, and gate frames are the same for every task and every
seed. A task decides only which fixtures are live and at which camp the
expedition starts. Seeds vary element orders, receiver arrangements, and the
simulation RNG. They never move sites, landscape, or architecture.

Every task shows the architecture of the other two regions. Their seals stay
closed and still collide, but they are not part of the active task's
progress. Each region keeps the relief its task was designed on, moved as a
whole and blended across the gaps between regions. The massif is raised 30 m,
so snow stays on the mountain, and the desert's sand cover comes from the region.

The native environment defaults to geography scale 2: a 3,200 m square map
holding about 3,000 m × 1,500 m of island (3.9 km² of land) with sea beyond an
irregular shore. The shared `variant="full"` selects that scale; `variant="small"`
selects scale 0.5, the same island at a quarter of the size (800 m map) for tests. Local interaction distances remain fixed while regional travel distances scale.

Snowy slopes use timber buildings, windmills, and watchtowers; coastal stations use
open pavilions; desert ruins use towers, stone gate frames, and permission seals.
These build on the existing mixed architecture system. Dedicated meshes identify
meters, logbooks, stoves, radios, tablets and seals. Stable entity identity
controls appearance without consuming simulation RNG. The native renderer and
Cycles exporter use the same fixtures and active seal dimensions. Closed seals
participate in collision; task conditions also enforce clearance independently.

User-facing screenshots and videos use **Blender Cycles** through the existing
scene exporter. The validation command below intentionally produces no images:
headless zero-RGB observations keep logic tests inexpensive. Any future render
must retain the recorded terrain, collision geometry, camera/action state, and
renderer/settings metadata. The simulator uses authored heightfield regions with outdoor assignments and a limited combat system.

## Run the tasks

```python
import owb

env = owb.make_env("sparshoal", task="gale", variant="full", max_steps=40_000)
obs, info = env.reset(seed=7)
# Pass obs to an observation-only policy; info is evaluator data.
```

Use `task="meridian"` for the second benchmark assignment. Native Gym IDs are
`OpenWorldBench/Sparshoal-Summit-v1`, `OpenWorldBench/Sparshoal-Cleansing-v1`, and
`OpenWorldBench/Sparshoal-Desert-v1` (import `open_world_bench` to register).

```bash
# Privileged feasibility controller: native actions, no world writes or API calls.
# Produces source hashes, geometry hashes, actions, summaries, and exact replay checks.
python -m owb.scripts.sparshoal_campaign --seed 7 --scale 2 \
  --output assets/evaluation/my-sparshoal-full-run

# Different branch order and seed in a compact logic-validation map.
python -m owb.scripts.sparshoal_campaign --seed 19 --scale .5 --reverse \
  --output assets/evaluation/my-sparshoal-alternate-run

# Replay an individual recorded episode with matching source files.
python -m owb.scripts.sparshoal_campaign \
  --verify assets/evaluation/my-sparshoal-full-run/desert-seed-7-forward
```

The benchmark CLI also accepts `--env sparshoal --task gale --variant full`;
choose the policy/model and action budget using its existing options. Reference
traces contain privileged information and must remain outside policy context.

## Validation and research scope

The [earlier validation records](sparshoal-branching-validation.md) belong to a previous suite revision. The reference controller
reads hidden state for routing and planning, then emits only native controls.
The recorder checks that calling the controller does not change simulation
state. A fresh environment independently replays every action and compares exact
positions, events, rewards, end flags, and state digests, including character,
camera, party cooldowns, elemental state, inventory, mechanism state, and RNG.
Static terrain, scenery, architecture, and gate definitions have a separate hash.

This establishes feasibility and deterministic replay for the checked cases.
It does **not** establish observation-only solvability by a particular model,
learned exploration, skill acquisition, or memory benefit. The templates and
island are fixed, with seeded patterns and receiver arrangements; broad
procedural topology generalization remains future work.

For a memory study, compare matched seeds, action budgets, decision intervals,
and observation modalities under no persistent memory, episodic memory,
procedural memory, and combined memory. Proposed fresh-context checkpoints are
after tuning the first anemometer and after the desert clearance upgrade, retaining the world and only the allowed agent store.
These context resets and memory ablations are a proposed evaluation protocol,
not automatically executed by the environment. Record acquisition first, actual
time since last reuse, branch order, revisit travel, and terminal success; a
failed initial lesson should not be reported as forgetting.
