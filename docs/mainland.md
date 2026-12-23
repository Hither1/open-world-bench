# The shared mainland

Redpine Patrol and the Rivetcliff Freight surface are set on the same land. Both worlds are
built from one plan, [`owb/world/mainland.py`](../owb/world/mainland.py), so
their maps share a coastline, a low central heartland and the same ring of
regions around it. Each world keeps its own size, sites, roads and waterways.

![Plan, Redpine Patrol and Rivetcliff Freight surface](../assets/worlds/mainland/comparison.png)

*Top-down maps painted from each world's voxels; these are not Cycles renders.*

## What the plan fixes

The plan is written in coordinates normalised to the map (`u` east, `v` south,
both 0 to 1), so the 160 m Redpine Patrol world and the 1280 x 1408 m Rivetcliff Freight
surface read as the same map at different scales.

| Region | Where | Character |
|---|---|---|
| heartland | centre | low meadow basin with one flat-topped hill |
| frostcrown | southern edge | the highest relief, snow-covered |
| shelf | north-east | terraced sandstone tableland |
| greywall | south-east | bare quarry rock and gravel |
| reedmere | south-west | low, muddy marsh ground |
| westwood | north-west | wooded hills |
| downs | everywhere else | ordinary rolling ground |

The sea lies along the west, with a strip along the north-west, a bay in the
south-west corner, a cove in the north-east corner and a small bay in the east.
The plan has no seed: it is the same function in both worlds. Each world adds
its own seeded ridges, lakes and caves on top.

## How each world uses it

- **Redpine Patrol.** The plan reshapes the procedural terrain fields before the
  voxels are made (`mainland.shape_fields`): its coast replaces the
  generator's, the heartland settles toward the course level, the southern
  range rises, and snow, dry ground and woodland follow the regions. Relief
  between the roads is scaled and covered by region (`mainland.Relief`).
- **Rivetcliff Freight surface.** The surface had no sea. The plan's sea is laid on it
  at least 10 m from every trail, site, waterway and settlement
  (`mainland.flood_coast`), on a sealed bed so it cannot drain into the
  caverns. Relief is scaled and covered by region, and the keep is placed on
  the heartland hill. Only the one shared world uses the plan; Tempest and
  Restoration keep their own per-task worlds.

The plan does not move a site, road, canal or mechanism in either world. Where
a trail or site lies inside the plan's sea, the land wins and the coast bends
around it.

## Limits

- The two worlds do not share a river. Redpine Patrol keeps its authored river and
  the Rivetcliff Freight surface keeps its cargo waterways; both run down the west side,
  but they are not the same course.
- At 160 m the Redpine Patrol course fills almost the whole map, so its coast is a
  thin frame and its heartland hill is occupied by the kitchen and flow works.
- The reedmere and greywall regions show mainly on the Rivetcliff Freight surface; in
  Redpine Patrol most of that ground is course.
