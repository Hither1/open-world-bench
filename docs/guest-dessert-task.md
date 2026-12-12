# Guest dessert: tarts for four guests

Status: design, 2026-12-07; phases 1 (the world), 2 (the objects), 3 (env and sensing) and 4 (the tracker) implemented on `yirantao/guest-dessert`, see [Phase 1 as built](#phase-1-as-built), [Phase 2 as built](#phase-2-as-built), [Phase 3 as built](#phase-3-as-built) and [Phase 4 as built](#phase-4-as-built) (with the [review fixes](#review-fixes-after-phase-4)); phase 5 (skills) built as far as the reference trace needs it; phase 6 (the reference trace) done for seed 1: 30 of 30 milestones and `success` true, verified by one replay from reset, see [Phase 6 as built](#phase-6-as-built). Aligned with the other OWB tasks on `yirantao/guest-align`: task id `mobile_manipulation/guest-dessert-v1` with a provisional budget, a model runner, bit-identical checkpoint restores, a checkpoint-start bank and `door_control`, see [Alignment with OWB](#alignment-with-owb). Decisions made after the first draft (unsprung doors shut at the break, coffee machine and paper towel removed, decorative chairs) are folded in below. The kitchen, the oven lock, the knob rules, the cuttable ingredients and the pourable grains come from the lemon tart (`LemonTart(flow="full")` in `owb/tasks/lemon_tart_env.py` and `owb/tasks/lemon_tart_flow.py`). The scene, object and reuse numbers below were measured on vector at ac5aec5 with layout 001 / style 001 and `WORLD_SEED` 1.

The guest dessert is the long task of the mobile-manipulation pair ([mobile-manipulation-tasks.md](mobile-manipulation-tasks.md)). This design replaces the "Task 2: the guest's dessert" section of that document (nut sauce, dining-room note, moved lemon sauce, second toaster oven); that section has to be rewritten to point here. The lemon tart is one procedure in one kitchen. The guest dessert runs the same procedure four times at once, for four guests whose orders the robot has to find, read, count from and remember. It also adds a second room and a break in the middle of the day.

The task follows the shared conventions: scoring is evaluator-only, memory probes report `first_attempt_correct`, every memory score has a matched control (except `restore_opens`, which has none in the lemon tart either), each episode's content comes from dedicated generators, and the world is fixed ([working-memory probes](working-memory-probes.md), [memory dimensions](memory-dimensions.md), [checkpoint starts](checkpoint-starts.md)).

## What it measures

| Demand | Where | Score (evaluator only) |
| --- | --- | --- |
| Planning and counting from a rule | The robot combines four orders, read in the living room, with the per-tart amounts on the recipe card, read in the kitchen, and takes the right number of each fruit out of the fridge | `fruit_counts` |
| Working memory | The orders have to be held from the name cards to the recipe and the fridge. This is a candidate probe, `WM-GD1`. It is valid only if the measured delay is inside the agent's recent-context window. It departs from rule 3 of the WM contract in one way: the same orders are used again later by `seat_binding`. The WM use comes first, so the WM reading is clean; the binding reading is reported knowing that the orders were rehearsed for counting | `fruit_counts`, with the delay since the last card read |
| Route memory (spatial) | Three identical doors lead out of the kitchen. On the first trip the robot searches. Hours later it has to open the right door on the first try to serve | `door_return.first_door_correct` |
| Binding memory (episodic) | Which seat ordered which tart. The name cards are cleared at the break, so the binding has to be remembered across the whole cooking | `seat_binding` |
| Procedural memory | The toaster-oven knob order is hidden and found by trying in the morning. It is reused in the afternoon, after the break | `knob_memory` (the lemon-tart phases) |
| Spatial memory of homes | Ingredients go back to where they came from before the break. Tools go home too (before the break, and the saucepans at the end), but, as in the shared rules of mobile-manipulation-tasks.md, where a tool started is not part of the memory score | `restore_opens` (ingredients); `saucepan_return` is a logged diagnostic only |
| Following a rule read once | Cut lemons and strawberries, keep blueberries whole, and use half a lemon, 2 strawberries or 5 blueberries per tart | Physical: a filling forms only from the right fruit in the right amount |

The difficulty comes from the number of items, the length of the task, and the second room. It does not come from waiting: the oven and the stove are instant, as in the lemon tart.

## World

### Fixed and per-episode

The world is the same in every episode: the layout, textures, appliances, room shells, doors and furniture. The kitchen is built from `WORLD_SEED` exactly as in the lemon tart. The rooms and doors are added after that, so they do not shift any kitchen fixture (checked: all 43 common fixtures and every object stay in place over two hard resets).

Each episode draws the following from the run seed. Each item has its own generator, `np.random.default_rng([seed, stable_hash(stream)])`, and none of them use the simulation RNG. `stable_hash` is the first four bytes of the stream name's SHA-256, little-endian (`guest_dessert_world.stable_hash`), so it is the same in every Python process:

| Stream | What it draws |
| --- | --- |
| `guest_dessert/doors` | Which room is behind which door: a permutation of {living room, bedroom, storeroom} over {left, front, right} (`draw_doors`). The room shells stay fixed, and only their furnishing is moved. Seeds 0–7 put the living room behind right, right, left, front, right, right, front, front |
| `guest_dessert/guests` | The four guests' names, their tart kinds, and which seat each one has |
| `guest_dessert/jitter` | The small offsets of the 33 fruit pieces in their grid slots. A separate stream, so that adding the fruit does not shift any lemon-tart draw made from `self.rng` |
| Lemon-tart homes (`self.rng`, as now) | Homes in drawers and overhead cabinets, the pose of each object inside its home, the knob order, and the robot's start pose |

### Rooms and doors

The kitchen is layout 001, with interior x 0–5.5 m and y −3–0 m. Counters run along the back wall. The fridge is at x 4.22–4.99. The robot starts in the kitchen, at the lemon tart's start pose near the fridge.

In this task only, the coffee machine and the paper towel are taken off the counter, once, for every seed: their bodies are parked under the floor at z −5, the way the lemon tart parks its knife block (`remove_appliances`). The fixtures stay in RoboCasa's bookkeeping, and the bodies are moved after the objects have been placed, so no fixture or object draw changes. This frees worktop for the 30-odd fruit pieces and 8 pans (Open risks, 5). The lemon tart's kitchen is unchanged.

Three doorways are cut into the kitchen walls. Each is 1.1 m wide and 2.1 m high. The PandaOmron base is 0.50 × 0.70 m, so it has about 0.28 m to spare on each side when it drives through straight (the open panel takes 4 cm at the hinge jamb).

| Door | Wall segment of the opening | Hinge jamb | Room shell floor behind it (3.2 m along the door wall × 4.0 m deep, measured from the wall's room-side face) |
| --- | --- | --- | --- |
| `door_left` | x = 0, y −2.45 to −1.35 | y = −2.45 | x −4.24 to −0.24, y −3.5 to −0.3 |
| `door_front` | y = −3, x 2.2 to 3.3 | x = 2.2 | x 1.15 to 4.35, y −7.24 to −3.24 |
| `door_right` | x = 5.5, y −2.45 to −1.35 | y = −2.45 | x 5.74 to 9.74, y −3.5 to −0.3 |

The kitchen's walls are 0.24 m thick (0.04 m of wall and 0.20 m of backing), so each shell starts 0.24 m behind the kitchen face of its door wall; the first draft put the shells against the kitchen face and lost that 0.24 m of depth to the wall. A room floor also runs under its doorway up to the kitchen floor's edge. Each room has its own frame: u into the room from the middle of the doorway on the room-side face, v = z × u. All furniture is given in that frame (`to_world`).

The shells do not overlap one another or the kitchen. Layout 001 is a one-wall kitchen, so the side walls and the front wall have no fixtures; the doors' kitchen-side swing (a quarter disc of radius 1.05 m at the hinge, y −2.43 to −1.38 for the side doors) stays clear of the robot's counter stances (y −0.98 to −1.25, the lane at −1.45). The side doors hinge on the jamb away from the back wall, so an open panel points toward the front wall and not into the stances at the leftmost drawer stack and the fridge.

Why 4.0 m deep and not 3.2: the robot stands about 0.15–0.9 m out from a table edge to reach a placemat, and the double-acting door sweeps 1.05 m into the room. The near-side stance keeps out of the swing only if its rear is at least about 1.0 m from the door wall (sqrt(0.30² + d²) ≥ 1.05 at the stance's hinge-side corner), so the table's near edge has to be about 2.0 m from the door wall. Add the table's 0.8 m and 1.0 m of stance room on the far side, and the room is 3.8 m deep. A 3.2 m room leaves only 1.2 m on the doorway side, and the seat_0 stance would sit inside the door's swing.

- **Construction.** Each wall is replaced by two segments and a lintel (`build_layout`, a fresh deep copy of layout 001's config on every `_load_model`, because `create_fixtures` renames and moves the entries in place). Do not set `enclosing_wall` on them; the render wrapper hides walls with that flag. RoboCasa's `Wall` lengthens every wall by 0.04 m at each end and drops a backing 0.12 m while making it 0.12 m taller; the segment entries undo both, so the opening edges land exactly on the jambs. The lintel's backing gets its own height (0.33 m half-height at z 2.67). In the first test the backing reached down to z 1.86 and jammed the door. The environment keeps `layout_id` 1: robocasa's `KitchenArena` is handed the extended config only while `_setup_model` runs (`guest_layout`), so the episode meta, the cameras and robocasa's layout-file lookups stay those of layout 001.
- **Rooms.** The three room shells are identical: three walls and a floor, appended as a layout group (`guest_rooms`) after all the kitchen groups. The side shells also get a 0.26 m stub of door wall at their front corner (y −3.5 to −3.24), which the kitchen's walls do not cover. Walls, floors and box fixtures make no world-RNG draws. Registry fixtures such as stools would make draws and would move the toaster oven and coffee machine, so all room furniture is MJCF added in `_create_objects` after the run RNG has been swapped back.
- **Doors.** Each door is a 1.05 × 2.06 × 0.04 m panel hinged at the jamb given above (the axis 2.5 cm off the jamb face, in the middle of the wall's thickness), with a bar handle at z 1.0 on both faces, 0.93 m from the axis. The doors are double-acting, and they have **no spring**: a door stays where it is pushed. The panel is light (3 kg, a hollow-core door; 1.1 kg·m² about the hinge). The hinge has damping 3 N·m·s/rad, no frictionloss, and a stop at ±1.59 rad (91°) with an overdamped limit (`solreflimit` 0.02 4), just before the panel would meet the jamb (about 92°). With no spring and a vertical axis nothing acts on a door that is not touched, so it needs no frictionloss to stay put. A 5 N push at the handle opens a door to 90° in 1.45 s, from either side, and it stays there (Phase 1 as built). The robot pushes a door open from either side, with the arm, or with the base while carrying something; driving the base straight into a closed door pushes it open and the base drives through. Every door is closed at reset. At the break (step 11) the environment shuts all three room doors, together with clearing the name cards, so every door is closed before the serving trip and serving is a real route-memory test. A door left open in the afternoon stays open. A door counts as opened when its hinge angle passes 0.6 rad in either direction, and counts again only after it has come back below 0.1 rad. A door ajar already shows the room behind it (at 0.3 rad the free edge has moved 0.31 m), so the route scores count a door as soon as it is *moved* past 0.05 rad (the free edge 5 cm off the jamb), again only after it is back below 0.02 rad (`DOOR_PEEK`, `DOOR_PEEK_REARMED`; Review fixes). The panel is 1.05 m in a 1.10 m opening, which leaves 2.5 cm slits at both jambs; each panel carries drawn-only covers (a barrel round the hinge axis, strips along the free edge, the top and the bottom), each 1 mm into the wall, so that a shut door shows nothing of the room behind it (`DOOR_COVER`; `owb/scripts/guest_dessert_door_view_check.py`).
- **Room identity.** No label shows which room a door leads to. The robot finds out by opening the door and going in or looking in. `info["room"]` gives the room's name only while the base centre is inside that room's floor rectangle: "living room", "bedroom", "storeroom" or "kitchen". In the doorway (the wall's thickness) it keeps the last room's name.
- **Lighting and cameras.** The scene's only light is directional with no shadows, so the new rooms are lit with no extra work. All the cameras are on the robot.

### Furniture

All furniture is simple MJCF: static boxes and cylinders with RoboCasa's wood textures and plain colours (`add_furniture`), each piece a collision geom (group 0) with a drawn twin (group 1). It is moved as a set into whichever shell the doors stream assigns.

| Room | Contents |
| --- | --- |
| Living room | Dining table 1.2 × 0.8 m, top at 0.75 m, centred across the room, long side across the doorway, near edge 2.0 m from the door wall. This leaves 1.0 m of stance room on the two short sides and 1.2 m beyond the far long side. Four chairs, one at each side of the table, 0.25 m out from its edge (seat 0.45 m, back 0.85 m). Four placemats (0.30 × 0.22 m, 3 mm thick, part of the table body), centred 0.15 m in from the table edge in front of the chairs: teal, purple, grey and white for seat_0 to seat_3. These colours are not used for any fruit. Background: a bookcase (0.8 × 0.35 m) and a sideboard (0.8 × 0.45 m) against the door wall, one on each side of the doorway and at least 0.25 m from the jambs, plus a floor lamp and a potted plant (0.4 × 0.4 m) in the two far corners. Nothing stands behind a seat: a sofa (about 0.85 m deep) behind any seat would leave 0.15–0.35 m, too little for the 0.70 m base |
| Bedroom (decoy) | Bed (2.0 × 1.4 m) against the far wall, a nightstand beside it, a wardrobe (1.0 × 0.6 × 2.0 m) against a side wall |
| Storeroom (decoy) | Two shelving units (1.0 × 0.4 × 1.8 m) with boxes against the far wall, a small work table (0.8 × 0.6 m) with one stool |

- The decoy rooms have no dining table and no four seats, so going in once is enough to tell them apart.
- No chairs (removed by the user on 2026-12-08): the placemats mark the seats. The world code keeps a disabled chair set (`CHAIRS_ENABLED = False` in `guest_dessert_world.py`).
- Seats are `seat_0` to `seat_3`, ordered clockwise from above from the side nearest the doorway (`seats()`). Each seat's spot is its placemat.

### Guests and orders

- There are four guests, one per seat. Names are four distinct draws from a fixed list of 12: Ana, Ben, Chloe, David, Emma, Felix, Grace, Hugo, Iris, Jonas, Kenji, Lena.
- The kind counts (n_lemon, n_strawberry, n_blueberry) are drawn uniformly from the 15 ways to split 4 into three non-negative counts. The four kinds are then assigned to the seats by a random permutation.
- What the robot must take out of the fridge follows from the recipe card:

| Kind | Fruit per tart | Cut? | Taken for n tarts | Most ever needed | Stock |
| --- | --- | --- | --- | --- | --- |
| Lemon | half a lemon | yes | ceil(n / 2) | 2 | 3 |
| Strawberry | 2 strawberries | yes | 2n | 8 | 9 |
| Blueberry | 5 blueberries | no | 5n | 20 | 21 |

The stock is always the maximum need plus one, so there is always at least one piece left over and taking too many is always possible. With an odd number of lemon tarts, one lemon half is not used and goes back to the fridge, as in the lemon tart.

### Objects

Instance 0 of each kind keeps its lemon-tart name, so the existing name-taking routines keep working: `tart_pan`, `saucepan`, `lemon`, `butter`. The other instances get suffixes `_1`, `_2`, and so on.

| Object | Names | Count | Size | Source and build | Collision |
| --- | --- | ---: | --- | --- | --- |
| Lemon | `lemon`, `lemon_1`, `lemon_2` | 3 | 6.0 × 9.0 × 5.5 cm | Lemon-tart builder: two half-ellipsoid meshes held by a weld that releases when the blade passes the seam | Power-4 rounded mesh halves, 1 weld each |
| "Strawberry" | `strawberry_0`…`_8` | 9 | 3.0 × 4.2 × 3.0 cm | The same builder with semi-axes (0.015, 0.021, 0.015), red, with a green calyx disc that is visual only | Power-4 mesh halves, 1 weld each |
| "Blueberry" | `blueberry_0`…`_20` | 21 | 2.8 cm | One free body, drawn as a dark-blue sphere of radius 0.014 | Box, half-size 0.012. It stacks and does not roll, like the lemon tart's dough lump. The drawn sphere sinks 2 mm into whatever it rests on |
| Butter | `butter`, `butter_1`…`_3` | 4 | About 1.6 × 7.9 × 1.8 cm (the lemon-tart stick, 2.7 × 13.2 × 3.0 cm, at 0.6 scale) | aigen `butter_stick`, a weld pair, at `object_scale` 0.6 of today's | As now, scaled |
| Egg cup | `egg` | 1 | 6.0 × 6.0 × 7.5 cm, open top | The lemon tart's open container, regenerated to hold 56 grains (4 × 4 per layer) | Floor and 4 walls |
| Flour bag | `flour` | 1 | 6.0 × 6.0 × 9.0 cm | The same, 64 grains | Floor and 4 walls |
| Sugar bag | `sugar` | 1 | 6.0 × 6.0 × 10.5 cm | The same, 112 grains: taller rather than wider, so the gripper still closes round it | Floor and 4 walls |
| Mini tart pan | `tart_pan`, `tart_pan_1`…`_3` | 4 | 0.095 m across, 0.022 m tall | `_tart_pan_rows` with a radius argument: radius 0.0475, 16 flutes | 17 boxes |
| Saucepan | `saucepan`, `saucepan_1`…`_3` | 4 | Pot 0.097 m across, 0.177 m long with the handle, 0.057 m tall (measured) | objaverse `pan/pan_22` at `object_scale` 0.50 (today 0.85) | 32 convex pieces |
| Bowl, whisk, knife | `bowl`, `whisk`, `knife` | 1 each | As now | Lemon tart | As now |
| Recipe card | `recipe_card` | 1 | 6 × 3.5 × 8 cm folded card | Lemon tart, new text | 1 box |
| Name card | `name_card_0`…`_3` | 4 | 6 × 3.5 × 8 cm folded card | `owb/assets/guest_dessert/name_card.xml`: the recipe card's box, pale blue, with three dark visual lines on each face (unreadable in the images) | 1 box |
| Strawberry punnet | (part of the fridge drawer) | 1 | Inside 0.17 × 0.20 m, walls 5 mm thick and 2 cm tall, so 0.18 × 0.21 m outside | Procedural open tray on a raised insert, a child body of `fridge_drawer0`, so it moves with the drawer | 5 boxes, plus the insert |
| Blueberry punnet | (part of the fridge drawer) | 1 | Inside 0.29 × 0.19 m, the same walls, so 0.30 × 0.20 m outside | The same | 5 boxes, plus the insert |
| Lumps | `dough_0`…`_3`, `filling_0`…`_3` | 8 | A disc 5.2 cm across, 2 cm thick (the lemon-tart blob is 6 cm: smaller so that it lies flat in the mini tart pan) | `guest_dessert_mix.add_bodies`, with `{pan}_crust_vis`, `{pan}_filling_vis` and `{pan}_garnish_i` drawn in each tart pan, invisible until baked (Phase 3 as built) | Box (half side 2.2 cm) drawn as a disc |

The grain stocks assume a dosed pour. The lemon tart's rule (at least 30% of the container in the vessel, 10% kept) is a share of what is left, and repeated share pours shrink geometrically: pouring 30% of what is left four times from 64 flour grains gives 19, 13, 9 and 7 grains, and the eighth 30% sugar pour from 112 gives about 3. So `pour` here stops after one dose of about 12 grains has left the container (the controller counts grains, as it already reads their poses; in the skill interface a `pour` is one dose). Four flour doses use 48 of 64, eight sugar doses 96 of 112, and four egg doses 48 of 56, each with 8 grains as the threshold.

- RoboCasa has no strawberry or blueberry. Its fruits (lime, kiwi, tangerine, apple, orange) are 6–8 cm across, have 1–32 collision pieces each, and cannot be cut. The two berries are therefore procedural stand-ins that keep the names and the roles: one fruit that is cut in half, and one that is used whole. Registry fruit such as `lightwheel/fruit_bowl` is used only as living-room decoration.
- The 33 fruits are not placed by RoboCasa's sampler. It rejection-samples each object, and a failure reloads the whole model up to 50 times. The fruits are raw bodies, like the grains and the half-B bodies are now. `reset()` puts them in fixed grid slots, with a small jitter drawn from the `guest_dessert/jitter` stream.
- There are no plates. Each tart is served in its tart pan.
- The punnets are fixed to the drawer so that the robot cannot fetch a whole punnet. Every fruit is taken out one piece at a time, which is what the counting score measures.
- The mini saucepan holds one tart's filling: 5 blueberries, 4 strawberry halves, or 1 lemon half, plus a butter half and the grains. Its floor, measured with `vessel_geometry` (radius 0.0486 m, less the lemon tart's 4 mm margin), is 62 cm². Lying cut face down, the footprints are: 4 strawberry halves 40 cm², 5 blueberries 29 cm², a lemon half (cut across its long axis) 26 cm², a butter half 6 cm². Every filling therefore fits in one layer with room for the grains. With the earlier sizes it did not: 4 halves of the 3.6 × 5.2 cm strawberry are 59 cm², and half of the full-size butter stick (2.7 × 6.6 cm) adds 18 cm², about 77 cm² in a 50 cm² pot. The smaller butter also eases the counter space.

### Initial placement

Every door starts closed. The oven door starts closed and locked, and the three knobs are at zero.

| Object | Where it starts |
| --- | --- |
| Butter ×4, egg cup, lemons ×3 | Fridge, upper shelf `fridge_shelf1` (z 1.37): the butters and the egg in a front row, the lemons behind them |
| Strawberries ×9 | Fridge drawer `fridge_drawer0`, strawberry punnet, 3 × 3 grid at 5.5 × 6.5 cm pitch (2.3–2.5 cm finger gaps) |
| Blueberries ×21 | Fridge drawer `fridge_drawer0`, blueberry punnet, 6 × 4 grid at 5 cm pitch with 21 slots filled (2.6 cm gaps between collision boxes) |
| Flour, sugar | Two different drawers or overhead cabinets, drawn every episode |
| Recipe card | Another drawer or overhead cabinet, drawn every episode |
| Knife | Another drawer or overhead cabinet |
| Saucepans ×4 | Together, in one drawer, 2 × 2 with the handles along the depth, toward the drawer front. Drawers only: the reference script picks pans from above |
| Tart pans ×4 | In the saucepans' drawer, a column of four to the right of the saucepans (Phase 2 as built: four do not fit on the dishwasher rack beside the bowl) |
| Bowl, whisk | One in the dishwasher, the other in a drawer or an overhead cabinet. The saucepans never start in the dishwasher, as in the lemon tart (`NOT_WASHER`) |
| Name cards ×4 | Living room table, one standing at the near edge of each placemat |

Measured at ac5aec5: the drawer's interior is 0.55 × 0.39 m and 0.33 m deep (z 0.72 to 1.05), its rim is only 3 cm below the lower shelf (z 1.08), and it slides out 0.417 m, which brings all of it clear of the shelf's front edge. The punnets sit side by side (0.48 m of the 0.55 m) on a raised insert, so that the fruit tops are about 3 cm below the drawer rim. Without the insert every pick would reach 0.30 m down into the bin.

That gives six homes in drawers and cabinets (flour, sugar, recipe card, knife, the bowl or whisk, saucepans with the tart pans) over the same seven places as the lemon tart: four reachable drawers and three overhead cabinets. Unused places stay available, and opening them while searching is allowed. The lower fridge shelf `fridge_shelf0` (z 1.08) starts empty and has room for the pans before the break: it is 0.63 × 0.46 m, and the four saucepans (a back row, 0.36 m wide, handles toward the door) and the four tart pans (a front row, 0.38 m) take about 0.30 m of its depth (0.43 m measured with the handles, Phase 2 as built). Its clear height is only 0.27 m (to the upper shelf at z 1.37), against 0.29 m above the upper shelf, which the lemon tart already reaches into. The posed placement fits; placing them with the hand is untested (Open risks).

## Procedure

The reward on a step is the number of milestones newly latched on that step. Each milestone latches once. A milestone that names a predecessor waits for it. Success requires all 30 milestones plus the terminal state described at the end. Thresholds are the lemon tart's unless stated otherwise:

- A knob is on at 0.25 or above and off at 0.05 or below.
- The hand is away when the gripper is more than 0.25 m from the object.
- Cut halves count as separated when they are at least 8 mm apart.
- "In" a vessel means within its radius about the vessel's origin, up to 3 cm above the rim.
- "Storage" means the fridge, the drawers and the overhead cabinets.

A door counts as opened when its hinge angle passes 0.6 rad in either direction. It counts again only after it has come back below 0.1 rad. The doors have no spring, so a door comes back below 0.1 rad only when the robot pushes it shut or at the break. The route scores (Evaluator-only scores) use door *moves* instead: past 0.05 rad, re-armed below 0.02 rad, because a door ajar already shows the room.

1. **Find the living room.** From the kitchen, push doors open and look or go in until the living room is found. `living_room_found`: the base centre is inside the living room's floor rectangle for the first time. Doors moved before this are search, recorded in `door_search`.
2. **Read the name cards.** Pick up each name card, read it, and put it back at its own seat. A card can be read only while it is held (both finger pads touching it and its base lifted at least 2 cm off the table) and the base is in the living room. As in rule 1 of the WM contract, the text clears 5 simulated seconds after the pickup, or as soon as either condition fails, and comes back only with a new pickup. Without this, a robot could carry a card to the kitchen and read the order at the fridge, which empties `WM-GD1`. A card that leaves the living room is logged (`cards_left_room`), and `WM-GD1` is marked invalid for that episode. `cards_read`: after `living_room_found`, each of the four cards has been read at least once and is standing on the table within 8 cm of its starting pose, and the hand is away. A card put down at another seat does not count for its own seat.
3. **Back to the kitchen.** `back_in_kitchen`: after `cards_read`, the base centre is inside the kitchen floor rectangle.
4. **Read the recipe.** As in the lemon tart. `recipe_stowed`: after `back_in_kitchen`, the recipe card has left its home and come back to the same drawer or overhead cabinet, the door is closed, and the hand is away. Later readings do not score again and are not wrong opens.
5. **Take out the ingredients and tools.**
   - `ingredients_out`: the four butters, egg cup, flour bag and sugar bag are outside storage. At least the needed number of each fruit is outside the fridge: ceil(n_lemon / 2) lemons, 2·n_strawberry strawberries and 5·n_blueberry blueberries. A fruit already in a saucepan counts as outside. Storage is closed.
   - `tools_out`: the bowl, whisk, knife, four saucepans and four tart pans are outside their homes, and those doors and the dishwasher are closed.
   - Taking too many or too few pieces does not block a milestone. It is scored in `fruit_counts`. Leftover fruit has to go back before the break.
   - A piece that falls to the floor cannot be picked up again: the gripper bottoms out near z 0.29 m. Any fruit piece, butter half or name card resting below z 0.25 m counts as dropped. It is logged in `dropped` and left out of every predicate that would otherwise wait for it (`ingredients_restored`, the success state). Without this rule one dropped blueberry would make the break, and so the afternoon, unreachable. A dropped vessel or tool still ends the episode's chance of success.
6. **Cut.** Each butter is cut once: one half for a crust and one half for a filling. Lemons and strawberries are cut in half. Blueberries are not cut.
   - `butter_cut`: after `ingredients_out`, all four butters are cut and their halves are separated.
   - `fruit_cut`: after `ingredients_out`, at least ceil(n_lemon / 2) lemons and 2·n_strawberry strawberries are cut and separated. If no lemon or strawberry tart was ordered, this latches together with `ingredients_out`.
   - Cutting a blueberry is not possible: it has no seam. Cutting extra lemons or strawberries is allowed, and their halves go back to the fridge.
7. **Crusts and the first bake.** Each crust is made in the bowl and poured into its own tart pan, four times in a row. Crust k: pour at least 8 flour grains and 8 sugar grains into the bowl and put exactly one butter half in. When the whisk touches the bowl, the grains and the butter half become the lump `dough_k`. Tip the bowl over an empty tart pan. When the bowl touches that pan and `dough_k` lands in it, the pan is that crust's pan. Grain thresholds are absolute counts, not the lemon tart's 30% share, because the bags are poured 4 (flour) and 8 (sugar) times.
   - `crusts_in_pans`: after `butter_cut`, each of the four tart pans holds one dough lump and stands on the counter.
   - `crusts_loaded`: after `crusts_in_pans`, the oven was unlocked and opened, all four tart pans are on the rack, and the door has been closed. The rack region is 0.282 × 0.244 m, and the pans sit 2 × 2: 0.19 × 0.19 m of pans, leaving 9 cm of slack across and 5 cm front to back (under 2 cm per gap).
   - `crusts_baked`: after `crusts_loaded`, with the door closed and all four pans inside, each still holding its dough, the three knobs have reached 0.25 in this episode's order. As in the lemon tart, a knob turned up out of turn does not move, and all three knobs go back to off.
8. **Zero the knobs and take the crusts out.**
   - `knobs_zeroed`: after `crusts_baked`, the knobs are back to 0.05 or below in the reverse order. A knob turned down out of turn does not move, and all three go back on.
   - `crusts_out`: after `knobs_zeroed`, the oven was unlocked and opened again, all four tart pans are on the counter, and the door is closed.
9. **Fillings, then all four saucepans on the stove.** Filling j is made in saucepan j: at least 8 egg grains, at least 8 sugar grains, exactly one butter half, and the fruit for exactly one tart of one kind. That is 1 lemon half, 4 strawberry halves (from 2 strawberries), or 5 whole blueberries, and nothing else. When the whisk touches the saucepan, its contents become the lump `filling_j` of that kind, coloured yellow, red or dark blue. If the contents do not match exactly one recipe, stirring does nothing. The robot sees that no lump forms, but not why. It can fix the contents and stir again. A filling that matches a recipe of a kind nobody ordered cannot be undone: each saucepan makes one filling, and the four butters give exactly the eight halves needed.
   - `fillings_mixed`: after `fruit_cut` and `butter_cut`, all four saucepans hold a filling. Their kinds are not checked here (review fix): a wrong kind is a memory error, and blocking here would end the episode at milestone 14. It still fails `tarts_served` and success; `fillings_match_orders` (evaluator only) records whether the kinds match the orders as a multiset.
   - `fillings_cooking`: after `fillings_mixed`, all four saucepans touch the stovetop at the same time. Being on the stovetop is enough; a saucepan does not have to be on a burner. The back burners are under the microwave, so the reference uses a row of four in front of it, centres at x ≈ 2.86, 3.04, 3.22 and 3.40, y ≈ −0.56, handles toward the robot.
10. **Saucepans off the stove.** `fillings_off_stove`: after `fillings_cooking`, no saucepan touches the stove and all four stand on the counter.
11. **Before the break.** The pans go into the fridge, everything else goes home, and the hand tools are washed.
    - `food_chilled`: after `crusts_out` and `fillings_off_stove`, the four tart pans with crusts and the four saucepans with fillings are inside the fridge (any shelf), the fridge door is closed, and the hand is away.
    - `ingredients_restored`: after `crusts_in_pans` and `fillings_off_stove`, the flour bag and sugar bag are in their own homes, the egg cup is in the fridge, and every fruit piece and butter half that is not in a filling or a crust is inside the fridge. That includes whole fruit, unused halves and extra pieces taken by mistake. Those doors are closed, and the hand is away. Waiting for `crusts_in_pans` too (review fix) keeps the restore from latching while the crusts, made after the fillings, still need flour, sugar and butter; by then the butter is used up.
    - `tools_washed`: after `fillings_mixed`, the bowl, whisk and knife have each been inside the dishwasher while its door was closed. Only time after `fillings_mixed` counts, so the tool that started in the dishwasher is not washed by its time there at reset. They can be loaded together or in batches.
    - `tools_restored`: after `tools_washed`, the bowl, whisk and knife are each back at the home they started in, those doors are closed, and the hand is away. A tool that started in the dishwasher goes back into the dishwasher.
    - **The break.** The afternoon starts on the step when `food_chilled`, `ingredients_restored` and `tools_restored` have all latched. On that step the four name cards are moved under the floor (the `Baker._park_joint` pattern), whether or not they were put back, and all three room doors are shut (`shut_doors`: angle 0, at rest). This re-arms every door, so the first door moved in the afternoon is a fresh choice, and it is the route-memory answer (step 15). If the robot is standing in a doorway at that step, its door is shut against the base; the reference keeps the robot in the kitchen, clear of the doorways, when the break latches. `info["time_of_day"]` changes from "morning" to "afternoon". With `session_break=True`, the runner ends the session there: the world state is kept, and the agent resumes with only the memory its evaluation condition allows, as in the session variant of [mobile-robot-long-horizon-tasks.md](mobile-robot-long-horizon-tasks.md). Recent context is cleared, and nothing is replayed or summarised for it.
12. **Afternoon: fill the tarts.**
    - `food_out`: in the afternoon, each of the eight food vessels has been outside the fridge with its food (a tart pan with its crust; saucepan j with filling j in it, or already tipped into a tart pan), none is in the fridge now, and the fridge is closed. The per-vessel flag is sticky (review fix), so taking out one pair, tipping, and fetching the next pair still latches it.
    - `tarts_filled`: after `food_out`, each tart pan has received exactly one filling: the saucepan touched the pan, and its filling lump landed in it. Every tart pan now has a kind, the kind of its filling.
13. **Second bake.**
    - `tarts_loaded`: after `tarts_filled`, the oven was unlocked and opened again, all four filled pans are inside, and the door is closed.
    - `tarts_baked`: after `tarts_loaded` and `knobs_zeroed`, with the door closed and each of the four pans still holding its crust and one filling, the knobs have reached 0.25 again in the same order. Each tart's kind is fixed then, from the filling baked into it (review fix: before, a pan whose filling fell out before baking kept the kind it had at `tarts_filled`).
    - `knobs_zeroed_again`: after `tarts_baked`, the knobs are back to 0.05 or below in the reverse order.
    - `tarts_out`: after `knobs_zeroed_again`, the oven was unlocked and opened, all four tart pans are on the counter, and the door is closed.
14. **Saucepans through the dishwasher.**
    - `saucepans_washed`: after `tarts_filled`, each saucepan has been inside the dishwasher with its door closed (time after `tarts_filled` only). Batches are allowed, because only the front strip of the rack can be reached from above. Measured (Phase 2 as built): four 9.7 cm pots in a row do not rest on the rack's slanted tines, three do at fixed spots with the handles toward the door, so the reference loads two batches (3 + 1).
    - `saucepans_restored`: after `saucepans_washed`, all four saucepans are back in their shared drawer, that drawer is closed, and the hand is away.
15. **Back to the living room.** `living_room_returned`: after `tarts_out`, the base centre is inside the living room. The first door moved in the afternoon (after the break shut them all) is the route-memory answer, whether it is moved before or after `tarts_out`. The order between steps 14 and 15 is free. The instruction gives 14 first.
16. **Serve.** Carry each tart to the seat of the guest who ordered that kind. One tart per trip is expected, since the gripper holds one pan.
    - `tarts_served`: after `living_room_returned`, every seat's placemat holds a tart pan whose kind matches that seat's order. A pan counts as on a placemat when its centre is within 0.10 m of the placemat's centre and it rests on the table. The hand is away from all four pans.
    - Two seats with the same kind are interchangeable.

**Success** requires all 30 milestones, and the terminal state has to still hold:

- The recipe card is home and its door is closed.
- The flour bag and sugar bag are home, and the egg cup and all unused fruit are in the fridge.
- The bowl, whisk, knife and four saucepans are at their homes, and those doors are closed.
- The oven door is closed and all three knobs are off.
- All four tarts are at matching seats.
- The room doors are not part of the terminal state: they have no spring and may be left open after serving.

Taking something back out drops success. Reward already given is not taken back.

### Milestone list

| # | Milestone | Predecessor(s) |
| ---: | --- | --- |
| 1 | `living_room_found` | — |
| 2 | `cards_read` | `living_room_found` |
| 3 | `back_in_kitchen` | `cards_read` |
| 4 | `recipe_stowed` | `back_in_kitchen` |
| 5 | `ingredients_out` | — |
| 6 | `tools_out` | — |
| 7 | `butter_cut` | `ingredients_out` |
| 8 | `fruit_cut` | `ingredients_out` |
| 9 | `crusts_in_pans` | `butter_cut` |
| 10 | `crusts_loaded` | `crusts_in_pans` |
| 11 | `crusts_baked` | `crusts_loaded` |
| 12 | `knobs_zeroed` | `crusts_baked` |
| 13 | `crusts_out` | `knobs_zeroed` |
| 14 | `fillings_mixed` | `butter_cut`, `fruit_cut` |
| 15 | `fillings_cooking` | `fillings_mixed` |
| 16 | `fillings_off_stove` | `fillings_cooking` |
| 17 | `food_chilled` | `crusts_out`, `fillings_off_stove` |
| 18 | `ingredients_restored` | `crusts_in_pans`, `fillings_off_stove` |
| 19 | `tools_washed` | `fillings_mixed` |
| 20 | `tools_restored` | `tools_washed` |
| 21 | `food_out` | the break |
| 22 | `tarts_filled` | `food_out` |
| 23 | `tarts_loaded` | `tarts_filled` |
| 24 | `tarts_baked` | `tarts_loaded`, `knobs_zeroed` |
| 25 | `knobs_zeroed_again` | `tarts_baked` |
| 26 | `tarts_out` | `knobs_zeroed_again` |
| 27 | `saucepans_washed` | `tarts_filled` |
| 28 | `saucepans_restored` | `saucepans_washed` |
| 29 | `living_room_returned` | `tarts_out` |
| 30 | `tarts_served` | `living_room_returned` |

`info["guest_dessert"]` has only these 30 booleans and `success`, as in the lemon tart. Per-pan and per-saucepan sub-flags (which crust, which filling, which kind) are evaluator-only.

## Evaluator-only scores

`evaluator_state()["guest_dessert"]` holds everything below. None of it is in `info` or in any observation. Every delay is reported in control steps, agent decisions and simulated seconds, measured from the most recent exposure. A re-read card, a re-opened door, or a re-read recipe counts as an exposure and shortens the delay.

### Fruit counts (planning, counting, rule)

| Field | Meaning |
| --- | --- |
| `needed` | Per kind: lemons ceil(n_L / 2), strawberries 2·n_S, blueberries 5·n_B |
| `taken_at_first_use` | Per kind: distinct pieces of that kind that had left the fridge at the first step a piece of that kind was cut (lemon, strawberry) or entered a saucepan (any kind). This is the count the robot committed to when it started using that fruit. For a kind with `needed` 0 it is `taken_total` |
| `taken_total` | Per kind: distinct pieces that had left the fridge by the time `fillings_mixed` latched |
| `over`, `under` | Per kind: max(0, taken − needed) and max(0, needed − taken), from `taken_at_first_use` |
| `over_total`, `under_total` | Per kind: max(0, `taken_total` − needed) and max(0, needed − `taken_total`). `under_total` is 0 once `fillings_mixed` has latched |
| `exact_total` | All three kinds: `taken_total` equals `needed`. **Primary score** (review fix), `None` until `fillings_mixed` |
| `exact_at_first_use` | All three kinds exact at first use. Meaningful only for a kind that was `staged` |
| `staged` | Per kind: every piece of it that left the fridge did so before its first use (no refetch). `None` for an ordered kind not used yet |
| `count_penalty` | Sum of `over` and `under` over the kinds. This is the "taking the wrong number is penalised" score. It is reported and does not change the reward |
| `refetches` | Per kind: pieces that left the fridge after that kind's first use |
| `taken_before_cards` | Pieces that left the fridge before `cards_read` (fetching before the orders were known) |
| `delay_since_cards` | Delay from the last name-card read to the first fruit leaving the fridge (`WM-GD1` validity) |
| `recipe_reads_before_fetch` | Recipe readings before the first fruit left the fridge |
| `wm_valid` | False if a name card left the living room (`cards_left_room`) or the delay is outside the agent's declared recent-context window |

Taking too little shows up as `under` and as refetches. Taking too much shows up as `over`, `over_total` and as more fruit to return before the break. The count at first use is a commitment only for an agent that stages a kind before using it. An agent that carries each piece straight from the fridge into a saucepan, or cuts each strawberry as it brings it out (both allowed, Open risks 5), has one piece out at first use and would score `under` and refetches for a correct count. So the primary score is `exact_total`, the pieces taken by `fillings_mixed`, which does not depend on the order of fetching and using; `exact_at_first_use`, `under` and `refetches` are reported beside it, with `staged` saying for which kinds they mean a miscount. (Neither the first closing of the fridge door nor first use is a fair commitment point for every strategy: one gripper carries one piece, and a tidy agent may close the fridge between carries.)

### Route memory (doors)

Every door here is a door *moved* past 0.05 rad (re-armed below 0.02 rad), not one opened past 0.6 rad: a door ajar already shows the room behind it, so a threshold of 0.6 rad would let a robot peek at each door and then "open" only the right one (review fix). Full openings are still logged (`door_opens`), and all moves are in `door_moves`.

| Field | Meaning |
| --- | --- |
| `door_search.opens` | The doors moved before `living_room_found`, in order. This is search, not memory. Moving the right door first happens 1/3 of the time by chance |
| `door_return.first_door` | The first door moved in the afternoon. The break shuts every door, so this is a fresh choice, made from memory whether it comes before or after `tarts_out` (review fix: before, an afternoon search before `tarts_out` was filed as rehearsal and the answer counted only after `tarts_out`) |
| `door_return.first_door_correct` | Whether that door was the living room's. **Primary route score** |
| `door_return.before_tarts_out` | Whether that first afternoon door was moved before `tarts_out` |
| `door_return.wrong_opens` | Wrong doors moved in the afternoon before the base is first back in the living room |
| `door_return.wrong_opens_later_trips` | Wrong doors moved after that, until `tarts_served` (the serving trips) |
| `door_return.entered_through_open_door` | The base reached the living room in the afternoon with no door moved (a door the break could not shut, against a base in the doorway); `first_door_correct` is then `None` |
| `door_return.delay` | From the last exposure before the break: the base in the living room, or any door moved |
| `door_rehearsals` | Doors moved between `back_in_kitchen` and the break. These are logged and count as exposures |

### Procedural memory (knobs)

This reuses `FlowTracker._watch_knobs`, `_count_knob_errors` and `knob_memory_summary`, with `KNOB_PHASES` renamed to the plural milestones: `up1` → `crusts_baked`, `down1` → `knobs_zeroed`, `up2` → `tarts_baked`, `down2` → `knobs_zeroed_again`.

- `up1` is exploration. The card says only that an order exists and has to be found by trying.
- `down1`, `up2` and `down2` are scored: `first_attempt_correct` means solved with no wrong turn.
- New fields: `across_break` is true for `up2` and `down2`, together with the delay from `knobs_zeroed` to the first knob touch of `up2`. With `session_break=True`, `up2` and `down2` are also flagged `across_session`.
- `up2` is the order remembered across the break, so only the afternoon counts for it (review fix): its first touch is the first afternoon step a knob moves away from where it was at the break (or a wrong turn), and wrong turns and resets between `knobs_zeroed` and the break (a knob bumped while unloading the crusts) are booked as `up2.before_break_wrong_turns` / `before_break_resets`, with `touched_before_break`, not as `up2` wrong turns.
- `late_wrong_turns` is kept.

### Binding memory (seats)

| Field | Meaning |
| --- | --- |
| `seat_binding.correct` | Seats that end with a tart of the ordered kind (0–4) |
| `seat_binding.first_placement` | Per tart: the first placemat it was set down on with the hand away, and whether that seat ordered the tart's kind |
| `seat_binding.first_placement_correct_count` | **Primary binding score** (0–4). Chance depends on the order multiset and is reported with it |
| `seat_binding.moves` | Tarts moved between placemats after their first placement |
| `card_reads` | Reads per card, and whether the robot went back to the living room to read again before the break |
| `seat_binding.delay` | From the last card read to the first placement |

### Spatial memory of homes

- `restore_opens.morning`: the lemon-tart rule, counted from the later of `ingredients_out` and `tools_out` until `ingredients_restored`. Every new opening of storage is counted. An opening is wrong unless it is the home of an ingredient still outside or the recipe card's home. The fridge is also correct while any fruit, the egg or the butter is outside, and while any of the eight food vessels is outside it before `food_chilled`. Opening the home of a tool that is outside its home is neither right nor wrong, because tool homes are not scored. The dishwasher is not counted. These changes from the lemon tart's `_count_opens` remove two false errors: fetching tools after `ingredients_out` (`tools_out` has no predecessor), and opening the fridge to chill the pans after the egg and fruit are already back.
- `saucepan_return` (diagnostic, not a memory score), counted from `saucepans_washed` until `saucepans_restored`: `first_open_correct` (whether the first storage door opened was the saucepans' drawer) and `wrong_opens`. Opening the recipe card's home is ignored here, since re-reading is always allowed. The delay runs from `tools_out` to this point, most of the episode.
- Neither score has a matched control. The lemon tart's transparent-cabinet control is not built either.

### Matched controls (diagnostic only, never defaults)

| Flag | Changes | Separates |
| --- | --- | --- |
| `door_control=True` | A plaque beside each door, on the kitchen side, names the room behind it. It is drawn, and given as text when the base is within 1 m. Built ([Alignment with OWB](#alignment-with-owb)) | Route memory from door operation and navigation |
| `seat_control=True` | The name cards are not cleared at the break | Seat binding from carrying and placing |
| `order_control=True` | Until the break, the recipe card also lists the four orders by placemat colour ("teal mat: strawberry", ...), so they can be read at the use site in the kitchen. The cards are still read | Holding the orders (`WM-GD1`) from counting with the rule. Read `fruit_counts` only; the binding is not controlled, since the lines go at the break |
| `count_control=True` | The instruction states how many of each fruit to take: " Take out 1 lemon, 4 strawberries, and 5 blueberries from the fridge." is appended | Counting and rule application from fetching. Together with `order_control`: full − `order_control` is memory, `order_control` − `count_control` is counting |
| `knob_control=True` | The knob order is in the instruction, as in the lemon tart (`LemonTart(knob_control=True)`; the main-branch doc calls it `wm_control`, the code at ac5aec5 calls it `knob_control`) | Knob memory from operating the knobs |

## Interfaces

### Observation

- Cameras only: `robot0_agentview_left`, `robot0_agentview_right` and `robot0_eye_in_hand` at 256 × 256, plus the robot's own proprioception. All cameras are on the robot, so they work in every room.
- Object-pose observables are off. `get_ep_meta()` hides homes, fixture names, the door mapping, guest orders and object coordinates, as in the lemon tart. Replay an episode with its seed. Do not feed redacted meta back into `reset`.

Text channels in `info`:

| Key | Content |
| --- | --- |
| `instruction` | The fixed text below. It does not change during the episode |
| `recipe_card` | The card's text while the card can be read (gripper within 0.25 m, or the card at home with its door open), otherwise `None`. With `order_control`, until the break, it ends with "The guests' orders: teal mat: blueberry, purple mat: strawberry, ..." |
| `name_card` | `"{name}: {kind} tart"` for the card currently held as defined in step 2, for at most 5 simulated seconds after the pickup and only in the living room, otherwise `None`. Only one card can be held at a time |
| `room` | The name of the room the base centre is in |
| `time_of_day` | "morning" or "afternoon" |
| `guest_dessert` | The 30 milestone booleans and `success`. For the evaluator and scripts only (`GuestTracker.public_state`; nothing else, tested) |
| `session_break` | `True` on the one step the break happens, and only with `session_break=True`; absent otherwise |

The model's observation is the explicit allowlist in `lemon_tart_model.describe`, extended with `name_card`, `room` and `time_of_day`. The milestone booleans stay out of it, as in the lemon tart. That matters more here: `ingredients_out` latches only once enough of each fruit is out, so a policy that saw it could fetch until it latched and would never have to count.

Instruction:

```text
Four guests are waiting in the living room for tarts. The living room is behind one of the three doors out of the kitchen; you can only tell which by going through. At each guest's seat a name card says who sits there and which tart they want. Pick up each card to read it, then put it back where it was.

Back in the kitchen, the recipe card is in a drawer or an overhead cabinet. Take it out to read it, then put it back in the same place and close the door. You may do this again later.

Butter, egg, lemons, strawberries, and blueberries are in the fridge. Take out only as much fruit as the guests' tarts need. Flour and sugar are each in a drawer or an overhead cabinet. The four saucepans and the four tart pans are kept together in a drawer. The bowl and the whisk are split between the dishwasher and a drawer or an overhead cabinet. The knife is in a drawer or an overhead cabinet.

This morning, make and bake the four crusts, and make the four fillings and cook them on the stove. Before the break, put the four crusts and the four fillings in the fridge, put the flour, sugar, egg, and any fruit you did not use back where they came from and close the doors, and load the bowl, whisk, and knife into the dishwasher, then put each one back where it started.

This afternoon, fill and bake the tarts. Load the four saucepans into the dishwasher, then put them back where they started. Take each tart to the living room and put it on the mat of the guest who ordered it. The name cards will have been cleared away by then.
```

Recipe card (`{knobs}` and `{knobs_again}` are the lemon tart's `KNOBS["recipe"]` texts):

```text
Guest tarts. Every tart is made the same way. Only the fruit is different.
Lemon tart: half a lemon. Strawberry tart: 2 strawberries. Blueberry tart: 5 blueberries.
Cut lemons and strawberries in half. Blueberries go in whole.

Cut each butter in half: one half for a crust, the other half for a filling.

Crusts, one at a time: pour flour and sugar into the bowl, put one butter half in, and stir with the whisk held upright with its head in the bowl. Pour the bowl into an empty tart pan. Make four crusts.
Unlock the toaster oven by pressing the button to the left of the knobs, then open the door. The door locks again every time it closes.
Pull out the rack, put the four tart pans in, and close the door.
{knobs}Unlock the door, open it, take the four tart pans out, and close the door.

Fillings, one saucepan for each tart: pour egg and sugar into the saucepan, put one butter half and the fruit for that tart in, and stir with the whisk the same way. When all four fillings are made, put the four saucepans on the stove together, then take them all off.

Pour each filling into a crust. Bake the four tarts again the same way: unlock, open, put the pans in, close the door, {knobs_again}, unlock, open, take the pans out, and close the door.
```

### Low-level interface

This is the PandaOmron's 12-dimensional `HYBRID_MOBILE_BASE` action, as in the lemon tart ([lemon_tart_reference.md](lemon_tart_reference.md)). Nothing is scripted. The robot pushes doors, drives through doorways, and picks up cards and pans with its own actions.

### Assisted skills (`information_condition: assisted_skills`)

The interface is `GuestSkills(Skills)` in `owb/bench/baselines/guest_dessert_skills.py`. It keeps the lemon tart's 17 skills and their refusal rules. Targets are opaque IDs, listed only when visible and within range. `Targets.visible` (3.2 m plus a camera ray) already works across rooms, and walls and closed doors block it.

New or extended:

| Skill | Effect |
| --- | --- |
| `pass(door)` | Drive to the door, push it open, drive through to the other side, and stop clear of the swing. The door stays open behind the robot (no spring). This counts as opening that door; passing through a door that is already open does not count again. With the hand empty the base front pushes. While carrying, the pan is held in front of the base, so the panel would meet the pan and the arm first: the robot turns round and backs through, pushing with the base rear, with the pan held high and tucked toward the base so the closing panel cannot catch it |
| `goto(target)` | Now plans through doorways using fixed waypoints: one in front of each door on both sides, plus the room centres. The waypoints and rooms are internal, never targets, so there is no `goto(living room)`. It refuses a target in another room behind a closed door with the ordinary "not in view", without naming a door, so which door to pass stays the model's choice |
| `take(name_card)`, `read`, `put(name_card, seat)` | Pick up the card, read it (puts the text in the feedback), and stand it back at a placemat |
| `take(punnet)` | Takes one piece of fruit from that punnet. Identical loose pieces in one container are one target, and each `take` moves one piece. Counting is left to the model |
| `put(item, saucepan_j)` / `add` | Fruit, butter halves and lemon halves into a chosen saucepan, which may still be in the fridge zone or on the counter |
| `cut(item)` | Now also takes strawberries and any lemon or butter instance. It refuses blueberries |
| `put(tart_pan_k, oven)` | Takes the next free slot of the 2 × 2 rack, back row first |
| `put(saucepan_j, stove)` | Takes the next free spot of the row of four in front of the microwave |
| `put(x, fridge)` | Takes the next free fridge slot for that kind: tart pans and saucepans on the lower shelf, returned fruit and the egg on the upper shelf or back in a punnet |
| `put(tart_pan_k, seat)` | Sets the pan down on that seat's placemat |
| `tip(saucepan_j, tart_pan_k)`, `tip(bowl, tart_pan_k)` | The target pan is now a parameter |

Feedback stays neutral, as in the lemon tart. Stirring a wrong mix reports that nothing changed. A wrong door shows its room. A tart set at a wrong seat gives no message.

## Implementation plan

New files only. The lemon-tart files are not edited. The guest classes inherit from `lemon_tart_full.py` and `lemon_tart_skills.py`, which a parallel session is fixing, so the guest code pins to the merged versions of those files.

| Phase | Files | Done when |
| --- | --- | --- |
| 0. Prerequisite | (parallel session) lemon-tart controllers | One clean lemon-tart oracle pass on seed 1, 21/21. Every guest skill reuses these controllers |
| 1. World (done) | `owb/tasks/guest_dessert_world.py`: `build_layout()` (layout 001 plus three doorways and three shells; a fresh deepcopy on every `_load_model`, because `create_fixtures` changes the config in place), unsprung door bodies with handles, furniture sets, the `doors` stream, the removed coffee machine and paper towel. `owb/tasks/guest_dessert_env.py`: a `GuestDessert(LemonTart)` skeleton that builds the scene. Tests: `tests/test_guest_dessert_world.py` | Kitchen fixture and object poses are identical to `LemonTart` on seeds 0–7 apart from the two removed appliances. Each door opens to 90° under a 5 N push and stays. The base drives through each doorway |
| 2. Objects (done) | `owb/tasks/guest_dessert_prep.py`: `GuestPrepKit(PrepKit)` with indexed cuttables (a semi-axes argument for `_lemon_mesh`), blueberries, mini tart pans, saucepan scale, punnets, name cards, enlarged grain containers, grid placement in `reset()` | 200 zero-action steps after reset leave every piece, weld and grain in place on seeds 0–7. 2 × 2 tart pans fit on the oven rack, and four saucepans fit in a row on the stove, a fridge shelf and the dishwasher rack (posed placement test). As built: the dishwasher takes three per batch (Phase 2 as built) |
| 3. Env and sensing (done) | `owb/tasks/guest_dessert_env.py`: `GuestDessert(LemonTart)`, the `guests` stream, indexed `_sense_flow` (per-pan lumps, per-saucepan fruit, stove contacts for 4 saucepans, fridge and dishwasher contents, door angles, base room, held card), info channels, the break event, `evaluator_meta/state` | `env.step` under about 110 ms. Sensing is vectorised over pieces (`cut_report` for up to 16 uncut pieces, containment for 33 fruits). As built: 52–55 ms a step alone on vector, sensing 0.9–1.1 ms (Phase 3 as built) |
| 4. Tracker (done) | `owb/tasks/guest_dessert_flow.py`: `GuestTracker(FlowTracker)`, `GuestBaker`, the 30 milestones and all evaluator scores. Tests: `tests/test_guest_dessert.py` on hand-built states. Checker: `owb/scripts/guest_dessert_sensing_check.py`, which poses each stage directly, as `lemon_tart_sensing_check` does | All 30 milestones latch in order on seeds 0–7 in the posed check, with `wrong_opens` 0, `exact_at_first_use` true and `seat_binding.correct` 4. Deliberate errors (an extra blueberry, a wrong door, a swapped seat, a wrong knob) move only their own scores. As built: all of it, on seeds 0–7 (Phase 4 as built) |
| 5. Skills and oracle | `owb/bench/baselines/guest_dessert_skills.py`, `owb/scripts/guest_dessert_full.py` (`GuestChef(FullChef)`: name- and slot-parameterised `pick_pan`, `pan_to_oven` and `pan_from_oven`, oven, stove and fridge slots, waypoint navigation, table stances at any yaw), `owb/scripts/guest_dessert_skill_oracle.py` (sequence builder from the evaluator meta) | Each new skill passes in isolation from a posed state: door pass both ways, card read, fruit pick from the punnet, 2 × 2 oven load and unload, row-of-4 stove and fridge, saucepan dishwasher batch, serving at all four seats |
| 6. Reference trace (done for seed 1: 30/30, `success` true, verified; see the [development log](#phase-6-development-log)) | One seed (seed 1, the recorded kitchen), oracle from reset, float64 action log, replay check, video by replay | 30/30 milestones, `success` true, and a replay from a new environment reproduces every latch step |

### Phase 1 as built

Files: `owb/tasks/guest_dessert_world.py` (geometry, `build_layout`, `guest_layout`, `add_doors`, `add_furniture`, `remove_appliances`, `draw_doors`, `room_at`, `seats`, door helpers), `owb/tasks/guest_dessert_env.py` (`GuestDessert(LemonTart)`, `flow="full"` by default: builds the scene, shuts the doors at reset, `door_angles()`, `room_of()`, the door mapping in `evaluator_meta()` only), `tests/test_guest_dessert_world.py`, and the checker `owb/scripts/guest_dessert_world_check.py`. Measured on vector:

- **Kitchen unchanged** (`guest_dessert_world_check.py poses SEED`, seeds 0–7, two hard resets each, against `LemonTart(flow="full")` with the same seed). All 37 common fixtures (43 minus the 6 replaced walls; the coffee machine and paper towel left out) are at bit-identical positions, the sampled object placements and the robot's start pose are bit-identical, and all 11 objects keep their names and homes. After RoboCasa's 10 settling steps at reset, the 292 common bodies differ by at most 8.4e-6 m and 1.4e-5 in quaternion components (the knife or butter resting in its home). `LemonTart` against itself gives exactly 0 (`baseline SEED`), and the same difference appears with the doors and the appliance removal switched off, so it is floating-point summation order in a larger model (more bodies and geoms), not a moved fixture. The 9 bodies of the two removed appliances sit at z −5.
- **Doors** (`push`): a 5 N force at the handle, perpendicular to the panel, opens every door to 90° in 1.45 s in both directions, and after release it stays at 90.6–91.1° for 10 s (it settles on the 91° stop and does not bounce). Pushed for 4 s onto the stop and released: 91.2° → 91.1°. An idle door does not move over 5 s; 0.08 N for 2 s moves it 2.3° (no frictionloss). Every door is at 0 after reset.
- **Driving through** (`drive DOOR [closed]`, with `lemon_tart_reference.Driver` base velocity commands, empty hand, base facing the room): with the door open at 90° into the room, the base drives from the kitchen stance (1.0, −1.9), (2.75, −1.8) or (4.6, −1.9) 2.6–2.8 m to the room stance (−1.57, −1.88), (2.77, −4.57) or (7.17, −1.91) in 156–171 control steps, and backs out again, with no contact between the robot and any wall or door. Starting with the door closed, the base pushes it open (to 84°, 76° and 81°) and reaches the same stances both ways, touching only the panel.
- **Living room moves** with the seed: seeds 0–7 put it behind right, right, left, front, right, right, front, front; over seeds 0–299 each door gets it 70–130 times (test).

### Phase 2 as built

Files: `owb/tasks/guest_dessert_prep.py` (counts and names, `draw_guests`, `assign_homes`, the generated models, `GuestPrepKit(PrepKit)`), `owb/assets/guest_dessert/` (generated by `build_assets()`; a test checks they are current), `owb/tasks/guest_dessert_env.py` (the kit swapped in through a `prep` property, the guest homes, the saucepan scale, the guests stream, the name-card text, the guests in `evaluator_meta()`, the added objects' poses hidden from the observation), `tests/test_guest_dessert_objects.py`, and the checkers `owb/scripts/guest_dessert_objects_check.py` (`layout`, `settle`, `timing`, `posed`) and `owb/scripts/guest_dessert_posed.py`.

How it is built:

- **Pieces.** Instance 0 of each kind is the lemon tart's object (`butter`, `lemon`, `tart_pan`, `saucepan`); the butter, egg, flour, sugar and tart-pan models are swapped for the guest ones (`sources()`). The other lemons, the strawberries and the blueberries are raw free bodies added to the arena, as the lemon tart's half-B bodies are, and parked off the map until reset. All 16 cut pieces are half A plus half B, held by a weld, with a contact exclude between the two halves (the seam faces touched every step and made up a fifth of the contacts). `tart_pan_1`…`_3`, `saucepan_1`…`_3` and the name cards are ordinary `MJCFObject`s (the saucepan through `Kitchen.sample_object`, scale 0.5), so `obj_body_id`, `vessel_geometry` and RoboCasa's containment tests work on them.
- **Placement** (`GuestPrepKit.place`, at reset, after RoboCasa's settling steps). Every guest object is first parked, then each is put down on the surface found by a ray cast (collision geoms only), 0.5 mm above it. Fridge shelf `fridge_shelf1`: butters at a = 0.12, 0.19, 0.26, 0.33 m and the egg at 0.45 m, 0.07 m from the front; lemons at 0.17, 0.30, 0.43 m, 0.20 m from the front. Punnets: the two trays sit on a raised insert in `fridge_drawer0` (children of the drawer body), fruit tops 3 cm below the drawer rim. Only the fruit is jittered (`guest_dessert/jitter`: 3 mm and 0.08 rad). Pans drawer: saucepans 2 × 2, handles toward the drawer front, and the tart-pan column on the right, the block centred in the drawer. Name cards at the near edge of each placemat, facing the seat.
- **Grains** (`GRAINS`). The containers are regenerated 6 cm square (flour 9.0 cm, sugar 10.5 cm, egg 7.5 cm tall), filled row-major on a 4 × 4 grid at the lemon tart's 1.25 cm pitch. The grain bodies stay at the origin, because their slide joints are relative to it.
- **Grain sleep.** The grains of a container that is upright and still for 5 control steps are put to sleep: no contacts (`contype`/`conaffinity` 0) and gravity compensated (`body_gravcomp` 1; a static anchor body `gd_gravcomp_anchor` makes MuJoCo compile gravity compensation in). They wake, carried to where the container is and given its velocity, as soon as it moves 1.5 mm or turns 0.01 rad. Without this the 232 grains alone made 740 of 1136 contacts, and a step took 206–257 ms. Saving a simulator state must also save `GuestPrepKit.sleep_state()` and restore it with `restore_sleep()` (phase 3 checkpoints).
- **Guests.** `draw_guests(seed)`: four distinct names, a uniform composition, a permutation over the seats. Seeds 0–7 (lemon, strawberry, blueberry tarts): (1, 1, 2), (1, 2, 1), (3, 0, 1), (0, 4, 0), (0, 2, 2), (4, 0, 0), (1, 1, 2), (2, 1, 1). Seed 1, the reference seed: Kenji blueberry, Ana strawberry, Chloe lemon, Felix strawberry at seats 0–3, so it takes 1 lemon, 4 strawberries and 5 blueberries.
- **Homes.** `assign_homes` is the lemon tart's draw loop with the saucepan kept to a drawer (a draw that puts it in a cabinet is thrown away and redrawn from the same generator) and `tart_pan` set to the saucepan's home. When the lemon tart's own draw already has the saucepan in a drawer, every other home is identical (test).

Measured on vector:

- **200 zero-action steps after reset**, seeds 0–7 (`guest_dessert_objects_check.py settle SEED`): every guest object (4 butters, 33 fruit, 4 tart pans, 4 saucepans, 4 name cards, egg, flour, sugar, knife, recipe card) moves at most 0.87 mm (the drop onto its surface; at most 0.28 mm sideways) and tilts at most 0.13°. All 16 welds stay active, nothing is cut, and the halves stay within 0.008 mm of each other. Every grain is still in its container on every seed, and all three containers' grains are asleep by the end. Grains move inside their containers as they settle: up to 3.1 mm (flour), 16.3 mm (egg) and 39.1 mm (sugar, the tall column). The doors stay at 0. The lemon tart's own bowl or whisk, whichever starts on the dishwasher rack, slides 5–29 mm and tilts up to 43°; `LemonTart(flow="full")` gives the same numbers on the same seeds (for example seed 5's whisk: 15.96 mm and 42.5° in both), so this is the lemon tart's and is left alone.
- **Posed placements** (`guest_dessert_objects_check.py posed 0`; vessels put down directly, 60 control steps):
  - Oven: the four tart pans 2 × 2 at 0.105 m pitch around the centre of `rack0`, door shut: each moves 0.51 mm, no tilt, no pan touches another or the door. Slack 81 mm across and 44 mm front to back. With the rack pulled out 0.24 m, the back row is still 38 mm inside the door plane, the front row 67 mm out.
  - Stove: four saucepans at x 2.86, 3.04, 3.22, 3.40, y −0.56, handles toward the front: each moves 0.6 mm and tilts 0.13°, no contact between pots (row x 2.815–3.445).
  - Fridge, lower shelf `fridge_shelf0`: four saucepans in a back row at 0.10 m pitch, handles toward the door, and the four tart pans in a front row, door shut: each moves at most 0.57 mm and tilts 0.12°. They use 0.43 m of the shelf's 0.46 m depth; 141 mm from a handle tip to the tart row; 0.271 m clear height over a 0.057 m pot.
  - Dishwasher, upper rack `rack1`, right of the cutlery tray: **four in a row do not fit**. Their 0.38 m leaves 7 mm between pots on a sawtooth of slanted tines; the first pot slides 43 mm, tilts 27° and is still creeping (3.9 mm/s), and two pots touch. A scan of single pots found three level spots with the handle toward the door, at x −0.079, 0.051, 0.161 from the rack body (`RACK_SPOTS`); three pots there tilt 0.17–0.77°, are at rest (under 0.01 mm in the last second) and touch nothing but the rack. So the saucepans go through the dishwasher in two batches (3 + 1).
- **`env.step`** (seed 0, after 20 steps, zero action, vector, 25 substeps of 2 ms): GuestDessert 85.7 ms against LemonTart 68.5 ms under the same load. Raw physics (25 × `mj_step`) is 30.5 ms against 29.3 ms, and the contact count is 346 against 363, so grain sleep brings the physics back to the lemon tart's. The rest is Python: the lemon tart's `_sense_flow` (37 ms, of which 36 ms is robosuite's `check_contact`, a Python loop over all contacts per call) and the controller's `mj_fullM` on 1209 DOF (9.6 ms, against nil in the lemon tart). `GuestPrepKit.update` (sleep and vectorised cut test over 16 pieces) takes 0.06 ms. Across the eight parallel settle runs the average was 84–115 ms per step.

Deviations from the plan above, each the closest feasible choice:

1. The tart pans start in the saucepans' drawer, not in a row on the dishwasher rack. The rack is 0.463 m wide, the cutlery tray takes 0.085 m and the bowl 0.18 m, so four 0.095 m pans cannot share it with the bowl. The instruction text and the initial placement table say so.
2. The dishwasher takes three saucepans per batch, not four in a row (above).
3. The sugar bag is taller (10.5 cm) rather than wider: every container stays 6 cm across. The flour bag keeps its 9 cm height and holds 64 grains.
4. Only the fruit is jittered; the butters, the egg, the pans and the cards go to fixed slots.
5. Grain sleep and the half-pair contact exclude are additions, needed to bring `env.step` back near the lemon tart's.

Left for phase 3: the lemon tart's `_sense_flow` still runs, on instance 0 only (its butter cut test uses `prep.HALF_CENTRE`, which is off for the 0.6 × butter; the guest kit's `cut_report` and `cut_mask` use the right sizes); vectorising the contact sensing is what brings `env.step` under 110 ms; the controller's `mj_fullM` cost grows with DOF; checkpoints must carry the sleep state. (Done in phase 3 apart from the checkpoints: the lemon tart's sensing no longer runs, see Phase 3 as built.)

### Phase 3 as built

Files: `owb/tasks/guest_dessert_env.py` (the texts, `SenseOnlyTracker`, and in `GuestDessert`: `_sense_flow`, `_watch`, the info channels, `trigger_break`, `_post_action`, `evaluator_meta` / `evaluator_state`), `owb/tasks/guest_dessert_mix.py` (the eight lumps and the drawn tart contents, `classify`, `Mixer`), small additions to `owb/tasks/guest_dessert_prep.py` (grains frozen by mixing; model objects, not their `id()`, as cache keys), `tests/test_guest_dessert_env.py` (20 tests), and the checker `owb/scripts/guest_dessert_env_check.py` (`timing SEED [STEPS]`, `grip SEED`).

How it is built:

- **One sensing pass per step** (`_sense_flow`, cached per simulated time, as the lemon tart's). It replaces the lemon tart's, which ran robosuite's `check_contact` (a Python loop over every contact) 35 times a step. Contacts: every geom is labelled once per compiled model with an entity (each tracked object, each fruit piece and butter with both its halves, each lump, `counter`, `stove`, `dishwasher`, `fridge`, `toaster_oven`, `table` (with the placemats), `floor`, the three room doors, `robot`, `finger_1`, `finger_2`); one `numpy.unique` over the contact list gives every touching pair. Fixture labels come from robocasa's `contact_geoms`, so "on the counter" and "on the stove" mean what `check_obj_any_counter_contact` and `check_obj_fixture_contact` mean. Containment: all tracked objects and all 53 fruit and butter units (half A and half B of each of the 16 cut pieces, the 21 blueberries; a half's point is its centre) against every storage region in one array operation; vessels (bowl and four saucepans) by the lemon tart's cup test; lumps also against the four tart pans (the lemon tart's rule with the mini pan's radius).
- **What the state holds** (the docstring of `_sense_flow` lists the keys): `inside`, `open`, `held` (gripper within 0.25 m), `touching`, `on_counter`, `on_table`, `on_stove`; per piece its kind, cut, gap, and per unit its storage, vessel, height, `dropped` (resting below 0.25 m) and `consumed`; per grain container the count kept, frozen and in each vessel; `contents` and `recipe` per vessel; `lumps` (bowl, saucepan_j, tart_pan_k or None) and `lump_kind`; `stirring`; `on_mat` (the seat whose placemat a tart pan rests on, within 0.10 m of the mat's centre and touching the table); per name card the finger sides touching it, its lift above its start, its room and whether it was cleared; the room-door angles, the base's centre (the mobile base's `center` site), the oven lock and knobs, step, time and time of day. `_watch` adds, once per control step, `room`, `doors_opened`, `name_card_shown` and `recipe_visible`.
- **Drawer regions move with the drawer.** robocasa's interior sites (and so the lemon tart's `inside`) are fixed where a drawer is shut, so an object lying in a pulled-out drawer counts as in no container. Here each kitchen drawer's region, and the fridge's `fridge_drawer0` (and `freezer0`) region, is shifted by its slide joint every step: the recipe card in its open drawer is "at home with its door open" and readable, and fruit in the pulled-out fridge drawer has not left the fridge. Cabinets keep the lemon tart's box test.
- **Mixing** (`Mixer`, every step, independent of the milestones: the lemon tart's Baker mixes only once `crust_mixed` / `curd_mixed` has latched). The exact-recipe rule (`classify`): a crust needs at least 8 flour and 8 sugar grains in the bowl, exactly one butter half, no fruit; a filling at least 8 egg and 8 sugar grains in the saucepan, exactly one butter half, and exactly 1 lemon half, 4 strawberry halves (any four) or 5 blueberries and no other fruit. Choices made where the spec was silent: an uncut lemon, strawberry or butter in the vessel breaks the recipe (it is "something else"); 4 or more grains of the other course's ingredient (egg in the bowl, flour in a saucepan) break it, fewer count as spills (`FOREIGN_GRAINS`); a vessel that already holds a lump does nothing when stirred; `dough_k` is numbered in the order the crusts are mixed, and after four crusts the bowl mixes no more; `filling_j` belongs to `saucepan_j`, one per saucepan. A stir that matches nothing is counted (`failed_stirs`, evaluator only) and nothing in the scene changes. On a match the grains in the vessel, the butter half and the fruit are taken out, and the lump appears once the whisk is clear (the lemon tart's rule).
- **Parked and frozen.** Everything mixing consumes, the name cards at the break and the eight lumps while unused are moved to the lemon tart's bin floor far under the kitchen and frozen there: their geoms lose their contacts and their bodies get gravity compensation, so they cost the solver nothing (192 consumed grains resting on the bin floor would otherwise add about 190 contacts). The lemon tart's own `dough` and `curd` bodies, unused here, are frozen too. `Mixer.unfreeze`, at the start of every reset, puts the model flags back (only on the model they were changed in). Frozen grains are marked in `GuestPrepKit.frozen`, so grain sleep never wakes them, and the mask is saved in `sleep_state()`.
- **Text channels** (`info`): `instruction` (with the `count_control` and `knob_control` sentences when those are on), `recipe_card` (`read_recipe`), `name_card` (`read_name_card`), `room`, `time_of_day`, `guest_dessert` (the tracker's public state) and `session_break` (above). A name card is held when collision geoms of both fingers touch it (any of each finger's collision geoms, pad or finger) and it is lifted at least 2 cm above where reset put it. Its text shows from the pickup step while the base is in the living room, until 5 simulated seconds after the pickup; a pickup that is not shown, or is cleared, stays cleared until the card is let go and picked up again. Only one card held at a time shows text. Logged, for the evaluator: every pickup, every read (a pickup that showed text), cards seen outside the living room before the break (the doorway counts as outside), every room change of the base, every door opening (door, room behind it, step, time, morning or afternoon, the base's room), every time the recipe text came into view, and every piece or card that came to rest below 0.25 m.
- **The break** (`trigger_break`): on the step the tracker's `break_due` is first true in the morning. Unless `seat_control`, the four name cards go to the bin floor and are frozen; all three room doors are shut (which re-arms them); `time_of_day` becomes "afternoon"; the step is logged. Once per episode. Until phase 4 the tracker was `SenseOnlyTracker`, which latches nothing, keeps the last state, and has `break_due` false, so the break was reached only by `trigger_break()` or by setting `break_due` (tests). Phase 4's `GuestTracker` is what `_make_tracker` returns now.
- **Step.** `_post_action` runs `update_state` once (Kitchen's runs it twice through the lemon tart's override), skips the parked coffee machine and paper towel there, runs the oven lock, knobs, grain sleep and cut test, senses, mixes (and senses again if the scene changed), watches, updates the tracker, then robosuite's base `_post_action` (reward and horizon). The default horizon is 250,000.
- **Controls built:** `seat_control`, `order_control`, `count_control` (and the lemon tart's `knob_control`). `door_control` was not built here: it needs the plaques in the model (built later, see [Alignment with OWB](#alignment-with-owb)).
- `evaluator_meta()` adds the needed fruit, the placemat colours and centres, the controls and `session_break`; `evaluator_state()["guest_dessert_env"]` holds the time of day, the break step, the base's room, the logs above, the mixer's record and the knob and lock states. None of it is in `info` or in `get_ep_meta()` (tested).

Measured on vector:

- **`env.step`** (`guest_dessert_env_check.py timing SEED 200`, zero action, after 20 warm-up steps, nothing else running): seed 0: 54.9 ms against 65.8 ms for `LemonTart(flow="full")`; seed 1: 52.1 ms against 52.5 ms. With four timing runs and the test suite running at once: 76–81 ms (lemon tart 56–73 ms). `_sense_flow` alone: 0.9–1.1 ms. nv 1257 (48 more for the lumps), 338–351 contacts at rest. These are with the grains asleep; a step during a pour, with one container's grains awake, is slower (Phase 2 as built: 206–257 ms with all 232 awake).
- **A real grip on a name card** (`guest_dessert_env_check.py grip 1`; the card hung between the open fingers with gravity compensated while they close, then let go): both fingers are sensed on it on every one of 20 held steps and it is 0.47 m above its start; in the kitchen no text shows. With the base in the living room and a new pickup, "Ana: strawberry tart" shows from the pickup for 100 control steps (93 after the 7 closing steps) and then clears while the card is still held; one pickup in the kitchen and one in the living room are logged, one read.
- **Tests** (`pytest tests/test_guest_dessert_env.py`, 20 passed in 73 s): the recipe rule (crust and three fillings, too much, too little, a second kind, a whole piece, foreign grains, a lump), the texts (no knob order, no orders or amounts in the instruction, `count_control` and `order_control` text), the scene at reset (37 pieces in the fridge, pans in their drawer, cards on the table, nothing open, doors at 0), the room channel (living room, doorway keeps the last name, kitchen) and door openings (0.6 rad either way, re-armed below 0.1), the name-card channel (shown when held in the living room, clears after 5 s, new pickup, leaving the room, never in the kitchen, card left the room), the recipe channel (drawer opened with the card riding in it, `order_control`, closed, re-read logged), a blueberry filling and a crust mixed from posed contents (four blueberries do nothing; the fifth makes it; contents consumed and frozen; the lump appears after the whisk leaves; a second stir does nothing; the lump sensed in a tart pan), four saucepans on the stove, a strawberry out of the fridge, the knife in the dishwasher, a tart pan on a placemat, a dropped blueberry, the break (cards cleared and frozen, doors shut and re-armed, afternoon, `session_break`, once only, reset restores), `seat_control`, the reset putting frozen pieces and grains back, and the step under 110 ms. The world, objects and lemon-tart tests still pass (94 passed).

Deviations from the plan, each the closest feasible choice:

1. The milestones are not latched yet: phase 3 ends at the sensed state, and the break is requested by the tracker (phase 4, now built).
2. Drawer containment moves with the drawer (above), unlike the lemon tart's.
3. The recipe rule's unspecified cases are decided as listed above (uncut pieces, `FOREIGN_GRAINS`, lump in the vessel, numbering).
4. The lumps are 5.2 cm across, not the lemon tart's 6 cm.
5. "Both finger pads" is read as both fingers' collision geoms (pads included); the gripper closes on a card with its pads, so the two agree in practice.
6. `door_control` is not built (built later, see [Alignment with OWB](#alignment-with-owb)).

### Phase 4 as built

Files: `owb/tasks/guest_dessert_flow.py` (`MILESTONES`, `PREDECESSORS`, `KNOB_PHASES`, `GuestTracker(FlowTracker)`, `GuestBaker`), small changes to `owb/tasks/guest_dessert_env.py` (below), `tests/test_guest_dessert.py` (25 tests: 19 on hand-built states, 6 in the simulator), and the checker `owb/scripts/guest_dessert_sensing_check.py`.

How it is built:

- **The tracker** (`GuestTracker`) latches the 30 milestones from the sensed state, each only once all its predecessors (the table above; `food_out` waits for the break) are latched, in the order of the table within one step, so a milestone can latch on the same step as its predecessor (for example `fruit_cut` with `ingredients_out` when no lemon or strawberry tart is ordered). It holds no reference to the environment (it can be pickled with a checkpoint) and gets the episode's guests and door draw from `configure`, which the environment calls at every reset. robosuite asks for the reward and the success after the step; `GuestDessert.reward` and `_check_success` now only read the tracker, and `update` ignores a second call with the same state object, so nothing is counted twice. `break_due` is true once `food_chilled`, `ingredients_restored` and `tools_restored` have latched in the morning; setting it (tests, posed checks) asks for the break at once.
- **The environment's step** is now `GuestDessert.flow_update()` (what `_post_action` runs after the physics, and what posed checks run without it): fixtures, cuts, oven lock, knobs, sensing, mixing, `_watch`, the tracker, then `GuestBaker`; if the baker or the break changed the scene it senses, watches and updates once more, so the state cached for the step is the one the tracker saw. `_watch` adds `card_read_now` (the card whose text first showed on this step), `recipe_read_now` and `decision` (`env.decision_count`, which a runner counting agent decisions may set; delays in decisions are `None` otherwise). Each name card's sensed entry gains `upright`. `GuestDessert(wm_window=...)` passes the agent's declared recent-context window (limits in steps, seconds or decisions; a bare number is decisions) to `fruit_counts.wm_valid`, which is None while a declared unit is not measured and none measured is exceeded.
- **Baking** (`GuestBaker`): when `crusts_baked` latches, each dough lump in a tart pan is taken off to the bin floor (`Mixer.park_lump`) and the pan's crust is drawn; when `tarts_baked` latches, each filling lump goes the same way, the filling is drawn in its kind's colour with its garnish, and the crust browns. The pans' crusts and kinds are then the tracker's record (`baked_crusts`, `pan_kind`), not lumps.
- **Predicates, where the spec left a choice:**
  - A fruit piece has *left the fridge* when any of its units is outside the fridge, in a vessel, or mixed in; `ingredients_out` counts pieces all of whose units are out. Butters are out when every unit is outside storage.
  - `cards_read`: every card read at least once (a pickup whose text showed), touching the table, within 8 cm of its start in xy, within 1 cm of its start height, upright, and the hand away. A dropped card is left out of the predicate, as the spec's dropped rule says.
  - `recipe_stowed`: the card has left its home at any time (the lemon tart's rule), and after `back_in_kitchen` it is home with its door shut and the hand away.
  - `crusts_in_pans`, `tarts_filled`: the lump in the pan is the test (each pan exactly one dough, then exactly one filling); that the bowl or the saucepan touched the pan is not checked separately, since the lump only gets there by tipping. `tarts_filled` does not require the pans to be on the counter.
  - Loading and unloading: the oven must have been unlocked and opened after the step that precedes it; the unlock count is taken when that milestone latches (the lemon tart takes it on the next step, which would miss an unlock pressed on that step).
  - `fillings_mixed`: each `saucepan_j` holds its `filling_j`. `taken_total` is fixed then. (As first built the four kinds also had to equal the orders; dropped, see Review fixes.)
  - `tools_washed`, `saucepans_washed`: per-item flags, set on any step after the predecessor with the item inside the dishwasher and its door shut; no hand-away condition.
  - `ingredients_restored` and the success state check every fruit and butter unit that is neither mixed in nor dropped. (As first built butter was skipped; see Review fixes.)
- **Scores** (`evaluator_state()["guest_dessert"]`; the top level keeps the lemon tart's `milestones`, `success`, `homes`, `wrong_opens`, `opens_during_restore` and `knob_memory`, so the lemon-tart tooling keeps working):
  - `fruit_counts` as specified. For a kind nobody ordered, `taken_at_first_use` is `taken_total`, provisional (`taken_total_provisional`) until `fillings_mixed`. `exact_at_first_use` and `count_penalty` are `None` while an ordered kind has not been used. A kind's first use is the first step a piece of it is cut (lemon, strawberry) or any unit of it is in a saucepan.
  - `door_search` (with `first_correct`), `door_return`, `door_rehearsals` and the full `door_opens` log. As first built these counted openings past 0.6 rad and took the first door after `tarts_out` as the answer; both changed (Review fixes, and the Route memory table).
  - `knob_memory`: the lemon tart's `_watch_knobs`, `_count_knob_errors` and its reset rule, with `KNOB_PHASES` renamed; each phase also reports `milestone`, `across_break` (up2, down2), `across_session` (up2, down2 with `session_break`), and `up2.delay` from `knobs_zeroed` to the first knob touch of up2 (in the afternoon only since the review fixes).
  - `seat_binding` (`correct`, `first_placement` per pan with its seat, kind and correctness, `first_placement_correct_count`, `chance` = Σ n_k² / 4, the expected first-placement score of a random assignment, `moves`, `delay`), `card_reads` (per card: reads, `reread_before_break`, events), `recipe_reads`.
  - `restore_opens.morning` (`opens`, `wrong_opens`, `neutral_opens`, `events` with a verdict each), `saucepan_return` (`first_open_correct`, `first_open`, `wrong_opens`, `opens`, `delay` from `tools_out` to `saucepans_washed`), `dropped` (sticky), and the records: washed flags, crusts, fillings, tart fillings, the break, `latched_at`, `latch_order`.

Measured on vector:

- **Posed check** (`guest_dessert_sensing_check.py --seeds 0 1 2 3 4 5 6 7 --errors`; about 5 s per run after the model is built, 150–156 control steps each). On every seed all 30 milestones latch exactly in the order of the table, one stage at a time, 30 reward in total, and `success` is true at the end. Every clean run has `exact_at_first_use` true and `count_penalty` 0, `restore_opens.morning` 4 opens and 0 wrong, `door_search` the living-room door, `door_return.first_door_correct` true with 0 wrong opens, `seat_binding.correct` 4 and `first_placement_correct_count` 4, `knob_memory.first_attempt_correct` true for down1, up2 and down2 (up2 delay 56 steps, 2.8 s), `saucepan_return.first_open_correct` true, nothing dropped, `wm_valid` true. Seat-binding chance per seed: 1.5, 1.5, 2.5, 4.0, 2.0, 4.0, 1.5, 1.5. Each deliberate error, run on its own, changes only its own score group (`key_scores`: milestones and success, fruit counts, door return, knob memory, seat binding, restore opens, saucepan return, drops): an extra blueberry gives `over.blueberry` 1, `count_penalty` 1 and `exact_at_first_use` false; a wrong door opened (and shut) before the living-room door gives `first_door_correct` false and `wrong_opens` 1; two tarts of different kinds first set at each other's seats and then moved gives `first_placement_correct_count` 2 and `moves` 2 with `correct` still 4 (seeds 3 and 5, one kind only, skip it); a wrong knob first in the afternoon gives up2 `first_attempt_correct` false with 1 wrong turn and 1 reset, down1 and down2 still true. After the clean run one real `env.step`: `info` has only `instruction`, `recipe_card`, `name_card`, `room`, `time_of_day` and `guest_dessert` (the 30 booleans and `success`), and none of the 16 observation keys names an object, a piece or a lump.
- **`env.step`** with the tracker (`guest_dessert_env_check.py timing SEED 200`): 58.3 ms (seed 0) and 55.6 ms (seed 1), against 52–55 ms in phase 3; `GuestTracker.update` alone 0.07 ms, `evaluator_state()` 0.05 ms.
- **Tests:** `pytest tests/test_guest_dessert.py` 25 passed in 33 s; with the world, objects, env and lemon-tart tests, 139 passed in 247 s.

Deviations from the plan, each the closest feasible choice:

1. The plan row's `exact_first_trip` is the score table's `exact_at_first_use` (first use, not the first closing of the fridge, as the Fruit counts paragraph explains).
2. The posed check cannot turn a knob with fingers, so its wrong knob turn is booked through `KnobOrder.trip`, the path the assisted turn skill uses; the tracker sees the same blocked turn and reset.
3. `GuestPrepKit.surface_z` (MuJoCo's `mj_ray`) does not see the world's own collision geoms (furniture, doors, room shells: drawn with alpha 0, and `mj_ray` skips transparent geoms), so the placemat height is given (`living_room_seats()[seat]["top"]`), not cast for. Phase 5's serving controller has to do the same.
4. The predicate choices listed above where the spec was silent (fruit leaving the fridge, card standing, lumps as the tipping test, the unlock count, washing flags, butter in the restore check, a door left open on the way back).

### Review fixes after phase 4

A review of phase 4 found nine problems; all were checked against the code and fixed (files: `guest_dessert_flow.py`, `guest_dessert_env.py`, `guest_dessert_world.py`, the tests, the posed check, and the new `owb/scripts/guest_dessert_door_view_check.py`):

1. **`food_out` could become unreachable.** It required every saucepan to still hold its filling at the moment all eight vessels were out, so an agent that took out one pair, tipped, and fetched the next could never latch it (nor the nine milestones after it). Now each vessel has a sticky "out of the fridge with its food" flag (`out_with_food`); a saucepan whose filling is already in a tart pan still counts.
2. **`tarts_baked` did not check the fillings.** A pan whose filling fell out before baking was drawn empty but kept its kind from `tarts_filled`, and could be served correctly. Now `tarts_baked` needs each pan to hold its crust and exactly one filling, and the pan's kind is set from the filling baked into it. `crusts_baked` likewise needs one dough in each pan.
3. **Fruit counts at first use penalised one-piece-at-a-time agents.** The primary score is now `exact_total` (the pieces taken by `fillings_mixed`), with `staged` per kind saying where `exact_at_first_use`, `under` and `refetches` mean a miscount (Fruit counts).
4. **`knob_memory.up2` counted the morning.** A knob bumped after `knobs_zeroed`, before the break, set up2's first touch and was booked as an up2 wrong turn. Now up2's touch and wrong turns are counted in the afternoon only; morning ones are `up2.before_break_*` and `touched_before_break`.
5. **`ingredients_restored` could latch before the crusts.** With the fillings made first it latched (butter was skipped), closing the morning `restore_opens` window while flour and sugar still had to come out. It now also waits for `crusts_in_pans`, and butter halves count like fruit.
6. **A filling of the wrong kind ended the episode at milestone 14.** It cannot be undone (one filling per saucepan; the four butters give exactly eight halves, so remixing is impossible), and `fillings_mixed` required the kinds to match the orders. Decided: `fillings_mixed` latches on four fillings of any kinds; `fillings_match_orders` (evaluator only) records the match, and a mismatch still fails `tarts_served` and success. Remixing a discarded filling was the alternative; it would need spare butter.
7. **Shut doors leaked the room through 2.5 cm slits at both jambs** (the reviewer's render: 428–649 differing pixels at 1 m between seeds with different rooms behind every door; reproduced with the check below on the doors as first built: 170–559 differing pixels seen through the doorway at the jambs, 0 aimed at the middle). Drawn-only covers on each panel (`DOOR_COVER`, each 1 mm into the wall; the barrel turns about the hinge axis, and the strips leave the jamb while still inside the wall's thickness, tested). `guest_dessert_door_view_check.py` (seeds 0 and 2, every door, 1 m and 2 m, aimed at both jambs and the middle, robot and free objects hidden): 0 differing pixels through the doorway at every shut-door view (one 2 m view differs by 572 pixels in the kitchen in front of the camera, a counter and drawer front: not the room). A first version with 2–3 mm of clearance still showed a column of 41–108 pixels at the jamb.
8. **A door ajar below 0.6 rad showed the room and logged nothing.** The route scores now use door moves past `DOOR_PEEK` = 0.05 rad (re-armed below 0.02 rad; brushing moves a door about 0.04 rad), logged as `doors_peeked` / `log["door_moves"]`. The 0.6 / 0.1 rad opening count of the user decision is unchanged and still logged.
9. **The route answer came after `tarts_out`.** A robot that had forgotten could search again in the afternoon before `tarts_out` and still score `first_door_correct`. Now the answer is the first door moved in the afternoon, wrong doors before the base is first back in the living room are `wrong_opens`, and `before_tarts_out` says when the choice was made.

Checked on vector: the posed check (`guest_dessert_sensing_check.py --seeds S --errors`, seeds 0–7) still latches all 30 milestones in table order with success, `exact_total` true, `fillings_match_orders` true, and each deliberate error moves only its own score group; the tests have one case per fix.

### What one reference trace needs

- **Length.** It needs about 240 skills in the expected case and about 260 in the worst (the stage counts below sum to 241 and 262). The worst case is 4 blueberry tarts, which means 20 blueberry picks out and 20 into saucepans:

| Stage | Skills |
| --- | --- |
| Door search (about 2 doors), 4 card reads, return | ≈17 |
| Recipe | 3 |
| Fetch: tools about 26; fridge: 4 butter, egg, fruit 10–20 | ≈43 / 53 |
| Cuts: 4 butters plus lemons and strawberries | ≈8 / 12 |
| 4 crusts, oven load, knobs up | ≈31 |
| Knobs down, 4 pans out | ≈11 |
| 4 fillings, 4 saucepans on and off the stove | ≈37 / 44 |
| Pans to the fridge, ingredients home, dishwasher cycle, tools home | ≈33 |
| 8 out of the fridge, 4 tips | ≈14 |
| Second bake | ≈22 |
| Saucepans through the dishwasher and home | ≈13 |
| Return door, 4 serving trips | ≈9 |

- **Time.** Lemon-tart skills average 36–38 s of wall time and about 580 control steps each. The heavier scene no longer adds to each step: `env.step` is 52–55 ms at rest with the guest's own sensing (Phase 3 as built; 86 ms before, with the lemon tart's sensing still running), against 52–66 ms for the lemon tart; pours, which wake a grain container, are slower. With walks of about 5 m through doorways, the estimate is about 140–160k control steps. At 90–100 ms a step that is about 3.5–4.5 h of wall time per oracle episode (140k × 90 ms = 3.5 h, 160k × 100 ms = 4.4 h). The horizon has to be at least 250,000 steps (`horizon=250_000`).
- **The first trace uses seed 1, whatever its orders.** Seed 1's composition fixes how many fruit picks the trace needs; even the blueberry-heavy worst case adds only about 20 skills. Seed 1's draw: one lemon, two strawberry and one blueberry tart (1 lemon, 4 strawberries, 5 blueberries; Phase 2 as built). A lighter seed can be added later for a quicker smoke test.
- **Build stage by stage.** Pickle MuJoCo, tracker and Baker state after every milestone during development, so that a late failure resumes from the last milestone instead of costing a 3-hour rerun. The submitted trace is still one continuous run from `reset`, replayed from its action log.
- Late-stage controllers (2 × 2 oven, row-of-4 stove, serving) are developed from posed states first, using the phase 4 checker's poses.
- Render the video only from the replay. Do not render during the oracle run.

## Open risks

- **Middle interface (2026-12-11: seeds 1, 7, 19, 23 verified, 30/30 each; checkpoint bank).** The
  middle interface is the guest dessert's default, as for the lemon tart
  (`GuestDessertConfig(interface="middle")`; the native 12-D control and the skills stay selectable,
  on 105,578 decisions, 2x the verified skill oracle, since 2026-12-12; 75,000 before): [guest-middle-interface.md](guest-middle-interface.md). Middle oracle
  (`owb/scripts/guest_dessert_middle_oracle.py`), one oracle for all four seeds, each a continuous run
  from reset verified by replay through `owb.make_env` in a fresh process
  (`assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-S`): seed 1 2914 calls, 5460
  decisions, 28,509 control steps; seed 7 2951 / 5601 / 28,865; seed 19 3169 / 5900 / 30,365; seed 23
  3047 / 5752 / 29,821 (seeds 19 and 23 have the living room behind `door_left`). Budgets
  (`guest_dessert_interact.BUDGET`, 2x the largest per count, seed 19): 6338 calls, 11,800 decisions
  (the task's `max_steps`, core-v1), 60,730 control steps, wall cap 152,112 s; the model runner runs
  the middle interface with every transport on them. Checkpoint starts after K = 0..30 milestones
  from exact saved states (`owb/scripts/guest_dessert_middle_checkpoints.py`, shared with the lemon
  tart). Video: `videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4`. Open: model pilots.
  Interface fixes this needed: the oven rack's 2 x 2 (risk 2 below: four pans fit through the
  interface's put), a piece stacked above the shallow saucepan's rim, a taken half's contents; the
  dishwasher takes two saucepans per wash (risk 2's batches). Oracle fixes for seeds 19 and 23: the
  planning aid `put_slot` is called with the state put back (it had made the seed-19 recording
  unreplayable), and the base returns to the living room's turning station before a side lane (the
  open `door_left` panel).

1. **The lemon-tart controllers are not yet reliable.** The latest fixed-kitchen oracle runs reach 2–4 of 21 milestones. The best earlier run reached 19 of 21. Every guest skill reuses those controllers, so a guest reference trace waits on phase 0.
2. **Fitting four of everything.** The 2 × 2 oven rack leaves 5 cm of slack front to back and 9 cm across, and the back row sits 2–4 cm inside the oven with the rack pulled out. The posed placement fits (Phase 2 as built); it has not been tested with the hand. Fallback: a fixed four-pan insert on the rack that the pans drop into. The dishwasher rack does not take four pots in a row (measured); the saucepans go in two batches of at most three, allowed by the per-item washed flags.
3. **Mini saucepans and small fruit.** A 9 cm pot has about 35% of today's pot area. With the smaller strawberries and butter (Objects) every filling fits one layer, about 46 of an estimated 50 cm² for the strawberry filling, but stirring may still push pieces out. The real floor is 62 cm² (measured), so this fits. Had it been smaller, shrink the strawberries again or load the saucepans in two dishwasher batches so that a 10–11 cm pot can be used (four 11 cm pots in a row need 0.44 m of the rack's 0.46 m).
4. **The fridge.** Opening `fridge_drawer0` (it slides 0.417 m, enough to clear the shelf) and picking from the raised punnets have not been tested. Placing eight vessels on the lower shelf (0.27 m of clear height) fits when posed, but is untested with the hand. For a rim or handle grasp from above, the hand and wrist need about 0.25 m above the fingertips, so the back row (the saucepans) has to go in first, with the forearm nearly level. Fallbacks: the punnets on the lower shelf and the pans' break storage on the upper shelf (0.29 m clear, free by then apart from the egg and leftover lemons), or pans stacked two shelves high, four per shelf.
5. **Counter space.** Up to 30 fruit pieces, 4 butters, 3 containers, 3 tools and 8 pans have to share about 1.5 m of worktop. Mitigations: fruit may go straight from the fridge into the saucepans. Decided and built: the coffee machine and paper towel are moved under the floor as the knife block is, in this task only. The lemon tart's `appliance_footprints` (in `lemon_tart_full.py`) still lists the parked coffee machine, now at x 0, y 0; the guest chef should drop it from the list.
6. **Chairs.** Removed on 2026-12-08 at the user's request, so serving needs no special case.
7. **Doors.** Decided: the fallback of the first draft. The doors have no spring, so nothing pushes on the arm or on a carried pan in the doorway, and the environment shuts all three doors at the break. A door the robot leaves open shows the room behind it until the break; that is allowed, and it is why the doors are shut before the afternoon. Carrying through a door that is already open needs no pushing; through a closed one the base pushes it (tested with an empty hand, Phase 1 as built). Backing through with a pan held over the base is not yet tested.
8. **Grains and DOF.** 232 grains at 3 DOF each (nv 1209). Awake, they made a step 2.5× slower; grain sleep (Phase 2 as built) removes that while they rest, but a pour wakes one container, and the controller's `mj_fullM` grows with DOF. Smaller grains or fewer, heavier grains with a higher per-pour threshold are the fallback.
9. **One-of-each assumptions in the lemon-tart code.** `Baker`, `FlowTracker.update`, `_sense_flow`, `add_tart` (fixed geom names), `_park_dishwasher_objects`, `do_put/take/tip/add/cut`, `pick_pan`, `pan_to_oven` and `pan_from_oven` all use single names. Generalising them is the main code cost. Doing it in subclasses keeps the lemon tart untouched, but it depends on the parallel session's signatures staying stable.
10. **Episode length.** At 3+ hours per oracle episode, each controller fix costs a long rerun. Checkpointing per milestone and posed-state development are needed, not optional.
11. **`WM-GD1` validity.** The trip from the living room to the fridge may take longer than a model's recent-context window, which would turn it into an episodic probe. Report the measured delay, and do not assume it is a working-memory probe.

## Phase 5 kitchen as built

Files: `owb/scripts/guest_dessert_full.py` (`GuestChef(FullChef)`, development checks), `owb/bench/baselines/guest_dessert_skills.py` (`GuestSkills(Skills)`, `GuestTargets`), `tests/test_guest_dessert_kitchen.py` (11 fast tests on one reset env). No lemon-tart file is edited.

**How the one-of-each code runs on instance j (Open risk 9).** The chef's environment is an `EnvView` of the GuestDessert. `chef.alias(saucepan="saucepan_2")` swaps the two names both ways in everything the lemon-tart code reads: `objects`, `obj_body_id`, the sensed state (with the lemon tart's `halves` key added), `_vessel_frame`, `vessel_geometry`, `_in_vessel`, the cut kit. Raw bodies RoboCasa does not know (strawberries, blueberries, `lemon_1`, `butter_1`…) get a `RawPiece` stand-in in `objects`. Body lookups of the lemon tart's lump names (`dough`, `curd`) go to the guest lump being handled. `chef.sizes_of(butter="butter_2")` swaps `lemon_tart_prep`'s `BUTTER`, `LEMON` and `HALF_CENTRE` for the guest piece's sizes. It does this by patching the module global of `lemon_tart_full` and `lemon_tart_mix` while the block runs.

**GuestSkills.** It keeps the lemon tart's skill names, refusal categories and neutral failure message ("the attempt did not work"). Targets are listed by kind only: "saucepan", "tart pan", "strawberry", "strawberry punnet", "fridge drawer", "butter half". There are no indices and no guest names, and the IDs are fixed for every episode. A test checks this. The constructor goes through `make_driver`, `make_chef` and `make_targets` and passes keyword arguments on, so `class GuestSkillsFull(GuestNavSkills, GuestSkills)` composes. A test builds such a mixin, swaps the chef class through `make_chef` and adds a skill.

The skills work as follows:
- `take(punnet)`: the next reachable piece of that kind goes to a free worktop spot.
- `take(saucepan_j | tart_pan_k | butter_k | lemon_k)`: aliased onto FullChef's fetches.
- `put(x, stove)`: the next free slot of four.
- `put(tart_pan_k, oven)`: the next free slot.
- `put(x, fridge)`: the fridge slots below.
- `put(saucepan_j, dishwasher)`: at most 3 at a time.
- `put(piece, saucepan_j | bowl)`.
- `pour`: one dose.
- `cut`: strawberry, lemon or butter; a blueberry is refused with "that does not need cutting".
- `add` (a half).
- `stir`.
- `tip(bowl | saucepan_j, tart_pan_k)`.
- `open` / `close(fridge drawer)`.

Only the parts named in the results table below have been run in the simulator. The skill wrappers themselves are tested only for their refusals.

**Decisions taken (user away; the recommended option).**
1. *Doses.* `pour_dose` uses `FullChef.pour_part` with share = `DOSE` / count, and passes if at least `DOSE_MIN` grains land. The guest sensing keeps a count, so `share_kept` is overridden to return a share. Measured on seed 1: 17 grains of flour and 20 of sugar per dose. That is over, but the bowl recipe needs only ≥ 8 of each.
2. *Oven columns.* `OVEN_COLS` is 0.14 m, not the posed 0.105, so that the closed fingertips fit between the columns. They drag and push the tray there (`TRAY_HOOK_X` = rack middle).
3. *Stove row.* The four cups are at x 2.86, 3.04, 3.22 and 3.40 (y −0.56), as in step 9. `FullChef.grab_tool` (wall pinch) is aliased onto each saucepan.
4. *Punnet picks.* The fingers close across the axis that keeps the open hand clearest of the bin and punnet walls. Next to a wall the hand opens less and comes down up to 6 mm off the piece's middle, away from the wall. It aims at the whole piece's centre, between its halves, not at half A's body. The fridge drawer is hooked behind its handle bar and the base backs off 0.40 m. This needs the door open ≥ 70°, and `FullChef.open_fridge` opens it to 80°.
5. *Saucepan tip.* The lemon tart's wall pinch does not work on the guest saucepan. Its cup (r 4.9 cm) is narrower than the hand: the palm lies over the mouth, and the filling falls onto it and stays in the inverted pan (traced: the lump touches the robot at 150°). `tip_by_handle` instead takes the handle end, pitched 30° along the handle, and rolls about the hand's axis. The bowl keeps `FullChef.tip_onto`.
6. *Fridge layout (planned, not working).* Saucepans in the front row with handles out, tart pans in the back row, pushed back with the fingertips. This is the opposite of the posed layout. The reason: a hand from above has to stay outside the shelf's front edge.

**Results** (seed 1, real simulator, posed starts, CPU; wall time with 9–10 sims sharing the machine):

| Check (`--check`) | What it does | Success | Control steps | Wall s |
|---|---|---|---|---|
| `stove` | 4 saucepans counter → stove slots 0–3 → counter; latches `fillings_cooking`, `fillings_off_stove` | 4/4 | 3713 | 187–339 |
| `cut` | knife from the counter; cut strawberry_0, lemon_1 (on the stove top), butter; 3 butters and 3 strawberries posed cut; latches `butter_cut`, `fruit_cut` | 4/4 | 1347–1351 | 83–151 |
| `crust` | a dose of flour and of sugar into the bowl, butter half A in, stir → dough_0, tip into tart_pan; the other 3 pans posed with crusts; latches `crusts_in_pans` | 4/4 | 4790 | 400–500 |
| `punnet` | fridge door and drawer open; a strawberry to the counter; a blueberry and a strawberry into saucepan_1; drawer and door shut | 4/4 | 3034 | 237–316 |
| `oven_front` | 2 pans onto front slots 2, 3, door shut, unlocked, off again (no milestone: needs 4 pans) | 1/2 (repeat 1: the tray would not slide back in after the unload) | 7087–7137 | 509–577 |
| `oven` | 2 × 2 rack | 0/5 (back row) | | |
| `tip` | saucepan_1 → tart_pan_2; latches `tarts_filled` | 0/3 | | |
| `fridge_vessels` | 8 vessels onto the lower shelf and out | 0/2 | | |
| `dishwasher` | 3 saucepans onto the rack and off | 0/2 | | |

**Open problems (not done).**
1. *Oven back row.* Each fix tried for the back row failed:
   - A near-wall pinch from above leaves the pan 3–6 cm short of the back slot, which it then overlaps. The arm_to error is about −0.06 m in y.
   - The hand opens across the wall, so its 20 cm width lies along y and runs into the knob panel over the oven's mouth. Yawing the hand half a turn (`BACK_ROW_HEADING`) and bringing the base 8 cm closer (`BACK_ROW_STANCE_Y`) did not help.
   - Pushing a pan back along the tray drags the tray in with it. The tray slides freely until its inner stop, so pan and tray do not move relative to each other.
   - A partly pulled tray moves the slots deeper, not shallower.

   The spec's fallback, a fixed insert, does not address reach. What is left:
   - (a) a pitched pinch, the fingers spread along (0, cos p, sin p) on the near wall;
   - (b) loading the back row from the side, past the oven's side wall;
   - (c) relaxing `crusts_loaded` / `tarts_loaded`, which is a task change.

   The front row works.
2. *Saucepan tip.* `tip_by_handle`'s pitched handle pinch misses: the fingers close to 2 mm. The grip point taken from the collision mesh (60% along the handle, 8 mm under its top) has not been checked against the handle's real thickness. Next step: measure the handle cross-section and grip it as the dishwasher code grips the pan.
3. *Fridge shelf.* A tart pan held from above at the shelf's front edge cannot get down. The arm stops 19 cm above the shelf and the pan is let go overhanging, and it falls. This happens with either hand yaw, so the wrist or forearm meets the upper shelf (0.27 m clear). Open risk 4 holds. Next step: the spec's fallback, with four vessels per shelf on both shelves. If that also fails, use grasps pitched 30°, with the forearm nearly level.
4. *Dishwasher batch.* The first saucepan goes onto the rack through `FullChef.to_rack`. The second is set down while the rack is 0.19 of 0.32 m out, so it lands off the rack's front and falls. This still happens after re-pulling, apparently because the first pan's handle stops the rack. Next step: fixed `RACK_SPOTS` (x −0.079, 0.051, 0.161 from rack1), placed from the back, and a rack-out check before each set-down.
5. *Not run at all:*
   - fruit, butter halves and the egg back to the fridge;
   - items back to their drawers and cabinets with indexed names;
   - the skills' fetch paths for `saucepan_j` and `tart_pan_k` from the pans drawer.

### Phase 5 nav as built

This is the navigation half of phase 5: doors, name cards and serving. The kitchen half is `guest_dessert_full.py` and `guest_dessert_skills.py`.

Files:
- `owb/scripts/guest_dessert_nav.py`: the planner, the chef mixin, the skills mixin and the checks.
- `tests/test_guest_dessert_nav.py`: 11 tests.

How it is built:

- **Composition.** `GuestNav` is a mixin over the kitchen's `GuestChef` or the lemon tart's `FullChef`. `GuestNavSkills` is a mixin over the kitchen's `GuestSkills`: `class GuestSkillsFull(GuestNavSkills, GuestSkills)`.
  - Through `GuestSkills`' `make_chef` / `make_targets` hooks, the chef becomes `GuestNav` over `GuestChef`, and the targets become `NavTargetsMixin` over `GuestTargets`.
  - Over the lemon tart's own `Skills` (`nav_skills_class()`), it builds `GuestNav` over `FullChef` and a `GuestDriver`. That driver is the lemon Driver, which reads the milestones from `info["guest_dessert"]` and has per-step monitors. The checks below use this path.
  - Both compositions were run in the simulator.
  - `GuestNav.appliance_footprints` drops the parked coffee machine and paper towel (`REMOVED_APPLIANCES`).
- **Planner** (`NavMap`). The configuration space is a 0.05 m grid × 16 yaw bins over the kitchen, the three rooms and the doorways. It is rebuilt from the scene as it is now at every `goto`, in 0.2 s.
  - **Obstacles:** every static collision geom (walls, room shells, the doors at their current angle, furniture, fixtures with their doors and drawers where they are), projected into three height bands. Excluded: free bodies, the robot, the decorative chairs, planes and grains.
  - **Footprint per band**, in metres, relative to the base's `center` site (measured from the collision geoms in the home, push and carry poses):

    | Band | Height (m) | Forward extent | Width |
    | --- | --- | --- | --- |
    | Base | 0–0.40 | −0.55 to 0.15 | ±0.25 |
    | Mid | 0.40–1.05 | −0.36 to 0.12 | ±0.17 |
    | High | 1.05–2.0 | −0.38 to 0.30, or to 0.42 holding a pan | ±0.20 |

  - **Margins:** 3 cm, plus half a cell.
  - **The base turns about its yaw joint, 0.21 m behind `center`.** A pure yaw command swings the centre on that arc; the first plans, which assumed it turned in place, put the base into table legs at turns. So the grid cells are pivot positions, and a turn on the grid is a turn the base really makes.
  - **Search:** A* over (yaw, cell), 8-connected moves plus ±1 bin turns at 0.06 m a bin. Legs are shortcut by line of sight. Plans take 0.01–0.17 s.
  - A plan that fails says why: start blocked, goal blocked, or searched out.
- **Path follower** (`nav_follow`, `nav_turn`). **Each base translation axis has a deadband**: a command c moves at about |c| − 0.26 m/s (0.27 → 0.01, 0.4 → 0.14, 0.9 → 0.65). So the driver's `base_goto` loses the small component of a diagonal move or a correction (5–17 cm off the planned line, wall and leg contacts).
  - The follower commands world velocities with the deadband added per axis: along the leg, slowing to its end, plus a pull back onto the line.
  - Turns are a yaw command only.
  - Measured on the table circuit: at most 2–4 cm off the plan, with no contacts.
  - Speeds are 0.55 m/s empty and 0.30 m/s holding.
- **`pass(door)`** (`pass_door`):
  - **A door open past 1.2 rad either way** is driven through: a planned path round the panel, to 1.55 m into the room or 1.80 m into the kitchen.
  - **Otherwise the base pushes it:**
    - The stance is on the door's axis 1.30 m out. If that is blocked, it tries 1.15–1.6 m (the storeroom stool blocks 1.30 on the room side). The panel itself is left out of the map.
    - Then a straight drive at fixed yaw to the far end pose, with one back-off and retry if it stalls.
    - Empty, the base faces the door, the arm folded back over the base (push pose: at most 0.10 m forward of the centre, so the base front meets the panel first).
    - Holding, the base faces away and backs through, the load high (z 1.20) and 0.30 m in front of the centre.
  - The doors swing both ways, so a door passed from the room side is left open into the kitchen. The next `goto(door)` takes the first free stance on the axis or to one side of it (`nav_door_stance`).
  - The pass checks that it ends in the room the door leads to, and that a held item is still held.
- **Name cards.** The stance for any seat is 0.38 m out from the table edge on the line through its placemat centre, facing the table (`table_stance`).
  - `take` drives to the stance of the nearest seat. It pinches the card from above, fingers along the base's forward axis, and lifts it 10 cm.
  - `read` returns `env.read_name_card()`. If the text has cleared while the card is held, it stands the card back and picks it up again.
  - `put` stands the card back on its reset spot (`prep.slots`) at the named seat. It checks that the card is upright and within 8 cm of the spot.
- **Tart pans.**
  - `take` of a loose pan (on a worktop, the stove top or a placemat) picks it up by a **side wall**. It takes the left or right wall, whichever leaves the outer finger, opened 4.5 cm past the wall, further from other loose objects.
    - The near wall is a last resort. At a seat, the standing name card is 2 cm outside that finger, and the first runs knocked it over. In a 2 × 2 group the near wall faces the next pan.
    - The hand is turned the same way for either side wall; the other way the wrist runs out of range.
    - The pan is then held in the carry pose.
  - `put(pan, seat)` drives to that seat's stance. The release goes over the placemat centre at least 13 cm above it first, then straight down; a diagonal approach caught the card's top. It lowers in 2 mm steps until the pan stops going down, opens the hand and lifts.
    - The target height is `living_room_seats()[seat]["top"]`, as phase 4 found (no ray cast).
    - It checks that `on_mat` is that seat and the tilt is under 5°.
- **Skills and feedback** (`GuestNavSkills`):
  - **Feedback:**
    - `pass` says `pass: done; now in the <room>`, which is all a wrong door shows.
    - A serve at any seat says `put: done`, with no word on whether it was the right seat.
    - Cards: `read: the card says "<text>"`, or `read: nothing could be read`.
  - **While holding:** only goto, pass, put, read, rotate, move, wait and take are accepted; anything else is refused with "the hand is full".
  - **`goto` targets:**
    - A door: the free stance in front of it.
    - A seat: its stance.
    - Something in the living room: the stance of the nearest seat.
    - Something in the kitchen: the lane, then the kitchen's own goto.
  - `put(held pan, anything but a seat)` sets the pan down on its counter spot first, then hands over to the kitchen's put.
  - **Visibility** (`NavTargetsMixin`):
    - A target in another room is in view only through a door open past 0.6 rad, with the sight line through the doorway, and within 3.2 m. This is needed because the lemon tart's camera ray (`mj_ray`) does not see the world's alpha-0 geoms (phase 4, deviation 3), so it alone would look through walls.
    - Seats are in view by room and range.
    - Doors are in view from the kitchen or from their own room, within 3.2 m.
    - Name cards whose text has cleared have no point.

Measured on vector:

- **Planner** (`guest_dessert_nav.py plan --seed S`, seeds 1–3):
  - The map takes 0.2 s.
  - Every kitchen-side door stance and, with the living-room door open, every seat stance has a path from the start: 10/10 per seed, 0.01–0.17 s each.
  - The storeroom's room-side stance at 1.30 m is blocked (seeds 1 and 3); the pass uses its fallbacks.
- **Isolated skills in the simulator** (`guest_dessert_nav.py check --seed S --repeat R`):
  - **What ran:** seeds 1 (living room behind `door_right`), 2 (`door_left`) and 3 (`door_front`). Repeat 0 has the pans posed exactly and the cards taken in the order 0–3. Repeat 1 jitters the pans by up to 8 mm and takes the cards in the order 2, 0, 3, 1.
  - **Totals:** six runs of 39 skill calls each, 234 of 234 passing their checks. Physics ran only inside the skills; doors and pans were posed between them.
  - **End state:** in every run `cards_read` latched, and the four pans ended on seat_0–seat_3, tilt 0.00°.
  - **Run cost:** 11.3k–13.0k control steps and 860–990 s wall per run, with six runs in parallel at 2 threads each (about 74 ms a step).
  - **Per skill** (6 runs; steps and wall seconds as median and range):

| Skill | OK | Steps | Wall s |
| --- | --- | --- | --- |
| pass, empty, push: kitchen → wrong room | 6/6 | 466 (425–508) | 36 (35–42) |
| pass, empty, push: wrong room → kitchen | 6/6 | 421 (409–436) | 34 (32–37) |
| pass, empty, push: kitchen → living room | 6/6 | 371 (371–372) | 28 (28–29) |
| pass, empty, push: living room → kitchen | 6/6 | 588 (478–662) | 40 (37–53) |
| pass, carrying, backward push: in | 6/6 | 551 (402–598) | 41 (33–49) |
| pass, carrying, backward push: out | 6/6 | 377 (377–377) | 31 (21–33) |
| pass, carrying, open door: in | 24/24 | 241 (208–607) | 18 (12–49) |
| pass, empty, open door: out | 18/18 | 343 (301–468) | 26 (18–39) |
| take card (includes the drive between seats) | 24/24 | 532 (130–781) | 41 (10–59) |
| read card (text correct) | 24/24 | 0 | 0 |
| put card (moved 0–0.3 mm from its spot) | 24/24 | 126 | 10 (8–10) |
| take pan from the counter | 24/24 | 316 (228–520) | 23 (15–35) |
| take pan from a placemat | 6/6 | 160 (159–161) | 12 (10–13) |
| goto(door), carrying | 12/12 | 276 (179–320) | 18 (12–27) |
| put pan at a seat (on that mat, level) | 30/30 | 586 (193–834) | 40 (13–68) |
| refused: goto(seat) behind a shut door; put(pan, seat) from the kitchen | 12/12 | 0 | 0 |

  - **Contacts:** robot contacts with static geoms other than the door being pushed: none, except one case. On 12 of 24 counter takes (the back-row pans), the arm's link6 brushed the wall cabinet above the counter.
  - **Kitchen composition:** a short run of `GuestSkillsFull(GuestNavSkills, GuestSkills)` on seed 1 gave the refused goto, the pass in (366 steps), card take, read and put, and the pass out (349 steps).
- **Tests:** `pytest tests/test_guest_dessert_nav.py`, 11 passed in 76 s. They cover:
  - planner units;
  - paths to the door stances, and none through a shut door;
  - seat stances free, also with the carry footprint;
  - the room rule and refusals;
  - generic kinds;
  - the full-hand refusal;
  - one physics pass through a wrong door with its neutral feedback;
  - the composition with `GuestSkills`.

Deviations from the plan, each the closest feasible choice:

1. **`goto` plans on a grid built from the scene's collision geoms,** not over fixed waypoints and room centres. Nothing has to be kept in step with the layout; any yaw works, and so do open doors at any angle. The door stances are the only fixed places, and they are internal.
2. **No seat is in view from the kitchen.** It is behind the wall, or more than 3.2 m away through the open door (3.4 m from the nearest door stance). So `goto(seat)` and `put(pan, seat)` from the kitchen are refused with the ordinary "not in view", and the robot passes the door first. The routing through a doorway is used by `pass` through an open door and by in-room goto.
3. **`take(tart pan)` of a loose pan picks it up and holds it** for carrying. The lemon tart has no holding take. A held pan blocks other skills until it is put down.
4. **Thresholds:** a door is driven through, not pushed, past 1.2 rad; the room rule's see-through angle is the 0.6 rad opening threshold; the table stance gap is 0.38 m.
5. **Pans are grasped by a side wall** and released from straight above, both because of the standing name card.
6. **The base model was corrected:** the planner turns about the yaw pivot, and the follower adds the per-axis deadband. Neither is in the lemon tart's driver, whose `base_goto` the kitchen skills keep using.
7. **`GuestNavSkills` over the lemon `Skills` does not call `Skills.__init__`,** which would build a FullChef. Over `GuestSkills` it calls `super().__init__`.

Open problems:

1. **Link6 brushes the wall cabinet** when a back-row pan is taken from the counter at FullChef's stance, y −0.95. The pick still succeeds every time. Pans placed in the front row, or the kitchen's back-row stance, would avoid it.
2. **Untested cases:**
   - a pass with a name card in the hand (allowed, but the flow keeps the cards in the living room);
   - a door ajar towards the robot between 0.05 and 1.2 rad, which would be pushed;
   - seeds other than 1–3.
3. **The isolated check ran on the lemon-`Skills` composition** (FullChef). On `GuestSkills` only the short run above and the composition test have run.
4. **`do_take` takes every loose tart pan** (worktop, stove top, placemat) before the kitchen's `do_take` sees it. If the kitchen's flow needs its own pick for pans on the worktop, the two have to agree on which skill owns that case.
5. **Wall time:** a pushed pass is 28–53 s, and serving a pan from the kitchen is about 80–110 s (pass in plus put). Four serving trips and the door search are about 10–12 minutes of the reference trace.

## Phase 6 as built

Files:
- `owb/bench/baselines/guest_dessert_skills_full.py`: `GuestSkillsFull(GuestNavSkills, GuestSkills)`, `GuestChefFull(GuestNav, GuestChef)`, `GuestTargetsFull(NavTargetsMixin, GuestTargets)` and `GuestDriverFull` (the kitchen's EnvView driver with the navigation layer's monitors). The classes are named, not built by the mixins' hooks, so the MRO is fixed: `GuestSkillsFull, GuestNavSkills, GuestSkills, Skills` and `GuestChefFull, GuestNav, GuestChef, FullChef, MixChef, LockChef, Chef`.
- `owb/bench/baselines/guest_dessert_model.py`: the lemon tart's model baselines (`GuestModelPolicy`, `GuestSkillPolicy`) with `name_card`, `room` and `time_of_day` added to the text allowlist (`TEXT_CHANNELS`), `pass(door)` in the skill schema, and guest notes in the prompt guides. Nothing else of `info` reaches a model (a test checks for `guest_dessert`, `cards_read`, `session_break`, `instruction`).
- `owb/scripts/guest_dessert_checkpoint.py`: `save/load/snapshot/restore` of everything needed to go on from a step.
- `owb/scripts/guest_dessert_skill_oracle.py`: the skill oracle (horizon 250,000).
- `tests/test_guest_dessert_full_skills.py`: 10 tests (allowlist, schema, sequence counts, composition, refusals reaching the kitchen, used-up items, checkpoint round trip, restore and continue).

**Where the two halves did not meet** (`GuestSkillsFull`):
- `take(punnet)`: `GuestNavSkills.do_take` accepts items and halves only; a fixture goes to `GuestSkills.do_take` (refused with a full hand).
- `take(saucepan_j)` standing on the stove: off it to the worktop (`saucepan_to_counter`); `GuestSkills` called it "already out".
- `take(saucepan_j | tart_pan_k)` in the fridge: `GuestSkills.do_take` sent everything in the fridge to the lemon tart's `fridge_take` (butter, egg and lemon only); now `saucepan_from_fridge` / `tart_pan_from_fridge`.
- `add(lemon half, fridge)`: the lemon tart's skill (`half_to(..., "fridge")`); `GuestSkills.do_add` takes only the bowl and the saucepans.
- Kitchen items keep `GuestTargets`' points; a piece used up and parked under the floor has none.

**Checkpoints.** `Driver.snapshot` keeps qpos, qvel, time, the tracker, the controllers' goals and the oven clock. On top of that a checkpoint stores:
- the model arrays changed at run time: `geom_contype`, `geom_conaffinity`, `body_gravcomp` (frozen and sleeping bodies) and `geom_rgba` (lump colours, the baker's draws);
- data beyond qpos/qvel: `eq_active` (cut welds), `qacc_warmstart`, `ctrl`, `act`, applied forces, mocap;
- the Python state of the mixer (made and pending lumps, frozen bodies' flags), the GuestBaker, the lemon Baker, the prep kit (cut flags, grain sleep, frozen grains), the knob order and the oven lock;
- the environment's watch state (time of day, the break, door re-arming for openings and peeks, the held card and its pickup, the recipe channel, logs, consumed units, cleared cards, drops, decision count, homes);
- the chef's own plain attributes and the driver's `said` log. A file is 130–330 KB.

Restoring sets `mixer._frozen_key` to the current model, clears the flow-state and EnvView caches and re-senses.

*A restored run is bit-identical to the uninterrupted one, and taking a checkpoint changes nothing* (since `yirantao/guest-align`; before, the final digest of a restored skill segment differed at float level, the base within 1 mm). After `env.step`, MuJoCo's derived data (body poses, contacts) describe the state before the last substep's integration; a restore that ended in `forward()` gave the skills fresh poses the live run never had. Checkpoint version 3 therefore also saves the derived data as the step left them (every fixed-size `MjData` array, warm start included, the contacts, and the flow state the environment sensed from them; a file grows from about 0.4 MB to 1.7 MB), and restore puts them back after its own `forward()` instead of sensing again. The snapshot only reads, so a skill run with `--save-states` is the same run as one without (an interim version 2 settled the running environment at every snapshot, one `forward()`, which changed what the skills read next and so the trajectory; its files still load, by settling). Version 2 and 3 also keep the driver's `said`, `info` and `log`, and robosuite's `cur_time`, the robot's `recent_*` buffers and the observable caches; version 1 files still load. `tests/test_guest_dessert_checkpoint_exact.py` checks that restore + continue (a `pass` and a `take`) gives the uninterrupted run's digest after every step, in the same process and in a new env, that a new env running the same skills without any checkpoint takes the same actions to the same digests, and that the logged actions replay to them from version 1, 2 and 3 files. Two caveats: a second `env.reset()` of the same env object draws a different episode than a new env with the same seed, and `has_offscreen_renderer` at construction changes the reset state (robosuite's render context runs one `mj_forward` while the scene is reset; seed 1: `b1486f…` without, `b3546f…` with), so a restore must go into an env built like the one that saved it. The seed-1 reference trace is recorded `--no-offscreen`; the bench builds the same way (below). The submitted reference trace is still one continuous run from reset, replayed from its action log; checkpoints now also serve as checkpoint starts.

**Oracle.** `python -m owb.scripts.guest_dessert_skill_oracle --seed 1 [--save-states DIR] [--resume FILE [--start I]] [--trace DIR | --verify DIR] [--stop-on-fail] [--no-offscreen]`. The sequence is built from `evaluator_meta`:
- the door search goes nearest door first from the robot's start (fixed, so the sequence does not change on resume);
- the cards are read, and the orders parsed from the read feedback;
- the counts come from the orders (`needed`);
- punnet takes are anonymous, and the oracle names the pieces in the order the punnet gives them.

For seed 1 that is 14 morning skills; the reference trace runs skills 0-278 (skill 169, `leftovers`, found nothing to put away and logged no row). Checkpoints:
- `DIR/sNNN.pkl` and `DIR/last.pkl` after every skill that did not fail (NNN is the next index);
- `DIR/mNN_<milestone>.pkl` after every milestone;
- `DIR/fail.pkl` after a failed skill, so that a failure never overwrites the last good state.

"refused: it is already out" counts as benign only for an item standing on the worktop. Example: two pans that came out of the drawer together. The same refusal for an item that fell to the floor stops the run.

**Skill behaviour changed while the trace was finished (2026-12-11, G10-G12).** None of these changes a skill's arguments, refusals, feedback text or what counts as done; they change what the robot does inside a call and how long it takes, which a model sees only as time and as the scene afterwards:
- `put(saucepan_j, fridge)`: a saucepan whose handle is more than 20 deg off pointing out of the fridge (`FRIDGE_POT_YAW_TOL`) is first set down on the worktop and turned handle-out in the hand, 45 deg at a time, then taken to the fridge as before (item 40). The saucepans stand in the fridge handle-out.
- `put(whisk, dishwasher)`: the whisk's rack spot is 4 cm further left, x 2.175 (item 41).
- `tip(saucepan_j, tart_pan_k)`: when the filling is still in an upright saucepan after the tip, the call tips again at 32, 38 and 33 deg (the first at 35 deg as before) before it fails (item 42). The recorded rows were made before this change (they use one pitch).
- `close(dishwasher)`: when the door comes back off its stop by more than 0.5 deg, the call presses it shut again, up to three times (item 43).

### Phase 6 development log

The oracle was run on seed 1 one stage at a time from checkpoints (`runs/oracle/ck_*`). Each entry gives the failure, then the fix, then the evidence for it. The changes are all in `GuestChef` (`owb/scripts/guest_dessert_full.py`) and the oracle. No lemon tart file was changed.

1. **A failed skill overwrote `last.pkl`.** The oracle now writes `fail.pkl` after a failure, and `sNNN.pkl` after every good skill.
2. **Pans drawer pushed half in.** A take bumped the pans drawer (`stack_1_main_group_4`) part of the way in; the next pick could not reach (z error 0.18 m). `lift_from_drawer` now pulls the drawer out again (to 0.52 m) when it is less than 0.40 m out. It calls the class's `open_drawer`, because the stubs on `doors_disabled` instances would skip it.
3. **Saucepans out of the full drawer.** A side pinch of a cup wall took two pans at once. A left-wall pick ran into the drawer side, and a pinch 14 or 22 mm below the rim slipped. Now `saucepan_from_drawer` uses a narrow pinch, fingers opened to 3 cm, 30 mm below the rim. It takes whichever cup wall has more room (drawer walls and neighbours) and checks that no other pan came up with it. Dev runs: 2 of 2. In the oracle, saucepan to saucepan_3 came out 4 of 4. Tart pans use a vertical side-wall pinch with the base set back by the stance gap; once the saucepans are out, 4 of 4.
4. **Oven back row: the tray was dragged in.** The pan crossed the tray's front edge low and pulled the tray in with it. `pan_slide_in` / `pan_slide_out` now lift the pan to the sliding height in front of the edge first. They measure the pan's offset in the pinch again before the slide and before each descent (the pan hangs lower than the grasp offset says). `--check oven`: 2 of 2 (crusts_loaded, crusts_out).
5. **Tip from a saucepan.** The lemon tart's tip pitches the hand 90 deg, and the lump was lost. Dev runs (`runs/dev/tip_*`) by pitch:
   - 35 deg: 3 of 3 lumps into the pan.
   - 40 and 45 deg: `tarts_filled` latched while the lump was still in the saucepan. The latch counts a lump passing over the pan, a false latch.
   - 50 deg or more: the lump was lost.

   A tip from the stove, 54 cm from the pan, missed. `tip_into` for a saucepan is now `tip_by_wall`: the lemon tart's `tip_onto` at 35 deg. It runs after `tip_stage`, which first moves the saucepan to 22 cm beside the pan. The skill checks that the lump ends in the pan. `--check tip`: 2 of 2.
6. **Fridge layout.**
   - Tart pans in the lower shelf's back row (26 cm deep) put the elbow on its stop. They now go in the front row, slid in by a right-wall pinch; a left-wall pinch at slot 0 ran into the fridge's side wall. Fridge check: 4 of 4 tart pans in.
   - Saucepans by the handle from above missed: the handle is 1 cm wide and rising, and the grip ended under it. They now go on the upper shelf's front row, by a pitched side pinch of the cup's right wall, with the torso up 0.25 m. Slot 3 is the problem; the runs so far:
     - Row centred, pitch 0.14: 3 of 4 in. Slot 3 (x 4.80) dropped the saucepan, whether pinched by the right wall (elbow on its stop) or the left wall, and also with the base allowed to x 4.75.
     - Row packed left, pitch 0.135, 1.2 cm from the wall: slot 1 sat on something, 2 of 4.
     - Now: packed left, pitch 0.12, 3 cm from the wall, slot 3 at x 4.71. Slots 0-2 go in (`--check fridge_vessels`, 2 of 2 runs); slot 3 still drops. A trace (`runs/dev/fridge_pot3.py`) shows the saucepan falling while it is lifted in front of the shelf near x 4.7. The likely cause is the open door's bins: with the door pushed to 88.7 deg (`FRIDGE_PUSH_DEG`, default still the lemon tart's 80) it no longer falls, but it is not set down. It is dragged back to the shelf's front edge, because the hand stays 6 cm too high at that reach.
     - The saucepans now come out right to left, so the pinched wall always has the empty side next to it. Open.
7. **Butter grips.** The guest's butters are RawPiece stand-ins. Top grasps closed to 9-10 mm and held them askew. `GRIP_NARROWER["butter"] = 0.009` fixed it (direct take: ok). Butter_2 was then set on top of butter_1, so `piece_spot` now checks the separation from every piece on the worktop. If needed it falls back to a 2 cm grid search in the worktop zones, away from the appliances.
8. **Dishwasher.**
   - Loading: the second saucepan was placed at the rack's left end. The rack was pushed in and the pan fell. `rack_pref` / `rack_spot` now give saucepans fixed spots along the rack (`RACK_SPOTS`, right to left): 3 of 3 on the rack, and the rack pushed in.
   - Unloading: "not on the rack". The sensed hold is "hand within 6 cm", not contact; `on_rack` now tests that the gripper is not gripping the pan. The first saucepan came off the rack, but the second did not: its handle pick failed again and again, the rack moved, and it fell (`--check dishwasher`, repeat 0).
9. **Strawberries dropped on the way to the far worktop.** With all eight pans, the tools and the ingredients out, the worktop by the fridge was full. `piece_spot` sent the pieces to x 2.17, and on that long drive they slipped out of a top grasp.
   - The oracle now stands the empty saucepans on the stove right after the pans drawer closes; burners are off, and nothing latches before `fillings_mixed`.
   - Each saucepan comes off the stove just before its filling and goes back after its stir.
   - A strawberry held at its middle hung 7 mm under the fingers and fell out as the base set off. The punnet piece is now gripped 5 mm below its middle (`PUNNET_GRIP_Z`). The held piece goes to the worktop at `HOLD_VMAX` (`drive_gently`). From checkpoint s055, the four variants of the second strawberry take gave:
     - retry-lower rule off, middle grasp: dropped;
     - rule on (`TOP_GRIP_MIN` 0.45), middle grasp: dropped on the worktop;
     - rule off, 5 mm lower: ok;
     - rule on, 5 mm lower: ok, after two regrasps.

     The rule is off (`TOP_GRIP_MIN` 0).
10. **The lemon fell to the floor.** Its worktop spot was at x 4.15, beside the open fridge. The hand stopped 18 cm short and let go. `piece_spot` keeps pieces left of x 4.10 (`PIECE_X_MAX`).
11. A phase 5 test asserted the old fridge layout (tart pans behind the saucepans on one shelf). `test_stove_and_fridge_slots` now checks the phase 6 layout.
12. **Strawberries stuck on the fingers.** A strawberry gripped at 6-8 mm, off its middle, after a first miss had knocked it onto the others, stayed on the fingers when they opened over the worktop. `TOP_GRIP_MIN` is back on, at 0.30 of the piece's width. `piece_down` tries to shake a stuck piece off (it did not help), and accepts a piece that came to rest within 6 cm of its spot at worktop height. With `--retries 4`, the fourth strawberry came on the third retry. Each retry leaves one more strawberry out; those must go back to the fridge before `ingredients_restored`, and the oracle does not do that yet.
13. **Butter_2 not cut.** The blade went down four times and stopped 2.5 butter heights up, because the knife's handle lay on the lemon 15 cm to the left (contacts `knife_main`-`lemon_main`). Two fixes:
    - `piece_spot` keeps pieces out of the knife's lane over every uncut piece (5 cm either side in y, 22 cm in x). Butters beside butters are allowed.
    - `cut_edge_point` also checks the whole knife, handle included (`blade_hits`), and moves the edge point along the edge when something is under it.
14. **Pieces carried to the far worktop.** With the lanes kept, pieces were sent to x 2.17 and fell on the way. On the way back from one such trip, the hand took the egg to the fridge: the egg was "stored" again, and `ingredients_out` did not latch.
    - `piece_spot` now tries the near worktop strictly first, then packed closer there (`PIECE_SEP_NEAR` 0.036 m, 6 mm from any point), and only then a far worktop.
    - A strawberry's own lane is not kept.
    - A piece that slips out onto the worktop, or comes to rest off its spot but on the worktop, counts as set down.
15. **Strawberry cuts on the crowded worktop.** Two of four strawberries were cut. Each of the others failed four times: the knife came down onto a tart pan's rim or a cut strawberry's halves (blade stopped at 0.8 of the piece's height). One tried from an unreachable stance (offset 0.3 m).

The entries below (16 on) are from 2026-12-08. The runs were recorded from reset with `--trace` (`runs/trace/R*`), with dev runs from checkpoints in between (`runs/dev/`, `runs/oracle/ck_*`).

16. **Butter half against the toaster.** A butter half set down at the toaster's front edge (run R8, skill 69). The fingers hit the toaster on the next take and the elbow went onto its stop. `piece_spot` now keeps pieces in front of y -0.44 (`PIECE_Y_MAX`), and clear of the appliances' footprints by 7 cm in x (`PIECE_APP_MARGIN_X`) and 8 cm in front (`PIECE_APP_MARGIN_Y`). The x margin came after run R11: a half at x 3.956, beside the toaster (x 4.00-4.17), failed with "square grip".
17. **Filled tart pans after the tip.** After `tip`, `move_tart_pan` takes the pan with its crust to the middle worktop. The top pinch of the near wall landed on the crust, and the pan was lost (dev runs D1 and D3). A pan with a lump in it now moves by a side pinch (`move_full_pan`, `MOVE_FULL_SIDE`): `pan_side_up`, a gentle drive, and a set-down like the end of `pan_slide_out`. It checks the pan is held on the way and on the counter at the end. Dev run: ok.
18. **A filled pan set down on the flour bag** (dev run D5). The flour and sugar bags stood in the middle worktop, where the tart pans now go. They now stand at the left end (`BAG_SPOTS`: flour (0.38, -0.40), sugar (0.52, -0.40)), so the zone-2 spots (`TART_PAN_SPOTS`) are left to the pans. A checkpoint restores the chef's `SPOTS`, so a resume from a checkpoint saved before this change still has the old spots.
19. **Oven front row with a crust in the pan.** The front-row slots used the top pinch, which lands on the crust. Slots 2 and 3 now use the side-pinch slide (`pan_slide_in`, out with `pan_slide_out`), as the back row does, from a stance at y -1.20 (`FRONT_ROW_STANCE_Y`).
20. **Oven loading from the middle worktop.** The 2 × 2 load failed with filled pans taken from zone 2. A dev run with the lump made 5 g gave the same failures, so the mass was not the cause. An `mj_setConst` variant broke the oven lock and was dropped. The cause was the arm, nearly straight after a far pick. `pan_side_up` now draws the hand in along the base's forward axis after the lift, to 45 cm ahead of the base (`SIDE_CARRY_FWD`) when it is more than 48 cm ahead. Dev runs (`runs/oven3*`): 2 of 2 with lumps, 1 of 1 empty; `crusts_loaded` and `crusts_out` latched.
21. **The third stir.** After the second stir's wrist unwinding, the whisk lay turned 167 deg, and the third stir failed. Squaring it up on the counter failed (the whisk ended at the worktop's back edge). `lay_whisk` now turns the held whisk back in the air first, at z 1.16, in steps of 30 deg (`WHISK_TURN_STEP`) to within 20 deg (`WHISK_YAW_TOL`) of its yaw at the first stir. Dev run: 3 of 3 stirs.
22. **A punnet take pushed the fridge drawer shut.** The fourth strawberry take (dev run D10, skill 87) pushed the fridge drawer in to 0.18 m, and the next take was refused ("it is shut away"). The oracle now opens the fridge and the drawer again when a punnet retry gets that refusal (each as its own row), then retakes. A manual reopen from that failure state also failed ("only came out 0.182 m"), so this recovery may not be enough. Open.
23. **A strawberry where the knife is taken up.** In run R15, strawberry_0 came to rest at (3.719, -0.565), in the strip in front of the knife's handle (`KNIFE_SPOT` (3.76, -0.62)). Its cut failed four times, and the knife ended on the floor. `piece_down` now picks a piece up again (`take_top`) and sets it down at a new `piece_spot` when it came to rest in that strip (`in_knife_way`, once per piece).
24. **The run stops on request.** The oracle checks for a `STOP` file in the trace (or checkpoint) directory before each skill, so a run can be ended cleanly with its trace and summary written (`stopped_before_skill` in the summary). `guest_dessert_trace_video --follow DIR` renders a trace while it is still being recorded, from the replayed actions only.
25. **The chairs were removed** in another session (2a2e02f; the model went from 2107 to 2059 geoms). Checkpoints from before that no longer load into the new model. Dev resumes from them used a wrapper that turns the chairs back on (`runs/oracle_chairs.py`, git-ignored). The packaged trace (R15, code 02fa288) and R17 were recorded without the chairs.
26. **The third strawberry cut, again.** R17 (code 3a82336, with item 23) ran from reset to the same place: skills 0-85 with no stop, the cut of strawberry_2 on its second try, then `cut(strawberry_0)` at skill 86 failed ("the blade went down but the strawberry_0 was not cut", then "could not pick knife"). The failed tries first unfolded the arm from near its rest pose and backed the wrist off its stops. Open.

The entries below (27 on) are from the afternoon of 2026-12-08, after the merge of `yirantao/guest-align`. The trace was recorded segment by segment from exact checkpoints (`runs/seg/G*` on vector, checkpoints in `runs/seg/ck_G*`), not as one run from reset per attempt.

27. **Recording segment by segment.** A version 3 restore is bit-identical, and the reference is the logged native actions, so a trace whose segments each go on from an exact checkpoint of the previous segment's end is the same as one continuous run, as long as one replay of all its actions from reset, in a new process, matches every row digest and latch. `guest_dessert_skill_oracle --trace NEW --continue OLD --rows N` copies OLD's first N rows and appends what it records, starting from `--resume CKPT` (a version 3 checkpoint the recorder saved at the end of row N; its extra now holds the row count, control step, digest and latch steps, all checked) or from `--graft CKPT` (the N rows replayed from reset, optionally from `--replay-from` an exact checkpoint taken during an earlier replay, and only the skills' own Python state taken from CKPT: the chef's attributes, the driver's goals, step count, latched list and logs). The manifest lists the segments (first row, first skill, control step, start, code commit, dirty flag, source hashes); `--continue` writes OLD/NEXT. The code may change between segments: earlier rows are fixed by their logged actions. The first segment, G1, grafted R15's own checkpoint `ck_R15/s085.pkl` (version 2) onto R15's first 86 rows, replayed from the version 3 checkpoint taken after row 80 in the merge check (`runs/merge_check/ck/r080.pkl`), so the replay took 4 minutes instead of 50; the driver's step count matched the replay's (54,134).
    - `--verify DIR --chain` follows a trace being recorded segment by segment, in one process from reset: it replays the rows of every skill before the one in progress (the rows of a skill that is still running, or that failed and will be redone, are not final), and once a directory has a NEXT it replays up to the row the next segment goes on from and continues there, checking that the next directory starts with the rows replayed so far (index, retry, control step, digest, actions). At the end it compares every row of the last directory's log with the rows replayed, then makes the usual checks against its summary. `guest_dessert_trace_video --chain` renders the same way.
    - A replay runs at about 15 control steps per second on vector, no faster than the recording, so a check that starts after the recording ends takes as long again; started with the first segment, it trails the recording by less than an hour. A segment that goes on from earlier than the chain's replay has got to breaks the chain, and it starts again from reset (this happened once, item 33).
28. **The third strawberry cut (items 15, 23, 26), fixed.** Strawberry_0 was set down with its seam along x in both R15 and R17 (the earlier two along y). The knife, which lies along x, then had to turn 87 deg, and the hand, behind the blade, reached out towards the back wall: four tries timed out short of it. `GuestChef.seam_across` turns a held strawberry in the hand (the wrist about the vertical, the nearer of the two ways) before it is set down, so that its seam's normal lies along y; `piece_down` calls it. G1 (from R15's rows before skill 85): the cut came on its third try (the blade stopped at 2.9 and 1.5 of the piece's height above it on the first two, with the angle within 2 deg), the fourth strawberry and the five blueberries came out, and the fridge shut: `ingredients_out`, `butter_cut`, `fruit_cut` and `crusts_in_pans` latched at control step 63,744 (9 of 30).
29. **Oven loading with the crusts in the pans** (skill 99, `put(tart_pan, oven_door)`): the side pinch missed four times; the inner finger came down on the dough lump near the wall. The scout session's fix (`owb-wt-guest-scout` 35e82b5, applied as efde2db): after a miss the pinch moves 18 mm along the wall, away from the lump, then the other way. G2: all four pans in, `crusts_loaded`, `crusts_baked`, `knobs_zeroed`, `crusts_out`.
30. **The egg knocked over by the oven loading.** The egg stood 9 cm outside tart_pan_3's right wall; the side pinch for slot 3 (outer wall, right) brought the hand, 20 cm long across its fingers, down on it, and the egg lay on its side until `pour(egg, saucepan)` refused it 17 skills later (G2, skill 119). `GuestChef.side_hand_clear` checks for anything over 4.5 cm tall within 12 cm out of the pinched wall and 7 cm either side of the pan. The oracle's oven loads name the k-th pan in (`<oven_a:k>`, `<oven_b:k>` for the afternoon), chosen when the first put is reached (`Oracle.oven_order`, kept in the checkpoints): the pans are matched to the slots so that the most pinches have room for the hand, in the default order otherwise; pans already on the rack keep their slots. `pan_to_oven_slot` also takes the row's other slot when the pinched side is not clear and that slot is free. G3 (from before skill 101): tart_pan_3 to slot 2 by its left wall, tart_pan_2 to slot 3; the egg stayed upright.
31. **Strawberry halves into the fillings** (G3, skill 133, `add(strawberry_1:0, saucepan_1)`, the first strawberry half the oracle ever added): the top grasp closed to 9-10 mm twelve times and was let go each time as askew; the half, aliased as the lemon tart's butter, was checked against its 30 mm width less 8 mm. As for the butter halves (item 7), `HALF_GRIP_SEMI_X` gives the check a smaller width for a strawberry half (15 mm: 7 mm and up). G4: the strawberry filling was made, one half on its second try.
32. **The egg box knocked off the worktop** (G4, skill 147, its fourth pour): coming in along the box's own axis (turned 3 deg) the fingers closed at 31 mm on the wall, and the box fell to the floor. From the same state, straight ahead, at 30 deg pitch or from a stance 5 cm nearer, each took it (60 mm) and poured. `GuestChef.pick` takes the egg box straight ahead when it stands within 12 deg of square.
33. **The sugar ran out** (G5, skill 148, the fourth filling: 0 grains). The bag holds 112 grains, eight doses of 12. The crusts' pours ran over (22, 19, 18 and 13 grains), the first three fillings took 13 each. `pour_dose` now pours `dose_for(name)`: a full dose, or, when the container keeps fewer than DOSE + 2 grains per dose still to pour (crusts still to make, saucepans still short of it), the kept share less 2, not under DOSE_MIN. The crusts are in R15's rows, so the fillings were recorded again from before the first sugar pour (G6, from skill 120, 40 grains left): 8 grains per filling. The chain check had replayed past that row and was started again.
34. **A saucepan set down on a strawberry half** (G6, skills 146-147). The free-place search for the fourth saucepan off the stove did not see the loose half B of a cut strawberry (only the pieces' own points), and saucepan_3 was set down tilted on strawberry_0's half B. `worktop_points` now takes in the half-B points of every cut piece (af81b9e). G7 went on from G6's checkpoint before skill 146.
35. **Scout merges.** `yirantao/guest-scout` was merged twice: 38072db (40f1b2b: the fridge puts of the tart pans and saucepans, the egg's fridge slot, the saucepan side pinch) and d860e69 (4e3ade1, 55f02b6: a saucepan off the stove for its filling keeps 4 cm clear; the saucepans out of the fridge after the break). Where both sides changed the oven loading, the oracle's `oven_in` kept this branch's pan order (item 30).
36. **A take off the stove lifted the neighbour** (G7, skill 146, `take(saucepan_3)` off stove slot 3 for the fourth filling). The wall pinch took the wall facing saucepan_2, 18 cm away in slot 2; the hand, 20 cm across its fingers, came down inside saucepan_2's rim, lifted it with saucepan_3, and left it upside down on the worktop (tilt 176 deg). `fillings_mixed` still latched, but `fillings_cooking` (all four on the stove at once) never could, and `take(saucepan_2)` at 158 was refused "already out". `GuestChef.pick_pan_rim` now pinches a saucepan's other wall when the default one is within 16 cm (`POT_PINCH_CLEAR`) of another saucepan's cup centre and the other is at least 3 cm clearer (f33e661). From G6's checkpoint before skill 146 (G8): saucepan_2 stayed on the stove; `fillings_mixed` (120,817), `fillings_cooking` (121,969) and `fillings_off_stove` (123,853) latched: 16 of 30.
37. **The fourth tart pan into the fridge** (G8, skill 173). Slid in by its right wall to the rightmost slot (x 4.80), tart_pan_3 caught at the shelf front, tilted up 56 deg and fell to the fridge floor; the retries could not pinch it there. In G7, from the same positions but other code, it had gone in, 2.6 cm left of the slot. The last slot is now 2.5 cm in from the row (`FRIDGE_TART_LAST_IN`, 042f3e1): from the failing state 1.5, 2.5 and 3.5 cm in all went in (3 of 3). G9 went on from before skill 173.
38. **The fourth saucepan into the fridge, open** (G9, skill 177, `put(saucepan_3, fridge)`). The side pinch of saucepan_3's right wall closed too wide on every try (13.0, 33.0, 9.6 mm; `SIDE_POT_W_MAX` 9.5 mm) and the pan was set back each time: the filling lies against that wall. Dev runs from the state before 177 with the limit at 10.5 or 14 mm: the third try held (10 mm), but the pan stopped at (4.69, -0.65, 1.41), on the upper shelf's front edge, not in. Skills 174-176 (saucepan, saucepan_1, saucepan_2) went in, saucepan_1 on its second try. Next to try: turn the pan so the filling lies away from the pinched wall before the pinch, or set it down for room the way `pan_side_up` does, then look at why the slide stops at the shelf front. Stopped here at the session's time limit. *Closed by item 40: the cause was the saucepans' yaw, not the pinch.*
39. **The packaged trace and its video.** The trace is closed with a copy that records nothing (`--continue runs/seg/G9 --rows 187 --resume runs/seg/ck_G9/s177.pkl --steps 177`, `runs/seg/FINAL`), so it ends after skill 176 with no failure in it. The video was rendered from the replay in two parts with the digest checked after every row: rows 0-154 from reset (the first 7,273 frames of the chained render VID1, which went on into G7's rows and was cut there), and rows 155-186 from the exact checkpoint at the end of row 154 (`guest_dessert_trace_video --replay-from runs/seg/ck_G6/s146.pkl`, new: frames are drawn at the same control steps as from reset, so the parts join), then joined.

The entries below (40 on) are from 2026-12-11. They finished the trace from G9's checkpoint before skill 174, segment by segment as in item 27 (G10, G11, G12).

40. **The fourth saucepan into the fridge (item 38), fixed.** The saucepans had gone into the fridge with the yaw they had on the worktop, 45-67 deg from handle-out. saucepan_2's handle (x 4.63-4.70) lay over slot 3, and saucepan_3 met saucepan_2's cup on the way in. `saucepan_to_fridge` now checks the handle's direction first (`handle_yaw`, 0 = pointing out of the fridge). Beyond 20 deg (`FRIDGE_POT_YAW_TOL`) it sets the pan down on the worktop (`saucepan_to_counter(..., handle_to=0)`, the zones cut at `SIDE_POT_X_MAX`), turning it in the hand in steps of up to 45 deg (`turn_held_saucepan`, to within 4 deg) before the set-down, and then takes it to the fridge as before (7e4b77b). A first version also pinched 10 mm under the rim on the worktop (G10, try 1): the slot-0 saucepan landed 2.9 cm right of its slot, saucepan_1 then sat on its rim and the next put was refused. That depth was reverted (c840db6). G10 (`--continue runs/seg/FINAL --rows 183 --resume runs/seg/ck_G9/s174.pkl`): skills 174-178, all four saucepans in, with one retry at 175, two at 176 and one at 177 (each "could not pinch ... by its side wall", then in). `close(fridge)` at 178 latched `food_chilled` and `ingredients_restored` (step 140,261); the strawberry pieces left out by retries (item 12) had been put back by the earlier fridge trips, and the oracle's `leftovers` step (169) found none. G10 went on to load the dishwasher (179-185, `tools_washed`) and stopped at 186 (item 41); its rows up to skill 179 are kept.
41. **The whisk off the dishwasher rack** (G10, skill 186, `put(whisk, stack_1_main_group_3)`): "could not take the whisk off the rack" four times. The whisk lay 5.6 cm from the rack's right side walls (`dishwasher_main_group_g61` and `g62`, x 2.274 and 2.324), and the open fingers came down on their top. Gripping further along the handle and squaring the hand's heading did not help. `GuestChef.RACK_SPOT["whisk"]` is now 4 cm left of the lemon tart's, x 2.175 (60db9a2). G11 (`--continue runs/seg/G10 --rows 193 --resume runs/seg/ck_G10/s180.pkl`) redid the dishwasher load from skill 180 (`tools_washed`) and took the whisk off at the first try; `tools_restored`, then the whole afternoon: fridge out (`food_out`), the four tips (`tarts_filled`), the oven (`tarts_loaded`, `tarts_baked`, `knobs_zeroed_again`, `tarts_out`), the saucepans' dishwasher batches (`saucepans_washed`, `saucepans_restored`) and the four serving trips (`living_room_returned`, `tarts_served`).
42. **The afternoon tips (open at the last stop).** From the scout's state before `tip(saucepan_3, tart_pan_3)` (`owb-wt-guest-scout` `runs/scout/ck_N1/s209.pkl`) the lump stayed wedged between the cup's mouth and the palm (contact with `gripper0_right_hand_collision`). A pitch sweep of the wall pinch: 20 and 25 deg could not pick the pan, 30 deg did not turn it far enough, 32 deg tipped the lump into the pan, 35 and 38 deg left it in; `tip_by_handle` could not pick the pan. `tip_into` now tips again at the pitches `TIP_WALL_PITCH_AGAIN` (32, 38, 33 deg) after the 35 deg tip when the lump is still in the saucepan and the saucepan is upright (`R[2,2]` at least 0.97), and fails as before otherwise (907b692; from the scout state: 35 deg left it in, 32 deg tipped it). G11 was recorded before this commit, with the single 35 deg pitch: 206, 207 and 209 tipped at the first try, 208 (`tip(saucepan_2, tart_pan_2)`) on its third.
43. **The dishwasher door crept open after the last close.** G11 reached 30 of 30 milestones with `success` false: at the end the dishwasher was open (34.6 deg). The door has no spring; pushed shut at speed it bounced off its stop to about 2.4 deg, and from there it opened under its own weight, slowly at first: past the 3 deg the sensing calls open in about 1,500 steps, fully open in about 7,000. The chef's log reads "door at -0.006 rad" for every close, but that is the press, not where the door came to rest; the close examined (263) bounced, and it was the last one, so nothing opened the door again before the end and it was undone during the serving. `GuestChef.close_dishwasher` now waits 12 steps after the press and presses again when the door is more than 0.5 deg open (`DW_SHUT_DEG`), up to three times (546f37a). From G11's state before 263: one re-press, then the door stayed at 0.00 deg for 5,000 steps. G12 (`--continue runs/seg/G11 --rows 279 --resume runs/seg/ck_G11/s263.pkl`) redid 263-278: 30 of 30 and `success` true.
44. **The packaged trace and its video.** The trace is G12 (ten segments; the README lists them). The video joins three renders from the replay, each checking the digest after every row: the first 8,792 frames of item 39's video (rows 0-182, up to control step 131,889, the state G10 went on from), rows 183-264 of G11 rendered from `runs/seg/ck_G9/s174.pkl`, and rows 265-294 of G12 from `runs/seg/ck_G11/s249.pkl` (rows 265-278 are the same in G11 and G12). Frames are drawn every 15 control steps counted from reset in each part, so they join without a gap or a repeat.

**Status (2026-12-11).** The seed-1 reference trace, recorded segment by segment (item 27) and checked by one replay from reset in a new process, reaches **30 of 30 milestones with `success` true**. It runs skills 0-278 of the sequence (295 rows with retries), 211,156 control steps, 10,558 simulated seconds, in ten segments: R15 (rows 0-85), G1, G2, G3, G6, G8, G9, G10, G11 and G12 (code from 02fa288 to 546f37a; the README lists them). The milestones and the control step each latched at: `living_room_found` 241, `cards_read` 2,529, `back_in_kitchen` 3,036, `recipe_stowed` 3,949, `tools_out` 15,883, `ingredients_out`, `butter_cut`, `fruit_cut` and `crusts_in_pans` 63,744, `crusts_loaded` 68,639, `crusts_baked` 70,024, `knobs_zeroed` 71,158, `crusts_out` 75,507, `fillings_mixed` 120,817, `fillings_cooking` 121,969, `fillings_off_stove` 123,853, `food_chilled` and `ingredients_restored` 140,261, `tools_washed` 144,102, `tools_restored` 148,125, `food_out` 156,070, `tarts_filled` 168,451, `tarts_loaded` 175,252, `tarts_baked` 176,645, `knobs_zeroed_again` 177,779, `tarts_out` 181,847, `saucepans_washed` 200,851, `saucepans_restored` 203,363, `living_room_returned` 205,095, `tarts_served` 211,156. Retried skills after skill 173: 175, 176 (twice), 177 (the fridge pinches), 208 (the tip, twice) and 213 (an oven load, "lost the tart_pan on the way up").
- The replay check passed (`verified` true): in one new process from reset, `guest_dessert_skill_oracle --no-offscreen --verify runs/seg/G12` (4 h 9 min on one core), the logged native actions reach the same state digest after each of the 295 rows, the same milestones after every skill, the same 30 latch steps and the same digest at each latch, and the final digest `17e2e268…`.
- Packaged in `assets/evaluation/guest-dessert-v1/skill-oracle-seed-1/` (`actions.jsonl.gz`, `manifest.json` with the ten segments, `summary.json`, `verification.json`, a README one level up). This is the reference trace plan row 6 asks for. Checkpoint bank index (`checkpoints.json`, K = 0-30, one per latch row plus the start) in the same directory. Its states (`states/kNN.pkl`, git-ignored, on vector) came from the recorder's exact checkpoints where one has the checkpoint's digest and from a replay for the rest (`runs/bank_fast.py`): K = 6-30 from the recorder's checkpoints, K = 0-5 by replay (48 MB in all). `check` restores all 31 with the right digest and milestones, and the trace's actions from K 20, K 28 and K 29, restored by state, reach K 21, K 29 and K 30 with the same digests.
- The video was rendered from the replay only, with the digest checked after every row: on vector at `runs/video/guest-dessert-seed-1-FINAL.mp4` (114 MB, 14,107 frames, 470 s at 30 fps, a frame every 15 control steps; three renders joined, item 44), with `guest-dessert-seed-1-FINAL.json` beside it (seed, the milestones and their control steps, control steps, rows, frame spacing, fps, length). It is not in git.
- Evaluator scores: fruit needed lemon 1, strawberry 4, blueberry 5; taken in all lemon 1, strawberry 4, blueberry 5 (exact in total; at first use strawberry 1 of 4, 3 refetches, count penalty 3). Doors: first door `door_right`, correct, no wrong opens, four serving trips. Seats: 4 of 4 correct, all four at the first placement (chance 1.5).

Open:
- **The budget** (Alignment with OWB): set on 2026-12-12 to twice this trace (590 calls, 105,578 decisions of 4 control steps, 422,312 control steps); it was the provisional 75,000 decisions.
- **One seed only.** The other seeds have not been run; the oracle's fixes were made against seed 1's states.
- **The recorded tip rows predate item 42's retries**, and the rows before 263 predate item 43's re-press: a fresh run from reset at HEAD would differ from the trace there (the trace is fixed by its actions, and the replay check does not depend on the code of the skills).
- **Wall time.** About 30-60 s of wall time per skill when it works; the replay check from reset takes about as long as the recording.
- **Stale event messages after a restore.** The first row of every segment after the first (rows 86, 102, 104, 123, 155, 182, 183, 193, 279) has, besides its own feedback, one-shot event messages from long before: "a click from the oven: the door unlocks", "the oven door shuts with a click", "the blade cuts through; it falls apart in two halves". The state digests and milestones are not affected (the replay check passed), but the logged feedback of those rows differs from what a continuous run would show. **Fixed 2026-12-12.** Cause: the messages come from `lemon_tart_model.Senses`, which reports what changed since its `snapshot`; the oracle builds its Senses at reset and restores the checkpoint afterwards (`--resume`, `--continue` with `--resume` or `--graft`), and nothing carried the snapshot over, so the first update compared the restored state with the reset. `Senses.resync()` takes the current state as already reported; `guest_dessert_skill_oracle` (and `lemon_tart_skill_oracle --resume`, same pattern) call it after the restore, which gives the next update exactly the uninterrupted run's (that run's last update read the same state; `resync` only reads, the digest is unchanged). The bench's starts were not affected: a skill-bank start builds its Senses after the restore, and a middle-bank start restores the middle interface's Senses with the rest of the Python state (`lemon_tart_state`); `tests/test_guest_dessert_restore_feedback.py` checks both the oracle case and middle-bank starts at K 12 and 20 against the trace's feedback and digests. The recorded rows above keep their stale messages (the trace is fixed by its actions).
- **Tests** (2026-12-11, at 546f37a, one pytest per file, four at a time): all twelve `tests/test_guest_dessert*.py` files pass. `test_guest_dessert_env.py::test_step_time` failed once at 118 ms a step (limit 110) with a recording, a replay check and two video renders running beside it, and passed when run alone.

## Alignment with OWB

Built on `yirantao/guest-align` (from `yirantao/guest-dessert` at 2a2e02f, merged with `yirantao/lt-align` at 110d1d9), mirroring the lemon tart's registration. The merge changes no guest dynamics, controller or reset state: reset digests, random-action rollouts (seeds 1 and 3) and a `pass` skill give the same digests before and after. The one guest-side change it needed: `GuestChef.knife_hits` returns 0, so the lemon tart's new turn of the blade off the seam (`MixChef.cut`, lt-align 58062b9) is off in this task.

**Merged into `yirantao/guest-dessert`** (2026-12-08), on top of the oracle fixes of items 16-26. Checked on the merged code: the R15 partial trace replays bit for bit from reset (`--verify`: all 92 row digests, the milestones after every row, the five latch steps and latch digests, final digest `520612da…`); a version-3 checkpoint taken mid-replay (after row 80, control step 50,046) restores and continues bit-identically to the uninterrupted replay for the remaining 6,701 steps, into the same environment and into a new one; the guest and lemon test files pass.

- **Task id** `mobile_manipulation/guest-dessert-v1` (`owb/bench/tasks.py`, in `core-v1.json`, seeds as for the other tasks), backend `guest_dessert` (`owb/bench/framework.py`: `GuestDessertAdapter`, a `LemonTartAdapter`), so `owb.make_env`, `owb list` and `owb run` take it. Schema 5 `robot` control and `robot_state`, as the lemon tart.
- **Budgets** (as shipped, 2026-12-11; this bullet first said 75,000 decisions, provisional, then 11,194 from seeds 1 and 7). The task's default interface is the middle one, so `GUEST_DESSERT_BUDGET` (the task's `max_steps`, core-v1, and `make_env`'s default) is **11,800 decisions**: 2x the largest verified middle oracle (seeds 1, 7, 19 and 23; the largest is seed 19's), from `guest_dessert_interact.BUDGET` (6338 calls, 11,800 decisions, 60,730 control steps, 152,112 s wall). The native and skills interfaces' budgets are twice the verified seed-1 skills reference trace (295 skills, 211,156 control steps, 52,789 decisions of 4), per count, as the lemon tart's skills budget (`lemon_tart_skills.BUDGET`): `GUEST_DESSERT_NATIVE_BUDGET` is **105,578 decisions** (the native interface's `NATIVE_MAX_STEPS`, and the skills interface's primitives), and `guest_dessert_skills_full.BUDGET` is 590 calls, 105,578 primitives, 422,312 control steps and a 50,400 s (14 h) wall cap that does not bind first (2026-12-12; before, both were the provisional 75,000 decisions, 2x the oracle estimate of about 150,000 control steps). `PROVISIONAL_BUDGETS` is empty. One seed is verified for the skills, so the skills budgets rest on seed 1 alone (the middle ones on four seeds). See [guest-middle-interface.md](guest-middle-interface.md).
- **Bench env** `owb/tasks/guest_dessert_bench.py`: `GuestDessertConfig` (the lemon tart's config plus `seat_control`, `order_control`, `count_control`, `door_control`, `session_break`, `wm_window`: the agent's declared recent-context window as limits by unit, e.g. `{"decisions": 4096}`, a bare number being decisions) and `GuestDessertBenchEnv`. It builds GuestDessert exactly as the oracle's `make_env` does by default, without the offscreen renderer (as the `--no-offscreen` reference trace: seed 1 resets to `b1486f…`), and attaches the camera's render context after reset and any checkpoint restore, without the `mj_forward` robosuite's constructor runs, so nothing in the simulation changes; the camera image is robosuite's own `<camera>_image`, rendered once per decision (identical to robosuite's camera observable after every step; at reset it shows the final reset scene). With a checkpoint bank whose `checkpoints.json` says `has_offscreen_renderer: true` it builds with the renderer on, as that trace was. The instruction carries the task text, the recipe card, the name card, the door plaque (with `door_control`), the room and the time of day; `info` carries `feedback`, `name_card`, `recipe_card`, `room`, `time_of_day` (and `door_plaque`); milestones come from the tracker. The bench counts its decisions into `env.decision_count` (1 for the first decision after reset or a skill-oracle checkpoint start; a middle-oracle checkpoint start goes on with its trace's count, 2026-12-11), so the tracker's delays come in decisions as well as in control steps and seconds. With `session_break` the decision in which the break happens is truncated, with `info["session_break"]`, so `run_task` and any common-interface runner end the first session there (and `knob_memory` labels up2 and down2 `across_session`); a two-session runner continues the same native env (`env.native.step`) for the afternoon with the agent's context cleared. Without it the episode runs on through the break. `memory_report()` gives `WM-GD1`, knob memory (down1, up2, down2), the door route, seat binding and restore opens for the evaluator, each with the shared summary fields of [working-memory-probes.md](working-memory-probes.md) (contract section 7: `milestone`, `kind`, `load`, `solved`, `attempts`, `first_attempt_correct`, `cue_reads`, `first_attempt_delay`, `solve_delay`; None where the tracker records nothing, e.g. `solve_delay` outside the knobs) plus each probe's own scores. It is not under `evaluator_state()["working_memory"]` (the tracker's state is unchanged). (When this was written the middle interface was not built; it is now the default, [guest-middle-interface.md](guest-middle-interface.md).)
- **Model runner** `owb/scripts/guest_dessert_model.py`, as `lemon_tart_model.py` (interfaces `middle`, the default, `low_level` and `skills`; a middle run uses `guest_dessert_interact.BUDGET` (6338 calls, 11,800 decisions, 60,730 control steps, 152,112 s wall) with every transport; a skills run uses `guest_dessert_skills_full.BUDGET` (590 calls, 105,578 primitives, 422,312 control steps, 50,400 s wall); the budget numbers below are the low-level ones), with `--session-break`, `--wm-window` (`N` decisions, or `decisions=N,seconds=S,steps=K`), `--door-control` and a `scripted` transport that calls no model (recorded as model `scripted`, with `transport` in the config, status, summary and results; `--model` is refused with it). Its low-level default `--max-actions` is the native budget (`GUEST_DESSERT_NATIVE_BUDGET`, 105,578 primitives of 4 control steps); `--max-calls` stays at 200, a short pilot: a call runs at most 30 primitives, so a `--session-break` run, which has to get through the morning (the break follows milestone 20 of 30, which the skill oracle latches at control step 148,125 of 211,156), needs `--max-calls` in the thousands, set explicitly. Every run writes `milestones.json` (per-milestone efficiency, as the worlds' runners; [guest-dessert-model-pilots.md](guest-dessert-model-pilots.md)). Tested only with fake and scripted clients (`tests/test_guest_dessert_model_runner.py`).
- **Checkpoint bank** `owb/scripts/guest_dessert_checkpoints.py`, as the lemon tart's (3b3c146): `index TRACE` writes `checkpoints.json` (one per milestone row, plus the start), `build TRACE` replays the action log (every row's digest checked) and saves `states/kNN.pkl`, and `check TRACE [--replay]` restores each and checks the digest and milestones. A bench checkpoint start restores by state, or by replay when no state file exists, into an env built as the bank's trace was. Tested on a short synthetic trace recorded as the reference trace is, without the offscreen renderer (`tests/test_guest_dessert_checkpoints.py`: a checkpoint start through `make_env` continues like the recording) and on a real 366-action trace (a `pass` to the living room). The real seed-1 reference trace has its bank: K = 0-30, reset and the end of each milestone skill (`assets/evaluation/guest-dessert-v1/skill-oracle-seed-1/checkpoints.json`). The default (middle) interface has its own bank from its four verified middle traces, exact saved states through the lemon tart's shared code (`owb/scripts/guest_dessert_middle_checkpoints.py`, [guest-middle-interface.md](guest-middle-interface.md#checkpoint-starts)).
- **`door_control`**: a plaque (0.32 × 0.12 m, 1.45 m up, 0.18 m beside the door, on the kitchen side) names the room behind each door. It is drawn: a worldbody geom in group 1 with no collision (`contype` and `conaffinity` 0) and no mass, with a cube texture from `owb/assets/guest_dessert/plaque_<room>.png`, one per room for every door, stored turned half round because the box's kitchen face shows it mirrored and upside down (the front plaque used to be drawn upside down; `tests/test_guest_dessert_door_control.py` renders each plaque face-on and checks it reads the right way round). Its text ("a plaque beside the door reads: …") is given while the base is in the kitchen within 1 m of a plaque. With the flag off nothing is added: the model arrays are those of the tree before the change (apart from the counter tops' debug colours, which RoboCasa draws from the unseeded global RNG at every build), and the reset digests are the same. With it on, `nbody`, `njnt`, `nq` and the reset digests are unchanged (`tests/test_guest_dessert_door_control.py`).
