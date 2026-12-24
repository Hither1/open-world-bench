# Guest dessert: tarts for four guests

`mobile_manipulation/guest-dessert-v1` is the longer of the two
[RoboCasa kitchen tasks](mobile-manipulation-tasks.md). The robot reads
four guests’ orders, prepares four tarts and serves each one at the right
seat after a break. The [middle interface](guest-middle-interface.md)
is the default. See [reference runs and budgets](status-2026-12-12.md)
and the [model runner](guest-dessert-model-pilots.md).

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
- No chairs: the placemats mark the seats. The world code keeps a disabled chair set (`CHAIRS_ENABLED = False` in `guest_dessert_world.py`).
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
| Tart pans ×4 | In the saucepans' drawer, a column of four to the right of the saucepans (four do not fit on the dishwasher rack beside the bowl) |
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
    - **The break.** The afternoon starts on the step when `food_chilled`, `ingredients_restored` and `tools_restored` have all latched. On that step the four name cards are moved under the floor (the `Baker._park_joint` pattern), whether or not they were put back, and all three room doors are shut (`shut_doors`: angle 0, at rest). This re-arms every door, so the first door moved in the afternoon is a fresh choice, and it is the route-memory answer (step 15). If the robot is standing in a doorway at that step, its door is shut against the base; the reference keeps the robot in the kitchen, clear of the doorways, when the break latches. `info["time_of_day"]` changes from "morning" to "afternoon". With `session_break=True`, the runner ends the session there: the world state is kept, and the agent resumes with only the memory its evaluation condition allows, as in the session variant of [mobile-manipulation-tasks.md](mobile-manipulation-tasks.md). Recent context is cleared, and nothing is replayed or summarised for it.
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

This is the PandaOmron's 12-dimensional `HYBRID_MOBILE_BASE` action, as in the lemon tart ([kitchen guide](mobile-manipulation-tasks.md)). Nothing is scripted. The robot pushes doors, drives through doorways, and picks up cards and pans with its own actions.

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

## Alignment with OWB

The [task registry](../owb/bench/tasks.py) and [core suite](../owb/bench/suites/core-v1.json)
use 11,800 decisions for the middle interface. The native interface has a
separate limit of 105,578 decisions. The [benchmark adapter](../owb/tasks/guest_dessert_bench.py)
exposes the diagnostic controls described above. Compare results within one
interface and information condition.

Reference runs are available for the [middle interface](../assets/evaluation/guest-dessert-middle-v1/)
and [skills](../assets/evaluation/guest-dessert-v1/README.md). The
[seed-1 recording](../videos/guest-dessert/README.md) shows the middle
controller completing all 30 milestones. Use the corresponding checkpoint
index and simulator version for each trace. A fresh replay must match the
recorded state digests before its results can be compared.
