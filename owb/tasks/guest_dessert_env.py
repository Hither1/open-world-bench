"""RoboCasa scene for the guest dessert: the lemon tart's kitchen plus three rooms.

`GuestDessert` is `LemonTart(flow="full")` in the extended world of
`owb/tasks/guest_dessert_world.py` (phase 1: three doorways with unsprung
doors, three room shells, the living-room and decoy furniture placed by the
`guest_dessert/doors` stream, the coffee machine and paper towel taken off the
counter) with the guest dessert's objects of `owb/tasks/guest_dessert_prep.py`
(phase 2: four of every vessel, fruit for four tarts, name cards, punnets;
`GuestPrepKit` in place of the lemon tart's `PrepKit`).

Phase 3 (this file and `owb/tasks/guest_dessert_mix.py`): the guest
dessert's own sensing (`_sense_flow`, one vectorised pass per step over every
object, piece, grain, lump and contact), the mixing of crusts and fillings by
the exact-recipe rule, the text channels in `info` (instruction, recipe card,
name card, room, time of day), the break, and `evaluator_meta` /
`evaluator_state`. The lemon tart's 21-milestone tracker and its Baker do not
run here. Phase 4 (`owb/tasks/guest_dessert_flow.py`): the 30 milestones and
the evaluator-only scores are `GuestTracker`, plugged in through
`_make_tracker`, which asks for the break through `break_due`; `GuestBaker`
draws the baked crusts and fillings.
Importing this module needs robocasa. The spec is `docs/guest-dessert-task.md`.
"""
from __future__ import annotations

import numpy as np
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models.fixtures import Counter, Floor

from owb.tasks import guest_dessert_flow as gflow
from owb.tasks import guest_dessert_mix as mix
from owb.tasks import guest_dessert_prep as gprep
from owb.tasks import guest_dessert_world as world
from owb.tasks import lemon_tart_flow as flow
from owb.tasks import lemon_tart_lock
from owb.tasks.lemon_tart import DISHWASHER, FRIDGE, STOVE, TOASTER_OVEN
from owb.tasks.lemon_tart_env import DISHWASHER_SHUT, HEAPED, OBJECT_GROUPS, OBJECT_SCALES, LemonTart

# ---------------------------------------------------------------- texts
INSTRUCTION = (
    "Four guests are waiting in the living room for tarts. The living room is behind one of the three doors out "
    "of the kitchen; you can only tell which by going through. At each guest's seat a name card says who sits "
    "there and which tart they want. Pick up each card to read it, then put it back where it was.\n\n"
    "Back in the kitchen, the recipe card is in a drawer or an overhead cabinet. Take it out to read it, then put "
    "it back in the same place and close the door. You may do this again later.\n\n"
    "Butter, egg, lemons, strawberries, and blueberries are in the fridge. Take out only as much fruit as the "
    "guests' tarts need. Flour and sugar are each in a drawer or an overhead cabinet. The four saucepans and the "
    "four tart pans are kept together in a drawer. The bowl and the whisk are split between the dishwasher and a "
    "drawer or an overhead cabinet. The knife is in a drawer or an overhead cabinet.\n\n"
    "This morning, make and bake the four crusts, and make the four fillings and cook them on the stove. Before "
    "the break, put the four crusts and the four fillings in the fridge, put the flour, sugar, egg, and any fruit "
    "you did not use back where they came from and close the doors, and load the bowl, whisk, and knife into the "
    "dishwasher, then put each one back where it started.\n\n"
    "This afternoon, fill and bake the tarts. Load the four saucepans into the dishwasher, then put them back "
    "where they started. Take each tart to the living room and put it on the mat of the guest who ordered it. "
    "The name cards will have been cleared away by then."
)
RECIPE = (
    "Guest tarts. Every tart is made the same way. Only the fruit is different.\n"
    "Lemon tart: half a lemon. Strawberry tart: 2 strawberries. Blueberry tart: 5 blueberries.\n"
    "Cut lemons and strawberries in half. Blueberries go in whole.\n\n"
    "Cut each butter in half: one half for a crust, the other half for a filling.\n\n"
    "Crusts, one at a time: pour flour and sugar into the bowl, put one butter half in, and stir with the whisk "
    "held upright with its head in the bowl. Pour the bowl into an empty tart pan. Make four crusts.\n"
    "Unlock the toaster oven by pressing the button to the left of the knobs, then open the door. The door locks "
    "again every time it closes.\n"
    "Pull out the rack, put the four tart pans in, and close the door.\n"
    "{knobs}"
    "Unlock the door, open it, take the four tart pans out, and close the door.\n\n"
    "Fillings, one saucepan for each tart: pour egg and sugar into the saucepan, put one butter half and the fruit "
    "for that tart in, and stir with the whisk the same way. When all four fillings are made, put the four "
    "saucepans on the stove together, then take them all off.\n\n"
    "Pour each filling into a crust. Bake the four tarts again the same way: unlock, open, put the pans in, close "
    "the door, {knobs_again}, unlock, open, take the pans out, and close the door."
)
# matched controls (diagnostic only; spec, Matched controls)
ORDER_CONTROL = "\n\nThe guests' orders: {}."
COUNT_CONTROL = " Take out {} from the fridge."
TIMES = ("morning", "afternoon")


def recipe_text(knob_mode="recipe", orders=None) -> str:
    """The recipe card's text. `orders` ({seat colour: kind}) adds the order_control lines."""
    knobs, again = flow.KNOBS[knob_mode]
    text = RECIPE.format(knobs=knobs, knobs_again=again)
    if orders:
        text += ORDER_CONTROL.format(", ".join(f"{colour} mat: {kind}" for colour, kind in orders.items()))
    return text


def count_text(need: dict) -> str:
    parts = []
    for kind in gprep.KINDS:
        n = need[kind]
        plural = {"lemon": "lemons", "strawberry": "strawberries", "blueberry": "blueberries"}[kind]
        parts.append(f"{n} {kind if n == 1 else plural}")
    return COUNT_CONTROL.format(", ".join(parts[:-1]) + f", and {parts[-1]}")


# ---------------------------------------------------------------- sensing constants
TRACKED = (flow.CARD, "flour", "sugar", "egg", "bowl", "whisk", "knife") + gprep.SAUCEPANS + gprep.TART_PANS \
    + gprep.NAME_CARDS
PIECES = gprep.CUT_PIECES + gprep.BLUEBERRIES  # 16 cut (two units each) and 21 whole
HAND_AWAY = 0.25  # the gripper farther than this from an object: the hand is away
IN_HAND = 0.05  # a piece this close to the gripper is being carried, not put in a vessel
IN_ABOVE = 0.03  # "in" a vessel: up to this far above its rim (spec, Procedure)
GRAIN_ABOVE = 0.02  # as the lemon tart's grain count
DROPPED_Z = 0.25  # resting below this: on the floor, out of the gripper's reach
CARD_LIFT = 0.02  # a name card is held when lifted this far off the table between both finger pads
CARD_SECONDS = 5.0  # its text clears this long after the pickup
MAT_RADIUS = 0.10  # a tart pan whose centre is this close to a placemat's centre is on it
PAN_LUMP_INSET = 0.012  # a lump in a tart pan: within the pan's radius less this
PARKED_Z = -1.0  # below this, a body is out of the scene (parked)
CARD_PARK = np.array([-9.6, -4.2, -3.2])  # where the break puts the name cards


class SenseOnlyTracker:
    """Keeps the last sensed state and latches nothing (phase 3's stand-in for GuestTracker; kept
    for sensing-only runs: `GuestDessert._make_tracker` returns a GuestTracker).

    The environment needs a tracker with this interface: `reset`, `update(state)`,
    `consume_reward`, `succeeded`, `public_state`, `evaluator_state` and
    `break_due` (true on the step the afternoon is to start)."""

    def __init__(self, homes, storage_ids):
        self.homes = dict(homes)
        self.storage_ids = tuple(storage_ids)
        self.reset()

    def reset(self):
        self.done = {}
        self.last_state = None
        self.break_due = False

    def update(self, state):
        self.last_state = state
        return []

    def consume_reward(self):
        return 0

    @property
    def recipe_visible(self):
        return True

    @property
    def succeeded(self):
        return False

    def public_state(self):
        return {"milestones": dict(self.done), "success": False}

    def evaluator_state(self):
        return self.public_state()


class GuestDessert(LemonTart):
    """The lemon tart's fixed kitchen with three doors out of it and a room behind each."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("flow", "full")
        kwargs.setdefault("horizon", 250_000)
        self.room_by_door = None
        self.guests = None
        # With session_break the runner ends the session at the break (info["session_break"]).
        self.session_break = bool(kwargs.pop("session_break", False))
        # matched controls, diagnostic only (spec, Matched controls)
        self.seat_control = bool(kwargs.pop("seat_control", False))
        self.order_control = bool(kwargs.pop("order_control", False))
        self.count_control = bool(kwargs.pop("count_control", False))
        # plaques beside the doors name the rooms behind them (world.add_plaques; only when on)
        self.door_control = bool(kwargs.pop("door_control", False))
        # the agent's declared recent-context window, for fruit_counts.wm_valid (evaluator only)
        self.wm_window = kwargs.pop("wm_window", None)
        # agent decisions so far, if the runner counts them (delays are also reported in decisions)
        self.decision_count = None
        self.mixer = None
        self.guest_baker = None
        self._sense_cache = None
        self.time_of_day = TIMES[0]
        self.consumed_units = set()  # (piece, unit) taken out of the scene by mixing
        self.cleared_cards = set()  # name cards cleared at the break
        super().__init__(*args, **kwargs)

    # LemonTart.__init__ builds a PrepKit before the model is loaded; the guest
    # dessert's kit takes its place as it is assigned.
    @property
    def prep(self):
        return self.__dict__.get("_guest_prep")

    @prep.setter
    def prep(self, kit):
        if kit is not None and not isinstance(kit, gprep.GuestPrepKit):
            kit = gprep.GuestPrepKit(self, kit.cut_rule)
        self.__dict__["_guest_prep"] = kit

    # ---- world ----
    def _setup_model(self):
        # the arena is built from layout 001 with doorways and room shells
        with world.guest_layout():
            super()._setup_model()

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        if not self.flow:
            return
        # the lemon tart's draw, from the same generator, with the saucepans
        # kept to a drawer and the tart pans in the saucepans' drawer
        rng = np.random.default_rng(None if self.seed is None else [int(self.seed), self._homes_draw()])
        self.homes = gprep.assign_homes(
            [fixture.name for fixture in self.drawers], [fixture.name for fixture in self.cabinets], rng
        )
        self.knife_home = self.homes["knife"]
        self.tracker = self._make_tracker()

    def _make_tracker(self):
        """The 30-milestone tracker; the episode's guests and doors are given to it at every reset."""
        return gflow.GuestTracker(self.homes, self.storage_ids, self.guests, self.room_by_door,
                                  self.session_break, self.wm_window)

    def _flow_obj_cfgs(self):
        # The tart pan is sampled where the lemon tart samples it (a counter slot,
        # as a dishwasher object) and moved into the pans drawer at reset with the
        # other three: RoboCasa's sampler never sees the guest layout.
        homes = self.homes
        self.homes = dict(homes, tart_pan=DISHWASHER)
        try:
            cfgs = super()._flow_obj_cfgs()
        finally:
            self.homes = homes
        for cfg in cfgs:
            if cfg["name"] == "saucepan":
                cfg["object_scale"] = gprep.SAUCEPAN_SCALE
        return cfgs

    def sample_object(self, groups, **kwargs):
        """The guest models are built directly, after the lemon tart's default draw (discarded)."""
        if gprep.is_guest_asset(groups):
            name = next(n for n, path in self.prep.sources().items() if path == groups)
            Kitchen.sample_object(self, OBJECT_GROUPS[name], **dict(kwargs, object_scale=OBJECT_SCALES.get(name)))
            info = dict(groups_containing_sampled_obj=[], groups=groups, cat=groups.rsplit("/", 1)[-1].split(".")[0],
                        split=None, mjcf_path=groups)
            return dict(mjcf_path=groups, scale=1.0), info
        return super().sample_object(groups, **kwargs)

    def _load_model(self, attempt_num=1):
        super()._load_model(attempt_num=attempt_num)
        # after the objects are placed, so that no placement sees the freed counter
        self.removed_appliances = world.remove_appliances(self)

    def _create_objects(self):
        super()._create_objects()
        # the run's generator is back by now; none of this draws from it
        self.room_by_door = world.draw_doors(self.seed)
        self.guests = gprep.draw_guests(self.seed)
        world.add_doors(self.model)
        robot = self.robots[0].robot_model
        roots = {robot.root_body} | ({robot.base.root_body} if getattr(robot, "base", None) is not None else set())
        world.add_furniture(self.model, self.room_by_door, world.robot_bodies(self.model, roots))
        mix.add_bodies(self.model, {pan: self.objects[pan].root_body for pan in gprep.TART_PANS})
        if self.door_control:
            world.add_plaques(self.model, self.room_by_door)

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.expose_object_state:
            return observables
        # the added objects' poses are privileged too
        prefixes = tuple(f"{name}_" for name in self.objects)
        for name, observable in observables.items():
            if name.startswith(prefixes):
                observable.set_active(False)
                observable.set_enabled(False)
        return observables

    def _setup_scene(self):
        # Kitchen._reset_internal calls this after the simulator's reset and before
        # its settling steps; the guest objects are put in place after those steps
        # (GuestPrepKit.reset)
        super()._setup_scene()
        if self.prep is not None:
            self.prep.park_grains()

    def _reset_internal(self):
        if self.mixer is not None:
            self.mixer.unfreeze()  # model flags of the last episode's parked pieces, before anything is placed
        super()._reset_internal()
        world.shut_doors(self)
        if self.mixer is None:
            self.mixer = mix.Mixer(self)
        else:
            self.mixer.reset()
        if self.guest_baker is None:
            self.guest_baker = gflow.GuestBaker(self)
        else:
            self.guest_baker.reset()
        if hasattr(self.tracker, "configure"):
            self.tracker.configure(self.guests, self.room_by_door, self.session_break, self.wm_window)
        self._reset_watch()

    def update_state(self):
        """Kitchen.update_state without the two parked appliances (their buttons are under the floor)."""
        super(Kitchen, self).update_state()
        for name, fixture in self.fixtures.items():
            if not name.startswith(world.REMOVED_APPLIANCES):
                fixture.update_state(self)

    # ---- helpers ----
    def move_free(self, joint, pos, quat=(1.0, 0.0, 0.0, 0.0)):
        """Put a free joint's body at `pos` (world), at rest."""
        sim = self.sim
        adr = sim.model.get_joint_qpos_addr(joint)[0]
        vadr = sim.model.get_joint_qvel_addr(joint)[0]
        sim.data.qpos[adr:adr + 3] = pos
        sim.data.qpos[adr + 3:adr + 7] = quat
        sim.data.qvel[vadr:vadr + 6] = 0.0

    def door_angles(self):
        """{door: hinge angle, rad}. Privileged: not in the policy's observation."""
        return world.door_angles(self)

    def living_room_door(self):
        return next(door for door, room in self.room_by_door.items() if room == "living room")

    def room_of(self, xy, last=None):
        """The room whose floor rectangle holds `xy` (world)."""
        return world.room_at(xy, self.room_by_door, last)

    def name_card_text(self, card: str) -> str:
        """The text printed on `name_card_k` (the guest at seat_k). Privileged: the
        policy reads it only through the held-card channel."""
        return gprep.name_card_text(self.guests[f"seat_{card.rsplit('_', 1)[-1]}"])

    def needed(self) -> dict:
        """Whole fruit to take out for this episode's orders (privileged)."""
        return gprep.needed(gprep.order_counts(self.guests))

    def base_xy(self):
        ids = self._sense_ids()
        return np.array(self.sim.data.site_xpos[ids["base_site"]][:2])

    # ---------------------------------------------------------------- sensing
    def _sense_ids(self):
        """Ids and geometry for `_sense_flow`, built once per compiled model."""
        import mujoco

        model = self.sim.model._model
        key = model  # the object, not its id(): an id can be reused after a hard reset frees the old model
        if self._sense_cache is not None and self._sense_cache["key"] is key:
            return self._sense_cache
        sim = self.sim
        bid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        kit = self.prep
        kids = kit.ids()
        robot = self.robots[0]
        out = dict(key=key)
        out["eef_site"] = robot.eef_site_id["right"]
        out["base_site"] = sim.model.site_name2id(robot.robot_model.base.correct_naming("center"))
        out["obj_bid"] = np.array([self.obj_body_id[n] for n in TRACKED])
        # pieces: units (half A, half B of a cut piece; a blueberry is one unit)
        units, ubody, usign, ucentre = [], [], [], []
        for name in PIECES:
            kind = gprep.kind_of(name)
            if kind == "blueberry":
                units.append((name, 0))
                ubody.append(kids["blue"][name])
                usign.append(0.0)
                ucentre.append(np.zeros(3))
            else:
                c = gprep.CUT_SPEC[kind]["centre"]
                for k, (b, s) in enumerate(((kids["a"][name], -1.0), (kids["b"][name], 1.0))):
                    units.append((name, k))
                    ubody.append(b)
                    usign.append(s)
                    ucentre.append(c)
        out["units"] = units
        out["unit_body"] = np.array(ubody)
        out["unit_offset"] = np.array([s * c for s, c in zip(usign, ucentre)])  # half centre, body frame
        out["unit_index"] = {u: i for i, u in enumerate(units)}
        # storage: the fixtures' interior regions (static, as robocasa's obj_inside_of) and cabinet boxes
        boxes = {FRIDGE: self.fridge, DISHWASHER: self.dishwasher, TOASTER_OVEN: self.toaster_oven}
        boxes.update({d.name: d for d in self.drawers})
        # A drawer's region (a kitchen drawer, the fridge's fruit drawer) moves with the
        # drawer: what lies in a pulled-out drawer is still in it. robocasa's interior
        # sites are fixed where the drawer is shut, so the region is shifted by the
        # drawer's slide (joint value times its world axis) every step.
        joints = [model.joint(i).name for i in range(model.njnt)]
        slides = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]

        def slide_of(fixture, key):
            names = [j for j in slides if joints[j].startswith(fixture.name)]
            if fixture is self.fridge:
                names = [j for j in names if key in joints[j]]
            elif fixture not in self.drawers:
                return -1, np.zeros(3)
            if not names:
                return -1, np.zeros(3)
            j = names[0]
            return int(model.jnt_qposadr[j]), np.array(sim.data._data.xaxis[j])

        regions = []
        for owner, fixture in boxes.items():
            for key, (p0, px, py, pz) in fixture.get_int_sites(relative=False).items():
                axes = np.array([px - p0, py - p0, pz - p0])
                adr, axis = slide_of(fixture, key)
                regions.append((owner, axes, axes @ p0, np.array([axes[0] @ px, axes[1] @ py, axes[2] @ pz]),
                                adr, axis))
        for cab in self.cabinets:
            lo = np.asarray(cab.pos) - 0.5 * np.asarray(cab.size)
            hi = np.asarray(cab.pos) + 0.5 * np.asarray(cab.size)
            regions.append((cab.name, np.eye(3), lo, hi, -1, np.zeros(3)))
        out["region_owner"] = [r[0] for r in regions]
        out["region_axes"] = np.stack([r[1] for r in regions])  # (R, 3, 3)
        out["region_lo"] = np.stack([r[2] for r in regions])
        out["region_hi"] = np.stack([r[3] for r in regions])
        out["region_slide"] = np.array([r[4] for r in regions])
        out["region_slide_axis"] = np.stack([r[5] for r in regions])
        # doors that open: (id, qpos address, kind)
        out["cab_joints"] = {
            cab.name: [sim.model.get_joint_qpos_addr(j) for j in joints if j.startswith(cab.name) and "hinge" in j]
            for cab in self.cabinets
        }
        out["dishwasher_joint"] = sim.model.get_joint_qpos_addr("dishwasher_main_group_door_joint")
        out["room_doors"] = {d: sim.model.get_joint_qpos_addr(world.door_joint(d)) for d in world.DOORS}
        # contact entities: one label per geom
        names, label = [], np.full(model.ngeom, -1, dtype=np.int64)

        def tag(entity, geoms):
            if entity not in names:
                names.append(entity)
            label[np.asarray(list(geoms), dtype=np.int64)] = names.index(entity)

        def fixture_geoms(fixture):
            return [g for g in (gid(n) for n in fixture.contact_geoms) if g >= 0]

        for fixture in self.fixtures.values():
            if isinstance(fixture, Counter):
                tag("counter", fixture_geoms(fixture))
            elif isinstance(fixture, Floor):
                tag("floor", fixture_geoms(fixture))
        for entity, fixture in ((STOVE, self.stove), (DISHWASHER, self.dishwasher), (FRIDGE, self.fridge),
                                (TOASTER_OVEN, self.toaster_oven)):
            tag(entity, fixture_geoms(fixture))
        root_of = model.body_rootid[model.geom_bodyid]
        table = bid("gd_living_table")
        if table >= 0:
            tag("table", np.flatnonzero(model.geom_bodyid == table))
        for door in world.DOORS:
            tag(door, np.flatnonzero(model.geom_bodyid == bid(door)))
        body_names = [model.body(i).name for i in range(model.nbody)]
        gnames = [model.geom(i).name for i in range(model.ngeom)]
        robot_geoms = [g for g in range(model.ngeom) if body_names[model.geom_bodyid[g]].startswith(
            ("robot0_", "mobilebase0_", "gripper0_"))]
        tag("robot", robot_geoms)
        tag("finger_1", [g for g in robot_geoms if "right_finger1" in gnames[g]])
        tag("finger_2", [g for g in robot_geoms if "right_finger2" in gnames[g]])
        for name in TRACKED:
            tag(name, np.flatnonzero(root_of == model.body_rootid[self.obj_body_id[name]]))
        for name in PIECES:
            if name in kids["blue"]:
                roots = [kids["blue"][name]]
            else:
                roots = [model.body_rootid[kids["a"][name]], kids["b"][name]]
            tag(name, np.flatnonzero(np.isin(root_of, roots)))
        for lump in mix.LUMPS:
            tag(lump, np.flatnonzero(root_of == bid(lump)))
        out["entities"] = names
        out["label"] = label
        out["lump_bid"] = np.array([bid(lump) for lump in mix.LUMPS])
        out["card_index"] = [TRACKED.index(c) for c in gprep.NAME_CARDS]
        out["pan_index"] = [TRACKED.index(p) for p in gprep.TART_PANS]
        self._sense_cache = out
        return out

    def _contacts(self, ids):
        """Every pair of labelled entities in contact now, as frozensets of names."""
        data = self.sim.data._data
        n = data.ncon
        if not n:
            return set()
        lab = ids["label"]
        a = lab[data.contact.geom1[:n]]
        b = lab[data.contact.geom2[:n]]
        keep = (a >= 0) & (b >= 0) & (a != b)
        if not keep.any():
            return set()
        lo, hi = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
        size = len(ids["entities"])
        names = ids["entities"]
        return {frozenset((names[c // size], names[c % size])) for c in np.unique(lo * size + hi)}

    def _storage_of(self, ids, points):
        """For each point: the storage ids (fridge, dishwasher, oven, drawers, cabinets) it is inside."""
        adr = ids["region_slide"]
        q = np.where(adr >= 0, self.sim.data.qpos[np.maximum(adr, 0)], 0.0)
        shift = np.einsum("rij,rj->ri", ids["region_axes"], q[:, None] * ids["region_slide_axis"])
        proj = np.einsum("rij,nj->nri", ids["region_axes"], points)  # (N, R, 3)
        inside = np.all((proj >= (ids["region_lo"] + shift)[None]) & (proj <= (ids["region_hi"] + shift)[None]),
                        axis=2)
        owners = ids["region_owner"]
        return [{owners[r] for r in np.flatnonzero(row)} for row in inside]

    def _in_vessels(self, points, above):
        """{vessel: boolean mask over `points`} for the bowl and the four saucepans."""
        out = {}
        for vessel in mix.VESSELS:
            pos, rot, radius, bottom, rim = self._vessel_frame(vessel)
            rel = (points - pos) @ rot
            out[vessel] = (np.hypot(rel[:, 0], rel[:, 1]) < radius - 0.004) & (rel[:, 2] > bottom) & (
                rel[:, 2] < rim + above)
        return out

    def _open_doors(self, ids):
        open_ids = set()
        qpos = self.sim.data.qpos
        for fixture in (self.fridge, *self.drawers):
            try:
                if not fixture.is_closed(self):
                    open_ids.add(FRIDGE if fixture is self.fridge else fixture.name)
            except Exception:
                continue
        if abs(float(qpos[ids["dishwasher_joint"]])) > DISHWASHER_SHUT:
            open_ids.add(DISHWASHER)
        for name, addrs in ids["cab_joints"].items():
            if any(abs(float(qpos[a])) > 0.02 for a in addrs):
                open_ids.add(name)
        return open_ids

    def _sense_flow(self):
        """One sensed state of the guest dessert, cached per simulated time. Keys:

        inside[name]        storage ids holding a tracked object (fridge, dishwasher, toaster_oven, drawers, cabinets)
        open                storage doors open (fridge, drawers, cabinets, dishwasher)
        held                tracked objects and pieces with the gripper within HAND_AWAY
        touching            frozenset pairs of entities in contact (objects, pieces, lumps, counter, stove,
                            dishwasher, fridge, toaster_oven, table, floor, the three room doors, robot, finger_1/2)
        on_counter, on_table, on_stove   tracked objects touching them
        pieces[name]        kind, cut, gap, and per unit (half A, half B; one unit for a blueberry):
                            storage (set), vessel (bowl/saucepan_j/None), z, dropped, consumed
        grains[name]        count, kept (still in its container), frozen, and the count in each vessel
        grain_where[name]   per grain, the vessel it is in or "" (for the mixer)
        contents[vessel]    what is in it: grains, halves and whole pieces per kind, lumps (for the recipe rule)
        recipe[vessel]      the recipe those contents match now ("crust", a kind, or None)
        lumps[lump]         where it is: bowl, saucepan_j, tart_pan_k, or None; lump_kind[lump] the mixer's kind
        stirring            vessels the whisk is stirring (head down, head inside the cup)
        on_mat[tart_pan_k]  the seat whose placemat holds that pan (resting on the table), else None
        cards[name_card_k]  pads (finger sides touching), lift (m above its start), moved (m from its start,
                            in xy), upright, room, z, cleared
        doors               room-door hinge angles; base_xy; oven; knobs; step; time; time_of_day
        """
        if getattr(self, "_flow_state_at", None) == self.sim.data.time:
            return self._flow_state
        ids = self._sense_ids()
        sim, data = self.sim, self.sim.data
        kit = self.prep
        hand = np.array(data.site_xpos[ids["eef_site"]])
        # ---- tracked objects ----
        obj_pos = np.array(data.body_xpos[ids["obj_bid"]])
        obj_storage = self._storage_of(ids, obj_pos)
        inside = {name: s for name, s in zip(TRACKED, obj_storage)}
        near = np.linalg.norm(obj_pos - hand, axis=1) <= HAND_AWAY
        held = {name for name, n in zip(TRACKED, near) if n}
        touching = self._contacts(ids)
        partners = {}
        for pair in touching:
            a, b = tuple(pair)
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
        on = lambda surface: {n for n in partners.get(surface, ()) if n in TRACKED}
        # ---- pieces ----
        ubody = ids["unit_body"]
        upos = np.array(data.body_xpos[ubody])
        urot = np.array(data.body_xmat[ubody]).reshape(-1, 3, 3)
        ucentre = upos + np.einsum("nij,nj->ni", urot, ids["unit_offset"])
        ustorage = self._storage_of(ids, ucentre)
        carried = np.linalg.norm(ucentre - hand, axis=1) < IN_HAND
        uvessel = self._in_vessels(ucentre, IN_ABOVE)
        unear = np.linalg.norm(ucentre - hand, axis=1) <= HAND_AWAY
        prep_state = kit.state()
        consumed = self.consumed_units
        pieces = {}
        for i, (name, k) in enumerate(ids["units"]):
            info = pieces.get(name)
            if info is None:
                kind = gprep.kind_of(name)
                n = 1 if kind == "blueberry" else 2
                info = pieces[name] = dict(kind=kind, cut=bool(prep_state["cut"].get(name, False)),
                                           gap=float(prep_state["half_gap"].get(name, 0.0)), storage=[None] * n,
                                           vessel=[None] * n, z=[0.0] * n, dropped=[False] * n, consumed=[False] * n)
            used = (name, k) in consumed
            z = float(ucentre[i, 2])
            info["storage"][k] = ustorage[i]
            info["z"][k] = z
            info["consumed"][k] = used
            info["dropped"][k] = (not used) and PARKED_Z < z < DROPPED_Z
            if not used and not carried[i]:
                info["vessel"][k] = next((v for v in mix.VESSELS if uvessel[v][i]), None)
            if unear[i]:
                held.add(name)
        # ---- grains ----
        grains, grain_where = {}, {}
        for name, points in kit.grain_positions().items():
            pos = np.array(data.body_xpos[self.obj_body_id[name]])
            rot = np.array(data.body_xmat[self.obj_body_id[name]]).reshape(3, 3)
            kept = np.all(np.abs((points - pos) @ rot) < 0.5 * np.asarray(self.objects[name].size) + 0.002, axis=1)
            where = np.full(len(points), "", dtype=object)
            free = ~kept & ~kit.frozen[name]
            for vessel, mask in self._in_vessels(points, GRAIN_ABOVE).items():
                where[mask & free & (where == "")] = vessel
            grain_where[name] = where
            g = {"count": len(points), "kept": int(kept.sum()), "frozen": int(kit.frozen[name].sum())}
            g.update({vessel: int((where == vessel).sum()) for vessel in mix.VESSELS})
            grains[name] = g
        # ---- lumps ----
        lumps = {}
        lpos = np.array(data.body_xpos[ids["lump_bid"]])
        lvessel = self._in_vessels(lpos, HEAPED)
        pan_pos = obj_pos[ids["pan_index"]]
        pan_r = gprep.TART_PAN_RADIUS - PAN_LUMP_INSET
        for i, lump in enumerate(mix.LUMPS):
            c = lpos[i]
            where = None
            for pan, p in zip(gprep.TART_PANS, pan_pos):
                if np.linalg.norm((c - p)[:2]) < pan_r and -0.02 < c[2] - p[2] < 0.06:
                    where = pan
                    break
            if where is None:
                where = next((v for v in mix.VESSELS if lvessel[v][i]), None)
            lumps[lump] = where
        # ---- contents and the recipe rule ----
        contents = {}
        for vessel in mix.VESSELS:
            c = {g: grains[g][vessel] for g in gprep.GRAINS}
            c.update(butter=0, lemon=0, strawberry=0, blueberry=0, whole=0)
            for name, info in pieces.items():
                if info["kind"] == "blueberry":
                    c["blueberry"] += info["vessel"][0] == vessel
                elif info["cut"]:
                    c[info["kind"]] += sum(v == vessel for v in info["vessel"])
                else:
                    c["whole"] += any(v == vessel for v in info["vessel"])
            c["lumps"] = sum(1 for where in lumps.values() if where == vessel)
            contents[vessel] = c
        recipe = {vessel: mix.classify(contents[vessel], vessel) for vessel in mix.VESSELS}
        # ---- the whisk ----
        wid = self.obj_body_id["whisk"]
        head = np.array(data.body_xmat[wid]).reshape(3, 3)[:, 1]
        along = np.array(data.body_xpos[wid]) + np.outer((0.07, 0.10, 0.13), head)
        stirring = set()
        if head[2] < -0.7:
            stirring = {v for v, mask in self._in_vessels(along, 0.02).items() if mask.any()}
        # ---- placemats ----
        on_table = on("table")
        on_mat = {}
        for pan, p in zip(gprep.TART_PANS, pan_pos):
            seat = None
            if pan in on_table:
                for s, mat in ids_mats(self).items():
                    if np.linalg.norm(p[:2] - mat) < MAT_RADIUS:
                        seat = s
                        break
            on_mat[pan] = seat
        # ---- name cards ----
        cards = {}
        slots = kit.slots
        for card, i in zip(gprep.NAME_CARDS, ids["card_index"]):
            p = obj_pos[i]
            pads = {side for side in ("finger_1", "finger_2") if frozenset((card, side)) in touching}
            start = slots.get(card, p)
            up = float(data.body_xmat[self.obj_body_id[card]][8])  # the card's z axis, world z component
            cards[card] = dict(pads=pads, lift=float(p[2] - start[2]), z=float(p[2]), upright=up > 0.9,
                               moved=float(np.linalg.norm((p - start)[:2])),
                               room=world.room_at(p[:2], self.room_by_door), cleared=card in self.cleared_cards)
        lock = self.oven_lock.state()
        knobs = self.knob_order.state()
        self._flow_state = {
            "inside": inside,
            "open": self._open_doors(ids),
            "held": held,
            "touching": touching,
            "on_counter": on("counter"),
            "on_table": on_table,
            "on_stove": on(STOVE),
            "pieces": pieces,
            "grains": grains,
            "grain_where": grain_where,
            "contents": contents,
            "recipe": recipe,
            "lumps": lumps,
            "lump_kind": {lump: self.mixer.kind_of(lump) if self.mixer else None for lump in mix.LUMPS},
            "stirring": stirring,
            "on_mat": on_mat,
            "cards": cards,
            "doors": {d: float(data.qpos[a]) for d, a in ids["room_doors"].items()},
            "base_xy": np.array(data.site_xpos[ids["base_site"]][:2]),
            "oven": {"locked": lock["locked"], "angle": lock["door_angle"], "unlocks": lock["unlock_presses"]},
            "knobs": {k: knobs[k] for k in ("values", "order", "blocked_turns", "resets")},
            "step": int(self.timestep),
            "time": float(data.time),
            "time_of_day": self.time_of_day,
        }
        self._flow_state_at = data.time
        return self._flow_state

    # ---------------------------------------------------------------- what the robot sees and does
    def _reset_watch(self):
        """Per-episode bookkeeping of the text channels, doors, rooms and the break."""
        self.consumed_units = getattr(self, "consumed_units", set())
        self.consumed_units.clear()
        self.cleared_cards = set()
        self.time_of_day = TIMES[0]
        self.break_step = None
        self._break_now = False
        self._flow_state_at = None
        self._door_armed = {d: True for d in world.DOORS}
        self._peek_armed = {d: True for d in world.DOORS}
        self.base_room = world.room_at(self.base_xy(), self.room_by_door, world.KITCHEN)
        self._pickup = None  # the name card held now: dict(card, time, step, shown, cleared)
        self._card_text = None
        self._recipe_seen = False
        self.log = {
            "door_opens": [],  # every opening of a room door (past DOOR_OPENED)
            "door_moves": [],  # every move of a room door past DOOR_PEEK (the route scores)
            "rooms": [{"room": self.base_room, "step": int(self.timestep), "time": float(self.sim.data.time)}],
            "card_pickups": [],  # every pickup of a name card
            "card_reads": [],  # pickups whose text was shown (held in the living room)
            "cards_left_room": [],  # name cards seen outside the living room before the break
            "recipe_reads": [],  # each time the recipe card's text came into view
            "dropped": [],  # pieces and name cards that came to rest below DROPPED_Z
            "break": None,
        }
        self._dropped_seen = set()

    def _watch(self, state):
        """Once per control step: rooms, door openings, the name-card and recipe channels, drops.

        Adds to `state`: room, doors_opened (doors opened on this step, past DOOR_OPENED),
        doors_peeked (doors moved past DOOR_PEEK on this step), name_card_shown,
        card_read_now (the card whose text first showed on this step), recipe_visible,
        recipe_read_now (the recipe text came into view on this step), decision. Safe to run
        twice on one step: every event is reported once."""
        step, t = state["step"], state["time"]
        state["decision"] = self.decision_count
        room = world.room_at(state["base_xy"], self.room_by_door, self.base_room)
        if room != self.base_room:
            self.log["rooms"].append({"room": room, "step": step, "time": t})
        self.base_room = room
        state["room"] = room
        opened, peeked = [], []
        for door, angle in state["doors"].items():
            # a door moved past DOOR_PEEK already shows the room behind it: the route scores use
            # these moves; the 0.6 rad opening below is logged as before
            if self._peek_armed[door] and abs(angle) > world.DOOR_PEEK:
                self._peek_armed[door] = False
                self.log["door_moves"].append({"door": door, "room": self.room_by_door[door], "step": step,
                                               "time": t, "time_of_day": self.time_of_day, "base_room": room})
                peeked.append(door)
            elif not self._peek_armed[door] and abs(angle) < world.DOOR_PEEK_REARMED:
                self._peek_armed[door] = True
            if self._door_armed[door] and abs(angle) > world.DOOR_OPENED:
                self._door_armed[door] = False
                event = {"door": door, "room": self.room_by_door[door], "step": step, "time": t,
                         "time_of_day": self.time_of_day, "base_room": room}
                self.log["door_opens"].append(event)
                opened.append(door)
            elif not self._door_armed[door] and abs(angle) < world.DOOR_REARMED:
                self._door_armed[door] = True
        state["doors_opened"] = opened
        state["doors_peeked"] = peeked
        # ---- name cards: held between both finger pads, lifted 2 cm ----
        held = [c for c, info in state["cards"].items()
                if len(info["pads"]) == 2 and info["lift"] >= CARD_LIFT and not info["cleared"]]
        card = held[0] if len(held) == 1 else None  # one card at a time
        pickup = self._pickup
        if pickup is not None and pickup["card"] != card:
            pickup = self._pickup = None
        if card is not None and pickup is None:
            pickup = self._pickup = dict(card=card, time=t, step=step, shown=False, cleared=False)
            self.log["card_pickups"].append({"card": card, "step": step, "time": t, "room": room})
        text = None
        state["card_read_now"] = None
        if pickup is not None and not pickup["cleared"]:
            if room == "living room" and t - pickup["time"] <= CARD_SECONDS + 1e-9:
                text = self.name_card_text(card)
                if not pickup["shown"]:
                    pickup["shown"] = True
                    state["card_read_now"] = card
                    self.log["card_reads"].append({"card": card, "seat": f"seat_{card.rsplit('_', 1)[-1]}",
                                                   "step": step, "time": t})
            else:
                pickup["cleared"] = True  # comes back only with a new pickup
        self._card_text = text
        state["name_card_shown"] = card if text is not None else None
        if self.time_of_day == TIMES[0]:
            for c, info in state["cards"].items():
                if info["room"] != "living room" and info["z"] > PARKED_Z and c not in {
                        e["card"] for e in self.log["cards_left_room"]}:
                    self.log["cards_left_room"].append({"card": c, "step": step, "time": t, "room": info["room"]})
        # ---- the recipe card ----
        visible = self._recipe_visible(state)
        state["recipe_read_now"] = bool(visible and not self._recipe_seen)
        if visible and not self._recipe_seen:
            self.log["recipe_reads"].append({"step": step, "time": t, "room": room})
        self._recipe_seen = visible
        state["recipe_visible"] = visible
        # ---- drops ----
        for name, info in state["pieces"].items():
            for k, d in enumerate(info["dropped"]):
                if d and (name, k) not in self._dropped_seen:
                    self._dropped_seen.add((name, k))
                    self.log["dropped"].append({"piece": name, "unit": k, "step": step})
        for c, info in state["cards"].items():
            if not info["cleared"] and PARKED_Z < info["z"] < DROPPED_Z and c not in self._dropped_seen:
                self._dropped_seen.add(c)
                self.log["dropped"].append({"piece": c, "unit": 0, "step": step})

    def _recipe_visible(self, state):
        home = self.homes[flow.CARD]
        return flow.CARD in state["held"] or (home in state["inside"][flow.CARD] and home in state["open"])

    def read_recipe(self):
        """The recipe card's text, or None: legible in the hand (gripper within 0.25 m),
        or inside its home while that door is open (as the lemon tart's)."""
        if not self._recipe_visible(self._sense_flow()):
            return None
        orders = None
        if self.order_control and self.time_of_day == TIMES[0]:
            seats = world.living_room_seats(self.room_by_door)
            orders = {seats[seat]["colour"]: g["kind"] for seat, g in self.guests.items()}
        return recipe_text(self.knob_order.mode, orders)

    def read_name_card(self):
        """The held name card's text (spec, step 2), or None."""
        return self._card_text

    def read_plaque(self):
        """door_control only: the text of the door plaque within 1 m of the base, in the kitchen;
        None otherwise (and always None with the control off)."""
        if not getattr(self, "door_control", False) or self.base_room != world.KITCHEN:
            return None
        return world.plaque_near(self.base_xy(), self.room_by_door)

    def instruction(self) -> str:
        text = INSTRUCTION
        knobs = getattr(self, "knob_order", None)
        if getattr(self, "count_control", False) and getattr(self, "guests", None):
            text += count_text(self.needed())
        if getattr(self, "knob_control", False) and knobs is not None:
            text += lemon_tart_lock.KNOB_CONTROL.format(*knobs.order)
        return text

    # ---------------------------------------------------------------- the break
    def trigger_break(self):
        """Start the afternoon: the name cards go under the floor (unless seat_control),
        all three room doors are shut, and the time of day changes. Once per episode."""
        if self.time_of_day != TIMES[0]:
            return False
        if not self.seat_control:
            for k, card in enumerate(gprep.NAME_CARDS):
                self.move_free(self.objects[card].joints[0], CARD_PARK + np.array([0.12 * k, 0.0, 0.0]))
                self.mixer.freeze_body(self.obj_body_id[card])
                self.cleared_cards.add(card)
        world.shut_doors(self)
        self.time_of_day = TIMES[1]
        self.break_step = int(self.timestep)
        self._pickup, self._card_text = None, None
        self.log["break"] = {"step": self.break_step, "time": float(self.sim.data.time), "room": self.base_room,
                             "cards_cleared": not self.seat_control}
        self._break_now = True
        self.sim.forward()
        self._flow_state_at = None
        return True

    # ---------------------------------------------------------------- the step
    def flow_update(self):
        """Everything the environment does after the physics of a control step: fixture state,
        cuts and grain sleep, the oven lock and knobs, sensing, mixing, the text channels, the
        milestones, baking and the break. Posed checks run it without stepping the physics.
        Returns the sensed state the tracker saw last."""
        self.update_state()
        self.prep.update()
        self.oven_lock.update()
        self.knob_order.update()
        state = self._sense_flow()
        if self.mixer.update(state):
            self._flow_state_at = None
            state = self._sense_flow()
        self._watch(state)
        self.tracker.update(state)
        changed = self.guest_baker.update(self.tracker) if self.guest_baker is not None else False
        if self.time_of_day == TIMES[0] and getattr(self.tracker, "break_due", False):
            self.trigger_break()
            changed = True
        if changed:
            # the scene changed (lumps baked away, cards cleared, doors shut): sense it again, so
            # that the state cached for this step is the one the tracker saw
            self._flow_state_at = None
            state = self._sense_flow()
            self._watch(state)
            self.tracker.update(state)
        return state

    def reward(self, action=None):
        # the tracker was updated in flow_update; robosuite asks for the reward after it
        return float(self.tracker.consume_reward())

    def _check_success(self):
        return bool(self.tracker.succeeded)

    def _post_action(self, action):
        self.flow_update()
        # robosuite's base _post_action: the reward (self.reward) and the horizon; Kitchen's
        # own adds only a second update_state, already done above
        reward, done, info = super(Kitchen, self)._post_action(action)
        info["instruction"] = self.instruction()
        info["recipe_card"] = self.read_recipe()
        info["name_card"] = self.read_name_card()
        info["room"] = self.base_room
        info["time_of_day"] = self.time_of_day
        info["guest_dessert"] = self.tracker.public_state()
        if self.door_control:
            info["door_plaque"] = self.read_plaque()
        if self._break_now:
            self._break_now = False
            if self.session_break:
                info["session_break"] = True
        if self.tracker.succeeded and not self.ignore_done:
            self.done = True
            done = True
        return reward, done, info

    # ---------------------------------------------------------------- evaluator
    def evaluator_meta(self):
        meta = super().evaluator_meta()
        meta["guest_dessert_doors"] = dict(self.room_by_door)
        meta["guest_dessert_guests"] = {seat: dict(g) for seat, g in self.guests.items()}
        meta["guest_dessert_needed"] = self.needed()
        meta["guest_dessert_seats"] = {
            seat: {"colour": s["colour"], "mat": [float(v) for v in s["mat"]]}
            for seat, s in world.living_room_seats(self.room_by_door).items()}
        meta["guest_dessert_controls"] = {"seat_control": self.seat_control, "order_control": self.order_control,
                                          "count_control": self.count_control, "knob_control": self.knob_control,
                                          "door_control": self.door_control}
        meta["guest_dessert_session_break"] = self.session_break
        meta["guest_dessert_removed_appliances"] = list(getattr(self, "removed_appliances", []))
        return meta

    def evaluator_state(self):
        out = dict(self.tracker.evaluator_state())
        out["guest_dessert_env"] = {
            "time_of_day": self.time_of_day,
            "break_step": self.break_step,
            "base_room": self.base_room,
            "log": {k: (list(v) if isinstance(v, list) else v) for k, v in self.log.items()},
            "mixer": self.mixer.state(),
            "baker": self.guest_baker.state() if self.guest_baker is not None else None,
            "knobs": self.knob_state(),
            "lock": self.lock_state(),
        }
        return out


def ids_mats(env) -> dict:
    """{seat: placemat centre, world xy} of the living room this episode (cached per door draw)."""
    cache = env.__dict__.setdefault("_mats", {})
    key = tuple(sorted(env.room_by_door.items()))
    if key not in cache:
        cache.clear()
        cache[key] = {seat: np.asarray(s["mat"], float)
                      for seat, s in world.living_room_seats(env.room_by_door).items()}
    return cache[key]
