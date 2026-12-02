"""RoboCasa kitchen for the lemon-tart task.

Importing this module needs robocasa. `owb.tasks` does not import it, so the
milestone tests run without the kitchen assets. The spec is
`docs/mobile-manipulation-tasks.md`; the milestones are scored by
`LemonTartTracker` in `owb.tasks.lemon_tart` from the state `_sense` reads.
"""
from __future__ import annotations

import os

import numpy as np
import robocasa
import robocasa.utils.object_utils as OU
import robosuite.utils.transform_utils as T
from robocasa.environments.kitchen.kitchen import *

from owb.tasks import lemon_tart_lock
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart import (
    BOWL,
    CONTAINERS,
    COUNTER,
    CUTTABLE,
    DISHWASHER,
    FRIDGE,
    INSTRUCTION,
    KNIFE,
    KNOBS,
    OBJECT_NAMES,
    RECIPE_CARD,
    SAUCEPAN,
    STOVE,
    TART_PAN,
    TOASTER_OVEN,
    LemonTartTracker,
    assign_homes,
    recipe_card_text,
)

# One kitchen for every seed. Robocasa draws the layout, the textures, and the
# countertop appliances (toaster oven, coffee machine, paper towel) from the
# environment's generator; LemonTart draws them from this fixed seed instead.
# Seed 1 is the kitchen in the recorded videos. The run seed only draws the
# homes, where each object lies inside its home, the knob order, and the robot's
# start pose.
WORLD_SEED = 1
# The registry objects are fixed models too, all small enough for a drawer,
# since any of the three may start in one. Paths are under robocasa's objects/.
TOOL_MODELS = {
    "bowl": ("objaverse/bowl/bowl_12/model.xml", 0.75),
    "whisk": ("lightwheel/whisk/Whisk006/model.xml", None),
    "saucepan": ("objaverse/pan/pan_22/model.xml", 0.65),
}
# Everything else is built by lemon_tart_prep.
PREP_MODELS = {KNIFE: prep.KNIFE_MJCF, RECIPE_CARD: prep.RECIPE_CARD_MJCF}

# Drawer interiors in layout 001 are about 0.12 m tall. Reject larger samples.
DRAWER_MAX_SIZE = (0.32, 0.45, 0.10)
DRAWER_Z_RANGE = (0.0, 1.50)
# The overhead cabinets have three shelves. Homes are on the bottom one
# (floor at 1.42 m in layout 001), the only one the PandaOmron can reach into.
CABINET_Z_RANGE = (1.30, 1.60)
# Style 001's ToasterOven003 has temperature and time only. 055 has the
# function knob the recipe scores as well.
TOASTER_OVEN_MODEL = "ToasterOven055"
# The PandaOmron's torso only goes up and its gripper bottoms out near
# z = 0.29 m. A drawer whose handle is lower than this cannot be opened by the
# robot, so it is never used as a home. In layout 001 this drops the bottom
# drawer of the four-drawer stack (handle at 0.155 m).
DRAWER_MIN_HANDLE_Z = 0.30
# rack1 is the upper dishwasher rack, the one that slides out past the door.
# rack0 sits at 0.22 m behind a door that only opens 35 degrees: out of reach.
DISHWASHER_RACK = "rack1"
# Dishes thinner than this count as flat and are propped on the rack's rim.
FLAT_DISH_HEIGHT = 0.03
FLAT_DISH_TILT = np.deg2rad(30.0)
FLAT_DISH_OVERHANG = 0.035
# Height of the rack's front wall above the rack region's floor.
RACK_WALL_HEIGHT = 0.048
# A grain or a piece counts as in a vessel up to this far above its rim, metres.
VESSEL_LIP = 0.03
VESSELS = (BOWL, SAUCEPAN, TART_PAN)

COUNTER_SLOTS = ((-0.8, -0.6), (0.0, -0.6), (0.8, -0.6), (-0.4, 0.4), (0.4, 0.4))
REQUIRED_FIXTURES = ("toaster_oven", "stove", "dishwasher")


class LemonTart(Kitchen):
    """One kitchen, layout 001, and the 21-milestone lemon tart.

    Butter, egg, and lemon are in the fridge; everything else that is stored
    starts in a drawer or an overhead cabinet, the tart pan and one hand tool
    in the dishwasher. The instruction does not change. The recipe card's text
    is in `info["recipe_card"]` only while the card is in the hand, or in its
    own drawer or cabinet with the door open. Homes, the knob order, and the
    restore counts are in `evaluator_meta()` and `evaluator_state()` only.

    `oven_lock` and `oven_knob_order` are "recipe" (the card explains them),
    "hidden" (the mechanism is there, the card does not say), or None (no
    mechanism). Both default to "recipe".
    """

    def __init__(self, robots="PandaOmron", enable_fixtures=None, **kwargs):
        kwargs.setdefault("layout_ids", 1)
        kwargs.setdefault("style_ids", 1)
        kwargs.setdefault("horizon", 20_000)
        kwargs.setdefault("ignore_done", False)
        kwargs.setdefault("obj_registries", ("objaverse", "lightwheel", "aigen"))
        fixture_updates = dict(kwargs.pop("update_fxtr_cfg_dict", None) or {})
        oven_update = dict(fixture_updates.get("toaster_oven") or {})
        oven_update.setdefault("config_name", TOASTER_OVEN_MODEL)
        fixture_updates["toaster_oven"] = oven_update
        kwargs["update_fxtr_cfg_dict"] = fixture_updates
        enabled = list(enable_fixtures or [])
        for name in REQUIRED_FIXTURES:
            if name not in enabled:
                enabled.append(name)
        # Ingredients that pour and cut, the knife, and the recipe card are part
        # of the task: the cutting and mixing milestones cannot latch without them.
        if not kwargs.pop("usable_ingredients", True):
            raise ValueError("the 21-milestone lemon tart needs usable_ingredients=True")
        cut_rule = kwargs.pop("cut_rule", prep.DEFAULT_CUT_RULE)
        self.prep = prep.PrepKit(self, cut_rule)
        # The toaster oven door has to be unlocked with a button.
        lock_mode = kwargs.pop("oven_lock", "recipe")
        self.oven_lock = lemon_tart_lock.OvenLock(self, lock_mode) if lock_mode else None
        # The oven's knobs turn up only in an order drawn at each reset.
        knob_mode = kwargs.pop("oven_knob_order", "recipe")
        if knob_mode not in (None, *lemon_tart_lock.MODES):
            raise ValueError(f"oven_knob_order must be one of {lemon_tart_lock.MODES} or None")
        self._knob_mode = knob_mode
        self.knob_order = None
        # Diagnostic for the WM-LT1 working-memory probe (docs/working-memory-probes.md):
        # the knob order stays in the instruction, so it need not be remembered.
        self.wm_control = bool(kwargs.pop("wm_control", False))
        self.wm_probe = None
        self.expose_object_state = kwargs.pop("expose_object_state", False)
        self.expose_bindings = kwargs.pop("expose_bindings", False)
        self._sensed = None
        self._sites = None  # interior regions per place; fixtures do not move
        self._owners = None  # contact geom id -> object name, "counter", or "stove"
        self._run_rng = None
        super().__init__(robots=robots, enable_fixtures=enabled, **kwargs)

    @property
    def knife_home(self):
        return self.homes[KNIFE]

    def _load_model(self, attempt_num=1):
        """Build the kitchen from WORLD_SEED; the run's generator is kept for the objects.

        Every attempt (robocasa retries on a failed placement) starts the world
        generator afresh, so a retry rebuilds the same kitchen.
        """
        if attempt_num == 1:
            self._run_rng = self.rng
        run_rng = self._run_rng
        self.rng = np.random.default_rng(WORLD_SEED)
        try:
            super()._load_model(attempt_num=attempt_num)
        finally:
            self.rng = run_rng

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.fridge = self.register_fixture_ref(FRIDGE, dict(id=FixtureType.FRIDGE))
        self.dishwasher = self.register_fixture_ref(
            DISHWASHER, dict(id=FixtureType.DISHWASHER)
        )
        self.stove = self.register_fixture_ref(STOVE, dict(id=FixtureType.STOVE))
        self.toaster_oven = self.register_fixture_ref(
            TOASTER_OVEN, dict(id=FixtureType.TOASTER_OVEN)
        )
        self.counter = self.register_fixture_ref(
            COUNTER, dict(id=FixtureType.COUNTER, ref=self.fridge, size=(0.6, 0.4))
        )
        drawers = self.get_fixture(FixtureType.DRAWER, return_all=True) or []
        drawers = [f for f in drawers if float(f.pos[2]) >= DRAWER_MIN_HANDLE_Z]
        self.drawers = sorted(drawers, key=lambda fixture: fixture.name)
        cabinets = self.get_fixture(FixtureType.CABINET_WITH_DOOR, return_all=True) or []
        self.cabinets = sorted(cabinets, key=lambda fixture: fixture.name)
        self.storage = {f.name: f for f in (*self.drawers, *self.cabinets)}
        self.homes = assign_homes(list(self.storage), self._run_rng)
        self.storage_ids = (FRIDGE, *self.storage)
        self.tracker = LemonTartTracker(self.homes, self.storage_ids)
        self.init_robot_base_ref = self.fridge

    # ---------- objects ----------
    def _get_obj_cfgs(self):
        cfgs = []
        slot = 0
        sources = self.prep.sources()
        objects_root = os.path.join(robocasa.models.assets_root, "objects")
        for name in OBJECT_NAMES:
            home = self.homes[name]
            if name in PREP_MODELS:
                group, scale = prep.mjcf(PREP_MODELS[name]), None
            elif name in sources:
                group, scale = sources[name], None
            else:
                path, scale = TOOL_MODELS[name]
                group = os.path.join(objects_root, path)
            cfg = dict(name=name, obj_groups=group)
            if scale is not None:
                cfg["object_scale"] = scale
            if home == FRIDGE:
                cfg["placement"] = dict(
                    fixture=self.fridge,
                    size=(0.28, 0.22),
                    pos=_fridge_pos(name),
                    sample_region_kwargs=dict(z_range=(1.0, 1.5)),
                )
            elif home == DISHWASHER:
                # Sample on the counter. _reset_internal moves these into the
                # dishwasher, so the first observation is already in there.
                x, y = COUNTER_SLOTS[slot % len(COUNTER_SLOTS)]
                slot += 1
                cfg["placement"] = dict(
                    fixture=self.counter,
                    size=(0.36, 0.28),
                    pos=(x, y),
                )
            else:
                cfg.update(self._storage_placement(name, home))
            cfgs.append(cfg)
        return cfgs

    def _storage_placement(self, name, home):
        fixture = self.storage[home]
        drawer = fixture in self.drawers
        if drawer:
            placement = dict(
                fixture=fixture,
                size=(0.28, 0.36),
                pos=(0.0, 0.0),
                sample_region_kwargs=dict(z_range=DRAWER_Z_RANGE),
            )
        else:
            # near the front of the bottom shelf, where an arm can reach
            placement = dict(
                fixture=fixture,
                size=(0.30, 0.18),
                pos=(0.0, -1.0),
                sample_region_kwargs=dict(z_range=CABINET_Z_RANGE),
            )
        if name == KNIFE:
            # lying across, handle to the left, in the middle
            placement.update(size=(0.30, 0.16), rotation=(-np.pi / 2 - 0.15, -np.pi / 2 + 0.15))
            if drawer:
                placement["pos"] = (0.0, -0.4)
        return dict(placement=placement)

    def sample_object(self, groups, **kwargs):
        """The prep-built objects are not in RoboCasa's object registries: build them directly."""
        if prep.is_prep_asset(groups):
            info = dict(
                groups_containing_sampled_obj=[],
                groups=groups,
                cat=groups.rsplit("/", 1)[-1].split(".")[0],
                split=None,
                mjcf_path=groups,
            )
            return dict(mjcf_path=groups, scale=1.0), info
        return super().sample_object(groups, **kwargs)

    def _create_objects(self):
        super()._create_objects()
        # the world is built; where objects lie in their homes, and the robot's
        # start pose, come from the run's generator
        self.rng = self._run_rng
        for name in TOOL_MODELS:
            size = np.asarray(self.objects[name].size, dtype=float)
            if np.any(size > np.asarray(DRAWER_MAX_SIZE)):
                raise ValueError(f"pinned {name} model {np.round(size, 3)} does not fit a drawer {DRAWER_MAX_SIZE}")
        self.prep.add_bodies()
        if self.oven_lock is not None:
            self.oven_lock.add_bodies()

    def grain_positions(self):
        """World positions of the loose grains, per ingredient."""
        return self.prep.grain_positions()

    def knob_state(self):
        """Knob order drawn at this reset, which knobs are free, blocked attempts. Empty without the option."""
        return self.knob_order.state() if self.knob_order is not None else {}

    def lock_state(self):
        """Oven lock: locked or not, presses, pulls on the locked door. Empty without the option."""
        return self.oven_lock.state() if self.oven_lock is not None else {}

    def prep_state(self):
        """Which ingredients have been cut, and how far apart their halves are."""
        return self.prep.state()

    def _drawer(self, name):
        for fixture in self.drawers:
            if fixture.name == name:
                return fixture
        raise KeyError(name)

    # ---------- reset ----------
    def _reset_internal(self):
        super()._reset_internal()
        self._park_dishwasher_objects()
        self.prep.reset()
        if self.oven_lock is not None:
            self.oven_lock.reset()
        if self._knob_mode:
            if self.knob_order is None:
                self.knob_order = lemon_tart_lock.KnobOrder(self, self._knob_mode)
            self.knob_order.reset()
        self._close_fixtures()
        self._zero_knobs()
        self.tracker.knob_order = self.knob_order.order if self.knob_order is not None else None
        self.tracker.reset()
        self._sensed = None
        self._sites = None
        self._owners = None
        self._reset_working_memory()
        self.update_state()  # the toaster oven reports its knobs only after this
        self._score()

    def _park_dishwasher_objects(self):
        """Lay the dishwasher objects side by side on the rack, not overlapping.

        The rack is a set of low tines with no solid floor. A dish lying flat
        among them cannot be picked up again: the gripper cannot get a finger
        under its rim. Flat dishes are therefore propped on the rack's front
        rim, front edge up, the way dishes lean in a real rack.
        """
        names = [name for name in OBJECT_NAMES if self.homes[name] == DISHWASHER]
        sites = self.dishwasher.get_int_sites(relative=False)
        if not sites or not names:
            return
        key = DISHWASHER_RACK if DISHWASHER_RACK in sites else next(iter(sites))
        p0, px, py = [np.asarray(point, dtype=float) for point in sites[key][:3]]
        u, v = px - p0, py - p0
        width = float(np.linalg.norm(u))
        u_hat = u / width if width > 1e-6 else np.array([1.0, 0.0, 0.0])
        v_hat = v / max(float(np.linalg.norm(v)), 1e-6)
        placed = []
        for name in names:
            obj = self.objects[name]
            qpos = np.array(self.sim.data.get_joint_qpos(obj.joints[0]), dtype=float)
            rot = T.quat2mat(T.convert_quat(qpos[3:7], to="xyzw"))
            size = np.asarray(obj.size, dtype=float)
            extent = np.abs(rot) @ size
            placed.append((obj, rot, extent, size[2] < FLAT_DISH_HEIGHT))
        # Deep items go to the left end, flat dishes to the right end. The
        # stretch of front wall left between them is where a hand can pull the
        # rack out.
        placed.sort(key=lambda item: item[3])
        left, right = 0.005, width - 0.005
        wall_top = p0[2] + RACK_WALL_HEIGHT
        for obj, rot, extent, flat in placed:
            along = float(abs(extent @ u_hat))
            if flat:
                pos = p0 + u_hat * (right - along / 2.0)
                right -= along + 0.01
            else:
                pos = p0 + u_hat * (left + along / 2.0)
                left += along + 0.01
            bottom = rot @ np.asarray(obj.bottom_offset, dtype=float)
            if flat:
                # front edge on the wall top, overhanging a little, rear on the tines
                depth = float(abs(extent @ v_hat))
                lever = depth / 2.0 - FLAT_DISH_OVERHANG
                tilt = T.quat2mat(T.axisangle2quat(np.array([-FLAT_DISH_TILT, 0.0, 0.0])))
                rot = tilt @ rot
                pos = pos + v_hat * (lever * np.cos(FLAT_DISH_TILT) - 0.004)
                pos[2] = wall_top - lever * np.sin(FLAT_DISH_TILT) + extent[2] / 2.0 + 0.006
                quat = T.convert_quat(T.mat2quat(rot), to="wxyz")
            else:
                pos = pos + v / 2.0 - bottom
                pos[2] = p0[2] - bottom[2] + 0.01
                quat = T.convert_quat(T.mat2quat(rot), to="wxyz")
            self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([pos, quat]))
        self.sim.forward()

    def _close_fixtures(self):
        for fixture in (self.fridge, self.dishwasher, self.toaster_oven, *self.storage.values()):
            try:
                fixture.close_door(self)
            except Exception:
                continue

    def _zero_knobs(self):
        setters = {
            "function": self.toaster_oven.set_function,
            "temperature": self.toaster_oven.set_temperature,
            "time": self.toaster_oven.set_time,
        }
        present = set(self.sim.model.joint_names)
        for name, setter in setters.items():
            joint = self.toaster_oven._joint_names.get(name)
            if joint in present:
                setter(self, 0.0)

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.expose_object_state:
            return observables
        prefixes = tuple(f"{name}_" for name in OBJECT_NAMES)
        for name, observable in observables.items():
            if name == "world_pose_in_gripper" or name.startswith(prefixes):
                observable.set_active(False)
                observable.set_enabled(False)
        return observables

    # ---------- language ----------
    def instruction(self) -> str:
        knobs = getattr(self, "knob_order", None)
        if getattr(self, "wm_control", False) and knobs is not None and knobs.mode == "recipe":
            # matched control: the order is in view where it is used
            return INSTRUCTION + lemon_tart_lock.knob_hint(knobs.order)
        return INSTRUCTION

    def recipe_card(self) -> str:
        """The card's full text for this episode. Not shown to the policy unless it can read the card."""
        knobs = self.knob_order
        order = knobs.order if knobs is not None and knobs.mode == "recipe" else None
        lock = self.oven_lock is not None and self.oven_lock.mode == "recipe"
        return recipe_card_text(order, oven_lock=lock)

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        ep_meta["lang"] = self.instruction()
        if not self.expose_bindings:
            for cfg in ep_meta.get("object_cfgs", []):
                placement = cfg.get("placement")
                if isinstance(placement, dict):
                    placement["fixture"] = "hidden"
                cfg.pop("reset_region", None)
        return ep_meta

    def evaluator_meta(self):
        ep_meta = super().get_ep_meta()
        ep_meta["lang"] = self.instruction()
        ep_meta["lemon_tart_homes"] = dict(self.homes)
        ep_meta["lemon_tart_recipe_card"] = self.recipe_card()
        ep_meta["lemon_tart_knob_order"] = list(self.knob_order.order) if self.knob_order else None
        return ep_meta

    def evaluator_state(self):
        state = self.tracker.evaluator_state()
        state["oven_lock"] = self.lock_state()
        state["knobs"] = self.knob_state()
        state["prep"] = self.prep_state()
        if self.wm_probe is not None:
            state["working_memory"] = {self.wm_probe.probe.probe: self.wm_probe.probe.summary()}
        return state

    # ---------- working-memory probe WM-LT1 (see lemon_tart_lock.ReverseKnobProbe) ----------
    def _reset_working_memory(self):
        knobs = self.knob_order
        self.wm_probe = None
        if knobs is not None and knobs.mode == "recipe":
            self.wm_probe = lemon_tart_lock.ReverseKnobProbe(knobs.order, control=self.wm_control)

    def _update_working_memory(self):
        if self.wm_probe is None:
            return []
        return self.wm_probe.update(
            self.tracker.latched, sum(self.knob_order.blocked_turns.values()),
            int(self.timestep), float(self.sim.data.time),
        )

    # ---------- scoring ----------
    def _score(self):
        """Sense once and advance the milestones. Called once per control step."""
        self._sensed = self._sense()
        self.tracker.update(self._sensed)

    def reward(self, action=None):
        return float(self.tracker.consume_reward())

    def _check_success(self):
        return self.tracker.succeeded

    def _post_action(self, action):
        self.update_state()
        self.prep.update()
        if self.oven_lock is not None:
            self.oven_lock.update()
        if self.knob_order is not None:
            self.knob_order.update()
        self._score()
        reward, done, info = super()._post_action(action)
        self._update_working_memory()
        info["instruction"] = self.instruction()
        info["recipe_card"] = self.recipe_card() if self.tracker.card_readable(self._sensed) else None
        info["lemon_tart"] = self.tracker.public_state()
        if self.tracker.succeeded and not self.ignore_done:
            self.done = True
            done = True
        return reward, done, info

    # ---------- sensing ----------
    def _places(self):
        places = {FRIDGE: self.fridge, DISHWASHER: self.dishwasher, TOASTER_OVEN: self.toaster_oven}
        places.update(self.storage)
        return places

    def _sense(self):
        places = self._places()
        if self._sites is None:
            self._sites = {pid: fixture.get_int_sites(relative=False) for pid, fixture in places.items()}
        data = self.sim.data
        points = {name: np.array(data.body_xpos[self.obj_body_id[name]]) for name in OBJECT_NAMES}
        # the butter and the lemon are read by the centre of each half
        for name in CUTTABLE:
            points.pop(name)
        pieces = self._piece_centres()
        points.update(pieces)
        inside = {name: set() for name in points}
        for name, point in points.items():
            for place_id, sites in self._sites.items():
                if _point_in_sites(point, sites):
                    inside[name].add(place_id)
        for piece, point in pieces.items():
            for vessel in VESSELS:
                if self._in_vessel(point[None], vessel)[0]:
                    inside[piece].add(vessel)
        touching = self._contacts()
        open_ids = set()
        for place_id, fixture in places.items():
            try:
                if not fixture.is_closed(self):
                    open_ids.add(place_id)
            except Exception:
                continue
        held = {name for name in OBJECT_NAMES if not OU.gripper_obj_far(self, name)}
        knob_state = self.toaster_oven.get_state()
        prep_state = self.prep.state()
        return {
            "inside": inside,
            "touching": touching,
            "open": open_ids,
            "held": held,
            "knobs": {name: float(knob_state.get(name) or 0.0) for name in KNOBS},
            "cut": prep_state["cut"],
            "half_gap": prep_state["half_gap"],
            "grains": self._grain_fractions(),
        }

    def _contacts(self):
        """Object -> what it touches (`counter`, `stove`, other objects), from one pass over the contacts."""
        if self._owners is None:
            from robocasa.models.fixtures import Counter

            model = self.sim.model
            owners = {}
            groups = [(name, self.objects[name].contact_geoms) for name in OBJECT_NAMES]
            groups.append((STOVE, self.stove.contact_geoms))
            groups += [(COUNTER, f.contact_geoms) for f in self.fixtures.values() if isinstance(f, Counter)]
            for owner, geoms in groups:
                for geom in geoms:
                    owners[model.geom_name2id(geom)] = owner
            self._owners = owners
        touching = {name: set() for name in OBJECT_NAMES}
        data = self.sim.data
        for i in range(data.ncon):
            contact = data.contact[i]
            a = self._owners.get(contact.geom1)
            b = self._owners.get(contact.geom2)
            if a is None or b is None or a == b:
                continue
            if a in touching:
                touching[a].add(b)
            if b in touching:
                touching[b].add(a)
        return touching

    def _piece_centres(self):
        """World centre of each half of the butter and the lemon, welded or not."""
        out = {}
        for name in CUTTABLE:
            (pa, ra), (pb, rb) = self.prep.half_poses(name)
            centre = prep.HALF_CENTRE[name]
            out[name] = pa - ra @ centre
            out[f"{name}_half_b"] = pb + rb @ centre
        return out

    def _in_vessel(self, points, vessel):
        """Which points are inside an upright round vessel, up to VESSEL_LIP above its rim.

        The vessel's origin is the centre of its bowl (the saucepan's handle
        sticks out to one side), so the test is a radius about the origin.
        """
        obj = self.objects[vessel]
        bid = self.obj_body_id[vessel]
        pos = np.array(self.sim.data.body_xpos[bid])
        rot = np.array(self.sim.data.body_xmat[bid]).reshape(3, 3)
        local = (np.asarray(points) - pos) @ rot
        radius = 0.5 * float(min(obj.size[0], obj.size[1]))
        return (
            (np.hypot(local[:, 0], local[:, 1]) <= radius)
            & (local[:, 2] >= float(obj.bottom_offset[2]) - 0.005)
            & (local[:, 2] <= float(obj.top_offset[2]) + VESSEL_LIP)
        )

    def _in_container(self, points, name):
        """Which points are inside one of the open containers (flour, sugar, egg)."""
        width, height = prep.CONTAINER_SIZE[name]
        bid = self.obj_body_id[name]
        pos = np.array(self.sim.data.body_xpos[bid])
        rot = np.array(self.sim.data.body_xmat[bid]).reshape(3, 3)
        local = (np.asarray(points) - pos) @ rot
        return (
            (np.abs(local[:, 0]) <= width / 2)
            & (np.abs(local[:, 1]) <= width / 2)
            & (local[:, 2] >= -height / 2 - 0.005)
            & (local[:, 2] <= height / 2 + 0.01)
        )

    def _grain_fractions(self):
        out = {}
        for name, points in self.prep.grain_positions().items():
            total = max(len(points), 1)
            fractions = {"source": float(self._in_container(points, name).sum()) / total}
            for vessel in VESSELS:
                fractions[vessel] = float(self._in_vessel(points, vessel).sum()) / total
            out[name] = fractions
        assert set(out) == set(CONTAINERS)
        return out


def _point_in_sites(point, sites):
    """The interior test of robocasa's obj_inside_of(partial_check=True), for a bare point."""
    for p0, px, py, pz in sites.values():
        inside = True
        for axis_end in (px, py, pz):
            axis = axis_end - p0
            if not np.dot(axis, p0) <= np.dot(axis, point) <= np.dot(axis, axis_end):
                inside = False
                break
        if inside:
            return True
    return False


def _fridge_pos(name: str):
    return {"butter": (-0.35, -0.8), "egg": (0.35, -0.8), "lemon": (0.0, -0.2)}[name]
