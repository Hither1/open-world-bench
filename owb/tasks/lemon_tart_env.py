"""RoboCasa kitchen for the lemon-tart task.

Importing this module needs robocasa. `owb.tasks` does not import it, so the
milestone tests run without the kitchen assets. The spec is
`docs/mobile-manipulation-tasks.md`.
"""
from __future__ import annotations

import os

import numpy as np
import robocasa
import robocasa.models
import robocasa.utils.object_utils as OU
import robosuite.utils.transform_utils as T
from robocasa.environments.kitchen.kitchen import *

from owb.tasks import lemon_tart_flow as flow
from owb.tasks import lemon_tart_lock
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart import (
    COUNTER,
    DISHWASHER,
    FRIDGE,
    KNOBS,
    OBJECT_NAMES,
    RECIPE_INSTRUCTION,
    SHORT_INSTRUCTION,
    STOVE,
    TOASTER_OVEN,
    LemonTartTracker,
    assign_homes,
)

# Groups that the dishwasher placement filter would reject, so they are spawned
# on the counter and moved into the dishwasher after every reset.
OBJECT_GROUPS = {
    "butter": "butter_stick",
    "egg": "egg",
    "lemon": "lemon",
    "flour": "flour_bag",
    "sugar": "sugar_cube",
    "bowl": "bowl",
    "whisk": "whisk",
    "saucepan": "saucepan",
    "baking_sheet": "baking_sheet",
    "tart_pan": "plate",
}

OBJECT_SCALES = {
    "baking_sheet": 0.35,
    "tart_pan": 0.55,
    "flour": 0.50,
    "saucepan": 0.65,
    "bowl": 0.75,
}
# Drawer interiors in layout 001 are about 0.12 m tall. Reject larger samples.
DRAWER_MAX_SIZE = (0.32, 0.45, 0.10)
DRAWER_Z_RANGE = (0.0, 1.50)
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

FLOW_SAUCEPAN_SCALE = 0.85
# One kitchen for every seed. RoboCasa draws the layout, the textures, the
# countertop appliances (toaster oven, coffee machine, paper towel) and the
# registry object models from the environment's generator; LemonTart draws all
# of that from this fixed seed instead. Seed 1 is the kitchen the skills were
# tuned on. The run seed only draws the homes, where each object lies inside
# its home, the knob order, and the robot's start pose.
WORLD_SEED = 1
# The 21-milestone flow's hand tools are fixed models: seed 1's, small enough
# for a drawer or the bottom shelf of an overhead cabinet. Paths are under
# robocasa's objects/; None keeps the model's own scale.
TOOL_MODELS = {
    "bowl": ("objaverse/bowl/bowl_12/model.xml", 0.75),
    "whisk": ("lightwheel/whisk/Whisk006/model.xml", None),
    "saucepan": ("objaverse/pan/pan_22/model.xml", FLOW_SAUCEPAN_SCALE),
}
# Where the saucepan or the bowl lies on a cabinet's bottom shelf: a region big
# enough for the 0.30 m saucepan, long side across the cabinet.
CABINET_TOOL_SIZE = (0.40, 0.22)
CABINET_TOOL_Y = -0.3
# The knife and the whisk lie front to back, handle towards the robot (yaw 0: the
# knife's blade and the whisk's head run along their models' +y). Lying across,
# neither can be taken from in front of the cabinet: the fingers would have to
# straddle it top and bottom, one of them under it, and a hand from above does not
# reach that far in at that height. The shelf is 0.29 m deep inside the margins;
# the whisk is 0.273 m long.
CABINET_LONG_SIZE = (0.20, 0.29)
# The dishwasher door has a lot of joint friction and stays where it is left;
# within three degrees of shut counts as shut.
DISHWASHER_SHUT = 0.05
HEAPED = 0.06
HALF_HEAPED = 0.10  # how far above a vessel's rim the centre of a solid piece in it may be
# An overhead cabinet is used as a home only if its floor is below this.
CABINET_MAX_BOTTOM = 1.50

# RoboCasa's Kitchen._load_model retries a failed placement by loading the
# whole model again (up to 50 times), and that re-runs
# _setup_kitchen_references. The flow's homes are drawn from a generator
# seeded with [seed, k]: k = 0 for the first HOMES_REDRAW_EVERY attempts, then
# 1, 2, ... for each further block of attempts. A home an object cannot be put
# in is then given up on after a few tries (each try also draws new object
# models from `self.rng`), and the same seed still builds the same episode.
HOMES_REDRAW_EVERY = 3
COUNTER_SLOTS = ((-0.8, -0.6), (0.0, -0.6), (0.8, -0.6), (-0.4, 0.4), (0.4, 0.4))
REQUIRED_FIXTURES = ("toaster_oven", "stove", "dishwasher")


class LemonTart(Kitchen):
    """One kitchen, layout 001. Score containers and toaster-oven knobs.

    The tart pan stays on the counter. The bowl, whisk, saucepan, and baking
    sheet end in the dishwasher. Ingredient homes are not in the policy info.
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
        # Optional: ingredients that pour and cut, plus a knife in a drawer.
        # See owb/tasks/lemon_tart_prep.py. Off by default.
        # Optional: the 21-milestone flow (owb/tasks/lemon_tart_flow.py). It needs
        # the usable ingredients, the oven lock and the knob order, so it turns
        # them on. Off by default.
        self.flow = kwargs.pop("flow", None) == "full"
        if self.flow:
            kwargs["usable_ingredients"] = True
            kwargs.setdefault("oven_lock", "recipe")
            kwargs.setdefault("oven_knob_order", "recipe")
        self.usable = bool(kwargs.pop("usable_ingredients", False))
        cut_rule = kwargs.pop("cut_rule", prep.DEFAULT_CUT_RULE)
        self.prep = prep.PrepKit(self, cut_rule) if self.usable else None
        self.knife_home = None
        # Optional: the toaster oven door has to be unlocked with a button.
        # See owb/tasks/lemon_tart_lock.py. Off by default.
        lock_mode = kwargs.pop("oven_lock", None)
        self.oven_lock = lemon_tart_lock.OvenLock(self, lock_mode) if lock_mode else None
        # Optional: the oven's knobs turn up only in an order drawn at each reset.
        knob_mode = kwargs.pop("oven_knob_order", None)
        self._knob_mode = knob_mode
        self.knob_order = None
        # Diagnostic only: the matched control that states the knob order in the
        # instruction (lemon_tart_lock.KNOB_CONTROL). Off by default.
        # The matched control for the knob-memory probe. `wm_control` is the name the other
        # environments use for their matched controls (docs/working-memory-probes.md).
        control = (bool(kwargs.pop("knob_control", False)), bool(kwargs.pop("wm_control", False)))
        self.knob_control = any(control)
        self.wm_control = self.knob_control
        if self.knob_control and not knob_mode:
            raise ValueError("knob_control needs the knob order (oven_knob_order or flow='full')")
        self.expose_object_state = kwargs.pop("expose_object_state", False)
        self.expose_bindings = kwargs.pop("expose_bindings", False)
        super().__init__(robots=robots, enable_fixtures=enabled, **kwargs)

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
        self.cabinets = []
        if self.flow:
            # the overhead cabinets whose handles the arm can reach; the two over
            # the microwave and the fridge are too high
            self.cabinets = [
                self.fixtures[name] for name in sorted(self.fixtures)
                if name.startswith("cab_") and hasattr(self.fixtures[name], "get_reset_regions")
                and float(self.fixtures[name].pos[2]) - 0.5 * float(self.fixtures[name].size[2]) < CABINET_MAX_BOTTOM
                and type(self.fixtures[name]).__name__ in ("SingleCabinet", "HingeCabinet")
            ]
            # The homes come from a generator of their own, seeded from the
            # environment's seed. The kitchen's fixtures (where the toaster
            # oven stands, for one) are placed from `self.rng` further on, and
            # must not move about with the way homes happen to be drawn; the
            # three shuffles keep that stream where it was before homes had
            # their own generator.
            for n in (3, len(self.drawers), len(self.drawers) - 3 + len(self.cabinets)):
                self.rng.shuffle(list(range(n)))
            self.homes = flow.assign_homes(
                [fixture.name for fixture in self.drawers], [fixture.name for fixture in self.cabinets],
                np.random.default_rng(None if self.seed is None else [int(self.seed), self._homes_draw()]),
            )
            self.knife_home = self.homes["knife"]
            self.storage_ids = (
                FRIDGE, *[fixture.name for fixture in self.drawers], *[fixture.name for fixture in self.cabinets]
            )
            self.tracker = flow.FlowTracker(self.homes, self.storage_ids)
            self.tracker.knob_control = self.knob_control  # labels the WM summary (matched control)
            self.init_robot_base_ref = self.fridge
            return
        self.homes = assign_homes([fixture.name for fixture in self.drawers], self.rng)
        self.storage_ids = (FRIDGE, *[fixture.name for fixture in self.drawers])
        self.tracker = LemonTartTracker(self.homes, self.storage_ids)
        self.init_robot_base_ref = self.fridge
        if self.usable:
            # a separate generator, so the default task's homes and placements
            # are the same with and without the option
            pick = np.random.default_rng([0 if self.seed is None else int(self.seed), 20261116])
            self.knife_home = self.drawers[int(pick.integers(len(self.drawers)))].name

    def _load_model(self, attempt_num=1):
        """Build the kitchen from WORLD_SEED; the run's generator is kept for the objects.

        Kitchen._load_model calls itself again, through here, on every retry,
        and every attempt starts the world generator afresh, so a retry
        rebuilds the same kitchen. _create_objects hands the run's generator
        back once the fixtures and object models are in, so where objects lie
        in their homes and the robot's start pose still follow the run seed.
        """
        self._load_attempt = attempt_num
        if attempt_num == 1 or getattr(self, "_run_rng", None) is None:
            self._run_rng = self.rng
        run_rng = self._run_rng
        self.rng = np.random.default_rng(WORLD_SEED)
        try:
            super()._load_model(attempt_num=attempt_num)
        finally:
            self.rng = run_rng

    def _homes_draw(self) -> int:
        """Which draw of the flow's homes this placement attempt uses: 0, then 1, 2, ... after failed attempts."""
        return (int(getattr(self, "_load_attempt", 1)) - 1) // HOMES_REDRAW_EVERY

    def _names(self):
        """The objects of the task in play: the old nine-step one or the 21-milestone flow."""
        return flow.OBJECTS if self.flow else OBJECT_NAMES

    def _storage(self, name):
        """The drawer or overhead cabinet called `name`."""
        for fixture in list(self.drawers) + list(self.cabinets):
            if fixture.name == name:
                return fixture
        raise KeyError(name)

    def _flow_obj_cfgs(self):
        cfgs = []
        slot = 0
        sources = self.prep.sources()
        sources["knife"] = prep.mjcf(prep.KNIFE_MJCF)
        sources[flow.CARD] = prep.mjcf(flow.CARD_MJCF)
        cabinet_names = {fixture.name for fixture in self.cabinets}
        for name in flow.OBJECTS:
            home = self.homes[name]
            if name in sources:
                cfg = dict(name=name, obj_groups=sources[name])
            elif name in TOOL_MODELS:
                path, scale = TOOL_MODELS[name]
                cfg = dict(name=name, obj_groups=os.path.join(robocasa.models.assets_root, "objects", path))
                if scale is not None:
                    cfg["object_scale"] = scale
            else:
                cfg = dict(name=name, obj_groups=OBJECT_GROUPS[name])
                if name in OBJECT_SCALES:
                    # the saucepan has to hold two lemon halves and half the butter
                    cfg["object_scale"] = FLOW_SAUCEPAN_SCALE if name == "saucepan" else OBJECT_SCALES[name]
            if home == FRIDGE:
                # Square to the shelf, give or take: the arm reaches into the
                # fridge from straight in front, and a stick of butter lying at
                # an angle has to be approached along a diagonal it cannot reach.
                cfg["placement"] = dict(
                    fixture=self.fridge, size=(0.28, 0.22), pos=_fridge_pos(name), rotation=(-0.15, 0.15),
                    sample_region_kwargs=dict(z_range=(1.0, 1.5)),
                )
            elif home == DISHWASHER:
                x, y = COUNTER_SLOTS[slot % len(COUNTER_SLOTS)]
                slot += 1
                cfg["placement"] = dict(fixture=self.counter, size=(0.36, 0.28), pos=(x, y))
            elif home in cabinet_names:
                cabinet = self._storage(home)
                # bottom shelf, near the front, behind the left-hand door
                wide = float(cabinet.size[0]) > 0.75
                x = -0.5 if wide else 0.0
                if name in ("knife", "whisk"):
                    cfg["placement"] = dict(
                        fixture=cabinet, size=CABINET_LONG_SIZE, pos=(x, 0.0), rotation=(-0.1, 0.1),
                        sample_region_kwargs=dict(z_range=(1.30, 1.60)),
                    )
                elif name in flow.HAND_TOOLS:
                    # long side across the cabinet (the models' long side is y)
                    cfg["placement"] = dict(
                        fixture=cabinet, size=CABINET_TOOL_SIZE, pos=(x, CABINET_TOOL_Y),
                        rotation=(np.pi / 2 - 0.1, np.pi / 2 + 0.1),
                        sample_region_kwargs=dict(z_range=(1.30, 1.60)),
                    )
                else:
                    cfg["placement"] = dict(
                        fixture=cabinet, size=(0.16, 0.10), pos=(x, -0.6), rotation=(-0.1, 0.1),
                        sample_region_kwargs=dict(z_range=(1.30, 1.60)),
                    )
            elif name == "knife":
                cfg["placement"] = dict(
                    fixture=self._storage(home), size=(0.30, 0.16), pos=(0.0, -0.4),
                    rotation=(-np.pi / 2 - 0.15, -np.pi / 2 + 0.15),
                    sample_region_kwargs=dict(z_range=DRAWER_Z_RANGE),
                )
            else:
                if name not in sources:
                    cfg["max_size"] = DRAWER_MAX_SIZE
                cfg["placement"] = dict(
                    fixture=self._storage(home), size=(0.28, 0.36), pos=(0.0, 0.0),
                    sample_region_kwargs=dict(z_range=DRAWER_Z_RANGE),
                )
            cfgs.append(cfg)
        return cfgs

    def _get_obj_cfgs(self):
        if self.flow:
            return self._flow_obj_cfgs()
        cfgs = []
        slot = 0
        sources = self.prep.sources() if self.usable else {}
        for name in OBJECT_NAMES:
            home = self.homes[name]
            group = OBJECT_GROUPS[name]
            scale = OBJECT_SCALES.get(name)
            if self.usable and name in sources:
                group, scale = sources[name], None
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
                cfg["max_size"] = DRAWER_MAX_SIZE
                cfg["placement"] = dict(
                    fixture=self._drawer(home),
                    size=(0.28, 0.36),
                    pos=(0.0, 0.0),
                    sample_region_kwargs=dict(z_range=DRAWER_Z_RANGE),
                )
            cfgs.append(cfg)
        if self.usable:
            # last, so that it does not disturb where the other objects land;
            # lying across the drawer, handle to the left, in the middle
            cfgs.append(
                dict(
                    name="knife",
                    obj_groups=prep.mjcf(prep.KNIFE_MJCF),
                    placement=dict(
                        fixture=self._drawer(self.knife_home),
                        size=(0.30, 0.16),
                        pos=(0.0, -0.4),
                        rotation=(-np.pi / 2 - 0.15, -np.pi / 2 + 0.15),
                        sample_region_kwargs=dict(z_range=DRAWER_Z_RANGE),
                    ),
                )
            )
        return cfgs

    def sample_object(self, groups, **kwargs):
        """The usable ingredients are not in RoboCasa's object registries: build them directly."""
        if prep.is_prep_asset(groups):
            name = next((n for n, path in self.prep.sources().items() if path == groups), None)
            if name is not None:
                # draw the default object too and discard it, so that every
                # other object comes out the same as in the default task
                default_kwargs = dict(kwargs, object_scale=OBJECT_SCALES.get(name))
                super().sample_object(OBJECT_GROUPS[name], **default_kwargs)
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
        if self.usable:
            self.prep.add_bodies()
        if self.oven_lock is not None:
            self.oven_lock.add_bodies()
        if self.flow:
            flow.add_rack_floor(self.model)
            flow.add_tart(self.model, self.objects["tart_pan"].root_body)
            # a floor far below the kitchen for the pieces that baking takes out of the scene
            ET_sub = __import__("xml.etree.ElementTree", fromlist=["SubElement"]).SubElement
            ET_sub(self.model.worldbody, "geom", name="flow_bin_floor", type="box", pos="-4 -6 -3.3", size="6 2 0.05", group="0")

    def grain_positions(self):
        """World positions of the loose grains, per ingredient. Empty unless usable."""
        return self.prep.grain_positions() if self.usable else {}

    def bake_state(self):
        """What baking has changed in the scene so far. Empty outside the flow."""
        return self.baker.state() if self.flow else {}

    def knob_state(self):
        """Knob order drawn at this reset, which knobs are free, blocked attempts (wrong turns) and the
        resets they caused. Privileged: never in the policy's observation. Empty without the option."""
        return self.knob_order.state() if self.knob_order is not None else {}

    def lock_state(self):
        """Oven lock: locked or not, presses, pulls on the locked door. Empty without the option."""
        return self.oven_lock.state() if self.oven_lock is not None else {}

    def prep_state(self):
        """Which ingredients have been cut, and how far apart their halves are."""
        return self.prep.state() if self.usable else {}

    def _drawer(self, name):
        for fixture in self.drawers:
            if fixture.name == name:
                return fixture
        raise KeyError(name)

    def _reset_internal(self):
        super()._reset_internal()
        self._park_dishwasher_objects()
        if self.usable:
            self.prep.reset()
        if self.oven_lock is not None:
            self.oven_lock.reset()
        if self.flow:
            if getattr(self, "baker", None) is None:
                self.baker = flow.Baker(self)
            self.baker.reset()
        if self._knob_mode:
            if self.knob_order is None:
                self.knob_order = lemon_tart_lock.KnobOrder(self, self._knob_mode)
            self.knob_order.reset()
        self._close_fixtures()
        self._zero_knobs()
        self.tracker.reset()

    def _park_dishwasher_objects(self):
        """Lay the dishwasher objects side by side on the rack, not overlapping.

        The rack is a set of low tines with no solid floor. A dish lying flat
        among them cannot be picked up again: the gripper cannot get a finger
        under its rim. Flat dishes are therefore propped on the rack's front
        rim, front edge up, the way dishes lean in a real rack.
        """
        names = [name for name in self._names() if self.homes[name] == DISHWASHER]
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
        # in the flow the rack's left 8 cm is the cutlery tray
        left, right = (0.085 if self.flow else 0.005), width - 0.005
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
        for fixture in (self.fridge, self.dishwasher, self.toaster_oven, *self.drawers):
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
        prefixes = tuple(f"{name}_" for name in self._names())
        for name, observable in observables.items():
            if name == "world_pose_in_gripper" or name.startswith(prefixes):
                observable.set_active(False)
                observable.set_enabled(False)
        return observables

    def instruction(self) -> str:
        knobs = getattr(self, "knob_order", None)
        control = ""
        if getattr(self, "knob_control", False) and knobs is not None:
            control = lemon_tart_lock.KNOB_CONTROL.format(*knobs.order)
        if getattr(self, "flow", False):
            return flow.INSTRUCTION + control  # no method: that is on the recipe card
        if not hasattr(self, "tracker") or self.tracker.recipe_visible:
            # the hints are part of the recipe only: once the recipe is gone the
            # agent has to remember them. Neither gives the knob order.
            hint = getattr(self, "oven_lock", None) is not None and self.oven_lock.mode == "recipe"
            text = RECIPE_INSTRUCTION + (lemon_tart_lock.HINT if hint else "")
            if knobs is not None and knobs.mode == "recipe":
                text += lemon_tart_lock.KNOB_HINT
            return text + control
        return SHORT_INSTRUCTION + control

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
        ep_meta["oven_knob_order"] = self._knob_mode
        ep_meta["knob_control"] = self.knob_control
        return ep_meta

    def evaluator_state(self):
        return self.tracker.evaluator_state()

    def reward(self, action=None):
        self.tracker.update(self._sense())
        return float(self.tracker.consume_reward())

    def _check_success(self):
        self.tracker.update(self._sense())
        return self.tracker.succeeded

    def _post_action(self, action):
        self.update_state()
        if self.usable:
            self.prep.update()
        if self.oven_lock is not None:
            self.oven_lock.update()
        if self.knob_order is not None:
            self.knob_order.update()
        if self.flow:
            self.tracker.update(self._sense())
            self.baker.update(self.tracker)
        reward, done, info = super()._post_action(action)
        info["instruction"] = self.instruction()
        info["lemon_tart"] = self.tracker.public_state()
        if self.tracker.succeeded and not self.ignore_done:
            self.done = True
            done = True
        return reward, done, info

    def read_recipe(self):
        """The recipe card's text, or None when it cannot be read: the card is
        legible only in the hand, or inside its home while that door is open."""
        if not self.flow:
            return None
        state = self._sense_flow()
        home = self.homes[flow.CARD]
        visible = flow.CARD in state["held"] or (home in state["inside"][flow.CARD] and home in state["open"])
        return flow.recipe_text(self.knob_order.mode) if visible else None

    def vessel_geometry(self, name):
        """The cup of the bowl or the saucepan, in the object's own frame, read
        off its collision mesh: {"centre": xyz, "radius", "bottom", "rim"}.

        The centre is not assumed to be the object's origin (the saucepan's
        bounding box includes its handle), and a handle does not count: it sits
        above the middle of the cup's height."""
        cache = self.__dict__.setdefault("_vessel_cache", {})
        key = (name, id(self.sim.model._model))
        if key in cache:
            return cache[key]
        import mujoco

        model = self.sim.model._model
        root = self.obj_body_id[name]
        points = []
        for g in range(model.ngeom):
            body = model.geom_bodyid[g]
            if model.body_rootid[body] != model.body_rootid[root] or not model.geom_contype[g] or model.geom_type[g] != 7:
                continue
            mesh = model.geom_dataid[g]
            verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            local = verts @ rot.reshape(3, 3).T + model.geom_pos[g]
            # geom frame -> its body -> the object's root body
            while body != root:
                brot = np.zeros(9)
                mujoco.mju_quat2Mat(brot, model.body_quat[body])
                local = local @ brot.reshape(3, 3).T + model.body_pos[body]
                body = model.body_parentid[body]
            points.append(local)
        pts = np.concatenate(points)
        zmin, zmax = pts[:, 2].min(), pts[:, 2].max()
        base = pts[pts[:, 2] < zmin + 0.15 * (zmax - zmin)]
        centre = np.array([base[:, 0].mean(), base[:, 1].mean(), 0.0])
        low = pts[pts[:, 2] < 0.5 * (zmin + zmax)]
        radius = float(np.hypot(low[:, 0] - centre[0], low[:, 1] - centre[1]).max())
        near = pts[np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1]) < radius * 1.03]
        cache[key] = {"centre": centre, "radius": radius, "bottom": float(zmin), "rim": float(near[:, 2].max())}
        return cache[key]

    def _vessel_frame(self, name):
        """(centre, rotation, radius, bottom, rim) of the bowl's or the saucepan's cup, in the world."""
        geo = self.vessel_geometry(name)
        bid = self.obj_body_id[name]
        pos = np.array(self.sim.data.body_xpos[bid])
        rot = np.array(self.sim.data.body_xmat[bid]).reshape(3, 3)
        return pos + rot @ geo["centre"], rot, geo["radius"], geo["bottom"], geo["rim"]

    def _in_vessel(self, points, name, above=0.02):
        """Inside the cup's circle, between its floor and `above` over its rim."""
        pos, rot, radius, bottom, rim = self._vessel_frame(name)
        rel = (np.atleast_2d(points) - pos) @ rot
        return (np.hypot(rel[:, 0], rel[:, 1]) < radius - 0.004) & (rel[:, 2] > bottom) & (rel[:, 2] < rim + above)

    def _cabinet_open(self, cabinet):
        model = self.sim.model
        for joint in model.joint_names:
            if joint.startswith(cabinet.name) and "hinge" in joint:
                if abs(float(self.sim.data.qpos[model.get_joint_qpos_addr(joint)])) > 0.02:
                    return True
        return False

    def _sense_flow(self):
        if getattr(self, "_flow_state_at", None) == self.sim.data.time:
            return self._flow_state
        names = flow.OBJECTS
        boxes = {FRIDGE: self.fridge, DISHWASHER: self.dishwasher, TOASTER_OVEN: self.toaster_oven}
        boxes.update({drawer.name: drawer for drawer in self.drawers})
        inside = {name: set() for name in names}
        for name in names:
            pos = np.array(self.sim.data.body_xpos[self.obj_body_id[name]])
            for key, fixture in boxes.items():
                try:
                    if OU.obj_inside_of(self, name, fixture, partial_check=True):
                        inside[name].add(key)
                except Exception:
                    continue
            for cabinet in self.cabinets:
                lo = np.asarray(cabinet.pos) - 0.5 * np.asarray(cabinet.size)
                hi = np.asarray(cabinet.pos) + 0.5 * np.asarray(cabinet.size)
                if np.all(pos > lo) and np.all(pos < hi):
                    inside[name].add(cabinet.name)
        open_ids = set()
        for key, fixture in boxes.items():
            if key == TOASTER_OVEN:
                continue
            if key == DISHWASHER:
                # by angle, either side of shut: pushed home, the door sits a
                # fraction of a degree past zero, which the fixture calls open
                joint = self.sim.model.get_joint_qpos_addr("dishwasher_main_group_door_joint")
                if abs(float(self.sim.data.qpos[joint])) > DISHWASHER_SHUT:
                    open_ids.add(key)
                continue
            try:
                if not fixture.is_closed(self):
                    open_ids.add(key)
            except Exception:
                continue
        open_ids |= {cabinet.name for cabinet in self.cabinets if self._cabinet_open(cabinet)}
        held, on_counter = set(), set()
        for name in names:
            try:
                if not OU.gripper_obj_far(self, name):
                    held.add(name)
                if OU.check_obj_any_counter_contact(self, name):
                    on_counter.add(name)
            except Exception:
                continue
        touching = set()
        for a, b in (("whisk", "bowl"), ("whisk", "saucepan"), ("bowl", "tart_pan"), ("saucepan", "tart_pan")):
            if self.check_contact(self.objects[a], self.objects[b]):
                touching.add(frozenset((a, b)))
        if OU.check_obj_fixture_contact(self, "saucepan", self.stove):
            touching.add(frozenset(("saucepan", STOVE)))
        grains = {}
        for name, points in self.prep.grain_positions().items():
            pos = np.array(self.sim.data.body_xpos[self.obj_body_id[name]])
            rot = np.array(self.sim.data.body_xmat[self.obj_body_id[name]]).reshape(3, 3)
            rel = (points - pos) @ rot
            half = 0.5 * np.asarray(self.objects[name].size)
            kept = np.all(np.abs(rel) < half + 0.002, axis=1)
            grains[name] = {
                "bowl": float(self._in_vessel(points, "bowl").mean()),
                "saucepan": float(self._in_vessel(points, "saucepan").mean()),
                "kept": float(kept.mean()),
            }
        prep_state = self.prep.state()
        halves = {}
        for name in prep.CUTTABLE:
            (pa, ra), (pb, rb) = self.prep.half_poses(name)
            centres = (pa - ra @ prep.HALF_CENTRE[name], pb + rb @ prep.HALF_CENTRE[name])
            # a half counts while its centre is over the cup, no more than 10 cm
            # above the rim (a lemon half and half the butter heap up in the
            # small saucepan) and it has been let go of
            grip = np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]])
            halves[name] = tuple(
                None if np.linalg.norm(c - grip) < 0.05
                else "bowl" if self._in_vessel(c, "bowl", HALF_HEAPED)[0]
                else "saucepan" if self._in_vessel(c, "saucepan", HALF_HEAPED)[0] else None
                for c in centres
            )
        # the two lumps that stirring makes: in the bowl, the saucepan, the tart pan, or none of them
        lumps = {}
        pan = np.array(self.sim.data.body_xpos[self.obj_body_id["tart_pan"]])
        pan_radius = 0.5 * float(self.objects["tart_pan"].size[0])
        for lump in flow.BLOBS:
            c = np.array(self.sim.data.body_xpos[self.sim.model.body_name2id(lump)])
            if np.linalg.norm((c - pan)[:2]) < pan_radius - 0.012 and -0.02 < c[2] - pan[2] < 0.06:
                lumps[lump] = "tart_pan"
            elif self._in_vessel(c, "bowl", HEAPED)[0]:
                lumps[lump] = "bowl"
            elif self._in_vessel(c, "saucepan", HEAPED)[0]:
                lumps[lump] = "saucepan"
            else:
                lumps[lump] = None
        # once one half of the lemon is in the curd, "the lemon" is the other half
        used = getattr(self.tracker, "mixed_lemon", None)
        if used is not None:
            (pa, ra), (pb, rb) = self.prep.half_poses("lemon")
            c = pb + rb @ prep.HALF_CENTRE["lemon"] if used == 0 else pa - ra @ prep.HALF_CENTRE["lemon"]
            lo = np.asarray(self.fridge.pos) - 0.5 * np.asarray(self.fridge.size)
            hi = np.asarray(self.fridge.pos) + 0.5 * np.asarray(self.fridge.size)
            inside["lemon"] = {FRIDGE} if np.all(c > lo) and np.all(c < hi) else set()
            hand = np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]])
            held.discard("lemon")
            if np.linalg.norm(c - hand) < 0.25:
                held.add("lemon")
        # the whisk is stirring in a vessel while it stands head down with its head inside the cup
        # (lying beside the vessel and touching it does not count)
        wid = self.obj_body_id["whisk"]
        head = np.array(self.sim.data.body_xmat[wid]).reshape(3, 3)[:, 1]
        along = np.array(self.sim.data.body_xpos[wid]) + np.outer((0.07, 0.10, 0.13), head)
        stirring = {
            vessel for vessel in ("bowl", "saucepan") if head[2] < -0.7 and self._in_vessel(along, vessel, 0.02).any()
        }
        doors = {}
        for joint in self.sim.model.joint_names:
            if "microwave" in joint and "door" in joint:
                doors["microwave"] = abs(float(self.sim.data.qpos[self.sim.model.get_joint_qpos_addr(joint)]))
        lock = self.oven_lock.state()
        knobs = self.knob_order.state()
        self._flow_state = {
            "lumps": lumps,
            "stirring": stirring,
            "other_doors": doors,
            "inside": inside,
            "open": open_ids,
            "held": held,
            "on_counter": on_counter,
            "touching": touching,
            "grains": grains,
            "halves": halves,
            "cut": prep_state["cut"],
            "gap": prep_state["half_gap"],
            "oven": {"locked": lock["locked"], "angle": lock["door_angle"], "unlocks": lock["unlock_presses"]},
            "knobs": {k: knobs[k] for k in ("values", "order", "blocked_turns", "resets")},
            "step": int(self.timestep),
        }
        self._flow_state_at = self.sim.data.time
        return self._flow_state

    def _sense(self):
        if self.flow:
            return self._sense_flow()
        containers = {
            FRIDGE: self.fridge,
            DISHWASHER: self.dishwasher,
            TOASTER_OVEN: self.toaster_oven,
        }
        for drawer in self.drawers:
            containers[drawer.name] = drawer
        inside = {name: set() for name in self._names()}
        touching = {name: set() for name in self._names()}
        for name in self._names():
            for fixture_id, fixture in containers.items():
                try:
                    if OU.obj_inside_of(self, name, fixture, partial_check=True):
                        inside[name].add(fixture_id)
                except Exception:
                    continue
            try:
                if OU.check_obj_fixture_contact(self, name, self.stove):
                    touching[name].add(STOVE)
            except Exception:
                pass
            try:
                if OU.check_obj_any_counter_contact(self, name):
                    touching[name].add(COUNTER)
            except Exception:
                pass
        try:
            if self.check_contact(self.objects["lemon"], self.objects["tart_pan"]):
                touching["lemon"].add("tart_pan")
        except Exception:
            pass
        open_ids = set()
        for fixture_id, fixture in containers.items():
            if fixture_id == TOASTER_OVEN:
                continue
            try:
                if not fixture.is_closed(self):
                    open_ids.add(fixture_id)
            except Exception:
                continue
        held = set()
        for name in self._names():
            try:
                if not OU.gripper_obj_far(self, name):
                    held.add(name)
            except Exception:
                continue
        knob_state = self.toaster_oven.get_state()
        return {
            "inside": inside,
            "touching": touching,
            "open": open_ids,
            "held": held,
            "knobs": {name: float(knob_state.get(name) or 0.0) for name in KNOBS},
        }


def _fridge_pos(name: str):
    return {"butter": (-0.35, -0.8), "egg": (0.35, -0.8), "lemon": (0.0, -0.2)}[name]
