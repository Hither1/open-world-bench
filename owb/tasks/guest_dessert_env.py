"""RoboCasa scene for the guest dessert: the lemon tart's kitchen plus three rooms.

`GuestDessert` is `LemonTart(flow="full")` in the extended world of
`owb/tasks/guest_dessert_world.py` (phase 1: three doorways with unsprung
doors, three room shells, the living-room and decoy furniture placed by the
`guest_dessert/doors` stream, the coffee machine and paper towel taken off the
counter) with the guest dessert's objects of `owb/tasks/guest_dessert_prep.py`
(phase 2: four of every vessel, fruit for four tarts, name cards, punnets;
`GuestPrepKit` in place of the lemon tart's `PrepKit`). Sensing, the break and
the milestones come in later phases; until then the lemon tart's own tracker
runs on instance 0 of each object. Importing this module needs robocasa. The
spec is `docs/guest-dessert-task.md`.
"""
from __future__ import annotations

import numpy as np
from robocasa.environments.kitchen.kitchen import Kitchen

from owb.tasks import guest_dessert_prep as gprep
from owb.tasks import guest_dessert_world as world
from owb.tasks import lemon_tart_flow as flow
from owb.tasks.lemon_tart import DISHWASHER
from owb.tasks.lemon_tart_env import OBJECT_GROUPS, OBJECT_SCALES, LemonTart


class GuestDessert(LemonTart):
    """The lemon tart's fixed kitchen with three doors out of it and a room behind each."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("flow", "full")
        self.room_by_door = None
        self.guests = None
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
        self.tracker = flow.FlowTracker(self.homes, self.storage_ids)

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
        super()._reset_internal()
        world.shut_doors(self)

    # ---- reading ----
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
        policy reads it only through the held-card channel (phase 3)."""
        return gprep.name_card_text(self.guests[f"seat_{card.rsplit('_', 1)[-1]}"])

    def evaluator_meta(self):
        meta = super().evaluator_meta()
        meta["guest_dessert_doors"] = dict(self.room_by_door)
        meta["guest_dessert_guests"] = {seat: dict(g) for seat, g in self.guests.items()}
        meta["guest_dessert_removed_appliances"] = list(getattr(self, "removed_appliances", []))
        return meta
