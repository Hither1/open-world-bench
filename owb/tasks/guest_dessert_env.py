"""RoboCasa scene for the guest dessert: the lemon tart's kitchen plus three rooms.

Phase 1 (world) skeleton. `GuestDessert` is `LemonTart(flow="full")` in the
extended world of `owb/tasks/guest_dessert_world.py`: three doorways with
unsprung doors, three room shells, the living-room and decoy furniture placed
by the `guest_dessert/doors` stream, and the coffee machine and paper towel
taken off the counter. The task's own objects, sensing and milestones come in
later phases. Importing this module needs robocasa. The spec is
`docs/guest-dessert-task.md`.
"""
from __future__ import annotations

from owb.tasks import guest_dessert_world as world
from owb.tasks.lemon_tart_env import LemonTart


class GuestDessert(LemonTart):
    """The lemon tart's fixed kitchen with three doors out of it and a room behind each."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("flow", "full")
        self.room_by_door = None
        super().__init__(*args, **kwargs)

    # ---- world ----
    def _setup_model(self):
        # the arena is built from layout 001 with doorways and room shells
        with world.guest_layout():
            super()._setup_model()

    def _load_model(self, attempt_num=1):
        super()._load_model(attempt_num=attempt_num)
        # after the objects are placed, so that no placement sees the freed counter
        self.removed_appliances = world.remove_appliances(self)

    def _create_objects(self):
        super()._create_objects()
        # the run's generator is back by now; none of this draws from it
        self.room_by_door = world.draw_doors(self.seed)
        world.add_doors(self.model)
        robot = self.robots[0].robot_model
        roots = {robot.root_body} | ({robot.base.root_body} if getattr(robot, "base", None) is not None else set())
        world.add_furniture(self.model, self.room_by_door, world.robot_bodies(self.model, roots))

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

    def evaluator_meta(self):
        meta = super().evaluator_meta()
        meta["guest_dessert_doors"] = dict(self.room_by_door)
        meta["guest_dessert_removed_appliances"] = list(getattr(self, "removed_appliances", []))
        return meta
