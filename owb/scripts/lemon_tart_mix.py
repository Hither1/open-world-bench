"""Lemon tart: put the dry ingredients into the mixing bowl.

The scored task only checks where things are, so the reference trajectory
never uses an ingredient. This one does: the robot takes the bowl, the flour
and the sugar out of their drawers, drops the sugar cube into the bowl and
tips the flour bag over it.

Same rules as `lemon_tart_reference`: nothing but the robot's own 12-dim
actions. The flour bag is one rigid body, so no flour comes out of it; the
script reports how far the bag was tipped while its mouth was over the bowl.
The sugar cube really ends up inside the bowl.

    python -m owb.scripts.lemon_tart_mix --seed 1

With `--usable` the environment is built with
`LemonTart(usable_ingredients=True)` (see `owb/tasks/lemon_tart_prep.py`):
flour, sugar and egg are open containers of loose grains, butter and lemon can
be cut in half, and a knife lies in one of the drawers. The robot pours the
sugar, the flour and the egg into the bowl, then cuts the butter and the lemon.

    python -m owb.scripts.lemon_tart_mix --seed 1 --usable
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from owb.scripts.lemon_tart_reference import (
    REPO,
    Chef,
    Driver,
    Failed,
    FollowCamera,
    VideoSink,
    grip_R,
    rotvec,
)
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart_env import LemonTart


def axis_rot(axis, angle):
    """Rotation by `angle` about the unit vector `axis` (Rodrigues)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


class MixChef(Chef):
    # on the counter above the dishwasher: the widest free stretch of worktop
    BOWL_SPOT = (1.95, -0.45)
    FLOUR_REST = (2.14, -0.52)  # where the bag is put down after pouring
    STANCE_Y = -0.95
    POUR_ROLL = np.deg2rad(140.0)
    POUR_HEIGHT = 0.21  # bag centre above the counter while pouring

    # usable variant: both bags are gripped from the side, and the hand is
    # 20 cm wide, so they stand further apart and are put down one behind the other
    POUR_SPOTS = {
        "flour": (0.76, -0.50),
        "sugar": (0.60, -0.56),
        # right-hand counter: the egg cup, then the two things to cut, with
        # room to their left for the hand that holds the knife
        "egg": (3.60, -0.52),
        "lemon": (3.80, -0.50),
        "butter": (4.05, -0.52),
    }
    # the emptied containers stand in a column, first poured at the back
    POUR_REST = {"sugar": (2.10, -0.36), "flour": (2.10, -0.48), "egg": (2.10, -0.60)}
    KNIFE_SPOT = (0.60, -0.55)  # handle; the blade points along +x
    KNIFE_REST = (3.56, -0.61)
    EDGE_MID = np.array([0.0, 0.115, -0.014])  # middle of the cutting edge, knife frame

    def __init__(self, driver, usable=False):
        super().__init__(driver)
        self.usable = usable
        self.pour = {name: {"max_tilt_deg": 0.0, "steps_past_90": 0} for name in ("flour", "sugar", "egg")}
        self.taking = None
        self.lifted = {"butter": 0.0, "lemon": 0.0}  # how high one half of each was lifted, metres
        if usable:
            self.SPOTS = dict(self.SPOTS, **self.POUR_SPOTS)

    # ---------- measurements ----------
    def points_in_bowl(self, points):
        """Which points are inside the bowl's rim circle and between its base and rim."""
        d = self.d
        bowl = self.env.objects["bowl"]
        rel = (np.atleast_2d(points) - d.obj_pos("bowl")) @ d.obj_R("bowl")
        radius = 0.5 * bowl.size[0]
        return (np.hypot(rel[:, 0], rel[:, 1]) < radius - 0.01) & (rel[:, 2] > -0.5 * bowl.size[2]) & (
            rel[:, 2] < 0.5 * bowl.size[2] + 0.01
        )

    def in_bowl(self, name):
        return bool(self.points_in_bowl(self.d.obj_pos(name))[0])

    def grains_in_bowl(self):
        """{ingredient: (grains in the bowl, grains in total)} for the usable variant."""
        return {
            name: (int(self.points_in_bowl(points).sum()), len(points))
            for name, points in self.env.grain_positions().items()
        }

    def mouth(self, name):
        """Centre of the bag's top face, and the bag's tilt from upright."""
        d = self.d
        R = d.obj_R(name)
        top = d.obj_pos(name) + R @ np.asarray(self.env.objects[name].top_offset, float)
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        return top, tilt

    def watch_pour(self, name="flour"):
        top, tilt = self.mouth(name)
        bowl = self.d.obj_pos("bowl")
        if np.hypot(top[0] - bowl[0], top[1] - bowl[1]) < 0.5 * self.env.objects["bowl"].size[0] and top[2] > bowl[2]:
            self.pour[name]["max_tilt_deg"] = max(self.pour[name]["max_tilt_deg"], tilt)
            if tilt > 90.0:
                self.pour[name]["steps_past_90"] += 1

    def drawer_heading(self, drawer, pos, half_hand=0.105):
        """The open bags are square: grip one squarely, along whichever of its
        own axes points most nearly away from the robot."""
        if self.taking is None:
            return super().drawer_heading(drawer, pos, half_hand)
        Ro = self.d.obj_R(self.taking)
        if self.taking == "knife":  # along the knife, so the fingers straddle the handle
            return (Ro[0, 1], Ro[1, 1])
        return tuple(max((s * Ro[:2, i] for i in (0, 1) for s in (1.0, -1.0)), key=lambda v: v[1]))

    # ---------- stages ----------
    def stage_bowl(self):
        """Bowl out of its drawer and onto the counter."""
        d = self.d
        drawer = self.env.evaluator_state()["homes"]["bowl"]
        self.open_drawer(drawer, pull=0.52)
        handle, _ = self.drawer_state(drawer)
        self.home()
        d.base_goto([handle[0], handle[1] - 0.20], np.pi / 2)
        # pinch the wall of the bowl on its -x side, from straight above
        off = d.obj_R("bowl") @ np.array([-0.092, 0.0, 0.024])
        self.pick("bowl", pitch_deg=90, heading=(0.0, 1.0), offset=tuple(off), lift=0.05, back=0.10, hold_tol=0.16)
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.012, max_steps=30, tol=0.02, quiet=True)
        # the bowl hangs from its rim, up to 13 cm below the fingers: carry it
        # high enough to clear the counter's edge
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.24], speed=0.015, max_steps=90, tol=0.02, quiet=True)
        if d.obj_pos("bowl")[2] < 0.95:
            raise Failed("lost the bowl while lifting it out of the drawer")
        self.grasp_off = d.obj_pos("bowl") - d.eef_pos()
        self.carry(fwd=0.40)
        # the bowl hangs to the hand's +x side: stand so that it lands on the spot
        self.drive(self.BOWL_SPOT[0] - self.grasp_off[0], self.STANCE_Y)
        self.grasp_off = d.obj_pos("bowl") - d.eef_pos()
        z = self.COUNTER_Z - self.env.objects["bowl"].bottom_offset[2] + 0.004
        self.place("bowl", [self.BOWL_SPOT[0], self.BOWL_SPOT[1], z], above=0.14, retreat=(0, 0, 0.12))
        d.wait(10)
        up = d.obj_R("bowl")[2, 2]
        if d.obj_pos("bowl")[2] < 0.93 or up < 0.98:
            raise Failed(f"the bowl is not sitting upright on the counter (up {up:.2f})")
        self.home()
        self.close_drawer(drawer)

    def stage_dry_out(self):
        """Flour and sugar out of their drawers, onto the counter beside them."""
        homes = self.env.evaluator_state()["homes"]
        for name in ("flour", "sugar"):
            self.taking = name if self.usable else None
            self.take_from_drawer(homes[name], name, self.SPOTS[name])
        self.taking = None

    def stage_sugar(self):
        """Carry the sugar cube over and let it go inside the bowl."""
        if self.usable:
            return self.pour_bag("sugar", self.POUR_REST["sugar"])
        d = self.d
        p = d.obj_pos("sugar")
        d.base_goto([p[0] + 0.30, self.STANCE_Y], np.pi / 2)
        self.pick("sugar", pitch_deg=90, heading=(0.0, 1.0), lift=0.12, back=0.10)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.12], speed=0.015, max_steps=40, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        bowl = d.obj_pos("bowl")
        self.drive(bowl[0], self.STANCE_Y)
        if not self.held("sugar"):
            raise Failed("dropped the sugar on the way to the bowl")
        bowl = d.obj_pos("bowl")
        off = d.obj_pos("sugar") - d.eef_pos()
        over = np.array([bowl[0], bowl[1], bowl[2] + 0.16]) - off
        d.arm_to(over, self.grasp_R, max_steps=150, tol=0.015)
        # fingertips just under the rim, so the cube cannot bounce out
        d.arm_line(over - np.array([0, 0, 0.115]), self.grasp_R, speed=0.008, max_steps=50, tol=0.008)
        d.set_gripper(False)
        d.wait(15)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.16]), self.grasp_R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        if not self.in_bowl("sugar"):
            raise Failed(f"the sugar is not in the bowl: {np.round(d.obj_pos('sugar'), 3)}")
        d.say(f"sugar is in the bowl at {np.round(d.obj_pos('sugar'), 3)}")
        self.home()

    def stage_flour(self):
        if self.usable:
            return self.pour_bag("flour", self.POUR_REST["flour"])
        return self.pour_bag("flour", self.FLOUR_REST)

    def pour_bag(self, name, rest):
        """Grip the bag from the side, tip it over the bowl with the wrist, put it down at `rest`."""
        d = self.d
        p = d.obj_pos(name)
        # the usable containers are gripped a little above their middle, which
        # is easier from slightly closer in
        self.drive(p[0], max(-1.15, p[1] - 0.60) if self.usable else -1.15)
        # come in along whichever horizontal axis of the bag points away from the robot
        Ro = d.obj_R(name)
        heading = max((s * Ro[:2, i] for i in (0, 1) for s in (1.0, -1.0)), key=lambda v: v[1])
        # The egg cup is the shortest container: its grip point is too low for
        # the arm to reach with the wrist only 30 degrees down. It is picked
        # with a steeper wrist, and the wrist is levelled off again over the
        # bowl, because a roll about a steep wrist cannot tip the cup past 90.
        steep = name == "egg"
        roll = self.POUR_ROLL
        R0 = self.pick(name, pitch_deg=45 if steep else 30, heading=tuple(heading))
        self.carry(fwd=0.42, z=1.18)
        bowl = d.obj_pos("bowl")
        self.drive(bowl[0], self.STANCE_Y)
        if not self.held(name, 0.08):
            raise Failed(f"dropped the {name} on the way to the bowl")
        bowl = d.obj_pos("bowl")
        # the orientation the roll starts from: the grasp, levelled to 25 degrees if it was steep
        level = [axis_rot(R0[:, 0], -np.deg2rad(20.0) * k / 4) @ R0 for k in range(1, 5)] if steep else []
        Rb = level[-1] if steep else R0
        approach = Rb[:, 2]
        # rolling the wrist about the approach axis tips the bag's top to one
        # side; start with the bag on the other side of the bowl's centre
        side = -1.0
        R1 = axis_rot(approach, side * roll) @ Rb
        up1 = R1 @ R0.T @ np.array([0.0, 0.0, 1.0])  # where the bag's up axis ends
        reach = float(self.env.objects[name].top_offset[2])
        centre = np.array([bowl[0], bowl[1], self.COUNTER_Z + self.POUR_HEIGHT])
        centre[:2] -= up1[:2] * reach
        off0 = d.obj_pos(name) - d.eef_pos()
        start = centre - off0
        d.arm_to(start, R0, max_steps=150, tol=0.015)
        for Rk in level:
            d.arm_to(centre - Rk @ R0.T @ off0, Rk, max_steps=40, tol=0.015, rot_tol=0.12, quiet=True)
        steps = 14 if self.usable else 7
        for k in range(1, steps + 1):
            Rk = axis_rot(approach, side * roll * k / steps) @ Rb
            pk = centre - Rk @ R0.T @ off0
            d.arm_to(pk, Rk, max_steps=40, tol=0.015, rot_tol=0.12, quiet=True)
            self.watch_pour(name)
        for _ in range(60 if self.usable else 30):
            d.step()
            self.watch_pour(name)
        tilt = self.pour[name]["max_tilt_deg"]
        d.say(f"{name} tipped {tilt:.0f} deg over the bowl; grains in the bowl: {self.grains_in_bowl()}")
        if not self.held(name, 0.08):
            raise Failed(f"the {name} bag slipped out while pouring")
        for k in range(steps - 1, -1, -1):
            Rk = axis_rot(approach, side * roll * k / steps) @ Rb
            pk = centre - Rk @ R0.T @ off0
            d.arm_to(pk, Rk, max_steps=40, tol=0.015, rot_tol=0.12, quiet=True)
        for Rk in reversed([R0] + level[:-1]):
            d.arm_to(centre - Rk @ R0.T @ off0, Rk, max_steps=40, tol=0.015, rot_tol=0.12, quiet=True)
        if tilt < 100.0:
            raise Failed(f"the {name} bag only tipped {tilt:.0f} deg")
        self.grasp_R = R0
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        z = self.COUNTER_Z - self.env.objects[name].bottom_offset[2] + 0.003
        self.place(name, [rest[0], rest[1], z])
        self.carry(z=1.15, fwd=0.40)
        self.home()


    # ---------- usable variant only ----------
    # The butter or the lemon held this far above or below the aim is put back and
    # taken again (a good grip: 1..7 mm; seed 47, where the lemon rolled out of the
    # fingers on the drive, 14 mm above). A lemon gripped above its middle also
    # closes the fingers to less than its full width.
    GRIP_HEIGHT_TOL = 0.011
    GRIP_NARROWER = {"lemon": 0.003, "butter": 0.005}
    GRIP_SETTLE = 12  # steps to hold still after the grasp
    GRIP_CREEP = 0.0012  # the fingers closing in by this much meanwhile: it is being squeezed out
    RIM_BACKOFF = (0.0, 0.008, 0.014)  # metres nearer the robot the container grasp is aimed, attempt by attempt

    def put_back_along(self, name, pos, R, back=0.12):
        """Set a badly gripped item back down at `pos` by the way the hand took it
        out (along its approach line), not from above: on a fridge shelf the hand
        coming down from above and backing off along its own axis sweeps over the
        neighbours (seed 20: it knocked the egg cup over that way)."""
        d = self.d
        a = R[:, 2]
        tgt = np.asarray(pos, float) + np.array([0.0, 0.0, 0.003]) - self.grasp_off
        d.arm_to(tgt - a * back, R, max_steps=100, tol=0.02, quiet=True)
        d.arm_line(tgt, R, speed=0.008, max_steps=50, tol=0.006, quiet=True)
        d.set_gripper(False)
        d.wait(3)
        d.arm_line(tgt - a * back, R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        d.say(f"put {name} back at {np.round(d.obj_pos(name), 3)}")

    def pick(self, name, pitch_deg=30.0, heading=(0.0, 1.0), width=None, grip_tries=4, shelf=False, **kw):
        """`width`: for the butter or the lemon taken across a diagonal (fridge_approach),
        how far apart the fingers may end up on it (default: its narrow side).
        `grip_tries`: grasps of the butter or the lemon before giving up.
        `shelf`: it is on a fridge shelf; a bad grip is put back along the approach."""
        if name in ("lemon", "butter") and self.usable and "offset" not in kw:
            # The arm tends to arrive a centimetre or two low, which puts the
            # finger pads on the bottom edge of something this small. Aim a little high.
            kw["offset"] = (0.0, 0.0, 0.012 if name == "lemon" else 0.008)
        if name in ("flour", "sugar", "egg"):
            if heading == "long":
                # a square container has no long axis: come in along whichever of
                # its own axes points most nearly away from the robot
                Ro = self.d.obj_R(name)
                heading = tuple(max((s * Ro[:2, i] for i in (0, 1) for s in (1.0, -1.0)), key=lambda v: v[1]))
            # hold it above its middle, so that it hangs rather than balances
            off = np.asarray(kw.get("offset", (0.0, 0.0, 0.0)), float)
            if off[2] == 0.0:
                kw["offset"] = (off[0], off[1], 0.012)
            # The arm does not always get down to the grasp height. A grip on
            # the rim lets the container slip out later, so let go and try again.
            # high enough is fine as long as the fingers are a centimetre below the rim
            limit = 0.5 * float(self.env.objects[name].size[2]) - 0.010
            # What holds the hand up is usually the near rim under the palm, which
            # sits behind and above the fingertips: try again a little nearer the
            # robot along the heading each time (the fingers still close on the
            # round or square wall there), so that the palm clears the rim.
            h = np.array([heading[0], heading[1], 0.0], float)
            h = h / max(np.linalg.norm(h), 1e-9)
            base_off = np.asarray(kw["offset"], float)
            for attempt, back in enumerate(self.RIM_BACKOFF):
                kw["offset"] = tuple(base_off - h * back)
                start = self.d.obj_pos(name).copy()
                R = super().pick(name, pitch_deg, heading, **kw)
                above = self.d.eef_pos()[2] - self.d.obj_pos(name)[2]
                if above < limit:
                    return R
                self.d.say(f"{name} gripped {1000 * above:.0f} mm above its middle, too near the rim; putting it back")
                self.place(name, start + np.array([0, 0, 0.003]), above=0.04)
                self.carry(fwd=0.40, z=max(self.d.eef_pos()[2], 1.05))
                self.home()
            raise Failed(f"could not get a low enough grip on the {name}")
        if name in ("butter", "lemon") and self.usable:
            # A square grip closes to the object's width. A narrower one has it
            # by a corner, and it will not survive the carry: put it back and retry.
            size = self.env.objects[name].size
            narrow = float(min(size[0], size[1]))
            wide = narrow if width is None else max(narrow, float(width))
            aim = float(np.asarray(kw.get("offset", (0.0, 0.0, 0.0)), float)[2])
            for attempt in range(grip_tries):
                start = self.d.obj_pos(name).copy()
                R = super().pick(name, pitch_deg, heading, **kw)
                w = self.d.finger_width()
                # Held above its widest part, a lemon is squeezed out of the fingers
                # bit by bit (seed 47: they closed from 55 to 48 mm on the way out of
                # the fridge, then it fell): hold still a moment and see whether they close in.
                self.d.wait(self.GRIP_SETTLE)
                creep = w - self.d.finger_width()
                w = self.d.finger_width()
                # The arm can also arrive off the aimed height: the fingers then close
                # above or below the lemon's middle, and it rolls out on the drive.
                # How far below the aim it is held:
                low = aim - (self.d.eef_pos()[2] - self.d.obj_pos(name)[2])
                if (narrow - self.GRIP_NARROWER[name] < w < wide + 0.003 and abs(low) < self.GRIP_HEIGHT_TOL
                        and creep < self.GRIP_CREEP):
                    return R
                if not narrow - self.GRIP_NARROWER[name] < w < wide + 0.003:
                    self.d.say(f"{name} gripped askew (fingers {1000 * w:.0f} mm apart, it is {1000 * narrow:.0f} mm wide); putting it back")
                elif creep >= self.GRIP_CREEP:
                    self.d.say(f"{name} slipping in the fingers ({1000 * creep:.1f} mm closer in {self.GRIP_SETTLE} steps); putting it back")
                else:
                    self.d.say(f"{name} gripped {1000 * low:+.0f} mm off the height aimed at; putting it back")
                if w < 0.004 or not self.held(name, 0.06):
                    # it has already dropped out of the fingers: nothing to put back
                    self.d.set_gripper(False)
                elif shelf:
                    self.put_back_along(name, start, R)
                else:
                    self.place(name, start + np.array([0, 0, 0.003]), above=0.03)
                self.carry(fwd=0.40, z=max(self.d.eef_pos()[2], 1.05))
                self.home()
            raise Failed(f"could not get a square grip on the {name}")
        return super().pick(name, pitch_deg, heading, **kw)

    # The open hand, in the gripper-site frame (x: across the fingers, z: the
    # approach): the palm, 21 cm wide, behind the fingertips, and the two open
    # fingers. Boxes (low corner, high corner), metres.
    HAND_BOXES = (
        (np.array([-0.100, -0.032, -0.123]), np.array([0.104, 0.032, -0.031])),
        (np.array([0.039, -0.010, -0.044]), np.array([0.065, 0.010, 0.009])),
        (np.array([-0.065, -0.010, -0.044]), np.array([-0.039, 0.010, 0.009])),
    )
    # the arm above the hand (link 7), in the gripper-site frame, as HAND_BOXES
    WRIST_BOX = (np.array([-0.088, -0.044, -0.152]), np.array([0.054, 0.044, -0.097]))
    GRAZE = 0.006  # a hand box corner reaching this far into a neighbour's box is a graze, not a knock (the hand is rounded)

    # How far (deg) the approach may turn away from the item's own axis and still
    # give a grip that holds: any way round the round egg cup, across a
    # diagonal of the lemon (its width there stays well inside the open hand),
    # but square on to the stick of butter.
    FRIDGE_TURN = {"egg": 60.0, "lemon": 30.0, "butter": 0.0}

    def box_points(self, name, margin=0.0, n=(5, 5, 3)):
        """A grid of world points over the bounding box of `name` as it stands now."""
        d = self.d
        obj = self.env.objects[name]
        R = d.obj_R(name)
        centre = d.obj_pos(name) + R @ (0.5 * (np.asarray(obj.top_offset, float) + np.asarray(obj.bottom_offset, float)))
        half = 0.5 * np.asarray(obj.size, float) + margin
        axes = [np.linspace(-h, h, k) for h, k in zip(half, n)]
        local = np.array([[x, y, z] for x in axes[0] for y in axes[1] for z in axes[2]])
        return centre + local @ R.T

    def hand_hits(self, points, poses):
        """How deep (metres) the open hand reaches into `points` at any of `poses` (position, rotation)."""
        deepest = 0.0
        for p, R in poses:
            rel = (points - p) @ R
            for lo, hi in self.HAND_BOXES:
                depth = np.minimum(rel - lo, hi - rel).min(axis=1)
                if len(depth):
                    deepest = max(deepest, float(depth.max()))
        return deepest

    FRIDGE_STEEP = (45.0, 60.0)  # steeper wrists to try when the usual one would knock something over
    # On a shelf the butter and the lemon lie low and stay put when the hand brushes
    # them (seed 1 takes the lemon with the palm 8 mm into the butter's box); the egg
    # cup stands tall and tips. Only a deeper reach than this changes the approach.
    FRIDGE_GRAZE = 0.015
    FRIDGE_GRAZE_TALL = 0.008  # for the egg cup as a neighbour: a palm on its rim tips it, or lifts it out on the fingers (seed 6: 11 mm did)
    # The arm does not run exactly along the line it is sent: it comes in up to a
    # couple of centimetres low (pick() aims the lemon high for that). An egg cup
    # standing straight in front of the item, under the palm's path (its middle
    # within its radius plus FRIDGE_IN_PATH of the approach line), is therefore also
    # checked with the hand FRIDGE_LOW lower, against the looser FRIDGE_GRAZE. Seed 20
    # took the lemon square on with the palm only 5.5 mm into such a cup's box on
    # paper (18 mm lower), landed on its rim, tilted it 22 deg and knocked it over
    # putting the lemon back. A cup off to one side is only grazed by the palm's edge
    # (seed 26 at 45 deg, 10 deg off square: 6 mm, and the take works).
    FRIDGE_LOW = 0.015
    FRIDGE_IN_PATH = 0.015
    TALL = ("egg",)

    def ceiling_above(self, name):
        """Height of the underside of whatever is straight above `name` (the shelf over it)."""
        import mujoco

        d = self.d
        model, data = self.env.sim.model._model, self.env.sim.data._data
        top = d.obj_pos(name) + np.array([0.0, 0.0, 0.5 * float(self.env.objects[name].size[2]) + 0.005])
        geom = np.zeros(1, np.int32)
        body = d.sim.model.body_name2id(self.env.objects[name].root_body)
        hit = mujoco.mj_ray(model, data, top, np.array([0.0, 0.0, 1.0]), None, 1, body, geom)
        return float(top[2] + hit) if hit >= 0 else np.inf

    def fridge_approach(self, name, pitch_deg, back=0.12):
        """(pitch, heading, finger width) to take `name` off a fridge shelf with: the
        usual wrist pitch, square on to the item, unless the hand (21 cm wide, its
        palm behind and above the fingertips) would come down on or sweep over another
        thing on the shelf (a lemon taken straight on knocks over an egg cup standing
        in front of it and to one side). Then turned off square by as little as clears
        it, or with a steeper wrist that keeps the palm above it, as long as the hand
        and wrist stay under the shelf above. The width is how far apart the fingers
        end up on the item (None: its narrow side)."""
        d = self.d
        obj = self.env.objects[name]
        size = np.asarray(obj.size, float)
        Ro = d.obj_R(name)
        if name == "egg":
            base = max((s * Ro[:2, i] for i in (0, 1) for s in (1.0, -1.0)), key=lambda v: v[1])
        else:
            base = Ro[:2, int(np.argmax(size[:2]))]
            base = base if base[1] >= 0 else -base
        base = np.asarray(base, float) / np.linalg.norm(base)
        c = d.obj_pos(name)
        others = [n for n in self.env.objects if n != name and np.linalg.norm(d.obj_pos(n)[:2] - c[:2]) < 0.35
                  and abs(d.obj_pos(n)[2] - c[2]) < 0.15]
        groups = []  # (points, graze) per kind of neighbour
        for kind, graze in ((self.TALL, self.FRIDGE_GRAZE_TALL), (None, self.FRIDGE_GRAZE)):
            names = [n for n in others if (n in self.TALL) == (kind is not None)]
            if names:
                groups.append((np.concatenate([self.box_points(n) for n in names]), graze))
        talls = [(n, self.box_points(n)) for n in others if n in self.TALL]
        ceiling = self.ceiling_above(name)
        limit = self.FRIDGE_TURN.get(name, 0.0)
        turns = sorted({0.0} | {s * t for t in np.arange(10.0, limit + 1e-6, 10.0) for s in (1.0, -1.0)}, key=abs)
        corners = [np.array([x, y, z]) for lo, hi in self.HAND_BOXES[:1] + (self.WRIST_BOX,)
                   for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        best = None
        for pitch in (float(pitch_deg),) + tuple(p for p in self.FRIDGE_STEEP if p > pitch_deg):
            a = np.deg2rad(pitch)
            for t in turns:
                h2 = axis_rot([0.0, 0.0, 1.0], np.deg2rad(t))[:2, :2] @ base
                h = np.array([h2[0], h2[1], 0.0])
                approach = h * np.cos(a) + np.array([0.0, 0.0, -np.sin(a)])
                R = grip_R(approach, np.cross([0.0, 0.0, 1.0], h))
                poses = [(c - approach * back * s, R) for s in np.linspace(0.0, 1.0, 7)]
                # how far past its graze the hand reaches into each kind of neighbour
                hits = max([self.hand_hits(p, poses) - g for p, g in groups] + [-1.0])
                # and into an egg cup straight in front, with the hand come in lower
                finger = np.array([-h[1], h[0]])
                for n, pts in talls:
                    off = d.obj_pos(n)[:2] - c[:2]
                    r = 0.5 * float(max(self.env.objects[n].size[:2]))
                    if off @ h[:2] < 0.0 and abs(off @ finger) < r + self.FRIDGE_IN_PATH:
                        low = [(q - np.array([0.0, 0.0, self.FRIDGE_LOW]), Rq) for q, Rq in poses]
                        hits = max(hits, self.hand_hits(pts, low) - self.FRIDGE_GRAZE)
                # under the shelf above, at the grasp (the arm comes in from in front, lower down)
                high = max(float((c + R @ q)[2]) for q in corners)
                hits = max(hits, high - (ceiling - 0.01))
                if best is None or hits < best[0]:
                    best = (hits, pitch, t, tuple(h2))
                if hits < 0.0:
                    break
            if best[0] < 0.0:
                break
        hits, pitch, t, h2 = best
        width = None
        if name == "lemon" and t != 0.0:
            # across a diagonal of the ellipse its outline is wider
            r = np.deg2rad(t)
            width = 2.0 * float(np.hypot(0.5 * size[0] * np.cos(r), 0.5 * size[1] * np.sin(r)))
        if t != 0.0 or pitch != pitch_deg or hits >= 0.0:
            d.say(f"{name} in the fridge: wrist {pitch:.0f} deg down, {t:+.0f} deg off square "
                  f"(the hand reaches {1000 * hits:+.0f} mm past a graze into {others} or the shelf above at {ceiling:.3f})")
        return pitch, h2, width

    def fridge_take(self, name):
        if not self.usable:
            return super().fridge_take(name)
        # Take it off the shelf and make sure it is still in the hand once it is
        # out of the fridge: a grip that slips there would otherwise go unnoticed.
        d = self.d
        high = d.obj_pos(name)[2] > 1.25  # top shelf, whatever is on it: go up for it
        start_pitch = float(self.FRIDGE_PITCH[name])
        try:
            for attempt in range(3):
                self.drive(min(4.48, d.obj_pos(name)[0] - 0.02), -1.12)
                if high:
                    d.torso_to(0.2)
                pitch, heading, width = self.fridge_approach(name, start_pitch)
                if name in ("lemon", "butter"):
                    # Two grasps at one wrist pitch; if neither holds (the arm keeps
                    # arriving off the height, and the lemon is squeezed out of the
                    # fingers), the next tries come in steeper, as long as that is clear.
                    try:
                        self.pick(name, pitch, heading=heading, width=width, grip_tries=2, shelf=True)
                    except Failed as e:
                        steeper = [p for p in self.FRIDGE_STEEP if p > pitch]
                        if attempt == 2 or not steeper:
                            raise
                        d.say(f"{e}; coming in steeper")
                        start_pitch = steeper[0]
                        self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.05))
                        continue
                else:
                    self.pick(name, pitch, heading=heading, width=width)
                self.carry(fwd=0.42)
                if self.held(name, 0.08):
                    break
                d.say(f"{name} slipped out on the way out of the fridge, going back for it")
                d.set_gripper(False)
            else:
                raise Failed(f"could not bring the {name} out of the fridge")
        finally:
            # come down gently, so that the egg stays in the cup; also when the
            # take failed, or the raised torso spoils every later grasp on the counter
            for height in (0.15, 0.10, 0.05, 0.0):
                if d.torso() > height + 0.01:
                    d.torso_to(height)
                    d.wait(4)
        tipped = name == "egg" and d.obj_R(name)[2, 2] < 0.9
        if tipped:
            # It turned in the fingers (or lay on its side on the shelf). Leave it
            # neither hanging in the hand nor reported as taken: turn the wrist
            # until the cup stands up again (when the hand can still set it down
            # like that) and set it down on its spot; only standing is it taken.
            d.say(f"the egg cup tipped over in the hand (up {np.round(d.obj_R(name)[:, 2], 2)}); righting it")
            self.grasp_R, self.grasp_off = d.eef_R(), d.obj_pos(name) - d.eef_pos()  # as it hangs now
            self.right_in_hand(name)
        spot = self.SPOTS[name]
        self.drive(spot[0], -1.15)
        z = self.COUNTER_Z - self.env.objects[name].bottom_offset[2] + 0.002
        self.place(name, [spot[0], spot[1], z])
        self.carry(z=1.15, fwd=0.40)
        if abs(d.obj_pos(name)[2] - z) > 0.03:
            raise Failed(f"the {name} did not end up on the counter: {np.round(d.obj_pos(name), 3)}")
        if tipped and d.obj_R(name)[2, 2] < 0.9:
            raise Failed("the egg cup tipped over in the hand")

    def right_in_hand(self, name, steps=4):
        """Turn the hand about the held object until the object's own up axis is up
        again. False when the hand could not set it down like that (it would point
        upwards, the palm under the object)."""
        d = self.d

        def rot(axis, t):
            axis = np.asarray(axis, float) / np.linalg.norm(axis)
            K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
            return np.eye(3) + np.sin(t) * K + (1.0 - np.cos(t)) * (K @ K)

        u = d.obj_R(name)[:, 2]
        tilt_axis = np.cross(u, [0.0, 0.0, 1.0])
        if np.linalg.norm(tilt_axis) < 1e-6:
            return True
        tilt = float(np.arctan2(np.linalg.norm(tilt_axis), u[2]))
        p, R, e = d.obj_pos(name), d.eef_R(), d.eef_pos()
        a = rot(tilt_axis, tilt) @ R[:, 2]
        # Upright, the cup can still be turned freely about the vertical: turn the
        # hand round with it until it points away from the robot again, so that it
        # can reach down to the counter.
        fwd = d.base_R()[:, 0]
        spin = float(np.arctan2(a[0] * fwd[1] - a[1] * fwd[0], a[0] * fwd[0] + a[1] * fwd[1])) if np.linalg.norm(a[:2]) > 1e-3 else 0.0
        turn = lambda k: rot([0.0, 0.0, 1.0], spin * k / steps) @ rot(tilt_axis, tilt * k / steps)
        d.say(f"righting the {name} by {np.degrees(tilt):.0f} deg and {np.degrees(spin):+.0f} about the vertical: "
              f"hand axis from {np.round(R[:, 2], 2)} to {np.round(turn(steps) @ R[:, 2], 2)}")
        if (turn(steps) @ R)[2, 2] > 0.05:
            d.say(f"cannot right the {name} from this grip; setting it down as it is")
            return False
        for k in range(1, steps + 1):
            Rc = turn(k)
            d.arm_to(p - Rc @ (p - e) + np.array([0.0, 0.0, 0.01 * k]), Rc @ R, max_steps=60, tol=0.02, rot_tol=0.1, quiet=True)
        self.grasp_R = d.eef_R()
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        d.say(f"{name} up axis now {np.round(d.obj_R(name)[:, 2], 2)}")
        return True

    def stage_fridge_out(self):
        """Egg cup, butter and lemon from the fridge to the right-hand counter."""
        self.open_fridge()
        self.carry(z=1.15)
        for name in ("lemon", "butter", "egg"):
            self.fridge_take(name)
        self.close_fridge()
        # the hand is still at the door: bring it back before driving off, or it
        # drags the door open again
        self.home()

    def stage_egg(self):
        return self.pour_bag("egg", self.POUR_REST["egg"])

    def stage_knife(self):
        """Knife out of its drawer and onto the counter, so the drawer can be closed."""
        self.taking = "knife"
        self.take_from_drawer(self.env.knife_home, "knife", self.KNIFE_SPOT)
        self.taking = None

    def knife_dir(self):
        """World direction the blade points in, flattened onto the counter."""
        v = self.d.obj_R("knife")[:2, 1]
        return v / np.linalg.norm(v)

    def stage_cut(self):
        """Pick the knife up by its handle and cut the butter, then the lemon."""
        d = self.d
        p = d.obj_pos("knife")
        d.base_goto([p[0] + 0.30, self.STANCE_Y], np.pi / 2)
        self.pick("knife", pitch_deg=90, heading=tuple(self.knife_dir()), lift=0.12, back=0.10)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.12], speed=0.015, max_steps=40, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        for name in ("butter", "lemon"):
            self.cut(name)
        # put the knife down in front of the lemon
        self.grasp_off = d.obj_pos("knife") - d.eef_pos()
        self.drive(self.KNIFE_REST[0], self.STANCE_Y)
        z = self.COUNTER_Z - self.env.objects["knife"].bottom_offset[2] + 0.003
        self.place("knife", [self.KNIFE_REST[0], self.KNIFE_REST[1], z], R=d.goal_R, retreat=(0, 0, 0.12))
        self.home()

    EDGE_TRIES = (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8)  # along the edge, 0 at the heel, 1 at the tip

    def obstacle_points(self, skip=(), near=None, radius=0.45):
        """Grid points over everything that stands about (items, and the appliances on the
        worktop), but `skip`, within `radius` of `near` (xy)."""
        d = self.d
        pts = []
        for n in self.env.objects:
            if n in skip or (near is not None and np.linalg.norm(d.obj_pos(n)[:2] - near[:2]) > radius):
                continue
            pts.append(self.box_points(n))
        boxes = self.appliance_footprints().values() if hasattr(self, "appliance_footprints") else ()
        for x0, x1, y0, y1 in boxes:
            if near is not None and (near[0] < x0 - radius or near[0] > x1 + radius):
                continue
            g = np.array([[x, y, z] for x in np.linspace(x0, x1, 6) for y in np.linspace(y0, y1, 6)
                          for z in np.linspace(self.COUNTER_Z, self.COUNTER_Z + 0.25, 4)])
            pts.append(g)
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    def cut_edge_point(self, name, along, hand_for):
        """The point of the cutting edge (knife frame) to bring down onto the seam of `name`:
        the middle of the edge if the hand and wrist above it come down clear of what
        stands around, else the nearest point along the edge (well inside where it cuts) that does."""
        deep, t, em = self.cut_edge_choice(name, hand_for)
        if t != self.EDGE_TRIES[0]:
            self.d.say(f"{name}: cutting with the edge at {t:.1f} from the heel, so that the hand stays clear ({1000 * deep:.0f} mm)")
        return em

    def cut_edge_choice(self, name, hand_for, knife_for=None):
        """(depth, t, em): the first edge point (EDGE_TRIES) at which the hand, the
        wrist and, given `knife_for`, the knife itself come down clear, else the clearest."""
        d = self.d
        pos = d.obj_pos(name)
        floor = pos[2] - 0.5 * self.env.objects[name].size[2]
        heel, tip = np.asarray(prep.EDGE[0], float), np.asarray(prep.EDGE[1], float)
        points = self.obstacle_points(skip=(name, "knife"), near=pos)
        best = None
        for t in self.EDGE_TRIES:
            em = heel + t * (tip - heel)
            poses = [hand_for(np.array([pos[0], pos[1], floor + h]), em) for h in (0.10, 0.05, 0.02, 0.0)]
            deep = self.hand_hits(points, poses) if len(points) else 0.0
            for p, R in poses:
                rel = (points - p) @ R
                lo, hi = self.WRIST_BOX
                depth = np.minimum(rel - lo, hi - rel).min(axis=1) if len(rel) else np.zeros(0)
                deep = max(deep, float(depth.max()) if len(depth) else 0.0)
            if knife_for is not None:
                deep = max(deep, self.knife_hits(name, *knife_for(np.array([pos[0], pos[1], floor]), em)))
            if best is None or deep < best[0]:
                best = (deep, t, em)
            if deep < self.GRAZE:
                break
        return best

    def knife_points(self, knife_pos, Rk):
        """World points over the knife's handle and blade, the knife at `knife_pos`, `Rk`."""
        hh, bh = np.asarray(prep.HANDLE, float), np.asarray(prep.BLADE, float)
        local = [np.array([x, y, z]) for x in (-hh[0], 0.0, hh[0]) for y in np.linspace(-hh[1], hh[1], 6)
                 for z in (-hh[2], 0.0, hh[2])]
        local += [np.array([0.0, prep.BLADE_Y + y, z]) for y in np.linspace(-bh[1], bh[1], 8)
                  for z in (-bh[2], 0.0, bh[2])]
        return knife_pos + np.array(local) @ Rk.T

    def knife_hits(self, name, knife_pos, Rk):
        """How deep (metres) the knife at `knife_pos`, `Rk` reaches into the bounding
        box of anything standing near it, `name` and the knife aside."""
        d = self.d
        pts = self.knife_points(knife_pos, Rk)
        deepest = 0.0
        for n, obj in self.env.objects.items():
            if n in (name, "knife") or np.linalg.norm(d.obj_pos(n)[:2] - knife_pos[:2]) > 0.45:
                continue
            R = d.obj_R(n)
            centre = d.obj_pos(n) + R @ (0.5 * (np.asarray(obj.top_offset, float) + np.asarray(obj.bottom_offset, float)))
            rel = (pts - centre) @ R
            depth = (0.5 * np.asarray(obj.size, float) - np.abs(rel)).min(axis=1)
            deepest = max(deepest, float(depth.max()))
        return deepest

    # When the knife itself would come down on a neighbour (the tart pan's rim behind
    # the butter, seed 23), the blade is turned this far off the seam's own line
    # (deg), well inside the cut rule's angle; joint 7 stops at +-2.897 rad.
    CUT_TURNS = (15.0, -15.0, 30.0, -30.0)
    CUT_WRIST7_MAX = 2.75

    def cut(self, name):
        """Bring the blade down through the seam of `name`, then push the far half aside."""
        d = self.d
        env = self.env
        pos = d.obj_pos(name)
        seam = d.obj_R(name)[:, 1]
        # the blade lies in the seam plane: horizontal, at right angles to the seam normal
        along = np.array([-seam[1], seam[0], 0.0])
        along /= np.linalg.norm(along)
        if along[:2] @ self.knife_dir() < 0:
            along = -along
        def turn_to(direction):
            now = d.obj_R("knife")[:, 1]
            yaw = np.arctan2(direction[1], direction[0]) - np.arctan2(now[1], now[0])
            return (yaw + np.pi) % (2 * np.pi) - np.pi

        def knife_for(edge_mid, em=None, direction=None):
            """Knife pose that puts the point `em` of the cutting edge (knife frame) at `edge_mid`, blade along `direction`."""
            em = edge_pt if em is None else em
            Rk = d.obj_R("knife")
            turn = axis_rot([0.0, 0.0, 1.0], turn_to(along if direction is None else direction))
            return np.asarray(edge_mid, float) - turn @ Rk @ em, turn @ Rk

        def hand_for(edge_mid, em=None, direction=None):
            """Hand pose that puts the point `em` of the cutting edge (knife frame) at `edge_mid`, blade along `along`."""
            em = edge_pt if em is None else em
            Rk = d.obj_R("knife")
            turn = axis_rot([0.0, 0.0, 1.0], turn_to(along if direction is None else direction))
            knife_pos = np.asarray(edge_mid, float) - turn @ Rk @ em
            return knife_pos + turn @ (d.eef_pos() - d.obj_pos("knife")), turn @ d.eef_R()

        # which point of the edge goes onto the seam: the middle, unless the hand
        # behind it would come down on something standing next to the item (a
        # large saucepan on the stove beside the lemon); then nearer the heel or the tip
        edge_pt = self.cut_edge_point(name, along, hand_for)
        # ...and if the knife's own heel or handle would then come down on a neighbour,
        # turn the blade a little off the seam's line, keeping it within joint 7's range
        pos0 = d.obj_pos(name)
        floor0 = pos0[2] - 0.5 * env.objects[name].size[2]
        if self.knife_hits(name, *knife_for(np.array([pos0[0], pos0[1], floor0]), edge_pt)) >= self.GRAZE:
            j7 = float(d.joint("robot0_joint7"))
            tried = []
            for deg in self.CUT_TURNS:
                direction = axis_rot([0.0, 0.0, 1.0], np.radians(deg)) @ along
                if abs(j7 - turn_to(direction)) > self.CUT_WRIST7_MAX:
                    continue
                choice = self.cut_edge_choice(name, lambda e, m, v=direction: hand_for(e, m, v),
                                              lambda e, m, v=direction: knife_for(e, m, v))
                tried.append((choice, deg, direction))
                if choice[0] < self.GRAZE:
                    break
            if tried:
                (deep, t, edge_pt), deg, along = min(tried, key=lambda c: c[0][0])
                d.say(f"{name}: blade turned {deg:+.0f} deg off the seam, edge at {t:.1f} from the heel, "
                      f"so that the knife comes down clear ({1000 * deep:.0f} mm)")
        # stand so that the hand, which is behind the blade, is straight ahead
        hand_xy = pos[:2] - along[:2] * edge_pt[1]
        self.drive(hand_xy[0], self.STANCE_Y)
        if not self.held("knife", 0.05):
            raise Failed(f"dropped the knife on the way to the {name}")

        for attempt in range(4):
            pos = d.obj_pos(name)
            floor = pos[2] - 0.5 * env.objects[name].size[2]
            over = np.array([pos[0], pos[1], floor + 0.10])
            p, R = hand_for(over)
            d.arm_to(p, R, max_steps=150, tol=0.012)
            for _ in range(2):  # again, now that the wrist has turned
                p, R = hand_for(over)
                d.arm_to(p, R, max_steps=60, tol=0.005, quiet=True)
            # straight down, steering the edge onto the seam, until the environment reports the cut
            seam2 = seam[:2] / np.linalg.norm(seam[:2])
            for _ in range(160):
                edge = d.obj_pos("knife") + d.obj_R("knife") @ edge_pt
                if env.prep.cut[name] or edge[2] < floor + 0.003:
                    break
                err = pos[:2] - edge[:2]
                # across the seam matters most; along the blade there is plenty of edge
                fix = seam2 * np.clip(err @ seam2, -0.003, 0.003) + np.clip(err - seam2 * (err @ seam2), -0.002, 0.002)
                d.goal_pos = d.eef_pos() + np.array([fix[0], fix[1], -0.004])
                d.step()
            d.hold_here()
            d.wait(3)
            if env.prep.cut[name]:
                break
            report = {k: round(v, 2) for k, v in env.prep.cut_report(name).items()}
            d.say(f"{name} not cut on try {attempt + 1}: {report}")
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), speed=0.012, max_steps=40, tol=0.02, quiet=True)
        if not env.prep.cut[name]:
            raise Failed(f"the blade went down but the {name} was not cut")
        d.say(f"{name} cut at step {d.steps}")
        # the blade now sits between the halves: slide it sideways to part them
        (pa, _), (pb, _) = env.prep.half_poses(name)
        side = seam if (pb - pa) @ seam >= 0 else -seam
        side = np.array([side[0], side[1], 0.0])
        d.arm_line(d.eef_pos() + side * 0.03, speed=0.004, max_steps=40, tol=0.004, quiet=True)
        d.arm_line(d.eef_pos() - side * 0.01, speed=0.006, max_steps=20, tol=0.004, quiet=True)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.14]), speed=0.012, max_steps=40, tol=0.02, quiet=True)
        d.say(f"{name} halves are {1000 * env.prep_state()['half_gap'][name]:.0f} mm apart")


    def watch_halves(self):
        """For replay: how far the loose half of each cut ingredient has risen since the cut."""
        state = self.env.prep_state()
        for name, cut in state["cut"].items():
            if not cut:
                continue
            _, (pb, Rb) = self.env.prep.half_poses(name)
            z = float((pb + Rb @ prep.HALF_CENTRE[name])[2])
            base = self.__dict__.setdefault("_cut_z", {}).setdefault(name, z)
            self.lifted[name] = max(self.lifted[name], z - base)

    def watch_halves(self):
        """For replay: how far the loose half of each cut ingredient has risen since the cut."""
        state = self.env.prep_state()
        for name, cut in state["cut"].items():
            if not cut:
                continue
            _, (pb, Rb) = self.env.prep.half_poses(name)
            z = float((pb + Rb @ prep.HALF_CENTRE[name])[2])
            base = self.__dict__.setdefault("_cut_z", {}).setdefault(name, z)
            self.lifted[name] = max(self.lifted[name], z - base)

    def stage_halves(self):
        """Pick up one half of the butter and one half of the lemon, each on its own."""
        for name in ("butter", "lemon"):
            self.lift_half(name)
        self.home()

    def lift_half(self, name, height=0.10):
        """Pinch the loose half from above, lift it clear of the other half, set it back down."""
        d = self.d
        env = self.env

        def half():
            (pa, _), (pb, Rb) = env.prep.half_poses(name)
            return pa, pb + Rb @ prep.HALF_CENTRE[name], Rb

        pa, c, Rb = half()
        self.drive(c[0], self.STANCE_Y)
        pa, c, Rb = half()
        # fingers across the half's width: come down with the hand turned along its length
        h = Rb[:2, 1] if abs(Rb[2, 1]) < 0.8 else Rb[:2, 0]
        h = h / np.linalg.norm(h)
        if h[1] < 0:
            h = -h
        R = grip_R([0.0, 0.0, -1.0], np.cross([0.0, 0.0, 1.0], [h[0], h[1], 0.0]))
        z0 = c[2]
        d.set_gripper(False, steps=6)
        d.arm_to(c + np.array([0, 0, 0.10]), R, max_steps=150, tol=0.015)
        d.arm_line(c + np.array([0, 0, 0.002]), R, speed=0.008, max_steps=50, tol=0.006)
        d.set_gripper(True)
        d.arm_line(d.eef_pos() + np.array([0, 0, height]), R, speed=0.008, max_steps=50, tol=0.01)
        d.wait(10)
        pa2, c2, _ = half()
        self.lifted[name] = float(c2[2] - z0)
        d.say(f"{name}: one half lifted {100 * self.lifted[name]:.1f} cm; the other moved {1000 * np.linalg.norm(pa2 - pa):.0f} mm")
        d.arm_line(d.eef_pos() - np.array([0, 0, height - 0.004]), R, speed=0.008, max_steps=50, tol=0.006)
        d.set_gripper(False)
        d.wait(3)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.12]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        if self.lifted[name] < 0.05:
            raise Failed(f"could not lift half of the {name}")


STAGES = (
    ("bowl_out", "Bowl from the drawer onto the counter", "stage_bowl"),
    ("dry_out", "Flour and sugar out of the drawers", "stage_dry_out"),
    ("sugar_in_bowl", "Sugar cube into the bowl", "stage_sugar"),
    ("flour_poured", "Flour bag tipped over the bowl", "stage_flour"),
)
USABLE_TITLES = {
    "dry_out": "Flour bag and sugar bag out of the drawers",
    "sugar_in_bowl": "Pour the sugar into the bowl",
    "flour_poured": "Pour the flour into the bowl",
}
USABLE_STAGES = STAGES + (
    ("fridge_out", "Egg, butter, and lemon out of the fridge", "stage_fridge_out"),
    ("egg_poured", "Pour the egg into the bowl", "stage_egg"),
    ("knife_out", "Take the knife from its drawer", "stage_knife"),
    ("cut", "Cut the butter and the lemon", "stage_cut"),
    ("halves_lifted", "Lift one half of each cut ingredient", "stage_halves"),
)
MIN_GAP = 0.008  # how far apart the two halves must end up, metres
MIN_POURED = 0.7  # share of each bag's grains that must end up in the bowl


def measure(chef):
    d = chef.d
    env = chef.env

    def upright(name):
        return bool(d.obj_R(name)[2, 2] > 0.95 and d.obj_pos(name)[2] > 0.93)

    common = {
        "flour_max_tilt_deg_over_bowl": round(chef.pour["flour"]["max_tilt_deg"], 1),
        "flour_steps_past_90_deg": chef.pour["flour"]["steps_past_90"],
        "flour_upright_on_counter": upright("flour"),
        "bowl_upright_on_counter": bool(d.obj_R("bowl")[2, 2] > 0.98 and d.obj_pos("bowl")[2] > 0.93),
        "drawers_closed": all(drawer.is_closed(env) for drawer in env.drawers),
    }
    if not chef.usable:
        return {"sugar_in_bowl": chef.in_bowl("sugar"), **common}
    grains = chef.grains_in_bowl()
    state = env.prep_state()
    out = {}
    for name in ("sugar", "flour", "egg"):
        out[f"{name}_grains_in_bowl"] = grains[name][0]
        out[f"{name}_grains_total"] = grains[name][1]
    for name in ("butter", "lemon"):
        out[f"{name}_cut"] = bool(state["cut"][name])
        out[f"{name}_halves_apart_mm"] = round(1000 * state["half_gap"][name], 1)
        out[f"{name}_half_lifted_cm"] = round(100 * chef.lifted[name], 1)
    out.update(
        sugar_upright_on_counter=upright("sugar"),
        egg_upright_on_counter=upright("egg"),
        knife_on_counter=bool(d.obj_pos("knife")[2] > 0.92),
        fridge_closed="fridge" not in env._sense()["open"],
    )
    return {**out, **common}


def passed(checks, usable):
    ok = [checks["flour_upright_on_counter"], checks["bowl_upright_on_counter"], checks["drawers_closed"]]
    if usable:
        ok += [checks[f"{n}_grains_in_bowl"] >= MIN_POURED * checks[f"{n}_grains_total"] for n in ("sugar", "flour", "egg")]
        ok += [checks[f"{n}_cut"] and checks[f"{n}_halves_apart_mm"] >= 1000 * MIN_GAP for n in ("butter", "lemon")]
        ok += [checks[f"{n}_half_lifted_cm"] >= 5.0 for n in ("butter", "lemon")]
        ok += [checks[k] for k in ("sugar_upright_on_counter", "egg_upright_on_counter", "knife_on_counter", "fridge_closed")]
    else:
        ok += [checks["sugar_in_bowl"], checks["flour_max_tilt_deg_over_bowl"] >= 100.0]
    return all(ok)


def run(seed=1, video=None, every=4, verbose=True, actions_path=None, after_stage=None, usable=False, clip_dir=None):
    render = video is not None or clip_dir is not None
    kwargs = dict(has_renderer=False, has_offscreen_renderer=render, use_camera_obs=False, seed=seed)
    if usable:
        kwargs["usable_ingredients"] = True
    if render:
        kwargs["renderer"] = "mujoco"
    env = LemonTart(**kwargs)
    env.reset()
    sink = None
    recorder = None
    if video is not None:
        sink = VideoSink(video, 1280, 720, fps=20)
        recorder = FollowCamera(env, every=every, width=1280, height=720, sink=sink)
    driver = Driver(env, recorder, verbose=verbose)
    chef = MixChef(driver, usable=usable)
    clipper = None
    if clip_dir is not None and usable and video is None:
        clipper = ClipRecorder(env, chef, clip_dir, every=every)
        driver.recorder = clipper
    if sink is not None:

        def status(drv):
            if usable:
                g = chef.grains_in_bowl()
                cut = chef.env.prep_state()["cut"]
                head = (
                    f"in bowl: sugar {g['sugar'][0]}/{g['sugar'][1]}  flour {g['flour'][0]}/{g['flour'][1]}"
                    f"  egg {g['egg'][0]}/{g['egg'][1]}   cut: butter {'yes' if cut['butter'] else 'no'}"
                    f"  lemon {'yes' if cut['lemon'] else 'no'}"
                )
            else:
                head = (
                    f"sugar in bowl: {'yes' if chef.in_bowl('sugar') else 'no'}"
                    f"   flour bag max tilt {chef.pour['flour']['max_tilt_deg']:.0f} deg"
                )
            return (
                f"{head}   step {drv.steps}   sim {int(drv.steps / 20 // 60)}:{int(drv.steps / 20 % 60):02d}"
                "   robot's own actions"
            )

        sink.status = status
    actions = []
    if actions_path is not None:
        step = env.step

        def logged(action):
            actions.append(np.array(action, dtype=np.float64))
            return step(action)

        env.step = logged
    stages = []
    error = None
    started = time.time()
    try:
        driver.wait(10)
        for label, title, method in USABLE_STAGES if usable else STAGES:
            if sink is not None:
                sink.title = USABLE_TITLES.get(label, title) if usable else title
            if clipper is not None:
                clipper.stage = label
            t0 = driver.steps
            driver.say(f"=== {label}")
            getattr(chef, method)()
            stages.append({"stage": label, "steps": driver.steps - t0, "ends_at": driver.steps})
            if after_stage is not None:
                after_stage(label, driver, chef)
        driver.wait(20)
    except Failed as exc:
        error = str(exc)
        driver.say(f"FAILED: {error}")
    if clipper is not None:
        clipper.finish(driver)
    checks = measure(chef)
    success = error is None and passed(checks, usable)
    summary = {
        "seed": seed,
        "usable": usable,
        "steps": driver.steps,
        "simulated_seconds": driver.steps / 20.0,
        "wall_seconds": round(time.time() - started, 1),
        "stages": stages,
        "checks": checks,
        "success": bool(success),
        "error": error,
        "note": (
            "Flour, sugar and egg are open containers of loose grains; the checks count the grains inside the "
            "bowl. Butter and lemon are two welded halves that the environment releases when the knife blade "
            "comes down through the seam."
            if usable
            else "The flour bag is a single rigid body: it is tipped over the bowl but nothing comes out of it."
        ),
        "renderer": "MuJoCo native offscreen renderer (no Cycles exporter for RoboCasa)" if video else None,
    }
    if sink is not None:
        done_title = (
            "Done: sugar, flour, and egg in the bowl; butter and lemon cut in half"
            if usable
            else "Done: sugar in the bowl, flour bag tipped"
        )
        sink.title = done_title if success else f"Stopped: {error or 'checks failed'}"
        frame = recorder.render()
        for _ in range(60):
            sink(frame, driver)
        sink.close()
        summary["video"] = str(video)
        summary["video_frames"] = sink.frames
    if clipper is not None:
        summary["clips"] = clipper.written
    if actions_path is not None:
        np.savez_compressed(actions_path, actions=np.stack(actions), seed=seed, usable=usable)
        summary["actions"] = str(actions_path)
    env.close()
    return summary


def replay(actions_path):
    """Feed a saved action log to a fresh environment; only `env.step` runs."""
    data = np.load(actions_path)
    seed = int(data["seed"])
    usable = bool(data["usable"]) if "usable" in data else False
    kwargs = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=seed)
    if usable:
        kwargs["usable_ingredients"] = True
    env = LemonTart(**kwargs)
    env.reset()
    chef = MixChef(Driver(env, None, verbose=False), usable=usable)
    for action in data["actions"]:
        env.step(action)
        chef.watch_pour("flour")
        if usable:
            chef.watch_halves()
        if usable:
            chef.watch_halves()
    checks = measure(chef)
    result = {
        "seed": seed,
        "usable": usable,
        "steps": int(len(data["actions"])),
        "checks": checks,
        "success": passed(checks, usable),
    }
    env.close()
    return result


# Close-up clips of the usable-ingredients demo: name -> (stages, caption,
# object that has to be near the target before the camera rolls, target, camera).
CLIPS = {
    "flour-pour": (("flour_poured",), "Flour pours out", "flour", "bowl"),
    "egg-pour": (("egg_poured",), "Egg is a liquid and pours out", "egg", "bowl"),
    "sugar-pour": (("sugar_in_bowl",), "Sugar is a bag and pours out", "sugar", "bowl"),
    "cut": (("cut", "halves_lifted"), "Lemon and butter can be cut", "knife", "butter"),
}


class ClipRecorder:
    """Writes one close-up video per usable ingredient while the controller runs.

    It stands in for the Driver's recorder: `stage` is set by `run`, and the
    camera rolls once the thing being used is next to its target."""

    def __init__(self, env, chef, out_dir, every=2):
        from owb.scripts.lemon_tart_reference import Recorder

        self.env, self.chef, self.out_dir, self.every = env, chef, Path(out_dir), every
        self.recorder = Recorder(env, every=every, width=1280, height=720)
        self.stage = None
        self.active = None  # (name, sink)
        self.written = {}

    def _status(self, clip):
        def status(drv):
            if clip == "cut":
                state = self.env.prep_state()
                return (
                    f"butter: {'cut' if state['cut']['butter'] else 'whole'}, gap {1000 * state['half_gap']['butter']:.0f} mm"
                    f"   lemon: {'cut' if state['cut']['lemon'] else 'whole'}, gap {1000 * state['half_gap']['lemon']:.0f} mm"
                    f"   step {drv.steps}   robot's own actions"
                )
            key = clip.split("-")[0]
            g = self.chef.grains_in_bowl()
            return f"{key} grains in bowl: {g[key][0]}/{g[key][1]}   step {drv.steps}   robot's own actions"

        return status

    def _close(self, driver):
        name, sink = self.active
        frame = self.recorder.render()
        for _ in range(40):
            sink(frame, driver)
        sink.close()
        self.active = None

    def tick(self, driver):
        name = next((n for n, spec in CLIPS.items() if self.stage in spec[0]), None)
        if self.active is not None and self.active[0] != name:
            self._close(driver)
        if name is None:
            return
        stages, caption, mover, target = CLIPS[name]
        if self.active is None:
            near = np.linalg.norm((driver.obj_pos(mover) - driver.obj_pos(target))[:2]) < 0.45
            if not near or name in self.written:
                return
            sink = VideoSink(self.out_dir / f"lemon-tart-usable-{name}.mp4", 1280, 720, fps=20)
            sink.title = caption
            sink.status = self._status(name)
            self.active = (name, sink)
            self.written[name] = str(sink.path)
        if driver.steps % self.every:
            return
        if name == "cut":
            self.recorder.aim([3.93, -1.02, 1.95], [3.93, -0.50, 0.93], 42.0)
        else:
            bowl = driver.obj_pos("bowl")
            self.recorder.aim([bowl[0] - 0.62, bowl[1] - 0.50, 1.50], [bowl[0] + 0.03, bowl[1], 1.02], 45.0)
        self.active[1](self.recorder.render(), driver)

    def finish(self, driver):
        if self.active is not None:
            self._close(driver)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", type=Path, default=None, help="replay a saved action log instead of running the controller")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--usable", action="store_true", help="ingredients that pour and cut (LemonTart(usable_ingredients=True)), and the longer demo")
    parser.add_argument("--out", type=Path, default=None, help="default: videos/lemon-tart/lemon-tart-mix[-usable].mp4")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--every", type=int, default=2, help="render every N-th control step")
    parser.add_argument("--summary", type=Path, default=None, help="default: videos/lemon-tart/lemon-tart-mix[-usable].json")
    parser.add_argument("--actions", type=Path, default=None, help="save the action log (.npz)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--clips", type=Path, default=None, help="with --usable --no-video: write one close-up video per usable ingredient into this directory")
    args = parser.parse_args()
    if args.replay is not None:
        result = replay(args.replay)
        print(json.dumps(result, indent=2))
        return 0 if result["success"] else 1
    stem = "lemon-tart-mix-usable" if args.usable else "lemon-tart-mix"
    args.out = args.out or REPO / "videos" / "lemon-tart" / f"{stem}.mp4"
    args.summary = args.summary or REPO / "videos" / "lemon-tart" / f"{stem}.json"
    summary = run(
        seed=args.seed,
        usable=args.usable,
        video=None if args.no_video else args.out,
        every=args.every,
        verbose=not args.quiet,
        actions_path=args.actions,
        clip_dir=args.clips,
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("steps", "success", "error", "checks", "stages")}, indent=2, ensure_ascii=False))
    return 0 if summary["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
