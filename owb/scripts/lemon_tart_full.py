"""Lemon tart: the full 21-milestone flow of docs/mobile-manipulation-tasks.md.

Runs in `LemonTart(flow="full")` and uses nothing but the robot's own 12-dim
actions. Builds on the earlier scripts: `MixChef` (pouring, cutting) and
`LockChef` (oven lock, knob order), and adds the overhead cabinets, partial
pours, stirring, tipping the bowl and the saucepan onto the tart pan, the oven
with a pan in it, and the dishwasher.

    python -m owb.scripts.lemon_tart_full --seed 1

The run is about 56000 control steps, far over the 20000-step pilot limit, so
the environment is created with a horizon of 80000.
"""
from __future__ import annotations

import numpy as np

from owb.scripts.lemon_tart_mix import MixChef, axis_rot
from owb.scripts.lemon_tart_oven_lock import LockChef
from owb.scripts.lemon_tart_reference import Chef, Failed, grip_R
from owb.tasks import lemon_tart_prep as prep


class Cabinet:
    """Geometry of one overhead cabinet door, read from the simulator."""

    def __init__(self, driver, name, hinge_joint=None, handle_geom=None):
        self.d = driver
        m = driver.sim.model
        self.name = name
        # a double cabinet is opened by its left-hand door
        single = f"{name}_doorhinge" in m.joint_names
        self.joint = hinge_joint or (f"{name}_doorhinge" if single else f"{name}_leftdoorhinge")
        self.handle = handle_geom or (f"{name}_door_handle_g1" if single else f"{name}_left_door_handle_g1")
        jid = m.joint_name2id(self.joint)
        self.hinge = np.array(driver.sim.data.xanchor[jid])
        lo, hi = m.jnt_range[jid]
        self.sign = -1.0 if lo < -0.1 else 1.0  # joint angle grows in this sense as the door opens
        self.limit = float(max(abs(lo), abs(hi)))
        h0 = np.array(driver.geom_pos(self.handle))
        self.handle_rel = h0 - self.hinge  # at the current angle
        self.handle_rel = axis_rot([0, 0, 1.0], -self.angle_raw()) @ self.handle_rel  # at angle 0
        body = m.body_name2id(f"{name}_main")
        self.centre = np.array(driver.sim.data.body_xpos[body])
        self.floor = float(driver.geom_pos(f"{name}_bottom")[2] + m.geom_size[m.geom_name2id(f"{name}_bottom")][2])

    def angle_raw(self):
        return self.d.joint(self.joint)

    def opening(self):
        """How far the door is open, rad, 0 = shut."""
        return self.sign * self.angle_raw()

    def point(self, opening, rel):
        """World position of a point fixed to the door (`rel` from the hinge at angle 0) at this opening."""
        return self.hinge + axis_rot([0, 0, 1.0], self.sign * opening) @ np.asarray(rel, float)

    def out(self, opening):
        """Outward normal of the door's front face."""
        return axis_rot([0, 0, 1.0], self.sign * opening) @ np.array([0.0, -1.0, 0.0])

    def edge_dir(self, opening):
        """From the hinge towards the door's free edge."""
        x = 1.0 if self.handle_rel[0] > 0 else -1.0
        return axis_rot([0, 0, 1.0], self.sign * opening) @ np.array([x, 0.0, 0.0])


class FullChef(MixChef, LockChef):
    # Where things stand while they are out. Three stretches of worktop:
    # left of the sink (knife, whisk), over the dishwasher (the three
    # containers), right of the stove (bowl, tart pan, butter). The saucepan
    # and the lemon stand on the stove top.
    FLOW_SPOTS = {
        "knife": (0.66, -0.60),
        "whisk": (0.75, -0.36),
        "flour": (1.78, -0.50),
        "sugar": (1.93, -0.50),
        "egg": (2.08, -0.50),
        "lemon": (3.30, -0.50),
        "bowl": (3.64, -0.45),
        "tart_pan": (3.84, -0.47),
        "butter": (4.10, -0.52),
    }
    # on the handle of the flow's larger saucepan, near its end, in the pan's
    # frame (measured from its collision mesh: the handle runs from y = -0.06
    # to -0.15 and its top is at z = 0.04)
    FLOW_POT_GRIP = np.array([0.0, -0.125, 0.042])

    def __init__(self, driver, usable=True):
        super().__init__(driver, usable=True)
        self.SPOTS = dict(self.SPOTS, **self.FLOW_SPOTS)
        self.POT_GRIP = self.FLOW_POT_GRIP
        self.recipe = None

    def arm_joints(self):
        d = self.d
        return np.array(d.sim.data.qpos[d.robot._ref_joint_pos_indexes], float)

    def unjam_wrist(self):
        """Back the wrist joints off their stops.

        The task-space controller has no say over which way round the wrist
        gets to an orientation. Now and then it winds joints 5 and 7 onto their
        stops (at 2.9 rad) with joint 6 fully bent, and then nothing it is asked
        for moves the arm. Turning the hand about its own axis is joint 7 alone,
        and turning it about the forearm is joint 5 alone, so those two
        rotations, the right way round, take the joints back off the stops."""
        d = self.d
        m = d.sim.model
        moved = False
        for _ in range(16):  # joint 7: about the hand's own axis
            q7 = self.arm_joints()[6]
            if abs(q7) < 1.6:
                break
            before = q7
            for sign in (-np.sign(q7), np.sign(q7)):
                d.goal_pos, d.goal_R = d.eef_pos(), d.eef_R() @ axis_rot([0.0, 0.0, 1.0], sign * 0.25)
                for _ in range(6):
                    d.step()
                if abs(self.arm_joints()[6]) < abs(before) - 0.05:
                    moved = True
                    break
            else:
                break
        try:
            wrist = np.array(d.sim.data.body_xpos[m.body_name2id("robot0_link6")])
            elbow = np.array(d.sim.data.body_xpos[m.body_name2id("robot0_link4")])
        except Exception:
            wrist = elbow = None
        for _ in range(16):  # joint 5: about the forearm
            q5 = self.arm_joints()[4]
            if abs(q5) < 1.6 or wrist is None:
                break
            before = q5
            wrist = np.array(d.sim.data.body_xpos[m.body_name2id("robot0_link6")])
            elbow = np.array(d.sim.data.body_xpos[m.body_name2id("robot0_link4")])
            axis = (wrist - elbow) / max(np.linalg.norm(wrist - elbow), 1e-6)
            for sign in (-np.sign(q5), np.sign(q5)):
                turn = axis_rot(axis, sign * 0.25)
                d.goal_pos, d.goal_R = wrist + turn @ (d.eef_pos() - wrist), turn @ d.eef_R()
                for _ in range(6):
                    d.step()
                if abs(self.arm_joints()[4]) < abs(before) - 0.05:
                    moved = True
                    break
            else:
                break
        d.hold_here()
        d.say(f"wrist backed off its stops: joints now {np.round(self.arm_joints(), 2)}")
        return moved

    def home(self, max_steps=90):
        """Rest pose over the base, checked. If the arm has folded up tight
        (elbow near its inner stop) the task-space controller cannot unfold it
        towards a pose close to the body; reaching forward first opens it out."""
        d = self.d
        Rb = d.base_R()
        want = d.base_pos() + Rb @ self.home_rel
        for attempt in range(3):
            try:
                self.unlock_elbow()
            except Failed:
                # no room to swing the forearm where it is: lift the hand, back
                # the base off a little, and try again from there
                d.say(f"elbow would not come off its stop (hand {np.round(Rb.T @ (d.eef_pos() - d.base_pos()), 2)} from the base); making room")
                d.arm_to(d.eef_pos() + np.array([0.0, 0.0, 0.20]), max_steps=60, tol=0.04, quiet=True)
                back = d.base_pos()[:2] - Rb[:2, 0] * 0.15
                d.base_goto([back[0], back[1]], d.base_yaw(), tol=0.04)
                want = d.base_pos() + Rb @ self.home_rel
                self.unjam_wrist()
                self.unlock_elbow()
            d.arm_to(want, Rb @ self.home_R, max_steps=max_steps + 40, tol=0.02, rot_tol=0.1, quiet=True)
            off = float(np.linalg.norm(d.eef_pos() - want))
            if off <= 0.06:
                return True
            d.say(f"arm is {off:.2f} m from its rest pose (elbow {self.elbow():.2f}), reaching up and forward to unfold it")
            sim = d.sim
            mm, dd = sim.model._model, sim.data._data
            touching = set()
            for i in range(dd.ncon):
                con = dd.contact[i]
                n1 = sim.model.body_id2name(mm.geom_bodyid[con.geom1]) or ""
                n2 = sim.model.body_id2name(mm.geom_bodyid[con.geom2]) or ""
                if n1.startswith(("robot0", "gripper0")) != n2.startswith(("robot0", "gripper0")):
                    touching.add((n1[-22:], n2[-22:]))
            d.say(f"  joints {np.round(sim.data.qpos[d.robot._ref_joint_pos_indexes], 2)}, hand {np.round(Rb.T @ (d.eef_pos() - d.base_pos()), 2)} from the base, touching {sorted(touching)[:4]}")
            self.unjam_wrist()
            up = d.eef_pos().copy()
            up[2] = max(up[2], want[2] - 0.05)
            d.arm_to(up, max_steps=80, tol=0.05, quiet=True)
            ahead = d.base_pos() + Rb @ np.array([0.60, 0.0, self.home_rel[2] + 0.05])
            d.arm_to(ahead, max_steps=120, tol=0.05, quiet=True)
            d.arm_to(ahead, Rb @ self.home_R, max_steps=120, tol=0.05, rot_tol=0.4, quiet=True)
        return False

    CAB_TORSO = 0.0  # a raised torso puts the handle too low relative to the arm: the wrist ends up bent to its limit
    CAB_OPEN = 1.42  # rad; the door has to be nearly square to the cabinet for the hand to pass beside it

    def cabinet(self, name):
        return Cabinet(self.d, name)

    def open_cabinet(self, name):
        """Pinch the handle bar, pull the door part of the way, then push it wide from behind."""
        d = self.d
        cab = self.cabinet(name)
        self.home()
        handle = cab.point(0.0, cab.handle_rel)
        self.drive(handle[0] + 0.02, -1.08)
        d.torso_to(self.CAB_TORSO)
        z = handle[2]

        def grip(opening):
            # The gripper is symmetric, so there are two ways to hold the bar.
            # This one keeps the wrist roll (joint 7) in the middle of its
            # range; the other leaves joints 5 to 7 on their stops.
            n = cab.out(opening)
            return grip_R(-n, -cab.edge_dir(opening))

        for attempt in range(3):
            cur = cab.opening()
            R = grip(cur)
            bar = cab.point(cur, cab.handle_rel)
            d.set_gripper(False, steps=6)
            d.arm_to(bar + cab.out(cur) * 0.10, R, max_steps=160, tol=0.012)
            d.arm_line(bar - cab.out(cur) * 0.008, R, speed=0.008, max_steps=50, tol=0.006)
            w = d.set_gripper(True)
            d.say(f"cabinet {name}: handle gripped, finger width {w:.3f}")
            best, since = cab.opening(), 0
            for _ in range(600):
                cur = cab.opening()
                if cur >= 0.75:
                    break
                if cur > best + 0.01:
                    best, since = cur, 0
                else:
                    since += 1
                    if since > 80:  # the door has stopped coming: the grip has slipped or the arm is at its limit
                        break
                # lead the door only a little: the grip is friction on a bar, and
                # a hard pull against the door's damping slides the fingers off
                th = min(cur + 0.12, 0.90)
                d.goal_pos = cab.point(th, cab.handle_rel) - cab.out(th) * 0.006
                d.goal_R = grip(th)
                d.step()
            d.hold_here()
            d.say(f"cabinet {name}: pulled to {np.degrees(cab.opening()):.0f} deg")
            if cab.opening() >= 0.40:
                break
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + cab.out(cab.opening()) * 0.10, speed=0.012, max_steps=40, tol=0.02, quiet=True)
            self.home()
            d.torso_to(self.CAB_TORSO)
        else:
            raise Failed(f"cabinet {name}: the door would not come open")
        d.set_gripper(False)
        cur = cab.opening()
        d.arm_line(d.eef_pos() + cab.out(cur) * 0.09, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        # start the push from the arm's rest pose: after the pull its joints
        # are left in a configuration that has little force sideways
        self.home()
        d.torso_to(self.CAB_TORSO)
        # behind the door: push its inner face the rest of the way. The hand
        # is turned on edge (fingers one above the other) so that it is narrow
        # enough to slip in past the door's free edge.
        d.set_gripper(True, steps=6)
        R = grip_R([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        r = np.linalg.norm(cab.handle_rel[:2]) - 0.10

        def inner(opening):
            p = cab.hinge + cab.edge_dir(opening) * r - cab.out(opening) * 0.06
            p[2] = z
            return p

        cur = cab.opening()
        tip = cab.hinge + cab.edge_dir(cur) * (np.linalg.norm(cab.handle_rel[:2]) + 0.055)
        beside = tip + cab.edge_dir(cur) * 0.10 - cab.out(cur) * 0.10
        beside[2] = z
        d.arm_to(beside, R, max_steps=160, tol=0.02)
        d.arm_line(inner(cur), R, speed=0.012, max_steps=60, tol=0.015, quiet=True)
        d.say(f"cabinet {name}: behind the door at {np.degrees(cab.opening()):.0f} deg")
        best, since = cab.opening(), 0
        lead, d.lead = d.lead, 0.08  # push a little harder than the default goal lead allows
        for _ in range(500):
            cur = cab.opening()
            if cur >= self.CAB_OPEN:
                break
            if cur > best + 0.005:
                best, since = cur, 0
            else:
                since += 1
                if since > 80:
                    break
            d.goal_pos = inner(min(cur + 0.25, self.CAB_OPEN + 0.1))
            d.step()
        d.lead = lead
        d.hold_here()
        cur = cab.opening()
        d.arm_line(d.eef_pos() - cab.out(cur) * 0.08 + np.array([0, -0.05, 0]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        d.say(f"cabinet {name}: open {np.degrees(cab.opening()):.0f} deg")
        ok = self.home()
        d.say(f"cabinet {name}: arm back at rest: {ok} (elbow {self.elbow():.2f})")
        if cab.opening() < self.CAB_OPEN - 0.12:
            raise Failed(f"cabinet {name} only opened {np.degrees(cab.opening()):.0f} deg")
        return cab

    def lower_torso(self, name=None):
        """Come down in steps, so that a container in the hand keeps its contents."""
        d = self.d
        for height in (0.15, 0.10, 0.05, 0.0):
            if d.torso() > height + 0.01:
                d.torso_to(height)
                d.wait(3)

    def take_from_cabinet(self, cab, name, spot, pitch_deg=12.0):
        """Reach into the open cabinet, bring `name` out and set it on the counter at `spot` (x, y)."""
        d = self.d
        p = d.obj_pos(name)
        # The door push leaves the arm stretched out to one side. Bring it back
        # to its rest pose before the base moves, and again after, so that the
        # reach into the cabinet starts from a known configuration.
        self.home()
        d.base_goto([p[0] + 0.02, -1.0], np.pi / 2)
        d.torso_to(self.CAB_TORSO)
        self.home()
        self.pick(name, pitch_deg, heading="long", back=0.14, lift=0.025)
        # straight out of the cabinet before anything else
        d.arm_line([d.eef_pos()[0], -0.62, d.eef_pos()[2]], speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.carry(fwd=0.42)
        if not self.held(name, 0.08):
            raise Failed(f"lost the {name} while taking it out of the cabinet")
        self.lower_torso()
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.15], speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.drive(spot[0], -1.15)
        z = self.COUNTER_Z - self.env.objects[name].bottom_offset[2] + 0.003
        self.place(name, [spot[0], spot[1], z])
        self.carry(z=1.15, fwd=0.40)

    def put_in_cabinet(self, cab, name, xy):
        """Pick `name` up from the counter and set it down inside the open cabinet at `xy`."""
        d = self.d
        p = d.obj_pos(name)
        self.drive(p[0], max(-1.15, p[1] - 0.60))
        self.pick(name, 30.0, heading="long")
        self.carry(fwd=0.42, z=1.18)
        self.drive(xy[0] + 0.02, -1.0)
        d.torso_to(self.CAB_TORSO)
        d.wait(3)
        z = cab.floor - self.env.objects[name].bottom_offset[2] + 0.006
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        tgt = np.array([xy[0], xy[1], z]) - self.grasp_off
        d.arm_to([tgt[0], -0.62, tgt[2] + 0.04], self.grasp_R, max_steps=160, tol=0.015)
        d.arm_line(tgt + np.array([0, 0, 0.03]), self.grasp_R, speed=0.012, max_steps=70, tol=0.012, quiet=True)
        d.arm_line(tgt + np.array([0, 0, 0.004]), self.grasp_R, speed=0.006, max_steps=30, tol=0.006, quiet=True)
        d.set_gripper(False)
        d.wait(3)
        d.arm_line([d.eef_pos()[0], -0.64, d.eef_pos()[2] + 0.02], self.grasp_R, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        d.say(f"{name} in the cabinet at {np.round(d.obj_pos(name), 3)}")
        self.carry(fwd=0.40)
        self.lower_torso()

    def close_cabinet(self, cab):
        """Push the door's outer face round until it is nearly shut, then press it home from the front."""
        d = self.d
        name = cab.name
        self.home()
        radius = float(np.linalg.norm(cab.handle_rel[:2]))
        cur = cab.opening()
        edge = cab.hinge + cab.edge_dir(cur) * radius
        # one stance for the whole push: far enough back to get the hand onto the
        # outer face of the open door, close enough to follow it all the way shut
        handle = cab.point(0.0, cab.handle_rel)
        side = float(np.sign(cab.handle_rel[0]))
        self.drive(float(cab.hinge[0] + 0.25 * side), -1.22)
        d.torso_to(self.CAB_TORSO)
        z = handle[2] - 0.02
        R = grip_R([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
        d.set_gripper(True, steps=6)

        def outer(opening, r=radius - 0.12, off=0.075):
            p = cab.hinge + cab.edge_dir(opening) * r + cab.out(opening) * off
            p[2] = z
            return p

        # come up in front of the door's free edge, on its outer side, then slide along the face
        cur = cab.opening()
        tip = cab.hinge + cab.edge_dir(cur) * (radius + 0.055)
        before = tip + cab.out(cur) * 0.07 + np.array([0.0, -0.11, 0.0])
        before[2] = z
        d.arm_to(before, R, max_steps=160, tol=0.02)
        d.arm_line(outer(cur), R, speed=0.012, max_steps=80, tol=0.015, quiet=True)
        for _ in range(500):
            cur = cab.opening()
            if cur < 0.01:
                break
            d.goal_pos = outer(max(cur - 0.30, -0.10), off=0.055)
            d.step()
        d.hold_here()
        d.say(f"cabinet {name}: pushed to {np.degrees(cab.opening()):.0f} deg")
        # the last few degrees: straight in, on the door's face beside the handle
        for _ in range(200):
            if cab.opening() < 0.01:
                break
            d.goal_pos = np.array([d.eef_pos()[0], d.eef_pos()[1] + 0.008, z])
            d.step()
        d.hold_here()
        d.arm_line(d.eef_pos() + np.array([0, -0.10, 0]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.say(f"cabinet {name}: closed to {np.degrees(cab.opening()):.1f} deg")
        self.carry(fwd=0.40)
        self.lower_torso()
        if cab.opening() > 0.03:
            raise Failed(f"cabinet {name} did not close ({np.degrees(cab.opening()):.0f} deg)")

    # ---------- the 21-milestone flow ----------
    def milestones(self):
        return self.env.evaluator_state()["milestones"]

    def recipe_from_drawer(self, drawer):
        """The card is in a drawer: open it, lift the card out to read it, put it back, close."""
        d = self.d
        self.home()
        self.open_drawer(drawer, pull=0.52)
        handle, _ = self.drawer_state(drawer)
        self.home()
        d.base_goto([handle[0], handle[1] - 0.20], np.pi / 2)
        start = d.obj_pos("recipe_card").copy()
        Ro = d.obj_R("recipe_card")
        # fingers across the card's thickness: the hand is turned along its width
        h = Ro[:2, 0] if Ro[1, 0] > 0 else -Ro[:2, 0]
        Chef.pick(self, "recipe_card", pitch_deg=90, heading=(h[0], h[1]), offset=(0.0, 0.0, 0.015), lift=0.05, back=0.10, hold_tol=0.08)
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.10], speed=0.015, max_steps=70, tol=0.02, quiet=True)
        text = self.env.read_recipe()
        d.say(f"recipe card in hand; it reads: {text!r}"[:230])
        if text is None:
            raise Failed("the recipe card could not be read")
        self.recipe = text
        d.wait(10)
        off = d.obj_pos("recipe_card") - d.eef_pos()
        d.arm_to([start[0] - off[0], start[1] - off[1], d.eef_pos()[2]], max_steps=80, tol=0.02, quiet=True)
        d.arm_line(start + np.array([0, 0, 0.006]) - off, speed=0.012, max_steps=80, tol=0.008, quiet=True)
        d.set_gripper(False)
        d.wait(3)
        d.arm_line(d.eef_pos() + np.array([0, -0.05, 0.30]), speed=0.015, max_steps=50, tol=0.03, quiet=True)
        self.home()
        self.close_drawer(drawer)
        if not self.milestones()["recipe_stowed"]:
            raise Failed("the recipe card is back but recipe_stowed did not latch")

    def stage_recipe(self):
        """Open the recipe card's cabinet, take the card out to read it, put it back, close the door."""
        d = self.d
        home = self.env.evaluator_state()["homes"]["recipe_card"]
        if not self.is_cabinet(home):
            return self.recipe_from_drawer(home)
        cab = self.open_cabinet(home)
        p = d.obj_pos("recipe_card")
        d.base_goto([p[0] + 0.02, -1.0], np.pi / 2)
        d.torso_to(self.CAB_TORSO)
        start = p.copy()
        self.pick("recipe_card", 12.0, heading=(0.0, 1.0), back=0.14, lift=0.025)
        d.arm_line([d.eef_pos()[0], -0.66, d.eef_pos()[2]], speed=0.012, max_steps=60, tol=0.02, quiet=True)
        text = self.env.read_recipe()
        d.say(f"recipe card in hand; it reads: {text!r}"[:230])
        if text is None:
            raise Failed("the recipe card could not be read")
        self.recipe = text
        d.wait(10)
        tgt = start + np.array([0, 0, 0.004]) - self.grasp_off
        d.arm_line(tgt + np.array([0, 0, 0.02]), self.grasp_R, speed=0.012, max_steps=70, tol=0.012, quiet=True)
        d.arm_line(tgt, self.grasp_R, speed=0.006, max_steps=30, tol=0.006, quiet=True)
        d.set_gripper(False)
        d.wait(3)
        d.arm_line([d.eef_pos()[0], -0.64, d.eef_pos()[2] + 0.02], self.grasp_R, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        self.close_cabinet(cab)
        if not self.milestones()["recipe_stowed"]:
            raise Failed("the recipe card is back but recipe_stowed did not latch")


    def homes(self):
        return self.env.evaluator_state()["homes"]

    def check_doors(self):
        """Nothing that is not part of the task may have been knocked open."""
        for door, angle in self.env._sense()["other_doors"].items():
            if angle > 0.05:
                raise Failed(f"the {door} door has been knocked open ({np.degrees(angle):.0f} deg)")

    def is_cabinet(self, home):
        return home.startswith("cab_")

    def take_tool(self, drawer, name, spot, offset, heading, hold_tol, side_x=None):
        """Like take_from_drawer, for a tool that is pinched off-centre."""
        d = self.d
        self.open_drawer(drawer, pull=0.52)
        handle, _ = self.drawer_state(drawer)
        self.home()
        d.base_goto([handle[0], handle[1] - 0.20], np.pi / 2)
        Ro = d.obj_R(name)
        off = Ro @ np.asarray(offset, float)
        if heading == "long":
            size = np.asarray(self.env.objects[name].size)
            axis = Ro[:, int(np.argmax(size[:2]))]
            heading = (axis[0], axis[1]) if axis[1] > 0 else (-axis[0], -axis[1])
        Chef.pick(self, name, pitch_deg=90, heading=heading, offset=tuple(off), lift=0.05, back=0.10, hold_tol=hold_tol)
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.10], speed=0.015, max_steps=70, tol=0.02, quiet=True)
        if d.obj_pos(name)[2] < 0.95:
            raise Failed(f"lost the {name} while lifting it out of the drawer")
        self.carry(fwd=0.40)
        side_x = handle[0] + 0.55 if side_x is None else side_x
        d.base_goto([side_x, d.base_pos()[1]], np.pi / 2, tol=0.04)
        d.base_goto([side_x, -0.92], np.pi / 2)
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        z = self.COUNTER_Z - self.env.objects[name].bottom_offset[2] + 0.003
        self.place(name, [spot[0], spot[1], z], retreat=(0, 0, 0.12))
        self.home()
        self.close_drawer(drawer)

    def stage_tools_left(self):
        """Knife and whisk out of their drawers, flour out of its cabinet or drawer."""
        homes = self.homes()
        self.taking = "knife"
        self.take_from_drawer(homes["knife"], "knife", self.SPOTS["knife"])
        self.taking = None
        if homes["whisk"] != "dishwasher":
            # From a drawer on the right it goes straight to where it will be
            # kept between stirs, on the stove; from one on the left, onto the
            # counter beside the knife.
            handle, _ = self.drawer_state(homes["whisk"])
            if handle[0] > 2.5:
                self.take_tool(homes["whisk"], "whisk", self.WHISK_REST, (0.0, -0.07, 0.0), "long", 0.12, side_x=self.WHISK_REST[0] + 0.28)
            else:
                self.take_tool(homes["whisk"], "whisk", self.SPOTS["whisk"], (0.0, -0.07, 0.0), "long", 0.12)

    def stage_flour_out(self):
        self.fetch("flour")

    def fetch(self, name):
        """Bring a container out of its home (cabinet or drawer) to its spot, and close the home."""
        home = self.homes()[name]
        if self.is_cabinet(home):
            cab = self.open_cabinet(home)
            self.take_from_cabinet(cab, name, self.SPOTS[name])
            self.close_cabinet(cab)
        else:
            self.taking = name
            self.take_from_drawer(home, name, self.SPOTS[name])
            self.taking = None

    def cup(self, name):
        """The cup of the bowl or saucepan: world centre (at the object's origin height), radius, rim and bottom heights."""
        geo = self.env.vessel_geometry(name)
        R = self.d.obj_R(name)
        centre = self.d.obj_pos(name) + R @ geo["centre"]
        return {"centre": centre, "radius": geo["radius"], "rim": centre[2] + geo["rim"], "bottom": centre[2] + geo["bottom"], "local": geo}

    def pick_pan_rim(self, toward_x=None, side=None):
        """Pinch the wall of the saucepan's cup from above, on one side.

        The handle is too thin to hold the pan by: it slips out when the pan is
        lifted. Held by the wall the pan hangs from the fingers, like the bowl.
        `toward_x` picks the side whose world x is nearer that value.
        """
        d = self.d
        Ro = d.obj_R("saucepan")
        best = None
        for sign in (1.0, -1.0):
            geo = self.env.vessel_geometry("saucepan")
            off = Ro @ (geo["centre"] + np.array([sign * (geo["radius"] - 0.004), 0.0, geo["rim"] - 0.014]))
            x = d.obj_pos("saucepan")[0] + off[0]
            score = -abs(x - (d.base_pos()[0] if toward_x is None else toward_x))
            if side == "left":  # smaller x
                score = -(d.obj_pos("saucepan")[0] + off[0])
            elif side == "right":
                score = d.obj_pos("saucepan")[0] + off[0]
            elif side == "near":  # the side towards the robot
                score = -(d.obj_pos("saucepan")[1] + off[1])
            elif side == "far":
                score = d.obj_pos("saucepan")[1] + off[1]
            elif side is not None:
                score = 1.0 if sign == side else 0.0
            if best is None or score > best[0]:
                best = (score, off)
        # fingers across the wall: the hand is turned along the pan's handle axis
        h = Ro[:2, 1] if Ro[1, 1] > 0 else -Ro[:2, 1]
        Chef.pick(self, "saucepan", pitch_deg=90, heading=(h[0], h[1]), offset=tuple(best[1]), lift=0.05, back=0.10, hold_tol=0.22)

    def stage_saucepan(self):
        """Saucepan from its drawer to the stove top."""
        d = self.d
        drawer = self.homes()["saucepan"]
        if drawer == "dishwasher":
            return
        self.open_drawer(drawer, pull=0.52)
        handle, _ = self.drawer_state(drawer)
        self.home()
        d.base_goto([handle[0], handle[1] - 0.20], np.pi / 2)
        self.pick_pan_rim(toward_x=handle[0])
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26], speed=0.015, max_steps=110, tol=0.02, quiet=True)
        if d.obj_pos("saucepan")[2] < 0.95:
            raise Failed("lost the saucepan while lifting it out of the drawer")
        self.carry(fwd=0.40)
        self.grasp_off = d.obj_pos("saucepan") - d.eef_pos()
        self.drive(self.STOVE_SPOT[0] - self.grasp_off[0], -0.98)
        self.grasp_off = d.obj_pos("saucepan") - d.eef_pos()
        z = 0.919 - self.env.objects["saucepan"].bottom_offset[2] + 0.004
        self.place("saucepan", [self.STOVE_SPOT[0], self.STOVE_SPOT[1], z], above=0.16, retreat=(0, 0, 0.12))
        d.wait(10)
        if d.obj_pos("saucepan")[2] < 0.93 or d.obj_R("saucepan")[2, 2] < 0.98:
            raise Failed(f"the saucepan is not upright on the stove (up {d.obj_R('saucepan')[2, 2]:.2f})")
        d.say(f"saucepan on the stove at {np.round(d.obj_pos('saucepan'), 3)}, handle along {np.round(-d.obj_R('saucepan')[:2, 1], 2)}")
        self.home()
        self.close_drawer(drawer)

    def stage_dishwasher_tools(self):
        """Bowl and tart pan (whatever tools start in the dishwasher) out to the right-hand counter."""
        d = self.d
        homes = self.homes()
        self.open_dishwasher()
        # hook the rack's front wall on the free stretch left of the propped tart pan
        pan = d.obj_pos("tart_pan")
        self.pull_rack(hook_x=max(pan[0] - 0.5 * float(self.env.objects["tart_pan"].size[0]) - 0.125, 1.925))
        # the tart pan first: propped at the front, it is in the way of the hand that takes the bowl
        if homes["tart_pan"] == "dishwasher":
            self.home()
            d.base_goto([d.obj_pos("tart_pan")[0], -1.25], np.pi / 2)
            self.pick_rim("tart_pan", self.rim_half("tart_pan"))
            d.arm_line(d.eef_pos() + np.array([0, -0.05, 0.25]), speed=0.012, max_steps=60, tol=0.02, quiet=True)
            self.carry(fwd=0.42, z=1.25)
            spot = self.SPOTS["tart_pan"]
            self.drive(spot[0], -1.15)
            self.set_down("tart_pan", spot, self.COUNTER_Z)
            d.wait(6)
            if d.obj_pos("tart_pan")[2] < 0.92 or d.obj_R("tart_pan")[2, 2] < 0.98:
                raise Failed(f"the tart pan is not flat on the counter (up {d.obj_R('tart_pan')[2, 2]:.2f})")
        if homes["bowl"] == "dishwasher":
            # by its wall, the hand coming in from the front under the counter's edge
            self.grab_tool("bowl")
            # out from under the counter's edge before going up
            d.arm_line([d.eef_pos()[0], -0.95, d.eef_pos()[2] + 0.03], speed=0.012, max_steps=60, tol=0.02, quiet=True)
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26], speed=0.015, max_steps=90, tol=0.02, quiet=True)
            if d.obj_pos("bowl")[2] < 0.95:
                raise Failed("lost the bowl while lifting it off the rack")
            self.carry(fwd=0.40)
            self.grasp_off = d.obj_pos("bowl") - d.eef_pos()
            spot = self.SPOTS["bowl"]
            self.drive(spot[0] - self.grasp_off[0], -0.98)
            self.grasp_off = d.obj_pos("bowl") - d.eef_pos()
            z = self.COUNTER_Z - self.env.objects["bowl"].bottom_offset[2] + 0.004
            self.place("bowl", [spot[0], spot[1], z], above=0.14, retreat=(0, 0, 0.12))
            d.wait(10)
            if d.obj_pos("bowl")[2] < 0.93 or d.obj_R("bowl")[2, 2] < 0.98:
                raise Failed(f"the bowl is not upright on the counter (up {d.obj_R('bowl')[2, 2]:.2f})")
        self.home()
        self.push_rack_in()
        self.close_dishwasher()
        self.home()

    def stage_sugar_out(self):
        self.fetch("sugar")

    def stage_fridge(self):
        """Lemon, butter and egg cup out of the fridge; with the door shut, everything is out."""
        d = self.d
        self.open_fridge()
        self.carry(z=1.15)
        # front of the shelf first: the hand is 20 cm wide and does not fit past
        # something standing in front of what it is reaching for
        for name in sorted(("lemon", "butter", "egg"), key=lambda n: d.obj_pos(n)[1]):
            self.fridge_take(name)
        self.home()
        self.carry(z=1.15, fwd=0.40)
        if not self.close_fridge():
            raise Failed(f"the fridge door is still {np.degrees(d.joint(self.FRIDGE_HINGE)):.0f} deg open")
        self.home()
        done = self.milestones()
        if not (done["ingredients_out"] and done["tools_out"]):
            raise Failed(f"everything is out but the milestones did not latch: {self.env._sense()['open']}")


    KNIFE_REST = (3.56, -0.62)  # in front of the bowl, blade along +x

    def stage_flow_cut(self):
        """Cut the butter (on the counter) and the lemon (on the stove top) in half."""
        self.stage_cut()
        done = self.milestones()
        if not (done["butter_cut"] and done["lemon_cut"]):
            raise Failed(f"cut but the milestones did not latch: {self.env.prep_state()}")


    # ---------- using the ingredients ----------
    def share_in(self, name, vessel):
        """Share of `name`'s grains that is inside the vessel's cup right now."""
        points = self.env.grain_positions()[name]
        return float(self.env._in_vessel(points, vessel).mean())

    def share_kept(self, name):
        return float(self.env._sense()["grains"][name]["kept"])

    def pour_part(self, name, vessel, share, back):
        """Tip the container over `vessel` until `share` of its grains (of the
        whole container) has gone in, then right it and take it back to `back`.

        The wrist rolls a few degrees at a time and stops as soon as enough is
        in, so that some is left in the container."""
        d = self.d
        p = d.obj_pos(name)
        self.home()
        self.drive(p[0], max(-1.15, p[1] - 0.60))
        Ro = d.obj_R(name)
        heading = max((s * Ro[:2, i] for i in (0, 1) for s in (1.0, -1.0)), key=lambda v: v[1])
        steep = name == "egg"
        R0 = self.pick(name, pitch_deg=45 if steep else 30, heading=tuple(heading))
        self.carry(fwd=0.42, z=1.18)
        cup = self.cup(vessel)
        self.drive(cup["centre"][0], self.STANCE_Y)
        if not self.held(name, 0.08):
            raise Failed(f"dropped the {name} on the way to the {vessel}")
        cup = self.cup(vessel)
        level = [axis_rot(R0[:, 0], -np.deg2rad(20.0) * k / 4) @ R0 for k in range(1, 5)] if steep else []
        Rb = level[-1] if steep else R0
        approach = Rb[:, 2]
        side = -1.0
        size = np.asarray(self.env.objects[name].size, float)
        off0 = d.obj_pos(name) - d.eef_pos()

        def pose(roll):
            """Hand pose with the container rolled by `roll`, its pouring lip over the middle of the cup."""
            Rk = axis_rot(approach, side * roll) @ Rb
            turn = Rk @ R0.T
            up = turn @ np.array([0.0, 0.0, 1.0])
            lean = np.array([up[0], up[1], 0.0])
            lean = lean / max(np.linalg.norm(lean), 1e-6)
            lip = up * 0.5 * size[2] + lean * 0.5 * size[0]  # from the container's centre to the low edge of its mouth
            centre = np.array([cup["centre"][0], cup["centre"][1], cup["rim"] + 0.115]) - np.array([lip[0], lip[1], 0.0])
            return centre - turn @ off0, Rk

        start, _ = pose(np.deg2rad(60.0))
        d.arm_to(start + (pose(0.0)[0] - start) * np.array([0, 0, 1.0]), R0, max_steps=150, tol=0.015)
        for Rk in level:
            d.arm_to(d.eef_pos(), Rk, max_steps=30, tol=0.02, rot_tol=0.12, quiet=True)
        before = self.share_in(name, vessel)
        roll, top = 0.0, np.deg2rad(150.0)
        # Nothing comes out until the container is past level; then the grains
        # start to slide, slowly at first. From 95 degrees on, go a degree at a
        # time and watch, so that the roll can be reversed while most of the
        # grains are still inside.
        slow = np.deg2rad(95.0)

        def poured():
            # what has left the container, whether or not it has landed yet
            return 1.0 - self.share_kept(name) - gone

        gone = 1.0 - self.share_kept(name)
        while roll < top and poured() < share:
            if roll < slow:
                roll = min(roll + np.deg2rad(8.0), slow)
                pk, Rk = pose(roll)
                d.arm_to(pk, Rk, max_steps=14, tol=0.012, rot_tol=0.08, quiet=True)
            else:
                roll += np.deg2rad(1.0)
                d.goal_pos, d.goal_R = pose(roll)
                for _ in range(5):
                    d.step()
                    if poured() >= share:
                        break
        reached = roll
        back_to = max(reached - np.deg2rad(35.0), 0.0)  # past level again at once: what is still inside stays
        d.goal_pos, d.goal_R = pose(back_to)
        for _ in range(12):
            d.step()
        for back_roll in (0.66 * back_to, 0.33 * back_to, 0.0):
            pk, Rk = pose(back_roll)
            d.arm_to(pk, Rk, max_steps=25, tol=0.02, rot_tol=0.15, quiet=True)
        for Rk in reversed([R0] + level[:-1]):
            d.arm_to(d.eef_pos(), Rk, max_steps=30, tol=0.02, rot_tol=0.12, quiet=True)
        d.wait(15)
        got = self.share_in(name, vessel) - before
        d.say(f"{name}: tipped to {np.degrees(reached):.0f} deg; {100 * got:.0f}% went into the {vessel}, {100 * self.share_kept(name):.0f}% is still in the container")
        if not self.held(name, 0.08):
            raise Failed(f"the {name} slipped out while pouring")
        if got < share:
            raise Failed(f"only {100 * got:.0f}% of the {name} went into the {vessel}")
        self.grasp_R = R0
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        self.carry(fwd=0.42, z=1.18)
        self.drive(back[0], -1.15)
        z = self.COUNTER_Z - self.env.objects[name].bottom_offset[2] + 0.003
        self.place(name, [back[0], back[1], z])
        self.carry(z=1.15, fwd=0.40)

    def half_centre(self, name, which):
        """World centre of half `which` (0: the object itself, 1: the other half) of a cut ingredient."""
        (pa, ra), (pb, rb) = self.env.prep.half_poses(name)
        if which == 0:
            return pa - ra @ prep.HALF_CENTRE[name], ra
        return pb + rb @ prep.HALF_CENTRE[name], rb

    def half_into(self, name, which, vessel, aside=(0.0, 0.0), turn=-1.0):
        """Pick up one half of a cut ingredient from above and let it go over the vessel, `aside` (x, y) from its middle."""
        d = self.d
        c, Rh = self.half_centre(name, which)
        # half a metre back from it: nearer than that the turned wrist cannot get down to the counter
        stand = lambda p: min(self.STANCE_Y, p[1] - 0.53)
        self.home()  # arm in before the base moves: left stretched out it runs into things on the way
        self.drive(c[0], stand(c))
        for attempt in range(3):
            c, Rh = self.half_centre(name, which)
            if abs(c[0] - d.base_pos()[0]) > 0.08:  # it has been nudged since the stance was chosen
                self.carry(fwd=0.40)
                self.drive(c[0], stand(c))
                c, Rh = self.half_centre(name, which)
            d.say(f"half {which} of the {name} is at {np.round(c, 3)}, its long axis along {np.round(Rh[:, 1], 2)}")
            if name == "lemon":
                # Across its width a lemon half tapers, and a pinch there works
                # its way to the narrow end and out. Take it lengthways instead:
                # one finger on the flat cut face, the other on the tip.
                axis = Rh[:, 1] * (1.0 if which == 1 else -1.0)  # from the cut face to the tip
                if abs(axis[2]) > 0.7:
                    # it has ended up standing on its cut face (or its tip): take it across the middle
                    side = Rh[:, 0]
                    finger, width = np.array([side[0], side[1], 0.0]) / np.linalg.norm(side[:2]), 2 * prep.LEMON[0]
                    d.say(f"half {which} of the lemon is standing on end; taking it across")
                else:
                    flat = np.array([axis[0], axis[1], 0.0])
                    flat = flat / np.linalg.norm(flat)
                    c = c + flat * (0.5 * prep.LEMON[1] - prep.HALF_CENTRE["lemon"][1])
                    finger, width = flat, prep.LEMON[1]
            else:
                h = Rh[:2, 1] if abs(Rh[2, 1]) < 0.8 else Rh[:2, 0]
                h = h / np.linalg.norm(h)
                finger, width = np.cross([0.0, 0.0, 1.0], [h[0], h[1], 0.0]), 2 * prep.BUTTER[0]
            if finger[0] > 0:
                finger = -finger  # the same wrist roll as every other top-down grasp
            R = grip_R([0.0, 0.0, -1.0], finger)
            z0 = c[2]
            d.set_gripper(False, steps=6)
            d.arm_to(c + np.array([0, 0, 0.10]), R, max_steps=150, tol=0.015)
            d.arm_line(c + np.array([0, 0, 0.004]), R, speed=0.008, max_steps=50, tol=0.006)
            w = d.set_gripper(True)
            # a lemon half is seldom dead level, and the tip is then met a little
            # off its axis, where the half is shorter: allow for that
            if w > width - (0.016 if name == "lemon" else 0.008):
                break
            d.say(f"half of the {name} gripped askew (fingers {1000 * w:.0f} mm apart, expected {1000 * width:.0f}), letting go")
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
            d.wait(10)
        else:
            raise Failed(f"could not get a square grip on half of the {name}")
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.20]), R, speed=0.010, max_steps=60, tol=0.015)
        c2, _ = self.half_centre(name, which)
        if c2[2] < z0 + 0.10:
            raise Failed(f"could not lift half of the {name}")
        off = c2 - d.eef_pos()
        d.say(f"half {which} of the {name} in hand: fingers {1000 * d.finger_width():.0f} mm apart, it hangs {np.round(off, 3)} from the hand")

        def in_hand(where):
            now = self.half_centre(name, which)[0] - d.eef_pos()
            if np.linalg.norm(now - off) > 0.04:
                raise Failed(f"half of the {name} left the hand {where}: fingers {1000 * d.finger_width():.0f} mm, it is at {np.round(self.half_centre(name, which)[0], 3)}")

        if vessel == "fridge" and abs(finger[1]) > 0.5:
            # For the shelf the hand has to lean forward, and that only works
            # with the fingers side by side (left and right of the half): with
            # one finger in front of the other, the half stays lying on the
            # lower one. Turn it a quarter turn, set it down and take it again.
            if turn == 0.0:
                raise Failed(f"could not turn the {name} half to lie across")
            p0 = d.eef_pos().copy()
            for k in range(1, 4):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], turn * np.deg2rad(30.0 * k)) @ R, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
            Rq = d.goal_R.copy()
            d.arm_line([p0[0], p0[1], z0 + 0.006], Rq, speed=0.010, max_steps=60, tol=0.008, quiet=True)
            d.set_gripper(False)
            d.wait(6)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.12]), Rq, speed=0.012, max_steps=40, tol=0.02, quiet=True)
            d.wait(10)
            d.say(f"{name} half {which} turned: its long axis now along {np.round(self.half_centre(name, which)[1][:, 1], 2)}")
            return self.half_into(name, which, vessel, aside, turn=1.0 if turn < 0 else 0.0)
        self.carry(fwd=0.42)
        in_hand("while drawing the arm in")
        if vessel == "fridge":
            # Onto the shelf. Held from straight above, the hand does not fit
            # under the shelf over it and the half is left on the very edge,
            # where the door sweeps it off. So lean the hand forward first and
            # go in at a slant.
            slot = np.array([4.56, -0.57, self.SHELF_Z + 0.047])
            self.drive(min(4.48, slot[0] - 0.02), -1.12)
            in_hand("during the drive")
            p0 = d.eef_pos().copy()
            lean = np.deg2rad(55.0)
            for k in range(1, 6):
                d.arm_to(p0, axis_rot([1.0, 0.0, 0.0], lean * k / 5) @ R, max_steps=30, tol=0.03, rot_tol=0.08, quiet=True)
            Rl = d.goal_R.copy()
            d.wait(5)
            off = self.half_centre(name, which)[0] - d.eef_pos()
            d.arm_to(slot - off + np.array([0, -0.24, 0.03]), Rl, max_steps=150, tol=0.02)
            d.arm_line(slot - off + np.array([0, 0, 0.02]), Rl, speed=0.010, max_steps=70, tol=0.015)
            d.say(f"{name} half {which} held at {np.round(self.half_centre(name, which)[0], 3)} over the shelf slot {np.round(slot, 3)}")
            d.arm_line(slot - off, Rl, speed=0.006, max_steps=30, tol=0.008, quiet=True)
            d.set_gripper(False)
            d.wait(8)
            d.arm_line(d.eef_pos() + np.array([0, -0.26, 0.03]), Rl, speed=0.012, max_steps=50, tol=0.02, quiet=True)
            d.wait(10)
            at = self.half_centre(name, which)[0]
            d.say(f"{name} half {which} on the fridge shelf at {np.round(at, 3)}")
            if at[1] < -0.68 or at[2] < self.SHELF_Z:
                raise Failed(f"the {name} half is not properly on the shelf: {np.round(at, 3)}")
            for k in range(4, -1, -1):
                d.arm_to(d.eef_pos(), axis_rot([1.0, 0.0, 0.0], lean * k / 5) @ R, max_steps=30, tol=0.03, rot_tol=0.08, quiet=True)
            return
        cup = self.cup(vessel)
        self.drive(cup["centre"][0], self.STANCE_Y)
        in_hand("during the drive")
        cup = self.cup(vessel)
        over = np.array([cup["centre"][0] + aside[0], cup["centre"][1] + aside[1], cup["rim"] + 0.07]) - off
        d.arm_to(over + np.array([0, 0, 0.05]), R, max_steps=150, tol=0.015)
        d.arm_line(over, R, speed=0.008, max_steps=40, tol=0.01, quiet=True)
        d.set_gripper(False)
        d.wait(15)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.12]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        where = self.env._sense()["halves"][name][which]
        d.say(f"{name} half {which} is in: {where}")
        if where != vessel:
            raise Failed(f"half of the {name} did not land in the {vessel}")

    def whisk_head(self):
        """World direction from the whisk's handle to its head."""
        return self.d.obj_R("whisk")[:, 1]

    def stir(self, vessel, rest):
        """Fetch the whisk, stand it head down in the vessel, stir, and lay it down at `rest`."""
        d = self.d
        Ro = d.obj_R("whisk")
        grip = d.obj_pos("whisk") + Ro @ np.array([0.0, -0.07, 0.0])
        self.home()
        d.base_goto([grip[0] + (0.28 if grip[0] < 1.0 else 0.0), min(self.STANCE_Y, grip[1] - 0.50)], np.pi / 2)
        Ro = d.obj_R("whisk")
        axis = Ro[:2, 1] if Ro[1, 1] > 0 else -Ro[:2, 1]
        off = Ro @ np.array([0.0, -0.07, 0.0])
        Chef.pick(self, "whisk", pitch_deg=90, heading=(axis[0], axis[1]), offset=tuple(off), lift=0.12, back=0.10, hold_tol=0.12)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.16], speed=0.015, max_steps=40, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        cup = self.cup(vessel)
        self.drive(cup["centre"][0], min(self.STANCE_Y, cup["centre"][1] - 0.44))
        cup = self.cup(vessel)
        # The whisk is held level by its handle. To stand it head down the wrist
        # has to be levelled with the head pointing back at the robot (the hand
        # then points away from it, which the arm can do; the other way it cannot).
        if self.whisk_head()[1] > 0:
            R0, p0 = d.goal_R.copy(), d.eef_pos().copy()
            for k in range(1, 7):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], -np.deg2rad(30.0 * k)) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
        R0 = d.goal_R.copy()
        finger = R0[:, 0]
        head = self.whisk_head()
        sign = 1.0 if (axis_rot(finger, np.pi / 2) @ head)[2] < (axis_rot(finger, -np.pi / 2) @ head)[2] else -1.0
        over = np.array([cup["centre"][0] + 0.25 * cup["radius"], cup["centre"][1], cup["rim"] + 0.27])
        d.arm_to(over, R0, max_steps=150, tol=0.02)
        for k in range(1, 7):
            d.arm_to(over, axis_rot(finger, sign * np.deg2rad(15.0 * k)) @ R0, max_steps=30, tol=0.02, rot_tol=0.08, quiet=True)
        Rv = d.goal_R.copy()
        d.wait(6)
        # the whisk never hangs dead plumb: bring its tip, not the hand, over the middle of the cup
        tip = d.obj_pos("whisk") + self.whisk_head() * 0.13
        over = over + np.array([cup["centre"][0] - tip[0], cup["centre"][1] - tip[1], 0.0])
        d.arm_to(over, Rv, max_steps=60, tol=0.01, quiet=True)
        d.say(f"whisk upright over the {vessel}: head pointing {np.round(self.whisk_head(), 2)}")
        pair = frozenset(("whisk", vessel))
        touched = False
        for k in range(1, 70):  # down into the cup
            touched = vessel in self.env._sense()["stirring"] and pair in self.env._sense()["touching"]
            tip = d.obj_pos("whisk") + self.whisk_head() * 0.13
            if touched or tip[2] < cup["bottom"] + 0.02:
                break
            d.goal_pos, d.goal_R = over - np.array([0.0, 0.0, 0.004 * k]), Rv
            d.step()
        low = d.eef_pos().copy()
        for k in range(60):  # round and round
            a = 2 * np.pi * k / 20
            d.goal_pos, d.goal_R = low + 0.022 * np.array([np.cos(a) - 1.0, np.sin(a), 0.0]), Rv
            d.step()
            touched = touched or vessel in self.env._sense()["stirring"]
        for k in range(1, 20):  # still not touching: across to the wall
            if touched:
                break
            d.goal_pos = d.eef_pos() + np.array([0.006, 0.0, 0.0])
            d.step()
            touched = vessel in self.env._sense()["stirring"]
        d.hold_here()
        d.say(f"whisk stirred in the {vessel}: upright with its head in the cup {touched}")
        d.arm_line(over, Rv, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        for k in range(5, -1, -1):  # level again
            d.arm_to(over, axis_rot(finger, sign * np.deg2rad(15.0 * k)) @ R0, max_steps=30, tol=0.02, rot_tol=0.08, quiet=True)
        if not touched:
            raise Failed(f"the whisk did not reach the {vessel}")
        self.carry(fwd=0.40)
        self.grasp_off = d.obj_pos("whisk") - d.eef_pos()
        self.grasp_R = d.goal_R.copy()
        self.drive(rest[0] - self.grasp_off[0], self.STANCE_Y)
        self.grasp_off = d.obj_pos("whisk") - d.eef_pos()
        z = 0.92 - self.env.objects["whisk"].bottom_offset[2] + 0.004
        self.place("whisk", [rest[0], rest[1], z], retreat=(0, 0, 0.12))
        self.home()

    WHISK_REST = (2.84, -0.42)  # on the stove top, left of the saucepan
    # on the stove, forward of the microwave above it: under its door handle
    # the wrist catches the handle and pulls the door open
    STOVE_SPOT = (3.02, -0.54)

    def stage_crust_mix(self):
        """Flour and sugar into the bowl, one half of the butter, a stir with the whisk."""
        self.pour_part("flour", "bowl", 0.40, self.SPOTS["flour"])
        self.pour_part("sugar", "bowl", 0.33, self.SPOTS["sugar"])
        self.half_into("butter", 1, "bowl")
        self.stir("bowl", self.WHISK_REST)
        if not self.milestones()["crust_mixed"]:
            st = self.env._sense()
            raise Failed(f"crust_mixed did not latch: {st['grains']} {st['halves']} {sorted(st['on_counter'])}")


    # how far beyond the hand the lump lands when the vessel is tipped (measured)
    TIP_REACH = {"bowl": 0.16, "saucepan": 0.06}

    def tip_onto(self, vessel, target, back=(0.0, 0.0)):
        """Tip `vessel` (bowl or saucepan) over towards `target` until they touch, then set it upright again.

        The vessel is pinched by its wall on the side away from the target and
        lifted: it swings down from the fingers and what is in it slides out
        over the low side."""
        d = self.d
        cup = self.cup(vessel)
        v = d.obj_pos(target)[:2] - cup["centre"][:2]
        gap = float(np.linalg.norm(v))
        v = v / gap
        grasp = cup["centre"] - np.array([v[0], v[1], 0.0]) * (cup["radius"] - 0.004)
        grasp[2] = cup["rim"] - 0.014
        self.drive(grasp[0], self.STANCE_Y)
        cup = self.cup(vessel)
        grasp = cup["centre"] - np.array([v[0], v[1], 0.0]) * (cup["radius"] - 0.004)
        grasp[2] = cup["rim"] - 0.014
        h = np.array([-v[1], v[0]])
        if h[1] < 0:
            h = -h
        start = d.obj_pos(vessel).copy()
        Chef.pick(self, vessel, pitch_deg=90, heading=(h[0], h[1]), offset=tuple(grasp - d.obj_pos(vessel)), lift=0.01, back=0.10, hold_tol=0.25)
        R = self.grasp_R
        pair = frozenset((vessel, target))
        # up, and over the target: the gripped rim just past its middle, since
        # the vessel ends up hanging a little behind the hand
        # (the saucepan stands under the microwave: no higher than it has to go)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.26 if vessel == "bowl" else 0.21]), R, speed=0.010, max_steps=70, tol=0.015, quiet=True)
        tgt = d.obj_pos(target)
        # hold it short of the middle by as much as the lump travels on its way out
        reach = self.TIP_REACH[vessel]
        over = np.array([tgt[0] - v[0] * reach, tgt[1] - v[1] * reach, d.eef_pos()[2]])
        home_x = d.base_pos()[0]
        far = abs(over[0] - d.base_pos()[0]) > 0.30
        if far:  # the target is not within arm's reach: take the vessel there
            self.carry(fwd=0.42)
            self.drive(over[0], self.STANCE_Y)
            over[2] = d.eef_pos()[2]
        d.arm_line(over, R, speed=0.010, max_steps=80, tol=0.015, quiet=True)
        # turn the wrist so that the far side of the vessel goes down and its mouth faces the target
        # (this way round the vessel swings under the hand, back towards where
        # it came from; turned the other way it works itself out of the grip)
        axis = np.array([-v[1], v[0], 0.0])
        tilt = 0.0
        for k in range(1, 23):
            tilt = np.deg2rad(5.0 * k)
            d.arm_to(over, axis_rot(axis, tilt) @ R, max_steps=10, tol=0.02, rot_tol=0.06, quiet=True)
        d.wait(20)
        up = d.obj_R(vessel)[2, 2]
        d.say(f"{vessel} turned over the {target}: wrist {np.degrees(tilt):.0f} deg, vessel up-axis {up:.2f}")
        # down until the two touch
        Rt = d.goal_R.copy()
        top = d.eef_pos().copy()
        touched = False
        for k in range(1, 130):
            touched = pair in self.env._sense()["touching"]
            if touched:
                break
            d.goal_pos, d.goal_R = top - np.array([0.0, 0.0, 0.004 * k]), Rt
            d.step()
        d.hold_here()
        d.wait(12)
        touched = touched or pair in self.env._sense()["touching"]
        landed = {
            n: int((np.linalg.norm((pts - d.obj_pos(target))[:, :2], axis=1) < 0.5 * float(self.env.objects[target].size[0])).sum())
            for n, pts in self.env.grain_positions().items()
        }
        out = np.concatenate([pts[~self.env._in_vessel(pts, vessel) & (pts[:, 2] < 1.0) & (np.linalg.norm((pts - tgt)[:, :2], axis=1) < 0.4)] for pts in self.env.grain_positions().values()])
        where = np.round(out[:, :2].mean(0) - tgt[:2], 3) if len(out) else None
        lumps = {n: np.round(d.sim.data.body_xpos[d.sim.model.body_name2id(n)] - tgt, 3) for n in ("dough", "curd")}
        d.say(f"{vessel} lowered onto the {target}: touching {touched}; lumps lie at {lumps} from the {target}'s centre; hand was {np.round(over[:2] - tgt[:2], 3)} from it")
        d.arm_line(over, Rt, speed=0.010, max_steps=60, tol=0.02, quiet=True)
        for k in range(21, -1, -1):
            d.arm_to(over, axis_rot(axis, np.deg2rad(5.0 * k)) @ R, max_steps=10, tol=0.02, rot_tol=0.06, quiet=True)
        # back to where it stood (or `back` (x, y) from there, out of the way of what comes next)
        start = start + np.array([back[0], back[1], 0.0])
        if far:
            self.carry(fwd=0.42)
            self.drive(home_x + back[0], self.STANCE_Y)
        elif abs(back[0]) > 0.05:
            self.carry(fwd=0.42)
            self.drive(d.base_pos()[0] + back[0], self.STANCE_Y)
        self.grasp_off = d.obj_pos(vessel) - d.eef_pos()
        self.place(vessel, start + np.array([0, 0, 0.004]), above=0.14, retreat=(0, 0, 0.12))
        d.wait(10)
        return d.obj_R(vessel)[2, 2] > 0.95

    def stage_crust_in_pan(self):
        # the bowl goes back further left: where it stood it is in the way of the saucepan later
        upright = self.tip_onto("bowl", "tart_pan", back=(-0.14, 0.0))
        self.home()
        if not self.milestones()["crust_in_pan"]:
            where = np.round(self.d.sim.data.body_xpos[self.d.sim.model.body_name2id("dough")] - self.d.obj_pos("tart_pan"), 3)
            raise Failed(f"the dough is not in the tart pan: it lies {where} from the pan's centre")
        self.d.say(f"bowl back upright: {upright}; the dough is in the tart pan")

    # ---------- the toaster oven ----------
    PAN_ON_TRAY_X = 2.385

    def pick_pan(self):
        """Pinch the tart pan's wall from above, on the side towards the robot."""
        d = self.d
        r = 0.5 * float(self.env.objects["tart_pan"].size[0])
        off = np.array([0.0, -(r - 0.0035), 0.004])
        Chef.pick(self, "tart_pan", pitch_deg=90, heading=(1.0, 0.0), offset=tuple(off), lift=0.04, back=0.10, hold_tol=0.2)

    def open_oven_unlocked(self):
        """Press the button, then open the door all the way."""
        self.press_button()
        if self.pull_handle() < 1.0 or not self.press_flat():
            raise Failed("the oven door did not open after unlocking")

    def tray(self, out):
        """Slide the oven tray all the way out or in, trying again if the fingertips slip."""
        for attempt in range(3):
            self.slide_oven_tray(out)
            _, cur, top = self.oven_tray()
            if (cur > top - 0.02) if out else (cur < 0.02):
                return
            self.d.say(f"oven tray is {cur:.3f} m out, wanted it {'out' if out else 'in'}; trying again")
        raise Failed(f"the oven tray would not slide {'out' if out else 'in'}")

    def pan_to_oven(self):
        d = self.d
        self.open_oven_unlocked()
        self.tray(True)
        self.home()
        p = d.obj_pos("tart_pan")
        self.drive(p[0], self.STANCE_Y)
        self.pick_pan()
        d.arm_line(d.eef_pos() + np.array([0, -0.04, 0.22]), speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.carry(fwd=0.42)
        self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        self.drive(self.PAN_ON_TRAY_X - self.grasp_off[0], -1.20)
        self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        edge, _, _ = self.oven_tray()
        r = 0.5 * float(self.env.objects["tart_pan"].size[0])
        z = edge[2] - self.env.objects["tart_pan"].bottom_offset[2] + 0.006
        self.place("tart_pan", [self.PAN_ON_TRAY_X, edge[1] + r + 0.015, z], above=0.12, retreat=(0, -0.03, 0.12))
        d.wait(8)
        d.say(f"tart pan on the oven tray at {np.round(d.obj_pos('tart_pan'), 3)}, up {d.obj_R('tart_pan')[2, 2]:.2f}")
        self.tray(False)
        self.close_door()
        if "toaster_oven" not in self.env._sense()["inside"]["tart_pan"]:
            raise Failed(f"the tart pan is not inside the oven: {np.round(d.obj_pos('tart_pan'), 3)}")

    def pan_from_oven(self):
        d = self.d
        self.open_oven_unlocked()
        self.tray(True)
        self.home()
        p = d.obj_pos("tart_pan")
        d.base_goto([p[0], -1.20], np.pi / 2)
        self.pick_pan()
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.20]), speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.carry(fwd=0.42)
        self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        spot = self.SPOTS["tart_pan"]
        self.drive(spot[0] - self.grasp_off[0], self.STANCE_Y)
        self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        z = self.COUNTER_Z - self.env.objects["tart_pan"].bottom_offset[2] + 0.005
        self.place("tart_pan", [spot[0], spot[1], z], above=0.12, retreat=(0, -0.03, 0.12))
        d.wait(8)
        self.tray(False)
        self.close_door()

    def stage_crust_load(self):
        self.pan_to_oven()
        if not self.milestones()["crust_loaded"]:
            raise Failed(f"crust_loaded did not latch: {self.lock_state()}")

    def stage_crust_bake(self):
        self.stage_right_order()
        if not self.milestones()["crust_baked"]:
            raise Failed(f"crust_baked did not latch: {self.knob_state()}")
        # step back and stand still for a moment: baking, then turning off, are two steps
        self.home()
        self.d.wait(60)
        self.drive(*self.KNOB_STANCE)
        self.stage_reverse_order()
        if not self.milestones()["knobs_zeroed"]:
            raise Failed(f"knobs_zeroed did not latch: {self.knob_state()}")

    def stage_crust_out(self):
        self.pan_from_oven()
        self.home()
        if not self.milestones()["crust_out"]:
            raise Failed(f"crust_out did not latch: {self.lock_state()}, pan at {np.round(self.d.obj_pos('tart_pan'), 3)}")


    # ---------- curd and second bake ----------
    def stage_curd_mix(self):
        """Egg and sugar into the saucepan, both lemon halves and the rest of the butter, a stir."""
        self.pour_part("egg", "saucepan", 0.36, self.SPOTS["egg"])
        self.pour_part("sugar", "saucepan", 0.33, self.SPOTS["sugar"])
        # one half of the lemon; the other goes back to the fridge at the end
        self.half_into("lemon", 1, "saucepan", aside=(-0.025, 0.0))
        self.half_into("butter", 0, "saucepan", aside=(0.03, 0.0))
        self.stir("saucepan", self.WHISK_REST)
        done = self.milestones()
        if not (done["curd_mixed"] and done["curd_started"]):
            st = self.env._sense()
            raise Failed(f"curd milestones did not latch: {st['grains']} {st['halves']} {sorted(st['on_counter'])} {st['touching']}")

    def stage_tart_fill(self):
        upright = self.tip_onto("saucepan", "tart_pan")
        self.home()
        if not self.milestones()["tart_filled"]:
            where = np.round(self.d.sim.data.body_xpos[self.d.sim.model.body_name2id("curd")] - self.d.obj_pos("tart_pan"), 3)
            raise Failed(f"the curd is not in the tart pan: it lies {where} from the pan's centre")
        self.d.say(f"saucepan back upright on the stove: {upright}")

    def stage_tart_load(self):
        self.pan_to_oven()
        if not self.milestones()["tart_loaded"]:
            raise Failed(f"tart_loaded did not latch: {self.lock_state()}")

    def stage_tart_bake(self):
        self.stage_right_order()
        if not self.milestones()["tart_baked"]:
            raise Failed(f"tart_baked did not latch: {self.knob_state()}")
        # step back and stand still for a moment: baking, then turning off, are two steps
        self.home()
        self.d.wait(60)
        self.drive(*self.KNOB_STANCE)
        self.stage_reverse_order()
        if not self.milestones()["knobs_zeroed_again"]:
            raise Failed(f"knobs_zeroed_again did not latch: {self.knob_state()}")

    def stage_tart_out(self):
        self.pan_from_oven()
        self.home()
        if not self.milestones()["tart_out"]:
            raise Failed(f"tart_out did not latch: {self.lock_state()}, pan at {np.round(self.d.obj_pos('tart_pan'), 3)}")


    # ---------- putting things back ----------
    def stow(self, name):
        """Take a container from the counter back to its home (cabinet or drawer) and close it."""
        home = self.homes()[name]
        self.home()
        if self.is_cabinet(home):
            cab = self.open_cabinet(home)
            side = float(np.sign(cab.handle_rel[0]))
            self.put_in_cabinet(cab, name, (float(cab.hinge[0] + 0.25 * side), -0.25))
            self.close_cabinet(cab)
        else:
            self.put_in_drawer(home, name)

    def stage_restore(self):
        """What is left of the flour, sugar and egg goes back where it came from."""
        d = self.d
        self.stow("flour")
        self.stow("sugar")
        self.home()
        self.open_fridge()
        self.carry(z=1.15)
        p = d.obj_pos("egg")
        self.drive(p[0], max(-1.15, p[1] - 0.60))
        self.pick("egg", 45, heading="long")
        self.carry(fwd=0.42, z=1.18)
        slot = self.FRIDGE_SLOTS["egg"]
        self.drive(min(4.48, slot[0] - 0.02), -1.12)
        z = self.SHELF_Z - self.env.objects["egg"].bottom_offset[2] + 0.004
        self.place("egg", [slot[0], slot[1], z])
        self.carry(fwd=0.42, z=1.18)
        # the half of the lemon that was not used
        used = self.env.tracker.mixed_lemon
        self.half_into("lemon", 1 - (used if used is not None else 1), "fridge")
        self.carry(fwd=0.42, z=1.18)
        self.home()
        self.carry(z=1.15, fwd=0.40)
        if not self.close_fridge():
            raise Failed(f"the fridge door is still {np.degrees(d.joint(self.FRIDGE_HINGE)):.0f} deg open")
        self.home()
        if not self.milestones()["ingredients_restored"]:
            st = self.env._sense()
            raise Failed(f"ingredients_restored did not latch: {[(n, sorted(st['inside'][n])) for n in ('flour', 'sugar', 'egg', 'lemon')]} open {sorted(st['open'])}")


    # ---------- dishwasher ----------
    def grab_tool(self, name, attempt=0):
        """Take hold of a tool wherever it lies, each in the way that works for it."""
        d = self.d
        self.home()
        low = d.obj_pos(name)[2] < 0.9  # on the dishwasher rack, under the counter's edge

        def under(point):
            """Bring the hand in from the front, below the counter top, to just above `point`:
            straight down from above it would land on the counter's edge."""
            if low:
                d.arm_to([point[0], -0.99, point[2] + 0.12], max_steps=140, tol=0.03, quiet=True)
                d.arm_line([point[0], point[1], point[2] + 0.12], speed=0.012, max_steps=60, tol=0.03, quiet=True)

        if name == "bowl":
            r = self.cup("bowl")["radius"]
            p = d.obj_pos("bowl")
            self.drive(p[0] - (r - 0.004), min(self.STANCE_Y, p[1] - 0.50))
            off = np.array([-(r - 0.004), 0.0, self.env.vessel_geometry("bowl")["rim"] - 0.014])
            under(d.obj_pos("bowl") + off)
            Chef.pick(self, "bowl", pitch_deg=90, heading=(0.0, 1.0), offset=tuple(off), lift=0.05, back=0.10, hold_tol=0.2)
        elif name == "saucepan":
            p = self.cup("saucepan")["centre"]
            # On the rack its handle lies across, and the wall has to be taken
            # with the wrist turned; the arm then needs more room in front of it
            # to get down that low.
            back = 0.66 if p[2] < 0.9 else 0.50
            self.drive(p[0], min(self.STANCE_Y, p[1] - back - 0.03 * attempt))
            geo = self.cup("saucepan")
            under(np.array([p[0] - geo["radius"] * (1.0 if attempt % 2 == 0 else -1.0), p[1], geo["rim"]]))
            if p[2] < 0.9:  # on the rack: the handle points in, so the free walls are left and right
                self.pick_pan_rim(side="left" if attempt % 2 == 0 else "right")
            else:
                self.pick_pan_rim(side="near" if attempt % 2 == 0 else "far")
        elif name == "tart_pan":
            p = d.obj_pos("tart_pan")
            self.drive(p[0], min(self.STANCE_Y, p[1] - 0.50))
            self.pick_pan()
        elif name == "whisk":
            Ro = d.obj_R("whisk")
            # anywhere on the handle will do: on the rack, take the point nearest the robot
            spots = [-0.07] if not low else [-0.11, -0.09, -0.07, -0.05, -0.03]
            # only points on this whisk's handle (it runs to the -y end; a short whisk's handle is short)
            end = float(np.min(((self.object_points("whisk") - d.obj_pos("whisk")) @ Ro)[:, 1]))
            spots = [a for a in spots if a >= end + 0.012] or [end + 0.025]
            along = min(spots, key=lambda a: (d.obj_pos("whisk") + Ro @ np.array([0.0, a, 0.0]))[1] + 0.3 * attempt * abs(a + 0.07))
            grip = d.obj_pos("whisk") + Ro @ np.array([0.0, along, 0.0])
            self.drive(grip[0], min(self.STANCE_Y, grip[1] - 0.50))
            Ro = d.obj_R("whisk")
            axis = Ro[:2, 1] if Ro[1, 1] > 0 else -Ro[:2, 1]
            under(d.obj_pos("whisk") + Ro @ np.array([0.0, along, 0.0]))
            Chef.pick(self, "whisk", pitch_deg=90, heading=(axis[0], axis[1]), offset=tuple(Ro @ np.array([0.0, along, 0.0])), lift=0.05, back=0.10, hold_tol=0.16)
        elif name == "knife":
            p = d.obj_pos("knife")
            self.drive(p[0], min(self.STANCE_Y, p[1] - 0.50))
            p = d.obj_pos("knife")
            along = np.array([*self.knife_dir(), 0.0])
            shift = 0.0
            if p[2] < 0.9:
                # On the dishwasher rack the knife lies across the tines. Take
                # the handle where no tall tine is under the fingers, or they
                # close on the tine instead.
                m = d.sim.model._model
                rack = d.sim.model.body_name2id("dishwasher_main_group_rack1")
                tines = [
                    float(d.sim.data.geom_xpos[g][0]) for g in range(m.ngeom)
                    if m.geom_bodyid[g] == rack and m.geom_contype[g] and m.geom_size[g][1] > 0.1
                    and d.sim.data.geom_xpos[g][2] + m.geom_size[g][2] > p[2] - 0.035
                ]
                options = np.linspace(-0.035, 0.040, 16)
                clear = [min([abs(p[0] + along[0] * o - t) for t in tines] or [1.0]) for o in options]
                shift = float(options[int(np.argmax(clear))])
                d.say(f"knife on the rack: taking the handle {1000 * shift:.0f} mm along, {1000 * max(clear):.0f} mm clear of the tines")
            under(p + along * shift)
            self.pick("knife", pitch_deg=90, heading=tuple(self.knife_dir()), offset=tuple(along * shift), lift=0.05, back=0.10, hold_tol=0.08)
        else:
            raise KeyError(name)

    # ---------- the dishwasher rack, read from the simulator ----------
    # Where things go on the pulled-out rack, as tuned on seed 1 (its
    # dishwasher at x = DW_X_REF, the rack all the way out). The saucepan well
    # towards the front: it is taken out again with the wrist turned, and the
    # hand, 20 cm long that way round, must come down clear of the counter's
    # edge above the rack. These are preferences: a spot that is taken, or
    # that this episode's bigger saucepan does not fit, gives way to the
    # nearest free one (rack_spot).
    # (The bowl stands 3.5 cm further back than it first did: with its front edge
    # close behind the rack's front wall, and the saucepan's cup beside it, nowhere
    # is left along the wall for the fingertips to catch it, and the rack cannot be
    # pulled out again. rack_spot keeps such a stretch free.)
    RACK_SPOT = {"saucepan": (2.00, -0.735), "bowl": (2.215, -0.670), "whisk": (2.215, -0.670), "tart_pan": (2.165, -0.68)}
    # how deep behind the front wall, and how far either side of the fingertips, the rack
    # must be clear of things for the hand to catch the wall
    HOOK_DEPTH = 0.055
    HOOK_CLEAR = 0.035
    # where the fingertips catch the rack's front wall to pull it out (seed 1)
    DW_HOOK_X = 2.02
    # a cup may stand this far in under the edge of the cutlery tray, which is above it
    RACK_TRAY_LIP = 0.01
    # how far the saucepan's cup may stand out over the rack's front wall
    RACK_POT_OVERHANG = 0.06
    # how deep under the counter's edge the hand gets with the saucepan turned (its hand
    # then lies along y), from the stance in front of the open door
    RACK_POT_REACH_Y = -0.775
    # room between things on the rack: the hand's outer finger goes down between them
    RACK_GAP = 0.025
    # a rack this far short of all the way out is still worked on, if pulling it would
    # mean pressing on what stands on it
    RACK_OUT_ENOUGH = 0.06
    # and this far short, it is not pulled at all: every pull on a loaded rack risks pushing
    # it in instead, or knocking something off its front
    RACK_OUT_CLOSE = 0.04

    def object_points(self, name):
        """World points on the collision geometry of item `name` (mesh vertices, or the corners of a primitive's box)."""
        import mujoco

        d = self.d
        m, data = d.sim.model._model, d.sim.data._data
        cache = self.__dict__.setdefault("_object_geoms", {})
        if name not in cache:
            root = d.sim.model.body_name2id(self.env.objects[name].root_body)
            geoms = []
            for g in range(m.ngeom):
                if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                b = int(m.geom_bodyid[g])
                while b > 0 and b != root:
                    b = int(m.body_parentid[b])
                if b != root:
                    continue
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = int(m.geom_dataid[g])
                    adr, num = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                    local = np.array(m.mesh_vert[adr:adr + num], float)
                    if len(local) > 400:
                        local = local[:: len(local) // 400 + 1]
                else:
                    c, h = np.asarray(m.geom_aabb[g][:3], float), np.asarray(m.geom_aabb[g][3:], float)
                    local = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
                geoms.append((g, local))
            cache[name] = geoms
        pts = [np.asarray(data.geom_xpos[g]) + local @ np.asarray(data.geom_xmat[g]).reshape(3, 3).T for g, local in cache[name]]
        return np.concatenate(pts) if pts else np.asarray(d.obj_pos(name), float)[None]

    def rack_box(self):
        """The upper rack as it is now: the inner faces of its front and back walls (y), its
        sides (x), the top of its floor, the right-hand edge and underside of the cutlery
        tray, the top of the front wall, and how far out it is of how far it goes."""
        d = self.d
        m = d.sim.model

        def box(geom):
            return np.asarray(d.geom_pos(geom), float), np.asarray(m.geom_size[m.geom_name2id(geom)], float)

        fp, fh = box("dishwasher_rack1_floor")
        wp, wh = box("dishwasher_main_group_g64")
        bp, bh = box("dishwasher_main_group_g65")
        tp, th = box("dishwasher_cutlery_0")
        return dict(front=wp[1] + wh[1], back=bp[1] - bh[1], left=fp[0] - fh[0], right=fp[0] + fh[0],
                    floor=fp[2] + fh[2], tray_right=tp[0] + th[0], tray_under=tp[2] - th[2],
                    wall_x=wp[0], wall_half=wh[0], wall_y=wp[1], wall_top=wp[2] + wh[2],
                    out=d.joint(self.DW_RACK), top=float(m.jnt_range[m.joint_name2id(self.DW_RACK)][1]))

    def ensure_rack_out(self):
        """The rack slides back a little whenever something set on it presses on it; pull it
        out again before working on it (it came out with the door the model opened)."""
        rb = self.rack_box()
        if rb["out"] >= rb["top"] - self.RACK_OUT_CLOSE:
            return
        # (called from skills that run with the door and rack actions stubbed out: the
        # class's own pull_rack, not the instance attribute)
        for k, shift in enumerate((0.0, 0.06)):
            hook = self.rack_lane_x(self.DW_HOOK_X + self.dw_shift() + shift, strict=True)
            if hook is None:
                if rb["out"] >= rb["top"] - self.RACK_OUT_ENOUGH:
                    # Nowhere along the front wall for the fingertips: they would come down on
                    # the saucepan's cup standing out over it, push the rack in and knock the
                    # pan off. A few cm short of all the way out is good enough to work on.
                    self.d.say(f"dishwasher: the rack is {rb['out']:.3f} m out; its front wall is taken, leaving it there")
                    return
                hook = self.DW_HOOK_X + self.dw_shift() + shift
            self.d.say(f"dishwasher: the rack is only {rb['out']:.3f} m out; pulling it out again")
            self.home()
            FullChef.pull_rack(self, hook_x=hook)
            self.home()
            rb = self.rack_box()
            if rb["out"] >= rb["top"] - 0.02:
                return
        if rb["out"] < rb["top"] - 0.05:
            raise Failed(f"the dishwasher rack is only {rb['out']:.3f} m out")

    def held_now(self, name):
        return name in self.env._sense_flow()["held"]

    def gripping(self, name):
        """Some part of the hand touches `name` (the sensed "held" only says the hand is near it)."""
        robot = self.env.robots[0].robot_model
        hand = [g for g in robot.contact_geoms] + [g for grip in self.env.robots[0].gripper.values() for g in grip.contact_geoms]
        return bool(self.env.check_contact(hand, self.env.objects[name]))

    def on_rack(self, name):
        """`name` stands on (or in something on) the upper rack, and is not in the hand.
        (A cup standing out over the front wall, as the saucepan's does, still counts.)"""
        rb = self.rack_box()
        p = self.d.obj_pos(name)
        return bool(rb["left"] - 0.03 < p[0] < rb["right"] + 0.03 and rb["front"] - 0.08 < p[1] < rb["back"] + 0.03
                    and rb["floor"] - 0.03 < p[2] < rb["floor"] + 0.30 and not self.held_now(name))

    def rack_lane_x(self, prefer, outside=False, strict=False):
        """Where along the rack's front wall the hand can catch it (or, `outside`, press on
        it): `prefer` if nothing is in the way there, else the nearest x that is clear
        (with nothing clear: `prefer`, or None if `strict`).

        In the way: any item with a point where the fingers go (just over the wall top,
        a few cm either side of it), within 3.5 cm of the fingertips in x; or higher up,
        where the hand itself is, within 11 cm."""
        rb = self.rack_box()
        wy, top = rb["wall_y"], rb["wall_top"]
        y_lo, y_hi = (wy - 0.12, wy + 0.01) if outside else (wy - 0.03, wy + 0.05)
        # Hooking, the hand is over the rack and must stay off its ends. Pressing from
        # outside, only the fingertips matter: if they press on something that stands out
        # over the wall (the saucepan's cup, the whisk's end) instead of on the wall, that
        # thing slides deep into the rack, out of reach for later; the palm, further out
        # and higher, at worst pushes it in together with the rack. They may press near
        # an end of the wall.
        end = 0.05 if outside else 0.088
        lo_x = rb["wall_x"] - rb["wall_half"] + end
        hi_x = rb["wall_x"] + rb["wall_half"] - end
        palm = np.inf if outside else top + 0.04
        near, high = [], []
        for n in self.env.objects:
            p = self.object_points(n)
            # (only what is under the counter: the bags standing on the counter top over the
            # dishwasher are not in the hand's way)
            sel = (p[:, 1] > y_lo) & (p[:, 1] < y_hi) & (p[:, 2] > top - (0.04 if outside else 0.02)) & (p[:, 2] < top + 0.25) & (np.abs(p[:, 0] - rb["wall_x"]) < rb["wall_half"] + 0.12)
            if sel.any():
                near += list(p[sel & (p[:, 2] <= palm), 0])
                high += list(p[sel & (p[:, 2] > palm), 0])
        near, high = np.asarray(near), np.asarray(high)

        def clear(x):
            return (not len(near) or np.min(np.abs(near - x)) >= 0.035) and (not len(high) or np.min(np.abs(high - x)) >= 0.11)

        if clear(prefer):
            return float(prefer)
        options = [x for x in np.arange(lo_x, hi_x + 1e-9, 0.005) if clear(x)]
        if not options:
            if strict:
                return None
            self.d.say(f"dishwasher: no clear stretch of the rack wall; using x = {prefer:.3f}")
            return float(prefer)
        x = float(min(options, key=lambda v: abs(v - prefer)))
        self.d.say(f"dishwasher: {'pressing' if outside else 'hooking'} the rack wall at x = {x:.3f} instead of {prefer:.3f}, clear of what is on the rack")
        return x

    def rack_lower(self, name, xy, min_z=None, reach_y=None):
        """Chef.rack_lower, except that it also lets go once the rack starts sliding in under
        the press: the held thing is resting on something on the rack by then. With
        `reach_y`, the hand is not sent deeper than that (it cannot get there, and straining
        for it, it ends up off to the side as well)."""
        d = self.d
        off = d.obj_pos(name) - d.eef_pos()
        top = self.env.objects[name].size[2]
        # in front of the rack, low enough to pass under the counter lip
        z_in = self.RACK_FLOOR + top + 0.10
        if name in ("knife", "whisk"):
            # (the long thin ones, held at one end: the bowl and the saucepan go in as tuned,
            # lifted higher they come down harder on the rack and slide it in)
            z_in = self.rack_pass_z(name, xy, off, z_in)
        p = d.eef_pos()
        if p[1] > -0.80:
            # the hand is still out over the counter (a carry that fell short): back out
            # over the floor first, or the way down runs into the counter's edge
            d.arm_to(np.array([p[0], -0.92, max(p[2], 1.05)]), max_steps=120, tol=0.03, quiet=True)
        goal = np.array([xy[0], xy[1], z_in]) - off
        if reach_y is not None:
            goal[1] = min(goal[1], reach_y)
        for k in range(2):
            d.arm_to(np.array([xy[0], -0.92, z_in + 0.10]) - off, max_steps=130, tol=0.02, quiet=True)
            d.arm_line(np.array([xy[0], -0.92, z_in]) - off, speed=0.012, max_steps=40, tol=0.02, quiet=True)
            d.arm_line(goal, speed=0.01, max_steps=50, tol=0.015, quiet=True)
            if d.eef_pos()[1] > self.rack_box()["front"] - 0.05 or k:
                break
            # The arm folded up on its stops this close to the base and did not get in
            # under the counter: let go here and the thing drops past the rack. Back out,
            # step the base back, and go in again with the arm further out.
            d.say(f"the hand did not get in over the rack (at y {d.eef_pos()[1]:.3f} for {goal[1]:.3f}); stepping back")
            d.arm_line(np.array([d.eef_pos()[0], -0.95, z_in + 0.12]) - np.array([0.0, 0.0, off[2]]), speed=0.012, max_steps=50, tol=0.03, quiet=True)
            pb = d.base_pos()
            d.base_goto([pb[0], pb[1] - 0.07], d.base_yaw())
        last = d.obj_pos(name)[2]
        still = 0
        r0 = d.joint(self.DW_RACK)
        for _ in range(60):
            d.goal_pos = d.goal_pos + np.array([0, 0, -0.004])
            d.step()
            z = d.obj_pos(name)[2]
            still = still + 1 if z > last - 0.001 else 0
            last = z
            if still >= 6 or (min_z is not None and z <= min_z) or abs(d.joint(self.DW_RACK) - r0) > 0.02:
                break
        d.hold_here()
        d.set_gripper(False)
        d.wait(4)
        d.arm_line(d.eef_pos() - d.eef_R()[:, 2] * 0.12, speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.say(f"{name} on the rack at {np.round(d.obj_pos(name), 3)} (rack {r0:.3f} -> {d.joint(self.DW_RACK):.3f} m out)")

    # the held thing's lowest point is not taken in over the rack higher than this: the hand
    # above it has to pass under the counter's edge
    RACK_PASS_TOP = 0.72

    def hand_points(self):
        """World corners of the gripper's hand (the wide part above the fingers)."""
        d = self.d
        m, data = d.sim.model._model, d.sim.data._data
        g = d.sim.model.geom_name2id("gripper0_right_hand_collision")
        c, h = np.asarray(m.geom_aabb[g][:3], float), np.asarray(m.geom_aabb[g][3:], float)
        local = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        return np.asarray(data.geom_xpos[g]) + local @ np.asarray(data.geom_xmat[g]).reshape(3, 3).T

    def rack_pass_z(self, name, xy, off, z_in):
        """Height for the held `name`'s origin as it goes in over the rack to `xy`: `z_in`, or
        higher so that neither it nor the hand holding it runs into what already stands in
        the way (the hand, wider than the knife, catches the saucepan's cup beside the
        cutlery tray, say: it pushes the rack in, and the knife is let go over the open door)."""
        d = self.d
        o = d.obj_pos(name)
        need, high = -np.inf, -np.inf
        for part, carried in ((name, self.object_points(name) - o), ("hand", self.hand_points() - o)):
            x_lo, x_hi = xy[0] + carried[:, 0].min() - 0.015, xy[0] + carried[:, 0].max() + 0.015
            y_lo, y_hi = -0.92 + off[1] + carried[:, 1].min(), xy[1] + carried[:, 1].max() + 0.01
            top = -np.inf
            for n in self.env.objects:
                if n == name:
                    continue
                q = self.object_points(n)
                sel = (q[:, 0] > x_lo) & (q[:, 0] < x_hi) & (q[:, 1] > y_lo) & (q[:, 1] < y_hi) & (q[:, 2] < 0.85)
                if sel.any():
                    top = max(top, float(q[sel, 2].max()))
            if top + 0.015 - carried[:, 2].min() > need:
                need, high = top + 0.015 - carried[:, 2].min(), top
        if need <= z_in:
            return z_in
        low = float((self.object_points(name) - o)[:, 2].min())
        z = min(need, self.RACK_PASS_TOP - low)
        d.say(f"{name}: going in over the rack at z {z:.3f} instead of {z_in:.3f}, over what is in the way (top {high:.3f})")
        return max(z, z_in)

    def pull_rack(self, hook_x=None):
        """Pull the rack out, the fingertips on a clear stretch of its front wall."""
        if hook_x is None:
            hook_x = self.rack_lane_x(self.DW_HOOK_X + self.dw_shift())
        if self.d.joint(self.DW_RACK) > 0.10:
            # Already part way out (it slid back under a press): the wall is clear of the
            # dishwasher's ceiling, so hook it from above straight away. The first, low
            # pull of Chef.pull_rack is for a rack all the way in; on a rack part way out
            # it jams the wall and pushes it in.
            return self.pull_rack_more(hook_x)
        return super().pull_rack(hook_x=hook_x)

    def pull_rack_more(self, hook_x):
        """The second stage of Chef.pull_rack: fingertips hooked behind the top of the front wall, pulling."""
        d = self.d
        m = d.sim.model
        top = m.jnt_range[m.joint_name2id(self.DW_RACK)][1]
        d.say(f"dishwasher: pull the rack the rest of the way out (from {d.joint(self.DW_RACK):.3f} m)")
        self.home()
        d.set_gripper(True, steps=6)
        for _ in range(2):
            if d.joint(self.DW_RACK) >= top - 0.01:
                break
            wall = d.geom_pos("dishwasher_main_group_g64")
            d.base_goto([hook_x + 0.02, wall[1] - 0.68], np.pi / 2)
            wall = d.geom_pos("dishwasher_main_group_g64")
            a = np.deg2rad(65)
            R = grip_R([0, np.cos(a), -np.sin(a)], [-1.0, 0, 0])
            tip = np.array([hook_x, wall[1] + 0.022, wall[2] + 0.005])
            d.arm_to(tip + np.array([0, 0.0, 0.10]), R, max_steps=130, tol=0.02, quiet=True)
            d.arm_line(tip, R, speed=0.008, max_steps=40, tol=0.01, quiet=True)
            start = d.eef_pos().copy()
            need = top - d.joint(self.DW_RACK) + 0.03
            for i in range(120):
                if d.joint(self.DW_RACK) >= top - 0.004:
                    break
                d.goal_pos = np.array([start[0], start[1] - min(0.005 * (i + 1), need), start[2]])
                d.step()
            d.hold_here()
            d.arm_line(d.eef_pos() + np.array([0, 0.012, 0.0]), R, speed=0.006, max_steps=10, tol=0.01, quiet=True)
            d.arm_line(d.eef_pos() + np.array([0, 0.0, 0.14]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.say(f"dishwasher: rack out {d.joint(self.DW_RACK):.3f} of {top:.3f} m")
        return d.joint(self.DW_RACK) >= top - 0.05

    def push_rack_in(self, x=None):
        """Push the rack in, the fingertips on a stretch of its front wall that nothing sticks out over."""
        lane = x
        for attempt in range(2):
            if lane is None:
                x = self.rack_lane_x(self.DW_PUSH_X + self.dw_shift(), outside=True)
            if super().push_rack_in(x=x):
                return True
            # Stopped short (the arm runs out of reach once the base is at the open door's
            # end): press again from the new stance, before the door is shut on it; shut
            # against a rack still out, the door shoves the saucepan's cup off the front.
            self.d.say(f"dishwasher: rack still {self.d.joint(self.DW_RACK):.3f} m out; pressing again")
        return self.d.joint(self.DW_RACK) < 0.02

    def footprint(self, name, R=None):
        """Discs (dx, dy, r), relative to `name`'s origin, covering its outline seen from above
        with the orientation R (its current one by default): one disc for a round thing,
        a row of them along a long one."""
        d = self.d
        obj = self.env.objects[name]
        size = np.asarray(obj.size, float)
        R = d.obj_R(name) if R is None else np.asarray(R, float)
        bo = np.asarray(obj.bottom_offset, float)
        centre = (R @ np.array([bo[0], bo[1], 0.0]))[:2]
        k = int(np.argmax(size[:2]))
        L, w = float(size[k]), float(size[1 - k])
        if name == "saucepan":
            # the cup, and a thin handle out to the far end of the bounding box
            geo = self.env.vessel_geometry(name)
            r = max(float(geo["radius"]), 0.5 * float(size[0]))
            c = (R @ np.asarray(geo["centre"], float))[:2]
            ends = [R @ np.array([0.0, bo[1] + sgn * 0.5 * size[1], 0.0]) for sgn in (-1.0, 1.0)]
            end = max(ends, key=lambda e: np.linalg.norm(e[:2] - c))[:2]
            v = end - c
            length = float(np.linalg.norm(v))
            v = v / max(length, 1e-6)
            discs = [(c[0], c[1], r)]
            for t in np.arange(r, length - 0.015 + 1e-9, 0.02):
                discs.append((c[0] + v[0] * t, c[1] + v[1] * t, 0.022))
            return discs
        if name == "bowl":
            w = max(w, 2.0 * float(self.env.vessel_geometry(name)["radius"]))
        if L - w < 0.02:
            return [(centre[0], centre[1], 0.5 * max(L, w))]
        axis = R[:2, k] / max(np.linalg.norm(R[:2, k]), 1e-6)
        n = int(np.ceil((L - w) / (0.25 * w))) + 1
        return [(centre[0] + axis[0] * s, centre[1] + axis[1] * s, 0.5 * w) for s in np.linspace(-(L - w) / 2, (L - w) / 2, n)]

    def items_in(self, box, skip=()):
        """xy of the item points inside `box` = (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)."""
        x0, x1, y0, y1, z0, z1 = box
        out = [np.zeros((0, 2))]
        for n in self.env.objects:
            if n in skip:
                continue
            p = self.object_points(n)
            sel = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1) & (p[:, 2] > z0) & (p[:, 2] < z1)
            out.append(p[sel, :2])
        return np.concatenate(out)

    @staticmethod
    def free_spot(foot, bounds, obstacles, prefer, gap=0.012, y_cost=1.5, step=0.01, ok=None):
        """The origin (x, y) nearest `prefer` at which every disc of `foot` lies within
        bounds = (x_lo, x_hi, y_lo, y_hi), at least `gap` from every obstacle point, and
        `ok(x, y)` holds (if given)."""
        x_lo, x_hi, y_lo, y_hi = bounds

        def free(x, y):
            for dx, dy, r in foot:
                cx, cy = x + dx, y + dy
                if cx - r < x_lo or cx + r > x_hi or cy - r < y_lo or cy + r > y_hi:
                    return False
                if len(obstacles) and np.min(np.hypot(obstacles[:, 0] - cx, obstacles[:, 1] - cy)) < r + gap:
                    return False
            return ok is None or ok(x, y)

        if free(*prefer):
            return (float(prefer[0]), float(prefer[1]))
        cands = [(x, y) for x in np.arange(x_lo, x_hi + 1e-9, step) for y in np.arange(y_lo, y_hi + 1e-9, step)]
        cands.sort(key=lambda q: np.hypot(q[0] - prefer[0], y_cost * (q[1] - prefer[1])))
        for q in cands:
            if free(*q):
                return (float(q[0]), float(q[1]))
        return None

    def rack_pref(self, name):
        """RACK_SPOT[name] for this kitchen's dishwasher and the rack as far out as it is now."""
        rb = self.rack_box()
        x, y = self.RACK_SPOT.get(name, self.RACK_SPOT["bowl"])
        return (x + self.dw_shift(), y + (rb["top"] - rb["out"]))

    def rack_spot(self, name, R=None, skip=()):
        """A free spot on the pulled-out rack for `name`'s origin, nearest its preferred one, or None."""
        rb = self.rack_box()
        # The saucepan's cup may stand out over the front wall: the hand cannot take it any
        # deeper under the counter's edge, and the door squares it up when it shuts.
        front = rb["front"] - (self.RACK_POT_OVERHANG if name == "saucepan" else 0.0)
        bounds = (rb["tray_right"] - self.RACK_TRAY_LIP, rb["right"], front, rb["back"])
        obstacles = self.items_in((rb["left"] - 0.03, rb["right"] + 0.03, rb["front"] - 0.03, rb["back"] + 0.03,
                                   rb["floor"] - 0.01, rb["floor"] + 0.35), skip=(name,) + tuple(skip))
        foot = self.footprint(name, R)
        lo_x = rb["wall_x"] - rb["wall_half"] + 0.088
        hi_x = rb["wall_x"] + rb["wall_half"] - 0.088
        band = rb["front"] + self.HOOK_DEPTH
        ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])
        near = obstacles[obstacles[:, 1] < band, 0]

        def hook_free(x, y):
            """Some stretch of the front wall stays clear for the fingertips to catch."""
            xs = [near]
            for dx, dy, r in foot:
                pts = np.array([x + dx, y + dy]) + r * ring
                xs.append(pts[pts[:, 1] < band, 0])
            xs = np.concatenate(xs)
            if not len(xs):
                return True
            return any(np.min(np.abs(xs - h)) >= self.HOOK_CLEAR for h in np.arange(lo_x, hi_x + 1e-9, 0.005))

        xy = self.free_spot(foot, bounds, obstacles, self.rack_pref(name), gap=self.RACK_GAP, ok=hook_free)
        if xy is None:
            # a crowded rack: closer together, as long as it fits at all
            xy = self.free_spot(foot, bounds, obstacles, self.rack_pref(name), ok=hook_free)
        return xy

    def whisk_in(self, vessel):
        """The whisk lies in `vessel` (its middle over the cup, or the two touching)."""
        d = self.d
        cup = self.cup(vessel)
        p = d.obj_pos("whisk")
        over = np.linalg.norm((p - cup["centre"])[:2]) < cup["radius"] + 0.03 and p[2] > cup["bottom"] - 0.01
        return bool(over or self.env.check_contact(self.env.objects["whisk"], self.env.objects[vessel]))

    def clear_whisk_from(self, vessel):
        """If the whisk lies in `vessel` on the rack, move it flat onto a free spot of the rack
        (or into the bowl, if that is not the vessel). Taken out with the vessel it would go
        wherever the vessel goes."""
        d = self.d
        if vessel not in ("bowl", "saucepan") or not self.on_rack("whisk") or not self.whisk_in(vessel):
            return
        d.say(f"the whisk is in the {vessel}: setting it aside on the rack first")
        if not (vessel == "saucepan" and self.on_rack("bowl")) and self.rack_spot("whisk") is None:
            # checked before it is picked up: with nowhere to put it, it would be dropped anywhere
            raise Failed(f"the whisk lies in the {vessel}, and there is no room on the rack to set it aside")
        self.lift_off_rack("whisk", clear_whisk=False)
        self.onto_rack("whisk", avoid=(vessel,))
        if self.whisk_in(vessel) or not self.on_rack("whisk"):
            raise Failed(f"could not set the whisk aside (it is at {np.round(d.obj_pos('whisk'), 3)})")
        self.home()

    def lift_off_rack(self, name, attempts=4, clear_whisk=True, first_attempt=0):
        """Take `name` off the pulled-out rack: out from under the counter's edge, up, held in front of the base.

        A bowl or saucepan with the whisk lying in it is emptied first (clear_whisk_from)."""
        d = self.d
        self.ensure_rack_out()
        if not self.on_rack(name):
            raise Failed(f"the {name} is not on the dishwasher rack (it is at {np.round(d.obj_pos(name), 3)})")
        if clear_whisk and name in ("bowl", "saucepan") and self.on_rack("whisk") and self.whisk_in(name):
            self.clear_whisk_from(name)
            self.ensure_rack_out()  # setting the whisk down pressed the rack in a little
        for attempt in range(first_attempt, first_attempt + attempts):
            z0 = d.obj_pos(name)[2]
            try:
                self.grab_tool(name, attempt)
            except Failed as exc:
                d.say(f"{exc}; trying again from a different stance")
                d.set_gripper(False)
                self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.05))
                continue
            # out from under the counter's edge first, then up
            d.arm_line([d.eef_pos()[0], -0.97, d.eef_pos()[2] + 0.04], speed=0.012, max_steps=60, tol=0.03, quiet=True)
            d.arm_line([d.eef_pos()[0], -0.97, 1.26], speed=0.012, max_steps=100, tol=0.03, quiet=True)
            d.wait(5)
            if d.obj_pos(name)[2] > z0 + 0.20 and self.held_now(name):
                break
            d.say(f"the {name} did not come off the rack (it is at {np.round(d.obj_pos(name), 3)}); trying again")
            d.set_gripper(False)
            d.wait(5)
            self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.05))
            if d.obj_pos(name)[2] < self.rack_box()["floor"] - 0.05:
                raise Failed(f"the {name} fell off the rack (it is at {np.round(d.obj_pos(name), 3)})")
        else:
            raise Failed(f"could not take the {name} off the rack")
        self.carry(fwd=0.40)

    def to_rack(self, name):
        """Tool from wherever it lies onto the pulled-out dishwasher rack."""
        d = self.d
        self.ensure_rack_out()
        for attempt in range(3):
            z0 = d.obj_pos(name)[2]
            self.grab_tool(name, attempt)
            if name == "bowl" and d.eef_pos()[1] - d.base_pos()[1] > 0.45:
                # The bowl hangs from its rim. Lifted straight up that far out, the
                # wrist runs out of range and the bowl swings away: draw it in first.
                d.arm_line([d.eef_pos()[0], d.base_pos()[1] + 0.42, d.eef_pos()[2] + 0.02], speed=0.010, max_steps=80, tol=0.02, quiet=True)
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1] - 0.03, 1.26], speed=0.012, max_steps=100, tol=0.02, quiet=True)
            d.wait(5)
            if d.obj_pos(name)[2] > z0 + 0.08:
                break
            d.say(f"the {name} did not come up (it is at {np.round(d.obj_pos(name), 3)}, hand at {np.round(d.eef_pos(), 3)}, fingers {1000 * d.finger_width():.0f} mm); trying again")
            d.set_gripper(False)
        else:
            raise Failed(f"could not lift the {name}")
        self.carry(fwd=0.40)
        if self.elbow() > -0.45:
            self.unlock_elbow()
        self.onto_rack(name)

    def onto_rack(self, name, avoid=()):
        """Set the held tool down on the pulled-out rack: the knife in the cutlery tray, the
        whisk in the bowl if it is on the rack and not in `avoid`, anything else on the free
        spot nearest its preferred one. (Not in the saucepan: the cup is too small for the
        whisk to lie in, and it slides off the side of the rack.)"""
        d = self.d
        vessel = None
        if name == "whisk":
            vessel = "bowl" if "bowl" not in avoid and self.on_rack("bowl") else None
        if name == "knife":
            # in the cutlery tray along the rack's left side, handle towards the robot
            tray = d.geom_pos("dishwasher_cutlery_0")
            xy = (float(tray[0]), float(tray[1]) - 0.07)
        elif vessel == "bowl":
            # into the bowl, its front end no further forward than the bowl's front rim
            # (sticking out over the rack's front wall it would be in the way of the hand
            # that pulls the rack out), its back end short of the rack's back wall
            cup = self.cup("bowl")
            rb = self.rack_box()
            ys = self.object_points(name)[:, 1] - d.obj_pos(name)[1]
            y = cup["centre"][1] - (cup["radius"] - 0.02) - float(ys.min())
            y = min(y, rb["back"] - 0.005 - float(ys.max()))
            xy = (float(cup["centre"][0]), float(max(y, cup["centre"][1])))
        elif name == "tart_pan" and self.on_rack("bowl"):
            xy = tuple(d.obj_pos("bowl")[:2])
        else:
            # the saucepan is turned below so that its handle points into the machine
            R = np.diag([-1.0, -1.0, 1.0]) if name == "saucepan" else None
            xy = self.rack_spot(name, R=R)
            if xy is None:
                raise Failed(f"no room for the {name} on the rack")
        d.say(f"{name} goes onto the rack at {np.round(xy, 3)}" + (f", into the {vessel}" if vessel else ""))
        off = d.obj_pos(name) - d.eef_pos()
        self.drive(xy[0] - off[0], -1.27)
        if name == "knife":
            # a quarter turn, so that the blade points away from the robot
            R0 = d.goal_R.copy()
            p0 = d.eef_pos().copy()
            turn = np.arctan2(1.0, 0.0) - np.arctan2(*self.knife_dir()[::-1])
            turn = (turn + np.pi) % (2 * np.pi) - np.pi
            for k in (1, 2, 3):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], turn * k / 3) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
            d.say(f"knife turned: blade now along {np.round(self.knife_dir(), 2)}")
        steps = need = 0
        if name == "saucepan":
            # Turn it so that the handle points into the machine. Pointing out
            # of the front it keeps the door from shutting. (Clockwise: the
            # wrist has the range for that, not for the other way.)
            R0 = d.goal_R.copy()
            p0 = d.eef_pos().copy()
            handle = -d.obj_R("saucepan")[:2, 1]
            need = (np.arctan2(handle[1], handle[0]) - np.pi / 2) % (2 * np.pi)  # clockwise turn to +y
            steps = int(np.ceil(need / np.deg2rad(30.0)))
            for k in range(1, steps + 1):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], -need * k / steps) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
            handle = -d.obj_R("saucepan")[:2, 1]
            d.say(f"saucepan turned: handle now along {np.round(handle, 2)}")
        if name == "tart_pan":
            # flat into the bowl: let go of it on the rack itself and it drops through the wires
            self.grasp_off = d.obj_pos(name) - d.eef_pos()
            floor = self.cup("bowl")["bottom"] if self.on_rack("bowl") else self.rack_box()["floor"]
            self.place(name, [xy[0], xy[1], floor + 0.03], above=0.14, retreat=(0, -0.04, 0.14))
        elif vessel == "bowl":
            # Let go of it just above the bowl's rim and it drops in. Lowered onto the
            # rim until it stops, the press slides the whole rack back in.
            self.rack_lower(name, xy, min_z=self.cup("bowl")["rim"] + 0.02)
        else:
            self.rack_lower(name, xy, reach_y=self.RACK_POT_REACH_Y if name == "saucepan" else None)
        # out from under the counter's edge and up, before the arm is drawn in
        d.arm_line([d.eef_pos()[0], -0.95, d.eef_pos()[2] + 0.04], speed=0.012, max_steps=50, tol=0.03, quiet=True)
        d.arm_line([d.eef_pos()[0], -0.95, 1.20], speed=0.012, max_steps=70, tol=0.03, quiet=True)
        if name == "saucepan" and steps:
            # The turn that set the handle pointing in left the wrist on its stops (joints 5
            # and 7 at 2.9 rad): turned back the same way round, the empty hand unwinds it.
            # Otherwise the arm cannot get back to its rest pose, and every later pick misses.
            R0 = d.eef_R().copy()
            p0 = d.eef_pos().copy()
            for k in range(1, steps + 1):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], need * k / steps) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
        d.say(f"{name} in the dishwasher at {np.round(d.obj_pos(name), 3)}")
        self.carry(fwd=0.40)
        d.wait(5)
        if not self.on_rack(name):
            raise Failed(f"the {name} did not end up on the rack (it is at {np.round(d.obj_pos(name), 3)})")

    def stage_wash(self):
        """All five tools onto the dishwasher's rack, rack in, door shut."""
        self.home()
        self.open_dishwasher()
        self.pull_rack()
        for name in ("saucepan", "bowl", "whisk", "knife"):  # the tart pan stays out, with the tart in it
            self.to_rack(name)
            self.d.say(f"rack is {self.d.joint(self.DW_RACK):.3f} m out")
        self.home()
        self.push_rack_in()
        self.close_dishwasher()
        self.home()
        if not self.milestones()["tools_washed"]:
            st = self.env._sense()
            raise Failed(f"tools_washed did not latch: {[(n, sorted(st['inside'][n])) for n in ('bowl', 'whisk', 'saucepan', 'knife')]} open {sorted(st['open'])}")

    def rack_to_drawer(self, name):
        """Open the tool's drawer, fetch the tool from the dishwasher rack, lower it in, close the drawer."""
        d = self.d
        drawer = self.homes()[name]
        self.home()
        self.open_drawer(drawer, pull=0.52)
        self.lift_off_rack(name)
        handle, _ = self.drawer_state(drawer)
        self.drive(handle[0], handle[1] - 0.20)
        fixture = self.env._drawer(drawer)
        p0, px, py, _ = [np.asarray(q, float) for q in fixture.get_int_sites(relative=False)["int"]]
        handle, _ = self.drawer_state(drawer)
        obj = self.env.objects[name]
        off = d.obj_pos(name) - d.eef_pos()
        # the middle of the drawer; a long tool is shifted so that it clears both sides
        target = np.array([0.5 * (p0[0] + px[0]), handle[1] + 0.22, p0[2] - obj.bottom_offset[2] + 0.015])
        if name == "saucepan":
            target[1] = handle[1] + 0.16  # the cup near the front, the handle towards the back
        if name == "knife":
            target[1] = handle[1] + 0.14  # the blade towards the back
        d.arm_to([target[0] - off[0], target[1] - off[1], d.eef_pos()[2]], max_steps=100, tol=0.02, quiet=True)
        last, still = d.obj_pos(name)[2], 0
        for _ in range(260):
            d.goal_pos = d.goal_pos + np.array([0, 0, -0.004])
            d.step()
            z = d.obj_pos(name)[2]
            still = still + 1 if z > last - 0.0008 else 0
            last = z
            if still >= 8 and z < p0[2] + 0.20:
                break
        d.hold_here()
        d.set_gripper(False)
        d.wait(4)
        d.arm_line(d.eef_pos() + np.array([0, -0.05, 0.30]), speed=0.015, max_steps=60, tol=0.03, quiet=True)
        d.say(f"{name} in its drawer at {np.round(d.obj_pos(name), 3)}")
        self.home()
        d.wait(5)
        st = self.env._sense_flow()
        if drawer not in st["inside"][name] or name in st["held"]:
            raise Failed(f"the {name} did not end up in {drawer} (it is at {np.round(d.obj_pos(name), 3)})")
        self.close_drawer(drawer)

    def cabinet_spot(self, cab, name):
        """A free spot (x, y) on the floor of the open cabinet `cab` for `name` as it is held:
        behind the door that opens, nearest the middle of it."""
        side = float(np.sign(cab.handle_rel[0]))
        width = abs(float(cab.handle_rel[0]))
        xs = sorted((float(cab.hinge[0] + side * 0.05), float(cab.hinge[0] + side * (width - 0.03))))
        front = float(cab.hinge[1])
        bounds = (xs[0], xs[1], front + 0.07, front + 0.36)
        obstacles = self.items_in((xs[0] - 0.1, xs[1] + 0.1, front, front + 0.45, cab.floor - 0.01, cab.floor + 0.4), skip=(name,))
        prefer = (float(cab.hinge[0] + 0.25 * side), front + 0.15)
        return self.free_spot(self.footprint(name), bounds, obstacles, prefer)

    def rack_to_cabinet(self, name, cab):
        """Fetch a tool from the pulled-out dishwasher rack and set it down in the open overhead cabinet `cab`.

        The tool stays in the grip it was taken off the rack with (from above), so it goes
        into the cabinet hanging under the hand: in over the cabinet's front edge, along
        to a free spot of its floor, and down."""
        d = self.d
        self.home()
        self.lift_off_rack(name)
        xy = self.cabinet_spot(cab, name)
        if xy is None:
            raise Failed(f"no room for the {name} in {cab.name}")
        obj = self.env.objects[name]
        off = d.obj_pos(name) - d.eef_pos()
        self.drive(xy[0] - off[0] + 0.02, -1.0)
        d.torso_to(self.CAB_TORSO)
        d.wait(3)
        off = d.obj_pos(name) - d.eef_pos()
        R = d.goal_R.copy()
        lowest = float(np.min(self.object_points(name)[:, 2]))
        clearance = d.obj_pos(name)[2] - lowest  # from its origin down to its lowest point
        front = float(cab.hinge[1])
        z_in = cab.floor + clearance + 0.05
        d.arm_to([xy[0] - off[0], front - 0.20 - off[1], z_in - off[2] + 0.04], R, max_steps=160, tol=0.02, quiet=True)
        d.arm_line([xy[0] - off[0], front - 0.20 - off[1], z_in - off[2]], R, speed=0.012, max_steps=60, tol=0.015, quiet=True)
        d.arm_line([xy[0] - off[0], xy[1] - off[1], z_in - off[2]], R, speed=0.010, max_steps=90, tol=0.015, quiet=True)
        last, still = d.obj_pos(name)[2], 0
        for _ in range(60):
            d.goal_pos = d.goal_pos + np.array([0, 0, -0.003])
            d.step()
            z = d.obj_pos(name)[2]
            still = still + 1 if z > last - 0.0008 else 0
            last = z
            if still >= 6:
                break
        d.hold_here()
        d.set_gripper(False)
        d.wait(4)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.03]), R, speed=0.010, max_steps=20, tol=0.02, quiet=True)
        d.arm_line([d.eef_pos()[0], front - 0.24, d.eef_pos()[2]], R, speed=0.012, max_steps=80, tol=0.02, quiet=True)
        d.say(f"{name} in {cab.name} at {np.round(d.obj_pos(name), 3)}")
        self.carry(fwd=0.40)
        self.lower_torso()
        d.wait(5)
        st = self.env._sense_flow()
        if cab.name not in st["inside"][name] or name in st["held"]:
            raise Failed(f"the {name} did not end up in {cab.name} (it is at {np.round(d.obj_pos(name), 3)})")

    def stage_tools_home(self):
        """Out of the dishwasher again: whisk, knife and saucepan back to their drawers. The bowl lives in the dishwasher."""
        homes = self.homes()
        self.home()
        self.open_dishwasher()
        self.pull_rack(hook_x=self.rack_lane_x(2.07 + self.dw_shift()))
        for name in ("whisk", "knife", "saucepan", "bowl"):
            if homes[name] == "dishwasher":
                continue
            if self.is_cabinet(homes[name]):
                cab = self.open_cabinet(homes[name])
                self.rack_to_cabinet(name, cab)
                self.close_cabinet(cab)
            else:
                self.rack_to_drawer(name)
        self.home()
        self.push_rack_in()
        self.close_dishwasher()
        self.home()
        if not self.milestones()["tools_restored"]:
            st = self.env._sense()
            raise Failed(f"tools_restored did not latch: {[(n, sorted(st['inside'][n])) for n in ('bowl', 'whisk', 'saucepan', 'knife')]} open {sorted(st['open'])}")


FLOW_STAGES = (
    ("recipe_stowed", "查看配方卡：开柜、取出、看完放回、关门", "stage_recipe"),
    ("tools_left", "取出刀和打蛋器", "stage_tools_left"),
    ("flour_out", "取出面粉", "stage_flour_out"),
    ("saucepan_out", "小锅从抽屉拿到灶台", "stage_saucepan"),
    ("dishwasher_tools", "碗和挞模从洗碗机拿到台面", "stage_dishwasher_tools"),
    ("sugar_out", "取出糖", "stage_sugar_out"),
    ("ingredients_out", "从冰箱取出柠檬、黄油、蛋液", "stage_fridge"),
    ("cut", "切开黄油和柠檬", "stage_flow_cut"),
    ("crust_mixed", "面粉、糖各倒一部分进碗，放半块黄油，用打蛋器搅拌", "stage_crust_mix"),
    ("crust_in_pan", "把碗里的东西倒进挞模", "stage_crust_in_pan"),
    ("crust_loaded", "解锁烤箱，开门，拉出烤架，放入挞模，关门", "stage_crust_load"),
    ("crust_baked", "按配方卡的顺序拧开三个旋钮，再按相反顺序拧回", "stage_crust_bake"),
    ("crust_out", "再次解锁，取出挞模，关门", "stage_crust_out"),
    ("curd_mixed", "蛋液、糖倒进小锅，放入两半柠檬和另一半黄油，搅拌", "stage_curd_mix"),
    ("tart_filled", "把小锅里的酱倒进挞模", "stage_tart_fill"),
    ("tart_loaded", "再次解锁，挞模进烤箱，关门", "stage_tart_load"),
    ("tart_baked", "按同一顺序拧开旋钮，再反序拧回", "stage_tart_bake"),
    ("tart_out", "再次解锁，取出挞模，关门", "stage_tart_out"),
    ("ingredients_restored", "面粉、糖放回各自的柜子，蛋液放回冰箱", "stage_restore"),
    ("tools_washed", "碗、打蛋器、小锅、刀放进洗碗机，关门", "stage_wash"),
    ("tools_restored", "从洗碗机取出，各放回原来的抽屉", "stage_tools_home"),
)


def run(seed=1, video=None, every=6, verbose=True, actions_path=None, horizon=80000):
    import time

    from owb.scripts.lemon_tart_reference import Driver, FollowCamera, VideoSink
    from owb.tasks.lemon_tart_env import LemonTart

    kwargs = dict(has_renderer=False, has_offscreen_renderer=video is not None, use_camera_obs=False, seed=seed, flow="full", horizon=horizon)
    if video is not None:
        kwargs["renderer"] = "mujoco"
    env = LemonTart(**kwargs)
    env.reset()
    sink = recorder = None
    if video is not None:
        sink = VideoSink(video, 1280, 720, fps=20)
        recorder = FollowCamera(env, every=every, width=1280, height=720, sink=sink)

        def status(drv):
            done = [k for k, v in env.evaluator_state()["milestones"].items() if v]
            seconds = drv.steps / 20.0
            return (
                f"里程碑 {len(done)}/21（最近：{done[-1] if done else '-'}）   第 {drv.steps} 步"
                f"   仿真 {int(seconds // 60)}:{int(seconds % 60):02d}   机器人自己的动作"
            )

        sink.status = status
    driver = Driver(env, recorder, verbose=verbose)
    actions = []
    if actions_path is not None:
        step = env.step

        def logged(action):
            actions.append(np.array(action, dtype=np.float64))
            return step(action)

        env.step = logged
    chef = FullChef(driver)
    stages, error, started = [], None, time.time()
    reached = {}
    try:
        driver.wait(10)
        for label, title, method in FLOW_STAGES:
            if sink is not None:
                sink.title = title
            t0 = driver.steps
            driver.say(f"=== {label}")
            getattr(chef, method)()
            chef.check_doors()
            for name, value in env.evaluator_state()["milestones"].items():
                if value and name not in reached:
                    reached[name] = driver.steps
            stages.append({"stage": label, "steps": driver.steps - t0, "ends_at": driver.steps})
        driver.wait(20)
    except Failed as exc:
        error = str(exc)
        driver.say(f"FAILED: {error}")
    state = env.evaluator_state()
    summary = {
        "seed": seed,
        "horizon": horizon,
        "steps": driver.steps,
        "simulated_seconds": driver.steps / 20.0,
        "wall_seconds": round(time.time() - started, 1),
        "milestones": state["milestones"],
        "milestones_reached": sum(state["milestones"].values()),
        "milestone_first_seen_by_stage_end": reached,
        "success": bool(state["success"]),
        "homes": state["homes"],
        "knob_order": env.knob_state()["order"],
        "opens_during_restore": state["opens_during_restore"],
        "wrong_opens": state["wrong_opens"],
        "oven_lock": env.lock_state(),
        "bake": env.bake_state(),
        "stages": stages,
        "error": error,
        "renderer": "MuJoCo native offscreen renderer (no Cycles exporter for RoboCasa)" if video else None,
    }
    if sink is not None:
        sink.title = "完成：21 个里程碑全部达成，柠檬挞留在台面上" if summary["success"] else f"中止：{error or '检查未通过'}"
        frame = recorder.render()
        for _ in range(80):
            sink(frame, driver)
        sink.close()
        summary["video"] = str(video)
        summary["video_speed"] = every
    if actions_path is not None:
        np.savez_compressed(actions_path, actions=np.stack(actions), seed=seed)
        summary["actions"] = str(actions_path)
    env.close()
    return summary


def main():
    import argparse
    import json
    from pathlib import Path

    from owb.scripts.lemon_tart_reference import REPO

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=REPO / "videos" / "lemon-tart" / "lemon-tart-full.mp4")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--every", type=int, default=6, help="render every N-th control step")
    parser.add_argument("--summary", type=Path, default=REPO / "videos" / "lemon-tart" / "lemon-tart-full.json")
    parser.add_argument("--actions", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    summary = run(seed=args.seed, video=None if args.no_video else args.out, every=args.every, verbose=not args.quiet, actions_path=args.actions)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("steps", "success", "milestones_reached", "error")}, indent=2, ensure_ascii=False))
    return 0 if summary["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
