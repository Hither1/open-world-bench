"""Gate spike for the middle interface: rule-resolved interactions under running physics.

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_spike --seed 1 [--json out.json]

The middle interface (docs/middle-interface-panel.md, "middle_rules") lets the model
drive the base and resolves each interaction by rule: the state change is written
into the simulator (doors, racks, knobs, the oven button, cuts, grains, lumps),
carried things are attached kinematically to the gripper with their contents, and
then physics keeps running for the command's settle time. This spike checks, from
reset on one seed, that the real milestone predicates of `FlowTracker` still latch
that way, and that nothing (grains, halves, lumps, the tart pan) is lost:

- open the cabinet with the flour and the dishwasher with the bowl and the tart pan;
- take the flour bag (attached with its grains), drive it more than 1 m with base
  commands, pour one dose into the bowl, check the grain shares the tracker reads;
  likewise the sugar (into the bowl) and the egg (into the saucepan);
- cut the butter with the knife held, put one half in the bowl, stir with the whisk
  held until the dough appears, tip the dough into the tart pan;
- press the oven button, open the door, slide the rack out, put the pan in, slide
  the rack in, close the door; one knob turned out of turn (the oven resets the
  knobs, as for the skill), then the hidden order up and its reverse down;
- crust_mixed, crust_in_pan, crust_loaded, crust_baked (and butter_cut,
  knobs_zeroed) have to latch as in the skill oracle.

The sequence is scripted for seed 1's homes (an oracle's knowledge); the stances are
reached by base commands only, through `lemon_tart_model.Control`, one decision being
four control steps (0.2 s). Every interaction checks the reach rule of the panel
(planar distance from the base centre to the target point at most 0.9 m, 1.0 m for
doors, bearing within +-60 degrees) before it runs; the camera-ray part of the rule
is not checked here. This is a gate, not the interface: no model, no refusals beyond
what the sequence needs, no listing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import robosuite.utils.transform_utils as T

from owb.bench.baselines.lemon_tart_model import Control
from owb.bench.baselines.lemon_tart_skills import POUR_SHARE
from owb.scripts.lemon_tart_sensing_check import CONTAINERS, COUNTER_TOP, CUPS, Bench
from owb.tasks import lemon_tart_flow as flow
from owb.tasks import lemon_tart_lock as lock
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart import KNOB_ON

CONTROL_SECONDS = 0.05
DECISION_STEPS = 4  # one base decision: 0.2 simulated seconds, as in the other courses
# simulated seconds of physics after a rule-applied change (the panel's settle times)
SETTLE = {"turn": 0.6, "press": 0.4, "tip": 1.5, "pour": 2.0, "refusal": 0.2}
SETTLE_DEFAULT = 1.0
REACH = 0.9  # base centre to the target point, planar, metres
REACH_DOOR = 1.0
BEARING = math.radians(60)
LANE_Y = -1.30  # long drives run along this line, clear of the open dishwasher door
STANCE_Y = -0.95
DRAWER_Y = -1.45  # in front of a drawer: it slides out towards the base
# the knob levels of the turn skill (lemon_tart_oven_lock.LockChef, lemon_tart_reference.Chef)
KNOB_UP = KNOB_ON + 0.15
KNOB_UP_TIME = KNOB_ON + 0.25
KNOB_DOWN = 0.03
HALF_APART = 0.024  # a cut slides the second half this far along the seam normal
CARRY_DROP = 0.10  # a carried thing hangs this far below the gripper site
DW_DOOR = "dishwasher_main_group_door_joint"
DW_RACK = "dishwasher_main_group_rack1_joint"
OVEN_RACK = "toaster_oven_main_group_rack0_joint"
ROBOT_PREFIXES = ("robot0_", "mobilebase0_", "gripper0_")


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def wxyz(R):
    return T.convert_quat(T.mat2quat(np.asarray(R)), to="wxyz")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class GateFailure(AssertionError):
    pass


class Spike:
    def __init__(self, seed, pour_mode="packed", verbose=True):
        from owb.scripts.lemon_tart_skill_oracle import make_env

        self.env = env = make_env(seed)
        self.sim, self.m, self.d = env.sim, env.sim.model, env.sim.data
        self.bench = Bench(env)
        self.ctl = Control(env)
        self.verbose = verbose
        self.pour_mode = pour_mode
        self.held = None  # the carry: dict(name, joint, rel_R, contents, geoms)
        self.pins = {}  # extra kinematic pins for a while: name -> callable writing qpos
        self.steps = 0
        self.decisions = {"base": 0, "interaction": 0}
        self.records = []
        self.latched = {}
        self.max_penetration = 0.0
        self.total = {ing: len(pts) for ing, pts in env.prep.grain_positions().items()}
        raw = env._pre_action

        def pre_action(action, policy_step=False):
            raw(action, policy_step)
            self._pin()

        env._pre_action = pre_action
        self.oven_rack_rest = self._rack_body_pos(OVEN_RACK)
        self._done_before = {k for k, v in env.tracker.done.items() if v}
        self._warnings = self._bad_warnings()

    def _bad_warnings(self):
        """MuJoCo's instability counters: a bad qacc resets the whole mjData (the robot jumps to its
        model origin), which must never pass silently."""
        import mujoco

        w = self.d._data.warning
        return tuple(int(w[k].number) for k in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQVEL,
                                                   mujoco.mjtWarning.mjWARN_BADQPOS))

    # ------------------------------------------------------------------ simulator access
    def say(self, text):
        if self.verbose:
            print(text, flush=True)

    def joint(self, name):
        return float(self.d.qpos[self.m.get_joint_qpos_addr(name)])

    def set_joint(self, name, value):
        self.d.qpos[self.m.get_joint_qpos_addr(name)] = value
        self.d.qvel[self.m.get_joint_qvel_addr(name)] = 0.0

    def top(self, name):
        return float(self.m.jnt_range[self.m.joint_name2id(name)][1])

    def pose(self, body_id):
        return np.array(self.d.body_xpos[body_id]), np.array(self.d.body_xmat[body_id]).reshape(3, 3)

    def obj_pose(self, name):
        return self.pose(self.env.obj_body_id[name])

    def sense(self):
        self.env._flow_state_at = None
        return self.env._sense_flow()

    def _free_qadr(self, joint):
        return self.m.get_joint_qpos_addr(joint)[0], self.m.get_joint_qvel_addr(joint)[0]

    def write_free(self, joint, pos, R):
        a, v = self._free_qadr(joint)
        self.d.qpos[a : a + 3] = pos
        self.d.qpos[a + 3 : a + 7] = wxyz(R)
        self.d.qvel[v : v + 6] = 0.0

    def write_grain(self, ingredient, i, point):
        for axis, value in zip("xyz", point):
            j = f"{ingredient}_grain_{i}_{axis}"
            self.d.qpos[self.m.get_joint_qpos_addr(j)] = value
            self.d.qvel[self.m.get_joint_qvel_addr(j)] = 0.0

    def _rack_body_pos(self, joint):
        return np.array(self.d.body_xpos[self.m.jnt_bodyid[self.m.joint_name2id(joint)]])

    def robot_penetration(self):
        """Deepest contact between a robot geom and anything else (metres, positive)."""
        mm = self.m._model
        worst = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            names = [self.m.body_id2name(mm.geom_bodyid[g]) or "" for g in (c.geom1, c.geom2)]
            robot = [n.startswith(ROBOT_PREFIXES) for n in names]
            if any(robot) and not all(robot) and not any("floor" in n for n in names):
                worst = max(worst, -float(c.dist))
        return worst

    # ------------------------------------------------------------------ contents and carrying
    def _body_geoms(self, body_id):
        mm = self.m._model
        root = mm.body_rootid[body_id]
        return [g for g in range(mm.ngeom) if mm.body_rootid[mm.geom_bodyid[g]] == root]

    def lump_centre(self, lump):
        return np.array(self.d.body_xpos[self.m.body_name2id(lump)])

    def contents(self, name):
        """What travels with `name`: grains, halves and lumps, in its own frame."""
        env, b = self.env, self.bench
        p, R = self.obj_pose(name)
        grains = []
        for ing, pts in env.prep.grain_positions().items():
            if name in CONTAINERS:
                mask = b.in_container(pts, name) if ing == name else np.zeros(len(pts), bool)
            elif name in CUPS:
                mask = env._in_vessel(pts, name, 0.03)
            else:
                mask = np.zeros(len(pts), bool)
            grains += [(ing, int(i), R.T @ (pts[i] - p)) for i in np.flatnonzero(mask)]
        free = []  # (joint, body id, local pos, local R)
        if name in CUPS:
            for piece, c in b.piece_centres().items():
                if env._in_vessel(c[None], name, 0.10)[0]:
                    free.append(self._free_entry(b._piece_joint(piece), p, R))
            for lump in flow.BLOBS:
                if env._in_vessel(self.lump_centre(lump), name, 0.06)[0]:
                    free.append(self._free_entry(f"{lump}_joint", p, R))
        if name == "tart_pan":
            lumps = self.sense()["lumps"]
            free += [self._free_entry(f"{lump}_joint", p, R) for lump, where in lumps.items() if where == "tart_pan"]
        if name in prep.CUTTABLE and not env.prep.cut[name]:
            free.append(self._free_entry(f"{name}_half_b_joint", p, R))
        return grains, free

    def _free_entry(self, joint, p, R):
        body = int(self.m.jnt_bodyid[self.m.joint_name2id(joint)])
        q, Rq = self.pose(body)
        return joint, body, R.T @ (q - p), R.T @ Rq

    def _apply_contents(self, grains, free, p, R):
        for ing, i, local in grains:
            self.write_grain(ing, i, p + R @ local)
        for joint, body, local, Rl in free:
            self.write_free(joint, p + R @ local, R @ Rl)

    def move_with_contents(self, name, pos, R, joint=None):
        """Set a thing's pose; what is in it moves along (grains, halves, lumps)."""
        grains, free = self.contents(name)
        self.write_free(joint or self.bench._joint(name), pos, R)
        self._apply_contents(grains, free, pos, R)
        self.sim.forward()

    def _contacts_off(self, geoms):
        mm = self.m._model
        saved = {g: (int(mm.geom_contype[g]), int(mm.geom_conaffinity[g])) for g in geoms}
        for g in geoms:
            mm.geom_contype[g] = 0
            mm.geom_conaffinity[g] = 0
        return saved

    def _contacts_on(self, saved):
        mm = self.m._model
        for g, (ct, ca) in saved.items():
            mm.geom_contype[g] = ct
            mm.geom_conaffinity[g] = ca

    def carry_pose(self):
        """Where a carried thing is: under the gripper site, turned with the base."""
        h = self.held
        p = self.ctl.eef_pos() + np.array([0.0, 0.0, -CARRY_DROP])
        return p, rz(self.ctl.base_yaw()) @ h["rel_R"]

    def attach(self, name, joint, body_id):
        """Take `name` into the hand, upright, with its contents; contacts off while held."""
        p, R = self.pose(body_id)
        if name in prep.CUTTABLE or name in self.env.objects:
            grains, free = self.contents(name) if name in self.env.objects else ([], [])
        else:
            grains, free = [], []
        # held upright; the contents keep their place in the thing's own frame, so they
        # turn with it (and a welded uncut half stays exactly on its weld)
        upright = rz(yaw_of(R))
        geoms = list(self._body_geoms(body_id))
        for ing, i, _ in grains:
            geoms.append(self.m.geom_name2id(f"{ing}_grain_{i}_g"))
        for _, b, _, _ in free:
            geoms += self._body_geoms(b)
        self.held = dict(name=name, joint=joint, body=body_id, grains=grains, free=free,
                         rel_R=rz(-self.ctl.base_yaw()) @ upright, saved=self._contacts_off(geoms))
        if name in prep.CUTTABLE and not self.env.prep.cut[name]:
            # both halves are pinned together; their stiff weld between two pinned bodies
            # makes MuJoCo's accelerations blow up, so it rests while carried
            self._weld(name, False)
            self.held["weld"] = name
        self._pin()
        self.sim.forward()

    def release(self, pos, R):
        """Set the held thing down at (pos, R) with its contents; contacts back on."""
        h = self.held
        self.write_free(h["joint"], pos, R)
        self._apply_contents(h["grains"], h["free"], pos, R)
        self.held = None
        self._contacts_on(h["saved"])
        if h.get("weld") and not self.env.prep.cut[h["weld"]]:
            self._weld(h["weld"], True)
        self.sim.forward()

    def _weld(self, name, on):
        import mujoco

        eq = mujoco.mj_name2id(self.m._model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{name}_weld")
        self.d._data.eq_active[eq] = 1 if on else 0

    def drop_content(self, keep):
        """Remove grains or free bodies from the carry (they have been poured or tipped out)."""
        h = self.held
        gone_g = [g for g in h["grains"] if not keep(("grain", g[0], g[1]))]
        gone_f = [f for f in h["free"] if not keep(("free", f[0]))]
        h["grains"] = [g for g in h["grains"] if keep(("grain", g[0], g[1]))]
        h["free"] = [f for f in h["free"] if keep(("free", f[0]))]
        geoms = [self.m.geom_name2id(f"{ing}_grain_{i}_g") for ing, i, _ in gone_g]
        for _, b, _, _ in gone_f:
            geoms += self._body_geoms(b)
        self._contacts_on({g: h["saved"].pop(g) for g in geoms if g in h["saved"]})

    def _pin(self):
        if self.held is not None:
            p, R = self.carry_pose()
            h = self.held
            self.write_free(h["joint"], p, R)
            self._apply_contents(h["grains"], h["free"], p, R)
        for fn in list(self.pins.values()):
            fn()

    # ------------------------------------------------------------------ time
    def _steps(self, n, base=(0.0, 0.0, 0.0)):
        self.ctl.begin(dict(arm_move=[0, 0, 0], arm_rotate=[0, 0, 0], torso=0.0, base=list(base), gripper="open"))
        for _ in range(n):
            self.env.step(self.ctl.native())
            self.steps += 1
            bad = self._bad_warnings()
            if bad != self._warnings:
                raise GateFailure(f"the simulation went unstable at control step {self.steps} (MuJoCo warnings {bad})")
            self.max_penetration = max(self.max_penetration, self.robot_penetration())
            done = {k for k, v in self.env.tracker.done.items() if v}
            for k in sorted(done - self._done_before):
                self.latched[k] = dict(step=self.steps, decision=sum(self.decisions.values()),
                                       seconds=round(float(self.d.time), 2))
                self.say(f"    LATCH {k} at control step {self.steps}")
            self._done_before = done

    def settle(self, command):
        self._steps(int(round(SETTLE.get(command, SETTLE_DEFAULT) / CONTROL_SECONDS)))

    # ------------------------------------------------------------------ the base
    def base_xy(self):
        return self.ctl.base_pos()[:2]

    def drive_to(self, x, y, yaw=math.pi / 2, tol=0.04, yaw_tol=0.06, max_decisions=300):
        """Base commands only, one 0.2 s decision at a time, closed loop on the base pose."""
        start, travelled = self.base_xy().copy(), 0.0
        for _ in range(max_decisions):
            p = self.base_xy()
            R = self.ctl.base_R()[:2, :2]
            err = R.T @ (np.array([x, y]) - p)
            yerr = wrap(yaw - self.ctl.base_yaw())
            if np.linalg.norm(err) < tol and abs(yerr) < yaw_tol:
                break
            cmd = np.zeros(3)
            for k in range(2):
                v = float(np.clip(err[k] / 0.25, -1.0, 1.0))
                if abs(err[k]) > 0.6 * tol and abs(v) < 0.35:
                    v = math.copysign(0.35, v)
                cmd[k] = v
            t = float(np.clip(yerr / 0.4, -1.0, 1.0))
            if abs(yerr) > 0.6 * yaw_tol and abs(t) < 0.35:
                t = math.copysign(0.35, t)
            cmd[2] = t
            before = self.base_xy().copy()
            self._steps(DECISION_STEPS, base=cmd)
            self.decisions["base"] += 1
            travelled += float(np.linalg.norm(self.base_xy() - before))
        else:
            raise GateFailure(f"base did not reach ({x:.2f}, {y:.2f}): at {np.round(self.base_xy(), 3)}")
        self._steps(1)  # the base command is zero again
        return travelled

    def go(self, x, y=STANCE_Y):
        """Back out to the lane, along it, then in to the stance."""
        p = self.base_xy()
        travelled = 0.0
        if abs(p[0] - x) > 0.10:
            if p[1] > LANE_Y + 0.05:
                travelled += self.drive_to(p[0], LANE_Y)
            travelled += self.drive_to(x, LANE_Y)
        travelled += self.drive_to(x, y)
        return travelled

    def reach(self, point, door=False):
        p = self.base_xy()
        v = np.asarray(point[:2]) - p
        dist = float(np.linalg.norm(v))
        bearing = wrap(math.atan2(v[1], v[0]) - self.ctl.base_yaw())
        ok = dist <= (REACH_DOOR if door else REACH) and abs(bearing) <= BEARING
        return ok, dist, math.degrees(bearing)

    # ------------------------------------------------------------------ one interaction
    def act(self, command, target, point, fn, door=False, settle=None):
        ok, dist, bearing = self.reach(point, door)
        if not ok:
            raise GateFailure(f"{command} {target}: out of reach ({dist:.2f} m, {bearing:.0f} deg)")
        before = len(self.latched)
        result = fn()
        self.sim.forward()
        pen_now = self.robot_penetration()
        self.decisions["interaction"] += 1
        self.settle(settle or command)
        rec = dict(i=len(self.records), command=command, target=target, reach_m=round(dist, 3),
                   bearing_deg=round(bearing, 1), penetration_after_change_m=round(pen_now, 4),
                   latched=list(self.latched)[before:], step=self.steps, seconds=round(float(self.d.time), 2))
        if result:
            rec["result"] = result
        self.records.append(rec)
        self.say(f"[{rec['i']:2d}] {command} {target}: reach {dist:.2f} m {bearing:+.0f} deg, "
                 f"pen {pen_now * 1000:.1f} mm{', ' + str(result) if result else ''}"
                 f"{'  latched ' + str(rec['latched']) if rec['latched'] else ''}")
        if pen_now > 0.02:
            raise GateFailure(f"{command} {target}: the change put the robot {pen_now * 1000:.0f} mm into something")
        return result

    # ------------------------------------------------------------------ rules
    def door_point(self, place):
        env = self.env
        if place == "fridge":
            fx = env.fridge
        elif place == "dishwasher":
            fx = env.dishwasher
        elif place == "toaster_oven":
            fx = env.toaster_oven
        else:
            fx = env._storage(place)
        pos, size = np.asarray(fx.pos, float), np.asarray(fx.size, float)
        return pos + np.array([0.0, -0.5 * size[1], 0.0])

    def open(self, place):
        assert self.held is None, "open needs an empty hand"
        env, b = self.env, self.bench

        def fn():
            if place == "dishwasher":
                env.dishwasher.open_door(env)
                self.sim.forward()
                self.slide_rack(DW_RACK, self.top(DW_RACK), "dishwasher")
            elif place == "toaster_oven":
                if env.oven_lock.locked:
                    return "oven door locked"
                env.toaster_oven.open_door(env)
            else:
                b._door(place, True)
            self.sim.forward()

        return self.act("open", place, self.door_point(place), fn, door=True)

    def close(self, place):
        assert self.held is None, "close needs an empty hand"
        env, b = self.env, self.bench

        def fn():
            if place == "dishwasher":
                self.slide_rack(DW_RACK, 0.0, "dishwasher")
                env.dishwasher.close_door(env)
            elif place == "toaster_oven":
                if self.joint(OVEN_RACK) > 0.02:
                    return "blocked: the rack is out"
                env.toaster_oven.close_door(env)
            else:
                b._door(place, False)
            self.sim.forward()

        return self.act("close", place, self.door_point(place), fn, door=True)

    def slide_rack(self, joint, value, place):
        """Slide a rack; what stands on it rides along."""
        st = self.sense()
        riders = [n for n in self.env.objects if place in st["inside"].get(n, ())]
        riders += [n for n in self.env.objects if n not in riders and self._touches_body(n, joint)]
        before = self._rack_body_pos(joint)
        self.set_joint(joint, value)
        self.sim.forward()
        delta = self._rack_body_pos(joint) - before
        for n in riders:
            if self.held is not None and self.held["name"] == n:
                continue
            p, R = self.obj_pose(n)
            self.move_with_contents(n, p + delta, R)
        return riders

    def _touches_body(self, item, joint):
        mm = self.m._model
        rack = int(mm.jnt_bodyid[self.m.joint_name2id(joint)])
        root = self.m.body_name2id(self.env.objects[item].root_body)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            roots = {int(mm.body_rootid[mm.geom_bodyid[g]]) for g in (c.geom1, c.geom2)}
            bodies = {int(mm.geom_bodyid[g]) for g in (c.geom1, c.geom2)}
            if root in roots and rack in bodies:
                return True
        return False

    def slide(self, out):
        assert self.held is None, "slide needs an empty hand"

        def fn():
            if self.env.oven_lock.door_angle() < 0.9:
                return "the oven door is closed"
            riders = self.slide_rack(OVEN_RACK, self.top(OVEN_RACK) if out else 0.0, "toaster_oven")
            return f"riders {riders}" if riders else None

        return self.act("slide", "oven_rack", self.door_point("toaster_oven"), fn, door=True)

    def press(self):
        assert self.held is None, "press needs an empty hand"
        adr = self.m.get_joint_qpos_addr(lock.BUTTON_JOINT)
        point = np.array(self.d.body_xpos[self.m.body_name2id("oven_lock_button")])

        def fn():
            # the button is held in for four control steps (a push), then let go
            def hold():
                self.d.qpos[adr] = lock.BUTTON_TRAVEL
                self.d.qvel[self.m.get_joint_qvel_addr(lock.BUTTON_JOINT)] = 0.0

            self.pins["button"] = hold
            self._steps(DECISION_STEPS)
            del self.pins["button"]

        before = dict(self.env.lock_state())
        self.act("press", "oven_button", point, fn)
        after = self.env.lock_state()
        return after["unlock_presses"] - before["unlock_presses"]

    def take(self, name, piece=None):
        """take(X): X into the hand (with its contents)."""
        assert self.held is None, "take needs an empty hand"
        b = self.bench
        if piece is None:
            joint, body = b._joint(name), self.env.obj_body_id[name]
            point = self.obj_pose(name)[0]
        else:
            joint = b._piece_joint(piece)
            body = int(self.m.jnt_bodyid[self.m.joint_name2id(joint)])
            point = b.piece_centres()[piece]

        def fn():
            self.attach(piece or name, joint, body)
            if piece is not None:
                self.held["piece"] = True

        return self.act("take", piece or name, point, fn)

    def _clear_spot(self, xy, half_held):
        """The first other thing whose footprint (planar box, as it lies) overlaps the held
        thing's footprint at `xy`, with 1 cm to spare; None if the spot is free."""
        held = self.held["name"] if self.held else None
        for n, obj in self.env.objects.items():
            if n == held:
                continue
            p, R = self.obj_pose(n)
            half = 0.5 * np.abs(R[:2, :2]) @ np.asarray(obj.size[:2], float)
            if np.all(np.abs(p[:2] - xy) < half + half_held + 0.01) and COUNTER_TOP - 0.02 < p[2] < COUNTER_TOP + 0.3:
                return n
        return None

    def put_counter(self, xy, bottom=COUNTER_TOP - 0.001):
        assert self.held is not None, "put needs something held"
        h = self.held
        name = h["name"]
        obj = self.env.objects[name]

        def fn():
            _, R = self.carry_pose()
            in_the_way = self._clear_spot(np.asarray(xy), 0.5 * np.abs(R[:2, :2]) @ np.asarray(obj.size[:2], float))
            if in_the_way:
                raise GateFailure(f"put {name} at {xy}: the spot is taken by the {in_the_way}")
            centre = np.array([xy[0], xy[1], bottom]) - R @ np.asarray(obj.bottom_offset, float)
            self.release(centre, R)
            gap = float(np.linalg.norm(self.ctl.eef_pos() - self.obj_pose(name)[0]))
            return f"hand {gap:.2f} m away"

        return self.act("put", f"{name} -> counter {tuple(np.round(xy, 2))}", np.array([xy[0], xy[1], COUNTER_TOP]), fn)

    def put_on(self, xy_z, label):
        """Put the held thing with its bottom at a given point (a rack, the stove)."""
        h = self.held
        name = h["name"]
        obj = self.env.objects[name]

        def fn():
            _, R = self.carry_pose()
            centre = np.asarray(xy_z, float) - R @ np.asarray(obj.bottom_offset, float)
            self.release(centre, R)

        return self.act("put", f"{name} -> {label}", np.asarray(xy_z, float), fn)

    def put_piece(self, vessel):
        """put(vessel) with a half held: the half goes in, upright, on the vessel's floor."""
        h = self.held
        piece = h["name"]

        def fn():
            floor = self.bench.floor(vessel) + np.array([0.0, 0.0, 0.016])
            name = piece.replace("_half_b", "")
            offset = prep.HALF_CENTRE[name] * (1 if piece.endswith("_half_b") else -1)
            _, R = self.carry_pose()
            self.release(floor - R @ offset, R)

        return self.act("put", f"{piece} -> {vessel}", self.obj_pose(vessel)[0], fn)

    def pour(self, vessel):
        """pour(Y) with a container held: one dose (the skill's POUR_SHARE) goes into Y."""
        h = self.held
        name = h["name"]
        env = self.env

        def fn():
            pts = env.prep.grain_positions()[name]
            left = [i for ing, i, _ in h["grains"] if ing == name]
            n = int(round(POUR_SHARE[name] * len(pts)))
            if n >= len(left):
                return "nothing pours that way (empty)"
            take = left[:n]
            if self.pour_mode == "bench":
                self.bench.pour(name, vessel, POUR_SHARE[name])
                moved = set(take)  # Bench.pour takes the first n grains still inside
            else:
                self._pack_grains(name, take, vessel)
                moved = set(take)
            self.drop_content(lambda e: not (e[0] == "grain" and e[1] == name and e[2] in moved))
            return f"{len(moved)} of {len(pts)} grains"

        return self.act("pour", f"{name} -> {vessel}", self.obj_pose(vessel)[0], fn)

    def _pack_grains(self, ingredient, indices, vessel):
        """Lay the dose into the cup on its real inner surface: columns on a grid (one grain
        pitch apart, so no two grains overlap), each column's floor found by a ray down onto
        the vessel's collision geoms, filled layer by layer from the lowest. (Grains set at
        the mesh's outer bottom, as Bench.pour does, start inside the bowl's thick base and
        are thrown out as soon as physics runs.)"""
        import mujoco

        env = self.env
        pos, R, radius, bottom, rim = env._vessel_frame(vessel)
        up = R[:, 2]
        r = prep.GRAIN_RADIUS
        pitch = 2 * r + 0.0015
        root = self.m.body_name2id(env.objects[vessel].root_body)
        mm, dd = self.m._model, self.d._data
        geomid = np.zeros(1, np.int32)
        groups = np.ones(6, np.uint8)  # every group: the vessel's visual mesh marks its inner wall too
        columns = []
        span = np.arange(-radius, radius + 1e-9, pitch)
        for a in span:
            for c in span:
                if math.hypot(a, c) > radius - r - 0.004:
                    continue
                floor = self._column_floor(pos, R, (a, c), bottom, rim, root, groups, geomid)
                if floor is not None:
                    columns.append((float(floor @ up), math.hypot(a, c), floor))
        columns.sort(key=lambda col: (col[0], col[1]))
        spots = []
        for k in range(12):
            for height, _, floor in columns:
                spot = floor + up * (r + 0.004 + k * pitch)
                if (spot - pos) @ up < rim - r:
                    spots.append(spot)
        spots.sort(key=lambda p: float(p @ up))
        if len(spots) < len(indices):
            raise GateFailure(f"pour {ingredient}: room for {len(spots)} grains in the {vessel}, {len(indices)} poured")
        for i, spot in zip(indices, spots):
            self.write_grain(ingredient, i, spot)
        self.sim.forward()

    def _column_floor(self, pos, R, ac, bottom, rim, root, groups, geomid):
        """Where a grain column at (a, c) of the cup's frame stands: the first surface of the
        vessel under it, its visual mesh included (the saucepan's convex collision pieces are
        not hit by rays at all, so its inner wall is only seen on the visual mesh; a column
        laid where the wall is gets its grain thrown out of the pan). Grains (already poured,
        or in the held container) and anything above the rim (the hand, the held container)
        are looked through. A hit of something else at the cup's bottom level (the stove under
        the saucepan), or nothing at all, gives the bottom plane itself; something else inside
        the cup above its bottom: no column."""
        import mujoco

        mm, dd = self.m._model, self.d._data
        up = R[:, 2]
        start = pos + R @ np.array([ac[0], ac[1], rim + 0.05])
        plane = pos + R @ np.array([ac[0], ac[1], bottom])
        for _ in range(64):
            dist = mujoco.mj_ray(mm, dd, start, -up, groups, 1, -1, geomid)
            if dist < 0:
                return plane
            hit = start - up * dist
            height = float((hit - pos) @ up)
            g = geomid[0]
            mine = mm.body_rootid[mm.geom_bodyid[g]] == root
            if mine and mm.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                return hit
            if mine or height > rim or "_grain_" in (mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, g) or ""):
                # the vessel's region boxes, grains, or something above the cup
                start = hit - up * 1e-4
                continue
            return plane if height <= bottom + 0.003 else None
        return None

    def cut(self, name):
        """cut(X) with the knife held: the weld lets go and the halves part."""
        assert self.held is not None and self.held["name"] == "knife", "cut needs the knife held"

        def fn():
            self.env.prep._set_cut(name, True)
            _, R = self.obj_pose(name)
            self.bench.shift_piece(f"{name}_half_b", R[:, 1] * HALF_APART + np.array([0, 0, 0.001]))

        return self.act("cut", name, self.obj_pose(name)[0], fn)

    def stir(self, vessel):
        """stir(Y) with the whisk held: it stands head down in the cup for the settle time."""
        assert self.held is not None and self.held["name"] == "whisk", "stir needs the whisk held"
        joint = self.bench._joint("whisk")
        pos, R, radius, bottom, rim = self.env._vessel_frame(vessel)
        floor = pos + R @ np.array([0.0, 0.0, bottom])
        head_down = T.quat2mat(T.convert_quat(np.asarray(prep_head_down()), to="xyzw"))

        def fn():
            held = self.held
            self.held = None  # pinned in the cup instead of to the hand while stirring
            self.pins["whisk"] = lambda: self.write_free(joint, floor + np.array([0.0, 0.0, 0.15]), head_down)
            self._pin()
            self.settle("stir")
            del self.pins["whisk"]
            self.held = held
            self._pin()

        return self.act("stir", vessel, pos, fn, settle="refusal")

    def tip(self, vessel):
        """tip(Y) with a vessel held: the lump in it goes out onto Y (the tart pan)."""
        h = self.held
        lumps = [f[0][: -len("_joint")] for f in h["free"] if f[0].endswith("_joint") and f[0][:-6] in flow.BLOBS]

        def fn():
            if not lumps:
                return "nothing in it"
            for lump in lumps:
                self.bench.lump_into_pan(lump)
            self.drop_content(lambda e: not (e[0] == "free" and e[1][:-6] in lumps))
            return f"tipped {lumps}"

        return self.act("tip", f"{h['name']} -> {vessel}", self.obj_pose(vessel)[0], fn)

    def turn(self, knob, up):
        assert self.held is None, "turn needs an empty hand"
        env = self.env
        order = env.knob_order
        point = env.toaster_oven.pos  # the knobs are on the oven's front
        chef_point = np.asarray(point, float) + np.array([0.0, -0.5 * env.toaster_oven.size[1], 0.0])

        def fn():
            free = order.free(knob) if up else order.free_down(knob)
            if not free:
                order.trip(knob)
                back = "back to off" if order.last_reset == "off" else "back on"
                return f"the knob would not turn {'up' if up else 'down'}, and all three knobs went {back}"
            value = (KNOB_UP_TIME if knob == "time" else KNOB_UP) if up else KNOB_DOWN
            getattr(env.toaster_oven, {"function": "set_function", "temperature": "set_temperature",
                                       "time": "set_time"}[knob])(env, value)
            return f"{knob} at {order.value(knob):.2f}"

        return self.act("turn", f"{knob} {'up' if up else 'down'}", chef_point, fn, door=True)

    # ------------------------------------------------------------------ checks
    def grains(self):
        s = self.sense()
        return {k: {p: round(f, 3) for p, f in v.items()} for k, v in s["grains"].items()}

    def grain_census(self):
        """Every grain of every ingredient: in its container, in a vessel, parked by the baker, or lost."""
        env, b = self.env, self.bench
        out = {}
        for ing, pts in env.prep.grain_positions().items():
            kept = b.in_container(pts, ing)
            bowl = env._in_vessel(pts, "bowl", 0.03)
            pan = env._in_vessel(pts, "saucepan", 0.03)
            parked = pts[:, 2] < -1.0
            lost = ~(kept | bowl | pan | parked)
            out[ing] = dict(kept=int(kept.sum()), bowl=int(bowl.sum()), saucepan=int(pan.sum()),
                            parked=int(parked.sum()), lost=int(lost.sum()), total=len(pts))
            if lost.any():
                out[ing]["lost_at"] = np.round(pts[lost][:3], 3).tolist()
        return out

    def check(self, cond, label, failures, detail=""):
        self.say(f"  check {'ok  ' if cond else 'FAIL'} {label}{(': ' + str(detail)) if detail else ''}")
        if not cond:
            failures.append(f"{label}: {detail}")


def prep_head_down():
    from owb.scripts.lemon_tart_sensing_check import HEAD_DOWN

    return HEAD_DOWN


def run(seed=1, pour_mode="packed", verbose=True):
    t0 = time.time()
    s = Spike(seed, pour_mode=pour_mode, verbose=verbose)
    env = s.env
    homes = env.homes
    order = list(env.knob_order.order)
    failures = []
    checks = {}
    s.say(f"seed {seed}: homes {homes}\nknob order {order}; base at {np.round(s.base_xy(), 3)}")
    assert homes["flour"] == "cab_main_main_group" and homes["bowl"] == "dishwasher", "the script is for seed 1's homes"

    # ---- the fridge: egg and butter out
    s.open("fridge")
    s.take("egg")
    s.put_counter((4.10, -0.53))
    s.take("butter")
    s.put_counter((3.92, -0.52))
    s.close("fridge")

    # ---- the dishwasher: bowl and tart pan out
    s.go(2.07, LANE_Y)
    s.open("dishwasher")
    s.take("bowl")
    s.go(3.64)
    s.put_counter((3.64, -0.45))
    s.go(2.07, LANE_Y)
    s.take("tart_pan")
    s.go(3.88)
    s.put_counter((3.88, -0.26))
    s.go(2.07, LANE_Y)
    s.close("dishwasher")

    # ---- flour: carried more than 1 m, one dose into the bowl
    s.go(2.25)
    s.open(homes["flour"])
    s.take("flour")
    kept0 = s.grain_census()["flour"]["kept"]
    travelled = s.go(3.64)
    kept1 = s.grain_census()["flour"]["kept"]
    checks["flour_carry"] = dict(base_travel_m=round(travelled, 3), grains_in_bag_before=kept0, after=kept1)
    s.check(travelled >= 1.0 and kept1 == kept0, "flour carried >= 1 m with all its grains", failures,
            checks["flour_carry"])
    s.pour("bowl")
    g = s.grains()["flour"]
    checks["flour_pour"] = g
    s.check(g["bowl"] >= flow.POURED and g["kept"] >= flow.KEPT, "flour dose in the bowl (tracker shares)",
            failures, g)
    c = s.grain_census()["flour"]
    s.check(c["lost"] == 0, "no flour grain thrown out by the pour (after its 2 s settle)", failures, c)
    travelled = s.go(1.80)
    s.put_counter((1.80, -0.50))
    s.go(2.25)
    s.close(homes["flour"])

    # ---- sugar
    s.go(0.50)
    s.open(homes["sugar"])
    s.take("sugar")
    travelled = s.go(3.64)
    s.pour("bowl")
    g = s.grains()["sugar"]
    checks["sugar_pour"] = dict(g, base_travel_m=round(travelled, 3))
    s.check(g["bowl"] >= flow.POURED and g["kept"] >= flow.KEPT, "sugar dose in the bowl", failures, g)
    c = s.grain_census()["sugar"]
    s.check(c["lost"] == 0, "no sugar grain thrown out by the pour (after its 2 s settle)", failures, c)
    s.go(1.95)
    s.put_counter((1.95, -0.50))
    st = s.sense()
    s.check({"flour", "sugar"} <= st["on_counter"], "flour and sugar stand on the counter", failures,
            sorted(st["on_counter"]))

    # ---- knife: cut the butter, one half into the bowl
    s.go(0.50)
    s.close(homes["sugar"])
    s.go(0.50, DRAWER_Y)
    s.open(homes["knife"])
    s.take("knife")
    s.go(3.92)
    s.cut("butter")
    s.check("butter_cut" in s.latched, "butter_cut latched", failures)
    s.go(3.66)
    s.put_counter((3.66, -0.12))
    s.go(3.92)
    s.take("butter", piece="butter_half_b")
    s.go(3.64)
    s.put_piece("bowl")
    halves = s.sense()["halves"]["butter"]
    s.check(halves[1] == "bowl", "butter half in the bowl", failures, halves)

    # ---- whisk: stir until the dough appears
    s.go(0.50, DRAWER_Y)
    s.close(homes["knife"])
    s.open(homes["whisk"])
    s.take("whisk")
    s.go(3.64)
    census_before_stir = s.grain_census()
    s.stir("bowl")
    s.check("crust_mixed" in s.latched, "crust_mixed latched", failures)
    lumps = s.sense()["lumps"]
    s.check(lumps["dough"] == "bowl", "the dough appears in the bowl once the whisk is out", failures, lumps)
    s.go(2.10)
    s.put_counter((2.10, -0.45))

    # ---- tip the dough into the tart pan
    s.go(3.64)
    s.take("bowl")
    s.go(3.88)
    s.tip("tart_pan")
    s.check("crust_in_pan" in s.latched, "crust_in_pan latched", failures, s.sense()["lumps"])
    s.go(3.64)
    s.put_counter((3.64, -0.45))
    s._steps(20)
    s.check(s.sense()["lumps"]["dough"] == "tart_pan", "dough still in the tart pan after 1 s more", failures)

    # ---- the oven
    ov = env.toaster_oven
    oven_x = float(ov.pos[0])
    s.go(oven_x, -1.10)
    said = s.open("toaster_oven")
    s.check(said == "oven door locked", "the locked door refuses before the press", failures, said)
    presses = s.press()
    s.check(presses == 1 and not env.oven_lock.locked, "the press unlocks the door", failures, env.lock_state())
    s.open("toaster_oven")
    angle = env.oven_lock.door_angle()
    s.check(angle > 1.2, "oven door open and staying open", failures, round(angle, 3))
    s.slide(True)
    s.check(s.joint(OVEN_RACK) > s.top(OVEN_RACK) - 0.02, "rack out", failures, round(s.joint(OVEN_RACK), 3))
    s.go(3.88)
    s.take("tart_pan")
    s.go(oven_x, -1.10)
    rack = s.bench.oven_rack() + (s._rack_body_pos(OVEN_RACK) - s.oven_rack_rest)
    s.put_on(rack, "oven rack")
    s.slide(False)
    st = s.sense()
    s.check("toaster_oven" in st["inside"]["tart_pan"], "the pan is inside the oven", failures,
            np.round(s.obj_pose("tart_pan")[0], 3).tolist())
    s.check(st["lumps"]["dough"] == "tart_pan", "the dough rode in with the pan", failures, st["lumps"])
    s.close("toaster_oven")
    s.check("crust_loaded" in s.latched, "crust_loaded latched", failures, env.lock_state())

    # ---- knobs: one wrong turn first, then the order up, then its reverse down
    wrong = order[-1]
    said = s.turn(wrong, True)
    ks = env.knob_state()
    s.check(ks["resets"] == 1 and ks["blocked_turns"][wrong] == 1 and "would not turn up" in str(said),
            "a knob out of turn resets the knobs (trip)", failures, dict(said=said, resets=ks["resets"]))
    for k in order:
        s.turn(k, True)
    s.check("crust_baked" in s.latched, "crust_baked latched", failures, env.knob_state()["values"])
    s.check(env.bake_state().get("crust"), "the crust is drawn in the pan", failures, env.bake_state())
    for k in reversed(order):
        s.turn(k, False)
    s.check("knobs_zeroed" in s.latched, "knobs_zeroed latched", failures, env.knob_state()["values"])

    # ---- egg: the saucepan onto the stove, one dose in
    s.go(0.50, DRAWER_Y)
    s.close(homes["whisk"])
    s.open(homes["saucepan"])
    s.take("saucepan")
    burner = s.bench.burner()
    s.go(float(burner[0]))
    s.put_on(burner + np.array([0.0, 0.0, -0.002]), "stove")
    s.go(4.10)
    s.take("egg")
    travelled = s.go(float(burner[0]))
    s.pour("saucepan")
    g = s.grains()["egg"]
    checks["egg_pour"] = dict(g, base_travel_m=round(travelled, 3))
    s.check(g["saucepan"] >= flow.POURED and g["kept"] >= flow.KEPT, "egg dose in the saucepan", failures, g)
    c = s.grain_census()["egg"]
    s.check(c["lost"] == 0, "no egg grain thrown out by the pour (after its 2 s settle)", failures, c)
    s.go(4.10)
    s.put_counter((4.10, -0.53))
    s._steps(20)
    g = s.grains()["egg"]
    s.check(g["saucepan"] >= flow.POURED and g["kept"] >= flow.KEPT and "egg" in s.sense()["on_counter"],
            "egg poured() as the tracker reads it", failures, g)

    # ---- nothing lost
    census = s.grain_census()
    checks["grain_census"] = census
    checks["grain_census_before_stir"] = census_before_stir
    lost = {k: v["lost"] for k, v in census.items() if v["lost"]}
    s.check(not lost, "no grain lost (every grain in its container, a vessel, or parked by the baker)",
            failures, census)
    st = s.sense()
    s.check(st["lumps"]["dough"] in ("tart_pan", None) and env.bake_state()["crust"], "dough baked into the crust",
            failures, st["lumps"])
    s.check("toaster_oven" in st["inside"]["tart_pan"], "the tart pan is still in the oven", failures)
    s.check(st["halves"]["butter"][0] is None and s.obj_pose("butter")[0][2] > 0.85, "the other butter half is on the counter",
            failures, np.round(s.obj_pose("butter")[0], 3).tolist())
    for n in env.objects:
        z = s.obj_pose(n)[0][2]
        if z < 0.2:
            failures.append(f"{n} fell to the floor: z {z:.3f}")
    s.check(s.max_penetration < 0.03, "robot never deeper than 3 cm in anything", failures,
            round(s.max_penetration, 4))

    want = ["butter_cut", "crust_mixed", "crust_in_pan", "crust_loaded", "crust_baked", "knobs_zeroed"]
    missing = [m for m in want if m not in s.latched]
    if missing:
        failures.append(f"not latched: {missing}")
    report = dict(
        seed=seed, pour_mode=pour_mode, verdict="PASS" if not failures else "FAIL", failures=failures,
        latched=s.latched, checks=checks, records=s.records, decisions=s.decisions,
        control_steps=s.steps, simulated_seconds=round(float(s.d.time), 2),
        base_decision_seconds=DECISION_STEPS * CONTROL_SECONDS, wall_seconds=round(time.time() - t0, 1),
        knob_state=env.knob_state(), lock_state=env.lock_state(), bake_state=env.bake_state(),
        tracker_done=[m for m in flow.MILESTONES if env.tracker.done[m]],
    )
    env.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pour", choices=("packed", "bench"), default="packed",
                   help="packed: poured grains laid on a grid in the cup; bench: Bench.pour (a disc, one height)")
    p.add_argument("--json", default=None)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    try:
        report = run(a.seed, a.pour, verbose=not a.quiet)
    except GateFailure as e:
        report = dict(seed=a.seed, pour_mode=a.pour, verdict="FAIL", failures=[f"aborted: {e}"])
    print(json.dumps({k: report.get(k) for k in ("verdict", "failures", "latched", "decisions", "control_steps",
                                                 "simulated_seconds", "wall_seconds")}, indent=1, default=str))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    sys.exit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
