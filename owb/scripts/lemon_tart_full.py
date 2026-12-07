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
        moved = self.counter_spots_clear_of_appliances()
        self.SPOTS.update(moved)
        # where the moved spots are: set-down stances adapt only for these (beside_drawer)
        self.moved_spots = {tuple(np.round(xy, 3)): n for n, xy in moved.items()}
        self.POT_GRIP = self.FLOW_POT_GRIP
        self.recipe = None

    # ---------- counter spots on other layouts ----------
    # FLOW_SPOTS were laid out on seed 1. The layout samples where the toaster
    # oven, coffee machine and toaster stand along the back of the worktop, so on
    # other seeds some spots fall on (or under the drop-down door of) one of them.
    # Only those spots move; on seed 1 none does.
    OVEN_DOOR_SWEEP = 0.23  # the open door reaches this far in front of the oven, metres
    ROW = ("flour", "sugar", "egg")  # the containers' row over the dishwasher
    ROW_PITCH = 0.15  # centre to centre, as on seed 1: the side grip needs the room
    ROW_STRETCH_LEFT = 1.78  # right of the sink: the row's left end on seed 1

    def appliance_footprints(self):
        """{fixture name: (x0, x1, y0, y1)} of what stands on the worktops, with the
        toaster oven's door swept out in front of it."""
        boxes = {}
        for name, f in self.env.fixtures.items():
            kind = type(f).__name__
            if kind not in ("ToasterOven", "CoffeeMachine", "Toaster") and not (kind == "Accessory" and f.pos[2] > 0.5):
                continue
            p, s = np.asarray(f.pos, float), 0.5 * np.asarray(f.size, float)
            y0 = p[1] - s[1] - (self.OVEN_DOOR_SWEEP if kind == "ToasterOven" else 0.0)
            boxes[name] = (p[0] - s[0], p[0] + s[0], y0, p[1] + s[1])
        return boxes

    @staticmethod
    def hits(xy, half, box, clear=0.02):
        """Does a rectangle of half-extents `half` (x, y) at xy come within `clear` of the box?"""
        x0, x1, y0, y1 = box
        dx = max(x0 - xy[0] - half[0], 0.0, xy[0] - half[0] - x1)
        dy = max(y0 - xy[1] - half[1], 0.0, xy[1] - half[1] - y1)
        return dx == 0.0 and dy == 0.0 or float(np.hypot(dx, dy)) < clear

    def item_half(self, name):
        """Half-extents (x, y) an item takes on the counter. The whisk lies front to
        back, the knife along x (KNIFE_SPOT)."""
        if name not in self.env.objects:
            return (0.05, 0.05)
        size = np.asarray(self.env.objects[name].size, float)
        if name == "whisk":
            return (0.04, 0.5 * float(max(size)))
        if name == "knife":
            return (0.5 * float(max(size)), 0.02)
        r = 0.5 * float(max(size[0], size[1]))
        return (r, r)

    def counter_spots_clear_of_appliances(self):
        """Replacement spots for those of FLOW_SPOTS that collide with an appliance."""
        try:
            boxes = list(self.appliance_footprints().values())
            half = {n: self.item_half(n) for n in self.FLOW_SPOTS}
            sink = next(f for f in self.env.fixtures.values() if type(f).__name__ == "Sink")
            sx, sy = np.asarray(sink.pos, float), 0.5 * np.asarray(sink.size, float)
            avoid = boxes + [(sx[0] - sy[0], sx[0] + sy[0], sx[1] - sy[1], sx[1] + sy[1])]
        except Exception:
            return {}
        spots = dict(self.FLOW_SPOTS)
        moved = {}

        def blocked(name, xy, among=boxes, clear=0.02):
            return any(self.hits(xy, half[name], b, clear) for b in among)

        # the containers' row: keep its y, slide the blocked ones along the stretch
        # between the sink and the stove, nearest free place first, a pitch apart
        def free(name, x, placed):
            if any(abs(x - px) < self.ROW_PITCH - 1e-9 for px in placed):
                return False
            return not blocked(name, (x, spots[name][1]))

        try:
            stove = self.env.stove
            right_end = float(stove.pos[0] - 0.5 * stove.size[0]) - 0.07
        except Exception:
            right_end = 2.68
        row = [n for n in self.ROW if n in spots]
        if any(not free(n, spots[n][0], []) for n in row):
            placed = {}
            for n in sorted(row, key=lambda n: not free(n, spots[n][0], [])):
                x0 = spots[n][0]
                cands = np.round(np.arange(self.ROW_STRETCH_LEFT, right_end + 1e-9, 0.005), 3)
                for x in sorted(cands, key=lambda x: (abs(x - x0), x)):
                    if free(n, float(x), placed.values()):
                        placed[n] = float(x)
                        break
            for n, x in placed.items():
                if x != spots[n][0]:
                    moved[n] = (x, spots[n][1])

        # everything else, if an appliance is in the way: step forward (not past the
        # counter's front edge at y = -0.65) and/or sideways (not into the sink, not
        # off the worktop) by the least that clears
        for n, (x, y) in spots.items():
            if n in self.ROW or not blocked(n, (x, y)):
                continue
            if n == "whisk":
                # between the coffee machine and the sink there is no other room, and
                # left of the machine is out of reach beside an open drawer: keep it
                # where it rests between stirs anyway, on the stove top
                moved[n] = tuple(self.WHISK_REST)
                continue
            hx, hy = half[n]
            best = None
            for dy in np.arange(0.0, 0.25, 0.01):
                ny = y - dy
                if dy > 0 and ny - hy < -0.645:
                    break
                for dx in sorted(np.arange(-0.40, 0.401, 0.01), key=abs):
                    nx = x + dx
                    cost = abs(dx) + dy
                    if (best is not None and cost >= best[0]) or not 0.26 + hx <= nx <= 4.20 - hx:
                        continue
                    if not blocked(n, (nx, ny)) and not blocked(n, (nx, ny), avoid[-1:], 0.0):
                        best = (cost, (round(float(nx), 3), round(float(ny), 3)))
            if best is not None:
                moved[n] = best[1]
        return moved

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

    # ---------- between the homes and the counter, for every item a home can hold ----------
    # The counter is out of reach from in front of an open drawer, and the base
    # does not fit in front of the drawer either: it stands this far to one side
    # of the handle of an open drawer.
    SIDE_GAP = 0.55
    STAND_X = (0.60, 4.45)  # where the base can stand along the run of counters
    STOW_Y = -0.92  # base y for setting something down on the counter
    # how far from the hand each item may hang and still count as held
    HOLD_TOL = {"bowl": 0.25, "saucepan": 0.30, "whisk": 0.20, "knife": 0.12}
    VESSELS = ("bowl", "saucepan")

    def open_drawers(self):
        st = self.env._sense_flow()
        return [dr.name for dr in self.env.drawers if dr.name in st["open"]]

    def stand_x(self, x):
        """Base x as near `x` as the open drawers allow: beside an open drawer, never in front of it."""
        lo, hi = self.STAND_X
        x = float(np.clip(x, lo, hi))
        for name in self.open_drawers():
            hx = float(self.drawer_state(name)[0][0])
            if abs(x - hx) < self.SIDE_GAP:
                sides = [s for s in (hx - self.SIDE_GAP, hx + self.SIDE_GAP) if lo <= s <= hi]
                if sides:
                    x = min(sides, key=lambda s: abs(s - x))
        return x

    def counter_spot(self, name, home=None):
        """Where `name` stands while it is out: the saucepan on the stove; the whisk,
        from a drawer on the right, on the stove top where it is kept between stirs;
        everything else on its counter spot."""
        if name == "saucepan":
            return self.STOVE_SPOT
        if name == "whisk" and home is not None and not self.is_cabinet(home) and home != "dishwasher":
            if self.drawer_state(home)[0][0] > 2.5:
                return self.WHISK_REST
        return self.SPOTS[name]

    def drawer_box(self, drawer):
        """The drawer's inside as it is now: (xy low corner, xy high corner, floor z, top of its walls z).
        (The interior sites move with the drawer.)"""
        fixture = self.env._drawer(drawer)
        p0, px, py, pz = [np.asarray(q, float) for q in fixture.get_int_sites(relative=False)["int"]]
        return (np.array([p0[0], p0[1]]), np.array([px[0], py[1]]), float(p0[2]), float(pz[2]))

    # How far drawers come out (the slide stops at 0.60). At 0.52 the back ten
    # centimetres of a drawer stay under the counter top's front edge, and a hand
    # coming down on something lying there lands on the counter.
    DRAWER_PULL = 0.58
    # The hand seen from above: this far either side of the fingers along their
    # axis, and this far either side of them across it (with a margin).
    HAND_HALF = 0.105
    HAND_THICK = 0.03

    def open_drawer(self, name, pull=None, **kw):
        """Chef.open_drawer, out at least DRAWER_PULL."""
        return super().open_drawer(name, pull=max(self.DRAWER_PULL, pull or 0.0), **kw)

    def hand_shortfall(self, drawer, grip, finger, margin=0.006):
        """How far (world xy) the hand, straight down at `grip` with its fingers along `finger`,
        overlaps the drawer's walls: the push that would make it fit (zero if it fits)."""
        lo, hi, _, _ = self.drawer_box(drawer)
        f = np.abs(np.asarray(finger[:2], float))
        f = f / max(np.linalg.norm(f), 1e-9)
        ext = f * self.HAND_HALF + f[::-1] * self.HAND_THICK
        g = np.asarray(grip[:2], float)
        push = np.zeros(2)
        for k in (0, 1):
            short_lo = (lo[k] + margin) - (g[k] - ext[k])
            short_hi = (g[k] + ext[k]) - (hi[k] - margin)
            if short_lo > 0 and short_hi > 0:
                continue  # wider than the drawer this way: no push helps
            if short_lo > 0:
                push[k] = short_lo
            elif short_hi > 0:
                push[k] = -short_hi
        return push

    def make_room(self, drawer, name, grip, finger):
        """Before a top-down pick at `grip` (world) with the fingers along `finger` (world xy):
        if the hand would not fit between the drawer's walls there, push `name` away from
        the wall far enough that it does. True if it was pushed (the caller works out its
        grip again: the item may also have turned)."""
        push = self.hand_shortfall(drawer, grip, finger)
        if not push.any():
            return False
        self.d.say(f"{name}: the hand would not fit beside the drawer wall there (short {np.round(push, 3)}): pushing it clear")
        for k in (0, 1):
            if push[k]:
                delta = np.zeros(2)
                delta[k] = push[k] + np.sign(push[k]) * 0.012
                self.push_in_drawer(drawer, name, delta)
        return True

    def push_in_drawer(self, drawer, name, delta):
        """Slide `name` along the drawer floor by `delta` (world xy): the closed fingertips go
        down just behind it, the hand edge-on to the push, and move it along."""
        d = self.d
        lo, hi, floor, top = self.drawer_box(drawer)
        dist = float(np.linalg.norm(delta))
        u = np.asarray(delta, float) / dist
        across = np.array([-u[1], u[0]])
        pts = self.object_points(name)[:, :2]
        behind = float((pts @ u).min())
        mid = 0.5 * float((pts @ across).min() + (pts @ across).max())
        wall = min(float(np.array([x, y]) @ u) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]))
        s = max(behind - 0.016, wall + 0.014)  # the fingertips' middle, along u
        start = u * s + across * mid
        R = grip_R([0.0, 0.0, -1.0], [-u[1], u[0], 0.0])  # fingers across the push: thin side first
        before = d.obj_pos(name).copy()
        d.set_gripper(True, steps=6)
        d.arm_to([start[0], start[1], top + 0.08], R, max_steps=130, tol=0.02, quiet=True)
        d.arm_line([start[0], start[1], floor + 0.022], R, speed=0.008, max_steps=60, tol=0.008, quiet=True)
        if d.eef_pos()[2] > floor + 0.05:
            d.say(f"{name}: the fingertips did not get down beside it (at {d.eef_pos()[2]:.3f}, floor {floor:.3f})")
        else:
            end = start + u * (behind - s + dist)
            d.arm_line([end[0], end[1], floor + 0.022], R, speed=0.004, max_steps=int((dist + 0.04) / 0.004) + 25, tol=0.006, quiet=True)
            d.arm_line(d.eef_pos() - np.array([u[0], u[1], 0.0]) * 0.01, R, speed=0.006, max_steps=10, tol=0.01, quiet=True)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], top + 0.10], R, speed=0.012, max_steps=50, tol=0.02, quiet=True)
        d.set_gripper(False, steps=6)
        d.say(f"{name}: pushed from {np.round(before[:2], 3)} to {np.round(d.obj_pos(name)[:2], 3)} (wanted {np.round(delta, 3)})")

    def held_tol(self, name):
        return self.HOLD_TOL.get(name, 0.09)

    def pick_wall(self, name, lo, hi, hand=0.105, thick=0.035):
        """Pinch the wall of a bowl or saucepan from straight above, on the side of
        its cup where the hand (`hand` either side of the fingers along their axis,
        `thick` across it) stays clearest of the walls of the box lo..hi (xy) it
        stands in. For a saucepan the side with the handle is left out."""
        d = self.d
        cup = self.cup(name)
        r = cup["radius"] - 0.004
        Ro = d.obj_R(name)
        handle = -Ro[:2, 1] / max(np.linalg.norm(Ro[:2, 1]), 1e-6)
        best = None
        for deg in range(0, 360, 45):
            u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
            if name == "saucepan" and u @ handle > 0.3:
                continue
            g = cup["centre"][:2] + u * r
            ext = np.abs(u) * hand + np.abs(np.array([-u[1], u[0]])) * thick
            clear = float(min((g - ext - lo).min(), (hi - g - ext).min()))
            score = clear - 0.002 * u[1]  # the side towards the robot, all else being equal
            if best is None or score > best[0]:
                best = (score, u, g, clear)
        _, u, g, clear = best
        h = np.array([u[1], -u[0]])  # fingers along u, across the wall
        if h[1] < -1e-6 or (abs(h[1]) <= 1e-6 and h[0] < 0):
            h = -h
        grasp = np.array([g[0], g[1], cup["rim"] - 0.014])
        d.say(f"{name}: taking its wall on the side {np.round(u, 2)}, {1000 * clear:.0f} mm clear of the walls")
        return Chef.pick(self, name, pitch_deg=90, heading=(h[0], h[1]), offset=tuple(grasp - d.obj_pos(name)),
                         lift=0.05, back=0.10, hold_tol=0.22)

    def pick_wall_front(self, name, pitch_deg=50.0, tries=2):
        """Tongs grip on the wall of a bowl or saucepan, from in front and above: one
        finger inside the cup, one outside. Held like this it goes in under a cabinet shelf."""
        d = self.d
        cup = self.cup(name)
        Ro = d.obj_R(name)
        handle = -Ro[:2, 1] / max(np.linalg.norm(Ro[:2, 1]), 1e-6)
        toward = np.array([0.0, -1.0])
        if name == "saucepan" and toward @ handle > 0.3:  # the handle points at the robot: a side wall
            side = np.array([-handle[1], handle[0]])
            toward = side if side[1] < 0 else -side
        geo = cup["local"]
        return self.pick_rim(name, cup["radius"], toward=(toward[0], toward[1]), pitch_deg=pitch_deg, inset=0.004,
                             under=-(geo["rim"] - 0.012), tries=tries)

    def drawer_stance_gap(self, drawer, name):
        """How far behind the open drawer's handle the base stands to take `name` out: 0.20 m,
        or 0.15 m for something low down and far back, which the arm does not reach from
        there (seed 19: the sugar at the back of the lowest drawer, the shoulder at its limit
        4 cm above it). Nearer than about 0.10 the base pushes the drawer in."""
        handle, _ = self.drawer_state(drawer)
        p = self.d.obj_pos(name)
        if p[2] < 0.45 and p[1] - (handle[1] - 0.20) > 0.55:
            return 0.15
        return 0.20

    def lift_from_drawer(self, drawer, name):
        """Stand in front of the open drawer, take hold of `name` the way that suits it,
        lift it out and draw the arm in."""
        d = self.d
        handle, _ = self.drawer_state(drawer)
        self.home()
        d.base_goto([handle[0], handle[1] - self.drawer_stance_gap(drawer, name)], np.pi / 2)
        obj = self.env.objects[name]
        if name == "saucepan":
            self.pick_pan_rim(toward_x=handle[0])
        elif name == "bowl":
            lo, hi, _, _ = self.drawer_box(drawer)
            self.pick_wall("bowl", lo, hi)
        elif name == "whisk":
            def way():
                axis = self.whisk_head()
                heading = (axis[0], axis[1]) if axis[1] > 0 else (-axis[0], -axis[1])
                return heading, d.obj_pos(name) + d.obj_R(name) @ self.whisk_grip()
            heading, grip = way()
            # the fingers straddle the handle, the hand across it: off a side wall first
            if self.make_room(drawer, name, grip, (-heading[1], heading[0])):
                heading, grip = way()
            Chef.pick(self, name, pitch_deg=90, heading=heading, offset=tuple(grip - d.obj_pos(name)), lift=0.05, back=0.10, hold_tol=0.12)
        else:
            def way():
                if name == "knife":
                    # along the knife, so that the fingers straddle its handle (MixChef.drawer_heading
                    # does this only while self.taking is set, which the skills never do)
                    a = d.obj_R("knife")[:2, 1]
                    return tuple(a if a[1] >= 0 else -a)
                return self.drawer_heading(drawer, d.obj_pos(name))
            heading = way()
            if self.make_room(drawer, name, d.obj_pos(name), (-heading[1], heading[0])):
                heading = way()
            self.pick(
                name,
                pitch_deg=90,
                heading=heading,
                # a container: just above its middle (MixChef.pick), well clear of the rim, since
                # down in the lowest drawer the arm tends to stop a centimetre short
                offset=(0, 0, 0) if name in ("flour", "sugar") or obj.size[2] <= 0.05 else (0, 0, 0.3 * obj.size[2]),
                lift=0.05,
                back=0.10,
            )
        # out from under the drawers above, then up over the counter height
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.012, max_steps=30, tol=0.02, quiet=True)
        if name in self.VESSELS:
            # it hangs from its wall, well below the fingers: clear the counter's edge
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26], speed=0.015, max_steps=110, tol=0.02, quiet=True)
            if d.obj_pos(name)[2] < 0.95:
                raise Failed(f"lost the {name} while lifting it out of the drawer")
        elif name == "whisk":
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.10], speed=0.015, max_steps=70, tol=0.02, quiet=True)
            if d.obj_pos(name)[2] < 0.95:
                raise Failed(f"lost the {name} while lifting it out of the drawer")
        else:
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.08], speed=0.015, max_steps=70, tol=0.02)
            if not self.held(name, 0.09):
                raise Failed(f"lost {name} while lifting it out of the drawer")
        self.carry(fwd=0.40)

    def deliver(self, name, spot, floor_z=None, stance_y=None, aim=True, drop=0.003, above=0.07, retreat=(0, 0, 0.12)):
        """`name` is in the hand, the arm drawn in. Drive to `spot` (x, y), set it down
        there with its bottom on `floor_z`, and check that it stands there.

        The base goes as near the spot as open drawers allow (`aim`: so that the
        object, not the hand, is over the spot); from beside the drawer it came out
        of, straight there, otherwise round by the lane."""
        d = self.d
        floor_z = self.COUNTER_Z if floor_z is None else floor_z
        stance_y = self.STOW_Y if stance_y is None else stance_y
        off = d.obj_pos(name) - d.eef_pos()
        x = self.stand_x(spot[0] - (off[0] if aim else 0.0))
        pb = d.base_pos()
        if pb[1] < stance_y - 0.05 and abs(pb[0] - x) < 0.8:
            d.base_goto([x, pb[1]], np.pi / 2, tol=0.04)
            d.base_goto([x, stance_y], np.pi / 2)
        else:
            self.drive(x, stance_y)
        if not self.held(name, self.held_tol(name)):
            raise Failed(f"dropped the {name} on the way to the counter (it is at {np.round(d.obj_pos(name), 3)})")
        if name in ("whisk",) + self.VESSELS:
            # these hang from the fingers and settle in the hand on the way: aim with
            # where it hangs now (bags and the knife keep the offset of the pick)
            self.grasp_off = d.obj_pos(name) - d.eef_pos()
        z = floor_z - self.env.objects[name].bottom_offset[2] + drop
        self.place(name, [spot[0], spot[1], z], above=above, retreat=retreat)
        self.check_set_down(name, spot, floor_z)

    def check_set_down(self, name, spot, floor_z, tol=0.10):
        """Failed unless `name` stands on `floor_z` within `tol` of `spot` (x, y)."""
        d = self.d
        if name in self.VESSELS:  # let it settle (as stage_saucepan always did); the rest is read at once
            d.wait(10)
        p, R = d.obj_pos(name), d.obj_R(name)
        bottom = p[2] + (R @ np.asarray(self.env.objects[name].bottom_offset, float))[2]
        miss = float(np.linalg.norm(p[:2] - np.asarray(spot[:2], float)))
        d.say(f"{name} set down at {np.round(p, 3)}: {1000 * miss:.0f} mm from its spot, bottom at {bottom:.3f}")
        if miss > tol or abs(bottom - floor_z) > 0.04:
            raise Failed(f"the {name} did not end up on its spot: it is at {np.round(p, 3)}, wanted {np.round(spot, 3)}")
        if (name in self.VESSELS and R[2, 2] < 0.98) or (name in ("flour", "sugar", "egg") and R[2, 2] < 0.95):
            raise Failed(f"the {name} is not upright (up {R[2, 2]:.2f})")

    def take_from_drawer(self, drawer, name, spot, side_x=None):
        """Open the drawer, bring `name` out to `spot` (x, y) on the counter (the
        saucepan: the stove top), check it is there, close the drawer. `side_x`: where
        the base stands to set it down, if not as near the spot as the open drawer allows."""
        d = self.d
        self.open_drawer(drawer, pull=0.52)
        self.lift_from_drawer(drawer, name)
        kw = dict(stance_y=self.STOW_Y, drop=0.002, above=0.07)
        if name == "saucepan":
            kw = dict(floor_z=0.919, stance_y=-0.98, drop=0.004, above=0.16)
        elif name == "bowl":
            kw = dict(stance_y=-0.98, drop=0.004, above=0.14)
        elif name == "whisk":
            kw = dict(stance_y=self.STOW_Y, drop=0.003, above=0.07)
        if side_x is not None:
            saved = self.stand_x
            self.stand_x = lambda x: side_x
            try:
                self.deliver(name, spot, **kw)
            finally:
                self.stand_x = saved
        else:
            self.deliver(name, spot, **kw)
        if name == "saucepan":
            d.say(f"saucepan on the stove at {np.round(d.obj_pos('saucepan'), 3)}, handle along {np.round(-d.obj_R('saucepan')[:2, 1], 2)}")
        self.home()
        self.close_drawer(drawer)

    def fetch_from_drawer(self, drawer, name):
        """Open the drawer, bring `name` out to where it stands while it is out, close the drawer."""
        self.take_from_drawer(drawer, name, self.counter_spot(name, drawer))

    def take_from_cabinet(self, cab, name, spot, pitch_deg=12.0):
        """Reach into the open cabinet, bring `name` out and set it on the counter at `spot` (x, y)
        (the saucepan: on the stove top), and check that it is there."""
        d = self.d
        p = d.obj_pos(name)
        # The door push leaves the arm stretched out to one side. Bring it back
        # to its rest pose before the base moves, and again after, so that the
        # reach into the cabinet starts from a known configuration.
        self.home()
        d.base_goto([p[0] + 0.02, -1.0], np.pi / 2)
        d.torso_to(self.CAB_TORSO)
        self.home()
        if name in self.VESSELS:
            self.pick_wall_front(name)
        else:
            kw = {}
            if name == "whisk":  # by its handle
                kw = dict(offset=tuple(d.obj_R(name) @ self.whisk_grip()), hold_tol=0.12)
            self.pick(name, pitch_deg, heading="long", back=0.14, lift=0.025, **kw)
        # straight out of the cabinet before anything else
        d.arm_line([d.eef_pos()[0], -0.62, d.eef_pos()[2]], speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.carry(fwd=0.42)
        if not self.held(name, self.held_tol(name) if name in self.VESSELS + ("whisk",) else 0.08):
            raise Failed(f"lost the {name} while taking it out of the cabinet")
        self.lower_torso()
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26 if name in self.VESSELS else 1.15], speed=0.012, max_steps=60, tol=0.02, quiet=True)
        if name == "saucepan":
            self.deliver(name, spot, floor_z=0.919, stance_y=-1.15, aim=False, drop=0.004, above=0.16, retreat=None)
        elif name == "bowl":
            self.deliver(name, spot, stance_y=-1.15, aim=False, drop=0.004, above=0.14, retreat=None)
        else:
            self.deliver(name, spot, stance_y=-1.15, aim=False, drop=0.003, above=0.07, retreat=None)
        self.carry(z=1.15, fwd=0.40)

    def fetch_from_cabinet(self, cab, name):
        self.take_from_cabinet(cab, name, self.counter_spot(name))

    def cabinet_floor_spot(self, cab):
        """Where things go in a cabinet: on its floor, behind the door that opens."""
        side = float(np.sign(cab.handle_rel[0]))
        return (float(cab.hinge[0] + 0.25 * side), -0.25)

    def grab_from_counter(self, name, into):
        """Go to `name` where it stands (counter or stove top), take hold of it the way
        that suits where it is going (`into`: "drawer" or "cabinet"), lift it and draw
        the arm in."""
        d = self.d
        if name in ("flour", "sugar", "egg"):
            p = d.obj_pos(name)
            if p[2] < self.COUNTER_Z - 0.05 or d.obj_R(name)[2, 2] < 0.8:
                # on the floor, or on its side: the side grip cannot take it from there
                raise Failed(f"the {name} is not standing on the counter: it is at {np.round(p, 3)}")
            # a raised torso (left so by an earlier skill) puts the counter out of the
            # hand's reach at these pitches: the grip ends up too near the rim
            self.lower_torso()
            if into == "cabinet":
                # from in front, a little from above, so that it goes in under the shelf
                self.drive(self.stand_x(p[0]), max(-1.15, p[1] - 0.60))
                self.pick(name, 30.0, heading="long")
                self.carry(fwd=0.42, z=1.18)
            else:
                # from in front and well above (straight down, the arm does not get low
                # enough on the counter; tilted 45 degrees the hand still clears the
                # drawer's front wall when the bag is lowered in)
                self.home()
                self.drive(self.stand_x(p[0]), max(-1.15, p[1] - 0.60))
                self.pick(name, 45.0, heading="long")
                self.carry(fwd=0.42, z=1.18)
        elif name in self.VESSELS and into == "cabinet":
            self.home()
            p = self.cup(name)["centre"]
            self.drive(self.stand_x(p[0]), min(self.STANCE_Y, p[1] - 0.55))
            self.pick_wall_front(name)
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26], speed=0.015, max_steps=90, tol=0.02, quiet=True)
            self.carry(fwd=0.42)
        else:
            self.grab_tool(name)
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26 if name in self.VESSELS else 1.12], speed=0.015, max_steps=90, tol=0.02, quiet=True)
            self.carry(fwd=0.40)
        if not self.held(name, self.held_tol(name)):
            raise Failed(f"could not lift the {name}")

    def fit_in_box(self, name, xy, lo, hi, hand_low, margin=0.012, hand=0.105, thick=0.035):
        """Nearest (x, y) to `xy` for the held object's origin at which the object, and
        the hand if it goes down below the top of the walls, are inside lo..hi."""
        d = self.d
        obj = self.env.objects[name]
        R = d.obj_R(name)
        size = np.asarray(obj.size, float)
        bo = np.asarray(obj.bottom_offset, float)
        c = (R @ np.array([bo[0], bo[1], 0.0]))[:2]  # middle of its footprint, from the origin
        half = 0.5 * (np.abs(R[:2, :2]) @ size[:2])
        off = (d.obj_pos(name) - d.eef_pos())[:2]
        Rh = d.eef_R()
        hh = hand * np.abs(Rh[:2, 0]) + thick * np.abs(Rh[:2, 1])
        out = np.asarray(xy, float).copy()
        for i in range(2):
            a, b = lo[i] + margin - c[i] + half[i], hi[i] - margin - c[i] - half[i]
            if hand_low:
                a2, b2 = lo[i] + margin + hh[i] + off[i], hi[i] - margin - hh[i] + off[i]
                if max(a, a2) <= min(b, b2):
                    a, b = max(a, a2), min(b, b2)
            out[i] = float(np.clip(out[i], a, b)) if a <= b else 0.5 * (a + b)
        return out

    def lower_into_drawer(self, drawer, name):
        """`name` is in the hand and the arm drawn in. Stand in front of the open drawer,
        lower it in where it (and the hand) clear the drawer's walls, let go, and check
        that it is in. Works whatever it was taken from: the counter, or the dishwasher rack."""
        d = self.d
        self.carry(fwd=0.40)
        handle, _ = self.drawer_state(drawer)
        self.drive(handle[0], handle[1] - 0.20)
        handle, _ = self.drawer_state(drawer)
        lo, hi, floor, top = self.drawer_box(drawer)
        obj = self.env.objects[name]
        off = d.obj_pos(name) - d.eef_pos()
        if not self.held(name, self.held_tol(name)):
            raise Failed(f"dropped the {name} on the way to the drawer (it is at {np.round(d.obj_pos(name), 3)})")
        # the middle of the drawer; a long tool is shifted so that it clears both sides
        target = np.array([0.5 * (lo[0] + hi[0]), handle[1] + 0.22, floor - obj.bottom_offset[2] + 0.015])
        if name == "saucepan":
            target[1] = handle[1] + 0.16  # the cup near the front, the handle towards the back
        if name == "knife":
            target[1] = handle[1] + 0.14  # the blade towards the back
        hand_low = target[2] - off[2] + 0.06 < top + 0.01
        target[:2] = self.fit_in_box(name, target[:2], lo, hi, hand_low)
        d.say(f"{name} into drawer {drawer}: inside {np.round(lo, 3)}..{np.round(hi, 3)}, floor {floor:.3f}, going to {np.round(target, 3)}")
        d.arm_to([target[0] - off[0], target[1] - off[1], d.eef_pos()[2]], max_steps=100, tol=0.02, quiet=True)
        last, still = d.obj_pos(name)[2], 0
        for _ in range(260):
            d.goal_pos = d.goal_pos + np.array([0, 0, -0.004])
            d.step()
            z = d.obj_pos(name)[2]
            still = still + 1 if z > last - 0.0008 else 0
            last = z
            if still >= 8 and z < floor + 0.20:
                break
        d.hold_here()
        d.set_gripper(False)
        d.wait(4)
        d.arm_line(d.eef_pos() + np.array([0, -0.05, 0.30]), speed=0.015, max_steps=60, tol=0.03, quiet=True)
        d.wait(4)
        p = d.obj_pos(name)
        d.say(f"{name} in the drawer at {np.round(p, 3)}")
        lo, hi, floor, top = self.drawer_box(drawer)
        if not (np.all(p[:2] > lo - 0.01) and np.all(p[:2] < hi + 0.01) and floor - 0.03 < p[2] < top + 0.05):
            raise Failed(f"the {name} did not go into the drawer: it is at {np.round(p, 3)}")

    def put_in_drawer(self, drawer, name):
        """Open the drawer, fetch `name` from the counter, lower it in, close the drawer."""
        self.open_drawer(drawer, pull=0.52)
        self.home()
        self.grab_from_counter(name, "drawer")
        self.lower_into_drawer(drawer, name)
        self.home()
        self.close_drawer(drawer)

    def turn_for_cabinet(self, name, pitch_deg=30.0):
        """A knife or whisk held from straight above: turn it to lie across, then tip the
        hand forward to `pitch_deg` below level, so that it reaches in under the shelf above."""
        d = self.d
        size = np.asarray(self.env.objects[name].size, float)
        axis = d.obj_R(name)[:, int(np.argmax(size))]
        turn = -np.arctan2(axis[1], axis[0])
        turn = (turn + np.pi / 2) % np.pi - np.pi / 2  # either end will do
        p0, R0 = d.eef_pos().copy(), d.goal_R.copy()
        for k in (1, 2, 3):
            d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], turn * k / 3) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
        R1 = d.goal_R.copy()
        tilt = np.deg2rad(90.0 - pitch_deg)
        for k in range(1, 7):
            d.arm_to(p0, axis_rot([1.0, 0.0, 0.0], tilt * k / 6) @ R1, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
        self.grasp_R = d.goal_R.copy()

    def stow_in_cabinet(self, cab, name, xy):
        """`name` is in the hand: set it down inside the open cabinet at `xy` and check that it is in.
        A knife or whisk held from above is turned first (turn_for_cabinet)."""
        d = self.d
        if name in ("knife", "whisk") and d.eef_R()[2, 2] < -0.9:
            self.turn_for_cabinet(name)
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
        if cab.name not in self.env._sense_flow()["inside"][name]:
            raise Failed(f"the {name} did not go into the cabinet: it is at {np.round(d.obj_pos(name), 3)}")

    def put_in_cabinet(self, cab, name, xy):
        """Pick `name` up from the counter and set it down inside the open cabinet at `xy`."""
        self.grab_from_counter(name, "cabinet")
        self.stow_in_cabinet(cab, name, xy)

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
        def heading():
            # fingers across the card's thickness: the hand is turned along its width
            Ro = d.obj_R("recipe_card")
            return Ro[:2, 0] if Ro[1, 0] > 0 else -Ro[:2, 0]
        h = heading()
        if self.make_room(drawer, "recipe_card", d.obj_pos("recipe_card"), (-h[1], h[0])):
            h = heading()
        start = d.obj_pos("recipe_card").copy()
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

    # the whisk the grip and tip offsets were measured on (lightwheel Whisk006): its length
    WHISK_LEN = 0.2729098
    WHISK_GRIP = -0.07  # from its origin along the handle, on that whisk
    WHISK_TIP = 0.13  # from its origin to the end of its head, on that whisk

    def mesh_points(self, name):
        """Vertices of the object's collision meshes, in its own frame."""
        import mujoco

        model = self.d.sim.model._model
        root = self.env.obj_body_id[name]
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
            while body != root:
                brot = np.zeros(9)
                mujoco.mju_quat2Mat(brot, model.body_quat[body])
                local = local @ brot.reshape(3, 3).T + model.body_pos[body]
                body = model.body_parentid[body]
            points.append(local)
        return np.concatenate(points) if points else np.zeros((0, 3))

    def whisk_shape(self):
        """The episode's whisk: which way its head points (unit vector in its own frame,
        along its length) and its length relative to the whisk the offsets were measured on."""
        if getattr(self, "_whisk_shape", None) is not None:
            return self._whisk_shape
        size = np.asarray(self.env.objects["whisk"].size, float)
        ax = int(np.argmax(size))
        head = 1.0
        pts = self.mesh_points("whisk")
        if len(pts):
            along = pts[:, ax]
            lo, hi = float(along.min()), float(along.max())
            band = 0.2 * (hi - lo)
            other = [i for i in range(3) if i != ax]

            def spread(sel):
                q = pts[sel][:, other]
                return float(np.ptp(q[:, 0]) + np.ptp(q[:, 1])) if len(q) else 0.0

            # the head is the wide end
            head = 1.0 if spread(along > hi - band) >= spread(along < lo + band) else -1.0
        e = np.zeros(3)
        e[ax] = head
        self._whisk_shape = {"dir": e, "scale": float(size[ax]) / self.WHISK_LEN, "axis": ax}
        return self._whisk_shape

    def whisk_grip(self):
        """Where the whisk is held, in its own frame (on the handle)."""
        s = self.whisk_shape()
        return s["dir"] * (self.WHISK_GRIP * s["scale"])

    def whisk_tip(self):
        """From the whisk's origin to the tip of its head, metres."""
        return self.WHISK_TIP * self.whisk_shape()["scale"]

    def stage_tools_left(self):
        """Knife and whisk out of their drawers, flour out of its cabinet or drawer."""
        homes = self.homes()
        self.taking = "knife"
        self.take_from_drawer(homes["knife"], "knife", self.SPOTS["knife"])
        self.taking = None
        if homes["whisk"] != "dishwasher":
            # From a drawer on the right it goes straight to where it will be
            # kept between stirs, on the stove; from one on the left, onto the
            # counter beside the knife (counter_spot).
            self.fetch_from_drawer(homes["whisk"], "whisk")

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
        """Saucepan from its drawer (or cabinet) to the stove top."""
        home = self.homes()["saucepan"]
        if home == "dishwasher":
            return
        if self.is_cabinet(home):
            cab = self.open_cabinet(home)
            self.take_from_cabinet(cab, "saucepan", self.STOVE_SPOT)
            self.close_cabinet(cab)
            return
        self.take_from_drawer(home, "saucepan", self.STOVE_SPOT)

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


    # in front of the bowl, blade along +x: the whole knife on the counter top
    # right of the stove (it starts at x 3.515; the handle reaches 5 cm behind the origin), 7 cm in
    # front of the bowl (its spot is 3.64, -0.45); at
    # (3.56, -0.62) the handle hung over the end and a bump on the way to the fridge knocked it off (seed 1)
    KNIFE_REST = (3.60, -0.62)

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
        self.lower_torso()  # grasp heights on the counter assume the torso down
        self.drive(p[0], max(-1.15, p[1] - 0.60))
        if name in ("flour", "sugar") and self.square_up(name):
            p = d.obj_pos(name)
        Ro = d.obj_R(name)
        heading = max((s * Ro[:2, i] for i in (0, 1) for s in (1.0, -1.0)), key=lambda v: v[1])
        steep = name == "egg"
        R0 = self.pick(name, pitch_deg=45 if steep else 30, heading=tuple(heading))
        try:
            self._pour_held(name, vessel, share, back, R0, steep)
        except Failed:
            # whatever went wrong, the container is not left hanging in the hand
            # (or tipped over the vessel): upright, back on the counter, where it
            # can be picked up again
            self.set_back_after_pour(name, R0, back)
            raise

    SQUARE_TOL_DEG = 10.0

    def square_up(self, name):
        """Turn a square container that stands turned on the counter back square
        to the robot, where it stands. Seed 19: the sugar, out of a drawer, stood
        at -30 deg; a hand coming in straight had its palm on the near corner,
        3 cm above the grasp, and one coming in along the box's own axis (base
        turned) swept over the flour beside it. A grip that high (along its axis,
        the base straight) is good enough for a short lift and a turn of the
        wrist. Returns True if it turned it."""
        from owb.scripts.lemon_tart_mix import MixChef, axis_rot
        d = self.d

        def turned():
            Ro = d.obj_R(name)
            yaw = float(np.arctan2(Ro[1, 0], Ro[0, 0]))
            return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # from the nearest square pose

        if abs(turned()) < np.radians(self.SQUARE_TOL_DEG):
            return False
        p = d.obj_pos(name).copy()
        for attempt in range(2):
            d.say(f"{name} stands turned {np.degrees(turned()):.0f} deg; squaring it")
            # by two faces, coming in along its own axis (high on it, which does for this);
            # coming in straight, the fingers closed on two corners and it slipped round in
            # them (seed 19: at 25 deg, it came out at -22 deg)
            Ro = d.obj_R(name)
            heading = max((sg * Ro[:2, i] for i in (0, 1) for sg in (1.0, -1.0)), key=lambda v: v[1])
            super(MixChef, self).pick(name, 30.0, tuple(heading), offset=(0.0, 0.0, 0.012), lift=0.015)
            off = turned()
            p0, R0 = d.eef_pos().copy(), d.goal_R.copy()
            n = int(abs(off) / 0.25) + 1
            for k in range(1, n + 1):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], -off * k / n) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
            self.grasp_off = d.obj_pos(name) - d.eef_pos()
            self.place(name, p + np.array([0.0, 0.0, 0.003]), R=d.goal_R.copy(), above=0.01)
            self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.05))
            self.home()
            if abs(turned()) < np.radians(self.SQUARE_TOL_DEG):
                break
        d.say(f"{name} now turned {np.degrees(turned()):.0f} deg")
        return True

    POUR_DWELL = 60  # steps to hold a container fully tipped while it still trickles

    def set_back_after_pour(self, name, R0, back):
        """After a pour that did not work: if `name` is still in the hand, turn it upright
        again and set it down at `back` (its spot)."""
        d = self.d
        if not self.held(name, 0.10):
            return
        try:
            d.arm_to(d.eef_pos() + np.array([0.0, 0.0, 0.03]), R0, max_steps=80, tol=0.03, rot_tol=0.12, quiet=True)
            self.grasp_R = R0
            self.grasp_off = d.obj_pos(name) - d.eef_pos()
            self.carry(fwd=0.42, z=1.18)
            self.drive(back[0], -1.15)
            z = self.COUNTER_Z - self.env.objects[name].bottom_offset[2] + 0.003
            self.place(name, [back[0], back[1], z])
            self.carry(z=1.15, fwd=0.40)
            d.say(f"{name} set back down at {np.round(d.obj_pos(name), 3)} after the pour")
        except Failed as e:
            d.say(f"could not set the {name} back down: {e}")

    def _pour_held(self, name, vessel, share, back, R0, steep):
        """pour_part from the grasp on: over the vessel, tip, right it, set it down at `back`."""
        d = self.d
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
        # (rolled about the hand's axis, which points 30 degrees down, the container
        # tilts less than the roll: 150 degrees of roll is about 95 of tilt; when the
        # grains are slow to come, go on to 175)
        roll, top = 0.0, np.deg2rad(175.0)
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
        if poured() < share:
            # all the way over and still short (a slow trickle, or a vessel standing
            # askew): hold it there a while before giving up
            for _ in range(self.POUR_DWELL):
                d.step()
                if poured() >= share:
                    break
        reached = roll
        tilt = float(np.degrees(np.arccos(np.clip(d.obj_R(name)[2, 2], -1.0, 1.0))))
        d.say(f"{name}: at the turn the container is tilted {tilt:.0f} deg from upright")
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

    HOLD_HOP = 0.8  # along the counter, a hop this short goes straight there rather than by the lane
    HOLD_VMAX = 0.5  # and gently: a half pinched by its ends swings out of the fingers on a hard start

    def drive_holding(self, x, y):
        """drive() for a base carrying something that sits loosely in the fingers (a lemon
        half held by its cut face and its tip): a short hop along the counter goes there
        directly, slowly, instead of backing out to the lane and in again at full speed.
        By the lane as usual when it is far, or an open drawer or an appliance is in the way."""
        d = self.d
        pb = d.base_pos()
        lo, hi = min(pb[0], x), max(pb[0], x)
        drawer_in_way = any(lo - self.SIDE_GAP < float(self.drawer_state(n)[0][0]) < hi + self.SIDE_GAP
                            for n in self.open_drawers())
        # the hand sweeps sideways over the worktop at its own reach: an appliance
        # there (or the toaster oven's door swept open) along that line is in the way
        e = d.eef_pos()
        ex = (float(e[0]), float(e[0] + (x - pb[0])))
        sweep = (0.5 * (ex[0] + ex[1]), float(e[1]))
        half = (0.5 * abs(ex[1] - ex[0]) + 0.08, 0.08)
        appliance_in_way = [n for n, box in self.appliance_footprints().items() if self.hits(sweep, half, box)]
        if appliance_in_way:
            d.say(f"{appliance_in_way} along the hop: going by the lane")
        if abs(pb[0] - x) > self.HOLD_HOP or drawer_in_way or appliance_in_way:
            return self.drive(x, y)
        return d.base_goto([x, y], np.pi / 2, vmax=self.HOLD_VMAX)

    HALF_TURN_ABOVE = 0.05  # hand height over where the half lay while it is turned for the fridge
    HALF_TURNED = 0.006  # fingers this much closer than the slack allows after the lift: it turned in the grip
    HALF_HANG = 0.025  # hanging this far below the fingers' line after the lift: held by an edge

    WRIST7_MAX = 2.75  # joint 7 stops at +-2.897 rad

    def half_into(self, name, which, vessel, aside=(0.0, 0.0), turn=-1.0):
        """Pick up one half of a cut ingredient from above and let it go over the vessel, `aside` (x, y) from its middle."""
        d = self.d
        c, Rh = self.half_centre(name, which)
        # half a metre back from it: nearer than that the turned wrist cannot get down to the counter
        stand = lambda p: min(self.STANCE_Y, p[1] - 0.53)
        self.home()  # arm in before the base moves: left stretched out it runs into things on the way
        self.lower_torso()  # the grasp heights assume the torso down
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
            slack = 0.016 if name == "lemon" else 0.008
            if w <= width - slack:
                failure = f"could not get a square grip on half of the {name}"
                d.say(f"half of the {name} gripped askew (fingers {1000 * w:.0f} mm apart, expected {1000 * width:.0f}), letting go")
                d.set_gripper(False)
                d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
                d.wait(10)
                continue
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.20]), R, speed=0.010, max_steps=60, tol=0.015)
            c2, _ = self.half_centre(name, which)
            off = c2 - d.eef_pos()
            w = d.finger_width()
            # A grip that held through the lift can still be a poor one: the half
            # turned in the fingers on the way up (they closed further, it hangs
            # low), and it swings out on the drive. Set it down and take it again.
            if c2[2] >= z0 + 0.10 and w > width - slack - self.HALF_TURNED and abs(off[2]) < self.HALF_HANG:
                break
            failure = f"could not lift half of the {name}" if c2[2] < z0 + 0.10 else f"could not get a square grip on half of the {name}"
            d.say(f"half of the {name} turned in the fingers on the lift (fingers {1000 * w:.0f} mm, it hangs {np.round(off, 3)}), setting it down")
            if c2[2] >= z0 + 0.10:
                d.arm_line(d.eef_pos() - np.array([0, 0, 0.20 - 0.006]), R, speed=0.010, max_steps=60, tol=0.01, quiet=True)
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
            d.wait(10)
        else:
            raise Failed(failure)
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
            # turn it just above the worktop, not up in the air: pinched by its ends it
            # can swing out of the fingers as it turns (seed 1), and from there it only
            # drops a couple of centimetres instead of bouncing off the counter
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], z0 + self.HALF_TURN_ABOVE], R, speed=0.010, max_steps=60, tol=0.01, quiet=True)
            p0 = d.eef_pos().copy()
            # as far as it takes to bring the fingers side by side: a quarter turn from
            # front-to-back, less when the half already lies at a slant (a second turn
            # after the first one only got it half way round)
            ang = float(np.arctan2(finger[1], finger[0]))
            delta = (np.pi / 2 - ang) % np.pi - np.pi / 2
            if abs(abs(delta) - np.pi / 2) < np.deg2rad(10.0):
                delta = turn * np.pi / 2
            # Either way round brings the fingers side by side: go the way joint 7 has
            # the range for (it moves by about -delta). Run onto its stop, the arm swung
            # the whole hand 28 cm sideways along the counter and swept the knife off it
            # (seed 23; seed 1 before KNIFE_REST was moved).
            j7 = float(d.joint("robot0_joint7"))
            other = delta - np.sign(delta) * np.pi
            if abs(j7 - delta) > self.WRIST7_MAX and abs(j7 - other) < abs(j7 - delta):
                d.say(f"turning the {name} half the other way round: joint 7 at {j7:.2f}")
                delta = other
            for k in range(1, 4):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], delta * k / 3) @ R, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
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
        self.drive_holding(cup["centre"][0], self.STANCE_Y)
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
        return self.d.obj_R("whisk") @ self.whisk_shape()["dir"]

    WHISK_HAND_CCW = np.deg2rad(10.0)  # see stir()
    WHISK_HAND_MAX_OFF = np.deg2rad(25.0)  # from across the handle, at most

    def stir(self, vessel, rest):
        """Fetch the whisk, stand it head down in the vessel, stir, and lay it down at `rest`."""
        d = self.d
        Ro = d.obj_R("whisk")
        grip = d.obj_pos("whisk") + Ro @ self.whisk_grip()
        self.home()
        d.base_goto([grip[0] + (0.28 if grip[0] < 1.0 else 0.0), min(self.STANCE_Y, grip[1] - 0.50)], np.pi / 2)
        Ro = d.obj_R("whisk")
        head = self.whisk_head()
        axis = head[:2] if head[1] > 0 else -head[:2]
        if head[1] > 0:
            # The hand at least WHISK_HAND_CCW counterclockwise of straight ahead (a few
            # degrees off across the handle grip just as well). The half turn below to stand the
            # whisk up then finds the same arm pose each time. Straight or clockwise of that
            # (seed 19: 5 deg clockwise; seed 7, which worked: 11 deg counterclockwise),
            # joint 7 ran onto its stop, the whisk hung 16 deg off plumb, the hand stayed
            # 8 cm above its goal and the head never got into the bowl.
            a = float(np.arctan2(-axis[0], axis[1]))
            if a < self.WHISK_HAND_CCW:
                a = min(self.WHISK_HAND_CCW, a + self.WHISK_HAND_MAX_OFF)
                axis = np.array([-np.sin(a), np.cos(a)])
        off = Ro @ self.whisk_grip()
        Chef.pick(self, "whisk", pitch_deg=90, heading=(axis[0], axis[1]), offset=tuple(off), lift=0.12, back=0.10, hold_tol=0.12)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.16], speed=0.015, max_steps=40, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        cup = self.cup(vessel)
        self.drive(cup["centre"][0], min(self.STANCE_Y, cup["centre"][1] - 0.44))
        cup = self.cup(vessel)
        # The whisk is held level by its handle. To stand it head down the wrist
        # has to be levelled with the head pointing back at the robot (the hand
        # then points away from it, which the arm can do; the other way it cannot).
        turned = self.whisk_head()[1] > 0
        took = d.goal_R.copy()  # the hand as it took the whisk
        if turned:
            R0, p0 = d.goal_R.copy(), d.eef_pos().copy()
            for k in range(1, 7):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], -np.deg2rad(30.0 * k)) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
        R0 = d.goal_R.copy()
        finger = R0[:, 0]
        head = self.whisk_head()
        sign = 1.0 if (axis_rot(finger, np.pi / 2) @ head)[2] < (axis_rot(finger, -np.pi / 2) @ head)[2] else -1.0
        # the hand high enough that the head, hanging about 20 cm below it on the whisk
        # the numbers were measured on, starts just above the rim (a shorter whisk
        # starts higher: the descent below finds the cup whatever its length)
        over = np.array([cup["centre"][0] + 0.25 * cup["radius"], cup["centre"][1], cup["rim"] + 0.27])
        d.arm_to(over, R0, max_steps=150, tol=0.02)
        for k in range(1, 7):
            d.arm_to(over, axis_rot(finger, sign * np.deg2rad(15.0 * k)) @ R0, max_steps=30, tol=0.02, rot_tol=0.08, quiet=True)
        Rv = d.goal_R.copy()
        d.wait(6)
        # the whisk never hangs dead plumb: bring its tip, not the hand, over the middle of the cup
        tip = d.obj_pos("whisk") + self.whisk_head() * self.whisk_tip()
        over = over + np.array([cup["centre"][0] - tip[0], cup["centre"][1] - tip[1], 0.0])
        d.arm_to(over, Rv, max_steps=60, tol=0.01, quiet=True)
        d.say(f"whisk upright over the {vessel}: head pointing {np.round(self.whisk_head(), 2)}")
        pair = frozenset(("whisk", vessel))
        touched = False
        for k in range(1, 70):  # down into the cup
            touched = vessel in self.env._sense()["stirring"] and pair in self.env._sense()["touching"]
            tip = d.obj_pos("whisk") + self.whisk_head() * self.whisk_tip()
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
        self.whisk_out_and_down(vessel, rest, over, R0, Rv, finger, sign, touched, took if turned else None)

    def whisk_out_and_down(self, vessel, rest, over, R0, Rv, finger, sign, touched, took=None):
        """After the stir: lift the whisk out of `vessel`, level it again and lay it down at `rest`.

        `took` is how the hand held the whisk when it took it, if the wrist was then
        turned half round to stand it up."""
        d = self.d
        d.arm_line(over, Rv, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        for k in range(5, -1, -1):  # level again
            d.arm_to(over, axis_rot(finger, sign * np.deg2rad(15.0 * k)) @ R0, max_steps=30, tol=0.02, rot_tol=0.08, quiet=True)
            if took is not None and k >= 2 and np.linalg.norm(d.eef_pos() - over) > self.LEVEL_SAG:
                # The hand gives way while the whisk still stands steep: turning
                # back the way it went is winding the wrist onto its stops, and from
                # there the arm cannot reach out to `rest` (seed 31: the whisk was
                # let go over the front edge of the counter and fell to the floor;
                # seed 39: it was let go 0.3 m off). From here, undo the half turn
                # of the wrist and the rest of the tilt together, back to the way
                # the whisk was taken. (Near level the hand may lag a few cm: seed 1
                # at 15 deg, which lays the whisk down fine.)
                d.say(f"levelling the whisk: hand {np.linalg.norm(d.eef_pos() - over):.2f} m off at {15 * k} deg; unwinding the wrist as it levels")
                d.arm_to(over, axis_rot(finger, sign * np.deg2rad(15.0 * k)) @ R0, max_steps=40, tol=0.02, rot_tol=0.08, quiet=True)
                for j in range(1, 13):
                    t = j / 12.0
                    Rj = axis_rot([0.0, 0.0, 1.0], np.pi * t) @ axis_rot(finger, sign * np.deg2rad(15.0 * k) * (1.0 - t)) @ R0
                    d.arm_to(over, Rj, max_steps=30, tol=0.02, rot_tol=0.08, quiet=True)
                break
        # Down at `rest` even if it did not reach the vessel: let go of over the
        # stove, a whisk still in the hand ends up anywhere (seed 1: on the floor,
        # after the next pick closed on nothing)
        self.carry(fwd=0.40)
        self.grasp_off = d.obj_pos("whisk") - d.eef_pos()
        self.grasp_R = d.goal_R.copy()
        self.drive(rest[0] - self.grasp_off[0], self.STANCE_Y)
        z = 0.92 - self.env.objects["whisk"].bottom_offset[2] + 0.004
        self.lay_whisk([rest[0], rest[1], z])
        self.home()
        if not touched:
            raise Failed(f"the whisk did not reach the {vessel}")

    def lay_whisk(self, pos, above=0.12, tol=0.03, tries=3):
        """Set the held whisk down with its origin at `pos` (as Chef.place), checking first,
        above the spot, where it really is: the arm may not reach out that far with the
        wrist as the stir left it (seed 1 and seed 3: the hand stopped 0.12-0.19 m short
        and the whisk was laid down against the saucepan, where the next pick fails). The
        base then moves along the counter by what is missing."""
        d = self.d
        pos = np.asarray(pos, float)
        R = self.grasp_R
        last = None
        for k in range(tries):
            self.grasp_off = d.obj_pos("whisk") - d.eef_pos()
            d.arm_to(pos - self.grasp_off + np.array([0, 0, above]), R, max_steps=150, tol=0.015)
            miss = (d.obj_pos("whisk") - pos)[:2]
            # (the base moves along x only; and no further once moving it does not help)
            if abs(miss[0]) < tol or k == tries - 1 or (last is not None and abs(miss[0]) > 0.7 * abs(last)):
                break
            last = miss[0]
            d.say(f"whisk {np.round(miss, 3)} off its spot above it: moving the base along by {-miss[0]:.2f} m")
            # (up first: the far end of the whisk may be over the saucepan's rim)
            d.arm_line(d.eef_pos() + np.array([0.0, 0.0, 0.08]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
            self.carry(fwd=0.40)
            self.drive(d.base_pos()[0] - miss[0], self.STANCE_Y)
        miss = (d.obj_pos("whisk") - pos)[:2]
        if np.linalg.norm(miss) > 2 * tol:
            # (still set down here: the stir itself is done; the next pick looks for the whisk where it lies)
            d.say(f"warning: the whisk is still {np.round(miss, 3)} off its spot; setting it down there anyway")
        self.grasp_off = d.obj_pos("whisk") - d.eef_pos()
        self.place("whisk", pos, R=R, retreat=(0, 0, 0.12))

    LEVEL_SAG = 0.05  # m: the hand has given way while levelling the whisk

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


    # how far beyond the hand the lump lands when the vessel is tipped (measured),
    # and how high the hand lifts it first, on the vessels of seed 1, whose cups
    # (radius, bottom, rim from vessel_geometry) are TIP_CUP
    TIP_REACH = {"bowl": 0.16, "saucepan": 0.06}
    TIP_LIFT = {"bowl": 0.26, "saucepan": 0.21}
    TIP_CUP = {
        "bowl": (0.08318575886759541, -0.045587538565381114, 0.045587523090515863),
        "saucepan": (0.08258384479978377, -0.04939731857438941, 0.026490994607631997),
    }

    # A shallow bowl (depth under TIP_SHALLOW times its radius) does not throw the
    # lump: it turns in the pinch and hangs under the hand, and the lump drops out
    # about TIP_REACH_SHALLOW beyond the hand. Measured on seed 31's bowl_5 (depth
    # 0.55 radius): the lump landed 4-5 cm beyond the hand with the hand 4, 7 and
    # 18 cm short of the pan's middle. Seed 39's bowl_10 (0.73) throws it 15 cm,
    # like the seed-1 bowl (1.10).
    TIP_SHALLOW = 0.65
    TIP_REACH_SHALLOW = 0.05

    def tip_reach(self, vessel):
        """TIP_REACH for this episode's vessel: the lump comes out over the far rim, so
        it lands further out from a wider cup (but see TIP_SHALLOW)."""
        geo = self.env.vessel_geometry(vessel)
        radius = self.cup_radius(vessel)
        if vessel == "bowl" and geo["rim"] - geo["bottom"] < self.TIP_SHALLOW * radius:
            return self.TIP_REACH_SHALLOW
        return self.TIP_REACH[vessel] * (radius / self.TIP_CUP[vessel][0])

    def tip_lift(self, vessel):
        """TIP_LIFT for this episode's vessel: it hangs below the fingers by its depth."""
        geo = self.env.vessel_geometry(vessel)
        r, bottom, rim = self.TIP_CUP[vessel]
        return self.TIP_LIFT[vessel] + ((geo["rim"] - geo["bottom"]) - (rim - bottom))

    # what a tip empties out of each vessel
    TIP_LUMP = {"bowl": "dough", "saucepan": "curd"}
    # while the vessel turns: from which 5-degree step the hand follows the lip, how
    # much of the lip's miss it takes up per step, at most per step and in all (m)
    TIP_TRACK_FROM = 6
    TIP_TRACK_GAIN = 0.5
    TIP_TRACK_STEP = 0.012
    TIP_TRACK_MAX = 0.25
    TIP_SHAKES = 4
    TIP_CLEAR = 0.05  # m: the vessel's lowest point this far above the top of the target, while it turns
    TIP_DROP_STEP = 0.02  # m: at most this much lower (or higher) per 5-degree step
    # m: the lip is held this far short of the target's middle (towards where the vessel
    # came from): the lump leaves the lip moving away from the vessel and lands beyond it
    # (seed 1's bowl, no-renderer run: it slid out at speed and landed 0.12 m on)
    TIP_LEAD = 0.03
    TIP_MAX_DEG = 150  # how far the wrist turns at most, while the lump stays in

    def cup_radius(self, vessel):
        """The radius of the vessel's cup for the tip: vessel_geometry's, unless a handle
        that sits low (the shallow saucepan of seeds 12 and 47: its handle is below half the
        pan's height) counted in it. The cup's wall is then taken as the median, over
        directions round the centre, of how far out the low part of the mesh reaches; the
        handle fills only a few of those directions."""
        cache = self.__dict__.setdefault("_cup_radius", {})
        if vessel not in cache:
            geo = self.env.vessel_geometry(vessel)
            # (no simulator behind this chef, as in the unit tests: vessel_geometry's)
            pts = self.mesh_points(vessel) if getattr(self, "d", None) is not None else np.zeros((0, 3))
            r = geo["radius"]
            if len(pts):
                low = pts[pts[:, 2] < 0.5 * (pts[:, 2].min() + pts[:, 2].max())]
                rel = low[:, :2] - geo["centre"][:2]
                ang = np.floor((np.arctan2(rel[:, 1], rel[:, 0]) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
                dist = np.hypot(rel[:, 0], rel[:, 1])
                reach = [float(dist[ang == b].max()) for b in range(24) if np.any(ang == b)]
                wall = float(np.median(reach)) if reach else r
                if r > 1.5 * wall:  # (a flared bowl reaches 1.16: no handle)
                    r = wall
            cache[vessel] = r
        return cache[vessel]

    def lump_in(self, lump, vessel):
        """Whether the lump (dough or curd) is in the vessel's cup."""
        p = self.d.sim.data.body_xpos[self.d.sim.model.body_name2id(lump)]
        return bool(self.env._in_vessel(np.array(p, float), vessel)[0])

    def tip_onto(self, vessel, target, back=(0.0, 0.0)):
        """Tip `vessel` (bowl or saucepan) over towards `target` until they touch, then set it upright again.

        The vessel is pinched by its wall on the side away from the target and
        lifted: it swings down from the fingers and what is in it slides out
        over the low side."""
        d = self.d
        cup = self.cup(vessel)
        radius = self.cup_radius(vessel)
        v = d.obj_pos(target)[:2] - cup["centre"][:2]
        gap = float(np.linalg.norm(v))
        v = v / gap
        grasp = cup["centre"] - np.array([v[0], v[1], 0.0]) * (radius - 0.004)
        grasp[2] = cup["rim"] - 0.014
        self.drive(grasp[0], self.STANCE_Y)
        cup = self.cup(vessel)
        grasp = cup["centre"] - np.array([v[0], v[1], 0.0]) * (radius - 0.004)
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
        d.arm_line(d.eef_pos() + np.array([0, 0, self.tip_lift(vessel)]), R, speed=0.010, max_steps=70, tol=0.015, quiet=True)
        tgt = d.obj_pos(target)
        # hold it short of the middle by as much as the lump travels on its way out
        reach = self.tip_reach(vessel)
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
        # What is in the vessel (the dough or the curd, once stirred) comes out over
        # the lowest point of its rim as it turns past level, and falls from there.
        # Where the vessel hangs as it turns is not steady enough to hold the hand
        # at a fixed distance short of the target (seed 3's bowl: the dough fell 6
        # cm beyond the hand on one try, stayed in on the next), so while it turns,
        # the hand is moved to keep that lip over the target's middle, as long as
        # the lump is still in.
        lump = self.TIP_LUMP[vessel]
        had = self.lump_in(lump, vessel)
        geo = self.env.vessel_geometry(vessel)

        def lip():
            Rv = d.obj_R(vessel)
            up = Rv[:, 2]
            c = d.obj_pos(vessel) + Rv @ geo["centre"] + up * geo["rim"]
            down = np.array([0.0, 0.0, -1.0]) + up * up[2]
            n = float(np.linalg.norm(down))
            return c + radius * (down / n if n > 0.2 else np.array([v[0], v[1], 0.0]))

        moved = np.zeros(2)
        top_z = float(np.max(self.object_points(target)[:, 2]))
        lift_z = float(over[2])

        aim = np.asarray(tgt[:2], float) - v * self.TIP_LEAD

        def follow(gain=None, step_max=None, xy=True):
            """Move the hand to bring the lip over the target (TIP_LEAD short of its middle),
            and the vessel down to just above it: the lump falls out from nearer, and lands
            nearer to where it left the lip (seed 1's bowl threw it 10 cm beyond the lip
            from 0.27 m up)."""
            gain = self.TIP_TRACK_GAIN if gain is None else gain
            step_max = self.TIP_TRACK_STEP if step_max is None else step_max
            if xy:
                step = np.clip(-gain * (lip()[:2] - aim), -step_max, step_max)
                if np.linalg.norm(moved + step) < self.TIP_TRACK_MAX:
                    moved[:] += step
                    over[:2] += step
            low = float(np.min(self.object_points(vessel)[:, 2]))
            over[2] += float(np.clip(gain * (top_z + self.TIP_CLEAR - low), -self.TIP_DROP_STEP, self.TIP_DROP_STEP))

        if had:
            # down to TIP_CLEAR over the target before it turns: lowered only step by step
            # while turning, the lump could come out from 0.2 m up (seed 1, no-renderer run)
            low = float(np.min(self.object_points(vessel)[:, 2]))
            drop = low - (top_z + self.TIP_CLEAR)
            if drop > 0.01:
                over[2] -= drop
                d.arm_line(over, R, speed=0.010, max_steps=80, tol=0.015, quiet=True)
                over[2] = d.eef_pos()[2]

        k = 0
        while k < 22 or (had and k < self.TIP_MAX_DEG // 5 and self.lump_in(lump, vessel)):
            # (past 110 degrees only while the lump is still in: a shallow bowl hangs
            # in the pinch little past level, and it can stay in; seed 3)
            k += 1
            tilt = np.deg2rad(5.0 * k)
            d.arm_to(over, axis_rot(axis, tilt) @ R, max_steps=10, tol=0.02, rot_tol=0.06, quiet=True)
            if had:
                # (the lip is only well defined once the vessel leans: height from the start,
                # and on after the lump is out, so that the turning rim does not come down on it)
                follow(xy=k >= self.TIP_TRACK_FROM and self.lump_in(lump, vessel))
        d.wait(20)
        up = d.obj_R(vessel)[2, 2]
        d.say(f"{vessel} turned over the {target}: wrist {np.degrees(tilt):.0f} deg, vessel up-axis {up:.2f}; "
              f"lip {np.round(lip()[:2] - tgt[:2], 3)} from the {target}'s middle, hand moved {np.round(moved, 3)}; {lump} still in: {self.lump_in(lump, vessel)}")
        Rt = d.goal_R.copy()
        if had and self.lump_in(lump, vessel):
            # stuck in the upturned vessel: shake it, the lip still over the target
            for j in range(self.TIP_SHAKES):
                for _ in range(3):  # the lip over the target again first
                    follow(gain=1.0, step_max=0.05)
                    d.arm_line(over, Rt, speed=0.01, max_steps=20, tol=0.01, quiet=True)
                d.wait(6)
                top = d.eef_pos().copy()
                for dz in (0.03, 0.0):
                    d.arm_line(top + np.array([0.0, 0.0, dz]), Rt, speed=0.02, max_steps=8, tol=0.01, quiet=True)
                for dt in (8.0, -8.0, 0.0):
                    d.arm_to(top, axis_rot(axis, tilt + np.deg2rad(dt)) @ R, max_steps=8, tol=0.02, rot_tol=0.06, quiet=True)
                d.wait(10)
                if not self.lump_in(lump, vessel):
                    d.say(f"{lump} shaken out after {j + 1} shake(s)")
                    break
        touched = False
        if had and not self.lump_in(lump, vessel):
            # out: leave it where it fell; lowering the vessel now only pushes it about
            # (seed 1: it fell in the pan near its rim and the bowl pushed it off)
            d.hold_here()
            d.wait(20)
        else:
            # down until the two touch
            top = d.eef_pos().copy()
            for i in range(1, 130):
                touched = pair in self.env._sense()["touching"]
                if touched:
                    break
                d.goal_pos, d.goal_R = top - np.array([0.0, 0.0, 0.004 * i]), Rt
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
        # straight back up to where it started turning before it is set upright: turning
        # back low over the target, the rim sweeps what fell out (seed 47: the
        # saucepan swept the curd off the tart pan)
        over[2] = max(float(over[2]), lift_z)
        d.arm_line(over, Rt, speed=0.010, max_steps=60, tol=0.02, quiet=True)
        for j in range(k - 1, -1, -1):
            d.arm_to(over, axis_rot(axis, np.deg2rad(5.0 * j)) @ R, max_steps=10, tol=0.02, rot_tol=0.06, quiet=True)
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
    @property
    def PAN_ON_TRAY_X(self):
        """Where the pan's centre goes on the oven tray (2.385 on seed 1's oven)."""
        return 2.385 + self.oven_shift()

    def pick_pan(self, back=0.10):
        """Pinch the tart pan's wall from above, on the side towards the robot.

        The pick's own hold check is loose for the pan (hold_tol=0.2), so check
        that the pan really came up. When the crust lies against the near wall
        the inner finger lands on it and the pinch slips off: then let go and
        pinch the left or right wall instead, whichever is further from the crust."""
        d = self.d
        r = 0.5 * float(self.env.objects["tart_pan"].size[0])
        z0 = float(d.obj_pos("tart_pan")[2])
        off = np.array([0.0, -(r - 0.0035), 0.004])
        Chef.pick(self, "tart_pan", pitch_deg=90, heading=(1.0, 0.0), offset=tuple(off), lift=0.04, back=back, hold_tol=0.2)
        if d.obj_pos("tart_pan")[2] > z0 + 0.02:
            return
        d.say("tart pan did not come up with the near wall pinched; trying a side wall")
        d.set_gripper(False)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), speed=0.012, max_steps=40, tol=0.02, quiet=True)
        pan = d.obj_pos("tart_pan")
        sides = [1.0, -1.0]  # right wall first
        try:
            dough = np.array(self.env.sim.data.body_xpos[self.env.sim.model.body_name2id("dough")])
            if np.linalg.norm(dough[:2] - pan[:2]) < r:
                sides.sort(key=lambda sx: -abs(pan[0] + sx * r - dough[0]))
        except Exception:
            pass
        for sx in sides:
            pan = d.obj_pos("tart_pan")
            z0 = float(pan[2])
            self.home()
            self.drive(pan[0] + sx * r, self.STANCE_Y)
            off = np.array([sx * (r - 0.0035), 0.0, 0.004])
            try:
                Chef.pick(self, "tart_pan", pitch_deg=90, heading=(0.0, 1.0), offset=tuple(off), lift=0.04, back=back, hold_tol=0.2, tries=2)
            except Failed:
                continue
            if d.obj_pos("tart_pan")[2] > z0 + 0.02:
                return
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), speed=0.012, max_steps=40, tol=0.02, quiet=True)
        raise Failed("could not get hold of the tart pan")

    def oven_front_y(self):
        """y of the most forward part of the oven's front: its box, or the knobs standing out of it."""
        d = self.d
        ov = self.env.toaster_oven
        ys = [float(d.geom_pos(g)[1]) - self.knob_reach(k) for k, g in self.KNOB_GEOM.items()]
        return min(ys + [float(ov.pos[1] - 0.5 * ov.size[1])])

    def oven_panel_bottom(self):
        """Lowest point of the knobs over the oven's mouth."""
        d = self.d
        return min(float(d.geom_pos(g)[2]) - self.knob_reach(k) for k, g in self.KNOB_GEOM.items())

    def pan_off_tray(self):
        """Pick the tart pan off the pulled-out oven tray and bring it out in front of the oven.

        On the tray the far rim of the pan still lies under the knob panel, so the
        pick's usual straight lift of 14 cm catches it on a knob and tears it out of
        the hand. When it lies there, lift only as high as the panel allows (from
        the live knob and pan geometry), draw the pan straight out until its far rim
        is clear of the oven front, and only then lift it away."""
        d = self.d
        obj = self.env.objects["tart_pan"]
        r = 0.5 * float(obj.size[0])
        p = d.obj_pos("tart_pan")
        front = self.oven_front_y()
        under = p[1] + r > front - 0.015
        back = 0.10
        if under:
            rim_top = float(p[2] + 0.5 * obj.size[2])
            back = float(np.clip(self.oven_panel_bottom() - 0.02 - rim_top - 0.04, 0.02, 0.10))
            # get over the near wall from high up first, so that the short last approach is straight down
            above = p + np.array([0.0, -(r - 0.0035), 0.004 + 0.10])
            d.set_gripper(False, steps=6)
            d.arm_to(above, grip_R(np.array([0.0, 0.0, -1.0]), [0.0, 1.0, 0.0]), max_steps=130, tol=0.03, quiet=True)
            d.say(f"tart pan: far rim under the knob panel, lift only {back + 0.04:.3f} m before drawing it out")
        self.pick_pan(back=back)
        if under:
            out = float(d.obj_pos("tart_pan")[1] + r - (front - 0.03))
            if out > 0:
                d.arm_line(d.eef_pos() + np.array([0.0, -out, 0.0]), speed=0.008, max_steps=60, tol=0.01, quiet=True)
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.20]), speed=0.012, max_steps=60, tol=0.02, quiet=True)

    def pan_onto_tray(self):
        """Set the held tart pan down on the pulled-out oven tray.

        Its spot puts the far rim under the knob panel: coming down onto it from
        12 cm up drags that rim along under the knobs. Then line up in front of
        the oven no higher than the panel allows and move in level over the tray."""
        d = self.d
        obj = self.env.objects["tart_pan"]
        r = 0.5 * float(obj.size[0])
        edge, _, _ = self.oven_tray()
        target = np.array([self.PAN_ON_TRAY_X, edge[1] + r + 0.015, edge[2] - obj.bottom_offset[2] + 0.006])
        above = 0.12
        front = self.oven_front_y()
        if target[1] + r > front - 0.015:
            rim_top = float(target[2] + 0.5 * obj.size[2])
            above = float(np.clip(self.oven_panel_bottom() - 0.02 - rim_top, 0.03, 0.12))
            stage = target + np.array([0.0, -(target[1] + r - (front - 0.03)), above]) - self.grasp_off
            d.arm_to(stage, self.grasp_R, max_steps=150, tol=0.015, quiet=True)
        self.place("tart_pan", target, above=above, retreat=(0, -0.03, 0.12))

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
        self.torso_down()
        p = d.obj_pos("tart_pan")
        self.drive(p[0], self.STANCE_Y)
        self.pick_pan()
        d.arm_line(d.eef_pos() + np.array([0, -0.04, 0.22]), speed=0.012, max_steps=60, tol=0.02, quiet=True)
        self.carry(fwd=0.42)
        self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        self.drive(self.PAN_ON_TRAY_X - self.grasp_off[0], -1.20)
        self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        self.pan_onto_tray()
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
        self.torso_down()
        p = d.obj_pos("tart_pan")
        d.base_goto([p[0], -1.20], np.pi / 2)
        self.pan_off_tray()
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
            self.put_in_cabinet(cab, name, self.cabinet_floor_spot(cab))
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
    def bowl_wall(self, z, sgn=-1.0):
        """x of the outside of the bowl's left (sgn -1) or right (+1) wall, in its own frame
        relative to its origin, at height `z` over its origin, from its collision mesh; None
        if the mesh has no points there."""
        d = self.d
        loc = (self.object_points("bowl") - d.obj_pos("bowl")) @ d.obj_R("bowl")
        c = np.asarray(self.env.vessel_geometry("bowl")["centre"], float)
        side = loc[(np.abs(loc[:, 2] - z) < 0.006) & (np.abs(loc[:, 1] - c[1]) < 0.012) & (sgn * (loc[:, 0] - c[0]) > 0)]
        return float(sgn * np.max(sgn * side[:, 0])) if len(side) else None

    def grab_tool(self, name, attempt=0, whisk_along=None, bowl_turn=0.0, rack_front=False):
        """Take hold of a tool wherever it lies, each in the way that works for it.
        (`whisk_along`: take the whisk at this point along its handle instead of choosing one;
        `bowl_turn`: take the bowl's rim this many degrees round from its left towards the robot.)

        `rack_front` (lift_off_rack): a saucepan with its handle pointing into the machine, on
        the dishwasher rack, is taken by the front of its cup on the first two attempts, the
        hand lying across the rack. (Not the bowl: hanging from its front rim it tips forward
        over the rack's front wall.)"""
        d = self.d
        self.home()
        low = d.obj_pos(name)[2] < 0.9  # on the dishwasher rack, under the counter's edge

        def go(x, y):
            """Drive to stand at (x, y); on the counter, beside any open drawer rather than in front of it."""
            return self.drive(x if low else self.stand_x(x), y)

        def under(point):
            """Bring the hand in from the front, below the counter top, to just above `point`:
            straight down from above it would land on the counter's edge."""
            if low:
                d.arm_to([point[0], -0.99, point[2] + 0.12], max_steps=140, tol=0.03, quiet=True)
                d.arm_line([point[0], point[1], point[2] + 0.12], speed=0.012, max_steps=60, tol=0.03, quiet=True)

        if name == "bowl":
            r, rim = self.bowl_rim()
            p = d.obj_pos("bowl")
            t = np.deg2rad(bowl_turn)
            side = (r - 0.004) * np.array([-np.cos(t), -np.sin(t)])  # the fingers straddle the wall there
            go(p[0] + side[0], min(self.STANCE_Y, p[1] + side[1] - 0.50))
            off = np.array([side[0], side[1], rim - 0.014])
            under(d.obj_pos("bowl") + off)
            Chef.pick(self, "bowl", pitch_deg=90, heading=(-np.sin(t), np.cos(t)), offset=tuple(off), lift=0.05, back=0.10, hold_tol=0.2)
        elif name == "saucepan" and low and rack_front and attempt < 2 and -d.obj_R("saucepan")[1, 1] > 0.7:
            # On the rack with its handle pointing into the machine (as onto_rack leaves it):
            # by the front of the cup, the wall opposite the handle, the hand lying across
            # the rack. That is the nearest the cup comes to the robot.
            front = self.pan_cup()["front"]
            Ro = d.obj_R("saucepan")
            h = self.wrist_heading([Ro[:2, 0], -Ro[:2, 0]])[0]  # along the wall there (from home)
            off = Ro @ front
            grip = d.obj_pos("saucepan") + off
            go(grip[0], min(self.STANCE_Y, grip[1] - 0.50 - 0.03 * attempt))
            under(d.obj_pos("saucepan") + off)
            Ro = d.obj_R("saucepan")
            off = Ro @ front
            Chef.pick(self, "saucepan", pitch_deg=90, heading=(h[0], h[1]), offset=tuple(off), lift=0.05, back=0.10, hold_tol=0.22)
        elif name == "saucepan":
            p = self.cup("saucepan")["centre"]
            # On the rack its handle lies across, and the wall has to be taken
            # with the wrist turned; the arm then needs more room in front of it
            # to get down that low.
            back = 0.66 if p[2] < 0.9 else 0.50
            go(p[0], min(self.STANCE_Y, p[1] - back - 0.03 * attempt))
            geo = self.cup("saucepan")
            under(np.array([p[0] - geo["radius"] * (1.0 if attempt % 2 == 0 else -1.0), p[1], geo["rim"]]))
            if p[2] < 0.9:  # on the rack: the handle points in, so the free walls are left and right
                self.pick_pan_rim(side="left" if attempt % 2 == 0 else "right")
            else:
                self.pick_pan_rim(side="near" if attempt % 2 == 0 else "far")
        elif name == "tart_pan":
            p = d.obj_pos("tart_pan")
            go(p[0], min(self.STANCE_Y, p[1] - 0.50))
            self.pick_pan()
        elif name == "whisk":
            Ro = d.obj_R("whisk")
            e = self.whisk_shape()["dir"]  # along its length, handle to head
            # anywhere on the handle will do: on the rack, take the point nearest the robot
            # (the rack candidates were measured on the seed-1 whisk: scaled with its length)
            g0 = float(self.whisk_grip() @ e)
            sc = self.whisk_shape()["scale"]
            spots = [g0] if not low else [a * sc for a in (-0.11, -0.09, -0.07, -0.05, -0.03)]
            # only points on this whisk's handle (a short whisk has a short handle)
            end = float(np.min((self.object_points("whisk") - d.obj_pos("whisk")) @ (Ro @ e)))
            spots = [a for a in spots if a >= end + 0.012] or [end + 0.025]
            along = min(spots, key=lambda a: (d.obj_pos("whisk") + Ro @ (e * a))[1] + 0.3 * attempt * abs(a - g0))
            if whisk_along is not None:
                along = float(whisk_along)
            grip = d.obj_pos("whisk") + Ro @ (e * along)
            go(grip[0], min(self.STANCE_Y, grip[1] - 0.50))
            Ro = d.obj_R("whisk")
            axis = self.whisk_head()
            axis = axis[:2] if axis[1] > 0 else -axis[:2]
            under(d.obj_pos("whisk") + Ro @ (e * along))
            Chef.pick(self, "whisk", pitch_deg=90, heading=(axis[0], axis[1]), offset=tuple(Ro @ (e * along)), lift=0.05, back=0.10, hold_tol=0.16)
        elif name == "knife":
            p = d.obj_pos("knife")
            go(p[0], min(self.STANCE_Y, p[1] - 0.50))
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
            elif abs(d.obj_R("knife")[2, 2]) < 0.5:
                # Lying on its side (knocked over while cooking): the blade between the
                # fingers is too thin to hold. Take the handle, near its end (its end is
                # the far end of the knife from where the blade points).
                loc = (self.object_points("knife") - p) @ along
                shift = float(loc.min()) + 0.035
                d.say(f"knife on its side: taking the handle {1000 * shift:.0f} mm along")
            under(p + along * shift)
            self.pick("knife", pitch_deg=90, heading=tuple(self.knife_dir()), offset=tuple(along * shift), lift=0.05, back=0.10, hold_tol=0.08)
        else:
            raise KeyError(name)

    def whisk_rack_grips(self):
        """The points along the whisk's handle (as grab_tool measures them) that it may be
        taken by on the rack, the one grab_tool chooses first, then the others nearest the
        point it is held by on the counter first."""
        d = self.d
        Ro = d.obj_R("whisk")
        e = self.whisk_shape()["dir"]
        sc = self.whisk_shape()["scale"]
        g0 = float(self.whisk_grip() @ e)
        end = float(np.min((self.object_points("whisk") - d.obj_pos("whisk")) @ (Ro @ e)))
        spots = [a for a in (a * sc for a in (-0.11, -0.09, -0.07, -0.05, -0.03)) if a >= end + 0.012] or [end + 0.025]
        first = min(spots, key=lambda a: (d.obj_pos("whisk") + Ro @ (e * a))[1])
        order = [first] + sorted((a for a in spots if a != first), key=lambda a: abs(a - g0))
        # the fingers come down open on either side of the handle, across it: first the
        # points where nothing (the cutlery tray's edge, a wire, another thing) is in their way
        head = self.whisk_head()
        h = head[:2] if head[1] > 0 else -head[:2]
        across = np.array([-h[1], h[0], 0.0]) / max(float(np.linalg.norm(h)), 1e-9)
        blocked = {a: self.grip_blocked("whisk", d.obj_pos("whisk") + Ro @ (e * a), across) for a in order}
        return sorted(order, key=lambda a: blocked[a])  # (stable: in the order above among equals)

    # how far either side of the point between them the open fingers reach (half the opening
    # and a finger's width), and from how high above it the rays look down
    FINGER_REACH = 0.055
    RAY_TOP = 0.15

    def hand_box(self):
        """The hand's body (not the fingers) in the gripper-site frame: (x0, x1), (y0, y1) and
        the end of it nearest the fingertips along the approach (site z), from its collision
        geoms as they are now."""
        import mujoco

        d = self.d
        m, data = d.sim.model._model, d.sim.data._data
        p0, R0 = d.eef_pos(), d.eef_R()
        loc = []
        for g in range(m.ngeom):
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            if not body.startswith("gripper0") or "finger" in body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            c, h = np.asarray(m.geom_aabb[g][:3]), np.asarray(m.geom_aabb[g][3:])
            corners = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
            loc.append((np.asarray(data.geom_xpos[g]) + corners @ np.asarray(data.geom_xmat[g]).reshape(3, 3).T - p0) @ R0)
        if not loc:
            return (-0.10, 0.10), (-0.03, 0.03), -0.026
        loc = np.concatenate(loc)
        return (loc[:, 0].min(), loc[:, 0].max()), (loc[:, 1].min(), loc[:, 1].max()), float(loc[:, 2].max())

    def grip_blocked(self, name, point, across):
        """How much is in the way of the hand coming straight down, fingers open along
        `across`, until the point between the fingertips is at `point` (on item `name`)?
        Rays straight down where each finger goes (to 1 cm below the point) and over the
        hand's body (to where its underside then is) should meet nothing but `name` and the
        robot: 0 if none does, else the number that meet something, a finger's counting 10."""
        import mujoco

        d = self.d
        m, data = d.sim.model._model, d.sim.data._data
        root = d.sim.model.body_name2id(self.env.objects[name].root_body)

        def ignored(g):
            b = int(m.geom_bodyid[g])
            while b > 0:
                if b == root:
                    return True
                b = int(m.body_parentid[b])
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
            return body.startswith(("robot0", "gripper0", "mobilebase0"))

        across = np.asarray(across, float)
        along = np.cross([0.0, 0.0, 1.0], across)
        (x0, x1), (y0, y1), under = self.hand_box()
        probes = [(sg * f * self.FINGER_REACH, 0.0, -0.01, 10) for sg in (-1.0, 1.0) for f in (0.6, 1.0)]
        # (the hand's underside: `under` along the approach, which points down, i.e. that far
        # above the point between the fingertips)
        probes += [(x, y, -under, 1) for x in np.linspace(x0, x1, 5) for y in (y0, 0.0, y1)]
        blocked = 0
        geom = np.zeros(1, np.int32)
        groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # the collision geoms
        down = np.array([0.0, 0.0, -1.0])
        for x, y, z, weight in probes:
            o = np.asarray(point, float) + across * x + along * y + np.array([0, 0, self.RAY_TOP])
            left = self.RAY_TOP - z
            for _ in range(8):
                dist = mujoco.mj_ray(m, data, o, down, groups, 1, -1, geom)
                if dist < 0 or dist > left:
                    break
                g = int(geom[0])
                if (m.geom_contype[g] or m.geom_conaffinity[g]) and not ignored(g):
                    blocked += weight
                    break
                o = o + down * (dist + 1e-4)
                left -= dist + 1e-4
        return blocked

    def bowl_rim(self):
        """(radius, rim height) of the bowl's cup in its own frame, for the rim pinch.

        vessel_geometry reads the rim as the highest point within the cup's radius at
        half height. On a bowl whose wall flares out towards the top, the lip lies outside
        that radius and the rim comes out centimetres low: the fingers would come down on
        the lip instead of straddling the wall. Then the rim is the top of the mesh, and
        the radius that of the wall just below it, where the fingers close."""
        geo = self.env.vessel_geometry("bowl")
        r, rim = float(geo["radius"]), float(geo["rim"])
        try:
            d = self.d
            pts = (self.object_points("bowl") - d.obj_pos("bowl")) @ d.obj_R("bowl") - geo["centre"]
        except Exception:
            return r, rim
        top = float(pts[:, 2].max())
        if top - rim < 0.01:
            return r, rim
        band = pts[np.abs(pts[:, 2] - (top - 0.014)) < 0.006]
        if len(band) < 3:
            band = pts[pts[:, 2] > top - 0.02]
        h = np.hypot(band[:, 0], band[:, 1])
        # the fingers aim 4 mm inside `r`: at the middle of the wall
        return 0.5 * float(h.min() + h.max()) + 0.004, top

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
    # the knife lies this far left of the cutlery tray's middle: the fingers that take it out
    # again close either side of it, the right one next to whatever cup stands beside the tray
    RACK_KNIFE_LEFT = 0.012
    # how far the saucepan's cup may stand out over the rack's front wall, when it is held
    # by a side wall (the fallback grip: see pan_rack_grip)
    RACK_POT_OVERHANG = 0.06
    # how deep under the counter's edge the hand gets with the saucepan turned that way (its
    # hand then lies along y, the wrist on its stops), from the stance in front of the open door
    RACK_POT_REACH_Y = -0.775
    # Held by the wall opposite its handle, the saucepan goes in with its cup this far behind
    # the inside of the rack's front wall: standing on the wall's top edge instead, it is
    # pulled off by the hands that set its neighbours down, or by the next pull on the rack.
    RACK_POT_INSET = 0.02
    # its handle, higher up than the rack's walls, may reach this far out over the back one
    RACK_POT_HANDLE_OVER = 0.03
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
        r_spot = d.joint(self.DW_RACK)  # (as it was when `xy` was chosen)
        # in front of the rack, low enough to pass under the counter lip
        z_in = self.RACK_FLOOR + top + 0.10
        path = None
        if name == "saucepan" and reach_y is None:
            z_in = self.rack_pot_z()
            path = self.rack_pot_path(xy, z_in)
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
            if path is not None:
                d.arm_to(path[0] - off, max_steps=130, tol=0.02, quiet=True)
                for q in path[1:]:
                    d.arm_line(q - off, speed=0.01, max_steps=50, tol=0.015, quiet=True)
            else:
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
        shift = d.joint(self.DW_RACK) - r_spot
        if reach_y is None and abs(shift) > 0.005:
            # going in pressed the rack in (or drew it out): `xy` is a spot on the rack, so
            # it moved with it
            goal[1] -= shift
            d.say(f"the rack moved {shift:+.3f} m on the way in: following it")
            d.arm_line(goal, speed=0.01, max_steps=40, tol=0.015, quiet=True)
        last = d.obj_pos(name)[2]
        still = 0
        r0 = d.joint(self.DW_RACK)
        for _ in range(60):
            d.goal_pos = d.goal_pos + np.array([0, 0, -0.004])
            d.step()
            z = d.obj_pos(name)[2]
            still = still + 1 if z > last - 0.001 else 0
            last = z
            # (stopped and resting on something: let go; pressing on for the full six steps
            # pushes the rack in a few cm every time)
            if (still >= 6 or (still >= 2 and self.resting(name)) or (min_z is not None and z <= min_z)
                    or abs(d.joint(self.DW_RACK) - r0) > 0.02):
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

    def tub_ceiling(self):
        """The underside of the dishwasher tub's roof over the pulled-out rack, and how far
        forward (y) that roof reaches: the lowest of the dishwasher's own fixed boxes (not the
        rack's or the door's) that span the rack's middle above the top of its walls.""" 
        if getattr(self, "_tub_ceiling", None) is None:
            d = self.d
            m = d.sim.model
            mm = m._model
            rb = self.rack_box()
            rack = m.body_name2id("dishwasher_main_group_rack1")
            low, front = np.inf, np.inf
            for g in range(mm.ngeom):
                name = m.geom_id2name(g) or ""
                b = int(mm.geom_bodyid[g])
                while b > 0 and b != rack:
                    b = int(mm.body_parentid[b])
                if not name.startswith("dishwasher_") or "door" in name or b == rack or not mm.geom_contype[g] or mm.geom_type[g] != 6:
                    continue
                p, h = np.asarray(d.sim.data.geom_xpos[g], float), np.asarray(mm.geom_size[g], float)
                R = np.asarray(d.sim.data.geom_xmat[g], float).reshape(3, 3)
                if abs(R[2, 2]) < 0.99:
                    continue
                if p[2] - h[2] > rb["wall_top"] and abs(p[0] - rb["wall_x"]) < h[0] and p[2] - h[2] < low:
                    low, front = float(p[2] - h[2]), float(p[1] - h[1])
            self._tub_ceiling = (low, front)
        return self._tub_ceiling

    def rack_pot_z(self):
        """Height for the held saucepan's origin as it goes in over the rack, handle first:
        its bottom clear of the top of the rack's front wall, and its handle, which reaches
        into the tub, under the tub's roof (going in higher, the handle catches the roof's
        front edge and the pan is jammed up there)."""
        d = self.d
        pts = self.object_points("saucepan") - d.obj_pos("saucepan")
        bottom, top = float(pts[:, 2].min()), float(pts[:, 2].max())
        roof, _ = self.tub_ceiling()
        wall = self.rack_box()["wall_top"]
        z = wall + 0.02 - bottom
        if np.isfinite(roof):
            z = min(z, roof - 0.012 - top)
        z = max(z, wall + 0.006 - bottom)
        d.say(f"saucepan: going in over the rack at z {z:.3f} (wall top {wall:.3f}, roof {roof:.3f})")
        return z

    def resting(self, name):
        """Item `name` touches something other than the robot (what it is being set down on)."""
        d = self.d
        m = d.sim.model
        mm = m._model
        cache = self.__dict__.setdefault("_resting_geoms", {})
        if name not in cache:
            root = mm.body_rootid[m.body_name2id(self.env.objects[name].root_body)]
            robot = mm.body_rootid[m.body_name2id(self.env.robots[0].robot_model.root_body)]
            cache[name] = ({g for g in range(mm.ngeom) if mm.body_rootid[mm.geom_bodyid[g]] == root},
                           {g for g in range(mm.ngeom) if mm.body_rootid[mm.geom_bodyid[g]] == robot})
        mine, robot = cache[name]
        data = d.sim.data._data
        for i in range(data.ncon):
            g1, g2 = int(data.contact[i].geom1), int(data.contact[i].geom2)
            if (g1 in mine and g2 not in robot and g2 not in mine) or (g2 in mine and g1 not in robot and g1 not in mine):
                return True
        return False

    def door_points(self):
        """Points through the boxes of the open dishwasher door (it leans out towards the
        robot, under the pulled-out rack), world frame."""
        d = self.d
        m = d.sim.model
        mm = m._model
        grid = np.array([[sx, sy, sz] for sx in np.linspace(-1, 1, 3) for sy in np.linspace(-1, 1, 9) for sz in np.linspace(-1, 1, 9)])
        out = [np.zeros((0, 3))]
        for g in range(mm.ngeom):
            name = m.geom_id2name(g) or ""
            if not (name.startswith("dishwasher_") and "door" in name) or not mm.geom_contype[g] or mm.geom_type[g] != 6:
                continue
            c, h = np.asarray(d.sim.data.geom_xpos[g], float), np.asarray(mm.geom_size[g], float)
            R = np.asarray(d.sim.data.geom_xmat[g], float).reshape(3, 3)
            out.append(c + (h * grid) @ R.T)
        return np.concatenate(out)

    def rack_held_in(self, tol=0.015):
        """With the door shut, the rack is inside the machine, held in by the door: the outer
        face of its front wall is no further out than the inside of the shut door at that
        height (and `tol`). (The shut door meets the rack's front wall with the rack still
        about 7 cm out on seed 1; further in it goes only by sliding on from the push.)"""
        d = self.d
        if abs(d.joint(self.DW_DOOR)) > 0.05:  # (lemon_tart_env.DISHWASHER_SHUT)
            return False
        m = d.sim.model
        wp = np.asarray(d.geom_pos("dishwasher_main_group_g64"), float)
        wh = np.asarray(m.geom_size[m.geom_name2id("dishwasher_main_group_g64")], float)
        door = self.door_points()
        sel = door[(door[:, 2] > wp[2] - wh[2]) & (door[:, 2] < wp[2] + wh[2]) & (np.abs(door[:, 0] - wp[0]) < wh[0])]
        if not len(sel):
            return False
        inner = float(sel[:, 1].max())
        return bool(wp[1] - wh[1] >= inner - tol)

    def rack_pot_path(self, xy, z_low):
        """Waypoints for the held saucepan's origin (handle pointing in) on its way in over
        the rack to above `xy`: over the top edge of the open door, which leans out under the
        rack, then down to `z_low` (rack_pot_z) before the handle reaches the tub's roof, then
        in. Going in at one height, the cup catches the door's edge or the handle the roof."""
        d = self.d
        pts = self.object_points("saucepan") - d.obj_pos("saucepan")
        front, back, bottom = float(pts[:, 1].min()), float(pts[:, 1].max()), float(pts[:, 2].min())
        door = self.door_points()
        door_top = float(door[:, 2].max()) if len(door) else -np.inf
        _, roof_y = self.tub_ceiling()
        # in high enough to clear the door's top edge
        z_high = max(z_low, door_top + 0.02 - bottom)
        # down to z_low where the cup is past every part of the door higher than its bottom
        # will be there, and the handle short of the roof
        high = door[door[:, 2] > z_low + bottom - 0.01] if len(door) else door
        y_lo = (float(high[:, 1].max()) if len(high) else -np.inf) + 0.015 - front
        if not np.isfinite(y_lo):
            y_lo = xy[1]
        y_hi = roof_y - 0.015 - back
        y_mid = y_lo if y_lo <= y_hi else 0.5 * (y_lo + y_hi)
        y_mid = min(y_mid, xy[1])
        y0 = y_mid - 0.03
        d.say(f"saucepan: in over the door edge (z {door_top:.3f}) at z {z_high:.3f}, down at y {y_mid:.3f} (window {y_lo:.3f}..{y_hi:.3f})")
        return [np.array([xy[0], y0, z_high + 0.05]), np.array([xy[0], y0, z_high]),
                np.array([xy[0], y_mid, z_high]), np.array([xy[0], y_mid, z_low])]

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
        # and its lowest point over the top of the rack's front wall, which it passes on the
        # way in (the whisk hangs head down from the hand: caught on the wall, it slides the
        # whole rack in and drops into the tub)
        wall = self.rack_box()["wall_top"]
        low_in = float((self.object_points(name) - o)[:, 2].min())
        if wall + 0.015 - low_in > need:
            need, high = wall + 0.015 - low_in, wall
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
        # (A rack left a little out is shut in by the door, which squares the saucepan's cup
        # up with the front wall on the way. Pressed all the way in first, the rack is at its
        # stop when the door meets the cup, and the cup is shoved deep into the machine, out
        # of the hand's reach for taking it out again.)
        if x is None:
            x = self.rack_lane_x(self.DW_PUSH_X + self.dw_shift(), outside=True)
        return super().push_rack_in(x=x)

    def pan_cup(self):
        """The saucepan's cup in the pan's own frame, read from its collision mesh: centre
        (vessel_geometry's), radius (how far the mesh reaches from that centre on the side
        away from the handle, which runs along -y), and the grip point on the wall there,
        just under the rim. (vessel_geometry's radius takes in more than the cup for some
        pans: 0.215 m on a pan 0.18 m wide.)"""
        cache = self.__dict__.setdefault("_pan_cup", {})
        if not cache:
            d = self.d
            geo = self.env.vessel_geometry("saucepan")
            c = np.asarray(geo["centre"], float)
            loc = (self.object_points("saucepan") - d.obj_pos("saucepan")) @ d.obj_R("saucepan")
            r = float(loc[:, 1].max() - c[1])
            cache.update(centre=c, radius=r, rim=float(geo["rim"]),
                         front=c + np.array([0.0, r - 0.004, float(geo["rim"]) - 0.014]))
        return cache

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
            cup = self.pan_cup()
            r = max(cup["radius"], 0.5 * float(size[0]))
            c = (R @ cup["centre"])[:2]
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

    def grip_zone(self, vessel):
        """Discs (x, y, r) on the rack that the hand needs clear to take `vessel` off it again
        (grab_tool with rack_front): around where its fingers come down, the bowl's left rim
        or the saucepan's cup front."""
        d = self.d
        if vessel == "bowl":
            g = d.obj_pos("bowl") + np.array([-(self.cup("bowl")["radius"] - 0.004), 0.0, 0.0])
        elif vessel == "saucepan":
            g = d.obj_pos("saucepan") + d.obj_R("saucepan") @ self.pan_cup()["front"]
        else:
            return []
        return [(float(g[0]), float(g[1]), self.GRIP_ZONE_R)]

    # how far around the point where the fingers come down nothing may lie (they open 8 cm)
    GRIP_ZONE_R = 0.055

    def rack_spot(self, name, R=None, skip=(), overhang=False, keep=()):
        """A free spot on the pulled-out rack for `name`'s origin, nearest its preferred one, or None.

        The saucepan's cup stands RACK_POT_INSET behind the front wall; with `overhang` (held
        by a side wall, the hand cannot take it that deep under the counter's edge) it may
        stand out over the wall by RACK_POT_OVERHANG instead."""
        rb = self.rack_box()
        front, back = rb["front"], rb["back"]
        if name == "saucepan":
            front += -self.RACK_POT_OVERHANG if overhang else self.RACK_POT_INSET
            back += self.RACK_POT_HANDLE_OVER
        bounds = (rb["tray_right"] - self.RACK_TRAY_LIP, rb["right"], front, back)
        obstacles = self.items_in((rb["left"] - 0.03, rb["right"] + 0.03, rb["front"] - 0.03, rb["back"] + 0.03,
                                   rb["floor"] - 0.01, rb["floor"] + 0.35), skip=(name,) + tuple(skip))
        # `keep`: discs (x, y, r) to leave free (where the hand will come down for something)
        disc = np.array([[a * np.cos(t), a * np.sin(t)] for a in (0.0, 0.5, 1.0) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
        for kx, ky, kr in keep:
            obstacles = np.concatenate([obstacles, np.array([kx, ky]) + kr * disc])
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
        """The whisk lies in `vessel` (its middle over the cup, or the two touching, unless
        its middle is over the other vessel's cup: lying in the bowl beside the saucepan, it
        may touch the saucepan too)."""
        d = self.d
        p = d.obj_pos("whisk")

        def over(v):
            cup = self.cup(v)
            r = self.pan_cup()["radius"] if v == "saucepan" else cup["radius"]  # (see pan_cup)
            return bool(np.linalg.norm((p - cup["centre"])[:2]) < r + 0.03 and p[2] > cup["bottom"] - 0.01)

        if over(vessel):
            return True
        other = {"bowl": "saucepan", "saucepan": "bowl"}.get(vessel)
        if other is not None and over(other):
            return False
        return bool(self.env.check_contact(self.env.objects["whisk"], self.env.objects[vessel]))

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

    def rack_lift(self, name):
        """How far to raise `name`, just taken hold of on the rack, before drawing it out: its
        lowest point to 1.5 cm over the top of the rack's front wall (at least 4 cm), but no
        part that is under the tub's roof up to it."""
        rb = self.rack_box()
        pts = self.object_points(name)
        rise = max(0.04, rb["wall_top"] + 0.015 - float(pts[:, 2].min()))
        roof, roof_y = self.tub_ceiling()
        under = pts[pts[:, 1] > roof_y - 0.01]
        if len(under) and np.isfinite(roof):
            # (not even the 4 cm: the knife's blade, pointing in under the roof, is already
            # close to it once the pick has lifted it, and knocked against it the knife is
            # pushed out of the fingers)
            rise = min(rise, max(0.0, roof - 0.012 - float(under[:, 2].max())))
        return float(rise)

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
            if attempt > first_attempt:
                self.ensure_rack_out()  # (a missed grip presses the rack in)
            z0 = d.obj_pos(name)[2]
            try:
                self.grab_tool(name, attempt, rack_front=True)
            except Failed as exc:
                d.say(f"{exc}; trying again from a different stance")
                d.set_gripper(False)
                self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.05))
                continue
            # out from under the counter's edge first, then up; first straight up, if it
            # hangs lower than the top of the rack's front wall (a shallow bowl does) and
            # would be dragged into it, but not into the tub's roof
            rise = self.rack_lift(name)
            if (rise > 0.04 or name == "knife") and rise > 0.002:
                # (the knife lies between the cutlery tray's rails: up out of them first)
                d.arm_line(d.eef_pos() + np.array([0.0, 0.0, rise]), speed=0.008, max_steps=40, tol=0.01, quiet=True)
            # drawn out rising 4 cm on the way, unless that would take it into the tub's roof
            climb = 0.04 if rise >= 0.04 and name != "knife" else 0.0
            d.arm_line([d.eef_pos()[0], -0.97, d.eef_pos()[2] + climb], speed=0.012, max_steps=60, tol=0.03, quiet=True)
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

    @staticmethod
    def _wrap(a):
        return float((a + np.pi) % (2 * np.pi) - np.pi)

    WRIST_JOINT = "robot0_joint7"

    def pan_rack_turn(self):
        """The turn (rad, counter-clockwise) about the vertical that sets the saucepan's handle
        pointing into the machine (+y). Pointing out of the front it keeps the door from shutting."""
        handle = -self.d.obj_R("saucepan")[:2, 1]
        return self._wrap(np.pi / 2 - np.arctan2(handle[1], handle[0]))

    def wrist_heading(self, headings, turn=0.0):
        """Of the top-down hand yaws `headings` (world xy), the one that keeps the last wrist
        joint furthest inside its range, at the grip and after turning the held thing by
        `turn` (rad, counter-clockwise) about the vertical; with the joint there and then.

        That joint turns the hand about its approach (down): its value for a yaw is read off
        from where it is now and the hand's yaw now (the yaw grows as the joint goes down)."""
        d = self.d
        m = d.sim.model
        lo, hi = m.jnt_range[m.joint_name2id(self.WRIST_JOINT)]
        q_now = d.joint(self.WRIST_JOINT)
        Re = d.eef_R()
        a_now = np.arctan2(Re[1, 1], Re[0, 1])  # (the hand's yaw: its second axis)
        best = None
        for h in headings:
            q_grip = q_now - self._wrap(np.arctan2(h[1], h[0]) - a_now)
            q_end = q_grip - turn
            margin = min(q_grip - lo, hi - q_grip, q_end - lo, hi - q_end)
            if best is None or margin > best[0]:
                best = (margin, np.asarray(h, float), q_grip, q_end)
        return best[1], best[2], best[3]

    def pan_rack_grip(self, stance_back=0.50):
        """Pinch the saucepan, standing on the counter or the stove, by the wall of its cup
        opposite the handle, for the rack.

        Turned so that the handle points into the machine, that wall is then the cup's front:
        the hand lies across the rack, holds the cup from its front, and needs to reach no
        deeper than the front wall for the whole cup to stand behind it. Of the two ways round
        the hand can take the wall, the one for which the wrist has the range for the turn
        (wrist_heading)."""
        d = self.d
        self.home()
        Ro = d.obj_R("saucepan")
        # the handle runs along the pan's -y: the wall opposite it is at its +y
        off = Ro @ self.pan_cup()["front"]
        turn = self.pan_rack_turn()
        h, q_grip, q_end = self.wrist_heading([Ro[:2, 0], -Ro[:2, 0]], turn)
        d.say(f"saucepan: wrist {d.joint(self.WRIST_JOINT):.2f} now, {q_grip:.2f} at the grip, {q_end:.2f} after the turn")
        grip = d.obj_pos("saucepan") + off
        self.drive(self.stand_x(grip[0]), min(self.STANCE_Y, grip[1] - stance_back))
        Chef.pick(self, "saucepan", pitch_deg=90, heading=(h[0], h[1]), offset=tuple(off), lift=0.05, back=0.10, hold_tol=0.22)
        d.say(f"saucepan held by the wall opposite its handle (turn {np.rad2deg(turn):.0f} deg to come)")

    def leaning_on(self, name):
        """Tools (knife, whisk) that touch `name` and would fall once it is taken away: their
        centre of mass is not over the top of anything else they rest on (a knife knocked
        to the counter's edge while cooking, held there by the saucepan beside it)."""
        d = self.d
        m = d.sim.model
        mm, data = m._model, d.sim.data
        root = lambda n: mm.body_rootid[m.body_name2id(self.env.objects[n].root_body)]
        mine = root(name)
        robot = mm.body_rootid[m.body_name2id(self.env.robots[0].robot_model.root_body)]
        out = []
        for n in ("knife", "whisk"):
            if n == name or n not in self.env.objects or self.held_now(n):
                continue
            r = root(n)
            bodies = [b for b in range(mm.nbody) if mm.body_rootid[b] == r]
            mass = sum(float(mm.body_mass[b]) for b in bodies)
            com = sum(float(mm.body_mass[b]) * np.asarray(data.xipos[b], float) for b in bodies) / max(mass, 1e-9)
            touches, over = False, False
            for i in range(data.ncon):
                g1, g2 = int(data.contact[i].geom1), int(data.contact[i].geom2)
                for a, b in ((g1, g2), (g2, g1)):
                    if mm.body_rootid[mm.geom_bodyid[a]] != r:
                        continue
                    rb_ = mm.body_rootid[mm.geom_bodyid[b]]
                    if rb_ == mine:
                        touches = True
                    elif rb_ != robot and rb_ != r and mm.geom_type[b] == 6:
                        # a box it rests on: is the centre of mass over its top, 1 cm in?
                        c = np.asarray(data.geom_xpos[b], float)
                        R = np.asarray(data.geom_xmat[b], float).reshape(3, 3)
                        h = np.asarray(mm.geom_size[b], float)
                        q = R.T @ (com - c)
                        if R[2, 2] > 0.99 and abs(q[0]) < h[0] - 0.01 and abs(q[1]) < h[1] - 0.01:
                            over = True
            if touches and not over:
                out.append(n)
        return out

    def secure_neighbours(self, name):
        """Before taking `name` (on the counter or the stove), set any tool that leans on it
        (leaning_on) back on a counter top, clear of the edges, of everything on it and of the
        appliances: taken away, `name` would let it drop to the floor, out of reach. (With
        nowhere to put it, it is left where it is.)"""
        d = self.d
        m = d.sim.model
        mm = m._model
        for n in self.leaning_on(name):
            p = d.obj_pos(n)
            # the counter tops at the height it lies at, within a short drive
            boxes = []
            for g in range(mm.ngeom):
                gname = m.geom_id2name(g) or ""
                if not gname.startswith("counter") or mm.geom_type[g] != 6 or not mm.geom_contype[g]:
                    continue
                c, h = np.asarray(d.sim.data.geom_xpos[g], float), np.asarray(mm.geom_size[g], float)
                R = np.asarray(d.sim.data.geom_xmat[g], float).reshape(3, 3)
                top = float(c[2] + h[2])
                if R[2, 2] < 0.99 or abs(top - p[2]) > 0.06 or h[1] < 0.10 or abs(c[0] - p[0]) > h[0] + 1.5:
                    continue
                boxes.append((top, (c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1])))
            # one counter top is made of several boxes side by side: join them
            boxes.sort(key=lambda tb: tb[1][0])
            joined = []
            for top, bx in boxes:
                if joined:
                    t0, b0 = joined[-1]
                    if abs(t0 - top) < 0.005 and abs(bx[0] - b0[1]) < 0.01 and abs(bx[2] - b0[2]) < 0.01 and abs(bx[3] - b0[3]) < 0.01:
                        joined[-1] = (t0, (b0[0], bx[1], b0[2], b0[3]))
                        continue
                joined.append((top, bx))
            boxes = [tb for tb in joined if tb[1][1] - tb[1][0] > 0.25]
            foot = self.footprint(n)
            appliances = list(self.appliance_footprints().values())
            half = self.item_half(n)
            best = None
            for top, box in boxes:
                # near the front (easy to take again), 4 cm in from the edges, clear of the
                # appliances standing there (a toaster's lever catches the fingers)
                bounds = (box[0] + 0.04, box[1] - 0.04, box[2] + 0.04, min(box[3] - 0.04, box[2] + 0.24))
                obstacles = self.items_in((box[0] - 0.05, box[1] + 0.05, box[2] - 0.05, box[3] + 0.05, top - 0.01, top + 0.40), skip=(n,))
                prefer = (float(np.clip(p[0], bounds[0], bounds[1])), box[2] + 0.10)
                spot = self.free_spot(foot, bounds, obstacles, prefer, gap=0.02,
                                      ok=lambda x, y: not any(self.hits((x, y), half, bx, clear=0.03) for bx in appliances))
                if spot is not None and (best is None or abs(spot[0] - p[0]) < abs(best[1][0] - p[0])):
                    best = (top, spot)
            if best is None:
                d.say(f"the {n} leans on the {name} at the counter's edge, and there is no room on the counter for it; leaving it")
                continue
            d.say(f"the {n} leans on the {name} at the counter's edge: setting it down at {np.round(best[1], 3)} first")
            self.grab_tool(n)
            self.carry(fwd=0.40)
            self.deliver(n, best[1], floor_z=best[0])
            self.home()

    def to_rack(self, name):
        """Tool from wherever it lies onto the pulled-out dishwasher rack."""
        d = self.d
        self.ensure_rack_out()
        if name in ("saucepan", "bowl") and d.obj_pos(name)[2] > 0.85:
            self.secure_neighbours(name)
        self.pan_front_grip = False
        for attempt in range(3):
            z0 = d.obj_pos(name)[2]
            try:
                if name == "saucepan" and attempt < 2:
                    self.pan_rack_grip(stance_back=0.50 + 0.04 * attempt)
                    self.pan_front_grip = True
                else:
                    self.pan_front_grip = False
                    self.grab_tool(name, attempt)
            except Failed as exc:
                # (Chef.pick tried four times already: a different stance or grip next)
                d.say(f"{exc}; trying again a different way")
                d.set_gripper(False)
                self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.05))
                if attempt == 2:
                    raise
                continue
            if name in ("bowl", "saucepan") and d.eef_pos()[1] - d.base_pos()[1] > 0.45:
                # The bowl hangs from its rim. Lifted straight up that far out, the
                # wrist runs out of range and the bowl swings away: draw it in first.
                # (So does the saucepan taken by its far wall, which may stand under a
                # microwave over the stove besides.)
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

    WHISK_LIFT_OFF = 0.06  # straight up off the whisk once let go on the rack

    def onto_rack(self, name, avoid=()):
        """Set the held tool down on the pulled-out rack: the knife in the cutlery tray, the
        whisk in the bowl if it is on the rack and not in `avoid`, anything else on the free
        spot nearest its preferred one. (Not in the saucepan: the cup is too small for the
        whisk to lie in, and it slides off the side of the rack.)"""
        d = self.d
        vessel = None
        # the saucepan held by the wall opposite its handle (pan_rack_grip), or by a side wall
        front_grip = name == "saucepan" and getattr(self, "pan_front_grip", False)
        if name == "whisk":
            vessel = "bowl" if "bowl" not in avoid and self.on_rack("bowl") else None
        if name == "knife":
            # in the cutlery tray along the rack's left side, handle towards the robot
            tray = d.geom_pos("dishwasher_cutlery_0")
            xy = (float(tray[0]) - self.RACK_KNIFE_LEFT, float(tray[1]) - 0.07)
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
            # (set aside out of a vessel, the whisk stays clear of where the hand comes down for it)
            keep = [z for v in avoid if self.on_rack(v) for z in self.grip_zone(v)] if name == "whisk" else []
            xy = self.rack_spot(name, R=R, overhang=name == "saucepan" and not front_grip, keep=keep)
            if xy is None and keep:
                # (a crowded rack: anywhere it fits, then)
                xy = self.rack_spot(name, R=R, overhang=name == "saucepan" and not front_grip)
            if xy is None:
                raise Failed(f"no room for the {name} on the rack")
        d.say(f"{name} goes onto the rack at {np.round(xy, 3)}" + (f", into the {vessel}" if vessel else ""))
        off = d.obj_pos(name) - d.eef_pos()
        if front_grip:
            # where it will be from the hand once turned
            off = axis_rot([0.0, 0.0, 1.0], self.pan_rack_turn()) @ off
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
            # of the front it keeps the door from shutting. Held by a side wall:
            # clockwise, the wrist has the range for that, not for the other way.
            # Held by the wall opposite the handle: the short way round
            # (pan_rack_grip chose the hand's yaw for that).
            R0 = d.goal_R.copy()
            p0 = d.eef_pos().copy()
            handle = -d.obj_R("saucepan")[:2, 1]
            if front_grip:
                need = -self.pan_rack_turn()  # (clockwise positive, as below)
            else:
                need = (np.arctan2(handle[1], handle[0]) - np.pi / 2) % (2 * np.pi)  # clockwise turn to +y
            steps = int(np.ceil(abs(need) / np.deg2rad(30.0)))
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
            self.rack_lower(name, xy, reach_y=self.RACK_POT_REACH_Y if name == "saucepan" and not front_grip else None)
        if name == "whisk":
            # Straight up off it first. Drawn out at once, the open fingers still round
            # its handle pulled the whisk out of the bowl onto the door (seed 1), and the
            # closing door knocked it to the bottom of the machine.
            e = d.eef_pos()
            d.arm_line([e[0], e[1], e[2] + self.WHISK_LIFT_OFF], speed=0.008, max_steps=40, tol=0.02, quiet=True)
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
            if off[1] > 0.03:
                # held by the front of its cup (pan_rack_grip / grab_tool): the hand where it
                # would be holding a side wall, the pan that much further in
                target[1] += off[1]
        if name == "knife":
            target[1] = handle[1] + 0.14  # the blade towards the back
        # all of it inside the drawer's walls, as it hangs from the hand now
        lo, hi, _, _ = self.drawer_box(drawer)
        rel = self.object_points(name) - d.obj_pos(name)
        for k in (0, 1):
            a, b = lo[k] + 0.015 - rel[:, k].min(), hi[k] - 0.015 - rel[:, k].max()
            if a <= b:
                target[k] = float(np.clip(target[k], a, b))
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

    def turn_handle_across(self, name="saucepan"):
        """The saucepan is in the hand, held from above: turn the hand about the vertical
        until its handle runs across (along x). Off the rack its handle points into the
        machine, and 0.30 m long that way it does not fit the cabinet floor (0.29 m deep
        inside its margins; seed 7: no room for it in cab_2)."""
        d = self.d
        self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.15))
        handle = -d.obj_R(name)[:2, 1]
        ang = float(np.arctan2(handle[1], handle[0]))
        turns = sorted(((t - ang + np.pi) % (2 * np.pi) - np.pi for t in (0.0, np.pi)), key=abs)
        p0, R0 = d.eef_pos().copy(), d.goal_R.copy()
        for turn in turns:  # the nearer way round first; the other if the wrist will not go
            n = int(abs(turn) / 0.25) + 1
            for k in range(1, n + 1):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], turn * k / n) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
            d.wait(5)
            handle = -d.obj_R(name)[:2, 1]
            if abs(handle[0]) > 0.9 * np.linalg.norm(handle):
                break
            d.arm_to(p0, R0, max_steps=80, tol=0.03, rot_tol=0.08, quiet=True)
        d.say(f"{name}: handle along {np.round(handle / max(np.linalg.norm(handle), 1e-9), 2)}")
        if not self.held(name, self.held_tol(name)):
            raise Failed(f"dropped the {name} while turning it")

    RACK_TOOL_STOW = True  # knife and whisk off the rack into a cabinet: as stow_in_cabinet

    def rack_to_cabinet(self, name, cab):
        """Fetch a tool from the pulled-out dishwasher rack and set it down in the open overhead cabinet `cab`.

        The tool stays in the grip it was taken off the rack with (from above), so it goes
        into the cabinet hanging under the hand: in over the cabinet's front edge, along
        to a free spot of its floor, and down."""
        d = self.d
        self.home()
        self.lift_off_rack(name)
        if name in self.VESSELS:
            # Held from above by its wall it hangs and swings, and with the hand pointing down
            # the arm sags 12 cm at the reach into the cabinet: the bottom caught the front
            # edge and the saucepan fell into the sink (seed 7). Set it down on its counter
            # spot (the saucepan with its handle across, to fit the shelf) and put it in
            # from there with the front grip that takes it out (put_in_cabinet).
            if name == "saucepan":
                self.turn_handle_across(name)
            kw = dict(floor_z=0.919, stance_y=-0.98, drop=0.004, above=0.16) if name == "saucepan" \
                else dict(stance_y=-0.98, drop=0.004, above=0.14)
            self.deliver(name, self.counter_spot(name), **kw)
            self.home()
            self.put_in_cabinet(cab, name, self.cabinet_floor_spot(cab))  # checks that it is in
            return
        if name in ("knife", "whisk") and self.RACK_TOOL_STOW:
            # Hanging under a hand that points down, the hand stopped 11 cm short of the
            # cabinet floor's middle at that height, and the knife was let go over the
            # front edge and fell onto the counter (seed 19). Turned across and tipped
            # forward (turn_for_cabinet), it goes in under the shelf as from the counter.
            self.carry(fwd=0.40, z=max(d.eef_pos()[2], 1.15))
            self.stow_in_cabinet(cab, name, self.cabinet_floor_spot(cab))  # checks that it is in
            return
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
        "knob_memory": state["knob_memory"],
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
