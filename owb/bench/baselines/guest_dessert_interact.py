"""The middle interface for the guest dessert (docs/guest-middle-interface.md).

The lemon tart's middle interface (`lemon_tart_interact`, docs/middle-interface.md) on the
guest dessert's scene, with the same 12 commands, reach rules, listing, feedback, settle
times, bumper and guards. `GuestMiddleInterface` subclasses `MiddleInterface` and changes
only what the guest scene needs (the page's "Generalised" list):

1. indexed objects (four saucepans, tart pans and butters, 33 fruit pieces): name tests go
   through `kind_of`; raw pieces are read through the skills' `EnvView`;
2. room doors ("door"): open / close only, swung away from the robot, guarded;
3. seats ("placemat (colour)"): put(seat) sets a tart pan on the placemat's centre, or a name
   card at the seat's card spot;
4. name cards are pinched between the finger pads (the task reads a card only so), not hung;
5. one pour moves one dose (`DOSE` grains), the guest pour skill's amount;
6. several pieces in one vessel (4 strawberry halves, 5 blueberries);
7. multi-vessel destinations: the lemon packer, plus the stovetop row in front of the
   microwave (the back burners are under it);
8. the fridge drawer (the punnets) opens and closes as a drawer.

Everything the evaluator scores comes from the task's own tracker on the simulator state.
"""
from __future__ import annotations

import math

import numpy as np

from . import lemon_tart_interact as lti
from .lemon_tart_interact import (BEARING, FAR, NO_ROOM, NOT_THIS, NOTHING_POURS, PUT_DEPTH, REACH, REACH_FIXTURE,
                                  Diagnostics, MiddleInterface, MiddleTargets, Refusal, rz, yaw_of)

COMMANDS = lti.COMMANDS
OPTIONS = lti.OPTIONS
MAX_REPEAT = lti.MAX_REPEAT
schema, decode, describe = lti.schema, lti.decode, lti.describe
TEXT_CHANNELS = ("name_card", "room", "time_of_day")

ROOM_DOOR_OPEN = 1.50  # rad (of 1.59): an opened room door, swung away from the robot
CARD_SPOT = 0.0885  # a seat's card stands this far from its placemat's centre, toward the seat
STOVE_Z = 0.92
FDRAWER_PULL = 0.40  # the fridge drawer comes this far out (of 0.417), as the skills pull it
FDRAWER_OPEN = 0.30

# Budgets: 2x the largest verified guest middle-oracle run, per count (seeds 1, 7, 19, 23;
# seed 19 is the largest in all three).
BUDGET = dict(calls=6338, decisions=11800, control_steps=60730,
              # a safety cap, not the budget: 6338 calls at 24 s each (as the lemon tart's: about
              # 2 s of simulation per call, plus about 22 s for the model to answer)
              wall_seconds=152112,
              source="2x the largest middle oracle (seeds 1, 7, 19, 23: 3169 calls, 5900 decisions, 30365 "
                     "control steps), owb/scripts/guest_dessert_middle_oracle.py")


def _g():
    from owb.tasks import guest_dessert_prep as gprep
    return gprep


def kind_of(name):
    """What a guest name is for the rules: butter, lemon, strawberry, blueberry, saucepan,
    tart_pan, name_card, or the name itself (bowl, whisk, flour, ...)."""
    for base in ("saucepan", "tart_pan", "name_card", "butter", "lemon", "strawberry", "blueberry"):
        if name == base or name.startswith(base + "_"):
            return base
    return name


CUPS = ("bowl", "saucepan")  # kinds that take pieces, a pour and a stir
CUTTABLE = ("butter", "lemon", "strawberry")
CONTAINERS = ("flour", "sugar", "egg")


# ---------------------------------------------------------------------------- bench
class GuestBench:
    """The few writers the lemon middle reads off its posing bench, for the guest's indexed pieces."""

    def __init__(self, env):
        from owb.scripts.lemon_tart_sensing_check import Bench
        self.env, self.sim = env, env.sim
        self._lemon = Bench(env)

    def _joint(self, name):
        return self.env.prep._free_joint(name)

    def _piece_joint(self, piece):
        return f"{piece}_joint" if piece.endswith("_half_b") else self.env.prep._free_joint(piece)

    def piece_centres(self):
        """The centre of each unit: `<piece>` (half A, or a whole blueberry) and `<piece>_half_b`."""
        g, kit = _g(), self.env.prep
        out = {}
        for piece in g.CUT_PIECES:
            c = np.asarray(g.CUT_SPEC[kind_of(piece)]["centre"], float)
            pa, ra = kit._pose(piece)
            jb = self.sim.model.body_name2id(f"{piece}_half_b")
            pb, rb = np.array(self.sim.data.body_xpos[jb]), np.array(self.sim.data.body_xmat[jb]).reshape(3, 3)
            out[piece] = pa - ra @ c
            out[f"{piece}_half_b"] = pb + rb @ c
        for b in g.BLUEBERRIES:
            out[b] = kit._pose(b)[0]
        return out

    def shift_piece(self, piece, delta):
        joint = self._piece_joint(piece)
        a = self.sim.model.get_joint_qpos_addr(joint)[0]
        self.sim.data.qpos[a:a + 3] += delta
        self.sim.forward()

    def _door(self, place, opening):
        return self._lemon._door(place, opening)

    def in_container(self, points, name):
        return self._lemon.in_container(points, name)


# ---------------------------------------------------------------------------- targets
def _targets_class():
    from .guest_dessert_skills_full import GuestTargetsFull

    class GuestMiddleTargets(MiddleTargets, GuestTargetsFull):
        """The guest skills' stable ids (GuestTargetsFull: kitchen items, pieces, punnets, the fridge
        drawer, doors, seats), plus "counter", in the lemon middle's two tiers."""

        def __init__(self, ui):
            GuestTargetsFull.__init__(self, ui.view, ui.chef)
            self.ui = ui
            key = ("fixture", "counter")
            self.ids[key] = max(self.by_id) + 1
            self.by_id[self.ids[key]] = key

        def point(self, key):
            cls, name = key
            ui = self.ui
            if cls == "half":
                piece, which = name.split(":")
                if not ui.env.prep.cut[piece]:
                    return None
                return ui.bench.piece_centres()[piece if which == "0" else f"{piece}_half_b"]
            if cls == "item" and kind_of(name) in CUTTABLE and ui.env.prep.cut.get(name):
                return None  # cut: its halves are the targets
            if cls == "item" and name in _g().NAME_CARDS and name in getattr(ui.env, "cleared_cards", ()):
                return None
            if key == ("fixture", "counter"):
                return ui.counter_point()
            if cls == "seat":
                s = ui.seat(name)
                return np.array([s["mat"][0], s["mat"][1], s["top"] + 0.05])
            p = GuestTargetsFull.point(self, key)
            if p is not None and p[2] < -1.0:
                return None
            return p

        def reach(self, key):
            if key[0] in ("drawer", "cabinet", "knob", "door") or key[1] in lti.FIXTURE_DOORS + ("fridge_drawer",):
                return REACH_FIXTURE
            return REACH

        def visible(self, key):
            ui = self.ui
            if key[1] in ("strawberry_punnet", "blueberry_punnet", "fridge_drawer") and not ui.is_open("fridge"):
                return False
            if key[0] in ("item", "half") and ui.in_shut_fridge_drawer(key):
                return False
            if not MiddleTargets.visible(self, key):
                return False
            # the guest's own walls and doors are transparent to rays (their collision geoms are
            # invisible): across rooms, a target is seen only through an open doorway (the guest
            # skills' rule, NavTargetsMixin.room_visible)
            return key == ("fixture", "counter") or self.room_visible(self.point(key))

    return GuestMiddleTargets


class GuestDiagnostics(Diagnostics):
    """The lemon middle's evaluator-only request log; the guest restore window is the tracker's
    (ingredients_out .. ingredients_restored), its trip from fillings_off_stove (when the returns
    can start)."""

    def _restore_trip(self):
        done = self.ui.env.tracker.done
        return done["fillings_off_stove"] and done["crusts_out"] and not done["ingredients_restored"]

    def _pending(self):
        env = self.ui.env
        homes, state = env.homes, self.ui.sense()
        pending = {homes[n] for n in ("flour", "sugar") if homes[n] not in state["inside"].get(n, ())}
        pending.add("fridge")
        pending.add(homes["recipe_card"])
        return pending


# ---------------------------------------------------------------------------- the interface
class GuestMiddleInterface(MiddleInterface):
    """One decision at a time on a GuestDessert env (docs/guest-middle-interface.md)."""

    def _helpers(self):
        from owb.scripts.guest_dessert_full import EnvView
        from .guest_dessert_skills_full import GuestChefFull, GuestDriverFull

        driver = GuestDriverFull(self.env, None, verbose=False)
        self.view = driver.env if isinstance(driver.env, EnvView) else EnvView(self.env)
        self.pinch = None  # a pinched name card: dict(name, joint, rel_p, rel_R)
        # a carried flour, sugar or egg container's grains stay awake (live contacts, no
        # gravity compensation) while the hand writes them: grain sleep would otherwise
        # switch them off or on under the carry, and the release would restore stale flags
        self.env.prep.keep_awake = self._held_containers
        return GuestBench(self.env), GuestChefFull(driver)

    def _make_targets(self):
        return _targets_class()(self)

    def _make_diagnostics(self):
        return GuestDiagnostics(self)

    @property
    def gripper(self):
        return "close" if self.held is not None and self.held.get("pinch") else "open"

    # ------------------------------------------------------------------ names
    def obj_pose(self, name):
        if name in self.env.objects:
            return self.pose(self.env.obj_body_id[name])
        return self.pose(self.m.body_name2id(name))

    def _obj(self, name):
        return self.view.objects[name]

    def is_out(self, name):
        p, R = self.obj_pose(name)
        return not self.stored_in(name) and p[2] > 0.70 and R[2, 2] > 0.9

    def stored_in(self, name):
        st = self.sense()
        if name in st["inside"]:
            return set(st["inside"][name])
        info = st["pieces"].get(name)
        if info is not None:
            return set().union(*[set(s) for s in info["storage"]])
        return set()

    def seat(self, name):
        from owb.tasks import guest_dessert_world as world
        return world.living_room_seats(self.env.room_by_door)[name]

    def in_shut_fridge_drawer(self, key):
        cls, name = key
        piece = name.split(":")[0]
        if kind_of(piece) not in ("strawberry", "blueberry", "lemon", "butter"):
            return False
        return self.chef.in_fridge_drawer(piece) and self.chef.fdrawer_out() < FDRAWER_OPEN

    # ------------------------------------------------------------------ where things are
    def place_of(self, key):
        cls, name = key
        if cls == "door" or name in ("fridge_drawer",):
            return None
        return super().place_of(key)

    def is_open(self, place):
        if place == "fridge_drawer":
            return self.is_open("fridge") and self.chef.fdrawer_out() > FDRAWER_OPEN
        return super().is_open(place)

    def door_angle(self, door):
        from owb.tasks import guest_dessert_world as world
        return world.door_angles(self.env)[door]

    # ------------------------------------------------------------------ contents
    def contents(self, name):
        """What travels with `name`: grains, pieces and lumps, in its own frame."""
        from owb.tasks import guest_dessert_mix as mix
        g = _g()
        env = self.env
        kind = kind_of(name)
        p, R = self.obj_pose(name)
        grains, free = [], []
        st = self.sense(fresh=True)
        if name in env.objects:
            pts_all = env.prep.grain_positions()
            if kind in CONTAINERS:
                pts = pts_all[name]
                mask = self.bench.in_container(pts, name) & ~env.prep.frozen[name]
                grains += [(name, int(i), R.T @ (pts[i] - p)) for i in np.flatnonzero(mask)]
            elif name in mix.VESSELS:
                for ing, where in st["grain_where"].items():
                    pts = pts_all[ing]
                    grains += [(ing, int(i), R.T @ (pts[i] - p)) for i in np.flatnonzero(where == name)]
            elif kind == "tart_pan":
                for ing, pts in pts_all.items():
                    grains += [(ing, int(i), R.T @ (pts[i] - p)) for i in np.flatnonzero(self._in_cup(pts, name, 0.03))
                               if not env.prep.frozen[ing][i]]
        if name in mix.VESSELS:
            for piece, info in st["pieces"].items():
                for k, v in enumerate(info["vessel"]):
                    if v == name:
                        joint = env.prep._free_joint(piece) if k == 0 else f"{piece}_half_b_joint"
                        free.append(self._free_entry(joint, p, R))
        if name in mix.VESSELS or kind == "tart_pan":
            free += [self._free_entry(f"{lump}_joint", p, R) for lump, where in st["lumps"].items() if where == name]
        if kind in CUTTABLE and name in env.prep.cut and not env.prep.cut[name]:  # (a half_b unit has no cut flag)
            free.append(self._free_entry(f"{name}_half_b_joint", p, R))
        return grains, free

    def move_with_contents(self, name, pos, R):
        grains, free = self.contents(name)
        self.write_free(self.env.prep._free_joint(name), pos, R)
        self._apply_contents(grains, free, pos, R)
        self.sim.forward()

    def _resting_on(self, base):
        roots = {n: self.m.body_name2id(o.root_body) for n, o in self.env.objects.items()}
        held = None if self.held is None else self.held["name"]
        group, more = set(base), set()
        while True:
            ids = {roots[n] for n in group | more if n in roots}
            new = set()
            for i in range(self.dd.ncon):
                c = self.dd.contact[i]
                r1, r2 = (int(self.mm.body_rootid[self.mm.geom_bodyid[gg]]) for gg in (c.geom1, c.geom2))
                for a, b in ((r1, r2), (r2, r1)):
                    if a in ids:
                        for n, r in roots.items():
                            if r == b and n not in group and n not in more and n != held:
                                new.add(n)
            if not new:
                return sorted(more)
            more |= new

    def _drawer(self, place, opening):
        """The lemon drawer rule (DRAWER_PULL, riders move along) for the guest's drawers."""
        joint = f"{place}_slidejoint"
        lo, hi = (float(v) for v in self.mm.jnt_range[self.m.joint_name2id(joint)])
        target = max(lo, -lti.DRAWER_PULL) if opening else 0.0
        if lo >= 0:
            target = min(hi, lti.DRAWER_PULL) if opening else 0.0
        st = self.sense(fresh=True)
        riders = [n for n in self.env.objects if place in st["inside"].get(n, ())
                  and (self.held is None or n != self.held["name"])]
        riders += self._resting_on(riders)
        before = self._rack_body_pos(joint)
        self.set_joint(joint, target)
        self.sim.forward()
        delta = self._rack_body_pos(joint) - before
        for n in riders:
            p, R = self.obj_pose(n)
            self.move_with_contents(n, p + delta, R)
        self.env._flow_state_at = None

    def _fridge_drawer(self, opening):
        """The fridge drawer (with the punnets): its pieces ride along."""
        joint = self.chef.FDRAWER_JOINT
        g = _g()
        riders = [n for n in g.FRUIT + g.BUTTERS if self.chef.in_fridge_drawer(n)]
        before = self._rack_body_pos(joint)
        self.set_joint(joint, FDRAWER_PULL if opening else 0.0)
        self.sim.forward()
        delta = self._rack_body_pos(joint) - before
        for piece in riders:
            self.bench.shift_piece(piece, delta)
            if piece in g.CUT_PIECES:
                self.bench.shift_piece(f"{piece}_half_b", delta)
        self.env._flow_state_at = None

    # ------------------------------------------------------------------ carrying
    def _held_containers(self):
        h = self.held
        return (h["name"],) if h is not None and h["name"] in CONTAINERS else ()

    def attach(self, key, name, joint, body_id):
        g = _g()
        if name in CONTAINERS:
            # its grains may sleep (no contacts, gravity compensated): wake them where they
            # are, so the carry saves (and the release restores) their live contact flags
            self.env.prep._wake_grains(name)
            self.sim.forward()
        super().attach(key, name, joint, body_id) if name not in g.NAME_CARDS else self._pinch(key, name, joint, body_id)
        if kind_of(name) in CUTTABLE and name in g.CUT_PIECES and not self.env.prep.cut[name] and "weld" not in self.held:
            self._weld(name, False)
            self.held["weld"] = name

    def _weld(self, name, on):
        self.dd.eq_active[self.env.prep.ids()["eq"][name]] = 1 if on else 0

    def _pads(self):
        """Mid-point between the two finger pads and the closing axis (world)."""
        pts = []
        for side in ("right_finger1", "right_finger2"):
            gs = [gg for gg in range(self.mm.ngeom) if self.robot_geom[gg]
                  and side in (self.m.geom_id2name(gg) or "") and "pad" in (self.m.geom_id2name(gg) or "")]
            pts.append(np.mean([self.d.geom_xpos[gg] for gg in gs], axis=0))
        mid = 0.5 * (pts[0] + pts[1])
        axis = pts[1] - pts[0]
        return mid, axis / max(np.linalg.norm(axis), 1e-9)

    def _pinch(self, key, name, joint, body_id):
        """A name card between both finger pads: its thin side across the closing axis, its
        contacts on (the task reads a card only while both pads touch it)."""
        mid, axis = self._pads()
        eef = self.ctl.eef_pos()
        yaw = self.ctl.base_yaw()
        # the card's own frame: x along its width, y its thin side, z up
        y = np.array([axis[0], axis[1], 0.0])
        y /= max(np.linalg.norm(y), 1e-9)
        R = np.column_stack([np.cross(y, [0.0, 0.0, 1.0]), y, [0.0, 0.0, 1.0]])
        size = np.asarray(self.env.objects[name].size, float)
        centre = mid - np.array([0.0, 0.0, 0.5 * size[2] - 0.02])  # the pads hold its top 2 cm
        origin = centre - R @ (np.asarray(self.env.objects[name].bottom_offset, float) + [0, 0, 0.5 * size[2]])
        self.held = dict(key=key, name=name, joint=joint, body=body_id, grains=[], free=[],
                         rel_R=rz(-yaw) @ R, rel_p=rz(-yaw) @ (origin - eef), saved={}, pinch=True)
        self._pin()
        self.sim.forward()

    def carry_pose(self):
        h = self.held
        if h.get("pinch"):
            yaw = self.ctl.base_yaw()
            return self.ctl.eef_pos() + rz(yaw) @ h["rel_p"], rz(yaw) @ h["rel_R"]
        return super().carry_pose()

    def carried(self, key):
        h = self.held
        if h is None:
            return False
        if key == h["key"]:
            return True
        cls, name = key
        joints = {f[0] for f in h["free"]}
        if cls == "half":
            piece, which = name.split(":")
            joint = self.env.prep._free_joint(piece) if which == "0" else f"{piece}_half_b_joint"
            return joint in joints or (h["name"] == piece and which == "0")
        if cls == "item":
            try:
                return self.env.prep._free_joint(name) in joints
            except Exception:
                return False
        return False

    # ------------------------------------------------------------------ shapes, occupancy
    def _held_shape(self):
        g = _g()
        h = self.held
        name = h["name"]
        if name in self.env.objects:
            obj = self.env.objects[name]
            return 0.5 * np.asarray(obj.size, float), np.asarray(obj.bottom_offset, float)
        piece = name.replace("_half_b", "")
        kind = kind_of(piece)
        if kind == "blueberry":
            half = np.full(3, g.BLUEBERRY_HALF)
            return half, np.array([0.0, 0.0, -g.BLUEBERRY_HALF])
        full = 0.5 * np.asarray(self._obj(piece).size, float)
        if not self.env.prep.cut[piece]:
            return full, np.array([0.0, 0.0, -full[2]])
        half = np.array([full[0], full[1] / 2, full[2]])
        centre = np.asarray(g.CUT_SPEC[kind]["centre"], float) * (1 if name.endswith("_half_b") else -1)
        return half, centre + np.array([0.0, 0.0, -half[2]])

    def _occupancy(self):
        from owb.tasks import guest_dessert_mix as mix
        g = _g()
        h = self.held
        skip = set() if h is None else {h["joint"]} | {f[0] for f in h["free"]}
        boxes = []
        for n, obj in self.env.objects.items():
            if obj.joints[0] in skip:
                continue
            p, R = self.obj_pose(n)
            if p[2] < -1.0:
                continue
            half = 0.5 * np.asarray(obj.size, float)
            centre = p + R @ (np.asarray(obj.bottom_offset, float) + np.array([0.0, 0.0, half[2]]))
            ext = np.abs(R) @ half
            boxes.append((centre - ext, centre + ext))
        centres = self.bench.piece_centres()
        for unit, c in centres.items():
            piece = unit.replace("_half_b", "")
            joint = f"{unit}_joint" if unit.endswith("_half_b") else self.env.prep._free_joint(piece)
            if joint in skip or c[2] < -1.0:
                continue
            r = g.BLUEBERRY_HALF if kind_of(piece) == "blueberry" else 0.5 * float(max(self._obj(piece).size[:2]))
            boxes.append((c - r, c + r))
        for lump in mix.LUMPS:
            if f"{lump}_joint" in skip:
                continue
            c = self.lump_centre(lump)
            if c[2] > -1.0:
                boxes.append((c - 0.035, c + 0.035))
        return boxes

    # ------------------------------------------------------------------ interactions
    def _do_open(self, key, option):
        if key[0] == "door":
            return self._room_door(key[1], True)
        if key[1] == "fridge_drawer":
            self._need_empty()
            if self.is_open("fridge_drawer"):
                raise Refusal("it is already open")
            self._guarded(lambda: self._fridge_drawer(True))
            return None
        return super()._do_open(key, option)

    def _do_close(self, key, option):
        if key[0] == "door":
            return self._room_door(key[1], False)
        if key[1] == "fridge_drawer":
            self._need_empty()
            if self.chef.fdrawer_out() < 0.02:
                raise Refusal("it is already closed")
            self._guarded(lambda: self._fridge_drawer(False), closing=True)
            return None
        if key == ("fixture", "fridge") and self.chef.fdrawer_out() > 0.02:
            raise Refusal("something is in the way")  # the drawer stands out under the door
        return super()._do_close(key, option)

    def _room_door(self, door, opening):
        """A room door swings open away from the robot (to ROOM_DOOR_OPEN) or shut; guarded as the
        lemon's doors are (the bumper rules: never into the robot or a loose thing)."""
        from owb.tasks import guest_dessert_world as world
        self._need_empty()
        angle = self.door_angle(door)
        if opening:
            if abs(angle) > world.DOOR_OPENED:
                raise Refusal("it is already open")
            g = world.door_geometry(door)
            side = self.chef.nav_side(door)  # -1: the robot is on the kitchen side
            sign = g["into_room"] if side < 0 else -g["into_room"]
            self._guarded(lambda: world.set_door(self.env, door, sign * ROOM_DOOR_OPEN))
        else:
            if abs(angle) < world.DOOR_REARMED:
                raise Refusal("it is already closed")
            self._guarded(lambda: world.set_door(self.env, door, 0.0), closing=True)
        return None

    def _do_take(self, key, option):
        cls, name = key
        g = _g()
        if cls not in ("item", "half"):
            raise Refusal(NOT_THIS)
        self._need_empty()
        if cls == "half":
            piece, which = name.split(":")
            unit = piece if which == "0" else f"{piece}_half_b"
            joint = self.bench._piece_joint(unit)
            self.attach(key, unit, joint, self._jbody(joint))
            return None
        joint = self.env.prep._free_joint(name)
        if name in self.env.objects and "toaster_oven" in self.stored_in(name) and \
                self.joint(lti.OVEN_RACK) < self.top(lti.OVEN_RACK) - 0.02:
            raise Refusal(FAR)
        self.attach(key, name, joint, self._jbody(joint))
        return None

    def _do_put(self, key, option):
        self._need_held()
        cls, name = key
        if cls == "item" and kind_of(name) in CUPS:
            return self._put_piece(name)
        if cls == "seat":
            return self._put_seat(name)
        if key == ("fixture", "fridge_drawer"):
            raise Refusal(NOT_THIS)
        return super()._do_put(key, option)

    def put_slot(self, key):
        if self.held is not None and key[0] == "item" and kind_of(key[1]) in CUPS:
            h, snap = self.held, self._snapshot()
            try:
                self._put_piece(key[1])
            except Refusal:
                return False
            self._reattach(h, snap)
            return True
        if self.held is not None and key[0] == "seat":
            h, snap = self.held, self._snapshot()
            try:
                self._put_seat(key[1])
            except Refusal:
                return False
            self._reattach(h, snap)
            return True
        return super().put_slot(key)

    def _reattach(self, h, snap):
        if h.get("pinch"):
            self._restore(snap)
            self.held = h
            self._pin()
            self.sim.forward()
            return
        super()._reattach(h, snap)

    def _put_seat(self, seat):
        """A tart pan onto the seat's placemat centre, a name card at its card spot; geometry only."""
        h = self.held
        s = self.seat(seat)
        mat = np.array([s["mat"][0], s["mat"][1]])
        kind = kind_of(h["name"])
        if kind == "name_card":
            from owb.tasks import guest_dessert_world as world
            spec = next(x for x in world.seats() if x["name"] == seat)
            g = world.door_geometry(next(d for d, r in self.env.room_by_door.items() if r == "living room"))
            facing = spec["facing"][0] * g["u"] + spec["facing"][1] * g["v"]  # toward the table's middle
            xy = mat - CARD_SPOT * facing
            yaw = math.atan2(facing[1], facing[0]) + math.pi / 2
            spots = [(xy, R) for R in (rz(yaw), rz(yaw + math.pi))]
        elif kind == "tart_pan":
            spots = [(mat, rz(self.ctl.base_yaw()) @ h["rel_R"])]
        else:
            raise Refusal(NOT_THIS)
        half, bottom = self._held_shape()
        for xy, R in spots:
            for dz in lti.PUT_LIFTS:
                origin = np.array([xy[0], xy[1], s["top"] + 0.002 + dz]) - R @ bottom
                snap = self._snapshot()
                done = self.release(origin, R)
                if self._item_depth(done) <= PUT_DEPTH and np.linalg.norm(origin - self.ctl.eef_pos()) >= lti.HELD_CLEAR:
                    return None
                self._reattach(done, snap)
        raise Refusal(NO_ROOM)

    def release(self, pos, R):
        h = self.held
        if h.get("pinch"):
            self.write_free(h["joint"], pos, R)
            self.held = None
            self.sim.forward()
            self.env._flow_state_at = None
            return h
        out = MiddleInterface.release(self, pos, R)
        if h.get("weld") and not self.env.prep.cut[h["weld"]]:
            self._weld(h["weld"], True)
        return out

    def _slot_candidates(self, dest, half, bottom, R):
        if dest == ("fixture", "stove"):
            # the row of four in front of the microwave (the back burners are under it), then the
            # front burners: the stovetop's own geometry, nothing about homes
            for x, y in self.chef.STOVE_ROW:
                z = self._down(np.array([x, y]), 1.35, lambda gg: self.stove_geom[gg])
                if z is not None:
                    yield x, y, z[0]
            return
        if self.place_of(dest) == "toaster_oven":
            # four tart pans go on the rack two by two: its corners first (robot's left, then the
            # nearer), stepping inward where the wires do not give a flat footing; then the
            # generic packing (which, packing from one side, can leave room for only three)
            ext = (np.abs(R) @ half)[:2]
            yaw = self.ctl.base_yaw()
            left = np.array([-math.sin(yaw), math.cos(yaw)])
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            base = self.ctl.base_pos()[:2]
            for lo, hi in self._storage_boxes("toaster_oven"):
                if hi[2] - lo[2] < 2 * half[2] + 0.01:
                    continue
                a, b = lo[:2] + ext + 0.005, hi[:2] - ext - 0.005
                corners = [np.array([x, y]) for x in (a[0], b[0]) for y in (a[1], b[1])]
                corners.sort(key=lambda c: (round(-float(c @ left), 2), round(float((c - base) @ fwd), 2)))
                for c in corners:
                    inward = np.sign(0.5 * (a + b) - c)
                    for d in (0.0, 0.01, 0.02):
                        xy = c + d * inward
                        # (rays from just above the pan, under the oven front frame that the
                        # back half of the drawn-out rack stays beneath)
                        z = self._flat(xy, ext, lo[2] + 2 * half[2] + 0.03, lambda g: self.static_geom[g],
                                       (lo[2] - 0.03, lo[2] + 0.06), 0.012)
                        if z is not None:
                            yield xy[0], xy[1], z
                            break
        yield from super()._slot_candidates(dest, half, bottom, R)

    def _put_piece(self, vessel):
        """A piece into the bowl or a saucepan: on the cup's floor (or on what is already there),
        lowest free spot first; the whisk and the knife are laid in as in the lemon tart."""
        g = _g()
        h = self.held
        piece = h["name"]
        if piece in lti.TOOLS_IN_CUPS:
            return self._put_tool_in(vessel)
        base = piece.replace("_half_b", "")
        kind = kind_of(base)
        if h["key"][0] != "half" and kind != "blueberry":
            raise Refusal(NO_ROOM)
        if not self.is_out(vessel):
            raise Refusal(NO_ROOM)
        if kind == "blueberry":
            offset, lift = np.zeros(3), g.BLUEBERRY_HALF
        else:
            offset = np.asarray(g.CUT_SPEC[kind]["centre"], float) * (1 if piece.endswith("_half_b") else -1)
            _, R0 = self.carry_pose()
            hs, _ = self._held_shape()
            lift = float((np.abs(R0) @ hs)[2])
        _, R = self.carry_pose()
        pos, Rv, radius, bottom, rim = self.env._vessel_frame(vessel)
        spots = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in (0.02, 0.03, 0.04, 0.055)
                                for a in np.arange(8) * math.pi / 4 if r < radius - 0.015]
        for extra in (0.0, 0.01, 0.02, 0.03, 0.045):
            for dx, dy in spots:
                centre = pos + Rv @ np.array([dx, dy, bottom + 0.004 + lift + extra])
                if centre[2] - lift > pos[2] + rim:  # (its bottom inside: stacked, it may stand above the rim)
                    continue
                snap = self._snapshot()
                done = self.release(centre - R @ offset, R)
                if self._item_depth(done) <= PUT_DEPTH:
                    return None
                self._reattach(done, snap)
        raise Refusal(NO_ROOM)

    def _do_pour(self, key, option):
        g = _g()
        self._need_held()
        h = self.held
        name = h["name"]
        if name not in CONTAINERS or key[0] != "item" or kind_of(key[1]) not in CUPS + ("tart_pan",):
            raise Refusal(NOTHING_POURS)
        vessel = key[1]
        if not self.is_out(vessel):
            raise Refusal(NOTHING_POURS)
        left = [i for ing, i, _ in h["grains"] if ing == name]
        n = min(g.DOSE, len(left))
        if n < g.DOSE_MIN:
            raise Refusal(NOTHING_POURS)
        take = left[:n]
        spots = self._grain_spots(vessel, n)
        if spots is None:
            raise Refusal(NO_ROOM)
        for i, spot in zip(take, spots):
            self.write_grain(name, i, spot)
        moved = set(take)
        self.drop_content(lambda e: not (e[0] == "grain" and e[1] == name and e[2] in moved))
        self.sim.forward()

    def _cup_frame(self, vessel):
        if kind_of(vessel) != "tart_pan":
            return self.env._vessel_frame(vessel)
        g = _g()
        pos, R = self.obj_pose(vessel)
        hgt = g.TART_PAN_HEIGHT
        return pos, R, g.TART_PAN_RADIUS - 0.006, -hgt / 2 + 0.004, hgt / 2

    def _do_tip(self, key, option):
        from owb.tasks import guest_dessert_mix as mix
        self._need_held()
        h = self.held
        if kind_of(h["name"]) not in CUPS or key[0] != "item" or kind_of(key[1]) != "tart_pan" \
                or not self.is_out(key[1]):
            raise Refusal(NOTHING_POURS)
        lumps = [f[0][: -len("_joint")] for f in h["free"] if f[0].endswith("_joint") and f[0][:-6] in mix.LUMPS]
        if not lumps:
            raise Refusal(NOTHING_POURS)
        pan = key[1]
        p, R = self.obj_pose(pan)
        # on the pan's floor, or stacked on what already lies in it (a lump tipped onto an
        # unbaked dough, or a second tip): never written into another lump
        z = p[2] + 0.012 - mix.LUMP_HALF
        for lump in mix.LUMPS:
            c = self.lump_centre(lump)
            if lump not in lumps and c[2] > -1.0 and np.linalg.norm(c[:2] - p[:2]) < _g().TART_PAN_RADIUS + mix.LUMP_RADIUS:
                z = max(z, c[2] + mix.LUMP_HALF + 0.001)
        for lump in lumps:
            self.write_free(f"{lump}_joint", np.array([p[0], p[1], z + mix.LUMP_HALF]), np.eye(3))
            z += 2 * mix.LUMP_HALF + 0.001
        self.drop_content(lambda e: not (e[0] == "free" and e[1][:-6] in lumps))
        self.sim.forward()

    def _do_cut(self, key, option):
        h = self.held
        if h is None or h["name"] != "knife":
            raise Refusal("that needs the knife in the hand")
        cls, name = key
        if cls != "item" or kind_of(name) not in CUTTABLE:
            raise Refusal(NOT_THIS)
        if self.env.prep.cut.get(name, True):  # a *_half_b has no cut flag: it is a half, so already cut
            raise Refusal("it is already cut")
        if not self.is_out(name):
            raise Refusal("it has to be out on a worktop")
        self.env.prep._set_cut(name, True)
        _, R = self.obj_pose(name)
        self.bench.shift_piece(f"{name}_half_b", R[:, 1] * lti.HALF_APART + np.array([0, 0, 0.001]))

    def _do_stir(self, key, option):
        h = self.held
        if h is None or h["name"] != "whisk":
            raise Refusal("that needs the whisk in the hand")
        if key[0] != "item" or kind_of(key[1]) not in CUPS:
            raise Refusal(NOT_THIS)
        if not self.is_out(key[1]):
            raise Refusal("it has to be out on a worktop")
        return self._stir_in(key[1])

    def _stir_in(self, vessel):
        from owb.scripts.lemon_tart_sensing_check import HEAD_DOWN
        import mujoco
        h = self.held
        joint = h["joint"]
        pos, R, radius, bottom, rim = self.env._vessel_frame(vessel)
        floor = pos + R @ np.array([0.0, 0.0, bottom])
        Rd = np.zeros(9)
        mujoco.mju_quat2Mat(Rd, np.asarray(HEAD_DOWN, float))
        head_down = Rd.reshape(3, 3)
        self.held = None
        self.pins["whisk"] = lambda: self.write_free(joint, floor + np.array([0.0, 0.0, 0.15]), head_down)
        self._pin()
        self.sim.forward()
        try:
            self._settle(lti.STIR_SECONDS)
        finally:
            del self.pins["whisk"]
            self.held = h
            self._pin()
            self.sim.forward()
        return None, lti.SETTLE["refusal"]

    def observation(self, feedback):
        out = super().observation(feedback)
        env = self.env
        out.update(name_card=env.read_name_card(), room=env.base_room, time_of_day=env.time_of_day)
        return out
