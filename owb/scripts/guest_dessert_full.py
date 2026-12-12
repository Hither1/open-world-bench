"""Guest dessert: the kitchen controllers (phase 5 of docs/guest-dessert-task.md).

`GuestChef(FullChef)` runs the lemon tart's controllers on the guest dessert's
indexed objects, and adds what four tarts need: one fruit piece at a time from
the punnets in the fridge drawer, cuts of any strawberry, lemon or butter,
crusts poured into a chosen tart pan, the 2 x 2 oven rack, a row of four
saucepans on the stove, eight vessels on the fridge's lower shelf, saucepans in
batches of three on the dishwasher rack, tips into a chosen tart pan, and
fruit, butter halves and the egg back into the fridge.

Like FullChef it reads privileged poses (it is the controller under
`assisted_skills`); what it tells a model goes through GuestSkills, which keeps
the feedback neutral.

How the lemon tart's one-of-each code runs on instance j (Open risk 9): the
chef's environment is an `EnvView` of the GuestDessert. Inside
`chef.alias(saucepan="saucepan_2")` the view swaps the two names everywhere the
lemon-tart code looks (`objects`, `obj_body_id`, the sensed state, vessel
geometry, the cut kit), so `FullChef.grab_tool("saucepan")` takes saucepan_2,
and what the scene reports about "saucepan" is about saucepan_2. Raw bodies
that RoboCasa does not know (strawberries, blueberries, lemon_1, butter_1...)
get a `RawPiece` stand-in in the view's `objects`.

Development checks from posed states (each runs the real simulator; nothing in
them is scored by the tracker beyond the milestones they name):

    MUJOCO_GL=egl PYTHONPATH=. python -m owb.scripts.guest_dessert_full --check stove --seed 1
    ... --check oven | oven_front | punnet | cut | crust | tip | fridge_vessels | dishwasher | all  [--repeats N]

What passes and what is still open: the spec's "Phase 5 kitchen as built".

Each prints one JSON line per run: success, control steps, wall time, the
milestones latched, and the error if any.
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager

import numpy as np

from owb.scripts.lemon_tart_full import FullChef
from owb.scripts.lemon_tart_mix import axis_rot
from owb.scripts.lemon_tart_reference import Chef, Driver, Failed, grip_R
from owb.tasks import guest_dessert_prep as gprep

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")


# ---------------------------------------------------------------------------- the environment as the chef sees it
class RawPiece:
    """What the lemon-tart code reads off a RoboCasa object, for a raw body (a strawberry,
    a blueberry, lemon_1, butter_2, ...): its root body, free joint, size and offsets."""

    def __init__(self, name, size):
        self.name = name
        self.root_body = name
        self.joints = [f"{name}_joint"]
        self.size = np.asarray(size, float)
        self.bottom_offset = np.array([0.0, 0.0, -0.5 * self.size[2]])
        self.top_offset = np.array([0.0, 0.0, 0.5 * self.size[2]])
        self.horizontal_radius = 0.5 * float(np.hypot(self.size[0], self.size[1]))


def piece_size(env, name):
    kind = gprep.kind_of(name)
    if kind in ("lemon", "butter"):
        return np.asarray(env.objects[kind].size, float)
    if kind == "strawberry":
        return 2.0 * np.asarray(gprep.STRAWBERRY, float)
    return np.full(3, 2.0 * gprep.BLUEBERRY_HALF)


def _swap(x, m):
    """`x` with every name in the swap map `m` replaced (sets, frozensets, dict keys and values, lists)."""
    if isinstance(x, str):
        return m.get(x, x)
    if isinstance(x, frozenset):
        return frozenset(_swap(v, m) for v in x)
    if isinstance(x, set):
        return {_swap(v, m) for v in x}
    if isinstance(x, dict):
        return {_swap(k, m): _swap(v, m) for k, v in x.items()}
    if isinstance(x, list):
        return [_swap(v, m) for v in x]
    if isinstance(x, tuple):
        return tuple(_swap(v, m) for v in x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return np.array([_swap(v, m) for v in x], dtype=object)
    return x


class PrepView:
    """The guest cut kit, with the view's name swap applied to the names it is asked about."""

    def __init__(self, view):
        object.__setattr__(self, "_view", view)

    def __getattr__(self, key):
        return getattr(self._view._env.prep, key)

    def _n(self, name):
        return self._view._alias.get(name, name)

    @property
    def cut(self):
        return _swap(self._view._env.prep.cut, self._view._alias)

    def half_poses(self, name):
        return self._view._env.prep.half_poses(self._n(name))

    def cut_report(self, name):
        return self._view._env.prep.cut_report(self._n(name))

    def state(self):
        return _swap(self._view._env.prep.state(), self._view._alias)

    def _pose(self, name):
        return self._view._env.prep._pose(self._n(name))


class EnvView:
    """A GuestDessert as the lemon-tart controllers read it (see the module doc).

    Everything not overridden here is the environment's own attribute; setting an
    attribute sets it on the environment."""

    _OWN = ("_env", "_alias", "_cache", "_shim_key", "_shims", "_bodies")

    def __init__(self, env):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_alias", {})
        object.__setattr__(self, "_cache", (None, None))
        object.__setattr__(self, "_shim_key", None)
        object.__setattr__(self, "_shims", {})
        # the lemon tart's lump bodies ("dough", "curd") are read by name in its tip code:
        # they stand for the guest lump being tipped (set by GuestChef.tip_into)
        object.__setattr__(self, "_bodies", {"dough": "dough_0", "curd": "filling_0"})

    def __getattr__(self, key):
        return getattr(self._env, key)

    @property
    def sim(self):
        return _SimView(self._env.sim, self._bodies)

    def __setattr__(self, key, value):
        if key in self._OWN:
            object.__setattr__(self, key, value)
        else:
            setattr(self._env, key, value)

    def real(self, name):
        return self._alias.get(name, name)

    def _raw(self):
        env = self._env
        key = env.sim.model._model
        if self._shim_key is not key:
            shims, ids = {}, {}
            for name in gprep.CUT_PIECES + gprep.BLUEBERRIES:
                if name in env.objects:
                    continue
                shims[name] = RawPiece(name, piece_size(env, name))
                ids[name] = env.sim.model.body_name2id(name)
            object.__setattr__(self, "_shims", (shims, ids))
            object.__setattr__(self, "_shim_key", key)
        return self._shims

    @property
    def objects(self):
        shims, _ = self._raw()
        out = dict(self._env.objects)
        out.update(shims)
        return _swap_keys(out, self._alias)

    @property
    def obj_body_id(self):
        _, ids = self._raw()
        out = dict(self._env.obj_body_id)
        out.update(ids)
        return _swap_keys(out, self._alias)

    @property
    def prep(self):
        return PrepView(self)

    def prep_state(self):
        return self.prep.state()

    def _sense_flow(self):
        st = self._env._sense_flow()
        key = (id(st), tuple(sorted(self._alias.items())))
        if self._cache[0] == key:
            return self._cache[1]
        out = dict(st)
        # the lemon tart's "halves" (which vessel each half of a cut piece is in), from the units
        out["halves"] = {name: list(info["vessel"]) for name, info in st["pieces"].items() if info["kind"] != "blueberry"}
        out = _swap(out, self._alias) if self._alias else out
        object.__setattr__(self, "_cache", (key, out))
        return out

    def _sense(self):
        return self._sense_flow()

    def _in_vessel(self, points, name, above=0.02):
        return self._env._in_vessel(points, self.real(name), above)

    def _vessel_frame(self, name):
        return self._env._vessel_frame(self.real(name))

    def vessel_geometry(self, name):
        return self._env.vessel_geometry(self.real(name))

    def step(self, action):
        """env.step, with the guest milestones also under the key the lemon-tart Driver reads."""
        obs, reward, done, info = self._env.step(action)
        info = dict(info)
        info["lemon_tart"] = info.get("guest_dessert", {"milestones": {}, "success": False})
        return obs, reward, done, info


class _ModelView:
    """sim.model, with the lemon tart's lump names standing for guest lumps in body_name2id."""

    def __init__(self, model, names):
        object.__setattr__(self, "_m", model)
        object.__setattr__(self, "_names", names)

    def __getattr__(self, key):
        return getattr(self._m, key)

    def body_name2id(self, name):
        return self._m.body_name2id(self._names.get(name, name))


class _SimView:
    def __init__(self, sim, names):
        object.__setattr__(self, "_sim", sim)
        object.__setattr__(self, "model", _ModelView(sim.model, names))

    def __getattr__(self, key):
        return getattr(self._sim, key)


class _Sizes:
    """lemon_tart_prep with the sizes of the guest piece being handled (see GuestChef.sizes_of)."""

    def __init__(self, real, **over):
        self._real, self._over = real, over

    def __getattr__(self, key):
        return self._over[key] if key in self._over else getattr(self._real, key)


def _swap_keys(d, m):
    if not m:
        return d
    out = dict(d)
    for a, b in m.items():
        if b in d:
            out[a] = d[b]
    return out


class GuestDriver(Driver):
    """The lemon tart's Driver on an EnvView of the guest dessert."""

    def __init__(self, env, recorder=None, verbose=True):
        view = env if isinstance(env, EnvView) else EnvView(env)
        super().__init__(view, recorder, verbose)

    def say(self, *args):
        if self.verbose:
            print(f"[{self.steps:6d}]", *[str(a).replace("/9 ", "/30 ") for a in args], flush=True)


# ---------------------------------------------------------------------------- the chef
class GuestChef(FullChef):
    """FullChef for four tarts. Names are the environment's (saucepan_2, tart_pan_1,
    strawberry_4, ...); slots are counted as the spec gives them (oven: back row first,
    left to right; stove: left to right; fridge: tart pans on the lower shelf's front row,
    saucepans on the upper shelf's, left to right)."""

    # The guest butter is a stick 16 mm wide (lemon tart: 2x); a square grip from the shelf
    # closes to 9-10 mm on the raw butter_k bodies (and carries; phase 6), which MixChef's
    # check (5 mm narrower at most) called askew every time.
    # A butter half (16 mm across) closes to 7 mm in the top grasp (phase 6 trace: add(butter
    # half, bowl) refused it as askew ten times over): accept down to 4.5 mm.
    GRIP_NARROWER = {"lemon": 0.003, "butter": 0.0115}

    # ---- fixed world places (layout 001, the fixed kitchen) ----
    # free worktop, (x0, x1, y0, y1) for an item's footprint: left of the sink, over the
    # dishwasher (left of the toaster oven), right of the stove (the toaster is an obstacle)
    WORKTOP = ((0.27, 0.76, -0.62, -0.30), (1.73, 2.21, -0.62, -0.30), (3.54, 4.19, -0.62, -0.30))
    STOVE_ROW = ((2.86, -0.56), (3.04, -0.56), (3.22, -0.56), (3.40, -0.56))  # pot centres (spec, step 9)
    STOVE_TOP_Z = 0.919
    OVEN_COLS = 0.14  # centre to centre across the rack (4.5 cm between the columns: room for the fingertips)
    OVEN_ROWS = 0.105  # front to back
    BACK_ROW_HEADING = (-1.0, 0.0)  # the hand's yaw for back-row pans (pick_pan)
    FRONT_ROW_STANCE_Y = -1.20  # (FullChef's pan_to_oven stance)
    BACK_ROW_STANCE_Y = -1.12  # the base this close for the back row (FullChef: -1.20; the arm is 6 cm short there)
    OVEN_EDGE_GAP = 0.015  # the front row's near rim this far behind the tray's front edge
    TRAY_HOOK_X = 0.0  # from the rack's middle: where the fingertips drag and push the tray (between the columns)
    FRIDGE_SHELF = "fridge_shelf0"
    FRIDGE_VESSEL_PITCH = 0.10
    FRIDGE_TART_PITCH = 2 * gprep.TART_PAN_RADIUS + 0.01
    # the tart pans stand on the left worktop, over their drawer, whenever they are out (phase 6
    # trace: with them by the fridge, worktop zone 3 could not also hold the bowl, the knife, the
    # butters and the fruit, and pieces were sent to the far worktop and dropped, and the knife
    # came down on a pan's rim); the bowl's crust tip stages the pan beside the bowl
    TART_PAN_PREFER = (1.87, -0.45)
    # each pan's own place there, 2 x 2: 5 cm between the columns and 7 cm between the rows, room
    # for the side-wall and near-wall pinches (free-spot packing left them touching, one on
    # another's rim)
    TART_PAN_SPOTS = {"tart_pan": (1.80, -0.37), "tart_pan_1": (1.945, -0.37),
                      "tart_pan_2": (1.80, -0.535), "tart_pan_3": (1.945, -0.535)}
    # the flour and sugar bags wait left of the sink, not among the tart pans over the dishwasher
    # (phase 6 trace D5: the flour stood in the middle of the pans' 2 x 2, and a pan with its
    # crust, set back on its spot by a side pinch, came down on the bag)
    BAG_SPOTS = {"flour": (0.38, -0.40), "sugar": (0.52, -0.40)}
    TIP_STAGE_DX = 0.20  # the empty tart pan this far right of the bowl for the crust tip
    TIP_NEAR = 0.32  # a pan this near the bowl is tipped onto where it stands

    def __init__(self, driver, usable=True):
        if not isinstance(driver.env, EnvView):
            raise TypeError("GuestChef needs a GuestDriver (an EnvView of the environment)")
        super().__init__(driver, usable=usable)
        self.view = driver.env
        self.SPOTS.update(self.BAG_SPOTS)
        self.VESSELS = ("bowl",) + gprep.SAUCEPANS
        self.HOLD_TOL = dict(self.HOLD_TOL, **{s: self.HOLD_TOL["saucepan"] for s in gprep.SAUCEPANS})

    # ---- names ----
    @contextmanager
    def alias(self, **pairs):
        """Run lemon-tart code written for `saucepan`, `tart_pan`, `lemon`, `butter` on
        another instance: alias(saucepan="saucepan_2"). The names swap both ways."""
        view = self.view
        m = {}
        for as_name, real in pairs.items():
            if real != as_name:
                m[as_name], m[real] = real, as_name
        saved = dict(view._alias)
        if saved and m and saved != m:
            raise RuntimeError(f"nested aliases {saved} and {m}")
        object.__setattr__(view, "_alias", m or saved)
        self._forget(m)
        try:
            yield
        finally:
            object.__setattr__(view, "_alias", saved)
            self._forget(m)

    def _forget(self, names):
        for cache in ("_object_geoms", "_resting_geoms", "_cut_z"):
            c = self.__dict__.get(cache)
            if c:
                for n in names:
                    c.pop(n, None)

    @staticmethod
    def base_of(name):
        """saucepan_2 -> saucepan, tart_pan_1 -> tart_pan, lemon_1 -> lemon, butter_3 -> butter."""
        for base in ("tart_pan", "saucepan", "lemon", "butter"):
            if name == base or name.startswith(base + "_"):
                return base
        return name

    # ---- the parked coffee machine and paper towel are no footprint ----
    def appliance_footprints(self):
        return {n: box for n, box in super().appliance_footprints().items()
                if float(self.env.fixtures[n].pos[2]) > 0.0}

    # ---- halves of any piece (the lemon tart's HALF_CENTRE is for its full-size butter) ----
    def half_centre(self, name, which):
        (pa, ra), (pb, rb) = self.env.prep.half_poses(name)
        c = gprep.CUT_SPEC[gprep.kind_of(self.view.real(name))]["centre"]
        if which == 0:
            return pa - ra @ c, ra
        return pb + rb @ c, rb

    # ---- where things stand on the worktop ----
    def worktop_points(self, skip=()):
        """xy of every item point resting at worktop height (counter and stove top)."""
        pts = [np.zeros((0, 2))]
        for n in self.env.objects:
            if n in skip:
                continue
            p = self.d.obj_pos(n)
            if not (0.85 < p[2] < 1.25 and -0.75 < p[1] < 0.0):
                continue
            q = self.object_points(n)
            q = q[(q[:, 2] > 0.88) & (q[:, 2] < 1.3)]
            pts.append(q[:, :2])
        # and the loose half of every cut piece (its own body, not one of env.objects): a
        # saucepan off the stove was set down on strawberry_0's half and stood tilted 77 deg
        # (seed-1 segment G6, skill 146)
        for n in gprep.CUT_PIECES:
            if n in skip or not self.env.prep.cut.get(n):
                continue
            pb, Rb = self.env.prep.half_poses(n)[1]
            if not (0.85 < pb[2] < 1.25 and -0.75 < pb[1] < 0.0):
                continue
            half = 0.5 * np.asarray(self.env.objects[n].size, float)
            loc = np.array([[x, y, 0.0] for x in (-half[0], 0.0, half[0]) for y in (-half[1], 0.0, half[1])])
            pts.append((pb + loc @ Rb.T)[:, :2])
        for x0, x1, y0, y1 in self.appliance_footprints().values():
            g = np.array([[x, y] for x in np.linspace(x0, x1, 8) for y in np.linspace(y0, y1, 8)])
            pts.append(g)
        return np.concatenate(pts)

    def counter_spot(self, name, home=None, prefer=None, zones=None, R=None, gap=0.015):
        """A free place on the worktop for `name`'s origin (FullChef's fixed spot for the
        lemon-tart names when it is free), nearest `prefer`."""
        real = self.view.real(name)
        if prefer is None and self.base_of(real) == "tart_pan":
            prefer = self.TART_PAN_SPOTS.get(real, self.TART_PAN_PREFER)
        if prefer is None and self.base_of(real) == "saucepan":
            prefer = (3.70, -0.52)  # (pan_slide_out's, before the tart pans moved to zone 2)
        if prefer is None and name in self.SPOTS and name not in ("saucepan",):
            prefer = self.SPOTS[name]
        if prefer is None:
            prefer = (3.85, -0.48)
        foot = self.footprint(name, R)
        obstacles = self.worktop_points(skip=(name,))
        zones = self.WORKTOP if zones is None else zones
        best = None
        for z in zones:
            xy = self.free_spot(foot, z, obstacles, prefer, gap=gap, step=0.01)
            if xy is not None:
                cost = np.hypot(xy[0] - prefer[0], xy[1] - prefer[1])
                if best is None or cost < best[0]:
                    best = (cost, xy)
        if best is None:
            raise Failed(f"no free place on the worktop for the {name}")
        return best[1]

    # ======================================================================== stove: a row of four
    def stove_slot(self, k):
        return self.STOVE_ROW[k]

    def free_stove_slot(self):
        """The next stove slot (left to right) with no saucepan on it."""
        for k, xy in enumerate(self.STOVE_ROW):
            if all(np.linalg.norm(self.cup_xy(s) - np.asarray(xy)) > 0.08 for s in gprep.SAUCEPANS):
                return k
        return None

    def cup_xy(self, saucepan):
        pos, _, _, _, _ = self.env._env._vessel_frame(saucepan)
        return np.asarray(pos[:2], float)

    def origin_for_cup(self, saucepan, cup_xy, R=None):
        """Where the saucepan's origin goes for its cup's centre to be at `cup_xy` (with its orientation R)."""
        R = self.d.obj_R(saucepan) if R is None else R
        geo = self.env._env.vessel_geometry(saucepan)
        return np.asarray(cup_xy, float) - (R @ geo["centre"])[:2]

    POT_PINCH_CLEAR = 0.16  # a rim pinch this near another saucepan's cup centre takes its rim too

    def pick_pan_rim(self, toward_x=None, side=None):
        """FullChef.pick_pan_rim, but a saucepan standing next to others (the stove row, 18 cm
        apart) is pinched on the wall away from them. The hand is 20 cm across its fingers,
        which straddle the wall: on the wall facing a neighbour it came down inside the
        neighbour's rim, and lifting the pan lifted the neighbour too (skill 146, take(saucepan_3)
        off the stove: saucepan_2 hung from the hand and was left upside down)."""
        if side in ("near", "far"):
            d = self.d
            Ro = d.obj_R("saucepan")
            geo = self.env.vessel_geometry("saucepan")
            me = d.obj_pos("saucepan")
            others = [self.cup(n)["centre"][:2] for n in gprep.SAUCEPANS
                      if np.linalg.norm(d.obj_pos(n) - me) > 0.02]
            clear, ys = {}, {}
            for sign in (1.0, -1.0):
                off = Ro @ (geo["centre"] + np.array([sign * (geo["radius"] - 0.004), 0.0, geo["rim"] - 0.014]))
                xy = me[:2] + off[:2]
                ys[sign] = xy[1]
                clear[sign] = min((float(np.linalg.norm(xy - c)) for c in others), default=np.inf)
            default = min(ys, key=ys.get) if side == "near" else max(ys, key=ys.get)
            other = -default
            if clear[default] < self.POT_PINCH_CLEAR and clear[other] > clear[default] + 0.03:
                self.d.say(f"pinching the saucepan's other wall: {clear[default]:.3f} m from the next saucepan's "
                         f"centre on the {side} one, {min(clear[other], 9.0):.3f} on this")
                side = other
        return super().pick_pan_rim(toward_x=toward_x, side=side)

    def saucepan_up(self, name):
        """Take saucepan `name` from wherever it stands on the worktop and lift it (FullChef.grab_tool)."""
        d = self.d
        with self.alias(saucepan=name):
            self.grab_tool("saucepan")
            d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.20], speed=0.015, max_steps=90, tol=0.02, quiet=True)
            self.carry(fwd=0.40)
            if not self.held("saucepan", self.held_tol("saucepan")):
                raise Failed(f"could not lift the {name}")

    def saucepan_down(self, name, cup_xy, floor_z, above=0.14, stance_y=-0.98, stance_x=None, retreat=(0, 0, 0.12)):
        """Set the held saucepan down with its cup's centre at `cup_xy`, on `floor_z`
        (the base at stance_y, its x clipped to `stance_x` (lo, hi) if given)."""
        d = self.d
        with self.alias(saucepan=name):
            self.grasp_off = d.obj_pos("saucepan") - d.eef_pos()
            target = self.origin_for_cup(name, cup_xy)
            x = self.stand_x(target[0] - self.grasp_off[0])
            self.drive(float(np.clip(x, *stance_x)) if stance_x else x, stance_y)
            self.grasp_off = d.obj_pos("saucepan") - d.eef_pos()
            target = self.origin_for_cup(name, cup_xy)
            z = floor_z - self.env.objects["saucepan"].bottom_offset[2] + 0.004
            self.place("saucepan", [target[0], target[1], z], above=above, retreat=retreat)
            d.wait(10)
        got = self.cup_xy(name)
        if np.linalg.norm(got - np.asarray(cup_xy)) > 0.05 or d.obj_R(name)[2, 2] < 0.97:
            raise Failed(f"the {name} did not end up at {np.round(cup_xy, 3)}: its cup is at {np.round(got, 3)}")

    def saucepan_to_stove(self, name, k=None):
        """Saucepan `name` from the worktop to stove slot k (the next free one by default)."""
        k = self.free_stove_slot() if k is None else k
        if k is None:
            raise Failed("the stove row is full")
        self.saucepan_up(name)
        self.saucepan_down(name, self.stove_slot(k), self.STOVE_TOP_Z, above=0.14)
        self.home()
        if name not in self.env._env._sense_flow()["on_stove"]:
            raise Failed(f"the {name} is not on the stove")
        return k

    # a saucepan coming off the stove for its filling keeps this clear of everything if it can:
    # set down 1.3 cm from blueberry_4 on zone 2, the blueberry's top grasp then met the cup
    # wall on every axis and failed twelve times (scout E3, put(<blueberry:4>, saucepan))
    POT_ROOM = 0.04

    def saucepan_to_counter(self, name, spot=None, gap=0.015, zones=None, roomy=None, handle_to=None):
        """Saucepan `name` from the stove (or wherever it stands) to a free place on the counter
        (`gap` clear around it, `roomy` if there is such a place, in `zones` if given);
        `handle_to`: turned in the air first so that its handle points that way (handle_yaw)."""
        self.saucepan_up(name)
        if handle_to is not None:
            self.turn_held_saucepan(name, handle_to)
        if spot is None:
            R = self.d.obj_R(name)
            spot = None
            if roomy is not None:
                try:
                    spot = self.counter_spot(name, R=R, prefer=(3.70, -0.50), gap=roomy, zones=zones)
                except Failed:
                    spot = None
            if spot is None:
                spot = self.counter_spot(name, R=R, prefer=(3.70, -0.50), gap=gap, zones=zones)
            spot = self.cup_xy_of_origin(name, spot)
        self.saucepan_down(name, spot, self.COUNTER_Z, above=0.12)
        self.home()
        if name not in self.env._env._sense_flow()["on_counter"]:
            raise Failed(f"the {name} is not on the counter")

    def handle_yaw(self, name):
        """Where saucepan `name`'s handle points from its cup, in the worktop's plane: 0 toward
        the robot (-y), positive turned toward +x (the pan's own yaw)."""
        h = -self.d.obj_R(name)[:2, 1]
        return float(np.arctan2(h[0], -h[1]))

    def turn_held_saucepan(self, name, handle_to, tol=np.deg2rad(4)):
        """Turn the held saucepan (rim pinch from above) about the vertical through the hand,
        in steps of at most POT_TURN_STEP, until its handle points to `handle_to`."""
        d = self.d
        start = self.handle_yaw(name)
        for _ in range(4):
            turn = (handle_to - self.handle_yaw(name) + np.pi) % (2 * np.pi) - np.pi
            if abs(turn) < tol:
                break
            turn = float(np.clip(turn, -self.POT_TURN_STEP, self.POT_TURN_STEP))
            R = axis_rot([0.0, 0.0, 1.0], turn) @ d.goal_R
            d.arm_to(d.eef_pos(), R, max_steps=80, tol=0.01, quiet=True)
            d.wait(4)
        self.grasp_R = d.goal_R.copy()
        d.say(f"{name}: turned in the hand, its handle from {np.degrees(start):+.0f} to "
              f"{np.degrees(self.handle_yaw(name)):+.0f} deg")

    POT_TURN_STEP = np.deg2rad(45)

    def cup_xy_of_origin(self, saucepan, origin_xy):
        geo = self.env._env.vessel_geometry(saucepan)
        return np.asarray(origin_xy, float) + (self.d.obj_R(saucepan) @ geo["centre"])[:2]

    # ======================================================================== the oven rack, 2 x 2
    def rack_middle_x(self):
        p0, px, _, _ = [np.asarray(p, float) for p in self.env.toaster_oven.get_int_sites(relative=False)["rack0"][:4]]
        return 0.5 * float(p0[0] + px[0])

    def oven_slot(self, k):
        """Centre (x, y) of oven slot k on the tray as it is now: 0, 1 the back row, 2, 3 the front row, left to right."""
        edge, _, _ = self.oven_tray()
        r = gprep.TART_PAN_RADIUS
        col, row = k % 2, k // 2
        x = self.rack_middle_x() + (col - 0.5) * self.OVEN_COLS
        y = edge[1] + r + self.OVEN_EDGE_GAP + (self.OVEN_ROWS if row == 0 else 0.0)
        return np.array([x, y])

    def pans_on_tray(self):
        return [p for p in gprep.TART_PANS if self._on_tray(p)]

    def _on_tray(self, pan):
        st = self.env._env._sense_flow()
        p = self.d.obj_pos(pan)
        ov = self.env.toaster_oven
        return ("toaster_oven" in st["inside"].get(pan, set())
                or (abs(p[0] - ov.pos[0]) < 0.5 * ov.size[0] and 1.0 < p[2] < 1.2 and p[1] > ov.pos[1] - 0.5 * ov.size[1] - 0.35))

    def free_oven_slot(self):
        for k in range(4):
            xy = self.oven_slot(k)
            if all(np.linalg.norm(self.d.obj_pos(p)[:2] - xy) > 0.06 for p in gprep.TART_PANS):
                return k
        return None

    EGG_STRAIGHT_DEG = 12.0

    def pick(self, name, pitch_deg=30.0, heading=(0.0, 1.0), **kw):
        """MixChef.pick; the egg's box, standing within EGG_STRAIGHT_DEG of square, is taken
        straight ahead (+y) rather than along its own axis. Its fourth pour (seed-1 segment G4,
        skill 147: the box turned 3 deg, heading (0.05, 1)) closed the fingers at 31 mm on the
        wall and knocked it off the worktop onto the floor; from the same state, straight ahead,
        at 30 deg pitch, or from a stance 5 cm nearer, all three took it (60 mm) and poured."""
        if name == "egg" and not isinstance(heading, str):
            h = np.asarray(heading, float)
            if np.degrees(abs(np.arctan2(h[0], h[1]))) < self.EGG_STRAIGHT_DEG:
                heading = (0.0, 1.0)
        return super().pick(name, pitch_deg, heading, **kw)

    def free_slot_of_row(self, k):
        """Slot k's row partner (k ^ 1) if it is free, else None."""
        j = k ^ 1
        xy = self.oven_slot(j)
        return j if all(np.linalg.norm(self.d.obj_pos(p)[:2] - xy) > 0.06 for p in gprep.TART_PANS) else None

    PAN_HEADING = (1.0, 0.0)  # FullChef.pick_pan's hand yaw for the near-wall pinch

    def pick_pan(self, back=0.10):
        """FullChef.pick_pan, on whichever pan is aliased as `tart_pan`, with the hand yawed
        by PAN_HEADING. (-1, 0), half a turn from the lemon tart's, puts the wrist on the
        robot's side of the fingers instead of the oven's: for the oven's back row, where the
        wrist otherwise runs into the knob panel."""
        if tuple(self.PAN_HEADING) == (1.0, 0.0):
            return super().pick_pan(back=back)
        d = self.d
        r = 0.5 * float(self.env.objects["tart_pan"].size[0])
        z0 = float(d.obj_pos("tart_pan")[2])
        off = np.array([0.0, -(r - 0.0035), 0.004])
        Chef.pick(self, "tart_pan", pitch_deg=90, heading=tuple(self.PAN_HEADING), offset=tuple(off), lift=0.04,
                  back=back, hold_tol=0.2)
        if d.obj_pos("tart_pan")[2] > z0 + 0.02:
            return
        raise Failed("could not get hold of the tart pan by its near wall")

    @contextmanager
    def pan_heading(self, heading):
        saved = self.PAN_HEADING
        self.PAN_HEADING = heading
        try:
            yield
        finally:
            self.PAN_HEADING = saved

    def tart_pan_up(self, name):
        """Tart pan `name` from the worktop, up and drawn in."""
        d = self.d
        with self.alias(tart_pan=name):
            self.home()
            self.torso_down()
            p = d.obj_pos("tart_pan")
            self.drive(self.stand_x(p[0]), self.STANCE_Y)
            self.pick_pan()
            d.arm_line(d.eef_pos() + np.array([0, -0.04, 0.22]), speed=0.012, max_steps=60, tol=0.02, quiet=True)
            self.carry(fwd=0.42)
            if not self.held("tart_pan", 0.12):
                raise Failed(f"lost the {name} on the way up")

    def pan_onto_tray_at(self, name, xy):
        """FullChef.pan_onto_tray with the target slot given."""
        d = self.d
        with self.alias(tart_pan=name):
            obj = self.env.objects["tart_pan"]
            r = 0.5 * float(obj.size[0])
            edge, _, _ = self.oven_tray()
            target = np.array([xy[0], xy[1], edge[2] - obj.bottom_offset[2] + 0.006])
            above = 0.12
            front = self.oven_front_y()
            if target[1] + r > front - 0.015:
                rim_top = float(target[2] + 0.5 * obj.size[2])
                above = float(np.clip(self.oven_panel_bottom() - 0.02 - rim_top, 0.03, 0.12))
                stage = target + np.array([0.0, -(target[1] + r - (front - 0.03)), above]) - self.grasp_off
                d.arm_to(stage, self.grasp_R, max_steps=150, tol=0.015, quiet=True)
            self.place("tart_pan", target, above=above, retreat=(0, -0.03, 0.12))
            d.wait(8)

    def pan_to_oven_slot(self, name, k=None):
        """Tart pan `name` from the worktop onto oven slot k (the next free one, back row first).
        The door must be open.

        The back row lies under the knob panel with the tray all the way out: pinching the
        pan's near wall from above puts the hand, 20 cm long across the wall, into the panel,
        and the pans land ~5 cm short; a pan pushed back along the tray drags the tray in with
        it (spec, Phase 5). So back-row pans are held by a side wall with the hand pitched in
        from the robot's side (`pan_to_back_slot`, Phase 6): the hand's long axis lies along
        the panel, and the hand stays in front of it."""
        d = self.d
        k = self.free_oven_slot() if k is None else k
        if k is None:
            raise Failed("the oven rack is full")
        _, _, top = self.oven_tray()
        self.tray_to(top)
        # each slot's pan is pinched by its outer wall (left slots by the left wall): if something
        # tall stands outside that wall and the row's other slot is free, with room outside the
        # other wall, the pan goes there instead
        sx = -1.0 if k % 2 == 0 else 1.0
        if (k ^ 1) == self.free_slot_of_row(k) and not self.side_hand_clear(name, sx) and self.side_hand_clear(name, -sx):
            d.say(f"{name}: something tall stands outside its {'left' if sx < 0 else 'right'} wall; "
                  f"slot {k ^ 1} instead of {k}")
            k = k ^ 1
        if k < 2:
            return self.pan_to_back_slot(name, k)
        if self.MOVE_FULL_SIDE and self.lump_of(name) is not None:
            # a pan with its crust: by its outer wall, pitched, as the back row (the pinch from
            # above puts the inner finger on the crust; phase 6 trace)
            edge, _, _ = self.oven_tray()
            self.pan_slide_in(name, lambda: self.oven_slot(k), edge[2], self.oven_front_y(), edge[1],
                              self.FRONT_ROW_STANCE_Y, -1.0 if k == 2 else 1.0)
            self.check_on_slot(name, k)
            return k
        self.tart_pan_up(name)
        with self.alias(tart_pan=name):
            xy = self.oven_slot(k)
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            self.drive(xy[0] - self.grasp_off[0], -1.20)
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
        self.pan_onto_tray_at(name, self.oven_slot(k))
        self.check_on_slot(name, k)
        self.home()
        return k

    def check_on_slot(self, name, k):
        d = self.d
        if (not self.skills_on_body(name, self.OVEN_RACK) or self.held(name, 0.05) or d.obj_R(name)[2, 2] < 0.9):
            raise Failed(f"the {name} is not on the oven rack: {np.round(d.obj_pos(name), 3)}")
        got = d.obj_pos(name)[:2]
        if np.linalg.norm(got - self.oven_slot(k)) > 0.03:
            raise Failed(f"the {name} is at {np.round(got, 3)}, not on oven slot {k} {np.round(self.oven_slot(k), 3)}")

    # ---- tart pans out of the pans drawer (phase 6) ----
    DRAWER_REPULL = 0.40  # a drawer out less than this is pulled out again before a take

    DRAWER_POT_OPEN = 0.03  # finger opening for a saucepan's wall in the drawer
    DRAWER_POT_INSET = 0.005  # the pinch this far inside the wall's middle (the outer finger nearer it)
    DRAWER_POT_DEPTH = 0.030  # the fingers' middle this far under the rim (0.014, 0.022: the left wall slips)
    DRAWER_POT_RISE = 0.010  # m per step lifting it out

    def saucepan_from_drawer(self, drawer, base="saucepan"):
        """FullChef.lift_from_drawer's saucepan, with a narrow pinch: in the pans drawer the
        cups' walls are 2.3 cm from the next pan's (and from the drawer's side), so the lemon
        tart's wide-open wall pinch took two pans at once, and from the left it met the drawer's
        side. The fingers open only DRAWER_POT_OPEN, on the wall (left or right) with more room
        outside it, the base in line with that wall (phase 6)."""
        d = self.d
        handle, _ = self.drawer_state(drawer)
        lo, hi, _, _ = self.drawer_box(drawer)
        real = self.view.real(base)
        pot = base == "saucepan"
        geo = self.env.vessel_geometry("saucepan") if pot else None
        Ro = d.obj_R(base)
        c = d.obj_pos(base) + (Ro @ np.asarray(geo["centre"], float) if pot else 0.0)
        rad = float(geo["radius"]) if pot else gprep.TART_PAN_RADIUS
        others = [self._raw_pos(n) for n in gprep.SAUCEPANS + gprep.TART_PANS
                  if n != real and self._raw_in_drawer(n, drawer)]

        def room(sx):
            wall = c[0] + sx * rad
            gaps = [(hi[0] if sx > 0 else -lo[0]) - sx * wall]
            for o in others:
                if abs(o[1] - c[1]) < 0.10 and sx * (o[0] - c[0]) > 0:
                    gaps.append(sx * (o[0] - c[0]) - rad - 0.049)  # their walls (cup or pan, ~5 cm)
            return min(gaps)

        sx = max((-1.0, 1.0), key=room)
        h = Ro[:2, 1] if Ro[1, 1] > 0 else -Ro[:2, 1]
        h = h / np.linalg.norm(h)
        self.home()
        self.lower_torso()
        if not pot:
            h = np.array([0.0, 1.0])
        d.base_goto([float(c[0] + sx * rad), handle[1] - self.drawer_stance_gap(drawer, base)], np.pi / 2)
        d.say(f"{real} out of {drawer}: its {'left' if sx < 0 else 'right'} wall ({room(sx):.3f} m clear)")
        approach = np.array([0.0, 0.0, -1.0])
        R = grip_R(approach, np.cross([0, 0, 1.0], [h[0], h[1], 0.0]))
        for attempt in range(3):
            if pot:
                c = d.obj_pos(base) + d.obj_R(base) @ np.asarray(geo["centre"], float)
                g = np.array([c[0] + sx * (rad - 0.004 - self.DRAWER_POT_INSET), c[1], c[2] + geo["rim"] - self.DRAWER_POT_DEPTH])
            else:
                c = d.obj_pos(base)
                g = np.array([c[0] + sx * (rad - 0.0035), c[1], c[2] + 0.004])
            z0 = float(d.obj_pos(base)[2])
            pre = g + np.array([0, 0, 0.10])
            d.set_gripper(False, steps=4)
            d.arm_to(pre, R, max_steps=140, tol=0.02, quiet=True)
            self.open_fingers_to(self.DRAWER_POT_OPEN, steps=20)
            d.arm_line(g, R, speed=0.007, max_steps=60, tol=0.006, quiet=True)
            w = d.set_gripper(True)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.03]), R, speed=0.006, max_steps=30, tol=0.006, quiet=True)
            if d.obj_pos(base)[2] > z0 + 0.015 and w > 0.002:
                d.say(f"{real} pinched (fingers {1000 * w:.0f} mm)")
                self.grasp_R, self.grasp_off = R, d.obj_pos(base) - d.eef_pos()
                break
            d.say(f"{real}: drawer pinch missed (fingers {1000 * w:.1f} mm, err {np.round(d.eef_pos() - g, 3)}), again")
            d.set_gripper(False, steps=6)
            d.arm_line(pre, R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        else:
            raise Failed(f"could not get hold of the {real} in the drawer")
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.008, max_steps=40, tol=0.02, quiet=True)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.26 if pot else 1.10], speed=self.DRAWER_POT_RISE, max_steps=140,
                   tol=0.02, quiet=True)
        if d.obj_pos(base)[2] < 0.95:
            raise Failed(f"lost the {real} while lifting it out of the drawer")
        for n in gprep.SAUCEPANS + gprep.TART_PANS:
            if n != real and self._raw_pos(n)[2] > 0.90 and np.linalg.norm(self._raw_pos(n)[:2] - d.obj_pos(base)[:2]) < 0.25:
                raise Failed(f"the {n} came up with the {real}")
        self.carry(fwd=0.40)

    def _raw_pos(self, name):
        """World position of `name` by its real name (whatever the aliases)."""
        env = self.env._env
        return np.array(env.sim.data.body_xpos[env.obj_body_id[name]])

    def _raw_in_drawer(self, name, drawer):
        return drawer in self.env._env._sense_flow()["inside"].get(name, set())

    DRAWER_PAN_NARROW = True  # tart pans by the narrow pinch too (the saucepans may still be in the drawer)
    DRAWER_PAN_REACH = None  # if set, the base at least this far behind a tart pan in the drawer
    DRAWER_PAN_PITCH = 90.0

    def lift_from_drawer(self, drawer, name):
        """FullChef.lift_from_drawer, except for a tart pan: FullChef pinches "a container" at its
        middle, and the mini pan has no wall there. It is pinched by a side wall from above (the
        left one first: the saucepans stood there and are out by now), the base far enough back
        for the arm to reach down to the drawer floor."""
        d = self.d
        handle, out = self.drawer_state(drawer)
        if out < self.DRAWER_REPULL:
            # bumped part of the way in by an earlier take (the skills' drawer stays "open"):
            # pulled out again (the class's own open_drawer: the skills disable the instance's)
            d.say(f"drawer {drawer}: only {out:.3f} m out, pulled out again")
            type(self).open_drawer(self, drawer, pull=0.52)
            handle, out = self.drawer_state(drawer)
        if name == "saucepan":
            return self.saucepan_from_drawer(drawer)
        if name != "tart_pan":
            return super().lift_from_drawer(drawer, name)
        if self.DRAWER_PAN_NARROW:
            return self.saucepan_from_drawer(drawer, base="tart_pan")
        self.home()
        self.lower_torso()
        p = d.obj_pos(name)
        r = self.pan_r(name)
        y = handle[1] - self.drawer_stance_gap(drawer, name)
        if self.DRAWER_PAN_REACH is not None:
            y = min(y, p[1] - self.DRAWER_PAN_REACH)
        d.say(f"{name} in the drawer at {np.round(p, 3)}, handle {np.round(handle, 3)}, base y {y:.3f}")
        for sx in (-1.0, 1.0):
            p = d.obj_pos(name)
            z0 = float(p[2])
            d.base_goto([p[0] + sx * r, y], np.pi / 2)
            try:
                Chef.pick(self, name, pitch_deg=self.DRAWER_PAN_PITCH, heading=(0.0, 1.0),
                          offset=(sx * (r - 0.0035), 0.0, 0.004), lift=0.04, back=0.10, hold_tol=0.2, tries=2)
            except Failed:
                self.home()
                continue
            if d.obj_pos(name)[2] > z0 + 0.02:
                break
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), speed=0.012, max_steps=40, tol=0.02, quiet=True)
            self.home()
        else:
            raise Failed(f"could not get hold of the {self.view.real(name)} in the drawer")
        d.arm_line(d.eef_pos() + np.array([0, -0.06, 0.06]), speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.08], speed=0.015, max_steps=70, tol=0.02, quiet=True)
        if not self.held(name, 0.12):
            raise Failed(f"lost the {self.view.real(name)} while lifting it out of the drawer")
        self.carry(fwd=0.40)

    # ---- side-wall pinch, pitched (the oven's back row; phase 6) ----
    SIDE_PITCH = 50.0  # deg below horizontal; the hand comes in from the robot's side (+y)
    SIDE_OPEN = 0.03  # finger opening before the pinch (the outer finger stays near the wall)
    SIDE_CLEAR = 0.03  # free worktop needed outside the pinched wall
    SIDE_POT_X_MAX = 4.00  # a saucepan's pinched wall left of this (the open fridge door is 10 cm right of the hand)
    SIDE_POT_CLEAR = 0.09  # free worktop needed outside a saucepan's pinched wall (the hand is 20 cm across)
    SIDE_TART_W_MAX = 0.019  # a filled tart pan's side pinch closing wider than this is askew on the wall

    def has_filling(self, name):
        """Is a filling in tart pan `name` (after the afternoon's tips)?"""
        return any(k.startswith("filling") and v == name
                   for k, v in self.env._env._sense_flow()["lumps"].items())

    SIDE_POT_W_MAX = 0.0095  # a saucepan's side pinch closing wider than this holds more than its wall (8.5 mm held, H8)
    SIDE_ALONG = 0.018  # a tart pan's side pinch retried this far along its wall (away from the dough)
    SIDE_POT_DEPTH = 0.016  # a saucepan's side pinch this far under the rim
    SIDE_POT_PITCH = 60.0  # and pitched this much (into the upper shelf: 2 of 2 at 60/16 mm; 40-50 deg, 12-16 mm dropped the first)
    BACK_SLIDE_Z = 0.035  # the pan's bottom this far over its resting height while it slides in

    def pan_r(self, name):
        if name in gprep.SAUCEPANS:
            return float(self.env._env.vessel_geometry(name)["radius"])
        return 0.5 * float(self.env.objects[name].size[0])

    def pan_mid(self, name):
        """The middle of the pan's cup (a tart pan's origin; a saucepan's cup centre)."""
        d = self.d
        if name in gprep.SAUCEPANS:
            return d.obj_pos(name) + d.obj_R(name) @ np.asarray(self.env._env.vessel_geometry(name)["centre"], float)
        return d.obj_pos(name)

    def side_free(self, name, sx, clear=None, band=0.045):
        """Is the worktop free for `clear` (SIDE_CLEAR) outside the pan's left (sx -1) or right
        (+1) wall, within `band` of its middle in y?"""
        d = self.d
        clear = self.SIDE_CLEAR if clear is None else clear
        p = self.pan_mid(name)  # (a tart pan's origin; a saucepan's cup centre)
        x0 = p[0] + sx * self.pan_r(name)
        pts = self.worktop_points(skip=(name,))
        u = (pts[:, 0] - x0) * sx
        sel = (np.abs(pts[:, 1] - p[1]) < band) & (u > -0.002) & (u < clear + 0.01)
        return not bool(sel.any())

    # the open hand of a side pinch, 20 cm long across its fingers, reaches this far out from the
    # pinched wall, this far either side of the pan's middle in y, over things this tall
    SIDE_HAND_X, SIDE_HAND_Y, SIDE_HAND_Z = 0.12, 0.07, 0.045

    def side_hand_clear(self, name, sx):
        """Does nothing tall (SIDE_HAND_Z over the worktop) stand where the hand comes down for a
        side pinch of pan `name`'s sx wall? The egg, standing 9 cm out from tart_pan_3's right
        wall, was pushed over by the hand on its way in (seed-1 segment G2, skill 102), and the
        fillings then could not pour from it."""
        d = self.d
        p = d.obj_pos(name)
        x0 = p[0] + sx * self.pan_r(name)
        for n in self.env.objects:
            q = d.obj_pos(n)
            if n == name or not (0.85 < q[2] < 1.25 and -0.75 < q[1] < 0.0) or abs(q[0] - x0) > 0.35:
                continue
            pts = self.object_points(n)
            pts = pts[pts[:, 2] > self.COUNTER_Z + self.SIDE_HAND_Z]
            u = (pts[:, 0] - x0) * sx
            if np.any((u > -0.01) & (u < self.SIDE_HAND_X) & (np.abs(pts[:, 1] - p[1]) < self.SIDE_HAND_Y)):
                return False
        return True

    def side_R(self, pitch=None):
        a = np.deg2rad(self.SIDE_PITCH if pitch is None else pitch)
        approach = np.array([0.0, np.cos(a), -np.sin(a)])
        return grip_R(approach, [-1.0, 0.0, 0.0])

    def side_pick(self, name, sx, back=0.10, lift=0.012, rise=0.5, along=True, high_first=False):
        """Pinch pan `name`'s left (sx -1) or right (+1) wall, the hand pitched SIDE_PITCH down
        and coming in along +y, the fingers opening along x; lift it `lift`."""
        d = self.d
        R = self.side_R(self.SIDE_POT_PITCH if name in gprep.SAUCEPANS else None)
        approach = R[:, 2]
        r = self.pan_r(name)
        shifts = [0.0, 0.0]
        for attempt in range(3):
            if attempt >= len(shifts):
                break
            if attempt == 1 and along:
                # a tart pan with its crust: the inner finger came down on the dough lump lying
                # near the pinched wall (scout, oven load after a real crust tip: the hand stopped
                # 13 mm high and missed twice); a saucepan with its filling likewise (pinched at
                # 11 mm, it fell on the way to the fridge). After a miss, pinch the wall further
                # along, away from the lump (toward the robot first); the first try is unchanged
                lump = self.lump_of(name)
                sim = self.env.sim
                ly = (float(sim.data.body_xpos[sim.model.body_name2id(lump)][1] - d.obj_pos(name)[1])
                      if lump is not None else 0.0)
                away = -1.0 if ly >= -0.004 else 1.0
                shifts = [0.0, away * self.SIDE_ALONG, -away * self.SIDE_ALONG]
            dy = shifts[attempt]
            z0 = float(d.obj_pos(name)[2])
            zoff = 0.004
            if name in gprep.SAUCEPANS:  # the cup's wall, SIDE_POT_DEPTH under its rim
                zoff = float(self.env._env.vessel_geometry(name)["rim"]) - self.SIDE_POT_DEPTH
            wx = r
            if dy:
                wx = float(np.sqrt(max(r * r - dy * dy, 0.0)))
                d.say(f"{name}: side pinch {1000 * dy:+.0f} mm along the wall")
            c = self.pan_mid(name) + np.array([sx * (wx - 0.0035), dy, zoff])
            pre = c - approach * back
            c_loc = d.obj_R(name).T @ (c - d.obj_pos(name))  # (the pinched point, in the pan's frame)
            d.set_gripper(False, steps=4)
            if high_first and d.eef_pos()[2] < pre[2] - 0.01:
                # (out of the fridge) up to the pre-pinch height in front of the shelf first: the
                # straight path from the low carry swept the saucepan's own handle, which rises
                # toward the hand, and pushed the pan 4 cm back out of reach (scout K1, H7, H9:
                # take(saucepan_2) missed on every try)
                e = d.eef_pos()
                d.arm_to([pre[0], min(e[1], pre[1]), pre[2]], R, max_steps=120, tol=0.02, quiet=True)
            d.arm_to(pre, R, max_steps=140, tol=0.02, quiet=True)
            self.open_fingers_to(self.SIDE_OPEN, steps=20)
            d.arm_line(c + approach * 0.004, R, speed=0.007, max_steps=60, tol=0.006, quiet=True)
            w = d.set_gripper(True)
            d.arm_line(d.eef_pos() + np.array([0.0, 0.0, lift]), R, speed=0.005, max_steps=30, tol=0.004, quiet=True)
            wide = name in gprep.SAUCEPANS and w > self.SIDE_POT_W_MAX
            rose = d.obj_pos(name)[2] > z0 + rise * lift
            if name in gprep.TART_PANS and self.has_filling(name):
                # a filled tart pan's wall closes the fingers to 10-11 mm; pinched 18 mm along the
                # wall after a miss, at 20 mm, it was lost on the way back to its spot after the
                # tip, onto the floor (scout R150b-d, from L3's s206 and two jitters of it)
                wide = w > self.SIDE_TART_W_MAX
                # and its first pinch "missed" at 10-11 mm, a good wall pinch: the filled pan hangs
                # from the pinch tilted, its far edge still on the worktop, and its middle rose
                # less than half the lift (R150b-d, TL2). The pinched point is what is checked
                edge = float((d.obj_R(name) @ c_loc + d.obj_pos(name))[2])
                rose = rose or edge > c[2] + 0.6 * lift
            if rose and w > 0.0015 and not wide:
                self.grasp_R, self.grasp_off = R, d.obj_pos(name) - d.eef_pos()
                d.say(f"{name} pinched by its {'left' if sx < 0 else 'right'} wall (fingers {1000 * w:.0f} mm)")
                return R
            if wide:
                # its cup wall alone closes the fingers to 5-6 mm; wider, they hold the filling too
                d.say(f"{name}: side pinch too wide (fingers {1000 * w:.1f} mm: on the filling, or askew?); "
                      f"putting it down")
                d.arm_line(d.eef_pos() - np.array([0.0, 0.0, lift]), R, speed=0.005, max_steps=30, tol=0.004,
                           quiet=True)
            else:
                d.say(f"{name}: side pinch missed (fingers {1000 * w:.1f} mm), again")
            d.set_gripper(False, steps=6)
            d.arm_line(pre, R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        raise Failed(f"could not pinch the {name} by its side wall")

    def pan_side_up(self, name, sx):
        """Pan `name` from the worktop, pinched by its sx wall; if something stands too close
        outside that wall, the pan is first moved to a roomier spot."""
        d = self.d
        if name not in gprep.SAUCEPANS and not self.side_free(name, sx):
            d.say(f"{name}: no room outside its {'left' if sx < 0 else 'right'} wall; moving it first")
            self.tart_pan_up(name)
            with self.alias(tart_pan=name):
                spot = self.counter_spot("tart_pan", gap=self.SIDE_CLEAR + 0.015)
                self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
                self.drive(self.stand_x(spot[0] - self.grasp_off[0]), self.STANCE_Y)
                self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
                z = self.COUNTER_Z - self.env.objects["tart_pan"].bottom_offset[2] + 0.005
                self.place("tart_pan", [spot[0], spot[1], z], above=0.10, retreat=(0, -0.03, 0.12))
                d.wait(8)
        if name in gprep.SAUCEPANS:
            # (the fridge's saucepans) the four with their fillings stand 1.5 cm apart on worktop
            # zone 3 after coming off the stove (counter_spot's gap), and the right-wall pinch met
            # the next saucepan's cup and missed every time; the rightmost one (x 4.08) was out of
            # reach: the hand, 20 cm across, met the open fridge door (scout, fridge puts from a
            # posed restore). Such a saucepan is first set down where its wall has room outside
            # it, with the hand left of SIDE_POT_X_MAX
            wall_x = float(self.pan_mid(name)[0]) + sx * self.pan_r(name)
            # The hand's far side reaches ~10 cm past the wall: set down 4.5 cm from saucepan_1, the
            # pinch met saucepan_1's cup and filling and closed to 11-13 mm on every try (scout G2)
            if not self.side_free(name, sx, clear=self.SIDE_POT_CLEAR, band=0.07) or wall_x > self.SIDE_POT_X_MAX:
                d.say(f"{name}: no room for the hand at its {'left' if sx < 0 else 'right'} wall; moving it first")
                zones = [(x0, min(x1, self.SIDE_POT_X_MAX), y0, y1) for x0, x1, y0, y1 in self.WORKTOP]
                self.saucepan_to_counter(name, gap=self.SIDE_POT_CLEAR + 0.005, zones=zones)
        self.home()
        self.torso_down()
        p = self.pan_mid(name)
        self.drive(self.stand_x(p[0] + sx * self.pan_r(name)), self.STANCE_Y)
        R = self.side_pick(name, sx)
        d.arm_line(d.eef_pos() + np.array([0.0, -0.06, 0.10]), R, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        # a pan picked far back on the worktop (the tart pans' back row, y -0.37) leaves the arm
        # nearly straight, and the oven's slide-in then ran the elbow onto its stop and let the
        # pan down on the oven door (phase 6 dev, oven loading from the pans' worktop spots):
        # draw the hand in first
        ahead = float((d.eef_pos() - d.base_pos())[:2] @ d.base_R()[:2, 0])
        if ahead > self.SIDE_CARRY_FWD + 0.03:
            d.arm_line(d.eef_pos() - np.append(d.base_R()[:2, 0] * (ahead - self.SIDE_CARRY_FWD), 0.0), R,
                       speed=0.010, max_steps=80, tol=0.02, quiet=True)
        if not self.held(name, 0.12):
            raise Failed(f"lost the {name} on the way up")
        return R

    SIDE_CARRY_FWD = 0.45

    def pan_to_back_slot(self, name, k):
        """Pan `name` onto back-row slot k (0 left, 1 right), pinched by its outer wall: lined up
        in front of the oven a little above the tray, slid in level, set down."""
        edge, _, _ = self.oven_tray()
        sx = -1.0 if k % 2 == 0 else 1.0
        self.pan_slide_in(name, lambda: self.oven_slot(k), edge[2], self.oven_front_y(), edge[1],
                          self.BACK_ROW_STANCE_Y, sx)
        self.check_on_slot(name, k)
        return k

    def pan_slide_in(self, name, slot, floor_z, front_y, edge_y, stance_y, sx, stance_x=None, torso=None,
                     lift_first=False):
        """Pan `name` from the worktop, pinched by its sx wall (pitched side pinch), slid in
        level under whatever is above (the oven's knob panel, the fridge's upper shelf) and
        set down at slot() (x, y) on the floor at floor_z. front_y: the opening's front, edge_y:
        the floor's front edge (the pan stays in front of it until it is high enough).
        lift_first: up to the sliding height before the drive to the stance (the fridge)."""
        d = self.d
        obj = self.env.objects[name]
        r = self.pan_r(name)
        R = self.pan_side_up(name, sx)
        if torso:
            self.torso_up_to(torso)
        if lift_first:
            # (the fridge) up to the sliding height before the drive: carried at the worktop's
            # carry height, a saucepan picked at the back of the worktop (y -0.42) and a tart pan
            # for slot 3 ran into the fridge drawer's handles (z 1.03-1.06, y -0.69-0.71) as the
            # base drove up, and fell (scout, fridge puts from posed restores)
            off = d.obj_pos(name) - d.eef_pos()
            z = floor_z - obj.bottom_offset[2] + 0.006 + self.BACK_SLIDE_Z - off[2]
            if d.eef_pos()[2] < z:
                e = d.eef_pos()
                d.arm_line([e[0], e[1], z], R, speed=0.006, max_steps=80, tol=0.01, quiet=True)
        xy = slot()
        off = d.obj_pos(name) - d.eef_pos()
        bx = xy[0] - off[0]
        if stance_x is not None:
            bx = float(np.clip(bx, *stance_x))
        self.drive(bx, stance_y)
        off = d.obj_pos(name) - d.eef_pos()
        xy = slot()
        target = np.array([xy[0], xy[1], floor_z - obj.bottom_offset[2] + 0.006])
        # the pan hangs lower in the pinch than the grasp offset says (it slips and rolls a
        # little): the offset is measured again at each stage, and the pan slides in well clear
        # of the floor's front edge (touching the oven tray drags it in; spec, Phase 6 log)
        stage = target + np.array([0.0, min(0.0, (front_y - 0.02 - r) - target[1]), self.BACK_SLIDE_Z])
        # up to the sliding height first, where it stands: a straight reach from the carry height
        # crosses the front edge low
        e = d.eef_pos()
        d.arm_line([e[0], min(e[1], edge_y - r - 0.04 - off[1]), stage[2] - off[2]], R, speed=0.010,
                   max_steps=60, tol=0.01, quiet=True)
        for _ in range(2):
            d.arm_to(stage - off, R, max_steps=160, tol=0.008, quiet=True)
            off = d.obj_pos(name) - d.eef_pos()
        d.arm_line(target + np.array([0, 0, self.BACK_SLIDE_Z]) - off, R, speed=0.006, max_steps=90, tol=0.006, quiet=True)
        off = d.obj_pos(name) - d.eef_pos()
        d.arm_line(target + np.array([0, 0, 0.012]) - off, R, speed=0.004, max_steps=40, tol=0.004, quiet=True)
        off = d.obj_pos(name) - d.eef_pos()
        d.arm_line(target + np.array([0, 0, 0.004]) - off, R, speed=0.004, max_steps=30, tol=0.004, quiet=True)
        self.open_fingers_to(self.SIDE_OPEN, steps=12)
        d.wait(4)
        d.arm_line(d.eef_pos() - R[:, 2] * 0.08, R, speed=0.01, max_steps=40, tol=0.02, quiet=True)
        d.arm_line(d.eef_pos() + np.array([0, -0.05, 0.05]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        d.set_gripper(False, steps=4)
        self.home()
        if torso:
            self.torso_down()

    def torso_up_to(self, height):
        """Raise the torso in steps (a pan in the hand)."""
        d = self.d
        for h in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            if h > height + 1e-6:
                break
            if d.torso() < h - 0.01:
                d.torso_to(h)
                d.wait(3)
        d.torso_to(height)

    def pan_from_back_slot(self, name, k, spot=None):
        """Pan `name` off back-row slot k by its outer wall, drawn out level, onto the worktop."""
        sx = -1.0 if k % 2 == 0 else 1.0
        self.pan_slide_out(name, sx, self.oven_front_y(), self.BACK_ROW_STANCE_Y, spot=spot)

    def pan_slide_out(self, name, sx, front_y, stance_y, stance_x=None, spot=None, torso=None):
        """Pan `name` pinched by its sx wall, drawn out level in front of front_y, onto the worktop."""
        d = self.d
        obj = self.env.objects[name]
        r = self.pan_r(name)
        self.home()
        self.torso_down()
        p = self.pan_mid(name)
        bx = p[0] + sx * r
        if stance_x is not None:
            bx = float(np.clip(bx, *stance_x))
        d.base_goto([bx, stance_y], np.pi / 2)
        if torso:
            self.torso_up_to(torso)
        # a saucepan on the fridge's upper shelf, pinched at 5.5 mm (its wall), rose 4 mm of the
        # 12: the wrist (link 6) was against the fridge's top, and the pinch was called a miss and
        # let go, three times (scout G1, take(saucepan_3) after the break). It is drawn out level
        # anyway; 3 mm of rise is enough there
        # (and is not pinched along its wall after a miss: in the fridge, 18 mm off the hand
        # closed on nothing or stuck open at 77 mm, and the next try was refused: scout H8)
        pot = name in gprep.SAUCEPANS
        R = self.side_pick(name, sx, back=0.08, rise=0.25 if pot else 0.5, along=not pot, high_first=pot)
        front = front_y
        out = float(d.obj_pos(name)[1] + r - (front - 0.03))
        if out > 0:
            d.arm_line(d.eef_pos() + np.array([0.0, -out, 0.0]), R, speed=0.006, max_steps=80, tol=0.008, quiet=True)
        d.arm_line(d.eef_pos() + np.array([0, -0.05, 0.12]), R, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        if not self.held(name, 0.12):
            raise Failed(f"lost the {name} drawing it out")
        if torso:
            self.torso_down()
        if spot is None:
            with self.alias(tart_pan=name):
                spot = self.counter_spot("tart_pan")
        off = d.obj_pos(name) - d.eef_pos()
        self.drive(self.stand_x(spot[0] - off[0]), self.STANCE_Y)
        off = d.obj_pos(name) - d.eef_pos()
        z = self.COUNTER_Z - obj.bottom_offset[2] + 0.005
        tgt = np.array([spot[0], spot[1], z]) - off
        d.arm_to(tgt + np.array([0, 0, 0.08]), R, max_steps=150, tol=0.015, quiet=True)
        d.arm_line(tgt + np.array([0, 0, 0.004]), R, speed=0.006, max_steps=40, tol=0.006, quiet=True)
        self.open_fingers_to(self.SIDE_OPEN, steps=12)
        d.wait(4)
        d.arm_line(d.eef_pos() - R[:, 2] * 0.08, R, speed=0.01, max_steps=40, tol=0.02, quiet=True)
        d.set_gripper(False, steps=4)
        self.home()
        if name not in self.env._env._sense_flow()["on_counter"]:
            raise Failed(f"the {name} is not on the counter: {np.round(d.obj_pos(name), 3)}")

    def tray_to(self, out, tol=0.012):
        """Slide the oven tray to `out` metres out (0 in, travel all the way out): FullChef.tray
        for the ends, else Chef.slide_oven_tray's drag or push, stopped there."""
        edge, cur, top = self.oven_tray()
        if abs(cur - out) < tol:
            return cur
        if out >= top - 0.02 or out <= 0.02:
            self.tray(out > 0.02)
            return self.oven_tray()[1]
        d = self.d
        x = self.rack_middle_x() + self.TRAY_HOOK_X
        for attempt in range(3):
            edge, cur, top = self.oven_tray()
            if abs(cur - out) < tol:
                break
            self.home()
            self.torso_down()
            self.drive(*self.TRAY_STANCE)
            edge, cur, top = self.oven_tray()
            h = np.array([0.0, 1.0, 0.0])
            R = self.hook_R(np.deg2rad(35))
            d.set_gripper(True, steps=6)
            if out > cur:
                d.say(f"oven: drag the tray out to {out:.3f} m")
                press = np.array([x, edge[1] + 0.03, edge[2] + 0.004])
                d.arm_to(press - h * 0.30 + np.array([0, 0, 0.12]), R, max_steps=130, tol=0.015, quiet=True)
                d.arm_line(press + np.array([0, 0, 0.05]) - h * 0.02, R, speed=0.01, max_steps=50, tol=0.012, quiet=True)
                d.arm_line(press, R, speed=0.006, max_steps=30, tol=0.006, quiet=True)
                start = d.eef_pos().copy()
                y0 = d.joint(self.OVEN_RACK)
                for i in range(140):
                    moved = d.joint(self.OVEN_RACK) - y0
                    if d.joint(self.OVEN_RACK) >= out - 0.004:
                        break
                    lead = min(0.03, out - d.joint(self.OVEN_RACK))
                    d.goal_pos = np.array([start[0], start[1] - moved - lead, press[2] - 0.035])
                    d.step()
            else:
                d.say(f"oven: push the tray in to {out:.3f} m")
                push = np.array([x, edge[1] - 0.014, edge[2] - 0.006])
                d.arm_to(push - h * 0.25 + np.array([0, 0, 0.12]), R, max_steps=130, tol=0.015, quiet=True)
                d.arm_line(push + np.array([0, -0.03, 0.05]), R, speed=0.01, max_steps=40, tol=0.012, quiet=True)
                d.arm_line(push + np.array([0, -0.015, 0.0]), R, speed=0.006, max_steps=30, tol=0.006, quiet=True)
                start = d.eef_pos().copy()
                y0 = d.joint(self.OVEN_RACK)
                for i in range(140):
                    moved = y0 - d.joint(self.OVEN_RACK)
                    if d.joint(self.OVEN_RACK) <= out + 0.004:
                        break
                    lead = min(0.04, d.joint(self.OVEN_RACK) - out + 0.01)
                    d.goal_pos = np.array([start[0], start[1] + moved + lead, start[2]])
                    d.step()
            d.hold_here()
            d.arm_line(d.eef_pos() + np.array([0, -0.03, 0.10]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
            self.home()
        _, cur, top = self.oven_tray()
        d.say(f"oven: tray {cur:.3f} of {top:.3f} m out (wanted {out:.3f})")
        if abs(cur - out) > 0.03:
            raise Failed(f"the oven tray is {cur:.3f} m out, not {out:.3f}")
        return cur

    def pan_from_oven_to(self, name, spot=None):
        """Tart pan `name` off the pulled-out tray onto the worktop (a free place by default).
        Front row first; a back-row pan with the tray out OVEN_ROWS less than all the way
        (see pan_to_oven_slot)."""
        d = self.d
        p = d.obj_pos(name)
        _, _, top = self.oven_tray()
        back = [k for k in (0, 1) if np.linalg.norm(p[:2] - self.oven_slot(k)) < 0.05]
        if back:
            front = self.oven_slot(back[0] + 2)
            if any(np.linalg.norm(d.obj_pos(q)[:2] - front) < 0.09 for q in gprep.TART_PANS if q != name):
                raise Failed(f"oven slot {back[0] + 2} is taken: the front row comes out first")
        self.tray_to(top)
        if back:
            return self.pan_from_back_slot(name, back[0], spot=spot)
        if self.MOVE_FULL_SIDE and self.lump_of(name) is not None:
            k = min((2, 3), key=lambda j: np.linalg.norm(p[:2] - self.oven_slot(j)))
            return self.pan_slide_out(name, -1.0 if k == 2 else 1.0, self.oven_front_y(), self.FRONT_ROW_STANCE_Y,
                                      spot=spot)
        heading = (1.0, 0.0)
        with self.alias(tart_pan=name):
            self.home()
            self.torso_down()
            p = d.obj_pos("tart_pan")
            d.base_goto([p[0], self.BACK_ROW_STANCE_Y if back else -1.20], np.pi / 2)
            with self.pan_heading(heading):
                self.pan_off_tray()
            self.carry(fwd=0.42)
            if not self.held("tart_pan", 0.12):
                raise Failed(f"lost the {name} coming off the oven rack")
            if spot is None:
                spot = self.counter_spot("tart_pan")
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            self.drive(self.stand_x(spot[0] - self.grasp_off[0]), self.STANCE_Y)
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            z = self.COUNTER_Z - self.env.objects["tart_pan"].bottom_offset[2] + 0.005
            self.place("tart_pan", [spot[0], spot[1], z], above=0.12, retreat=(0, -0.03, 0.12))
            d.wait(8)
        self.home()
        if name not in self.env._env._sense_flow()["on_counter"]:
            raise Failed(f"the {name} is not on the counter: {np.round(d.obj_pos(name), 3)}")

    def skills_on_body(self, item, joint):
        """True if a geom of `item` touches the body that `joint` moves (or one below it)."""
        sim = self.env.sim
        m = sim.model._model
        rack = int(m.jnt_bodyid[sim.model.joint_name2id(joint)])
        root = sim.model.body_name2id(self.env.objects[item].root_body)

        def under(b, top):
            while b > 0:
                if b == top:
                    return True
                b = int(m.body_parentid[b])
            return False

        data = sim.data._data
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (under(b1, root) and under(b2, rack)) or (under(b2, root) and under(b1, rack)):
                return True
        return False

    # ======================================================================== the fridge drawer and its punnets
    FDRAWER_JOINT = "fridge_main_group_fridge_drawer0_joint"
    FDRAWER_BODY = "fridge_main_group_fridge_drawer0"
    FDRAWER_PULL = 0.40  # of 0.417: all of it clear of the shelf above
    FDRAWER_STANCE_X = (4.30, 4.58)  # the base beside the door swung open to 80 deg, not under it
    PIECE_REACH = 0.50  # base y this far in front of a piece taken from the drawer

    def fdrawer_out(self):
        return self.d.joint(self.FDRAWER_JOINT)

    def fdrawer_geoms(self):
        """The drawer bin's collision boxes (walls, floor, the handle bar), and the punnets' walls."""
        cache = self.__dict__.setdefault("_fdrawer_geoms", {})
        m = self.d.sim.model._model
        if cache.get("key") is not m:
            import mujoco
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.FDRAWER_BODY)
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g]
                     and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            cache.update(key=m, geoms=geoms)
        return cache["geoms"]

    def fdrawer_handle(self):
        """Centre of the handle bar on the drawer's front (the front-most box of the bin)."""
        data = self.d.sim.data
        m = self.d.sim.model._model
        g = min(self.fdrawer_geoms(), key=lambda g: data.geom_xpos[g][1] - m.geom_size[g][1])
        return np.array(data.geom_xpos[g]), np.array(m.geom_size[g])

    def fdrawer_points(self, step=0.012):
        """Points on the bin's walls and the punnets' walls (for keeping the hand off them)."""
        data = self.d.sim.data
        m = self.d.sim.model._model
        pts = []
        for g in self.fdrawer_geoms():
            h = np.asarray(m.geom_size[g], float)
            if h[2] < 0.008 and h[0] > 0.1:  # the bin's floor, under the insert
                continue
            n = np.maximum(2, np.ceil(2 * h / step).astype(int))
            loc = np.array([[x, y, z] for x in np.linspace(-h[0], h[0], n[0]) for y in np.linspace(-h[1], h[1], n[1])
                            for z in np.linspace(-h[2], h[2], min(n[2], 6))])
            pts.append(np.asarray(data.geom_xpos[g]) + loc @ np.asarray(data.geom_xmat[g]).reshape(3, 3).T)
        return np.concatenate(pts)

    def open_fridge_drawer(self, pull=None):
        """Hook the closed fingertips behind the drawer's handle bar and back the base away
        (Chef.open_drawer's motion). The fridge door has to be open."""
        d = self.d
        pull = self.FDRAWER_PULL if pull is None else pull
        if d.joint(self.FRIDGE_HINGE) < np.deg2rad(70):
            raise Failed("the fridge door is not open wide enough for its drawer")
        self.home()
        self.torso_down()
        handle, _ = self.fdrawer_handle()
        self.drive(float(np.clip(handle[0], *self.FDRAWER_STANCE_X)), handle[1] - 0.55)
        handle, half = self.fdrawer_handle()
        R = self.hook_R(np.deg2rad(50))
        approach = R[:, 2]
        d.set_gripper(True, steps=6)
        tip = handle + np.array([0.0, half[1] + 0.012, -0.004])
        d.arm_to(tip - approach * 0.09, R, max_steps=130, tol=0.015, quiet=True)
        d.arm_line(tip, R, speed=0.008, max_steps=40, tol=0.008, quiet=True)
        pb = d.base_pos()
        rel_p = d.base_R().T @ (d.goal_pos - pb)
        rel_R = d.base_R().T @ d.goal_R
        start = self.fdrawer_out()
        for _ in range(260):
            if self.fdrawer_out() >= pull or d.base_pos()[1] < pb[1] - pull - 0.15:
                break
            d.goal_pos = d.base_pos() + d.base_R() @ rel_p
            d.goal_R = d.base_R() @ rel_R
            from owb.scripts.lemon_tart_reference import _wrap
            ey = _wrap(np.pi / 2 - d.base_yaw())
            d.step(base=(-0.40, 0.0, float(np.clip(2.0 * ey, -0.3, 0.3))))
        d.wait(2)
        d.arm_line(d.eef_pos() + np.array([0, 0.012, 0.0]), R, speed=0.006, max_steps=10, tol=0.01, quiet=True)
        d.arm_line(d.eef_pos() - approach * 0.10, R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
        out = self.fdrawer_out()
        d.say(f"fridge drawer: pulled from {start:.3f} to {out:.3f} m")
        self.home()
        if out < pull - 0.06:
            raise Failed(f"the fridge drawer only came out {out:.3f} m")
        return out

    def close_fridge_drawer(self):
        """Push the handle bar back in with the closed fingertips, the base driving forward."""
        d = self.d
        self.home()
        self.torso_down()
        handle, half = self.fdrawer_handle()
        out = self.fdrawer_out()
        self.drive(float(np.clip(handle[0], *self.FDRAWER_STANCE_X)), handle[1] - 0.50)
        handle, half = self.fdrawer_handle()
        R = self.hook_R(np.deg2rad(50))
        d.set_gripper(True, steps=6)
        tip = handle + np.array([0.0, -half[1] - 0.022, 0.0])
        d.arm_to(tip + np.array([0, -0.04, 0.15]), R, max_steps=130, tol=0.03, quiet=True)
        d.arm_line(tip + np.array([0, -0.02, 0.0]), R, speed=0.012, max_steps=40, tol=0.01, quiet=True)
        d.arm_line(tip, R, speed=0.008, max_steps=20, tol=0.008, quiet=True)
        pb = d.base_pos()
        d.base_goto([pb[0], pb[1] + out], np.pi / 2, vmax=0.5, tol=0.015)
        for _ in range(80):
            if self.fdrawer_out() < 0.002:
                break
            d.goal_pos = np.array([tip[0], d.eef_pos()[1] + 0.04, tip[2]])
            d.step()
        d.hold_here()
        d.arm_line(d.eef_pos() + np.array([0, -0.08, 0.05]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
        d.say(f"fridge drawer: closed, {1000 * self.fdrawer_out():.1f} mm out")
        self.home()
        if self.fdrawer_out() > 0.01:
            raise Failed(f"the fridge drawer is still {self.fdrawer_out():.3f} m out")

    def in_fridge_drawer(self, name):
        """The piece lies in the (pulled-out) fridge drawer: over the bin, below its rim."""
        p = self.d.obj_pos(name)
        data, m = self.d.sim.data, self.d.sim.model._model
        bid = self.d.sim.model.body_name2id(self.FDRAWER_BODY)
        rel = (p - np.array(data.body_xpos[bid])) @ np.array(data.body_xmat[bid]).reshape(3, 3)
        return bool(abs(rel[0]) < 0.30 and abs(rel[1] + 0.045) < 0.21 and -0.18 < rel[2] < 0.19)

    def punnet_pieces(self, kind):
        """Pieces of `kind` still lying in the fridge drawer's punnet, the easiest first
        (front row, then from the middle of the row)."""
        names = gprep.STRAWBERRIES if kind == "strawberry" else gprep.BLUEBERRIES
        names = [n for n in names if self.in_fridge_drawer(n)]
        if not names:
            return []
        xs = np.array([self.d.obj_pos(n)[0] for n in names])
        mid = 0.5 * (xs.min() + xs.max())
        return sorted(names, key=lambda n: (round(float(self.d.obj_pos(n)[1]) / 0.03), abs(self.d.obj_pos(n)[0] - mid)))

    def piece_width(self, name, axis):
        """How wide piece `name` is across world direction `axis` (xy), from its size and yaw."""
        size = np.asarray(self.env.objects[name].size, float)
        R = self.d.obj_R(name)
        a = np.array([axis[0], axis[1], 0.0])
        return float(abs(R[:, 0] @ a) * size[0] + abs(R[:, 1] @ a) * size[1])

    GRIP_NARROW_PREF = 0.15  # m of graze depth a metre of grip width is worth (0.002 before phase 6)

    def piece_grip_axis(self, name, obstacles, open_w):
        """The fingers' closing direction (world xy) for a top-down pick of `name` that keeps
        the hand clearest of `obstacles`: the piece's own axes first, then 45 degrees off."""
        d = self.d
        R = d.obj_R(name)
        c = d.obj_pos(name)
        size = np.asarray(self.env.objects[name].size, float)
        ax0 = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
        cands = []
        for t in (0.0, 90.0, 45.0, -45.0):
            a = axis_rot([0.0, 0.0, 1.0], np.deg2rad(t))[:2, :2] @ ax0
            cands.append(a)
        best = None
        for a in cands:
            w = self.piece_width(name, a)
            if w > 0.065:
                continue
            Rg = grip_R([0.0, 0.0, -1.0], [a[0], a[1], 0.0])
            depth = self.open_hand_hits(obstacles, [(c + np.array([0, 0, dz]), Rg) for dz in (0.10, 0.05, 0.02, 0.0)],
                                        max(w + 0.016, open_w))
            # the narrow side first, unless it grazes clearly more (phase 6: closed along a
            # strawberry's 42 mm length the fingers slid to its tip and held 9 mm of it)
            score = max(depth, 0.0) + self.GRIP_NARROW_PREF * w
            if best is None or score < best[0]:
                best = (score, a, w, depth)
        return best[1], best[2], best[3]

    def open_hand_hits(self, points, poses, width):
        """MixChef.hand_hits for the hand opened to `width` (its fingers that far apart)."""
        lo_p, hi_p = self.HAND_BOXES[0]
        boxes = [(lo_p, hi_p)]
        for s in (1.0, -1.0):
            x0, x1 = s * 0.5 * width, s * (0.5 * width + self.FINGER_T + 0.004)
            boxes.append((np.array([min(x0, x1), -0.011, -0.044]), np.array([max(x0, x1), 0.011, 0.009])))
        deepest = -1.0
        for p, R in poses:
            rel = (points - p) @ R
            for lo, hi in boxes:
                depth = np.minimum(rel - lo, hi - rel).min(axis=1)
                if len(depth):
                    deepest = max(deepest, float(depth.max()))
        return deepest

    def piece_points(self, skip=(), near=None, radius=0.20):
        """Box points over every fruit and butter piece but `skip`, within `radius` of `near`."""
        pts = [np.zeros((0, 3))]
        for n in gprep.CUT_PIECES + gprep.BLUEBERRIES:
            if n in skip:
                continue
            p = self.d.obj_pos(n)
            if near is not None and np.linalg.norm(p[:2] - near[:2]) > radius:
                continue
            pts.append(self.box_points(n, n=(3, 3, 3)))
            if self.env.prep.cut.get(n):
                (pb, Rb) = self.env.prep.half_poses(n)[1]
                half = 0.5 * np.asarray(self.env.objects[n].size, float)
                loc = np.array([[x, y, z] for x in (-half[0], 0, half[0]) for y in (-half[1], 0, half[1])
                                for z in (-half[2], 0, half[2])])
                pts.append(pb + loc @ Rb.T)
        return np.concatenate(pts)

    def piece_centre(self, name):
        """Centre of a whole piece (between its halves' centres); a blueberry's own."""
        if name in gprep.BLUEBERRIES:
            return self.d.obj_pos(name)
        (pa, ra), (pb, rb) = self.env.prep.half_poses(name)
        c = np.asarray(gprep.CUT_SPEC[gprep.kind_of(self.view.real(name))]["centre"], float)
        return 0.5 * ((pa - ra @ c) + (pb + rb @ c))

    # a top grasp closing to less than this share of the piece's width is retried lower: a
    # strawberry's good grasp closes to 10 mm of its 30; at 6-8 mm (off its middle) it stayed on
    # the fingers when they opened over the worktop (phase 6 log)
    TOP_GRIP_MIN = 0.30

    def take_top(self, name, obstacles, lift=0.10, grip_z=0.0):
        """Pick piece `name` from straight above, the fingers opened just wider than it is
        across the closing direction that keeps the hand clearest of `obstacles`. Checks it came up."""
        d = self.d
        open_w = 0.0
        for attempt in range(3):
            c = self.piece_centre(name)
            a, w, depth = self.piece_grip_axis(name, obstacles, open_w)
            R = grip_R([0.0, 0.0, -1.0], [a[0], a[1], 0.0])
            if R[0, 0] > 0:  # the same wrist roll as every other top-down grasp
                R = grip_R([0.0, 0.0, -1.0], [-a[0], -a[1], 0.0])
            # next to a punnet wall the open fingers land on it: open less, and come down a
            # few mm off the middle, away from it (the closing fingers centre the piece)
            best = None
            for slack in (0.016, 0.010, 0.007):
                for sh in (0.0, 0.003, -0.003, 0.006, -0.006):
                    g = c + np.array([a[0] * sh, a[1] * sh, grip_z])
                    dep = self.open_hand_hits(obstacles, [(g + np.array([0, 0, dz]), R) for dz in (0.10, 0.05, 0.02, 0.0)],
                                              max(w + slack, open_w))
                    key = (max(dep, 0.0) > 0.001, max(dep, 0.0), abs(sh), -slack)
                    if best is None or key < best[0]:
                        best = (key, slack, sh, dep)
            _, slack, sh, depth = best
            if depth > 0.002:
                d.say(f"{name}: the open hand reaches {1000 * depth:.0f} mm into what is around it")
            g = c + np.array([a[0] * sh, a[1] * sh, grip_z])
            d.set_gripper(False, steps=6)
            d.arm_to(g + np.array([0, 0, 0.12]), R, max_steps=150, tol=0.015, quiet=True)
            self.open_fingers_to(max(w + slack, open_w), steps=25)
            d.arm_line(g + np.array([0, 0, 0.03]), R, speed=0.008, max_steps=60, tol=0.008, quiet=True)
            d.arm_line(g + np.array([0, 0, 0.002]), R, speed=0.004, max_steps=40, tol=0.004, quiet=True)
            got = d.set_gripper(True)
            d.arm_line(d.eef_pos() + np.array([0, 0, lift]), R, speed=0.008, max_steps=60, tol=0.01, quiet=True)
            d.wait(6)
            off = d.obj_pos(name) - d.eef_pos()
            up = d.obj_pos(name)[2] > c[2] + 0.6 * lift and np.linalg.norm(off) < 0.05 and got > 0.004
            if up and got < self.TOP_GRIP_MIN * w and attempt < 2:
                # held by its narrow top (the strawberry, 9 mm of its 30): it drops on the drive
                # to the worktop (phase 6). Put it back down where it was and grip it lower.
                d.say(f"{name}: held by its top only (fingers {1000 * got:.0f} mm of {1000 * w:.0f}); again, lower")
                d.arm_line(g + np.array([0, 0, 0.006]), R, speed=0.006, max_steps=60, tol=0.006, quiet=True)
                d.set_gripper(False)
                d.wait(6)
                d.arm_line(d.eef_pos() + np.array([0, 0, 0.06]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
                d.wait(10)
                grip_z -= 0.003
                continue
            if up:
                self.grasp_R, self.grasp_off = R, off
                d.say(f"{name} taken from above: fingers {1000 * got:.0f} mm, it hangs {np.round(off, 3)}")
                return R
            d.say(f"{name}: not in the fingers after the lift (fingers {1000 * got:.0f} mm, it is at {np.round(d.obj_pos(name), 3)}); again")
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0, 0, 0.05]), R, speed=0.012, max_steps=30, tol=0.02, quiet=True)
            d.wait(10)
            open_w = w + 0.024  # a little wider next time
        raise Failed(f"could not take hold of the {name}")

    # the top grasp this far above (+) or below a punnet piece's middle: a strawberry gripped at its
    # middle hung 7 mm under the fingers and fell out on the drive; 5 mm lower held (phase 6 log)
    PUNNET_GRIP_Z = {"strawberry": -0.005}

    def from_punnet(self, kind):
        """One piece of `kind` (strawberry or blueberry) out of its punnet, up in the hand,
        the arm drawn in. The fridge door and its drawer must be open. Returns its name."""
        d = self.d
        if self.fdrawer_out() < 0.30:
            raise Failed("the fridge drawer is not pulled out")
        names = self.punnet_pieces(kind)
        if not names:
            raise Failed(f"no {kind} left in its punnet")
        name = names[0]
        self.home()
        self.torso_down()
        p = d.obj_pos(name)
        self.drive(float(np.clip(p[0], *self.FDRAWER_STANCE_X)), p[1] - self.PIECE_REACH)
        obstacles = np.concatenate([self.fdrawer_points(), self.piece_points(skip=(name,), near=p)])
        self.take_top(name, obstacles, grip_z=self.PUNNET_GRIP_Z.get(kind, 0.0))
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.15], speed=0.012, max_steps=40, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        if not self.held(name, 0.05):
            raise Failed(f"the {name} dropped out of the fingers")
        return name

    def on_worktop_now(self, name):
        """`name` lies at rest on a worktop zone, at worktop height, and out of the hand."""
        d = self.d
        p = d.obj_pos(name)
        z = self.COUNTER_Z + 0.5 * float(self.env.objects[name].size[2])
        inside = any(x0 < p[0] < x1 and y0 - 0.03 < p[1] < y1 for x0, x1, y0, y1 in self.WORKTOP)
        return bool(inside and abs(p[2] - z) < 0.03 and np.linalg.norm(p - d.eef_pos()) > 0.06)

    def drive_gently(self, x, y, yaw=np.pi / 2):
        """Chef.drive by the lane, at HOLD_VMAX: a strawberry held by its narrow top fell out
        of the fingers when the base set off from the fridge drawer at full speed (phase 6)."""
        d = self.d
        lane = self.LANE_Y
        pb = d.base_pos()
        if abs(pb[0] - x) > 0.04:
            if pb[1] > lane + 0.06:
                d.base_goto([pb[0], lane], d.base_yaw(), tol=0.05, yaw_tol=0.1, vmax=self.HOLD_VMAX)
            d.base_goto([x, min(lane, y)], yaw, tol=0.05, yaw_tol=0.06, vmax=self.HOLD_VMAX, max_steps=1500)
        return d.base_goto([x, y], yaw, vmax=self.HOLD_VMAX)

    def piece_down(self, name, spot, again=True):
        """The held piece onto the worktop at `spot` (x, y). A piece that comes to rest on
        top of something (a strawberry on a butter: the knife then stopped on it four times
        and the butter was not cut; phase 6 trace) is picked up once more and set down at a
        new spot."""
        d = self.d
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        self.drive_gently(self.stand_x(spot[0] - self.grasp_off[0]), self.STANCE_Y)
        if not self.held(name, 0.05) and self.on_worktop_now(name):
            d.say(f"{name} slipped out onto the worktop at {np.round(d.obj_pos(name), 3)}")
            self.carry(fwd=0.40)
            return
        if not self.held(name, 0.05):
            raise Failed(f"dropped the {name} on the way to the counter (it is at {np.round(d.obj_pos(name), 3)})")
        self.grasp_off = d.obj_pos(name) - d.eef_pos()
        z = self.COUNTER_Z + 0.5 * float(self.env.objects[name].size[2]) + 0.003
        self.seam_across(name)
        self.place(name, [spot[0], spot[1], z], above=0.06, retreat=(0, 0, 0.10))
        d.wait(5)
        p = d.obj_pos(name)
        if np.linalg.norm(p - d.eef_pos()) < 0.05 and p[2] > z + 0.02:
            # stuck to a fingertip after the release (phase 6): open wide, down beside it, back up
            d.say(f"{name}: still on the fingers after letting go; shaking it off")
            self.open_fingers_to(0.08, steps=15)
            e = d.eef_pos()
            d.arm_line([e[0], e[1], z + 0.02], self.grasp_R, speed=0.006, max_steps=60, tol=0.008, quiet=True)
            d.wait(8)
            d.arm_line(d.eef_pos() + np.array([0, -0.04, 0.10]), self.grasp_R, speed=0.008, max_steps=50, tol=0.02,
                       quiet=True)
            d.wait(5)
            p = d.obj_pos(name)
        if again and self.in_knife_way(p) and np.linalg.norm(p - d.eef_pos()) > 0.04 and 0.85 < p[2] < 1.2:
            # come to rest where the hand takes the knife up (phase 6 trace R15: a strawberry
            # there, and the next cut ran the knife into it and dropped it on the floor)
            d.say(f"{name} came to rest in the knife's way at {np.round(p, 3)}; picking it up again")
            self.home()
            self.drive(self.stand_x(p[0]), self.STANCE_Y)
            self.take_top(name, self.piece_points(skip=(name,), near=p))
            self.carry(fwd=0.40)
            return self.piece_down(name, self.piece_spot(name), again=False)
        if (np.linalg.norm(p[:2] - np.asarray(spot)) < 0.06 and abs(p[2] - (z - 0.003)) < 0.035 and np.linalg.norm(p - d.eef_pos()) > 0.06):
            return  # on the worktop near its spot (tilted, or leaning on a neighbour)
        if self.on_worktop_now(name):
            d.say(f"{name} came to rest at {np.round(p, 3)}, off its spot but on the worktop")
            return
        if np.linalg.norm(p[:2] - np.asarray(spot)) > 0.04 or abs(p[2] - (z - 0.003)) > 0.02:
            if again and 0.85 < p[2] < 1.2 and -0.75 < p[1] < 0.0 and np.linalg.norm(p - d.eef_pos()) > 0.04:
                d.say(f"{name} came to rest on something at {np.round(p, 3)}; picking it up again")
                self.home()
                self.drive(self.stand_x(p[0]), self.STANCE_Y)
                self.take_top(name, self.piece_points(skip=(name,), near=p))
                self.carry(fwd=0.40)
                return self.piece_down(name, self.piece_spot(name), again=False)
            raise Failed(f"the {name} did not end up at {np.round(spot, 3)}: it is at {np.round(p, 3)}")

    def in_knife_way(self, p):
        """Is xy `p` where the hand comes down to take the resting knife up (KNIFE_HAND_HALF about
        its grip, 2 cm more)?"""
        ks, kh = self.KNIFE_SPOT, self.KNIFE_HAND_HALF
        k = self.d.obj_pos("knife")
        if np.linalg.norm(k[:2] - np.asarray(ks)) > 0.05 or k[2] < 0.85:
            return False  # the knife is not at its rest
        return bool(abs(p[0] - ks[0]) < kh[0] + 0.02 and p[1] < ks[1] + kh[1] + 0.02)

    SEAM_TURN_MIN = np.deg2rad(15.0)

    def seam_across(self, name):
        """A held strawberry is turned (the wrist, about the vertical) so that it is set down
        with its seam's normal along y: the knife, which lies along x, then comes down on the
        seam without turning. A strawberry set down with its seam along x (phase 6 traces R15
        and R17, strawberry_0) wanted the blade turned 87 deg and the hand 13 cm behind it, out
        towards the back wall: four tries timed out short of it, and the knife ended on the
        floor. Sets grasp_R and grasp_off for the turned hand."""
        if gprep.kind_of(name) != "strawberry" or self.env.prep.cut.get(name):
            return
        d = self.d
        seam = d.obj_R(name)[:, 1]
        if np.hypot(seam[0], seam[1]) < 0.5:
            return  # lying on its side: no seam to turn
        ang = float(np.arctan2(seam[1], seam[0]))
        turn = (np.pi / 2 - ang + np.pi / 2) % np.pi - np.pi / 2  # to +y or -y, whichever is nearer
        if abs(turn) < self.SEAM_TURN_MIN:
            return
        Rz = axis_rot([0.0, 0.0, 1.0], turn)
        d.say(f"{name}: turned {np.degrees(turn):+.0f} deg in the hand, its seam across the knife")
        self.grasp_R = Rz @ self.grasp_R
        self.grasp_off = Rz @ self.grasp_off

    def piece_into(self, name, vessel):
        """The held piece (or half: then `name` is the half's own body) let go over the
        middle of `vessel`'s cup (a saucepan or the bowl)."""
        d = self.d
        cup = self.cup(vessel)
        off = d.obj_pos(name) - d.eef_pos()
        self.drive_holding(self.stand_x(cup["centre"][0] - off[0]), self.STANCE_Y)
        cup = self.cup(vessel)
        off = d.obj_pos(name) - d.eef_pos()
        over = np.array([cup["centre"][0], cup["centre"][1], cup["rim"] + 0.05]) - off
        d.arm_to(over + np.array([0, 0, 0.05]), self.grasp_R, max_steps=150, tol=0.015, quiet=True)
        d.arm_line(over, self.grasp_R, speed=0.008, max_steps=40, tol=0.01, quiet=True)
        d.set_gripper(False)
        d.wait(15)
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.10]), self.grasp_R, speed=0.012, max_steps=40, tol=0.02, quiet=True)

    PIECE_SEP = 0.05  # a piece's spot at least this far from the middle of anything on the worktop
    PIECE_SEP_NEAR = 0.036  # packed closer on the near worktop before going to a far one

    # no piece right of this: at x 4.15 the lemon, carried out of the open fridge, was let go
    # 18 cm short of its spot and fell to the floor (spec, Phase 6 log)
    PIECE_X_MAX = 4.10
    # nor near the back wall, and not in front of the toaster (x 4.00-4.17, its front at y -0.40):
    # a piece cut there leaves its back half 1.3-3 cm further back, and the top pick of that half
    # put the fingers on the toaster and the elbow on its stop (phase 6 trace R8: add(butter_2
    # half, bowl) failed five times, butter_2 at y -0.454, its half at -0.428)
    PIECE_Y_MAX = -0.44
    PIECE_APP_MARGIN_Y = 0.08
    # and the open hand over a half is about 8 cm across in x: a butter at x 3.97 had its back
    # half taken with a fingertip on the toaster's side, and the grip closed askew (trace R11)
    PIECE_APP_MARGIN_X = 0.07
    LANE_HALF, LANE_LONG = 0.05, 0.22  # the knife's lane over an uncut piece: half its width, its reach in x

    def piece_spot(self, name, prefer=(4.08, -0.56)):
        """A free place on the worktop for a fruit piece or a butter: counter_spot's, unless its
        middle is within PIECE_SEP, or the two half-sizes and 1.5 cm, of another item's middle
        (phase 6: the raw pieces' points are sparse, and butter_2 was set down on butter_1);
        then the nearest such spot on a 2 cm grid."""
        d = self.d
        xy = np.asarray(self.counter_spot(name, prefer=prefer, gap=0.012), float)
        own = 0.5 * float(max(self.env.objects[name].size[:2]))
        others = [(d.obj_pos(n)[:2], 0.5 * float(max(self.env.objects[n].size[:2]))) for n in self.env.objects
                  if n != name and 0.85 < d.obj_pos(n)[2] < 1.25 and -0.75 < d.obj_pos(n)[1] < 0.0]
        mids = np.array([o[0] for o in others]) if others else np.zeros((0, 2))
        rads = np.array([o[1] for o in others]) if others else np.zeros(0)
        apps = list(self.appliance_footprints().values())
        # every point of what stands there too: a centre and half its size missed the bowl's
        # flared rim, and a strawberry was set down on it (phase 6 log)
        pts = self.worktop_points(skip=(name,))
        # the knife lies along x over an uncut piece (and its handle 13 cm to the left): keep
        # out of that lane, and keep the lane of this piece clear (butter_2's cut failed four
        # times with the knife's handle on the lemon; spec, Phase 6 log). Butters beside
        # butters are fine (1.8 cm high); a strawberry's own lane is not kept (4 of them, side
        # by side, sent pieces to the far worktop, and they fell on the way).
        def kind(n):
            try:
                return gprep.kind_of(n)
            except KeyError:
                return None

        cut_now = self.env._env.prep.cut
        lanes = [d.obj_pos(n)[:2] for n in cut_now
                 if n != name and not cut_now[n] and kind(n) != "strawberry" and 0.85 < d.obj_pos(n)[2] < 1.0 and -0.75 < d.obj_pos(n)[1] < 0.0
                 and not (kind(n) == "butter" and kind(name) == "butter")]

        def in_lane(p):
            return any(abs(p[1] - q[1]) < self.LANE_HALF and abs(p[0] - q[0]) < self.LANE_LONG for q in lanes)

        ks, kh = self.KNIFE_SPOT, self.KNIFE_HAND_HALF

        def free(p, m=0.015, sep=None):
            if p[0] > self.PIECE_X_MAX or p[1] > self.PIECE_Y_MAX or in_lane(p):
                return False
            # nor where the hand comes down to take the knife up again
            if abs(p[0] - ks[0]) < kh[0] + own and p[1] < ks[1] + kh[1] + own:
                return False
            if len(pts) and np.min(np.linalg.norm(pts - p, axis=1)) < own + m:
                return False
            if len(mids) and np.any(np.linalg.norm(mids - p, axis=1) < np.maximum(sep or self.PIECE_SEP, rads + own + m)):
                return False
            mx, my = self.PIECE_APP_MARGIN_X, self.PIECE_APP_MARGIN_Y
            return not any(x0 - mx < p[0] < x1 + mx and y0 - my < p[1] < y1 + 0.03 for x0, x1, y0, y1 in apps)

        if free(xy):
            return xy

        def grid(zones, edge):
            out = []
            for x0, x1, y0, y1 in zones:
                for x in np.arange(x0 + 0.04, x1 - 0.04 + 1e-9, 0.02):
                    for y in np.arange(y0 + edge, y1 - edge + 1e-9, 0.02):
                        out.append((x, y))
            return sorted(out, key=lambda c: np.hypot(c[0] - prefer[0], c[1] - prefer[1]))

        # the near worktop first, strictly and then packed closer (a piece carried to the far
        # worktop fell on the way, and once the hand coming back took the egg with it; Phase 6
        # log), and only then the far ones
        near = [z for z in self.WORKTOP if z[0] <= prefer[0] <= z[1]] or list(self.WORKTOP[-1:])
        far = [z for z in self.WORKTOP if z not in near]
        for zones, edge, m, sep in ((near, 0.06, 0.015, None), (near, 0.045, 0.006, self.PIECE_SEP_NEAR),
                                    (far, 0.06, 0.015, None)):
            for c in grid(zones, edge):
                if free(np.asarray(c), m, sep):
                    d.say(f"{name}: worktop spot moved from {np.round(xy, 3)} to {np.round(c, 3)} (too near another item)")
                    return np.asarray(c, float)
        return xy

    def tray(self, out):
        """FullChef.tray, the fingertips between the two columns of pans."""
        for attempt in range(3):
            self.slide_oven_tray(out, x=self.rack_middle_x() + self.TRAY_HOOK_X)
            _, cur, top = self.oven_tray()
            if (cur > top - 0.02) if out else (cur < 0.02):
                return
            self.d.say(f"oven tray is {cur:.3f} m out, wanted it {'out' if out else 'in'}; trying again")
        raise Failed(f"the oven tray would not slide {'out' if out else 'in'}")


    # ======================================================================== the fridge's shelves
    # Phase 6 layout: tart pans in the FRONT row of the lower shelf, slid in by a pitched
    # side-wall pinch (as onto the oven's back row; the hand stays outside the shelf's front
    # edge and below the upper shelf); saucepans in the front row of the UPPER shelf, handles
    # out, taken by the handle from above (the hand outside the shelf's front edge, where only
    # the fridge's top is above it). The phase 5 layout (both rows on the lower shelf, tart pans
    # behind) needs a hand inside under the upper shelf, which does not fit, and the back row
    # by side pinch was 26 cm in: the elbow ran onto its stop.
    FRIDGE_STANCE_Y = -1.12  # the lemon tart's fridge_take stance
    FRIDGE_STANCE_X = (4.30, 4.58)
    # 1.2 cm between cups, slot 0's cup 2 cm from the shelf's left wall: slot 3's cup at x 4.67
    # (phase 6 log: at x 4.70 and 4.80 the fourth saucepan was dropped in front of the open door's
    # bins); set down left to right and taken right to left, the pinched (right) wall always has
    # the empty side next to it
    FRIDGE_POT_PITCH = 0.11
    FRIDGE_POT_LEFT = 0.02
    FRIDGE_POT_STANCE_X = (4.30, 4.68)  # the base nearer slot 3 (at 4.62 the hand stayed 6 cm high)
    FRIDGE_POT_SHELF = "fridge_shelf1"
    FRIDGE_TART_PITCH = 0.14  # 3.7 cm between the pans: room for the outer finger of a side pinch
    FRIDGE_TART_DEPTH = gprep.TART_PAN_RADIUS + 0.025  # the pans' centres this far behind the front edge
    FRIDGE_PAN_STANCE_X = (4.30, 4.62)
    FRIDGE_OVERHANG = 0.65  # of the tart pan's radius, while it is set down or taken (hand outside)

    FRIDGE_PUSH_DEG = 88.7  # how far the door is pushed open (lemon tart: 80; the hinge stops at 90): its bins out of the way of slot 3

    def fridge_push(self, open_to, hinge):
        return super().fridge_push(max(open_to, np.deg2rad(self.FRIDGE_PUSH_DEG)), hinge)

    def shelf_box(self, shelf=None):
        q0, qx, qy, qz = [np.asarray(q, float) for q in self.env.fridge.get_int_sites(relative=False)[shelf or self.FRIDGE_SHELF][:4]]
        floor = float(self.env._env.prep.surface_z(((q0[0] + qx[0]) / 2, (q0[1] + qy[1]) / 2), q0[2] + 0.08))
        return dict(x0=float(q0[0]), x1=float(qx[0]), front=float(q0[1]), back=float(qy[1]), floor=floor)

    def fridge_slot(self, name, k):
        """(x, y) of fridge slot k for `name`'s kind, left to right: a saucepan's cup centre
        (upper shelf, front row) or a tart pan's centre (lower shelf, front row)."""
        if self.base_of(name) == "saucepan":
            b = self.shelf_box(self.FRIDGE_POT_SHELF)
            r = 0.5 * float(gprep.SAUCEPAN_CUP_D) if hasattr(gprep, "SAUCEPAN_CUP_D") else 0.049
            # from the left wall, tight: right of x 4.70 the open door's bins and the door
            # itself are in the way of the hand and the base (slot 3 of a centred row, at x 4.80,
            # was dropped from either wall; spec, Phase 6 log)
            return np.array([b["x0"] + self.FRIDGE_POT_LEFT + r + k * self.FRIDGE_POT_PITCH, b["front"] + 0.03 + r])
        b = self.shelf_box()
        mid = 0.5 * (b["x0"] + b["x1"])
        # the last (rightmost) slot 2.5 cm in from the row: at the centred x the pan, slid in by
        # its right wall, caught at the shelf front, tilted up 56 deg and fell (G8, skill 173);
        # 1.5-3.5 cm in, 3 of 3 went in
        x = mid + (k - 1.5) * self.FRIDGE_TART_PITCH - (self.FRIDGE_TART_LAST_IN if k == 3 else 0.0)
        return np.array([x, b["front"] + self.FRIDGE_TART_DEPTH])

    FRIDGE_TART_LAST_IN = 0.025

    FRIDGE_POT_TORSO = 0.25  # the upper shelf is 0.30 m above the lower one
    FRIDGE_POT_YAW_TOL = np.deg2rad(20)  # a saucepan's handle within this of straight out of the fridge

    def saucepan_to_fridge(self, name, k):
        """Saucepan `name` from the worktop to slot k of the upper shelf's front row, slid in by
        a pitched pinch of its cup's right wall, handle out (phase 6: the handle, 1 cm wide and
        rising, was missed from above)."""
        d = self.d
        if d.joint(self.FRIDGE_HINGE) < np.deg2rad(70):
            raise Failed("the fridge door is not open wide enough")
        b = self.shelf_box(self.FRIDGE_POT_SHELF)
        yaw = self.handle_yaw(name)
        if abs(yaw) > self.FRIDGE_POT_YAW_TOL:
            # the handle pointing out of the fridge: turned 45-67 deg (as they came off the
            # stove), each saucepan's handle lay across the next slot to its right, and the
            # fourth (G9, skill 177) stopped against saucepan_2's handle at the shelf's front
            # edge; such a handle also lies where the right-wall pinch takes it out again (scout
            # L2, take(saucepan_1) turned 55 deg). Turned in the hand on the worktop first, and
            # set down with room for the side pinch (pan_side_up)
            d.say(f"{name}: its handle points {np.degrees(yaw):+.0f} deg off straight out; turning it first")
            zones = [(x0, min(x1, self.SIDE_POT_X_MAX), y0, y1) for x0, x1, y0, y1 in self.WORKTOP]
            self.saucepan_to_counter(name, gap=self.SIDE_POT_CLEAR + 0.005, zones=zones, handle_to=0.0)
        self.pan_slide_in(name, lambda: self.origin_for_cup(name, self.fridge_slot(name, k)), b["floor"], b["front"],
                          b["front"], self.FRIDGE_STANCE_Y, self.fridge_pot_side(self.fridge_slot(name, k)[0]),
                          stance_x=self.FRIDGE_POT_STANCE_X, torso=self.FRIDGE_POT_TORSO, lift_first=True)
        if "fridge" not in self.env._env._sense_flow()["inside"].get(name, set()) or d.obj_R(name)[2, 2] < 0.9:
            raise Failed(f"the {name} is not in the fridge: {np.round(d.obj_pos(name), 3)}")

    def saucepan_from_fridge(self, name, spot=None):
        """Saucepan `name` out of the fridge by its cup's right wall onto the worktop."""
        b = self.shelf_box(self.FRIDGE_POT_SHELF)
        self.pan_slide_out(name, self.fridge_pot_side(self.pan_mid(name)[0]), b["front"], self.FRIDGE_STANCE_Y,
                           stance_x=self.FRIDGE_POT_STANCE_X, spot=spot, torso=self.FRIDGE_POT_TORSO)

    def fridge_pot_side(self, x):
        """The cup wall pinched for a saucepan at x on the upper shelf: always the right one
        (a left-wall pinch of the rightmost slot dropped it too)."""
        return 1.0

    def saucepan_by_handle(self, name, stance=None, draw=(0.0, 0.0, 0.12)):
        """Take saucepan `name` from above by its handle (fingers across it, the wrist off to
        the side), lift it by `draw` and draw the arm in: the hand stays outside the fridge."""
        d = self.d
        self.home()
        self.lower_torso()
        Rp = d.obj_R(name)
        local = self.handle_grip_local(name, along=0.7)
        grip = d.obj_pos(name) + Rp @ local
        handle = -Rp[:2, 1] / np.linalg.norm(Rp[:2, 1])
        if stance is None:
            stance = (self.stand_x(grip[0]), self.STANCE_Y)
        self.drive(*stance)
        Rp = d.obj_R(name)
        Chef.pick(self, name, pitch_deg=90, heading=(float(handle[0]), float(handle[1])),
                  offset=tuple(Rp @ local), lift=0.02, back=0.10, hold_tol=0.30)
        d.arm_line(d.eef_pos() + np.asarray(draw, float), speed=0.010, max_steps=70, tol=0.02, quiet=True)
        self.carry(fwd=0.40)
        if not self.held(name, 0.30):
            raise Failed(f"could not lift the {name} by its handle")

    def tart_pan_to_fridge(self, name, k):
        """Tart pan `name` from the worktop to fridge slot k (back row), slid in under the upper
        shelf by a pitched side-wall pinch, as onto the oven's back row (phase 6: from above,
        the wrist met the upper shelf 19 cm short). Always by the right wall: the slots fill
        left to right, so the outside of that wall is free; by the left wall, slot 0's hand met
        the fridge's left side and the base was pushed back 16 cm."""
        d = self.d
        if d.joint(self.FRIDGE_HINGE) < np.deg2rad(70):
            raise Failed("the fridge door is not open wide enough")
        b = self.shelf_box()
        sx = 1.0
        self.pan_slide_in(name, lambda: self.fridge_slot(name, k), b["floor"], b["front"], b["front"],
                          self.FRIDGE_STANCE_Y, sx, stance_x=self.FRIDGE_PAN_STANCE_X, lift_first=True)
        got = d.obj_pos(name)
        if "fridge" not in self.env._env._sense_flow()["inside"].get(name, set()) or d.obj_R(name)[2, 2] < 0.9:
            raise Failed(f"the {name} is not in the fridge: {np.round(got, 3)}")
        if np.linalg.norm(got[:2] - self.fridge_slot(name, k)) > 0.04:
            raise Failed(f"the {name} is at {np.round(got[:2], 3)}, not on fridge slot {k}")

    # The fridge's tart pans stand 4.4-4.6 cm apart, but tart_pan_3 (the last slot, against the
    # wall) only 1.4 cm from tart_pan_2: the right-wall pinch of tart_pan_2 put the outer finger
    # on tart_pan_3's rim, and the pinch slipped (9.5 mm) or closed on the wall askew (20 mm) and
    # the pan was lost drawing it out, onto the floor (scout Z12, take(tart_pan_2) at 203). With
    # less than FRIDGE_TART_GAP outside its right wall and none of the pans left of it still in
    # the way, a tart pan is taken by its left wall
    FRIDGE_TART_GAP = 0.025

    def fridge_tart_side(self, name):
        """The wall (sx) tart pan `name` is pinched by to take it out of the fridge."""
        d = self.d
        x, r = float(d.obj_pos(name)[0]), self.pan_r(name)
        inside = self.env._env._sense_flow()["inside"]
        gaps = {1.0: np.inf, -1.0: np.inf}
        for n in gprep.TART_PANS:
            if n == name or "fridge" not in inside.get(n, set()):
                continue
            q = d.obj_pos(n)
            if abs(float(q[1]) - float(d.obj_pos(name)[1])) > 2 * r or abs(float(q[2]) - float(d.obj_pos(name)[2])) > 0.05:
                continue
            sx = 1.0 if q[0] > x else -1.0
            gaps[sx] = min(gaps[sx], abs(float(q[0]) - x) - r - self.pan_r(n))
        if gaps[1.0] < self.FRIDGE_TART_GAP and gaps[-1.0] > self.SIDE_HAND_X:
            d.say(f"{name}: {1000 * gaps[1.0]:.0f} mm outside its right wall in the fridge; taking it by the left")
            return -1.0
        return 1.0

    def tart_pan_from_fridge(self, name, spot=None):
        """Tart pan `name` drawn out of the fridge by its right wall (the one it went in by), or
        by its left when the next pan stands close to the right (fridge_tart_side), and set down
        on the worktop (the oracle takes them left to right)."""
        b = self.shelf_box()
        sx = self.fridge_tart_side(name)
        self.pan_slide_out(name, sx, b["front"], self.FRIDGE_STANCE_Y, stance_x=self.FRIDGE_PAN_STANCE_X, spot=spot)

    def tart_pan_to_fridge_from_above(self, name, k):
        """(Phase 5, not working: the wrist meets the upper shelf.) Tart pan `name` from the
        worktop to fridge slot k: set down overhanging the front edge, pushed back."""
        d = self.d
        if d.joint(self.FRIDGE_HINGE) < np.deg2rad(70):
            raise Failed("the fridge door is not open wide enough")
        b = self.shelf_box()
        slot = self.fridge_slot(name, k)
        r = gprep.TART_PAN_RADIUS
        edge = np.array([slot[0], b["front"] + self.FRIDGE_OVERHANG * r])
        with self.pan_heading(self.BACK_ROW_HEADING):
            self.tart_pan_up(name)
        with self.alias(tart_pan=name):
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            self.drive(float(np.clip(edge[0] - self.grasp_off[0], *self.FRIDGE_STANCE_X)), self.FRIDGE_STANCE_Y)
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            z = b["floor"] - self.env.objects["tart_pan"].bottom_offset[2] + 0.005
            self.place("tart_pan", [edge[0], edge[1], z], above=0.05, retreat=(0, -0.05, 0.05))
            d.wait(8)
        self.home()
        self.shelf_slide(name, slot)

    def shelf_slide(self, name, xy, tol=0.01):
        """Slide tart pan `name` straight back (push its near wall's outer face) or forward
        (hook its near wall's inner face) on the fridge shelf until its centre's y is xy's."""
        d = self.d
        r = gprep.TART_PAN_RADIUS
        p = d.obj_pos(name)
        dy = float(xy[1] - p[1])
        if abs(dy) < tol:
            return
        b = self.shelf_box()
        self.home()
        self.torso_down()
        self.drive(float(np.clip(p[0], *self.FRIDGE_STANCE_X)), self.FRIDGE_STANCE_Y)
        h = np.array([0.0, 1.0, 0.0])
        R = self.hook_R(np.deg2rad(35))
        d.set_gripper(True, steps=6)
        p = d.obj_pos(name)
        if dy > 0:
            tip = np.array([p[0], p[1] - r - 0.012, b["floor"] + 0.011])
            d.arm_to(tip - h * 0.20 + np.array([0, 0, 0.06]), R, max_steps=130, tol=0.015, quiet=True)
            d.arm_line(tip + np.array([0, -0.02, 0.02]), R, speed=0.01, max_steps=40, tol=0.012, quiet=True)
            d.arm_line(tip, R, speed=0.006, max_steps=30, tol=0.006, quiet=True)
        else:
            tip = np.array([p[0], p[1] - r + 0.014, b["floor"] + 0.010])
            d.arm_to(tip - h * 0.20 + np.array([0, 0, 0.08]), R, max_steps=130, tol=0.015, quiet=True)
            d.arm_line(tip + np.array([0, -0.01, 0.045]), R, speed=0.01, max_steps=40, tol=0.012, quiet=True)
            d.arm_line(tip, R, speed=0.005, max_steps=40, tol=0.006, quiet=True)
        start = d.eef_pos().copy()
        sgn = np.sign(dy)
        for i in range(260):
            left = float(xy[1]) - float(d.obj_pos(name)[1])
            if sgn * left < 0.004:
                break
            gy = d.eef_pos()[1] + sgn * min(0.03, abs(left) + 0.006)
            d.goal_pos = np.array([start[0], gy, start[2]])
            d.goal_R = R
            d.step()
        d.hold_here()
        d.arm_line(d.eef_pos() + np.array([0, -0.02 if dy > 0 else 0.0, 0.04]), R, speed=0.008, max_steps=30, tol=0.02, quiet=True)
        d.arm_line(d.eef_pos() + np.array([0, -0.25, 0.04]), R, speed=0.012, max_steps=60, tol=0.03, quiet=True)
        d.wait(5)
        got = d.obj_pos(name)
        d.say(f"{name}: slid to {np.round(got[:2], 3)} on the fridge shelf (wanted y {xy[1]:.3f})")
        self.home()
        if abs(got[1] - xy[1]) > 0.03 or d.obj_R(name)[2, 2] < 0.9:
            raise Failed(f"the {name} did not slide to y {xy[1]:.3f}: it is at {np.round(got, 3)}")

    def shelf_spot_for(self, name):
        """A free spot on the upper shelf for a whole lemon or strawberry going back: the
        lemons' row (gprep.LEMON_SLOTS), then the front row; (a, b) from the shelf's front left."""
        q0, qx, qy, _ = [np.asarray(q, float) for q in self.env.fridge.get_int_sites(relative=False)[gprep.SHELF][:4]]
        ex = (qx - q0) / np.linalg.norm(qx - q0)
        ey = (qy - q0) / np.linalg.norm(qy - q0)
        cands = list(gprep.LEMON_SLOTS) + [(0.06 + 0.06 * i, 0.07) for i in range(10)]
        others = [self.d.obj_pos(n)[:2] for n in self.env.objects if n != name and abs(self.d.obj_pos(n)[2] - q0[2]) < 0.15]
        for a, b in cands:
            xy = (q0 + a * ex + b * ey)[:2]
            if all(np.linalg.norm(xy - o) > 0.07 for o in others):
                return xy
        raise Failed("no free place on the shelf")

    # ======================================================================== dishwasher batches
    # the whisk's place on the dishwasher rack 4 cm further left than the lemon tart's: at x 2.215
    # its handle lay 5.6 cm from the rack's right side walls, and the open fingers (8 cm) of the
    # grip from above came down on the wall's top 2.5 cm short of the handle; the whisk stayed on
    # the rack, four tries a call (G10, skill 186, put(whisk, drawer); the scout's G1 and H7,
    # with the whisk 2.4 cm further left, took it)
    RACK_SPOT = dict(FullChef.RACK_SPOT, whisk=(FullChef.RACK_SPOT["whisk"][0] - 0.04, FullChef.RACK_SPOT["whisk"][1]))

    # the door has no spring: pushed shut fast, it bounced off its stop to 2.4 deg and then crept
    # open under its own weight, past the 3 deg the sensing calls open in ~1,500 steps and to
    # 34.6 deg (fully open) in ~7,000; the last close (G11, skill 263) was undone before the
    # serving was over, and success stayed False. It is pressed again from the bounce, slowly
    DW_SHUT_DEG = 0.5

    def close_dishwasher(self):
        ok = super().close_dishwasher()
        d = self.d
        for _ in range(3):
            d.wait(12)
            th = d.joint(self.DW_DOOR)
            if th <= np.deg2rad(self.DW_SHUT_DEG):
                break
            d.say(f"dishwasher: the door came back to {np.degrees(th):.2f} deg; pressing it again")
            ok = super().close_dishwasher()
        return ok

    def saucepans_to_rack(self, names):
        """Up to three saucepans onto the pulled-out dishwasher rack (FullChef.to_rack, each
        aliased; its free-spot search places them, handles into the machine)."""
        if len(names) > 3:
            raise Failed("the rack takes three saucepans at a time")
        for n in names:
            self.ensure_rack_out()
            if self.d.joint(self.DW_RACK) < 0.30:
                self.pull_rack()
            with self.alias(saucepan=n):
                self.to_rack("saucepan")

    def rack_pref(self, name):
        """FullChef.rack_pref, except for a saucepan: the next of the phase 2 posed scan's three
        level spots (gprep.RACK_SPOTS, x from the rack's middle), right to left, the first one
        not taken by a saucepan already on the rack (phase 6: the lemon tart's free-spot search
        put the second pan at the rack's left end, where the hand did not get in)."""
        pref = super().rack_pref(name)
        if name != "saucepan" or not hasattr(gprep, "RACK_SPOTS"):
            return pref
        rb = self.rack_box()
        real = self.view.real("saucepan")
        on = [self._raw_pos(s)[0] for s in gprep.SAUCEPANS if s != real and self._raw_on_rack(s)]
        for dx in sorted(gprep.RACK_SPOTS, reverse=True):
            x = rb["wall_x"] + dx
            if all(abs(x - o) > 0.06 for o in on):
                return (x, pref[1])
        return pref

    # The whisk on the rack, taken by its handle from above (FullChef.grab_tool), with the fingers
    # open full width (8 cm): lying 13 deg askew with its handle end at x 2.24, 1 cm from the
    # rack's inner rail (x 2.272), the outer finger came down on the rail and the hand stopped
    # 2.3 cm high; it closed on the handle's edge and the whisk stayed on the rack, on every try
    # (scout Z2 and W1, from the reference trace's state, put(whisk, drawer) at 186). Next to the
    # rail the fingers open only WHISK_RACK_OPEN.
    WHISK_RACK_OPEN = 0.045
    WHISK_RAIL_CLEAR = 0.012  # the open outer finger at least this far from the rail, or narrower

    def whisk_by_rail(self):
        """Would the open fingers of FullChef.grab_tool's whisk pick on the rack come within
        WHISK_RAIL_CLEAR of the rack's side rails?"""
        d = self.d
        if d.obj_pos("whisk")[2] >= 0.9 or not self.on_rack("whisk"):
            return False
        rb = self.rack_box()
        pts = self.object_points("whisk")
        Ro = d.obj_R("whisk")
        e = Ro @ self.whisk_shape()["dir"]
        across = abs(float(e[1])) / max(np.hypot(e[0], e[1]), 1e-6)  # |x| of the fingers' opening axis
        handle = pts[(pts - d.obj_pos("whisk")) @ e < -0.02]  # (e: from the handle to the head)
        if not len(handle):
            return False
        reach = 0.04 * across  # half the full opening, across x
        rail_r, rail_l = rb["right"] - 0.039, rb["left"] + 0.039  # the inner rails (2.272 for right 2.311)
        return bool(float(handle[:, 0].max()) + reach > rail_r - self.WHISK_RAIL_CLEAR
                    or float(handle[:, 0].min()) - reach < rail_l + self.WHISK_RAIL_CLEAR)

    def grab_tool(self, name, attempt=0, whisk_along=None, bowl_turn=0.0, rack_front=False):
        """FullChef.grab_tool; the whisk on the rack next to a side rail with the fingers open
        only WHISK_RACK_OPEN."""
        if name != "whisk" or not self.whisk_by_rail():
            return super().grab_tool(name, attempt=attempt, whisk_along=whisk_along, bowl_turn=bowl_turn,
                                     rack_front=rack_front)
        d = self.d
        if whisk_along is None:
            # and by the point of the handle furthest from the rail, the next one on a second try
            # (grab_tool takes the one nearest the robot: on a whisk lying askew, nearest the rail too)
            Ro = d.obj_R("whisk")
            e = self.whisk_shape()["dir"]
            sc = self.whisk_shape()["scale"]
            end = float(np.min((self.object_points("whisk") - d.obj_pos("whisk")) @ (Ro @ e)))
            spots = [a * sc for a in (-0.11, -0.09, -0.07, -0.05, -0.03)]
            spots = [a for a in spots if a >= end + 0.012] or [end + 0.025]
            rb = self.rack_box()
            right = float(d.obj_pos("whisk")[0]) > 0.5 * (rb["left"] + rb["right"])
            spots = sorted(spots, key=lambda a: float((d.obj_pos("whisk") + Ro @ (e * a))[0]), reverse=not right)
            whisk_along = spots[min(attempt % 2, len(spots) - 1)]
        d.say(f"whisk next to the rack's rail: the fingers open {1000 * self.WHISK_RACK_OPEN:.0f} mm, "
              f"{1000 * whisk_along:.0f} mm along it")
        orig = d.set_gripper

        def narrow(closed, steps=14):
            if closed:
                return orig(closed, steps=steps)
            out = orig(False, steps=steps)
            self.open_fingers_to(self.WHISK_RACK_OPEN, steps=16)
            return out

        d.set_gripper = narrow
        try:
            return super().grab_tool(name, attempt=attempt, whisk_along=whisk_along, bowl_turn=bowl_turn,
                                     rack_front=rack_front)
        finally:
            del d.set_gripper  # (back to the class's)

    def rack_spot(self, name, R=None, skip=(), overhang=False, keep=()):
        """FullChef.rack_spot; a saucepan goes to its RACK_SPOTS x (rack_pref) even when the
        free-spot search, with its footprint margins, would move it along: the scan found the
        three spots level and clear of each other."""
        xy = super().rack_spot(name, R=R, skip=skip, overhang=overhang, keep=keep)
        if name != "saucepan" or not hasattr(gprep, "RACK_SPOTS"):
            return xy
        pref = self.rack_pref(name)
        if xy is None or abs(xy[0] - pref[0]) > 0.02:
            return (float(pref[0]), float(xy[1]) if xy is not None else float(pref[1]))
        return xy

    def on_rack(self, name):
        """FullChef.on_rack, "not in the hand" by contact: the sensed "held" is the hand within
        HAND_AWAY, and after pulling the rack out the hand is that near the rack's right-hand
        saucepan (phase 6: lift_off_rack then said it was not on the rack)."""
        rb = self.rack_box()
        p = self.d.obj_pos(name)
        return bool(rb["left"] - 0.03 < p[0] < rb["right"] + 0.03 and rb["front"] - 0.08 < p[1] < rb["back"] + 0.03
                    and rb["floor"] - 0.03 < p[2] < rb["floor"] + 0.30 and not self.gripping(name))

    def _raw_on_rack(self, name):
        rb = self.rack_box()
        p = self._raw_pos(name)
        return rb["left"] - 0.02 < p[0] < rb["right"] + 0.02 and rb["front"] - 0.05 < p[1] < rb["back"] + 0.02 \
            and rb["floor"] - 0.02 < p[2] < rb["floor"] + 0.15

    # each saucepan's cup centre in the pans' drawer, from the drawer's inside low corner (x, y): two
    # columns, two rows, the cup at the front and the handle towards the back as the pan comes
    # off the rack (FullChef.rack_to_drawer puts every saucepan in the drawer's middle, and four
    # in one row do not fit its 0.38 m). The back row first, so that no pan is lowered past a
    # neighbour's handle; 21 cm between the rows leaves 3 cm from a front handle to a back cup.
    POT_DRAWER_SLOTS = {"saucepan": (0.075, 0.274), "saucepan_1": (0.250, 0.274),
                        "saucepan_2": (0.075, 0.064), "saucepan_3": (0.250, 0.064)}

    def rack_to_drawer(self, name):
        """FullChef.rack_to_drawer, a saucepan_j to its own POT_DRAWER_SLOTS place."""
        real = self.view.real(name)
        if real not in self.POT_DRAWER_SLOTS:
            return super().rack_to_drawer(name)
        d = self.d
        drawer = self.homes()[name]
        self.home()
        self.open_drawer(drawer, pull=0.52)
        self.lift_off_rack(name)
        handle, _ = self.drawer_state(drawer)
        lo, hi, floor, _ = self.drawer_box(drawer)
        sx, sy = self.POT_DRAWER_SLOTS[real]
        cup_target = np.array([lo[0] + sx, lo[1] + sy])
        self.drive(handle[0], handle[1] - 0.20)
        cup_off = self.cup_xy(real) - d.eef_pos()[:2]
        d.arm_to([cup_target[0] - cup_off[0], cup_target[1] - cup_off[1], d.eef_pos()[2]], max_steps=100, tol=0.02, quiet=True)
        d.say(f"{real}: cup over its drawer place {np.round(cup_target, 3)} (now {np.round(self.cup_xy(real), 3)})")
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
        d.say(f"{real} in its drawer at {np.round(d.obj_pos(name), 3)}")
        self.home()
        d.wait(5)
        st = self.env._sense_flow()
        if drawer not in st["inside"][name] or name in st["held"]:
            raise Failed(f"the {real} did not end up in {drawer} (it is at {np.round(d.obj_pos(name), 3)})")
        self.close_drawer(drawer)

    def saucepan_off_rack(self, name, spot=None):
        """Saucepan `name` off the pulled-out rack onto the worktop."""
        d = self.d
        with self.alias(saucepan=name):
            self.lift_off_rack("saucepan")
            self.carry(fwd=0.40)
        if spot is None:
            spot = self.cup_xy_of_origin(name, self.counter_spot(name, R=d.obj_R(name), prefer=(3.70, -0.50)))
        self.saucepan_down(name, spot, self.COUNTER_Z, above=0.12)
        self.home()

    # ======================================================================== sizes, doses, halves, stirring, tips
    @contextmanager
    def sizes_of(self, **pieces):
        """Run lemon-tart code that reads lemon_tart_prep's LEMON / BUTTER / HALF_CENTRE with
        the sizes of guest pieces: sizes_of(butter="butter_2") or sizes_of(butter="strawberry_3")
        (the lemon tart's butter code handles any brick-like half). Patches the module global
        of lemon_tart_full and lemon_tart_mix for the duration; their files are untouched."""
        from owb.scripts import lemon_tart_full as ltf, lemon_tart_mix as ltm
        real = ltf.prep
        half = dict(real.HALF_CENTRE)
        over = {}
        for as_name, piece in pieces.items():
            kind = gprep.kind_of(piece)
            semi = {"butter": gprep.BUTTER, "lemon": gprep.LEMON, "strawberry": gprep.STRAWBERRY}[kind]
            over[as_name.upper()] = tuple(semi)
            half[as_name] = np.asarray(gprep.CUT_SPEC[kind]["centre"], float)
        over["HALF_CENTRE"] = half
        view = _Sizes(real, **over)
        ltf.prep, ltm.prep = view, view
        try:
            yield
        finally:
            ltf.prep, ltm.prep = real, real

    def share_kept(self, name):
        """FullChef reads a share; the guest sensing keeps a count of grains still in the container."""
        kept = self.env._env._sense_flow()["grains"][name]["kept"]
        return float(kept) / float(gprep.GRAINS[name]["count"])

    def grains_in(self, name, vessel):
        pts = self.env._env.prep.grain_positions()[name]
        return int(self.env._env._in_vessel(pts, vessel).sum())

    def doses_left(self, name):
        """Doses of `name` still to pour, this one included: a crust to make takes flour and
        sugar, a saucepan with too little of it (under DOSE_MIN) egg and sugar."""
        env = self.env._env
        left = 0
        if name in ("flour", "sugar"):
            made = getattr(getattr(env, "mixer", None), "made", {}) or {}
            left += len(gprep.TART_PANS) - sum(1 for v in made.values() if v.get("kind") == "crust")
        if name in ("egg", "sugar"):
            contents = env._sense_flow()["contents"]
            filled = getattr(getattr(env, "mixer", None), "made", {}) or {}
            done = {v.get("vessel") for v in filled.values() if v.get("kind") != "crust"}
            left += sum(1 for sp in gprep.SAUCEPANS
                        if sp not in done and contents.get(sp, {}).get(name, 0) < gprep.DOSE_MIN)
        return max(left, 1)

    def dose_for(self, name):
        """gprep.DOSE grains, or fewer (not under DOSE_MIN) when what is left in the container
        would not give every dose still to pour that much. The crusts' pours ran over (sugar 22,
        19, 18 and 13 grains for a dose of 12), the first three fillings took 13 each, and the
        fourth filling found the sugar empty (seed-1 segment G5, skill 148: 0 grains)."""
        kept = int(self.env._env._sense_flow()["grains"][name]["kept"])
        left = self.doses_left(name)
        if kept >= (gprep.DOSE + 2) * left:
            return gprep.DOSE
        dose = max(gprep.DOSE_MIN, min(gprep.DOSE, kept // left - 2))
        self.d.say(f"{name}: {kept} grains left for {left} doses; pouring {dose}")
        return dose

    def pour_dose(self, name, vessel, back=None):
        """One dose (gprep.DOSE grains) of flour, sugar or egg from its container into `vessel`
        (the bowl or a saucepan), the container set back down at `back` (where it stood).
        FullChef.pour_part does the pour; at least DOSE_MIN grains must land."""
        before = self.grains_in(name, vessel)
        back = tuple(self.d.obj_pos(name)[:2]) if back is None else back
        share = self.dose_for(name) / float(gprep.GRAINS[name]["count"])
        try:
            self.pour_part(name, vessel, share, back)
        except Failed as e:
            if "went into" not in str(e):
                raise
        self.home()
        got = self.grains_in(name, vessel) - before
        self.d.say(f"{name}: {got} grains went into the {vessel}")
        if got < gprep.DOSE_MIN:
            raise Failed(f"only {got} grains of the {name} went into the {vessel}")
        return got

    # Back into the fridge, on the upper shelf's back row, at the home of the lemon that was
    # taken (lemon_1 and lemon_2 stay at the other two): FullChef.half_into's fridge slot
    # (4.56, -0.57) lies where the guest saucepans' front row goes (slot 2), and the lemon
    # tart's egg slot (4.74, -0.50) on lemon_2. The egg goes to the right of the half, behind
    # the tart pans' slots 1-2: at x 4.345 the hand (20 cm across, finger axis along x) met the
    # fridge's left wall (inside from x 4.27, front y -0.75) with the egg 4 cm short of the
    # shelf, and let go there: the egg fell onto the freezer door's handle and the fridge would
    # not shut (scout F1, F8, F9). At x 4.62 the hand is clear of the wall and, 4 cm, of the half.
    HALF_FRIDGE_SLOT = (4.455, -0.50)
    EGG_FRIDGE_SLOT = (4.62, -0.50)

    @contextmanager
    def _half_fridge_slot(self):
        """FullChef.half_into builds its fridge slot from the literal (4.56, -0.57): while it
        runs, lemon_tart_full's numpy hands back HALF_FRIDGE_SLOT for that one array."""
        from owb.scripts import lemon_tart_full as ltf

        real, slot = ltf.np, self.HALF_FRIDGE_SLOT

        class _Np:
            def __getattr__(self, key):
                return getattr(real, key)

            @staticmethod
            def array(obj, *a, **k):
                if isinstance(obj, list) and len(obj) == 3 and obj[0] == 4.56 and obj[1] == -0.57:
                    obj = [slot[0], slot[1], obj[2]]
                return real.array(obj, *a, **k)

        ltf.np = _Np()
        try:
            yield
        finally:
            ltf.np = real

    def half_to(self, piece, which, vessel, aside=(0.0, 0.0)):
        """Half `which` (0: the piece's own body, 1: its half B) of a cut butter, lemon or
        strawberry into `vessel` (bowl, saucepan_j, or the fridge for a lemon half):
        FullChef.half_into with the piece aliased as the lemon tart's butter or lemon and the
        guest sizes in."""
        kind = gprep.kind_of(piece)
        as_name = "lemon" if kind == "lemon" else "butter"
        return self._half_to(piece, which, vessel, aside, kind, as_name)

    # FullChef.half_into takes a butter half only if the fingers close to more than its width
    # (2 x prep.BUTTER[0], 16 mm) less 8 mm; on the guest butter half they close to 7 mm every
    # time (phase 6 trace: ten tries, all refused as askew), as the whole guest butter closes to
    # 9-10 mm (GRIP_NARROWER). The check is given a 13 mm width for the halves: 5 mm and up.
    # A strawberry half (aliased as the butter, 30 mm across) closed to 9-10 mm in the top grasp,
    # twelve times in a row (seed-1 segment G3, add(strawberry_1:0, saucepan_1)), and was let go
    # as askew every time: the check is given a 15 mm width for it (7 mm and up).
    HALF_GRIP_SEMI_X = {"butter": 0.0065, "strawberry": 0.0075}

    @contextmanager
    def _half_grip_width(self, kind):
        from owb.scripts import lemon_tart_full as ltf

        view = ltf.prep
        over = getattr(view, "_over", None)
        if kind not in self.HALF_GRIP_SEMI_X or over is None or "BUTTER" not in over:
            yield
            return
        saved = over["BUTTER"]
        over["BUTTER"] = (self.HALF_GRIP_SEMI_X[kind],) + tuple(saved[1:])
        try:
            yield
        finally:
            over["BUTTER"] = saved

    def _half_to(self, piece, which, vessel, aside, kind, as_name):
        if vessel == "fridge":
            with self.alias(**{as_name: piece}), self.sizes_of(**{as_name: piece}), self._half_fridge_slot():
                return self.half_into(as_name, which, "fridge", aside=aside)
        with self.alias(**{as_name: piece}), self.sizes_of(**{as_name: piece}), self._half_grip_width(kind):
            v = vessel
            if v in gprep.SAUCEPANS and v != "saucepan":
                with self._alias_more(saucepan=v):
                    return self.half_into(as_name, which, "saucepan", aside=aside)
            return self.half_into(as_name, which, v, aside=aside)

    @contextmanager
    def _alias_more(self, **pairs):
        """Add pairs to the alias in force (names that do not clash)."""
        view = self.view
        saved = dict(view._alias)
        m = dict(saved)
        for as_name, real in pairs.items():
            if real != as_name:
                m[as_name], m[real] = real, as_name
        object.__setattr__(view, "_alias", m)
        self._forget(m)
        try:
            yield
        finally:
            object.__setattr__(view, "_alias", saved)
            self._forget(m)

    # The guest stirs eight times, and the whisk is laid down where it lay each time. After a
    # stir whose wrist was unwound while levelling (FullChef.whisk_out_and_down), it lay turned
    # 167 deg, head towards the robot and 42 deg off; the next stir could not stand it up (rot
    # error 0.35), and it was let go over the drawer fronts (phase 6 dev D8, the third crust).
    # Turning it back where it lies put it at the worktop's back edge, out of the next pick's
    # reach. So it is turned back in the air before it is laid down: held level at the height
    # FullChef.stir turns it at when it takes it, about the hand's axis, to the heading it had
    # before the first stir.
    WHISK_YAW_TOL = np.deg2rad(20.0)
    WHISK_TURN_STEP = np.deg2rad(30.0)  # (FullChef.stir's half turn: 6 x 30 deg)

    def whisk_yaw(self):
        h = self.whisk_head()
        return float(np.arctan2(h[1], h[0]))

    def lay_whisk(self, pos, above=0.12, tol=0.03, tries=3):
        d = self.d
        yaw0 = self.__dict__.get("whisk_yaw0")
        if yaw0 is not None and self.held("whisk", 0.12):
            dyaw = float((yaw0 - self.whisk_yaw() + np.pi) % (2 * np.pi) - np.pi)
            if abs(dyaw) > self.WHISK_YAW_TOL:
                d.say(f"whisk held {np.degrees(-dyaw):.0f} deg off its first heading; turning it back before laying it down")
                e = d.eef_pos()
                d.arm_line([e[0], e[1], 1.16], self.grasp_R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
                R0, p0 = d.goal_R.copy(), d.eef_pos().copy()
                n = int(np.ceil(abs(dyaw) / self.WHISK_TURN_STEP))
                for k in range(1, n + 1):
                    d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], dyaw * k / n) @ R0, max_steps=40, tol=0.03, rot_tol=0.08,
                             quiet=True)
                self.grasp_R = d.goal_R.copy()
                d.say(f"whisk now at {np.degrees(self.whisk_yaw()):.0f} deg (first {np.degrees(yaw0):.0f})")
        return super().lay_whisk(pos, above=above, tol=tol, tries=tries)

    def stir_in(self, vessel, rest=None):
        """FullChef.stir in the bowl or saucepan_j; the whisk is laid down at `rest`."""
        if self.__dict__.get("whisk_yaw0") is None:
            self.whisk_yaw0 = self.whisk_yaw()
        rest = tuple(self.d.obj_pos("whisk")[:2]) if rest is None else rest
        if vessel in gprep.SAUCEPANS and vessel != "saucepan":
            with self.alias(saucepan=vessel):
                return self.stir("saucepan", rest)
        return self.stir(vessel, rest)

    def lump_of(self, vessel):
        st = self.env._env._sense_flow()
        here = [l for l, w in st["lumps"].items() if w == vessel]
        return here[0] if here else None

    def tip_into(self, vessel, pan, back=(0.0, 0.0)):
        """Tip the bowl's dough into tart pan `pan` (FullChef.tip_onto, names aliased), or
        saucepan_j's filling (tip_by_handle: the lemon tart's wall pinch puts the hand over
        the guest saucepan's small cup, and the lump falls onto the palm)."""
        lump = self.lump_of(vessel)
        if lump is None:
            raise Failed(f"there is nothing to tip out of the {vessel}")
        if vessel != "bowl":
            # one pair at a time on worktop zone 3: the tart pan to TIP_PAN_SPOT, the saucepan
            # beside it (tip_stage); after the tip the filled pan goes back to its own spot and
            # the empty saucepan onto the stove, so the next pair finds the places free
            staged = self.stage_pan_at(pan, self.TIP_PAN_SPOT)
            pitches = (self.TIP_WALL_PITCH,) + tuple(p for p in self.TIP_WALL_PITCH_AGAIN if p != self.TIP_WALL_PITCH)
            # (pitch, how far the wrist turns): the last try turns it upside down (TIP_POT_MAX_DEG)
            tries = [(p, None) for p in pitches] + [(self.TIP_WALL_PITCH, self.TIP_POT_MAX_DEG)]
            for n, (pitch, max_deg) in enumerate(tries):
                try:
                    upright = self.tip_by_wall(vessel, pan, lump, pitch=pitch, max_deg=max_deg)
                    break
                except Failed:
                    # the filling still in the saucepan, set back upright where it stood: tipped
                    # again with the hand pitched otherwise (the turn that frees the lump from
                    # the palm depends on the pitch)
                    if n + 1 == len(tries) or self.env._env._sense_flow()["lumps"].get(lump) != vessel \
                            or self.d.obj_R(vessel)[2, 2] < 0.97:
                        raise
                    self.d.say(f"{lump} stayed in the {vessel} at {pitch:.0f} deg; again at {tries[n + 1][0]:.0f}"
                               + (f", turned to {tries[n + 1][1]:.0f} deg" if tries[n + 1][1] else ""))
            if staged is not None:
                self.move_tart_pan(pan, self.counter_spot(pan))
            k = self.free_stove_slot()
            if k is not None:
                self.saucepan_to_stove(vessel, k)
            return upright
        staged = self.stage_pan_for_tip(pan)
        bodies = self.view._bodies
        saved_b, saved_t = dict(bodies), dict(self.TIP_LUMP)
        bodies.update({"dough": lump, "curd": lump})
        self.TIP_LUMP = {"bowl": lump, "saucepan": lump}
        try:
            with self.alias(tart_pan=pan):
                upright = self.tip_onto("bowl", "tart_pan", back=back)
        finally:
            bodies.clear()
            bodies.update(saved_b)
            self.TIP_LUMP = saved_t
        self.home()
        where = self.env._env._sense_flow()["lumps"].get(lump)
        self.d.say(f"{lump} is now in {where}; the {vessel} upright: {upright}")
        if where != pan:
            raise Failed(f"the {lump} did not land in the {pan} (it is in {where})")
        if staged is not None:
            # back to the left worktop, out of zone 3 (the next pan is staged there)
            self.move_tart_pan(pan, self.counter_spot(pan, prefer=tuple(staged)))
        return upright

    MOVE_FULL_SIDE = True  # a pan with a lump in it is moved by a pitched side pinch

    def move_tart_pan(self, name, spot):
        """Tart pan `name` (empty or with its crust) from the worktop to `spot` (x, y) on it."""
        d = self.d
        d.say(f"{name}: moved from {np.round(d.obj_pos(name)[:2], 3)} to {np.round(spot, 3)}")
        if self.MOVE_FULL_SIDE and self.lump_of(name) is not None:
            return self.move_full_pan(name, spot)
        self.tart_pan_up(name)
        with self.alias(tart_pan=name):
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            self.drive(self.stand_x(spot[0] - self.grasp_off[0]), self.STANCE_Y)
            self.grasp_off = d.obj_pos("tart_pan") - d.eef_pos()
            z = self.COUNTER_Z - self.env.objects["tart_pan"].bottom_offset[2] + 0.005
            self.place("tart_pan", [spot[0], spot[1], z], above=0.10, retreat=(0, -0.03, 0.12))
            d.wait(8)
        self.home()
        if name not in self.env._env._sense_flow()["on_counter"]:
            raise Failed(f"the {name} is not on the counter: {np.round(d.obj_pos(name), 3)}")

    def move_full_pan(self, name, spot):
        """A tart pan with its crust (or tart) to `spot` on the worktop, pinched by a side wall
        with the hand pitched in from the robot's side (side_pick, as for the oven's back row),
        and carried at HOLD_VMAX. From above, the near-wall pinch's inner finger landed on the
        crust and the pan did not come up; the side-wall fallback from above then lost it on
        the way up or on the drive to the left worktop (phase 6 trace D1, D3)."""
        d = self.d
        obj = self.env.objects[name]
        sides = [sx for sx in (1.0, -1.0) if self.side_free(name, sx)] or [1.0, -1.0]
        last = None
        for sx in sides:
            try:
                R = self.pan_side_up(name, sx)
                break
            except Failed as e:
                last = e
                self.d.set_gripper(False, steps=6)
                self.home()
        else:
            raise last
        off = d.obj_pos(name) - d.eef_pos()
        self.drive_gently(self.stand_x(spot[0] - off[0]), self.STANCE_Y)
        if not self.held(name, 0.12):
            raise Failed(f"lost the {name} on the way to {np.round(spot, 3)}")
        off = d.obj_pos(name) - d.eef_pos()
        z = self.COUNTER_Z - obj.bottom_offset[2] + 0.005
        tgt = np.array([spot[0], spot[1], z]) - off
        d.arm_to(tgt + np.array([0, 0, 0.08]), R, max_steps=150, tol=0.015, quiet=True)
        d.arm_line(tgt + np.array([0, 0, 0.004]), R, speed=0.006, max_steps=40, tol=0.006, quiet=True)
        self.open_fingers_to(self.SIDE_OPEN, steps=12)
        d.wait(4)
        d.arm_line(d.eef_pos() - R[:, 2] * 0.08, R, speed=0.01, max_steps=40, tol=0.02, quiet=True)
        d.set_gripper(False, steps=4)
        d.say(f"placed {name} at {np.round(d.obj_pos(name), 3)} (side pinch)")
        self.home()
        if name not in self.env._env._sense_flow()["on_counter"]:
            raise Failed(f"the {name} is not on the counter: {np.round(d.obj_pos(name), 3)}")

    TIP_PAN_SPOT = (3.84, -0.47)  # the lemon tart's tart-pan spot: the saucepan's tip is staged beside it

    def stage_pan_at(self, pan, spot):
        """Tart pan `pan` to the free spot nearest `spot` on the worktop, unless it is within
        5 cm of it already; returns where it stood, or None."""
        p = np.asarray(self.d.obj_pos(pan)[:2], float)
        if np.linalg.norm(p - np.asarray(spot)) < 0.05:
            return None
        self.move_tart_pan(pan, self.counter_spot(pan, prefer=tuple(spot)))
        return p

    def stage_pan_for_tip(self, pan):
        """The tart pan beside the bowl (TIP_STAGE_DX to its right) for the crust tip, when it
        stands further than TIP_NEAR from it (the pans wait on the left worktop: FullChef's tip
        carries the bowl to a far pan, and a far tip lost the lump; phase 6 log). Returns where
        the pan stood, or None when it was tipped onto where it stands."""
        d = self.d
        b = np.asarray(d.obj_pos("bowl")[:2], float)
        p = np.asarray(d.obj_pos(pan)[:2], float)
        if np.linalg.norm(p - b) < self.TIP_NEAR:
            return None
        for dx, dy in ((self.TIP_STAGE_DX, -0.02), (self.TIP_STAGE_DX, 0.06), (self.TIP_STAGE_DX + 0.05, -0.02)):
            want = b + np.array([dx, dy])
            try:
                spot = self.counter_spot(pan, prefer=tuple(want))
            except Failed:
                continue
            if np.linalg.norm(np.asarray(spot) - b) < self.TIP_NEAR - 0.02:
                self.move_tart_pan(pan, spot)
                return p
        d.say(f"{pan}: no room beside the bowl; the bowl is carried to it")
        return None

    TIP_FROM = (-0.22, -0.03)  # the saucepan's origin from the tart pan's centre when tipping

    def tip_stage(self, saucepan, pan):
        """Stand the saucepan at TIP_FROM from the tart pan (or mirrored, on its right) first:
        tipped from there the filling landed in the pan 3 of 3 times; carried from the stove
        top, 54 cm away, it fell 8 cm off the pan's middle (phase 6 log)."""
        d = self.d
        p = d.obj_pos(pan)[:2]
        o = d.obj_pos(saucepan)[:2]
        wants = [p + np.array([sx * -self.TIP_FROM[0], self.TIP_FROM[1]]) for sx in (-1.0, 1.0)]
        if any(np.linalg.norm(o - w) < 0.04 for w in wants):
            return
        for w in wants:
            try:
                spot = self.counter_spot(saucepan, R=d.obj_R(saucepan), prefer=tuple(w))
            except Failed:
                continue
            if np.linalg.norm(np.asarray(spot) - w) < 0.05:
                d.say(f"{saucepan}: moved beside the {pan} to tip it ({np.round(spot, 3)})")
                self.saucepan_to_counter(saucepan, self.cup_xy_of_origin(saucepan, spot))
                return
        d.say(f"{saucepan}: no room beside the {pan}; tipped from where it stands")

    TIP_WALL_PITCH = 35.0  # deg below horizontal for the saucepan's wall pinch (90 in the lemon tart)
    # The last try of a saucepan's filling tip turns the wrist up to this (the lemon tart's
    # TIP_MAX_DEG, 150, otherwise). At 150 deg the filling can stay in the upturned saucepan
    # through the four shakes and be set back down in it (scout N1 at 209: 4 of 4 tries; L3 at
    # 206: 2 of 3); turned on to 175 deg (upside down) it came out on the shakes in 19 of 23 tips
    # (scout TA, TJ1-3, DTM, Z7, RF1, MT1-3). But when it does not, it falls out as the pan is
    # turned back upright and is lost beside the tart pan (MT1, MT2, MT3, and TB: out at 160 deg
    # and onto the rim), while at 150 it stays in the saucepan for the next try. So 175 only
    # after the pitches of TIP_WALL_PITCH_AGAIN
    TIP_POT_MAX_DEG = 175
    # when the filling stays in (wedged between the cup's mouth and the palm: the scout's N1 state
    # before tip(saucepan_3, tart_pan_3), 35 and 38 deg left it in, 32 tipped it into the pan; 30,
    # 25 and 20 did not turn the pan or lost the pick), the tip is done again at these
    TIP_WALL_PITCH_AGAIN = (32.0, 38.0, 33.0)

    def tip_by_wall(self, saucepan, pan, lump, pitch=None, max_deg=None):
        """FullChef.tip_onto on saucepan_j, its cup's wall pinched with the hand pitched
        TIP_WALL_PITCH down instead of straight down: from above, the hand lies over the small
        cup's mouth and the filling falls onto the palm (phase 5); pitched, the palm is out of
        the way. Measured on seed 1 (posed): 35 degrees 3/3 into the pan; 40 and 45 leave the lump
        in the saucepan; 50 and more lose it (phase 6 log)."""
        self.tip_stage(saucepan, pan)
        bodies = self.view._bodies
        saved_b, saved_t = dict(bodies), dict(self.TIP_LUMP)
        bodies.update({"dough": lump, "curd": lump})
        self.TIP_LUMP = {"bowl": lump, "saucepan": lump}
        orig = Chef.pick
        pitch = self.TIP_WALL_PITCH if pitch is None else pitch

        def pick(chef, name, pitch_deg=30.0, heading=(0.0, 1.0), **kw):
            if pitch_deg == 90 and name == "saucepan":
                pitch_deg = pitch
            return orig(chef, name, pitch_deg=pitch_deg, heading=heading, **kw)

        Chef.pick = pick
        if max_deg:
            self.TIP_MAX_DEG = max_deg
        try:
            with self.alias(saucepan=saucepan, tart_pan=pan):
                upright = self.tip_onto("saucepan", "tart_pan")
        finally:
            Chef.pick = orig
            self.__dict__.pop("TIP_MAX_DEG", None)  # (back to the class's)
            bodies.clear()
            bodies.update(saved_b)
            self.TIP_LUMP = saved_t
        self.home()
        where = self.env._env._sense_flow()["lumps"].get(lump)
        self.d.say(f"{lump} is now in {where}; the {saucepan} upright: {upright}")
        if where != pan:
            raise Failed(f"the {lump} did not land in the {pan} (it is in {where})")
        return upright

    TIP_HANDLE_PITCH = 30.0  # the handle taken from its end, the hand pitched down this much
    TIP_HANDLE_ABOVE = 0.06  # the cup's bottom this far over the tart pan's rim
    TIP_HANDLE_OFF = 0.035  # the cup's centre this far short of the pan's middle (the lump leaves over the lip)
    TIP_HANDLE_MAX_DEG = 160

    def handle_grip_local(self, saucepan, along=0.6):
        """A point on top of the saucepan's handle, `along` of the way from the cup's rim to
        its end, a centimetre under its top, in the pan's frame (from its collision mesh)."""
        d = self.d
        geo = self.env._env.vessel_geometry(saucepan)
        c = np.asarray(geo["centre"], float)
        r = self.cup_radius(saucepan) if hasattr(self, "cup_radius") else float(geo["radius"])
        loc = (self.object_points(saucepan) - d.obj_pos(saucepan)) @ d.obj_R(saucepan)
        hp = loc[loc[:, 1] < c[1] - r - 0.005]
        if not len(hp):
            raise Failed(f"no handle found on the {saucepan}")
        y0, y1 = c[1] - r, float(hp[:, 1].min())
        y = y0 + along * (y1 - y0)
        near = hp[np.abs(hp[:, 1] - y) < 0.012]
        if not len(near):
            near = hp
        return np.array([float(np.median(near[:, 0])), y, float(near[:, 2].max()) - 0.008])

    def tip_by_handle(self, saucepan, pan, lump):
        """Saucepan `saucepan` taken by the end of its handle (along the handle, pitched
        down), carried over tart pan `pan` and rolled about the hand's axis, which runs along
        the handle, until `lump` is out; rolled back and set down where it stood."""
        d = self.d
        env = self.env._env
        self.home()
        self.lower_torso()
        start = d.obj_pos(saucepan).copy()
        Rp = d.obj_R(saucepan)
        handle = -Rp[:2, 1] / np.linalg.norm(Rp[:2, 1])  # from the cup towards the handle's end
        local = self.handle_grip_local(saucepan)
        grip = start + Rp @ local
        heading = -handle  # come in along the handle, towards the cup
        self.drive(grip[0] - heading[0] * 0.45 if abs(heading[0]) > 0.7 else grip[0],
                   self.STANCE_Y if heading[1] > 0.7 else grip[1] - 0.45)
        Chef.pick(self, saucepan, pitch_deg=self.TIP_HANDLE_PITCH, heading=(float(heading[0]), float(heading[1])),
                  offset=tuple(Rp @ local), lift=0.04, back=0.12, hold_tol=0.30)
        R0 = self.grasp_R
        d.arm_line(d.eef_pos() + np.array([0, 0, 0.12]), R0, speed=0.010, max_steps=60, tol=0.02, quiet=True)
        approach = R0[:, 2]
        geo = env.vessel_geometry(saucepan)

        def cup_after(roll):
            """The cup centre's offset from the hand, and the pan's up axis, rolled by `roll`."""
            Rk = axis_rot(approach, roll)
            pos, rot, r, bottom, rim = env._vessel_frame(saucepan)
            return Rk @ (pos - d.eef_pos()), Rk @ rot[:, 2]

        # the roll that turns the mouth towards the side the pan is on
        tgt = d.obj_pos(pan)
        _, up_p = cup_after(np.deg2rad(120))
        _, up_m = cup_after(np.deg2rad(-120))
        side = 1.0 if up_p[:2] @ (tgt[:2] - start[:2]) >= up_m[:2] @ (tgt[:2] - start[:2]) else -1.0
        _, up = cup_after(side * np.deg2rad(120))
        mouth = up[:2] / max(np.linalg.norm(up[:2]), 1e-6)
        pos, rot, r, bottom, rim = env._vessel_frame(saucepan)
        cup_off = pos - d.eef_pos()
        rim_top = float(np.max(self.object_points(pan)[:, 2]))
        cup_xy = tgt[:2] - mouth * self.TIP_HANDLE_OFF
        hand = np.array([cup_xy[0] - cup_off[0], cup_xy[1] - cup_off[1],
                         rim_top + self.TIP_HANDLE_ABOVE - (bottom + cup_off[2])])
        self.carry(fwd=0.42)
        self.drive_holding(self.stand_x(hand[0]), self.STANCE_Y)
        if not self.held(saucepan, 0.30):
            raise Failed(f"dropped the {saucepan} on the way to the {pan}")
        d.arm_to(hand + np.array([0, 0, 0.06]), R0, max_steps=150, tol=0.015, quiet=True)
        d.arm_line(hand, R0, speed=0.008, max_steps=60, tol=0.012, quiet=True)
        k, out_at = 0, None
        while k < self.TIP_HANDLE_MAX_DEG // 5:
            k += 1
            d.arm_to(hand, axis_rot(approach, side * np.deg2rad(5.0 * k)) @ R0, max_steps=12, tol=0.02, rot_tol=0.06, quiet=True)
            if out_at is None and not self.lump_in(lump, saucepan):
                out_at = k
            if out_at is not None and k >= out_at + 2:
                break
        d.wait(15)
        st = env._sense_flow()
        d.say(f"{saucepan} rolled {5 * k} deg over the {pan}: {lump} out at {None if out_at is None else 5 * out_at} deg, now in {st['lumps'].get(lump)}")
        for j in range(k - 1, -1, -1):
            d.arm_to(hand + np.array([0, 0, 0.02]), axis_rot(approach, side * np.deg2rad(5.0 * j)) @ R0, max_steps=10, tol=0.02, rot_tol=0.06, quiet=True)
        # back where it stood
        self.carry(fwd=0.42)
        self.grasp_off = d.obj_pos(saucepan) - d.eef_pos()
        self.grasp_R = R0
        self.drive_holding(self.stand_x(start[0] - self.grasp_off[0]), self.STANCE_Y)
        self.grasp_off = d.obj_pos(saucepan) - d.eef_pos()
        self.place(saucepan, start + np.array([0, 0, 0.006]), R=R0, above=0.10, retreat=(0, -0.06, 0.08))
        d.wait(10)
        self.home()
        where = env._sense_flow()["lumps"].get(lump)
        upright = d.obj_R(saucepan)[2, 2] > 0.95
        d.say(f"{lump} is now in {where}; the {saucepan} upright: {upright}")
        if where != pan:
            raise Failed(f"the {lump} did not land in the {pan} (it is in {where})")
        return upright

    # ======================================================================== the knife
    # FullChef.KNIFE_REST is (3.60, -0.62), in front of the bowl's spot: the open hand coming
    # down on the knife there (its fingers span 20 cm front to back) pushed the bowl 6 cm back,
    # out of the whisk's reach (phase 6 trace). Here the hand comes down right of the bowl.
    KNIFE_SPOT = (3.76, -0.62)  # the blade then reaches x 3.94, short of the butters (x 3.96 on)
    KNIFE_HAND_HALF = (0.05, 0.11)  # the open hand over the knife's grip, half-sizes in x and y

    def knife_up(self):
        """Skills.do_cut's knife pick: from the counter, the blade turned to point along +x."""
        d = self.d
        self.home()
        self.lower_torso()
        p = d.obj_pos("knife")
        d.base_goto([p[0] + 0.30, self.STANCE_Y], np.pi / 2)
        self.pick("knife", pitch_deg=90, heading=tuple(self.knife_dir()), lift=0.12, back=0.10)
        d.arm_line([d.eef_pos()[0], d.eef_pos()[1], 1.12], speed=0.015, max_steps=40, tol=0.02, quiet=True)
        v = self.knife_dir()
        turn = -float(np.arctan2(v[1], v[0]))
        if abs(turn) > 0.2:
            p0, R0 = d.eef_pos().copy(), d.goal_R.copy()
            n = int(abs(turn) / 0.25) + 1
            for k in range(1, n + 1):
                d.arm_to(p0, axis_rot([0.0, 0.0, 1.0], turn * k / n) @ R0, max_steps=40, tol=0.03, rot_tol=0.08, quiet=True)
        self.carry(fwd=0.40)

    def knife_down(self, spot=None):
        d = self.d
        spot = self.KNIFE_SPOT if spot is None else spot
        self.grasp_off = d.obj_pos("knife") - d.eef_pos()
        self.drive(spot[0], self.STANCE_Y)
        z = self.COUNTER_Z - self.env.objects["knife"].bottom_offset[2] + 0.003
        self.place("knife", [spot[0], spot[1], z], R=d.goal_R, retreat=(0, 0, 0.12))
        self.home()

    BLADE_CLEAR = 0.014  # nothing within this of the cutting edge's line, below BLADE_ABOVE over the floor
    BLADE_ABOVE = 0.06

    def blade_hits(self, name, along, em):
        """How many points of what stands around `name` lie under the knife (blade and handle)
        when point `em` of the edge (knife frame) is on the seam, the blade along `along`
        (MixChef.cut)."""
        d = self.d
        pos = d.obj_pos(name)
        floor = pos[2] - 0.5 * self.env.objects[name].size[2]
        pts = self.obstacle_points(skip=(name, "knife"), near=pos)
        if not len(pts):
            return 0
        # the whole knife, handle too (its lengthwise extent in the knife frame, y)
        kp = (self.box_points("knife") - d.obj_pos("knife")) @ d.obj_R("knife")
        s0, s1 = float(kp[:, 1].min() - em[1]), float(kp[:, 1].max() - em[1])
        a = np.asarray(along[:2], float) / np.linalg.norm(along[:2])
        rel = pts[:, :2] - pos[:2]
        s = rel @ a
        lat = np.abs(rel @ np.array([-a[1], a[0]]))
        under = (s > s0 - 0.01) & (s < s1 + 0.01) & (lat < self.BLADE_CLEAR) & (pts[:, 2] < floor + self.BLADE_ABOVE)
        return int(under.sum())

    def cut_edge_point(self, name, along, hand_for):
        """MixChef.cut_edge_point, and the blade itself clear: the edge point is moved along
        the edge until nothing stands under the blade. Butter_2's cut failed four times with
        the blade resting on the lemon 15 cm beside it (spec, Phase 6 log)."""
        from owb.tasks import lemon_tart_prep as prep

        em = super().cut_edge_point(name, along, hand_for)
        if not self.blade_hits(name, along, em):
            return em
        heel, tip = np.asarray(prep.EDGE[0], float), np.asarray(prep.EDGE[1], float)
        for t in sorted(self.EDGE_TRIES, key=lambda t: abs(t - 0.5)) + [0.15, 0.85, 0.1, 0.9]:
            cand = heel + t * (tip - heel)
            if not self.blade_hits(name, along, cand):
                self.d.say(f"{name}: cutting with the edge at {t:.2f} from the heel, so that nothing is under the blade")
                return cand
        return em

    def knife_hits(self, name, knife_pos, Rk):
        """0: the lemon tart's turn of the blade off the seam (MixChef.cut, lt-align 58062b9) is
        off here. The guest's own cut_edge_point already keeps the blade clear, and the guest
        reference trace was recorded without the turn, so its skills stay as they were."""
        return 0.0

    def cut_piece(self, name, knife_back=True):
        """Cut strawberry_k, lemon_k or butter_k lying on the counter in two (MixChef.cut with
        the guest sizes), the knife taken from the counter and laid back down after."""
        kind = gprep.kind_of(name)
        if kind not in ("strawberry", "lemon", "butter"):
            raise Failed(f"a {kind} is not cut")
        if not self.held("knife", 0.06):
            self.knife_up()
        try:
            self.cut(name)
        finally:
            if knife_back:
                self.knife_down()
        if not self.env.prep.cut[name]:
            raise Failed(f"the {name} is not cut")


# ---------------------------------------------------------------------------- posed states for the checks
class Poser:
    """Writes a starting state into the simulator for a check (development only)."""

    def __init__(self, env):
        self.env = env
        self.kit = env.prep
        self.sim = env.sim

    def forward(self):
        self.sim.forward()
        self.env._flow_state_at = None

    def saucepan(self, name, cup_xy, floor_z, handle=(0.0, -1.0)):
        from owb.scripts import guest_dessert_posed as posed
        floor = floor_z
        p = posed.put_saucepan(self.env, name, cup_xy, handle, floor)
        return p

    def tart_pan(self, name, xy, floor_z):
        from owb.scripts import guest_dessert_posed as posed
        posed.put_tart_pan(self.env, name, xy, floor_z)

    def bench(self):
        """guest_dessert_sensing_check.Bench on this env, for its posing helpers (moving
        containers with their grains, lumps); the grains go back to sleeping when still."""
        from owb.scripts.guest_dessert_sensing_check import Bench
        b = Bench(self.env, settle_steps=2)
        self.kit.grain_sleep = True
        return b

    def home_quat(self, name):
        return np.array(self.sim.data.get_joint_qpos(self.env.objects[name].joints[0]), float)[3:]

    def on_counter(self, name, xy, z=None, quat=None, bench=None):
        """An object (knife, whisk, bowl, a container with its grains) standing on the worktop
        at xy, as it lay at home (or turned to `quat`)."""
        b = bench or self.bench()
        obj = self.env.objects[name]
        z = (0.92 if z is None else z) - obj.bottom_offset[2] + 0.004
        b.set_object(name, np.array([xy[0], xy[1], z]), self.home_quat(name) if quat is None else quat)

    def piece(self, name, xy, z=0.92, cut=False):
        """A whole piece (both halves) lying on the worktop at xy, as it lay at home; cut
        (half B moved 2 cm off) if asked."""
        sim = self.sim
        joint = self.kit._free_joint(name)
        q = np.array(sim.data.get_joint_qpos(joint), float)
        lo = self._piece_bottom(name)
        delta = np.array([xy[0], xy[1], z + 0.003]) - np.array([q[0], q[1], lo])
        for j in [joint] + ([f"{name}_half_b_joint"] if name in gprep.CUT_PIECES else []):
            adr = sim.model.get_joint_qpos_addr(j)
            qv = sim.model.get_joint_qvel_addr(j)
            sim.data.qpos[adr[0]:adr[0] + 3] += delta
            sim.data.qvel[qv[0]:qv[1]] = 0.0
        if cut:
            self.kit._set_cut(name, True)
            # apart along the seam's normal (the piece's own y)
            R = np.array(sim.data.body_xmat[self._bid(name)]).reshape(3, 3)
            adr = sim.model.get_joint_qpos_addr(f"{name}_half_b_joint")
            sim.data.qpos[adr[0]:adr[0] + 3] += 0.02 * R[:, 1] * np.sign(self._b_side(name))
        self.forward()

    def _bid(self, name):
        if name in self.env.obj_body_id:
            return int(self.env.obj_body_id[name])
        return self.sim.model.body_name2id(name)

    def _piece_bottom(self, name):
        m, data = self.sim.model._model, self.sim.data._data
        ids = [self._bid(name)]
        if name in gprep.CUT_PIECES:
            ids.append(self.sim.model.body_name2id(f"{name}_half_b"))
        zs = [data.geom_xpos[g][2] - m.geom_rbound[g] * 0.6 for g in range(m.ngeom) if m.geom_bodyid[g] in ids]
        return float(min(zs))

    def _b_side(self, name):
        sim = self.sim
        a = np.array(sim.data.body_xpos[self._bid(name)])
        b = np.array(sim.data.body_xpos[sim.model.body_name2id(f"{name}_half_b")])
        R = np.array(sim.data.body_xmat[self._bid(name)]).reshape(3, 3)
        return float((b - a) @ R[:, 1]) or 1.0

    def lump(self, lump, vessel, kind, bench=None):
        """A made lump (dough_k: kind "crust"; filling_j: a tart kind) lying in `vessel`
        (the bowl, a saucepan or a tart pan)."""
        mixer = self.env.mixer
        mixer.made[lump] = {"kind": kind, "vessel": "bowl" if lump.startswith("dough") else vessel,
                            "step": 0, "contents": {}}
        if vessel in gprep.TART_PANS:
            pos = np.array(self.sim.data.body_xpos[self.env.obj_body_id[vessel]]) + np.array([0.0, 0.0, 0.014])
            self.env.move_free(f"{lump}_joint", pos)
            mixer._lump_live(lump, True)
        else:
            mixer._lump_into(lump, vessel)
        mixer._colour_lumps()
        self.forward()

    def park(self, names):
        for k, name in enumerate(names):
            self.kit._set_free(name, gprep.park_pos(3500 + k), np.array([1.0, 0.0, 0.0, 0.0]))

    def settle(self, steps=10):
        zero = np.zeros(self.env.action_dim)
        for _ in range(steps):
            self.env.step(zero)

    def force(self, *milestones):
        """Mark milestones as latched (the predecessors of the one a check is about)."""
        tr = self.env.tracker
        for m in milestones:
            tr.done[m] = True


def make_env(seed=1, horizon=250_000):
    from owb.tasks.guest_dessert_env import GuestDessert
    env = GuestDessert(seed=seed, horizon=horizon, **KW)
    env.reset()
    return env


VERBOSE = False


def new_chef(env, verbose=None):
    driver = GuestDriver(env, None, verbose=VERBOSE if verbose is None else verbose)
    return GuestChef(driver)


# ---------------------------------------------------------------------------- checks
def counter_row(chef, names, kind):
    """Counter spots for a row of `names` (tart pans or saucepans) in the right-hand worktop."""
    if kind == "tart_pan":
        xs = (3.62, 3.75, 3.88, 4.01)
        return {n: (x, -0.50) for n, x in zip(names, xs)}
    xs = (3.60, 3.73, 3.86, 1.86)
    return {n: (x, -0.50) for n, x in zip(names, xs)}


def check_stove(env, rng):
    """Four saucepans from the counter onto the stove row, then all back to the counter."""
    chef = new_chef(env)
    pose = Poser(env)
    spots = {"saucepan": (3.62, -0.50), "saucepan_1": (3.76, -0.50), "saucepan_2": (3.90, -0.50), "saucepan_3": (1.86, -0.48)}
    for n, xy in spots.items():
        j = rng.uniform(-0.005, 0.005, 2)
        pose.saucepan(n, (xy[0] + j[0], xy[1] + j[1]), chef.COUNTER_Z, handle=(0.0, -1.0))
    pose.settle(10)
    pose.force("ingredients_out", "tools_out", "butter_cut", "fruit_cut", "fillings_mixed")
    events = []
    for k, n in enumerate(gprep.SAUCEPANS):
        chef.saucepan_to_stove(n, k)
        events.append(f"{n} on stove slot {k}")
    pose.settle(3)
    cooking = env.tracker.done["fillings_cooking"]
    for n in gprep.SAUCEPANS:
        chef.saucepan_to_counter(n)
        events.append(f"{n} on the counter")
    pose.settle(3)
    off = env.tracker.done["fillings_off_stove"]
    return dict(ok=bool(cooking and off), fillings_cooking=cooking, fillings_off_stove=off, events=events)


TART_ROW = ((3.62, -0.50), (3.75, -0.50), (3.88, -0.50), (4.01, -0.50))


def check_oven(env, rng):
    """Four tart pans from the counter onto the 2 x 2 rack (back row first), door shut:
    crusts_loaded; then (knobs_zeroed forced) unlocked, opened, all four back on the
    counter (front row first), door shut: crusts_out."""
    chef = new_chef(env)
    pose = Poser(env)
    for n, xy in zip(gprep.TART_PANS, TART_ROW):
        j = rng.uniform(-0.005, 0.005, 2)
        pose.tart_pan(n, (xy[0] + j[0], xy[1] + j[1]), chef.COUNTER_Z)
    pose.settle(10)
    pose.force("ingredients_out", "tools_out", "butter_cut", "crusts_in_pans")
    events = []
    chef.open_oven_unlocked()
    chef.tray(True)
    for n in gprep.TART_PANS:
        k = chef.pan_to_oven_slot(n)
        events.append(f"{n} in oven slot {k}")
    chef.tray(False)
    chef.close_door()
    pose.settle(3)
    loaded = env.tracker.done["crusts_loaded"]
    inside = {n: "toaster_oven" in env._sense_flow()["inside"][n] for n in gprep.TART_PANS}
    pose.force("crusts_loaded", "crusts_baked", "knobs_zeroed")
    pose.settle(2)
    chef.open_oven_unlocked()
    chef.tray(True)
    for k in (2, 3, 0, 1):
        xy = chef.oven_slot(k)
        n = min(gprep.TART_PANS, key=lambda p: np.linalg.norm(chef.d.obj_pos(p)[:2] - xy))
        chef.pan_from_oven_to(n)
        events.append(f"{n} from oven slot {k} to the counter at {np.round(chef.d.obj_pos(n)[:2], 3).tolist()}")
    chef.tray(False)
    chef.close_door()
    pose.settle(3)
    out = env.tracker.done["crusts_out"]
    return dict(ok=bool(loaded and out), crusts_loaded=loaded, crusts_out=out, inside_at_load=inside, events=events)


def check_oven_front(env, rng):
    """The oven's front row only (slots 2 and 3): two tart pans onto the rack and off again,
    door shut in between (the back row is an open problem: spec, Phase 5)."""
    chef = new_chef(env)
    pose = Poser(env)
    pans = gprep.TART_PANS[:2]
    for n, xy in zip(pans, TART_ROW):
        j = rng.uniform(-0.005, 0.005, 2)
        pose.tart_pan(n, (xy[0] + j[0], xy[1] + j[1]), chef.COUNTER_Z)
    pose.settle(10)
    pose.force("ingredients_out", "tools_out", "butter_cut", "crusts_in_pans")
    events = []
    chef.open_oven_unlocked()
    chef.tray(True)
    for k, n in zip((2, 3), pans):
        chef.pan_to_oven_slot(n, k)
        events.append(f"{n} in oven slot {k} at {np.round(chef.d.obj_pos(n)[:2], 3).tolist()}")
    chef.tray(False)
    chef.close_door()
    pose.settle(3)
    inside = {n: "toaster_oven" in env._sense_flow()["inside"][n] for n in pans}
    chef.open_oven_unlocked()
    chef.tray(True)
    for n in pans:
        chef.pan_from_oven_to(n)
        events.append(f"{n} on the counter at {np.round(chef.d.obj_pos(n)[:2], 3).tolist()}")
    chef.tray(False)
    chef.close_door()
    pose.settle(3)
    st = env._sense_flow()
    out = all(n in st["on_counter"] for n in pans)
    return dict(ok=bool(all(inside.values()) and out), inside_when_shut=inside, back_on_counter=out, events=events)


def check_punnet(env, rng):
    """Fridge door and drawer open; a strawberry onto the counter, a blueberry and a
    strawberry into a saucepan on the counter; drawer and door shut again."""
    chef = new_chef(env)
    pose = Poser(env)
    pose.saucepan("saucepan_1", (3.72, -0.50), chef.COUNTER_Z)
    pose.settle(10)
    events = []
    chef.open_fridge()
    events.append(f"fridge door at {np.degrees(chef.d.joint(chef.FRIDGE_HINGE)):.0f} deg")
    chef.open_fridge_drawer()
    s = chef.from_punnet("strawberry")
    spot = chef.piece_spot(s)
    chef.piece_down(s, spot)
    events.append(f"{s} on the counter at {np.round(chef.d.obj_pos(s), 3).tolist()}")
    b = chef.from_punnet("blueberry")
    chef.piece_into(b, "saucepan_1")
    s2 = chef.from_punnet("strawberry")
    chef.piece_into(s2, "saucepan_1")
    chef.home()
    chef.close_fridge_drawer()
    shut = chef.close_fridge()
    pose.settle(5)
    st = env._sense_flow()
    where = {n: dict(vessel=st["pieces"][n]["vessel"], storage=[sorted(x) for x in st["pieces"][n]["storage"]],
                     on_worktop=bool(0.92 < chef.d.obj_pos(n)[2] < 0.97 and not any(st["pieces"][n]["storage"])
                                     and not any(st["pieces"][n]["vessel"])))
             for n in (s, b, s2)}
    ok = (where[s]["on_worktop"] and "saucepan_1" in where[b]["vessel"] and "saucepan_1" in where[s2]["vessel"]
          and chef.fdrawer_out() < 0.01 and "fridge" not in st["open"])
    return dict(ok=bool(ok), pieces=where, fridge_shut=bool(shut), events=events)


CUT_POSES = {"knife": (0.66, -0.60), "lemon_1": (3.30, -0.50), "strawberry_0": (3.92, -0.48), "butter": (4.10, -0.52)}
POSED_CUTS = {"butter_1": (0.32, -0.42), "butter_2": (0.40, -0.42), "butter_3": (0.48, -0.42),
              "strawberry_1": (0.30, -0.62), "strawberry_2": (0.40, -0.62), "strawberry_3": (0.50, -0.62)}


def check_cut(env, rng):
    """Knife from the counter; cut a strawberry, a lemon (on the stove top) and a butter;
    with the other three butters and three strawberries posed cut, butter_cut and fruit_cut latch."""
    chef = new_chef(env)
    pose = Poser(env)
    b = pose.bench()
    for n, xy in POSED_CUTS.items():
        pose.piece(n, xy, cut=True)
    for n in ("lemon_1", "strawberry_0", "butter"):
        j = rng.uniform(-0.005, 0.005, 2)
        xy = CUT_POSES[n]
        pose.piece(n, (xy[0] + j[0], xy[1] + j[1]), z=chef.STOVE_TOP_Z if n.startswith("lemon") else chef.COUNTER_Z)
    pose.on_counter("knife", CUT_POSES["knife"], bench=b)
    pose.settle(20)
    pose.force("ingredients_out", "tools_out")
    events = []
    chef.knife_up()
    for n in ("strawberry_0", "lemon_1", "butter"):
        chef.cut_piece(n, knife_back=False)
        events.append(f"{n} cut, halves {1000 * env.prep.state()['half_gap'][n]:.0f} mm apart")
    chef.knife_down()
    pose.settle(5)
    done = env.tracker.done
    cut = {n: bool(env.prep.cut[n]) for n in ("strawberry_0", "lemon_1", "butter")}
    return dict(ok=bool(all(cut.values()) and done["butter_cut"] and done["fruit_cut"]), cut=cut,
                butter_cut=done["butter_cut"], fruit_cut=done["fruit_cut"], events=events)


CRUST_POSES = {"flour": (1.78, -0.50), "sugar": (1.93, -0.50), "whisk": (0.75, -0.36), "bowl": (3.64, -0.45),
               "butter": (4.10, -0.52)}
OTHER_PANS = {"tart_pan_1": (0.34, -0.48), "tart_pan_2": (0.46, -0.48), "tart_pan_3": (0.58, -0.48)}


def check_crust(env, rng):
    """One crust: a dose of flour and of sugar into the bowl, half a butter, stir, tip the
    dough into tart_pan_0. The other three pans posed with their crusts: crusts_in_pans latches."""
    chef = new_chef(env)
    pose = Poser(env)
    b = pose.bench()
    for n in ("flour", "sugar", "whisk", "bowl"):
        pose.on_counter(n, CRUST_POSES[n], bench=b)
    pose.piece("butter", CRUST_POSES["butter"], cut=True)
    pose.tart_pan("tart_pan", (3.84, -0.47), chef.COUNTER_Z)
    for n, xy in OTHER_PANS.items():
        pose.tart_pan(n, xy, chef.COUNTER_Z)
    pose.settle(20)
    for k, n in enumerate(OTHER_PANS):
        pose.lump(f"dough_{k + 1}", n, "crust")
    for n in gprep.BUTTERS[1:]:
        pose.kit._set_cut(n, True)
    pose.force("ingredients_out", "tools_out", "butter_cut")
    pose.settle(10)
    events = []
    events.append(f"flour: {chef.pour_dose('flour', 'bowl', CRUST_POSES['flour'])} grains")
    events.append(f"sugar: {chef.pour_dose('sugar', 'bowl', CRUST_POSES['sugar'])} grains")
    chef.half_to("butter", 0, "bowl")
    events.append(f"butter half in the bowl: {env._sense_flow()['pieces']['butter']['vessel']}")
    chef.stir_in("bowl", CRUST_POSES["whisk"])
    pose.settle(5)
    events.append(f"lumps: {env._sense_flow()['lumps']}")
    chef.tip_into("bowl", "tart_pan", back=(-0.14, 0.0))
    pose.settle(10)
    done = env.tracker.done
    return dict(ok=bool(done["crusts_in_pans"]), crusts_in_pans=done["crusts_in_pans"],
                lumps=env._sense_flow()["lumps"], events=events)


def check_tip(env, rng):
    """A filling tipped from saucepan_1 (on the stove top) into tart_pan_2 (crust in it);
    the other three pans posed filled: tarts_filled latches."""
    chef = new_chef(env)
    pose = Poser(env)
    pose.saucepan("saucepan_1", (3.30, -0.50), chef.STOVE_TOP_Z)
    pose.tart_pan("tart_pan_2", (3.84, -0.47), chef.COUNTER_Z)
    others = {"tart_pan": (0.34, -0.48), "tart_pan_1": (0.46, -0.48), "tart_pan_3": (0.58, -0.48)}
    for n, xy in others.items():
        pose.tart_pan(n, xy, chef.COUNTER_Z)
    pose.settle(20)
    pose.lump("dough_2", "tart_pan_2", "crust")
    pose.lump("filling_1", "saucepan_1", "strawberry")
    for (k, j, kind), n in zip(((0, 0, "lemon"), (1, 2, "blueberry"), (3, 3, "strawberry")), others):
        pose.lump(f"dough_{k}", n, "crust")
        pose.settle(3)
        pose.lump(f"filling_{j}", n, kind)
    pose.settle(20)
    pose.force(*[m for m in gflow_milestones_before("tarts_filled")])
    pose.settle(5)
    chef.tip_into("saucepan_1", "tart_pan_2")
    pose.settle(10)
    done = env.tracker.done
    return dict(ok=bool(done["tarts_filled"]), tarts_filled=done["tarts_filled"], lumps=env._sense_flow()["lumps"])


def gflow_milestones_before(m):
    from owb.tasks import guest_dessert_flow as gflow
    names = list(gflow.MILESTONES)
    return names[:names.index(m)]


def check_fridge_vessels(env, rng):
    """Eight vessels from the worktop onto the fridge's lower shelf (tart pans to the back
    row, then saucepans in front), door shut: food_chilled; then out again."""
    chef = new_chef(env)
    pose = Poser(env)
    tart_xy = {"tart_pan": (3.62, -0.50), "tart_pan_1": (3.75, -0.50), "tart_pan_2": (3.88, -0.50), "tart_pan_3": (4.01, -0.56)}
    pot_xy = {"saucepan": (0.36, -0.48), "saucepan_1": (0.56, -0.48), "saucepan_2": (1.82, -0.48), "saucepan_3": (2.06, -0.48)}
    for n, xy in tart_xy.items():
        pose.tart_pan(n, xy, chef.COUNTER_Z)
    for n, xy in pot_xy.items():
        pose.saucepan(n, xy, chef.COUNTER_Z)
    pose.settle(20)
    pose.force("ingredients_out", "tools_out", "butter_cut", "fruit_cut", "crusts_in_pans", "crusts_loaded",
               "crusts_baked", "knobs_zeroed", "crusts_out", "fillings_mixed", "fillings_cooking", "fillings_off_stove")
    events = []
    chef.open_fridge()
    for k, n in enumerate(gprep.TART_PANS):
        chef.tart_pan_to_fridge(n, k)
        events.append(f"{n} in fridge slot {k} at {np.round(chef.d.obj_pos(n)[:2], 3).tolist()}")
    for k, n in enumerate(gprep.SAUCEPANS):
        chef.saucepan_to_fridge(n, k)
        events.append(f"{n} in fridge slot {k} at {np.round(chef.d.obj_pos(n)[:2], 3).tolist()}")
    chef.home()
    chef.carry(z=1.15, fwd=0.40)
    chef.close_fridge()
    pose.settle(5)
    chilled = env.tracker.done["food_chilled"]
    chef.open_fridge()
    for n in reversed(gprep.SAUCEPANS):  # right to left (fridge_slot)
        chef.saucepan_from_fridge(n)
        events.append(f"{n} out")
    for n in gprep.TART_PANS:
        chef.tart_pan_from_fridge(n)
        events.append(f"{n} out")
    chef.home()
    chef.carry(z=1.15, fwd=0.40)
    chef.close_fridge()
    pose.settle(5)
    st = env._sense_flow()
    out = all("fridge" not in st["inside"].get(n, set()) for n in gprep.FOOD_VESSELS) if hasattr(gprep, "FOOD_VESSELS") else \
        all("fridge" not in st["inside"].get(n, set()) for n in gprep.TART_PANS + gprep.SAUCEPANS)
    return dict(ok=bool(chilled and out), food_chilled=chilled, all_out=out, events=events)


def check_dishwasher(env, rng):
    """Three saucepans onto the dishwasher rack, rack in, door shut (tarts_filled forced:
    each counts as washed); then all three off the rack onto the worktop."""
    chef = new_chef(env)
    pose = Poser(env)
    pot_xy = {"saucepan": (3.62, -0.50), "saucepan_1": (3.80, -0.50), "saucepan_2": (3.98, -0.52)}
    for n, xy in pot_xy.items():
        pose.saucepan(n, xy, chef.COUNTER_Z)
    pose.settle(20)
    pose.force(*gflow_milestones_before("tarts_loaded"))
    events = []
    chef.open_dishwasher()
    chef.home()
    chef.pull_rack()
    chef.ensure_rack_out()
    chef.saucepans_to_rack(list(pot_xy))
    events.append(f"on the rack: {[n for n in pot_xy if chef.on_rack(n)]}")
    chef.home()
    chef.push_rack_in()
    chef.close_dishwasher()
    pose.settle(5)
    washed = dict(env.tracker.pans_washed)
    chef.open_dishwasher()
    chef.home()
    chef.pull_rack()
    chef.ensure_rack_out()
    for n in pot_xy:
        chef.saucepan_off_rack(n)
        events.append(f"{n} on the worktop at {np.round(chef.d.obj_pos(n), 3).tolist()}")
    chef.home()
    chef.push_rack_in()
    chef.close_dishwasher()
    st = env._sense_flow()
    ok = all(washed.get(n) for n in pot_xy) and all(n in st["on_counter"] for n in pot_xy)
    return dict(ok=bool(ok), washed=washed, events=events)


CHECKS = {"stove": check_stove, "oven": check_oven, "oven_front": check_oven_front, "punnet": check_punnet, "cut": check_cut,
          "crust": check_crust, "tip": check_tip, "fridge_vessels": check_fridge_vessels,
          "dishwasher": check_dishwasher}


def run_check(name, seed, repeat):
    env = make_env(seed)
    rng = np.random.default_rng([seed, repeat])
    steps0 = int(env.timestep)
    t0 = time.time()
    out = dict(check=name, seed=seed, repeat=repeat)
    try:
        out.update(CHECKS[name](env, rng))
    except Exception as e:  # report and go on
        import traceback
        out.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
    out["control_steps"] = int(env.timestep) - steps0
    out["wall_s"] = round(time.time() - t0, 1)
    out["latched"] = list(env.tracker.latch_order)
    print(json.dumps(out, default=str), flush=True)
    env.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", required=True, choices=sorted(CHECKS) + ["all"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--first", type=int, default=0, help="index of the first repeat")
    p.add_argument("--verbose", action="store_true", help="print the controllers' narration")
    args = p.parse_args()
    global VERBOSE
    VERBOSE = args.verbose
    names = sorted(CHECKS) if args.check == "all" else [args.check]
    for name in names:
        for r in range(args.first, args.first + args.repeats):
            run_check(name, args.seed, r)


if __name__ == "__main__":
    main()
