"""Guest dessert, phase 5 (navigation part): doorways, name cards and serving.

docs/guest-dessert-task.md, "Phase 5 nav as built". Three pieces, each to be mixed in by
the integrator:

- `GuestDriver(Driver)`: the lemon tart's Driver on a `GuestDessert` (its `info` carries the
  milestones under "guest_dessert"), with optional per-step monitors.
- `GuestNav`, a mixin over `FullChef` or the kitchen's `GuestChef` (`class C(GuestNav, GuestChef)`):
  a base planner on a (pivot cell, yaw) grid built from the scene's own collision geoms, three
  height bands and the doors at their current angles (any yaw, through open doorways), a path
  follower that adds the base's per-axis deadband, `pass_door` (push a door open with the base
  front, or, holding something, turn round and back through; through a door already wide open
  just drive), the name cards (`take_card`, `read_card`, `put_card`) and serving (`take_pan`,
  `serve_pan`) from table stances at any yaw. The controllers read privileged poses, as FullChef does.
- `GuestNavSkills`, a mixin over the kitchen's `GuestSkills` (`class GuestSkillsFull(GuestNavSkills,
  GuestSkills)`, through its make_chef / make_targets hooks) or over the lemon tart's `Skills`
  (`nav_skills_class()`), and `NavTargetsMixin` over the targets: `do_pass`, `do_goto` (routed
  through doorways), and `do_take` / `do_read` / `do_put` for the name cards, the tart pans and
  the seats. Feedback stays neutral: a door passed shows only the room the robot is now in, and a
  tart set at a wrong seat gets the same "done" as at the right one.

Isolated checks in the real simulator (physics only during the skills; states may be posed
between them):

    MUJOCO_GL=egl PYTHONPATH=. python owb/scripts/guest_dessert_nav.py plan --seed 1
    MUJOCO_GL=egl PYTHONPATH=. python owb/scripts/guest_dessert_nav.py check --seed 1 [--repeat R] [--out FILE]

Each prints JSON lines (one per skill call, then a summary). `check` runs, on one seed: a refused
goto to a seat behind a shut door; a wrong door pushed open and back (empty); the living-room door
pushed open; the four cards taken, read and stood back (`cards_read` latches); out again; a tart
pan from the counter carried in backwards through the shut door and served at seat_0; taken off
the mat and carried out backwards through the shut door, carried in again through the open one and
served; then tart_pan_1..3 fetched one by one (empty out, carried in, by pass or goto(door) then
pass, one put refused from the kitchen) and served at seat_1..3. The doors are shut (posed)
between skills where a push is wanted.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import time

import numpy as np

from owb.tasks import guest_dessert_prep as gprep
from owb.tasks import guest_dessert_world as world

# ---------------------------------------------------------------- the planner
NAV_GRID = 0.05  # m per cell
NAV_YAWS = 16  # yaw bins (22.5 deg): every axis direction of every room is one of them
NAV_BOUNDS = (-4.40, 9.90, -7.40, 0.10)  # x0, x1, y0, y1: the kitchen and all three rooms
# Height bands (m) and the robot's footprint in each, in the base frame relative to the base's
# `center` site (x forward, y left), measured from the collision geoms: the wheeled base box is
# 0.70 x 0.50 m, 0.2 m behind the site, up to z 0.38; the column and the first arm links stay
# within x -0.20..0.12 up to z 1.05; above that the elbow sticks 0.34 m back, the gripper at rest
# is 0.28 m forward (z 1.27 and up), and a tart pan held in the carry pose reaches 0.40 m forward
# (its bottom at z 1.17); in the push pose (doors) the folded arm reaches 0.35 m back at z 0.4-1.05 and
# 0.37 m back above. A geom wholly above LAYER_TOP (the lintels) meets nothing.
LAYERS = (("base", 0.0, 0.40), ("mid", 0.40, 1.05), ("high", 1.05, 2.00))
LAYER_TOP = LAYERS[-1][2]
FOOT = {"base": (-0.55, 0.15, -0.25, 0.25), "mid": (-0.36, 0.12, -0.17, 0.17), "high": (-0.38, 0.30, -0.20, 0.20),
        "high_carry": (-0.38, 0.42, -0.20, 0.20)}
NAV_MARGIN = 0.03  # on top of the half-cell either side that the discretisation adds
# The base turns about its yaw joint, BASE_PIVOT m behind the `center` site (measured: a pure yaw
# command swings the centre on a 0.21 m arc). The planner's cells are pivot positions, so a turn in
# place on the grid is a turn the base really makes; poses in and out are the centre's.
BASE_PIVOT = 0.21
# Each base translation axis has a deadband: a command c moves it at about |c| - BASE_DEADBAND m/s
# (measured 0.27 -> 0.01, 0.4 -> 0.14, 0.9 -> 0.65 m/s), so a small component of a diagonal command
# is lost; the path follower adds the deadband per axis. The yaw command has none.
BASE_DEADBAND = 0.26
ROT_COST = 0.06  # path metres charged per yaw bin turned
TURN_CHUNK = 3  # a rotation is executed in chunks of at most this many bins (so the short way is the planned way)
ROBOT_PREFIXES = ("robot0", "gripper0", "mobilebase0")


def _wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def yaw_bin(yaw):
    return int(round(_wrap(yaw) / (2 * np.pi / NAV_YAWS))) % NAV_YAWS


def bin_yaw(k):
    return _wrap(k * 2 * np.pi / NAV_YAWS)


def _floor_rects(doors_open=None):
    """Rectangles the base centre may be in: the kitchen, the three rooms and the doorways
    (through the wall's thickness)."""
    rects = [world.KITCHEN_RECT] + [world.room_rect(d) for d in world.DOORS]
    for door, dw in world.DOORWAYS.items():
        g = world.door_geometry(door)
        a = g["origin"] - 0.30 * g["u"]  # 0.06 m into the kitchen
        b = g["origin"] + 0.06 * g["u"]
        half = 0.5 * world.OPENING_WIDTH
        pts = np.array([a + half * g["v"], a - half * g["v"], b + half * g["v"], b - half * g["v"]])
        rects.append((pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()))
    return rects


def scene_geoms(env):
    """Static candidate obstacles of the compiled model (cached per model): every collision geom
    that is not the robot's, not on a free body (objects, pieces), not a decorative chair and
    not a plane or a grain. Returns (geom ids, local aabb centre, local aabb half sizes)."""
    import mujoco

    m = env.sim.model._model
    cache = env.__dict__.setdefault("_nav_geom_cache", {})
    if id(m) in cache:
        return cache[id(m)]
    free_roots = {int(m.body_rootid[m.jnt_bodyid[j]]) for j in range(m.njnt)
                  if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    keep = []
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or m.geom_rbound[g] < 0.012:
            continue
        b = int(m.geom_bodyid[g])
        if int(m.body_rootid[b]) in free_roots:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        root = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b])) or ""
        if name.startswith(ROBOT_PREFIXES) or root.startswith(ROBOT_PREFIXES) or name.startswith("gd_chair_"):
            continue
        keep.append(g)
    keep = np.array(keep, int)
    aabb = np.array(m.geom_aabb, float)[keep]
    out = (keep, aabb[:, :3], aabb[:, 3:])
    cache.clear()
    cache[id(m)] = out
    return out


def _kernel(foot, k, margin):
    """Cell offsets (as a 0/1 array, centred on the pivot) covered by footprint `foot` (centre frame)
    at yaw bin k."""
    x0, x1, y0, y1 = foot
    x0, x1 = x0 + BASE_PIVOT, x1 + BASE_PIVOT
    th = bin_yaw(k)
    R = int(math.ceil((max(abs(x0), abs(x1), abs(y0), abs(y1)) * math.sqrt(2) + margin) / NAV_GRID)) + 1
    i = np.arange(-R, R + 1) * NAV_GRID
    X, Y = np.meshgrid(i, i, indexing="ij")
    c, s = math.cos(th), math.sin(th)
    lx, ly = c * X + s * Y, -s * X + c * Y
    return ((lx >= x0 - margin) & (lx <= x1 + margin) & (ly >= y0 - margin) & (ly <= y1 + margin)).astype(float)


_KERNELS = {}


def kernels(name):
    if name not in _KERNELS:
        out = []
        for k in range(NAV_YAWS):
            axis = k % (NAV_YAWS // 4) == 0
            out.append(_kernel(FOOT[name], k, NAV_MARGIN + 0.5 * NAV_GRID * (1.0 if axis else math.sqrt(2))))
        _KERNELS[name] = out
    return _KERNELS[name]


class NavMap:
    """Configuration space of the base over (cell, yaw bin), from the scene as it is now.

    Every static collision geom (walls, room shells, the room doors at their current angle,
    furniture, kitchen fixtures with their drawers and doors where they are) is projected onto
    the floor, into each height band (LAYERS) it reaches. A configuration is free when in every
    band the robot's footprint there (FOOT; holding a pan or a card, the carry footprint up high)
    misses that band's obstacles, and the base centre is on a floor (kitchen, a room, a doorway). Obstacles are taken as the cells their area touches and
    the footprints grow by half a cell, so a free cell is free for the real footprint."""

    def __init__(self, env, carrying=False, ignore=()):
        from scipy.signal import fftconvolve

        self.env = env
        self.why = self.search_why = None
        x0, x1, y0, y1 = NAV_BOUNDS
        self.nx = int(round((x1 - x0) / NAV_GRID)) + 1
        self.ny = int(round((y1 - y0) / NAV_GRID)) + 1
        self.xs = x0 + NAV_GRID * np.arange(self.nx)
        self.ys = y0 + NAV_GRID * np.arange(self.ny)
        obs = {name: np.zeros((self.nx, self.ny)) for name, _, _ in LAYERS}
        self._rasterise(obs, ignore)
        floor = np.zeros((self.nx, self.ny), bool)
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        for (a, b, c, d) in _floor_rects():
            floor |= (X >= a) & (X <= b) & (Y >= c) & (Y <= d)
        feet = {"base": "base", "mid": "mid", "high": "high_carry" if carrying else "high"}
        self.free = np.zeros((NAV_YAWS, self.nx, self.ny), bool)
        for k in range(NAV_YAWS):
            hit = np.zeros((self.nx, self.ny), bool)
            for layer, foot in feet.items():
                K = kernels(foot)[k]
                hit |= fftconvolve(obs[layer], K[::-1, ::-1], mode="same") > 0.5
            self.free[k] = floor & ~hit
        self._flat = bytearray(self.free.astype(np.uint8).tobytes())

    def _rasterise(self, obs, ignore):
        env = self.env
        ids, c, h = scene_geoms(env)
        data = env.sim.data._data
        pos = np.array(data.geom_xpos, float)[ids]
        mat = np.array(data.geom_xmat, float)[ids].reshape(-1, 3, 3)
        signs = np.array([(a, b, e) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)], float)
        local = c[:, None, :] + h[:, None, :] * signs[None]
        corners = pos[:, None, :] + np.einsum("gij,gkj->gki", mat, local)
        z0, z1 = corners[..., 2].min(1), corners[..., 2].max(1)
        ignore = set(ignore)
        x0, y0 = NAV_BOUNDS[0], NAV_BOUNDS[2]
        half = 0.5 * NAV_GRID
        for n in range(len(ids)):
            if z1[n] < 0.03 or z0[n] > LAYER_TOP or int(ids[n]) in ignore:
                continue
            layers = [name for name, lo, hi in LAYERS if z0[n] < hi and z1[n] > lo]
            R = mat[n]
            if abs(R[2, 2]) > 0.999:  # z-aligned: an oriented rectangle
                ctr = (pos[n] + R @ c[n])[:2]
                hx, hy = h[n][0], h[n][1]
                ax = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
            else:  # anything else by the xy box of its corners
                lo, hi = corners[n, :, :2].min(0), corners[n, :, :2].max(0)
                ctr, (hx, hy), ax = 0.5 * (lo + hi), 0.5 * (hi - lo), np.array([1.0, 0.0])
            aligned = abs(ax[0]) > 0.999 or abs(ax[1]) > 0.999
            e = half if aligned else half * math.sqrt(2)
            ext = abs(ax[0]) * hx + abs(ax[1]) * hy + e, abs(ax[1]) * hx + abs(ax[0]) * hy + e
            i0 = max(0, int(math.floor((ctr[0] - ext[0] - x0) / NAV_GRID)))
            i1 = min(self.nx - 1, int(math.ceil((ctr[0] + ext[0] - x0) / NAV_GRID)))
            j0 = max(0, int(math.floor((ctr[1] - ext[1] - y0) / NAV_GRID)))
            j1 = min(self.ny - 1, int(math.ceil((ctr[1] + ext[1] - y0) / NAV_GRID)))
            if i1 < i0 or j1 < j0:
                continue
            X, Y = np.meshgrid(self.xs[i0:i1 + 1] - ctr[0], self.ys[j0:j1 + 1] - ctr[1], indexing="ij")
            a = X * ax[0] + Y * ax[1]
            b = -X * ax[1] + Y * ax[0]
            inside = (np.abs(a) <= hx + e) & (np.abs(b) <= hy + e)
            for layer in layers:
                obs[layer][i0:i1 + 1, j0:j1 + 1][inside] = 1.0

    # ---- cells (of the pivot) ----
    @staticmethod
    def pivot(xy, yaw):
        """The yaw pivot under a base whose centre is at xy, heading yaw."""
        return np.asarray(xy, float)[:2] - BASE_PIVOT * np.array([math.cos(yaw), math.sin(yaw)])

    @staticmethod
    def centre(pxy, yaw):
        return np.asarray(pxy, float)[:2] + BASE_PIVOT * np.array([math.cos(yaw), math.sin(yaw)])

    def cell(self, xy):
        return (int(round((xy[0] - NAV_BOUNDS[0]) / NAV_GRID)), int(round((xy[1] - NAV_BOUNDS[2]) / NAV_GRID)))

    def xy(self, i, j):
        return np.array([self.xs[i], self.ys[j]])

    def ok(self, k, i, j):
        return 0 <= i < self.nx and 0 <= j < self.ny and self._flat[(k * self.nx + i) * self.ny + j] == 1

    def free_at(self, xy, yaw):
        """Is the base, centre at xy heading yaw, clear?"""
        i, j = self.cell(self.pivot(xy, yaw))
        return self.ok(yaw_bin(yaw), i, j)

    def line_free(self, a, b, k):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / (0.5 * NAV_GRID))))
        for t in np.linspace(0.0, 1.0, n + 1):
            i, j = self.cell(a + t * (b - a))
            if not self.ok(k, i, j):
                return False
        return True

    # ---- search ----
    def escape(self, xy, yaw, max_dist=0.8):
        """The nearest free pivot cell at this yaw bin, preferring straight back along the base's own
        axis (the way it drove in). `xy` is a pivot position. Returns the cell or None."""
        k = yaw_bin(yaw)
        i, j = self.cell(xy)
        if self.ok(k, i, j):
            return (i, j)
        f = np.array([math.cos(yaw), math.sin(yaw)])
        for sign in (-1.0, 1.0):
            for dist in np.arange(NAV_GRID, max_dist + 1e-9, 0.5 * NAV_GRID):
                c = self.cell(np.asarray(xy) + sign * dist * f)
                if self.ok(k, *c):
                    return c
        best = None
        r = int(max_dist / NAV_GRID)
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if self.ok(k, i + di, j + dj) and (best is None or di * di + dj * dj < best[0]):
                    best = (di * di + dj * dj, (i + di, j + dj))
        return None if best is None else best[1]

    def search(self, start, goal, max_expand=2000000):
        """A* over (yaw bin, i, j): 8-connected translations at a fixed yaw, and turns by one bin.
        `start`, `goal`: (k, i, j). Returns the list of states or None."""
        nx, ny, NK = self.nx, self.ny, NAV_YAWS
        flat = self._flat
        G = NAV_GRID
        gk, gi, gj = goal
        if not self.ok(*goal) or not self.ok(*start):
            self.search_why = "start or goal blocked"
            return None
        moves = [(1, 0, G), (-1, 0, G), (0, 1, G), (0, -1, G), (1, 1, G * 1.41421356), (1, -1, G * 1.41421356),
                 (-1, 1, G * 1.41421356), (-1, -1, G * 1.41421356)]

        def h(k, i, j):
            dk = abs(k - gk)
            return G * math.hypot(i - gi, j - gj) + ROT_COST * min(dk, NK - dk)

        def key(k, i, j):
            return (k * nx + i) * ny + j

        s = key(*start)
        g_cost = {s: 0.0}
        parent = {s: None}
        heap = [(h(*start), 0.0, start)]
        closed = bytearray(NK * nx * ny)
        goal_key = key(*goal)
        expanded = 0
        while heap:
            f, g, (k, i, j) = heapq.heappop(heap)
            ck = key(k, i, j)
            if closed[ck]:
                continue
            closed[ck] = 1
            if ck == goal_key:
                out = []
                while ck is not None:
                    kk, rest = divmod(ck, nx * ny)
                    out.append((kk, rest // ny, rest % ny))
                    ck = parent[ck]
                return out[::-1]
            expanded += 1
            if expanded > max_expand:
                self.search_why = f"search gave up after {max_expand} states"
                return None
            nb = [((k + 1) % NK, i, j, ROT_COST), ((k - 1) % NK, i, j, ROT_COST)]
            nb += [(k, i + di, j + dj, c) for di, dj, c in moves]
            for k2, i2, j2, c in nb:
                if not (0 <= i2 < nx and 0 <= j2 < ny):
                    continue
                n2 = key(k2, i2, j2)
                if closed[n2] or flat[n2] != 1:
                    continue
                g2 = g + c
                if g2 < g_cost.get(n2, 1e18):
                    g_cost[n2] = g2
                    parent[n2] = ck
                    heapq.heappush(heap, (g2 + h(k2, i2, j2), g2, (k2, i2, j2)))
        self.search_why = f"no path ({expanded} states searched)"
        return None

    def plan(self, start_xy, start_yaw, goal_xy, goal_yaw):
        """Segments [("turn", yaw) | ("move", xy, yaw)] from the base pose to the goal pose, or None.
        Poses are the base centre's; a turn is about the pivot, which stays put."""
        sk = yaw_bin(start_yaw)
        sp = self.pivot(start_xy, start_yaw)
        sc = self.escape(sp, start_yaw)
        self.why = None
        if sc is None:
            self.why = "start blocked"
            return None
        gk = yaw_bin(goal_yaw)
        gc = self.cell(self.pivot(goal_xy, goal_yaw))
        if not self.ok(gk, *gc):
            self.why = "goal blocked"
            return None
        states = self.search((sk, *sc), (gk, *gc))
        if states is None:
            self.why = self.search_why
            return None
        segs = []
        if abs(_wrap(bin_yaw(sk) - start_yaw)) > 0.03:
            segs.append(("turn", bin_yaw(sk)))
        if tuple(sc) != tuple(self.cell(sp)):
            segs.append(("move", self.centre(self.xy(*sc), bin_yaw(sk)), bin_yaw(sk)))
        n = 0
        while n < len(states) - 1:
            k = states[n][0]
            if states[n + 1][0] != k:  # a run of turns
                m = n
                while m < len(states) - 1 and states[m + 1][1:] == states[n][1:]:
                    m += 1
                ks = [s[0] for s in states[n:m + 1]]
                for c in range(TURN_CHUNK, len(ks) - 1 + TURN_CHUNK, TURN_CHUNK):
                    segs.append(("turn", bin_yaw(ks[min(c, len(ks) - 1)])))
                n = m
                continue
            m = n
            while m < len(states) - 1 and states[m + 1][0] == k:
                m += 1
            # a run of moves at yaw bin k: shortcut by line of sight
            a = n
            while a < m:
                b = m
                while b > a + 1 and not self.line_free(self.xy(*states[a][1:]), self.xy(*states[b][1:]), k):
                    b -= 1
                segs.append(("move", self.centre(self.xy(*states[b][1:]), bin_yaw(k)), bin_yaw(k)))
                a = b
            n = m
        segs.append(("move", np.asarray(goal_xy, float), float(goal_yaw)))
        return segs


# ---------------------------------------------------------------- the driver
class GuestDriver:
    """Mixin over the lemon tart's Driver for a GuestDessert environment (built by `guest_driver`)."""

    def nav_init(self):
        self.monitors = []
        self.said = []  # the controllers' own trace (Driver.say), kept whether or not verbose

    def say(self, *args):
        log = getattr(self, "said", None)
        if log is not None:
            log.append(f"[{self.steps}] " + " ".join(str(a) for a in args))
            del log[:-200]
        super().say(*args)

    def step(self, base=(0.0, 0.0, 0.0), torso=None):
        env = self.env
        if "step" in env.__dict__:
            info = super().step(base, torso)
        else:
            real = env.step

            def step(action):
                obs, reward, done, info = real(action)
                if "lemon_tart" not in info and "guest_dessert" in info:
                    info["lemon_tart"] = info["guest_dessert"]  # Driver reads the milestones there
                return obs, reward, done, info

            env.step = step
            try:
                info = super().step(base, torso)
            finally:
                env.__dict__.pop("step", None)
        for monitor in getattr(self, "monitors", ()):
            monitor(self)
        return info


def guest_driver_class():
    from owb.scripts.lemon_tart_reference import Driver

    cls = type("GuestNavDriver", (GuestDriver, Driver), {})
    return cls


def make_driver(env, verbose=False):
    d = guest_driver_class()(env, None, verbose=verbose)
    d.nav_init()
    return d


class ContactLog:
    """Per-step monitor: which robot bodies touch which static obstacles (floors left out)."""

    def __init__(self, env):
        import mujoco

        self.env = env
        m = env.sim.model._model
        ids, c, h = scene_geoms(env)
        data = env.sim.data._data
        signs = np.array([(a, b, e) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)], float)
        corners = (np.array(data.geom_xpos)[ids][:, None, :]
                   + np.einsum("gij,gkj->gki", np.array(data.geom_xmat)[ids].reshape(-1, 3, 3),
                               c[:, None, :] + h[:, None, :] * signs[None]))
        self.static = np.zeros(m.ngeom, bool)
        self.static[ids[corners[..., 2].max(1) >= 0.03]] = True
        self.robot = np.zeros(m.ngeom, bool)
        self.label = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            root = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b])) or ""
            self.robot[g] = name.startswith(ROBOT_PREFIXES) or root.startswith(ROBOT_PREFIXES)
            if self.static[g]:
                gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                door = next((d for d in world.DOORS if gname.startswith(d)), None)
                self.label[g] = door or (root if root and root != "world" else gname or name)
        self.rbody = {g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "")
                      for g in range(m.ngeom) if self.robot[g]}
        self.reset()

    def reset(self):
        self.pairs = {}

    def __call__(self, driver):
        data = self.env.sim.data._data
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if self.robot[a] and self.static[b]:
                    key = (self.label[b], self.rbody[a].replace("robot0_", "").replace("mobilebase0_", "base_"))
                    self.pairs[key] = self.pairs.get(key, 0) + 1

    def summary(self):
        out = {}
        for (obstacle, part), n in sorted(self.pairs.items()):
            out.setdefault(obstacle, {})[part] = n
        return out


# ---------------------------------------------------------------- the chef mixin
NAV_DOOR_WIDE = 1.2  # rad: a door open this far either way is driven through, not pushed
PASS_START_U = 1.30  # m from the room-side face of the door wall (u), on the side the robot starts
PASS_END_U = {-1: -1.80, 1: 1.55}  # where a pass ends: clear of the door's swing on that side
TABLE_GAP = 0.38  # the base centre this far out from the table edge at a seat
CARRY_REL = np.array([0.30, 0.0])  # carry pose: forward of the base centre
CARRY_Z = 1.20
PAN_LIFT = 0.04
PAN_FILLING_HALF = 0.0221  # a filling lump's half side
PAN_INNER_FINGER = 0.026  # m in from the pinched wall that the inner finger needs free
PAN_FILLED_OPEN = 0.032  # m: the fingers' opening for a filled pan's wall pinch


class GuestNav:
    """Navigation, doors, name cards and serving. Mix in before FullChef."""

    # ---- appliance footprints: the parked coffee machine and paper towel are not on the counter ----
    def appliance_footprints(self):
        boxes = super().appliance_footprints()
        return {n: b for n, b in boxes.items() if not n.startswith(world.REMOVED_APPLIANCES)}

    # ---- what the nav layer holds ----
    def nav_holding(self):
        """The tart pan or name card this layer picked up and still holds, else None."""
        name = getattr(self, "_nav_held", None)
        if name is None:
            return None
        d = self.d
        if np.linalg.norm(d.obj_pos(name) - d.eef_pos()) > 0.12 or d.finger_width() < 0.002:
            self._nav_held = None
            return None
        return name

    def home(self, max_steps=90):
        """FullChef.home, except while this layer holds a pan (then the carry pose) or a name card
        (then the hand stays where it is, so the card can be read)."""
        held = self.nav_holding()
        if held in gprep.NAME_CARDS:
            self.d.hold_here()
            return True
        if held is not None:
            return self.nav_carry_pose()
        return super().home(max_steps)

    def nav_carry_R(self, axis_b=None):
        """Top-down, the fingers opening along `axis_b` (base frame; default the axis of the current
        grasp, else the base's forward axis)."""
        from owb.scripts.lemon_tart_reference import grip_R

        Rb = self.d.base_R()
        if axis_b is None:
            axis_b = getattr(self, "_nav_axis_b", None) if self.nav_holding() is not None else None
        a = np.array([1.0, 0.0, 0.0]) if axis_b is None else np.array([axis_b[0], axis_b[1], 0.0])
        return grip_R([0.0, 0.0, -1.0], Rb @ a)

    def nav_carry_pose(self):
        """The held pan or card high and tucked over the front of the base."""
        d = self.d
        Rb = d.base_R()
        p = d.base_pos() + Rb @ np.array([CARRY_REL[0], CARRY_REL[1], 0.0])
        p[2] = CARRY_Z
        up = d.eef_pos().copy()
        if up[2] < CARRY_Z - 0.05:
            up[2] = CARRY_Z
            d.arm_line(up, d.goal_R, speed=0.012, max_steps=60, tol=0.02, quiet=True)
        return d.arm_line(p, self.nav_carry_R(), speed=0.012, max_steps=90, tol=0.02, quiet=True)

    def nav_push_pose(self):
        """Empty hand folded back over the base (at most 0.105 m forward of the base centre, the base's
        front 0.15 m): driving into a door, the base front meets it first."""
        d = self.d
        Rb = d.base_R()
        p = d.base_pos() + np.array([0.0, 0.0, 0.75])
        super().home()
        return d.arm_to(p, Rb @ self.home_R, max_steps=120, tol=0.02, rot_tol=0.1, quiet=True)

    def nav_rest_arm(self):
        """Arm at rest (empty) or in the carry pose, torso down, before the base moves."""
        if self.nav_holding() is not None:
            self.nav_carry_pose()
        else:
            super().home()
        if self.d.torso() > 0.01:
            self.lower_torso()

    # ---- the planner ----
    def nav_map(self, ignore=()):
        return NavMap(self.env, carrying=self.nav_holding() is not None, ignore=ignore)

    def nav_goto(self, xy, yaw, tol=0.02, tries=3):
        """Plan a collision-free base path to (xy, yaw) and drive it. Raises Failed if there is none."""
        from owb.scripts.lemon_tart_reference import Failed

        d = self.d
        xy = np.asarray(xy, float)
        if np.linalg.norm(d.base_pos()[:2] - xy) < tol + 0.01 and abs(_wrap(yaw - d.base_yaw())) < 0.04:
            return True
        self.nav_rest_arm()
        vmax = 0.30 if self.nav_holding() is not None else 0.55  # m/s
        for attempt in range(tries):
            if np.linalg.norm(d.base_pos()[:2] - xy) < tol + 0.01 and abs(_wrap(yaw - d.base_yaw())) < 0.04:
                return True
            t = time.time()
            m = self.nav_map()
            segs = m.plan(d.base_pos()[:2], d.base_yaw(), xy, yaw)
            self.nav_plan_seconds = getattr(self, "nav_plan_seconds", 0.0) + time.time() - t
            if segs is None:
                raise Failed(f"no collision-free base path from {np.round(d.base_pos()[:2], 2)} to {np.round(xy, 2)} "
                             f"({m.why})")
            done = True
            a = d.base_pos()[:2].copy()  # start of the current straight leg (the centre)
            for n, seg in enumerate(segs):
                last = n == len(segs) - 1
                if seg[0] == "turn":
                    ok = self.nav_turn(seg[1], vmax=0.6 if self.nav_holding() is not None else 0.8)
                    a = d.base_pos()[:2].copy()
                else:
                    ok = self.nav_follow(a, seg[1], seg[2], vmax=vmax, tol=tol if last else 0.02)
                    a = np.asarray(seg[1], float)
                if not ok:
                    d.say(f"nav: segment {n} {seg[0]} did not get there (base at {np.round(d.base_pos()[:2], 3)}); replanning")
                    done = False
                    break
            if done:
                return True
        raise Failed(f"base did not reach {np.round(xy, 2)} (it is at {np.round(d.base_pos()[:2], 3)})")

    def nav_cmd(self, v_world, w):
        """One step with a world-frame centre velocity (m/s) and a yaw rate, the deadband added per
        axis; the arm goal rides with the base (set by the caller)."""
        d = self.d
        vb = d.base_R()[:2, :2].T @ np.asarray(v_world, float)
        c = np.where(np.abs(vb) > 0.004, np.sign(vb) * (BASE_DEADBAND + np.abs(vb)), 0.0)
        d.step(base=(float(c[0]), float(c[1]), float(w)))

    def nav_follow(self, a, b, yaw, vmax=0.55, tol=0.03, max_steps=900, stall=60):
        """Drive the centre along the straight leg a -> b holding `yaw`: speed along the leg slowing
        to the end, a pull back onto the line across it. Returns True if it got within tol of b."""
        d = self.d
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L if L > 1e-6 else np.zeros(2)
        pb, Rb = d.base_pos(), d.base_R()
        rel_p, rel_R = Rb.T @ (d.goal_pos - pb), Rb.T @ d.goal_R
        hist, ok = [], False
        for it in range(max_steps):
            pb, Rb = d.base_pos(), d.base_R()
            p = pb[:2]
            if np.linalg.norm(b - p) < tol and abs(_wrap(yaw - d.base_yaw())) < 0.04:
                ok = True
                break
            hist.append(p.copy())
            if len(hist) > stall and np.linalg.norm(hist[-1] - hist[-stall]) < 0.01:
                d.say(f"nav: stuck at {np.round(p, 3)} on the way to {np.round(b, 3)}")
                break
            s_ = float((p - a) @ t)
            rem = L - s_
            foot = a + np.clip(s_, 0.0, L) * t
            cross = foot - p
            along = t * float(np.clip(0.04 + 1.2 * rem, -vmax, vmax)) if rem > 0.5 * tol else np.zeros(2)
            if np.linalg.norm(b - p) < 0.06:  # the last few cm: straight at the end point
                along, cross = 1.2 * (b - p), np.zeros(2)
            v = along + np.clip(2.5 * cross, -0.15, 0.15)
            w = float(np.clip(1.5 * _wrap(yaw - d.base_yaw()), -0.5, 0.5))
            d.goal_pos, d.goal_R = pb + Rb @ rel_p, Rb @ rel_R
            self.nav_cmd(v, w)
        d.goal_pos, d.goal_R = d.base_pos() + d.base_R() @ rel_p, d.base_R() @ rel_R
        d.wait(2)
        return ok or (np.linalg.norm(b - d.base_pos()[:2]) < 1.5 * tol and abs(_wrap(yaw - d.base_yaw())) < 0.06)

    def nav_turn(self, yaw, vmax=0.8, tol=0.03, max_steps=300):
        """Turn in place about the base's pivot (yaw command only, the arm riding along)."""
        d = self.d
        pb, Rb = d.base_pos(), d.base_R()
        rel_p, rel_R = Rb.T @ (d.goal_pos - pb), Rb.T @ d.goal_R
        ok = False
        for it in range(max_steps):
            ey = _wrap(yaw - d.base_yaw())
            if abs(ey) < tol:
                ok = True
                break
            w = float(np.sign(ey) * min(vmax, 0.12 + 1.5 * abs(ey)))
            pb, Rb = d.base_pos(), d.base_R()
            d.goal_pos, d.goal_R = pb + Rb @ rel_p, Rb @ rel_R
            d.step(base=(0.0, 0.0, w))
        d.goal_pos, d.goal_R = d.base_pos() + d.base_R() @ rel_p, d.base_R() @ rel_R
        d.wait(2)
        return ok or abs(_wrap(yaw - d.base_yaw())) < 2 * tol

    # ---- doors ----
    def nav_side(self, door):
        """-1 if the base centre is on the kitchen side of `door`'s wall, +1 on the room side."""
        g = world.door_geometry(door)
        u = float((self.d.base_pos()[:2] - g["origin"]) @ g["u"])
        return -1 if u < -0.5 * world.WALL_DEPTH else 1

    def nav_door_pose(self, door, u, facing_u):
        """World xy on `door`'s axis at u (from the room-side face) and the yaw facing +u (facing_u > 0) or -u."""
        g = world.door_geometry(door)
        xy = g["origin"] + u * g["u"]
        yaw = g["room_yaw"] if facing_u > 0 else _wrap(g["room_yaw"] + np.pi)
        return xy, yaw

    def nav_room_of(self, xy):
        return world.room_at(xy, self.env.room_by_door, None)

    def nav_drive_line(self, xy, yaw, vmax=0.6, max_steps=900, stall=50):
        """Drive the base straight to xy holding `yaw`, pushing whatever is in the way (a door).
        The arm goal rides with the base. Returns True if it got there."""
        d = self.d
        xy = np.asarray(xy, float)
        pb, Rb = d.base_pos(), d.base_R()
        rel_p, rel_R = Rb.T @ (d.goal_pos - pb), Rb.T @ d.goal_R
        hist = []
        reached = False
        for it in range(max_steps):
            pb, Rb = d.base_pos(), d.base_R()
            e = Rb.T @ np.array([xy[0] - pb[0], xy[1] - pb[1], 0.0])
            n = float(np.linalg.norm(e[:2]))
            if n < 0.03:
                reached = True
                break
            hist.append(pb[:2].copy())
            if len(hist) > stall and np.linalg.norm(hist[-1] - hist[-stall]) < 0.01:
                break
            v = e[:2] / n * min(vmax, 0.27 + 1.5 * n)
            w = float(np.clip(1.5 * _wrap(yaw - d.base_yaw()), -0.5, 0.5))
            d.goal_pos, d.goal_R = pb + Rb @ rel_p, Rb @ rel_R
            d.step(base=(float(v[0]), float(v[1]), w))
        d.goal_pos, d.goal_R = d.base_pos() + d.base_R() @ rel_p, d.base_R() @ rel_R
        d.wait(3)
        return reached or float(np.linalg.norm(d.base_pos()[:2] - xy)) < 0.06

    def pass_door(self, door):
        """Through `door` to the other side, stopping clear of its swing. Empty-handed the base drives
        through front first and its front pushes a closed door open; holding a pan or a card it turns
        round and backs through, the base's rear pushing, the load high and tucked over the front of the
        base. A door already open past NAV_DOOR_WIDE is just driven through (forward). Returns a record."""
        from owb.scripts.lemon_tart_reference import Failed

        env, d = self.env, self.d
        side = self.nav_side(door)
        to = -side
        holding = self.nav_holding()
        angle0 = float(env.door_angles()[door])
        wide = abs(angle0) >= NAV_DOOR_WIDE
        want = world.KITCHEN if to < 0 else env.room_by_door[door]
        end_xy, fwd_yaw = self.nav_door_pose(door, PASS_END_U[to], to)
        rec = dict(door=door, start_angle=round(angle0, 3), holding=holding, mode=None)
        if wide:
            try:
                self.nav_goto(end_xy, fwd_yaw)
                rec["mode"] = "drive (open)"
            except Failed as exc:
                d.say(f"pass: {exc}; driving straight through instead")
        if rec["mode"] is None:
            backward = holding is not None
            yaw = _wrap(fwd_yaw + np.pi) if backward else fwd_yaw
            nav = self.nav_map(ignore=self.nav_door_geoms(door))
            start = None
            for us in (PASS_START_U, 1.15, 1.45, 1.0, 1.6):
                xy, _ = self.nav_door_pose(door, side * us, to)
                if nav.free_at(xy, yaw):
                    start = xy
                    break
            if start is None:
                raise Failed(f"no free stance in front of {door}")
            self.nav_goto(start, yaw)
            if backward:
                self.nav_rest_arm()
            else:
                self.nav_push_pose()
            ok = self.nav_drive_line(end_xy, yaw, vmax=0.45 if holding else 0.6)
            if not ok:  # back off along the axis and push once more
                d.say(f"pass: stuck at {np.round(d.base_pos()[:2], 3)}, door at {env.door_angles()[door]:.2f} rad; again")
                back = d.base_pos()[:2] - 0.25 * (end_xy - start) / np.linalg.norm(end_xy - start)
                self.nav_drive_line(back, yaw, vmax=0.4, max_steps=200)
                ok = self.nav_drive_line(end_xy, yaw, vmax=0.45 if holding else 0.6)
            rec["mode"] = "backward push" if backward else "forward push"
            if not ok:
                raise Failed(f"could not get through {door} (base at {np.round(d.base_pos()[:2], 3)}, "
                             f"door at {env.door_angles()[door]:.2f} rad)")
        room = self.nav_room_of(d.base_pos()[:2])
        rec.update(room=room, end_angle=round(float(env.door_angles()[door]), 3),
                   base=np.round(d.base_pos()[:2], 3).tolist())
        if room != want:
            raise Failed(f"after passing {door} the base is in {room}, not {want}")
        if holding is not None and self.nav_holding() is None:
            raise Failed(f"the {holding} was lost on the way through {door}")
        return rec

    def nav_door_stance(self, door):
        """A free stance on this side of `door`, facing it: on its axis PASS_START_U out if that is
        clear, else further out or a little to one side (a door left open towards this side takes up
        the axis near the wall). Raises Failed if none is."""
        from owb.scripts.lemon_tart_reference import Failed

        side = self.nav_side(door)
        g = world.door_geometry(door)
        m = self.nav_map()
        for u in (PASS_START_U, 1.45, 1.6, 1.8, 2.0, 1.15):
            for v in (0.0, 0.15, -0.15, 0.3, -0.3):
                xy, yaw = self.nav_door_pose(door, side * u, -side)
                xy = xy + v * g["v"]
                if m.free_at(xy, yaw):
                    return xy, yaw
        raise Failed(f"no free stance in front of {door}")

    def nav_door_geoms(self, door):
        """Geom ids of a room door's panel and handles (left out of the map for the straight push)."""
        m = self.env.sim.model._model
        import mujoco

        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, door)
        return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]

    # ---- the table ----
    def nav_seats(self):
        return world.living_room_seats(self.env.room_by_door)

    def seat_outward(self, seat):
        d, _ = gprep.GuestPrepKit._seat_outward(self.env.room_by_door, seat)
        return np.asarray(d, float)

    def table_stance(self, seat):
        """Base (xy, yaw) facing `seat`'s placemat from outside the table: centre TABLE_GAP out from
        the table edge, on the line through the placemat centre."""
        s = self.nav_seats()[seat]
        out = self.seat_outward(seat)
        xy = np.asarray(s["mat"], float) + out * (world.PLACEMAT["inset"] + TABLE_GAP)
        return xy, float(np.arctan2(-out[1], -out[0]))

    def nearest_seat(self, xy):
        seats = self.nav_seats()
        return min(seats, key=lambda s: float(np.linalg.norm(np.asarray(seats[s]["mat"]) - np.asarray(xy)[:2])))

    def nav_goto_seat(self, seat):
        xy, yaw = self.table_stance(seat)
        self.nav_goto(xy, yaw)
        return xy, yaw

    def card_spot(self, seat):
        """Where a name card stands at `seat` (its reset pose), world xyz."""
        return np.asarray(self.env.prep.slots[f"name_card_{seat.rsplit('_', 1)[-1]}"], float)

    # ---- grasping from above ----
    def nav_pinch(self, name, point, lift, check_z=0.6, axis_b=(1.0, 0.0), open_to=None):
        """Top-down pinch at `point` (world), the fingers opening along `axis_b` (base frame); lift by
        `lift`. Returns True if `name` came up with the fingers."""
        d = self.d
        R = self.nav_carry_R(axis_b)
        self._nav_axis_b = tuple(axis_b)
        z0 = float(d.obj_pos(name)[2])
        d.set_gripper(False, steps=6)
        if open_to:
            self.open_fingers_to(open_to, steps=12)
        d.arm_to(point + np.array([0.0, 0.0, 0.10]), R, max_steps=160, tol=0.015, rot_tol=0.08, quiet=True)
        d.arm_line(point, R, speed=0.006, max_steps=60, tol=0.004, quiet=True)
        w = d.set_gripper(True)
        d.arm_line(d.eef_pos() + np.array([0.0, 0.0, lift]), R, speed=0.006, max_steps=50, tol=0.005, quiet=True)
        up = float(d.obj_pos(name)[2]) - z0
        d.say(f"pinch {name}: fingers {1000 * w:.1f} mm, lifted {1000 * up:.0f} mm")
        return w > 0.003 and up > check_z * lift

    def nav_release(self, name, target, max_drop=0.10):
        """Lower the held `name` until its origin is at `target` (world) or it stops going down, let go,
        and take the hand straight up and away."""
        d = self.d
        R = d.goal_R.copy()
        off = d.obj_pos(name) - d.eef_pos()
        hand = np.asarray(target, float) - off
        # over the spot first, high enough to clear a standing name card (0.08 m), then straight down
        high = hand + np.array([0.0, 0.0, 0.13])
        high[2] = max(high[2], min(d.eef_pos()[2], hand[2] + 0.25))
        d.arm_to(high, R, max_steps=160, tol=0.01, rot_tol=0.08, quiet=True)
        d.arm_line(hand + np.array([0.0, 0.0, 0.05]), R, speed=0.008, max_steps=60, tol=0.008, quiet=True)
        last, still = float(d.obj_pos(name)[2]), 0
        for _ in range(int((0.05 + max_drop) / 0.002)):
            d.goal_pos = d.goal_pos + np.array([0.0, 0.0, -0.002])
            d.step()
            z = float(d.obj_pos(name)[2])
            still = still + 1 if z > last - 0.0004 else 0
            last = z
            if still >= 5 or z <= target[2] - 0.002:
                break
        d.hold_here()
        d.set_gripper(False)
        d.wait(4)
        d.arm_line(d.eef_pos() + np.array([0.0, 0.0, 0.10]), R, speed=0.012, max_steps=40, tol=0.02, quiet=True)
        self._nav_held = None

    def nav_level(self, name):
        """Tilt of `name` from upright, degrees."""
        return float(np.degrees(np.arccos(np.clip(self.d.obj_R(name)[2, 2], -1.0, 1.0))))

    # ---- name cards ----
    def take_card(self, card):
        """From the table stance nearest the card, pinch it from above and lift it 5 cm (a pickup
        the environment reads as held), then into the carry pose."""
        from owb.scripts.lemon_tart_reference import Failed

        d = self.d
        seat = self.nearest_seat(d.obj_pos(card))
        self.nav_goto_seat(seat)
        self.lower_torso()
        for attempt in range(2):
            p = d.obj_pos(card)
            if self.nav_pinch(card, p + np.array([0.0, 0.0, 0.015]), lift=0.05):
                self._nav_held = card
                self._nav_card_from = seat
                d.arm_line(d.eef_pos() + np.array([0.0, 0.0, 0.05]), d.goal_R, speed=0.012, max_steps=30,
                           tol=0.02, quiet=True)
                return seat
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0.0, 0.0, 0.08]), d.goal_R, speed=0.012, max_steps=40, tol=0.02,
                       quiet=True)
        raise Failed(f"could not pick up {card} (it is at {np.round(d.obj_pos(card), 3)})")

    def read_card(self, card):
        """The card's text as the environment shows it (held, in the living room, within 5 s of the
        pickup); if the text has cleared while it is held, set it down and pick it up again."""
        d = self.d
        if self.nav_holding() != card:
            self.take_card(card)
        text = self.env.read_name_card()
        if text is None and self.nav_room_of(d.base_pos()[:2]) == "living room":
            seat = getattr(self, "_nav_card_from", None) or self.nearest_seat(d.obj_pos(card))
            self.put_card(card, seat)
            self.take_card(card)
            text = self.env.read_name_card()
        return text

    def put_card(self, card, seat):
        """Stand the held card at `seat`'s card spot, upright, and take the hand away."""
        from owb.scripts.lemon_tart_reference import Failed

        d = self.d
        if self.nav_holding() != card:
            self.take_card(card)
        self.nav_goto_seat(seat)
        self.lower_torso()
        self.nav_release(card, self.card_spot(seat) + np.array([0.0, 0.0, 0.001]))
        super().home()
        st = self.env._sense_flow()["cards"][card]
        if not st["upright"] or np.linalg.norm(d.obj_pos(card)[:2] - self.card_spot(seat)[:2]) > 0.08:
            raise Failed(f"{card} did not end up standing at {seat}: at {np.round(d.obj_pos(card), 3)}, "
                         f"upright {st['upright']}")
        return st

    # ---- tart pans ----
    def pan_radius(self, name):
        return 0.5 * float(self.env.objects[name].size[0])

    def take_pan(self, name):
        """Pick a tart pan up (from a kitchen counter or the living-room table) by its wall nearest the
        robot and hold it in the carry pose."""
        from owb.scripts.lemon_tart_reference import Failed

        d, env = self.d, self.env
        p = d.obj_pos(name)
        room = self.nav_room_of(p[:2])
        if room == "living room":
            self.nav_goto_seat(self.nearest_seat(p))
        elif room == world.KITCHEN:
            if self.nav_room_of(d.base_pos()[:2]) != world.KITCHEN or d.base_pos()[1] < self.LANE_Y - 0.25:
                self.nav_goto((float(np.clip(p[0], 0.6, 4.45)), self.LANE_Y), np.pi / 2)
            super().home()
            self.lower_torso()
            self.drive(float(p[0]), self.STANCE_Y)
        else:
            raise Failed(f"the {name} is not on a counter or the table")
        self.lower_torso()
        r = self.pan_radius(name)
        for attempt in range(3):
            p = d.obj_pos(name)
            axis_b, axis = self.pan_grip_axis(name)
            grip = p + (r - (0.0035, 0.006, 0.002)[attempt]) * axis + np.array([0.0, 0.0, 0.006])
            # the hand turned the same way for either side wall (the other way round the wrist runs out of range)
            hand_b = (0.0, 1.0) if abs(axis_b[1]) > 0.5 else (1.0, 0.0)
            # a filled pan with the fingers open only PAN_FILLED_OPEN: open full width (8 cm) the
            # inner finger comes down 4 cm in from the wall, on the filling (scout Z7, 268)
            open_to = PAN_FILLED_OPEN if self.pan_fillings(name) else None
            if self.nav_pinch(name, grip, lift=PAN_LIFT, axis_b=hand_b, open_to=open_to):
                self._nav_held = name
                self.nav_carry_pose()
                if self.nav_holding() == name:
                    return True
            d.set_gripper(False)
            d.arm_line(d.eef_pos() + np.array([0.0, 0.0, 0.08]), d.goal_R, speed=0.012, max_steps=40, tol=0.02,
                       quiet=True)
        raise Failed(f"could not pick up the {name} (it is at {np.round(d.obj_pos(name), 3)})")

    def pan_fillings(self, name):
        """Where the fillings in tart pan `name` lie (xy), after the afternoon's tips."""
        sim = self.env.sim
        return [np.array(sim.data.body_xpos[sim.model.body_name2id(k)][:2], float)
                for k, v in self.env._sense_flow()["lumps"].items() if k.startswith("filling") and v == name]

    def pan_grip_axis(self, name):
        """Which wall of the pan to pinch: the left, right or near one (base frame), whichever leaves
        the outer finger (opened 4.5 cm past the wall) furthest from every other loose object, the
        side walls first on a tie (they need no extra reach; the near wall is last, since at a seat the
        name card stands just outside it). Returns (axis in the base frame, world)."""
        d, env = self.d, self.env
        p = d.obj_pos(name)[:2]
        Rb = d.base_R()[:2, :2]
        r = self.pan_radius(name)
        others = []
        for n, obj in env.objects.items():
            if n == name:
                continue
            try:
                q = d.obj_pos(n)
            except Exception:
                continue
            if abs(q[2] - d.obj_pos(name)[2]) > 0.15 or np.linalg.norm(q[:2] - p) > 0.4:
                continue
            size = getattr(obj, "size", None)
            h = 0.5 * float(max(size[0], size[1])) if size is not None and len(size) >= 2 else 0.03
            others.append((q[:2], h))
        # the pan's filling (after the afternoon's tips): the inner finger comes down some 2-3 cm in
        # from the pinched wall, and on the wall nearest the filling it landed on the filling and
        # the pan did not come up (lifted 0 mm, six pinches: scout Z7, take(tart_pan_1) at 268)
        fills = self.pan_fillings(name)
        best = None
        for k, ab in enumerate(((0.0, 1.0), (0.0, -1.0), (-1.0, 0.0))):
            a = Rb @ np.array(ab)
            finger = p + (r + 0.045) * a
            clear = min((float(np.linalg.norm(q - finger)) - h for q, h in others), default=1.0)
            score = min(clear, 0.05) - (0.001 * k if k < 2 else 0.03)
            for f in fills:
                # how far in from this wall the filling's edge (its half side 2.2 cm) comes
                inner = r - (float((f - p) @ a) + PAN_FILLING_HALF)
                if inner < PAN_INNER_FINGER:
                    score -= 0.1 + (PAN_INNER_FINGER - inner)
            if best is None or score > best[0]:
                best = (score, ab, a)
        _, ab, a = best
        return ab, np.array([a[0], a[1], 0.0])

    def serve_pan(self, name, seat):
        """Set the held tart pan down level on `seat`'s placemat from that seat's table stance."""
        from owb.scripts.lemon_tart_reference import Failed

        d, env = self.d, self.env
        if self.nav_holding() != name:
            self.take_pan(name)
        self.nav_goto_seat(seat)
        self.lower_torso()
        s = self.nav_seats()[seat]
        target = np.array([s["mat"][0], s["mat"][1], s["top"] - env.objects[name].bottom_offset[2] + 0.004])
        self.nav_release(name, target)
        super().home()
        d.wait(6)
        st = env._sense_flow()
        on = st["on_mat"].get(name)
        tilt = self.nav_level(name)
        if on != seat or tilt > 5.0:
            raise Failed(f"the {name} is not level on {seat}'s placemat: on {on}, tilted {tilt:.1f} deg, "
                         f"at {np.round(d.obj_pos(name), 3)}")
        return dict(on_mat=on, tilt_deg=round(tilt, 2),
                    off_centre_mm=round(1000 * float(np.linalg.norm(d.obj_pos(name)[:2] - np.asarray(s["mat"]))), 1))

    def set_down_pan(self, name, xy, floor_z):
        """Set the held pan down on a kitchen worktop at xy (from the counter stance)."""
        d = self.d
        if self.nav_room_of(d.base_pos()[:2]) != world.KITCHEN or d.base_pos()[1] < self.LANE_Y - 0.25:
            self.nav_goto((float(np.clip(xy[0], 0.6, 4.45)), self.LANE_Y), np.pi / 2)
        self.nav_carry_pose()
        off = d.obj_pos(name) - d.eef_pos()
        self.drive(float(xy[0] - off[0]), self.STANCE_Y)
        self.lower_torso()
        self.nav_release(name, np.array([xy[0], xy[1], floor_z - self.env.objects[name].bottom_offset[2] + 0.004]))
        super().home()


def nav_chef_class():
    from owb.scripts.lemon_tart_full import FullChef

    return type("NavChef", (GuestNav, FullChef), {})


# ---------------------------------------------------------------- the skills mixin
NAV_ITEM_NAMES = dict({n: "tart pan" for n in gprep.TART_PANS}, **{n: "name card" for n in gprep.NAME_CARDS})
NAV_WHILE_HOLDING = ("goto", "pass", "put", "read", "rotate", "move", "wait", "take")


class NavTargetsMixin:
    """Adds the doors, the seats (placemats), the name cards and the other tart pans to the lemon
    tart's target listing, and makes visibility respect rooms: a target in another room is in view
    only through a door open past DOOR_OPENED, with the sight line through its doorway."""

    SEE_THROUGH = world.DOOR_OPENED

    def __init__(self, env, chef):
        super().__init__(env, chef)
        self.nav_extend()

    def nav_extend(self):
        """Give the doors, seats, cards and pans an id if the base listing has none for them."""
        extra = [("item", n) for n in gprep.TART_PANS + gprep.NAME_CARDS]
        extra += [("door", d) for d in world.DOORS] + [("seat", s["name"]) for s in world.seats()]
        for key in extra:
            if key not in self.ids:
                i = max(self.by_id) + 1
                self.by_id[i] = key
                self.ids[key] = i

    def kind(self, key):
        cls, name = key
        if cls == "door":
            return "door"
        if cls == "seat":
            return f"placemat ({world.SEAT_COLOURS[int(name.rsplit('_', 1)[-1])]})"
        if cls == "item" and name in NAV_ITEM_NAMES:
            return NAV_ITEM_NAMES[name]
        return super().kind(key)

    def _base_room(self):
        return getattr(self.env, "base_room", None) or world.room_at(self.chef.d.base_pos()[:2], self.env.room_by_door)

    def point(self, key):
        cls, name = key
        d = self.chef.d
        if cls == "door":
            g = world.door_geometry(name)
            side = self.chef.nav_side(name)
            u = -world.WALL_DEPTH if side < 0 else 0.0
            xy = g["origin"] + u * g["u"]
            return np.array([xy[0], xy[1], 1.0])
        if cls == "seat":
            s = world.living_room_seats(self.env.room_by_door)[name]
            return np.array([s["mat"][0], s["mat"][1], s["top"]])
        if cls == "item" and name in self.env.objects:
            p = d.obj_pos(name)
            if name in gprep.NAME_CARDS and name in getattr(self.env, "cleared_cards", ()):
                return None
            return p
        return super().point(key)

    def room_visible(self, p):
        """Is point p in the base's room, or seen from it through an open doorway?"""
        rooms = self.env.room_by_door
        here = self._base_room()
        there = world.room_at(p[:2], rooms, None)
        if there is None or there == here:
            return True
        angles = self.env.door_angles()
        pb = self.chef.d.base_pos()[:2]
        for door, room in rooms.items():
            if {here, there} != {world.KITCHEN, room} or abs(angles[door]) < self.SEE_THROUGH:
                continue
            g = world.door_geometry(door)
            ua = float((pb - g["origin"]) @ g["u"]) + 0.5 * world.WALL_DEPTH
            ub = float((p[:2] - g["origin"]) @ g["u"]) + 0.5 * world.WALL_DEPTH
            if ua * ub >= 0:
                continue
            t = ua / (ua - ub)
            v = float(((pb + t * (p[:2] - pb)) - g["origin"]) @ g["v"])
            if abs(v) < 0.5 * world.OPENING_WIDTH - 0.05:
                return True
        return False

    def visible(self, key):
        from owb.bench.baselines.lemon_tart_skills import VIEW_RANGE

        p = self.point(key)
        if p is None:
            return False
        cls, name = key
        if cls == "door":
            here = self._base_room()
            return (here in (world.KITCHEN, self.env.room_by_door[name])
                    and np.linalg.norm((p - self.chef.d.base_pos())[:2]) <= VIEW_RANGE)
        if not self.room_visible(p):
            return False
        if cls == "seat":
            return np.linalg.norm((p - self.chef.d.base_pos())[:2]) <= VIEW_RANGE
        return super().visible(key)


def nav_targets_class():
    from owb.bench.baselines.lemon_tart_skills import Targets

    return type("NavTargets", (NavTargetsMixin, Targets), {})


class GuestNavSkills:
    """Skill handlers for doors, name cards and serving. Mix in before the kitchen's skills,
    `class GuestSkillsFull(GuestNavSkills, GuestSkills)` (GuestSkills' construction hooks: the chef
    becomes GuestNav over its chef class, the targets NavTargetsMixin over its targets class), or
    before the lemon tart's own Skills (`nav_skills_class()`, what the checks here use: GuestNav
    over FullChef, built here). Anything not about doors, cards, seats or a held pan goes on to the
    next class."""

    chef_class = None  # without construction hooks: default GuestNav over FullChef
    targets_class = None  # without construction hooks: default NavTargetsMixin over Targets

    def __init__(self, env, **kw):
        if hasattr(super(), "make_driver"):  # GuestSkills builds driver, chef and targets through hooks
            super().__init__(env, **kw)
            return
        # the lemon tart's Skills.__init__ would build its own FullChef: build ours instead
        self.env = env
        self.driver = make_driver(env, verbose=kw.get("verbose", False))
        self.chef = self.make_chef(self.driver)
        self.targets = self.make_targets()
        self.last_error = None

    def make_chef(self, driver, chef_class=None):
        if hasattr(super(), "make_chef"):
            if chef_class is None:
                from owb.scripts.guest_dessert_full import GuestChef

                chef_class = GuestChef
            if not issubclass(chef_class, GuestNav):
                chef_class = type("Nav" + chef_class.__name__, (GuestNav, chef_class), {})
            return super().make_chef(driver, chef_class=chef_class)
        return (chef_class or self.chef_class or nav_chef_class())(driver)

    def make_targets(self):
        if hasattr(super(), "make_targets"):
            t = super().make_targets()
            if not isinstance(t, NavTargetsMixin):
                t.__class__ = type("Nav" + type(t).__name__, (NavTargetsMixin, type(t)), {})
                t.nav_extend()
            return t
        return (self.targets_class or nav_targets_class())(self.env, self.chef)

    def run(self, action):
        held = self.chef.nav_holding()
        if held is not None and action["skill"] not in NAV_WHILE_HOLDING:
            self.last_error = f"refused: hand full ({held})"
            return [f"{action['skill']}: the hand is full"]
        return super().run(action)

    def _refused(self, message):
        from owb.bench.baselines.lemon_tart_skills import Refused

        return Refused(message)

    def _item_room(self, name):
        return world.room_at(self.driver.obj_pos(name)[:2], self.env.room_by_door, None)

    # ---- pass ----
    def do_pass(self, action):
        key = self._target(action["target"], "door")
        self.chef.pass_door(key[1])
        return [f"pass: done; now in the {self.env.base_room}"]

    # ---- goto, routed ----
    def do_goto(self, action):
        key = self._target(action["target"])
        cls, name = key
        chef, d = self.chef, self.driver
        if cls == "door":
            chef.nav_goto(*chef.nav_door_stance(name))
            return
        if cls == "seat":
            chef.nav_goto_seat(name)
            return
        p = self.targets.point(key)
        room = world.room_at(p[:2], self.env.room_by_door, None)
        if room == "living room":
            chef.nav_goto_seat(chef.nearest_seat(p))
            return
        if room == world.KITCHEN or room is None:
            here = chef.nav_room_of(d.base_pos()[:2])
            if here != world.KITCHEN or d.base_pos()[1] < chef.LANE_Y - 0.25:
                chef.nav_goto((float(np.clip(p[0], 0.6, 4.45)), chef.LANE_Y), np.pi / 2)
            if chef.nav_holding() is not None:
                chef.drive(float(p[0]), chef.STANCE_Y)
                return
            return super().do_goto(action)
        # something in another room: stand on the door's axis inside it, facing in
        door = next(dr for dr, r in self.env.room_by_door.items() if r == room)
        xy, yaw = chef.nav_door_pose(door, PASS_END_U[1], 1)
        chef.nav_goto(xy, yaw)

    # ---- take / read / put ----
    def do_take(self, action):
        key = self._target(action["target"], "item", "half")
        name = key[1]
        held = self.chef.nav_holding()
        if held is not None:
            raise self._refused("the hand is full")
        if name in gprep.NAME_CARDS:
            if self._item_room(name) != "living room" or self.driver.obj_pos(name)[2] < 0.6:
                raise self._refused("it cannot be reached")
            self.chef.take_card(name)
            return
        if name in gprep.TART_PANS and self._pan_loose(name):
            self.chef.take_pan(name)
            return
        return super().do_take(action)

    def _pan_loose(self, name):
        """On the living-room table, or out on a kitchen worktop (not in any container)."""
        if self._item_room(name) == "living room":
            return self.driver.obj_pos(name)[2] > 0.6
        st = self.env._sense_flow()
        return (not st["inside"].get(name) and name in (st["on_counter"] | st["on_stove"])
                and self._where(name) == "out")

    def do_read(self, action):
        key = self._target(action["target"], "item")
        if key[1] not in gprep.NAME_CARDS:
            if self.chef.nav_holding() is not None:
                raise self._refused("the hand is full")
            return super().do_read(action)
        held = self.chef.nav_holding()
        if held is not None and held != key[1]:
            raise self._refused("the hand is full")
        if held is None and self._item_room(key[1]) != "living room":
            raise self._refused("it cannot be reached")
        text = self.chef.read_card(key[1])
        if text is None:
            return ["read: nothing could be read"]
        return [f'read: the card says "{text}"']

    def do_put(self, action):
        key = self._target(action["target"], "item", "half")
        dest = self._target(action["destination"])
        name = key[1]
        held = self.chef.nav_holding()
        if held is not None and held != name:
            raise self._refused("the hand is full")
        if dest[0] == "seat":
            if name in gprep.NAME_CARDS:
                if held is None and self._item_room(name) != "living room":
                    raise self._refused("it cannot be reached")
                self.chef.put_card(name, dest[1])
                return
            if name in gprep.TART_PANS:
                if held is None and not self._pan_loose(name):
                    raise self._refused("take it out first")
                self.chef.serve_pan(name, dest[1])  # a wrong seat gets the same "done"
                return
            raise self._refused("it does not go there")
        if held is not None:
            if name in gprep.NAME_CARDS:
                raise self._refused("it does not go there")
            # a held pan goes down on its counter spot first; the kitchen skills take it from there
            spot = self.chef.SPOTS.get(name, self.chef.SPOTS["tart_pan"])
            self.chef.set_down_pan(name, spot, self.chef.COUNTER_Z)
        return super().do_put(action)


def nav_skills_class():
    from owb.bench.baselines.lemon_tart_skills import Skills

    return type("NavSkills", (GuestNavSkills, Skills), {})


# ---------------------------------------------------------------- checks
KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")
# bare worktop (layout 001, counter top at z 0.92): x 0.3-0.7, 1.8-2.2 and 3.6-4.2; the pans are posed 2 x 2 on
# the stretch nearest the living-room door
COUNTER_PANS = {"door_left": (0.40, 0.52), "door_front": (1.92, 2.04), "door_right": (3.75, 3.87)}
COUNTER_PAN_Y = (-0.40, -0.52)


def make_env(seed):
    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(seed=seed, **KW)
    env.reset()
    return env


def plan_check(seed):
    """Planner only: paths from the start pose to each door stance (both sides) and each table stance."""
    env = make_env(seed)
    sk = nav_skills_class()(env)
    chef, d = sk.chef, sk.driver
    out = {"seed": seed, "doors": dict(env.room_by_door)}
    t = time.time()
    m = chef.nav_map()
    out["map_seconds"] = round(time.time() - t, 2)
    pb, yaw = d.base_pos()[:2], d.base_yaw()
    res = {}
    for door in world.DOORS:
        for side in (-1, 1):
            for name, u, f in (("start", side * PASS_START_U, -side), ("end", PASS_END_U[side], side)):
                xy, y = chef.nav_door_pose(door, u, f)
                t = time.time()
                segs = m.plan(pb, yaw, xy, y) if side < 0 else None
                res[f"{door}/{'kitchen' if side < 0 else 'room'}/{name}"] = dict(
                    free=m.free_at(xy, y), plan=None if side > 0 else (segs is not None),
                    segments=None if segs is None else len(segs), seconds=round(time.time() - t, 2))
    # with the living-room door wide open, from the start to each seat
    door = env.living_room_door()
    g = world.door_geometry(door)
    world.set_door(env, door, g["into_room"] * 1.55)
    m = chef.nav_map()
    for seat in chef.nav_seats():
        xy, y = chef.table_stance(seat)
        t = time.time()
        segs = m.plan(pb, yaw, xy, y)
        res[f"seat/{seat}"] = dict(free=m.free_at(xy, y), plan=segs is not None,
                                   segments=None if segs is None else len(segs), seconds=round(time.time() - t, 2))
    world.set_door(env, door, 0.0)
    out["plans"] = res
    print(json.dumps(out))
    return out


class Check:
    """Runs skills through GuestNavSkills and records each call."""

    def __init__(self, env, out=None, label=""):
        self.env = env
        self.sk = nav_skills_class()(env)
        self.d = self.sk.driver
        self.chef = self.sk.chef
        self.contacts = ContactLog(env)
        self.d.monitors.append(self.contacts)
        self.rows = []
        self.out = out
        self.label = label

    def tid(self, cls, name):
        return self.sk.targets.ids[(cls, name)]

    def call(self, skill, target=None, dest=None, direction="none", check=None, expect_refused=False):
        action = dict(skill=skill, target=self.tid(*target) if target else 0,
                      destination=self.tid(*dest) if dest else 0, direction=direction)
        self.contacts.reset()
        self.d.said.clear()
        s0, t0 = self.d.steps, time.time()
        said = self.sk.run(action)
        row = dict(label=self.label, skill=skill, target=target and target[1], dest=dest and dest[1], said=said,
                   error=self.sk.last_error, steps=self.d.steps - s0, seconds=round(time.time() - t0, 1),
                   room=self.env.base_room, contacts=self.contacts.summary())
        ok = self.sk.last_error is None
        if expect_refused:
            ok = bool(self.sk.last_error and self.sk.last_error.startswith("refused"))
        if check is not None and ok:
            try:
                extra = check()
                if isinstance(extra, dict):
                    row.update(extra)
                elif extra is False:
                    ok = False
            except AssertionError as exc:
                row["check_failed"] = str(exc)
                ok = False
        row["ok"] = bool(ok)
        if not ok:
            row["trace"] = self.d.said[-12:]
        self.rows.append(row)
        line = json.dumps(row, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        print(line, flush=True)
        if self.out is not None:
            with open(self.out, "a") as f:
                f.write(line + "\n")
        return ok


def pose_pans_on_counter(env, door, rng=None):
    """The four tart pans 2 x 2 on the bare worktop nearest `door` (posed, at rest)."""
    xs = COUNTER_PANS[door]
    spots = [(xs[k % 2], COUNTER_PAN_Y[k // 2]) for k in range(4)]
    for name, (x, y) in zip(gprep.TART_PANS, spots):
        dx, dy = (rng.uniform(-0.008, 0.008, 2) if rng is not None else (0.0, 0.0))
        z = 0.92 - env.objects[name].bottom_offset[2] + 0.0005
        env.move_free(env.objects[name].joints[0], (x + dx, y + dy, z))
    env.sim.forward()


def check_run(seed, rep=0, out=None):
    """One isolated-skill run on `seed` (see the module docstring and the spec section)."""
    from owb.scripts.lemon_tart_reference import Failed  # noqa: F401

    rng = np.random.default_rng([seed, rep, 5])
    env = make_env(seed)
    door = env.living_room_door()
    pose_pans_on_counter(env, door, rng if rep else None)
    c = Check(env, out, label=f"seed{seed}/rep{rep}")
    c.d.wait(5)
    wrong = ["door_front" if door != "door_front" else "door_right"] * 2  # in view from the start and from its return
    angles = env.door_angles
    seats = [s["name"] for s in world.seats()]
    lr = "living room"

    def in_room(room, door_moved=None, opened=True):
        def f():
            assert env.base_room == room, f"base in {env.base_room}"
            if door_moved:
                a = abs(angles()[door_moved])
                assert (a > world.DOOR_OPENED) == opened, f"door at {a:.2f} rad"
            return {"door_deg": round(float(np.degrees(angles()[door_moved])), 1) if door_moved else None}
        return f

    def shut(dr):
        world.shut_doors(env)  # posed between skills
        return dr

    # refusals: a seat behind a shut door is not in view; a goto behind it neither
    c.call("goto", ("seat", "seat_0"), expect_refused=True)
    # 1. a wrong door first (it shows its room), back out, then the living-room door, all pushed shut
    c.call("pass", ("door", wrong[rep % 2]), check=in_room(env.room_by_door[wrong[rep % 2]], wrong[rep % 2]))
    shut(wrong[rep % 2])
    c.call("pass", ("door", wrong[rep % 2]), check=in_room(world.KITCHEN, wrong[rep % 2]))
    shut(None)
    c.call("pass", ("door", door), check=in_room(lr, door))
    # 2. the four name cards: take, read, put back
    order = list(range(4)) if rep % 2 == 0 else [2, 0, 3, 1]
    for k in order:
        card = f"name_card_{k}"
        c.call("take", ("item", card), check=lambda card=card: {"held": c.chef.nav_holding() == card})
        c.call("read", ("item", card),
               check=lambda card=card: {"text_ok": env.read_name_card() == env.name_card_text(card)}
               if env.read_name_card() == env.name_card_text(card) else False)
        c.call("put", ("item", card), ("seat", f"seat_{k}"),
               check=lambda card=card: {"cards_read": bool(env.tracker.done.get("cards_read")),
                                        "moved_mm": round(1000 * env._sense_flow()["cards"][card]["moved"], 1)})
    rows = c.rows[-12:]
    cards_ok = bool(env.tracker.done.get("cards_read"))
    # 3. out again, the door pushed shut first (posed)
    shut(door)
    c.call("pass", ("door", door), check=in_room(world.KITCHEN, door))
    # 4. a pan taken from the counter, carried through the shut door backwards, served at seat_0
    c.call("take", ("item", "tart_pan"), check=lambda: {"held": c.chef.nav_holding() == "tart_pan"})
    shut(door)
    c.call("pass", ("door", door), check=in_room(lr, door))
    serve = lambda pan, seat: (lambda: {"on_mat": env._sense_flow()["on_mat"][pan], "tilt_deg":
                                        round(c.chef.nav_level(pan), 2)} if env._sense_flow()["on_mat"][pan] == seat
                               and c.chef.nav_level(pan) < 5 else False)
    c.call("put", ("item", "tart_pan"), ("seat", "seat_0"), check=serve("tart_pan", "seat_0"))
    # 5. carried back out through the shut door (backwards, from the room side), and in again through the open one
    c.call("take", ("item", "tart_pan"), check=lambda: {"held": c.chef.nav_holding() == "tart_pan"})
    shut(door)
    c.call("pass", ("door", door), check=in_room(world.KITCHEN, door))
    c.call("pass", ("door", door), check=in_room(lr))
    c.call("put", ("item", "tart_pan"), ("seat", "seat_0"), check=serve("tart_pan", "seat_0"))
    # 6. the other three pans, each fetched through the open door empty-handed (the door was left open
    # towards the side the robot came from, so it is driven round, not pushed) and taken from the counter.
    # Pan 1 is carried in by pass; pan 2 by goto(door), then pass; for pan 3 a put(seat) from the
    # kitchen is refused first (the seats are out of view from there: behind the wall, or past 3.2 m
    # through the open door), then goto(door) and pass.
    for k in (1, 2, 3):
        pan = f"tart_pan_{k}"
        c.call("pass", ("door", door), check=in_room(world.KITCHEN))
        c.call("take", ("item", pan), check=lambda pan=pan: {"held": c.chef.nav_holding() == pan})
        if k == 3:
            c.call("put", ("item", pan), ("seat", f"seat_{k}"), expect_refused=True)
        if k >= 2:
            c.call("goto", ("door", door), check=in_room(world.KITCHEN))
        c.call("pass", ("door", door), check=in_room(lr))
        c.call("put", ("item", pan), ("seat", f"seat_{k}"), check=serve(pan, f"seat_{k}"))
    st = env._sense_flow()
    summary = dict(label=c.label, seed=seed, rep=rep, living_room_door=door, calls=len(c.rows),
                   ok=sum(r["ok"] for r in c.rows), failed=[(r["skill"], r["target"], r["error"]) for r in c.rows
                                                            if not r["ok"]],
                   cards_read=cards_ok, on_mat=st["on_mat"], steps=c.d.steps,
                   milestones=[m for m, v in env.tracker.done.items() if v])
    print(json.dumps(summary, default=str), flush=True)
    if out is not None:
        with open(out, "a") as f:
            f.write(json.dumps(dict(summary=summary), default=str) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("plan", "check"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=0, help="repeat index (0: no jitter)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.mode == "plan":
        plan_check(a.seed)
    else:
        check_run(a.seed, a.repeat, a.out)


if __name__ == "__main__":
    main()
