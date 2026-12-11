"""Reference run of the 30-milestone guest dessert through the middle interface.

    MUJOCO_GL=egl python -m owb.scripts.guest_dessert_middle_oracle --seed 1 \
        --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1
    MUJOCO_GL=egl python -m owb.scripts.guest_dessert_middle_oracle \
        --verify assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1

The lemon tart's middle oracle (`lemon_tart_middle_oracle`, whose base planner, stance search,
call accounting and file formats this one subclasses) for the guest dessert: it plans with the
simulator (homes, the door mapping, the guests' orders, the knob order, where things stand), as
the skill oracle does, and acts only through the middle interface's public action: a base
decision (command "none", float32 `move`/`look`, a repeat of up to 30) or one interaction on a
target id. The sequence is the skill oracle's (`guest_dessert_skill_oracle`), as hold-then-act
steps, with the saucepans waiting on the stovetop row from the start (their fillings are mixed
there, so `fillings_cooking` latches with `fillings_mixed`).

--trace DIR records a run from reset (manifest.json, actions.jsonl.gz, summary.json) and replays
it (verification.json). --verify DIR replays actions.jsonl.gz from reset through
`owb.make_env("mobile_manipulation/guest-dessert-v1")` with the runner's repeat rule and checks,
after every call, the decisions executed, the control steps, the state digest (time, qpos,
qvel) and the milestones, and at the end every latch's control step and the final digest.
--save-states DIR / --resume DIR --start-stage NAME: development, as in the lemon oracle (the
prefix is replayed exactly).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from owb.bench.baselines.lemon_tart_interact import DECISION_STEPS, MAX_REPEAT, _wrap
from owb.scripts import lemon_tart_middle_oracle as lmo
from owb.scripts.lemon_tart_middle_oracle import (ACTIONS, HEADING, OracleFailure, common_action, digest, f32,
                                                  git_commit, internal_action, read_rows, sha, write_json,
                                                  write_rows)

ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "mobile_manipulation/guest-dessert-v1"
TRACE_SOURCES = ("owb/tasks/guest_dessert_env.py", "owb/tasks/guest_dessert_flow.py",
                 "owb/tasks/guest_dessert_prep.py", "owb/tasks/guest_dessert_mix.py",
                 "owb/tasks/guest_dessert_world.py", "owb/tasks/guest_dessert_bench.py", "owb/bench/framework.py",
                 "owb/bench/baselines/guest_dessert_interact.py", "owb/bench/baselines/lemon_tart_interact.py",
                 "owb/scripts/guest_dessert_middle_oracle.py", "owb/scripts/lemon_tart_middle_oracle.py")
ENV_KWARGS = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, horizon=1_000_000,
                  renderer="mujoco")
STAGES = ("rooms", "recipe", "tools", "ingredients", "cut", "crusts", "bake_crusts", "fillings", "off_stove",
          "before_break", "afternoon_out", "fill_tarts", "bake_tarts", "saucepans", "serve")
SEAT_STANCE = (0.50, 0.45, 0.55, 0.40, 0.60)  # base centre to the name card, metres, tried in this order
DOOR_BACK = 0.62  # the kitchen stance in front of a doorway: this far from the wall's kitchen face
DOOR_IN = 1.15  # through a doorway: this far past the room-side face
TURN_SPEED = 0.36  # radians per full-turn decision, measured
DESK = dict(lmo.DESK, tart_pan=3.95, saucepan=3.6, butter=4.10, lemon=4.10, strawberry=4.10)


def _flow():
    from owb.tasks import guest_dessert_flow as gflow
    return gflow


def make_env(seed, **overrides):
    from owb.tasks.guest_dessert_env import GuestDessert
    env = GuestDessert(seed=seed, **dict(ENV_KWARGS, **overrides))
    env.reset()
    return env


def done_set(env):
    return {k for k, v in env.tracker.done.items() if v}


def done_list(env):
    return [m for m in _flow().MILESTONES if env.tracker.done[m]]


class GuestOracle(lmo.Oracle):
    def __init__(self, seed, verbose=True):
        from owb.bench.baselines.guest_dessert_interact import GuestMiddleInterface
        self.seed = seed
        self.env = make_env(seed)
        self.ui = GuestMiddleInterface(self.env)
        self.verbose = verbose
        self.rows = []
        self.decisions = 0
        self.latched = {}
        self.stage = None
        self.initial_digest = digest(self.env)
        g = self._g = __import__("owb.tasks.guest_dessert_prep", fromlist=["x"])
        self.orders = {seat: guest["kind"] for seat, guest in self.env.guests.items()}
        self.kinds = [self.orders[f"seat_{j}"] for j in range(g.N_TARTS)]
        self.need = g.needed({k: self.kinds.count(k) for k in g.KINDS})
        rooms = self.env.room_by_door
        self.living = next(d for d, r in rooms.items() if r == "living room")
        self.ui.put_slot = self._put_slot_and_back

    def _put_slot_and_back(self, key):
        """The interface's planning aid put_slot, with the state put back exactly. put_slot tries
        the put and re-pins the load at the hand's carry pose (its velocity zeroed), which is not
        where the last decision left it: called between decisions outside a probe (after `go`, or
        as `approach`'s test), that moved the load, and when a base decision followed instead of
        the put (no room here, the next spot), the recorded run had moved on from a state a replay
        of its actions never sees (seed 19, call 1955)."""
        ui = self.ui
        snap, held = ui._snapshot(), ui.held
        try:
            return type(ui).put_slot(ui, key)
        finally:
            ui._restore(snap)
            ui.held = held

    # ------------------------------------------------------------------ acting (the lemon oracle's call)
    def call(self, action, repeat=1):
        env, ui = self.env, self.ui
        order = _flow().MILESTONES
        if not 1 <= repeat <= MAX_REPEAT or (repeat > 1 and action["command"] != "none"):
            raise ValueError(f"repeat {repeat} for {action['command']}")
        a = common_action(action.get("base", (0.0, 0.0, 0.0)), action["command"], action.get("target", 0),
                          action.get("option", 0))
        said, executed, new = [], 0, []
        steps0 = ui.control_steps
        for _ in range(repeat):
            before = done_set(env)
            self.decisions += 1
            env.decision_count = self.decisions  # as the bench counts decisions (tracker delays only)
            said += ui.step(internal_action(a))
            executed += 1
            new = sorted(done_set(env) - before, key=order.index)
            if new or env.done:
                break
        row = dict(call=len(self.rows) + 1, stage=self.stage, action=a, repeat=repeat, executed=executed,
                   feedback=said, control_steps=ui.control_steps - steps0, control_step=ui.control_steps,
                   decision=self.decisions, seconds=round(float(env.sim.data.time), 3), milestones=done_list(env),
                   digest=digest(env))
        if new:
            row["latched"] = new
            for m in new:
                self.latched[m] = dict(call=row["call"], decision=self.decisions, control_step=ui.control_steps,
                                       digest=row["digest"])
                self.say(f"    LATCH {m} (call {row['call']}, decision {self.decisions}, step {ui.control_steps})")
        self.rows.append(row)
        return said

    # ------------------------------------------------------------------ the base, any heading, any room
    def _probe_pose(self, x, y, yaw, fn):
        """fn() with the base at (x, y, yaw) exactly (Newton steps on the base joints: one linear
        step is not enough for a large turn); the state is put back exactly."""
        ui = self.ui
        snap = ui._snapshot()
        try:
            for _ in range(4):
                p = ui.ctl.base_pos()[:2]
                err = np.array([x - p[0], y - p[1], _wrap(yaw - ui.ctl.base_yaw())])
                if np.abs(err).max() < 1e-6:
                    break
                dq = np.linalg.solve(ui._jac_base(), err)
                for a, delta in zip(ui._base_qadr, dq):
                    ui.d.qpos[a] += delta
                ui.sim.forward()
            self.env._flow_state_at = None
            return fn()
        finally:
            ui._restore(snap)

    def _free_at(self, x, y):  # (the lemon planner's probes, at the counters' heading, exactly)
        return self._free_pose(x, y, HEADING)

    def _probe(self, x, y, fn):
        return self._probe_pose(x, y, HEADING, fn)

    def _free_pose(self, x, y, yaw):
        return not any(d > 0.003 for d in self._probe_pose(x, y, yaw, self.ui.robot_contacts).values())

    def turn_to(self, yaw, tol=0.08):
        ctl = self.ui.ctl
        err = _wrap(yaw - ctl.base_yaw())
        if abs(err) > 3 * TURN_SPEED:
            k = int(min(MAX_REPEAT, abs(err) / TURN_SPEED - 1))
            self._base_call([0.0, 0.0, math.copysign(1.0, err)], k)
        self.drive_to(*self.base_xy(), yaw=yaw, tol=0.08, yaw_tol=tol)

    def _sweep_free(self, x, y, yaw0, yaw1):
        err = _wrap(yaw1 - yaw0)
        n = max(1, int(abs(err) / 0.15))
        return all(self._free_pose(x, y, yaw0 + err * i / n) for i in range(n + 1))

    def _line_free(self, x, y, yaw):
        p = self.base_xy()
        n = max(1, int(np.linalg.norm(np.array([x, y]) - p) / 0.08))
        return all(self._free_pose(p[0] + (x - p[0]) * i / n, p[1] + (y - p[1]) * i / n, yaw) for i in range(1, n + 1))

    def turn_safely(self, yaw):
        """Turn to `yaw` where the whole sweep is clear: here, or at the nearest clear spot."""
        cur = self.ui.ctl.base_yaw()
        if abs(_wrap(yaw - cur)) < 0.1:
            return
        p = self.base_xy()
        cands = [p] + [p + r * np.array([math.cos(a), math.sin(a)]) for r in (0.15, 0.3, 0.45)
                       for a in np.arange(8) * math.pi / 4]
        for c in cands:
            if self._sweep_free(c[0], c[1], cur, yaw) and self._line_free(c[0], c[1], cur):
                if np.linalg.norm(c - p) > 0.02:
                    self.drive_to(c[0], c[1], yaw=cur, tol=0.04)
                self.turn_to(yaw)
                return
        raise OracleFailure(f"nowhere clear to turn to {yaw:.2f} near {np.round(p, 2)}")

    def go(self, x, y):
        self.turn_safely(HEADING)
        super().go(x, y)

    def approach(self, key, test=None, max_y=None):
        """The lemon approach, but a stance whose way in the bumper blocks (the arm over a crowded
        counter) is given up for the next one instead of failing the run."""
        ui = self.ui

        def there():
            return ui.targets.reachable(key) and (test is None or test()) and \
                abs(lmo._wrap(HEADING - ui.ctl.base_yaw())) < 0.1 and (max_y is None or self.base_xy()[1] <= max_y + 0.03)

        tried = []
        for _ in range(6):
            if there():
                return
            tried.append(self.stance(key, test, max_y, avoid=tried))
            try:
                self.go(*tried[-1])
            except OracleFailure as e:
                if "bumped" not in str(e):
                    raise
                self.say(f"    ({e}; next stance)")
        if not there():
            raise OracleFailure(f"could not get within reach of {key}: at {np.round(self.base_xy(), 3)}")

    def _base_call(self, cmd, k=1):
        said = self.call(dict(base=cmd, command="none", target=0, option=0), repeat=k)
        if any("something is in the way" in s for s in said):
            raise OracleFailure(f"bumped at {np.round(self.base_xy(), 3)}")
        return said

    def travel(self, x, y, yaw=None, tol=0.05):
        """Slide to (x, y) at the present heading if the way is clear (else turn to face it first),
        then turn to `yaw` where that is clear."""
        cur = self.ui.ctl.base_yaw()
        d = np.array([x, y]) - self.base_xy()
        if np.linalg.norm(d) > 0.03:
            if not self._line_free(x, y, cur):
                heading = math.atan2(d[1], d[0])
                self.turn_safely(heading)
                cur = heading
            self.drive_to(x, y, yaw=cur, tol=tol, yaw_tol=0.12)
        if yaw is not None:
            self.turn_safely(yaw)
            if self._line_free(x, y, yaw):  # (turn_safely may have stepped aside to turn)
                self.drive_to(x, y, yaw=yaw, tol=tol)

    def room(self):
        return self.env.base_room

    # ------------------------------------------------------------------ doors
    def door_points(self, door):
        from owb.tasks import guest_dessert_world as world
        g = world.door_geometry(door)
        out = g["origin"] - (world.WALL_DEPTH + DOOR_BACK) * g["u"]
        inside = g["origin"] + DOOR_IN * g["u"]
        return out, inside, float(g["room_yaw"])

    def to_kitchen_door(self, door):
        """From anywhere in the kitchen to the stance in front of `door`, facing it."""
        out, _, yaw = self.door_points(door)
        p = self.base_xy()
        if p[1] > lmo.LANE_Y + 0.05 and abs(p[0] - out[0]) > 0.3:
            self.drive_to(p[0], lmo.LANE_Y, yaw=self.ui.ctl.base_yaw())
        self.travel(out[0], out[1], yaw=yaw)

    def enter(self, door):
        """Through `door` (opened if shut) into its room."""
        from owb.tasks import guest_dessert_world as world
        key = ("door", door)
        self.to_kitchen_door(door)
        if abs(self.ui.door_angle(door)) < world.DOOR_OPENED:
            self.act("open", key)
        _, inside, yaw = self.door_points(door)
        self.drive_to(inside[0], inside[1], yaw=yaw, tol=0.06)

    def leave(self, door):
        """Back through `door` into the kitchen (backing out, facing the room), to the stance in
        front of it."""
        out, inside, yaw = self.door_points(door)
        self.travel(inside[0], inside[1], yaw=yaw, tol=0.06)
        self.drive_to(out[0], out[1], yaw=yaw, tol=0.06)

    # ------------------------------------------------------------------ the living room
    def seat_frame(self, seat):
        from owb.tasks import guest_dessert_world as world
        g = world.door_geometry(self.living)
        spec = next(s for s in world.seats() if s["name"] == seat)
        f = spec["facing"][0] * g["u"] + spec["facing"][1] * g["v"]
        centre = world.to_world(self.living, world.TABLE["u"], world.TABLE["v"])
        return np.asarray(f, float), np.asarray(centre, float)

    def seat_stance(self, seat, key):
        """Outside the table edge, facing the seat's card spot; probed free and within reach."""
        f, _ = self.seat_frame(seat)
        mat = np.asarray(self.ui.seat(seat)["mat"], float)
        spot = mat - 0.0885 * f
        yaw = math.atan2(f[1], f[0])
        for d in SEAT_STANCE:
            x, y = spot - d * f
            if self._free_pose(x, y, yaw) and self._probe_pose(x, y, yaw, lambda: self.ui.targets.reachable(key)):
                return float(x), float(y), yaw
        raise OracleFailure(f"no stance at {seat}")

    def table_path(self, seat):
        """Waypoints from the turning station (the open floor between the doorway and the table's
        near side) to `seat`'s stance: along the near side, then the side lanes; the far seat by
        the +v side. In the room frame, then the world."""
        from owb.tasks import guest_dessert_world as world
        door = self.living
        g = world.door_geometry(door)

        def uv(xy):
            d = np.asarray(xy, float) - g["origin"]
            return float(d @ g["u"]), float(d @ g["v"])

        cache = self.__dict__.setdefault("_table_paths", {})
        if seat in cache:
            return cache[seat]
        st = self.__dict__.get("_seat_stances")
        if st is None:
            st = self._seat_stances = {s: self.seat_stance(s, ("seat", s))
                                       for s in (f"seat_{k}" for k in range(self._g.N_TARTS))}
        u0, _ = uv(st["seat_0"][:2])
        un = u0 - 0.15
        _, v1 = uv(st["seat_1"][:2])
        _, v3 = uv(st["seat_3"][:2])
        u2, _ = uv(st["seat_2"][:2])
        w = lambda u, v: tuple(world.to_world(door, u, v))  # noqa: E731
        x, y, yaw = st[seat]
        cache = self.__dict__.setdefault("_table_paths", {})
        if seat not in cache:
            def clear(points):
                return self._clear(points, yaw)

            if seat == "seat_0":
                path = []
            else:
                side = v3 if seat == "seat_3" else v1
                for k in range(8):  # the side lane, moved toward the table until it is clear at this heading
                    v = side - math.copysign(0.04 * k, side)
                    end = [w(u2, v), (x, y)] if seat == "seat_2" else [w(su_, v) for su_ in (uv((x, y))[0],)]
                    path = [w(un, v)] + end
                    # clear with 6 cm to spare toward the wall (the base drifts a few cm off a lane)
                    out = v + math.copysign(0.06, side)
                    if clear([w(un, 0.0)] + path) and clear([w(un, out), w(u2 if seat == "seat_2" else uv((x, y))[0], out)]):
                        break
                else:
                    raise OracleFailure(f"no clear lane to {seat}")
                if seat != "seat_2":
                    path = path[:-1] + [path[-1]] if np.allclose(path[-1], (x, y), atol=0.01) else path + [(x, y)]
            cache[seat] = (w(un, 0.0), path + ([] if path and np.allclose(path[-1], (x, y), atol=0.01) else [(x, y)]),
                           yaw)
        return cache[seat]

    def _clear(self, points, yaw):
        """Is the polyline free for the base at heading `yaw` (probed every 8 cm)?"""
        for a, b in zip(points, points[1:]):
            n = max(1, int(np.linalg.norm(np.subtract(b, a)) / 0.08))
            if not all(self._free_pose(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, yaw)
                       for i in range(n + 1)):
                return False
        return True

    def _slide(self, x, y):
        self.drive_to(x, y, yaw=self.ui.ctl.base_yaw(), tol=0.04, yaw_tol=0.12)

    def around_table(self, seat):
        """To `seat`'s stance: back to the turning station the way we came, turn there, out along
        the table's sides at the new heading (sliding: no turn near the table or the walls)."""
        at = getattr(self, "_at_seat", None)
        if at is not None:
            station, path, _ = self.table_path(at)
            for p in reversed([station] + path[:-1]):
                self._slide(*p)
        station, path, yaw = self.table_path(seat)
        if np.linalg.norm(self.base_xy() - np.array(station)) > 0.05:
            self.travel(*station)
        self.turn_safely(yaw)
        # turn_safely turns where its sweep is clear, which can be off the station; the lanes were
        # probed from the station. With the living room behind door_left (seeds 19, 23) the turn to
        # the far seat happened 0.3 m toward the doorway, and the slide from there into the side
        # lane (not a straight line: the base is faster sideways) met the open door's panel even
        # where a straight line was probed clear: back to the station first.
        if np.linalg.norm(self.base_xy() - np.array(station)) > 0.05:
            self._slide(*station)
        for p in path:
            self._slide(*p)
        self._at_seat = seat

    def from_table(self):
        """Back to the turning station."""
        at = getattr(self, "_at_seat", None)
        if at is not None:
            station, path, _ = self.table_path(at)
            for p in reversed([station] + path[:-1]):
                self._slide(*p)
        self._at_seat = None

    # ------------------------------------------------------------------ kitchen helpers
    def item(self, name):
        return ("item", name)

    def half(self, piece, which):
        return ("half", f"{piece}:{which}")

    def to_stove(self, name):
        ui = self.ui
        self.take(self.item(name))
        self.approach(("fixture", "stove"), test=lambda: ui.put_slot(("fixture", "stove")))
        self.act("put", ("fixture", "stove"))

    def into(self, key, test=None):
        ui = self.ui
        self.approach(key, test=(lambda: ui.put_slot(key)) if test is None else test)
        self.act("put", key)

    def out_to_counter(self, name, near=None):
        self.take(self.item(name))
        self.put_counter(DESK.get(name, DESK.get(self._kind(name), 3.7)) if near is None else near)

    def _kind(self, name):
        from owb.bench.baselines.guest_dessert_interact import kind_of
        return kind_of(name)

    def pour_into(self, container, vessel):
        self.take(self.item(container))
        self.approach(self.item(vessel))
        self.act("pour", self.item(vessel))
        self.put_counter(DESK.get(container, 3.0))

    def piece_into(self, key, vessel):
        self.take(key)
        self.into(self.item(vessel))

    def stir(self, vessel):
        self.take(self.item("whisk"))
        self.approach(self.item(vessel))
        self.act("stir", self.item(vessel))
        self.put_counter(DESK["whisk"])

    def oven_load(self, pans):
        self.oven_open()
        for pan in pans:
            self.take(self.item(pan))
            self.into(("fixture", "oven_rack"))
        self.oven_close()

    def oven_unload(self, pans):
        self.oven_open()
        for pan in pans:
            self.take(self.item(pan))
            self.put_counter(DESK["tart_pan"])
        self.oven_close()

    def fridge_pieces(self, names, dest):
        """Pieces out of the fridge (shelf or drawer) to the counter (or into `dest(name)`)."""
        for n in names:
            self.take(self.item(n))
            target = dest(n) if dest is not None else None
            if target is None:
                self.put_counter(DESK.get(self._kind(n), 4.1))
            else:
                self.into(target)

    # ------------------------------------------------------------------ stages
    def run(self, start=None, after_stage=None, stop=None):
        env = self.env
        self.say(f"seed {self.seed}: homes {env.homes}; doors {env.room_by_door}; orders {self.orders}; "
                 f"knob order {list(env.knob_order.order)}; need {self.need}")
        names = list(STAGES)
        for name in names[names.index(start) if start else 0:names.index(stop) + 1 if stop else None]:
            self.stage = name
            self.say(f"=== {name}")
            getattr(self, f"stage_{name}")()
            if after_stage is not None:
                after_stage(name)

    def stage_rooms(self):
        """The door search (nearest door first), the four name cards, back to the kitchen."""
        from owb.scripts.guest_dessert_skill_oracle import search_order
        g = self._g
        for door in search_order(self.env):
            self.enter(door)
            if door == self.living:
                break
            self.leave(door)
        _, inside, _ = self.door_points(self.living)
        for k, card in enumerate(g.NAME_CARDS):
            seat = f"seat_{k}"
            self.around_table(seat)
            self.act("take", self.item(card))
            if not self.env.read_name_card():
                raise OracleFailure(f"{card} is not legible in the hand")
            self.act("put", ("seat", seat))
        self.from_table()
        self.turn_safely(self.door_points(self.living)[2])
        self.travel(*inside)
        self.leave(self.living)

    def stage_recipe(self):
        card = self.env.homes["recipe_card"]
        self.open(card)
        self.take(self.item("recipe_card"))
        if not self.env.read_recipe():
            raise OracleFailure("the recipe card is not legible in the hand")
        self.put_into(self.storage(card))
        self.close(card)

    def stage_tools(self):
        """Knife, whisk, bowl, four saucepans (to the stovetop row) and four tart pans."""
        env, ui, g = self.env, self.ui, self._g
        homes = env.homes
        by_home = {}
        for n in ("knife", "whisk", "bowl") + g.SAUCEPANS + g.TART_PANS:
            home = homes.get(n, homes.get(self._kind(n)))
            by_home.setdefault(home, []).append(n)
        for place in sorted(by_home, key=lambda p: ui.targets.point(self.storage(p))[0]):
            self.open(place)
            for n in by_home[place]:
                if self._kind(n) == "saucepan":
                    self.to_stove(n)
                else:
                    self.out_to_counter(n)
            self.close(place)

    def stage_ingredients(self):
        """Flour, sugar; the fridge's butters and egg; egg and sugar into each saucepan; the fruit
        (blueberries straight into their saucepans); everything shut (ingredients_out)."""
        env, g = self.env, self._g
        for n in ("flour", "sugar"):
            self.open(env.homes[n])
            self.out_to_counter(n)
            self.close(env.homes[n])
        self.open("fridge")
        for n in g.BUTTERS + ("egg",):
            self.out_to_counter(n)
        self.close("fridge")
        for j, pan in enumerate(g.SAUCEPANS):
            self.pour_into("egg", pan)
            self.pour_into("sugar", pan)
        self.open("fridge")
        for n in g.LEMONS[:self.need["lemon"]]:
            self.out_to_counter(n)
        if self.need["strawberry"] or self.need["blueberry"]:
            self.approach(("fixture", "fridge_drawer"), test=lambda: self.ui.door_moves("open", ("fixture", "fridge_drawer")))
            self.act("open", ("fixture", "fridge_drawer"))
            for n in g.STRAWBERRIES[:self.need["strawberry"]]:
                self.out_to_counter(n)
            blue = list(g.BLUEBERRIES[:self.need["blueberry"]])
            for j, kind in enumerate(self.kinds):
                if kind == "blueberry":
                    for _ in range(5):
                        self.piece_into(self.item(blue.pop(0)), g.SAUCEPANS[j])
            self.approach(("fixture", "fridge_drawer"), test=lambda: self.ui.door_moves("close", ("fixture", "fridge_drawer")))
            self.act("close", ("fixture", "fridge_drawer"))
        self.close("fridge")

    def stage_cut(self):
        g = self._g
        self.take(self.item("knife"))
        pieces = list(g.BUTTERS) + list(g.LEMONS[:self.need["lemon"]]) + list(g.STRAWBERRIES[:self.need["strawberry"]])
        for n in pieces:
            if not self.ui.is_out(n):  # knocked over on the counter: set it upright again (take, put)
                self.put_counter(DESK["knife"])
                self.out_to_counter(n)
                self.take(self.item("knife"))
            self.approach(self.item(n))
            self.act("cut", self.item(n))
        self.put_counter(DESK["knife"])

    def stage_crusts(self):
        g = self._g
        for k, pan in enumerate(g.TART_PANS):
            self.pour_into("flour", "bowl")
            self.pour_into("sugar", "bowl")
            self.piece_into(self.half(g.BUTTERS[k], 1), "bowl")
            self.stir("bowl")
            self.take(self.item("bowl"))
            self.approach(self.item(pan))
            self.act("tip", self.item(pan))
            self.put_counter(DESK["bowl"])

    def stage_bake_crusts(self):
        pans = self._g.TART_PANS
        self.oven_load(pans)
        assert "crusts_loaded" in self.latched, "crusts_loaded did not latch"
        self.knobs(True)
        self.knobs(False)
        self.oven_unload(pans)

    def _halves(self):
        g = self._g
        lemons = [self.half(n, i) for n in g.LEMONS[:self.need["lemon"]] for i in (0, 1)]
        straws = [self.half(n, i) for n in g.STRAWBERRIES[:self.need["strawberry"]] for i in (0, 1)]
        return lemons, straws

    def leftover(self):
        """The cut halves no filling takes (back to the fridge before the break). Computed, not
        kept, so a --resume after `fillings` knows them too."""
        lemons, straws = self._halves()
        for kind in self.kinds:
            if kind == "lemon":
                lemons.pop(0)
            elif kind == "strawberry":
                del straws[:4]
        return lemons + straws

    def stage_fillings(self):
        g = self._g
        lemons, straws = self._halves()
        for j, pan in enumerate(g.SAUCEPANS):
            kind = self.kinds[j]
            self.piece_into(self.half(g.BUTTERS[j], 0), pan)
            if kind == "lemon":
                self.piece_into(lemons.pop(0), pan)
            elif kind == "strawberry":
                for _ in range(4):
                    self.piece_into(straws.pop(0), pan)
            self.stir(pan)

    def stage_off_stove(self):
        for pan in self._g.SAUCEPANS:
            self.out_to_counter(pan)

    def stage_before_break(self):
        """Flour and sugar home; the egg, the leftovers, the eight food vessels into the fridge;
        the bowl, whisk and knife through the dishwasher and home. The break latches."""
        env, g = self.env, self._g
        homes = env.homes
        for n in ("flour", "sugar"):
            self.open(homes[n])
            self.take(self.item(n))
            self.put_into(self.storage(homes[n]))
            self.close(homes[n])
        self.open("fridge")
        for key in [self.item("egg")] + self.leftover():
            self.take(key)
            self.put_into(("fixture", "fridge"))
        for n in g.TART_PANS + g.SAUCEPANS:
            self.take(self.item(n))
            self.put_into(("fixture", "fridge"))
        self.close("fridge")
        self.open("dishwasher")
        for n in ("bowl", "whisk", "knife"):
            self.take(self.item(n))
            self.put_into(("fixture", "dishwasher"))
        self.close("dishwasher")
        self.open("dishwasher")
        for n in ("whisk", "knife", "bowl"):
            if homes[n] == "dishwasher":
                continue
            self.open(homes[n])
            self.take(self.item(n))
            self.put_into(self.storage(homes[n]))
            self.close(homes[n])
        self.close("dishwasher")
        for _ in range(3):
            if env.time_of_day == "afternoon":
                break
            self._base_call([0.0, 0.0, 0.0])
        if env.time_of_day != "afternoon":
            raise OracleFailure("the break did not come")

    def stage_afternoon_out(self):
        g = self._g
        self.open("fridge")
        for n in g.SAUCEPANS + g.TART_PANS:
            self.out_to_counter(n)
        self.close("fridge")

    def stage_fill_tarts(self):
        g = self._g
        for s, p in zip(g.SAUCEPANS, g.TART_PANS):
            self.take(self.item(s))
            self.approach(self.item(p))
            self.act("tip", self.item(p))
            self.put_counter(DESK["saucepan"])

    def stage_bake_tarts(self):
        pans = self._g.TART_PANS
        self.oven_load(pans)
        assert "tarts_loaded" in self.latched, "tarts_loaded did not latch"
        self.knobs(True)
        self.knobs(False)
        self.oven_unload(pans)

    def stage_saucepans(self):
        env, g = self.env, self._g
        home = env.homes["saucepan"]
        # the dishwasher rack takes two saucepans at a time: two washes (in, door shut, out),
        # each batch straight home
        for batch in (g.SAUCEPANS[:2], g.SAUCEPANS[2:]):
            self.open("dishwasher")
            for s in batch:
                self.take(self.item(s))
                self.put_into(("fixture", "dishwasher"))
            self.close("dishwasher")
            self.open("dishwasher")
            self.open(home)
            for s in batch:
                self.take(self.item(s))
                self.put_into(self.storage(home))
            self.close(home)
            self.close("dishwasher")

    def stage_serve(self):
        """The break shut the living-room door: open it with the hand empty (doors have no spring),
        then carry the tarts in one by one."""
        g = self._g
        key = ("door", self.living)
        if abs(self.ui.door_angle(self.living)) < __import__("owb.tasks.guest_dessert_world", fromlist=["x"]).DOOR_OPENED:
            self.to_kitchen_door(self.living)
            self.act("open", key)
        for j, pan in enumerate(g.TART_PANS):
            self.take(self.item(pan))
            self.enter(self.living)
            seat = f"seat_{j}"
            self.around_table(seat)
            self.act("put", ("seat", seat))
            if j < len(g.TART_PANS) - 1:
                _, inside, yaw = self.door_points(self.living)
                self.from_table()
                self.turn_safely(yaw)
                self.travel(*inside)
                self.leave(self.living)
        for _ in range(3):
            if self.env.tracker.succeeded:
                break
            self._base_call([0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------- replay
def verify_trace(directory):
    """Replay DIR/actions.jsonl.gz from reset through owb.make_env (the common interface) with the
    runner's repeat rule; checks every call and every latch; writes verification.json."""
    import owb
    from owb.bench.framework import neutral_action

    order = _flow().MILESTONES
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if sha(directory / ACTIONS) != summary["actions_sha256"]:
        raise RuntimeError("action log hash differs from the summary")
    seed = manifest["seed"]
    verify_commit, verify_dirty = git_commit()
    result = dict(verified=False, seed=seed, code_commit=manifest["code_commit"],
                  verify_code_commit=verify_commit, verify_code_dirty=verify_dirty,
                  verify_sources={q: sha(ROOT / q) for q in TRACE_SOURCES},
                  actions_sha256=summary["actions_sha256"], replayed_through=f'owb.make_env("{TASK_ID}")')
    t0 = time.time()
    env = owb.make_env(TASK_ID, seed=seed)
    try:
        _, info = env.reset(seed=seed)
        native = env.native
        if native.state_digest() != manifest["initial_digest"]:
            raise RuntimeError("initial state differs on replay")
        calls = decisions = steps = base_decisions = 0
        base_seconds_off = 0
        latched = {}
        terminated = truncated = False
        for row in read_rows(directory):
            if terminated or truncated:
                raise RuntimeError(f"call {row['call']}: the episode had already ended")
            action = lmo._common(row["action"], neutral_action)
            executed, before_steps = 0, steps
            for _ in range(row["repeat"]):
                before = {m for m, v in info["native"]["milestones"].items() if v}
                t_before = float(native.env.sim.data.time)
                _, _, terminated, truncated, info = env.step(action)
                executed += 1
                decisions += 1
                steps += int(info["native"]["control_steps"])
                if row["action"]["command"] == "none":
                    base_decisions += 1
                    dt = float(native.env.sim.data.time) - t_before
                    if not terminated and abs(dt - DECISION_STEPS * 0.05) > 1e-9:
                        base_seconds_off += 1
                new = {m for m, v in info["native"]["milestones"].items() if v} - before
                for m in new:
                    latched[m] = dict(call=row["call"], decision=decisions, control_step=steps,
                                      digest=native.state_digest())
                if terminated or truncated or new:
                    break
            calls += 1
            if executed != row["executed"]:
                raise RuntimeError(f"call {row['call']}: {executed} decisions executed, recorded {row['executed']}")
            if steps != row["control_step"] or steps - before_steps != row["control_steps"]:
                raise RuntimeError(f"call {row['call']}: control step {steps}, recorded {row['control_step']}")
            if native.state_digest() != row["digest"]:
                raise RuntimeError(f"replay diverged by the end of call {row['call']} (decision {decisions})")
            done = [m for m in order if info["native"]["milestones"][m]]
            if done != row["milestones"]:
                raise RuntimeError(f"milestones differ after call {row['call']}: {done} vs {row['milestones']}")
        final = [m for m in order if info["native"]["milestones"][m]]
        if native.state_digest() != summary["final_digest"]:
            raise RuntimeError("final state differs on replay")
        if final != summary["milestones"]:
            raise RuntimeError("final milestones differ on replay")
        for m, rec in summary["latched"].items():
            got = latched.get(m)
            if got is None or any(got[k] != rec[k] for k in ("call", "decision", "control_step", "digest")):
                raise RuntimeError(f"latch of {m} differs on replay: {got} vs {rec}")
        state = native.evaluator_state()
        result.update(verified=True, success=bool(info["success"]), terminated=bool(terminated),
                      termination_reason=info.get("termination_reason"), checked_calls=calls,
                      checked_decisions=decisions, checked_base_decisions=base_decisions,
                      checked_control_steps=steps, common_steps=int(info["steps"]),
                      common_max_steps=int(env.config.max_steps),
                      simulated_seconds=round(float(info["simulated_seconds"]), 3),
                      base_decisions_not_0_2_s=base_seconds_off, checked_state_digests="after every call",
                      checked_milestones="after every call", checked_latches=len(latched),
                      final_digest=native.state_digest(), milestones_completed=len(final),
                      milestones_required=len(order), evaluator=evaluator_scores(state),
                      replay_wall_seconds=round(time.time() - t0, 1),
                      replayed_utc=datetime.now(timezone.utc).isoformat(),
                      scope="Feasibility and deterministic replay of the scripted middle oracle through the "
                            "common interface; not evidence of learned planning or memory")
    except RuntimeError as e:
        result["error"] = str(e)
    finally:
        env.close()
    write_json(directory / "verification.json", result)
    return result


def evaluator_scores(state):
    g = state.get("guest_dessert", {})
    fruit, seats, door = g.get("fruit_counts", {}), g.get("seat_binding", {}), g.get("door_return", {})
    keep = lambda d, ks: {k: d.get(k) for k in ks}  # noqa: E731
    return dict(
        success=state.get("success"), wrong_opens=state.get("wrong_opens"),
        # (review fix: fruit_counts has no "taken"; keep the counts that explain exact_at_first_use)
        fruit_counts=keep(fruit, ("exact_total", "exact_at_first_use", "taken_total", "taken_at_first_use",
                                  "needed", "staged", "refetches", "wm_valid")),
        seat_binding=keep(seats, ("correct", "first_placement_correct_count", "moves", "chance")),
        door_return=keep(door, ("first_door", "first_door_correct", "wrong_opens", "entered_through_open_door")),
        fillings_match_orders=g.get("fillings_match_orders"),
        restore_opens=g.get("restore_opens"), dropped=g.get("dropped"),
        interface=state.get("interface") and {k: state["interface"].get(k) for k in (
            "decisions", "max_robot_penetration_m", "unstable_steps", "door_moves_by_contact")})


# ---------------------------------------------------------------------------- recording
def manifest_of(o, commit, dirty):
    from owb.bench.baselines import guest_dessert_interact as gdi
    from owb.bench.framework import SCHEMA_VERSION
    env, ui = o.env, o.ui
    return dict(
        task="guest_dessert", task_id=TASK_ID, interface="middle", schema_version=SCHEMA_VERSION,
        milestones_required=len(_flow().MILESTONES), seed=o.seed,
        policy="scripted middle oracle (owb.scripts.guest_dessert_middle_oracle): the skill oracle's sequence as "
               "hold-then-act steps, the lemon middle oracle's lane-and-stance base planner plus doorways and "
               "the living-room table, probing the interface's own rules",
        action="common schema: move=[forward, right], look=[turn right, 0] (float32), command (name; index in "
               "owb.bench.framework.COMMANDS), target, option; repeat (1-30, base motion only)",
        repeat_rule="a repeat stops on a milestone latch or the episode's end (the model runner's rule)",
        environment=dict(cls="owb.tasks.guest_dessert_env.GuestDessert", seed=o.seed, **ENV_KWARGS),
        replay_environment=f'owb.make_env("{TASK_ID}", seed={o.seed})',
        homes=dict(env.homes), doors=dict(env.room_by_door), orders=o.orders, needed=o.need,
        knob_order=list(env.knob_order.order), decision_steps=ui.decision_steps,
        control_hz=float(env.control_freq), base_decision_seconds=ui.decision_steps / float(env.control_freq),
        budget=dict(gdi.BUDGET), initial_digest=o.initial_digest, code_commit=commit, code_dirty=dirty,
        sources={q: sha(ROOT / q) for q in TRACE_SOURCES}, actions_file=ACTIONS,
        recorded_utc=datetime.now(timezone.utc).isoformat())


def summary_of(o, failure, wall):
    env, ui = o.env, o.ui
    stages = {}
    for r in o.rows:
        s = stages.setdefault(r["stage"], dict(calls=0, decisions=0, control_steps=0))
        s["calls"] += 1
        s["decisions"] += r["executed"]
        s["control_steps"] += r["control_steps"]
    state = env.evaluator_state()
    state = dict(state, interface=ui.evaluator())
    return dict(
        seed=o.seed, interface="middle", failure=failure, success=bool(env.tracker.succeeded),
        milestones=done_list(env), milestones_completed=len(done_list(env)),
        milestones_required=len(_flow().MILESTONES), latched=o.latched,
        calls=len(o.rows), decisions=o.decisions, base_decisions=ui.decisions["base"],
        interactions=ui.decisions["interaction"], refused=ui.decisions["refused"], bumped=ui.decisions["bumped"],
        control_steps=ui.control_steps, simulated_seconds=round(float(env.sim.data.time), 2),
        max_repeat_used=max((r["repeat"] for r in o.rows), default=0), stages=stages,
        wall_seconds=round(wall, 1), initial_digest=o.initial_digest, final_digest=digest(env),
        interface_evaluator=ui.evaluator(), evaluator=evaluator_scores(state))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--trace", type=Path, default=None, help="Directory: record a reference trace from reset")
    p.add_argument("--verify", type=Path, default=None, help="Directory of a trace: replay it, write verification.json")
    p.add_argument("--no-verify", action="store_true", help="With --trace: do not replay at the end")
    p.add_argument("--save-states", type=Path, default=None,
                   help="Directory: keep the action prefix after every stage (actions.jsonl, progress.json)")
    p.add_argument("--resume", type=Path, default=None, help="A --save-states (or trace) directory to resume from")
    p.add_argument("--start-stage", choices=STAGES, default=None, help="With --resume: the first stage to plan")
    p.add_argument("--stop-after", choices=STAGES, default=None, help="Development: stop after this stage")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    if a.verify:
        result = verify_trace(a.verify)
        print(json.dumps(result, indent=1, default=str), flush=True)
        sys.exit(0 if result["verified"] else 1)
    out = a.trace
    if out is not None and a.resume:
        p.error("--trace records a run from reset: no --resume")
    if a.resume and not a.start_stage:
        p.error("--resume needs --start-stage")
    t0 = time.time()
    o = GuestOracle(a.seed, verbose=not a.quiet)
    commit, dirty = git_commit()
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "manifest.json", manifest_of(o, commit, dirty))
    if a.resume:
        names = list(STAGES)
        prefix = [r for r in read_rows(a.resume) if names.index(r["stage"]) < names.index(a.start_stage)]
        o.replay_prefix(prefix)
        o.say(f"resumed after {len(prefix)} calls (stages before {a.start_stage})")

    def after_stage(name):
        if a.save_states:
            a.save_states.mkdir(parents=True, exist_ok=True)
            write_rows(a.save_states / "actions.jsonl", o.rows)
            write_json(a.save_states / "progress.json", dict(seed=a.seed, stage_done=name, calls=len(o.rows),
                                                              digest=digest(o.env), milestones=done_list(o.env)))

    failure = None
    try:
        o.run(start=a.start_stage, after_stage=after_stage, stop=a.stop_after)
    except (OracleFailure, AssertionError) as e:
        failure = f"{type(e).__name__}: {e}"
        print("FAILED:", failure, flush=True)
    summary = summary_of(o, failure, time.time() - t0)
    o.env.close()
    if a.save_states:
        a.save_states.mkdir(parents=True, exist_ok=True)
        write_rows(a.save_states / "actions.jsonl", o.rows)
        write_json(a.save_states / "summary.json", summary)
    if out is not None:
        write_rows(out / ACTIONS, o.rows)
        summary["actions_sha256"] = sha(out / ACTIONS)
        write_json(out / "summary.json", summary)
        if not a.no_verify and failure is None and (summary["success"] or a.stop_after):
            v = verify_trace(out)
            print("verification", json.dumps({k: v.get(k) for k in ("verified", "error", "checked_calls",
                                                                   "checked_decisions", "checked_control_steps")}),
                  flush=True)
    print(json.dumps({k: summary[k] for k in ("seed", "success", "failure", "calls", "decisions", "interactions",
                                               "control_steps", "simulated_seconds", "wall_seconds")}), flush=True)
    sys.exit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
