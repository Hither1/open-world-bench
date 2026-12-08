"""Reference run of the 21-milestone lemon tart through the middle interface.

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_oracle --seed 1 --output runs/middle_oracle

The oracle plans with the simulator (homes, the knob order, where things stand, where
the base may stand), as the skill oracle does, but it acts only through
`MiddleInterface.step`: base decisions ("none", with repeat for long legs) and one
interaction per decision. A "call" is one action with its repeat count, as a model
call would be; decisions and control steps are counted too. The run is written as
actions.jsonl (one row per call: the action, repeat, decisions executed, feedback,
milestones latched, and the state digest where one latched) and summary.json, and
then replayed from reset through a fresh interface: every digest and the milestones
have to match (verification.json).

Its counts set the budgets (owb/bench/baselines/lemon_tart_interact.BUDGET: twice the
largest verified oracle run).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from owb.bench.baselines.lemon_tart_interact import MiddleInterface, _wrap
from owb.tasks import lemon_tart_flow as flow

LANE_Y = -1.30  # long drives run along this line, clear of the open dishwasher door
STANCE_YS = (-0.95, -1.05, -1.15, -1.30, -1.45, -1.60, -0.85)
DRAWER_YS = (-1.45, -1.30, -1.60, -1.15)
LOW_YS = (-1.30, -1.45, -1.15, -1.60)  # the dishwasher: its door lies open in front
X_RANGE = (0.25, 4.30)
HEADING = math.pi / 2  # facing the counters
SPEED = 0.13  # metres per full-speed decision, measured
COUNTER_XS = tuple(np.round(np.arange(0.30, 4.31, 0.15), 2))
# where things are put down while they are out (the slot finder picks the free spot)
DESK = {"bowl": 3.70, "tart_pan": 3.95, "butter": 4.10, "lemon": 4.10, "egg": 3.60, "flour": 2.00,
        "sugar": 2.10, "knife": 3.80, "whisk": 0.55, "recipe_card": 0.55, "saucepan": 3.60}


class OracleFailure(RuntimeError):
    pass


def make_env(seed):
    from owb.tasks.lemon_tart_env import LemonTart
    env = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=seed,
                    flow="full", horizon=1_000_000, renderer="mujoco")
    env.reset()
    return env


def digest(env):
    d = env.sim.data
    return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()


def done_set(env):
    return {k for k, v in env.tracker.done.items() if v}


class Oracle:
    def __init__(self, seed, verbose=True):
        self.seed = seed
        self.env = make_env(seed)
        self.ui = MiddleInterface(self.env)
        self.verbose = verbose
        self.rows = []
        self.decisions = 0
        self.latched = {}
        self.initial_digest = digest(self.env)

    # ------------------------------------------------------------------ acting
    def say(self, text):
        if self.verbose:
            print(text, flush=True)

    def call(self, action, repeat=1):
        env, ui = self.env, self.ui
        said, executed, new = [], 0, []
        for _ in range(repeat):
            before = done_set(env)
            said += ui.step(action)
            executed += 1
            self.decisions += 1
            new = sorted(done_set(env) - before, key=flow.MILESTONES.index)
            if new or env.done:
                break
        row = dict(call=len(self.rows) + 1, action=action, repeat=repeat, executed=executed, feedback=said,
                   control_step=ui.control_steps, seconds=round(float(env.sim.data.time), 3))
        if new:
            row["latched"] = new
            row["digest"] = digest(env)
            for m in new:
                self.latched[m] = dict(call=row["call"], decision=self.decisions, control_step=ui.control_steps)
                self.say(f"    LATCH {m} (call {row['call']}, decision {self.decisions}, step {ui.control_steps})")
        self.rows.append(row)
        return said

    def act(self, command, key, option=0, ok=None):
        ui = self.ui
        tid = ui.targets.ids[key]
        said = self.call(dict(base=[0.0, 0.0, 0.0], command=command, target=tid, option=option))
        head = said[0] if said else ""
        self.say(f"  {command} {ui.targets.kind(key)} [{tid}]: {'; '.join(said)}")
        if not (head == f"{command}: done" or (ok and ok(head))):
            raise OracleFailure(f"{command} {key}: {said} at {np.round(ui.ctl.base_pos()[:2], 3)}")
        return said

    # ------------------------------------------------------------------ the base
    def base_xy(self):
        return self.ui.ctl.base_pos()[:2]

    def drive_to(self, x, y, yaw=HEADING, tol=0.05, yaw_tol=0.08, max_calls=60):
        ctl = self.ui.ctl
        for _ in range(max_calls):
            p = self.base_xy()
            R = ctl.base_R()[:2, :2]
            err = R.T @ (np.array([x, y]) - p)
            yerr = _wrap(yaw - ctl.base_yaw())
            dist = float(np.linalg.norm(err))
            if dist < tol and abs(yerr) < yaw_tol:
                return
            if dist > 0.45 and abs(yerr) < 0.2:
                u = err / dist
                k = int(np.clip((dist - 0.25) / SPEED, 1, 30))
                cmd = [float(u[0]), float(u[1]), float(np.clip(yerr / 0.4, -0.5, 0.5)) if abs(yerr) > 0.05 else 0.0]
                said = self.call(dict(base=cmd, command="none", target=0, option=0), repeat=k)
            else:
                cmd = np.zeros(3)
                for i in range(2):
                    v = float(np.clip(err[i] / 0.25, -1.0, 1.0))
                    if abs(err[i]) > 0.6 * tol and abs(v) < 0.35:
                        v = math.copysign(0.35, v)
                    cmd[i] = v if abs(err[i]) > 0.3 * tol else 0.0
                t = float(np.clip(yerr / 0.4, -1.0, 1.0))
                if abs(yerr) > 0.6 * yaw_tol and abs(t) < 0.35:
                    t = math.copysign(0.35, t)
                cmd[2] = t if abs(yerr) > 0.3 * yaw_tol else 0.0
                said = self.call(dict(base=cmd.tolist(), command="none", target=0, option=0))
            if any("something is in the way" in s for s in said):
                raise OracleFailure(f"bumped driving to ({x:.2f}, {y:.2f}) at {np.round(self.base_xy(), 3)}")
        raise OracleFailure(f"base did not reach ({x:.2f}, {y:.2f}): at {np.round(self.base_xy(), 3)}")

    def lane(self):
        """The y of long drives: further out while a drawer stands open."""
        opened = self.ui.sense()["open"]
        return LANE_Y - 0.25 if any(d.name in opened for d in self.env.drawers) else LANE_Y

    def go(self, x, y):
        p = self.base_xy()
        if abs(p[0] - x) > 0.12:
            lane = min(self.lane(), y)
            if p[1] > lane + 0.05:
                self.drive_to(p[0], lane)
            self.drive_to(x, lane)
        self.drive_to(x, y)

    def _free_at(self, x, y):
        p = self.base_xy()
        dyaw = _wrap(HEADING - self.ui.ctl.base_yaw())
        contacts = self.ui.probe_base((x - p[0], y - p[1]), dyaw, self.ui.robot_contacts)
        return not any(d > 0.003 for d in contacts.values())

    def _path_free(self, x, y):
        """The last leg of go(x, y), straight in y from the lane (or from here), is clear."""
        p = self.base_xy()
        y0 = min(self.lane(), y) if abs(p[0] - x) > 0.12 else p[1]
        n = max(1, int(abs(y - y0) / 0.08))
        return all(self._free_at(x, y0 + (y - y0) * i / n) for i in range(n + 1))

    def _probe(self, x, y, fn):
        p = self.base_xy()
        return self.ui.probe_base((x - p[0], y - p[1]), _wrap(HEADING - self.ui.ctl.base_yaw()), fn)

    def stance(self, key, test=None, max_y=None, avoid=()):
        """A base position (facing the counters) from which `key` is within reach (and
        `test()` holds), clear of fixtures; the one nearest the target's x first."""
        ui = self.ui
        p = ui.targets.point(key)
        if p is None:
            raise OracleFailure(f"{key} has no point")
        cls, name = key
        ys = DRAWER_YS if cls == "drawer" else LOW_YS if (name == "dishwasher" or (
            cls == "item" and "dishwasher" in ui.stored_in(name))) else STANCE_YS
        xs = [float(np.clip(p[0] + dx, *X_RANGE)) for dx in (0.0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3, -0.45, 0.45)]
        for y in ys:
            if max_y is not None and y > max_y:
                continue
            for x in xs:  # cheapest checks first
                if any(abs(x - ax) < 0.04 and abs(y - ay) < 0.04 for ax, ay in avoid):
                    continue
                if not self._free_at(x, y) or not self._probe(x, y, lambda: ui.targets.reachable(key)):
                    continue
                if test is not None and not self._probe(x, y, test):
                    continue
                if self._path_free(x, y):
                    return x, y
        raise OracleFailure(f"no stance for {key} near {np.round(p, 2)}")

    def approach(self, key, test=None, max_y=None):
        ui = self.ui

        def there():
            return ui.targets.reachable(key) and (test is None or test()) and \
                abs(_wrap(HEADING - ui.ctl.base_yaw())) < 0.1 and (max_y is None or self.base_xy()[1] <= max_y + 0.03)

        tried = []
        for _ in range(4):  # the base stops within a few cm of the stance: look again from there
            if there():
                return
            tried.append(self.stance(key, test, max_y, avoid=tried))
            self.go(*tried[-1])
        if not there():
            raise OracleFailure(f"could not get within reach of {key}: at {np.round(self.base_xy(), 3)}")

    # ------------------------------------------------------------------ steps of the task
    def key_item(self, name):
        return ("item", name)

    def storage(self, place):
        return self.ui.storage_key(place)

    def open(self, place):
        """(Standing back from a drawer or the dishwasher: they open towards the robot.)"""
        if not self.ui.is_open(place):
            max_y = -1.25 if place == "dishwasher" else -1.35 if place in self.ui._drawers else None
            key = self.storage(place)
            self.approach(key, test=lambda: self.ui.door_moves("open", key), max_y=max_y)
            self.act("open", key)

    def close(self, place):
        if self.ui.is_open(place):
            key = self.storage(place)
            self.approach(key, test=lambda: self.ui.door_moves("close", key))
            self.act("close", key)

    def take(self, key):
        self.approach(key)
        self.act("take", key)

    def put_counter(self, near_x):
        ui = self.ui
        key = ("fixture", "counter")
        for x in sorted(COUNTER_XS, key=lambda v: (abs(v - near_x), v)):
            if not self._free_at(x, -0.95) or not self._probe(x, -0.95, lambda: ui.targets.reachable(key)):
                continue
            if self._probe(x, -0.95, lambda: ui.put_slot(key)) and self._path_free(x, -0.95):
                self.go(x, -0.95)
                if ui.targets.reachable(key) and ui.put_slot(key):  # (where the base actually stopped)
                    self.act("put", key)
                    return
        raise OracleFailure(f"no room on the counter near x {near_x}")

    def put_into(self, key):
        ui = self.ui
        self.approach(key, test=lambda: ui.put_slot(key))
        self.act("put", key)

    def out_to_counter(self, name):
        self.take(self.key_item(name))
        self.put_counter(DESK.get(name, 3.7))

    def oven_open(self):
        ui, env = self.ui, self.env
        door = ("fixture", "oven_door")
        self.approach(door, test=lambda: ui.targets.reachable(("fixture", "oven_button")))
        if env.oven_lock.locked:
            self.act("press", ("fixture", "oven_button"))
        self.approach(door, test=lambda: ui.door_moves("open", door))
        self.act("open", door)
        self.approach(("fixture", "oven_rack"))
        self.act("slide", ("fixture", "oven_rack"), option=2)

    def oven_close(self):
        door = ("fixture", "oven_door")
        self.approach(door, test=lambda: self.ui.door_moves("close", door))
        self.act("close", door)

    def knobs(self, up):
        ui, env = self.ui, self.env
        order = list(env.knob_order.order)
        keys = [("knob", k) for k in (order if up else reversed(order))]
        self.approach(keys[0], test=lambda: all(ui.targets.reachable(k) for k in keys))
        for k in keys:
            self.act("turn", k, option=0 if up else 1)

    def bake(self, want_loaded):
        """Pan (with its filling) from the counter into the oven, baked, knobs down, out again."""
        self.oven_open()
        self.take(self.key_item("tart_pan"))
        self.put_into(("fixture", "oven_rack"))
        self.oven_close()
        assert want_loaded in self.latched, f"{want_loaded} did not latch"
        self.knobs(True)
        self.knobs(False)
        self.oven_open()
        self.take(self.key_item("tart_pan"))
        self.put_counter(DESK["tart_pan"])
        self.oven_close()

    def half_key(self, item, which):
        return ("half", f"{item}:{which}")

    # ------------------------------------------------------------------ the whole task
    def run(self):
        env, ui = self.env, self.ui
        homes = env.homes
        self.say(f"seed {self.seed}: homes {homes}; knob order {list(env.knob_order.order)}")

        # 1. the recipe card: out, read in the hand, back, door shut
        card = homes[flow.CARD]
        self.open(card)
        self.take(self.key_item(flow.CARD))
        assert env.read_recipe(), "the card is legible in the hand"
        self.put_into(self.storage(card))
        self.close(card)

        # 2. tools and ingredients out of drawers and cabinets, a home at a time
        stored = [n for n in ("flour", "sugar", "knife", "whisk", "saucepan", "bowl")
                  if homes[n] not in ("fridge", "dishwasher")]
        by_home = {}
        for n in stored:
            by_home.setdefault(homes[n], []).append(n)
        for place in sorted(by_home, key=lambda p: ui.targets.point(self.storage(p))[0]):
            self.open(place)
            for n in by_home[place]:
                if n == "saucepan":
                    self.take(self.key_item(n))
                    self.approach(("fixture", "stove"), test=lambda: ui.put_slot(("fixture", "stove")))
                    self.act("put", ("fixture", "stove"))
                else:
                    self.out_to_counter(n)
            self.close(place)
        self.open("dishwasher")
        for n in ("tart_pan", "bowl", "whisk"):
            if homes[n] == "dishwasher":
                self.out_to_counter(n)
        self.close("dishwasher")
        self.open("fridge")
        for n in ("butter", "egg", "lemon"):
            self.out_to_counter(n)
        self.close("fridge")

        # 3. cut the butter and the lemon
        self.take(self.key_item("knife"))
        for n in ("butter", "lemon"):
            self.approach(self.key_item(n))
            self.act("cut", self.key_item(n))
        self.put_counter(DESK["knife"])

        # 4. crust
        for n in ("flour", "sugar"):
            self.take(self.key_item(n))
            self.approach(self.key_item("bowl"))
            self.act("pour", self.key_item("bowl"))
            self.put_counter(DESK[n])
        self.take(self.half_key("butter", 0))
        self.approach(self.key_item("bowl"))
        self.act("put", self.key_item("bowl"))
        self.take(self.key_item("whisk"))
        self.approach(self.key_item("bowl"))
        self.act("stir", self.key_item("bowl"))
        self.put_counter(DESK["whisk"])
        self.take(self.key_item("bowl"))
        self.approach(self.key_item("tart_pan"))
        self.act("tip", self.key_item("tart_pan"))
        self.put_counter(DESK["bowl"])

        # 5. first bake
        self.bake("crust_loaded")

        # 6. curd: in the saucepan on the stove
        if not ui.is_out("saucepan") or "saucepan" not in {n for n in env.objects}:
            raise OracleFailure("the saucepan is not out")
        for n in ("egg", "sugar"):
            self.take(self.key_item(n))
            self.approach(self.key_item("saucepan"))
            self.act("pour", self.key_item("saucepan"))
            self.put_counter(DESK[n])
        for key in (self.half_key("lemon", 0), self.half_key("butter", 1)):
            self.take(key)
            self.approach(self.key_item("saucepan"))
            self.act("put", self.key_item("saucepan"))
        self.take(self.key_item("whisk"))
        self.approach(self.key_item("saucepan"))
        self.act("stir", self.key_item("saucepan"))
        self.put_counter(DESK["whisk"])
        self.take(self.key_item("saucepan"))
        self.approach(self.key_item("tart_pan"))
        self.act("tip", self.key_item("tart_pan"))
        self.put_counter(DESK["saucepan"])

        # 7. second bake
        self.bake("tart_loaded")

        # 8. ingredients home
        for n in ("flour", "sugar"):
            self.open(homes[n])
            self.take(self.key_item(n))
            self.put_into(self.storage(homes[n]))
            self.close(homes[n])
        self.open("fridge")
        for key in (self.key_item("egg"), self.half_key("lemon", 1)):
            self.take(key)
            self.put_into(("fixture", "fridge"))
        self.close("fridge")

        # 9. wash: the bowl, whisk, saucepan and knife into the dishwasher
        self.open("dishwasher")
        for n in ("saucepan", "bowl", "knife"):
            self.take(self.key_item(n))
            self.put_into(("fixture", "dishwasher"))
        self.take(self.key_item("whisk"))  # the rack is full: the whisk goes in the bowl
        self.put_into(self.key_item("bowl"))
        self.close("dishwasher")

        # 10. and back where they came from
        self.open("dishwasher")
        for n in ("whisk", "saucepan", "bowl", "knife"):  # (the whisk off the bowl first)
            if homes[n] == "dishwasher":
                continue
            self.open(homes[n])
            self.take(self.key_item(n))
            self.put_into(self.storage(homes[n]))
            self.close(homes[n])
        self.close("dishwasher")
        for _ in range(3):  # a moment for the last door's state to settle
            if env.tracker.succeeded:
                break
            self.call(dict(base=[0.0, 0.0, 0.0], command="none", target=0, option=0))


def replay(seed, rows, initial):
    """From reset, through a fresh interface: the digests where milestones latched and at the end."""
    env = make_env(seed)
    try:
        if digest(env) != initial:
            raise RuntimeError("initial state differs on replay")
        ui = MiddleInterface(env)
        checked = 0
        for row in rows:
            for _ in range(row["executed"]):
                ui.step(row["action"])
            if "digest" in row:
                if digest(env) != row["digest"]:
                    raise RuntimeError(f"replay diverged at call {row['call']}")
                checked += 1
        return dict(replay_verified=True, digests_checked=checked, final_digest=digest(env),
                    milestones=[m for m in flow.MILESTONES if env.tracker.done[m]], success=bool(env.tracker.succeeded))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-replay", action="store_true")
    a = p.parse_args()
    out = a.output / f"middle-oracle-seed-{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    o = Oracle(a.seed, verbose=not a.quiet)
    failure = None
    try:
        o.run()
    except (OracleFailure, AssertionError) as e:
        failure = f"{type(e).__name__}: {e}"
        print("FAILED:", failure, flush=True)
    env, ui = o.env, o.ui
    with (out / "actions.jsonl").open("w") as f:
        for row in o.rows:
            f.write(json.dumps(row) + "\n")
    summary = dict(
        seed=a.seed, interface="middle", failure=failure, success=bool(env.tracker.succeeded),
        milestones=[m for m in flow.MILESTONES if env.tracker.done[m]], latched=o.latched,
        calls=len(o.rows), decisions=o.decisions, base_decisions=ui.decisions["base"],
        interactions=ui.decisions["interaction"], refused=ui.decisions["refused"], bumped=ui.decisions["bumped"],
        control_steps=ui.control_steps, simulated_seconds=round(float(env.sim.data.time), 2),
        wall_seconds=round(time.time() - t0, 1), initial_digest=o.initial_digest, final_digest=digest(env),
        interface_evaluator=ui.evaluator(), evaluator=dict(
            wrong_opens=env.evaluator_state()["wrong_opens"], knobs=env.knob_state()))
    env.close()
    if not a.no_replay:
        summary["verification"] = replay(a.seed, o.rows, o.initial_digest)
        ok = summary["verification"]["final_digest"] == summary["final_digest"]
        summary["verification"]["final_digest_matches"] = ok
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in ("seed", "success", "failure", "calls", "decisions", "interactions",
                                               "control_steps", "simulated_seconds", "wall_seconds")}), flush=True)
    print("milestones", len(summary["milestones"]), "verification", summary.get("verification", {}).get("replay_verified"),
          flush=True)
    sys.exit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()
