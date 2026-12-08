"""Reference run of the 21-milestone lemon tart through the middle interface.

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_oracle --seed 1 \
        --trace assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1
    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_oracle \
        --verify assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1

The oracle plans with the simulator (homes, the knob order, where things stand, where
the base may stand), as the skill oracle does, but it acts only through the middle
interface's public action: a base decision (command "none", `move` = [forward, right],
`look[0]` = turn, positive right, with a repeat of up to 30 for long legs) or one
interaction (a command, a target id, an option). Base values are float32, as the common
action space holds them, so the recorded actions are exactly what a common-interface
agent could send. A "call" is one action with its repeat count, as a model call would
be; the repeat stops early only on a milestone latch or the episode's end, the model
runner's rule. The sequence is the skill oracle's (`lemon_tart_skill_oracle.full_sequence`),
expanded into hold-then-act steps: take X, then put / pour / tip / cut / stir with it.

--trace DIR records a run from reset: manifest.json (seed, homes, knob order, how the
env is built, initial digest, code commit, source hashes, budgets), actions.jsonl.gz
(one row per call: stage, the common action, repeat, decisions executed, feedback,
control steps, simulated time, milestones done and the state digest after it) and
summary.json; then it replays the trace (as --verify does) and writes verification.json.

--verify DIR replays actions.jsonl.gz from reset through
`owb.make_env("mobile_manipulation/lemon-tart-v1")`, the common interface a model gets,
with the runner's repeat rule, and checks the decisions executed, the state digest and the
milestones after every call, and the final digest.

--save-states DIR / --resume DIR --start-stage NAME are for development: the state after
each stage is kept as the action prefix in DIR (the replay is exact), and --resume replays
the prefix of the stages before NAME, then plans on from there.

Its counts set the budgets (owb/bench/baselines/lemon_tart_interact.BUDGET: twice the
largest verified oracle run).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from owb.bench.baselines.lemon_tart_interact import DECISION_STEPS, MAX_REPEAT, MiddleInterface, _wrap
from owb.tasks import lemon_tart_flow as flow

ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "mobile_manipulation/lemon-tart-v1"
ACTIONS = "actions.jsonl.gz"
TRACE_SOURCES = ("owb/tasks/lemon_tart_env.py", "owb/tasks/lemon_tart_flow.py", "owb/tasks/lemon_tart_lock.py",
                 "owb/tasks/lemon_tart_prep.py", "owb/tasks/lemon_tart_bench.py", "owb/bench/framework.py",
                 "owb/bench/baselines/lemon_tart_interact.py", "owb/bench/baselines/lemon_tart_model.py",
                 "owb/scripts/lemon_tart_full.py", "owb/scripts/lemon_tart_reference.py",
                 "owb/scripts/lemon_tart_sensing_check.py", "owb/scripts/lemon_tart_middle_oracle.py")
ENV_KWARGS = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, flow="full",
                  horizon=1_000_000, renderer="mujoco")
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
STAGES = ("recipe", "fetch", "cut", "crust", "bake_crust", "curd", "bake_tart", "ingredients_home", "wash",
          "tools_home")


class OracleFailure(RuntimeError):
    pass


def make_env(seed, **overrides):
    from owb.tasks.lemon_tart_env import LemonTart
    env = LemonTart(seed=seed, **dict(ENV_KWARGS, **overrides))
    env.reset()
    return env


def digest(env):
    d = env.sim.data
    return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()


def done_set(env):
    return {k for k, v in env.tracker.done.items() if v}


def done_list(env):
    return [m for m in flow.MILESTONES if env.tracker.done[m]]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "owb"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head, bool(dirty)
    except Exception:
        return None, None


def f32(v):
    """A float the common action space (float32 Box) holds exactly."""
    return float(np.float32(v))


def common_action(base, command="none", target=0, option=0):
    """The interface's own base convention [forward, left, turn_left] as the common action:
    move = [forward, right], look = [turn right, 0] (LemonTartAdapter.translate inverts it)."""
    fwd, left, turn_left = (f32(v) for v in base)
    return dict(move=[fwd, -left + 0.0], look=[-turn_left + 0.0, 0.0], command=command, target=int(target),
                option=int(option))


def internal_action(a):
    """The common action as MiddleInterface.step takes it (LemonTartAdapter.translate)."""
    return dict(base=[float(a["move"][0]), -float(a["move"][1]), -float(a["look"][0])], command=a["command"],
                target=int(a["target"]), option=int(a["option"]))


def read_rows(directory):
    directory = Path(directory)
    path = directory / ACTIONS if (directory / ACTIONS).exists() else directory / "actions.jsonl"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1, default=str, allow_nan=False) + "\n")


class Oracle:
    def __init__(self, seed, verbose=True):
        self.seed = seed
        self.env = make_env(seed)
        self.ui = MiddleInterface(self.env)
        self.verbose = verbose
        self.rows = []
        self.decisions = 0
        self.latched = {}
        self.stage = None
        self.initial_digest = digest(self.env)

    # ------------------------------------------------------------------ acting
    def say(self, text):
        if self.verbose:
            print(text, flush=True)

    def call(self, action, repeat=1):
        """One model call: a common action, repeated (base motion only) until a milestone
        latches or the episode ends."""
        env, ui = self.env, self.ui
        if not 1 <= repeat <= MAX_REPEAT or (repeat > 1 and action["command"] != "none"):
            raise ValueError(f"repeat {repeat} for {action['command']}")
        a = common_action(action.get("base", (0.0, 0.0, 0.0)), action["command"], action.get("target", 0),
                          action.get("option", 0))
        said, executed, new = [], 0, []
        steps0 = ui.control_steps
        for _ in range(repeat):
            before = done_set(env)
            said += ui.step(internal_action(a))
            executed += 1
            self.decisions += 1
            new = sorted(done_set(env) - before, key=flow.MILESTONES.index)
            if new or env.done:
                break
        row = dict(call=len(self.rows) + 1, stage=self.stage, action=a, repeat=repeat, executed=executed,
                   feedback=said, control_steps=ui.control_steps - steps0, control_step=ui.control_steps,
                   decision=self.decisions, seconds=round(float(env.sim.data.time), 3), milestones=done_list(env),
                   digest=digest(env))
        if new:
            row["latched"] = new
            for m in new:
                self.latched[m] = dict(call=row["call"], decision=self.decisions, control_step=ui.control_steps)
                self.say(f"    LATCH {m} (call {row['call']}, decision {self.decisions}, step {ui.control_steps})")
        self.rows.append(row)
        return said

    def replay_prefix(self, rows):
        """Bring this oracle to the state after `rows` (from reset) by replaying them."""
        if self.rows:
            raise RuntimeError("replay_prefix needs a fresh oracle")
        for r in rows:
            self.stage = r["stage"]
            self.call(dict(base=internal_action(r["action"])["base"], command=r["action"]["command"],
                           target=r["action"]["target"], option=r["action"]["option"]), r["repeat"])
            if self.rows[-1]["digest"] != r["digest"]:
                raise RuntimeError(f"resume: replay diverged at call {r['call']}")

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
    def run(self, start=None, after_stage=None, stop=None):
        """The stages in order (from `start`, after a resumed prefix, through `stop`);
        `after_stage(name)` is called when each one ends."""
        env = self.env
        self.say(f"seed {self.seed}: homes {env.homes}; knob order {list(env.knob_order.order)}")
        names = list(STAGES)
        for name in names[names.index(start) if start else 0:names.index(stop) + 1 if stop else None]:
            self.stage = name
            self.say(f"=== {name}")
            getattr(self, f"stage_{name}")()
            if after_stage is not None:
                after_stage(name)

    def stage_recipe(self):
        """The recipe card: out, read in the hand, back, door shut."""
        env = self.env
        card = env.homes[flow.CARD]
        self.open(card)
        self.take(self.key_item(flow.CARD))
        assert env.read_recipe(), "the card is legible in the hand"
        self.put_into(self.storage(card))
        self.close(card)

    def stage_fetch(self):
        """Tools and ingredients out of drawers and cabinets, a home at a time."""
        env, ui = self.env, self.ui
        homes = env.homes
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

    def stage_cut(self):
        """The butter and the lemon, with the knife held."""
        self.take(self.key_item("knife"))
        for n in ("butter", "lemon"):
            self.approach(self.key_item(n))
            self.act("cut", self.key_item(n))
        self.put_counter(DESK["knife"])

    def stage_crust(self):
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

    def stage_bake_crust(self):
        self.bake("crust_loaded")

    def stage_curd(self):
        """In the saucepan on the stove."""
        env, ui = self.env, self.ui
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

    def stage_bake_tart(self):
        self.bake("tart_loaded")

    def stage_ingredients_home(self):
        homes = self.env.homes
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

    def stage_wash(self):
        """The bowl, whisk, saucepan and knife into the dishwasher."""
        self.open("dishwasher")
        for n in ("saucepan", "bowl", "knife"):
            self.take(self.key_item(n))
            self.put_into(("fixture", "dishwasher"))
        self.take(self.key_item("whisk"))  # the rack is full: the whisk goes in the bowl
        self.put_into(self.key_item("bowl"))
        self.close("dishwasher")

    def stage_tools_home(self):
        """And back where they came from."""
        env, homes = self.env, self.env.homes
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


# ---------------------------------------------------------------------------- replay
def _common(a, neutral):
    """A recorded action as a full common-schema action dict."""
    from owb.bench.framework import COMMANDS
    act = neutral()
    act["move"] = np.asarray(a["move"], np.float32)
    act["look"] = np.asarray(a["look"], np.float32)
    act["command"] = COMMANDS.index(a["command"])
    act["target"], act["option"] = int(a["target"]), int(a["option"])
    if act["move"].tolist() != list(a["move"]) or act["look"].tolist() != list(a["look"]):
        raise RuntimeError(f"action {a} is not float32-exact")
    return act


def verify_trace(directory):
    """Replay DIR/actions.jsonl.gz from reset through owb.make_env (the common interface)
    with the runner's repeat rule; writes verification.json."""
    import owb
    from owb.bench.framework import neutral_action

    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if sha(directory / ACTIONS) != summary["actions_sha256"]:
        raise RuntimeError("action log hash differs from the summary")
    seed = manifest["seed"]
    result = dict(verified=False, seed=seed, code_commit=manifest["code_commit"],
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
        terminated = truncated = False
        for row in read_rows(directory):
            if terminated or truncated:
                raise RuntimeError(f"call {row['call']}: the episode had already ended")
            action = _common(row["action"], neutral_action)
            executed, before_steps = 0, steps
            for _ in range(row["repeat"]):
                before = sum(info["native"]["milestones"].values())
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
                if terminated or truncated or sum(info["native"]["milestones"].values()) > before:
                    break
            calls += 1
            if executed != row["executed"]:
                raise RuntimeError(f"call {row['call']}: {executed} decisions executed, recorded {row['executed']}")
            if steps != row["control_step"] or steps - before_steps != row["control_steps"]:
                raise RuntimeError(f"call {row['call']}: control step {steps}, recorded {row['control_step']}")
            if native.state_digest() != row["digest"]:
                raise RuntimeError(f"replay diverged by the end of call {row['call']} (decision {decisions})")
            done = [m for m in flow.MILESTONES if info["native"]["milestones"][m]]
            if done != row["milestones"]:
                raise RuntimeError(f"milestones differ after call {row['call']}: {done} vs {row['milestones']}")
        final = [m for m in flow.MILESTONES if info["native"]["milestones"][m]]
        if native.state_digest() != summary["final_digest"]:
            raise RuntimeError("final state differs on replay")
        if final != summary["milestones"]:
            raise RuntimeError("final milestones differ on replay")
        result.update(verified=True, success=bool(info["success"]), terminated=bool(terminated),
                      termination_reason=info.get("termination_reason"), checked_calls=calls,
                      checked_decisions=decisions, checked_base_decisions=base_decisions,
                      checked_control_steps=steps, common_steps=int(info["steps"]),
                      common_max_steps=int(env.config.max_steps),
                      simulated_seconds=round(float(info["simulated_seconds"]), 3),
                      base_decisions_not_0_2_s=base_seconds_off, checked_state_digests="after every call",
                      checked_milestones="after every call", final_digest=native.state_digest(),
                      milestones_completed=len(final), milestones_required=len(flow.MILESTONES),
                      evaluator={k: v for k, v in native.evaluator_state().items()
                                 if k in ("wrong_opens", "opens_during_restore", "success")},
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


# ---------------------------------------------------------------------------- recording
def manifest_of(o, commit, dirty):
    env, ui = o.env, o.ui
    from owb.bench.baselines import lemon_tart_interact as lti
    from owb.bench.framework import SCHEMA_VERSION
    return dict(
        task="lemon_tart", task_id=TASK_ID, interface="middle", schema_version=SCHEMA_VERSION, flow="full",
        milestones_required=len(flow.MILESTONES), seed=o.seed,
        policy="scripted middle oracle (owb.scripts.lemon_tart_middle_oracle): the skill oracle's full_sequence "
               "as hold-then-act steps, a lane-and-stance base planner that probes the interface's own rules",
        action="common schema: move=[forward, right], look=[turn right, 0] (float32), command (name; index in "
               "owb.bench.framework.COMMANDS), target, option; repeat (1-30, base motion only)",
        repeat_rule="a repeat stops on a milestone latch or the episode's end (the model runner's rule)",
        environment=dict(cls="owb.tasks.lemon_tart_env.LemonTart", seed=o.seed, **ENV_KWARGS),
        replay_environment=f'owb.make_env("{TASK_ID}", seed={o.seed})',
        world_seed=getattr(__import__("owb.tasks.lemon_tart_env", fromlist=["WORLD_SEED"]), "WORLD_SEED", None),
        homes=dict(env.homes), knob_order=list(env.knob_order.order),
        decision_steps=ui.decision_steps, control_hz=float(env.control_freq),
        base_decision_seconds=ui.decision_steps / float(env.control_freq),
        budget=dict(lti.BUDGET), initial_digest=o.initial_digest, code_commit=commit, code_dirty=dirty,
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
    return dict(
        seed=o.seed, interface="middle", failure=failure, success=bool(env.tracker.succeeded),
        milestones=done_list(env), milestones_completed=len(done_list(env)),
        milestones_required=len(flow.MILESTONES), latched=o.latched,
        calls=len(o.rows), decisions=o.decisions, base_decisions=ui.decisions["base"],
        interactions=ui.decisions["interaction"], refused=ui.decisions["refused"], bumped=ui.decisions["bumped"],
        control_steps=ui.control_steps, simulated_seconds=round(float(env.sim.data.time), 2),
        max_repeat_used=max((r["repeat"] for r in o.rows), default=0), stages=stages,
        wall_seconds=round(wall, 1), initial_digest=o.initial_digest, final_digest=digest(env),
        interface_evaluator=ui.evaluator(),
        evaluator=dict(wrong_opens=env.evaluator_state()["wrong_opens"], knobs=env.knob_state()))


def write_rows(path, rows):
    opener = gzip.open if str(path).endswith(".gz") else open
    # mtime=0: the same rows give the same file (and sha256)
    if opener is gzip.open:
        with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            for r in rows:
                f.write((json.dumps(r, allow_nan=False) + "\n").encode())
    else:
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--trace", type=Path, default=None, help="Directory: record a reference trace from reset")
    p.add_argument("--output", type=Path, default=None,
                   help="Parent directory: as --trace OUTPUT/middle-oracle-seed-S")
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
        print(json.dumps(result, indent=1), flush=True)
        sys.exit(0 if result["verified"] else 1)
    out = a.trace or (a.output / f"middle-oracle-seed-{a.seed}" if a.output else None)
    if out is not None and a.resume:
        p.error("--trace records a run from reset: no --resume")
    if a.resume and not a.start_stage:
        p.error("--resume needs --start-stage")
    t0 = time.time()
    o = Oracle(a.seed, verbose=not a.quiet)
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
