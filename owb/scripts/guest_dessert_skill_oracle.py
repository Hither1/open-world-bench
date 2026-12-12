"""Run the guest dessert's assisted skills in a scripted order (no model) and check what
they latch (spec, Phase 6; modelled on `lemon_tart_skill_oracle`).

    MUJOCO_GL=egl PYTHONPATH=. python -m owb.scripts.guest_dessert_skill_oracle --seed 1 --no-offscreen \
        --save-states runs/oracle/s1

The sequence is built from the evaluator meta, the way an agent that knew the world's rules
would act, but nothing it could not find out is given to the skills:

- the door search tries the doors nearest first from the start pose, and stops at the
  living room (the door mapping decides only when the search stops);
- the orders are parsed from what `read(name card)` returned, not from the meta (the
  meta is used only as a check, and as the fallback when resuming past the reading with a
  checkpoint that has no orders);
- the fruit counts follow from the orders and the recipe card's rule (half a lemon,
  2 strawberries, 5 blueberries per tart);
- homes and the knob order come from the meta, as in the lemon tart's oracle.

Target visibility is bypassed (as in the lemon tart's oracle): only skill execution is tested.

Checkpoints (`--save-states DIR`): after every skill that latched a milestone,
DIR/mNN_<milestone>.pkl (NN the number of milestones latched); after every skill that did not
fail, DIR/last.pkl and DIR/sNNN.pkl (NNN the next skill's index); after a failed one, DIR/fail.pkl
(its index: to look at, last.pkl stays the last good state). Each holds everything `guest_dessert_checkpoint` saves, the index of the next skill and
the orders. `--resume FILE` starts from one (with `--start I` to override the next index).

`--trace DIR` records a reference trace from reset (every native 12-D action, one row per
skill with the state digest after it, a manifest with the code commit and source hashes);
`--verify DIR` replays it in a new environment and writes DIR/verification.json, as in
the lemon tart.

A trace can be recorded segment by segment: `--trace NEW --continue OLD [--rows N]` copies
OLD's first N rows and appends the rows it records, starting from either
- `--resume FILE`, an exact (version 3) checkpoint that a recording saved at the end of row N
  (its extra holds the row count, control step, digest and latch steps; all are checked), or
- `--graft FILE`: the N rows are replayed from reset (every row's digest checked), and only
  the skills' own Python state is taken from FILE, a checkpoint of any version saved after the
  same skill by the recording of those rows.
The manifest lists one entry per segment (first row, first skill, control step, code commit,
dirty flag, source hashes). The code may differ between segments: earlier rows are fixed by
their logged actions, and since a version 3 restore is bit-identical, the whole trace is the
same as one continuous run. That is what `--verify` checks: all actions from reset in one new
process, every row's digest and milestones and every latch.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import shutil
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from owb.scripts import guest_dessert_checkpoint as ckpt
from owb.scripts.lemon_tart_skill_oracle import ACTIONS, digest, git_commit, plain, sha, write_json

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 250_000
TRACE_SOURCES = ("owb/tasks/guest_dessert_env.py", "owb/tasks/guest_dessert_flow.py", "owb/tasks/guest_dessert_mix.py",
                 "owb/tasks/guest_dessert_prep.py", "owb/tasks/guest_dessert_world.py",
                 "owb/bench/baselines/guest_dessert_skills.py", "owb/bench/baselines/guest_dessert_skills_full.py",
                 "owb/scripts/guest_dessert_full.py", "owb/scripts/guest_dessert_nav.py",
                 "owb/scripts/guest_dessert_checkpoint.py", "owb/scripts/guest_dessert_skill_oracle.py",
                 "owb/tasks/lemon_tart_env.py", "owb/tasks/lemon_tart_flow.py", "owb/bench/baselines/lemon_tart_skills.py",
                 "owb/scripts/lemon_tart_full.py", "owb/scripts/lemon_tart_reference.py")
PER_TART = {"lemon": 0.5, "strawberry": 2, "blueberry": 5}
CARD = re.compile(r'"([^":]+): (lemon|strawberry|blueberry) tart"')


def S(skill, target, dest=None, direction="none"):
    return (skill, target, dest, direction)


def needed(orders):
    """Fruit to take for these orders (the recipe card's rule)."""
    n = {k: sum(1 for v in orders.values() if v == k) for k in PER_TART}
    return {"lemon": -(-n["lemon"] // 2), "strawberry": 2 * n["strawberry"], "blueberry": 5 * n["blueberry"]}


def search_order(env):
    """The doors, nearest first from where the robot started (its reset pose, so that the
    sequence does not depend on where the robot is now)."""
    from owb.tasks import guest_dessert_world as world

    p = np.asarray(env.init_robot_base_pos, float)[:2]
    return sorted(world.DOORS, key=lambda d: float(np.linalg.norm(world.door_geometry(d)["origin"] - p)))


def morning_rooms(env):
    """Door search, the four name cards, back to the kitchen."""
    rooms = env.evaluator_meta()["guest_dessert_doors"]
    seq = []
    living = None
    for door in search_order(env):
        seq.append(S("pass", ("door", door)))
        if rooms[door] == "living room":
            living = door
            break
        seq.append(S("pass", ("door", door)))
    for k in range(4):
        card = f"name_card_{k}"
        seq += [S("take", ("item", card)), S("read", ("item", card)), S("put", ("item", card), ("seat", f"seat_{k}"))]
    seq.append(S("pass", ("door", living)))
    return seq, living


def kitchen_sequence(env, orders, living):
    """Everything after the name cards: a correct order of skills for these orders."""
    from owb.tasks import guest_dessert_prep as gprep

    homes = dict(env.homes)
    drawers = {x.name for x in env.drawers}
    knobs = list(env.knob_state()["order"])
    need = needed(orders)
    kinds = [orders[f"seat_{j}"] for j in range(4)]  # saucepan_j and tart_pan_j make seat_j's tart

    def box(name):
        home = homes[name]
        if home in ("fridge", "dishwasher"):
            return ("fixture", home)
        return ("drawer" if home in drawers else "cabinet", home)

    def fetch(names, home_of):
        b = box(home_of)
        return [S("open", b)] + [S("take", ("item", n)) for n in names] + [S("close", b)]

    fridge, dw, fdrawer = ("fixture", "fridge"), ("fixture", "dishwasher"), ("fixture", "fridge_drawer")
    seq = [S("open", box("recipe_card")), S("read", ("item", "recipe_card")), S("close", box("recipe_card"))]
    # ---- tools (tools_out), then the ingredients (ingredients_out)
    pans = list(gprep.SAUCEPANS) + list(gprep.TART_PANS)
    for n in ("knife", "whisk", "bowl"):
        if homes[n] != "dishwasher":
            seq += fetch([n], n)
    seq += fetch(pans, "saucepan")
    # the empty saucepans wait on the stove (burners off; nothing latches before fillings_mixed):
    # the worktops cannot hold them, the tart pans and every ingredient and fruit piece at once
    # (spec, Phase 6 development log)
    seq += [S("put", ("item", s), ("fixture", "stove")) for s in gprep.SAUCEPANS]
    in_dw = [n for n in ("bowl", "whisk") if homes[n] == "dishwasher"]
    if in_dw:
        seq += fetch(in_dw, in_dw[0])
    for n in ("flour", "sugar"):
        seq += fetch([n], n)
    lemons = list(gprep.LEMONS[:need["lemon"]])
    seq += [S("open", fridge)] + [S("take", ("item", b)) for b in gprep.BUTTERS] + [S("take", ("item", "egg"))]
    seq += [S("close", fridge)]
    # the punnet takes are anonymous: the oracle names the pieces in the order the punnet gives them
    straws = [f"<strawberry:{i}>" for i in range(need["strawberry"])]
    blues = [f"<blueberry:{i}>" for i in range(need["blueberry"])]
    # ---- butters cut, then the four crusts, one at a time, before any berry is out:
    # worktop zone 3 by the fridge cannot hold the bowl, the knife, the butters, the berries and a
    # staged tart pan at once (phase 6 trace: pieces packed against each other, the knife came
    # down on a neighbour, a strawberry came to rest on a butter). Nothing latches out of order:
    # crusts_in_pans waits for butter_cut, which waits for ingredients_out (the berries), and
    # the pans stand on the counter until then
    seq += [S("cut", ("item", b)) for b in gprep.BUTTERS]
    for k, pan in enumerate(gprep.TART_PANS):
        seq += [S("pour", ("item", "flour"), ("item", "bowl")), S("pour", ("item", "sugar"), ("item", "bowl")),
                S("add", ("half", f"{gprep.BUTTERS[k]}:1"), ("item", "bowl")), S("stir", ("item", "bowl")),
                S("tip", ("item", "bowl"), ("item", pan))]
    # ---- the berries; each strawberry is cut as soon as it is on the worktop, so that the
    # knife's lane is clear (the next one is set down after)
    # (the lemons too: on the worktop during the crusts, the lemon's halves took the place
    # the tart pan is staged at for the tip, and the pan was set down on one; phase 6 trace)
    seq += [S("open", fridge)]
    for n in lemons:
        seq += [S("take", ("item", n)), S("cut", ("item", n))]
    if need["strawberry"] or need["blueberry"]:
        seq += [S("open", fdrawer)]
        for s in straws:
            seq += [S("take", ("fixture", "strawberry_punnet")), S("cut", ("item", s))]
        seq += [S("take", ("fixture", "blueberry_punnet"))] * need["blueberry"]
        seq += [S("close", fdrawer)]
    seq += [S("close", fridge)]

    def oven_in(tag):
        # the k-th pan in: chosen when the first put is reached (Oracle.oven_order), so that
        # each slot's pinched wall has room for the hand
        return ([S("press", ("fixture", "oven_button")), S("open", ("fixture", "oven_door")),
                 S("slide", ("fixture", "oven_rack"), None, "out")]
                + [S("put", ("item", f"<{tag}:{k}>"), ("fixture", "oven_door")) for k in range(len(gprep.TART_PANS))]
                + [S("close", ("fixture", "oven_door"))])

    def oven_out(tag):
        # slots fill back row first, so the front row (the third and fourth pans in) comes out first
        order = [2, 3, 0, 1]
        return ([S("press", ("fixture", "oven_button")), S("open", ("fixture", "oven_door")),
                 S("slide", ("fixture", "oven_rack"), None, "out")]
                + [S("take", ("item", f"<{tag}:{k}>")) for k in order] + [S("close", ("fixture", "oven_door"))])

    def bake():
        return ([S("turn", ("knob", k), None, "up") for k in knobs]
                + [S("turn", ("knob", k), None, "down") for k in reversed(knobs)])

    seq += oven_in("oven_a") + bake() + oven_out("oven_a")
    # ---- four fillings: saucepan_j for seat_j's kind
    lemon_halves = [f"{n}:{i}" for n in lemons for i in (0, 1)]
    straw_halves = [f"{s}:{i}" for s in straws for i in (0, 1)]
    for j, s in enumerate(gprep.SAUCEPANS):
        kind = kinds[j]
        seq += [S("take", ("item", s))]  # off the stove onto the worktop
        seq += [S("pour", ("item", "egg"), ("item", s)), S("pour", ("item", "sugar"), ("item", s)),
                S("add", ("half", f"{gprep.BUTTERS[j]}:0"), ("item", s))]
        if kind == "lemon":
            seq += [S("add", ("half", lemon_halves.pop(0)), ("item", s))]
        elif kind == "strawberry":
            seq += [S("add", ("half", straw_halves.pop(0)), ("item", s)) for _ in range(4)]
        else:
            seq += [S("put", ("item", blues.pop(0)), ("item", s)) for _ in range(5)]
        seq += [S("stir", ("item", s)), S("put", ("item", s), ("fixture", "stove"))]
    seq += [S("take", ("item", s)) for s in gprep.SAUCEPANS]
    # ---- before the break: pans chilled, ingredients home, tools washed and home
    for n in ("flour", "sugar"):
        seq += [S("open", box(n)), S("put", ("item", n), box(n)), S("close", box(n))]
    # the egg, the unused lemon half and any leftover whole strawberries first, onto the upper
    # shelf's back row, before the saucepans' front row is in the way of the hand
    seq += [S("open", fridge)]
    seq += [S("put", ("item", "egg"), fridge)] + [S("add", ("half", h), fridge) for h in lemon_halves]
    # whole strawberries a failed punnet take left on the worktop go back too (ingredients_restored;
    # expanded when reached, inside this one index, so resuming keeps the indices)
    seq += [S("leftovers", None)]
    seq += [S("put", ("item", p), fridge) for p in gprep.TART_PANS]
    seq += [S("put", ("item", s), fridge) for s in gprep.SAUCEPANS]
    seq += [S("close", fridge)]
    seq += [S("open", dw)] + [S("put", ("item", n), dw) for n in ("bowl", "whisk", "knife") if homes[n] != "dishwasher"]
    seq += [S("put", ("item", n), dw) for n in ("bowl", "whisk") if homes[n] == "dishwasher"]
    seq += [S("close", dw), S("open", dw)]
    for n in ("whisk", "knife", "bowl"):
        if homes[n] != "dishwasher":
            seq += [S("open", box(n)), S("put", ("item", n), box(n)), S("close", box(n))]
    seq += [S("close", dw)]
    # ---- afternoon: out of the fridge, fill, bake again
    # right to left on the shelf: the pinched wall has the empty side next to it; each saucepan
    # waits on the stove and each tart pan on its own spot on worktop zone 2, so that the tips
    # (one pair at a time on zone 3, GuestChef.tip_into) find room
    seq += [S("open", fridge)]
    for s in reversed(gprep.SAUCEPANS):
        seq += [S("take", ("item", s)), S("put", ("item", s), ("fixture", "stove"))]
    seq += [S("take", ("item", p)) for p in gprep.TART_PANS] + [S("close", fridge)]
    seq += [S("tip", ("item", s), ("item", p)) for s, p in zip(gprep.SAUCEPANS, gprep.TART_PANS)]
    seq += oven_in("oven_b") + bake() + oven_out("oven_b")
    # ---- saucepans through the dishwasher one at a time, and home: with three on the rack the
    # second one's handle pick failed and it fell off the rack (phase 6 log); alone, each goes to
    # the rack's first spot, which loads and unloads
    pans_home = box("saucepan")
    for s in gprep.SAUCEPANS:
        seq += [S("open", dw), S("put", ("item", s), dw), S("close", dw), S("open", dw),
                S("open", pans_home), S("put", ("item", s), pans_home), S("close", pans_home), S("close", dw)]
    # ---- serve: one tart per trip
    for j, pan in enumerate(gprep.TART_PANS):
        seq += [S("take", ("item", pan)), S("pass", ("door", living)), S("put", ("item", pan), ("seat", f"seat_{j}"))]
        if j < 3:
            seq += [S("pass", ("door", living))]
    return seq


def orders_from(said_rows):
    """seat -> kind, from the read feedback of name_card_k (card k stands at seat_k)."""
    out = {}
    for card, said in said_rows:
        for line in said:
            m = CARD.search(line)
            if m:
                out[f"seat_{int(card.rsplit('_', 1)[-1])}"] = m.group(2)
    return out


def make_env(seed, offscreen=False, horizon=HORIZON):
    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(has_renderer=False, has_offscreen_renderer=offscreen, use_camera_obs=False, seed=seed,
                       horizon=horizon, renderer="mujoco")
    env.reset()
    return env


def milestones(env):
    return dict(env.evaluator_state()["milestones"])


def trace_rows(directory):
    """The rows of a trace (gzipped, or the plain file of one still being written or cut short)."""
    directory = Path(directory)
    if (directory / ACTIONS).exists():
        with gzip.open(directory / ACTIONS, "rt") as f:
            return [json.loads(line) for line in f]
    with open(directory / PLAIN) as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def replay_rows(env, rows, say=print, first=0, steps=0, latch_steps=None, latch_digests=None):
    """Step the logged native actions of `rows[first:]` from the environment's current state (a
    fresh reset, or the exact state at the end of row `first` - 1, after `steps` control steps
    and these latches), checking every row's control step, state digest and milestones as
    --verify does. Returns (control steps, latch steps, latch digests)."""
    latch_steps, latch_digests = dict(latch_steps or {}), dict(latch_digests or {})
    t0 = time.time()
    for k, row in enumerate(rows):
        if k < first:
            continue
        for native in row["native"]:
            env.step(np.array(native, dtype=np.float64))
            steps += 1
            lo = env.tracker.latch_order
            if len(lo) > len(latch_steps):
                for m in lo:
                    if m not in latch_steps:
                        latch_steps[m] = steps
                        latch_digests[m] = digest(env)
        if steps != row["control_step"]:
            raise RuntimeError(f"row {k + 1}: control step {steps}, recorded {row['control_step']}")
        if digest(env) != row["digest"]:
            raise RuntimeError(f"replay diverged by the end of skill {row['i']} (row {k + 1}, step {steps})")
        if sorted(m for m, v in milestones(env).items() if v) != sorted(row["milestones"]):
            raise RuntimeError(f"milestones differ after skill {row['i']} (row {k + 1})")
        if (k + 1) % 10 == 0:
            say(f"replayed {k + 1} of {len(rows)} rows ({steps} control steps, {time.time() - t0:.0f} s)", flush=True)
    return steps, latch_steps, latch_digests


def graft(path, skills):
    """The skills' own Python state (the chef's attributes; the driver's goals, step count,
    latched list and logs) from a checkpoint saved after the same skill by the recording whose
    actions were just replayed. The simulation and the environment's own state come from the
    replay, exactly; the checkpoint (of any version, also one that does not restore exactly)
    only gives the skills what they had in mind. Returns the checkpoint's extra."""
    import copy
    import pickle

    with open(path, "rb") as f:
        snap = pickle.load(f)
    d = skills.driver
    steps, grip, goal_pos, goal_R, latched = snap["drv"]
    d.steps, d.grip, d.latched = steps, grip, list(latched)
    d.goal_pos, d.goal_R = np.array(goal_pos, float), np.array(goal_R, float)
    for k, v in snap["chef"].items():
        setattr(skills.chef, k, copy.deepcopy(v))
    extra = snap.get("driver_extra", {})
    if hasattr(d, "said"):
        d.said = list(extra.get("said", []))
    for k in ("info", "log"):
        if extra.get(k) is not None and hasattr(d, k):
            setattr(d, k, copy.deepcopy(extra[k]))
    view = getattr(skills, "env", None)
    if view is not None and hasattr(view, "_cache"):
        object.__setattr__(view, "_cache", (None, None))
    return snap.get("extra", {})


PLAIN = "actions.jsonl"  # written row by row (flushed) while recording; gzipped to ACTIONS at the end


def follow_rows(directory, poll=20.0):
    """The rows of a trace being recorded: from PLAIN as they are flushed, until the summary is
    written (then the rest, from ACTIONS once the recorder has compressed it)."""
    directory = Path(directory)
    done = 0
    while True:
        finished = (directory / "summary.json").exists()
        src = directory / PLAIN
        if finished and (directory / ACTIONS).exists() and not src.exists():
            with gzip.open(directory / ACTIONS, "rt") as f:
                for k, line in enumerate(f):
                    if k >= done:
                        done += 1
                        yield line
            return
        if src.exists():
            with open(src) as f:
                lines = f.readlines()
            for line in lines[done:]:
                if not line.endswith("\n"):
                    break  # a row still being written
                done += 1
                yield line
        time.sleep(poll)


def row_key(row):
    """What must be the same for a row replayed from one file and the row of another."""
    return (row["i"], row["retry"], row["control_step"], row["digest"],
            hashlib.sha256(json.dumps(row["native"]).encode()).hexdigest())


class ChainRows:
    """The final rows of a trace recorded segment by segment, while it is recorded (--verify
    --follow --chain). Rows of skill i are given out once a row of a later skill is there (the
    rows of the skill in progress may be cut: a segment that stopped at a failed skill is
    continued from the end of the skill before it, or earlier). Once a directory has a file
    NEXT (written by --continue), its rows are given out up to the row the next directory goes
    on from, and then those of the next directory, whose first rows must be the ones given out
    so far (checked row by row: index, retry, control step, digest and actions); at the end `directory` is the last one, and `check_final()`
    compares every row of its action log with the rows given out."""

    def __init__(self, directory, poll=20.0):
        self.directory, self.poll = Path(directory), poll
        self.dirs = [str(self.directory)]
        self.given = []  # row_key of every row given out

    def _rows(self):
        d = self.directory
        if (d / "summary.json").exists() and (d / ACTIONS).exists() and not (d / PLAIN).exists():
            return trace_rows(d), json.loads((d / "summary.json").read_text())
        if (d / PLAIN).exists():
            with open(d / PLAIN) as f:
                lines = f.readlines()
            return [json.loads(x) for x in lines if x.endswith("\n")], None
        return [], None

    def _limit(self):
        """The rows of this directory that the next one keeps (its NEXT's last segment's first
        row), if a NEXT is there."""
        nxt = self.directory / "NEXT"
        if not nxt.exists():
            return None, None
        path = Path(nxt.read_text().strip())
        if not (path / "manifest.json").exists():
            return None, None
        return path, json.loads((path / "manifest.json").read_text())["segments"][-1]["first_row"]

    def __iter__(self):
        while True:
            nxt, limit = self._limit()
            if nxt is not None:
                # the next segment goes on from row `limit` of this one: replay up to there, switch
                rows = trace_rows(self.directory) if not (self.directory / PLAIN).exists() else self._rows()[0]
                if len(self.given) > limit:
                    raise RuntimeError(f"{nxt} goes on from row {limit} of {self.directory}, "
                                       f"but {len(self.given)} rows were replayed already")
                for k, row in enumerate(rows[:len(self.given)]):
                    if row_key(row) != self.given[k]:
                        raise RuntimeError(f"{self.directory}: row {k + 1} differs from the row replayed before")
                for row in rows[len(self.given):limit]:
                    self.given.append(row_key(row))
                    yield row
                print(f"chain: {self.directory} is continued from its row {limit} in {nxt}", flush=True)
                self.directory = nxt
                self.dirs.append(str(nxt))
                continue
            rows, summary = self._rows()
            for k, row in enumerate(rows[:len(self.given)]):
                if row_key(row) != self.given[k]:
                    raise RuntimeError(f"{self.directory}: row {k + 1} differs from the row replayed before")
            done = summary is not None and summary.get("stopped_at_failure") is None \
                and summary.get("stopped_before_skill") is None
            last = rows[-1]["i"] if rows else None
            for row in rows[len(self.given):]:
                if not done and row["i"] == last:
                    break  # the skill in progress (or the failed one): not final yet
                self.given.append(row_key(row))
                yield row
            if done:
                return
            time.sleep(self.poll)

    def close(self):
        pass

    def check_final(self):
        rows = trace_rows(self.directory)
        if [row_key(r) for r in rows] != self.given:
            raise RuntimeError(f"the action log of {self.directory} is not the rows replayed")


def verify_trace(directory, offscreen=False, follow=False, chain=False):
    directory = Path(directory)
    while follow and not (directory / "manifest.json").exists():
        time.sleep(20)
    manifest = json.loads((directory / "manifest.json").read_text())
    if not follow:
        summary = json.loads((directory / "summary.json").read_text())
        if sha(directory / ACTIONS) != summary["actions_sha256"]:
            raise RuntimeError("action log hash differs from the summary")
    env = make_env(manifest["seed"], offscreen=offscreen, horizon=manifest["environment_horizon"])
    result = dict(verified=False, seed=manifest["seed"], code_commit=manifest["code_commit"])
    try:
        if digest(env) != manifest["initial_digest"]:
            raise RuntimeError("initial state differs on replay")
        steps = rows = 0
        latch_steps, latch_digests = {}, {}
        if chain:
            f = ChainRows(directory)
        else:
            f = follow_rows(directory) if follow else gzip.open(directory / ACTIONS, "rt")
        with contextlib.closing(f):
            for line in f:
                row = line if chain else json.loads(line)
                for native in row["native"]:
                    env.step(np.array(native, dtype=np.float64))
                    steps += 1
                    lo = env.tracker.latch_order
                    if len(lo) > len(latch_steps):
                        for k in lo:
                            if k not in latch_steps:
                                latch_steps[k] = steps
                                latch_digests[k] = digest(env)
                rows += 1
                if steps != row["control_step"]:
                    raise RuntimeError(f"row {rows}: control step {steps}, recorded {row['control_step']}")
                if digest(env) != row["digest"]:
                    raise RuntimeError(f"replay diverged by the end of skill {row['i']} (row {rows}, step {steps})")
                done = sorted(k for k, v in milestones(env).items() if v)
                if done != sorted(row["milestones"]):
                    raise RuntimeError(f"milestones differ after skill {row['i']}: {done} vs {row['milestones']}")
        if chain:
            directory = f.directory
            f.check_final()
            result["chain"] = f.dirs
            manifest = json.loads((directory / "manifest.json").read_text())
            result["code_commit"] = manifest["code_commit"]
        if follow:
            summary = json.loads((directory / "summary.json").read_text())
            if sha(directory / ACTIONS) != summary["actions_sha256"]:
                raise RuntimeError("action log hash differs from the summary")
        result["actions_sha256"] = summary["actions_sha256"]
        final = milestones(env)
        if digest(env) != summary["final_digest"] or final != summary["milestones"]:
            raise RuntimeError("final state differs on replay")
        if summary.get("latch_steps") and latch_steps != summary["latch_steps"]:
            raise RuntimeError("latch steps differ on replay")
        if summary.get("latch_digests") is not None and latch_digests != summary["latch_digests"]:
            raise RuntimeError("the state digest at a latch step differs on replay")
        result.update(verified=True, success=bool(env.evaluator_state()["success"]), checked_rows=rows,
                      checked_control_steps=steps, checked_state_digests=True, checked_milestones_per_skill=True,
                      latch_steps=latch_steps, checked_latch_digests=summary.get("latch_digests") is not None,
                      final_digest=digest(env), milestones_completed=sum(final.values()),
                      milestones_required=len(final), replayed_utc=datetime.now(timezone.utc).isoformat(),
                      scope="Feasibility and deterministic replay of the scripted skill oracle; "
                            "not evidence of learned planning or memory")
    except RuntimeError as e:
        result["error"] = str(e)
    finally:
        env.close()
    write_json(directory / "verification.json", result)
    return result


class Oracle:
    def __init__(self, env, skills, args):
        self.env, self.skills, self.args = env, skills, args
        self.orders = None
        self.reads = []  # (card, feedback) of every name-card read
        self.punnet = {"strawberry": [], "blueberry": []}  # pieces in the order the punnet gave them
        self.living = None
        self.oven = {}  # oven load tag -> the tart pans in the order they go in

    def resolve(self, key):
        """`<strawberry:i>`: the i-th strawberry the punnet gave; `<oven_a:k>`: the k-th tart pan
        into the oven (`oven_order`)."""
        if key is None:
            return None
        cls, name = key
        m = re.fullmatch(r"<(strawberry|blueberry):(\d+)>(.*)", name)
        if m:
            return (cls, self.punnet[m.group(1)][int(m.group(2))] + m.group(3))
        m = re.fullmatch(r"<(oven_[ab]):(\d+)>", name)
        if m:
            return (cls, self.oven_order(m.group(1))[int(m.group(2))])
        return key

    def oven_order(self, tag):
        """The order the tart pans go into the oven, chosen when the first of them is put in
        (and kept): slots fill one after the other (back row left, right, then the front row),
        each pan pinched by its slot's outer wall, so the pans are matched to the slots that
        put the hand where nothing tall stands (GuestChef.side_hand_clear), keeping the
        default order where that does not matter. The egg standing 9 cm outside tart_pan_3's
        right wall was pushed over by the hand (seed-1 segment G2). Pans already on the rack
        (a resumed run) keep their slots."""
        import itertools

        from owb.tasks import guest_dessert_prep as gprep

        if tag in self.oven:
            return self.oven[tag]
        chef, d = self.skills.chef, self.skills.driver
        pans = list(gprep.TART_PANS)
        placed = {}
        for p in pans:
            for k in range(4):
                if np.linalg.norm(d.obj_pos(p)[:2] - np.asarray(chef.oven_slot(k))[:2]) < 0.06:
                    placed[k] = p
        rest = [p for p in pans if p not in placed.values()]
        free = [k for k in range(4) if k not in placed]
        best = None
        for perm in itertools.permutations(rest):
            clear = sum(chef.side_hand_clear(p, -1.0 if k % 2 == 0 else 1.0) for p, k in zip(perm, free))
            key = (-clear, [pans.index(p) for p in perm])
            if best is None or key < best[0]:
                best = (key, list(perm))
        order = [placed[k] for k in sorted(placed)] + best[1]
        print(json.dumps(dict(oven_order=tag, order=order, already_in={str(k): p for k, p in placed.items()},
                              clear_sides=-best[0][0], of=len(free))), flush=True)
        self.oven[tag] = order
        return order

    def leftovers(self):
        """Whole strawberries out of the fridge that no filling uses (left by a failed punnet
        take), not dropped: they go back on the shelf."""
        from owb.tasks import guest_dessert_prep as gprep

        used = set(self.punnet["strawberry"][:needed(self.orders)["strawberry"]]) if self.orders else set()
        chef, d = self.skills.chef, self.skills.driver
        st = self.env._sense_flow()
        out = []
        for n in gprep.STRAWBERRIES:
            if n in used or chef.in_fridge_drawer(n) or self.env.prep.cut.get(n):
                continue
            p = d.obj_pos(n)
            if p[2] < 0.25 or "fridge" in st["inside"].get(n, set()):
                continue
            out.append(n)
        return out

    def sequence(self):
        if self.living is None:
            self.head, self.living = morning_rooms(self.env)
        if self.orders is None:
            return self.head, None
        if getattr(self, "_full", None) is None:
            self._full = self.head + kitchen_sequence(self.env, self.orders, self.living)
        return self._full, True


def main():
    from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull
    from owb.bench.baselines import lemon_tart_model as ltm
    from owb.tasks import guest_dessert_prep as gprep

    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=None, help="Stop before this skill index")
    p.add_argument("--retries", type=int, default=2, help="Retries of a skill that failed (not refused)")
    p.add_argument("--save-states", default=None, help="Directory: checkpoints after each milestone and last.pkl")
    p.add_argument("--resume", default=None, help="A checkpoint: start from it")
    p.add_argument("--start", type=int, default=None, help="With --resume: index of the first skill to run")
    p.add_argument("--stop-on-fail", action="store_true", help="Stop at the first skill that still fails after retries")
    p.add_argument("--no-offscreen", action="store_true", help="Build without the offscreen renderer (no GPU)")
    p.add_argument("--trace", default=None, help="Directory: record a reference trace from reset")
    p.add_argument("--continue", dest="cont", default=None,
                   help="With --trace: an earlier trace to go on from. Its first --rows rows are copied as they are, "
                        "and the new rows appended (one more segment in the manifest). Start from --resume (an exact "
                        "checkpoint saved at the end of the last kept row) or --graft")
    p.add_argument("--rows", type=int, default=None, help="With --continue: the rows kept (default all)")
    p.add_argument("--graft", default=None,
                   help="With --continue: replay the kept rows from reset, then take the skills' own state from this "
                        "checkpoint, saved after the same skill by the recording of those rows (any version)")
    p.add_argument("--replay-from", default=None,
                   help="With --graft: an exact (version 3) checkpoint of the state at the end of one of the kept rows "
                        "(found by its digest), saved while replaying them: the replay goes on from there")
    p.add_argument("--verify", default=None, help="Directory of a trace: replay it and write verification.json")
    p.add_argument("--follow", action="store_true", help="With --verify: replay a trace while it is being recorded")
    p.add_argument("--chain", action="store_true",
                   help="With --verify: follow a trace recorded segment by segment, from the first segment's "
                        "directory on through each one's NEXT (written by --continue); one process, from reset")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.verify:
        print(json.dumps(verify_trace(args.verify, offscreen=not args.no_offscreen, follow=args.follow or args.chain,
                                      chain=args.chain), indent=2), flush=True)
        return
    if args.trace and args.resume and not args.cont:
        p.error("--trace records a run from reset: no --resume (go on from a trace with --continue)")
    if (args.rows is not None or args.graft) and not args.cont:
        p.error("--rows and --graft go with --continue")
    if args.cont and (not args.trace or bool(args.graft) == bool(args.resume)):
        p.error("--continue needs --trace (a new directory) and one of --resume, --graft")
    if args.cont and Path(args.cont).resolve() == Path(args.trace).resolve():
        p.error("--continue: write the continued trace to a new directory")
    env = make_env(args.seed, offscreen=not args.no_offscreen)
    skills = GuestSkillsFull(env, verbose=args.verbose)
    senses = ltm.Senses(skills.env, ltm.Control(env))
    skills.targets.visible = lambda key: True  # execution only, as in the lemon tart's oracle
    ids = skills.targets.ids
    meta = env.evaluator_meta()
    print("homes:", json.dumps(env.homes), "knobs:", env.knob_state()["order"], "doors:",
          json.dumps(meta["guest_dessert_doors"]), flush=True)
    oracle = Oracle(env, skills, args)
    start = 0
    initial = digest(env)
    prefix, src_manifest = [], None
    pre_steps, pre_latch, pre_latch_digests = 0, None, None
    if args.cont:
        src_manifest = json.loads((Path(args.cont) / "manifest.json").read_text())
        rows_all = trace_rows(args.cont)
        prefix = rows_all[:len(rows_all) if args.rows is None else args.rows]
        if not prefix:
            raise SystemExit("--continue: no rows to keep (record from reset instead)")
        if initial != src_manifest["initial_digest"] or src_manifest["seed"] != args.seed:
            raise SystemExit("--continue: this environment does not reset to the trace's initial state "
                             "(seed, or --no-offscreen as recorded?)")
        last = prefix[-1]
        print(f"continuing {args.cont}: {len(prefix)} of {len(rows_all)} rows kept, the last after skill {last['i']} "
              f"(control step {last['control_step']})", flush=True)
        if args.graft:
            t0 = time.time()
            first, s0, l0, d0 = 0, 0, {}, {}
            if args.replay_from:
                # an exact checkpoint taken while replaying these rows: go on from there
                ckpt.load(args.replay_from, env, skills)
                now = digest(env)
                hit = [k for k, r in enumerate(prefix) if r["digest"] == now]
                if not hit:
                    raise SystemExit(f"--replay-from: the state of {args.replay_from} is not at the end of a kept row")
                first, s0 = hit[-1] + 1, prefix[hit[-1]]["control_step"]
                # the latches before it, from the earlier recording's summary (their steps and digests)
                src_summary = json.loads((Path(args.cont) / "summary.json").read_text())
                l0 = {k: v for k, v in src_summary["latch_steps"].items() if v is not None and v <= s0}
                d0 = {k: src_summary["latch_digests"][k] for k in l0}
                if sorted(l0) != sorted(env.tracker.latch_order):
                    raise SystemExit("--replay-from: the latches at the checkpoint differ from the summary's")
                print(f"replay from {args.replay_from}: the state after row {first - 1} (step {s0})", flush=True)
            pre_steps, pre_latch, pre_latch_digests = replay_rows(env, prefix, first=first, steps=s0,
                                                                  latch_steps=l0, latch_digests=d0)
            print(f"replayed the kept rows in {time.time() - t0:.0f} s", flush=True)
            extra = graft(args.graft, skills)
            if extra.get("next") != last["i"] + 1:
                raise SystemExit(f"--graft: the checkpoint is before skill {extra.get('next')}, the kept rows end "
                                 f"after skill {last['i']}")
            print(f"grafted the skills' state from {args.graft} (driver steps {skills.driver.steps}, "
                  f"replayed {pre_steps})", flush=True)
        else:
            extra = ckpt.load(args.resume, env, skills).get("extra", {})
            if digest(env) != last["digest"] or extra.get("steps") != last["control_step"]:
                raise SystemExit("--resume: the checkpoint is not the state at the end of the last kept row")
            pre_steps, pre_latch = last["control_step"], dict(extra["latch_steps"])
            pre_latch_digests = dict(extra["latch_digests"])
        if sorted(pre_latch) != sorted(env.tracker.latch_order):
            raise SystemExit(f"latched {sorted(env.tracker.latch_order)}, the latch steps know {sorted(pre_latch)}")
        oracle.orders = extra.get("orders")
        oracle.punnet = extra.get("punnet", oracle.punnet)
        oracle.oven = dict(extra.get("oven") or {})
        oracle.reads = extra.get("reads", [])
        start = extra["next"]
    elif args.resume:
        snap = ckpt.load(args.resume, env, skills)
        extra = snap.get("extra", {})
        oracle.orders = extra.get("orders")
        oracle.punnet = extra.get("punnet", oracle.punnet)
        oracle.oven = dict(extra.get("oven") or {})
        oracle.reads = extra.get("reads", [])
        start = extra.get("next", 0) if args.start is None else args.start
        print(f"resumed {args.resume}: next skill {start}, milestones {sum(milestones(env).values())}", flush=True)
    # `senses` was built at reset; a restored or replayed start (--resume, --continue) has to take its
    # state as already reported, or the first row repeats every one-shot event message since reset
    senses.resync()
    steps = pre_steps
    raw = env.step
    natives = []
    rows_written = len(prefix)

    if pre_latch is not None:
        latch_steps, latch_digests = dict(pre_latch), dict(pre_latch_digests)
    else:
        latch_steps = {k: None for k in env.tracker.latch_order}  # (latched before a resume: step unknown)
        latch_digests = {}

    def counted(a):
        nonlocal steps
        steps += 1
        if args.trace:
            natives.append(np.asarray(a, dtype=np.float64).tolist())
        r = raw(a)
        lo = env.tracker.latch_order
        if len(lo) > len(latch_steps):  # the exact control step of each latch, and the state digest then
            for k in lo:
                if k not in latch_steps:
                    latch_steps[k] = steps
                    latch_digests[k] = digest(env)
        return r

    env.step = counted
    stream = out = None
    if args.trace:
        out = Path(args.trace)
        out.mkdir(parents=True, exist_ok=True)
        commit, dirty = git_commit()
        manifest = dict(task="guest_dessert", milestones_required=len(milestones(env)), seed=args.seed,
                        policy="scripted skill oracle (owb.scripts.guest_dessert_skill_oracle)",
                        retries_per_skill=args.retries, target_visibility="bypassed (execution only)",
                        environment=dict(cls="owb.tasks.guest_dessert_env.GuestDessert", seed=args.seed,
                                         horizon=HORIZON, renderer="mujoco",
                                         has_offscreen_renderer=not args.no_offscreen),
                        environment_horizon=HORIZON, homes=dict(env.homes), knob_order=list(env.knob_state()["order"]),
                        doors=meta["guest_dessert_doors"], guests=meta["guest_dessert_guests"],
                        action_dim=int(np.asarray(env.action_spec[0]).shape[0]), control_hz=float(env.control_freq),
                        initial_digest=initial, code_commit=commit, code_dirty=dirty,
                        sources={q: sha(ROOT / q) for q in TRACE_SOURCES}, actions_file=ACTIONS,
                        recorded_utc=datetime.now(timezone.utc).isoformat())
        now = dict(code_commit=commit, code_dirty=dirty, sources=manifest["sources"], recorded_utc=manifest["recorded_utc"])
        if src_manifest is None:
            manifest["segments"] = [dict(first_row=0, first_skill=0, control_step=0, start="reset", **now)]
        else:
            # rows before a segment's first row are fixed by their logged actions: a later
            # segment's code may differ (fixes for later skills); --verify replays all from reset
            segs = src_manifest.get("segments") or [dict(
                first_row=0, first_skill=0, control_step=0, start="reset", code_commit=src_manifest.get("code_commit"),
                code_dirty=src_manifest.get("code_dirty"), sources=src_manifest.get("sources"),
                recorded_utc=src_manifest.get("recorded_utc"))]
            segs = [s for s in segs if s["first_row"] < len(prefix)]
            how = (f"replayed rows 0-{len(prefix) - 1} from reset"
                   + (f" (from row {first} on, after the exact checkpoint {args.replay_from})" if args.replay_from else "")
                   + f", the skills' state grafted from {args.graft}"
                   if args.graft else f"exact checkpoint {args.resume} (the state at the end of row {len(prefix) - 1})")
            segs.append(dict(first_row=len(prefix), first_skill=start, control_step=pre_steps, start=how,
                             continued_from=str(args.cont), **now))
            manifest.update(recorded_utc=segs[0]["recorded_utc"], continued_utc=now["recorded_utc"], segments=segs)
            if src_manifest.get("retries_per_skill") != args.retries:
                manifest["retries_per_skill"] = [src_manifest.get("retries_per_skill"), args.retries]
        write_json(out / "manifest.json", manifest)
        if src_manifest is not None:
            (Path(args.cont) / "NEXT").write_text(f"{out}\n")  # (for --verify --chain)
        stream = open(out / PLAIN, "w")
        for row in prefix:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
    if args.save_states:
        os.makedirs(args.save_states, exist_ok=True)

    def extra(nxt):
        return dict(next=nxt, orders=oracle.orders, punnet=oracle.punnet, reads=oracle.reads, oven=oracle.oven, seed=args.seed,
                    rows=rows_written, steps=steps, digest=digest(env), latch_steps=dict(latch_steps),
                    latch_digests=dict(latch_digests))

    def record(i, retry, skill, target, dest, direction, said):
        nonlocal rows_written
        if stream is None:
            return
        rows_written += 1
        done = [k for k, v in milestones(env).items() if v]
        stream.write(json.dumps(dict(i=i, retry=retry, skill=skill, target=list(target), destination=list(dest) if dest else None,
                                     direction=direction, feedback=said, error=skills.last_error, control_step=steps,
                                     native=natives, milestones=done, digest=digest(env)), allow_nan=False) + "\n")
        stream.flush()  # (a --verify --follow replays it while the run goes on)
        natives.clear()

    i = start
    failed = None
    stopped = None
    t_run = time.time()
    # a file STOP in the trace (or checkpoint) directory ends the run before the next skill, with
    # the summary written as for --steps (a long run cut short at a deadline stays a whole trace)
    stop_file = Path(args.trace or args.save_states or ".") / "STOP"
    while True:
        seq, complete = oracle.sequence()
        if args.steps is not None and i >= args.steps:
            break
        if stop_file.exists():
            stopped = i
            print(f"stop requested ({stop_file}): ending before skill {i}", flush=True)
            break
        if i >= len(seq):
            if complete:
                break
            oracle.orders = orders_from(oracle.reads)
            want = {s: g["kind"] for s, g in meta["guest_dessert_guests"].items()}
            print("orders read:", json.dumps(oracle.orders), "meta:", json.dumps(want), flush=True)
            if oracle.orders != want:
                print("WARNING: the orders read differ from the meta's; the meta's are used", flush=True)
                oracle.orders = want
            continue
        skill, target, dest, direction = seq[i]
        if skill == "leftovers":
            extras = oracle.leftovers()
            print(json.dumps(dict(i=i, leftovers=extras)), flush=True)
            for n in extras:
                a = dict(skill="put", target=ids[("item", n)], destination=ids[("fixture", "fridge")], direction="none")
                said = skills.run(a) + senses.update()
                record(i, 0, "put", ("item", n), ("fixture", "fridge"), "none", said)
                print(json.dumps(dict(i=i, skill="put", target=n, dest="fridge", feedback=said, error=skills.last_error)), flush=True)
                if skills.last_error and args.stop_on_fail:
                    failed = dict(i=i, skill="put", target=("item", n), error=skills.last_error)
                    break
            if failed:
                break
            i += 1
            if args.save_states:
                ckpt.save(os.path.join(args.save_states, "last.pkl"), env, skills, extra(i))
                ckpt.save(os.path.join(args.save_states, f"s{i:03d}.pkl"), env, skills, extra(i))
            continue
        target, dest = oracle.resolve(target), oracle.resolve(dest)
        before = set(k for k, v in milestones(env).items() if v)
        is_punnet = skill == "take" and target[0] == "fixture" and target[1].endswith("_punnet")
        punnet_before = ({n: skills.chef.in_fridge_drawer(n) for n in gprep.STRAWBERRIES + gprep.BLUEBERRIES}
                         if is_punnet else {})
        action = dict(skill=skill, target=ids[target], destination=ids[dest] if dest else 0, direction=direction)
        t0, s0 = time.time(), steps
        said = skills.run(action) + senses.update()
        record(i, 0, skill, target, dest, direction, said)
        for retry in range(args.retries):
            if (is_punnet and retry > 0 and skills.last_error == "refused: it is shut away"):
                # a failed pick from the punnet can push the fridge drawer (or the door) shut
                # (phase 6 dev D10, the fourth strawberry): open them again and take once more
                for box in (("fixture", "fridge"), ("fixture", "fridge_drawer")):
                    if not skills._is_open(box):
                        a = dict(skill="open", target=ids[box], destination=0, direction="none")
                        got = skills.run(a) + senses.update()
                        record(i, retry, "open", box, None, "none", got)
                        print(json.dumps(dict(i=i, reopen=box[1], feedback=got, error=skills.last_error)), flush=True)
                said = skills.run(action) + senses.update()
                record(i, retry + 1, skill, target, dest, direction, said)
                continue
            if not skills.last_error or skills.last_error.startswith("refused"):
                break
            print(json.dumps(dict(i=i, retry=retry + 1, error=skills.last_error, trace=skills.driver.said[-6:])), flush=True)
            said = skills.run(action) + senses.update()
            record(i, retry + 1, skill, target, dest, direction, said)
        if is_punnet:
            kind = target[1].split("_")[0]
            got = [n for n, was in punnet_before.items() if was and not skills.chef.in_fridge_drawer(n)
                   and gprep.kind_of(n) == kind]
            # a retry leaves the first piece where it fell: name the one resting on the worktop
            got.sort(key=lambda n: not (0.85 < skills.driver.obj_pos(n)[2] < 1.0 and -0.75 < skills.driver.obj_pos(n)[1] < 0.0))
            oracle.punnet[kind] += got[:1]
        if skill == "read" and target[1].startswith("name_card"):
            oracle.reads.append((target[1], said))
        done = [k for k, v in milestones(env).items() if v]
        new = [k for k in done if k not in before]
        print(json.dumps(dict(i=i, skill=skill, target=target[1], dest=dest[1] if dest else None, direction=direction,
                              feedback=said, error=skills.last_error, control_steps=steps - s0,
                              wall=round(time.time() - t0, 1), milestones=len(done), new=new,
                              t=datetime.now().strftime("%H:%M:%S"))), flush=True)
        if skills.last_error and not skills.last_error.startswith("refused"):
            print(json.dumps(dict(i=i, trace=skills.driver.said[-12:])), flush=True)
        i += 1
        # "already out" is benign only for an item standing on the worktop (it came out with a
        # neighbour); one on the floor is a failure
        # "already cut" (one stroke of the knife cut two butters lying side by side), "already
        # open" or "already closed": the state the skill was for already holds
        benign = ((skills.last_error == "refused: it is already out" and target[0] == "item"
                   and target[1] in env._sense_flow()["on_counter"])
                  or skills.last_error in ("refused: it is already cut", "refused: it is already open",
                                           "refused: it is already closed"))
        if args.save_states:
            if skills.last_error and not benign:
                # the state after a failed skill: for a look, not to go on from (last.pkl stays the last good one)
                ckpt.save(os.path.join(args.save_states, "fail.pkl"), env, skills, extra(i - 1))
            else:
                ckpt.save(os.path.join(args.save_states, "last.pkl"), env, skills, extra(i))
                ckpt.save(os.path.join(args.save_states, f"s{i:03d}.pkl"), env, skills, extra(i))
            if new:
                ckpt.save(os.path.join(args.save_states, f"m{len(done):02d}_{new[-1]}.pkl"), env, skills, extra(i))
        if skills.last_error and not benign and (args.stop_on_fail or skills.last_error.startswith("refused")):
            failed = dict(i=i - 1, skill=skill, target=target, error=skills.last_error)
            if args.stop_on_fail:
                break
    ev = env.evaluator_state()
    final = milestones(env)
    print("final milestones:", sum(final.values()), "of", len(final), json.dumps(final), flush=True)
    print("success:", ev["success"], "control steps:", steps, "wall:", round(time.time() - t_run), flush=True)
    if failed:
        print("stopped at:", json.dumps(plain(failed)), flush=True)
    if stream is not None:
        stream.close()
        # gzip with no name and mtime 0: the same rows give the same bytes
        with open(out / PLAIN, "rb") as src, open(out / ACTIONS, "wb") as raw_out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz:
                shutil.copyfileobj(src, gz)
        summary = dict(seed=args.seed, success=bool(ev["success"]), stopped_before_skill=stopped,
                       stopped_at_failure=plain(failed) if failed else None, milestones=final,
                       milestones_completed=sum(final.values()), milestones_required=len(final),
                       control_steps=steps, simulated_seconds=float(env.sim.data.time), latch_steps=latch_steps,
                       latch_digests=latch_digests,
                       final_digest=digest(env), actions_sha256=sha(out / ACTIONS), orders=oracle.orders,
                       scores={k: ev["guest_dessert"].get(k) for k in ("fruit_counts", "door_return", "seat_binding")}
                       if "guest_dessert" in ev else None)
        write_json(out / "summary.json", summary)
        os.remove(out / PLAIN)
        if src_manifest is not None and rows_written == len(prefix):
            # nothing recorded (e.g. --steps at the first skill: a whole copy of a trace that
            # was stopped, to close it): no new segment
            manifest["segments"] = manifest["segments"][:-1]
            manifest["closed_from"] = str(args.cont)
            last = manifest["segments"][-1]
            manifest.update(code_commit=last["code_commit"], code_dirty=last["code_dirty"], sources=last["sources"])
            write_json(out / "manifest.json", manifest)
        print("trace written to", out, flush=True)


if __name__ == "__main__":
    main()
