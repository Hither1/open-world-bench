"""Check the lemon-tart kitchen's sensing against the 21 milestones.

    python -m owb.scripts.lemon_tart_sensing_check --seeds 0 1 2 3

Each stage of the procedure in docs/mobile-manipulation-tasks.md is posed
directly in the simulator: objects, grains, halves, doors, the oven button,
and the knobs are written into the state, not reached by robot actions. After
every change the environment's own per-step update runs (fixture state, cuts,
oven lock, knob order, sensing, milestones) without stepping physics, and the
check asserts which milestones latched. It tests what the kitchen reports, not
whether the robot can do the task.
"""
from __future__ import annotations

import argparse

import numpy as np
import robocasa.utils.object_utils as OU

from owb.tasks import lemon_tart_lock as lock
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart import (
    CONTAINERS,
    CUTTABLE,
    DISHWASHER,
    FRIDGE,
    MILESTONES,
    RECIPE_CARD,
    TOOLS,
)
from owb.tasks.lemon_tart_env import LemonTart

COUNTER_TOP = 0.92  # layout 001's counters
# clear counter: left of the sink (x 0.79-1.71), between the sink and the
# toaster oven, and the right-hand counter between the stove and the fridge
SPOTS = {
    "bowl": (0.50, -0.52), "tart_pan": (1.86, -0.50), "flour": (2.12, -0.52), RECIPE_CARD: (2.12, -0.32),
    "knife": (3.62, -0.52), "whisk": (3.62, -0.18), "sugar": (3.85, -0.55), "egg": (3.85, -0.25),
    "saucepan": (4.05, -0.45), "butter": (4.05, -0.15), "lemon": (3.85, -0.08),
}
KNOB_SETTERS = {"function": "set_function", "temperature": "set_temperature", "time": "set_time"}


class Bench:
    def __init__(self, env: LemonTart):
        self.env = env
        self.sim = env.sim
        self.log: list[str] = []
        self.home_qpos = {name: self._qpos(self._joint(name)) for name in env.objects}
        for name in CUTTABLE:
            self.home_qpos[f"{name}_half_b"] = self._qpos(f"{name}_half_b_joint")

    # ---------- reading and writing the state ----------
    def _joint(self, name):
        return self.env.objects[name].joints[0]

    def _qpos(self, joint):
        return np.array(self.sim.data.get_joint_qpos(joint), dtype=float)

    def _set(self, joint, qpos):
        self.sim.data.set_joint_qpos(joint, np.asarray(qpos, dtype=float))
        adr = self.sim.model.get_joint_qvel_addr(joint)
        self.sim.data.qvel[adr[0] : adr[1]] = 0.0

    def tick(self) -> list[str]:
        """The pre-physics part of LemonTart._post_action, on the posed state."""
        env = self.env
        self.sim.forward()
        env.update_state()
        env.prep.update()
        if env.oven_lock is not None:
            env.oven_lock.update()
        if env.knob_order is not None:
            env.knob_order.update()
        before = list(env.tracker.latched)
        env._score()
        newly = [m for m in env.tracker.latched if m not in before]
        self.log += newly
        return newly

    def expect(self, want, label):
        got = self.tick()
        assert sorted(got) == sorted(want), f"{label}: expected {want}, latched {got}\n{self.describe()}"

    def describe(self):
        """The sensed state, without the empty entries, for a failure message."""
        s = self.env._sensed
        lines = [f"  {key}: {dict((k, sorted(v)) for k, v in s[key].items() if v)}" for key in ("inside", "touching")]
        lines.append(f"  open: {sorted(s['open'])}  held: {sorted(s['held'])}  knobs: {s['knobs']}")
        lines.append(f"  grains: {dict((k, {p: round(f, 2) for p, f in v.items() if f}) for k, v in s['grains'].items())}")
        centres = {k: [round(float(c), 3) for c in v] for k, v in self.env._piece_centres().items()}
        lines.append(f"  half centres: {centres}  vessels: " + str({v: [round(float(c), 3) for c in self.body_pos(v)] for v in ("bowl", "saucepan", "tart_pan")}))
        return "\n".join(lines)

    def body_pos(self, name):
        return np.array(self.sim.data.body_xpos[self.env.obj_body_id[name]])

    # ---------- moving things ----------
    def contents(self, name):
        """Grains and halves that travel with a container or a vessel when it is moved."""
        env = self.env
        grains = {}
        for ingredient, points in env.prep.grain_positions().items():
            if name in CONTAINERS:
                mask = env._in_container(points, name) if ingredient == name else np.zeros(len(points), bool)
            elif name in ("bowl", "saucepan", "tart_pan"):
                mask = env._in_vessel(points, name)
            else:
                mask = np.zeros(len(points), bool)
            grains[ingredient] = mask
        pieces = []
        if name in ("bowl", "saucepan", "tart_pan"):
            pieces = [p for p, c in env._piece_centres().items() if env._in_vessel(c[None], name)[0]]
        return grains, pieces

    def move(self, name, qpos, carry=True):
        """Set an object's free joint; its contents and an uncut second half move with it."""
        old = self.body_pos(name)
        grains, pieces = self.contents(name) if carry else ({}, [])
        self._set(self._joint(name), qpos)
        if name in CUTTABLE and not self.env.prep.cut[name]:
            self._set(f"{name}_half_b_joint", qpos)
        self.sim.forward()
        delta = self.body_pos(name) - old
        for ingredient, mask in grains.items():
            if mask.any():
                points = self.env.prep.grain_positions()[ingredient]
                self.set_grains(ingredient, np.flatnonzero(mask), points[mask] + delta)
        for piece in pieces:
            self.shift_piece(piece, delta)

    def place(self, name, xy, bottom=COUNTER_TOP - 0.001):
        obj = self.env.objects[name]
        centre = np.array([xy[0], xy[1], bottom]) - np.asarray(obj.bottom_offset, dtype=float)
        centre[:2] = xy  # the origin, not the bounding box, goes on the spot
        self.move(name, np.concatenate([centre, [1.0, 0.0, 0.0, 0.0]]))

    def to_counter(self, name):
        self.place(name, SPOTS[name])

    def go_home(self, name):
        self.move(name, self.home_qpos[name])

    def shift_piece(self, piece, delta):
        joint = self._piece_joint(piece)
        qpos = self._qpos(joint)
        qpos[:3] += delta
        self._set(joint, qpos)
        self.sim.forward()

    def _piece_joint(self, piece):
        return f"{piece}_joint" if piece.endswith("_half_b") else self._joint(piece)

    def floor(self, vessel):
        """The middle of a vessel's floor, from its bounding box."""
        centre = self.body_pos(vessel)
        return centre + np.array([0.0, 0.0, float(self.env.objects[vessel].bottom_offset[2]) + 0.004])

    def put_piece(self, piece, centre):
        """Put a half's centre at `centre`, upright."""
        name = piece.replace("_half_b", "")
        offset = prep.HALF_CENTRE[name] * (1 if piece.endswith("_half_b") else -1)
        self._set(self._piece_joint(piece), np.concatenate([np.asarray(centre) - offset, [1.0, 0, 0, 0]]))
        self.sim.forward()

    def set_grains(self, ingredient, indices, points):
        model, data = self.sim.model, self.sim.data
        for i, point in zip(indices, points):
            for axis, value in zip("xyz", point):
                joint = f"{ingredient}_grain_{i}_{axis}"
                data.qpos[model.get_joint_qpos_addr(joint)] = value
        self.sim.forward()

    def pour(self, ingredient, vessel, fraction):
        """Move this fraction of all the ingredient's grains out of its container into the vessel."""
        env = self.env
        points = env.prep.grain_positions()[ingredient]
        left = np.flatnonzero(env._in_container(points, ingredient))
        take = left[: int(round(fraction * len(points)))]
        assert len(take) < len(left), f"pouring {fraction} would empty the {ingredient}"
        centre = self.body_pos(vessel)
        obj = env.objects[vessel]
        floor = self.floor(vessel)[2] + 0.008
        rng = np.random.default_rng(len(take))
        angle = rng.uniform(0, 2 * np.pi, len(take))
        radius = rng.uniform(0, 0.4, len(take)) * 0.5 * min(obj.size[0], obj.size[1])
        target = np.stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle),
                           np.full(len(take), floor)], axis=1)
        self.set_grains(ingredient, take, target)

    def touch(self, tool, target):
        """Rest `tool` inside or against `target` so their geometry meets."""
        centre = self.body_pos(target)
        obj = self.env.objects[target]
        bottom = centre[2] + float(obj.bottom_offset[2]) + 0.002
        self.place(tool, centre[:2], bottom=bottom)

    def pour_over(self, vessel, other):
        """Set `vessel` down in `other` (the tart pan), touching its floor or its fluted wall."""
        obj = self.env.objects[other]
        floor = self.body_pos(other)[2] + float(obj.bottom_offset[2]) + prep.TART_PAN_BOTTOM - 0.001
        self.place(vessel, self.body_pos(other)[:2], bottom=floor)

    # ---------- doors and knobs ----------
    # ---------- where things go, from this episode's fixtures ----------
    def oven_rack(self):
        p0, px, py, _ = self.env.toaster_oven.get_int_sites(relative=False)["rack0"]
        return (px + py) / 2 + np.array([0.0, 0.0, 0.005])

    def dishwasher_rack(self):
        p0, px, py, _ = self.env.dishwasher.get_int_sites(relative=False)["rack1"]
        return p0, px - p0, (px + py) / 2

    def burner(self):
        stove = self.env.stove
        offset = stove.get_reset_regions(self.env)["front_left"]["offset"]
        return np.asarray(OU.get_pos_after_rel_offset(stove, offset), dtype=float)

    def fixture(self, place):
        env = self.env
        return {FRIDGE: env.fridge, DISHWASHER: env.dishwasher, "toaster_oven": env.toaster_oven}.get(
            place
        ) or env.storage[place]

    def open(self, place):
        if place == "toaster_oven" and self.env.oven_lock is not None:
            self.press_button()
        self.fixture(place).open_door(self.env)
        return self.tick()

    def close(self, place):
        self.fixture(place).close_door(self.env)
        return self.tick()

    def shut(self, place, want):
        self.fixture(place).close_door(self.env)
        self.expect(want, f"close {place}")

    def press_button(self):
        sim = self.sim
        adr = sim.model.get_joint_qpos_addr(lock.BUTTON_JOINT)
        sim.data.qpos[adr] = lock.BUTTON_TRAVEL
        self.tick()
        sim.data.qpos[adr] = 0.0
        self.tick()

    def knob(self, name, value):
        getattr(self.env.toaster_oven, KNOB_SETTERS[name])(self.env, value)
        return self.tick()


def run(seed: int) -> dict:
    env = LemonTart(seed=seed, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.reset()
    b = Bench(env)
    homes = env.homes
    order = env.knob_order.order
    stored = [t for t in TOOLS if homes[t] not in (FRIDGE, DISHWASHER)]
    tracker = env.tracker

    # 1. read the recipe
    card_home = homes[RECIPE_CARD]
    b.open(card_home)
    assert tracker.card_readable(env._sensed), "the card is in its open drawer or cabinet"
    b.to_counter(RECIPE_CARD)
    b.expect([], "card out")
    b.go_home(RECIPE_CARD)
    b.expect([], "card back, door open")
    b.shut(card_home, ["recipe_stowed"])
    assert not tracker.card_readable(env._sensed)

    # 2. tools, then ingredients
    for tool in stored:
        b.open(homes[tool])
        b.to_counter(tool)
        b.close(homes[tool])
    b.open(DISHWASHER)
    for tool in TOOLS:
        if homes[tool] == DISHWASHER:
            b.to_counter(tool)
    b.shut(DISHWASHER, ["tools_out"])
    b.open(FRIDGE)
    for name in ("butter", "egg", "lemon"):
        b.to_counter(name)
    b.expect([], "fridge still open")
    b.close(FRIDGE)
    b.open(homes["flour"])
    b.to_counter("flour")
    b.close(homes["flour"])
    b.open(homes["sugar"])
    b.to_counter("sugar")
    b.shut(homes["sugar"], ["ingredients_out"])

    # 3. cut: release the weld and part the halves
    for name in CUTTABLE:
        env.prep._set_cut(name, True)
        b.shift_piece(f"{name}_half_b", np.array([0.0, 0.004, 0.0]))
        b.expect([], f"{name} halves 4 mm apart")
        b.shift_piece(f"{name}_half_b", np.array([0.0, 0.020, 0.0]))
        b.expect([f"{name}_cut"], f"{name} cut")

    # 4. crust
    b.pour("flour", "bowl", 0.40)
    b.pour("sugar", "bowl", 0.35)
    b.put_piece("butter", b.floor("bowl") + np.array([0.0, 0.0, 0.016]))
    b.expect([], "crust not stirred")
    grains = env._sensed["grains"]
    assert grains["flour"]["bowl"] >= 0.30 and grains["flour"]["source"] >= 0.10, grains
    b.touch("whisk", "bowl")
    b.expect(["crust_mixed"], "whisk in the bowl")
    b.to_counter("whisk")
    b.pour_over("bowl", "tart_pan")
    b.expect(["crust_in_pan"], "bowl against the tart pan")
    b.to_counter("bowl")

    def load(expect):
        b.open("toaster_oven")
        rack = b.oven_rack()
        b.place("tart_pan", rack[:2], bottom=rack[2])
        b.expect([], "oven door open")
        b.shut("toaster_oven", [expect])

    def unload(expect):
        b.open("toaster_oven")
        b.to_counter("tart_pan")
        b.expect([], "oven door open")
        b.shut("toaster_oven", [expect])

    def bake(up, down):
        for name in order[:-1]:
            assert b.knob(name, 0.30) == []
        assert b.knob(order[-1], 0.30) == [up]
        for name in reversed(order[1:]):
            assert b.knob(name, 0.0) == []
        assert b.knob(order[0], 0.0) == [down]

    load("crust_loaded")
    bake("crust_baked", "knobs_zeroed")
    unload("crust_out")

    # 6. curd
    b.pour("egg", "saucepan", 0.50)
    b.pour("sugar", "saucepan", 0.30)
    pan = b.floor("saucepan")
    b.put_piece("lemon", pan + np.array([-0.025, 0.0, 0.028]))
    b.put_piece("lemon_half_b", pan + np.array([0.025, 0.0, 0.028]))
    b.put_piece("butter_half_b", pan + np.array([0.0, 0.03, 0.016]))
    b.touch("whisk", "saucepan")
    b.expect(["curd_mixed"], "whisk in the saucepan")
    b.to_counter("whisk")
    burner = b.burner()
    b.place("saucepan", burner[:2], bottom=burner[2] - 0.002)
    b.expect(["curd_started"], "saucepan on the stove")
    b.pour_over("saucepan", "tart_pan")
    b.expect(["tart_filled"], "saucepan against the tart pan")
    b.to_counter("saucepan")

    # 7. second bake
    load("tart_loaded")
    bake("tart_baked", "knobs_zeroed_again")
    unload("tart_out")

    # 8. ingredients home
    for name in CONTAINERS:
        b.open(homes[name])
        b.go_home(name)
        b.close(homes[name])
    assert b.log[-1] == "ingredients_restored", b.log[-3:]

    # 9-10. tools
    b.open(DISHWASHER)
    p0, along, middle = b.dishwasher_rack()
    for i, tool in enumerate(TOOLS):
        spot = p0 + along * (i + 0.5) / len(TOOLS)
        b.place(tool, (spot[0], middle[1]), bottom=p0[2] + 0.03)
    b.shut(DISHWASHER, ["tools_washed"])
    b.open(DISHWASHER)
    for tool in stored:
        b.open(homes[tool])
        b.go_home(tool)
        b.close(homes[tool])
    for tool in TOOLS:
        if homes[tool] == DISHWASHER:
            b.go_home(tool)
    b.shut(DISHWASHER, ["tools_restored"])

    assert sorted(b.log) == sorted(MILESTONES), set(MILESTONES) - set(b.log)
    assert tracker.succeeded
    report = env.evaluator_state()
    assert report["wrong_opens"] == 0 and report["opens_during_restore"] == 3, report
    env.close()
    return {"seed": seed, "homes": homes, "knob_order": list(order), "milestones": len(b.log),
            "opens_during_restore": report["opens_during_restore"], "wrong_opens": report["wrong_opens"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    args = parser.parse_args()
    for seed in args.seeds:
        try:
            print(run(seed), flush=True)
        except AssertionError:
            print(f"seed {seed} failed", flush=True)
            raise


if __name__ == "__main__":
    main()
