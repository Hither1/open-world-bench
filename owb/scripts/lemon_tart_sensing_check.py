"""Check the lemon-tart kitchen's sensing against the 21 milestones.

    python -m owb.scripts.lemon_tart_sensing_check --seeds 0 1 2 3

Each stage of the procedure in docs/mobile-manipulation-tasks.md is posed
directly in the simulator: objects, grains, halves, lumps, doors, the oven
button, and the knobs are written into the state, not reached by robot
actions. After every change the environment's own per-step update runs
(fixture state, cuts, oven lock, knob order, sensing, milestones, the baker)
without stepping physics, and the check asserts which milestones latched. It
tests what the kitchen reports, not whether the robot can do the task.

The rules are those of `owb.tasks.lemon_tart_flow.FlowTracker` (the task's one
tracker): the whisk stirs only standing head down in the cup, stirring turns
the loose ingredients into a lump of dough or curd, and the crust and the
filling count once that lump is in the tart pan; one lemon half goes into the
curd and the other back into the fridge; the knobs follow the episode's knob
order (hidden by default) up, and its reverse down; the tart pan stays out on
the counter at the end.
"""
from __future__ import annotations

import argparse

import numpy as np
import robocasa.utils.object_utils as OU

from owb.tasks import lemon_tart_flow as flow
from owb.tasks import lemon_tart_lock as lock
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart import DISHWASHER, FRIDGE, KNOB_OFF, KNOB_ON
from owb.tasks.lemon_tart_env import LemonTart

CONTAINERS = ("flour", "sugar", "egg")
CUTTABLE = tuple(prep.CUTTABLE)
MILESTONES = flow.MILESTONES
RECIPE_CARD = flow.CARD
TOOLS = flow.TOOLS
VESSELS = ("bowl", "saucepan", "tart_pan")
CUPS = ("bowl", "saucepan")  # the vessels with a cup that things go into (the tart pan takes a lump)

COUNTER_TOP = 0.92  # layout 001's counters
# clear counter: left of the sink (x 0.79-1.71), between the sink and the
# toaster oven, and the right-hand counter between the stove and the fridge
SPOTS = {
    "bowl": (0.50, -0.52), "tart_pan": (1.86, -0.50), "flour": (2.12, -0.52), RECIPE_CARD: (2.12, -0.32),
    "knife": (3.62, -0.52), "whisk": (3.62, -0.18), "sugar": (3.85, -0.55), "egg": (3.85, -0.25),
    "saucepan": (4.05, -0.45), "butter": (4.05, -0.15), "lemon": (3.85, -0.08),
}
KNOB_SETTERS = {"function": "set_function", "temperature": "set_temperature", "time": "set_time"}
KNOB_UP = max(0.30, KNOB_ON + 0.05)
HEAD_DOWN = np.array([np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0])  # the whisk's head (+y) pointing down


class Bench:
    def __init__(self, env: LemonTart):
        self.env = env
        self.sim = env.sim
        self.log: list[str] = []
        self.state = None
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
        if env.usable:
            env.prep.update()
        if env.oven_lock is not None:
            env.oven_lock.update()
        if env.knob_order is not None:
            env.knob_order.update()
        env._flow_state_at = None  # the sensing is cached per simulator time, which does not move here
        before = {m for m, v in env.tracker.done.items() if v}
        self.state = env._sense()
        env.tracker.update(self.state)
        env.baker.update(env.tracker)
        env._flow_state_at = None
        self.state = env._sense()  # after the baker (a lump may have appeared)
        env._flow_state_at = None
        newly = [m for m in MILESTONES if env.tracker.done[m] and m not in before]
        self.log += newly
        return newly

    def expect(self, want, label):
        got = self.tick()
        assert sorted(got) == sorted(want), f"{label}: expected {want}, latched {got}\n{self.describe()}"

    def describe(self):
        """The sensed state, without the empty entries, for a failure message."""
        s = self.env._sense()
        lines = [f"  inside: {dict((k, sorted(v)) for k, v in s['inside'].items() if v)}"]
        lines.append(f"  touching: {sorted(tuple(sorted(t)) for t in s['touching'])}  stirring: {sorted(s['stirring'])}")
        lines.append(f"  open: {sorted(s['open'])}  held: {sorted(s['held'])}  knobs: {s['knobs']}")
        lines.append(f"  grains: {dict((k, {p: round(f, 2) for p, f in v.items() if f}) for k, v in s['grains'].items())}")
        lines.append(f"  halves: {s['halves']}  lumps: {s['lumps']}  cut: {s['cut']}")
        lines.append("  vessels: " + str({v: [round(float(c), 3) for c in self.body_pos(v)] for v in VESSELS}))
        return "\n".join(lines)

    def body_pos(self, name):
        return np.array(self.sim.data.body_xpos[self.env.obj_body_id[name]])

    def piece_centres(self):
        """The centre of each half: `butter`, `butter_half_b`, `lemon`, `lemon_half_b`."""
        out = {}
        for name in CUTTABLE:
            (pa, ra), (pb, rb) = self.env.prep.half_poses(name)
            out[name] = pa - ra @ prep.HALF_CENTRE[name]
            out[f"{name}_half_b"] = pb + rb @ prep.HALF_CENTRE[name]
        return out

    def in_container(self, points, name):
        """Grains still inside their own container (as the environment counts them as kept)."""
        rot = np.array(self.sim.data.body_xmat[self.env.obj_body_id[name]]).reshape(3, 3)
        half = 0.5 * np.asarray(self.env.objects[name].size)
        return np.all(np.abs((points - self.body_pos(name)) @ rot) < half + 0.002, axis=1)

    # ---------- moving things ----------
    def contents(self, name):
        """Grains and halves that travel with a container or a vessel when it is moved."""
        env = self.env
        grains = {}
        for ingredient, points in env.prep.grain_positions().items():
            if name in CONTAINERS:
                mask = self.in_container(points, name) if ingredient == name else np.zeros(len(points), bool)
            elif name in CUPS:
                mask = env._in_vessel(points, name)
            else:
                mask = np.zeros(len(points), bool)
            grains[ingredient] = mask
        pieces = []
        if name in CUPS:
            pieces = [p for p, c in self.piece_centres().items() if env._in_vessel(c[None], name)[0]]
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

    def place(self, name, xy, bottom=COUNTER_TOP - 0.001, quat=(1.0, 0.0, 0.0, 0.0)):
        obj = self.env.objects[name]
        centre = np.array([xy[0], xy[1], bottom]) - np.asarray(obj.bottom_offset, dtype=float)
        centre[:2] = xy  # the origin, not the bounding box, goes on the spot
        self.move(name, np.concatenate([centre, quat]))

    def to_counter(self, name):
        self.place(name, SPOTS[name])

    def go_home(self, name):
        if name.endswith("_half_b"):
            self._set(f"{name}_joint", self.home_qpos[name])
            self.sim.forward()
        else:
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
        """The middle of a vessel's floor."""
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        return pos + rot @ np.array([0.0, 0.0, bottom + 0.004])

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
        left = np.flatnonzero(self.in_container(points, ingredient))
        take = left[: int(round(fraction * len(points)))]
        assert len(take) < len(left), f"pouring {fraction} would empty the {ingredient}"
        pos, rot, radius, bottom, rim = env._vessel_frame(vessel)
        floor = self.floor(vessel)[2] + 0.008
        rng = np.random.default_rng(len(take))
        angle = rng.uniform(0, 2 * np.pi, len(take))
        r = rng.uniform(0, 0.4, len(take)) * radius
        target = np.stack([pos[0] + r * np.cos(angle), pos[1] + r * np.sin(angle), np.full(len(take), floor)], axis=1)
        self.set_grains(ingredient, take, target)

    def stand_whisk_in(self, vessel):
        """The whisk upright, head down in the middle of the vessel's cup: stirring."""
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        floor = pos + rot @ np.array([0.0, 0.0, bottom])
        self._set(self._joint("whisk"), np.concatenate([floor + np.array([0.0, 0.0, 0.15]), HEAD_DOWN]))
        self.sim.forward()

    def lump_into_pan(self, lump):
        """Tip the lump of dough or curd out into the tart pan."""
        pan = self.body_pos("tart_pan")
        self._set(f"{lump}_joint", np.concatenate([pan + np.array([0.0, 0.0, 0.02]), [1.0, 0.0, 0.0, 0.0]]))
        self.sim.forward()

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

    # ---------- doors and knobs ----------
    def fixture(self, place):
        env = self.env
        return {FRIDGE: env.fridge, DISHWASHER: env.dishwasher, "toaster_oven": env.toaster_oven}.get(
            place
        ) or env._storage(place)

    def _door(self, place, opening):
        """Open or close `place`. A drawer takes what is in it along (nothing steps the
        physics here, so a drawer slid out from under its contents would leave them behind)."""
        env = self.env
        fixture = self.fixture(place)
        riders, before = [], None
        if place in {d.name for d in env.drawers}:
            env._flow_state_at = None
            inside = env._sense()["inside"]
            riders = [n for n in env.objects if place in inside.get(n, ())]
            body = self.sim.model.jnt_bodyid[self.sim.model.joint_name2id(f"{place}_slidejoint")]
            before = np.array(self.sim.data.body_xpos[body])
        (fixture.open_door if opening else fixture.close_door)(env)
        self.sim.forward()
        if riders:
            delta = np.array(self.sim.data.body_xpos[body]) - before
            for name in riders:
                qpos = self._qpos(self._joint(name))
                qpos[:3] += delta
                self.move(name, qpos)

    def open(self, place):
        if place == "toaster_oven" and self.env.oven_lock is not None:
            self.press_button()
        self._door(place, True)
        return self.tick()

    def close(self, place):
        self._door(place, False)
        return self.tick()

    def shut(self, place, want):
        self._door(place, False)
        self.expect(want, f"close {place}")

    def press_button(self):
        sim = self.sim
        # one quiet step first: the tracker counts presses from the first update after a
        # milestone (in a run there are many steps between the milestone and the press)
        self.tick()
        adr = sim.model.get_joint_qpos_addr(lock.BUTTON_JOINT)
        sim.data.qpos[adr] = lock.BUTTON_TRAVEL
        self.tick()
        sim.data.qpos[adr] = 0.0
        self.tick()

    def knob(self, name, value):
        getattr(self.env.toaster_oven, KNOB_SETTERS[name])(self.env, value)
        return self.tick()


def run(seed: int) -> dict:
    env = LemonTart(seed=seed, flow="full", has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.reset()
    b = Bench(env)
    b.tick()
    homes = env.homes
    order = env.knob_order.order
    stored = [t for t in TOOLS if homes[t] not in (FRIDGE, DISHWASHER)]
    tracker = env.tracker

    # 1. read the recipe
    card_home = homes[RECIPE_CARD]
    assert env.read_recipe() is None, "the card is behind a shut door"
    b.open(card_home)
    assert env.read_recipe() is not None, "the card is in its open drawer or cabinet"
    b.to_counter(RECIPE_CARD)
    b.expect([], "card out")
    b.go_home(RECIPE_CARD)
    b.expect([], "card back, door open")
    b.shut(card_home, ["recipe_stowed"])
    assert env.read_recipe() is None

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

    # 4. crust: flour, sugar and one butter half in the bowl, stirred into dough, tipped into the pan
    b.pour("flour", "bowl", 0.40)
    b.pour("sugar", "bowl", 0.35)
    b.put_piece("butter", b.floor("bowl") + np.array([0.0, 0.0, 0.016]))
    b.expect([], "crust not stirred")
    grains = b.state["grains"]
    assert grains["flour"]["bowl"] >= flow.POURED and grains["flour"]["kept"] >= flow.KEPT, grains
    b.to_counter("whisk")
    b.place("whisk", (b.body_pos("bowl")[0] + 0.12, b.body_pos("bowl")[1]))
    b.expect([], "whisk lying against the bowl")
    b.stand_whisk_in("bowl")
    b.expect(["crust_mixed"], "whisk standing in the bowl")
    b.to_counter("whisk")
    b.expect([], "whisk out: the dough appears")
    assert b.state["lumps"]["dough"] == "bowl", b.describe()
    b.lump_into_pan("dough")
    b.expect(["crust_in_pan"], "dough in the tart pan")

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
            assert b.knob(name, KNOB_UP) == [], f"{name} up"
        assert b.knob(order[-1], KNOB_UP) == [up], f"{order[-1]} up: {b.describe()}"
        for name in reversed(order[1:]):
            assert b.knob(name, 0.0) == [], f"{name} down"
        assert b.knob(order[0], 0.0) == [down], f"{order[0]} down: {b.describe()}"

    load("crust_loaded")
    bake("crust_baked", "knobs_zeroed")
    unload("crust_out")

    # 6. curd: egg, sugar, one lemon half and the other butter half in the saucepan
    b.pour("egg", "saucepan", 0.50)
    b.pour("sugar", "saucepan", 0.30)
    pan = b.floor("saucepan")
    b.put_piece("lemon", pan + np.array([-0.02, 0.0, 0.028]))
    b.put_piece("butter_half_b", pan + np.array([0.02, 0.0, 0.016]))
    b.expect([], "curd not stirred")
    b.stand_whisk_in("saucepan")
    b.expect(["curd_mixed"], "whisk standing in the saucepan")
    b.to_counter("whisk")
    b.expect([], "whisk out: the curd appears")
    assert b.state["lumps"]["curd"] == "saucepan", b.describe()
    burner = b.burner()
    b.place("saucepan", burner[:2], bottom=burner[2] - 0.002)
    b.expect(["curd_started"], "saucepan on the stove")
    b.lump_into_pan("curd")
    b.expect(["tart_filled"], "curd in the tart pan")
    b.to_counter("saucepan")

    # 7. second bake
    load("tart_loaded")
    bake("tart_baked", "knobs_zeroed_again")
    unload("tart_out")

    # 8. ingredients home: the containers, and the lemon half that was not used
    for name in CONTAINERS:
        b.open(homes[name])
        b.go_home(name)
        if name == "egg":
            b.go_home("lemon_half_b")
        b.close(homes[name])
    assert b.log[-1] == "ingredients_restored", b.log[-3:]

    # 9-10. tools: washed (the tart pan stays out), then home
    b.open(DISHWASHER)
    p0, along, middle = b.dishwasher_rack()
    for i, tool in enumerate(flow.WASHED):
        spot = p0 + along * (i + 0.5) / len(flow.WASHED)
        b.place(tool, (spot[0], middle[1]), bottom=p0[2] + 0.03)
    b.shut(DISHWASHER, ["tools_washed"])
    b.open(DISHWASHER)
    for tool in flow.WASHED:
        if homes[tool] not in (FRIDGE, DISHWASHER):
            b.open(homes[tool])
            b.go_home(tool)
            b.close(homes[tool])
        elif homes[tool] == DISHWASHER:
            b.go_home(tool)
    b.shut(DISHWASHER, ["tools_restored"])

    assert sorted(b.log) == sorted(MILESTONES), set(MILESTONES) - set(b.log)
    assert tracker.succeeded, b.describe()
    report = env.evaluator_state()
    restore_doors = {homes[n] for n in flow.RETURNED} & set(env.storage_ids)
    assert report["wrong_opens"] == 0 and report["opens_during_restore"] == len(restore_doors), report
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
