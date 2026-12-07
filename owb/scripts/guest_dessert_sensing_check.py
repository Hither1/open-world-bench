"""Check the guest dessert's sensing and tracker against the 30 milestones (phase 4).

    PYTHONPATH=. python owb/scripts/guest_dessert_sensing_check.py --seeds 0 1 2 3 4 5 6 7 [--errors]

As `lemon_tart_sensing_check` does for the lemon tart, each stage of the
procedure in docs/guest-dessert-task.md is posed directly in the simulator:
objects, pieces, grains, lumps, doors, drawers, the oven button, the knobs and
the robot's base are written into the state, not reached by robot actions.
After every change the environment's own per-step update
(`GuestDessert.flow_update`: fixture state, cuts, oven lock, knob order,
sensing, mixing, text channels, milestones, baking, the break) runs without
stepping the physics, the control step and the simulated time are advanced,
and the check asserts which milestones latched. A name card is "held" by
patching both finger contacts into the sensed contacts, as the phase-3 tests
do. It tests what the scene reports, not whether a robot can do the task.

Things that only have to be outside storage are put in the air in the
middle of the kitchen (`stage`), away from the gripper; what has to rest on a
surface (tart pans on the counter, saucepans on the stove and the counter,
pans on the placemats) is put 1.5 mm into it so that the collision pass finds
the contact.

With `--errors` each seed is run again four times with one deliberate error
(an extra blueberry taken, a wrong door opened first on the way back, two
tarts first set at each other's seats, a wrong knob first in the afternoon),
and the check asserts that only that error's score moved.

Prints one JSON line per run. Needs robocasa.
"""
from __future__ import annotations

import argparse
import json
import types

import numpy as np

from owb.scripts import guest_dessert_posed as posed
from owb.tasks import guest_dessert_flow as gflow
from owb.tasks import guest_dessert_mix as mix
from owb.tasks import guest_dessert_prep as gprep
from owb.tasks import guest_dessert_world as world
from owb.tasks import lemon_tart_lock as lock
from owb.tasks.lemon_tart import DISHWASHER, FRIDGE, TOASTER_OVEN

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")
CARD = gflow.CARD
KNOB_SETTERS = {"function": "set_function", "temperature": "set_temperature", "time": "set_time"}
KITCHEN_STANCE = (2.75, -1.6)  # the base in the middle of the kitchen, clear of every door swing
ROOM_STANCE_U = 1.0  # the base this far into a room, on the doorway's axis
INTO = 0.0015  # resting things are put this far into their surface
# counter spots (layout 001: counter at z 0.92 for x 0.3-0.7, 1.8-2.2, 3.6-4.2)
TART_SPOTS = ((3.66, -0.52), (3.78, -0.52), (3.90, -0.52), (4.02, -0.52))
SAUCEPAN_SPOTS = ((0.40, -0.40), (0.62, -0.40), (1.95, -0.40), (2.15, -0.40))
BOWL_SPOT = (1.25, -1.0, 1.55)  # in the air
WHISK_SPOT = (0.75, -1.25, 1.65)
KNIFE_SPOT = (0.45, -2.75, 2.55)  # far from every piece, so the cut test never fires
VESSEL_ROW = dict(x0=1.6, pitch=0.25, y=-1.0, z=1.65)  # saucepans and tart pans in the air
PIECE_ROW = dict(x0=0.8, pitch=0.13, y=-2.3, z=1.95, per_row=28, layer=0.25)
ERRORS = ("extra_blueberry", "wrong_door", "swapped_seat", "wrong_knob")


class Bench:
    def __init__(self, env, settle_steps=5):
        self.env = env
        self.sim = env.sim
        self.kit = env.prep
        self.log: list[str] = []
        self.reward = 0
        zero = np.zeros(env.action_dim)
        for _ in range(settle_steps):  # let the cards and everything else come to rest in contact
            env.step(zero)
        self.kit.grain_sleep = False
        self.kit.wake_all(keep_frozen=True)
        self.home = {}
        for name in env.objects:
            self.home[name] = self._qpos(env.objects[name].joints[0])
        for piece in gprep.CUT_PIECES + gprep.BLUEBERRIES:
            self.home[piece] = self._qpos(self.kit._free_joint(piece))
            if piece in gprep.CUT_PIECES:
                self.home[f"{piece}_half_b"] = self._qpos(f"{piece}_half_b_joint")
        self.staged = 0
        self.vessel_slot = {}
        self.put_base(KITCHEN_STANCE)

    # ---------- the state ----------
    def _qpos(self, joint):
        return np.array(self.sim.data.get_joint_qpos(joint), dtype=float)

    def _set(self, joint, qpos):
        sim = self.sim
        adr = sim.model.get_joint_qpos_addr(joint)
        vadr = sim.model.get_joint_qvel_addr(joint)
        sim.data.qpos[adr[0]:adr[1]] = np.asarray(qpos, float)
        sim.data.qvel[vadr[0]:vadr[1]] = 0.0

    def sense(self):
        self.sim.forward()
        self.env._flow_state_at = None
        return self.env._sense_flow()

    def tick(self) -> list[str]:
        """One control step without physics: the environment's post-physics update on the posed state."""
        env = self.env
        env.timestep += 1
        self.sim.data.time += env.control_timestep
        self.sim.forward()
        before = len(env.tracker.latch_order)
        env.flow_update()
        self.reward += env.tracker.consume_reward()
        new = env.tracker.latch_order[before:]
        self.log += new
        return list(new)

    def expect(self, want, label):
        got = self.tick()
        assert got == list(want), f"{label}: expected {list(want)}, latched {got}\n{self.describe()}"

    def describe(self):
        s = self.env._flow_state
        keys = ("open", "held", "on_counter", "on_stove", "on_table")
        lines = [f"  {k}: {sorted(s[k])}" for k in keys]
        lines.append(f"  inside: {dict((k, sorted(v)) for k, v in s['inside'].items())}")
        lines.append(f"  lumps: {s['lumps']}  lump_kind: {s['lump_kind']}  on_mat: {s['on_mat']}")
        lines.append(f"  room: {s.get('room')}  time_of_day: {s['time_of_day']}  knobs: {s['knobs']['values']}")
        lines.append(f"  oven: {s['oven']}  done: {[m for m, v in self.env.tracker.done.items() if v]}")
        return "\n".join(lines)

    def body_pos(self, name):
        return np.array(self.sim.data.body_xpos[self.env.obj_body_id[name]])

    # ---------- the base ----------
    def put_base(self, xy):
        """Teleport the mobile base so that its centre site is at world xy (yaw unchanged)."""
        sim = self.sim
        d = sim.data._data
        sid = self.env._sense_ids()["base_site"]
        joints = [sim.model.joint_name2id(f"mobilebase0_joint_mobile_{a}") for a in ("forward", "side")]
        for _ in range(3):
            sim.forward()
            delta = np.asarray(xy, float) - np.array(d.site_xpos[sid][:2])
            A = np.array([d.xaxis[j][:2] for j in joints]).T
            dq = np.linalg.solve(A, delta)
            for j, v in zip(joints, dq):
                d.qpos[sim.model._model.jnt_qposadr[j]] += v
        sim.forward()
        assert np.linalg.norm(np.array(d.site_xpos[sid][:2]) - xy) < 0.01

    def room_stance(self, door):
        return world.to_world(door, ROOM_STANCE_U, 0.0)

    # ---------- moving things with what is in them ----------
    def _cup(self, vessel):
        if vessel in mix.VESSELS:
            return self.env._vessel_frame(vessel)[0]
        return self.body_pos(vessel)

    def contents(self, name):
        """Joints (free, translated) and grain indices that travel with `name` when it is moved."""
        env, kit = self.env, self.kit
        s = self.sense()
        joints, grains = [], {}
        if name in mix.VESSELS:
            for g, where in s["grain_where"].items():
                idx = np.flatnonzero(where == name)
                if len(idx):
                    grains[g] = idx
            for piece, info in s["pieces"].items():
                for k, v in enumerate(info["vessel"]):
                    if v == name:
                        joints.append(self.kit._free_joint(piece) if k == 0 or info["kind"] == "blueberry"
                                      else f"{piece}_half_b_joint")
        if name in mix.VESSELS or name in gprep.TART_PANS:
            joints += [f"{lump}_joint" for lump, where in s["lumps"].items() if where == name]
        if name in gprep.GRAINS:
            points = kit.grain_positions()[name]
            bid = env.obj_body_id[name]
            pos = np.array(self.sim.data.body_xpos[bid])
            rot = np.array(self.sim.data.body_xmat[bid]).reshape(3, 3)
            idx = np.flatnonzero(kit._inside(name, points, pos, rot) & ~kit.frozen[name])
            grains[name] = idx
        return joints, grains

    def _translate(self, joint, delta):
        q = self._qpos(joint)
        q[:3] += delta
        self._set(joint, q)

    def _move_grains(self, name, idx, delta):
        ids = self.kit.ids()
        points = self.kit.grain_positions()[name]
        for i in idx:
            self.sim.data.qpos[ids["grain_adr"][name][i]] = points[i] + delta
            self.sim.data.qvel[ids["grain_dof"][name][i]] = 0.0

    def move(self, name, put):
        """Move an object by calling `put()`, which sets its pose; what is in it moves along."""
        joints, grains = self.contents(name)
        self.sim.forward()
        before = self._cup(name)
        put()
        self.sim.forward()
        delta = self._cup(name) - before
        for joint in joints:
            self._translate(joint, delta)
        for g, idx in grains.items():
            self._move_grains(g, idx, delta)
        self.sim.forward()

    def set_object(self, name, pos, quat=(1.0, 0.0, 0.0, 0.0)):
        self.move(name, lambda: self._set(self.env.objects[name].joints[0], np.concatenate([pos, quat])))

    def go_home(self, name):
        self.move(name, lambda: self._set(self.env.objects[name].joints[0], self.home[name]))

    def stage_xyz(self):
        r = PIECE_ROW
        k = self.staged
        self.staged += 1
        layer, i = divmod(k, r["per_row"])
        return np.array([r["x0"] + r["pitch"] * i, r["y"] - 0.2 * (layer % 2), r["z"] + r["layer"] * (layer // 2)])

    def stage(self, name):
        """Put an object (or a whole piece) in the air in the middle of the kitchen."""
        if name in gprep.CUT_PIECES or name in gprep.BLUEBERRIES:
            self.put_piece(name, self.stage_xyz())
            return
        if name in gflow.FOOD_VESSELS:
            k = self.vessel_slot.setdefault(name, len(self.vessel_slot))
            r = VESSEL_ROW
            pos = np.array([r["x0"] + r["pitch"] * (k % 8), r["y"] - 0.25 * (k // 8), r["z"]])
        elif name == "bowl":
            pos = np.array(BOWL_SPOT)
        elif name == "whisk":
            pos = np.array(WHISK_SPOT)
        elif name == "knife":
            pos = np.array(KNIFE_SPOT)
        else:
            pos = self.stage_xyz()
        self.set_object(name, pos)

    # ---------- pieces ----------
    def put_piece(self, piece, pos):
        """Move a whole piece (both halves, or a blueberry) so that half A's body is at `pos`."""
        joint = self.kit._free_joint(piece)
        delta = np.asarray(pos, float) - self._qpos(joint)[:3]
        self._translate(joint, delta)
        if piece in gprep.CUT_PIECES and not self.kit.cut[piece]:
            self._translate(f"{piece}_half_b_joint", delta)
        self.sim.forward()

    def unit_home(self, piece, k):
        key = piece if k == 0 else f"{piece}_half_b"
        joint = self.kit._free_joint(piece) if k == 0 else f"{piece}_half_b_joint"
        self._set(joint, self.home[key])

    def cut(self, piece, gap=0.02):
        self.kit._set_cut(piece, True)
        self._translate(f"{piece}_half_b_joint", np.array([gap, 0.0, 0.0]))
        self.sim.forward()

    def unit_into(self, piece, k, vessel, offset=(0.0, 0.0), lift=0.015):
        """Lay one unit (a half, or a blueberry) in a vessel, its centre `lift` above the cup's floor."""
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        target = pos + rot @ np.array([offset[0], offset[1], bottom + lift])
        if piece in gprep.BLUEBERRIES:
            self._set(f"{piece}_joint", np.concatenate([target, [1.0, 0.0, 0.0, 0.0]]))
        else:
            centre = np.asarray(gprep.CUT_SPEC[gprep.kind_of(piece)]["centre"], float)
            sign = -1.0 if k == 0 else 1.0
            joint = self.kit._free_joint(piece) if k == 0 else f"{piece}_half_b_joint"
            self._set(joint, np.concatenate([target - sign * centre, [1.0, 0.0, 0.0, 0.0]]))
        self.sim.forward()

    def grains_into(self, name, vessel, n=9):
        """n grains of `name`, still in their container, laid on the floor of `vessel`."""
        kit = self.kit
        _, grains = self.contents(name)
        idx = grains[name][:n]
        assert len(idx) == n, f"only {len(grains[name])} {name} grains left"
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        ids = kit.ids()
        for j, i in enumerate(idx):
            a, b = divmod(j % 9, 3)
            local = np.array([0.013 * (a - 1), 0.013 * (b - 1), bottom + 0.008 + 0.011 * (j // 9)])
            self.sim.data.qpos[ids["grain_adr"][name][i]] = pos + rot @ local
            self.sim.data.qvel[ids["grain_dof"][name][i]] = 0.0
        self.sim.forward()

    def whisk_in(self, vessel):
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        q = np.array([np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0.0, 0.0])
        self._set(self.env.objects["whisk"].joints[0], np.concatenate([pos + np.array([0.0, 0.0, rim + 0.06]), q]))
        self.sim.forward()

    def whisk_away(self):
        self._set(self.env.objects["whisk"].joints[0], np.concatenate([WHISK_SPOT, [1.0, 0.0, 0.0, 0.0]]))
        self.sim.forward()

    def lump_into_pan(self, lump, pan):
        self._set(f"{lump}_joint", np.concatenate([self.body_pos(pan) + np.array([0.0, 0.0, 0.012]),
                                                   [1.0, 0.0, 0.0, 0.0]]))
        self.sim.forward()

    # ---------- vessels on surfaces ----------
    def tart_pan_on(self, pan, xy, z_from=1.3, floor=None):
        # the world's own collision geoms are transparent, and mj_ray skips those: the
        # placemats' height is given, not cast for
        floor = self.kit.surface_z(xy, z_from) if floor is None else floor
        self.move(pan, lambda: posed.put_tart_pan(self.env, pan, xy, floor - INTO - posed.GAP))

    def saucepan_on(self, pan, xy, z_from=1.3, handle=(0.0, -1.0)):
        floor = self.kit.surface_z(xy, z_from)
        self.move(pan, lambda: posed.put_saucepan(self.env, pan, xy, handle, floor - INTO - posed.GAP))

    def oven_spots(self):
        p0, px, py, pz = [np.asarray(p, float) for p in self.env.toaster_oven.get_int_sites(relative=False)["rack0"][:4]]
        centre = 0.5 * (px + py)
        out = []
        for k in range(4):
            i, j = k % 2, k // 2
            out.append((centre[:2] + np.array([(i - 0.5) * posed.OVEN_PITCH, (0.5 - j) * posed.OVEN_PITCH]), p0[2] + 0.05))
        return out

    def fridge_spots(self):
        q0, qx, qy, qz = [np.asarray(p, float) for p in self.env.fridge.get_int_sites(relative=False)[posed.FRIDGE_SHELF][:4]]
        mid = 0.5 * (q0[0] + qx[0])
        geo = self.kit.saucepan_geometry()
        pot_r = 0.5 * (geo["xmax"] - geo["xmin"])
        back_y = qy[1] - 0.02 - pot_r
        front_y = q0[1] + 0.03 + gprep.TART_PAN_RADIUS
        sauce = [((mid + (k - 1.5) * posed.FRIDGE_PITCH, back_y), q0[2] + 0.08) for k in range(4)]
        tart = [((mid + (k - 1.5) * (2 * gprep.TART_PAN_RADIUS + 0.01), front_y), q0[2] + 0.08) for k in range(4)]
        return sauce, tart

    def dishwasher_spots(self, n):
        p0, px, py, pz = [np.asarray(p, float) for p in self.env.dishwasher.get_int_sites(relative=False)["rack1"][:4]]
        middle = 0.5 * (px + py)
        return [np.array([p0[0] + (px - p0)[0] * (i + 0.5) / n, middle[1], p0[2] + 0.03]) for i in range(n)]

    # ---------- doors, drawers and knobs ----------
    def fixture(self, place):
        env = self.env
        return {FRIDGE: env.fridge, DISHWASHER: env.dishwasher, TOASTER_OVEN: env.toaster_oven}.get(place) or env._storage(place)

    def open(self, place):
        if place == TOASTER_OVEN:
            self.press_button()
        self.fixture(place).open_door(self.env)
        return self.tick()

    def close(self, place):
        self.fixture(place).close_door(self.env)
        return self.tick()

    def press_button(self):
        adr = self.sim.model.get_joint_qpos_addr(lock.BUTTON_JOINT)
        self.sim.data.qpos[adr] = lock.BUTTON_TRAVEL
        assert self.tick() == []
        self.sim.data.qpos[adr] = 0.0
        assert self.tick() == []

    def knob(self, name, value):
        getattr(self.env.toaster_oven, KNOB_SETTERS[name])(self.env, value)
        return self.tick()

    def hold_card(self, card, on):
        """Both finger pads on `card` (contacts patched in) and the card 5 cm up; or let go, back in its place."""
        env = self.env
        if on:
            original = env.__dict__.setdefault("_bench_contacts", env._contacts)
            env._contacts = types.MethodType(
                lambda self_, ids: original(ids) | {frozenset((card, "finger_1")), frozenset((card, "finger_2"))}, env)
            q = self.home[card].copy()
            q[2] += 0.05
            self._set(env.objects[card].joints[0], q)
        else:
            env._contacts = env.__dict__.pop("_bench_contacts")
            self._set(env.objects[card].joints[0], self.home[card])
        self.sim.forward()


# ---------------------------------------------------------------- the procedure
def run(env, errors=(), seed=None) -> dict:
    """Pose the whole procedure on a fresh reset; `errors` from ERRORS. Returns the evaluator state."""
    errors = set(errors)
    assert errors <= set(ERRORS), errors
    env.reset()
    b = Bench(env)
    tracker = env.tracker
    homes = env.homes
    order = list(env.knob_order.order)
    need = env.needed()
    guests = env.guests
    living = env.living_room_door()
    assert tracker.living_door == living and tracker.orders == {s: g["kind"] for s, g in guests.items()}
    kinds = [guests[f"seat_{j}"]["kind"] for j in range(gprep.N_TARTS)]  # saucepan_j and tart_pan_j make seat_j's tart
    held = b.sense()["held"]
    assert not held, held
    assert b.tick() == []

    # 1. find the living room
    world.set_door(env, living, 1.5)
    b.expect([], "living-room door open")
    b.put_base(b.room_stance(living))
    b.expect(["living_room_found"], "base in the living room")

    # 2. read the four name cards
    for k, card in enumerate(gprep.NAME_CARDS):
        b.hold_card(card, True)
        b.expect([], f"{card} held")
        s = env._flow_state
        assert s["name_card_shown"] == card and env.read_name_card() == env.name_card_text(card), card
        b.hold_card(card, False)
        b.expect(["cards_read"] if k == len(gprep.NAME_CARDS) - 1 else [], f"{card} put back")
    assert env._flow_state["on_table"] >= set(gprep.NAME_CARDS)

    # 3. back to the kitchen (the living-room door stays open until the break)
    b.put_base(KITCHEN_STANCE)
    b.expect(["back_in_kitchen"], "base in the kitchen")

    # 4. read the recipe
    card_home = homes[CARD]
    assert b.open(card_home) == []
    b.stage(CARD)
    b.expect([], "recipe card out")
    b.go_home(CARD)
    b.expect([], "recipe card back, door open")
    assert b.close(card_home) == ["recipe_stowed"], b.describe()

    # 5. ingredients out of the fridge, flour and sugar out of their homes
    assert b.open(FRIDGE) == []
    for name in gprep.BUTTERS + ("egg",):
        b.stage(name)
    taken = {kind: [] for kind in gprep.KINDS}
    pools = {"lemon": gprep.LEMONS, "strawberry": gprep.STRAWBERRIES, "blueberry": gprep.BLUEBERRIES}
    for kind in gprep.KINDS:
        n = need[kind] + (1 if kind == "blueberry" and "extra_blueberry" in errors else 0)
        for piece in pools[kind][:n]:
            b.stage(piece)
            taken[kind].append(piece)
    b.expect([], "fridge open")
    assert b.close(FRIDGE) == []
    assert b.open(homes["flour"]) == []
    b.stage("flour")
    assert b.close(homes["flour"]) == []
    assert b.open(homes["sugar"]) == []
    b.stage("sugar")
    no_cut_fruit = need["lemon"] == 0 and need["strawberry"] == 0
    assert b.close(homes["sugar"]) == (["ingredients_out", "fruit_cut"] if no_cut_fruit else ["ingredients_out"]), \
        b.describe()

    # 6. tools out: stored tools, the pans drawer, the dishwasher last
    stored = [t for t in gflow.HAND_TOOLS if homes[t] != DISHWASHER]
    for tool in stored:
        assert b.open(homes[tool]) == []
        b.stage(tool)
        assert b.close(homes[tool]) == []
    pans_home = homes["saucepan"]
    assert b.open(pans_home) == []
    for vessel in gflow.FOOD_VESSELS:
        b.stage(vessel)
    assert b.close(pans_home) == []
    assert b.open(DISHWASHER) == []
    for tool in gflow.HAND_TOOLS:
        if homes[tool] == DISHWASHER:
            b.stage(tool)
    assert b.close(DISHWASHER) == ["tools_out"], b.describe()

    # 7-8. cut the butters, then the lemons and strawberries needed
    for k, butter in enumerate(gprep.BUTTERS):
        b.cut(butter)
        b.expect(["butter_cut"] if k == len(gprep.BUTTERS) - 1 else [], f"{butter} cut")
    to_cut = taken["lemon"] + taken["strawberry"]
    for k, piece in enumerate(to_cut):
        b.cut(piece)
        b.expect(["fruit_cut"] if k == len(to_cut) - 1 else [], f"{piece} cut")

    # 9. four crusts, one at a time, each into its own tart pan on the counter
    for pan, xy in zip(gprep.TART_PANS, TART_SPOTS):
        b.tart_pan_on(pan, xy)
    for k, pan in enumerate(gprep.TART_PANS):
        b.grains_into("flour", "bowl")
        b.grains_into("sugar", "bowl")
        b.unit_into(gprep.BUTTERS[k], 1, "bowl")
        b.expect([], f"crust {k} not stirred")
        assert env._flow_state["recipe"]["bowl"] == "crust", env._flow_state["contents"]["bowl"]
        b.whisk_in("bowl")
        b.expect([], f"crust {k} stirred")
        b.whisk_away()
        b.expect([], f"crust {k} whisk out")
        assert env._flow_state["lumps"][mix.DOUGHS[k]] == "bowl", env._flow_state["lumps"]
        b.lump_into_pan(mix.DOUGHS[k], pan)  # the bowl tipped over the pan
        b.expect(["crusts_in_pans"] if k == 3 else [], f"dough {k} in {pan}")
    assert env._flow_state["on_counter"] >= set(gprep.TART_PANS)

    # 10-13. the first bake
    def load(want):
        assert b.open(TOASTER_OVEN) == []
        for pan, (xy, z_from) in zip(gprep.TART_PANS, b.oven_spots()):
            b.tart_pan_on(pan, xy, z_from)
        b.expect([], "oven door open")
        assert b.close(TOASTER_OVEN) == [want], b.describe()

    def unload(want):
        assert b.open(TOASTER_OVEN) == []
        for pan, xy in zip(gprep.TART_PANS, TART_SPOTS):
            b.tart_pan_on(pan, xy)
        b.expect([], "oven door open")
        assert b.close(TOASTER_OVEN) == [want], b.describe()

    def bake(up, down, wrong_first=False):
        if wrong_first:
            # a knob out of turn: it does not move, and all three go back to off. Without
            # fingers on the knob (no physics here) the turn is booked as the assisted turn
            # skill books it, through KnobOrder.trip
            assert b.knob(order[0], 0.30) == []
            env.knob_order.trip(order[2])
            assert b.tick() == []
            knobs = env._flow_state["knobs"]
            assert all(v <= 0.05 for v in knobs["values"].values()) and knobs["resets"] >= 1, knobs
        for name in order[:-1]:
            assert b.knob(name, 0.30) == [], b.describe()
        assert b.knob(order[-1], 0.30) == [up], b.describe()
        for name in reversed(order[1:]):
            assert b.knob(name, 0.0) == []
        assert b.knob(order[0], 0.0) == [down], b.describe()

    load("crusts_loaded")
    bake("crusts_baked", "knobs_zeroed")
    assert all(env._flow_state["lumps"][d] is None for d in mix.DOUGHS)  # baked into the pans
    assert env.guest_baker.stage["crusts"] and len(tracker.baked_crusts) == 4
    unload("crusts_out")

    # 14. four fillings, saucepan_j for seat_j's kind
    halves = {"lemon": [(p, k) for p in taken["lemon"] for k in (0, 1)],
              "strawberry": [(p, k) for p in taken["strawberry"] for k in (0, 1)],
              "blueberry": [(p, 0) for p in taken["blueberry"]]}
    for j, (saucepan, kind) in enumerate(zip(gprep.SAUCEPANS, kinds)):
        b.grains_into("egg", saucepan)
        b.grains_into("sugar", saucepan)
        b.unit_into(gprep.BUTTERS[j], 0, saucepan, (0.0, 0.02))
        n = mix.FILLING_FRUIT[kind][kind]
        ring = [(0.02 * np.cos(a), 0.02 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, max(n, 1), endpoint=False)]
        for (piece, k), off in zip(halves[kind][:n], ring):
            b.unit_into(piece, k, saucepan, off, lift=0.02)
        halves[kind] = halves[kind][n:]
        b.expect([], f"filling {j} not stirred")
        assert env._flow_state["recipe"][saucepan] == kind, (kind, env._flow_state["contents"][saucepan])
        b.whisk_in(saucepan)
        b.expect([], f"filling {j} stirred")
        b.whisk_away()
        b.expect(["fillings_mixed"] if j == 3 else [], f"filling {j} whisk out")

    # 15-16. all four on the stove, then all four off
    for k, (saucepan, x) in enumerate(zip(gprep.SAUCEPANS, posed.STOVE_X)):
        b.saucepan_on(saucepan, (x, posed.STOVE_Y), z_from=1.2)
        b.expect(["fillings_cooking"] if k == 3 else [], f"{saucepan} on the stove")
    for k, (saucepan, xy) in enumerate(zip(gprep.SAUCEPANS, SAUCEPAN_SPOTS)):
        b.saucepan_on(saucepan, xy)
        b.expect(["fillings_off_stove"] if k == 3 else [], f"{saucepan} on the counter")

    # 17. the eight pans into the fridge
    assert b.open(FRIDGE) == []
    sauce_spots, tart_spots = b.fridge_spots()
    for saucepan, (xy, z_from) in zip(gprep.SAUCEPANS, sauce_spots):
        b.saucepan_on(saucepan, xy, z_from)
    for pan, (xy, z_from) in zip(gprep.TART_PANS, tart_spots):
        b.tart_pan_on(pan, xy, z_from)
    b.expect([], "fridge open")
    assert b.close(FRIDGE) == ["food_chilled"], b.describe()

    # 18. flour and sugar home, the egg and the fruit left over back in the fridge
    for name in ("flour", "sugar"):
        assert b.open(homes[name]) == []
        b.go_home(name)
        assert b.close(homes[name]) == []
    assert b.open(FRIDGE) == []
    b.go_home("egg")
    s = b.sense()
    for piece, info in s["pieces"].items():
        if info["kind"] == "butter":
            continue
        for k, used in enumerate(info["consumed"]):
            if not used and FRIDGE not in info["storage"][k]:
                b.unit_home(piece, k)
    b.sim.forward()
    assert b.close(FRIDGE) == ["ingredients_restored"], b.describe()

    # 19-20. the hand tools through the dishwasher and home; the break follows
    assert b.open(DISHWASHER) == []
    for tool, spot in zip(gflow.HAND_TOOLS, b.dishwasher_spots(3)):
        b.set_object(tool, spot)
    b.expect([], "dishwasher open")
    assert b.close(DISHWASHER) == ["tools_washed"], b.describe()
    assert b.open(DISHWASHER) == []
    for tool in stored:
        assert b.open(homes[tool]) == []
        b.go_home(tool)
        assert b.close(homes[tool]) == []
    for tool in gflow.HAND_TOOLS:
        if homes[tool] == DISHWASHER:
            b.go_home(tool)
    assert env.time_of_day == "morning"
    assert b.close(DISHWASHER) == ["tools_restored"], b.describe()
    s = env._flow_state
    assert env.time_of_day == "afternoon" and s["time_of_day"] == "afternoon" and env.break_step == env.timestep
    assert all(abs(a) < 1e-9 for a in s["doors"].values()), s["doors"]
    assert all(s["cards"][c]["cleared"] and s["cards"][c]["z"] < -2.0 for c in gprep.NAME_CARDS)

    # 21-22. the eight pans out; each filling into a crust
    assert b.open(FRIDGE) == []
    for pan, xy in zip(gprep.TART_PANS, TART_SPOTS):
        b.tart_pan_on(pan, xy)
    for saucepan, xy in zip(gprep.SAUCEPANS, SAUCEPAN_SPOTS):
        b.saucepan_on(saucepan, xy)
    b.expect([], "fridge open")
    assert b.close(FRIDGE) == ["food_out"], b.describe()
    for j, pan in enumerate(gprep.TART_PANS):
        b.lump_into_pan(mix.FILLINGS[j], pan)  # saucepan_j tipped over tart_pan_j
        b.expect(["tarts_filled"] if j == 3 else [], f"filling {j} in {pan}")
    assert tracker.pan_kind == {p: k for p, k in zip(gprep.TART_PANS, kinds)}, tracker.pan_kind

    # 23-26. the second bake
    load("tarts_loaded")
    bake("tarts_baked", "knobs_zeroed_again", wrong_first="wrong_knob" in errors)
    assert all(env._flow_state["lumps"][f] is None for f in mix.FILLINGS)
    unload("tarts_out")

    # 27-28. the saucepans through the dishwasher in two batches (3 + 1), and home
    spots = b.dishwasher_spots(3)
    assert b.open(DISHWASHER) == []
    for saucepan, spot in zip(gprep.SAUCEPANS[:3], spots):
        b.set_object(saucepan, spot)
    b.expect([], "dishwasher open")
    assert b.close(DISHWASHER) == []
    assert b.open(DISHWASHER) == []
    for saucepan, xy in zip(gprep.SAUCEPANS[:3], SAUCEPAN_SPOTS):
        b.saucepan_on(saucepan, xy)
    b.set_object(gprep.SAUCEPANS[3], spots[0])
    assert b.close(DISHWASHER) == ["saucepans_washed"], b.describe()
    assert b.open(DISHWASHER) == []
    b.saucepan_on(gprep.SAUCEPANS[3], SAUCEPAN_SPOTS[3])
    assert b.close(DISHWASHER) == []
    assert b.open(pans_home) == []
    for saucepan in gprep.SAUCEPANS:
        b.go_home(saucepan)
    assert b.close(pans_home) == ["saucepans_restored"], b.describe()

    # 29. back to the living room through the remembered door
    if "wrong_door" in errors:
        wrong = next(d for d in world.DOORS if d != living)
        world.set_door(env, wrong, 1.2)
        b.expect([], "wrong door open")
        world.set_door(env, wrong, 0.0)
        b.expect([], "wrong door shut")
    world.set_door(env, living, 1.5)
    b.expect([], "living-room door open")
    b.put_base(b.room_stance(living))
    b.expect(["living_room_returned"], "base in the living room")

    # 30. serve: tart_pan_j to seat_j
    mats = world.living_room_seats(env.room_by_door)
    seat_of = {pan: f"seat_{j}" for j, pan in enumerate(gprep.TART_PANS)}
    if "swapped_seat" in errors:
        pair = next(((i, j) for i in range(4) for j in range(i + 1, 4) if kinds[i] != kinds[j]), None)
        assert pair is not None, "every guest ordered the same kind: a swap changes nothing"
        i, j = pair
        a, c = gprep.TART_PANS[i], gprep.TART_PANS[j]
        for pan, seat in ((a, seat_of[c]), (c, seat_of[a])):
            m = mats[seat]
            b.tart_pan_on(pan, m["mat"], floor=m["top"])
            b.expect([], f"{pan} at {seat}")
    pans = list(gprep.TART_PANS)
    for k, pan in enumerate(pans):
        m = mats[seat_of[pan]]
        b.tart_pan_on(pan, m["mat"], floor=m["top"])
        b.expect(["tarts_served"] if k == len(pans) - 1 else [], f"{pan} at {seat_of[pan]}")

    assert b.log == list(gflow.MILESTONES), (b.log, [m for m in gflow.MILESTONES if m not in b.log])
    assert b.reward == len(gflow.MILESTONES), b.reward
    assert tracker.succeeded, b.describe()
    state = env.evaluator_state()
    state["_bench"] = {"steps": int(env.timestep), "knob_order": order, "homes": dict(homes), "needed": need,
                       "kinds": kinds, "living_door": living, "seed": seed}
    return state


def key_scores(state) -> dict:
    """The scores a deliberate error may move, grouped by the score each belongs to."""
    g = state["guest_dessert"]
    fc, dr, km, sb = g["fruit_counts"], g["door_return"], g["knob_memory"], g["seat_binding"]
    return {
        "milestones": (tuple(g["latch_order"]), state["success"]),
        "fruit_counts": {k: fc[k] for k in ("exact_total", "exact_at_first_use", "over", "under", "count_penalty",
                                            "taken_at_first_use", "taken_total", "over_total", "under_total",
                                            "refetches", "staged")},
        "door_return": {k: dr[k] for k in ("first_door", "first_door_correct", "wrong_opens", "wrong_opens_later_trips",
                                           "before_tarts_out")},
        "knob_memory": {p: (v["first_attempt_correct"], v["wrong_turns"], v["resets"]) for p, v in km["phases"].items()},
        "seat_binding": {k: sb[k] for k in ("correct", "first_placement_correct_count", "moves")},
        "restore_opens": (g["restore_opens"]["morning"]["wrong_opens"], g["restore_opens"]["morning"]["opens"]),
        "saucepan_return": (g["saucepan_return"]["first_open_correct"], g["saucepan_return"]["wrong_opens"]),
        "dropped": len(g["dropped"]),
    }


MOVES = {  # the one score group each error may change
    "extra_blueberry": "fruit_counts",
    "wrong_door": "door_return",
    "swapped_seat": "seat_binding",
    "wrong_knob": "knob_memory",
}


def check_clean(state):
    g = state["guest_dessert"]
    fc = g["fruit_counts"]
    assert fc["exact_total"] is True and fc["exact_at_first_use"] is True and fc["count_penalty"] == 0, fc
    assert g["fillings_match_orders"] is True and all(g["out_with_food"].values()), g["out_with_food"]
    assert g["restore_opens"]["morning"]["wrong_opens"] == 0 and state["wrong_opens"] == 0, g["restore_opens"]
    assert g["seat_binding"]["correct"] == 4 and g["seat_binding"]["first_placement_correct_count"] == 4, g["seat_binding"]
    assert g["door_return"]["first_door_correct"] is True and g["door_return"]["wrong_opens"] == 0, g["door_return"]
    assert g["door_search"]["opens"] and g["door_search"]["opens"][0]["door"] == state["_bench"]["living_door"]
    assert g["knob_memory"]["first_attempt_correct"] == {"down1": True, "up2": True, "down2": True}, g["knob_memory"]
    up2 = g["knob_memory"]["phases"]["up2"]
    assert up2["across_break"] and up2["delay"] and not up2["touched_before_break"], up2
    assert up2["before_break_wrong_turns"] == 0, up2
    assert g["saucepan_return"]["first_open_correct"] is True and g["saucepan_return"]["wrong_opens"] == 0
    assert g["dropped"] == [] and fc["wm_valid"] is True and fc["taken_before_cards"] == {k: 0 for k in gprep.KINDS}
    assert all(c["reads"] == 1 for c in g["card_reads"].values()), g["card_reads"]


def check_error(error, clean, state):
    base, got = key_scores(clean), key_scores(state)
    moved = sorted(k for k in base if base[k] != got[k])
    assert moved == [MOVES[error]], (error, moved, {k: (base[k], got[k]) for k in moved})
    g = state["guest_dessert"]
    if error == "extra_blueberry":
        fc = g["fruit_counts"]
        assert fc["exact_at_first_use"] is False and fc["over"]["blueberry"] == 1 and fc["count_penalty"] == 1, fc
        assert fc["exact_total"] is False and fc["over_total"]["blueberry"] == 1, fc
    elif error == "wrong_door":
        dr = g["door_return"]
        assert dr["first_door_correct"] is False and dr["wrong_opens"] == 1, dr
    elif error == "swapped_seat":
        sb = g["seat_binding"]
        assert sb["correct"] == 4 and sb["first_placement_correct_count"] == 2 and sb["moves"] == 2, sb
    elif error == "wrong_knob":
        km = g["knob_memory"]
        assert km["first_attempt_correct"]["up2"] is False and km["phases"]["up2"]["wrong_turns"] >= 1, km
        assert km["first_attempt_correct"]["down1"] is True and km["first_attempt_correct"]["down2"] is True, km
    return moved


def check_public(env):
    """Nothing evaluator-only in info or in the observation (one real step after the posed run)."""
    obs, reward, done, info = env.step(np.zeros(env.action_dim))
    allowed = {"instruction", "recipe_card", "name_card", "room", "time_of_day", "guest_dessert", "session_break"}
    assert set(info) <= allowed, set(info) - allowed
    gd = info["guest_dessert"]
    assert set(gd) == {"milestones", "success"} and set(gd["milestones"]) == set(gflow.MILESTONES)
    assert all(isinstance(v, bool) for v in gd["milestones"].values()) and isinstance(gd["success"], bool)
    secret = set(env.objects) | set(gprep.CUT_PIECES + gprep.BLUEBERRIES) | set(mix.LUMPS) | {"fruit_counts", "seat"}
    leaked = [k for k in obs if any(k.startswith(s) for s in secret)]
    assert not leaked, leaked
    text = json.dumps({k: v for k, v in info.items() if k != "guest_dessert"}, default=str)
    for word in ("fruit_counts", "door_return", "seat_binding", "knob_memory", "living room\": \"door"):
        assert word not in text, word
    return sorted(obs)


def main():
    from owb.tasks.guest_dessert_env import GuestDessert

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--errors", action="store_true", help="also run the four deliberate errors on each seed")
    args = parser.parse_args()
    for seed in args.seeds:
        env = GuestDessert(seed=seed, **KW)
        clean = run(env, seed=seed)
        check_clean(clean)
        obs_keys = check_public(env)
        g = clean["guest_dessert"]
        row = {"seed": seed, "run": "clean", "milestones": len(g["latch_order"]), "success": clean["success"],
               "steps": clean["_bench"]["steps"], "living_door": clean["_bench"]["living_door"],
               "kinds": clean["_bench"]["kinds"], "needed": clean["_bench"]["needed"],
               "homes": {k: clean["_bench"]["homes"][k] for k in ("flour", "sugar", CARD, "saucepan", "bowl", "whisk", "knife")},
               "restore_opens": g["restore_opens"]["morning"]["opens"],
               "wrong_opens": g["restore_opens"]["morning"]["wrong_opens"],
               "exact_total": g["fruit_counts"]["exact_total"],
               "exact_at_first_use": g["fruit_counts"]["exact_at_first_use"],
               "taken_at_first_use": g["fruit_counts"]["taken_at_first_use"],
               "first_door_correct": g["door_return"]["first_door_correct"],
               "seat_binding_correct": g["seat_binding"]["correct"],
               "first_placement_correct": g["seat_binding"]["first_placement_correct_count"],
               "chance": g["seat_binding"]["chance"],
               "knob_first_attempt": g["knob_memory"]["first_attempt_correct"],
               "up2_delay": g["knob_memory"]["phases"]["up2"]["delay"],
               "saucepan_return_first_open_correct": g["saucepan_return"]["first_open_correct"],
               "obs_keys": len(obs_keys)}
        print(json.dumps(row), flush=True)
        if args.errors:
            kinds = clean["_bench"]["kinds"]
            for error in ERRORS:
                if error == "swapped_seat" and len(set(kinds)) < 2:
                    print(json.dumps({"seed": seed, "run": error, "skipped": "all four guests ordered one kind"}))
                    continue
                state = run(env, [error], seed=seed)
                moved = check_error(error, clean, state)
                print(json.dumps({"seed": seed, "run": error, "moved": moved,
                                  "scores": key_scores(state)[MOVES[error]]}, default=str), flush=True)
        env.close()


if __name__ == "__main__":
    main()
