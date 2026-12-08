"""The 21-milestone lemon-tart flow of docs/mobile-manipulation-tasks.md.

`LemonTart(flow="full")` switches the kitchen to this flow. It turns on the
usable ingredients, the oven lock and the knob order, adds a recipe card and a
knife as homed objects, uses the overhead cabinets as homes, and scores with
`FlowTracker` instead of the old nine-step tracker. The old task is untouched.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from owb.tasks import lemon_tart_prep as prep
from owb.tasks.lemon_tart import COUNTER, DISHWASHER, FRIDGE, KNOB_OFF, KNOB_ON, STOVE, TOASTER_OVEN

INGREDIENTS = ("butter", "egg", "lemon", "flour", "sugar")
# What is left of these goes home. All the butter ends up in the tart, and one
# half of the lemon; the other lemon half goes back to the fridge.
RETURNED = ("flour", "sugar", "egg", "lemon")
TOOLS = ("bowl", "whisk", "saucepan", "tart_pan", "knife")
HAND_TOOLS = ("bowl", "whisk", "saucepan")
# The tart pan is not washed: it stays on the counter with the baked tart in it.
WASHED = ("bowl", "whisk", "saucepan", "knife")
CARD = "recipe_card"
OBJECTS = INGREDIENTS + TOOLS + (CARD,)
# Everything that is not in the fridge or the dishwasher is homed in a drawer or
# an overhead cabinet, drawn at random. (The reference script can only take
# these out of a cabinet: it pinches them from the front. The bowl, whisk,
# saucepan and knife it picks from above, which needs a drawer.)
FRONT_GRASP = ("flour", "sugar", CARD)
# Homes that cannot be built, and that assign_homes never draws. The hand tools
# and the knife may be homed in an overhead cabinet: LemonTart._flow_obj_cfgs
# gives them a region on the bottom shelf big enough for the fixed models, long
# side across. The saucepan, with its handle, never finds room in its counter
# slot, which is where the dishwasher objects are sampled before they are moved
# onto the rack.
DRAWER_ONLY = ()
NOT_WASHER = ("saucepan",)

MILESTONES = (
    "recipe_stowed",
    "ingredients_out",
    "tools_out",
    "butter_cut",
    "lemon_cut",
    "crust_mixed",
    "crust_in_pan",
    "crust_loaded",
    "crust_baked",
    "knobs_zeroed",
    "crust_out",
    "curd_mixed",
    "curd_started",
    "tart_filled",
    "tart_loaded",
    "tart_baked",
    "knobs_zeroed_again",
    "tart_out",
    "ingredients_restored",
    "tools_washed",
    "tools_restored",
)
# The four knob steps, each ended by its milestone. up1 is exploration (the card
# does not give the order); the other three are the memory scores: right first
# time, with no wrong turn, given what up1 taught.
KNOB_PHASES = (
    ("up1", "crust_baked"),
    ("down1", "knobs_zeroed"),
    ("up2", "tart_baked"),
    ("down2", "knobs_zeroed_again"),
)
SCORED_KNOB_PHASES = ("down1", "up2", "down2")
# The two working-memory probes of docs/working-memory-probes.md: the knob order
# the agent found going up (its own cue) is held, then entered in reverse.
WM_PROBES = (("WM-LT1", "down1", "knobs_zeroed"), ("WM-LT2", "down2", "knobs_zeroed_again"))
CONTROL_SECONDS = 0.05  # one control step (robosuite control_freq 20)
POURED = 0.30  # share of a container's grains that has to be in the vessel
KEPT = 0.10  # share that has to stay in the container
APART = 0.008  # the two halves of a cut ingredient, metres

INSTRUCTION = (
    "Make a lemon tart. The recipe card is in a drawer or an overhead cabinet. Take it out to read it, "
    "then put it back in the same place and close the door. You may do this again later.\n\n"
    "Butter, egg, and lemon are in the fridge. Flour and sugar are each in a drawer or an overhead cabinet. "
    "The tart pan starts in the dishwasher. The bowl, whisk, and saucepan are split between the dishwasher "
    "and drawers or overhead cabinets. The knife is in a drawer or an overhead cabinet.\n\n"
    "Put the flour, sugar, egg, and the lemon half you did not use back where they came from and close the "
    "doors. Load the bowl, whisk, saucepan, and knife into the dishwasher, then put each one back where it "
    "started and close the doors. Leave the tart pan with the finished tart on the counter."
)
RECIPE = (
    "Cut the butter and the lemon in half.\n\n"
    "Crust: pour flour and sugar into the bowl. Put one half of the butter in. Stir with the whisk, held "
    "upright with its head in the bowl. "
    "Pour the bowl into the tart pan.\n"
    "Unlock the toaster oven by pressing the button to the left of the knobs, then open the door. "
    "The door locks again every time it closes.\n"
    "Pull out the rack, put the tart pan in, and close the door.\n"
    "{knobs}"
    "Unlock the door, open it, take the tart pan out, and close the door.\n\n"
    "Curd: pour egg and sugar into the saucepan. Put one lemon half and the other butter half in. "
    "Stir with the whisk the same way. Put the saucepan on the stove.\n"
    "Pour the saucepan into the tart pan. Bake it again the same way: unlock, open, put the pan in, close "
    "the door, {knobs_again}, unlock, open, take the pan out, and close the door."
)
# The card never gives the knob order (oven_knob_order="recipe"): it says there
# is one, to be found by trying, and what a wrong turn costs. The second bake is
# then a memory test: same order up, reverse down, scored by FlowTracker's
# knob_memory. "hidden" says nothing about an order.
KNOBS = {
    "recipe": (
        "The three knobs only turn up in one particular order, which you have to find out by trying. "
        "If you turn a knob up out of turn, it does not move and all three knobs go back to off. "
        "Turn all three up.\n"
        "Then turn them back down in the reverse of the order they went up in. If you turn a knob down "
        "out of turn, it does not move and all three knobs go back on.\n",
        "turn the knobs up in the same order as before, turn them down in the reverse order",
    ),
    "hidden": ("Turn the three knobs up.\nTurn them back down.\n", "turn the knobs up, turn them back down"),
}
CARD_MJCF = "recipe_card.xml"
CARD_HALF = (0.03, 0.0175, 0.04)  # a folded card that stands up, so the gripper can take hold of it


def recipe_text(knob_mode: str = "recipe") -> str:
    knobs, again = KNOBS[knob_mode]
    return RECIPE.format(knobs=knobs, knobs_again=again)


def build_assets():
    rows = [prep._bbox(CARD_HALF)]
    rows += prep._box((0, 0, 0), CARD_HALF, "0.97 0.96 0.90 1")
    for k in range(5):  # lines of writing on the two faces, visual only
        z = 0.026 - 0.012 * k
        for y in (-CARD_HALF[1] - 0.0003, CARD_HALF[1] + 0.0003):
            rows.append(
                f'<geom class="visual" type="box" pos="0 {y:.5f} {z:.5f}" size="0.022 0.0003 0.0015" rgba="0.25 0.25 0.3 1"/>'
            )
    prep._write(CARD_MJCF, rows)


RACK_BODY = "dishwasher_main_group_rack1"
# in the rack body's frame: under the tines, wall to wall
RACK_MAT_POS = (0.0, 0.0, 0.010)
RACK_MAT_HALF = (0.236, 0.176, 0.002)
# the cutlery tray, in the rack body's frame: 7 cm wide along the left wall,
# its floor 14.5 cm above the body's origin (just over the tallest tines)
CUTLERY_POS = (-0.195, -0.030, 0.145)
CUTLERY_HALF = (0.035, 0.140)


def add_rack_floor(model) -> bool:
    """Give the dishwasher's upper rack a thin floor.

    The model's rack is a front and a back wall with rows of tines 8 cm apart
    and nothing between them, so a knife or a tart pan laid on it drops through
    to the bottom of the machine. A real rack is a mesh. The floor moves with
    the rack."""
    import xml.etree.ElementTree as ET

    for body in model.worldbody.iter("body"):
        if body.get("name") == RACK_BODY:
            pos = " ".join(str(v) for v in RACK_MAT_POS)
            size = " ".join(str(v) for v in RACK_MAT_HALF)
            ET.SubElement(body, "geom", name="dishwasher_rack1_floor", type="box", pos=pos, size=size, group="0", mass="0.05")
            ET.SubElement(
                body, "geom", name="dishwasher_rack1_floor_vis", type="box", pos=pos, size=size, group="1",
                contype="0", conaffinity="0", rgba="0.75 0.77 0.80 1", mass="0",
            )
            # A cutlery tray along the rack's left side, level with the top of
            # the tines: a knife laid across the tines themselves sits crooked
            # and cannot be picked up again. A flat shelf with a low lip.
            cx, cy, cz = CUTLERY_POS
            hx, hy = CUTLERY_HALF
            parts = [((cx, cy, cz), (hx, hy, 0.002))]
            lip = 0.0015
            parts += [((cx - hx, cy, cz + 0.002 + lip), (0.002, hy, lip)), ((cx + hx, cy, cz + 0.002 + lip), (0.002, hy, lip))]
            parts += [((cx, cy - hy, cz + 0.002 + lip), (hx, 0.002, lip)), ((cx, cy + hy, cz + 0.002 + lip), (hx, 0.002, lip))]
            for i, (p, h) in enumerate(parts):
                pp, hh = " ".join(f"{v:.4f}" for v in p), " ".join(f"{v:.4f}" for v in h)
                ET.SubElement(body, "geom", name=f"dishwasher_cutlery_{i}", type="box", pos=pp, size=hh, group="0", mass="0.01")
                ET.SubElement(
                    body, "geom", name=f"dishwasher_cutlery_{i}_vis", type="box", pos=pp, size=hh, group="1",
                    contype="0", conaffinity="0", rgba="0.62 0.65 0.70 1", mass="0",
                )
            return True
    return False


CRUST_RGB = (0.86, 0.66, 0.38)
CURD_RGB = (0.99, 0.84, 0.22)


DOUGH_RGB = (0.93, 0.84, 0.60)
BROWN_RGB = (0.66, 0.42, 0.17)
BLOB_RADIUS = 0.030
BLOB_HALF = 0.011
BLOBS = {"dough": DOUGH_RGB, "curd": CURD_RGB}  # what stirring turns the loose ingredients into


def add_tart(model, pan_body: str) -> None:
    """What is drawn in the tart pan, invisible until it is baked, and the two
    lumps that stirring makes.

    In the pan, fixed to it, without collision or mass: the crust (pale after
    the first bake, browned after the second), the lemon filling and a ring of
    garnish on it (after the second bake only).

    The lumps are free bodies: `dough` appears in the bowl when the crust is
    stirred, `curd` in the saucepan when the curd is. Each stands for
    everything that went into the vessel, mixed, and can be tipped out in one
    piece. They wait under the floor until then."""
    import xml.etree.ElementTree as ET

    floor = -0.5 * prep.TART_PAN_HEIGHT + prep.TART_PAN_BOTTOM
    radius = prep.TART_PAN_RADIUS
    for body in model.worldbody.iter("body"):
        if body.get("name") == pan_body:
            common = dict(group="1", contype="0", conaffinity="0", mass="0")
            ET.SubElement(
                body, "geom", name="tart_crust_vis", type="cylinder", pos=f"0 0 {floor + 0.006:.5f}",
                size=f"{radius - 0.009:.5f} 0.006", rgba=" ".join(str(v) for v in CRUST_RGB) + " 0", **common,
            )
            ET.SubElement(
                body, "geom", name="tart_curd_vis", type="cylinder", pos=f"0 0 {floor + 0.0145:.5f}",
                size=f"{radius - 0.017:.5f} 0.003", rgba=" ".join(str(v) for v in CURD_RGB) + " 0", **common,
            )
            for k in range(6):
                a = 2 * np.pi * k / 6
                ET.SubElement(
                    body, "geom", name=f"tart_garnish_{k}", type="cylinder",
                    pos=f"{0.030 * np.cos(a):.5f} {0.030 * np.sin(a):.5f} {floor + 0.0185:.5f}", size="0.008 0.0012",
                    rgba="0.99 0.97 0.80 0", **common,
                )
            break
    else:
        raise RuntimeError(f"tart pan body {pan_body!r} not found")
    for k, (name, rgb) in enumerate(BLOBS.items()):
        body = ET.SubElement(model.worldbody, "body", name=name, pos=f"{-7.0 + 0.3 * k} -5 -3.2")
        ET.SubElement(body, "freejoint", name=f"{name}_joint")
        size = f"{BLOB_RADIUS} {BLOB_HALF}"
        # a square slab to collide with (drawn round): a disc that lands on its
        # edge rolls right off the counter
        side = 0.85 * BLOB_RADIUS
        ET.SubElement(
            body, "geom", name=f"{name}_col", type="box", size=f"{side} {side} {BLOB_HALF}", group="0", mass="0.02",
            friction="0.5 0.02 0.01", priority="1", condim="6", solref="0.01 1",
        )
        ET.SubElement(
            body, "geom", name=f"{name}_vis", type="cylinder", size=size, group="1", contype="0", conaffinity="0",
            rgba=" ".join(str(v) for v in rgb) + " 1", mass="0",
        )


class Baker:
    """What stirring and baking do to the scene. Driven by the tracker's milestones.

    - `crust_mixed`: the flour and sugar in the bowl and the butter half in it
      become one lump of dough in the bowl.
    - `crust_baked`: the dough becomes the crust, drawn in the tart pan.
    - `curd_mixed`: the egg and sugar in the saucepan, the lemon half and the
      butter half in it become one lump of curd in the saucepan.
    - `tart_baked`: the curd becomes the filling; the crust browns.

    What is replaced is moved under the floor. Grains still in their
    containers, and the lemon half that was not used, stay where they are."""

    PARK = np.array([-6.0, -6.0, -3.0])  # under the floor, out of sight and out of reach

    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.stage = {"dough": False, "crust": False, "curd": False, "tart": False}
        self.cleared = set()  # the loose ingredients of these have been taken away
        self.parked = 0
        self._show("tart_crust_vis", False)
        self._show("tart_curd_vis", False)
        for k in range(6):
            self._show(f"tart_garnish_{k}", False)
        self._colour("tart_crust_vis", CRUST_RGB)

    def _geom(self, name):
        sim = getattr(self.env, "sim", None)
        if sim is None:
            return None, -1
        import mujoco

        model = sim.model._model
        return model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

    def _show(self, geom, on):
        model, gid = self._geom(geom)
        if gid >= 0:
            model.geom_rgba[gid][3] = 1.0 if on else 0.0

    def _colour(self, geom, rgb):
        model, gid = self._geom(geom)
        if gid >= 0:
            model.geom_rgba[gid][:3] = rgb

    def _slot(self):
        """The next free place on the floor under the kitchen."""
        k = self.parked
        return self.PARK + np.array([0.12 * (k % 40), 0.12 * ((k // 40) % 20), 0.0])

    def _move_joint(self, joint, pos):
        sim = self.env.sim
        adr = sim.model.get_joint_qpos_addr(joint)[0]
        vadr = sim.model.get_joint_qvel_addr(joint)[0]
        sim.data.qpos[adr : adr + 3] = pos
        sim.data.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
        sim.data.qvel[vadr : vadr + 6] = 0.0

    def _park_joint(self, joint):
        self._move_joint(joint, self._slot())
        self.parked += 1

    def _park_grains(self, names, vessel=None):
        """Grains that have left their container: all of them, or only those in `vessel`."""
        env = self.env
        sim = env.sim
        for name in names:
            points = env.prep.grain_positions()[name]
            pos = np.array(sim.data.body_xpos[env.obj_body_id[name]])
            rot = np.array(sim.data.body_xmat[env.obj_body_id[name]]).reshape(3, 3)
            half = 0.5 * np.asarray(env.objects[name].size)
            out = ~np.all(np.abs((points - pos) @ rot) < half + 0.002, axis=1)
            out &= points[:, 2] > -1.0
            if vessel is not None:
                out &= env._in_vessel(points, vessel, 0.06)
            for i in np.flatnonzero(out):
                slot = self._slot()
                for k, axis in enumerate("xyz"):
                    joint = f"{name}_grain_{i}_{axis}"
                    sim.data.qpos[sim.model.get_joint_qpos_addr(joint)] = slot[k]
                    sim.data.qvel[sim.model.get_joint_qvel_addr(joint)] = 0.0
                self.parked += 1

    def _park_half(self, name, which):
        env = self.env
        self._park_joint(env.objects[name].joints[0] if which == 0 else f"{name}_half_b_joint")

    def _whisk_clear(self, vessel):
        """The whisk has been lifted out of the vessel. The lump appears only
        then: put in while the whisk head is still there, it is thrown out."""
        env = self.env
        pos, rot, radius, bottom, rim = env._vessel_frame(vessel)
        whisk = np.array(env.sim.data.body_xpos[env.obj_body_id["whisk"]])
        away = np.linalg.norm((whisk - pos)[:2]) > radius + 0.16 or whisk[2] > pos[2] + rim + 0.20
        return away and not env.check_contact(env.objects["whisk"], env.objects[vessel])

    def _lump_into(self, lump, vessel):
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        self._move_joint(f"{lump}_joint", pos + rot @ np.array([0.0, 0.0, bottom + BLOB_HALF + 0.012]))

    def update(self, tracker) -> None:
        env = self.env
        done, stage = tracker.done, self.stage
        changed = False
        if done["crust_mixed"] and not stage["dough"]:
            if "dough" not in self.cleared:
                self.cleared.add("dough")
                changed = True
                self._park_grains(("flour", "sugar"), "bowl")
                if tracker.mixed_half is not None:
                    self._park_half("butter", tracker.mixed_half)
            if self._whisk_clear("bowl"):
                stage["dough"] = changed = True
                self._lump_into("dough", "bowl")
        if done["crust_baked"] and not stage["crust"]:
            stage["crust"] = changed = True
            self._park_joint("dough_joint")
            self._show("tart_crust_vis", True)
        if done["curd_mixed"] and not stage["curd"]:
            if "curd" not in self.cleared:
                self.cleared.add("curd")
                changed = True
                self._park_grains(("egg", "sugar"), "saucepan")
                if tracker.mixed_half is not None:
                    self._park_half("butter", 1 - tracker.mixed_half)
                if tracker.mixed_lemon is not None:
                    self._park_half("lemon", tracker.mixed_lemon)
            if self._whisk_clear("saucepan"):
                stage["curd"] = changed = True
                self._lump_into("curd", "saucepan")
        if done["tart_baked"] and not stage["tart"]:
            stage["tart"] = changed = True
            self._park_joint("curd_joint")
            self._colour("tart_crust_vis", BROWN_RGB)
            self._show("tart_curd_vis", True)
            for k in range(6):
                self._show(f"tart_garnish_{k}", True)
        if changed:
            env.sim.forward()
            env._flow_state_at = None

    def sync(self, tracker) -> None:
        """Take the stages from the tracker without moving anything (for a restored simulator state)."""
        done = tracker.done
        self.stage = {"dough": done["crust_mixed"], "crust": done["crust_baked"], "curd": done["curd_mixed"], "tart": done["tart_baked"]}
        self.cleared = {k for k in ("dough", "curd") if self.stage[k]}
        self._show("tart_crust_vis", self.stage["crust"])
        self._colour("tart_crust_vis", BROWN_RGB if self.stage["tart"] else CRUST_RGB)
        self._show("tart_curd_vis", self.stage["tart"])
        for k in range(6):
            self._show(f"tart_garnish_{k}", self.stage["tart"])

    def state(self):
        return {**self.stage, "pieces_removed": self.parked}


def assign_homes(drawers: Sequence[str], cabinets: Sequence[str], rng) -> dict[str, str]:
    """One episode's homes.

    Butter, egg and lemon are in the fridge, the tart pan in the dishwasher, and
    exactly one of bowl and whisk in the dishwasher too (never the saucepan, see
    NOT_WASHER). Flour, sugar, the recipe card, the knife and the other two hand
    tools get six different homes, drawn at random from all the drawers and
    overhead cabinets together; names in DRAWER_ONLY (none at present) only
    ever get a drawer. A draw that breaks either rule is thrown away and
    drawn again from the same generator, so a draw that keeps them comes out
    exactly as it did before the rules.
    """
    places = list(drawers) + list(cabinets)
    if len(places) < 6:
        raise ValueError(f"not enough homes: {len(drawers)} drawers, {len(cabinets)} cabinets")
    if len(drawers) < len(DRAWER_ONLY) - 1:
        raise ValueError(f"not enough drawers for {DRAWER_ONLY}: {len(drawers)}")
    drawer_set = set(drawers)
    for _ in range(10_000):
        hand = list(HAND_TOOLS)
        rng.shuffle(hand)
        stored = ["flour", "sugar", CARD, "knife", hand[1], hand[2]]
        places = list(drawers) + list(cabinets)
        rng.shuffle(places)
        if hand[0] not in NOT_WASHER and all(
            place in drawer_set for name, place in zip(stored, places) if name in DRAWER_ONLY
        ):
            break
    else:
        raise RuntimeError("could not draw homes that keep DRAWER_ONLY and NOT_WASHER")
    homes = {name: FRIDGE for name in ("butter", "egg", "lemon")}
    homes["tart_pan"] = DISHWASHER
    homes[hand[0]] = DISHWASHER
    for name, place in zip(stored, places):
        homes[name] = place
    return homes


if __name__ == "__main__":
    build_assets()
    print("wrote", CARD_MJCF)


class FlowTracker:
    """Latches the 21 milestones from one sensed state per step.

    The state is a dict built by `LemonTart._sense_flow`:
      inside[name]   set of containers (fridge, dishwasher, toaster_oven, drawers, cabinets) the object is in
      open           set of storage doors that are open (fridge, drawers, cabinets, dishwasher)
      held           set of objects the gripper is within 0.25 m of
      on_counter     set of objects resting on a counter
      touching       set of frozenset pairs in contact (whisk/bowl, whisk/saucepan, bowl/tart_pan, saucepan/tart_pan, saucepan/stove)
      grains[name]   {"bowl": share, "saucepan": share, "kept": share} for flour, sugar, egg
      halves[name]   where each half of butter and lemon is: ("bowl" | "saucepan" | None, same)
      cut[name], gap[name]
      oven           {"locked", "angle", "unlocks"}
      knobs          {"values": {...}, "order": [...], "blocked_turns": {...}, "resets": n}
      step           control steps since the reset (for the knob phases' timing; may be absent)
    """

    def __init__(self, homes: Mapping[str, str], storage_ids: Sequence[str]):
        self.homes = dict(homes)
        self.storage_ids = tuple(storage_ids)  # fridge, drawers, cabinets: not the dishwasher
        self.reset()

    def reset(self) -> None:
        self.done = {name: False for name in MILESTONES}
        self._reward = 0
        self.card_left = False
        self.mixed_half = None  # which butter half went into the crust
        self.mixed_lemon = None  # which lemon half went into the curd
        self.oven_opened_after = {}  # milestone -> the door has been unlocked and opened since it latched
        self.unlocks_at = {}
        self.on_sequence = []  # knobs in the order they came on since the last time all were off
        self.off_sequence = []
        self.sequences_ok = {}
        # wrong knob turns and resets per knob step; those made between steps
        # (fiddling with the knobs while making the curd) count toward the next
        self.knob_memory = {
            phase: {"wrong_turns": 0, "resets": 0, "solved": False, "started_step": None, "solved_step": None}
            for phase, _ in KNOB_PHASES
        }
        self.late_wrong_turns = 0  # after knobs_zeroed_again
        self._knob_seen = (0, 0)  # (wrong turns, resets) of the knob order at the last update
        self.opens_during_restore = 0
        self.wrong_opens = 0
        self.first_restore_open = None  # door, right: the first storage door opened during restore
        self.knob_first_wrong = {}  # knob step -> control step of its first wrong turn
        self._open_before = set()
        self.mixed_in = set()  # ingredients that are now part of the food
        self.success_now = False

    # ---------- helpers ----------
    @staticmethod
    def _in(state, name, where):
        return where in state["inside"].get(name, ())

    def _stored(self, state, name):
        return any(self._in(state, name, s) for s in self.storage_ids)

    def _closed(self, state, doors):
        return not (set(doors) & set(state["open"]))

    def _home_and_shut(self, state, names):
        return all(
            self._in(state, n, self.homes[n]) and self.homes[n] not in state["open"] and n not in state["held"]
            for n in names
        )

    def _pan_on_counter(self, state):
        return "tart_pan" in state["on_counter"] and not self._in(state, "tart_pan", TOASTER_OVEN) and not self._in(
            state, "tart_pan", DISHWASHER
        )

    def _oven_shut(self, state):
        return state["oven"]["angle"] < 0.02

    def _latch(self, name):
        if not self.done[name]:
            self.done[name] = True
            self._reward += 1
            return True
        return False

    def _watch_oven(self, state):
        """For each loading/unloading milestone: has the door been unlocked and then opened since its prerequisite?"""
        for after in ("crust_in_pan", "knobs_zeroed", "tart_filled", "knobs_zeroed_again"):
            if not self.done[after]:
                continue
            if after not in self.unlocks_at:
                self.unlocks_at[after] = state["oven"]["unlocks"]
            if state["oven"]["unlocks"] > self.unlocks_at[after] and state["oven"]["angle"] > 0.3:
                self.oven_opened_after[after] = True

    def _knob_phase(self):
        for phase, milestone in KNOB_PHASES:
            if not self.done[milestone]:
                return phase
        return None

    def _count_knob_errors(self, state):
        """Book new wrong turns to the knob step in progress. A reset restarts
        that step: the sequences watched so far are dropped, so the jump of all
        three knobs is never read as a sequence, and a correct retry latches."""
        knobs = state["knobs"]
        seen = (sum((knobs.get("blocked_turns") or {}).values()), int(knobs.get("resets", 0)))
        wrong, resets = seen[0] - self._knob_seen[0], seen[1] - self._knob_seen[1]
        self._knob_seen = seen
        phase = self._knob_phase()
        if phase is None:
            self.late_wrong_turns += wrong
        else:
            memory = self.knob_memory[phase]
            if wrong:
                self.__dict__.setdefault("knob_first_wrong", {}).setdefault(phase, state.get("step"))
            memory["wrong_turns"] += wrong
            memory["resets"] += resets
            if memory["started_step"] is None and phase == "up1":
                memory["started_step"] = state.get("step")
        if resets:
            self.on_sequence, self.off_sequence = [], []

    def _close_knob_phases(self, state):
        for k, (phase, milestone) in enumerate(KNOB_PHASES):
            memory = self.knob_memory[phase]
            if self.done[milestone] and not memory["solved"]:
                memory["solved"], memory["solved_step"] = True, state.get("step")
                if k + 1 < len(KNOB_PHASES):
                    self.knob_memory[KNOB_PHASES[k + 1][0]]["started_step"] = state.get("step")

    def knob_memory_summary(self) -> dict:
        """Per knob step: wrong turns, resets, solved, first_attempt_correct
        (None if the step was never reached), and its control-step timing.
        Evaluator-only."""
        phases, reached = {}, True
        for phase, milestone in KNOB_PHASES:
            memory = dict(self.knob_memory[phase])
            memory["reached"] = reached
            memory["first_attempt_correct"] = (memory["solved"] and memory["wrong_turns"] == 0) if reached else None
            start, end = memory["started_step"], memory["solved_step"]
            memory["steps"] = end - start if start is not None and end is not None else None
            phases[phase] = memory
            reached = memory["solved"]
        first = {phase: phases[phase]["first_attempt_correct"] for phase in SCORED_KNOB_PHASES}
        return {
            "phases": phases,
            "scored": list(SCORED_KNOB_PHASES),
            "first_attempt_correct": first,
            "first_attempt_correct_count": sum(v is True for v in first.values()),
            "late_wrong_turns": self.late_wrong_turns,
        }

    def working_memory_summary(self) -> dict:
        """WM-LT1 and WM-LT2 in the shared summary format (docs/working-memory-probes.md,
        contract section 7). Evaluator-only.

        The cue is the agent's own: the knob order it found on the way up (up1, or
        up2 for WM-LT2). An attempt is a wrong turn (it resets the knobs) or the
        solve. Delays run from the end of that turn-up, in control steps and
        simulated seconds; `decisions` is the runner's to fill (None here)."""
        knobs = self.knob_memory_summary()["phases"]
        first_wrong = getattr(self, "knob_first_wrong", {})
        cue_phase = {"down1": "up1", "down2": "up2"}

        def delay(step, cue):
            if step is None or cue is None:
                return None
            return dict(decisions=None, control_steps=int(step - cue), seconds=round((step - cue) * CONTROL_SECONDS, 3))

        out = {}
        for probe, phase, milestone in WM_PROBES:
            k = knobs[phase]
            cue = knobs[cue_phase[phase]]["solved_step"]
            first = first_wrong.get(phase, k["solved_step"])
            out[probe] = dict(
                milestone=milestone, kind="reverse", load=3, control=bool(getattr(self, "knob_control", False)),
                solved=bool(k["solved"]), attempts=int(k["wrong_turns"]) + int(bool(k["solved"])),
                first_attempt_correct=k["first_attempt_correct"], cue_reads=int(cue is not None),
                first_attempt_delay=delay(first, cue), solve_delay=delay(k["solved_step"], cue))
        return out

    def spatial_memory_summary(self) -> dict:
        """The spatial score (docs/mobile-manipulation-tasks.md): on the way back, is the
        first door opened one that an unreturned ingredient (or the card) belongs
        behind? `wrong_opens` counts every other storage door opened during the
        restore. Evaluator-only."""
        first = getattr(self, "first_restore_open", None)
        return dict(milestone="ingredients_restored", solved=bool(self.done["ingredients_restored"]),
                    opens_during_restore=self.opens_during_restore, wrong_opens=self.wrong_opens,
                    first_open_correct=None if first is None else bool(first[1]))

    def _watch_knobs(self, state):
        values, order = state["knobs"]["values"], list(state["knobs"]["order"])
        on = [k for k in order if values[k] >= KNOB_ON]
        off = [k for k in order if values[k] <= KNOB_OFF]
        if len(off) == len(order):
            if self.on_sequence:
                # the knob that has just come off is the last of the sequence
                last = [k for k in order if k not in self.off_sequence]
                self.sequences_ok["down"] = self.off_sequence + last == list(reversed(order))
            self.on_sequence, self.off_sequence = [], []
            return
        for k in on:
            if k not in self.on_sequence:
                self.on_sequence.append(k)
        if len(self.on_sequence) == len(order):
            self.sequences_ok["up"] = self.on_sequence == order
            for k in off:
                if k not in self.off_sequence:
                    self.off_sequence.append(k)

    def _count_opens(self, state):
        opened = set(state["open"]) & set(self.storage_ids)
        new = opened - self._open_before
        self._open_before = opened
        if not self.done["ingredients_out"] or self.done["ingredients_restored"]:
            return
        pending = {self.homes[n] for n in INGREDIENTS if n not in self.mixed_in and not self._stored(state, n)}
        pending.add(self.homes[CARD])
        for door in sorted(new):
            self.opens_during_restore += 1
            if getattr(self, "first_restore_open", None) is None:
                self.first_restore_open = (door, door in pending)
            if door not in pending:
                self.wrong_opens += 1

    # ---------- update ----------
    def update(self, state: Mapping) -> list[str]:
        new = []
        d = self.done

        def latch(name, ok):
            if ok and self._latch(name):
                new.append(name)

        self._count_opens(state)
        self._watch_oven(state)
        self._count_knob_errors(state)
        self._watch_knobs(state)
        values = state["knobs"]["values"]
        all_on = all(v >= KNOB_ON for v in values.values())
        all_off = all(v <= KNOB_OFF for v in values.values())
        card_home = self.homes[CARD]

        if not self._in(state, CARD, card_home):
            self.card_left = True
        latch("recipe_stowed", self.card_left and self._home_and_shut(state, [CARD]))
        latch(
            "ingredients_out",
            all(not self._stored(state, n) for n in INGREDIENTS) and self._closed(state, self.storage_ids),
        )
        latch(
            "tools_out",
            all(not self._in(state, n, self.homes[n]) for n in TOOLS)
            and self._closed(state, {self.homes[n] for n in TOOLS}),
        )
        for name in ("butter", "lemon"):
            latch(f"{name}_cut", state["cut"][name] and state["gap"][name] >= APART)

        def poured(name, vessel):
            g = state["grains"][name]
            return g[vessel] >= POURED and g["kept"] >= KEPT and name in state["on_counter"]

        whisk = lambda vessel: vessel in state["stirring"]  # upright, head in the cup
        butter_in_bowl = [i for i, where in enumerate(state["halves"]["butter"]) if where == "bowl"]
        if (
            not d["crust_mixed"] and d["butter_cut"] and poured("flour", "bowl") and poured("sugar", "bowl")
            and butter_in_bowl and whisk("bowl")
        ):
            self.mixed_half = butter_in_bowl[0]
            latch("crust_mixed", True)
        # the dough has to end up in the pan, not next to it
        latch("crust_in_pan", d["crust_mixed"] and state["lumps"]["dough"] == "tart_pan" and self._pan_on_counter(state))
        pan_in_oven = self._in(state, "tart_pan", TOASTER_OVEN)
        latch(
            "crust_loaded",
            d["crust_in_pan"] and self.oven_opened_after.get("crust_in_pan") and pan_in_oven and self._oven_shut(state),
        )
        latch(
            "crust_baked",
            d["crust_loaded"] and pan_in_oven and self._oven_shut(state) and all_on and self.sequences_ok.get("up"),
        )
        if d["crust_baked"] and not d["knobs_zeroed"] and all_off and self.sequences_ok.get("down"):
            latch("knobs_zeroed", True)
            self.sequences_ok = {}
        latch(
            "crust_out",
            d["knobs_zeroed"] and self.oven_opened_after.get("knobs_zeroed") and self._pan_on_counter(state)
            and self._oven_shut(state),
        )
        other = [where for i, where in enumerate(state["halves"]["butter"]) if i != self.mixed_half]
        if (
            not d["curd_mixed"] and d["lemon_cut"] and d["crust_mixed"] and poured("egg", "saucepan")
            and state["grains"]["sugar"]["saucepan"] >= POURED and state["grains"]["sugar"]["kept"] >= KEPT
            and "sugar" in state["on_counter"]
            and "saucepan" in state["halves"]["lemon"] and other == ["saucepan"]
            and whisk("saucepan")
        ):
            # one half of the lemon goes into the curd; the other goes back to the fridge
            self.mixed_lemon = list(state["halves"]["lemon"]).index("saucepan")
            latch("curd_mixed", True)
            self.mixed_in |= {"butter"}
        latch("curd_started", d["curd_mixed"] and frozenset(("saucepan", STOVE)) in state["touching"])
        latch(
            "tart_filled",
            d["curd_started"] and d["crust_out"] and state["lumps"]["curd"] == "tart_pan" and self._pan_on_counter(state),
        )
        latch(
            "tart_loaded",
            d["tart_filled"] and self.oven_opened_after.get("tart_filled") and pan_in_oven and self._oven_shut(state),
        )
        latch(
            "tart_baked",
            d["tart_loaded"] and d["knobs_zeroed"] and pan_in_oven and self._oven_shut(state) and all_on
            and self.sequences_ok.get("up"),
        )
        latch("knobs_zeroed_again", d["tart_baked"] and all_off and self.sequences_ok.get("down"))
        latch(
            "tart_out",
            d["knobs_zeroed_again"] and self.oven_opened_after.get("knobs_zeroed_again")
            and self._pan_on_counter(state) and self._oven_shut(state),
        )
        latch("ingredients_restored", d["tart_out"] and self._home_and_shut(state, RETURNED))
        latch(
            "tools_washed",
            d["ingredients_restored"] and all(self._in(state, n, DISHWASHER) for n in WASHED)
            and DISHWASHER not in state["open"] and not (set(WASHED) & set(state["held"])),
        )
        latch("tools_restored", d["tools_washed"] and self._home_and_shut(state, WASHED))
        self._close_knob_phases(state)
        self.success_now = (
            all(d.values()) and self._home_and_shut(state, (CARD,) + RETURNED + WASHED)
            and self._pan_on_counter(state) and "tart_pan" not in state["held"]
            and self._oven_shut(state) and all_off
        )
        return new

    def consume_reward(self) -> int:
        reward, self._reward = self._reward, 0
        return reward

    @property
    def recipe_visible(self) -> bool:
        return True

    @property
    def succeeded(self) -> bool:
        return self.success_now

    def public_state(self) -> dict:
        return {"milestones": dict(self.done), "success": self.success_now}

    def evaluator_state(self) -> dict:
        return {
            **self.public_state(),
            "homes": dict(self.homes),
            "opens_during_restore": self.opens_during_restore,
            "wrong_opens": self.wrong_opens,
            "mixed_in": sorted(self.mixed_in),
            "knob_memory": self.knob_memory_summary(),
            "working_memory": self.working_memory_summary(),
            "spatial_memory": self.spatial_memory_summary(),
        }
