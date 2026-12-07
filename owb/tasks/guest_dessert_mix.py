"""Mixing for the guest dessert: the eight lumps, what is drawn in each tart pan, and
the exact-recipe rule that turns a stirred vessel's contents into a lump.

Phase 3 of docs/guest-dessert-task.md. Stirring is physics of the kitchen, not
scoring, so it runs every step whatever the milestones say (the lemon tart's
Baker mixes only once its tracker has latched `crust_mixed` / `curd_mixed`;
here four crusts and four fillings are made in any order):

- Crust k, in the bowl: at least `DOSE_MIN` flour and sugar grains, exactly one
  butter half, no fruit, no lump already in the bowl. Stirring makes `dough_k`,
  k counting the crusts mixed so far (0..3).
- Filling j, in `saucepan_j`: at least `DOSE_MIN` egg and sugar grains, exactly
  one butter half, and the fruit of exactly one tart of one kind (1 lemon half,
  4 strawberry halves or 5 whole blueberries) and no other fruit. Stirring makes
  `filling_j` of that kind. One filling per saucepan.

"Stirring" is the lemon tart's: the whisk head down, its head inside the cup.
On a stir that matches, what was mixed (the grains in the vessel, the butter
half, the fruit) is taken out of the scene; the lump appears once the whisk has
been lifted clear, as in the lemon tart. A stir that matches no recipe does
nothing, and nothing says why. A whole (uncut) lemon, strawberry or butter in
the vessel, a second lump, or a dose (`FOREIGN_GRAINS` or more) of the other
course's grain (egg in the bowl, flour in a saucepan) breaks the recipe.

Baking (crusts drawn in the pans, fillings drawn on them) is driven by the
milestones and belongs to the tracker phase; the drawn geoms are added here,
invisible, so the model does not change between phases.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from owb.tasks import guest_dessert_prep as gprep
from owb.tasks import lemon_tart_flow as flow

N = gprep.N_TARTS
DOUGHS = tuple(f"dough_{k}" for k in range(N))
FILLINGS = tuple(f"filling_{j}" for j in range(N))
LUMPS = DOUGHS + FILLINGS
VESSELS = ("bowl",) + gprep.SAUCEPANS
DOUGH_RGB = (0.93, 0.84, 0.60)
FILLING_RGB = {"lemon": (0.99, 0.84, 0.22), "strawberry": (0.85, 0.12, 0.18), "blueberry": (0.20, 0.22, 0.52)}
CRUST_RGB = (0.86, 0.66, 0.38)
BROWN_RGB = (0.66, 0.42, 0.17)
# Smaller than the lemon tart's 6 cm lump: it has to lie flat in a 8.2 cm mini
# tart pan and a 9.7 cm saucepan.
LUMP_RADIUS = 0.026
LUMP_HALF = 0.010
LUMP_SIDE = 0.85 * LUMP_RADIUS  # half side of the square collision slab (a disc on its edge rolls away)
# fruit of one tart (halves for the cut kinds)
FILLING_FRUIT = {
    "lemon": {"lemon": int(2 * gprep.PER_TART["lemon"]), "strawberry": 0, "blueberry": 0},
    "strawberry": {"lemon": 0, "strawberry": int(2 * gprep.PER_TART["strawberry"]), "blueberry": 0},
    "blueberry": {"lemon": 0, "strawberry": 0, "blueberry": int(gprep.PER_TART["blueberry"])},
}
FOREIGN_GRAINS = 4  # this many grains of the other course's ingredient break a recipe; fewer are spills
# Everything consumed or cleared is parked on the lemon tart's bin floor far
# under the kitchen (flow_bin_floor: x -10..2, y -8..-4, top z -3.25), frozen
# there: no contacts and no gravity, so it costs the solver nothing.
PARK_ORIGIN = np.array([-9.8, -7.8, -3.0])
PARK_PITCH = 0.05
PARK_ROW = 120
LUMP_PARK = np.array([-9.0, -4.4, -3.2])


def park_slot(k: int) -> np.ndarray:
    return PARK_ORIGIN + np.array([PARK_PITCH * (k % PARK_ROW), PARK_PITCH * (k // PARK_ROW), 0.0])


def classify(contents: dict, vessel: str):
    """The recipe a vessel's contents match: "crust" (bowl), a tart kind (saucepan), or None.

    `contents` counts what is in the vessel: grains `flour`, `sugar`, `egg`;
    halves `butter`, `lemon`, `strawberry`; whole `blueberry`; `whole` (uncut
    lemons, strawberries, butters); `lumps`."""
    c = {k: int(contents.get(k, 0)) for k in ("flour", "sugar", "egg", "butter", "lemon", "strawberry", "blueberry",
                                               "whole", "lumps")}
    if c["whole"] or c["lumps"] or c["butter"] != 1:
        return None
    fruit = {k: c[k] for k in gprep.KINDS}
    if vessel == "bowl":
        ok = (c["flour"] >= gprep.DOSE_MIN and c["sugar"] >= gprep.DOSE_MIN and c["egg"] < FOREIGN_GRAINS
              and not any(fruit.values()))
        return "crust" if ok else None
    if c["egg"] < gprep.DOSE_MIN or c["sugar"] < gprep.DOSE_MIN or c["flour"] >= FOREIGN_GRAINS:
        return None
    for kind, need in FILLING_FRUIT.items():
        if fruit == need:
            return kind
    return None


# ---------------------------------------------------------------- model
def add_bodies(model, pan_bodies: dict) -> None:
    """The eight lumps (free bodies, parked under the floor) and, in each tart pan
    body, its crust, filling and garnish, drawn only (invisible until baked)."""
    floor = -0.5 * gprep.TART_PAN_HEIGHT + gprep.TART_PAN_BOTTOM
    radius = gprep.TART_PAN_RADIUS
    common = dict(group="1", contype="0", conaffinity="0", mass="0")
    for pan, body_name in pan_bodies.items():
        body = next((b for b in model.worldbody.iter("body") if b.get("name") == body_name), None)
        if body is None:
            raise RuntimeError(f"tart pan body {body_name!r} not found")
        ET.SubElement(body, "geom", name=f"{pan}_crust_vis", type="cylinder", pos=f"0 0 {floor + 0.005:.5f}",
                      size=f"{radius - 0.008:.5f} 0.005", rgba=_rgba(CRUST_RGB, 0), **common)
        ET.SubElement(body, "geom", name=f"{pan}_filling_vis", type="cylinder", pos=f"0 0 {floor + 0.0125:.5f}",
                      size=f"{radius - 0.014:.5f} 0.0025", rgba=_rgba(FILLING_RGB["lemon"], 0), **common)
        for i in range(6):
            a = 2 * np.pi * i / 6
            ET.SubElement(body, "geom", name=f"{pan}_garnish_{i}", type="cylinder",
                          pos=f"{0.021 * np.cos(a):.5f} {0.021 * np.sin(a):.5f} {floor + 0.0158:.5f}",
                          size="0.0055 0.001", rgba="0.99 0.97 0.80 0", **common)
    for k, lump in enumerate(LUMPS):
        p = LUMP_PARK + np.array([0.12 * k, 0.0, 0.0])
        body = ET.SubElement(model.worldbody, "body", name=lump, pos=" ".join(f"{v:.4f}" for v in p))
        ET.SubElement(body, "freejoint", name=f"{lump}_joint")
        ET.SubElement(body, "geom", name=f"{lump}_col", type="box", size=f"{LUMP_SIDE} {LUMP_SIDE} {LUMP_HALF}",
                      group="0", mass="0.02", friction="0.5 0.02 0.01", priority="1", condim="6", solref="0.01 1")
        rgb = DOUGH_RGB if lump.startswith("dough") else FILLING_RGB["lemon"]
        ET.SubElement(body, "geom", name=f"{lump}_vis", type="cylinder", size=f"{LUMP_RADIUS} {LUMP_HALF}",
                      **dict(common, rgba=_rgba(rgb, 1)))


def _rgba(rgb, alpha):
    return " ".join(f"{v:g}" for v in rgb) + f" {alpha:g}"


# ---------------------------------------------------------------- the mixer
class Mixer:
    """Turns stirred contents into lumps (see the module docstring). Reads the
    sensed state of `GuestDessert._sense_flow`; moves bodies in the scene."""

    def __init__(self, env):
        self.env = env
        self._ids = None
        self.reset()

    # ---------- ids ----------
    def ids(self):
        import mujoco

        sim = self.env.sim
        key = sim.model._model  # the object: an id() can be reused after a hard reset
        if self._ids is not None and self._ids["key"] is key:
            return self._ids
        m = sim.model._model
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        lumps = {lump: bid(lump) for lump in LUMPS}
        vis = {lump: gid(f"{lump}_vis") for lump in LUMPS}
        col = {lump: gid(f"{lump}_col") for lump in LUMPS}
        live = {lump: (int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for lump, g in col.items()}
        # the lemon tart's own two lumps are never used here: kept frozen on the bin floor
        unused = [b for b in (bid(n) for n in flow.BLOBS) if b >= 0]
        self._ids = dict(key=key, lumps=lumps, vis=vis, col=col, live=live, unused=unused)
        return self._ids

    def _lump_live(self, lump, live):
        """A parked lump has no contacts and no gravity; a lump in play has both."""
        ids = self.ids()
        model = self.env.sim.model._model
        g = ids["col"][lump]
        model.geom_contype[g], model.geom_conaffinity[g] = ids["live"][lump] if live else (0, 0)
        model.body_gravcomp[ids["lumps"][lump]] = 0.0 if live else 1.0

    # ---------- state ----------
    def reset(self):
        self.made = {}  # lump -> dict(kind, vessel, step, contents)
        self.pending = {}  # vessel -> lump that appears once the whisk is clear
        self.crusts = 0
        self.events = []  # every stir that matched, in order
        self.failed_stirs = 0  # stirs (whisk entering a vessel) that matched nothing
        self._stirring = set()
        self.parked = 0
        self.frozen = getattr(self, "frozen", [])  # bodies frozen under the floor this episode
        if getattr(self.env, "sim", None) is not None:
            self.unfreeze()  # normally done before the reset already (GuestDessert._reset_internal)
            for k, lump in enumerate(LUMPS):
                self.env.move_free(f"{lump}_joint", LUMP_PARK + np.array([0.12 * k, 0.0, 0.0]))
                self._lump_live(lump, False)
            for body in self.ids()["unused"]:
                self.freeze_body(body)
            self._colour_lumps()

    def _colour_lumps(self):
        model = self.env.sim.model._model
        ids = self.ids()
        for lump in LUMPS:
            kind = self.made.get(lump, {}).get("kind")
            rgb = DOUGH_RGB if lump.startswith("dough") else FILLING_RGB.get(kind or "lemon")
            model.geom_rgba[ids["vis"][lump]][:3] = rgb

    def kind_of(self, lump):
        """"crust" for a dough, the tart kind for a filling; None if not made yet."""
        return self.made.get(lump, {}).get("kind")

    def state(self):
        return {
            "made": {k: {"kind": v["kind"], "vessel": v["vessel"], "step": v["step"]} for k, v in self.made.items()},
            "pending": dict(self.pending),
            "crusts": self.crusts,
            "failed_stirs": self.failed_stirs,
        }

    # ---------- parking ----------
    def freeze_body(self, body_id):
        """No contacts and no gravity for the body tree rooted at `body_id`; the
        original flags are kept and put back by `unfreeze` (before the next reset)."""
        model = self.env.sim.model._model
        root = model.body_rootid[body_id]
        bodies = np.flatnonzero(model.body_rootid == root)
        geoms = np.flatnonzero(np.isin(model.geom_bodyid, bodies))
        self.frozen.append((bodies, model.body_gravcomp[bodies].copy(), geoms,
                            model.geom_contype[geoms].copy(), model.geom_conaffinity[geoms].copy()))
        self._frozen_key = model
        model.body_gravcomp[bodies] = 1.0
        model.geom_contype[geoms] = 0
        model.geom_conaffinity[geoms] = 0

    def unfreeze(self):
        """Put back every frozen body's flags, if the model is still the one they were frozen in."""
        sim = getattr(self.env, "sim", None)
        if sim is not None and getattr(self, "_frozen_key", None) is sim.model._model:
            model = sim.model._model
            for bodies, grav, geoms, ct, ca in reversed(self.frozen):
                model.body_gravcomp[bodies] = grav
                model.geom_contype[geoms] = ct
                model.geom_conaffinity[geoms] = ca
        self.frozen = []

    def park(self, joint: str, body_id: int):
        """Move a free body under the floor and freeze it there."""
        self.env.move_free(joint, park_slot(self.parked))
        self.parked += 1
        self.freeze_body(body_id)

    def park_grains(self, name: str, idx):
        prep = self.env.prep
        ids = prep.ids()
        data = self.env.sim.data
        for i in np.atleast_1d(idx):
            data.qpos[ids["grain_adr"][name][i]] = park_slot(self.parked)
            data.qvel[ids["grain_dof"][name][i]] = 0.0
            self.parked += 1
        prep.freeze_grains(name, np.atleast_1d(idx))

    # ---------- every step ----------
    def update(self, state) -> bool:
        """One step of mixing; True if the scene was changed."""
        changed = False
        stirring = set(state["stirring"])
        for vessel in VESSELS:
            started = vessel in stirring and vessel not in self._stirring
            if vessel in stirring and vessel not in self.pending:
                lump = self._next_lump(vessel)
                kind = classify(state["contents"][vessel], vessel) if lump else None
                if lump and kind:
                    self._consume(state, vessel)
                    self.pending[vessel] = lump
                    self.made[lump] = {"kind": kind, "vessel": vessel, "step": state.get("step"),
                                       "contents": dict(state["contents"][vessel])}
                    if vessel == "bowl":
                        self.crusts += 1
                    self.events.append({"lump": lump, "kind": kind, "vessel": vessel, "step": state.get("step")})
                    changed = True
                elif started:
                    self.failed_stirs += 1
            if vessel in self.pending and self._whisk_clear(state, vessel):
                lump = self.pending.pop(vessel)
                self._lump_into(lump, vessel)
                changed = True
        self._stirring = stirring
        if changed:
            self._colour_lumps()
            self.env.sim.forward()
        return changed

    def _next_lump(self, vessel):
        if vessel == "bowl":
            return DOUGHS[self.crusts] if self.crusts < N else None
        lump = FILLINGS[gprep.SAUCEPANS.index(vessel)]
        return None if lump in self.made else lump

    def _consume(self, state, vessel):
        env = self.env
        prep = env.prep
        for name, where in state["grain_where"].items():
            idx = np.flatnonzero(where == vessel)
            if len(idx):
                self.park_grains(name, idx)
        ids = prep.ids()
        for piece, info in state["pieces"].items():
            for k, loc in enumerate(info["vessel"]):
                if loc != vessel:
                    continue
                if info["kind"] == "blueberry":
                    self.park(f"{piece}_joint", ids["blue"][piece])
                elif k == 0:
                    self.park(prep._free_joint(piece), ids["a"][piece])
                else:
                    self.park(f"{piece}_half_b_joint", ids["b"][piece])
                info["consumed"][k] = True
        env.consumed_units.update((piece, k) for piece, info in state["pieces"].items()
                                  for k, c in enumerate(info["consumed"]) if c)

    def _whisk_clear(self, state, vessel):
        """The whisk has been lifted out of the vessel (the lemon tart's rule)."""
        env = self.env
        pos, rot, radius, bottom, rim = env._vessel_frame(vessel)
        whisk = np.array(env.sim.data.body_xpos[env.obj_body_id["whisk"]])
        away = np.linalg.norm((whisk - pos)[:2]) > radius + 0.16 or whisk[2] > pos[2] + rim + 0.20
        return away and frozenset(("whisk", vessel)) not in state["touching"]

    def _lump_into(self, lump, vessel):
        pos, rot, radius, bottom, rim = self.env._vessel_frame(vessel)
        self.env.move_free(f"{lump}_joint", pos + rot @ np.array([0.0, 0.0, bottom + LUMP_HALF + 0.012]))
        self._lump_live(lump, True)

    def park_lump(self, lump):
        """Take a lump out of play (baking replaces it with what is drawn in the pan; phase 4)."""
        k = LUMPS.index(lump)
        self.env.move_free(f"{lump}_joint", LUMP_PARK + np.array([0.12 * k, 0.0, 0.0]))
        self._lump_live(lump, False)
