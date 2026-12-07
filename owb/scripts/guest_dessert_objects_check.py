"""Phase-2 checks of the guest-dessert objects (docs/guest-dessert-task.md, "Phase 2 as built").

    PYTHONPATH=. python owb/scripts/guest_dessert_objects_check.py layout SEED       # where everything starts
    PYTHONPATH=. python owb/scripts/guest_dessert_objects_check.py settle SEED [N]   # N zero-action steps (200)
    PYTHONPATH=. python owb/scripts/guest_dessert_objects_check.py posed [SEED]      # 2x2 oven, rows of 4 saucepans
    PYTHONPATH=. python owb/scripts/guest_dessert_objects_check.py timing [SEED]     # env.step time

Each prints one JSON line. Needs robocasa.
"""
import json
import sys
import time

import numpy as np

from owb.tasks import guest_dessert_prep as gprep
from owb.tasks.guest_dessert_env import GuestDessert

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")

TRACKED = (gprep.BUTTERS + gprep.FRUIT + gprep.TART_PANS + gprep.SAUCEPANS + gprep.NAME_CARDS
           + ("egg", "flour", "sugar", "bowl", "whisk", "knife", "recipe_card"))


def make(seed):
    env = GuestDessert(seed=seed, **KW)
    env.reset()
    return env


def body_pos(env, name):
    kit = env.prep
    if name in env.obj_body_id:
        return np.array(env.sim.data.body_xpos[env.obj_body_id[name]])
    return kit._pose(name)[0]


def body_up(env, name):
    if name in env.obj_body_id:
        return np.array(env.sim.data.body_xmat[env.obj_body_id[name]]).reshape(3, 3)[:, 2]
    return env.prep._pose(name)[1][:, 2]


def snapshot(env):
    kit = env.prep
    pos = {n: body_pos(env, n) for n in TRACKED}
    up = {n: body_up(env, n) for n in TRACKED}
    grains = kit.grain_positions()
    st = kit.state()
    return pos, up, grains, st


def grains_kept(env):
    """Share of each container's grains still inside it."""
    out = {}
    for name, points in env.prep.grain_positions().items():
        bid = env.obj_body_id[name]
        pos = np.array(env.sim.data.body_xpos[bid])
        rot = np.array(env.sim.data.body_xmat[bid]).reshape(3, 3)
        rel = (points - pos) @ rot
        half = 0.5 * np.asarray(env.objects[name].size)
        out[name] = float(np.all(np.abs(rel) < half + 0.002, axis=1).mean())
    return out


def where(env, name):
    """Which storage the object is in, by robocasa's own test (fridge, drawers) or the box of a cabinet."""
    import robocasa.utils.object_utils as OU

    if name not in env.objects:
        return None
    found = []
    for key, fixture in [("fridge", env.fridge), ("dishwasher", env.dishwasher)] + [(d.name, d) for d in env.drawers]:
        try:
            if OU.obj_inside_of(env, name, fixture, partial_check=True):
                found.append(key)
        except Exception:
            pass
    return found


def layout(seed):
    env = make(seed)
    kit = env.prep
    r = lambda a: [round(float(x), 4) for x in np.asarray(a).ravel()]
    out = {"seed": seed, "homes": env.homes, "doors": env.room_by_door, "guests": env.guests,
           "cards": {c: env.name_card_text(c) for c in gprep.NAME_CARDS}}
    out["pos"] = {n: r(body_pos(env, n)) for n in TRACKED}
    out["inside"] = {n: where(env, n) for n in gprep.BUTTERS[:1] + gprep.LEMONS[:1] + gprep.TART_PANS + gprep.SAUCEPANS + ("egg",)}
    geo = kit.saucepan_geometry()
    out["saucepan"] = {k: (r(v) if hasattr(v, "__len__") else round(float(v), 4)) for k, v in geo.items()}
    vg = env.vessel_geometry("saucepan_2")
    out["saucepan_vessel"] = {k: r(v) for k, v in vg.items()}
    out["saucepan_floor_cm2"] = round(float(np.pi * (vg["radius"] - 0.004) ** 2 * 1e4), 1)
    out["tart_pan_size"] = r(env.objects["tart_pan_1"].size)
    out["sizes"] = {n: r(env.objects[n].size) for n in ("egg", "flour", "sugar", "butter", "saucepan", "saucepan_3")}
    out["grains"] = {n: len(p) for n, p in kit.grain_positions().items()}
    out["grains_kept"] = grains_kept(env)
    out["model"] = dict(nbody=int(env.sim.model.nbody), ngeom=int(env.sim.model.ngeom), nv=int(env.sim.model.nv),
                        neq=int(env.sim.model._model.neq))
    print(json.dumps(out))


def settle(seed, steps=200):
    env = make(seed)
    p0, u0, g0, s0 = snapshot(env)
    kept0 = grains_kept(env)
    zero = np.zeros(env.action_dim)
    t = time.time()
    for _ in range(steps):
        env.step(zero)
    dt = (time.time() - t) / steps
    p1, u1, g1, s1 = snapshot(env)
    kept1 = grains_kept(env)
    moved = {n: float(np.linalg.norm(p1[n] - p0[n])) for n in TRACKED}
    drop = {n: float(p0[n][2] - p1[n][2]) for n in TRACKED}
    slide = {n: float(np.linalg.norm((p1[n] - p0[n])[:2])) for n in TRACKED}
    tilt = {n: float(np.degrees(np.arccos(np.clip(u0[n] @ u1[n], -1, 1)))) for n in TRACKED}
    groups = {
        "butter": gprep.BUTTERS, "lemon": gprep.LEMONS, "strawberry": gprep.STRAWBERRIES,
        "blueberry": gprep.BLUEBERRIES, "tart_pan": gprep.TART_PANS, "saucepan": gprep.SAUCEPANS,
        "name_card": gprep.NAME_CARDS, "other": ("egg", "flour", "sugar", "bowl", "whisk", "knife", "recipe_card"),
    }
    grain_moved = {n: float(np.linalg.norm(g1[n] - g0[n], axis=1).max()) for n in g0}
    eq = env.sim.data._data.eq_active
    ids = env.prep.ids()
    welds_active = int(sum(int(eq[ids["eq"][n]]) for n in gprep.CUT_PIECES))
    out = {
        "seed": seed, "steps": steps, "step_ms": round(1000 * dt, 1),
        "max_moved_mm": {g: round(1000 * max(moved[n] for n in names), 2) for g, names in groups.items()},
        "max_drop_mm": {g: round(1000 * max(drop[n] for n in names), 2) for g, names in groups.items()},
        "max_slide_mm": {g: round(1000 * max(slide[n] for n in names), 2) for g, names in groups.items()},
        "grains_asleep": sorted(env.prep._sleep), "sleeps": env.prep.sleep_count,
        "ngravcomp": int(env.sim.model._model.ngravcomp),
        "worst": sorted(((round(1000 * moved[n], 2), n) for n in TRACKED), reverse=True)[:4],
        "max_tilt_deg": {g: round(max(tilt[n] for n in names), 2) for g, names in groups.items()},
        "grain_max_moved_mm": {n: round(1000 * v, 2) for n, v in grain_moved.items()},
        "grains_kept": {"before": kept0, "after": kept1},
        "welds_active": welds_active, "cut": sum(s1["cut"].values()),
        "max_half_gap_mm": round(1000 * max(s1["half_gap"].values()), 3),
        "min_z": round(float(min(p1[n][2] for n in TRACKED)), 3),
        "doors": {d: round(a, 5) for d, a in env.door_angles().items()},
    }
    print(json.dumps(out))


def timing(seed=0, steps=200):
    env = make(seed)
    zero = np.zeros(env.action_dim)
    for _ in range(10):
        env.step(zero)
    t = time.time()
    for _ in range(steps):
        env.step(zero)
    print(json.dumps({"seed": seed, "steps": steps, "step_ms": round(1000 * (time.time() - t) / steps, 1)}))


if __name__ == "__main__":
    mode = sys.argv[1]
    args = [int(a) for a in sys.argv[2:]]
    if mode == "layout":
        layout(*args)
    elif mode == "settle":
        settle(*args)
    elif mode == "timing":
        timing(*args)
    elif mode == "posed":
        from owb.scripts.guest_dessert_posed import posed  # noqa

        posed(*args)
    else:
        raise SystemExit(__doc__)
