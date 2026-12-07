"""Posed placement checks of the guest-dessert vessels (docs/guest-dessert-task.md, "Phase 2 as built").

The vessels are put down directly (no robot) where the later skills will put
them, the simulation runs, and each check reports whether they fit:

- the four tart pans 2 x 2 on the toaster oven's rack, door shut;
- the four saucepans in a row on the stove top, in front of the microwave;
- the four saucepans in a back row on the fridge's lower shelf, with the four
  tart pans in a front row, fridge door shut;
- the four saucepans in a row on the dishwasher's upper rack, right of the
  cutlery tray, door shut (they do not rest on its slanted tines: reported,
  not required), and three at gprep.RACK_SPOTS, the batch of three that does.

    PYTHONPATH=. python owb/scripts/guest_dessert_posed.py [SEED]

Prints one JSON line. Needs robocasa.
"""
import json
import sys

import numpy as np

from owb.tasks import guest_dessert_prep as gprep

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")
SETTLE_STEPS = 60  # control steps (3 s)
GAP = 0.0005

# where the vessels go (world), as the later skills will put them
OVEN_PITCH = 2 * gprep.TART_PAN_RADIUS + 0.010  # 1 cm between pans
STOVE_X = (2.86, 3.04, 3.22, 3.40)  # pot centres, in front of the microwave (spec, step 9)
STOVE_Y = -0.56
FRIDGE_SHELF = "fridge_shelf0"
FRIDGE_PITCH = 0.10
RACK = "rack1"


def _yaw_handle(direction):
    """Yaw that points the saucepan's handle along world `direction` (xy)."""
    return float(np.arctan2(direction[1], direction[0])) + np.pi / 2  # the model's handle is along its -y


def put_saucepan(env, name, centre_xy, handle_dir, floor_z):
    kit = env.prep
    geo = kit.saucepan_geometry()
    yaw = _yaw_handle(handle_dir)
    if geo["handle_sign"] > 0:
        yaw += np.pi
    rot = gprep._quat_mat(gprep._quat_yaw(yaw))
    p = np.array([centre_xy[0], centre_xy[1], 0.0]) - rot @ np.array([geo["centre"][0], geo["centre"][1], 0.0])
    p[2] = floor_z - geo["zmin"] + GAP
    kit._set_free(name, p, gprep._quat_yaw(yaw))
    return p


def put_tart_pan(env, name, centre_xy, floor_z):
    env.prep._set_free(name, np.array([centre_xy[0], centre_xy[1], floor_z + 0.5 * gprep.TART_PAN_HEIGHT + GAP]),
                       np.array([1.0, 0.0, 0.0, 0.0]))


def root_name(env, geom):
    m = env.sim.model._model
    import mujoco

    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[m.geom_bodyid[geom]])) or "world"


def body_name(env, geom):
    """The geom's body, or its root body when the body has no name (RoboCasa objects' sub-bodies)."""
    m = env.sim.model._model
    import mujoco

    b = int(m.geom_bodyid[geom])
    return (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b])) or "world")


def touching(env, name):
    """Bodies (not roots) in contact with the object `name`."""
    root = env.sim.model.body_name2id(env.objects[name].root_body)
    m, d = env.sim.model._model, env.sim.data._data
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        r1, r2 = m.body_rootid[m.geom_bodyid[c.geom1]], m.body_rootid[m.geom_bodyid[c.geom2]]
        if r1 == root and r2 != root:
            out.add(body_name(env, c.geom2))
        elif r2 == root and r1 != root:
            out.add(body_name(env, c.geom1))
    return out


def run(env, steps=SETTLE_STEPS):
    env.sim.forward()
    zero = np.zeros(env.action_dim)
    for _ in range(steps):
        env.step(zero)


def report(env, names, placed, surface_prefix, others):
    out = {}
    for name in names:
        bid = env.obj_body_id[name]
        pos = np.array(env.sim.data.body_xpos[bid])
        up = np.array(env.sim.data.body_xmat[bid]).reshape(3, 3)[:, 2]
        t = touching(env, name)
        out[name] = dict(
            moved_mm=round(1000 * float(np.linalg.norm(pos - placed[name])), 2),
            tilt_deg=round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 2),
            on_surface=any(b.startswith(surface_prefix) for b in t),
            touches_vessel=sorted(b for b in t if any(b.startswith(o) for o in others)),
            touches_door=sorted(b for b in t if "door" in b),
            touches=sorted(t),
        )
    return out


def ok(rows, max_moved=5.0, max_tilt=5.0):
    return all(r["on_surface"] and not r["touches_vessel"] and not r["touches_door"] and r["moved_mm"] < max_moved
               and r["tilt_deg"] < max_tilt for r in rows.values())


def park(env, names):
    for k, name in enumerate(names):
        env.prep._set_free(name, gprep.park_pos(3000 + k), np.array([1.0, 0.0, 0.0, 0.0]))


def posed(seed=0):
    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(seed=seed, **KW)
    env.reset()
    kit = env.prep
    vessels = gprep.TART_PANS + gprep.SAUCEPANS
    names_prefix = tuple(env.objects[n].root_body.rsplit("_main", 1)[0] for n in vessels)
    result = {"seed": seed}

    # ---- 1. oven: tart pans 2 x 2, and 2. stove: saucepans in a row ----
    p0, px, py, pz = [np.asarray(p, float) for p in env.toaster_oven.get_int_sites(relative=False)["rack0"][:4]]
    centre = 0.5 * (px + py)
    placed = {}
    for k, name in enumerate(gprep.TART_PANS):
        i, j = k % 2, k // 2  # j = 0: the back row
        xy = centre[:2] + np.array([(i - 0.5) * OVEN_PITCH, (0.5 - j) * OVEN_PITCH])
        floor = kit.surface_z(xy, p0[2] + 0.05)
        put_tart_pan(env, name, xy, floor)
        placed[name] = kit.slots[name].copy()
    stove_floor = []
    for name, x in zip(gprep.SAUCEPANS, STOVE_X):
        floor = kit.surface_z((x, STOVE_Y), 1.2)
        stove_floor.append(round(float(floor), 4))
        placed[name] = put_saucepan(env, name, (x, STOVE_Y), (0.0, -1.0), floor)
    run(env)
    oven = report(env, gprep.TART_PANS, placed, "toaster_oven_main_group_rack", names_prefix)
    stove = report(env, gprep.SAUCEPANS, placed, "stove", names_prefix)
    rack = dict(region_xy=[round(float(v), 4) for v in (p0[0], px[0], p0[1], py[1])],
                pans_x=[round(float(centre[0] + s * (OVEN_PITCH / 2 + gprep.TART_PAN_RADIUS)), 4) for s in (-1, 1)],
                pans_y=[round(float(centre[1] + s * (OVEN_PITCH / 2 + gprep.TART_PAN_RADIUS)), 4) for s in (-1, 1)])
    rack["slack_across_mm"] = round(1000 * float((px[0] - p0[0]) - (OVEN_PITCH + 2 * gprep.TART_PAN_RADIUS)), 1)
    rack["slack_depth_mm"] = round(1000 * float((py[1] - p0[1]) - (OVEN_PITCH + 2 * gprep.TART_PAN_RADIUS)), 1)
    # with the door open and the rack pulled all the way out: how far inside the
    # oven's front the back row's front edge is
    from owb.tasks import lemon_tart_lock  # noqa: F401  (the lock is part of the env)

    m = env.sim.model
    door_front_y = float(env.sim.data.geom_xpos[m.geom_name2id("toaster_oven_main_group_door_main")][1])
    rack_joint = "toaster_oven_main_group_rack0_joint"
    travel = float(m._model.jnt_range[m.joint_name2id(rack_joint)][1])
    back_lo = centre[1] + 0.5 * OVEN_PITCH - gprep.TART_PAN_RADIUS - travel
    rack["rack_travel_m"] = round(travel, 4)
    rack["door_plane_y"] = round(door_front_y, 4)
    # with the rack all the way out: how much of the back row's pans is still inside the door's plane
    rack["back_row_inside_mm_with_rack_out"] = round(1000 * float(back_lo + 2 * gprep.TART_PAN_RADIUS - door_front_y), 1)
    rack["front_row_out_mm_with_rack_out"] = round(1000 * float(door_front_y - (back_lo - OVEN_PITCH + 2 * gprep.TART_PAN_RADIUS)), 1)
    result["oven"] = dict(ok=ok(oven), pans=oven, rack=rack)
    result["stove"] = dict(ok=ok(stove), pans=stove, floor_z=stove_floor,
                           span_x=[round(STOVE_X[0] - 0.045, 3), round(STOVE_X[-1] + 0.045, 3)])

    # ---- 3. fridge lower shelf: saucepans in a back row, tart pans in front ----
    q0, qx, qy, qz = [np.asarray(p, float) for p in env.fridge.get_int_sites(relative=False)[FRIDGE_SHELF][:4]]
    mid = 0.5 * (q0[0] + qx[0])
    geo = kit.saucepan_geometry()
    pot_r = 0.5 * (geo["xmax"] - geo["xmin"])
    back_y = qy[1] - 0.02 - pot_r
    placed = {}
    for k, name in enumerate(gprep.SAUCEPANS):
        x = mid + (k - 1.5) * FRIDGE_PITCH
        floor = kit.surface_z((x, back_y), q0[2] + 0.08)
        placed[name] = put_saucepan(env, name, (x, back_y), (0.0, -1.0), floor)
    front_y = q0[1] + 0.03 + gprep.TART_PAN_RADIUS
    for k, name in enumerate(gprep.TART_PANS):
        x = mid + (k - 1.5) * (2 * gprep.TART_PAN_RADIUS + 0.01)
        floor = kit.surface_z((x, front_y), q0[2] + 0.08)
        put_tart_pan(env, name, (x, front_y), floor)
        placed[name] = kit.slots[name].copy()
    run(env)
    shelf = report(env, vessels, placed, "fridge_main_group_main", names_prefix)
    handle_tip = back_y - (geo["centre"][1] - geo["ymin"])
    result["fridge_shelf"] = dict(
        ok=ok(shelf), pans=shelf, shelf=[round(float(v), 4) for v in (q0[0], qx[0], q0[1], qy[1], q0[2], qz[2])],
        saucepan_row_x=[round(float(mid - 1.5 * FRIDGE_PITCH - pot_r), 4), round(float(mid + 1.5 * FRIDGE_PITCH + pot_r), 4)],
        depth_used_m=round(float(qy[1] - (front_y - gprep.TART_PAN_RADIUS)), 3),
        handle_tip_to_tart_row_mm=round(1000 * float(handle_tip - (front_y + gprep.TART_PAN_RADIUS)), 1),
        clear_height_m=round(float(qz[2] - q0[2]), 3), pot_height_m=round(float(geo["zmax"] - geo["zmin"]), 4))

    # ---- 4. dishwasher upper rack, right of the cutlery tray ----
    # The rack has no floor: it is rows of slanted tines (a sawtooth whose tops
    # rise 0.495 -> 0.52 m over each 8 cm, with a few taller ones), so a pot set
    # on it leans the way dishes lean in a rack. It fits if it comes to rest on
    # the rack, clear of the other pots and of the shut door.
    park(env, gprep.TART_PANS + tuple(n for n in ("bowl", "whisk") if env.homes[n] == "dishwasher"))
    r0, rx, ry, rz = [np.asarray(p, float) for p in env.dishwasher.get_int_sites(relative=False)[RACK][:4]]
    tray = env.sim.data.geom_xpos[m.geom_name2id("dishwasher_cutlery_2")]  # the tray's right lip
    left = float(tray[0]) + 0.002 + 0.004
    right = float(rx[0]) - 0.004
    pitch = (right - left - 2 * pot_r) / 3
    y = r0[1] + 0.012 + pot_r  # pots near the front wall, handles toward the back
    rack_x = float(env.sim.data.body_xpos[m.body_name2id("dishwasher_main_group_rack1")][0])

    def rack_row(xs, names, handle):
        placed = {}
        for name, x in zip(names, xs):
            pts = [(x + a * pot_r, y + b * pot_r) for a in (-0.9, -0.45, 0.0, 0.45, 0.9) for b in (-0.9, 0.0, 0.9)]
            floor = max(kit.surface_z(p, float(tray[2]) - 0.01) for p in pts)
            cy = y if handle > 0 else r0[1] + 0.012 + (geo["centre"][1] - geo["ymin"])
            placed[name] = put_saucepan(env, name, (x, cy), (0.0, handle), floor)
        run(env, 2 * SETTLE_STEPS)
        rows = report(env, names, placed, "dishwasher_main_group_rack1", names_prefix)
        before = {n: np.array(env.sim.data.body_xpos[env.obj_body_id[n]]) for n in names}
        run(env, 20)
        for n in names:
            c = np.array(env.sim.data.body_xpos[env.obj_body_id[n]])
            rows[n]["last_second_mm"] = round(1000 * float(np.linalg.norm(c - before[n])), 3)
            rows[n]["on_rack_xy"] = bool(r0[0] < c[0] < rx[0] and r0[1] < c[1] < ry[1])
        fits = all(r["last_second_mm"] < 0.5 and r["on_rack_xy"] for r in rows.values()) and ok(rows, 20.0, 5.0)
        return fits, rows

    even = [left + pot_r + k * pitch for k in range(4)]
    four_ok, four = rack_row(even, gprep.SAUCEPANS, 1.0)  # handles toward the back
    park(env, gprep.SAUCEPANS)
    spots = [rack_x + dx for dx in gprep.RACK_SPOTS]
    three_ok, three = rack_row(spots, gprep.SAUCEPANS[:3], -1.0)  # handles toward the door
    result["dishwasher_rack"] = dict(
        ok=three_ok, four_in_a_row_ok=four_ok, four_in_a_row=four, pans=three,
        stretch_x=[round(left, 4), round(right, 4)], stretch_m=round(right - left, 4),
        four_gap_mm=round(1000 * float(pitch - 2 * pot_r), 1), rack_width_m=round(float(rx[0] - r0[0]), 4),
        spots_x=[round(x, 4) for x in spots], spots_gaps_mm=[round(1000 * float(b - a - 2 * pot_r), 1) for a, b in zip(spots, spots[1:])])
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    posed(*[int(a) for a in sys.argv[1:]])
