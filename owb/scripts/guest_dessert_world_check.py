"""Phase-1 checks of the guest-dessert world (docs/guest-dessert-task.md, "Phase 1 as built").

    PYTHONPATH=. python owb/scripts/guest_dessert_world_check.py poses SEED     # kitchen against LemonTart
    PYTHONPATH=. python owb/scripts/guest_dessert_world_check.py baseline SEED  # LemonTart against itself
    PYTHONPATH=. python owb/scripts/guest_dessert_world_check.py push           # 5 N at each handle
    PYTHONPATH=. python owb/scripts/guest_dessert_world_check.py drive DOOR [closed]

Each prints one JSON line. Needs robocasa.
"""
import sys, json, time
import numpy as np
import mujoco
from owb.tasks import guest_dessert_world as world
from owb.tasks.guest_dessert_env import GuestDessert
from owb.tasks.lemon_tart_env import LemonTart

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")


def snapshot(env):
    m, d = env.sim.model, env.sim.data
    bodies = {m.body_id2name(b): (np.array(d.xpos[b]), np.array(d.xquat[b])) for b in range(m.nbody) if m.body_id2name(b)}
    objs = {n: np.array(d.get_joint_qpos(o.joints[0])) for n, o in env.objects.items()}
    fx = {n: np.array(f.pos, float) for n, f in env.fixtures.items()}
    # the sampled placements, before the settling steps
    fx["__placements__"] = {n: np.concatenate([np.asarray(p, float), np.asarray(q, float)])
                            for n, (p, q, _) in env.object_placements.items()}
    fx["__robot__"] = np.array(env.init_robot_base_pos, float)
    return bodies, objs, fx


def poses(seed, classes=None):
    out = {"seed": seed}
    snaps = []
    parked = set()
    classes = classes or (LemonTart, GuestDessert)
    for cls in classes:
        env = cls(seed=seed, flow="full", **KW)
        per = []
        for _ in range(2):  # two hard resets
            env.reset()
            per.append(snapshot(env))
        snaps.append(per)
        if cls is GuestDessert:
            out["doors"] = env.room_by_door
            removed = set(env.removed_appliances)
            m = env.sim.model
            # all bodies whose root-level ancestor (child of world) is a removed appliance
            parked = set()
            for b in range(m.nbody):
                a = b
                while m.body_parentid[a] != 0:
                    a = m.body_parentid[a]
                if m.body_id2name(a) in removed:
                    parked.add(m.body_id2name(b))
            out["parked_bodies"] = len(parked)
            out["parked_min_z"] = float(max((env.sim.data.xpos[m.body_name2id(n)][2] for n in parked), default=0.0))
            out["base_qpos"] = [round(float(env.sim.data.qpos[m.get_joint_qpos_addr(j)]), 6) for j in
                                ("mobilebase0_joint_mobile_side", "mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_yaw")]
    lt, gd = snaps
    for k in range(2):
        (lb, lo, lf), (gb, go, gf) = lt[k], gd[k]
        common = [n for n in lb if n in gb and n not in parked]
        dpos = max(float(np.abs(lb[n][0] - gb[n][0]).max()) for n in common)
        dquat = max(float(min(np.abs(lb[n][1] - gb[n][1]).max(), np.abs(lb[n][1] + gb[n][1]).max())) for n in common)
        dobj = max(float(np.abs(lo[n] - go[n]).max()) for n in lo)
        worst = sorted(((float(np.abs(lo[n] - go[n]).max()), n) for n in lo), reverse=True)[:3]
        lp, gp = lf.pop("__placements__"), gf.pop("__placements__")
        dplace = max(float(np.abs(lp[n] - gp[n]).max()) for n in lp) if sorted(lp) == sorted(gp) else "names differ"
        drobot = float(np.abs(lf.pop("__robot__") - gf.pop("__robot__")).max())
        fcommon = [n for n in lf if n in gf and not n.startswith(world.REMOVED_APPLIANCES)]
        dfx = max(float(np.abs(lf[n] - gf[n]).max()) for n in fcommon)
        out[f"reset{k}"] = dict(common_bodies=len(common), only_lemon=sorted(set(lb) - set(gb))[:12],
                                n_only_lemon=len(set(lb) - set(gb)), max_body_pos=dpos, max_body_quat=dquat,
                                objects=len(lo), max_obj_qpos=dobj, common_fixtures=len(fcommon), max_fixture_pos=dfx, max_sampled_placement=dplace, robot_start=drobot,
                                same_object_names=sorted(lo) == sorted(go), worst_objects=worst)
    # the run's own generator gives a different episode on each reset; compare also across resets
    out["objects_differ_between_resets"] = bool(max(float(np.abs(lt[0][1][n] - lt[1][1][n]).max()) for n in lt[0][1]) > 1e-6)
    print(json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def push_force(env, door, sign, newtons=5.0):
    """5 N at the handle, perpendicular to the panel, toward angle sign."""
    m, d = env.sim.model, env.sim.data
    bid = m.body_name2id(door)
    R = d.xmat[bid].reshape(3, 3)
    # a positive angle moves the free edge toward body -x
    F = -sign * newtons * R[:, 0]
    p = d.xpos[bid] + R @ np.array([0.0, world.HANDLE["along"], world.HANDLE["z"]])
    d.xfrc_applied[bid, :3] = F
    d.xfrc_applied[bid, 3:] = np.cross(p - d.xipos[bid], F)


def push():
    env = GuestDessert(seed=0, **KW)
    env.reset()
    zero = np.zeros(env.action_dim)
    dt = env.control_timestep
    # idle: nothing moves a closed door
    for _ in range(100):
        env.step(zero)
    res = {"idle_5s_max_abs_angle": max(abs(a) for a in env.door_angles().values())}
    for door in world.DOORS:
        g = world.door_geometry(door)
        for label, sign in (("into_room", g["into_room"]), ("into_kitchen", -g["into_room"])):
            env.reset()
            m, d = env.sim.model, env.sim.data
            bid = m.body_name2id(door)
            t90 = None
            for i in range(200):
                push_force(env, door, sign)
                env.step(zero)
                a = env.door_angles()[door]
                if sign * a >= np.pi / 2:
                    t90 = (i + 1) * dt
                    break
            env.sim.data.xfrc_applied[bid] = 0.0
            at_release = env.door_angles()[door]
            for _ in range(100):  # 5 s, hands off
                env.step(zero)
            end = env.door_angles()[door]
            for _ in range(100):  # 5 more s
                env.step(zero)
            end2 = env.door_angles()[door]
            res[f"{door}/{label}"] = dict(seconds_to_90=t90, release_deg=round(np.rad2deg(at_release), 2),
                                          after_5s_deg=round(np.rad2deg(end), 2), after_10s_deg=round(np.rad2deg(end2), 2))
    for door in world.DOORS:
        env.reset()
        sign = world.door_geometry(door)["into_room"]
        bid = env.sim.model.body_name2id(door)
        for _ in range(80):
            push_force(env, door, sign)
            env.step(zero)
        env.sim.data.xfrc_applied[bid] = 0.0
        rel = env.door_angles()[door]
        for _ in range(200):
            env.step(zero)
        res[f"{door}/4s_push_into_room"] = dict(release_deg=round(np.rad2deg(rel), 2),
                                               after_10s_deg=round(np.rad2deg(env.door_angles()[door]), 2))
    # no frictionloss: even a light touch moves an unsprung door
    env.reset()
    for _ in range(40):
        push_force(env, "door_left", 1, newtons=0.08)
        env.step(zero)
    res["0.08N_2s_deg"] = round(np.rad2deg(env.door_angles()["door_left"]), 3)
    res["reset_angles"] = (env.reset(), env.door_angles())[1]
    print(json.dumps(res))


ROUTES = {  # kitchen stance, room stance, yaw facing the room
    "door_left": ((1.0, -1.9), (-1.6, -1.9), np.pi),
    "door_right": ((4.6, -1.9), (7.2, -1.9), 0.0),
    "door_front": ((2.75, -1.8), (2.75, -4.6), -np.pi / 2),
}


def robot_contacts(env, names):
    m, d = env.sim.model, env.sim.data
    hits = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body_id2name(m.geom_bodyid[c.geom1]) or "", m.body_id2name(m.geom_bodyid[c.geom2]) or ""
        g1, g2 = m.geom_id2name(c.geom1) or b1, m.geom_id2name(c.geom2) or b2
        r1, r2 = b1.startswith(("robot0", "mobilebase0", "gripper0")), b2.startswith(("robot0", "mobilebase0", "gripper0"))
        if r1 != r2:
            other = g2 if r1 else g1
            if any(k in other for k in names):
                hits.add(other)
    return hits


def drive(door, closed=False):
    from owb.scripts.lemon_tart_reference import Driver
    env = GuestDessert(seed=0, **KW)
    env.reset()
    g = world.door_geometry(door)
    if not closed:
        world.set_door(env, door, g["into_room"] * np.pi / 2)
    drv = Driver(env, verbose=False)
    drv.say = lambda *a, **k: None
    kitchen, room, yaw = ROUTES[door]
    walls = ("wall", "room_", door)
    log = {}
    ok0 = drv.base_goto(kitchen, yaw, tol=0.03, max_steps=600)
    log["at_kitchen_stance"] = [ok0, np.round(drv.base_pos()[:2], 3).tolist()]
    hits = set()
    steps = 0
    pb = drv.base_pos()
    for leg, (target, heading) in enumerate(((room, yaw), (kitchen, yaw))):
        # out: drive forward through the doorway; back: reverse straight back out
        xy = np.asarray(target, float)
        for it in range(900):
            pb = drv.base_pos()
            e_b = drv.base_R().T @ np.array([xy[0] - pb[0], xy[1] - pb[1], 0.0])
            n = np.linalg.norm(e_b[:2])
            if n < 0.04:
                break
            v = e_b[:2] / n * min(0.6, 0.27 + 1.5 * n)
            ey = world_wrap(heading - drv.base_yaw())
            w = float(np.clip(1.5 * ey, -0.5, 0.5))
            drv.step(base=(float(v[0]), float(v[1]), w))
            steps += 1
            hits |= robot_contacts(env, walls)
        log[f"leg{leg}"] = dict(reached=bool(np.linalg.norm(drv.base_pos()[:2] - xy) < 0.06),
                                pos=np.round(drv.base_pos()[:2], 3).tolist(), steps=it,
                                room=env.room_of(drv.base_pos()[:2]),
                                door_deg=round(np.rad2deg(env.door_angles()[door]), 1))
    log["robot_contacts_with_walls_or_door"] = sorted(hits)
    log["door"] = door
    log["closed_start"] = closed
    print(json.dumps(log, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


def world_wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


if __name__ == "__main__":
    mode = sys.argv[1]
    t = time.time()
    if mode == "poses":
        poses(int(sys.argv[2]))
    elif mode == "baseline":  # LemonTart against itself: the floor for "identical"
        poses(int(sys.argv[2]), (LemonTart, LemonTart))
    elif mode == "push":
        push()
    elif mode == "drive":
        drive(sys.argv[2], closed=len(sys.argv) > 3)
    print("seconds", round(time.time() - t, 1), file=sys.stderr)
