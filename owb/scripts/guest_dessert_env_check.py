"""Checks for the guest dessert's phase 3 (env and sensing), docs/guest-dessert-task.md.

    python owb/scripts/guest_dessert_env_check.py timing SEED [STEPS]
        env.step of GuestDessert against LemonTart(flow="full") on the same seed,
        zero action, after 20 warm-up steps; the guest's _sense_flow alone; nv, contacts.
    python owb/scripts/guest_dessert_env_check.py grip SEED
        A name card closed on by the real gripper: the card is put between the open
        fingers (held up while they close), the gripper closes, and the held-card
        rule (both finger pads, lifted 2 cm) and the name_card channel are read, with
        the base in the kitchen and then in the living room.

Run from the worktree root with MUJOCO_GL=egl PYTHONPATH=. and the robocasa python.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")


def _time_steps(env, steps):
    zero = np.zeros(env.action_dim)
    for _ in range(20):
        env.step(zero)
    t = time.time()
    for _ in range(steps):
        env.step(zero)
    return 1000 * (time.time() - t) / steps


def timing(seed=0, steps=200):
    from owb.tasks.guest_dessert_env import GuestDessert
    from owb.tasks.lemon_tart_env import LemonTart

    out = {"seed": seed, "steps": steps}
    env = GuestDessert(seed=seed, **KW)
    env.reset()
    out["guest_step_ms"] = round(_time_steps(env, steps), 1)
    t = time.time()
    for _ in range(100):
        env._flow_state_at = None
        env._sense_flow()
    out["guest_sense_ms"] = round(10 * (time.time() - t), 2)
    model = env.sim.model._model
    out["guest_nv"] = int(model.nv)
    out["guest_ncon"] = int(env.sim.data.ncon)
    env.close()
    lt = LemonTart(flow="full", seed=seed, **KW)
    lt.reset()
    out["lemon_tart_step_ms"] = round(_time_steps(lt, steps), 1)
    out["lemon_tart_ncon"] = int(lt.sim.data.ncon)
    print(json.dumps(out))


def _action(env, grip):
    """Zero arm and base motion; the gripper command `grip` (-1 open, 1 close)."""
    a = np.zeros(env.action_dim)
    robot = env.robots[0]
    lo, hi = robot._action_split_indexes["right_gripper"]
    a[lo:hi] = grip
    return a


def _close_on_card(env, card):
    """Open the hand, hang the card between the finger pads (held up while they close), close, let go of it."""
    sim = env.sim
    model, data = sim.model._model, sim.data._data
    for _ in range(10):
        env.step(_action(env, -1.0))  # open
    p1 = np.array(data.geom_xpos[model.geom("gripper0_right_finger1_pad_collision").id])
    p2 = np.array(data.geom_xpos[model.geom("gripper0_right_finger2_pad_collision").id])
    across = (p2 - p1) / np.linalg.norm(p2 - p1)
    # the card's thickness (its local y) along the fingers' closing line, standing up
    y = across - across[2] * np.array([0.0, 0.0, 1.0])
    y /= np.linalg.norm(y)
    yaw = float(np.arctan2(-y[0], y[1]))
    quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    tree = np.flatnonzero(model.body_rootid == model.body_rootid[env.obj_body_id[card]])  # the mass is on a child
    model.body_gravcomp[tree] = 1.0
    # the hand points down: the card hangs below the pads' middle (2.5 cm), clear of the palm
    env.move_free(env.objects[card].joints[0], 0.5 * (p1 + p2) - np.array([0.0, 0.0, 0.025]), quat)
    sim.forward()
    for _ in range(15):
        env.step(_action(env, 1.0))  # close
    model.body_gravcomp[tree] = 0.0
    return float(np.linalg.norm(p2 - p1))


def _put_base(env, xy):
    sim = env.sim
    model, data = sim.model._model, sim.data._data
    sid = env._sense_ids()["base_site"]
    joints = [sim.model.joint_name2id(f"mobilebase0_joint_mobile_{a}") for a in ("forward", "side")]
    for _ in range(3):
        delta = np.asarray(xy, float) - np.array(data.site_xpos[sid][:2])
        A = np.array([data.xaxis[j][:2] for j in joints]).T
        for j, v in zip(joints, np.linalg.solve(A, delta)):
            data.qpos[model.jnt_qposadr[j]] += v
        sim.forward()


def _hold_log(env, card, steps):
    log = []
    for _ in range(steps):
        _, _, _, info = env.step(_action(env, 1.0))
        c = env._sense_flow()["cards"][card]
        log.append(dict(pads=sorted(c["pads"]), lift=round(c["lift"], 3), name_card=info["name_card"],
                        room=info["room"]))
    return log


def grip(seed=1):
    from owb.tasks import guest_dessert_world as world
    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(seed=seed, **KW)
    env.reset()
    card = "name_card_1"
    out = {"seed": seed, "card": card, "expected_text": env.name_card_text(card)}
    # in the kitchen: held, never shown
    out["finger_gap_open_m"] = round(_close_on_card(env, card), 4)
    log = _hold_log(env, card, 20)
    out["kitchen"] = {"held_steps": sum(len(r["pads"]) == 2 and r["lift"] >= 0.02 for r in log),
                      "text_steps": sum(r["name_card"] is not None for r in log), "last": log[-1]}
    # in the living room: a new pickup is shown for 5 s (100 control steps), then cleared
    _put_base(env, world.to_world(env.living_room_door(), 1.2, 0.0))
    out["living_room_gap_open_m"] = round(_close_on_card(env, card), 4)
    log = _hold_log(env, card, 110)
    out["living_room"] = {"held_steps": sum(len(r["pads"]) == 2 and r["lift"] >= 0.02 for r in log),
                          "text_steps": sum(r["name_card"] == out["expected_text"] for r in log),
                          "first_text_step": next((k for k, r in enumerate(log) if r["name_card"]), None),
                          "last": log[-1]}
    out["card_pickups"] = env.log["card_pickups"]
    out["card_reads"] = env.log["card_reads"]
    print(json.dumps(out))


if __name__ == "__main__":
    mode = sys.argv[1]
    args = [int(a) for a in sys.argv[2:]]
    if mode == "timing":
        timing(*args)
    elif mode == "grip":
        grip(*args)
    else:
        raise SystemExit(__doc__)
