"""Guest dessert: does a shut room door show anything of the room behind it?

Renders each room door from the kitchen side at the robot's camera height
(robot0_agentview_left: 1.75 m, fovy 60, 256 x 256) with a free camera 1 m and
2 m from the doorway, aimed at the hinge jamb, the middle and the free jamb,
for two seeds whose door draws put a different room behind every door (by
default seeds 0 and 2). With every door shut the two seeds' images must be
the same: any pixel that differs is the room behind showing through. The same
is reported for a door ajar at a few small angles, below and at DOOR_PEEK.

    MUJOCO_GL=egl PYTHONPATH=. python owb/scripts/guest_dessert_door_view_check.py [--seeds 0 2] [--out DIR]

Prints one JSON line per view: the number of pixels that differ by more than
30 (sum over RGB) between the two seeds, the columns they fall in, and how
many of them are seen through the doorway (depth beyond the wall's room-side
face in either seed; the rest are kitchen-side differences between the
seeds, not the room). The summary is the worst through-the-doorway count over
the shut doors, which should be 0.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from owb.tasks import guest_dessert_world as world

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")
SIZE = 256
FOVY = 60.0
CAM_Z = 1.75
DIFF = 30
# lookat: the doorway's centre on the wall's mid-plane; azimuth: looking into the room
VIEWS = {
    "door_left": ((-0.12, -1.9), 180.0),
    "door_front": ((2.75, -3.12), -90.0),
    "door_right": ((5.62, -1.9), 0.0),
}
LATERAL = {"hinge": -0.55, "middle": 0.0, "free": 0.55}  # along the wall, from the doorway's centre
ANGLES = (0.0, 0.02, 0.05)
ROBOT_PREFIXES = ("robot0", "mobilebase0", "gripper0", "left_eef", "right_eef", "base0", "fixed_mount0")


def render_all(seed: int) -> tuple[dict, dict]:
    import mujoco

    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(seed=seed, **KW)
    env.reset()
    model, data = env.sim.model._model, env.sim.data._data
    model.vis.global_.fovy = FOVY
    # the robot's start pose and the free objects' homes differ by seed: hide them, so that
    # only the rooms can differ (the furniture is static, so it stays)
    free_roots = {int(model.body_rootid[model.jnt_bodyid[j]]) for j in range(model.njnt)
                  if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if name.startswith(ROBOT_PREFIXES) or int(model.body_rootid[b]) in free_roots:
            model.geom_rgba[model.geom_bodyid == b, 3] = 0.0
    renderer = mujoco.Renderer(model, SIZE, SIZE)
    images = {}
    for door, ((lx, ly), az) in VIEWS.items():
        g = world.door_geometry(door)
        for angle in ANGLES:
            world.shut_doors(env)
            world.set_door(env, door, g["into_room"] * angle)
            for dist in (1.0, 2.0):
                for where, lat in LATERAL.items():
                    look = np.array([lx + lat, ly, CAM_Z]) if door == "door_front" else np.array([lx, ly + lat, CAM_Z])
                    cam = mujoco.MjvCamera()
                    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    cam.lookat[:] = look
                    cam.distance = dist
                    cam.azimuth = az
                    cam.elevation = -5.0
                    renderer.update_scene(data, cam)
                    rgb = renderer.render().copy()
                    renderer.enable_depth_rendering()
                    renderer.update_scene(data, cam)
                    depth = renderer.render().copy()
                    renderer.disable_depth_rendering()
                    images[(door, angle, dist, where)] = (rgb, depth)
    rooms = dict(env.room_by_door)
    renderer.close()
    env.close()
    return images, rooms


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, nargs=2, default=[0, 2])
    parser.add_argument("--out", default=None, help="save the image pairs here (PNG)")
    args = parser.parse_args()
    a, rooms_a = render_all(args.seeds[0])
    b, rooms_b = render_all(args.seeds[1])
    same = [d for d in world.DOORS if rooms_a[d] == rooms_b[d]]
    print(json.dumps({"seeds": args.seeds, "rooms": [rooms_a, rooms_b], "same_room_doors": same}))
    worst_shut = 0
    for key in a:
        (rgb_a, depth_a), (rgb_b, depth_b) = a[key], b[key]
        diff = np.abs(rgb_a.astype(int) - rgb_b.astype(int)).sum(axis=2) > DIFF
        cols = np.flatnonzero(diff.any(axis=0))
        door, angle, dist, where = key
        # beyond the wall's room-side face (0.12 m past the mid-plane the camera is aimed at;
        # 0.15 leaves room for the 5 degree tilt)
        through = diff & ((depth_a > dist + 0.15) | (depth_b > dist + 0.15))
        n, n_through = int(diff.sum()), int(through.sum())
        if angle == 0.0 and door not in same:
            worst_shut = max(worst_shut, n_through)
        print(json.dumps({"door": door, "angle": angle, "dist": dist, "aim": where, "pixels": n,
                          "through_doorway": n_through,
                          "cols": [int(cols.min()), int(cols.max())] if len(cols) else None}))
        if args.out:
            from PIL import Image

            Image.fromarray(np.concatenate([rgb_a, rgb_b], axis=1)).save(
                f"{args.out}/{door}_a{angle}_d{dist}_{where}.png")
    print(json.dumps({"worst_shut_door_pixels_through_doorway": worst_shut}))


if __name__ == "__main__":
    main()
