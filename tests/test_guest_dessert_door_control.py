"""The door_control matched control (spec, "Matched controls"): a plaque beside each door on the
kitchen side names the room behind it; it is drawn, and its text is given when the base is
within 1 m. With the control off nothing of it is in the model."""
import numpy as np
import pytest
from PIL import Image

from owb.tasks import guest_dessert_world as world


def test_plaques_sit_on_the_kitchen_face_beside_the_free_jamb():
    x0, x1, y0, y1 = world.KITCHEN_RECT
    for door in world.DOORS:
        c, half, yaw = world.plaque_pose(door)
        d = world.DOORWAYS[door]
        # on the kitchen side, within a centimetre of the wall's kitchen face
        assert x0 <= c[0] <= x1 and y0 <= c[1] <= y1
        face = {"left": c[0] - x0, "right": x1 - c[0], "front": c[1] - y0}[d["wall"]]
        assert 0 < face < 0.01
        # beside the opening, past the free jamb, not over it
        along = c[1] if d["along"] == "y" else c[0]
        assert along - half[0] > d["hi"] + 0.1
        assert 1.2 < c[2] < 1.7
        # the box's +y face points into the kitchen
        normal = np.array([-np.sin(yaw), np.cos(yaw)])
        centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
        assert normal @ (centre - c[:2]) > 0


def test_plaque_text_within_one_metre():
    rooms = {"door_left": "storeroom", "door_front": "living room", "door_right": "bedroom"}
    for door, room in rooms.items():
        c = world.plaque_pose(door)[0]
        inward = centre_dir(c)
        assert world.plaque_near(c[:2] + 0.9 * inward, rooms) == f"a plaque beside the door reads: {room}"
        assert world.plaque_near(c[:2] + 1.1 * inward, rooms) is None
    assert world.plaque_near((2.75, -0.8), rooms) is None  # the middle of the kitchen


def centre_dir(c):
    x0, x1, y0, y1 = world.KITCHEN_RECT
    v = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)]) - c[:2]
    return v / np.linalg.norm(v)


def test_textures_are_committed_and_square():
    for room in world.ROOMS:
        img = Image.open(world.plaque_file(room))
        assert img.size[0] == img.size[1] == world.PLAQUE_PX[0]
        assert np.array_equal(np.array(img.convert("RGB")), np.array(world.plaque_image(room)))  # made by it


def _upright(room):
    """The plaque as a reader should see it: the drawing before it was turned for the texture."""
    w, h = world.PLAQUE_PX
    return world.plaque_image(room).transpose(Image.ROTATE_180).resize((w, h), Image.LANCZOS)


def _centre(img, frac=0.8, size=(160, 60)):
    """The middle `frac` of an image, grey, at `size`, zero-mean and unit-norm."""
    w, h = img.size
    box = (int(w * (1 - frac) / 2), int(h * (1 - frac) / 2), int(w * (1 + frac) / 2), int(h * (1 + frac) / 2))
    a = np.asarray(img.crop(box).convert("L").resize(size, Image.LANCZOS), float)
    a = a - a.mean()
    return a / np.linalg.norm(a)


def test_every_plaque_reads_the_right_way_round(envs):
    """Each plaque rendered face-on from 0.6 m in the kitchen matches its name as written better than
    the name upside down or mirrored (the front plaque used to be drawn upside down)."""
    import mujoco

    _, on = envs
    m, d = on.sim.model._model, on.sim.data._data
    renderer = mujoco.Renderer(m, 480, 640)
    try:
        for door in world.DOORS:
            c, half, yaw = world.plaque_pose(door)
            normal = np.array([-np.sin(yaw), np.cos(yaw)])  # into the kitchen
            cam = mujoco.MjvCamera()
            cam.type, cam.lookat[:], cam.distance = mujoco.mjtCamera.mjCAMERA_FREE, c, 0.6
            cam.azimuth, cam.elevation = float(np.degrees(np.arctan2(-normal[1], -normal[0]))), 0.0
            renderer.update_scene(d, camera=cam)
            shot = Image.fromarray(renderer.render())
            # the plaque's image extent at 0.6 m (fovy 45 deg): about 309 x 116 px around the centre
            px = 480 / (2 * 0.6 * np.tan(np.radians(m.vis.global_.fovy / 2)))
            pw, ph = 2 * half[0] * px, 2 * half[2] * px
            plaque = shot.crop((int(320 - pw / 2), int(240 - ph / 2), int(320 + pw / 2), int(240 + ph / 2)))
            got = _centre(plaque)
            ref = _upright(on.room_by_door[door])
            score = {name: float((got * _centre(img)).sum()) for name, img in (
                ("upright", ref), ("upside_down", ref.transpose(Image.FLIP_TOP_BOTTOM)),
                ("mirrored", ref.transpose(Image.FLIP_LEFT_RIGHT)))}
            # capitals are nearly symmetric top to bottom, so upside down still scores about 0.85
            assert score["upright"] > 0.8 and score["upright"] > max(score["upside_down"], score["mirrored"]) + 0.05, (
                door, score)
    finally:
        renderer.close()


@pytest.fixture(scope="module")
def envs():
    pytest.importorskip("robocasa")
    from owb.tasks.guest_dessert_env import GuestDessert
    from owb.scripts.lemon_tart_skill_oracle import digest

    def build(flag):
        env = GuestDessert(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=1,
                           horizon=1000, renderer="mujoco", door_control=flag)
        env.reset()
        env._reset_digest = digest(env)
        return env

    off, on = build(False), build(True)
    yield off, on
    off.close()
    on.close()


def _plaque_geoms(env):
    m = env.sim.model
    return [m.geom_id2name(i) for i in range(m.ngeom) if (m.geom_id2name(i) or "").endswith("_plaque_vis")]


def test_off_has_nothing_of_it(envs):
    off, _ = envs
    assert not off.door_control and _plaque_geoms(off) == []
    assert not any("plaque" in (off.sim.model._model.texture(i).name or "") for i in range(off.sim.model._model.ntex))
    assert off.read_plaque() is None
    _, _, _, info = off.step(np.zeros(off.action_dim))
    assert "door_plaque" not in info
    assert off.evaluator_meta()["guest_dessert_controls"]["door_control"] is False


def test_on_adds_three_drawn_plaques_and_the_text(envs):
    off, on = envs
    names = _plaque_geoms(on)
    assert sorted(names) == sorted(f"{d}_plaque_vis" for d in world.DOORS)
    m = on.sim.model._model
    for n in names:
        g = m.geom(n)
        assert g.contype[0] == 0 and g.conaffinity[0] == 0 and g.group[0] == 1 and g.bodyid[0] == 0
    # drawn only: the same bodies and joints, and the same reset state as with the control off
    assert (m.nbody, m.njnt, m.nq) == (off.sim.model._model.nbody, off.sim.model._model.njnt,
                                       off.sim.model._model.nq)
    # the same reset state as with the control off (the first reset of each, before any step)
    assert on._reset_digest == off._reset_digest
    _, _, _, info = on.step(np.zeros(on.action_dim))
    assert "door_plaque" in info and on.evaluator_meta()["guest_dessert_controls"]["door_control"] is True
    # text when the base is within 1 m of a plaque, in the kitchen
    door = on.living_room_door()
    c = world.plaque_pose(door)[0]
    on.base_xy = lambda: c[:2] + 0.6 * centre_dir(c)
    assert on.read_plaque() == "a plaque beside the door reads: living room"
    on.base_room = "living room"
    assert on.read_plaque() is None  # from the other side of the wall
    on.base_room = world.KITCHEN
    del on.base_xy
    assert on.read_plaque() is None or on.read_plaque().startswith("a plaque")
