"""Guest dessert, phase 1 (world): layout, doors, rooms, furniture, removed appliances.

The geometry tests need only robocasa's layout file. The simulation tests
build the scene (a few seconds each) and are skipped without robocasa.
"""
import numpy as np
import pytest

from owb.tasks import guest_dessert_world as world

pytest.importorskip("robocasa")


# ---------------------------------------------------------------- streams
def test_stable_hash_is_fixed():
    # sha256-based: the same in every Python process (str hash() is salted)
    assert world.stable_hash(world.DOORS_STREAM) == world.stable_hash("guest_dessert/doors")
    assert world.stable_hash("guest_dessert/doors") != world.stable_hash("guest_dessert/guests")
    assert world.stable_hash("guest_dessert/doors") == 2339537762


def test_doors_stream_is_a_permutation_and_deterministic():
    for seed in range(50):
        doors = world.draw_doors(seed)
        assert tuple(doors) == world.DOORS
        assert sorted(doors.values()) == sorted(world.ROOMS)
        assert doors == world.draw_doors(seed)


def test_living_room_moves_between_shells_over_seeds():
    where = [next(d for d, r in world.draw_doors(seed).items() if r == "living room") for seed in range(8)]
    assert set(where) == set(world.DOORS)
    counts = {d: sum(1 for s in range(300) if world.draw_doors(s)[d] == "living room") for d in world.DOORS}
    assert all(70 <= c <= 130 for c in counts.values()), counts


# ---------------------------------------------------------------- layout
def _walls(config):
    return {w["name"]: w for w in config["room"]["walls"]}


def test_build_layout_is_fresh_and_keeps_the_kitchen():
    a, b = world.build_layout(), world.build_layout()
    assert a == b and a is not b and a["room"]["walls"] is not b["room"]["walls"]
    # create_fixtures renames entries in place: a fresh copy must not see that
    a["main_group"]["bottom_row"][0]["name"] += "_x"
    assert world.build_layout()["main_group"] == b["main_group"]
    fresh = world.build_layout()
    base = world._layout001()
    for group in base:
        if group != "room":
            assert fresh[group] == base[group]
    assert list(fresh)[-1] == "guest_rooms"
    walls = _walls(fresh)
    for name in world.REPLACED_WALLS:
        assert name not in walls
        for tag in ("a", "b", "top"):
            assert f"{name}_{tag}" in walls
            assert not walls[f"{name}_{tag}"].get("enclosing_wall")
    assert "wall" in walls and "wall_backing" in walls  # the back wall is untouched


def _wall_span(entry):
    """Actual (along-wall lo, hi, z lo, z hi) of a layout wall entry, as robocasa's Wall builds it."""
    half = entry["size"][0] + 0.04
    hz, z = entry["size"][1], entry["pos"][2]
    if entry.get("backing"):
        hz, z = hz + 0.12, z - 0.12
    along = entry["pos"][1] if entry["wall_side"] in ("left", "right") else entry["pos"][0]
    return along - half, along + half, z - hz, z + hz


@pytest.mark.parametrize("door", world.DOORS)
def test_doorway_opening_is_1_1_by_2_1_m(door):
    walls = _walls(world.build_layout())
    d = world.DOORWAYS[door]
    for prefix in (f"wall_{d['wall']}", f"wall_{d['wall']}_backing"):
        a, b, top = (_wall_span(walls[f"{prefix}_{t}"]) for t in ("a", "b", "top"))
        assert a[1] == pytest.approx(d["lo"]) and b[0] == pytest.approx(d["hi"])
        assert top[0] == pytest.approx(d["lo"]) and top[1] == pytest.approx(d["hi"])
        assert top[2] == pytest.approx(world.OPENING_HEIGHT) and top[3] == pytest.approx(world.WALL_HEIGHT)
        assert a[2] <= 0.0 and a[3] == pytest.approx(world.WALL_HEIGHT)
    assert d["hi"] - d["lo"] == pytest.approx(world.OPENING_WIDTH)


def test_rooms_do_not_overlap_each_other_or_the_kitchen():
    rects = [world.KITCHEN_RECT] + [world.room_rect(d) for d in world.DOORS]
    for i, (a0, a1, b0, b1) in enumerate(rects):
        for c0, c1, d0, d1 in rects[i + 1:]:
            assert a1 <= c0 or c1 <= a0 or b1 <= d0 or d1 <= b0
    for door in world.DOORS:
        x0, x1, y0, y1 = world.room_rect(door)
        assert sorted((x1 - x0, y1 - y0)) == pytest.approx(sorted((world.ROOM_WIDTH, world.ROOM_DEPTH)))


def test_room_at():
    doors = {"door_left": "living room", "door_front": "bedroom", "door_right": "storeroom"}
    assert world.room_at((2.0, -1.0), doors) == "kitchen"
    assert world.room_at((-2.0, -1.9), doors) == "living room"
    assert world.room_at((2.75, -5.0), doors) == "bedroom"
    assert world.room_at((7.5, -1.9), doors) == "storeroom"
    # in the doorway (the wall's thickness) the last answer stands
    assert world.room_at((-0.12, -1.9), doors, last="kitchen") == "kitchen"
    assert world.room_at((-0.12, -1.9), doors, last="living room") == "living room"


def test_door_frames():
    for door in world.DOORS:
        g = world.door_geometry(door)
        # the room frame: u into the room, v = z x u, origin on the room-side face of the wall
        assert np.cross([*g["u"], 0], [*g["v"], 0])[2] == pytest.approx(1.0)
        inside = world.to_world(door, 1.0, 0.0)
        assert world.room_at(inside, {door: "x"}) == "x"
        assert world.room_at(world.to_world(door, -1.0, 0.0), {door: "x"}) == "kitchen"
        assert g["into_room"] in (-1, 1)


def test_seats_are_clockwise_from_the_door_side():
    seats = world.seats()
    assert [s["name"] for s in seats] == ["seat_0", "seat_1", "seat_2", "seat_3"]
    assert [s["colour"] for s in seats] == ["teal", "purple", "grey", "white"]
    t = world.TABLE
    angles = [np.arctan2(s["mat"][1] - t["v"], s["mat"][0] - t["u"]) for s in seats]
    # seat_0 is on the side nearest the doorway (smallest u)
    assert min(range(4), key=lambda k: seats[k]["mat"][0]) == 0
    # clockwise seen from above in a right-handed (u, v, z) frame: the angle falls by 90 degrees each seat
    for a, b in zip(angles, angles[1:]):
        assert np.mod(a - b, 2 * np.pi) == pytest.approx(np.pi / 2)
    for s in seats:
        hu, hv = s["mat_half"]
        assert sorted((2 * hu, 2 * hv)) == pytest.approx(sorted((world.PLACEMAT["along"], world.PLACEMAT["across"])))
        # on the table, its centre 0.15 m in from the edge
        assert t["u"] - 0.5 * t["len_u"] < s["mat"][0] < t["u"] + 0.5 * t["len_u"]
        assert t["v"] - 0.5 * t["len_v"] < s["mat"][1] < t["v"] + 0.5 * t["len_v"]
    assert t["u"] - 0.5 * t["len_u"] == pytest.approx(2.0)  # near edge 2.0 m from the door wall


# ---------------------------------------------------------------- simulation
KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")


@pytest.fixture(scope="module")
def env():
    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(seed=2, **KW)
    env.reset()
    yield env
    env.close()


def _push(env, door, sign, newtons=5.0):
    m, d = env.sim.model, env.sim.data
    bid = m.body_name2id(door)
    R = d.xmat[bid].reshape(3, 3)
    force = -sign * newtons * R[:, 0]  # a positive angle swings the free edge toward body -x
    p = d.xpos[bid] + R @ np.array([0.0, world.HANDLE["along"], world.HANDLE["z"]])
    d.xfrc_applied[bid, :3] = force
    d.xfrc_applied[bid, 3:] = np.cross(p - d.xipos[bid], force)


def test_scene_has_doors_rooms_and_no_coffee_machine(env):
    m = env.sim.model
    assert env.room_by_door == world.draw_doors(2)
    assert env.door_angles() == {d: 0.0 for d in world.DOORS}
    for door in world.DOORS:
        assert m.jnt_stiffness[m.joint_name2id(world.door_joint(door))] == 0.0  # no spring
    for name in ("coffee_machine_main_group", "paper_towel_main_group", "knife_block_main_group"):
        assert env.fixtures[name].pos[2] == pytest.approx(-5.0)
        assert env.sim.data.body_xpos[m.body_name2id(env.fixtures[name].root_body)][2] < -4.0
    # the living-room table is in the shell its door leads to
    table = env.sim.data.body_xpos[m.body_name2id("gd_living_table")][:2]
    assert env.room_of(table) == "living room"
    assert world.room_at(table, env.room_by_door) == "living room"


def test_chairs_do_not_collide_with_the_robot(env):
    m = env.sim.model
    robot = {m.body_id2name(b) for b in range(m.nbody)
             if (m.body_id2name(b) or "").startswith(("robot0_", "mobilebase0_", "gripper0_"))}
    pairs = {frozenset((m.body_id2name(s >> 16), m.body_id2name(s & 0xFFFF))) for s in m.exclude_signature}
    for k in range(4):
        for body in robot:
            assert frozenset((f"gd_chair_{k}", body)) in pairs


def test_doors_stay_shut_without_a_push(env):
    env.reset()
    for _ in range(40):
        env.step(np.zeros(env.action_dim))
    assert max(abs(a) for a in env.door_angles().values()) < 1e-6


@pytest.mark.parametrize("door", world.DOORS)
def test_a_5_newton_push_opens_a_door_to_90_degrees_and_it_stays(env, door):
    env.reset()
    zero = np.zeros(env.action_dim)
    sign = world.door_geometry(door)["into_room"]
    bid = env.sim.model.body_name2id(door)
    for _ in range(80):  # 4 s
        _push(env, door, sign)
        env.step(zero)
    env.sim.data.xfrc_applied[bid] = 0.0
    released = env.door_angles()[door]
    for _ in range(60):
        env.step(zero)
    final = env.door_angles()[door]
    assert sign * final > np.deg2rad(88)
    assert abs(final - released) < np.deg2rad(1.0)
    env.reset()
    assert env.door_angles()[door] == 0.0


def test_door_covers_close_the_slits_and_stay_inside_the_wall():
    """The drawn covers reach 1 mm into both jambs and the lintel, and what is inside stays hidden as the door turns."""
    p, c = world.PANEL, world.DOOR_COVER
    free_jamb = world.OPENING_WIDTH - world.HINGE_OFFSET  # from the axis
    reach = p["width"] + c["free_edge"]
    assert 0.0 < reach - free_jamb <= 0.002
    assert 0.0 < c["barrel_radius"] - world.HINGE_OFFSET <= 0.002
    assert c["barrel_radius"] > 0.5 * p["thickness"]  # covers the panel's corners at the axis
    top = p["bottom"] + p["height"] + c["top"]
    assert 0.0 < top - world.OPENING_HEIGHT <= 0.002
    # while the free edge's corners are past the free jamb's face they are inside the wall's thickness
    half_wall = 0.5 * world.WALL_DEPTH
    for theta in np.linspace(0.0, world.HINGE_RANGE, 400):
        for side in (-1.0, 1.0):
            along = reach * np.cos(theta) - side * 0.5 * p["thickness"] * np.sin(theta)
            across = reach * np.sin(theta) + side * 0.5 * p["thickness"] * np.cos(theta)
            if along > free_jamb:
                assert abs(across) < half_wall, (theta, side)
    # the barrel inside the hinge jamb: within the wall's thickness
    assert np.sqrt(c["barrel_radius"] ** 2 - world.HINGE_OFFSET ** 2) < half_wall
