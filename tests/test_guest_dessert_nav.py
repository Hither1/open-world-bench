"""Guest dessert, phase 5 nav (owb/scripts/guest_dessert_nav.py): the base planner, visibility
across rooms, refusals and neutral feedback, plus one short pass in the simulator.

The long isolated-skill checks (every door both ways, empty and carrying, the four cards, the
four seats) run from the script: `guest_dessert_nav.py check --seed S`. The scene tests here share
one GuestDessert (seed 1). All but the first group are skipped without robocasa.
"""
import math

import numpy as np
import pytest

from owb.scripts import guest_dessert_nav as nav


# ---------------------------------------------------------------- no simulator
def test_yaw_bins_round_trip():
    for k in range(nav.NAV_YAWS):
        assert nav.yaw_bin(nav.bin_yaw(k)) == k
    assert nav.yaw_bin(math.pi) == nav.yaw_bin(-math.pi) == nav.NAV_YAWS // 2
    assert abs(nav._wrap(3 * math.pi) - math.pi) < 1e-9 or abs(nav._wrap(3 * math.pi) + math.pi) < 1e-9


def test_pivot_round_trip():
    for yaw in (0.0, 1.0, -2.5, math.pi):
        xy = np.array([3.0, -1.2])
        p = nav.NavMap.pivot(xy, yaw)
        assert abs(np.linalg.norm(xy - p) - nav.BASE_PIVOT) < 1e-9
        assert np.allclose(nav.NavMap.centre(p, yaw), xy)


def test_kernel_covers_footprint_at_any_yaw():
    foot = nav.FOOT["base"]
    area = (foot[1] - foot[0]) * (foot[3] - foot[2])
    for k in range(nav.NAV_YAWS):
        K = nav.kernels("base")[k]
        cells = K.sum() * nav.NAV_GRID ** 2
        assert cells >= area  # grown by the margin, never smaller than the footprint
        assert cells < 2.0 * area
    # the carry footprint reaches further forward than the empty one, only up high
    assert nav.FOOT["high_carry"][1] > nav.FOOT["high"][1]
    assert nav.FOOT["mid"][1] < nav.FOOT["base"][1]


# ---------------------------------------------------------------- the scene
@pytest.fixture(scope="module")
def sk():
    pytest.importorskip("robocasa")
    env = nav.make_env(1)
    return nav.nav_skills_class()(env)


@pytest.fixture
def fresh(sk):
    """A reset scene (the reset rebuilds the simulator, so new skills on it)."""
    sk.env.reset()
    return nav.nav_skills_class()(sk.env)


def _tid(sk, cls, name):
    return sk.targets.ids[(cls, name)]


def test_coffee_machine_dropped_from_footprints(sk):
    from owb.tasks import guest_dessert_world as world

    names = list(sk.chef.appliance_footprints())
    assert names, "no appliance footprints at all"
    assert not [n for n in names if n.startswith(world.REMOVED_APPLIANCES)]


def test_plans_to_every_door_stance_and_not_through_a_shut_door(fresh):
    from owb.tasks import guest_dessert_world as world

    sk = fresh
    chef, d, env = sk.chef, sk.driver, sk.env
    world.shut_doors(env)
    m = chef.nav_map()
    pb, yaw = d.base_pos()[:2], d.base_yaw()
    for door in world.DOORS:
        xy, y = chef.nav_door_pose(door, -nav.PASS_START_U, 1)
        segs = m.plan(pb, yaw, xy, y)
        assert segs is not None, door
        assert segs[-1][0] == "move" and np.allclose(segs[-1][1], xy)
        # every waypoint is free at its yaw
        for s in segs:
            if s[0] == "move":
                assert m.free_at(s[1], s[2]) or s is segs[0], (door, s)
        # the room side is out of reach while the door is shut
        xy, y = chef.nav_door_pose(door, nav.PASS_END_U[1], 1)
        assert m.plan(pb, yaw, xy, y) is None, door


def test_plans_to_every_seat_with_the_door_open(fresh):
    from owb.tasks import guest_dessert_world as world

    sk = fresh
    chef, d, env = sk.chef, sk.driver, sk.env
    door = env.living_room_door()
    world.set_door(env, door, world.door_geometry(door)["into_room"] * 1.55)
    try:
        m = chef.nav_map()
        for seat in chef.nav_seats():
            xy, y = chef.table_stance(seat)
            assert m.free_at(xy, y), seat
            assert m.plan(d.base_pos()[:2], d.base_yaw(), xy, y) is not None, seat
        # holding a pan the stance is still free (the carry footprint passes over the table top)
        mc = nav.NavMap(env, carrying=True)
        for seat in chef.nav_seats():
            assert mc.free_at(*chef.table_stance(seat)), seat
    finally:
        world.set_door(env, door, 0.0)


def test_rooms_hide_targets_behind_shut_doors(fresh):
    from owb.tasks import guest_dessert_world as world

    sk = fresh
    env = sk.env
    world.shut_doors(env)
    t = sk.targets
    for seat in ("seat_0", "seat_3"):
        assert not t.visible(("seat", seat))
    assert not t.visible(("item", "name_card_0"))
    assert t.visible(("door", env.living_room_door()))
    # a goto to a seat out of view is refused with nothing said about where it is
    said = sk.run(dict(skill="goto", target=_tid(sk, "seat", "seat_0"), destination=0, direction="none"))
    assert sk.last_error and sk.last_error.startswith("refused")
    assert said == ["goto: not in view from here"]
    said = sk.run(dict(skill="read", target=_tid(sk, "item", "name_card_1"), destination=0, direction="none"))
    assert sk.last_error and sk.last_error.startswith("refused")
    assert "living" not in " ".join(said) and "seat" not in " ".join(said)


def test_kinds_are_generic(sk):
    t = sk.targets
    assert t.kind(("door", "door_left")) == t.kind(("door", "door_right")) == "door"
    assert t.kind(("item", "name_card_2")) == "name card"
    assert t.kind(("item", "tart_pan_3")) == "tart pan"
    assert t.kind(("seat", "seat_1")).startswith("placemat (")


def test_hand_full_refuses_other_skills(fresh):
    sk = fresh
    sk.chef._nav_held = "tart_pan"
    sk.chef.nav_holding = lambda: "tart_pan"
    said = sk.run(dict(skill="open", target=_tid(sk, "item", "tart_pan"), destination=0, direction="none"))
    assert said == ["open: the hand is full"]
    assert sk.last_error.startswith("refused")


def test_pass_a_wrong_door_shows_only_its_room(fresh):
    """Physics: the base pushes a shut door that is not the living room's open and ends in that
    room; the feedback names the room it is in and nothing else."""
    from owb.tasks import guest_dessert_world as world

    sk = fresh
    env = sk.env
    world.shut_doors(env)
    door = "door_front" if env.living_room_door() != "door_front" else "door_right"
    said = sk.run(dict(skill="pass", target=_tid(sk, "door", door), destination=0, direction="none"))
    assert sk.last_error is None, sk.last_error
    assert env.base_room == env.room_by_door[door] != "living room"
    assert said == [f"pass: done; now in the {env.base_room}"]
    assert abs(env.door_angles()[door]) > world.DOOR_OPENED


def test_composes_with_the_kitchen_skills(fresh):
    """`class GuestSkillsFull(GuestNavSkills, GuestSkills)`: the chef is GuestNav over GuestChef, the
    targets list doors and seats, and the room rule refuses a seat behind a shut door."""
    gs = pytest.importorskip("owb.bench.baselines.guest_dessert_skills")
    full = pytest.importorskip("owb.scripts.guest_dessert_full")
    env = fresh.env
    sk = type("GuestSkillsFull", (nav.GuestNavSkills, gs.GuestSkills), {})(env)
    assert isinstance(sk.chef, nav.GuestNav) and isinstance(sk.chef, full.GuestChef)
    assert isinstance(sk.targets, nav.NavTargetsMixin)
    for door in ("door_left", "door_front", "door_right"):
        assert ("door", door) in sk.targets.ids
    said = sk.run(dict(skill="goto", target=_tid(sk, "seat", "seat_2"), destination=0, direction="none"))
    assert said == ["goto: not in view from here"]
