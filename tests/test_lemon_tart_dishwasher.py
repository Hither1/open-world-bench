"""The dishwasher rack's free-spot and hook-lane geometry (no simulation steps)."""
import numpy as np
import pytest


def test_free_spot_prefers_the_preferred_spot():
    from owb.scripts.lemon_tart_full import FullChef
    foot = [(0.0, 0.0, 0.05)]
    bounds = (0.0, 0.40, 0.0, 0.30)
    assert FullChef.free_spot(foot, bounds, np.zeros((0, 2)), (0.10, 0.10)) == (0.10, 0.10)


def test_free_spot_moves_off_an_obstacle_and_stays_inside():
    from owb.scripts.lemon_tart_full import FullChef
    foot = [(0.0, 0.0, 0.05)]
    bounds = (0.0, 0.40, 0.0, 0.30)
    obstacle = np.array([[0.10, 0.10]])
    x, y = FullChef.free_spot(foot, bounds, obstacle, (0.10, 0.10))
    assert np.hypot(x - 0.10, y - 0.10) >= 0.05 + 0.012 - 1e-9
    assert 0.05 - 1e-9 <= x <= 0.35 + 1e-9 and 0.05 - 1e-9 <= y <= 0.25 + 1e-9


def test_free_spot_reports_no_room():
    from owb.scripts.lemon_tart_full import FullChef
    foot = [(0.0, 0.0, 0.05)]
    grid = np.array([[x, y] for x in np.arange(0, 0.21, 0.02) for y in np.arange(0, 0.21, 0.02)])
    assert FullChef.free_spot(foot, (0.0, 0.2, 0.0, 0.2), grid, (0.1, 0.1)) is None


def test_rack_geometry_on_seed_1():
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_full import FullChef
    from owb.scripts.lemon_tart_reference import Driver
    from owb.tasks.lemon_tart_env import LemonTart

    env = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=1,
                    flow="full", horizon=1000, renderer="mujoco")
    env.reset()
    chef = FullChef(Driver(env, None, verbose=False))
    # the seed-1 literals come out unchanged: the propped tart pan is clear of the hook point
    assert chef.dw_shift() == 0.0
    assert chef.rack_lane_x(chef.DW_HOOK_X + chef.dw_shift()) == 2.02
    assert chef.rack_lane_x(chef.DW_PUSH_X + chef.dw_shift(), outside=True) == 2.045
    # an object right where the fingers go moves the hook point along the wall
    rb = chef.rack_box()
    pts = chef.object_points
    blocker = np.array([[2.02, rb["wall_y"] + 0.02, rb["wall_top"] + 0.01]])
    chef.object_points = lambda n: blocker if n == "whisk" else pts(n)
    try:
        assert abs(chef.rack_lane_x(2.02) - 2.02) >= 0.035
    finally:
        chef.object_points = pts
    # things along the whole wall: no hook point; strict says so, otherwise the preferred x
    row = np.array([[x, rb["wall_y"] + 0.02, rb["wall_top"] + 0.01] for x in np.arange(1.6, 2.6, 0.01)])
    chef.object_points = lambda n: row if n == "whisk" else pts(n)
    try:
        assert chef.rack_lane_x(2.02, strict=True) is None
        assert chef.rack_lane_x(2.02) == 2.02
    finally:
        chef.object_points = pts
    # a bag standing on the counter top over the dishwasher is not in the hand's way
    bag = np.array([[2.02, rb["wall_y"] + 0.02, rb["wall_top"] + 0.40]])
    chef.object_points = lambda n: bag if n == "flour" else pts(n)
    try:
        assert chef.rack_lane_x(2.02) == 2.02
        assert chef.rack_lane_x(2.045, outside=True) == 2.045
    finally:
        chef.object_points = pts
    # at reset the bowl stands in the middle of the rack and the tart pan leans at its
    # right: no room for the saucepan, until the tart pan is left out of account
    assert chef.rack_spot("saucepan", R=np.diag([-1.0, -1.0, 1.0])) is None
    xy = chef.rack_spot("saucepan", R=np.diag([-1.0, -1.0, 1.0]), skip=("tart_pan",))
    assert xy is not None
    bowl = chef.object_points("bowl")[:, :2]
    for dx, dy, r in chef.footprint("saucepan", np.diag([-1.0, -1.0, 1.0])):
        assert np.min(np.hypot(bowl[:, 0] - xy[0] - dx, bowl[:, 1] - xy[1] - dy)) >= r
        # (the cup may stand out over the front wall by RACK_POT_OVERHANG)
        assert rb["front"] - chef.RACK_POT_OVERHANG <= xy[1] + dy - r and xy[1] + dy + r <= rb["back"]
