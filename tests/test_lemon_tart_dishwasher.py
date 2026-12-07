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
    # at reset (fixed kitchen) the bowl stands at the back left of the rack and the tart pan
    # leans at its right: no room for the saucepan with either of them there; with the tart
    # pan left out of account, the spot found keeps clear of the bowl, if there is one
    assert chef.rack_spot("saucepan", R=np.diag([-1.0, -1.0, 1.0])) is None
    foot = chef.footprint("saucepan", np.diag([-1.0, -1.0, 1.0]))
    xy = chef.rack_spot("saucepan", R=np.diag([-1.0, -1.0, 1.0]), skip=("tart_pan",))
    if xy is not None:
        bowl = chef.object_points("bowl")[:, :2]
        for dx, dy, r in foot:
            assert np.min(np.hypot(bowl[:, 0] - xy[0] - dx, bowl[:, 1] - xy[1] - dy)) >= r
    xy = chef.rack_spot("saucepan", R=np.diag([-1.0, -1.0, 1.0]), skip=("tart_pan", "bowl"))
    assert xy is not None
    for k, (dx, dy, r) in enumerate(foot):
        # the cup stands RACK_POT_INSET behind the front wall; only the handle (higher up than
        # the walls) may reach out over the back wall
        assert rb["front"] + chef.RACK_POT_INSET <= xy[1] + dy - r + 1e-9
        assert xy[1] + dy + r <= rb["back"] + (chef.RACK_POT_HANDLE_OVER if k else 0.0) + 1e-9
    # held by a side wall instead, the cup may stand out over the front wall
    xy2 = chef.rack_spot("saucepan", R=np.diag([-1.0, -1.0, 1.0]), skip=("tart_pan",), overhang=True)
    assert xy2 is not None and rb["front"] - chef.RACK_POT_OVERHANG <= xy2[1] + foot[0][1] - foot[0][2] + 1e-9
    # the cup's radius comes from the mesh, on the side away from the handle
    cup = chef.pan_cup()
    assert 0.06 < cup["radius"] < 0.11
    # the tub's roof over the rack, and the open door's top edge, read from the fixture
    roof, roof_y = chef.tub_ceiling()
    assert rb["wall_top"] < roof < 0.85 and roof_y < rb["back"] + 0.2
    # going in, the saucepan's bottom clears the wall top and its handle the roof
    pts = chef.object_points("saucepan") - chef.d.obj_pos("saucepan")
    z = chef.rack_pot_z()
    assert z + pts[:, 2].min() > rb["wall_top"] and z + pts[:, 2].max() < roof
    # a whisk set aside keeps clear of where the hand comes down for the bowl
    zone = chef.grip_zone("bowl")
    assert len(zone) == 1
    gx, gy, gr = zone[0]
    xyw = chef.rack_spot("whisk", skip=("tart_pan",), keep=zone)
    if xyw is not None:
        for dx, dy, r in chef.footprint("whisk"):
            assert np.hypot(xyw[0] + dx - gx, xyw[1] + dy - gy) >= r + gr - 1e-6


def test_rack_held_in_by_the_shut_door():
    pytest.importorskip("robocasa")
    import mujoco
    from owb.scripts.lemon_tart_full import FullChef
    from owb.scripts.lemon_tart_reference import Driver
    from owb.tasks.lemon_tart_env import LemonTart

    env = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=1,
                    flow="full", horizon=1000, renderer="mujoco")
    env.reset()
    chef = FullChef(Driver(env, None, verbose=False))
    m = env.sim.model
    mm, dd = m._model, env.sim.data._data
    door, rack = m.get_joint_qpos_addr(chef.DW_DOOR), m.get_joint_qpos_addr(chef.DW_RACK)

    def at(th, r):
        dd.qpos[door], dd.qpos[rack] = th, r
        mujoco.mj_forward(mm, dd)
        return chef.rack_held_in()

    # door shut: the rack all the way in, or out only as far as the door holds it
    assert at(0.0, 0.0) and at(0.0, 0.05)
    # out further than the shut door reaches, or the door open: not held in
    assert not at(0.0, 0.15)
    assert not at(0.3, 0.0)
