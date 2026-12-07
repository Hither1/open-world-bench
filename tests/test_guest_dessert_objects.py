"""Guest dessert, phase 2 (objects): counts, guests, homes, assets, the scene at
reset, 200 zero-action steps, grain sleep, and the posed placement checks.

The first group needs no simulator. The scene tests build GuestDessert (about
20 s each fixture); the posed checks run owb/scripts/guest_dessert_posed.py
(about 4 min). All are skipped without robocasa.
"""
import re

import numpy as np
import pytest

pytest.importorskip("robocasa")

from owb.tasks import guest_dessert_prep as gprep  # noqa: E402
from owb.tasks import lemon_tart_flow as flow  # noqa: E402
from owb.tasks import lemon_tart_prep as prep  # noqa: E402

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")
DRAWERS = ("d0", "d1", "d2", "d3")
CABINETS = ("c0", "c1", "c2", "c3", "c4", "c5")


# ---------------------------------------------------------------- counts and names
def test_names_and_counts():
    assert gprep.BUTTERS[0] == "butter" and gprep.LEMONS[0] == "lemon" and gprep.TART_PANS[0] == "tart_pan"
    assert len(gprep.FRUIT) == 33 and len(gprep.CUT_PIECES) == 16
    assert len(set(gprep.FRUIT + gprep.BUTTERS)) == 37
    assert {gprep.kind_of(n) for n in gprep.CUT_PIECES} == {"butter", "lemon", "strawberry"}
    assert {gprep.kind_of(n) for n in gprep.BLUEBERRIES} == {"blueberry"}
    assert len(gprep.EXTRA_OBJECTS) == 10


def test_stock_covers_every_order():
    assert len(gprep.COMPOSITIONS) == 15 and len(set(gprep.COMPOSITIONS)) == 15
    for counts in gprep.COMPOSITIONS:
        need = gprep.needed(dict(zip(gprep.KINDS, counts)))
        assert all(need[k] <= gprep.STOCK[k] for k in gprep.KINDS), (counts, need)
    # the most ever needed, plus one
    worst = {k: gprep.needed({k: gprep.N_TARTS})[k] for k in gprep.KINDS}
    assert worst == {"lemon": 2, "strawberry": 8, "blueberry": 20}
    assert all(gprep.STOCK[k] == worst[k] + 1 for k in gprep.KINDS)
    assert gprep.needed({"lemon": 3}) == {"lemon": 2, "strawberry": 0, "blueberry": 0}


def test_guests_stream():
    seen = set()
    for seed in range(600):
        guests = gprep.draw_guests(seed)
        assert guests == gprep.draw_guests(seed)
        assert list(guests) == [f"seat_{k}" for k in range(4)]
        names = [g["name"] for g in guests.values()]
        assert len(set(names)) == 4 and set(names) <= set(gprep.GUEST_NAMES)
        counts = gprep.order_counts(guests)
        seen.add(tuple(counts[k] for k in gprep.KINDS))
        text = gprep.name_card_text(guests["seat_0"])
        assert text == f"{guests['seat_0']['name']}: {guests['seat_0']['kind']} tart"
    assert seen == set(gprep.COMPOSITIONS)
    # its own stream: not the doors' draw
    from owb.tasks import guest_dessert_world as world

    assert world.stable_hash(gprep.GUESTS_STREAM) != world.stable_hash(world.DOORS_STREAM)


def test_assign_homes_keeps_the_lemon_tart_draw():
    kept = redrawn = 0
    for seed in range(300):
        ours = gprep.assign_homes(DRAWERS, CABINETS, np.random.default_rng(seed))
        theirs = flow.assign_homes(DRAWERS, CABINETS, np.random.default_rng(seed))
        assert ours["saucepan"] in DRAWERS
        assert ours["tart_pan"] == ours["saucepan"]
        assert ours == gprep.assign_homes(DRAWERS, CABINETS, np.random.default_rng(seed))
        stored = [ours[n] for n in ("flour", "sugar", flow.CARD, "knife") + tuple(
            n for n in flow.HAND_TOOLS if ours[n] != flow.DISHWASHER)]
        assert len(set(stored)) == len(stored) == 6
        if theirs["saucepan"] in DRAWERS:
            assert ours == dict(theirs, tart_pan=theirs["saucepan"])
            kept += 1
        else:
            redrawn += 1
    assert kept and redrawn


def test_grain_containers_hold_the_doses():
    per_layer = gprep.GRAIN_GRID[0] * gprep.GRAIN_GRID[1]
    for name, spec in gprep.GRAINS.items():
        assert gprep.DOSES[name] * gprep.DOSE <= spec["count"], name
        layers = -(-spec["count"] // per_layer)
        top = prep.WALL + 0.001 + (layers - 1) * prep.GRAIN_PITCH + 2 * prep.GRAIN_RADIUS
        assert top < spec["height"] - prep.WALL, (name, top)
        # the grid fits inside the walls
        span = (gprep.GRAIN_GRID[0] - 1) * prep.GRAIN_PITCH + 2 * prep.GRAIN_RADIUS
        assert span < spec["width"] - 2 * prep.WALL
        assert spec["width"] <= 0.060  # the gripper still closes round it
    assert gprep.DOSE_MIN < gprep.DOSE


# ---------------------------------------------------------------- assets
def test_generated_assets_are_current(tmp_path, monkeypatch):
    committed = gprep.ASSETS
    monkeypatch.setattr(gprep, "ASSETS", tmp_path)
    gprep.build_assets()
    built = sorted(p.name for p in tmp_path.iterdir())
    assert built == sorted(p.name for p in committed.iterdir() if p.suffix in (".xml", ".obj"))
    for name in built:
        assert (tmp_path / name).read_text() == (committed / name).read_text(), name


def _obj_vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in path.read_text().splitlines()
                     if line.startswith("v ")])


def test_strawberry_half_meshes():
    a, b, c = gprep.STRAWBERRY
    for tag, sign in (("a", -1.0), ("b", 1.0)):
        for suffix in ("", "_col"):
            v = _obj_vertices(gprep.ASSETS / f"strawberry_half_{tag}{suffix}.obj")
            assert np.allclose(v[:, 0].min(), -a, atol=1e-3) and np.allclose(v[:, 0].max(), a, atol=1e-3)
            assert np.allclose(v[:, 2].min(), -c, atol=1e-3) and np.allclose(v[:, 2].max(), c, atol=1e-3)
            assert np.all(sign * v[:, 1] >= -1e-9) and np.isclose(np.abs(v[:, 1]).max(), b, atol=1e-6)


def test_tart_pan_model_size():
    text = (gprep.ASSETS / gprep.TART_PAN_MJCF).read_text()
    assert len(re.findall(r"<geom", text)) >= gprep.TART_PAN_FLUTES
    assert 2 * gprep.TART_PAN_RADIUS == pytest.approx(0.095)


# ---------------------------------------------------------------- the scene at reset
@pytest.fixture(scope="module")
def env():
    from owb.tasks.guest_dessert_env import GuestDessert

    env = GuestDessert(seed=0, **KW)
    env.reset()
    yield env
    env.close()


def test_objects_in_the_model(env):
    kit = env.prep
    assert isinstance(kit, gprep.GuestPrepKit)
    for name in gprep.EXTRA_OBJECTS + gprep.TART_PANS + gprep.SAUCEPANS + ("flour", "sugar", "egg", "butter"):
        assert name in env.objects, name
    ids = kit.ids()
    assert set(ids["a"]) >= set(gprep.CUT_PIECES) and set(ids["b"]) == set(gprep.CUT_PIECES)
    assert set(ids["blue"]) == set(gprep.BLUEBERRIES)
    assert {n: len(p) for n, p in kit.grain_positions().items()} == {n: s["count"] for n, s in gprep.GRAINS.items()}
    assert int(env.sim.model._model.ngravcomp) >= 1  # grain sleep needs gravity compensation compiled in
    for name in ("saucepan", "saucepan_3"):
        assert np.allclose(env.objects[name].size, env.objects["saucepan_1"].size)
    assert env.objects["saucepan"].size[2] < 0.06


def test_homes_at_reset(env):
    import robocasa.utils.object_utils as OU

    assert env.homes["tart_pan"] == env.homes["saucepan"]
    drawer = next(d for d in env.drawers if d.name == env.homes["saucepan"])
    for name in gprep.TART_PANS + gprep.SAUCEPANS:
        assert OU.obj_inside_of(env, name, drawer, partial_check=True), name
    for name in ("butter", "lemon", "egg") + gprep.BUTTERS[1:]:
        if name in env.objects:
            assert OU.obj_inside_of(env, name, env.fridge, partial_check=True), name
    fridge = np.asarray(env.fridge.pos)[:2]
    reach = 0.5 * float(max(env.fridge.size[:2]))
    for name, pos in env.prep.piece_positions().items():
        assert np.linalg.norm(pos[:2] - fridge) < reach, name
    # one card per seat, in the living room, text from the guests stream
    for k, card in enumerate(gprep.NAME_CARDS):
        xy = env.sim.data.body_xpos[env.obj_body_id[card]][:2]
        assert env.room_of(xy) == "living room", card
        assert env.name_card_text(card) == gprep.name_card_text(env.guests[f"seat_{k}"])
    assert env.evaluator_meta()["guest_dessert_guests"] == env.guests
    assert all(not env.prep.cut[n] for n in gprep.CUT_PIECES)


# ---------------------------------------------------------------- 200 zero-action steps
GUEST_TRACKED = (gprep.BUTTERS + gprep.FRUIT + gprep.TART_PANS + gprep.SAUCEPANS + gprep.NAME_CARDS
                 + ("egg", "flour", "sugar", "knife", "recipe_card"))


@pytest.fixture(scope="module")
def settled(env):
    from owb.scripts import guest_dessert_objects_check as check

    before = check.snapshot(env)
    kept0 = check.grains_kept(env)
    zero = np.zeros(env.action_dim)
    for _ in range(200):
        env.step(zero)
    return before, check.snapshot(env), kept0, check.grains_kept(env)


def test_zero_actions_leave_everything_in_place(env, settled):
    # the bowl and whisk are the lemon tart's own (one of them on the dishwasher
    # rack, where they slide as much in LemonTart): not checked here
    (p0, u0, _, _), (p1, u1, _, s1), kept0, kept1 = settled
    for name in GUEST_TRACKED:
        assert np.linalg.norm(p1[name] - p0[name]) < 0.002, name
        assert np.degrees(np.arccos(np.clip(u0[name] @ u1[name], -1, 1))) < 1.0, name
    assert kept0 == kept1 == {n: 1.0 for n in gprep.GRAINS}
    eq = env.sim.data._data.eq_active
    ids = env.prep.ids()
    assert all(eq[ids["eq"][n]] for n in gprep.CUT_PIECES)
    assert not any(s1["cut"].values())
    assert max(s1["half_gap"].values()) < 0.0005
    assert set(env.prep._sleep) == set(gprep.GRAINS)
    assert all(abs(a) < 1e-3 for a in env.door_angles().values())


def test_sleep_state_round_trip(env, settled):
    kit = env.prep
    model = env.sim.model._model
    state = kit.sleep_state()
    asleep = {n: kit.ids()["grain_geom"][n][rec["idx"]] for n, rec in kit._sleep.items()}
    kit.wake_all()
    assert not kit._sleep and all(model.geom_contype[g].all() for g in asleep.values())
    kit.restore_sleep(state)
    assert set(kit._sleep) == set(state["sleeping"])
    for name, geoms in asleep.items():
        assert not model.geom_contype[geoms].any() and not model.geom_conaffinity[geoms].any()
        assert np.allclose(kit._sleep[name]["local"], state["sleeping"][name]["local"])


def test_grains_wake_and_follow_their_container(env, settled):
    from owb.scripts import guest_dessert_objects_check as check

    kit = env.prep
    name = "flour"
    assert name in kit._sleep
    adr = env.sim.model.get_joint_qpos_addr(env.objects[name].joints[0])[0]
    env.sim.data.qpos[adr + 2] += 0.02  # lifted 2 cm: it falls back with its grains
    env.sim.forward()
    kit.update_sleep()
    assert name not in kit._sleep
    geoms = kit.ids()["grain_geom"][name]
    assert env.sim.model._model.geom_contype[geoms].all()
    assert check.grains_kept(env)[name] == 1.0
    zero = np.zeros(env.action_dim)
    for _ in range(20):
        env.step(zero)
    assert check.grains_kept(env)[name] >= 0.95


# ---------------------------------------------------------------- posed placements
@pytest.fixture(scope="module")
def posed():
    from owb.scripts.guest_dessert_posed import posed

    return posed(0)


def test_oven_rack_takes_four_tart_pans_2x2(posed):
    assert posed["oven"]["ok"], posed["oven"]


def test_stove_front_takes_four_saucepans_in_a_row(posed):
    assert posed["stove"]["ok"], posed["stove"]


def test_fridge_shelf_takes_four_saucepans_and_four_tart_pans(posed):
    assert posed["fridge_shelf"]["ok"], posed["fridge_shelf"]


def test_dishwasher_rack_takes_three_saucepans_per_batch(posed):
    # four in a row do not rest on the slanted tines (spec, Phase 2 as built):
    # three per batch at RACK_SPOTS do
    rack = posed["dishwasher_rack"]
    assert rack["ok"], rack
    assert not rack["four_in_a_row_ok"]
    assert len(rack["pans"]) == len(gprep.RACK_SPOTS) == 3
