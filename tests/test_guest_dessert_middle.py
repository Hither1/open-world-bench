"""The guest dessert's middle interface (the default): the lemon tart's contract on the guest scene,
its guest-specific rules (room doors, pinched name cards, seats), and the common interface."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from owb.bench.baselines import guest_dessert_interact as gdi
from owb.bench.baselines import lemon_tart_interact as lti
from owb.bench.tasks import GUEST_DESSERT_NATIVE_BUDGET

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- the action contract: the lemon tart's, unchanged (no simulator) ----

def test_vocabulary_is_the_lemon_tarts():
    assert gdi.COMMANDS == lti.COMMANDS and gdi.OPTIONS == lti.OPTIONS and gdi.MAX_REPEAT == lti.MAX_REPEAT
    assert gdi.schema is lti.schema and gdi.decode is lti.decode and gdi.describe is lti.describe


def test_kind_of_names_no_index():
    assert gdi.kind_of("saucepan_3") == "saucepan" and gdi.kind_of("saucepan") == "saucepan"
    assert gdi.kind_of("strawberry_7") == "strawberry" and gdi.kind_of("tart_pan_2") == "tart_pan"
    assert gdi.kind_of("whisk") == "whisk"


# ---- the rules on the scene ----

@pytest.fixture(scope="module")
def bench():
    from owb.tasks.guest_dessert_bench import GuestDessertBenchEnv, GuestDessertConfig
    b = GuestDessertBenchEnv(GuestDessertConfig(seed=1, width=32, height=24))
    b.reset()
    yield b
    b.close()


def _step(b, command="none", key=None, option=0, base=(0.0, 0.0, 0.0)):
    tid = 0 if key is None else b.middle.targets.ids[key]
    return b.step(dict(base=list(base), command=command, target=tid, option=option))


def test_reset_digest_is_the_reference_construction(bench):
    # built without the offscreen renderer, the renderer attached after reset (seed 1: b1486f...)
    assert bench.state_digest().startswith("b1486f7ffa20")


def test_listing_is_id_and_kind_only(bench):
    listing = bench.listing()
    for entry in listing["within_reach"] + listing["in_view"]:
        tid, kind = entry.split(": ", 1)
        assert tid.isdigit() and not any(c.isdigit() for c in kind) and "_" not in kind


def _cards(listing):
    return [e for e in listing["within_reach"] + listing["in_view"] if "name card" in e]


def _teleport(ui, x, y, yaw):
    for _ in range(4):  # teleport_base is one linear (Newton) step: a large turn needs a few
        ui.teleport_base(x, y, yaw)


def _kitchen_stance(ui, env):
    from owb.tasks import guest_dessert_world as world
    door = next(d for d, r in env.room_by_door.items() if r == "living room")
    g = world.door_geometry(door)
    stance = g["origin"] - (world.WALL_DEPTH + 0.62) * g["u"]
    _teleport(ui, stance[0], stance[1], g["room_yaw"])
    return door, g


def test_cut_on_a_half_is_refused_not_a_key_error(bench):
    """A *_half_b has no cut flag (prep.cut holds whole pieces only); cutting one is a Refusal,
    as is cutting through the half key, never a KeyError (review fix)."""
    ui = bench.middle
    prep = ui.env.prep
    assert "butter_half_b" not in prep.cut and "butter" in prep.cut
    held, cut = ui.held, dict(prep.cut)
    ui.held = dict(name="knife")  # only the hand check reads it; nothing is moved
    try:
        for key in (("item", "butter_half_b"), ("item", "strawberry_0_half_b"), ("half", "butter:1")):
            with pytest.raises(gdi.Refusal):
                ui._do_cut(key, 0)
    finally:
        ui.held = held
    assert prep.cut == cut


def test_unknown_id_gets_the_unified_refusal(bench):
    _, _, _, _, info = bench.step(dict(base=[0, 0, 0], command="take", target=500, option=0))
    assert info["feedback"][0] == f"take: {lti.FAR}"


def test_walls_hide_other_rooms_doors_open_away_and_a_card_is_read_only_when_pinched(bench):
    from owb.tasks import guest_dessert_world as world
    ui, env = bench.middle, bench.env
    # in the kitchen, facing the shut living-room door, a card within in_view range: the wall
    # (transparent to rays) hides it, and only the room gate does (ungated, it would be listed)
    door, g = _kitchen_stance(ui, env)
    _step(bench)
    assert env.base_room == "kitchen" and not _cards(bench.listing())
    gate = ui.targets.room_visible
    ui.targets.room_visible = lambda p: True
    try:
        assert _cards(bench.listing())
    finally:
        ui.targets.room_visible = gate
    _, _, _, _, info = _step(bench, "open", ("door", door))
    angle = ui.door_angle(door)
    assert info["feedback"][0] == "open: done" and abs(angle) > world.DOOR_OPENED
    assert np.sign(angle) == g["into_room"]  # from the kitchen side it swings into the room
    assert _cards(bench.listing())  # seen through the open doorway
    _, _, _, _, info = _step(bench, "open", ("door", door))
    assert info["feedback"][0] == "open: it is already open"
    card = "name_card_0"
    p = np.asarray(ui.targets.point(("item", card)))
    f = -(np.asarray(ui.seat("seat_0")["mat"]) - p[:2])
    f = -f / np.linalg.norm(f)
    xy = p[:2] - 0.6 * f
    ui.teleport_base(xy[0], xy[1], float(np.arctan2(f[1], f[0])))
    _step(bench)
    assert bench.env.base_room == "living room"
    _, _, _, _, info = _step(bench, "take", ("item", card))
    assert info["feedback"][0] == "take: done" and info["name_card"]
    pads = env._sense_flow()["cards"][card]["pads"]
    assert pads == {"finger_1", "finger_2"}  # real contacts with both finger pads, not a patched predicate
    _, _, _, _, info = _step(bench, "put", ("seat", "seat_0"))
    assert info["feedback"][0] == "put: done"
    c = env._sense_flow()["cards"][card]
    assert c["upright"] and c["moved"] < 0.08 and not info["name_card"]

    # from the room side, the door swings into the kitchen (away from the robot again)
    world.set_door(env, door, 0.0)  # (set-up: shut it as it was)
    env.sim.forward()
    xy = g["origin"] + 0.62 * g["u"]
    _teleport(ui, xy[0], xy[1], g["room_yaw"] + np.pi)
    _step(bench)
    assert env.base_room == "living room"
    _, _, _, _, info = _step(bench, "open", ("door", door))
    angle = ui.door_angle(door)
    assert info["feedback"][0] == "open: done" and abs(angle) > world.DOOR_OPENED
    assert np.sign(angle) == -g["into_room"]


@pytest.mark.parametrize("name", ["flour", "egg"])
def test_a_carried_container_keeps_its_grains_through_grain_sleep(name):
    """Grains asleep in a container (no contacts, gravity compensated) are woken by the take, stay
    awake in the hand, and are live again after the put: none falls through the world."""
    from owb.tasks.guest_dessert_bench import GuestDessertBenchEnv, GuestDessertConfig
    b = GuestDessertBenchEnv(GuestDessertConfig(seed=1, width=32, height=24))
    try:
        b.reset()
        ui, prep = b.middle, b.env.prep
        mm = b.env.sim.model._model
        ids = prep.ids()
        count = len(ids["grain_geom"][name])
        inside = lambda: int(ui.bench.in_container(prep.grain_positions()[name], name).sum())
        for _ in range(5):  # let the grains settle and fall asleep
            if name in prep._sleep:
                break
            _step(b)
        assert name in prep._sleep and inside() == count
        joint = prep._free_joint(name)
        body = ui._jbody(joint)
        home = ui.pose(body)
        ui.attach(("item", name), name, joint, body)
        assert len(ui.held["grains"]) == count and name not in prep._sleep
        _step(b, base=(0.0, 0.0, 0.3))  # carried: the container moves with the hand
        assert name not in prep._sleep and inside() == count
        ui.release(*home)
        live = ids["grain_contact"]
        assert all((int(mm.geom_contype[gg]), int(mm.geom_conaffinity[gg])) == live for gg in ids["grain_geom"][name])
        for _ in range(10):
            _step(b)
        assert inside() == count and name in prep._sleep  # settled, and asleep again
        ui.attach(("item", name), name, joint, body)
        assert len(ui.held["grains"]) == count
    finally:
        b.close()


# ---- the reference trace and budgets ----

def test_reference_traces_are_verified_and_budgets_are_twice_the_largest():
    traces = sorted(TRACE.parent.glob("middle-oracle-seed-*"))
    assert TRACE in traces
    largest = dict(calls=0, decisions=0, control_steps=0)
    for t in traces:
        summary = json.loads((t / "summary.json").read_text())
        verification = json.loads((t / "verification.json").read_text())
        assert verification["verified"] and verification["success"] and summary["success"]
        assert verification["milestones_completed"] == verification["milestones_required"] == 30
        # the verification is of this action log, checked every call, under the shipped budget
        assert verification["actions_sha256"] == summary["actions_sha256"] == sha256(t / "actions.jsonl.gz")
        assert verification["final_digest"] == summary["final_digest"]
        for k in ("calls", "decisions", "control_steps"):
            assert verification[f"checked_{k}"] == summary[k]
        assert verification["common_max_steps"] == gdi.BUDGET["decisions"]
        fruit = verification["evaluator"]["fruit_counts"]
        assert fruit == summary["evaluator"]["fruit_counts"] and fruit["exact_total"]
        assert fruit["taken_total"] == fruit["needed"]
        for k in largest:
            largest[k] = max(largest[k], summary[k])
    b = gdi.BUDGET
    assert all(b[k] == 2 * largest[k] for k in largest)
    assert b["wall_seconds"] >= 24 * b["calls"]  # the wall cap does not bind before the calls
    from owb.bench.tasks import get_task
    assert get_task("mobile_manipulation/guest-dessert-v1").max_steps == b["decisions"]


def test_make_env_default_is_the_middle_interface():
    import owb
    from owb.bench.framework import CONTROLS
    from owb.tasks.guest_dessert_bench import GuestDessertConfig
    env = owb.make_env("mobile_manipulation/guest-dessert-v1", seed=1)
    try:
        obs, info = env.reset(seed=1)
        assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=1, option=1, vector=0, robot=0)
        assert "Within reach:" in obs["instruction"] and "Room: kitchen" in obs["instruction"]
        assert env.config.max_steps == gdi.BUDGET["decisions"]
    finally:
        env.close()
    native = owb.make_env("mobile_manipulation/guest-dessert-v1", seed=1,
                          native_config=GuestDessertConfig(interface="native"))
    try:
        obs, _ = native.reset(seed=1)
        assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=0, option=0, vector=0, robot=1)
        assert native.config.max_steps == GUEST_DESSERT_NATIVE_BUDGET == 105578
    finally:
        native.close()


def test_tip_stacks_on_a_lump_already_in_the_pan():
    """A second tip into one tart pan (or a filling onto an unbaked dough) lands on top of the lump
    already there, never inside it."""
    from owb.tasks import guest_dessert_mix as mix
    from owb.tasks.guest_dessert_bench import GuestDessertBenchEnv, GuestDessertConfig
    b = GuestDessertBenchEnv(GuestDessertConfig(seed=1, width=32, height=24))
    try:
        b.reset()
        ui, env = b.middle, b.env
        pan = "tart_pan"
        pt = np.asarray(ui.counter_point(), float)
        _, R = ui.obj_pose(pan)
        ui.move_with_contents(pan, np.array([pt[0], pt[1], pt[2] + 0.03]), gdi.rz(gdi.yaw_of(R)))
        for _ in range(3):
            _step(b)
        assert ui.is_out(pan)
        p, _ = ui.obj_pose(pan)
        env.mixer._lump_live("dough_0", True)  # a dough already in the pan
        ui.write_free("dough_0_joint", p + np.array([0.0, 0.0, 0.012]), np.eye(3))
        env.mixer._lump_live("dough_1", True)  # and one in the bowl
        bp, bR = ui.obj_pose("bowl")
        joint = env.prep._free_joint("bowl")
        env.mixer._lump_into("dough_1", "bowl")
        env.sim.forward()
        ui.sense(fresh=True)
        ui.attach(("item", "bowl"), "bowl", joint, ui._jbody(joint))
        assert any(f[0] == "dough_1_joint" for f in ui.held["free"])
        ui._do_tip(("item", pan), 0)
        z0, z1 = ui.lump_centre("dough_0")[2], ui.lump_centre("dough_1")[2]
        assert z1 >= z0 + 2 * mix.LUMP_HALF  # on top of it
        col = {env.sim.model.geom_name2id(f"dough_{k}_col") for k in (0, 1)}
        d = env.sim.data
        assert not any({int(d.contact[i].geom1), int(d.contact[i].geom2)} == col and d.contact[i].dist < -0.001
                       for i in range(d.ncon))
    finally:
        b.close()
