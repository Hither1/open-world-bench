"""Guest dessert, phase 3 (env and sensing): texts, the exact-recipe rule, the
sensed state, the info channels, mixing, the break, and the step time.

The first group needs no simulator. The scene tests share one GuestDessert
(seed 1) and pose objects directly (teleports plus a few control steps); each
test that changes the scene starts from a fresh reset. All are skipped
without robocasa.
"""
import time

import numpy as np
import pytest

pytest.importorskip("robocasa")

from owb.tasks import guest_dessert_mix as mix  # noqa: E402
from owb.tasks import guest_dessert_prep as gprep  # noqa: E402
from owb.tasks import guest_dessert_world as world  # noqa: E402
from owb.tasks import lemon_tart_flow as flow  # noqa: E402

KW = dict(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, renderer="mujoco")


# ---------------------------------------------------------------- no simulator
def _contents(**kw):
    base = dict(flour=0, sugar=0, egg=0, butter=0, lemon=0, strawberry=0, blueberry=0, whole=0, lumps=0)
    base.update(kw)
    return base


def test_classify_crust():
    ok = _contents(flour=8, sugar=8, butter=1)
    assert mix.classify(ok, "bowl") == "crust"
    assert mix.classify(dict(ok, flour=7), "bowl") is None
    assert mix.classify(dict(ok, sugar=7), "bowl") is None
    assert mix.classify(dict(ok, butter=0), "bowl") is None
    assert mix.classify(dict(ok, butter=2), "bowl") is None
    assert mix.classify(dict(ok, whole=1), "bowl") is None  # an uncut butter
    assert mix.classify(dict(ok, blueberry=1), "bowl") is None
    assert mix.classify(dict(ok, lumps=1), "bowl") is None
    assert mix.classify(dict(ok, egg=mix.FOREIGN_GRAINS - 1), "bowl") == "crust"  # a few spilt grains
    assert mix.classify(dict(ok, egg=mix.FOREIGN_GRAINS), "bowl") is None
    # the bowl never makes a filling, a saucepan never a crust
    assert mix.classify(_contents(egg=8, sugar=8, butter=1, blueberry=5), "bowl") is None
    assert mix.classify(ok, "saucepan_1") is None


@pytest.mark.parametrize("kind,fruit", [("lemon", dict(lemon=1)), ("strawberry", dict(strawberry=4)),
                                        ("blueberry", dict(blueberry=5))])
def test_classify_fillings_exact(kind, fruit):
    ok = _contents(egg=8, sugar=8, butter=1, **fruit)
    for vessel in gprep.SAUCEPANS:
        assert mix.classify(ok, vessel) == kind
    (fruit_kind, n), = fruit.items()
    assert mix.classify(dict(ok, **{fruit_kind: n + 1}), "saucepan") is None  # too much
    assert mix.classify(dict(ok, **{fruit_kind: n - 1}), "saucepan") is None  # too little
    other = next(k for k in gprep.KINDS if k != fruit_kind)
    assert mix.classify(dict(ok, **{other: 1}), "saucepan") is None  # a second kind
    assert mix.classify(dict(ok, egg=7), "saucepan") is None
    assert mix.classify(dict(ok, sugar=7), "saucepan") is None
    assert mix.classify(dict(ok, butter=2), "saucepan") is None
    assert mix.classify(dict(ok, whole=1), "saucepan") is None
    assert mix.classify(dict(ok, flour=mix.FOREIGN_GRAINS), "saucepan") is None
    assert mix.classify(dict(ok, lumps=1), "saucepan") is None


def test_filling_fruit_follows_the_recipe_amounts():
    # half a lemon, 2 strawberries (4 halves), 5 blueberries per tart
    assert mix.FILLING_FRUIT["lemon"]["lemon"] == 1
    assert mix.FILLING_FRUIT["strawberry"]["strawberry"] == 4
    assert mix.FILLING_FRUIT["blueberry"]["blueberry"] == 5


def test_recipe_text_hides_the_knob_order():
    from owb.tasks.guest_dessert_env import recipe_text

    text = recipe_text("recipe")
    assert text.startswith("Guest tarts.")
    assert "Lemon tart: half a lemon. Strawberry tart: 2 strawberries. Blueberry tart: 5 blueberries." in text
    assert "Cut lemons and strawberries in half. Blueberries go in whole." in text
    assert flow.KNOBS["recipe"][0] in text and flow.KNOBS["recipe"][1] in text
    assert "find out by trying" in text
    for knob in ("function", "temperature", "time"):
        assert f"{knob}, then" not in text  # no order given
    assert "mat:" not in text
    orders = recipe_text("recipe", {"teal": "strawberry", "purple": "lemon", "grey": "lemon", "white": "blueberry"})
    assert orders.startswith(text) and "teal mat: strawberry, purple mat: lemon" in orders


def test_instruction_and_count_text():
    from owb.tasks.guest_dessert_env import INSTRUCTION, count_text

    assert INSTRUCTION.startswith("Four guests are waiting in the living room for tarts.")
    assert "The name cards will have been cleared away by then." in INSTRUCTION
    for word in ("Kenji", "teal", "lemon tart", "half a lemon"):  # no order, no amount
        assert word not in INSTRUCTION
    assert count_text({"lemon": 1, "strawberry": 4, "blueberry": 5}) == (
        " Take out 1 lemon, 4 strawberries, and 5 blueberries from the fridge.")
    assert count_text({"lemon": 2, "strawberry": 0, "blueberry": 1}) == (
        " Take out 2 lemons, 0 strawberries, and 1 blueberry from the fridge.")


# ---------------------------------------------------------------- scene helpers
@pytest.fixture(scope="module")
def env():
    from owb.tasks.guest_dessert_env import GuestDessert

    e = GuestDessert(seed=1, **KW)
    e.reset()
    yield e
    e.close()


def steps(env, n=1):
    info = None
    for _ in range(n):
        _, _, _, info = env.step(np.zeros(env.action_dim))
    return info


def counter_spot(env, x, y=-0.45):
    z = env.prep.surface_z((x, y), 1.30)
    assert 0.85 < z < 1.0, (x, y, z)
    return np.array([x, y, z])


def put(env, name, pos, yaw=0.0):
    """Stand a RoboCasa object upright with its bottom at pos[2] (its cup centred on pos for a saucepan)."""
    quat = gprep._quat_yaw(yaw)
    p = np.array(pos, float)
    if name.startswith("saucepan"):
        geo = env.prep.saucepan_geometry()
        p = p - gprep._quat_mat(quat) @ np.array([geo["centre"][0], geo["centre"][1], 0.0])
        p[2] = pos[2] - geo["zmin"] + 0.001
    else:
        p[2] = pos[2] - float(env.objects[name].bottom_offset[2]) + 0.001
    env.move_free(env.objects[name].joints[0], p, quat)
    env.sim.forward()


def put_body(env, joint, pos, quat=(1.0, 0.0, 0.0, 0.0)):
    env.move_free(joint, np.array(pos, float), quat)
    env.sim.forward()


def cup(env, vessel):
    pos, rot, radius, bottom, rim = env._vessel_frame(vessel)
    return pos, radius, pos[2] + bottom, pos[2] + rim


def put_grains(env, name, vessel, n, layer=0):
    """n grains of `name` in a grid on the floor of `vessel` (after waking the container)."""
    kit = env.prep
    kit.wake_all(keep_frozen=True)
    centre, radius, floor, rim = cup(env, vessel)
    ids = kit.ids()
    pts = [(dx, dy) for dx in (-0.015, 0.0, 0.015) for dy in (-0.015, 0.0, 0.015)] * 2
    first = int(kit.frozen[name].sum()) + 3 * layer  # grains not used yet
    idx = [i for i in range(gprep.GRAINS[name]["count"]) if not kit.frozen[name][i]][first:first + n]
    for k, i in enumerate(idx):
        dx, dy = pts[k % len(pts)]
        z = floor + 0.03 + 0.013 * (k // 9) + 0.013 * layer
        env.sim.data.qpos[ids["grain_adr"][name][i]] = centre + np.array([dx, dy, z - centre[2]])
        env.sim.data.qvel[ids["grain_dof"][name][i]] = 0.0
    env.sim.forward()
    return idx


def cut_and_put_half(env, piece, vessel, offset=(0.0, 0.0), lift=0.03):
    """Cut `piece` (set its weld free), lay half B cut face down in `vessel` and put half A away on the counter."""
    kit = env.prep
    kit._set_cut(piece, True)
    centre, radius, floor, rim = cup(env, vessel)
    target = centre + np.array([offset[0], offset[1], floor - centre[2] + lift])
    kind = gprep.kind_of(piece)
    if kind == "butter":  # lying flat, the long side across the cup
        quat, origin = np.array([1.0, 0.0, 0.0, 0.0]), target - gprep.CUT_SPEC[kind]["centre"]
    else:  # the flat face (half B's -y side) down
        quat, origin = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]), target
    put_body(env, f"{piece}_half_b_joint", origin, quat)
    away = env.__dict__.setdefault("_away", [])
    spot = counter_spot(env, 0.45 + 0.07 * (len(away) % 4))
    away.append(piece)
    put_body(env, kit._free_joint(piece), spot + np.array([0.0, 0.0, 0.04]))


def whisk_in(env, vessel):
    """The whisk head down (its body +y to world -z), its head in the cup."""
    centre, radius, floor, rim = cup(env, vessel)
    q = np.array([np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0.0, 0.0])
    put_body(env, env.objects["whisk"].joints[0], centre + np.array([0.0, 0.0, rim - centre[2] + 0.06]), q)


def whisk_away(env):
    put(env, "whisk", counter_spot(env, 0.35, -0.6))


def put_base(env, xy):
    """Teleport the mobile base so its centre site is at world xy (yaw unchanged)."""
    sim = env.sim
    d = sim.data._data
    sid = env._sense_ids()["base_site"]
    joints = [sim.model.joint_name2id(f"mobilebase0_joint_mobile_{a}") for a in ("forward", "side")]
    for _ in range(3):
        delta = np.asarray(xy, float) - np.array(d.site_xpos[sid][:2])
        A = np.array([d.xaxis[j][:2] for j in joints]).T  # world xy per unit of each slide joint
        dq = np.linalg.solve(A, delta)
        for j, v in zip(joints, dq):
            d.qpos[sim.model._model.jnt_qposadr[j]] += v
        sim.forward()
    assert np.linalg.norm(np.array(d.site_xpos[sid][:2]) - xy) < 0.01


# ---------------------------------------------------------------- the scene at reset
def test_reset_state_and_channels(env):
    env.reset()
    info = steps(env, 2)
    assert info["instruction"] == env.instruction() and info["instruction"].startswith("Four guests")
    assert info["recipe_card"] is None and info["name_card"] is None
    assert info["room"] == "kitchen" and info["time_of_day"] == "morning"
    assert "session_break" not in info
    assert set(info["guest_dessert"]) == {"milestones", "success"}
    s = env._sense_flow()
    # every fruit piece in the fridge, nothing in a vessel, nothing cut, consumed or dropped
    for name, piece in s["pieces"].items():
        assert all(u == {"fridge"} for u in piece["storage"]), name
        assert not piece["cut"] and not any(piece["consumed"]) and not any(piece["dropped"])
        assert all(v is None for v in piece["vessel"])
    homes = env.homes
    for name in gprep.SAUCEPANS + gprep.TART_PANS:
        assert s["inside"][name] == {homes["saucepan"]}, name
    for name in ("flour", "sugar", flow.CARD, "knife", "bowl", "whisk"):
        assert homes[name] in s["inside"][name], name
    assert s["inside"]["egg"] == {"fridge"}
    assert s["on_table"] == set(gprep.NAME_CARDS)
    assert all(c["room"] == "living room" and abs(c["lift"]) < 0.002 and not c["pads"] for c in s["cards"].values())
    assert s["open"] == set() and s["stirring"] == set() and s["on_stove"] == set()
    assert all(v is None for v in s["lumps"].values()) and all(v is None for v in s["on_mat"].values())
    assert all(abs(a) < 1e-6 for a in s["doors"].values())
    assert all(g["kept"] == g["count"] for g in s["grains"].values())
    assert all(r is None for r in s["recipe"].values())
    log = env.evaluator_state()["guest_dessert_env"]["log"]
    assert log["door_opens"] == [] and log["card_reads"] == [] and log["rooms"][0]["room"] == "kitchen"


def test_evaluator_meta_and_hidden_meta(env):
    meta = env.evaluator_meta()
    assert meta["guest_dessert_guests"] == gprep.draw_guests(1)
    assert meta["guest_dessert_doors"] == world.draw_doors(1)
    assert meta["guest_dessert_needed"] == {"lemon": 1, "strawberry": 4, "blueberry": 5}  # seed 1
    assert set(meta["guest_dessert_seats"]) == {f"seat_{k}" for k in range(4)}
    ep = str(env.get_ep_meta())
    for secret in ("guest_dessert_", "Kenji", "Felix", "seat_0", "strawberry tart", "'door_left': ",
                   "'door_right': ", "'door_front': "):
        assert secret not in ep, secret


# ---------------------------------------------------------------- rooms and doors
def test_room_channel_and_door_openings(env):
    env.reset()
    door = env.living_room_door()
    world.set_door(env, door, 1.5)  # open, so that the base can stand in the doorway
    put_base(env, world.to_world(door, 1.0, 0.0))
    info = steps(env)
    assert info["room"] == "living room"
    # the doorway (the wall's thickness) keeps the last room's name
    put_base(env, world.to_world(door, -0.12, 0.0))
    assert steps(env)["room"] == "living room"
    put_base(env, (2.75, -1.5))
    assert steps(env)["room"] == "kitchen"
    rooms = [r["room"] for r in env.log["rooms"]]
    assert rooms == ["kitchen", "living room", "kitchen"]
    # a door counts as opened past 0.6 rad either way, and again only after it has come back below 0.1
    other = next(d for d in world.DOORS if d != door)
    for angle in (0.7, 0.5, 0.9):
        world.set_door(env, other, angle)
        steps(env)
    assert [e["door"] for e in env.log["door_opens"]] == [door, other]
    world.set_door(env, other, 0.05)
    steps(env)
    world.set_door(env, other, -0.65)
    steps(env)
    opens = [e for e in env.log["door_opens"] if e["door"] == other]
    assert len(opens) == 2
    assert opens[0]["room"] == world.draw_doors(1)[other] and opens[0]["time_of_day"] == "morning"


def test_a_door_ajar_counts_as_a_door_move(env):
    """The route scores count a door moved past DOOR_PEEK (0.05 rad), re-armed below 0.02."""
    env.reset()
    door = world.DOORS[0]
    seen = []
    for angle in (0.03, 0.06, 0.3, 0.04, 0.01, -0.07):
        world.set_door(env, door, angle)
        steps(env)
        seen.append(len(env.log["door_moves"]))
    assert seen == [0, 1, 1, 1, 1, 2]
    assert env.log["door_opens"] == []  # never past 0.6 rad
    assert [e["door"] for e in env.tracker.door_search] == [door, door]
    world.set_door(env, door, 0.0)


# ---------------------------------------------------------------- the name cards
def _hold(env, card, on):
    """Pretend both finger pads touch `card` (contacts patched in) and lift it 5 cm, held in place."""
    import types

    sim = env.sim
    model = sim.model._model
    body = np.flatnonzero(model.body_rootid == model.body_rootid[env.obj_body_id[card]])  # the whole tree
    if on:
        original = env.__dict__.setdefault("_orig_contacts", env._contacts)
        env._contacts = types.MethodType(
            lambda self, ids: original(ids) | {frozenset((card, "finger_1")), frozenset((card, "finger_2"))}, env)
        sim.model._model.body_gravcomp[body] = 1.0
        p = env.prep.slots[card] + np.array([0.0, 0.0, 0.05])
        put_body(env, env.objects[card].joints[0], p, gprep._quat_yaw(0.0))
    else:
        env._contacts = env.__dict__.pop("_orig_contacts")
        sim.model._model.body_gravcomp[body] = 0.0


def test_name_card_channel(env):
    env.reset()
    card = "name_card_2"
    text = env.name_card_text(card)
    assert text == gprep.name_card_text(gprep.draw_guests(1)["seat_2"])
    door = env.living_room_door()
    put_base(env, world.to_world(door, 1.0, 0.0))
    steps(env)
    # not held: no text; held but not lifted is not held either
    _hold(env, card, True)
    try:
        info = steps(env)
        assert info["name_card"] == text and info["room"] == "living room"
        assert env.log["card_reads"][-1]["card"] == card
        # clears 5 simulated seconds after the pickup (20 control steps a second)
        shown = sum(steps(env)["name_card"] == text for _ in range(int(5.0 * env.control_freq) + 5))
        assert int(5.0 * env.control_freq) - 2 <= shown <= int(5.0 * env.control_freq)
        assert steps(env)["name_card"] is None
        assert len(env.log["card_reads"]) == 1
    finally:
        _hold(env, card, False)
    steps(env, 3)
    # a new pickup shows it again; leaving the living room clears it, and coming back does not restore it
    _hold(env, card, True)
    try:
        assert steps(env)["name_card"] == text
        put_base(env, (2.75, -1.5))
        assert steps(env)["name_card"] is None
        put_base(env, world.to_world(door, 1.0, 0.0))
        assert steps(env)["name_card"] is None
        assert len(env.log["card_reads"]) == 2 and len(env.log["card_pickups"]) == 2
    finally:
        _hold(env, card, False)
    # held in the kitchen: never shown
    put_base(env, (2.75, -1.5))
    steps(env)
    _hold(env, card, True)
    try:
        assert steps(env)["name_card"] is None
    finally:
        _hold(env, card, False)
    # and the card that went to the kitchen is logged as having left the living room
    put_body(env, env.objects[card].joints[0], (2.75, -1.6, 0.05))
    steps(env)
    assert [e["card"] for e in env.log["cards_left_room"]] == [card]


def test_finger_pads_are_labelled(env):
    ids = env._sense_ids()
    names = ids["entities"]
    model = env.sim.model._model
    for side, part in (("finger_1", "right_finger1_pad_collision"), ("finger_2", "right_finger2_pad_collision")):
        g = model.geom(f"gripper0_{part}").id
        assert names[ids["label"][g]] == side
    root = model.body_rootid[model.geom_bodyid]
    for card in gprep.NAME_CARDS:
        geoms = np.flatnonzero(root == model.body_rootid[env.obj_body_id[card]])
        assert len(geoms) and all(names[ids["label"][g]] == card for g in geoms)


# ---------------------------------------------------------------- the recipe card
def open_with(env, fixture, names, opening=True):
    """Open (or shut) a drawer or cabinet, carrying `names` with a drawer as a pull would."""
    sim = env.sim
    joints = [j for j in sim.model.joint_names if j.startswith(fixture.name) and "slide" in j]
    before = [float(sim.data.qpos[sim.model.get_joint_qpos_addr(j)]) for j in joints]
    (fixture.open_door if opening else fixture.close_door)(env)
    sim.forward()
    for j, q0 in zip(joints, before):
        jid = sim.model.joint_name2id(j)
        delta = (float(sim.data.qpos[sim.model.get_joint_qpos_addr(j)]) - q0) * np.array(sim.data._data.xaxis[jid])
        for name in names:
            adr = sim.model.get_joint_qpos_addr(env.objects[name].joints[0])[0]
            sim.data.qpos[adr:adr + 3] += delta
    sim.forward()


def test_recipe_card_channel(env):
    env.reset()
    home = env._storage(env.homes[flow.CARD])
    assert steps(env)["recipe_card"] is None
    open_with(env, home, [flow.CARD])
    info = steps(env, 3)
    assert info["recipe_card"] is not None and info["recipe_card"].startswith("Guest tarts.")
    assert len(env.log["recipe_reads"]) == 1
    env.order_control = True
    try:
        text = steps(env)["recipe_card"]
        assert "teal mat: " in text and "white mat: " in text
    finally:
        env.order_control = False
    assert flow.CARD not in env._sense_flow()["held"]  # read because it lies in its open drawer
    open_with(env, home, [flow.CARD], opening=False)
    assert steps(env, 3)["recipe_card"] is None
    assert env._sense_flow()["inside"][flow.CARD] == {env.homes[flow.CARD]}
    open_with(env, home, [flow.CARD])
    steps(env, 2)
    assert len(env.log["recipe_reads"]) == 2
    assert env._sense_flow()["inside"][flow.CARD] == {env.homes[flow.CARD]}  # the region moves with the drawer


# ---------------------------------------------------------------- mixing
def test_filling_mixes_only_the_exact_recipe(env):
    env.reset()
    env.prep.grain_sleep = False
    try:
        pan = "saucepan_1"
        put(env, pan, counter_spot(env, 1.85))
        put(env, "whisk", counter_spot(env, 0.35, -0.6))
        put_grains(env, "egg", pan, 9)
        put_grains(env, "sugar", pan, 9, layer=2)
        cut_and_put_half(env, "butter_1", pan, (0.0, 0.0), lift=0.05)
        ring = [(0.024, 0.0), (-0.024, 0.0), (0.0, 0.024), (0.0, -0.024), (0.0, 0.0)]
        for k, (dx, dy) in enumerate(ring[:4]):  # four blueberries: one short
            centre, radius, floor, rim = cup(env, pan)
            put_body(env, f"blueberry_{k}_joint", centre + np.array([dx, dy, floor - centre[2] + 0.015]))
        steps(env, 10)
        s = env._sense_flow()
        c = s["contents"][pan]
        assert c["egg"] >= 8 and c["sugar"] >= 8 and c["butter"] == 1 and c["blueberry"] == 4, c
        assert s["recipe"][pan] is None
        failed = env.mixer.failed_stirs
        whisk_in(env, pan)
        steps(env)
        assert pan in env._sense_flow()["stirring"] or env.mixer.failed_stirs == failed + 1
        assert env.mixer.failed_stirs == failed + 1 and env.mixer.made == {}
        whisk_away(env)
        steps(env, 2)
        # the fifth blueberry makes it a blueberry filling
        centre, radius, floor, rim = cup(env, pan)
        put_body(env, "blueberry_4_joint", centre + np.array([0.0, 0.0, floor - centre[2] + 0.06]))
        steps(env, 10)
        s = env._sense_flow()
        assert s["recipe"][pan] == "blueberry", s["contents"][pan]
        frozen_before = {g: int(env.prep.frozen[g].sum()) for g in gprep.GRAINS}
        whisk_in(env, pan)
        steps(env)
        made = env.mixer.made
        assert set(made) == {"filling_1"} and made["filling_1"]["kind"] == "blueberry"
        assert "saucepan_1" in env.mixer.pending  # the lump waits for the whisk to come out
        s = env._sense_flow()
        assert s["lumps"]["filling_1"] is None
        for k in range(5):
            assert s["pieces"][f"blueberry_{k}"]["consumed"] == [True]
        assert s["pieces"]["butter_1"]["consumed"] == [False, True]
        assert int(env.prep.frozen["egg"].sum()) - frozen_before["egg"] >= 8
        assert int(env.prep.frozen["sugar"].sum()) - frozen_before["sugar"] >= 8
        assert s["contents"][pan]["blueberry"] == 0 and s["contents"][pan]["butter"] == 0
        whisk_away(env)
        steps(env, 5)
        s = env._sense_flow()
        assert s["lumps"]["filling_1"] == pan and s["lump_kind"]["filling_1"] == "blueberry"
        assert env.mixer.pending == {}
        # consumed pieces are under the floor, frozen, and not dropped
        z = s["pieces"]["blueberry_0"]["z"][0]
        assert z < -2.0 and not s["pieces"]["blueberry_0"]["dropped"][0]
        # a second stir in the same saucepan (lump inside) does nothing
        whisk_in(env, pan)
        steps(env)
        assert set(env.mixer.made) == {"filling_1"}
        whisk_away(env)
        steps(env, 2)
        # the lump tips out with the pan: put it into a tart pan and it is sensed there
        put(env, "tart_pan_2", counter_spot(env, 1.98, -0.3))
        tp = np.array(env.sim.data.body_xpos[env.obj_body_id["tart_pan_2"]])
        put_body(env, "filling_1_joint", tp + np.array([0.0, 0.0, 0.015]))
        steps(env, 5)
        assert env._sense_flow()["lumps"]["filling_1"] == "tart_pan_2"
    finally:
        env.prep.grain_sleep = True


def test_crust_mixes_in_the_bowl(env):
    env.reset()
    env.prep.grain_sleep = False
    try:
        put(env, "bowl", counter_spot(env, 1.85))
        put(env, "whisk", counter_spot(env, 0.35, -0.6))
        put_grains(env, "flour", "bowl", 9)
        put_grains(env, "sugar", "bowl", 9, layer=2)
        cut_and_put_half(env, "butter_2", "bowl", lift=0.05)
        steps(env, 10)
        s = env._sense_flow()
        assert s["recipe"]["bowl"] == "crust", s["contents"]["bowl"]
        whisk_in(env, "bowl")
        steps(env)
        whisk_away(env)
        steps(env, 5)
        s = env._sense_flow()
        assert s["lumps"]["dough_0"] == "bowl" and s["lump_kind"]["dough_0"] == "crust"
        assert env.mixer.crusts == 1
    finally:
        env.prep.grain_sleep = True


# ---------------------------------------------------------------- contacts and contents
def test_stove_fridge_dishwasher_mats_and_drops(env):
    env.reset()
    # four saucepans in the row in front of the microwave
    for name, x in zip(gprep.SAUCEPANS, (2.86, 3.04, 3.22, 3.40)):
        z = env.prep.surface_z((x, -0.56), 1.30)
        put(env, name, (x, -0.56, z), yaw=np.pi / 2)
    steps(env, 10)
    s = env._sense_flow()
    assert s["on_stove"] == set(gprep.SAUCEPANS)
    assert all(frozenset((p, "stove")) in s["touching"] for p in gprep.SAUCEPANS)
    # a strawberry out of the fridge, onto the counter
    put_body(env, "strawberry_3_joint", counter_spot(env, 1.85) + np.array([0.0, 0.0, 0.02]))
    steps(env, 3)
    s = env._sense_flow()
    assert all(u == set() for u in s["pieces"]["strawberry_3"]["storage"])
    assert sum(all(u == {"fridge"} for u in p["storage"]) for p in s["pieces"].values()) == len(s["pieces"]) - 1
    # the dishwasher: the bowl starts there (seed 1); a tart pan put on the rack is in it
    assert env.homes["bowl"] == "dishwasher" and s["inside"]["bowl"] == {"dishwasher"}
    rack = env.sim.data.body_xpos[env.sim.model.body_name2id(flow.RACK_BODY)]
    put_body(env, env.objects["knife"].joints[0], np.array(rack) + np.array([0.12, 0.0, 0.08]))
    steps(env, 5)
    assert "dishwasher" in env._sense_flow()["inside"]["knife"]
    # a tart pan on seat_2's placemat
    mats = world.living_room_seats(env.room_by_door)
    m = mats["seat_2"]
    put(env, "tart_pan_3", (m["mat"][0] + 0.02, m["mat"][1], m["top"]))
    put(env, "tart_pan_1", (m["mat"][0] + 0.2, m["mat"][1] + 0.2, m["top"]))
    steps(env, 5)
    s = env._sense_flow()
    assert s["on_mat"]["tart_pan_3"] == "seat_2" and "tart_pan_3" in s["on_table"]
    assert s["on_mat"]["tart_pan_1"] is None
    # a blueberry on the kitchen floor is dropped (and logged once)
    put_body(env, "blueberry_20_joint", (2.75, -2.0, 0.03))
    steps(env, 5)
    s = env._sense_flow()
    assert s["pieces"]["blueberry_20"]["dropped"] == [True]
    assert [e["piece"] for e in env.log["dropped"]] == ["blueberry_20"]
    # the hand: the gripper within 0.25 m of an object
    hand = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
    put_body(env, "lemon_2_joint", np.array(hand) + np.array([0.0, 0.0, 0.10]))
    env._flow_state_at = None
    assert "lemon_2" in env._sense_flow()["held"]


# ---------------------------------------------------------------- the break
def test_break_clears_cards_shuts_doors_and_starts_the_afternoon(env):
    env.reset()
    for door in world.DOORS:
        world.set_door(env, door, 1.2)
    steps(env)
    assert len(env.log["door_opens"]) == 3
    env.session_break = True
    try:
        env.tracker.break_due = True
        info = steps(env)
        assert info["time_of_day"] == "afternoon" and info.get("session_break") is True
        assert env.break_step == env.timestep and env.log["break"]["cards_cleared"]
        s = env._sense_flow()
        assert all(abs(a) < 1e-6 for a in s["doors"].values())
        for card in gprep.NAME_CARDS:
            assert s["cards"][card]["z"] < -2.0 and s["cards"][card]["cleared"]
        info = steps(env, 20)
        assert "session_break" not in info and info["time_of_day"] == "afternoon"
        s = env._sense_flow()
        assert all(s["cards"][c]["z"] < -2.0 for c in gprep.NAME_CARDS)  # frozen there, not falling
        assert not any(e["piece"].startswith("name_card") for e in env.log["dropped"])
        assert env.trigger_break() is False  # once per episode
        # the doors were re-armed: opening one now is a fresh event in the afternoon
        world.set_door(env, "door_front", 0.8)
        steps(env)
        assert env.log["door_opens"][-1]["time_of_day"] == "afternoon" and len(env.log["door_opens"]) == 4
    finally:
        env.session_break = False
    # a reset brings back the morning, the cards and every flag
    env.reset()
    info = steps(env)
    assert info["time_of_day"] == "morning" and env.break_step is None
    s = env._sense_flow()
    assert s["on_table"] == set(gprep.NAME_CARDS)
    model = env.sim.model._model
    for card in gprep.NAME_CARDS:
        assert model.body_gravcomp[env.obj_body_id[card]] == 0.0


def test_seat_control_keeps_the_cards(env):
    env.reset()
    env.seat_control = True
    try:
        env.tracker.break_due = True
        info = steps(env)
        assert info["time_of_day"] == "afternoon"
        assert env._sense_flow()["on_table"] == set(gprep.NAME_CARDS)
    finally:
        env.seat_control = False
        env.reset()


def test_reset_restores_mixed_pieces(env):
    """After a reset the pieces, grains and lumps that mixing froze are back in play."""
    env.reset()
    env.prep.grain_sleep = False
    try:
        put(env, "bowl", counter_spot(env, 1.85))
        put(env, "whisk", counter_spot(env, 0.35, -0.6))
        put_grains(env, "flour", "bowl", 9)
        put_grains(env, "sugar", "bowl", 9, layer=2)
        cut_and_put_half(env, "butter_3", "bowl", lift=0.05)
        steps(env, 10)
        whisk_in(env, "bowl")
        steps(env)
        assert env.mixer.crusts == 1
    finally:
        env.prep.grain_sleep = True
    model = env.sim.model._model
    ids = env.prep.ids()
    b = ids["b"]["butter_3"]
    assert model.body_gravcomp[b] == 1.0
    env.reset()
    steps(env, 2)
    model = env.sim.model._model
    ids = env.prep.ids()
    assert model.body_gravcomp[ids["b"]["butter_3"]] == 0.0
    assert all(model.geom_contype[g] != 0 for g in ids["geoms"]["butter_3"])
    assert not any(env.prep.frozen[g].any() for g in gprep.GRAINS)
    assert env.mixer.made == {} and env.mixer.crusts == 0 and env.consumed_units == set()
    s = env._sense_flow()
    assert all(g["kept"] == g["count"] for g in s["grains"].values())
    assert all(v is None for v in s["lumps"].values())


# ---------------------------------------------------------------- the step time
def test_step_time(env):
    env.reset()
    steps(env, 10)
    t = time.time()
    steps(env, 40)
    ms = 1000 * (time.time() - t) / 40
    assert ms < 110, ms
    t = time.time()
    for _ in range(20):
        env._flow_state_at = None
        env._sense_flow()
    assert 1000 * (time.time() - t) / 20 < 5.0
