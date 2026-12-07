"""Guest dessert, phase 6: the integrated skills (GuestSkillsFull), the model observation
allowlist, checkpoints and the oracle's sequence builder.

The scene tests share one GuestDessert (seed 1) and are skipped without robocasa; the
checkpoint continuation test runs one real `pass` through a door three times (about 2 minutes).
"""
import copy

import numpy as np
import pytest

from owb.bench.baselines import guest_dessert_model as gdm


# ---------------------------------------------------------------- no simulator
def _obs(**text):
    return dict(feedback="nothing felt or heard", recipe=None, proprio={"holding": False}, simulated_seconds=1.234,
                targets=["1: door"], rgb=np.zeros((2, 2, 3)), info={"guest_dessert": {"cards_read": True}},
                **text)


def test_describe_adds_exactly_the_three_guest_channels():
    obs = _obs(name_card="Ana: strawberry tart", room="living room", time_of_day="morning",
               guest_dessert={"cards_read": True}, instruction="x", session_break=True)
    out = gdm.describe(obs)
    assert set(out) == {"text", "proprio", "simulated_seconds"}
    assert out["text"] == {"feedback": "nothing felt or heard", "recipe": None, "name_card": "Ana: strawberry tart",
                           "room": "living room", "time_of_day": "morning"}
    sk = gdm.describe_skills(obs)
    assert set(sk) == {"text", "proprio", "simulated_seconds", "targets"}
    assert sk["text"]["room"] == "living room" and sk["targets"] == ["1: door"]
    flat = repr(out) + repr(sk)
    for leak in ("cards_read", "guest_dessert", "session_break", "instruction"):
        assert leak not in flat


def test_describe_keeps_none_channels_none():
    out = gdm.describe(_obs(name_card=None, room="kitchen", time_of_day="afternoon"))
    assert out["text"]["name_card"] is None and out["text"]["time_of_day"] == "afternoon"


def test_observation_text_takes_only_the_three_channels():
    info = dict(name_card=None, room="kitchen", time_of_day="morning", guest_dessert={"success": False},
                instruction="...", recipe_card=None)
    assert gdm.observation_text(info) == {"name_card": None, "room": "kitchen", "time_of_day": "morning"}


def test_skill_schema_and_decode_have_pass():
    s = gdm.skill_schema()
    assert "pass" in s["properties"]["skill"]["enum"]
    payload = dict(skill="pass", target=3, destination=0, direction="none", memory="")
    assert gdm.skill_decode(payload) == (dict(skill="pass", target=3, destination=0, direction="none"), 1)
    with pytest.raises(ValueError):
        gdm.skill_decode(dict(payload, skill="fly"))
    assert "pass(door)" in gdm.SKILL_GUIDE and "text.room" in gdm.MODEL_GUIDE


def test_sequence_counts_follow_the_orders():
    from owb.scripts import guest_dessert_skill_oracle as oracle

    assert oracle.needed({"seat_0": "blueberry", "seat_1": "strawberry", "seat_2": "lemon", "seat_3": "strawberry"}) == \
        {"lemon": 1, "strawberry": 4, "blueberry": 5}
    assert oracle.needed({f"seat_{k}": "lemon" for k in range(4)}) == {"lemon": 2, "strawberry": 0, "blueberry": 0}
    assert oracle.needed({"seat_0": "lemon", "seat_1": "lemon", "seat_2": "lemon", "seat_3": "blueberry"}) == \
        {"lemon": 2, "strawberry": 0, "blueberry": 5}
    rows = [("name_card_2", ['read: the card says "Chloe: lemon tart"']), ("name_card_0", ["read: nothing could be read"])]
    assert oracle.orders_from(rows) == {"seat_2": "lemon"}


# ---------------------------------------------------------------- the scene
@pytest.fixture(scope="module")
def sk():
    pytest.importorskip("robocasa")
    from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull
    from owb.scripts.guest_dessert_skill_oracle import make_env

    env = make_env(1)
    skills = GuestSkillsFull(env)
    yield skills
    env.close()


@pytest.fixture
def fresh(sk):
    sk.raw_env.reset()
    from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull

    return GuestSkillsFull(sk.raw_env)


def _tid(sk, cls, name):
    return sk.targets.ids[(cls, name)]


def _run(sk, skill, target, dest=None, direction="none"):
    return sk.run(dict(skill=skill, target=_tid(sk, *target), destination=_tid(sk, *dest) if dest else 0,
                       direction=direction))


def test_classes_compose_in_a_fixed_order(sk):
    from owb.bench.baselines import guest_dessert_skills_full as full

    assert [c.__name__ for c in type(sk).__mro__][:4] == ["GuestSkillsFull", "GuestNavSkills", "GuestSkills", "Skills"]
    assert [c.__name__ for c in type(sk.chef).__mro__][:4] == ["GuestChefFull", "GuestNav", "GuestChef", "FullChef"]
    assert isinstance(sk.targets, full.GuestTargetsFull)
    assert isinstance(sk.driver, full.GuestDriverFull) and sk.driver.monitors == []
    for key in (("door", "door_left"), ("seat", "seat_3"), ("item", "name_card_1"), ("item", "blueberry_20"),
                ("fixture", "strawberry_punnet"), ("half", "strawberry_8:1"), ("knob", "time")):
        assert key in sk.targets.ids
    # GuestChef's and GuestNav's footprints both drop the parked appliances
    assert not any(n.startswith(("coffee_machine", "paper_towel")) for n in sk.chef.appliance_footprints())


def test_kitchen_refusals_reach_the_kitchen_skills(fresh):
    """A punnet is a fixture: GuestNavSkills' take (items only) must not swallow it."""
    sk = fresh
    sk.targets.visible = lambda key: True
    assert _run(sk, "take", ("fixture", "strawberry_punnet")) == ["take: it is shut away"]
    assert _run(sk, "add", ("half", "lemon:0"), ("fixture", "fridge")) == ["add: not in view from here"]
    assert _run(sk, "take", ("item", "saucepan_2")) == ["take: it is shut away"]


def test_used_up_items_have_no_point(fresh):
    sk = fresh
    env = sk.raw_env
    env.move_free(env.objects["egg"].joints[0], np.array([0.0, 0.0, -6.0]))
    env.sim.forward()
    assert sk.targets.point(("item", "egg")) is None
    assert sk.targets.point(("item", "tart_pan_2")) is not None


def _python_state(env):
    from owb.scripts import guest_dessert_checkpoint as ck

    return dict(mixer=ck._attrs(env.mixer, ck.OBJECTS["mixer"]), prep=ck._attrs(env.prep, ck.OBJECTS["_guest_prep"]),
                env={k: copy.deepcopy(getattr(env, k)) for k in ck.ENV_ATTRS},
                contype=np.array(env.sim.model._model.geom_contype), eq=np.array(env.sim.data._data.eq_active),
                rgba=np.array(env.sim.model._model.geom_rgba), tracker=copy.deepcopy(env.tracker.__dict__))


def _same(a, b):
    if isinstance(a, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, set):
        return a == b
    return a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b))


def _pose_python_state(env):
    """Python-side state the MuJoCo state does not hold: a cut, a frozen body, a frozen grain,
    a pending lump, a baked crust drawn, a door re-arming, a card pickup and log entries."""
    from owb.tasks import guest_dessert_prep as gprep

    env.prep._set_cut("butter_2", True)
    env.prep.cut_step["butter_2"] = 7
    env.mixer.freeze_body(env.obj_body_id["name_card_3"])
    env.prep.freeze_grains("flour", [0, 1, 2])
    env.mixer.pending["saucepan_1"] = "filling_1"
    env.mixer.made["dough_0"] = dict(kind="crust", vessel="bowl", step=3, contents={})
    env.guest_baker._draw("tart_pan", crust=True)
    env.guest_baker.drawn["tart_pan"] = dict(crust=True)
    env._door_armed["door_left"] = False
    env._peek_armed["door_left"] = False
    env._pickup = dict(card="name_card_1", time=1.0, step=4, shown=True, cleared=False)
    env.log["door_moves"].append(dict(door="door_left", step=5))
    env.consumed_units.add(("butter_2", 0))
    assert gprep.NAME_CARDS


def test_checkpoint_round_trip_restores_python_and_model_state(fresh, tmp_path):
    from owb.scripts import guest_dessert_checkpoint as ck

    sk = fresh
    env = sk.raw_env
    _pose_python_state(env)
    sk.chef._nav_held = "tart_pan_2"
    env.sim.forward()
    want = _python_state(env)
    ck.save(tmp_path / "c.pkl", env, sk, extra=dict(next=12))
    # disturb everything, then load
    env.reset()
    sk2 = type(sk)(env)
    assert not _same(_python_state(env), want)
    snap = ck.load(tmp_path / "c.pkl", env, sk2)
    assert snap["extra"]["next"] == 12
    got = _python_state(env)
    for k in want:
        assert _same(got[k], want[k]), k
    assert sk2.chef._nav_held == "tart_pan_2"
    assert env.mixer._frozen_key is env.sim.model._model
    # the frozen card's flags come back on the next reset
    env.reset()
    card = env.obj_body_id["name_card_3"]
    geoms = np.flatnonzero(env.sim.model._model.geom_bodyid == card)
    assert env.sim.model._model.geom_contype[geoms].max() > 0


def test_restore_and_continue_latches_as_the_uninterrupted_run(fresh, tmp_path):
    """A short real segment (pass through the living-room door: living_room_found) from a
    checkpoint gives the same feedback and latch steps as the uninterrupted run, restored in
    memory and from a file into a freshly reset environment. The base ends within a millimetre
    of the uninterrupted run's; the states are not bit-identical (spec, Phase 6 development
    log), which is why a reference trace is one run from reset."""
    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.lemon_tart_skill_oracle import digest

    sk = fresh
    env = sk.raw_env
    sk.targets.visible = lambda key: True
    door = env.living_room_door()
    _pose_python_state(env)
    for _ in range(3):
        env.step(np.zeros(env.action_dim))
    path = tmp_path / "start.pkl"
    ck.save(path, env, sk)

    def segment(skills):
        steps, latched = [0], {}
        raw = env.step

        def counted(a):
            out = raw(a)
            steps[0] += 1
            for k, v in env.evaluator_state()["milestones"].items():
                if v and k not in latched:
                    latched[k] = steps[0]
            return out

        env.step = counted
        try:
            said = _run(skills, "pass", ("door", door))
        finally:
            del env.step
        return said, latched, digest(env), _python_state(env), np.array(env.base_xy())

    said, latched, _, state, qpos = segment(sk)
    assert sk.last_error is None, sk.last_error
    assert "living_room_found" in latched
    ck.load(path, env, sk)
    said2, latched2, final2, state2, qpos2 = segment(sk)
    assert (said2, latched2) == (said, latched)
    assert np.abs(qpos2 - qpos).max() < 1e-3
    assert all(_same(state2[k], state[k]) for k in ("mixer", "contype", "eq", "rgba"))
    env.reset()
    sk3 = type(sk)(env)
    sk3.targets.visible = lambda key: True
    ck.load(path, env, sk3)
    said3, latched3, _, _, qpos3 = segment(sk3)
    assert (said3, latched3) == (said, latched)
    assert np.abs(qpos3 - qpos).max() < 1e-3
