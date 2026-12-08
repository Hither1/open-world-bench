"""The lemon tart's middle interface (the default): contract, rules, leaks, and the common interface."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from owb.bench.baselines import lemon_tart_interact as lti


def good(**over):
    payload = dict(move=[0.5, -0.25], turn=0.5, command="none", target=0, option=0, repeat=3, memory="note")
    payload.update(over)
    return payload


# ---- the action contract (no simulator) ----

def test_decode_maps_move_and_turn_to_the_robot_convention():
    action, repeat = lti.decode(good())
    # move right is the robot's -left; turn right is its -yaw
    assert repeat == 3 and action == dict(base=[0.5, 0.25, -0.5], command="none", target=0, option=0)


@pytest.mark.parametrize("bad", [
    dict(move=[2, 0]), dict(move=[0]), dict(turn=float("nan")), dict(command="teleport"), dict(target=-1),
    dict(target=512), dict(target=1.0), dict(option=4), dict(repeat=0), dict(repeat=lti.MAX_REPEAT + 1),
    dict(memory="x" * 7000), dict(move=[True, 0]),
])
def test_decode_rejects_invalid_actions(bad):
    with pytest.raises(ValueError):
        lti.decode(good(**bad))


@pytest.mark.parametrize("command", [c for c in lti.COMMANDS if c != "none"])
def test_only_none_may_repeat(command):
    with pytest.raises(ValueError, match="repeat"):
        lti.decode(good(command=command, target=3, repeat=2))
    action, repeat = lti.decode(good(command=command, target=3, repeat=1))
    assert repeat == 1 and action["command"] == command


def test_schema_matches_decoder_fields():
    s = lti.schema()
    assert set(s["required"]) == set(good()) and s["additionalProperties"] is False
    assert s["properties"]["command"]["enum"] == list(lti.COMMANDS) and len(lti.COMMANDS) == 12


def test_describe_is_an_allowlist():
    obs = dict(rgb=None, proprio={"base_odometry": [0, 0, 0], "holding": None, "secret": 1},
               feedback="nothing felt or heard", recipe=None, simulated_seconds=1.234,
               targets={"within_reach": ["3: drawer"], "in_view": [], "homes": ["flour: cab_1"]},
               milestones={"recipe_stowed": True}, homes={"flour": "drawer"}, info={"lemon_tart": {}}, env=object())
    out = lti.describe(obs)
    assert set(out) == {"text", "proprio", "targets", "simulated_seconds"}
    assert set(out["proprio"]) == {"base_odometry", "holding"} and set(out["targets"]) == {"within_reach", "in_view"}
    sent = json.dumps(out)
    for leak in ("milestone", "homes", "cab_", "secret"):
        assert leak not in sent


def test_guide_does_not_state_the_procedure_or_order():
    text = lti.GUIDE.lower()
    for word in ("function", "temperature", "milestone", "in this order", "first open", "belong", "home"):
        assert word not in text


def test_common_commands_are_appended_with_a_schema_bump():
    from owb.bench.framework import COMMANDS, LEMON_TART_COMMANDS, SCHEMA_VERSION, TASK_COMMANDS
    assert SCHEMA_VERSION == 6
    assert LEMON_TART_COMMANDS == lti.COMMANDS and set(LEMON_TART_COMMANDS) <= set(COMMANDS)
    # earlier indices are unchanged: the schema-5 commands end with "whistle", and the new ones follow it
    assert COMMANDS.index("whistle") == COMMANDS.index("open") - 1
    assert COMMANDS[-10:] == ("open", "close", "put", "pour", "cut", "stir", "tip", "press", "turn", "slide")
    assert TASK_COMMANDS[-10:] == COMMANDS[-10:] and COMMANDS.index("take") < COMMANDS.index("whistle")


# ---- the rules (simulator) ----

@pytest.fixture(scope="module")
def oracle():
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_middle_oracle import Oracle
    o = Oracle(1, verbose=False)
    yield o
    o.env.close()


def stand(o, key, test=None, max_y=None):
    x, y = o.stance(key, test, max_y)
    o.ui.teleport_base(x, y, math.pi / 2)
    o.ui._steps(2)


def act(o, command, key=None, option=0, tid=None):
    tid = o.ui.targets.ids[key] if tid is None else tid
    return o.ui.step(dict(base=[0.0, 0.0, 0.0], command=command, target=tid, option=option))


def test_listing_names_no_fixture_or_home(oracle):
    ui = oracle.ui
    listing = ui.targets.listing()
    lines = listing["within_reach"] + listing["in_view"]
    assert lines and all(": " in t and t.split(": ")[0].isdigit() for t in lines)
    sent = json.dumps(ui.observation([]), default=str)
    for leak in ("stack_", "cab_", "main_group", "homes", "milestone", "knob_order", "function", "temperature"):
        assert leak not in sent


def test_unified_refusal(oracle):
    o, ui = oracle, oracle.ui
    far = ("item", "sugar")  # behind a shut cabinet door, metres away
    for tid in (0, 999, ui.targets.ids[far], ui.targets.ids[("knob", "time")]):
        said = act(o, "take", tid=tid)
        assert said[0] == "take: out of reach or blocked from here"
        said = act(o, "open", tid=tid)
        assert said[0] == "open: out of reach or blocked from here"


def test_hold_then_act_and_no_home_based_refusal(oracle):
    o, ui, env = oracle, oracle.ui, oracle.env
    fridge, egg, butter = ("fixture", "fridge"), ("item", "egg"), ("item", "butter")
    drawer = ui.storage_key(env.drawers[0].name)  # the egg's home is the fridge: any drawer is not
    stand(o, drawer, test=lambda: ui.door_moves("open", drawer), max_y=-1.35)
    assert act(o, "put", drawer)[0] == "put: the hand is empty"
    assert act(o, "open", drawer)[0].startswith("open: done")
    assert act(o, "open", drawer)[0] == "open: it is already open"
    stand(o, fridge, test=lambda: ui.door_moves("open", fridge))
    assert act(o, "open", fridge)[0].startswith("open: done")
    stand(o, egg, test=lambda: all(ui.targets.reachable(k) for k in (egg, butter, fridge)))
    assert act(o, "take", egg)[0] == "take: done"
    assert ui.holding_label().endswith("egg cup") and not ui.targets.visible(egg)
    assert act(o, "take", butter)[0] == "take: the hand is full"
    assert act(o, "close", fridge)[0] == "close: the hand is full"
    assert act(o, "cut", butter)[0] == "cut: that needs the knife in the hand"
    assert act(o, "pour", butter)[0] == "pour: nothing pours that way"
    # the egg goes into a drawer that is not its home: allowed (no "it does not belong")
    stand(o, drawer, test=lambda: ui.put_slot(drawer))
    said = act(o, "put", drawer)
    assert said[0] == "put: done", said
    assert env.drawers[0].name in ui.stored_in("egg") and ui.held is None
    assert "belong" not in json.dumps(ui.diag.requests)


def test_knob_turns_follow_the_order_with_the_skills_text(oracle):
    o, ui, env = oracle, oracle.ui, oracle.env
    order = list(env.knob_order.order)
    keys = [("knob", k) for k in order]
    stand(o, keys[0], test=lambda: all(ui.targets.reachable(k) for k in keys))
    before = env.knob_state()
    said = act(o, "turn", keys[-1], option=0)  # the last knob first: out of turn
    after = env.knob_state()
    assert said[0] == "turn: the knob would not turn up, and all three knobs went back to off"
    assert after["resets"] == before["resets"] + 1
    assert after["blocked_turns"][order[-1]] == before["blocked_turns"][order[-1]] + 1
    for k in keys:
        assert act(o, "turn", k, option=0)[0] == "turn: done"
    assert all(v >= 0.3 for v in env.knob_state()["values"].values()), env.knob_state()
    said = act(o, "turn", keys[0], option=1)  # the first knob down first: out of turn
    assert said[0] == "turn: the knob would not turn down, and all three knobs went back on"
    assert act(o, "turn", keys[0], option=2)[0] == "turn: turn needs up or down"
    for k in reversed(keys):
        assert act(o, "turn", k, option=1)[0] == "turn: done"
    assert all(v <= 0.05 for v in env.knob_state()["values"].values())


def test_skill_trip_text_matches():
    """The assisted turn skill's text for a wrong turn is the one the middle interface gives."""
    import inspect
    from owb.bench.baselines import lemon_tart_skills as lts
    src = inspect.getsource(lts.Skills.do_turn)
    assert "the knob would not turn {action['direction']}, and all three knobs went {back}" in src
    assert "the knob would not turn {'up' if up else 'down'}, and all three knobs went {back}" in \
        inspect.getsource(lti.MiddleInterface._do_turn)


def test_bumper_stops_a_drive_into_the_fridge(oracle):
    o, ui = oracle, oracle.ui
    p = ui.ctl.base_pos()
    ui.teleport_base(4.50, -1.10, math.pi / 2)  # the start pose: the gripper just short of the fridge
    said = ui.step(dict(base=[1.0, 0.0, 0.0], command="none", target=0, option=0))
    assert said[0] == lti.BUMPED
    assert ui.robot_penetration() < 0.01
    ui.teleport_base(p[0], p[1], math.pi / 2)


def test_bumper_holds_after_a_running_start(oracle):
    """Full speed at the fridge from 0.6 m back: the base gets going, then stops short."""
    ui = oracle.ui
    p, yaw = ui.ctl.base_pos().copy(), ui.ctl.base_yaw()
    ui.teleport_base(4.50, -1.70, math.pi / 2)
    said, worst, ys = [], 0.0, []
    try:
        for _ in range(12):
            said.append(ui.step(dict(base=[1.0, 0.0, 0.0], command="none", target=0, option=0)))
            worst = max(worst, ui.robot_penetration())
            ys.append(float(ui.ctl.base_pos()[1]))
    finally:
        ui.teleport_base(p[0], p[1], yaw)
        ui._steps(2)
    assert not any(lti.BUMPED in s for s in said[:2]) and ys[2] > -1.70 + 0.1  # it got going
    assert any(lti.BUMPED in s for s in said[2:])
    assert worst < 0.01


def test_reach_tiers_follow_the_decided_thresholds(oracle):
    """within_reach: base centre to the target point <= 0.9 m (1.0 m for fixtures), bearing
    within +-60 deg (and a clear camera ray, not tested here); in_view: the rest that is seen."""
    ui = oracle.ui
    t = ui.targets
    assert (lti.REACH, lti.REACH_FIXTURE) == (0.9, 1.0) and lti.BEARING == pytest.approx(math.radians(60))
    item, fixture = ("item", "bowl"), ("fixture", "fridge")
    assert (t.reach(item), t.reach(fixture), t.reach(("knob", "time")), t.reach(("fixture", "oven_rack"))) == \
        (0.9, 1.0, 1.0, 1.0)
    p0, yaw = ui.ctl.base_pos().copy(), ui.ctl.base_yaw()
    try:
        for key, reach in ((item, 0.9), (fixture, 1.0)):
            p = t.point(key)
            for dist, bearing, ok in ((reach - 0.02, 0, True), (reach + 0.02, 0, False), (0.5, 55, True),
                                      (0.5, 65, False), (0.5, -55, True), (0.5, -65, False)):
                a = yaw + math.radians(bearing)
                ui.teleport_base(p[0] - dist * math.cos(a), p[1] - dist * math.sin(a), yaw)
                v = p[:2] - ui.ctl.base_pos()[:2]
                got = math.degrees(lti._wrap(math.atan2(v[1], v[0]) - ui.ctl.base_yaw()))
                assert abs(np.linalg.norm(v) - dist) < 0.005 and abs(got - bearing) < 0.5
                assert t.in_reach(key, p) == ok and t.within_distance(key) == (dist <= reach), (key, dist, bearing)
    finally:
        ui.teleport_base(p0[0], p0[1], yaw)
        ui._steps(2)


def test_listing_tiers_match_the_rules(oracle):
    ui = oracle.ui
    t = ui.targets
    p, yaw = ui.ctl.base_pos().copy(), ui.ctl.base_yaw()
    ui.teleport_base(4.50, -1.10, math.pi / 2)  # the start pose, facing the fridge
    try:
        listing = t.listing()
        ids = {tier: [int(line.split(": ")[0]) for line in lines] for tier, lines in listing.items()}
        assert ids["within_reach"] and ids["in_view"]
        for i in ids["within_reach"]:
            assert t.reachable(t.by_id[i])
        base = ui.ctl.base_pos()[:2]
        for i in ids["in_view"]:
            key = t.by_id[i]
            assert t.visible(key) and not t.in_reach(key)
            assert np.linalg.norm(t.point(key)[:2] - base) <= lti.VIEW_RANGE
        everything = ids["within_reach"] + ids["in_view"]
        assert sorted(everything) == sorted(set(everything)) == sorted(i for i, k in t.by_id.items() if t.visible(k))
    finally:
        ui.teleport_base(p[0], p[1], yaw)
        ui._steps(2)


def test_shut_against_the_robot_is_refused(oracle):
    """A door may not be shut within SHUT_CLEARANCE of the robot (seed 23: a fridge handle shut
    onto the gripper was pulled open again as the robot backed off)."""
    o, ui = oracle, oracle.ui
    fridge = ("fixture", "fridge")
    if not ui.is_open("fridge"):
        stand(o, fridge, test=lambda: ui.door_moves("open", fridge))
        assert act(o, "open", fridge)[0].startswith("open: done")
    stand(o, fridge, test=lambda: ui.door_moves("close", fridge))  # from here the door shuts clear of the robot
    x, y = ui.ctl.base_pos()[:2]
    yaw = ui.ctl.base_yaw()
    q_open = ui.d.qpos[ui._fixture_qadr].copy()
    snap = ui._snapshot()
    ui.bench._door("fridge", False)  # look: where would the shut door be?
    ui.sim.forward()
    close_at = None
    for k in range(1, 60):
        ui.teleport_base(x + 0.01 * k * math.cos(yaw), y + 0.01 * k * math.sin(yaw), yaw)
        if ui._shut_against_robot(q_open):
            close_at = k
            break
    ui._restore(snap)
    assert close_at is not None
    ui.teleport_base(x + 0.01 * close_at * math.cos(yaw), y + 0.01 * close_at * math.sin(yaw), yaw)
    ui._steps(2)
    assert ui.robot_penetration() < lti.CHANGE_DEPTH and ui.targets.reachable(fridge)
    assert act(o, "close", fridge)[0] == "close: something is in the way"
    assert ui.is_open("fridge")
    ui.teleport_base(x, y, yaw)
    ui._steps(2)
    assert act(o, "close", fridge)[0].startswith("close: done") and not ui.is_open("fridge")


def test_press_turn_slide_need_an_empty_hand_and_pour_into_the_tart_pan(oracle):
    o, ui, env = oracle, oracle.ui, oracle.env
    rack, button, knob = ("fixture", "oven_rack"), ("fixture", "oven_button"), ("knob", "time")
    o.oven_open()  # unlocked, opened and the rack slid out, as the oracle does it
    assert ui.is_open("toaster_oven")
    egg, pan = ("item", "egg"), ("item", "tart_pan")
    # the tart pan out on the counter, then the egg cup (wherever the earlier tests left it) in the hand
    for name in ("tart_pan", "egg"):
        for place in sorted(ui.stored_in(name)):
            o.open(place)
    o.take(pan)
    o.put_counter(3.95)
    assert ui.is_out("tart_pan")
    stand(o, egg, test=lambda: ui.targets.reachable(egg))  # (set down at the stance: no long drive)
    assert act(o, "take", egg)[0] == "take: done" and ui.held["name"] == "egg"
    stand(o, button, test=lambda: all(ui.targets.reachable(k) for k in (button, knob, rack)))
    for command, key, option in (("press", button, 0), ("turn", knob, 0), ("slide", rack, 3)):
        assert act(o, command, key, option=option)[0] == f"{command}: the hand is full", command
    # pour: the bowl, the saucepan and (as in the assisted pour skill) the tart pan
    counter = ("fixture", "counter")
    stand(o, pan, test=lambda: ui.targets.reachable(pan) and ui.put_slot(counter))
    before = env.prep.grain_positions()["egg"].copy()
    said = act(o, "pour", pan)
    assert said[0] == "pour: done", said
    after = env.prep.grain_positions()["egg"]
    moved = np.flatnonzero(np.linalg.norm(after - before, axis=1) > 0.01)
    assert len(moved) == int(round(lti.POUR_SHARE["egg"] * len(before)))
    assert ui._in_cup(after[moved], "tart_pan", 0.0).all()
    sensed = ui.sense(fresh=True)["grains"]["egg"]
    assert sensed["bowl"] == 0.0 and sensed["saucepan"] == 0.0  # the tart pan is not a mixing vessel
    # the poured egg travels with the pan
    assert act(o, "put", counter)[0] == "put: done"
    assert act(o, "take", pan)[0] == "take: done"
    ui._steps(4)
    pts = env.prep.grain_positions()["egg"][moved]
    p, R = ui.obj_pose("tart_pan")
    local = (pts - p) @ R
    ui.step(dict(base=[0.0, 0.0, 0.5], command="none", target=0, option=0))
    p2, R2 = ui.obj_pose("tart_pan")
    assert np.allclose((env.prep.grain_positions()["egg"][moved] - p2) @ R2, local, atol=0.01)
    assert act(o, "put", counter)[0] == "put: done" and ui.held is None


def test_door_moves_record_their_cause(oracle):
    """A storage door that opens or shuts without an open/close command counts as "contact"."""
    ui, env = oracle.ui, oracle.env
    diag = ui.diag
    shut = [d.name for d in env.drawers if not ui.is_open(d.name)][0]
    n = len(diag.door_moves)
    snap = ui._snapshot()
    try:
        ui._drawer(shut, True)
        ui.sim.forward()
        env._flow_state_at = None
        diag.after(9000, None)
        assert diag.door_moves[n:] == [dict(decision=9000, place=shut, opened=True, cause="contact")]
        ui._restore(snap)
        diag.after(9001, shut)
        assert diag.door_moves[n + 1] == dict(decision=9001, place=shut, opened=False, cause="interaction")
        assert diag.summary()["door_moves_by_contact"] >= 1
    finally:
        ui._restore(snap)
        del diag.door_moves[n:]
        diag._open = set(ui.sense()["open"])


def test_first_home_approached_is_measured_on_the_restore_trip(oracle):
    """The window opens at tart_out (not at ingredients_out: cooking passes the cabinets all
    the time); a door already beside the base when the trip begins, or one only turned to,
    is not approached until it is opened; the ray is part of the rule."""
    o, ui, env = oracle, oracle.ui, oracle.env
    diag, done = ui.diag, env.tracker.done
    fields = ("first_home_approached", "restore_trip_started", "_trip_close", "first_requested_home",
              "first_door_requested")
    saved = dict(done), {f: getattr(diag, f) for f in fields}
    p, yaw = ui.ctl.base_pos().copy(), ui.ctl.base_yaw()
    place = sorted(ui.env.storage_ids)[0]
    key = ui.storage_key(place)
    try:
        diag.first_home_approached = diag.restore_trip_started = diag._trip_close = None
        done.update(ingredients_out=True, tart_out=False, ingredients_restored=False)
        stand(o, key)
        diag.after(1)
        assert diag.first_home_approached is None and diag.restore_trip_started is None
        done["tart_out"] = True
        diag.after(2)  # the trip begins beside `key`
        assert diag.restore_trip_started == 2 and diag.first_home_approached is None
        x, y = ui.ctl.base_pos()[:2]
        for k, turn in enumerate((1.2, -1.2, 0.0)):  # turning on the spot is not an approach
            ui.teleport_base(x, y, ui.ctl.base_yaw() + turn)
            diag.after(3 + k)
        assert diag.first_home_approached is None
        ui.teleport_base(x, y - 1.2, math.pi / 2)  # backed away: out of reach distance
        diag.after(6)
        assert not ui.targets.within_distance(key) and diag.first_home_approached is None
        ui.teleport_base(x, y, math.pi / 2)  # and come up to it again
        diag.after(7)
        got = diag.first_home_approached
        assert got is not None and got["decision"] == 7 and ui.targets.reachable(ui.storage_key(got["place"]))
        assert got["correct"] == (got["place"] in diag._pending()) and got["by"] == "approach"
        # an open request on the trip before any approach counts as approaching that door
        diag.first_home_approached = None
        diag.request("open", place, 8)
        assert diag.first_home_approached == dict(decision=8, place=place, correct=place in diag._pending(), by="open")
        diag.requests.pop()
    finally:
        done.update(saved[0])
        for f, v in saved[1].items():
            setattr(diag, f, v)
        ui.teleport_base(p[0], p[1], yaw)
        ui._steps(2)


# ---- the runner and the common interface ----

class FakeMiddleClient:
    """Drives forward with repeat 4 (the bumper changes the feedback), then refuses, then waits."""
    timeout = 1

    def __init__(self):
        self.responses = self
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        n = len(self.requests)
        payload = [good(move=[1.0, 0.0], turn=0.0, repeat=4), good(command="take", target=500, repeat=1),
                   good(move=[0.0, 0.0], turn=0.0, repeat=1)][(n - 1) % 3]
        payload["memory"] = f"decision {n}"
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, model_dump=lambda: {})
        return SimpleNamespace(id=f"fake-{n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


def test_short_middle_episode_replays(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_model import run
    summary = run(tmp_path / "ep", FakeMiddleClient(), seed=1, model="fake", max_calls=3, transport="fake")
    assert summary["stop_reason"] == "model_decision_limit" and summary["interface"] == "middle"
    config = json.loads((tmp_path / "ep" / "config.json").read_text())
    assert config["information_condition"] == "assisted_interactions" and not config["observation_only"]
    assert config["action_interface"] == "middle" and config["seconds_per_base_decision"] == pytest.approx(0.2)
    rows = [json.loads(line) for line in (tmp_path / "ep" / "actions.jsonl").read_text().splitlines()]
    # the repeat ran all four decisions although the feedback changed (bumps): it stops on milestones only
    assert [r["decision"] for r in rows] == [1, 1, 1, 1, 2, 3]
    assert rows[4]["feedback"] == ["take: out of reach or blocked from here"]
    assert json.loads((tmp_path / "ep" / "verification.json").read_text())["replay_verified"]
    request = json.loads((tmp_path / "ep" / "requests" / "0001.json").read_text())
    obs = request["observation"]
    assert set(obs) == {"text", "proprio", "targets", "simulated_seconds"}
    sent = json.dumps(request)
    for leak in ("stack_", "cab_", "homes", "milestone", "knob_order", "wrong_opens"):
        assert leak not in sent
    assert "control-guide.txt" in {p.name for p in (tmp_path / "ep").iterdir()}
    assert (tmp_path / "ep" / "control-guide.txt").read_text() == lti.GUIDE


def test_make_env_default_is_the_middle_interface():
    pytest.importorskip("robocasa")
    import owb
    from owb.bench.framework import COMMANDS, CONTROLS, LEMON_TART_COMMANDS, neutral_action
    from owb.bench.tasks import get_task
    from owb.tasks.lemon_tart_bench import NATIVE_MAX_STEPS, LemonTartConfig

    spec = get_task("mobile_manipulation/lemon-tart-v1")
    with owb.make_env(spec.id, seed=7, image_size=(64, 48)) as env:
        obs, info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert env.config.max_steps == spec.max_steps == lti.BUDGET["decisions"]
        assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=1, option=1, vector=0, robot=0)
        assert [c for c, on in zip(COMMANDS, obs["command_mask"]) if on] == sorted(
            LEMON_TART_COMMANDS, key=COMMANDS.index)
        assert "Within reach:" in obs["instruction"] and "Holding: nothing" in obs["instruction"]
        action = neutral_action()
        action["look"][0] = 1.0  # turn right on the spot
        yaw = env.native.base_yaw
        _, _, _, _, info = env.step(action)
        assert info["simulated_seconds"] == pytest.approx(0.2) and env.native.base_yaw < yaw
        action = neutral_action()
        action.update(command=COMMANDS.index("take"), target=500)
        _, _, _, _, info = env.step(action)
        assert info["native"]["feedback"][0] == "take: out of reach or blocked from here"
        action = neutral_action()
        action.update(command=COMMANDS.index("inspect"))
        action["robot"][10] = 1.0
        _, _, _, _, info = env.step(action)
        assert dict(type="action_unavailable", command="inspect") in info["events"]
        assert dict(type="action_unavailable", control="robot") in info["events"]
        assert "interface" in env.native.evaluator_state()
    with owb.make_env(spec.id, seed=7, image_size=(64, 48), native_config=LemonTartConfig(interface="native")) as env:
        obs, _ = env.reset(seed=7)
        assert env.config.max_steps == NATIVE_MAX_STEPS
        assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=0, option=0, vector=0, robot=1)
        assert "Within reach" not in obs["instruction"]


def test_checkpoint_start_hands_over_to_the_middle_interface():
    """The prefix replays in native actions; the middle interface takes over at the checkpoint."""
    pytest.importorskip("robocasa")
    from pathlib import Path
    import owb
    from owb.bench.framework import CONTROLS, neutral_action
    from owb.tasks.lemon_tart_bench import LemonTartConfig

    bank = Path(__file__).resolve().parents[1] / "assets/evaluation/lemon-tart-v1/skill-oracle-seed-7"
    cfg = LemonTartConfig(checkpoint_bank=str(bank), start_milestones=1)
    with owb.make_env("mobile_manipulation/lemon-tart-v1", seed=7, image_size=(64, 48), native_config=cfg) as env:
        obs, info = env.reset(seed=7)
        assert info["native"]["checkpoint"]["milestones"] == 1 and info["task_progress"] == pytest.approx(1 / 21)
        assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=1, option=1, vector=0, robot=0)
        assert "Within reach:" in obs["instruction"]
        ui = env.native.middle
        base, steps = ui.decisions["base"], ui.control_steps
        action = neutral_action()
        action["look"][0] = 1.0
        for _ in range(3):
            _, _, _, _, info = env.step(action)
        assert ui.decisions["base"] == base + 3 and ui.control_steps == steps + 12
        assert info["task_progress"] == pytest.approx(1 / 21)


def test_oracle_records_exact_common_actions():
    """The middle oracle sends float32 common actions; the adapter maps them back to exactly
    what the oracle stepped (so a trace replays through make_env bit for bit)."""
    from owb.bench.framework import COMMANDS, LemonTartAdapter, neutral_action
    from owb.scripts.lemon_tart_middle_oracle import _common, common_action, internal_action
    adapter = SimpleNamespace(middle=True)
    for base, command, target, option in (([0.3, -0.7, 0.123456789], "none", 0, 0), ([0.0, 0.0, 0.0], "turn", 7, 1),
                                          ([-1.0, 1.0, -0.35], "none", 0, 0), ([0.0, 0.0, 0.0], "slide", 40, 2)):
        a = common_action(base, command, target, option)
        common = _common(a, neutral_action)
        assert COMMANDS[common["command"]] == command
        assert LemonTartAdapter.translate(adapter, common) == internal_action(a)
        assert np.allclose(internal_action(a)["base"], base, atol=1e-7)


class FakeRepeatClient(FakeMiddleClient):
    """Turns on the spot with repeat 5, then waits."""

    def create(self, **request):
        self.requests.append(request)
        n = len(self.requests)
        payload = good(move=[0.0, 0.0], turn=0.3, repeat=5) if n == 1 else good(move=[0.0, 0.0], turn=0.0, repeat=1)
        payload["memory"] = f"decision {n}"
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, model_dump=lambda: {})
        return SimpleNamespace(id=f"fake-{n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


def test_repeat_stops_on_a_milestone_latch(tmp_path, monkeypatch):
    """A milestone that latches during a repeat ends it (Wildlands parity); here one is made to
    latch after the second decision of the interface (and again so on the replay)."""
    pytest.importorskip("robocasa")
    from owb.scripts import lemon_tart_model as runner
    real_init, real_milestones = lti.MiddleInterface.__init__, runner.milestones

    def init(self, env, **kw):
        real_init(self, env, **kw)
        env._test_ui = self

    def milestones(env):
        out = real_milestones(env)
        ui = getattr(env, "_test_ui", None)
        if ui is not None and ui.decisions["base"] + ui.decisions["interaction"] >= 2:
            out["recipe_stowed"] = True
        return out

    monkeypatch.setattr(lti.MiddleInterface, "__init__", init)
    monkeypatch.setattr(runner, "milestones", milestones)
    summary = runner.run(tmp_path / "ep", FakeRepeatClient(), seed=1, model="fake", max_calls=2, transport="fake")
    rows = [json.loads(line) for line in (tmp_path / "ep" / "actions.jsonl").read_text().splitlines()]
    assert [r["decision"] for r in rows] == [1, 1, 2]  # repeat 5 stopped after 2 decisions
    config = json.loads((tmp_path / "ep" / "config.json").read_text())
    assert config["max_wall_seconds"] == lti.BUDGET["wall_seconds"] and config["repeat_stops_on"].startswith("milestone")


def test_budgets_are_twice_the_committed_oracle_traces():
    import gzip
    from pathlib import Path
    from owb.bench.tasks import get_task
    root = Path(__file__).resolve().parents[1] / "assets/evaluation/lemon-tart-middle-v1"
    summaries = [json.loads((root / f"middle-oracle-seed-{s}" / "summary.json").read_text()) for s in (1, 7, 19, 23)]
    for s in summaries:
        assert s["success"] and s["milestones_completed"] == 21 and s["refused"] == 0 and s["bumped"] == 0
        verified = json.loads((root / f"middle-oracle-seed-{s['seed']}" / "verification.json").read_text())
        assert verified["verified"]
        with gzip.open(root / f"middle-oracle-seed-{s['seed']}" / "actions.jsonl.gz", "rt") as f:
            assert sum(1 for _ in f) == s["calls"]
    assert lti.BUDGET["calls"] == 2 * max(s["calls"] for s in summaries)
    assert lti.BUDGET["decisions"] == 2 * max(s["decisions"] for s in summaries)
    assert lti.BUDGET["control_steps"] == 2 * max(s["control_steps"] for s in summaries)
    assert get_task("mobile_manipulation/lemon-tart-v1").max_steps == lti.BUDGET["decisions"]
    # the wall-clock cap leaves room for the model: well over the oracle's own wall time per call
    per_call = max(s["wall_seconds"] / s["calls"] for s in summaries)
    assert lti.BUDGET["wall_seconds"] >= lti.BUDGET["calls"] * (2 * per_call + 20)


def test_run_task_labels_the_interface_and_reaches_the_native_control(tmp_path):
    """The suite path records the default (middle) lemon tart as assisted_interactions, and a
    native_config reaches the 12-D control with its own budget; both replay."""
    pytest.importorskip("robocasa")
    from owb.bench import evaluation as E
    from owb.tasks.lemon_tart_bench import NATIVE_MAX_STEPS, LemonTartConfig
    task = "mobile_manipulation/lemon-tart-v1"
    E.run_task(task, tmp_path / "middle", agent="random", seed=7, max_steps=2)
    config = json.loads((tmp_path / "middle" / "config.json").read_text())
    assert config["information_condition"] == "assisted_interactions" and config["action_interface"] == "middle"
    assert config["native_config_override"] is None
    assert json.loads((tmp_path / "middle" / "verification.json").read_text())["replay_verified"]
    with pytest.raises(ValueError, match="between 1 and 3276"):
        E.run_task(task, tmp_path / "too-long", max_steps=3277)
    E.run_task(task, tmp_path / "native", agent="random", seed=7, max_steps=2,
               native_config=LemonTartConfig(interface="native"))
    config = json.loads((tmp_path / "native" / "config.json").read_text())
    assert config["information_condition"] == "native_observation" and config["action_interface"] == "native"
    assert config["native_config_override"]["fields"]["interface"] == "native"
    assert json.loads((tmp_path / "native" / "verification.json").read_text())["replay_verified"]
    assert NATIVE_MAX_STEPS > 3276
    suite = E.load_suite("core-v1")
    entry = [e for e in suite["tasks"] if e["task"] == task][0]
    assert entry["information_condition"] == "assisted_interactions" and entry["action_interface"] == "middle"
