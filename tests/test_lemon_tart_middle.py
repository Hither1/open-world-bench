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
