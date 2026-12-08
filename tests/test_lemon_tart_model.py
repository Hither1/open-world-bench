"""Lemon-tart model runner: action contract, observation allowlist, and a short replayed episode."""
import json
from types import SimpleNamespace

import pytest

from owb.bench.baselines import lemon_tart_model as ltm


def good(**over):
    payload = dict(arm_move=[0.5, 0, -0.2], arm_rotate=[0, 0, 0], torso=0.0, base=[0, 0, 0],
                   gripper="open", repeat=3, memory="note")
    payload.update(over)
    return payload


def test_decode_accepts_valid_action():
    action, repeat = ltm.decode(good())
    assert repeat == 3 and action["gripper"] == "open" and action["arm_move"] == [0.5, 0.0, -0.2]


@pytest.mark.parametrize("bad", [
    dict(arm_move=[2, 0, 0]), dict(arm_move=[0, 0]), dict(torso=float("nan")), dict(gripper="grasp"),
    dict(repeat=0), dict(repeat=ltm.MAX_REPEAT + 1), dict(repeat=2.0), dict(memory="x" * 7000),
    dict(arm_move=[True, 0, 0]),
])
def test_decode_rejects_invalid_actions(bad):
    with pytest.raises(ValueError):
        ltm.decode(good(**bad))


def test_decode_rejects_extra_fields():
    with pytest.raises(ValueError):
        ltm.decode(dict(good(), target=3))


def test_schema_matches_decoder_fields():
    s = ltm.schema()
    assert set(s["required"]) == set(good()) and s["additionalProperties"] is False


def test_describe_is_an_allowlist():
    obs = dict(rgb=None, proprio={"holding": False}, feedback="nothing felt or heard", recipe=None,
               simulated_seconds=1.234, milestones={"recipe_stowed": True}, homes={"flour": "drawer"},
               info={"lemon_tart": {}}, env=object())
    out = ltm.describe(obs)
    assert set(out) == {"text", "proprio", "simulated_seconds"}
    assert "milestones" not in json.dumps(out) and "drawer" not in json.dumps(out)


def test_guide_does_not_state_the_procedure_or_order():
    text = ltm.GUIDE.lower()
    for word in ("function", "temperature", "whisk", "dishwasher", "fridge", "milestone"):
        assert word not in text


class FakeClient:
    """Responses-shaped stand-in: closes the gripper, then reaches forward."""
    timeout = 1

    def __init__(self):
        self.responses = self
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        n = len(self.requests)
        # drive the base and the torso too: robosuite edits the action array in place, and a
        # log written after env.step only diverged once the base moved
        payload = good(gripper="close" if n == 2 else "open", repeat=2, memory=f"decision {n}",
                       base=[-0.6, 0, 0.6] if n == 1 else [0, 0, 0], torso=0.5 if n == 1 else 0.0)
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, model_dump=lambda: {})
        return SimpleNamespace(id=f"fake-{n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


def test_short_episode_replays(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_model import run
    client = FakeClient()
    summary = run(tmp_path / "ep", client, seed=1, model="fake", max_calls=3, max_actions=20, transport="fake",
                  interface="low_level")
    assert summary["stop_reason"] == "model_decision_limit" and summary["score_available"]
    verification = json.loads((tmp_path / "ep" / "verification.json").read_text())
    assert verification["replay_verified"]
    request = json.loads((tmp_path / "ep" / "requests" / "0001.json").read_text())
    sent = json.dumps(request)
    for leak in ("milestone", "homes", "knob_order", "wrong_opens", "stack_"):
        assert leak not in sent
    assert request["observation"]["text"]["recipe"] is None  # the card starts shut away
    feedback = json.loads((tmp_path / "ep" / "requests" / "0003.json").read_text())["observation"]["text"]["feedback"]
    assert "gripper closes" in feedback


# ---- assisted-skill interface ----

def test_skill_decode_and_schema():
    from owb.bench.baselines import lemon_tart_skills as lts
    payload = dict(skill="open", target=12, destination=0, direction="none", memory="m")
    action, repeat = lts.decode(payload)
    assert repeat == 1 and action == dict(skill="open", target=12, destination=0, direction="none")
    assert set(lts.schema()["required"]) == set(payload)
    for bad in (dict(skill="teleport"), dict(target=-1), dict(target=1.0), dict(direction="sideways")):
        with pytest.raises(ValueError):
            lts.decode(dict(payload, **bad))


def test_skill_guide_does_not_state_the_procedure_or_order():
    from owb.bench.baselines import lemon_tart_skills as lts
    text = lts.GUIDE.lower()
    for word in ("function", "temperature", "milestone", "in this order", "first open"):
        assert word not in text


class FakeSkillClient(FakeClient):
    """Rotates, then tries to open target 1 (an item: refused), then waits."""

    def create(self, **request):
        self.requests.append(request)
        n = len(self.requests)
        payload = [dict(skill="rotate", target=0, destination=0, direction="left"),
                   dict(skill="open", target=1, destination=0, direction="none"),
                   dict(skill="wait", target=0, destination=0, direction="none")][(n - 1) % 3]
        payload["memory"] = f"decision {n}"
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, model_dump=lambda: {})
        return SimpleNamespace(id=f"fake-{n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


def test_short_skill_episode_replays(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_model import run
    summary = run(tmp_path / "ep", FakeSkillClient(), seed=1, model="fake", max_calls=3, max_actions=400,
                  transport="fake", interface="skills")
    assert summary["stop_reason"] == "model_decision_limit"
    config = json.loads((tmp_path / "ep" / "config.json").read_text())
    assert config["information_condition"] == "assisted_skills" and not config["observation_only"]
    assert json.loads((tmp_path / "ep" / "verification.json").read_text())["replay_verified"]
    request = json.loads((tmp_path / "ep" / "requests" / "0001.json").read_text())
    targets = request["observation"]["targets"]
    assert targets and all(": " in t for t in targets)
    sent = json.dumps(request)
    for leak in ("stack_", "cab_", "homes", "milestone", "knob_order"):
        assert leak not in sent
    third = json.loads((tmp_path / "ep" / "requests" / "0003.json").read_text())
    assert "open:" in third["observation"]["text"]["feedback"]  # the refused open is reported
