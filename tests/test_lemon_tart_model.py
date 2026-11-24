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
    summary = run(tmp_path / "ep", client, seed=1, model="fake", max_calls=3, max_actions=20, transport="fake")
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
