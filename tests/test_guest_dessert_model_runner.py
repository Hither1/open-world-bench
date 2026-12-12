"""Guest-dessert model runner (owb/scripts/guest_dessert_model.py) with scripted policies only:
no model API or CLI is called. Short low-level and skill episodes are logged and replayed from
reset; the requests carry only the allowlisted observation."""
import json
from types import SimpleNamespace

import pytest

LEAKS = ("milestone", "homes", "knob_order", "wrong_opens", "stack_", "guest_dessert", "living room\": ", "seat_",
         "orders", "door_left\"", "session_break")


def test_skills_and_native_budgets_are_twice_the_verified_skill_oracle():
    """calls, primitives (= the native budget) and control steps: 2x the committed seed-1 trace."""
    import gzip
    from pathlib import Path

    from owb.bench.baselines import guest_dessert_skills_full as gsf
    from owb.bench.tasks import GUEST_DESSERT_NATIVE_BUDGET
    from owb.tasks.guest_dessert_bench import NATIVE_MAX_STEPS

    trace = Path(__file__).resolve().parents[1] / "assets/evaluation/guest-dessert-v1/skill-oracle-seed-1"
    summary = json.loads((trace / "summary.json").read_text())
    with gzip.open(trace / "actions.jsonl.gz", "rt") as f:
        rows = sum(1 for line in f if line.strip())
    assert summary["success"] and summary["milestones_completed"] == 30
    assert gsf.BUDGET["calls"] == 2 * rows == 590
    assert gsf.BUDGET["control_steps"] == 2 * summary["control_steps"] == 422312
    assert gsf.BUDGET["primitives"] == GUEST_DESSERT_NATIVE_BUDGET == NATIVE_MAX_STEPS == 2 * summary["control_steps"] // 4
    assert gsf.BUDGET["wall_seconds"] > 422312 * 0.071 + 590 * 22  # a safety cap, not the budget


class FakeClient:
    """Responses-shaped stand-in: base forward, close, open."""
    timeout = 1

    def __init__(self):
        self.responses = self
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        n = len(self.requests)
        payload = dict(arm_move=[0, 0, 0], arm_rotate=[0, 0, 0], torso=0.5 if n == 1 else 0.0,
                       base=[0.5, 0, 0.3] if n == 1 else [0, 0, 0], gripper="close" if n == 2 else "open",
                       repeat=2, memory=f"decision {n}")
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, model_dump=lambda: {})
        return SimpleNamespace(id=f"fake-{n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


class FakeSkillClient(FakeClient):
    """rotate, open target 1 (an item: refused), pass through target door 9999 (invalid id)."""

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


def test_parser_has_the_lemon_tart_options_and_a_scripted_transport():
    from owb.scripts import guest_dessert_model as gm
    from owb.scripts import lemon_tart_model  # noqa: F401  (same options)

    p = gm.parser()
    opts = {a.dest for a in p._actions}
    assert {"output", "interface", "seed", "transport", "account_home", "executable", "model", "effort", "max_calls",
            "max_actions", "wall_seconds", "timeout", "memory_chars", "stop_after_milestones", "session_break",
            "wm_window"} <= opts
    from owb.bench.tasks import GUEST_DESSERT_NATIVE_BUDGET

    args = p.parse_args(["--output", "x"])
    assert args.interface == "middle" and args.max_actions is None  # middle is the default
    assert gm.budgets("low_level")[1] == GUEST_DESSERT_NATIVE_BUDGET  # the native budget, not 5000
    from owb.bench.baselines import guest_dessert_skills_full as gsf
    s = gsf.BUDGET  # the skills budgets: 2x the verified skill oracle, as the lemon tart's
    assert gm.budgets("skills")[:4] == (s["calls"], s["primitives"], s["control_steps"], s["wall_seconds"])
    from owb.bench.baselines import guest_dessert_interact as gdi
    b = gdi.BUDGET  # the middle budgets exist: every transport runs on them
    for transport in ("claude", "scripted"):
        assert gm.budgets("middle", transport)[:4] == (b["calls"], b["decisions"], b["control_steps"],
                                                       b["wall_seconds"])
    transport = next(a for a in p._actions if a.dest == "transport")
    assert set(transport.choices) == {"claude", "codex", "openai", "scripted"}
    assert p.parse_args(["--output", "x", "--wm-window", "4096"]).wm_window == {"decisions": 4096}
    assert p.parse_args(["--output", "x", "--wm-window", "decisions=4096,seconds=600"]).wm_window == {
        "decisions": 4096, "seconds": 600.0}
    with pytest.raises(SystemExit):
        p.parse_args(["--output", "x", "--wm-window", "tokens=5"])
    args = p.parse_args(["--output", "x", "--transport", "scripted", "--interface", "skills"])
    assert isinstance(gm.make_client(args), gm.ScriptedClient)
    with pytest.raises(SystemExit):  # a scripted run cannot be labelled with a model's name
        gm.main(["--output", "x", "--transport", "scripted", "--model", "claude-fable-5-2"])


def test_short_low_level_episode_replays(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.guest_dessert_model import run

    client = FakeClient()
    summary = run(tmp_path / "ep", client, seed=1, model="fake", max_calls=3, max_actions=20, transport="fake",
                  interface="low_level")
    assert summary["stop_reason"] == "model_decision_limit" and summary["score_available"]
    assert summary["required"] == 30 and summary["evaluator"]["memory"]["WM-GD1"]["first_attempt_correct"] is None
    verification = json.loads((tmp_path / "ep" / "verification.json").read_text())
    assert verification["replay_verified"]
    request = json.loads((tmp_path / "ep" / "requests" / "0001.json").read_text())
    sent = json.dumps(request)
    for leak in LEAKS:
        assert leak not in sent, leak
    text = request["observation"]["text"]
    assert text["room"] == "kitchen" and text["time_of_day"] == "morning" and text["name_card"] is None
    assert text["recipe"] is None
    feedback = json.loads((tmp_path / "ep" / "requests" / "0003.json").read_text())["observation"]["text"]["feedback"]
    assert "gripper closes" in feedback
    config = json.loads((tmp_path / "ep" / "config.json").read_text())
    assert config["information_condition"] == "observation_only" and config["world"] == "guest_dessert"


def test_short_skill_episode_replays(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.guest_dessert_model import run

    client = FakeSkillClient()
    summary = run(tmp_path / "ep", client, seed=1, model="fake", max_calls=3, max_actions=400,
                  transport="fake", interface="skills")
    assert summary["stop_reason"] == "model_decision_limit"
    config = json.loads((tmp_path / "ep" / "config.json").read_text())
    assert config["information_condition"] == "assisted_skills" and not config["observation_only"]
    assert json.loads((tmp_path / "ep" / "verification.json").read_text())["replay_verified"]
    request = json.loads((tmp_path / "ep" / "requests" / "0001.json").read_text())
    assert '"pass"' in json.dumps(client.requests[0], default=str)  # pass(door) is in the skill schema
    targets = request["observation"]["targets"]
    assert targets and all(": " in t for t in targets)
    sent = json.dumps(request)
    for leak in ("stack_", "cab_", "homes", "milestone", "knob_order", "guest_dessert"):
        assert leak not in sent, leak
    third = json.loads((tmp_path / "ep" / "requests" / "0003.json").read_text())
    assert "open:" in third["observation"]["text"]["feedback"]  # the refused open is reported


def test_cli_dry_run_with_the_scripted_transport(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.guest_dessert_model import main

    main(["--output", str(tmp_path), "--transport", "scripted", "--max-calls", "2", "--max-actions", "8",
          "--session-break", "--interface", "low_level"])
    folder = tmp_path / "guest-dessert-low-level-seed-1"
    results = json.loads((tmp_path / "results.json").read_text())
    assert results[0]["stop_reason"] == "model_decision_limit" and results[0]["model_decisions"] == 2
    assert json.loads((folder / "verification.json").read_text())["replay_verified"]
    config = json.loads((folder / "config.json").read_text())
    assert config["transport"] == "scripted" and config["session_break"] is True
    # recorded as scripted everywhere, never under a real model's name
    summary = json.loads((folder / "summary.json").read_text())
    for record in (config, summary, results[0]):
        assert record["model"] == "scripted", record["model"]
    assert summary["transport"] == results[0]["transport"] == "scripted"


def test_cli_middle_dry_run_with_the_scripted_transport(tmp_path):
    """The default interface: scripted turn, drive, a take on an unknown id (the unified refusal);
    replayed from reset through a fresh GuestMiddleInterface."""
    pytest.importorskip("robocasa")
    from owb.bench.baselines import lemon_tart_interact as lti
    from owb.scripts.guest_dessert_model import main

    main(["--output", str(tmp_path), "--transport", "scripted", "--max-calls", "3"])
    folder = tmp_path / "guest-dessert-middle-seed-1"
    results = json.loads((tmp_path / "results.json").read_text())
    assert results[0]["stop_reason"] == "model_decision_limit" and results[0]["model_decisions"] == 3
    assert results[0]["interface"] == "middle" and results[0]["model"] == "scripted"
    assert results[0]["primitive_actions"] == 4  # the first decision's repeat 2 ran twice
    assert json.loads((folder / "verification.json").read_text())["replay_verified"]
    config = json.loads((folder / "config.json").read_text())
    assert config["information_condition"] == "assisted_interactions" and config["interactions_resolved_by_rule"]
    assert config["action_interface"] == "middle"
    guide = (folder / "control-guide.txt").read_text()
    assert "three rooms" in guide and "placemat" in guide and "room door" in guide
    first = json.loads((folder / "requests" / "0001.json").read_text())
    obs = first["observation"]
    assert obs["text"]["room"] == "kitchen" and obs["text"]["time_of_day"] == "morning"
    assert obs["targets"]["within_reach"] or obs["targets"]["in_view"]
    sent = json.dumps(first)
    for leak in LEAKS:
        assert leak not in sent, leak
    rows = [json.loads(r) for r in (folder / "actions.jsonl").read_text().splitlines()]
    assert rows[-1]["action"]["command"] == "take" and rows[-1]["feedback"] == [f"take: {lti.FAR}"]
