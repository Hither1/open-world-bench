"""Per-milestone efficiency (owb/bench/milestones.py) in the kitchen runners
(owb/scripts/lemon_tart_model.py, owb/scripts/guest_dessert_model.py) and the common interface,
mirroring tests/test_milestone_efficiency.py with scripted clients only (no model is called).

The middle-interface clients replay the first calls of a verified middle oracle trace as model
decisions, so the first milestone really latches (lemon tart: recipe_stowed at call 11; guest
dessert: living_room_found at call 18), and `--stop-after-milestones 1` ends the run with
milestone_target_reached. The low-level and skills runs check the same plumbing with a milestone
injected into the evaluator state after a fixed simulated time (the replay sees the same)."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEMON_MIDDLE = ROOT / "assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1"
GUEST_MIDDLE = ROOT / "assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1"


def _rows(trace):
    with gzip.open(trace / "actions.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _first_latch(trace):
    return json.loads((trace / "checkpoints.json").read_text())["checkpoints"][1]


class TraceClient:
    """Responses-shaped stand-in that answers with the recorded calls of a middle oracle trace
    (same action, same repeat), then waits. `usage`: the token counts each response reports, or
    None for a transport that reports none (unmetered)."""
    timeout = 1

    def __init__(self, trace, usage=None):
        self.responses = self
        self.rows = _rows(trace)
        self.usage = usage
        self.n = 0

    def create(self, **request):
        self.n += 1
        if self.n <= len(self.rows):
            row = self.rows[self.n - 1]
            a = row["action"]
            payload = dict(move=[float(a["move"][0]), float(a["move"][1])], turn=float(a["look"][0]),
                           command=a["command"], target=int(a["target"]), option=int(a["option"]),
                           repeat=int(row["repeat"]))
        else:
            payload = dict(move=[0, 0], turn=0, command="none", target=0, option=0, repeat=1)
        payload["memory"] = f"call {self.n}"
        reported = dict(self.usage or {})
        usage = SimpleNamespace(input_tokens=reported.get("input_tokens", 0),
                                output_tokens=reported.get("output_tokens", 0), model_dump=lambda: reported)
        return SimpleNamespace(id=f"trace-{self.n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


def _check_run(folder, summary, *, milestone, steps=None, decisions=None, metered):
    from owb.bench import checkpoint_report as CR

    data = json.loads((folder / "milestones.json").read_text())
    verification = json.loads((folder / "verification.json").read_text())
    assert summary["stop_reason"] == "milestone_target_reached"
    assert verification["replay_verified"] and "milestones_sha256" in verification
    assert data["completed_ids"] == [milestone] and len(data["entries"]) == 1
    entry = data["entries"][0]
    assert entry["milestone"] == milestone and entry["index"] == entry["gained_index"] == 1
    cum = entry["cumulative"]
    assert cum == entry["delta"]
    if steps is not None:
        assert cum["steps"] == steps
    if decisions is not None:
        assert cum["decisions"] == decisions
    assert cum["wall_seconds"] >= 0 and cum["simulated_seconds"] > 0
    assert entry["interface_actions"] >= 1
    assert summary["milestone_trace"] == data["entries"]
    assert summary["milestone_efficiency"]["milestones_gained"] == 1
    if metered:
        assert cum["input_tokens"] == 10 * cum["decisions"] and cum["output_tokens"] == 5 * cum["decisions"]
        assert cum["total_tokens"] == cum["all_tokens"] == 15 * cum["decisions"]
        assert summary["total_tokens"] == 15 * summary["model_decisions"]
    else:  # unmetered: None, never 0
        for key in ("input_tokens", "output_tokens", "total_tokens", "all_tokens", "memory_llm_calls"):
            assert cum[key] is None and data["totals"][key] is None
        assert summary["input_tokens"] is None and summary["total_tokens"] is None
    assert cum["memory_llm_calls"] is None  # no memory LLM in these runners
    # the grouped report reads the kitchen runs like the worlds'
    config = json.loads((folder / "config.json").read_text())
    row = CR.row(folder, config, summary)
    assert row["scored"] and row["reached_target"] and row["gained"] == 1
    assert row["first_milestone_steps"] == cum["steps"]
    return data, entry


def test_latch_events_and_env_milestone_info():
    from owb.bench.milestones import env_milestone_info, latch_events, latched_milestones

    flags = dict(a=True, b=False, c=True)
    assert latched_milestones(flags) == ["a", "c"]
    assert latch_events(flags, {"a"}) == [dict(type="milestone_complete", milestone="c")]
    native = SimpleNamespace(info=dict(milestones=flags), elapsed=1.5)
    assert env_milestone_info(SimpleNamespace(native=native)) == (3, ["a", "c"], 1.5)


def test_lemon_middle_first_milestone_metered(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_model import run, verify_run

    latch = _first_latch(LEMON_MIDDLE)
    folder = tmp_path / "ep"
    summary = run(folder, TraceClient(LEMON_MIDDLE, usage=dict(input_tokens=10, output_tokens=5)), seed=1,
                  model="trace", transport="test", interface="middle", stop_after=1, max_calls=40)
    assert summary["model_decisions"] == latch["call"]
    data, entry = _check_run(folder, summary, milestone="recipe_stowed", steps=latch["control_steps"],
                             decisions=latch["call"], metered=True)
    # the oracle's own segment is the reference: the same calls take the same control steps
    assert entry["reference_segment_actions"] == latch["control_steps"]
    assert entry["step_ratio_to_reference"] == 1.0
    assert entry["interface_actions"] == latch["decisions"]
    config = json.loads((folder / "config.json").read_text())
    assert config["milestone_reference_trace"].endswith("lemon-tart-middle-v1/middle-oracle-seed-1")
    # a tampered milestone trace fails the replay check
    data["entries"][0]["cumulative"]["steps"] += 1
    (folder / "milestones.json").write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="Milestone trace differs"):
        verify_run(folder)


def test_guest_middle_first_milestone_unmetered(tmp_path):
    pytest.importorskip("robocasa")
    from owb.scripts.guest_dessert_model import run

    latch = _first_latch(GUEST_MIDDLE)
    folder = tmp_path / "ep"
    summary = run(folder, TraceClient(GUEST_MIDDLE), seed=1, model="trace", transport="test",
                  interface="middle", stop_after=1, max_calls=40)
    assert summary["model_decisions"] == latch["call"]
    _, entry = _check_run(folder, summary, milestone="living_room_found", steps=latch["control_steps"],
                          decisions=latch["call"], metered=False)
    assert entry["step_ratio_to_reference"] == 1.0


def _inject(monkeypatch, cls, name, after_seconds):
    """Report milestone `name` as latched once the simulation is `after_seconds` past reset."""
    original = cls.evaluator_state

    def evaluator_state(self):
        state = original(self)
        t0 = getattr(self, "_test_t0", None)
        if t0 is None:
            t0 = self._test_t0 = float(self.sim.data.time)
        if float(self.sim.data.time) - t0 >= after_seconds:
            state = dict(state, milestones=dict(state["milestones"], **{name: True}))
        return state

    monkeypatch.setattr(cls, "evaluator_state", evaluator_state)


class PrimitiveClient:
    """Low level: the base forward; skills: wait. No usage reported."""
    timeout = 1

    def __init__(self, skills=False):
        self.responses = self
        self.skills = skills
        self.n = 0

    def create(self, **request):
        self.n += 1
        if self.skills:
            payload = dict(skill="wait", target=0, destination=0, direction="none")
        else:
            payload = dict(arm_move=[0, 0, 0], arm_rotate=[0, 0, 0], torso=0.0, base=[0.3, 0, 0],
                           gripper="open", repeat=3)
        payload["memory"] = f"call {self.n}"
        usage = SimpleNamespace(input_tokens=0, output_tokens=0, model_dump=lambda: {})
        return SimpleNamespace(id=f"p-{self.n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


@pytest.mark.parametrize("task,interface", [("lemon", "low_level"), ("lemon", "skills"),
                                            ("guest", "low_level"), ("guest", "skills")])
def test_stop_after_milestones_low_level_and_skills(tmp_path, monkeypatch, task, interface):
    pytest.importorskip("robocasa")
    if task == "lemon":
        from owb.scripts.lemon_tart_model import run
        from owb.tasks.lemon_tart_env import LemonTart as cls
        name = "recipe_stowed"
    else:
        from owb.scripts.guest_dessert_model import run
        from owb.tasks.guest_dessert_env import GuestDessert as cls
        name = "living_room_found"
    _inject(monkeypatch, cls, name, 0.5)
    folder = tmp_path / "ep"
    summary = run(folder, PrimitiveClient(skills=interface == "skills"), seed=1, model="scripted",
                  transport="test", interface=interface, stop_after=1, max_calls=10, max_actions=400)
    _check_run(folder, summary, milestone=name, metered=False)


def test_common_interface_reports_kitchen_latches_as_events():
    """owb.make_env: the lemon tart's milestones come out as milestone_complete events in the call
    that latches them (for owb run's milestones.json), and env_milestone_info knows the 21."""
    pytest.importorskip("robocasa")
    from owb.bench.framework import neutral_action
    from owb.bench.milestones import env_milestone_info
    from owb.scripts import middle_checkpoints as mc

    latch = _first_latch(LEMON_MIDDLE)
    rows = _rows(LEMON_MIDDLE)[:latch["call"]]
    with mc.make_env(1) as env:
        env.reset(seed=1)
        assert env_milestone_info(env)[:2] == (21, [])
        events = []
        for row in rows:
            _, _, info = mc.step_row(env, row, neutral_action)
            events.append([e for e in info["events"] if e["type"] == "milestone_complete"])
        assert events[-1] == [dict(type="milestone_complete", milestone="recipe_stowed")]
        assert not any(events[:-1])
        assert env_milestone_info(env)[:2] == (21, ["recipe_stowed"])
        _, _, info = mc.step_row(env, dict(rows[0], repeat=1), neutral_action)
        assert not [e for e in info["events"] if e["type"] == "milestone_complete"]  # once only
