"""Per-milestone efficiency tracking across generic, campaign, and report pipelines."""
from dataclasses import dataclass
import json

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pytest

from owb.bench import checkpoint_report as CR
from owb.bench import evaluation as E
from owb.bench.local_eval import LocalActionEvaluator, aggregate_local_eval
from owb.bench.milestones import (MilestoneTracker, aggregate_milestone_efficiency,
                                  extract_usage, vista_token_usage)
from owb.bench.tasks import TaskSpec
from owb.cli import main as cli_main
from owb.env.wildlands_reference import WildlandsReferenceEnv
from owb.scripts.wildlands_model import run as wildlands_run
from test_wildlands_model import Client, payload


@dataclass
class _TinyConfig:
    max_steps: int = 10


class MilestoneTinyEnv(gym.Env):
    """Deterministic env completing M1 at step 2 and M2 at step 5."""
    action_space = spaces.Discrete(2)
    cfg = _TinyConfig()

    def reset(self, *, seed=None, options=None):
        self.steps = 0
        self.elapsed = 0.0
        self.milestones = ["M1", "M2"]
        self.completed = []
        return {"step": np.array([0], dtype=np.float32)}, self._info([])

    def _info(self, events):
        return {
            "success": len(self.completed) == 2,
            "task_progress": len(self.completed) / 2,
            "simulated_seconds": self.elapsed,
            "events": events,
        }

    def step(self, action):
        self.steps += 1
        self.elapsed = round(self.steps * 0.2, 3)
        events = []
        if self.steps == 2:
            self.completed.append("M1")
            events.append({"type": "milestone_complete", "milestone": "M1"})
        elif self.steps == 5:
            self.completed.append("M2")
            events.append({"type": "milestone_complete", "milestone": "M2"})
        terminated = self.steps == 5
        return {"step": np.array([self.steps], dtype=np.float32)}, 1.0, terminated, False, self._info(events)


class MeteredAgent:
    """Custom agent implementing the optional usage() hook with acting + memory tokens."""

    def __init__(self, action_space):
        self.action_space = action_space

    def reset(self, seed):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.memory_llm_calls = 0
        self.memory_input_tokens = 0
        self.memory_output_tokens = 0

    def __call__(self, observation):
        self.calls += 1
        self.input_tokens += 100
        self.output_tokens += 25
        if self.calls % 2 == 0:
            self.memory_llm_calls += 1
            self.memory_input_tokens += 40
            self.memory_output_tokens += 10
        return 0

    def usage(self):
        return dict(
            decisions=self.calls,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            memory_llm_calls=self.memory_llm_calls,
            memory_input_tokens=self.memory_input_tokens,
            memory_output_tokens=self.memory_output_tokens,
        )


def test_tracker_cumulative_delta_checkpoint_and_unmetered_fields():
    tracker = MilestoneTracker(
        required=4,
        start_milestone=1,
        base_steps=50,
        base_simulated_seconds=10.0,
        reference_segments=[dict(actions=5, seconds=1.0), dict(actions=10, seconds=2.0)],
    )
    u1 = extract_usage(decisions=2, input_tokens=200, output_tokens=50,
                       memory_llm_calls=1, memory_input_tokens=80, memory_output_tokens=20)
    added1 = tracker.record_step(
        events=[{"type": "milestone_complete", "milestone": "A02"}],
        steps=60, wall_seconds=3.5, simulated_seconds=12.0, usage=u1,
    )
    assert len(added1) == 1
    e1 = added1[0]
    assert e1["index"] == 2 and e1["gained_index"] == 1
    assert e1["cumulative"]["steps"] == 10 and e1["delta"]["steps"] == 10
    assert e1["cumulative"]["simulated_seconds"] == 2.0 and e1["delta"]["simulated_seconds"] == 2.0
    assert e1["cumulative"]["total_tokens"] == 250 and e1["cumulative"]["memory_total_tokens"] == 100
    assert e1["cumulative"]["all_tokens"] == 350 and e1["delta"]["all_tokens"] == 350
    assert e1["step_ratio_to_reference"] == 2.0

    u2 = extract_usage(decisions=5, input_tokens=500, output_tokens=110,
                       memory_llm_calls=3, memory_input_tokens=180, memory_output_tokens=60)
    tracker.record_step(
        events=[{"type": "milestone_complete", "milestone": "A03"}],
        steps=85, wall_seconds=9.0, simulated_seconds=17.0, usage=u2,
    )
    payload_out = tracker.finish(steps=90, wall_seconds=10.0, simulated_seconds=18.0, usage=u2)
    e2 = payload_out["entries"][1]
    assert e2["index"] == 3 and e2["gained_index"] == 2
    assert e2["cumulative"]["steps"] == 35 and e2["delta"]["steps"] == 25
    assert e2["delta"]["decisions"] == 3 and e2["delta"]["wall_seconds"] == 5.5
    assert e2["delta"]["total_tokens"] == 360 and e2["delta"]["memory_total_tokens"] == 140
    assert e2["delta"]["all_tokens"] == 500 and e2["step_ratio_to_reference"] == 2.5
    assert payload_out["summary"]["mean_per_milestone"]["steps"] == 17.5
    assert payload_out["summary"]["mean_step_ratio_to_reference"] == 2.25

    # Unmetered agent leaves token fields None (never 0).
    unmetered = MilestoneTracker(required=2)
    unmetered.record_step(events=[{"type": "milestone_complete", "milestone": "X1"}],
                          steps=3, wall_seconds=0.5, simulated_seconds=0.6,
                          usage=extract_usage(decisions=3))
    out = unmetered.finish(steps=3, wall_seconds=0.5, simulated_seconds=0.6,
                           usage=extract_usage(decisions=3))
    assert out["entries"][0]["cumulative"]["input_tokens"] is None
    assert out["entries"][0]["cumulative"]["all_tokens"] is None
    assert out["entries"][0]["cumulative"]["memory_llm_calls"] is None


def test_vista_token_usage_helper():
    assert vista_token_usage([]) == (None, None)
    assert vista_token_usage([{"status": "ok"}]) == (None, None)
    reports = [
        {"usage": {"input_tokens": 100, "cache_read_input_tokens": 50, "output_tokens": 20}},
        {"total_input_tokens": 200, "output_tokens": 30},
    ]
    assert vista_token_usage(reports) == (350, 50)


def test_evaluation_records_verifies_and_reports_milestone_efficiency(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(TaskSpec, "make", lambda self, seed=7: MilestoneTinyEnv())
    monkeypatch.setattr(E, "agent_factory", lambda name: MeteredAgent)

    run_dir = tmp_path / "run-full"
    summary = E.run_task("skylands/bridge-v1", run_dir, agent="metered", max_steps=5, seed=7)
    mdata = json.loads((run_dir / "milestones.json").read_text())
    verified = json.loads((run_dir / "verification.json").read_text())

    assert summary["milestones_completed"] == 2 and summary["milestones_required"] == 2
    assert len(mdata["entries"]) == 2
    assert summary["milestone_trace"] == mdata["entries"]
    assert mdata["entries"][0]["milestone"] == "M1" and mdata["entries"][0]["cumulative"]["steps"] == 2
    assert mdata["entries"][0]["cumulative"]["total_tokens"] == 250
    assert mdata["entries"][0]["cumulative"]["memory_llm_calls"] == 1
    assert mdata["entries"][0]["cumulative"]["all_tokens"] == 300
    assert mdata["entries"][1]["milestone"] == "M2" and mdata["entries"][1]["delta"]["steps"] == 3
    assert mdata["entries"][1]["delta"]["total_tokens"] == 375
    assert mdata["entries"][1]["delta"]["memory_llm_calls"] == 1
    assert mdata["entries"][1]["delta"]["all_tokens"] == 425
    assert "milestones_sha256" in verified

    # CLI report prints summary efficiency columns and milestone attainment table.
    cli_main(["report", str(run_dir)])
    stdout = capsys.readouterr().out
    assert "Steps/milestone" in stdout
    assert "Milestone attainment efficiency" in stdout
    assert "| skylands/bridge-v1 | metered | 1 | 1/1 |" in stdout
    assert "| skylands/bridge-v1 | metered | 2 | 1/1 |" in stdout

    # Tampering with milestones.json invalidates both report_runs and verify_task.
    tampered = json.loads((run_dir / "milestones.json").read_text())
    tampered["entries"][0]["cumulative"]["steps"] = 1
    E.write_json(run_dir / "milestones.json", tampered)
    rep = E.report_runs([run_dir])
    assert not rep["groups"] and len(rep["excluded"]) == 1
    with pytest.raises(ValueError, match="Milestone trace differs"):
        E.verify_task(run_dir)


def test_campaign_runner_and_checkpoint_report_milestone_efficiency(tmp_path, monkeypatch):
    monkeypatch.setattr(WildlandsReferenceEnv, "render", lambda _: np.zeros((180, 320, 3), np.uint8))
    ep = tmp_path / "ep1"
    summary = wildlands_run("a", ep, Client([payload(), payload(command="none", repeat=2)]),
                            max_calls=2, max_actions=10, transport="test")
    mdata = json.loads((ep / "milestones.json").read_text())
    vdata = json.loads((ep / "verification.json").read_text())

    assert summary["total_tokens"] == 40
    assert summary["milestone_efficiency"]["milestones_gained"] == 1
    assert len(mdata["entries"]) == 1
    e0 = mdata["entries"][0]
    assert e0["milestone"] == "A01"
    assert e0["cumulative"]["steps"] == 1 and e0["cumulative"]["decisions"] == 1
    assert e0["cumulative"]["input_tokens"] == 10 and e0["cumulative"]["output_tokens"] == 10
    assert e0["cumulative"]["total_tokens"] == 20 and e0["delta"]["total_tokens"] == 20
    assert e0["cumulative"]["wall_seconds"] >= 0.0 and e0["cumulative"]["simulated_seconds"] == pytest.approx(0.2)
    assert "milestones_sha256" in vdata

    # checkpoint_report aggregates and formats per-milestone efficiency cleanly.
    rows = [CR.row(*item) for item in CR.episodes([tmp_path])]
    assert len(rows) == 1 and rows[0]["scored"]
    assert rows[0]["first_milestone_steps"] == 1 and rows[0]["first_milestone_tokens"] == 20
    groups = CR.aggregate(rows)
    assert groups[0]["mean_steps_per_milestone"] == 1.0
    assert groups[0]["mean_tokens_per_milestone"] == 20.0
    table_md = CR.milestone_table(groups)
    assert "Milestone attainment efficiency" in table_md
    assert "| +1 | 1/1 | 1.0 | 1.0 |" in table_md


def test_aggregate_milestone_efficiency_tracks_survivorship_explicitly():
    ep1 = dict(
        entries=[
            dict(index=1, gained_index=1, milestone="A01",
                 cumulative=dict(steps=10, decisions=2, wall_seconds=4.0, simulated_seconds=2.0,
                                 input_tokens=100, output_tokens=20, total_tokens=120,
                                 memory_llm_calls=1, memory_input_tokens=30, memory_output_tokens=10,
                                 memory_total_tokens=40, all_tokens=160),
                 delta=dict(steps=10, decisions=2, wall_seconds=4.0, simulated_seconds=2.0,
                            input_tokens=100, output_tokens=20, total_tokens=120,
                            memory_llm_calls=1, memory_input_tokens=30, memory_output_tokens=10,
                            memory_total_tokens=40, all_tokens=160)),
            dict(index=2, gained_index=2, milestone="A02",
                 cumulative=dict(steps=30, decisions=6, wall_seconds=12.0, simulated_seconds=6.0,
                                 input_tokens=300, output_tokens=60, total_tokens=360,
                                 memory_llm_calls=3, memory_input_tokens=90, memory_output_tokens=30,
                                 memory_total_tokens=120, all_tokens=480),
                 delta=dict(steps=20, decisions=4, wall_seconds=8.0, simulated_seconds=4.0,
                            input_tokens=200, output_tokens=40, total_tokens=240,
                            memory_llm_calls=2, memory_input_tokens=60, memory_output_tokens=20,
                            memory_total_tokens=80, all_tokens=320)),
        ],
        totals=dict(steps=40, decisions=8, wall_seconds=16.0, simulated_seconds=8.0,
                    input_tokens=400, output_tokens=80, total_tokens=480,
                    memory_llm_calls=4, memory_input_tokens=120, memory_output_tokens=40,
                    memory_total_tokens=160, all_tokens=640),
    )
    ep2 = dict(
        entries=[
            dict(index=1, gained_index=1, milestone="A01",
                 cumulative=dict(steps=20, decisions=4, wall_seconds=8.0, simulated_seconds=4.0,
                                 input_tokens=200, output_tokens=40, total_tokens=240,
                                 memory_llm_calls=1, memory_input_tokens=30, memory_output_tokens=10,
                                 memory_total_tokens=40, all_tokens=280),
                 delta=dict(steps=20, decisions=4, wall_seconds=8.0, simulated_seconds=4.0,
                            input_tokens=200, output_tokens=40, total_tokens=240,
                            memory_llm_calls=1, memory_input_tokens=30, memory_output_tokens=10,
                            memory_total_tokens=40, all_tokens=280)),
        ],
        totals=dict(steps=40, decisions=8, wall_seconds=16.0, simulated_seconds=8.0,
                    input_tokens=400, output_tokens=80, total_tokens=480,
                    memory_llm_calls=2, memory_input_tokens=60, memory_output_tokens=20,
                    memory_total_tokens=80, all_tokens=560),
    )
    agg = aggregate_milestone_efficiency([ep1, ep2])
    assert agg["to_milestone"]["1"]["reached_episodes"] == 2
    assert agg["to_milestone"]["1"]["reached_fraction"] == 1.0
    assert agg["to_milestone"]["1"]["mean_cumulative"]["steps"] == 15.0
    assert agg["to_milestone"]["1"]["mean_cumulative"]["all_tokens"] == 220.0
    assert agg["to_milestone"]["2"]["reached_episodes"] == 1
    assert agg["to_milestone"]["2"]["reached_fraction"] == 0.5
    assert agg["to_milestone"]["2"]["mean_cumulative"]["steps"] == 30.0


class HarmfulTinyEnv(gym.Env):
    """Deterministic env that emits survival, resource, mechanism, and control-error events."""
    action_space = spaces.Discrete(2)
    cfg = _TinyConfig()

    def reset(self, *, seed=None, options=None):
        self.steps = 0
        self.elapsed = 0.0
        self.health = 20.0
        self.milestones = ["M1"]
        self.completed = []
        return {"step": np.array([0], dtype=np.float32)}, self._info([])

    def _info(self, events):
        return {
            "success": len(self.completed) == 1,
            "task_progress": float(len(self.completed)),
            "simulated_seconds": self.elapsed,
            "health": self.health,
            "events": events,
        }

    def step(self, action):
        self.steps += 1
        self.elapsed = round(self.steps * 0.2, 3)
        events = []
        if self.steps == 1:
            self.health -= 4.0
            events.append({"type": "fall_damage", "amount": 4.0})
        elif self.steps == 2:
            events.append({"type": "brake_trip", "milestone": "M1"})
            events.append({"type": "action_failed", "reason": "out_of_reach"})
        elif self.steps == 3:
            # Repeating the same mechanism trip tests repeated_harm_events.
            events.append({"type": "brake_trip", "milestone": "M1"})
            events.append({"type": "gear_burned", "item": "torch"})
        elif self.steps == 4:
            self.completed.append("M1")
            events.append({"type": "milestone_complete", "milestone": "M1"})
        terminated = self.steps == 4
        return {"step": np.array([self.steps], dtype=np.float32)}, 0.0, terminated, False, self._info(events)


def test_local_eval_classifies_harmful_events_repeats_and_health_loss():
    ev = LocalActionEvaluator(initial_health=20.0)
    ev.record_step(events=[{"type": "fall_damage", "amount": 4.0}], steps=1,
                   simulated_seconds=0.2, decision=1, milestone="A01", health=16.0)
    ev.record_step(events=[{"type": "brake_trip", "milestone": "A02"},
                           {"type": "action_failed", "reason": "too_far"}],
                   steps=2, simulated_seconds=0.4, decision=2, milestone="A02", health=16.0)
    ev.record_step(events=[{"type": "brake_trip", "milestone": "A02"},
                           {"type": "wm_attempt", "probe": "WM1", "correct": False},
                           {"type": "wm_attempt", "probe": "WM1", "correct": True}],
                   steps=3, simulated_seconds=0.6, decision=3, milestone="A02", health=16.0)
    # Unattributed health loss with no explicit damage event is still caught.
    ev.record_step(events=[], steps=4, simulated_seconds=0.8, decision=4, milestone="A02", health=14.0)
    # Respawn health increase does not add to health_lost.
    ev.record_step(events=[{"type": "death"}], steps=5, simulated_seconds=1.0, decision=5, milestone="A02", health=20.0)
    ev.record_rejected(decision=6, reason="bad repeat", milestone="A02")

    out = ev.finish(steps=5)
    s = out["summary"]
    assert not s["harm_free"]
    assert s["harmful_events"] == 6
    assert s["harmful_steps"] == 5 and s["harmful_action_rate"] == 1.0
    assert s["fatal_events"] == 1
    assert s["repeated_harm_events"] == 1  # second brake_trip on A02
    assert s["health_lost"] == 6.0
    assert s["by_category"] == {"survival_harm": 3, "resource_harm": 0, "mechanism_harm": 3}
    assert s["by_event"]["wm_attempt_wrong"] == 1
    assert s["control_error_events"] == 2 and s["rejected_actions"] == 1

    agg = aggregate_local_eval([s, dict(s, harm_free=True, harmful_events=0, fatal_events=0,
                                        repeated_harm_events=0, health_lost=0.0,
                                        by_category={"survival_harm": 0, "resource_harm": 0, "mechanism_harm": 0},
                                        by_event={}, control_error_events=0, harmful_action_rate=0.0,
                                        control_error_rate=0.0)])
    assert agg["harm_free_rate"] == 0.5
    assert agg["mean_harmful_events"] == 3.0


def test_evaluation_local_eval_replay_verification_and_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(TaskSpec, "make", lambda self, seed=7: HarmfulTinyEnv())
    monkeypatch.setattr(E, "agent_factory", lambda name: MeteredAgent)

    run_dir = tmp_path / "harm-run"
    summary = E.run_task("skylands/bridge-v1", run_dir, agent="metered", max_steps=4, seed=7)
    ldata = json.loads((run_dir / "local_eval.json").read_text())
    vdata = json.loads((run_dir / "verification.json").read_text())

    assert summary["local_eval"] == ldata["summary"]
    assert not ldata["summary"]["harm_free"]
    assert ldata["summary"]["harmful_events"] == 4
    assert ldata["summary"]["by_category"] == {"survival_harm": 1, "resource_harm": 1, "mechanism_harm": 2}
    assert ldata["summary"]["repeated_harm_events"] == 1
    assert ldata["summary"]["health_lost"] == 4.0
    assert ldata["summary"]["control_error_events"] == 1
    assert "local_eval_sha256" in vdata

    cli_main(["report", str(run_dir)])
    stdout = capsys.readouterr().out
    assert "Local action quality and harmful-action breakdown" in stdout
    assert "| skylands/bridge-v1 | metered | 0.0% | 4.0 | 1.0 | 1.0 | 2.0 | 1.0 | 4.0 | 1.0 |" in stdout

    # Tampering with local_eval.json invalidates both report_runs and verify_task.
    tampered = json.loads((run_dir / "local_eval.json").read_text())
    tampered["summary"]["harmful_events"] = 0
    E.write_json(run_dir / "local_eval.json", tampered)
    rep = E.report_runs([run_dir])
    assert not rep["groups"] and len(rep["excluded"]) == 1
    with pytest.raises(ValueError, match="Local evaluation differs"):
        E.verify_task(run_dir)
