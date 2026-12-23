"""Public release contracts: packaging, policy isolation, replay and score provenance."""
from dataclasses import dataclass
from importlib import resources
import json

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pytest

from owb.bench import evaluation as E
from owb.bench.tasks import TaskSpec, get_task, task_specs
from owb.cli import main


@dataclass
class Config:
    max_steps: int = 10


class TinyEnv(gym.Env):
    """A small deterministic simulator for testing the evaluation boundary."""
    action_space = spaces.Discrete(2)
    cfg = Config()

    def reset(self, *, seed=None, options=None):
        self.position = np.array([0], dtype=np.float32)
        self.steps = 0
        return self.observe()

    def observe(self):
        return {"position": self.position}, {"success": self.steps == 2, "task_progress": self.steps / 2,
                                           "secret": "evaluator only"}

    def step(self, action):
        assert self.position[0] == self.steps, "Agent mutated simulator observation storage"
        self.steps += 1
        self.position[:] = self.steps
        obs, info = self.observe()
        return obs, 1., self.steps == 2, False, info


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(TaskSpec, "make", lambda self, seed=7: TinyEnv())


class MutatingAgent:
    resets = []

    def __init__(self, action_space):
        self.action_space = action_space

    def reset(self, seed):
        self.resets.append(seed)

    def __call__(self, obs):
        assert set(obs) == {"position"}
        obs["position"][:] = 999
        return 0


def test_episode_isolation_and_replay_without_agent_calls(tmp_path, tiny, monkeypatch):
    monkeypatch.setattr(E, "agent_factory", lambda name: MutatingAgent)
    output = tmp_path / "episode"
    result = E.run_task("skylands/bridge-v1", output, max_steps=2, seed=23)
    assert result["success"] and result["steps"] == 2
    assert MutatingAgent.resets[-1] == 23
    monkeypatch.setattr(E, "agent_factory", lambda name: pytest.fail("replay invoked the agent"))
    assert E.verify_task(output)["replay_verified"]


def test_real_shared_task_replays(tmp_path):
    result = E.run_task("skylands/bridge-v1", tmp_path / "real", agent="demo", max_steps=2)
    assert result["steps"] == 2
    assert json.loads((tmp_path / "real/verification.json").read_text())["replay_verified"]


def test_tampering_invalidates_replay_and_report(tmp_path, tiny):
    directory = tmp_path / "run"
    E.run_task("skylands/bridge-v1", directory, max_steps=2)
    path = directory / "actions.jsonl"
    path.write_text(path.read_text().replace('"reward": 1.0', '"reward": 9.0', 1))
    assert not E.report_runs([tmp_path])["groups"]
    with pytest.raises(ValueError, match="checksum"):
        E.verify_task(directory)
    assert not (directory / "verification.json").exists()


def test_modified_summary_is_not_scored(tmp_path, tiny):
    directory = tmp_path / "run"
    E.run_task("skylands/bridge-v1", directory, max_steps=1)
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    summary["success"] = True
    E.write_json(path, summary)
    report = E.report_runs([directory])
    assert not report["groups"] and len(report["excluded"]) == 1
    with pytest.raises(ValueError, match="Final state or score"):
        E.verify_task(directory)


def test_existing_results_are_preserved(tmp_path, tiny):
    directory = tmp_path / "run"
    E.run_task("skylands/bridge-v1", directory, max_steps=1)
    before = (directory / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        E.run_task("skylands/bridge-v1", directory, max_steps=1)
    assert (directory / "summary.json").read_bytes() == before


def test_reports_keep_budgets_and_undefined_success_separate(tmp_path, tiny):
    E.run_task("skylands/bridge-v1", tmp_path / "short", max_steps=1)
    E.run_task("skylands/bridge-v1", tmp_path / "long", max_steps=2)
    E.run_task("wildlands/survival-v1", tmp_path / "unscored", max_steps=2)
    result = E.report_runs([tmp_path, tmp_path / "short"])
    assert len(result["groups"]) == 3  # overlapping input paths never double count
    bridge = [g for g in result["groups"] if g["task"]["id"] == "skylands/bridge-v1"]
    assert {g["max_steps"]: g["success_rate"] for g in bridge} == {1: 0., 2: 1.}
    assert next(g for g in result["groups"] if not g["task"]["success_defined"])["success_rate"] is None


def test_failed_agent_is_reported_as_unscored(tmp_path, tiny, monkeypatch):
    class BrokenAgent(MutatingAgent):
        def __call__(self, obs):
            raise ConnectionError("test")
    monkeypatch.setattr(E, "agent_factory", lambda name: BrokenAgent)
    with pytest.raises(ConnectionError):
        E.run_task("skylands/bridge-v1", tmp_path / "failed", max_steps=1)
    result = E.report_runs([tmp_path])
    assert result["groups"] == [] and len(result["excluded"]) == 1


def test_suite_discovery_requires_no_world_build(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(TaskSpec, "make", lambda *a, **k: pytest.fail("dry run constructed a world"))
    output = tmp_path / "uncreated"
    main(["evaluate", "--suite", "core-v1", "--dry-run", "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert result["suite"]["status"] == "candidate"
    public_ids = {
        "sparshoal/gale-v1", "sparshoal/meridian-v1",
        "redpine/task-a-v1", "redpine/task-b-v1",
        "rivetcliff/task-a-v1", "rivetcliff/task-b-v1",
        "mobile_manipulation/lemon-tart-v1", "mobile_manipulation/guest-dessert-v1",
    }
    expected = {(task, seed) for task in public_ids for seed in (7, 19, 23)}
    assert len(result["jobs"]) == len(expected)
    assert {(get_task(j["task_id"]).public_id, j["seed"]) for j in result["jobs"]} == expected
    assert not output.exists()


def test_evaluate_runs_suite_and_records_diagnostic_override(tmp_path, tiny, capsys):
    main(["evaluate", "--suite", "smoke-v1", "--max-steps", "1", "--output", str(tmp_path / "suite")])
    result = json.loads(capsys.readouterr().out)
    assert len(result["groups"]) == 3
    assert all(g["suite"]["max_steps_override"] == 1 for g in result["groups"])


def test_packaged_resources_and_registry():
    root = resources.files("owb")
    assert root.joinpath("assets/lemon_tart/tart_pan.xml").read_text().lstrip().startswith("<mujoco")
    ids = [spec.id for spec in task_specs()]
    assert len(ids) == len(set(ids))
    for suite in ("core-v1", "smoke-v1"):
        for entry in E.load_suite(suite)["tasks"]:
            assert 0 < entry["max_steps"] <= get_task(entry["task"]).max_steps
    with pytest.raises(ValueError, match="Unknown task"):
        get_task("minecraft")


def test_checkpoint_locations_are_configurable(tmp_path, monkeypatch):
    from owb.bench.checkpoints import bank_dir, load, resolve_bank
    monkeypatch.delenv("OWB_CHECKPOINT_ROOT", raising=False)
    monkeypatch.setenv("OWB_DATA_HOME", str(tmp_path / "data"))
    assert bank_dir("wildlands", "a", 7) == tmp_path / "data/checkpoint-bank/wildlands/task-a-seed-7"
    monkeypatch.setenv("OWB_CHECKPOINT_ROOT", str(tmp_path / "banks"))
    assert bank_dir("wildlands", "a", 7) == tmp_path / "banks/wildlands/task-a-seed-7"
    assert resolve_bank("assets/evaluation/checkpoint-bank/wildlands/task-a-seed-7") == bank_dir("wildlands", "a", 7)
    assert resolve_bank(tmp_path / "explicit") == tmp_path / "explicit"
    with pytest.raises(FileNotFoundError, match="OWB_CHECKPOINT_ROOT"):
        load(bank_dir("wildlands", "a", 7))


def test_legacy_imports_remain_compatible():
    from owb.scripts.wildlands_model import run
    from owb.bench.campaign_runner import run as implementation
    from owb.scripts.checkpoint_report import aggregate
    from owb.bench.checkpoint_report import aggregate as report_implementation
    assert run is implementation and aggregate is report_implementation
