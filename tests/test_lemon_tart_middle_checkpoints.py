"""Lemon tart checkpoint starts from the middle-oracle traces (exact saved states), the owb run
interface flag and the non-default interfaces' budgets."""
import gzip
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MIDDLE = ROOT / "assets/evaluation/lemon-tart-middle-v1"
SKILL = ROOT / "assets/evaluation/lemon-tart-v1"
SEEDS = (1, 7, 19, 23)
TASK = "mobile_manipulation/lemon-tart-v1"


# ---- the index (no simulator) ----

@pytest.mark.parametrize("seed", SEEDS)
def test_committed_index_is_the_trace_s(seed):
    from owb.scripts import lemon_tart_middle_checkpoints as mc
    bank = MIDDLE / f"middle-oracle-seed-{seed}"
    index = mc.load_index(bank)
    assert index == json.loads(json.dumps(mc.build_index(bank)))
    summary = json.loads((bank / "summary.json").read_text())
    entries = index["checkpoints"]
    assert [e["milestones"] for e in entries] == list(range(22)) and index["interface"] == "middle"
    for e in entries[1:]:
        assert summary["latched"][e["milestone"]]["call"] == e["call"]
    assert entries[-1]["digest"] == summary["final_digest"] and entries[-1]["call"] == summary["calls"]
    assert mc.is_middle_bank(bank) and not mc.is_middle_bank(SKILL / f"skill-oracle-seed-{seed}")


# ---- the owb run flag and the budgets (no simulator) ----

def test_owb_run_lemon_interface_flag_reaches_run_task(monkeypatch, tmp_path):
    from owb import cli
    from owb.tasks.lemon_tart_bench import NATIVE_MAX_STEPS, LemonTartConfig
    seen = []
    monkeypatch.setattr(cli, "run_task", lambda *a, **k: seen.append(k["native_config"]) or {})
    for flag in ([], ["--lemon-interface", "middle"], ["--lemon-interface", "native"]):
        cli.main(["run", "--task", TASK, "--output", str(tmp_path / "x"), *flag])
    assert seen[0] is None
    assert isinstance(seen[1], LemonTartConfig) and seen[1].interface == "middle" and seen[1].task_max_steps is None
    assert seen[2].interface == "native" and seen[2].task_max_steps == NATIVE_MAX_STEPS == 30000
    assert seen[2].information_condition == "native_observation"
    for task, interface in ((TASK, "skills"), ("wildlands/a", "native")):
        with pytest.raises(SystemExit) as e:
            cli.main(["run", "--task", task, "--output", str(tmp_path / "y"), "--lemon-interface", interface])
        assert e.value.code == 2
    with pytest.raises(ValueError, match="lemon_tart_model --interface skills"):
        cli.lemon_native_config(TASK, "skills")


def test_skills_budget_is_twice_the_skill_oracle():
    from owb.bench.baselines.lemon_tart_skills import BUDGET
    from owb.scripts.lemon_tart_model import budgets, wall_budget
    skills, steps = [], []
    for seed in SEEDS:
        bank = SKILL / f"skill-oracle-seed-{seed}"
        with gzip.open(bank / "actions.jsonl.gz", "rt") as f:
            skills.append(sum(1 for line in f if line.strip()))
        steps.append(json.loads((bank / "summary.json").read_text())["control_steps"])
    assert (BUDGET["calls"], BUDGET["control_steps"]) == (2 * max(skills), 2 * max(steps))
    assert BUDGET["primitives"] == 2 * math.ceil(max(steps) / 4)
    assert budgets("skills") == (BUDGET["calls"], BUDGET["primitives"], BUDGET["control_steps"])
    assert wall_budget("skills") == BUDGET["wall_seconds"] and wall_budget("low_level") == 3600
    from owb.bench.baselines.lemon_tart_interact import BUDGET as MIDDLE_BUDGET
    assert budgets("middle") == (MIDDLE_BUDGET["calls"], MIDDLE_BUDGET["decisions"], MIDDLE_BUDGET["control_steps"])
    assert budgets("low_level") == (200, 5000, None)


# ---- the simulator ----

def _rows(seed):
    from owb.scripts.lemon_tart_middle_oracle import read_rows
    return read_rows(MIDDLE / f"middle-oracle-seed-{seed}")


def test_offscreen_renderer_does_not_change_the_reset_state():
    """The guest dessert's reset depends on has_offscreen_renderer; the lemon tart's does not."""
    pytest.importorskip("robocasa")
    from owb.scripts.lemon_tart_middle_oracle import digest, make_env
    digests = set()
    for offscreen in (False, True):
        env = make_env(7, has_offscreen_renderer=offscreen)
        digests.add(digest(env))
        env.close()
    assert len(digests) == 1 and digests.pop().startswith("8355a95747c9")


def test_snapshot_restore_continues_bit_for_bit(tmp_path):
    """Snapshot after the trace's 11th call (recipe_stowed) and go on 8 calls: the run that took
    it still matches the trace, and a checkpoint start through make_env from that snapshot (a
    bank in tmp_path) goes on to the same digests."""
    pytest.importorskip("robocasa")
    import pickle
    import shutil
    from owb.bench.framework import neutral_action
    from owb.scripts import lemon_tart_middle_checkpoints as mc
    from owb.tasks import lemon_tart_state
    source = MIDDLE / "middle-oracle-seed-1"
    bank = tmp_path / "bank"
    bank.mkdir()
    for name in ("manifest.json", "summary.json", "verification.json", "actions.jsonl.gz", mc.INDEX):
        shutil.copy(source / name, bank / name)
    index = mc.load_index(bank)
    rows = _rows(1)
    with mc.make_env(1) as env:
        env.reset(seed=1)
        for row in rows[:11]:
            mc.step_row(env, row, neutral_action)
        snap = lemon_tart_state.snapshot(env.native)
        first = []
        for row in rows[11:19]:
            mc.step_row(env, row, neutral_action)
            first.append(env.native.state_digest())
    assert first == [r["digest"] for r in rows[11:19]]
    snap.update(bank_actions_sha256=index["trace_actions_sha256"])
    (bank / mc.STATES).mkdir()
    with open(mc.state_path(bank, 1), "wb") as f:
        pickle.dump(snap, f)
    result = mc.check(bank, 1, calls=8)
    assert result["restored_by"] == "state" and result["calls_checked"] == 8


def test_middle_checkpoint_start_by_replay_and_by_state():
    """make_env checkpoint start from a middle bank: the slow path (replaying the calls) and,
    where the state is built, the saved state give the checkpoint's state, and the episode
    goes on as the trace did."""
    pytest.importorskip("robocasa")
    from owb.scripts import lemon_tart_middle_checkpoints as mc
    bank = MIDDLE / "middle-oracle-seed-1"
    ways = [True] + ([False] if mc.state_path(bank, 1).exists() else [])
    for replay in ways:
        result = mc.check(bank, 1, calls=5, replay=replay)
        assert result["restored_by"] == ("replay" if replay else "state") and result["calls_checked"] == 5
    with mc.make_env(1, 1, bank, replay=True) as env:
        obs, info = env.reset(seed=1)
        cp = info["native"]["checkpoint"]
        assert cp["milestones"] == 1 and cp["calls"] == 11 and info["task_progress"] == pytest.approx(1 / 21)
        assert info["steps"] == 0 and "Within reach:" in obs["instruction"]


def test_late_saved_state_start_matches_the_trace():
    pytest.importorskip("robocasa")
    from owb.scripts import lemon_tart_middle_checkpoints as mc
    bank = MIDDLE / "middle-oracle-seed-1"
    if not mc.state_path(bank, 15).exists():
        pytest.skip("states not built: python -m owb.scripts.lemon_tart_middle_checkpoints build " + str(bank))
    result = mc.check(bank, 15, calls=10)
    assert result["restored_by"] == "state" and result["start_seconds"] < 60
