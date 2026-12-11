"""Guest dessert checkpoint starts from the middle-oracle traces (exact saved states,
owb/scripts/middle_checkpoints.py, shared with the lemon tart)."""
import json
import pickle
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MIDDLE = ROOT / "assets/evaluation/guest-dessert-middle-v1"
SEEDS = (1, 7, 19, 23)


def _mc():
    from owb.scripts import guest_dessert_middle_checkpoints as mc
    return mc


# ---- the index (no simulator) ----

@pytest.mark.parametrize("seed", SEEDS)
def test_committed_index_is_the_trace_s(seed):
    mc = _mc()
    from owb.tasks.guest_dessert_flow import MILESTONES
    bank = MIDDLE / f"middle-oracle-seed-{seed}"
    index = mc.load_index(bank)
    assert index == json.loads(json.dumps(mc.build_index(bank)))
    summary = json.loads((bank / "summary.json").read_text())
    entries = index["checkpoints"]
    assert [e["milestones"] for e in entries] == list(range(31)) and index["interface"] == "middle"
    assert index["task"] == mc.TASK_ID and index["has_offscreen_renderer"] is False
    assert [e["milestone"] for e in entries[1:]] == sorted(MILESTONES, key=lambda m: (summary["latched"][m]["call"],
                                                                                     MILESTONES.index(m)))
    for e in entries[1:]:
        assert summary["latched"][e["milestone"]]["call"] == e["call"]
    assert entries[-1]["digest"] == summary["final_digest"] and entries[-1]["call"] == summary["calls"]
    assert mc.is_middle_bank(bank) and not mc.is_middle_bank(ROOT / "assets/evaluation/guest-dessert-v1/"
                                                                    "skill-oracle-seed-1")


def test_the_lemon_and_guest_commands_are_one_module():
    from owb.scripts import lemon_tart_middle_checkpoints as lemon
    from owb.scripts import middle_checkpoints as shared
    guest = _mc()
    for name in ("build_index", "build_states", "check", "load_index", "state_path", "step_row", "INDEX"):
        assert getattr(lemon, name) is getattr(shared, name) is getattr(guest, name)
    assert lemon.TASK_ID == shared.LEMON and guest.TASK_ID == shared.GUEST
    assert lemon.make_env is shared.make_env and guest.make_env.keywords == dict(task=shared.GUEST)


# ---- the simulator ----

def _bank_copy(tmp_path, seed=1):
    mc = _mc()
    source = MIDDLE / f"middle-oracle-seed-{seed}"
    bank = tmp_path / "bank"
    bank.mkdir()
    for name in ("manifest.json", "summary.json", "verification.json", "actions.jsonl.gz", mc.INDEX):
        shutil.copy(source / name, bank / name)
    return bank


def test_snapshot_restore_continues_bit_for_bit(tmp_path):
    """Snapshot at checkpoint 2 (cards_read, call 124 of seed 1: a name card just set down in the
    living room) and go on 40 calls (through back_in_kitchen and recipe_stowed): the run that took
    it still matches the trace, and a checkpoint start through make_env from that snapshot (a bank in
    tmp_path) goes on to the same digests and milestones, as does the slow start that replays the
    calls; the decision count (the tracker's delays) goes on from the trace's."""
    pytest.importorskip("robocasa")
    from owb.bench.framework import neutral_action
    from owb.scripts.lemon_tart_middle_oracle import read_rows
    from owb.tasks import lemon_tart_state
    mc = _mc()
    bank = _bank_copy(tmp_path)
    index = mc.load_index(bank)
    entry = mc.entry_of(index, 2)
    rows = read_rows(bank)
    with mc.make_env(1) as env:
        env.reset(seed=1)
        for row in rows[:entry["call"]]:
            mc.step_row(env, row, neutral_action)
        assert env.native.state_digest() == entry["digest"]
        snap = lemon_tart_state.snapshot(env.native)
        first = []
        for row in rows[entry["call"]:entry["call"] + 40]:
            mc.step_row(env, row, neutral_action)
            first.append(env.native.state_digest())
    assert first == [r["digest"] for r in rows[entry["call"]:entry["call"] + 40]]
    snap.update(bank_actions_sha256=index["trace_actions_sha256"])
    (bank / mc.STATES).mkdir()
    with open(mc.state_path(bank, 2), "wb") as f:
        pickle.dump(snap, f)
    for replay in (False, True):
        result = mc.check(bank, 2, calls=40, replay=replay)
        assert result["restored_by"] == ("replay" if replay else "state") and result["calls_checked"] == 40
        assert result["final_milestones"] == 4
    with mc.make_env(1, 2, bank) as env:
        obs, info = env.reset(seed=1)
        cp = info["native"]["checkpoint"]
        assert cp["milestones"] == 2 and cp["calls"] == entry["call"] and cp["restored_by"] == "state"
        assert info["task_progress"] == pytest.approx(2 / 30) and info["steps"] == 0
        assert env.native.decisions == env.native.env.decision_count == entry["decisions"]
        assert "Within reach:" in obs["instruction"] and "Room: living room" in obs["instruction"]
        assert obs["rgb"].shape == (48, 64, 3) and obs["rgb"].any()


def test_a_bank_needs_its_index_and_seed(tmp_path):
    pytest.importorskip("robocasa")
    mc = _mc()
    bank = _bank_copy(tmp_path)
    with pytest.raises(RuntimeError, match="different initial state"):
        with mc.make_env(7, 1, bank) as env:
            env.reset(seed=7)
    (bank / mc.INDEX).unlink()
    with pytest.raises(FileNotFoundError, match="no checkpoints.json"):
        mc.make_env(1, 1, bank).reset(seed=1)


@pytest.mark.parametrize("seed,k", [(1, 20), (7, 27), (23, 9)])
def test_late_saved_state_start_matches_the_trace(seed, k):
    # (seed 23, K 9: the bowl is in the hand at crusts_in_pans; its cached geometry is keyed by the
    # model id of the process that took the snapshot, re-keyed on restore: lemon_tart_state.MODEL_KEYED)
    mc = _mc()
    bank = MIDDLE / f"middle-oracle-seed-{seed}"
    if not mc.state_path(bank, k).exists():
        pytest.skip("states not built: python -m owb.scripts.guest_dessert_middle_checkpoints build " + str(bank))
    pytest.importorskip("robocasa")
    result = mc.check(bank, k, calls=20)
    assert result["restored_by"] == "state" and result["calls_checked"] == 20 and result["start_seconds"] < 60
