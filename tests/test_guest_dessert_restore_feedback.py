"""After a checkpoint restore the first feedback is what the uninterrupted run gives
(docs/guest-dessert-task.md, "Stale event messages after a restore").

The feedback's one-shot event messages come from `Senses` (owb/bench/baselines/lemon_tart_model.py),
which reports what changed since its `snapshot`. The skill oracles build their Senses at reset and
then restore a checkpoint (`--resume`, `--continue`); the restore brings back the simulator and the
task's counters but not that Senses' snapshot, so the first row raised every message since reset
again ("a click from the oven: the door unlocks", "the oven door shuts with a click", "the blade
cuts through ..."). The oracles now call `Senses.resync()` after the restore. The bench's middle
checkpoint start restores the middle interface's Senses with the rest of the Python state
(lemon_tart_state), which the second test checks against the trace.
"""
import gzip
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUEST_MIDDLE = ROOT / "assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1"
UNLOCK = "a click from the oven: the door unlocks"
SHUT = "the oven door shuts with a click"
CUT = "the blade cuts through; it falls apart in two halves"


def _oracle_parts():
    from owb.bench.baselines import lemon_tart_model as ltm
    from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull
    from owb.scripts.guest_dessert_skill_oracle import make_env

    env = make_env(1, offscreen=False)  # as the --no-offscreen reference trace
    skills = GuestSkillsFull(env, verbose=False)
    return env, skills, (lambda: ltm.Senses(skills.env, ltm.Control(env)))  # as the oracle builds it


def test_restored_skill_oracle_start_repeats_no_event_messages():
    pytest.importorskip("robocasa")
    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.guest_dessert_checkpoints import digest

    env, skills, senses_for = _oracle_parts()
    try:
        senses = senses_for()
        # the events of an uninterrupted morning: the oven unlocked and shut again, a butter cut
        env.oven_lock.presses += 1
        env.oven_lock.relocks += 1
        env.prep._set_cut("butter", True)
        assert {UNLOCK, SHUT, CUT} <= set(senses.update())  # raised once, when they happen
        snap = ck.snapshot(env, skills)
        uninterrupted = senses.update()  # the uninterrupted run's next feedback: nothing new
        assert uninterrupted == []
        state = digest(env)
    finally:
        env.close()
    env, skills, senses_for = _oracle_parts()
    try:
        stale, fixed = senses_for(), senses_for()  # built at reset, before the restore
        ck.restore(snap, env, skills)
        assert digest(env) == state  # the restore is exact
        fixed.resync()
        assert fixed.update() == uninterrupted
        # the cause: without resync the reset's snapshot raises them again
        assert {UNLOCK, SHUT, CUT} <= set(stale.update())
        assert digest(env) == state  # resync and update only read
    finally:
        env.close()


def test_oracles_resync_their_senses_after_a_restore():
    """Both skill oracles build Senses at reset and restore afterwards: each resyncs it."""
    import inspect

    from owb.scripts import guest_dessert_skill_oracle, lemon_tart_skill_oracle

    for module, restore in ((guest_dessert_skill_oracle, "ckpt.load(args.resume"),
                            (lemon_tart_skill_oracle, "load_state(args.resume")):
        source = inspect.getsource(module.main)
        assert source.index("ltm.Senses(") < source.index(restore) < source.rindex("senses.resync()")
        assert source.rindex("senses.resync()") < source.index("senses.update()")


@pytest.mark.parametrize("k", [12, 20])
def test_middle_checkpoint_start_gives_the_trace_feedback(k):
    """A bench start from the middle bank's saved state K (12: after the crusts baked, with the
    oven unlocked and shut and nine halves cut; 20: tools_restored, the second unlock) gives the
    next calls the trace's own feedback and digests: no stale messages."""
    from owb.scripts import middle_checkpoints as mc

    if not mc.state_path(GUEST_MIDDLE, k).exists():
        pytest.skip("states not built: python -m owb.scripts.guest_dessert_middle_checkpoints build " +
                    str(GUEST_MIDDLE))
    pytest.importorskip("robocasa")
    from owb.bench.framework import neutral_action

    index = mc.load_index(GUEST_MIDDLE)
    entry = mc.entry_of(index, k)
    with gzip.open(GUEST_MIDDLE / "actions.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with mc.make_env(1, k, GUEST_MIDDLE) as env:
        _, info = env.reset(seed=1)
        assert info["native"]["checkpoint"]["restored_by"] == "state"
        senses = env.native.middle.senses
        assert senses.snapshot == senses._read()
        assert senses.snapshot["presses"] >= 1 and senses.snapshot["cut"]  # events before the checkpoint
        for row in rows[entry["call"]:entry["call"] + 3]:
            _, _, info = mc.step_row(env, row, neutral_action)
            assert info["native"]["feedback"] == row["feedback"], row["call"]
            assert env.native.state_digest() == row["digest"], row["call"]
