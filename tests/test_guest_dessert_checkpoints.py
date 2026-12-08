"""Guest-dessert checkpoint starts (owb/scripts/guest_dessert_checkpoints.py) on a short
synthetic trace: 90 native actions in three rows, two milestones claimed at the ends of rows 2
and 3, recorded as the seed-1 reference trace is (the oracle's make_env without the offscreen
renderer, `--no-offscreen`). The real bank needs the verified reference trace, not done yet.

Checked: the index (entries, segments), the saved states (`build` replays and checks every
row), a restore by state continues bit for bit like the run that recorded the trace, a restore
by replay reaches the same digest, a wrong bank is refused, and a checkpoint start through
owb.make_env, continuing there like the recording. About 4 minutes (six environments are built).
"""
import gzip
import hashlib
import json

import numpy as np
import pytest

TASK = "mobile_manipulation/guest-dessert-v1"
ROWS, PER_ROW = 3, 30
CLAIMED = {1: ["living_room_found"], 2: ["cards_read", "living_room_found"]}


def _actions(n, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, 12))
    a[:, 7:10] = rng.uniform(-0.5, 0.5, (n, 3))  # base
    a[:, 0:3] = rng.uniform(-0.3, 0.3, (n, 3))  # arm
    a[:, 10] = np.where(np.arange(n) % 20 < 10, -1.0, 1.0)  # gripper
    a[:, 11] = 1.0
    return a


def _env():
    from owb.scripts.guest_dessert_skill_oracle import make_env

    return make_env(1, offscreen=False)  # as the --no-offscreen reference trace


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    """Record the synthetic trace; returns (dir, digests of 30 further actions after it)."""
    pytest.importorskip("robocasa")
    from owb.scripts.guest_dessert_checkpoints import digest

    out = tmp_path_factory.mktemp("bank")
    env = _env()
    try:
        manifest = dict(task="guest_dessert", seed=1, initial_digest=digest(env), environment_horizon=250_000,
                        code_commit="synthetic", environment=dict(has_offscreen_renderer=False))
        (out / "manifest.json").write_text(json.dumps(manifest))
        acts, step, lines = _actions(ROWS * PER_ROW), 0, []
        for i in range(ROWS):
            native = acts[i * PER_ROW:(i + 1) * PER_ROW]
            for a in native:
                env.step(a.copy())
                step += 1
            lines.append(json.dumps(dict(i=i, native=native.tolist(), control_step=step, digest=digest(env),
                                         milestones=CLAIMED.get(i, []))))
        with gzip.GzipFile(out / "actions.jsonl.gz", "wb", mtime=0) as f:
            f.write(("\n".join(lines) + "\n").encode())
        sha = hashlib.sha256((out / "actions.jsonl.gz").read_bytes()).hexdigest()
        (out / "verification.json").write_text(json.dumps(dict(verified=True, actions_sha256=sha)))
        after = []
        for a in _actions(30, seed=1):
            env.step(a.copy())
            after.append(digest(env))
    finally:
        env.close()
    return out, after


def test_index(bank):
    from owb.scripts import guest_dessert_checkpoints as gc

    out, _ = bank
    index = gc.build_index(out)
    (out / gc.INDEX).write_text(json.dumps(index))
    ks = [(e["milestones"], e["milestone"], e["actions"], e["segment_actions"]) for e in index["checkpoints"]]
    assert ks == [(0, None, 0, 60), (1, "living_room_found", 60, 30), (2, "cards_read", 90, None)]
    assert index["task"] == TASK and index["has_offscreen_renderer"] is False
    assert index["checkpoints"][2]["done"] == ["cards_read", "living_room_found"]


def test_build_and_restore_by_state_continue_bit_for_bit(bank):
    from owb.scripts import guest_dessert_checkpoints as gc

    out, after = bank
    paths = gc.build_states(out)
    assert [p.name for p in paths] == ["k00.pkl", "k01.pkl", "k02.pkl"]
    env = _env()
    try:
        entry = gc.restore(env, out, 2)
        assert entry["restored_by"] == "state" and gc.digest(env) == entry["digest"]
        got = []
        for a in _actions(30, seed=1):
            env.step(a.copy())
            got.append(gc.digest(env))
        assert got == after
    finally:
        env.close()


def test_restore_by_replay_and_refusals(bank):
    from owb.scripts import guest_dessert_checkpoints as gc

    out, _ = bank
    env = _env()
    try:
        entry = gc.restore(env, out, 1, replay=True)
        assert entry["restored_by"] == "replay" and gc.digest(env) == entry["digest"]
        with pytest.raises(RuntimeError, match="different initial state"):
            gc.restore(env, out, 2)  # not a freshly reset environment any more
        with pytest.raises(ValueError):
            gc.restore(env, out, 7)
    finally:
        env.close()


def test_checkpoint_start_through_make_env(bank):
    import owb
    from owb.tasks.guest_dessert_bench import GuestDessertConfig

    out, _ = bank
    index = json.loads((out / "checkpoints.json").read_text())
    cfg = GuestDessertConfig(checkpoint_bank=str(out), start_milestones=2)
    with owb.make_env(TASK, seed=1, image_size=(32, 24), native_config=cfg) as env:
        obs, info = env.reset(seed=1)
        assert env.observation_space.contains(obs)
        ck = info["native"]["checkpoint"]
        assert ck["milestones"] == 2 and ck["restored_by"] == "state" and ck["actions"] == 90
        assert env.native.state_digest() == index["checkpoints"][2]["digest"]
        env.step(dict(owb.bench.neutral_action()))


def test_checkpoint_start_continues_like_the_recording(bank):
    """The bench (built as the bank's trace, its camera attached after the restore) continues from
    a checkpoint start exactly as the environment that recorded the trace did."""
    from owb.scripts.guest_dessert_checkpoints import digest
    from owb.tasks.guest_dessert_bench import GuestDessertBenchEnv, GuestDessertConfig

    out, after = bank
    bench = GuestDessertBenchEnv(GuestDessertConfig(seed=1, width=32, height=24, action_repeat=1,
                                                    checkpoint_bank=str(out), start_milestones=2,
                                                    interface="native"))  # the bank trace is native
    try:
        obs, info = bench.reset()
        assert info["checkpoint"]["restored_by"] == "state" and obs["rgb"].shape == (24, 32, 3)
        got = []
        for a in _actions(30, seed=1):
            bench.step(a)
            got.append(digest(bench.env))
        assert got == after
    finally:
        bench.close()
