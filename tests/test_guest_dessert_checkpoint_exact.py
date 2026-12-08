"""Guest dessert: a checkpoint restore continues bit for bit (owb/scripts/guest_dessert_checkpoint.py,
"Bit-identical continuation").

From a checkpoint taken after a few steps, a real skill segment (pass through the living-room
door, then take a name card) gives the same state digest (sha256 of time, qpos, qvel) after
every control step as the uninterrupted run that took the checkpoint: restored in memory into
the same environment, and from a file into a new environment built with the same seed, with
new skills. (A second reset of one environment object is a different draw of the episode, so a
restore there is not exact; tests/test_guest_dessert_full_skills.py covers that case.) Also:
a logged action sequence replays to the same digests whether or not a checkpoint was taken
(settling changes no dynamics). About 4 minutes.
"""
import numpy as np
import pytest


@pytest.fixture(scope="module")
def env():
    pytest.importorskip("robocasa")
    from owb.scripts.guest_dessert_skill_oracle import make_env

    env = make_env(1)
    yield env
    env.close()


def _skills(env):
    from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull

    sk = GuestSkillsFull(env)
    sk.targets.visible = lambda key: True
    return sk


def _segment(env, sk, door):
    """Digest after every control step of pass(door) + take(name_card_0), and the feedback."""
    from owb.scripts.lemon_tart_skill_oracle import digest

    digests, actions = [], []
    raw = env.step

    def counted(a):
        actions.append(np.array(a, dtype=np.float64))
        out = raw(a)
        digests.append(digest(env))
        return out

    env.step = counted
    try:
        said = []
        for skill, target in (("pass", ("door", door)), ("take", ("item", "name_card_0"))):
            said += sk.run(dict(skill=skill, target=sk.targets.ids[target], destination=0, direction="none"))
            said.append(sk.last_error)
    finally:
        del env.step
    return digests, said, actions


def test_restore_continues_bit_for_bit(env, tmp_path):
    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.lemon_tart_skill_oracle import digest

    sk = _skills(env)  # the environment's first episode (make_env resets once)
    door = env.living_room_door()
    for _ in range(3):
        env.step(np.zeros(env.action_dim))
    path = tmp_path / "start.pkl"
    ck.save(path, env, sk)
    start = digest(env)
    d1, said1, actions = _segment(env, sk, door)
    assert said1[1] is None and len(d1) > 300, said1
    assert "living_room_found" in [k for k, v in env.evaluator_state()["milestones"].items() if v]

    ck.load(path, env, sk)  # in memory, the same environment and skills
    assert digest(env) == start
    d2, said2, _ = _segment(env, sk, door)
    first = next((i for i, (a, b) in enumerate(zip(d1, d2)) if a != b), None)
    assert first is None and len(d2) == len(d1), (first, len(d1), len(d2))
    assert said2 == said1

    from owb.scripts.guest_dessert_skill_oracle import make_env

    env3 = make_env(1)  # from the file, into a new environment of the same seed, with new skills
    try:
        sk3 = _skills(env3)
        ck.load(path, env3, sk3)
        assert digest(env3) == start
        d3, said3, _ = _segment(env3, sk3, door)
        assert d3 == d1 and said3 == said1

        # settling at the snapshot changes no dynamics: the logged actions replay from the
        # restored state to the same digests with no skill in the loop
        ck.load(path, env3, sk3)
        replay = []
        for a in actions:
            env3.step(a)
            replay.append(digest(env3))
        assert replay == d1
    finally:
        env3.close()


def test_version_1_checkpoints_still_load(env, tmp_path):
    """Checkpoints written before the exact restore (version 1, no robosuite buffers) load."""
    import pickle

    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.lemon_tart_skill_oracle import digest

    env.reset()
    sk = _skills(env)
    snap = ck.snapshot(env, sk)
    want = digest(env)
    snap["version"] = 1
    snap.pop("robosuite")
    (tmp_path / "v1.pkl").write_bytes(pickle.dumps(snap))
    env.step(np.zeros(env.action_dim))
    ck.load(tmp_path / "v1.pkl", env, sk)
    assert digest(env) == want
