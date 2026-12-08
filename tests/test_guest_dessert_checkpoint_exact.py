"""Guest dessert: a checkpoint restore continues bit for bit, and taking a checkpoint changes
nothing (owb/scripts/guest_dessert_checkpoint.py, "Bit-identical continuation, and a pure observer").

From a checkpoint taken after a few steps, a real skill segment (pass through the living-room
door, then take a name card) gives the same state digest (sha256 of time, qpos, qvel) after
every control step as the uninterrupted run that took the checkpoint: restored in memory into
the same environment, and from a file into a new environment built with the same seed, with
new skills. (A second reset of one environment object is a different draw of the episode, so a
restore there is not exact; tests/test_guest_dessert_full_skills.py covers that case.)

The run that took the checkpoint is also the same run, action for action, as one in a new
environment that takes no checkpoint at all, so the digests every restore is compared with are
those of a run that was never checkpointed; and the logged actions replay to them from a
restore with no skill in the loop. Version 1 and 2 files (written before the exact restore, and
by the snapshot that settled the running environment) still load. About 6 minutes.
"""
import pickle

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
    """Digest after every control step of pass(door) + take(name_card_0), the feedback and the actions."""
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


def _as_version_1(snap):
    """The keys the version-1 snapshot (before the exact restore) wrote: no robosuite buffers, no
    derived data, only the driver's `said`. It read the same state as today's, without settling."""
    old = {k: v for k, v in snap.items() if k not in ("robosuite", "derived")}
    old["driver_extra"] = {"said": list(snap["driver_extra"]["said"])}
    old["version"] = 1
    return old


def _replay(env, actions):
    from owb.scripts.lemon_tart_skill_oracle import digest

    out = []
    for a in actions:
        env.step(np.array(a, dtype=np.float64))
        out.append(digest(env))
    return out


@pytest.fixture(scope="module")
def taken(env, tmp_path_factory):
    """The run that takes checkpoints: version 3 to a file, and a version-1 copy, after 3 steps."""
    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.lemon_tart_skill_oracle import digest

    sk = _skills(env)  # the environment's first episode (make_env resets once)
    door = env.living_room_door()
    for _ in range(3):
        env.step(np.zeros(env.action_dim))
    path = tmp_path_factory.mktemp("ck") / "start.pkl"
    ck.save(path, env, sk)
    v1 = path.with_name("v1.pkl")
    v1.write_bytes(pickle.dumps(_as_version_1(ck.snapshot(env, sk))))
    start = digest(env)
    d1, said1, actions = _segment(env, sk, door)
    return dict(sk=sk, door=door, path=path, v1=v1, start=start, digests=d1, said=said1, actions=actions)


def test_restore_continues_bit_for_bit(env, taken):
    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.lemon_tart_skill_oracle import digest

    sk, door, path, start, d1, said1 = (taken[k] for k in ("sk", "door", "path", "start", "digests", "said"))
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

        # the logged actions replay from the restored state to the same digests, no skill in the loop
        ck.load(path, env3, sk3)
        assert _replay(env3, taken["actions"]) == d1
    finally:
        env3.close()


def test_taking_a_checkpoint_changes_nothing(taken):
    """A new environment of the same seed runs the same skills without any checkpoint: the same
    actions, the same digests, the same feedback as the run that took them."""
    from owb.scripts.guest_dessert_skill_oracle import make_env
    from owb.scripts.lemon_tart_skill_oracle import digest

    env0 = make_env(1)
    try:
        sk0 = _skills(env0)
        for _ in range(3):
            env0.step(np.zeros(env0.action_dim))
        assert digest(env0) == taken["start"]
        d0, said0, actions0 = _segment(env0, sk0, taken["door"])
    finally:
        env0.close()
    first = next((i for i, (a, b) in enumerate(zip(actions0, taken["actions"])) if not np.array_equal(a, b)), None)
    assert first is None and len(actions0) == len(taken["actions"]), (first, len(actions0), len(taken["actions"]))
    assert d0 == taken["digests"] and said0 == taken["said"]


def test_version_1_and_2_checkpoints_still_load(env, taken):
    """A version-1 file (before the exact restore) and a version-2 one (written by the snapshot that
    settled the running environment) load, and the logged actions replay from them to the digests
    of the run that took no checkpoint (a settle changes no dynamics)."""
    from owb.scripts import guest_dessert_checkpoint as ck
    from owb.scripts.lemon_tart_skill_oracle import digest

    sk = taken["sk"]
    ck.load(taken["v1"], env, sk)
    assert digest(env) == taken["start"]
    v2 = ck.snapshot(env, sk)  # restored by settling, as a version-2 snapshot was taken
    v2.pop("derived")
    v2["version"] = 2
    assert _replay(env, taken["actions"]) == taken["digests"]

    ck.restore(v2, env, sk)
    assert digest(env) == taken["start"]
    assert _replay(env, taken["actions"]) == taken["digests"]
