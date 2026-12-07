"""Action and movement poses of the traveler in presentation renders."""
from types import SimpleNamespace

import numpy as np

from owb.render import models, pose


def mesh(**kwargs):
    batch = models.ModelBatch()
    models.traveler(batch, np.zeros(3), 0.3, phase=0.9, **kwargs)
    return np.concatenate([np.asarray(v).reshape(-1, 3, 3) for v in batch.verts])


def env(command=None, **agent):
    state = dict(gliding=False, climbing=False, in_water=False, on_ground=True, sprinting=False,
                 vel=np.zeros(3), pitch=-0.2)
    state.update(agent)
    e = SimpleNamespace(agent=SimpleNamespace(**state), steps=7, elapsed=1.4,
                        commands=("none", "operate", "attack", "drag", "eat"))
    if command is not None:
        pose.note(e, command)
    return e


def test_every_pose_changes_the_figure_and_none_is_the_walk_cycle():
    walk = mesh()
    assert np.array_equal(walk, mesh(pose=None))
    kinds = set(pose.GESTURES.values()) | {"climb", "swim", "air", "sprint"}
    shapes = {kind: mesh(pose=dict(kind=kind, pitch=-0.2, t=1.1)) for kind in sorted(kinds)}
    for kind, tris in shapes.items():
        assert np.isfinite(tris).all()
        assert tris.shape != walk.shape or not np.allclose(tris, walk), kind
    # A reaching hand is well ahead of the body; a raised blade is above the head.
    forward = np.array((np.cos(0.3), 0, np.sin(0.3)))
    assert (shapes["two_hand"] @ forward).max() > (walk @ forward).max() + 0.2
    assert shapes["strike"][..., 1].max() > walk[..., 1].max() + 0.4


def test_a_command_poses_the_traveler_only_on_its_own_step():
    e = env(command=1)
    assert pose.of(e)["kind"] == pose.TWO_HAND
    e.steps += 1
    assert pose.of(e) is None
    assert pose.of(env(command="attack"))["kind"] == pose.STRIKE
    assert pose.of(env(command="none")) is None


def test_movement_states_pose_the_traveler():
    assert pose.of(env(climbing=True))["kind"] == "climb"
    assert pose.of(env(in_water=True))["kind"] == "swim"
    assert pose.of(env(on_ground=False, vel=np.array((0, 4.0, 0))))["kind"] == "air"
    assert pose.of(env(sprinting=True))["kind"] == "sprint"
    assert pose.of(env(gliding=True, command=1)) is None      # the glide pose is the model's own
    assert pose.of(env(in_water=True, command="eat"))["kind"] == pose.EAT


def test_every_reference_command_has_a_gesture_or_is_steering():
    from owb.env.wildlands_reference import COMMANDS as wild
    from owb.env.skylands_campaign import SkylandsCampaignEnv
    silent = {"none", "drive", "dismount"}
    for name in set(wild) | set(SkylandsCampaignEnv.commands):
        assert name in pose.GESTURES or name in silent, name
