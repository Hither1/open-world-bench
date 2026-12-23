"""Geometry regressions for the Redpine start court and reference controls."""
import pickle

import numpy as np
import pytest

from owb.env.wildlands_reference import WildlandsReferenceEnv
from owb.render import creatures, dressing, fixtures, models
from owb.render.scene_export import SceneSnapshot, _add_batch, _presentation_batch


@pytest.mark.parametrize("task", ["a", "b"])
def test_start_court_signals_leave_traveler_clear(task):
    with WildlandsReferenceEnv(task, 7, render_enabled=False) as env:
        env.reset(seed=7)
        before = env.state_digest()
        rng = pickle.dumps(env.np_random.bit_generator.state)
        batch = _presentation_batch()
        env.presentation_meshes(batch)
        assert env.state_digest() == before
        assert pickle.dumps(env.np_random.bit_generator.state) == rng

        points = batch.finish()[0].reshape(-1, 3)
        feet = env.agent.pos
        near = np.linalg.norm((points - feet)[:, [0, 2]], axis=1) < .55
        assert not np.any(near & (points[:, 1] > feet[1]) & (points[:, 1] < feet[1] + 1.9))
        # The signal remains visible even at the spawn and around the plaque.
        signals = [t["pos"] for t in env.targets.values() if t["role"].startswith("signal")]
        assert len(signals) == (5 if task == "a" else 3)
        for pos in signals:
            radius = np.linalg.norm((points - pos)[:, [0, 2]], axis=1)
            rim = (radius > .4) & (radius < .52) & (points[:, 1] < pos[1] - .99)
            assert np.any(rim & (points[:, 1] > pos[1] - 1))

        # The stable at reset must clear the whole horse, including its tail.
        mount = next(e for e in env.npcs.render_list(feet) if e["kind"] == "horse")
        horse, pier = _presentation_batch(), _presentation_batch()
        creatures.quadruped(horse, mount, env.elapsed, saddled=True)
        dressing._gate_shaft(pier, np.random.default_rng(7), "stable", 20, 31,
                             np.array((.5, .48, .42)), side=-1)
        assert horse.finish()[0][..., 2].max() < pier.finish()[0][..., 2].min()


@pytest.mark.parametrize("wheel", [False, True])
def test_control_base_reaches_floor_without_moving_lens(wheel):
    batch = _presentation_batch()
    pos = (5, 34, 6)
    fixtures.control_post(batch, pos, (.2, .5, .6), wheel=wheel)
    assert np.isclose(batch.finish()[0][..., 1].min(), 33)
    lens = batch.verts[-1].reshape(-1, 3)
    np.testing.assert_allclose((lens.min(0) + lens.max(0)) / 2, pos, atol=1e-5)


def test_fine_traveler_boot_soles_reach_feet():
    batch = _presentation_batch()
    models.traveler(batch, (22.5, 29.01, 24.5), 0)
    assert np.isclose(batch.finish()[0][..., 1].min(), 29.01)


@pytest.mark.parametrize("style", ["stable", "pavilion", "shrine", "aqueduct", "workshop", "ruin"])
def test_gate_support_spans_ground_to_lintel(style):
    batch = models.ModelBatch()
    rng = np.random.default_rng(7)
    tone = np.array((.5, .48, .42))
    dressing._gate_shaft(batch, rng, style, 20, 31, tone, side=-1)
    dressing._gate_crown(batch, rng, style, 24, 24, tone)
    spans = sorted((part[..., 1].min(), part[..., 1].max()) for part in batch.verts
                   if part[..., 0].min() < 21 and part[..., 0].max() > 19)
    top = 29.
    for low, high in spans:
        if top >= 34.4:
            break
        assert low <= top + 1e-5
        top = max(top, high)
    assert top >= 34.4


def test_gate_shingles_face_outward_after_export():
    batch = models.ModelBatch()
    dressing._pitched_roof(batch, np.random.default_rng(7), 25, 34.96, 31, 12.6, 3, 1.95,
                           wood=np.array((.38, .26, .16)))
    scene = SceneSnapshot({})
    _add_batch(scene, batch)
    tiles = next(m for m in scene.meshes if m["material"] == "stone")
    tris = tiles["triangles"].reshape(-1, 12, 3, 3)
    normals = np.cross(tris[:, :, 1] - tris[:, :, 0], tris[:, :, 2] - tris[:, :, 0])
    outward = tris.mean(2) - tris.mean((1, 2))[:, None, :]
    assert np.all((normals * outward).sum(-1) > 0)
