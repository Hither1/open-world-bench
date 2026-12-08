"""Presentation fixtures soften box impostors without changing their bounds."""
import numpy as np

from open_world_bench.render.meshes import MeshBatch
from owb.render import fixtures, models
from owb.render.scene_export import _presentation_batch


def _bounds(batch):
    points = np.concatenate(batch.verts).reshape(-1, 3)
    return points.min(axis=0), points.max(axis=0)


def test_rounded_box_fills_the_same_bounds_with_outward_normals():
    for size in ((1, 1, 1), (0.64, 3.0, 0.64), (3.0, 0.3, 3.0), (0.08, 0.8, 1.25)):
        tris, normals = fixtures._rounded_box_mesh(size, 0.16 * min(size), 0.0)
        half = np.asarray(size) / 2
        assert np.allclose(np.abs(tris).max(axis=(0, 1)), half, atol=1e-6)
        assert np.allclose(np.linalg.norm(normals, axis=-1), 1, atol=1e-5)
        assert ((normals.mean(axis=1) * tris.mean(axis=1)).sum(axis=1) > 0).all()


def test_presentation_batch_rounds_boxes_but_keeps_hairline_parts_plain():
    batch = _presentation_batch()
    batch.box((1, 2, 3), (1.0, 0.5, 2.0), (0.4, 0.3, 0.2), yaw=0.0)
    assert len(batch.verts[-1]) > 12
    low, high = _bounds(batch)
    assert np.allclose(low, (0.5, 1.75, 2.0), atol=1e-5) and np.allclose(high, (1.5, 2.25, 4.0), atol=1e-5)
    batch.box((0, 0, 0), (0.5, 0.4, 0.012), (0.9, 0.9, 0.8))
    assert len(batch.verts[-1]) == 12


def test_box_entities_keep_footprint_height_and_policy_impostor():
    posts = dict(pos=(4.0, 1.0, 5.0), radius=0.13, height=1.05, shape="box", color=(148, 105, 41), semantic=7)
    block = dict(pos=(4.0, 1.0, 5.0), radius=0.5, height=0.95, shape="box", color=(200, 60, 40), semantic=7)
    for e, loose in ((posts, False), (block, False), (block, True)):
        batch = models.ModelBatch()
        fixtures.box_entity(batch, e, loose=loose)
        low, high = _bounds(batch)
        assert np.isclose(low[1], e["pos"][1] - e["height"] / 2, atol=1e-4)
        assert np.isclose(high[1], e["pos"][1] + e["height"] / 2, atol=0.05)
        reach = max(high[0] - e["pos"][0], e["pos"][0] - low[0])
        assert e["radius"] * 0.95 <= reach <= e["radius"] * 1.31
        # The same descriptor twice gives the same mesh: no random state.
        again = models.ModelBatch()
        fixtures.box_entity(again, e, loose=loose)
        assert np.array_equal(np.concatenate(batch.verts), np.concatenate(again.verts))
    # The policy impostor is untouched: still the plain 12-triangle box.
    policy = models.ModelBatch()
    models.entity(policy, block, 0.0)
    assert len(np.concatenate(policy.verts)) == 12
    plain = MeshBatch()
    plain.box((0, 0, 0), (1, 1, 1), (1, 1, 1))
    assert len(plain.verts[-1]) == 12
