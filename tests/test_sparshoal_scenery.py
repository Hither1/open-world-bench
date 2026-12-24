"""Presentation scenery is shared across campaigns and never moves with the camera."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from open_world_bench.campaign_world import shared_world
from open_world_bench.render.meshes import MeshBatch
from owb.render import dressing, sparshoal_scenery


@pytest.fixture(scope="module")
def island_layout():
    island = shared_world(2.0)
    layout = dressing.sparshoal_island_layout(SimpleNamespace(island=island))
    return island, layout


def test_each_site_has_non_task_scenery(island_layout):
    island, layout = island_layout
    summary = dressing.layout_summary(layout)
    assert not summary["collision"] and not summary["observation"]
    assert set(sparshoal_scenery.OBJECTS) <= set(summary["kinds"])
    for plan in island.regions.values():
        for sid, center in [("camp", plan.spawn), *plan.sites]:
            nearby = [p for p in layout.pieces if np.linalg.norm(p.xz - center) <= 45]
            assert len(nearby) >= 2, sid
            assert any(p.identity.startswith("yard:") for p in nearby), sid


def test_footprints_clear_routes_and_fixtures(island_layout):
    island, layout = island_layout
    centers = np.stack([p.xz for p in layout.pieces])
    radii = np.array([p.radius for p in layout.pieces])
    assert len(set(p.identity for p in layout.pieces)) == len(centers)
    # Check the tiled search against all segments, including cross-region roads.
    for i in range(0, len(centers), 256):
        xz = centers[i : i + 256]
        distances = dressing._segment_distance(xz, layout.routes)
        assert np.all(distances >= layout.route_margin + radii[i : i + 256])
    for road in island.roads:
        segments = np.stack((road[:-1], road[1:]), axis=1)
        assert np.all(dressing._segment_distance(centers, segments) >= radii + 5.5)
    for point in layout.points:
        assert np.all(np.linalg.norm(centers - point, axis=1) >= radii + layout.point_margin)
    for point, radius in layout.obstacles:
        assert np.all(np.linalg.norm(centers - point, axis=1) >= radii + radius)


def test_cover_is_fixed_in_world_space(island_layout):
    island, layout = island_layout

    def patches(x):
        batch = MeshBatch()
        count = sparshoal_scenery.ground_patches(layout, island, batch, [x, 21, 220], radius=23)
        assert count == len(batch.verts) > 10
        # Compare only the overlap, leaving two metres for the patch footprint.
        # Density varies across the two non-overlapping crescents.
        overlap = {}
        for vertices, colors in zip(batch.verts, batch.colors):
            center = vertices.reshape(-1, 3).mean(0)[[0, 2]]
            if all(np.linalg.norm(center - [eye_x, 220]) < 21 for eye_x in (765, 774)):
                overlap[vertices.tobytes()] = colors.tobytes()
        return overlap

    first = patches(765)
    assert first and first == patches(774)


@pytest.mark.parametrize("kind", sparshoal_scenery.OBJECTS)
def test_scenery_meshes_are_grounded_and_fit_their_footprints(kind):
    radius, _ = sparshoal_scenery.OBJECTS[kind]
    for seed in (0, 7, 31):
        v, colors, normals, tags, glow = dressing.structure_template(kind, seed)
        assert len(v) == len(colors) == len(normals) == len(tags) == len(glow)
        assert np.isfinite(v).all() and np.isfinite(normals).all()
        assert v[..., 1].min() <= 0 < v[..., 1].max()
        assert np.max(np.linalg.norm(v[..., [0, 2]], axis=-1)) <= radius
        assert not glow.any()


def test_archived_approach_detours_are_clear(island_layout):
    """The archived campaigns also exercise detours off the straight segments."""
    root = Path(__file__).resolve().parents[1] / "assets/evaluation/sparshoal-campaign-v2"
    for folder, scale in (("full-seed7", 2.0), ("alternate-seed19", 0.5)):
        if scale == 2.0:
            _, layout = island_layout
        else:
            layout = dressing.sparshoal_island_layout(SimpleNamespace(island=shared_world(scale)))
        traces = sorted((root / folder).glob("*/actions.jsonl"))
        assert len(traces) == 3
        for trace in traces:
            with trace.open() as rows:
                positions = np.array([json.loads(row)["position_after"] for row in rows])
            assert dressing.min_clearance(layout, positions[:, [0, 2]]) > 1, trace
