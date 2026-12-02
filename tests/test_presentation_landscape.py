"""Presentation landscape: framing, set pieces, and ground detail never touch simulation."""
import json
from pathlib import Path

import numpy as np
import pytest

from owb.render import dressing

ROOT = Path(__file__).resolve().parents[1]


def _trace(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return np.array([row["position_after"] for row in rows], float)[:, [0, 2]]


def test_wildlands_set_pieces_clear_the_recorded_reference_trace():
    from owb.env.wildlands_reference import WildlandsReferenceEnv
    for task in "ab":
        env = WildlandsReferenceEnv(task, 7)
        env.reset(seed=7)
        layout = dressing.wildlands_reference_layout(env)
        assert layout.pieces
        # The verified traces in the shared world (the demo traces predate it).
        positions = _trace(ROOT / f"assets/evaluation/working-memory/wildlands/task-{task}-seed-7/actions.jsonl")
        assert dressing.min_clearance(layout, positions) > 1.0
        env.close()


def test_horizon_ridges_stay_outside_the_walkable_square():
    from open_world_bench.render.meshes import MeshBatch
    batch = MeshBatch()
    dressing.horizon_ridges(batch, center=(80, 80), half_extent=80, inner_gap=10, depth=200,
                            floor=6, peak=80, identity="test")
    vertices = np.concatenate(batch.verts).reshape(-1, 3)
    inside = (np.abs(vertices[:, 0] - 80) < 80) & (np.abs(vertices[:, 2] - 80) < 80)
    assert not inside.any()


def test_relay_parts_stand_on_foundations():
    from open_world_bench.render.assets import add_detailed_entity
    from open_world_bench.render.meshes import MeshBatch
    for role in ("source", "vane", "drain", "core"):
        batch = MeshBatch()
        add_detailed_entity(batch, "pillar", np.zeros(3), 0.0, False, 100, identity=("relay", role),
                            visual_role=role)
        vertices = batch.finish()[0].reshape(-1, 3)
        footing = vertices[vertices[:, 1] < .1]
        # A footing wider than the shaft, set at ground level.
        assert np.ptp(footing[:, 0]) > 1.4 and np.ptp(footing[:, 2]) > 1.4
