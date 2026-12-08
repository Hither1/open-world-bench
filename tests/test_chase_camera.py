"""Presentation chase camera: a parked creature must not hide the traveler."""
import numpy as np

from owb.core import blocks as B
from owb.render.camera import _box_entry, chase_camera, creature_boxes
from owb.world.voxel import VoxelWorld


def _flat_world():
    w = VoxelWorld(40, 24, 40, sea_level=2)
    w.fill_box((0, 0, 0), (39, 4, 39), B.GRASS)
    return w


def _blocked(eye, target, boxes):
    d = target - eye
    n = float(np.linalg.norm(d))
    return any((t := _box_entry(eye, d / n, c, h)) is not None and t < n - 0.3 for c, h in boxes)


def test_view_swings_round_a_parked_horse():
    world = _flat_world()
    feet = np.array((20.5, 5.0, 20.5))
    heading = np.array((1.0, 0.0, 0.0))
    eye, target = chase_camera(world, feet, heading)
    # Park a horse broadside halfway along the default line of sight.
    middle = feet + (eye - feet) * 0.45
    horse = dict(kind="horse", pos=(middle[0], feet[1] + 0.9, middle[2]), height=1.8, radius=0.6,
                 yaw=float(np.arctan2(heading[0], -heading[2])), npc=3)
    boxes = creature_boxes([horse], feet)
    assert len(boxes) == 3
    assert _blocked(eye, target, boxes)
    eye2, target2 = chase_camera(world, feet, heading, obstacles=boxes)
    assert not _blocked(eye2, target2, boxes)


def test_ridden_horse_and_small_creatures_are_not_obstacles():
    feet = np.zeros(3)
    entities = [dict(kind="horse", pos=(1, 0.9, 0), height=1.8, ridden=True),
                dict(kind="bird", pos=(1, 1, 0), height=0.3),
                dict(kind="horse", pos=(40, 0.9, 0), height=1.8)]
    assert creature_boxes(entities, feet) == []
