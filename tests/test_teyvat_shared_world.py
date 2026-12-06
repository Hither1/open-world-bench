"""Every Teyvat branching task runs on one fixed island.

Terrain, vegetation, buildings and gate frames must not depend on the task or
on the episode seed; tasks only choose live fixtures and a regional camp.
"""
import hashlib
import json

import numpy as np
import pytest

from open_world_bench.campaign_env import TeyvatCampaignEnv
from open_world_bench.campaign_world import TASKS, region_at, shared_world


def landscape_digest(env):
    w = env.world
    h = hashlib.sha256()
    for array in (w.terrain.height, w.terrain.moisture, w.props.pos, w.props.kind, w.props.scale, w.props.yaw):
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(json.dumps([b.metadata() for b in w.architecture.buildings], sort_keys=True, default=str).encode())
    return h.hexdigest()


def initial_seals(env):
    return sorted((g['id'], tuple(np.round(g['position'], 4))) for g in env.world.architecture.closed())


@pytest.mark.parametrize('scale', [.5, 2.0])
def test_landscape_and_architecture_are_identical_across_tasks_and_seeds(scale):
    digests, seals, configs = set(), set(), set()
    for task in TASKS:
        with TeyvatCampaignEnv(task, seed=7, render_enabled=False, geography_scale=scale, width=16, height=12) as env:
            for seed in (7, 19, 123):
                env.reset(seed=seed)
                digests.add(landscape_digest(env))
                seals.add(tuple(initial_seals(env)))
                configs.add(repr(env.world.terrain.cfg))
                assert env.world.cfg.seed == env.world.terrain.cfg.seed  # visual identity is the island's
    assert len(digests) == len(seals) == len(configs) == 1


def test_seeds_still_vary_puzzles_but_never_site_positions():
    with TeyvatCampaignEnv('cleansing', seed=7, render_enabled=False, geography_scale=.5, width=16, height=12) as env:
        env.reset(seed=7)
        centres = {k: s.center for k, s in env.campaign.sites.items()}
        orders = {k: env.campaign.sequence(s) for k, s in env.campaign.sites.items()}
        spawn = env.campaign.spawn_xz.copy()
        env.reset(seed=19)
        assert centres == {k: s.center for k, s in env.campaign.sites.items()}
        assert np.array_equal(spawn, env.campaign.spawn_xz)
        assert orders != {k: env.campaign.sequence(s) for k, s in env.campaign.sites.items()}


@pytest.mark.parametrize('task', TASKS)
def test_each_task_lives_in_its_own_region_of_the_island(task):
    with TeyvatCampaignEnv(task, seed=7, render_enabled=False, geography_scale=2.0, width=16, height=12) as env:
        env.reset(seed=7)
        assert {region_at(e.pos[0], e.pos[2], 2.0) for e in env.world.entities.values()} == {task}
        half = env.world.terrain.cfg.size/2
        for e in env.world.entities.values():
            assert max(abs(e.pos[0]), abs(e.pos[2])) < half-40
            assert e.pos[1] > env.world.terrain.cfg.sea_level+2


def test_other_regions_keep_their_seals_closed_but_outside_task_progress():
    with TeyvatCampaignEnv('summit', seed=7, render_enabled=False, geography_scale=.5, width=16, height=12) as env:
        env.reset(seed=7)
        arch = env.world.architecture
        own = {g['id'] for g in arch.active()}
        other = {g['id'] for g in arch.static}
        assert own == {'summit_ward'}
        assert other == {'heart_ward', 'temple_0_door', 'temple_1_door', 'temple_2_door', 'zenith_door'}
        heart = next(g for g in arch.static if g['id'] == 'heart_ward')
        center = np.asarray(heart['position'])+(0, 1.0, 0)
        assert arch.blocked(center[None], margin=0)[0]
        env.campaign.facts.add('ascent')
        assert not arch.active() and {g['id'] for g in arch.closed()} == other


def test_snow_stays_on_the_massif_and_sand_in_the_desert():
    w = shared_world(2.0)
    t = w.terrain
    for task, region in w.regions.items():
        heights = t.height_at(region.points[:, 0], region.points[:, 1])
        if task == 'summit':
            assert heights.max() > t.cfg.snow_line  # the upper shards are snowy
        else:
            assert heights.max() < t.cfg.snow_line-30  # snow blending starts 30 m below the line
    from open_world_bench.campaign_world import sand_weight
    camps = np.array([w.regions[task].spawn for task in TASKS])
    assert np.allclose(sand_weight(camps[:, 0], camps[:, 1], 2.0), (0, 0, 1))


def test_emberwick_stands_clear_of_every_task_and_the_road_links_the_camps():
    from open_world_bench.campaign_world import TOWN_CLEARANCE, TOWN_PLAN, TOWN_RADIUS, road_weight
    w = shared_world(2.0)
    town = np.asarray(w.town)
    homes = [b for b in w.buildings if b.id.startswith('town:')]
    assert len(homes) == len(TOWN_PLAN)
    points = np.concatenate([r.points for r in w.regions.values()])
    assert np.min(np.linalg.norm(points-town, axis=1)) > TOWN_CLEARANCE     # no fixture in or beside the town
    ground = [b.pos[1] for b in homes]
    assert np.ptp(ground) < .05                                             # one level shelf
    for b in homes:
        assert np.linalg.norm(np.asarray(b.pos)[[0, 2]]-town) < TOWN_RADIUS
    # The street through the square stays walkable; walls are solid.
    street = np.array([(town[0]+a, ground[0]+.9, town[1]) for a in np.linspace(-TOWN_RADIUS, TOWN_RADIUS, 80)])
    assert not w.architecture.blocked(street).any()
    house = next(b for b in homes if b.kind == 'timber_house')
    assert w.architecture.blocked(np.asarray(house.pos)[None]+(0, 1.0, 0))[0]
    # Packed earth at every camp and in the square, grass away from the road.
    camps = np.array([w.regions[t].spawn for t in TASKS])
    assert np.all(road_weight(w, camps[:, 0], camps[:, 1]) > .99)
    assert road_weight(w, town[0], town[1]) > .99
    assert road_weight(w, town[0], town[1]+150) == 0
    assert w.terrain.road_weight(camps[0, 0], camps[0, 1]) > .99            # what renderers and the map read
    # No tree or rock stands on the road.
    on_road = road_weight(w, w.props.pos[:, 0], w.props.pos[:, 2])
    assert on_road.max() < .5


def test_compact_islands_have_the_road_but_no_town():
    w = shared_world(.5)
    assert w.town is None and len(w.roads) == 2
    assert not any(b.id.startswith('town:') for b in w.buildings)
