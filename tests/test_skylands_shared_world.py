"""Skylands Tasks A and B run in one world (owb/env/skylands_campaign.py).

Builds the full-scale world (a few minutes, about 3.5 GB), so it is not in the CI list.
"""
import numpy as np

from owb.env.skylands_campaign import SkylandsCampaignEnv


def _static_cells(env):
    """World voxels with the moving platform decks (vehicles, not terrain) masked out."""
    vox = env.world.vox.copy()
    for mover in env.movers.values():
        for cell in mover["under"]:
            vox[cell] = 255
    return vox


def test_both_tasks_and_every_seed_share_one_world():
    worlds, creatures, decks = {}, {}, {}
    for task, seed in (("a", 7), ("b", 7), ("a", 11)):
        env = SkylandsCampaignEnv(task, seed)
        env.reset(seed=seed)
        worlds[(task, seed)] = _static_cells(env)
        decks[(task, seed)] = {c for m in env.movers.values() for c in m["under"]}
        # Craft routes come from the world's geometry, never the run seed.
        routes = {rid: [np.round(q, 3).tolist() for q in r["route"]] for rid, r in env.rafts.items()}
        assert routes == worlds.setdefault(("routes", task), routes), (task, seed)
        creatures[(task, seed)] = sorted(tuple(np.round(n.pos, 1)) for n in env.npcs.npcs if n.kind != "horse")
        assert env.relief_summary == worlds.setdefault("relief", env.relief_summary)
        assert len(env.architecture) == worlds.setdefault("architecture", len(env.architecture))
        env.close()
    ref = worlds[("a", 7)]
    for key in (("b", 7), ("a", 11)):
        other = worlds[key]
        both = (ref != 255) & (other != 255)   # ignore every task's platform decks
        assert np.array_equal(ref[both], other[both]), key
    assert creatures[("a", 7)] != creatures[("a", 11)]   # creatures are placed per run


def test_world_does_not_depend_on_which_task_authors_it():
    """The first environment in a process authors the cached world; Task A and
    Task B must author the same one (the banks were collected in separate processes)."""
    from owb.env import skylands_campaign as SC
    saved = dict(SC._STATIC)
    try:
        cells = {}
        for task in ("a", "b"):
            SC._STATIC.clear()
            env = SkylandsCampaignEnv(task, 7)
            env.reset(seed=7)
            cells[task] = SC._STATIC[SC.WORLD_SEED]["world"].vox.copy()
            env.close()
        assert np.array_equal(cells["a"], cells["b"])
    finally:
        SC._STATIC.clear()
        SC._STATIC.update(saved)
