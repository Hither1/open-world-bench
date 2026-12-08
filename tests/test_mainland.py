"""The mainland plan shared by the Wildlands world and the Skylands surface."""
import numpy as np

from owb.core import blocks as B
from owb.world import mainland as M

WILD, SKY = (160, 160), (1280, 1408)


def _resample(a, shape):
    xs = (np.arange(shape[0]) + .5) / shape[0] * a.shape[0]
    zs = (np.arange(shape[1]) + .5) / shape[1] * a.shape[1]
    return a[xs.astype(int)][:, zs.astype(int)]


def test_plan_is_the_same_map_at_both_scales():
    # The same regions and the same coast, whatever the world's size.
    assert (_resample(M.regions(SKY), WILD) == M.regions(WILD)).mean() > .97
    assert (_resample(M.inland(SKY) > 0, WILD) == (M.inland(WILD) > 0)).mean() > .99


def test_plan_has_a_central_heartland_ringed_by_regions():
    r = M.regions(WILD)
    name = lambda n: r == M.REGIONS.index(n)
    assert r[80, 77] == M.REGIONS.index("heartland")
    centre = lambda mask: np.argwhere(mask).mean(0) / np.array(WILD)
    assert centre(name("frostcrown"))[1] > .85                      # south
    assert centre(name("shelf"))[0] > .7 and centre(name("shelf"))[1] < .35      # north-east
    assert centre(name("westwood"))[0] < .35 and centre(name("westwood"))[1] < .35
    assert centre(name("reedmere"))[0] < .4 and centre(name("reedmere"))[1] > .65
    assert centre(name("greywall"))[0] > .6 and centre(name("greywall"))[1] > .6
    up = M.uplift(WILD)
    assert up[name("heartland")].mean() < .5 * up[name("downs")].mean() < up[name("frostcrown")].mean()
    sea = M.inland(WILD) < 0
    assert sea[:4].mean() > .9 and .02 < sea.mean() < .2 and not sea[40:120, 30:130].any()


def test_wildlands_world_follows_the_plan():
    from owb.env.wildlands_reference import WildlandsReferenceEnv
    env = WildlandsReferenceEnv('a', 7)
    try:
        env.reset(seed=7)
        w = env.world
        top = w.vox.shape[1] - 1 - np.argmax(w.vox[:, ::-1, :] != B.AIR, axis=1)
        surface = w.vox[np.arange(160)[:, None], top, np.arange(160)[None, :]]
        sea = M.inland(WILD) < 0
        assert (surface[sea] == B.WATER).mean() > .85     # the rest is graded bank below the course
        r = M.regions(WILD)
        snow = np.isin(surface, (B.SNOW, B.SNOW_PACK, B.ICE))
        assert snow[r == M.REGIONS.index("frostcrown")].mean() > .3
        assert snow[r != M.REGIONS.index("frostcrown")].mean() < .03
    finally:
        env.close()
