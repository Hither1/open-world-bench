"""The mainland plan shared by the Redpine world and the Rivetcliff surface.

Both environments are set on the same land, as two visits to one country: the
same coastline, the same low central heartland, and the same ring of regions
around it. Each world keeps its own size, sites, roads and waterways; the plan
only fixes the large picture, in coordinates normalised to the map (u east,
v south, both 0..1), so a 160 m world and a 1.3 km world read as the same map.

    westwood    wooded hills in the north-west
    shelf       terraced sandstone tableland in the north-east
    heartland   the low central meadow basin, with one hill for a keep
    reedmere    marsh lowland in the south-west
    greywall    bare quarry rock in the south-east
    frostcrown  the snow range along the southern edge

Everything here is a fixed function of (u, v): no world seed, no RNG. Each world
adds its own seeded detail on top (see owb/world/relief.py), and nothing in
this module moves a site, a road or a mechanism.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from ..core import blocks as B, noise as N

REGIONS = ("downs", "heartland", "frostcrown", "shelf", "greywall", "reedmere", "westwood")
HEART = (0.5, 0.48)          # centre of the heartland basin
KEEP_HILL = (0.543, 0.385)   # the one hill inside it, flat-topped for a keep; clear of the
                             # Rivetcliff glide corridors, and beside the Redpine kitchen
KEEP_RISE = 18.0             # metres


def uv(shape):
    u = (np.arange(shape[0], dtype=np.float32)[:, None] + .5) / shape[0]
    v = (np.arange(shape[1], dtype=np.float32)[None, :] + .5) / shape[1]
    return np.broadcast_to(u, shape), np.broadcast_to(v, shape)


def _smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _bump(u, v, cu, cv, ru, rv):
    return np.exp(-(((u - cu) / ru) ** 2 + ((v - cv) / rv) ** 2))


def _wave(t, *terms):
    return sum(a * np.sin(2 * np.pi * (f * t + p)) for a, f, p in terms)


def weights(shape):
    """Region weights in 0..1 (they overlap softly at the borders)."""
    u, v = uv(shape)
    # Region borders wander, so no region is an ellipse on the map.
    du = _wave(v, (.035, 1.7, .15), (.015, 4.3, .6)) + _wave(u, (.012, 5.1, .3))
    dv = _wave(u, (.035, 1.3, .55), (.015, 3.9, .1)) + _wave(v, (.012, 4.7, .8))
    # ... and break up at a finer grain, identically in both worlds.
    du = du + .13 * N.fbm2(u * 5, v * 5, 4101, 5)
    dv = dv + .13 * N.fbm2(u * 5, v * 5, 4102, 5)
    a, b = u + du, v + dv
    frost = _smooth(.80, .93, v + _wave(u, (.03, 1.5, .2), (.012, 4.1, .7)))
    return dict(
        heartland=_bump(a, b, *HEART, .22, .18),
        frostcrown=frost,
        shelf=_bump(a, b, .86, .20, .17, .16),
        greywall=_bump(a, b, .80, .74, .15, .12) * (1 - frost),
        reedmere=_bump(a, b, .24, .76, .17, .13) * (1 - frost),
        westwood=_bump(a, b, .20, .20, .18, .16),
        keep_hill=_smooth(.25, .6, _bump(u, v, *KEEP_HILL, .045, .045)),
    )


def regions(shape):
    """Index into REGIONS for every column ('downs' where no region is strong)."""
    w = weights(shape)
    stack = np.stack([np.full(shape, .35, np.float32)] + [w[name] for name in REGIONS[1:]])
    return np.argmax(stack, axis=0).astype(np.uint8)


def uplift(shape):
    """Factor on each world's own relief: near zero across the heartland and the
    marsh, high along the snow range, in between elsewhere."""
    w = weights(shape)
    s = .8 * (1 - .85 * w["heartland"]) * (1 - .75 * w["reedmere"])
    s = s + 1.3 * w["frostcrown"] + .7 * w["shelf"] + .6 * w["greywall"] + .25 * w["westwood"]
    return s.astype(np.float32)


def inland(shape):
    """Signed distance to the coast in map fractions: positive on land. Sea
    along the west, a strip along the north-west, a bay in the south-west
    corner, a cove in the north-east corner and a small bay in the east."""
    u, v = uv(shape)
    west = .05 + _wave(v, (.018, 1.3, .1), (.01, 3.7, .4))
    fade = _smooth(.42, .62, u)
    north = (.055 + _wave(u, (.012, 2.1, .3))) * (1 - fade) - .02 * fade
    east = .975 + _wave(v, (.008, 2.3, .7)) - .04 * np.exp(-((v - .49) / .04) ** 2)
    d = np.minimum(np.minimum(u - west, v - north), east - u)
    d = np.minimum(d, np.hypot(u, 1 - v) - .15)
    d = np.minimum(d, np.hypot(1 - u, v) - .09)
    return d.astype(np.float32)


class Relief:
    """What owb.world.relief.raise_ground takes as ``plan``: the regional
    factor on the uplift, the sandstone terraces, and each region's ground."""

    def __init__(self, shape):
        self.shape = shape
        self.w = weights(shape)
        self.scale = uplift(shape)
        self.region = regions(shape)

    def shape_uplift(self, U, mesa):
        U = np.maximum(U * self.scale, KEEP_RISE * self.w["keep_hill"])
        shelf = self.w["shelf"] > .4
        U = np.where(shelf, np.round(U / 6.0) * 6.0, U)       # tableland steps
        return U, np.where(shelf, 1.0, mesa * (self.region != 2))

    def cover(self, top, rise, slope, hashv):
        """Ground cover of raised land by region (``rise`` in metres)."""
        name = lambda n: self.region == REGIONS.index(n)
        top = np.where(name("frostcrown") & (rise >= 7), np.where(slope < 1.6, B.SNOW, B.STONE), top)
        top = np.where(name("shelf") & (rise >= 2), np.where(slope < 1.2, B.SAND, top), top)
        grey = name("greywall") & (rise >= 3)
        top = np.where(grey, np.where(hashv < .3, B.GRAVEL, B.STONE), top)
        top = np.where(name("reedmere") & (rise <= 3) & (hashv < .45), B.MUD, top)
        return top


def shape_fields(cfg, f, *, level):
    """Fit a procedural field set (owb.world.worldgen) to the plan: the plan's
    coast replaces the generator's own, the heartland settles toward ``level``,
    the southern range rises, and climate follows the regions. In place."""
    shape = f["h"].shape
    w = weights(shape)
    sea = float(cfg.sea_level)
    d = inland(shape) * min(shape)                       # metres from the coast
    h = f["h"].astype(np.float32)
    h = np.where(d > 0, np.maximum(h, sea + 1.2 + .9 * np.clip(d, 0, 8)),
                 np.minimum(h, sea - 1 - .6 * np.clip(-d, 0, 6)))
    land = d > 0
    h = np.where(land, level + (h - level) * (1 - .7 * w["heartland"]), h)
    h = np.where(land, h + 8 * w["frostcrown"], h)
    h = np.clip(h, 2.0, cfg.size_y - 10.0)
    f["h"] = h.astype(np.float32)
    gx, gz = np.gradient(h)
    f["slope"] = np.sqrt(gx * gx + gz * gz).astype(np.float32)
    f["river"] = np.zeros_like(f["river"])               # the world authors its own river
    # Climate by region: snow only on the southern range, dry ground only on
    # the sandstone shelf, woodland in the north-west and around the marsh.
    f["temp"] = np.where(w["frostcrown"] > .5, np.minimum(f["temp"], -.9),
                         np.maximum(f["temp"], -.8)).astype(np.float32)
    f["arid"] = np.where(w["shelf"] > .4, np.maximum(f["arid"], .93), np.minimum(f["arid"], .7)).astype(np.float32)
    wet = np.maximum(w["westwood"], w["reedmere"])
    f["moisture"] = np.clip(np.where(wet > .4, np.maximum(f["moisture"], .6),
                                     f["moisture"] * (1 - .5 * w["heartland"])), 0, 1).astype(np.float32)
    f["volcanic"] = np.zeros_like(f["volcanic"])


def seal_sea_caves(world):
    """Close cave openings below the waterline, so the plan's sea is held by
    rock: air beside sea water, at or below sea level, becomes stone."""
    vox = world.vox[:, :world.sea_level + 1, :]
    water = vox == B.WATER
    beside = np.zeros_like(water)
    beside[1:] |= water[:-1]; beside[:-1] |= water[1:]
    beside[:, :, 1:] |= water[:, :, :-1]; beside[:, :, :-1] |= water[:, :, 1:]
    vox[beside & (vox == B.AIR)] = B.STONE


def flood_coast(world, keep, *, level, ylo, yhi, margin=10.0, shore=4):
    """Lay the plan's sea on a world that has none (the Rivetcliff surface):
    water up to ``level`` on a sand bed wherever the plan has sea, at least
    ``margin`` metres from ``keep``, held by a beach one block above the water.
    Columns are sealed below the bed, so nothing drains into caverns.
    Returns the sea and beach mask."""
    vox = world.vox
    shape = (vox.shape[0], vox.shape[2])
    sea = (inland(shape) < 0) & (distance_transform_edt(~keep) >= margin)
    labels, count = label(sea)
    if count:
        sizes = np.bincount(labels.ravel())
        sea &= sizes[labels] >= 60
    if not sea.any():
        return sea
    solid = B.SOLID[vox[:, ylo:yhi, :]] & ~np.isin(vox[:, ylo:yhi, :], (B.LOG, B.LEAVES))
    G = ylo + solid.shape[1] - 1 - np.argmax(solid[:, ::-1, :], axis=1)
    G = np.where(solid.any(axis=1), G, ylo)
    depth = np.clip(1 + distance_transform_edt(sea) / 3.0, 2, 5).astype(int)
    for x, z in zip(*np.nonzero(sea)):
        col = vox[x, :, z]
        bed = level - int(depth[x, z])
        col[min(int(G[x, z]) + 1, bed - 3):bed] = B.STONE
        col[bed] = B.SAND
        col[bed + 1:level + 1] = B.WATER
        col[level + 1:yhi] = B.AIR
    beach = binary_dilation(sea, iterations=shore) & ~sea
    for x, z in zip(*np.nonzero(beach)):
        col = vox[x, :, z]
        g = int(G[x, z])
        # Rock under the beach down past the deepest bed: the surface may be a
        # thin roof over caverns, and the sea must not find them.
        wall = col[level - 8:level + 1]
        wall[~B.SOLID[wall]] = B.STONE
        if g <= level + 2:
            top = max(g, level + 1)
            col[g:top] = B.DIRT
            col[top] = B.SAND
            col[top + 1:yhi] = B.AIR
    return sea | beach
