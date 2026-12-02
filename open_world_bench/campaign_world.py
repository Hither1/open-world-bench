"""One fixed Teyvat island shared by every branching task.

Blightroot Valley (``cleansing``, west), the Frostfall massif (``summit``,
centre) and the Zenith desert (``desert``, east) are three regions of the same
island. Terrain, vegetation, buildings and gate frames are built once per
geography scale from fixed design data: neither the task nor the episode seed
moves them. A task only decides which fixtures are live and at which regional
camp the expedition starts. Seeds vary puzzle orders and the simulation RNG.

Each region keeps the relief its task was designed and validated on, moved as
a whole (translation only); neighbouring regions blend across the gaps between
them. The massif is lifted so that snow stays on the mountain.

Design units are metres at geography scale 1; positions in metres are design
units times the scale. Heights are not scaled. Visual detail is keyed to
``WORLD_SEED``, never to the simulation RNG.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import math3d as mth
from .architecture import Architecture, Building, RADII
from .scatter import PropField, scatter_props, PINE, ROCK, BOULDER, CRYSTAL
from .terrain import Terrain, TerrainConfig

WORLD_VERSION = 'teyvat-shared-world-v1'
WORLD_SEED = 7                      # identity of the island's visual detail
TASKS = ('cleansing', 'summit', 'desert')   # west to east
REGIONS = dict(cleansing=(-420.0, 0.0), summit=(0.0, 0.0), desert=(420.0, 0.0))
REGION_NAMES = dict(cleansing='Blightroot Valley', summit='Frostfall massif', desert='Zenith desert')
SIZE = 1600.0                       # map square side, design units (sea beyond the shore)
RESOLUTION = 641                    # 2.5 design units per heightmap cell, as before
SUMMIT_LIFT = 30.0                  # massif height above its original design
SNOW_LINE = 32.0 + SUMMIT_LIFT      # original summit snow line, lifted with the massif
TREE_LINE = 50.0 + SUMMIT_LIFT
MAX_HEIGHT = 100.0
MOISTURE = dict(cleansing=.7, summit=.38, desert=.12)
PAD_RADIUS, PAD_EDGE = 28.0, 10.0   # metres; level ground under fixtures
PROP_CLEARANCE, ROUTE_CLEARANCE = 16.0, 4.0


def terrain_config(scale: float) -> TerrainConfig:
    return TerrainConfig(seed=WORLD_SEED, size=SIZE*scale, resolution=RESOLUTION, max_height=MAX_HEIGHT,
                         snow_line=SNOW_LINE, tree_line=TREE_LINE)


def region_weights(x, z):
    """Partition of unity over design coordinates: dict task -> weight."""
    x = np.asarray(x, np.float64)
    summit = 1.0-mth.smoothstep(155.0, 232.0, np.abs(x))
    rest = 1.0-summit
    return dict(cleansing=rest*(x < 0), summit=summit, desert=rest*(x >= 0))


def region_at(x, z, scale: float) -> str:
    """Region containing a point given in metres."""
    w = region_weights(float(x)/scale, float(z)/scale)
    return max(TASKS, key=lambda t: float(w[t]))


def sand_weight(x, z, scale: float):
    """Desert ground cover in [0, 1] at points given in metres (presentation)."""
    return np.asarray(region_weights(np.asarray(x)/scale, np.asarray(z)/scale)['desert'], np.float32)


def _relief(task, x, z):
    """The relief each task was designed on, in its own regional frame."""
    if task == 'summit':
        return SUMMIT_LIFT+12+48/(1+np.exp((z+45)/40))+2.2*np.sin(x/40)*np.cos(z/51)
    if task == 'cleansing':
        return 18+4*np.sin(x/57)*np.cos(z/71)+3*np.cos((x+z)/85)
    return 18+3*np.sin(x/43)+2*np.cos(z/38)+4*np.exp(-((z+160)/55)**2)


def _coast(x, z):
    """0 inland, 1 at sea: a rounded, irregular shore around all three regions.

    A superellipse with fixed angular harmonics; every fixture lies at d <= 0.92."""
    a, b, zc = 680.0, 340.0, -40.0
    angle = np.arctan2((z-zc)/b, x/a)
    wobble = 1+.045*np.sin(3*angle+1.1)+.03*np.sin(7*angle+2.3)+.018*np.sin(13*angle+.4)
    d = ((np.abs(x)/a)**4+(np.abs(z-zc)/b)**4)**.25/wobble
    return np.clip((d-1)/.09, 0, 1)


def _author_terrain(terrain: Terrain, scale: float) -> None:
    axis = np.linspace(-terrain._half, terrain._half, terrain.cfg.resolution)/scale
    x, z = np.meshgrid(axis, axis, indexing='ij')
    weights = region_weights(x, z)
    height = sum(weights[t]*_relief(t, x-REGIONS[t][0], z-REGIONS[t][1]) for t in TASKS)
    coast = _coast(x, z)
    terrain.height[:] = height*(1-coast)-8*coast
    terrain.moisture[:] = sum(weights[t]*MOISTURE[t] for t in TASKS)
    terrain.mountain_mask[:] = weights['summit']*(1-coast)


@dataclass(frozen=True)
class RegionPlan:
    """Fixed fixture geometry of one region, read from its task definition."""
    task: str
    spawn: np.ndarray               # (2,) metres
    pads: np.ndarray                # (k, 2) level-ground centres
    points: np.ndarray              # (n, 2) every fixture
    sites: tuple                    # (site id, centre) in construction order
    gates: tuple                    # gate dicts, positions on the final terrain


@dataclass
class SharedWorld:
    scale: float
    terrain: Terrain
    props: PropField
    buildings: list
    architecture: Architecture
    regions: dict

    def closed_gates(self, task):
        """Seals of the other regions: closed in this task's world state."""
        return [dict(g, opens=None) for t, plan in self.regions.items() if t != task for g in plan.gates]

    def metadata(self):
        return dict(version=WORLD_VERSION, world_seed=WORLD_SEED, geography_scale=self.scale,
                    regions={t: dict(name=REGION_NAMES[t], offset=[c*self.scale for c in REGIONS[t]],
                                     spawn=self.regions[t].spawn.tolist()) for t in TASKS})


def _plan(terrain, task, scale):
    """Build the task's fixtures on a scratch world to read their placement."""
    from .campaign_tasks import Campaign
    from .world import World, WorldConfig
    empty = PropField(np.empty((0, 3), np.float32), np.empty(0, np.float32), np.empty(0, np.float32),
                      np.empty(0, np.int8))
    probe = World(WorldConfig(seed=WORLD_SEED, terrain=terrain.cfg), terrain=terrain, props=empty)
    # The seed only orders elements and receivers; the set of points is fixed.
    c = Campaign(probe, task, 0, scale)
    pads = [s.center for s in c.sites.values()]+[c.spawn_xz]
    pads += [probe.get(eid).pos[[0, 2]] for eid, (sid, _) in c.roles.items() if sid not in c.sites]
    points = np.array([e.pos[[0, 2]] for e in probe.entities.values()], np.float64)
    return c, np.asarray(pads, np.float64), points


def _level_pads(terrain, pads):
    axis = np.linspace(-terrain._half, terrain._half, terrain.cfg.resolution)
    x, z = np.meshgrid(axis, axis, indexing='ij')
    for cx, cz in pads:
        h = float(terrain.height_at(cx, cz))
        weight = np.clip((PAD_RADIUS-np.hypot(x-cx, z-cz))/PAD_EDGE, 0, 1)
        terrain.height[:] = terrain.height*(1-weight)+h*weight


def _segment_distance(points, segments):
    """Minimum distance from each (n, 2) point to any (m, 2, 2) segment."""
    out = np.full(len(points), np.inf)
    if not len(segments) or not len(points):
        return out
    a, d = segments[:, 0], segments[:, 1]-segments[:, 0]
    length = np.maximum(np.sum(d*d, axis=1), 1e-8)
    for i in range(0, len(points), 1024):
        p = points[i:i+1024, None, :]-a[None]
        t = np.clip(np.sum(p*d[None], axis=2)/length[None], 0, 1)
        out[i:i+1024] = np.min(np.linalg.norm(p-t[..., None]*d[None], axis=2), axis=1)
    return out


def _pairs(points):
    return np.array([(a, b) for i, a in enumerate(points) for b in points[i+1:]]).reshape(-1, 2, 2)


def _buildings(terrain, task, plan, segments, index, buildings):
    """Regional shelters and gate frames, as each task originally placed them."""
    def ground(xz):
        return (float(xz[0]), float(terrain.height_at(*xz)), float(xz[1]))
    for i, (sid, center) in enumerate(plan.sites):
        seed = WORLD_SEED*100+10*index+i
        if task == 'cleansing':
            # Open shrine pavilions frame the actual ritual sockets.
            buildings.append(Building('shelter:'+sid, 'pavilion', ground(center), 0, seed))
            continue
        kind = ('timber_house', 'windmill', 'watchtower')[i % 3] if task == 'summit' else 'watchtower'
        r = RADII[kind]
        for angle in np.arange(12)*np.pi/6:
            xz = np.asarray(center)+np.array((np.cos(angle), np.sin(angle)))*32
            if _segment_distance(xz[None], segments)[0] < r+2:
                continue
            if any(np.linalg.norm(xz-np.asarray(b.pos)[[0, 2]]) < r+RADII[b.kind]+2 for b in buildings):
                continue
            samples = xz+np.array([(a, b) for a in (-r, 0, r) for b in (-r, 0, r)])
            hs = terrain.height_at(samples[:, 0], samples[:, 1])
            if np.ptp(hs) > 3.2:
                continue
            buildings.append(Building('shelter:'+sid, kind, (float(xz[0]), float(hs.max()), float(xz[1])),
                                      float(np.arctan2(xz[0]-center[0], xz[1]-center[1])),
                                      seed, float(np.ceil(np.ptp(hs)*10)/10)))
            break
    for i, g in enumerate(plan.gates):
        buildings.append(Building('frame:'+g['id'], 'ruin_gate', tuple(g['position']), 0,
                                  WORLD_SEED*101+10*index+i))


def _vegetation(terrain, scale, regions, buildings):
    props = scatter_props(terrain, WORLD_SEED, .65)
    design = props.pos[:, [0, 2]]/scale
    weights = region_weights(design[:, 0], design[:, 1])
    kind = props.kind.copy()
    keep = (weights['desert'] < .5) | np.isin(kind, (ROCK, BOULDER, CRYSTAL))
    kind[(weights['summit'] >= .5) & np.isin(kind, (0, 1, 2, 3))] = PINE
    xz = props.pos[:, [0, 2]].astype(np.float64)
    # Conservative route corridors are world construction, not render cutaways.
    for plan in regions.values():
        near = np.min(np.linalg.norm(xz[:, None]-plan.points[None], axis=2), axis=1)
        keep &= near >= PROP_CLEARANCE
        keep &= _segment_distance(xz, _pairs(plan.points)) >= ROUTE_CLEARANCE
    camps = np.array([regions[t].spawn for t in TASKS])
    keep &= _segment_distance(xz, np.stack((camps[:-1], camps[1:]), 1)) >= ROUTE_CLEARANCE
    # Clear vegetation from complete building footprints, including eaves.
    for b in buildings:
        keep &= np.linalg.norm(xz-np.asarray(b.pos)[[0, 2]], axis=1) > RADII[b.kind]+2
    return PropField(props.pos[keep], props.yaw[keep], props.scale[keep], kind[keep])


@lru_cache(maxsize=4)
def shared_world(scale: float = 2.0) -> SharedWorld:
    """The island at one geography scale. Treat the result as read-only."""
    scale = float(scale)
    terrain = Terrain(terrain_config(scale))
    _author_terrain(terrain, scale)
    terrain._compute_normals(); terrain._compute_biomes()
    probes = {t: _plan(terrain, t, scale) for t in TASKS}
    for t in TASKS:
        _level_pads(terrain, probes[t][1])
    terrain._compute_normals(); terrain._compute_biomes()
    regions = {}
    for t, (c, pads, points) in probes.items():
        gates = tuple(dict(g, position=[float(v) for v in _ground(terrain, g['position'])]) for g in c.gates)
        regions[t] = RegionPlan(t, np.asarray(c.spawn_xz, np.float64), pads, points,
                                tuple((s.id, tuple(s.center)) for s in c.sites.values()), gates)
    buildings = []
    for index, t in enumerate(TASKS):
        _buildings(terrain, t, regions[t], _pairs(regions[t].points), index, buildings)
    props = _vegetation(terrain, scale, regions, buildings)
    return SharedWorld(scale, terrain, props, buildings, Architecture(buildings), regions)


def _ground(terrain, position):
    x, _, z = position
    x, z = terrain.clamp_to_bounds(float(x), float(z), margin=4.0)
    return (x, float(terrain.height_at(x, z)), z)
