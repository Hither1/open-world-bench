"""Layer-specific industrial architectural trim for Rivetcliff settlements.

Every mesh hugs the exact voxel collision envelope from ``owb.world.settlements``
and ``owb.world.landmarks`` so collision, paths and traces remain unchanged:
  * Sky layer (layer == 2): Pale carved Depot limestone temples, gilded-bronze
    astrolabe observatories, fluted pilasters, jade friezes & sky braziers.
  * Depths layer (layer == 0): Chiseled obsidian/basalt Depot mines, ziggurat
    buttresses, oxidized-bronze ribs & glowing Cobalt crystal braziers.
  * Surface layer (layer == 1): Foothill/Riverside lime-plaster & stone-base homes,
    timber-and-canvas frontier workshops, and weathered limestone castle trim.
"""
from __future__ import annotations

import numpy as np

from open_world_bench.render.assets import STONE, BARK, METAL, CLOTH, FOLIAGE
from open_world_bench.render.meshes import MeshBatch

from ..core import blocks as B
from ..world.settlements import cottage_cells, cottage_dims
from .rivetcliff_assets import (
    DEPOT_STONE, DEPOT_STONE_DARK, DEPOT_GOLD, DEPOT_BRONZE,
    DEPOT_JADE, DEPOT_JADE_DARK, DEPOT_AMBER, DEPTHS_BASALT,
    DEPTHS_CYAN, LAMPWOOD_GLOW,
)
from .tempest import ring, wheel, pipe, WOOD, IRON, COPPER, PATINA, LIMESTONE


FOOTHILL_ROOFS = np.array((
    (0.24, 0.28, 0.34),  # weathered slate blue
    (0.56, 0.26, 0.16),  # Riverside terracotta
    (0.49, 0.41, 0.23),  # golden thatch
    (0.20, 0.34, 0.28),  # mossy cedar-teal
))
FOOTHILL_PLASTER = np.array((
    (0.76, 0.72, 0.62),  # warm cream lime-plaster
    (0.70, 0.65, 0.54),  # weathered ochre stucco
    (0.64, 0.62, 0.56),  # pale dressed limestone
))
FOOTHILL_ACCENTS = np.array((
    (0.16, 0.42, 0.48),  # Upland teal
    (0.54, 0.18, 0.14),  # crimson banner
    (0.22, 0.42, 0.25),  # forest green
    (0.66, 0.50, 0.18),  # royal ochre
))
FOOTHILL_BLOOMS = np.array((
    (0.92, 0.26, 0.28),
    (0.96, 0.80, 0.26),
    (0.44, 0.64, 0.94),
    (0.96, 0.95, 0.88),
))


def _place(b, record):
    """Rotate about the centre cell and translate to world position."""
    k = record.get("rotation", 0) % 4
    p = np.asarray(record["pos"], np.float32)
    for i in range(len(b.verts)):
        v = b.verts[i]
        u, w = v[..., 0] - 0.5, v[..., 2] - 0.5
        for _ in range(k):
            u, w = -w, u
        b.verts[i] = np.stack((u + 0.5 + p[0], v[..., 1] + p[1], w + 0.5 + p[2]), axis=-1).astype(np.float32)
        nrm = b.normals[i]
        nu, nw = nrm[..., 0], nrm[..., 2]
        for _ in range(k):
            nu, nw = -nw, nu
        b.normals[i] = np.stack((nu, nrm[..., 1], nw), axis=-1).astype(np.float32)
    return b


def _depot_brazier(b, pos, *, glow_col=DEPOT_JADE, stone_col=DEPOT_STONE, scale=1.0):
    """Carved stone pedestal brazier with gilded cradle & radiant crystal flame."""
    p = np.asarray(pos, np.float32)
    s = float(scale)
    b.current_material = STONE
    b.box(p + (0, 0.20 * s, 0), (0.72 * s, 0.40 * s, 0.72 * s), stone_col * 0.86)
    b.box(p + (0, 0.58 * s, 0), (0.50 * s, 0.36 * s, 0.50 * s), stone_col)
    b.current_material = METAL
    b.box(p + (0, 0.82 * s, 0), (0.64 * s, 0.12 * s, 0.64 * s), DEPOT_BRONZE)
    for sx in (-0.22 * s, 0.22 * s):
        for sz in (-0.22 * s, 0.22 * s):
            b.tube(p + (sx, 0.86 * s, sz), p + (sx * 1.25, 1.22 * s, sz * 1.25), 0.032 * s, DEPOT_GOLD, sides=6)
    b.cone(p + (0, 0.90 * s, 0), 0.20 * s, 0.42 * s, glow_col, sides=6, emissive=2.2)


# ---------------------------------------------------------------------------
# SKY LAYER (layer == 2): Depot Temple, Observatory & Skyview Spire Trim
# ---------------------------------------------------------------------------

def sky_depot_structure(record):
    """Dress any Sky-layer building envelope as pale carved Depot temple masonry
    with gilded bronze trim, jade inlays, and glowing crystal braziers."""
    rng = np.random.default_rng(record["appearance"])
    kind = record["kind"]
    b = MeshBatch()

    if kind == "cottage":
        # Transform Sky cottage envelopes into carved Depot stone sanctuaries.
        a, c, _ = cottage_dims(record)
        ridge = c + 6
        b.current_material = STONE
        # Stepped limestone stylobate & corner fluted temple pilasters.
        b.box((0.5, -0.35, 0.5), (2 * a + 3.2, 0.75, 2 * c + 3.2), DEPOT_STONE_DARK)
        for sx in (-a - 0.12, a + 1.12):
            for sz in (-c - 0.12, c + 1.12):
                b.box((sx, 2.5, sz), (0.58, 5.2, 0.58), DEPOT_STONE)
                b.current_material = METAL
                b.box((sx, 4.95, sz), (0.72, 0.22, 0.72), DEPOT_GOLD)
                b.box((sx, 0.28, sz), (0.72, 0.22, 0.72), DEPOT_BRONZE)
                b.current_material = STONE
        # Carved ashlar outer wall cladding & jade temple frieze bands.
        for side in (-1, 1):
            z = -c - 0.04 if side < 0 else c + 1.04
            b.box((0.5, 2.5, z), (2 * a + 1.1, 5.0, 0.09), DEPOT_STONE * rng.uniform(0.95, 1.04))
            b.current_material = METAL
            b.box((0.5, 4.45, z + side * 0.06), (2 * a + 1.6, 0.24, 0.10), DEPOT_GOLD)
            b.box((0.5, 4.20, z + side * 0.05), (2 * a + 1.5, 0.18, 0.08), DEPOT_JADE_DARK)
            b.current_material = STONE
        for side in (-1, 1):
            x = -a - 0.04 if side < 0 else a + 1.04
            b.box((x, 2.5, 0.5), (0.09, 5.0, 2 * c + 1.1), DEPOT_STONE * rng.uniform(0.94, 1.03))
            b.current_material = METAL
            b.box((x + side * 0.06, 4.45, 0.5), (0.10, 0.24, 2 * c + 1.6), DEPOT_GOLD)
            b.current_material = STONE
        # Ceremonial jade doorway portal & twin sky braziers.
        b.current_material = METAL
        for s in (-1, 1):
            b.box((0.5 + s * 0.72, 1.15, -c - 0.16), (0.26, 2.35, 0.28), DEPOT_BRONZE)
        b.box((0.5, 2.42, -c - 0.20), (2.10, 0.34, 0.36), DEPOT_GOLD)
        b.box((0.5, 2.66, -c - 0.22), (0.72, 0.16, 0.12), DEPOT_JADE, emissive=1.5)
        for s in (-1, 1):
            _depot_brazier(b, (0.5 + s * 2.2, 0.0, -c - 1.3), glow_col=DEPOT_JADE, scale=0.95)
        # Stepped carved limestone & gilded-jade sanctuary roof.
        for side in (-1, 1):
            z0, z1 = (-c - 1.35, 0.5) if side < 0 else (0.5, c + 2.35)
            yp = (lambda z: ridge + z + 0.08) if side < 0 else (lambda z: ridge + 1 - z + 0.08)
            n = int(np.ceil((z1 - z0) / 0.55))
            edges = np.linspace(z0, z1, n + 1)
            for k in range(n):
                za, zb = edges[k], edges[k + 1]
                col = (DEPOT_JADE_DARK * 1.15 if k % 3 == 0 else DEPOT_STONE * 0.94) * rng.uniform(0.92, 1.06)
                b.current_material = STONE
                b.quad((-a - 1.35, yp(za), za), (a + 2.35, yp(za), za),
                       (a + 2.35, yp(zb), zb), (-a - 1.35, yp(zb), zb), col)
        b.current_material = METAL
        b.box((0.5, ridge + 0.65, 0.5), (2 * a + 3.9, 0.28, 0.44), DEPOT_GOLD)
        return _place(b, record)

    # Functional Sky buildings (observatory, signal_tower, archive, cistern, etc.)
    height = 8 if kind in ("foundry", "observatory", "archive") else 5
    b.current_material = STONE
    # Stepped carved limestone terrace foundation.
    for side in (-1, 1):
        for row in range(4):
            for col in range(18):
                x = -8 + 0.45 + col * 0.94
                b.box((x, -1.8 + row * 0.46, side * 7.52), (0.90, 0.42, 0.09), DEPOT_STONE * rng.uniform(0.88, 1.08))

    if kind in ("gantry", "signal_tower"):
        # Depot Skyview Beacon Spire: tapered limestone pylons, floating gilded rings & cyan spire.
        h = 17 if kind == "signal_tower" else 12
        for x in (-5.9, 6.9):
            for z in (-4.9, 5.9):
                b.current_material = STONE
                b.tube((x, 0, z), (x, h + 1.0, z), 0.52, DEPOT_STONE, end_radius=0.34, sides=8)
                b.current_material = METAL
                for y_ring in range(3, h, 4):
                    b.box((x, y_ring, z), (0.95, 0.20, 0.95), DEPOT_GOLD)
        b.current_material = METAL
        for y in (h + 0.2, h + 1.2):
            b.box((0.5, y, 0.5), (13.4, 0.24, 11.4), DEPOT_BRONZE)
        if kind == "signal_tower":
            # Radiant Depot celestial spire & concentric halo rings.
            b.tube((0.5, h + 1.0, 0.5), (0.5, h + 8.5, 0.5), 0.22, DEPOT_GOLD, end_radius=0.06, sides=10)
            for dy, rad in ((2.6, 2.4), (4.5, 1.8), (6.3, 1.2)):
                ring(b, (0.5, h + dy, 0.5), rad, 0.11, DEPOT_GOLD)
                ring(b, (0.5, h + dy, 0.5), rad * 0.84, 0.06, DEPOT_JADE)
            b.cone((0.5, h + 8.3, 0.5), 0.48, 1.4, DEPOT_JADE, sides=6, emissive=2.4)
    elif kind == "cistern":
        # Depot Sky Cleansing Pool / Sacred Cistern with carved balustrade & jade water accents.
        b.current_material = STONE
        for z in (-5.5, 6.5):
            b.box((0.5, 6.08, z), (14.2, 0.28, 1.2), DEPOT_STONE)
        for x in (-6.5, 7.5):
            b.box((x, 6.08, 0.5), (1.2, 0.28, 12.2), DEPOT_STONE)
        b.current_material = METAL
        for x in (-6.2, 0.5, 7.2):
            for z in (-5.5, 6.5):
                _depot_brazier(b, (x, 6.2, z), glow_col=DEPOT_JADE, scale=0.85)
    else:
        # Carved pale Depot limestone walls with gilded pilasters & recessed jade friezes.
        for side in (-1, 1):
            z = -6.04 if side < 0 else 7.04
            b.current_material = STONE
            for row in range((height + 1) * 2):
                for col in range(15):
                    x = -6.55 + col * 0.95
                    if -2.1 < x < 3.1 and row < 8:
                        continue
                    b.box((x, row * 0.5 + 0.23, z), (0.95, 0.50, 0.10), DEPOT_STONE * rng.uniform(0.90, 1.07))
            # Fluted corner pilasters & gilded lintel frieze.
            for x in (-6.85, -2.35, 3.35, 7.15):
                b.box((x, height / 2 + 0.2, z + side * 0.16), (0.42, height + 0.4, 0.30), DEPOT_STONE * 1.05)
                b.current_material = METAL
                b.box((x, height + 0.25, z + side * 0.20), (0.54, 0.24, 0.36), DEPOT_GOLD)
                b.current_material = STONE
            b.current_material = METAL
            b.box((0.5, height - 0.35, z + side * 0.14), (14.4, 0.26, 0.20), DEPOT_GOLD)
            b.box((0.5, height - 0.65, z + side * 0.12), (14.2, 0.18, 0.16), DEPOT_JADE_DARK)
            b.box((0.5, 4.10, z + side * 0.18), (5.8, 0.32, 0.28), DEPOT_BRONZE)
        for x in (-7.04, 8.04):
            b.current_material = STONE
            for row in range((height + 1) * 2):
                for col in range(13):
                    z = -5.55 + col * 0.95
                    y = row * 0.5 + 0.23
                    if 2 <= y < 4 and -2.45 < z < 3.45:
                        continue
                    b.box((x, y, z), (0.10, 0.50, 0.95), DEPOT_STONE * rng.uniform(0.90, 1.07))
            b.current_material = METAL
            for z in (-1.9, -0.3, 1.3, 2.9):
                b.box((x, 3.0, z), (0.16, 2.0, 0.10), DEPOT_GOLD)
        if kind == "observatory":
            # Grand gilded Depot Astrolabe Observatory Dome with levitating emerald crystal.
            center = np.array((0.5, height + 2.0, 0.5))
            b.current_material = METAL
            for angle in np.arange(16) * (np.pi / 8):
                previous = center + (6.0 * np.cos(angle), 0.0, 5.0 * np.sin(angle))
                for t in np.linspace(0.15, np.pi / 2, 10):
                    point = center + (6.0 * np.cos(angle) * np.cos(t), 5.2 * np.sin(t), 5.0 * np.sin(angle) * np.cos(t))
                    b.tube(previous, point, 0.095, DEPOT_GOLD, sides=8)
                    previous = point
            ring(b, center, 5.9, 0.20, DEPOT_GOLD)
            ring(b, center + (0, 2.6, 0), 4.6, 0.14, DEPOT_BRONZE)
            ring(b, center + (0, 3.2, 0), 2.4, 0.10, DEPOT_GOLD, normal=(0.5, 0.86, 0.0))
            ring(b, center + (0, 3.2, 0), 1.8, 0.09, DEPOT_JADE, normal=(-0.6, 0.75, 0.25))
            # Central levitating emerald celestial crystal inside the astrolabe.
            b.cone(center + (0, 3.2, 0), 0.55, 1.35, DEPOT_JADE, sides=6, emissive=2.4)
            b.cone(center + (0, 3.2, 0), 0.55, -1.10, DEPOT_JADE, sides=6, emissive=2.4)
            # Corner temple spire finials.
            for sx in (-6.5, 7.5):
                for sz in (-5.5, 6.5):
                    _depot_brazier(b, (sx, height + 1.0, sz), glow_col=DEPOT_JADE, scale=1.15)
        else:
            # Stepped carved limestone & jade-ribbed sanctuary roof.
            for x in range(-8, 9):
                y = height + 2 + (8 - abs(x)) // 2
                col = DEPOT_JADE_DARK * 1.15 if abs(x) % 2 == 0 else DEPOT_STONE * 0.94
                b.current_material = STONE
                b.box((x + 0.5, y + 0.04, 0.5), (0.98, 0.12, 14.4), col)
            b.current_material = METAL
            b.box((0.5, height + 6.3, 0.5), (0.55, 0.35, 14.8), DEPOT_GOLD)
        # Ceremonial twin braziers flanking the sanctuary portal.
        for x in (-3.0, 4.0):
            _depot_brazier(b, (x, 0.0, -7.2), glow_col=DEPOT_JADE, scale=1.05)

    # Tall carved Depot sky lantern obelisk at the yard light coordinate (-9.5, 0, -10).
    b.current_material = STONE
    b.tube((-9.5, 0, -10), (-9.5, 5.7, -10), 0.24, DEPOT_STONE, end_radius=0.16, sides=8)
    _depot_brazier(b, (-9.5, 5.4, -10), glow_col=DEPOT_JADE, scale=1.0)
    return _place(b, record)


# ---------------------------------------------------------------------------
# DEPTHS LAYER (layer == 0): Subterranean Depot Mine & Lampwood Forge Trim
# ---------------------------------------------------------------------------

def depths_depot_structure(record):
    """Dress any Depths-layer building as chiseled obsidian/basalt Depot mine
    architecture with oxidized-bronze buttresses and glowing crystal braziers."""
    rng = np.random.default_rng(record["appearance"])
    kind = record["kind"]
    b = MeshBatch()

    if kind == "cottage":
        # Replace underground cottages with carved basalt Depot outposts.
        a, c, _ = cottage_dims(record)
        ridge = c + 6
        b.current_material = STONE
        b.box((0.5, -0.35, 0.5), (2 * a + 3.0, 0.75, 2 * c + 3.0), DEPTHS_BASALT * 0.9)
        for side in (-1, 1):
            z = -c - 0.05 if side < 0 else c + 1.05
            b.box((0.5, 2.5, z), (2 * a + 1.1, 5.0, 0.10), DEPTHS_BASALT * 1.15)
            b.current_material = METAL
            b.box((0.5, 4.4, z + side * 0.06), (2 * a + 1.5, 0.24, 0.12), DEPOT_BRONZE * 0.82)
            b.box((0.5, 2.5, z + side * 0.05), (2 * a + 1.3, 0.12, 0.08), DEPTHS_CYAN, emissive=0.9)
            b.current_material = STONE
        for side in (-1, 1):
            x = -a - 0.05 if side < 0 else a + 1.05
            b.box((x, 2.5, 0.5), (0.10, 5.0, 2 * c + 1.1), DEPTHS_BASALT * 1.15)
        for sx in (-a - 0.15, a + 1.15):
            for sz in (-c - 0.15, c + 1.15):
                b.box((sx, 2.5, sz), (0.62, 5.3, 0.62), DEPTHS_BASALT * 1.3)
        # Stepped obsidian ziggurat roof & glowing cyan-amber mine portal braziers.
        for dz in range(-c - 1, c + 2):
            y = 4 + (c + 1 - abs(dz))
            b.box((0.5, y + 0.55, dz + 0.5), (2 * a + 3.2, 0.14, 1.04), DEPTHS_BASALT * 1.22)
        for s in (-1, 1):
            _depot_brazier(b, (0.5 + s * 2.0, 0.0, -c - 1.2), glow_col=DEPTHS_CYAN, stone_col=DEPTHS_BASALT * 1.4, scale=0.95)
        return _place(b, record)

    # Functional Depths structures (workshop, foundry, pump_house, archive, shelter, boathouse)
    height = 8 if kind in ("foundry", "observatory", "archive") else 5
    b.current_material = STONE
    for side in (-1, 1):
        z = -6.05 if side < 0 else 7.05
        for row in range(height + 1):
            for col in range(15):
                x = -6.55 + col * 0.95
                if -2.1 < x < 3.1 and row < 4:
                    continue
                b.box((x, row + 0.48, z), (0.92, 0.92, 0.10), DEPTHS_BASALT * rng.uniform(0.88, 1.25))
        # Heavy battered obsidian corner buttresses & oxidized bronze ribs.
        for x in (-6.9, -2.4, 3.4, 7.2):
            b.box((x, height / 2 + 0.2, z + side * 0.22), (0.55, height + 0.5, 0.42), DEPTHS_BASALT * 1.3)
            b.current_material = METAL
            b.box((x, height * 0.72, z + side * 0.44), (0.34, 0.22, 0.12), DEPOT_BRONZE * 0.85)
            b.current_material = STONE
        # Luminous Cobalt energy conduit strip along the upper cornice.
        b.current_material = METAL
        b.box((0.5, height - 0.3, z + side * 0.16), (14.4, 0.26, 0.22), DEPOT_BRONZE * 0.85)
        b.box((0.5, height - 0.6, z + side * 0.16), (13.6, 0.12, 0.10), DEPTHS_CYAN, emissive=1.35)
        b.current_material = STONE
    for x in (-7.05, 8.05):
        for row in range(height + 1):
            for col in range(13):
                z = -5.55 + col * 0.95
                if 2 <= row < 4 and -2.45 < z < 3.45:
                    continue
                b.box((x, row + 0.48, z), (0.10, 0.92, 0.92), DEPTHS_BASALT * rng.uniform(0.88, 1.25))
        b.current_material = METAL
        for z in (-1.9, -0.3, 1.3, 2.9):
            b.box((x, 3.0, z), (0.16, 2.0, 0.12), DEPOT_BRONZE * 0.8)
        b.current_material = STONE
    # Stepped obsidian roof tiers with bronze ridge spine.
    for x in range(-8, 9):
        y = height + 2 + (8 - abs(x)) // 2
        b.box((x + 0.5, y + 0.05, 0.5), (0.98, 0.14, 14.4), DEPTHS_BASALT * (1.28 if abs(x) % 2 else 1.05))
    b.current_material = METAL
    b.box((0.5, height + 6.3, 0.5), (0.60, 0.36, 14.8), DEPOT_BRONZE * 0.85)
    # Glowing Cobalt forge vents & twin crystal entrance braziers.
    glow_col = LAMPWOOD_GLOW if kind in ("foundry", "workshop") else DEPTHS_CYAN
    for x in (-3.2, 4.2):
        _depot_brazier(b, (x, 0.0, -7.1), glow_col=glow_col, stone_col=DEPTHS_BASALT * 1.4, scale=1.1)
    # Carved Depths brazier obelisk at yard light (-9.5, 0, -10).
    b.current_material = STONE
    b.tube((-9.5, 0, -10), (-9.5, 5.6, -10), 0.28, DEPTHS_BASALT * 1.3, end_radius=0.18, sides=8)
    _depot_brazier(b, (-9.5, 5.4, -10), glow_col=DEPTHS_CYAN, stone_col=DEPTHS_BASALT * 1.4, scale=1.05)
    return _place(b, record)


# ---------------------------------------------------------------------------
# SURFACE LAYER (layer == 1): Foothill Frontier Cottages & Weathered Castle
# ---------------------------------------------------------------------------

def surface_foothill_cottage(record):
    """Foothill/Riverside-inspired cottage: stone plinth & lower courses, warm lime
    plaster & dark oak timber framing, sweeping mossy eaves, porch awning & lanterns."""
    a, c, wall = cottage_dims(record)
    v = record["appearance"]
    rng = np.random.default_rng(v)
    b = MeshBatch()

    wood = WOOD * rng.uniform(0.88, 1.15)
    plaster = FOOTHILL_PLASTER[(v >> 8) % len(FOOTHILL_PLASTER)]
    stone = np.array((0.55, 0.52, 0.45)) * rng.uniform(0.92, 1.08)
    roof = FOOTHILL_ROOFS[(v >> 4) % len(FOOTHILL_ROOFS)]
    accent = FOOTHILL_ACCENTS[(v >> 6) % len(FOOTHILL_ACCENTS)]
    chimney = a - 1 if (v >> 3) % 2 else -(a - 1)

    # Reconstruct local voxel grid for openings.
    lo = np.array((-a - 1, -2, -c - 1))
    shape = (2 * a + 3, c + 11, 2 * c + 3)
    g = np.zeros(shape, np.int8)
    for l, h, block in cottage_cells(record):
        g[l[0] - lo[0]:h[0] - lo[0] + 1, l[1] - lo[1]:h[1] - lo[1] + 1, l[2] - lo[2]:h[2] - lo[2] + 1] = block
    ridge = c + 6

    # 1. Coursed stone ground plinth (y == 0) + warm Foothill plaster/timber upper walls.
    sides = (((-1, 0, 0), 0, -1), ((1, 0, 0), 0, 1), ((0, 0, -1), 2, -1), ((0, 0, 1), 2, 1))
    for i, y, j in np.argwhere(g == wall):
        x, yy, z = i + lo[0], y + lo[1], j + lo[2]
        if yy < 0 or (x == chimney and z == c - 1) or yy == 4 + (c + 1 - abs(z)):
            continue
        for d, axis, sign in sides:
            n = (i + d[0], y, j + d[2])
            if all(0 <= n[k] < g.shape[k] for k in range(3)) and g[n] != B.AIR:
                continue
            nx, nz = x + d[0], z + d[2]
            if abs(nx) < a and abs(nz) < c:
                continue
            face = np.array((x + 0.5, yy, z + 0.5), float)
            face[axis] = (x if axis == 0 else z) + (sign > 0) + sign * 0.03
            size_along = np.array((0, 0, 1.0)) if axis == 0 else np.array((1.0, 0, 0))
            thin = np.zeros(3); thin[axis] = 0.06
            if yy == 0 or wall == B.BRICK:
                b.current_material = STONE
                for k in range(2):
                    center = face + (0, 0.25 + 0.5 * k, 0)
                    col = stone * rng.uniform(0.84, 1.12)
                    b.box(center, size_along * 1.00 + (0, 0.50, 0) + thin, col)
            else:
                # Warm Riverside cream plaster upper story.
                b.current_material = STONE
                b.box(face + (0, 0.5, 0), size_along * 1.0 + (0, 0.98, 0) + thin, plaster * rng.uniform(0.94, 1.05))

    # Heavy dark-oak timber framing, corner posts & diagonal knee braces.
    b.current_material = BARK
    for x in (-a - 0.05, a + 1.05):
        for z in (-c - 0.05, c + 1.05):
            b.box((x, 2.5, z), (0.26, 5.1, 0.26), wood * 0.58)
    for z in (-c - 0.07, c + 1.07):
        for y in (0.12, 1.05, 4.90):
            b.box((0.5, y, z), (2 * a + 1.4, 0.20, 0.16), wood * 0.60)
        # Diagonal half-timber knee braces at front/back corners.
        for sx in (-1, 1):
            cx = -a + 0.05 if sx < 0 else a + 0.95
            b.tube((cx, 3.6, z), (cx - sx * 1.15, 4.85, z), 0.075, wood * 0.60, sides=6)
    for x in (-a - 0.07, a + 1.07):
        for y in (0.12, 1.05, 4.90):
            b.box((x, y, 0.5), (0.16, 0.20, 2 * c + 1.4), wood * 0.60)

    # 2. Covered timber porch awning, carved door & warm hanging brass lantern.
    b.current_material = BARK
    for sx in (-0.85, 0.85):
        b.box((0.5 + sx, 1.25, -c - 0.08), (0.16, 2.5, 0.16), wood * 0.55)
        b.tube((0.5 + sx, 2.35, -c - 0.06), (0.5 + sx, 2.85, -c - 0.88), 0.065, wood * 0.55, sides=6)
    b.current_material = CLOTH
    b.quad((-0.65, 2.95, -c - 0.05), (1.65, 2.95, -c - 0.05),
           (1.65, 2.52, -c - 0.95), (-0.65, 2.52, -c - 0.95), accent)
    b.current_material = STONE
    b.box((0.5, 0.05, -c - 0.62), (1.75, 0.11, 1.05), stone * 0.86)
    b.current_material = METAL
    b.tube((-0.55, 2.75, -c), (-0.55, 2.75, -c - 0.58), 0.032, IRON)
    b.box((-0.55, 2.48, -c - 0.58), (0.24, 0.34, 0.24), (1.0, 0.74, 0.40), emissive=1.7)
    b.cone((-0.55, 2.66, -c - 0.58), 0.20, 0.14, IRON, sides=4)

    # 3. Warm mullioned windows, painted Foothill shutters & blooming flower boxes.
    windows = [((x, -c), (2, -1)) for x in (-(a - 2), a - 2)] + [((x, c), (2, 1)) for x in (-(a - 2), a - 2)]
    windows += [((x, 0), (0, -1 if x < 0 else 1)) for x in (-a, a)]
    for (x, z), (axis, sign) in windows:
        center = np.array((x + 0.5, 2.0, z + 0.5))
        center[axis] = (x if axis == 0 else z) + (sign > 0) + sign * 0.02
        along = np.array((0.0, 0.0, 1.0)) if axis == 0 else np.array((1.0, 0.0, 0.0))
        out = np.zeros(3); out[axis] = sign
        b.current_material = BARK
        for s in (-1, 1):
            b.box(center + along * s * 0.56 + out * 0.05, np.abs(along) * 0.14 + (0, 2.05, 0) + np.abs(out) * 0.13, wood * 0.55)
            b.box(center + along * s * 0.86 + out * 0.06, np.abs(along) * 0.48 + (0, 1.92, 0) + np.abs(out) * 0.05, accent * rng.uniform(0.88, 1.08))
        b.box(center + (0, 1.08, 0) + out * 0.06, np.abs(along) * 1.42 + (0, 0.16, 0) + np.abs(out) * 0.16, wood * 0.55)
        b.box(center + (0, -1.06, 0) + out * 0.09, np.abs(along) * 1.36 + (0, 0.12, 0) + np.abs(out) * 0.24, wood * 0.55)
        pane = center - out * 0.48
        b.current_material = METAL
        b.box(pane, np.abs(along) * 0.98 + (0, 1.98, 0) + np.abs(out) * 0.03, (0.92, 0.68, 0.36), emissive=0.45)
        b.current_material = BARK
        b.box(pane + out * 0.03, np.abs(along) * 0.07 + (0, 1.98, 0) + np.abs(out) * 0.05, wood * 0.5)
        b.box(pane + out * 0.03 + (0, 0.2, 0), np.abs(along) * 0.98 + (0, 0.07, 0) + np.abs(out) * 0.05, wood * 0.5)
        if axis == 2 and sign < 0:
            box = center + (0, -1.30, 0) + out * 0.24
            b.box(box, np.abs(along) * 1.18 + (0, 0.26, 0) + np.abs(out) * 0.32, wood * 0.72)
            b.current_material = FOLIAGE
            for k in range(5):
                p = box + along * (-0.44 + 0.22 * k) + (0, 0.20, 0)
                b.ellipsoid(p, (0.14, 0.13, 0.14), np.array((0.20, 0.40, 0.15)) * rng.uniform(0.85, 1.15))
                b.ellipsoid(p + (0, 0.12, 0), (0.075, 0.06, 0.075), FOOTHILL_BLOOMS[int(rng.integers(0, 4))])

    # 4. Overhanging weathered shingled roof with ridge beam & carved gable finials.
    for side in (-1, 1):
        z0, z1 = (-c - 1.55, 0.5) if side < 0 else (0.5, c + 2.55)
        yp = (lambda z: ridge + z + 0.08) if side < 0 else (lambda z: ridge + 1 - z + 0.08)
        n = int(np.ceil((z1 - z0) / 0.44))
        edges = np.linspace(z0, z1, n + 1)
        b.current_material = STONE
        for k in range(n):
            za, zb = edges[k], edges[k + 1]
            offset = 0.45 * (k % 2)
            xs = np.unique(np.clip(np.concatenate(([-a - 1.45], np.arange(-a - 1 + offset, a + 2, 0.92), [a + 2.45])), -a - 1.45, a + 2.45))
            for xa, xb in zip(xs[:-1], xs[1:]):
                col = roof * rng.uniform(0.82, 1.16)
                b.quad((xa, yp(za), za), (xb, yp(za), za), (xb, yp(zb), zb), (xa, yp(zb), zb), col)
        b.current_material = BARK
        ze = -c - 1.15 if side < 0 else c + 2.15
        b.box((0.5, 4.45, ze), (2 * a + 3.9, 0.26, 0.16), wood * 0.55)
    b.current_material = BARK
    b.box((0.5, ridge + 0.62, 0.5), (2 * a + 4.3, 0.26, 0.38), wood * 0.52)
    # Foothill gable ridge finials.
    for x in (-a - 1.65, a + 2.65):
        b.tube((x, ridge + 0.60, 0.5), (x, ridge + 1.35, 0.5), 0.075, wood * 0.55, end_radius=0.03, sides=6)

    # 5. Tapered stone chimney + hearth cap.
    b.current_material = STONE
    for yy in range(5, c + 7):
        for d in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cx = chimney + 0.5 + d[0] * 0.53
            cz = c - 0.5 + d[1] * 0.53
            size = (0.08, 0.94, 1.06) if d[0] else (1.06, 0.94, 0.08)
            b.box((cx, yy + 0.48, cz), size, stone * rng.uniform(0.80, 1.10))
    b.box((chimney + 0.5, c + 7.12, c - 0.5), (1.42, 0.22, 1.42), stone * 0.72)
    b.current_material = METAL
    b.tube((chimney + 0.5, c + 7.22, c - 0.5), (chimney + 0.5, c + 7.82, c - 0.5), 0.21, (0.48, 0.25, 0.15), end_radius=0.16, sides=10)

    # 6. Yard props: stacked firewood, bench & iron-banded water barrel.
    sx = -1 if chimney > 0 else 1
    face = -a if sx < 0 else a + 1
    b.current_material = BARK
    for row in range(3):
        for k in range(4 - row):
            x = face + sx * (0.17 + 0.145 * row + 0.29 * k)
            y = 0.15 + 0.26 * row
            b.tube((x, y, -c + 0.4), (x, y, -0.4), 0.14, wood * rng.uniform(0.88, 1.25), sides=8)
    b.box((2.5, 0.46, -c - 0.7), (1.45, 0.08, 0.40), wood * 0.80)
    for x in (1.95, 3.05):
        b.box((x, 0.22, -c - 0.7), (0.09, 0.44, 0.34), wood * 0.60)
    bx, bz = (-a + 0.55, -c - 0.55)
    b.tube((bx, 0.0, bz), (bx, 0.95, bz), 0.34, wood * 0.88, sides=14)
    b.current_material = METAL
    for y in (0.18, 0.78):
        b.tube((bx, y, bz), (bx, y + 0.06, bz), 0.36, IRON, sides=14)
    return _place(b, record)


def surface_foothill_castle(record):
    """Weathered Foothill-style castle trim: limestone buttresses, gilded spire
    rings, pointed slate towers, flying royal banners & glowing gate braziers."""
    from ..world.landmarks import CASTLE_HALF as h
    v = record["appearance"]
    rng = np.random.default_rng(v)
    b = MeshBatch()
    slate = np.array((0.18, 0.24, 0.34))
    banner = np.array((0.14, 0.34, 0.56)) if (v % 2 == 0) else np.array((0.58, 0.14, 0.14))

    # Four tall pointed slate corner spires with gilded bands & pennants.
    for sx in (-1, 1):
        for sz in (-1, 1):
            c = np.array((sx * h + 0.5, 15.6, sz * h + 0.5))
            b.current_material = STONE
            # Tapered stone buttresses climbing the corner tower outer flanks.
            b.box((sx * (h + 3.4) + 0.5, 5.5, sz * h + 0.5), (0.9, 11.0, 1.4), DEPOT_STONE_DARK)
            b.box((sx * h + 0.5, 5.5, sz * (h + 3.4) + 0.5), (1.4, 11.0, 0.9), DEPOT_STONE_DARK)
            b.cone(c, 4.7, 9.2, slate * rng.uniform(0.90, 1.08), sides=18)
            b.current_material = METAL
            ring(b, c + (0, 0.15, 0), 4.65, 0.14, DEPOT_GOLD)
            ring(b, c + (0, 4.2, 0), 2.55, 0.10, DEPOT_GOLD)
            b.tube(c + (0, 9.0, 0), c + (0, 12.6, 0), 0.08, DEPOT_GOLD, sides=8)
            b.current_material = CLOTH
            b.quad(c + (0, 12.4, 0), c + (2.2, 11.9, 0), c + (2.2, 11.4, 0), c + (0, 11.2, 0), banner)

    # Central keep royal spire, gilded cornice & soaring heraldic banners.
    b.current_material = STONE
    b.cone((0.5, 20.6, 7.5), 5.6, 11.0, slate * 0.92, sides=16)
    b.current_material = METAL
    ring(b, (0.5, 20.8, 7.5), 5.55, 0.16, DEPOT_GOLD)
    b.tube((0.5, 31.2, 7.5), (0.5, 36.2, 7.5), 0.10, DEPOT_GOLD, sides=8)
    b.current_material = CLOTH
    b.quad((0.5, 36.0, 7.5), (4.2, 35.3, 7.5), (4.2, 34.1, 7.5), (0.5, 33.8, 7.5), banner)
    for x in (-3.5, 4.5):
        b.quad((x - 0.8, 19.0, 2.92), (x + 0.8, 19.0, 2.92), (x + 0.8, 12.4, 2.92), (x - 0.8, 12.4, 2.92), banner)
        b.quad((x - 0.8, 12.4, 2.92), (x + 0.8, 12.4, 2.92), (x, 11.3, 2.92), (x, 11.3, 2.92), DEPOT_GOLD)

    # Iron portcullis, open oak gates & grand stone-and-gold gate braziers.
    b.current_material = METAL
    for x in np.arange(-1.8, 3.0, 0.45):
        b.box((x, 6.5, -h - 2.5), (0.09, 1.4, 0.09), IRON)
    for y in (5.9, 6.7, 7.4):
        b.box((0.5, y, -h - 2.5), (4.9, 0.08, 0.09), IRON)
    b.current_material = BARK
    for s in (-1, 1):
        b.box((0.5 + s * 2.75, 2.8, -h + 1.2), (0.20, 5.6, 2.3), WOOD * 0.72)
    for x in (-3.4, 4.4):
        _depot_brazier(b, (x, 0.0, -h - 4.0), glow_col=DEPOT_AMBER, scale=1.25)

    # Warm gothic-mullioned keep windows.
    b.current_material = METAL
    for y in (6, 11, 16):
        for x in (-3, 3):
            for z in (3.5, 11.5):
                b.box((x + 0.5, y + 1, z), (0.95, 1.95, 0.06), (0.92, 0.70, 0.38), emissive=0.55)
        for z in (5, 9):
            for x in (-4.5, 5.5):
                b.box((x, y + 1, z + 0.5), (0.06, 1.95, 0.95), (0.92, 0.70, 0.38), emissive=0.55)
    return _place(b, record)
