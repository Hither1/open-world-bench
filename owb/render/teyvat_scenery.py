"""Shared-island scenery for Cycles. All coordinates are world metres, Y up."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from open_world_bench.campaign_world import region_weights, sand_weight
from open_world_bench.render.assets import BARK, CLOTH, FOLIAGE, METAL, STONE, _leaves, appearance_seed
from open_world_bench.render.meshes import MeshBatch
from . import dressing as d

WOOD = (0.39, 0.22, 0.115)
HEMP = (0.75, 0.58, 0.34)
IRON = (0.22, 0.23, 0.25)
TERRACOTTA = (0.71, 0.34, 0.18)
TEAL = (0.16, 0.44, 0.43)
LINEN = (0.91, 0.78, 0.54)
VERMILION = (0.73, 0.19, 0.12)


def _jar(batch, rng, x, z, height, clay):
    """Thrown amphora with an open lip, a glazed band and two loop handles."""
    batch.current_material = STONE
    slip = d._stone(rng, clay)
    profile = (
        (0, 0.18),
        (0.14, 0.26),
        (0.52, 0.34),
        (0.71, 0.31),
        (0.87, 0.14),
        (0.96, 0.14),
        (0.96, 0.18),
        (1, 0.18),
        (1, 0.11),
        (0.81, 0.11),
    )
    for i, ((y, r), (top, rim)) in enumerate(zip(profile, profile[1:])):
        color = LINEN if i == 2 else slip * 0.5 if i == 8 else slip
        batch.cone((x, y * height, z), r * height, (top - y) * height, color, sides=14, taper=rim / r)
    batch.tube((x, 0.8 * height, z), (x, 0.81 * height, z), 0.11 * height, slip * 0.2, sides=14)
    for sign in (-1, 1):
        handle = np.array(((0.14, 0.92), (0.34, 0.87), (0.37, 0.77), (0.29, 0.65)))
        points = [(x + sign * u * height, v * height, z) for u, v in handle]
        for a, b in zip(points, points[1:]):
            batch.tube(a, b, 0.033 * height, slip)


def _pottery(batch, rng):
    for x, z, h, color in (
        (-0.36, -0.12, 0.92, TERRACOTTA),
        (0.32, -0.21, 0.78, TEAL),
        (0.04, 0.32, 0.50, TERRACOTTA),
    ):
        _jar(batch, rng, x, z, h * rng.uniform(0.88, 1.12), color)


def _awning(batch, rng):
    """A caravan water stop with a sagging woven fly and banded valance."""
    color = (TEAL, VERMILION, (0.26, 0.31, 0.48))[rng.integers(3)]

    def roof(x, z):
        return (x, 2.66 - 0.13 * z + 0.12 * x * x - 0.19 * (1 - z * z), z)

    batch.current_material = BARK
    for x in (-1.6, 1.6):
        for z in (-1, 1):
            top = np.array(roof(x, z))
            batch.tube((x, -0.25, z), top + (0, 0.18, 0), 0.084, WOOD, end_radius=0.058)
            batch.tube(top, top + (0, 0.11, 0), 0.077, HEMP, sides=9)
        batch.tube(roof(x, -1), roof(x, 1), 0.05, WOOD)
    batch.current_material = CLOTH
    xs = np.linspace(-1.6, 1.6, 17)
    for i, (x, u) in enumerate(zip(xs, xs[1:])):
        fabric = LINEN if i in (1, 7, 8, 14) else d._stone(rng, color, 0.04)
        for z in np.linspace(-1, 0.75, 8):
            batch.quad(roof(x, z), roof(x, z + 0.25), roof(u, z + 0.25), roof(u, z), fabric)
        a, b = np.array(roof(x, 1)), np.array(roof(u, 1))
        batch.quad(a, a - (0, 0.15, 0), b - (0, 0.15, 0), b, fabric)
        batch.add([[a - (0, 0.15, 0), (a + b) / 2 - (0, 0.26, 0.02), b - (0, 0.15, 0)]], fabric)
    _pottery(batch, rng)
    _jar(batch, rng, -1.04, 0.28, 1.04, TEAL)
    _jar(batch, rng, 0.97, -0.37, 1.16, TERRACOTTA)


def _ribbons(batch, rng):
    """Painted timber rack with tied strips and small wooden votive tablets."""
    batch.current_material = BARK
    for x in (-1.2, 1.2):
        batch.box((x, 1, 0), (0.15, 2.42, 0.15), VERMILION)
        batch.box((x, 0.12, 0), (0.26, 0.35, 0.32), WOOD)
    batch.box((0, 2.08, 0), (2.97, 0.18, 0.36), WOOD)
    batch.box((0, 2.2, 0), (3.1, 0.08, 0.48), IRON)
    for y in (0.99, 1.73):
        batch.tube((-1.2, y, 0), (1.2, y, 0), 0.037, HEMP)
        for x in np.linspace(-0.96, 0.96, 10):
            if rng.random() < 0.18:
                continue
            x += rng.uniform(-0.05, 0.05)
            batch.current_material = CLOTH
            tone = (VERMILION, LINEN, TEAL)[rng.integers(3)]
            end = np.array((x + 0.08, y - rng.uniform(0.31, 0.62), 0.18))
            batch.quad(
                (x - 0.045, y, 0.04), (x + 0.045, y, 0.04), end + (0.04, 0, 0), end - (0.04, 0, 0), tone
            )
            batch.current_material = BARK
            if rng.random() < 0.63:
                batch.box(
                    (x, y - 0.15, 0.11), (0.155, 0.18, 0.026), d._stone(rng, HEMP), rng.uniform(-0.35, 0.35)
                )


def _woodpile(batch, rng):
    batch.current_material = BARK
    for x in (-0.88, 0.88):
        batch.box((x, 0.09, 0), (0.19, 0.24, 1.5), WOOD)
        for z in (-0.63, 0.63):
            batch.box((x, 0.56, z), (0.12, 1.42, 0.12), WOOD)
    for row in range(4):
        for i in range(5 - row):
            z = (i - (4 - row) / 2) * 0.224
            y = 0.32 + row * 0.20
            length = rng.uniform(1.03, 1.33)
            batch.tube((-length, y, z), (length, y, z), 0.11, d._stone(rng, WOOD, 0.25), sides=9)
            for sign in (-1, 1):
                batch.tube(
                    (sign * length, y, z), (sign * (length + 0.01), y, z), 0.094, d._stone(rng, HEMP), sides=9
                )


def _handcart(batch, rng):
    """Slatted delivery cart on iron-shod spoked wheels, shafts resting on a prop."""
    batch.current_material = BARK
    for x in np.linspace(-0.54, 0.54, 6):
        batch.box((x, 0.72, -0.42), (0.207, 0.11, 1.64), d._stone(rng, WOOD))
    batch.tube((-0.96, 0.59, -0.43), (0.96, 0.59, -0.43), 0.094, WOOD)
    for side in (-1, 1):
        x = 0.79 * side
        hub = np.array((x, 0.59, -0.43))
        theta = np.linspace(0, 2 * np.pi, 17)
        rim = hub + np.stack((theta * 0, np.sin(theta), np.cos(theta)), 1) * 0.58
        for i, (a, b) in enumerate(zip(rim, rim[1:])):
            batch.current_material = METAL
            batch.tube(a, b, 0.047, IRON)
            batch.current_material = BARK
            if i % 2 == 0:
                batch.tube(hub, a, 0.026, HEMP)
        batch.box((side * 0.43, 0.62, 0.44), (0.09, 0.11, 2.72), WOOD)
        batch.box((side * 0.43, 0.29, 0.29), (0.09, 0.75, 0.12), WOOD)
        for z in (-1.16, 0.31):
            batch.box((side * 0.59, 0.98, z), (0.082, 0.74, 0.082), WOOD)
        for y in (0.88, 1.12):
            batch.box((side * 0.63, y, -0.43), (0.062, 0.17, 1.62), d._stone(rng, WOOD))
            batch.box((0, y, -0.43 + side * 0.78), (1.2, 0.17, 0.06), d._stone(rng, WOOD))
    batch.current_material = CLOTH
    for x, z, y in ((-0.28, -0.6, 0.99), (0.25, -0.6, 0.99), (0, -0.52, 1.36)):
        batch.tube((x, y, z - 0.44), (x, y, z + 0.44), 0.217, d._stone(rng, HEMP), sides=12)
        for dz in (-0.28, 0.28):
            batch.tube((x, y, z + dz), (x, y, z + dz + 0.04), 0.224, TEAL, sides=12)


def _sandstone(batch, rng):
    """Layered, wind-undercut sandstone fins with two lower shoulders."""
    batch.current_material = STONE
    base = d._stone(rng, (0.73, 0.46, 0.26), 0.16)
    # Shallow shelves are common. Only occasional stacks retain a tall cap.
    height = 0.95 + 6.2 * rng.random() ** 2
    for x, z, width, h in (
        (0, 0, rng.uniform(1.45, 2.15), height),
        (-1.58, 0.37, 1.15, height * rng.uniform(0.38, 0.87)),
        (1.65, -0.12, 0.97, height * rng.uniform(0.25, 0.69)),
    ):
        lean = rng.uniform(-0.44, 0.44)
        erosion = rng.uniform(0.1, 0.64)
        tilt = rng.uniform(-0.28, 0.28) * min(h, 1.5)
        angle = np.arange(11) * 2 * np.pi / 11
        edge = np.stack((np.cos(angle), angle * 0, np.sin(angle) * 0.73), 1) * rng.uniform(0.8, 1.1, (11, 1))
        prev = None
        for v, w in (
            (-0.26, 1),
            (0.24, 0.88),
            (0.41, 0.72),
            (0.43, 0.83),
            (0.53, 0.86),
            (0.58, 0.76),
            (0.84, 0.70),
            (0.92, 0.74),
            (1, 0.51),
        ):
            ring = (x + v * lean, v * h, z) + width * w * (1 - max(v, 0) * erosion) * edge
            ring[:, 1] += tilt * edge[:, 0] + 0.065 * edge[:, 2]
            if prev is not None:
                tone = d._stone(rng, base, 0.16)
                for i in range(len(edge)):
                    batch.quad(prev[i - 1], ring[i - 1], ring[i], prev[i], tone)
            prev = ring
        batch.add([[ring[i - 1], ring.mean(0), ring[i]] for i in range(len(edge))], base * 1.16)


def _acacia(batch, rng):
    """Crooked trunk, spreading forks and overlapping flat sprays of leaves."""
    bark = d._stone(rng, (0.34, 0.23, 0.15), 0.16)
    green = d._stone(rng, (0.49, 0.58, 0.23), 0.17)
    fork = np.array((rng.uniform(-0.32, 0.32), rng.uniform(1.48, 1.96), 0))
    batch.current_material = BARK
    batch.tube((0, -0.46, 0), fork, 0.26, bark, end_radius=0.165, sides=9)
    for k in range(6):
        angle = 2.4 * k + rng.uniform(-0.22, 0.22)
        axis = np.array((np.cos(angle), 0, np.sin(angle)))
        side = np.array((-axis[2], 0, axis[0]))
        elbow = fork + axis * rng.uniform(0.48, 1.16) + (0, rng.uniform(0.37, 1.06), 0)
        batch.current_material = BARK
        batch.tube(fork, elbow, 0.116, bark, end_radius=0.078)
        for j in (-1, 1):
            tip = elbow + axis * rng.uniform(0.36, 0.86) + side * j * 0.5 + (0, rng.uniform(0.42, 0.85), 0)
            batch.current_material = BARK
            batch.tube(elbow, tip, 0.074, bark, end_radius=0.027)
            batch.tube(tip, tip + side * j * 0.6 + (0, 0.11, 0), 0.035, bark, end_radius=0.012)
            _leaves(batch, rng, tip + (0, 0.15, 0), (1.05, 0.36, 0.95), green, 68)


# Enclosing footprint, mesh builder. These are static, unmarked scenery.
OBJECTS = dict(
    water_stop=(2.1, _awning),
    jars=(0.91, _pottery),
    wishes=(1.64, _ribbons),
    woodpile=(1.63, _woodpile),
    handcart=(1.94, _handcart),
    sandstone=(3.65, _sandstone),
    acacia=(4.1, _acacia),
)


def _piece(layout, identity, kind, xz, yaw, scale=1.0):
    if kind not in OBJECTS:
        return d._build_piece(layout, identity, kind, xz, yaw)
    radius = OBJECTS[kind][0] * scale
    seed = appearance_seed((layout.identity, identity, kind)) % 32
    element = d.Element(("structure", kind), seed, (0, 0), 0, scale, 0.035)
    return d.Piece(identity, kind, xz, yaw, radius, [element])


def _clearance(layout, points, roads, *, route_margin):
    """Available radius at each candidate. Cull distant routes in 64 m tiles.

    On the full island 3,000 crossing segments make repeated scalar searches
    expensive. Keep every segment within reach, including zero-length ones.
    """
    tile_size, max_radius = 64.0, 12.0
    room = np.full(len(points), max_radius)
    for center, radius in layout.obstacles:
        room = np.minimum(room, np.linalg.norm(points - center, axis=1) - radius - 1.5)
    for center in layout.points:
        room = np.minimum(room, np.linalg.norm(points - center, axis=1) - layout.point_margin)
    tiles, index = np.unique(np.floor(points / tile_size), axis=0, return_inverse=True)
    index = index.reshape(-1)
    for lines, margin in ((layout.routes, route_margin), (roads, 5.5)):
        if not len(lines):
            continue
        lo, hi = lines.min(axis=1), lines.max(axis=1)
        reach = tile_size / 2 + max_radius + margin
        for i, tile in enumerate(tiles):
            center = (tile + 0.5) * tile_size
            near = np.all((hi >= center - reach) & (lo <= center + reach), axis=1)
            if near.any():
                where = np.flatnonzero(index == i)
                dist = d._segment_distance(points[where], lines[near])
                room[where] = np.minimum(room[where], dist - margin)
    return room


def populate(layout, island, placed, roads):
    """Fit working areas into gaps between approaches, then fill the backcountry."""
    # The clearance pass already checks routes, architecture and task fixtures.
    ground = replace(layout, routes=(), points=(), obstacles=(), footprint=0.92)
    buckets = {}

    def remember(piece):
        key = tuple(np.floor(piece.xz / 20))
        buckets.setdefault(key, []).append(piece)

    for piece in placed:
        remember(piece)

    def place(piece):
        i, j = np.floor(piece.xz / 20)
        neighbors = (
            other for x in (i - 1, i, i + 1) for z in (j - 1, j, j + 1) for other in buckets.get((x, z), ())
        )
        if not d._clear(ground, piece.xz, piece.radius, neighbors):
            return False
        # Avoid growing a tree through the canvas or parking a cart on a boulder.
        props = island.props
        if props.solid_near(*piece.xz, piece.radius + 0.5).size:
            return False
        if piece.kind in OBJECTS and piece.kind not in ("sandstone", "acacia"):
            if float(island.terrain.slope_at(*piece.xz)) > 0.11:
                return False
        placed.append(piece)
        remember(piece)
        return True

    # Different occupations at successive sites. Work areas face the court,
    # with small satellite props grouped around the first successful placement.
    sets = {
        "cleansing": (
            ("wishes", "jars", "handcart"),
            ("wishes", "woodpile", "jars"),
            ("handcart", "wishes", "jars", "woodpile"),
        ),
        "summit": (("woodpile", "handcart", "woodpile"), ("handcart", "jars", "woodpile")),
        "desert": (
            ("water_stop", "handcart", "jars"),
            ("handcart", "jars", "sandstone"),
            ("water_stop", "jars", "sandstone", "handcart"),
        ),
    }
    for task, plan in island.regions.items():
        centers = [("camp", plan.spawn), *plan.sites]
        # Standalone landmarks (lens, spire, oasis, etc.) also get surroundings.
        for i, pad in enumerate(plan.pads):
            if all(np.linalg.norm(pad - c) > 24 for _, c in centers):
                centers.append((f"pad{i}", pad))
        for i, (sid, center) in enumerate(centers):
            center = np.asarray(center)
            key = f"yard:{task}:{sid}"
            rng = d._rng(layout.identity, key)
            radii = np.array((8, 10, 12, 15, 18, 22, 27, 33, 39))
            angles = np.arange(32) * np.pi / 16 + rng.uniform(0, 2 * np.pi, (len(radii), 1))
            samples = center + (
                radii[:, None, None] * np.stack((np.cos(angles), np.sin(angles)), -1)
            ).reshape(-1, 2)
            # Leave extra space for detours on the steep approaches to the spire.
            margin = 4.5 if task == "summit" else layout.route_margin
            room = _clearance(layout, samples, roads, route_margin=margin)
            anchor = center
            kinds = sets[task][i % len(sets[task])]
            if task == "desert" and i % 2 == 0:
                kinds += ("acacia",)
            for n, kind in enumerate(kinds):
                order = np.argsort(np.linalg.norm(samples - anchor, axis=1) + rng.uniform(0, 2, len(samples)))
                for k in order[room[order] >= OBJECTS[kind][0]]:
                    p = samples[k]
                    yaw = np.arctan2(*(center - p)) + rng.uniform(-0.32, 0.32)
                    if place(_piece(layout, f"{key}:{n}", kind, p, yaw)):
                        if n == 0:
                            anchor = p
                        break

    _backcountry(layout, island, roads, place)


def _backcountry(layout, island, roads, place):
    """Group trees and sandstone on a broad noise field, with sparser clearings."""
    xmin, xmax, zmin, zmax = layout.region
    spacing = 22 * max(1.0, island.scale / 2)
    gx, gz = (
        np.mgrid[
            np.floor(xmin / spacing) : np.ceil(xmax / spacing),
            np.floor(zmin / spacing) : np.ceil(zmax / spacing),
        ]
        .reshape(2, -1)
        .astype(int)
    )
    x = (gx + 0.08 + 0.84 * d._hash(gx, gz, 171)) * spacing
    z = (gz + 0.08 + 0.84 * d._hash(gx, gz, 172)) * spacing
    density = d.fbm(x, z, 92, 3, salt=711)
    points = np.stack((x, z), 1)
    keep = (d._hash(gx, gz, 170) < np.clip(1.8 * density - 0.25, 0.31, 0.94)) & layout.allowed(points)
    points, gx, gz, density = points[keep], gx[keep], gz[keep], density[keep]
    # Large formations stay back from the entire fan of potential routes,
    # including the run-up to a climb or a detour around a sealed doorway.
    room = _clearance(layout, points, roads, route_margin=6.5)
    heights = layout.ground(*points.T)
    weights = region_weights(*(points.T / island.scale))
    for k in np.flatnonzero(room >= 2.0):
        p = points[k]
        cell = (int(gx[k]), int(gz[k]))
        key = f"ambient:{cell}"
        choice = d._hash(*cell, 173)
        scale = 1.0
        if weights["desert"][k] >= 0.5:
            if choice < 0.10:
                kind = "column_pair"
            elif choice < 0.15:
                kind = "desert_obelisk"
            elif choice < 0.31 and density[k] > 0.45:
                kind = "acacia"
                scale = 0.8 + d._hash(*cell, 176) * 0.56
            else:
                kind = "sandstone"
                scale = 0.58 + d._hash(*cell, 176) ** 2 * 1.45
                # Keep the skyline-scale fins away from narrow sightlines.
                if room[k] < 10:
                    scale = min(scale, 1.1)
        elif weights["summit"][k] >= 0.5:
            snowy = heights[k] >= island.terrain.cfg.snow_line - 5.0
            if choice < 0.10:
                kind = "frost_ruin"
            elif snowy or choice < 0.45:
                kind = "frost_crag"
            else:
                kind = "grove" if choice < 0.79 else "thicket"
        elif choice < 0.08:
            kind = "ruin_wall"
        elif choice < 0.37:
            kind = "karst_crag"
        else:
            kind = "grove" if density[k] > 0.51 or choice < 0.61 else "thicket"
        yaw = d._hash(*cell, 174) * 2 * np.pi
        piece = _piece(layout, key, kind, p, yaw, scale)
        if piece.radius > room[k]:
            continue
        if weights["summit"][k] >= 0.5:
            for el in piece.elements:
                if el.template[0] == "tree":
                    el.template = ("tree", "pine")
        if weights["desert"][k] >= 0.5:
            piece.elements = [el for el in piece.elements if el.template[0] == "structure"]
        place(piece)


@lru_cache(maxsize=72)
def _ground_patch(biome, variant):
    """Low, walk-through ground cover. Folded leaves, loose flakes and gravel."""
    rng = d._rng("ground patch", biome, variant)
    batch = MeshBatch()
    stone = dict(dry=(0.69, 0.46, 0.29), alpine=(0.37, 0.43, 0.51), valley=(0.47, 0.46, 0.35))[biome]
    batch.current_material = STONE
    for i in range(rng.integers(5, 11)):
        p = np.r_[rng.uniform(-0.84, 0.84), -0.035, rng.uniform(-0.46, 0.46)]
        reach = rng.uniform(0.07, 0.23) if i else 0.35
        a = np.arange(6) * np.pi / 3
        rim = np.stack((np.cos(a), rng.uniform(-0.05, 0.07, 6), 0.67 * np.sin(a)), 1)
        rim *= reach * rng.uniform(0.67, 1.11, (6, 1))
        base = rim + p
        top = rim * 0.74 + p + (0, reach * rng.uniform(0.43, 0.78), 0)
        color = d._stone(rng, stone, 0.22)
        for j in range(6):
            batch.quad(base[j - 1], top[j - 1], top[j], base[j], color * 0.83)
            batch.add([[top[j - 1], top.mean(0), top[j]]], color)
    if variant % 4 and biome != "alpine":
        batch.current_material = FOLIAGE
        for i in range(3):
            root = np.array((rng.uniform(-0.65, 0.65), -0.046, rng.uniform(-0.4, 0.4)))
            straw = biome == "dry" and (i or variant % 2)
            green = (0.40, 0.51, 0.26) if biome == "dry" else (0.31, 0.56, 0.16)
            tone = (0.79, 0.62, 0.32) if straw else green
            size = (0.46 if i == 0 else 0.27) * rng.uniform(0.77, 1.11)
            for k in range(16):
                a = 2.4 * k + rng.uniform(-0.12, 0.12)
                axis = np.array((np.cos(a), 0, np.sin(a)))
                width = (size * 0.035 if straw else size * 0.115) * np.array((-axis[2], 0, axis[0]))
                spread = 0.22 + k / 18
                tip = root + size * (axis * spread + (0, 1.1 - 0.58 * spread, 0))
                mid = (root + tip) / 2 + (0, 0.17 * size, 0)
                ridge = mid + (0, 0.04 * size, 0)
                color = d._stone(rng, tone, 0.21)
                for side in (-1, 1):
                    edge = mid + side * width
                    batch.add([[root, edge, ridge], [ridge, edge, tip]], [color * 0.68, color])
    return d._pack(batch)


def ground_patches(layout, island, batch, eye, radius=72.0):
    """Only the query window follows the camera. The same cells always agree."""
    step = 3.6
    center = np.asarray(eye)[[0, 2]]
    n = int(np.ceil(radius / step)) + 1
    gx, gz = np.mgrid[-n : n + 1, -n : n + 1].reshape(2, -1) + np.floor(center[:, None] / step).astype(int)
    x = (gx + 0.1 + 0.8 * d._hash(gx, gz, 614)) * step
    z = (gz + 0.1 + 0.8 * d._hash(gx, gz, 615)) * step
    path, soil, paving, rock = d.mask_at(layout, x, z).T
    density = d.fbm(x, z, 17, 3, salt=616)
    chance = 0.08 + 0.87 * d._smooth(0.37, 0.68, density) + 0.34 * (rock + soil)
    keep = (
        (d._hash(gx, gz, 617) < chance)
        & (path < 0.32)
        & (paving < 0.28)
        & (np.hypot(x - center[0], z - center[1]) < radius)
    )
    terrain = island.terrain
    # Match the diagonal of the actual exported terrain triangles. Bilinear
    # simulator heights can otherwise float above the edge of a level pad.
    u, v = terrain._to_grid(x, z)
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    h = terrain.height
    y = (
        (1 - np.maximum(a, b)) * h[i, j]
        + np.minimum(a, b) * h[i + 1, j + 1]
        + np.maximum(0, a - b) * h[i + 1, j]
        + np.maximum(0, b - a) * h[i, j + 1]
    )
    keep &= (y > terrain.cfg.sea_level + 0.4) & (terrain.slope_at(x, z) < 0.22)
    # Orient each patch to the face below it to keep the edges rooted.
    dx = np.where(a > b, h[i + 1, j] - h[i, j], h[i + 1, j + 1] - h[i, j + 1]) / terrain._cell
    dz = np.where(a > b, h[i + 1, j + 1] - h[i + 1, j], h[i, j + 1] - h[i, j]) / terrain._cell
    keep &= np.hypot(dx, dz) < 0.25
    for p in layout.points:
        keep &= (x - p[0]) ** 2 + (z - p[1]) ** 2 > 2.5**2
    dry = sand_weight(x, z, island.scale) > 0.5
    for k in np.flatnonzero(keep):
        seed = appearance_seed(("patch", int(gx[k]), int(gz[k])))
        biome = "dry" if dry[k] else "alpine" if y[k] > terrain.cfg.snow_line - 9 else "valley"
        verts, colors, normals, tags, _ = _ground_patch(biome, seed % 24)
        up = np.array((-dx[k], 1.0, -dz[k]))
        up /= np.linalg.norm(up)
        side = np.array((1.0, dx[k], 0.0))
        side /= np.linalg.norm(side)
        rotation = d._rotation((seed % 997) * 2 * np.pi / 997) @ np.stack((side, up, np.cross(side, up)))
        size = 0.58 + 0.56 * ((seed // 997) % 101) / 100
        batch.add(
            (verts @ rotation) * size + (x[k], y[k], z[k]),
            colors,
            obj_id=d.OBJ_PIECE,
            vertex_normals=normals @ rotation,
            material=tags,
        )
    return int(keep.sum())


def dry_ground(layout, island):
    """Blend wind-scoured soil into the sand under patches of desert scrub."""
    origin = layout.mask["origin"]
    metre = layout.mask["pixel_metres"]
    axis = (np.arange(layout.mask["resolution"]) + 0.5) * metre
    x, z = axis + origin[0], axis + origin[1]
    region = sand_weight(x, 0, island.scale)
    cols = np.flatnonzero(region > 0)
    rows = np.flatnonzero(z <= layout.region[3])
    if not len(cols) or not len(rows):
        return
    soil = layout.mask_image[: rows[-1] + 1, cols[0] :, 1]
    sx, sz = x[None, cols], z[rows, None]
    # Use the same field as ground_patches, with streaks across the wind.
    cover = d.fbm(sx, sz, 17, 3, salt=616)
    streaks = d.value_noise(sx * 0.42, sz + 0.22 * sx, 3, salt=622)
    wear = d._smooth(0.42, 0.79, cover) * (0.17 + 0.32 * streaks)
    np.maximum(soil, (255 * wear * region[cols]).astype(np.uint8), out=soil)
