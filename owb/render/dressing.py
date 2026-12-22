"""Presentation landscape: horizon ridges, situated set pieces, and ground detail.

This is presentation only. None of this geometry collides, enters policy
observations, or changes simulator state; the exported task scene and action
trace are unchanged. Set pieces are placed outside protected corridors around
every task route, entity, and building, so a recorded trajectory never passes
through one. Every choice uses a local generator seeded from a stable
world/entity identity (never the simulation RNG), so appearance does not change
as the camera moves.

The pieces are organised as locations rather than a uniform scatter:

* each task site gets a role-specific vignette (ruined walls framing a relay
  court, a cairn at a survey point, a stair-and-terrace ruin by a lift, ...);
* ambient clusters group trees, bushes and grass around rock outcrops, with
  regional species so different parts of a map are distinguishable;
* worn paths, paved courts, soil, and exposed rock are painted into a
  high-resolution ground-detail texture instead of extra geometry;
* a ring of ridges beyond the walkable world frames the horizon.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

from open_world_bench.render.assets import (
    BARK, CLOTH, FOLIAGE, STONE, _prop_template, _rock, appearance_seed)
from open_world_bench.render.meshes import MeshBatch

TERRAIN = 7  # MATERIAL_NAMES index of "terrain"
METAL = 4    # MATERIAL_NAMES index of "metal"
LAYOUT_VERSION = 2


def _rng(*identity):
    return np.random.default_rng(appearance_seed(identity))


# ---------------------------------------------------------------------------
# Deterministic coordinate noise (no generator state at all)
# ---------------------------------------------------------------------------

def _hash(ix, iz, salt):
    ix = np.asarray(ix, np.int64) & 0xFFFFFFFF
    iz = np.asarray(iz, np.int64) & 0xFFFFFFFF
    h = (ix * 374761393 + iz * 668265263 + (salt & 0xFFFF) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def value_noise(x, z, scale, salt=0):
    """Smooth lattice noise in [0, 1], a pure function of world position."""
    x = np.asarray(x, np.float64) / scale
    z = np.asarray(z, np.float64) / scale
    x0, z0 = np.floor(x), np.floor(z)
    fx, fz = x - x0, z - z0
    fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    a, b = _hash(x0, z0, salt), _hash(x0 + 1, z0, salt)
    c, d = _hash(x0, z0 + 1, salt), _hash(x0 + 1, z0 + 1, salt)
    return (a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz


def fbm(x, z, scale, octaves=4, salt=0, ridged=False):
    total, weight, norm = 0.0, 1.0, 0.0
    for octave in range(octaves):
        n = value_noise(x, z, scale / 2 ** octave, salt + 17 * octave)
        if ridged:
            n = 1 - np.abs(2 * n - 1)
            n = n * n
        total = total + weight * n
        norm += weight
        weight *= .5
    return total / norm


def _smooth(edge0, edge1, x):
    t = np.clip((np.asarray(x, np.float64) - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------
# Templates (object coordinates, cached by identity-derived seed)
# ---------------------------------------------------------------------------

def _pack(batch):
    """Compound template arrays with outward faces and authored normals."""
    vertices, colors, emission, _ = batch.finish()
    normals = np.concatenate(getattr(batch, "smooth_normals", None) or batch.normals).copy()
    vertices = vertices.copy()
    start = 0
    for part in batch.verts:
        end = start + len(part)
        face = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
        authored = normals[start:end].mean(axis=1)
        outward = part.mean(axis=1) - part.reshape(-1, 3).mean(axis=0)
        reference = np.where(np.linalg.norm(authored, axis=1, keepdims=True) > 0, authored, outward)
        flip = (face * reference).sum(axis=1) < -1e-7
        vertices[start:end][flip] = part[flip][:, [0, 2, 1]]
        normals[start:end][flip] = normals[start:end][flip][:, [0, 2, 1]]
        face[flip] *= -1
        face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-8)
        missing = np.linalg.norm(normals[start:end], axis=-1, keepdims=True) == 0
        normals[start:end] = np.where(missing, face[:, None, :], normals[start:end])
        start = end
    for array in (vertices, colors, normals, emission):
        array.setflags(write=False)
    materials = np.concatenate(batch.material_ids)
    materials.setflags(write=False)
    return vertices, colors, normals, materials, emission


def _stone(rng, base=(.50, .48, .43), amount=.10):
    return np.clip(np.asarray(base) * rng.uniform(1 - amount, 1 + amount), 0, 1)


def _block(batch, rng, center, size, yaw, base, moss=0.0):
    """A dressed stone block with slightly irregular proportions."""
    size = np.asarray(size) * rng.uniform(.93, 1.04, 3)
    color = _stone(rng, base)
    if moss > 0 and rng.random() < moss:
        color = color * .55 + np.array((.27, .34, .16)) * .45
    batch.box(center, size, color, yaw)


def _wall(batch, rng, length, height, thickness=.8, base=(.53, .50, .44)):
    """Coursed rubble wall along +X with a broken, weathered top profile."""
    batch.current_material = STONE
    course = rng.uniform(.34, .46)
    profile_seed = rng.uniform(0, 100)
    breaks = 2 + int(rng.integers(3))
    for row in range(int(np.ceil(height / course))):
        y = row * course
        x = -length / 2 + (rng.uniform(0, .5) if row % 2 else 0)
        while x < length / 2:
            width = min(rng.uniform(.55, 1.15), length / 2 - x)
            if width < .18:
                break
            mid = x + width / 2
            t = (mid + length / 2) / length
            top = height * (.35 + .65 * (.5 + .5 * np.sin(profile_seed + t * np.pi * breaks)) ** .7)
            top = min(height, top + (.25 if t < .12 or t > .88 else 0))
            if y < top:
                h = min(course, top - y) * rng.uniform(.92, 1)
                _block(batch, rng, (mid, y + h / 2, rng.uniform(-.04, .04)),
                       (width - .05, h - .03, thickness), rng.uniform(-.04, .04), base,
                       moss=.6 if y + h >= top - course else .12)
            x += width
    # Coping fragments and fallen rubble at the foot.
    for _ in range(int(length * 1.1)):
        side = rng.choice((-1, 1))
        p = (rng.uniform(-length / 2, length / 2), .1, side * rng.uniform(.6, 1.9))
        _rock(batch, rng, p, rng.uniform(.12, .32, 3) * (1, .7, 1), _stone(rng, base, .14), detail=0)
        batch.current_material = STONE


def _crag(batch, rng, center, radii, tone):
    """A weathered rock mass: fractured facets, bedding ledges, mossy top."""
    batch.current_material = STONE
    sides, rings = 18, 10
    latitude = np.linspace(0, np.pi, rings + 1)
    longitude = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    unit = np.stack(np.broadcast_arrays(np.sin(latitude[:, None]) * np.cos(longitude),
                                        np.cos(latitude[:, None]) * np.ones(sides),
                                        np.sin(latitude[:, None]) * np.sin(longitude)), axis=-1)
    salt = int(rng.integers(1, 30000))
    # Low-frequency mass, mid-frequency fracture planes, terraced bedding.
    mass = .78 + .38 * value_noise(unit[..., 0] * 1.6 + 7, unit[..., 2] * 1.6 + unit[..., 1], 1, salt)
    facets = np.floor(value_noise(unit[..., 0] * 4 + 3, unit[..., 2] * 4 + unit[..., 1] * 2, 1, salt + 1) * 4) / 4
    deformation = mass * (.9 + .14 * facets)
    deformation[0], deformation[-1] = deformation[0].mean(), deformation[-1].mean()
    vertices = unit * deformation[..., None] * np.asarray(radii)
    layers = max(radii[1] / 3.5, .18)
    vertices[..., 1] = np.round(vertices[..., 1] / layers) * layers * .35 + vertices[..., 1] * .65
    vertices[..., 1] = np.maximum(vertices[..., 1], -radii[1] * .55)
    vertices[..., 0] += vertices[..., 1] * rng.uniform(-.25, .25)
    vertices += np.asarray(center)
    triangles = []
    for row in range(rings):
        for col in range(sides):
            nxt = (col + 1) % sides
            if row:
                triangles.append([vertices[row, col], vertices[row + 1, col], vertices[row, nxt]])
            if row < rings - 1:
                triangles.append([vertices[row, nxt], vertices[row + 1, col], vertices[row + 1, nxt]])
    triangles = np.asarray(triangles)
    centre = triangles.mean(axis=1)
    colors = np.asarray(tone) * rng.uniform(.9, 1.08, (len(triangles), 1))
    colors *= (.85 + .3 * value_noise(centre[:, 0] * 3, centre[:, 2] * 3 + centre[:, 1] * 2, 1, salt + 2))[:, None]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    outward = centre - np.asarray(center)
    normal *= np.where((normal * outward).sum(1, keepdims=True) < 0, -1, 1)
    moss = (normal[:, 1] > .72) & (value_noise(centre[:, 0] * 2, centre[:, 2] * 2, 1, salt + 3) > .35)
    colors[moss] = colors[moss] * .45 + np.array((.25, .32, .15)) * .55
    batch.add(triangles, np.clip(colors, 0, 1))


def _column(batch, rng, height, radius=.38, base=(.58, .55, .48), broken=True):
    batch.current_material = STONE
    batch.box((0, .18, 0), (radius * 3.2, .36, radius * 3.2), _stone(rng, base))
    batch.box((0, .46, 0), (radius * 2.6, .2, radius * 2.6), _stone(rng, base))
    y, drum = .56, rng.uniform(.55, .8)
    while y < height - .05:
        h = min(drum, height - y)
        r = radius * (1 - .04 * y / max(height, 1))
        batch.tube((0, y, 0), (0, y + h - .02, 0), r, _stone(rng, base, .06), end_radius=r * .99, sides=14)
        y += h
    if not broken:
        batch.box((0, y + .14, 0), (radius * 2.8, .28, radius * 2.8), _stone(rng, base))


@lru_cache(maxsize=512)
def structure_template(kind, seed):
    """Ruins and stone landmarks in object coordinates (+Z faces the site)."""
    rng = np.random.default_rng(seed)
    batch = MeshBatch()
    batch.current_material = STONE
    if kind == "ruin_wall":
        length, height = rng.uniform(5.5, 9.0), rng.uniform(1.4, 2.9)
        _wall(batch, rng, length, height)
        if rng.random() < .6:  # a return wall forming a corner
            sub = MeshBatch(); sub.current_material = STONE
            _wall(sub, rng, rng.uniform(2.5, 4.5), height * rng.uniform(.5, .85))
            vertices, colors, normals, materials, emission = _pack(sub)
            yaw = np.pi / 2
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)))
            offset = np.array((-length / 2 + .4, 0, -1.6))
            batch.add(vertices @ rotation + offset, colors, vertex_normals=normals @ rotation, material=materials)
    elif kind == "ruin_stair":
        # A terrace with a stair flight, retaining walls, and a column stump.
        width, depth, height = rng.uniform(4.5, 6), rng.uniform(4, 5.5), rng.uniform(1.1, 1.6)
        base = (.55, .52, .45)
        batch.box((0, height / 2 - .15, -depth / 2), (width, height + .3, depth), _stone(rng, base))
        for k in range(10):
            batch.box((rng.uniform(-width / 2, width / 2), height + .02, -rng.uniform(.3, depth - .3)),
                      (rng.uniform(.7, 1.3), .08, rng.uniform(.6, 1.1)), _stone(rng, (.62, .59, .52)), rng.uniform(-.2, .2))
        steps = int(np.ceil(height / .24))
        for k in range(steps):
            rise = height * (k + 1) / steps
            batch.box((0, rise / 2 - .1, .32 * (steps - k) - .1), (2.3, rise + .2, .34),
                      _stone(rng, (.60, .57, .50)), rng.uniform(-.02, .02))
        for side in (-1, 1):
            batch.box((side * 1.35, height * .55, .32 * steps / 2), (.35, height * 1.1, .32 * steps + .1),
                      _stone(rng, base))
        sub = MeshBatch(); sub.current_material = STONE
        _wall(sub, rng, depth, rng.uniform(1.0, 2.0), .6, base)
        vertices, colors, normals, materials, emission = _pack(sub)
        rotation = np.array(((0, 0, -1), (0, 1, 0), (1, 0, 0)), float)
        batch.add(vertices @ rotation + (width / 2 - .3, height, -depth / 2), colors,
                  vertex_normals=normals @ rotation, material=materials)
        column = MeshBatch(); _column(column, rng, rng.uniform(1.4, 2.6))
        vertices, colors, normals, materials, emission = _pack(column)
        batch.add(vertices + (-width / 2 + .7, height, -depth + .7), colors, vertex_normals=normals, material=materials)
    elif kind == "column_pair":
        span = rng.uniform(4.2, 5.6)
        for side, h in ((-1, rng.uniform(3.6, 4.6)), (1, rng.uniform(1.3, 2.4))):
            column = MeshBatch(); _column(column, rng, h, broken=side > 0)
            vertices, colors, normals, materials, emission = _pack(column)
            batch.add(vertices + (side * span / 2, 0, 0), colors, vertex_normals=normals, material=materials)
        batch.current_material = STONE
        # A fallen drum line and a lintel fragment.
        for k in range(3):
            p = np.array((span / 2 + 1.2 + k * .72, .36, 1.4 + k * .1))
            batch.tube(p - (.33, 0, 0), p + (.33, 0, 0), .37, _stone(rng, (.58, .55, .48), .06), sides=14)
        batch.box((-.4, .3, -1.4), (3.2, .55, .7), _stone(rng, (.56, .53, .47)), rng.uniform(-.4, .4))
    elif kind == "cairn":
        # Standing stones in an arc around a stacked cairn: a survey landmark.
        count = int(rng.integers(4, 6))
        for k in range(count):
            a = -1.1 + 2.2 * k / (count - 1) + rng.uniform(-.1, .1)
            p = np.array((np.sin(a) * 3.4, 0, -np.cos(a) * 3.4))
            h = rng.uniform(1.6, 3.0)
            _rock(batch, rng, p + (0, h * .42, 0), (rng.uniform(.35, .5), h * .52, rng.uniform(.25, .38)),
                  _stone(rng, (.47, .46, .42)), detail=1)
        y = 0.0
        for k in range(5):
            r = .62 - k * .1
            _rock(batch, rng, (rng.uniform(-.05, .05), y + r * .35, rng.uniform(-.05, .05)),
                  (r, r * .5, r * .9), _stone(rng, (.52, .50, .45)), detail=0)
            y += r * .6
    elif kind == "outcrop":
        main = np.array((rng.uniform(2.0, 3.2), rng.uniform(1.4, 2.5), rng.uniform(1.7, 2.8)))
        tone = (.47, .46, .42) if rng.random() < .6 else (.53, .49, .42)
        _crag(batch, rng, (0, -main[1] * .25, 0), main, tone)
        for k in range(int(rng.integers(2, 5))):
            a = k * 2.2 + rng.uniform(-.4, .4)
            r = rng.uniform(.6, 1.35)
            p = np.array((np.cos(a), 0, np.sin(a))) * (main[[0, 2]].mean() + r * .3)
            _crag(batch, rng, p + (0, -r * .3, 0), (r, r * rng.uniform(.55, .95), r * rng.uniform(.7, 1)), tone)
        if rng.random() < .5:  # a tilted slab
            _rock(batch, rng, (main[0] * .9, .35, -main[2] * .6), (1.4, .35, .9), _stone(rng, tone), detail=1)
    elif kind == "boulders":
        for k in range(int(rng.integers(2, 4))):
            a = k * 2.4 + rng.uniform(-.5, .5)
            r = rng.uniform(.7, 1.4)
            _rock(batch, rng, (np.cos(a) * 1.4 * k, r * .38, np.sin(a) * 1.4 * k), (r, r * .75, r * .9),
                  _stone(rng, (.48, .47, .43)), detail=1)
    elif kind == "plinth":
        # A low foundation ring shared by a relay court corner.
        for tier in range(2):
            s = 2.2 - tier * .5
            batch.box((0, .12 + tier * .22, 0), (s, .24, s), _stone(rng, (.55, .53, .47)))
    elif kind == "torii_gate":
        # Inazuma/Liyue-inspired vermilion shrine approach gate; wide open span.
        red = np.array((.76, .18, .13)) * rng.uniform(.94, 1.06)
        dark = np.array((.16, .15, .17))
        gold = np.array((.88, .66, .24))
        stone = _stone(rng, (.46, .45, .42), .06)
        span, height = 2.15, 4.35
        for side in (-1, 1):
            x = side * span
            batch.current_material = STONE
            batch.cone((x, -.15, 0), .44, .58, stone, sides=10, taper=.78)
            batch.current_material = BARK
            batch.tube((x, .38, 0), (x * .95, height, 0), .24, red, end_radius=.19, sides=12)
            batch.current_material = STONE
            batch.tube((x * .95, height - .15, 0), (x * .95, height + .06, 0), .24, dark, sides=12)
        # Lower tie beam (nuki) with wedges and central gilded tablet (gakuzuka).
        batch.current_material = BARK
        batch.box((0, height - .85, 0), (span * 2.55, .24, .22), red)
        for side in (-1, 1):
            batch.box((side * span * .96, height - .85, 0), (.18, .36, .32), dark)
        batch.box((0, height - .42, 0), (.52, .72, .16), dark)
        batch.current_material = METAL
        batch.box((0, height - .42, 0), (.36, .52, .20), gold, emissive=.35)
        # Curved upper kasagi beam + dark tiled cap sweeping upward at both tips.
        segs = 12
        xs = np.linspace(-span * 1.48, span * 1.48, segs + 1)
        for i in range(segs):
            x0, x1 = xs[i], xs[i + 1]
            t0, t1 = abs(x0) / (span * 1.48), abs(x1) / (span * 1.48)
            y0, y1 = height + .08 + .42 * t0 ** 2.4, height + .08 + .42 * t1 ** 2.4
            batch.current_material = BARK
            batch.tube((x0, y0, 0), (x1, y1, 0), .18, red, sides=8)
            batch.current_material = STONE
            batch.tube((x0, y0 + .17, 0), (x1, y1 + .17, 0), .21, dark, sides=6)
    elif kind == "stone_lantern":
        # Mossy carved shrine lantern (toro) with warm glowing paper core.
        tone = _stone(rng, (.56, .55, .50), .06)
        dark = tone * .76
        batch.current_material = STONE
        batch.cone((0, -.12, 0), .56, .30, dark, sides=6, taper=.82)
        batch.cone((0, .18, 0), .34, .16, tone, sides=6, taper=.75)
        batch.tube((0, .32, 0), (0, 1.32, 0), .17, tone, end_radius=.15, sides=8)
        batch.cone((0, 1.30, 0), .44, .18, dark, sides=6, taper=1.08)
        # Firebox pillars around warm glowing paper chamber.
        batch.current_material = METAL
        batch.cone((0, 1.48, 0), .22, .44, (1.0, .78, .38), sides=6, taper=.96, emissive=2.8)
        batch.current_material = STONE
        for a in np.arange(6) * np.pi / 3:
            p = np.array((np.cos(a) * .28, 1.48, np.sin(a) * .28))
            batch.tube(p, p + (0, .46, 0), .038, dark, sides=5)
        # Sweeping pagoda cap and lotus bud finial.
        batch.cone((0, 1.92, 0), .68, .12, dark, sides=6, taper=.82)
        batch.cone((0, 2.04, 0), .56, .34, tone, sides=6, taper=.18)
        batch.ellipsoid((0, 2.45, 0), (.11, .16, .11), tone, sides=8, rings=5)
    elif kind == "frost_crag":
        # Dragonspine-inspired jagged dark slate crag with snow cap and cyan frost vein.
        slate = (.27, .31, .38) if rng.random() < .6 else (.33, .37, .43)
        h = rng.uniform(3.8, 7.6)
        w = rng.uniform(1.8, 3.2)
        lean = rng.uniform(-.35, .35, 2)
        _crag(batch, rng, (0, h * .28, 0), (w, h * .65, w * rng.uniform(.7, 1.05)), slate)
        # Secondary jutting shoulder slab + snow ledges.
        for k in range(int(rng.integers(2, 4))):
            a = k * 2.1 + rng.uniform(-.4, .4)
            sh = h * rng.uniform(.35, .62)
            sw = w * rng.uniform(.42, .68)
            p = np.array((np.cos(a) * w * .72, sh * .18, np.sin(a) * w * .72))
            _crag(batch, rng, p, (sw, sh * .55, sw * .85), np.asarray(slate) * rng.uniform(.88, 1.1))
        # Snow cap resting on top ridge.
        batch.current_material = STONE
        batch.ellipsoid((lean[0] * .3, h * .68, lean[1] * .3), (w * .55, h * .14, w * .48), (.92, .96, 1.0),
                        yaw=rng.uniform(0, 6.28), sides=10, rings=5)
        # Subtle crystalline frost seam on one flank.
        if rng.random() < .65:
            batch.current_material = METAL
            a = rng.uniform(0, 6.28)
            p = np.array((np.cos(a) * w * .62, h * .22, np.sin(a) * w * .62))
            batch.cone(p, .16, rng.uniform(.7, 1.4), (.38, .82, .96), sides=6, taper=.15, emissive=.55)
    elif kind == "frost_ruin":
        # Sal Vindagnyr ancient broken fluted pillars & runic snow-dusted arch fragment.
        base = (.52, .56, .63)
        dark = (.36, .40, .48)
        snow = (.92, .96, 1.0)
        glow = (.34, .82, .96)
        batch.current_material = STONE
        batch.box((0, .18, 0), (4.8, .44, 2.4), _stone(rng, dark, .05))
        batch.box((0, .42, 0), (4.4, .12, 2.1), snow)
        span = 3.2
        for side, h in ((-1, rng.uniform(3.4, 4.6)), (1, rng.uniform(1.6, 2.5))):
            col = MeshBatch(); _column(col, rng, h, radius=.42, base=base, broken=side > 0)
            verts, cols, nrms, mats, emis = _pack(col)
            batch.add(verts + (side * span / 2, .35, 0), cols, vertex_normals=nrms, material=mats)
            batch.current_material = METAL
            batch.tube((side * span / 2, 1.25, 0), (side * span / 2, 1.42, 0), .44, glow, sides=12)
            batch.emissive[-1][:] = .65
            batch.current_material = STONE
        # Fallen column drum half-buried in snow.
        batch.tube((.4, .45, 1.35), (1.3, .45, 1.55), .38, _stone(rng, base, .06), sides=12)
        batch.ellipsoid((-span / 2, 4.1, 0), (.62, .16, .62), snow, sides=10, rings=4)
    elif kind == "karst_crag":
        # Liyue / Blightroot mossy tiered limestone crag outcrop.
        tone = (.54, .52, .45) if rng.random() < .5 else (.48, .50, .44)
        h = rng.uniform(3.2, 6.2)
        w = rng.uniform(1.7, 2.9)
        _crag(batch, rng, (0, h * .28, 0), (w, h * .68, w * rng.uniform(.75, 1.05)), tone)
        for k in range(int(rng.integers(2, 4))):
            a = k * 2.2 + rng.uniform(-.4, .4)
            r = rng.uniform(.8, 1.6)
            _crag(batch, rng, (np.cos(a) * w * .75, r * .25, np.sin(a) * w * .75),
                  (r, r * rng.uniform(.7, 1.25), r * .85), tone)
    elif kind == "desert_obelisk":
        # Sumeru Desert weathered golden sandstone obelisk with turquoise band.
        sand = (.76, .61, .38)
        dark = (.56, .42, .25)
        batch.current_material = STONE
        batch.box((0, .24, 0), (2.2, .52, 2.2), _stone(rng, dark, .05))
        batch.box((0, .62, 0), (1.65, .30, 1.65), _stone(rng, sand, .05))
        h = rng.uniform(4.2, 6.4)
        batch.cone((0, .76, 0), .68, h, _stone(rng, sand, .06), sides=4, taper=.42)
        batch.current_material = METAL
        batch.cone((0, .76 + h, 0), .30, .72, (.88, .70, .28), sides=4, taper=0.0, emissive=.25)
        for y in (1.7, 2.8, 3.9):
            if y < h:
                r = .68 * (1 - .58 * (y - .76) / h) + .03
                batch.cone((0, y, 0), r, .14, (.22, .68, .72), sides=4, taper=.98, emissive=.45)
    elif kind == "town_fountain":
        # Mondstadt plaza octagonal stone fountain with shimmering turquoise water.
        stone = _stone(rng, (.72, .69, .62), .04)
        trim = _stone(rng, (.60, .57, .50), .04)
        water = (.18, .74, .82)
        batch.current_material = STONE
        batch.cone((0, -.12, 0), 3.15, .32, trim, sides=8, taper=.96)
        batch.cone((0, .20, 0), 2.75, .72, stone, sides=8, taper=1.02)
        batch.cone((0, .86, 0), 2.90, .14, trim, sides=8, taper=1.0)
        batch.current_material = METAL
        batch.cone((0, .76, 0), 2.48, .06, water, sides=16, taper=1.0, emissive=.22)
        batch.current_material = STONE
        batch.cone((0, .75, 0), .62, 1.25, stone, sides=8, taper=.62)
        batch.cone((0, 1.95, 0), 1.32, .22, stone, sides=10, taper=1.08)
        batch.current_material = METAL
        batch.cone((0, 2.12, 0), 1.12, .05, water, sides=12, taper=1.0, emissive=.30)
        batch.current_material = STONE
        batch.cone((0, 2.10, 0), .32, .95, stone, sides=8, taper=.55)
        batch.ellipsoid((0, 3.12, 0), (.26, .28, .26), (.84, .68, .32), sides=10, rings=6)
    elif kind == "street_lamp":
        # Mondstadt wrought-iron lamp post with warm glowing amber lantern.
        iron = (.20, .21, .24)
        stone = _stone(rng, (.64, .61, .55), .04)
        batch.current_material = STONE
        batch.cone((0, -.1, 0), .34, .46, stone, sides=8, taper=.76)
        batch.current_material = METAL
        batch.tube((0, .34, 0), (0, 3.45, 0), .075, iron, end_radius=.05, sides=8)
        batch.tube((0, 3.35, 0), (.62, 3.58, 0), .04, iron, end_radius=.03, sides=6)
        batch.tube((0, 2.95, 0), (.38, 3.45, 0), .028, iron, sides=6)
        # Hanging lantern housing + warm glowing glass.
        batch.cone((.62, 3.38, 0), .24, .18, iron, sides=6, taper=.25)
        batch.cone((.62, 2.96, 0), .17, .42, (1.0, .80, .42), sides=6, taper=1.08, emissive=3.2)
        batch.cone((.62, 2.86, 0), .12, .10, iron, sides=6, taper=1.4)
    elif kind in ("hylian_ruin", "ancient_monolith", "wood_signpost", "supply_camp",
                  "reeds_cluster", "sandstone_mesa", "basalt_crag"):
        from . import wildlands_assets as WA
        WA.botw_structure(batch, kind, seed)
    elif kind == "torii_gate":
        # Inazuma/Liyue-inspired vermilion shrine approach gate; wide open span.
        red = np.array((.76, .18, .13)) * rng.uniform(.94, 1.06)
        dark = np.array((.16, .15, .17))
        gold = np.array((.88, .66, .24))
        stone = _stone(rng, (.46, .45, .42), .06)
        span, height = 2.15, 4.35
        for side in (-1, 1):
            x = side * span
            batch.current_material = STONE
            batch.cone((x, -.15, 0), .44, .58, stone, sides=10, taper=.78)
            batch.current_material = BARK
            batch.tube((x, .38, 0), (x * .95, height, 0), .24, red, end_radius=.19, sides=12)
            batch.current_material = STONE
            batch.tube((x * .95, height - .15, 0), (x * .95, height + .06, 0), .24, dark, sides=12)
        # Lower tie beam (nuki) with wedges and central gilded tablet (gakuzuka).
        batch.current_material = BARK
        batch.box((0, height - .85, 0), (span * 2.55, .24, .22), red)
        for side in (-1, 1):
            batch.box((side * span * .96, height - .85, 0), (.18, .36, .32), dark)
        batch.box((0, height - .42, 0), (.52, .72, .16), dark)
        batch.current_material = METAL
        batch.box((0, height - .42, 0), (.36, .52, .20), gold, emissive=.35)
        # Curved upper kasagi beam + dark tiled cap sweeping upward at both tips.
        segs = 12
        xs = np.linspace(-span * 1.48, span * 1.48, segs + 1)
        for i in range(segs):
            x0, x1 = xs[i], xs[i + 1]
            t0, t1 = abs(x0) / (span * 1.48), abs(x1) / (span * 1.48)
            y0, y1 = height + .08 + .42 * t0 ** 2.4, height + .08 + .42 * t1 ** 2.4
            batch.current_material = BARK
            batch.tube((x0, y0, 0), (x1, y1, 0), .18, red, sides=8)
            batch.current_material = STONE
            batch.tube((x0, y0 + .17, 0), (x1, y1 + .17, 0), .21, dark, sides=6)
    elif kind == "stone_lantern":
        # Mossy carved shrine lantern (toro) with warm glowing paper core.
        tone = _stone(rng, (.56, .55, .50), .06)
        dark = tone * .76
        batch.current_material = STONE
        batch.cone((0, -.12, 0), .56, .30, dark, sides=6, taper=.82)
        batch.cone((0, .18, 0), .34, .16, tone, sides=6, taper=.75)
        batch.tube((0, .32, 0), (0, 1.32, 0), .17, tone, end_radius=.15, sides=8)
        batch.cone((0, 1.30, 0), .44, .18, dark, sides=6, taper=1.08)
        # Firebox pillars around warm glowing paper chamber.
        batch.current_material = METAL
        batch.cone((0, 1.48, 0), .22, .44, (1.0, .78, .38), sides=6, taper=.96, emissive=2.8)
        batch.current_material = STONE
        for a in np.arange(6) * np.pi / 3:
            p = np.array((np.cos(a) * .28, 1.48, np.sin(a) * .28))
            batch.tube(p, p + (0, .46, 0), .038, dark, sides=5)
        # Sweeping pagoda cap and lotus bud finial.
        batch.cone((0, 1.92, 0), .68, .12, dark, sides=6, taper=.82)
        batch.cone((0, 2.04, 0), .56, .34, tone, sides=6, taper=.18)
        batch.ellipsoid((0, 2.45, 0), (.11, .16, .11), tone, sides=8, rings=5)
    elif kind == "frost_crag":
        # Dragonspine-inspired jagged dark blue-slate rock spire cluster with snow ledges.
        slate = (.34, .40, .48) if rng.random() < .6 else (.40, .45, .52)
        h = rng.uniform(4.2, 8.2)
        w = rng.uniform(1.6, 2.7)
        # Sharp tapered rocky spire ridges instead of rounded spheres.
        for k in range(3):
            a = k * 2.15 + rng.uniform(-.35, .35)
            kh = h * (1.0 if k == 0 else rng.uniform(.46, .74))
            kw = w * (1.0 if k == 0 else rng.uniform(.52, .78))
            ox, oz = (0.0, 0.0) if k == 0 else (np.cos(a) * w * .72, np.sin(a) * w * .72)
            tilt = rng.uniform(-.45, .45, 2)
            batch.current_material = STONE
            # Stepped fractured slate prism spire.
            batch.tube((ox, -.35, oz), (ox + tilt[0] * .5, kh * .55, oz + tilt[1] * .5),
                       kw * .88, _stone(rng, slate, .08), end_radius=kw * .62, sides=7)
            batch.tube((ox + tilt[0] * .5, kh * .52, oz + tilt[1] * .5), (ox + tilt[0], kh, oz + tilt[1]),
                       kw * .62, _stone(rng, np.asarray(slate) * 1.12, .08), end_radius=kw * .14, sides=7)
            # Crisp snow ledge clinging to the shoulder of each rock spire.
            batch.ellipsoid((ox + tilt[0] * .45, kh * .56, oz + tilt[1] * .45),
                            (kw * .56, kw * .18, kw * .52), (.92, .96, 1.0),
                            yaw=rng.uniform(0, 6.28), sides=10, rings=4)
        # Subtle crystalline frost seam on one flank.
        if rng.random() < .65:
            batch.current_material = METAL
            a = rng.uniform(0, 6.28)
            p = np.array((np.cos(a) * w * .58, h * .20, np.sin(a) * w * .58))
            batch.cone(p, .16, rng.uniform(.7, 1.4), (.38, .82, .96), sides=6, taper=.15, emissive=.55)
    elif kind == "frost_ruin":
        # Sal Vindagnyr ancient broken fluted pillars & runic snow-dusted arch fragment.
        base = (.52, .56, .63)
        dark = (.36, .40, .48)
        snow = (.92, .96, 1.0)
        glow = (.34, .82, .96)
        batch.current_material = STONE
        batch.box((0, .18, 0), (4.8, .44, 2.4), _stone(rng, dark, .05))
        batch.box((0, .42, 0), (4.4, .12, 2.1), snow)
        span = 3.2
        for side, h in ((-1, rng.uniform(3.4, 4.6)), (1, rng.uniform(1.6, 2.5))):
            col = MeshBatch(); _column(col, rng, h, radius=.42, base=base, broken=side > 0)
            verts, cols, nrms, mats, emis = _pack(col)
            batch.add(verts + (side * span / 2, .35, 0), cols, vertex_normals=nrms, material=mats)
            batch.current_material = METAL
            batch.tube((side * span / 2, 1.25, 0), (side * span / 2, 1.42, 0), .44, glow, sides=12)
            batch.emissive[-1][:] = .65
            batch.current_material = STONE
        # Fallen column drum half-buried in snow.
        batch.tube((.4, .45, 1.35), (1.3, .45, 1.55), .38, _stone(rng, base, .06), sides=12)
        batch.ellipsoid((-span / 2, 4.1, 0), (.62, .16, .62), snow, sides=10, rings=4)
    elif kind == "karst_crag":
        # Liyue / Blightroot stepped mossy limestone karst rock pillar cluster.
        tone = (.58, .56, .48) if rng.random() < .5 else (.52, .54, .47)
        moss = (.30, .52, .22)
        h = rng.uniform(3.2, 6.0)
        w = rng.uniform(1.5, 2.5)
        for k in range(3):
            a = k * 2.15 + rng.uniform(-.4, .4)
            kh = h * (1.0 if k == 0 else rng.uniform(.42, .72))
            kw = w * (1.0 if k == 0 else rng.uniform(.50, .76))
            ox, oz = (0.0, 0.0) if k == 0 else (np.cos(a) * w * .72, np.sin(a) * w * .72)
            batch.current_material = STONE
            batch.tube((ox, -.35, oz), (ox, kh * .62, oz), kw * .88, _stone(rng, tone, .08), end_radius=kw * .72, sides=7)
            batch.tube((ox, kh * .58, oz), (ox, kh, oz), kw * .66, _stone(rng, np.asarray(tone) * 1.08, .08), end_radius=kw * .45, sides=7)
            # Lush moss cap crowning each karst terrace.
            batch.current_material = FOLIAGE
            batch.ellipsoid((ox, kh + .04, oz), (kw * .50, .24, kw * .46), moss, yaw=rng.uniform(0, 6.28), sides=10, rings=4)
    elif kind == "desert_obelisk":
        # Sumeru Desert weathered golden sandstone obelisk with turquoise band.
        sand = (.76, .61, .38)
        dark = (.56, .42, .25)
        batch.current_material = STONE
        batch.box((0, .24, 0), (2.2, .52, 2.2), _stone(rng, dark, .05))
        batch.box((0, .62, 0), (1.65, .30, 1.65), _stone(rng, sand, .05))
        h = rng.uniform(4.2, 6.4)
        batch.cone((0, .76, 0), .68, h, _stone(rng, sand, .06), sides=4, taper=.42)
        batch.current_material = METAL
        batch.cone((0, .76 + h, 0), .30, .72, (.88, .70, .28), sides=4, taper=0.0, emissive=.25)
        for y in (1.7, 2.8, 3.9):
            if y < h:
                r = .68 * (1 - .58 * (y - .76) / h) + .03
                batch.cone((0, y, 0), r, .14, (.22, .68, .72), sides=4, taper=.98, emissive=.45)
    elif kind == "town_fountain":
        # Mondstadt plaza octagonal stone fountain with shimmering turquoise water.
        stone = _stone(rng, (.72, .69, .62), .04)
        trim = _stone(rng, (.60, .57, .50), .04)
        water = (.18, .74, .82)
        batch.current_material = STONE
        batch.cone((0, -.12, 0), 3.15, .32, trim, sides=8, taper=.96)
        batch.cone((0, .20, 0), 2.75, .72, stone, sides=8, taper=1.02)
        batch.cone((0, .86, 0), 2.90, .14, trim, sides=8, taper=1.0)
        batch.current_material = METAL
        batch.cone((0, .76, 0), 2.48, .06, water, sides=16, taper=1.0, emissive=.22)
        batch.current_material = STONE
        batch.cone((0, .75, 0), .62, 1.25, stone, sides=8, taper=.62)
        batch.cone((0, 1.95, 0), 1.32, .22, stone, sides=10, taper=1.08)
        batch.current_material = METAL
        batch.cone((0, 2.12, 0), 1.12, .05, water, sides=12, taper=1.0, emissive=.30)
        batch.current_material = STONE
        batch.cone((0, 2.10, 0), .32, .95, stone, sides=8, taper=.55)
        batch.ellipsoid((0, 3.12, 0), (.26, .28, .26), (.84, .68, .32), sides=10, rings=6)
    elif kind == "street_lamp":
        # Mondstadt wrought-iron lamp post with warm glowing amber lantern.
        iron = (.20, .21, .24)
        stone = _stone(rng, (.64, .61, .55), .04)
        batch.current_material = STONE
        batch.cone((0, -.1, 0), .34, .46, stone, sides=8, taper=.76)
        batch.current_material = METAL
        batch.tube((0, .34, 0), (0, 3.45, 0), .075, iron, end_radius=.05, sides=8)
        batch.tube((0, 3.35, 0), (.62, 3.58, 0), .04, iron, end_radius=.03, sides=6)
        batch.tube((0, 2.95, 0), (.38, 3.45, 0), .028, iron, sides=6)
        # Hanging lantern housing + warm glowing glass.
        batch.cone((.62, 3.38, 0), .24, .18, iron, sides=6, taper=.25)
        batch.cone((.62, 2.96, 0), .17, .42, (1.0, .80, .42), sides=6, taper=1.08, emissive=3.2)
        batch.cone((.62, 2.86, 0), .12, .10, iron, sides=6, taper=1.4)
    elif kind in ("hylian_ruin", "ancient_monolith", "wood_signpost", "supply_camp",
                  "reeds_cluster", "sandstone_mesa", "basalt_crag"):
        from . import wildlands_assets as WA
        WA.botw_structure(batch, kind, seed)
    else:
        raise ValueError(f"unknown structure template {kind!r}")
    batch.current_material = 0
    return _pack(batch)


@lru_cache(maxsize=96)
def tuft_template(variant, flowers):
    """A soft, curved grass tuft (optionally with a few small flowers)."""
    rng = np.random.default_rng(9103 + variant * 31 + int(flowers))
    batch = MeshBatch()
    batch.current_material = FOLIAGE
    base_color = np.array((.24, .33, .13)) * rng.uniform(.9, 1.1)
    tip_color = np.array((.46, .53, .26)) * rng.uniform(.9, 1.1)
    for _ in range(int(rng.integers(18, 28))):
        a = rng.uniform(0, 2 * np.pi)
        h = rng.uniform(.16, .42)
        root = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(0, .26)
        lean = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(.1, .3)
        side = np.array((-np.sin(a), 0, np.cos(a)))
        width = rng.uniform(.03, .05)
        points = [root + lean * t * t + (0, h * t, 0) for t in np.linspace(0, 1, 5)]
        widths = width * np.array((1, .9, .72, .45, .08))
        for k in range(4):
            p, q = points[k], points[k + 1]
            c0 = base_color * (1 - k / 4) + tip_color * (k / 4)
            c1 = base_color * (1 - (k + 1) / 4) + tip_color * ((k + 1) / 4)
            color = (c0 + c1) / 2
            batch.add([[p - side * widths[k], p + side * widths[k], q + side * widths[k + 1]],
                       [p - side * widths[k], q + side * widths[k + 1], q - side * widths[k + 1]]],
                      np.clip(color, 0, 1))
    if flowers:
        palette = ((.93, .91, .84), (.95, .86, .52), (.74, .66, .86))
        petal = np.asarray(palette[variant % 3])
        for _ in range(int(rng.integers(2, 5))):
            a = rng.uniform(0, 2 * np.pi)
            root = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(0, .25)
            top = root + (rng.uniform(-.05, .05), rng.uniform(.3, .5), rng.uniform(-.05, .05))
            batch.current_material = FOLIAGE
            batch.tube(root, top, .008, (.24, .34, .14), sides=4)
            for k in range(5):
                b = k * 2 * np.pi / 5
                d = np.array((np.cos(b), 0, np.sin(b))) * .055
                e = np.array((-np.sin(b), 0, np.cos(b))) * .022
                batch.add([[top, top + d + e, top + d * 1.4], [top, top + d * 1.4, top + d - e]],
                          np.clip(petal * rng.uniform(.92, 1.04), 0, 1))
    batch.current_material = 0
    return _pack(batch)


CARPET_VARIANTS = 8


@lru_cache(maxsize=16)
def carpet_template(variant):
    """Short meadow grass clump for Blender instancing near the camera."""
    rng = np.random.default_rng(7717 + variant)
    batch = MeshBatch()
    batch.current_material = FOLIAGE
    hue = rng.uniform(0, 1)
    base = np.array((.25, .35, .14)) * (1 - .25 * hue) + np.array((.32, .34, .16)) * .25 * hue
    tip = np.array((.44, .53, .25)) * (1 - .3 * hue) + np.array((.56, .55, .31)) * .3 * hue
    for _ in range(int(rng.integers(9, 15))):
        a = rng.uniform(0, 2 * np.pi)
        h = rng.uniform(.09, .24)
        root = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(0, .14)
        lean = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(.03, .12)
        side = np.array((-np.sin(a), 0, np.cos(a)))
        width = rng.uniform(.018, .03)
        p0, p1, p2 = root, root + lean * .35 + (0, h * .55, 0), root + lean + (0, h, 0)
        batch.add([[p0 - side * width, p0 + side * width, p1 + side * width * .6],
                   [p0 - side * width, p1 + side * width * .6, p1 - side * width * .6]], np.clip(base * rng.uniform(.9, 1.1), 0, 1))
        batch.add([[p1 - side * width * .6, p1 + side * width * .6, p2]], np.clip(tip * rng.uniform(.9, 1.1), 0, 1))
    batch.current_material = 0
    return _pack(batch)


# ---------------------------------------------------------------------------
# Kits: how each environment draws trees and bushes in its own style
# ---------------------------------------------------------------------------

def _teyvat_tree(species, seed, detail):
    return _prop_template(species, seed, detail)


@lru_cache(maxsize=256)
def _voxel_tree(species, seed, detail):
    from . import models
    batch = models.ModelBatch()
    rng = np.random.default_rng(seed)
    models.tree(batch, (0, 0, 0), float(rng.uniform(5.5, 8.5)), species, float(rng.uniform()), detail)
    batch.current_material = 0
    return _pack(batch)


@dataclass(frozen=True)
class Kit:
    name: str
    tree: Callable
    species: tuple            # regional species, chosen by low-frequency noise
    meadow: tuple = (.31, .43, .18)


@lru_cache(maxsize=16)
def teyvat_carpet_template(variant):
    """Lush Genshin-style meadow grass and wildflower clump for Blender instancing."""
    rng = np.random.default_rng(8821 + variant)
    batch = MeshBatch()
    batch.current_material = FOLIAGE
    hue = rng.uniform(0, 1)
    base = np.array((.22, .48, .17)) * (1 - .28 * hue) + np.array((.30, .54, .18)) * .28 * hue
    tip = np.array((.48, .76, .26)) * (1 - .32 * hue) + np.array((.64, .82, .30)) * .32 * hue
    for _ in range(int(rng.integers(11, 17))):
        a = rng.uniform(0, 2 * np.pi)
        h = rng.uniform(.14, .34)
        root = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(0, .18)
        lean = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(.05, .16)
        side = np.array((-np.sin(a), 0, np.cos(a)))
        width = rng.uniform(.020, .034)
        p0, p1, p2 = root, root + lean * .38 + (0, h * .55, 0), root + lean + (0, h, 0)
        batch.add([[p0 - side * width, p0 + side * width, p1 + side * width * .6],
                   [p0 - side * width, p1 + side * width * .6, p1 - side * width * .6]],
                  np.clip(base * rng.uniform(.90, 1.10), 0, 1))
        batch.add([[p1 - side * width * .6, p1 + side * width * .6, p2]],
                  np.clip(tip * rng.uniform(.90, 1.12), 0, 1))
    # Roughly half the clumps carry iconic Genshin meadow wildflowers.
    if variant % 2 == 0:
        palettes = ((.98, .86, .28), (.94, .36, .30), (.96, .96, .98), (.58, .86, .98))
        petal = np.asarray(palettes[(variant // 2) % len(palettes)])
        for _ in range(int(rng.integers(1, 3))):
            a = rng.uniform(0, 2 * np.pi)
            root = np.array((np.cos(a), 0, np.sin(a))) * rng.uniform(.02, .16)
            top = root + (rng.uniform(-.04, .04), rng.uniform(.26, .42), rng.uniform(-.04, .04))
            batch.tube(root, top, .007, (.26, .50, .18), sides=4)
            for k in range(5):
                b = k * 2 * np.pi / 5
                d = np.array((np.cos(b), 0, np.sin(b))) * .05
                e = np.array((-np.sin(b), 0, np.cos(b))) * .022
                batch.add([[top, top + d + e, top + d * 1.45], [top, top + d * 1.45, top + d - e]],
                          np.clip(petal * rng.uniform(.92, 1.05), 0, 1))
    batch.current_material = 0
    return _pack(batch)


@lru_cache(maxsize=256)
def _wildlands_tree(species, seed, detail):
    from . import wildlands_assets as WA
    batch = MeshBatch()
    rng = np.random.default_rng(seed)
    WA.botw_tree(batch, (0, 0, 0), float(rng.uniform(5.6, 9.0)), species, ("dressing", species, int(seed)), detail=detail)
    batch.current_material = 0
    return _pack(batch)


TEYVAT_KIT = Kit("teyvat", _teyvat_tree, ("broadleaf", "sakura", "pine", "broadleaf"))
VOXEL_KIT = Kit("voxel", _voxel_tree, ("oak", "pine", "oak", "birch"))
WILDLANDS_KIT = Kit("wildlands", _wildlands_tree, ("oak", "pine", "oak", "birch", "autumn"))


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

@dataclass
class Element:
    template: tuple           # ("structure", kind) | ("tree", species) | ("bush",) | ("tuft", flowers)
    seed: int
    offset: tuple             # local (x, z) relative to the piece
    yaw: float
    scale: float = 1.0
    sink: float = 0.0


@dataclass
class Piece:
    identity: str
    kind: str
    xz: np.ndarray
    yaw: float
    radius: float
    elements: list = field(default_factory=list)


@dataclass
class Layout:
    """Everything a presentation needs to dress one world; built once, then cached."""
    identity: tuple
    kit: Kit
    ground: Callable          # vectorised (x, z) -> y
    region: tuple             # (xmin, xmax, zmin, zmax) for set pieces
    routes: np.ndarray        # (n, 2, 2) protected straight routes in XZ
    points: np.ndarray        # (m, 2) protected entity positions
    obstacles: list           # [(xz, radius)] buildings and other solid things
    sites: list               # [(identity, xz, role)]
    paths: list = field(default_factory=list)    # [(n, 2) polyline]
    courts: list = field(default_factory=list)   # [(xz, half_extent, yaw, shape)]
    allowed: Callable | None = None              # optional (n, 2) -> bool mask
    route_margin: float = 3.0
    point_margin: float = 4.5
    footprint: float = .8        # fraction of a piece radius sampled for ground checks
    relief: float = .35          # allowed ground relief, as a fraction of the radius
    pieces: list = field(default_factory=list)
    mask: dict | None = None
    landmark: object | None = None               # optional presentation-only landmark


def _segment_distance(points, segments):
    """Distance from each XZ point to the nearest segment."""
    points = np.asarray(points, float).reshape(-1, 2)
    if not len(segments):
        return np.full(len(points), np.inf)
    best = np.full(len(points), np.inf)
    a, b = segments[:, 0], segments[:, 1]
    d = b - a
    length = np.maximum((d * d).sum(axis=1), 1e-9)
    for start in range(0, len(segments), 256):
        sa, sd, sl = a[start:start + 256], d[start:start + 256], length[start:start + 256]
        rel = points[:, None, :] - sa[None]
        t = np.clip((rel * sd[None]).sum(-1) / sl[None], 0, 1)
        dist = np.linalg.norm(rel - t[..., None] * sd[None], axis=-1)
        best = np.minimum(best, dist.min(axis=1))
    return best


def _clear(layout, xz, radius, placed):
    xz = np.asarray(xz, float)
    xmin, xmax, zmin, zmax = layout.region
    if not (xmin + radius < xz[0] < xmax - radius and zmin + radius < xz[1] < zmax - radius):
        return False
    if _segment_distance(xz, layout.routes)[0] < radius + layout.route_margin:
        return False
    if len(layout.points) and np.min(np.linalg.norm(layout.points - xz, axis=1)) < radius + layout.point_margin:
        return False
    for center, r in layout.obstacles:
        if np.linalg.norm(np.asarray(center) - xz) < radius + r + 1.5:
            return False
    for piece in placed:
        if np.linalg.norm(piece.xz - xz) < radius + piece.radius + 1.0:
            return False
    ring = xz + radius * layout.footprint * np.stack((np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)), 1)
    footprint = np.vstack((xz, ring))
    if layout.allowed is not None and not np.all(layout.allowed(footprint)):
        return False
    heights = np.asarray(layout.ground(footprint[:, 0], footprint[:, 1]), float)
    return bool(np.ptp(heights) < max(1.2, radius * layout.relief))


def _scatter(rng, piece, template, count, inner, outer, **kwargs):
    for _ in range(count):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(inner, outer)
        piece.elements.append(Element(template, int(rng.integers(2**31)), (np.cos(a) * r, np.sin(a) * r),
                                      float(rng.uniform(0, 2 * np.pi)), **kwargs))


def _region_species(layout, xz):
    n = value_noise(xz[0], xz[1], 140, 4049)
    return layout.kit.species[int(n * len(layout.kit.species) * .999)]


def _build_piece(layout, identity, kind, xz, yaw):
    """Compose a piece from templates; a stable function of its identity."""
    rng = _rng(layout.identity, identity, kind)
    seed = lambda: int(rng.integers(2**31))
    radius = dict(ruin_wall=5.2, ruin_stair=4.8, column_pair=4.0, cairn=4.2, outcrop=4.4,
                  boulders=3.2, grove=6.5, thicket=3.4, torii_gate=3.6, stone_lantern=1.1,
                  frost_crag=4.0, frost_ruin=3.8, karst_crag=4.0, desert_obelisk=2.8,
                  town_fountain=3.6, street_lamp=1.0,
                  hylian_ruin=4.4, ancient_monolith=2.4, wood_signpost=1.2, supply_camp=2.2,
                  reeds_cluster=2.2, sandstone_mesa=3.8, basalt_crag=3.8)[kind]
    piece = Piece(identity, kind, np.asarray(xz, float), float(yaw), radius)
    species = _region_species(layout, xz)
    if kind in ("torii_gate", "stone_lantern", "town_fountain", "street_lamp", "wood_signpost", "supply_camp"):
        piece.elements.append(Element(("structure", kind), seed(), (0, 0), 0.0, sink=.08))
    elif kind == "reeds_cluster":
        piece.elements.append(Element(("structure", kind), seed(), (0, 0), 0.0, sink=.06))
        _scatter(rng, piece, ("tuft", False), int(rng.integers(4, 8)), 0.3, radius * 1.1)
    elif kind in ("frost_crag", "frost_ruin", "desert_obelisk", "ancient_monolith", "sandstone_mesa", "basalt_crag"):
        piece.elements.append(Element(("structure", kind), seed(), (0, 0), 0.0, sink=.16))
        if kind in ("ancient_monolith", "sandstone_mesa", "basalt_crag"):
            _scatter(rng, piece, ("tuft", True), int(rng.integers(3, 6)), radius * .55, radius * 1.15)
    elif kind == "hylian_ruin":
        piece.elements.append(Element(("structure", kind), seed(), (0, 0), 0.0, sink=.18))
        _scatter(rng, piece, ("bush",), int(rng.integers(1, 3)), radius * .55, radius * .95, scale=float(rng.uniform(.85, 1.25)))
        _scatter(rng, piece, ("tuft", True), int(rng.integers(5, 9)), radius * .45, radius * 1.15)
        if rng.random() < .60:
            a = rng.uniform(0, 2 * np.pi)
            piece.elements.append(Element(("tree", species), seed(), (np.cos(a) * radius * .92, np.sin(a) * radius * .92),
                                          float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(.85, 1.15))))
    elif kind == "karst_crag":
        piece.elements.append(Element(("structure", kind), seed(), (0, 0), 0.0, sink=.18))
        _scatter(rng, piece, ("bush",), int(rng.integers(1, 3)), radius * .55, radius * .95, scale=float(rng.uniform(.85, 1.3)))
        _scatter(rng, piece, ("tuft", True), int(rng.integers(3, 7)), radius * .45, radius * 1.15)
        if rng.random() < .6:
            a = rng.uniform(0, 2 * np.pi)
            piece.elements.append(Element(("tree", species), seed(), (np.cos(a) * radius * .9, np.sin(a) * radius * .9),
                                          float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(.85, 1.15))))
    elif kind in ("ruin_wall", "ruin_stair", "column_pair", "cairn", "outcrop", "boulders"):
        piece.elements.append(Element(("structure", kind), seed(), (0, 0), 0.0, sink=.18))
        _scatter(rng, piece, ("bush",), int(rng.integers(1, 4)), radius * .45, radius * .9, scale=float(rng.uniform(.8, 1.3)))
        _scatter(rng, piece, ("tuft", False), int(rng.integers(8, 15)), radius * .4, radius * 1.1)
        _scatter(rng, piece, ("tuft", True), int(rng.integers(2, 6)), radius * .5, radius * 1.15)
        if kind in ("outcrop", "ruin_wall") and rng.random() < .55:
            a = rng.uniform(0, 2 * np.pi)
            piece.elements.append(Element(("tree", species), seed(), (np.cos(a) * radius * .85, np.sin(a) * radius * .85),
                                          float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(.85, 1.15))))
    elif kind == "grove":
        trees = int(rng.integers(2, 5))
        for k in range(trees):
            a = k * 2 * np.pi / trees + rng.uniform(-.5, .5)
            r = rng.uniform(1.0, 4.2) if trees > 1 else 0
            piece.elements.append(Element(("tree", species), seed(), (np.cos(a) * r, np.sin(a) * r),
                                          float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(.8, 1.2))))
        piece.elements.append(Element(("structure", "boulders"), seed(), tuple(rng.uniform(-2, 2, 2)), float(rng.uniform(0, 6.3)), .6, .1))
        _scatter(rng, piece, ("bush",), int(rng.integers(2, 5)), 1.5, radius, scale=float(rng.uniform(.8, 1.3)))
        _scatter(rng, piece, ("tuft", False), int(rng.integers(10, 18)), .8, radius * 1.1)
        _scatter(rng, piece, ("tuft", True), int(rng.integers(2, 6)), 2, radius * 1.1)
    elif kind == "thicket":
        _scatter(rng, piece, ("bush",), int(rng.integers(3, 7)), 0, radius * .8, scale=float(rng.uniform(.9, 1.5)))
        piece.elements.append(Element(("structure", "boulders"), seed(), (0, 0), float(rng.uniform(0, 6.3)), .55, .1))
        _scatter(rng, piece, ("tuft", True), int(rng.integers(4, 9)), .5, radius * 1.1)
    return piece


# Role cues: each task kind gets a recognisable surrounding location.
SITE_VIGNETTES = {
    "relay": ("ruin_wall", "ruin_wall", "outcrop"),
    "lesson": ("grove", "thicket"), "exchange": ("grove", "boulders"),
    "sentinel": ("column_pair", "ruin_wall"), "fight": ("column_pair", "boulders"),
    "crossing": ("outcrop", "outcrop"), "survey": ("cairn", "thicket"),
    "collect": ("boulders", "thicket"), "dive": ("outcrop", "thicket"),
    "lift": ("ruin_stair", "grove"), "waypoint": ("cairn",), "workshop": ("ruin_wall", "grove"),
}


def plan_pieces(layout, ambient_spacing=26.0, ambient_density=.42):
    """Place vignettes around sites, then clustered ambient features."""
    placed = []
    for identity, xz, role in layout.sites:
        xz = np.asarray(xz, float)
        rng = _rng(layout.identity, "site", identity)
        phase = rng.uniform(0, 2 * np.pi)
        for n, kind in enumerate(SITE_VIGNETTES.get(role, ("outcrop",))):
            probe = _build_piece(layout, f"{identity}:{n}", kind, xz, 0.0)
            for distance in (11, 13.5, 16, 19, 23, 28):
                done = False
                for k in range(16):
                    a = phase + n * 2.1 + k * np.pi / 8
                    p = xz + distance * np.array((np.cos(a), np.sin(a)))
                    if _clear(layout, p, probe.radius, placed):
                        toward = xz - p  # local +Z faces the task site
                        yaw = float(np.arctan2(toward[0], toward[1]))
                        placed.append(_build_piece(layout, f"{identity}:{n}", kind, p, yaw))
                        done = True
                        break
                if done:
                    break
    xmin, xmax, zmin, zmax = layout.region
    for gx in np.arange(xmin, xmax, ambient_spacing):
        for gz in np.arange(zmin, zmax, ambient_spacing):
            cell = (int(round(gx / ambient_spacing)), int(round(gz / ambient_spacing)))
            jitter = np.array((_hash(cell[0], cell[1], 77), _hash(cell[0], cell[1], 78))) - .5
            p = np.array((gx, gz)) + ambient_spacing * (.5 + .8 * jitter)
            clump = fbm(p[0], p[1], 90, 3, salt=611)
            if clump < 1 - ambient_density:
                continue
            choice = value_noise(p[0], p[1], 37, 919)
            kind = "grove" if choice < .42 else "outcrop" if choice < .62 else "thicket" if choice < .84 else "boulders"
            if value_noise(p[0], p[1], 53, 123) > .9:
                kind = "ruin_wall"
            probe = _build_piece(layout, f"ambient:{cell}", kind, p, 0.0)
            if _clear(layout, p, probe.radius, placed):
                yaw = float(_hash(cell[0], cell[1], 79) * 2 * np.pi)
                placed.append(_build_piece(layout, f"ambient:{cell}", kind, p, yaw))
    layout.pieces = placed
    return placed


# ---------------------------------------------------------------------------
# Ground detail texture
# ---------------------------------------------------------------------------

def paint_ground(layout, resolution=2048, margin=24.0):
    """RGBA uint8: path wear, soil, paving, exposed rock over the dressed region."""
    xmin, xmax, zmin, zmax = layout.region
    x0, z0 = xmin - margin, zmin - margin
    size = max(xmax - xmin, zmax - zmin) + 2 * margin
    axis = x0 + (np.arange(resolution) + .5) * size / resolution
    zaxis = z0 + (np.arange(resolution) + .5) * size / resolution
    x, z = np.meshgrid(axis, zaxis)  # rows follow +Z
    path = np.zeros(x.shape, np.float32)
    soil = np.zeros(x.shape, np.float32)
    paving = np.zeros(x.shape, np.float32)
    rock = np.zeros(x.shape, np.float32)
    wobble = (value_noise(x, z, 9, 301) - .5) * 1.6 + (value_noise(x, z, 2.2, 302) - .5) * .5
    edge_noise = (value_noise(x, z, 3.0, 305) - .5) * 2.2
    intact_all = _smooth(.3, .42, value_noise(x, z, 1.9, 306)).astype(np.float32)
    jag_all = (value_noise(x, z, 2.5, 307) - .5) * 2.4
    pixel = size / resolution

    def window(center, reach):
        c0 = max(0, int((center[0] - reach - x0) / pixel)); c1 = min(resolution, int((center[0] + reach - x0) / pixel) + 1)
        r0 = max(0, int((center[1] - reach - z0) / pixel)); r1 = min(resolution, int((center[1] + reach - z0) / pixel) + 1)
        return np.s_[r0:r1, c0:c1]
    for line in layout.paths:
        halfwidth = None
        if isinstance(line, dict):
            halfwidth = np.asarray(line["halfwidth"], float)
            line = line["points"]
        line = np.asarray(line, float)
        segs = np.stack((line[:-1], line[1:]), 1)
        segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > 1e-6]
        if not len(segs):
            continue
        lo, hi = segs.reshape(-1, 2).min(0) - 6, segs.reshape(-1, 2).max(0) + 6
        cols = np.flatnonzero((axis > lo[0]) & (axis < hi[0]))
        rows = np.flatnonzero((zaxis > lo[1]) & (zaxis < hi[1]))
        if not len(cols) or not len(rows):
            continue
        sub = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        pts = np.stack((x[sub].ravel(), z[sub].ravel()), 1)
        d = _segment_distance(pts, segs).reshape(x[sub].shape) + wobble[sub]
        width = .8 + .3 * value_noise(x[sub], z[sub], 23, 303)
        if halfwidth is not None:
            # Road: worn centre tracks inside the gravel width, softer verges.
            nearest = np.argmin(((pts[:, None, :] - line[None, ::4, :]) ** 2).sum(-1), axis=1)
            width = (halfwidth[::4][nearest].reshape(x[sub].shape) - .25) * (.9 + .2 * value_noise(x[sub], z[sub], 7, 309))
        wear = _smooth(width + .45, width - .25, d) * (.72 + .28 * value_noise(x[sub], z[sub], 1.3, 304))
        path[sub] = np.maximum(path[sub], wear)
        soil[sub] = np.maximum(soil[sub], .4 * _smooth(width + 1.4, width + .2, d))
    for xz, half, yaw, shape in layout.courts:
        w = window(xz, half * 1.5 + 4)
        c, s = np.cos(yaw), np.sin(yaw)
        lx = (x[w] - xz[0]) * c - (z[w] - xz[1]) * s
        lz = (x[w] - xz[0]) * s + (z[w] - xz[1]) * c
        if shape == "square":
            d = np.maximum(np.abs(lx), np.abs(lz)) - half
        else:
            d = np.hypot(lx, lz) - half
        edge = d + edge_noise[w]
        intact = intact_all[w]
        paving[w] = np.maximum(paving[w], _smooth(.6, -.4, edge) * intact)
        soil[w] = np.maximum(soil[w], .5 * _smooth(1.2, -.2, edge) * (1 - intact))
    for piece in layout.pieces:
        w = window(piece.xz, piece.radius * 1.3 + 3)
        d = np.hypot(x[w] - piece.xz[0], z[w] - piece.xz[1]) + jag_all[w]
        if piece.kind in ("outcrop", "boulders", "cairn"):
            rock[w] = np.maximum(rock[w], .85 * _smooth(piece.radius * .75, piece.radius * .35, d))
        soil[w] = np.maximum(soil[w], .62 * _smooth(piece.radius * 1.05, piece.radius * .4, d))
    # Restrained dry patches and rock exposures across open ground.
    rock = np.maximum(rock, .7 * _smooth(.83, .9, fbm(x, z, 60, 3, salt=308)))
    channels = np.stack((path, soil, paving, rock), axis=-1)
    image = np.clip(np.round(channels * 255), 0, 255).astype(np.uint8)
    layout.mask = dict(origin=[float(x0), float(z0)], size=float(size), resolution=resolution,
                       channels=["path", "soil", "paving", "rock"], pixel_metres=float(pixel))
    return image


# ---------------------------------------------------------------------------
# Horizon ridges (outside the walkable world)
# ---------------------------------------------------------------------------

def horizon_ridges(batch, *, center, half_extent, inner_gap, depth, floor, peak, identity,
                   gaps=True, snow=None, angular=720, radial=40, shoreline=None):
    """A ring of ridged terrain hugging a square world from outside.

    ``half_extent`` is the half-size of the walkable square; the ring starts
    ``inner_gap`` metres beyond it. Ridges are never collision geometry.
    """
    salt = appearance_seed(("ridge", identity)) % 50000
    theta = np.linspace(0, 2 * np.pi, angular, endpoint=False)
    # A superellipse follows the square world without sharp corners.
    c, s = np.cos(theta), np.sin(theta)
    p = 32.0  # nearly square: the ring clears the world's corners too
    scale = half_extent / (np.abs(c) ** p + np.abs(s) ** p) ** (1 / p)
    t = np.linspace(0, 1, radial)
    r = scale[None, :] + inner_gap + (t[:, None] ** 1.3) * depth
    x = center[0] + r * c[None, :]
    z = center[1] + r * s[None, :]
    rise = _smooth(0, .35, t)[:, None] * (1 - .25 * _smooth(.7, 1, t)[:, None])
    shape = fbm(x, z, depth * .55, 5, salt=salt, ridged=True)
    massif = fbm(x, z, depth * 1.6, 2, salt=salt + 1)
    opening = _smooth(.28, .55, value_noise(np.cos(theta) * 4, np.sin(theta) * 4, 2.2, salt + 2))[None, :] if gaps else 1
    height = floor + (peak - floor) * rise * (.25 + .75 * shape) * (.45 + .75 * massif) * opening
    if shoreline is not None:
        height[0] = np.minimum(height[0], shoreline)
    points = np.stack((x, height, z), -1)
    # Close the loop around the ring.
    points = np.concatenate((points, points[:, :1]), axis=1)
    a, b, cc, d = points[:-1, :-1], points[:-1, 1:], points[1:, 1:], points[1:, :-1]
    triangles = np.stack((np.stack((a, cc, b), -2), np.stack((a, d, cc), -2)), -3).reshape(-1, 3, 3)
    # Smooth vertex normals from accumulated face normals.
    rows, cols = points.shape[:2]
    face = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    face *= np.where(face[:, 1:2] < 0, -1, 1)
    index = np.arange(rows * cols).reshape(rows, cols)
    ia, ib, ic, idd = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    corners = np.stack((np.stack((ia, ic, ib), -1), np.stack((ia, idd, ic), -1)), -2).reshape(-1, 3)
    accumulated = np.zeros((rows * cols, 3))
    for k in range(3):
        np.add.at(accumulated, corners[:, k], face)
    # Seam vertices share the first column's normal.
    accumulated = accumulated.reshape(rows, cols, 3)
    accumulated[:, 0] += accumulated[:, -1]
    accumulated[:, -1] = accumulated[:, 0]
    accumulated = accumulated.reshape(-1, 3)
    vertex_normals = accumulated / np.maximum(np.linalg.norm(accumulated, axis=1, keepdims=True), 1e-9)
    normals = vertex_normals[corners]
    # Fix winding to face upward/outward along the averaged normal.
    flip = (np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) * normals.mean(1)).sum(1) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    normals[flip] = normals[flip][:, [0, 2, 1]]
    centre = triangles.mean(axis=1)
    slope = np.arccos(np.clip(normals.mean(1)[:, 1], -1, 1))
    grass = np.array((.25, .35, .15)) * (.85 + .3 * value_noise(centre[:, 0], centre[:, 2], 70, salt + 3))[:, None]
    forest = np.array((.15, .25, .13))
    rock_color = np.array((.44, .42, .39)) * (.9 + .2 * value_noise(centre[:, 0], centre[:, 2], 25, salt + 4))[:, None]
    woods = _smooth(.45, .62, fbm(centre[:, 0], centre[:, 2], 90, 3, salt=salt + 5))[:, None]
    color = grass * (1 - woods) + forest * woods
    steep = _smooth(np.radians(26), np.radians(42), slope)[:, None]
    color = color * (1 - steep) + rock_color * steep
    if shoreline is not None:
        beach = _smooth(shoreline + 3.5, shoreline + .5, centre[:, 1])[:, None]
        color = color * (1 - beach) + np.array((.62, .56, .42)) * beach
    if snow is not None:
        cover = (_smooth(snow - 12, snow + 8, centre[:, 1]) * (1 - _smooth(np.radians(40), np.radians(55), slope)))[:, None]
        color = color * (1 - cover) + np.array((.90, .92, .95)) * cover
    batch.add(triangles.astype(np.float32), np.clip(color, 0, 1).astype(np.float32),
              vertex_normals=normals.astype(np.float32), material=TERRAIN)
    return len(triangles)


# ---------------------------------------------------------------------------
# Emitting pieces into a mesh batch
# ---------------------------------------------------------------------------

def _rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)))


def _template(layout, element, detail):
    kind = element.template[0]
    if kind == "structure":
        return structure_template(element.template[1], element.seed)
    if kind == "tree":
        return layout.kit.tree(element.template[1], element.seed, detail)
    if kind == "bush":
        return _prop_template("bush", element.seed, detail)
    if kind == "tuft":
        return tuft_template(element.seed % 24, bool(element.template[1]))
    raise ValueError(kind)


def element_world(piece, element):
    c, s = np.cos(piece.yaw), np.sin(piece.yaw)
    ox, oz = element.offset
    return piece.xz + np.array((c * ox + s * oz, -s * ox + c * oz))


OBJ_PIECE, OBJ_FADED = 11, 12


def emit_pieces(layout, batch, eye, forward, *, max_distance=340.0, near_detail=90.0,
                tufts_within=60.0, occludes=None):
    """Add visible pieces. Those for which ``occludes(piece)`` is true get the
    faded-occluder object id so the presentation can fade them for the camera."""
    eye = np.asarray(eye, float)
    horizontal = np.asarray(forward, float)[[0, 2]]
    horizontal /= max(np.linalg.norm(horizontal), 1e-6)
    stats = dict(pieces=0, elements=0)
    for piece in layout.pieces:
        delta = piece.xz - eye[[0, 2]]
        distance = float(np.linalg.norm(delta))
        if distance > max_distance + piece.radius:
            continue
        if distance > 45 and delta @ horizontal < -.25 * distance:
            continue
        stats["pieces"] += 1
        for element in piece.elements:
            if element.template[0] == "tuft" and distance > tufts_within:
                continue
            xz = element_world(piece, element)
            detail = int(np.linalg.norm(xz - eye[[0, 2]]) < near_detail)
            vertices, colors, normals, materials, emission = _template(layout, element, detail)
            if element.template[0] == "structure":
                # Sit on the lowest ground under the footprint so nothing floats.
                extent = max(np.ptp(vertices[..., 0]), np.ptp(vertices[..., 2])) * .4 * element.scale
                ring = xz + extent * np.stack((np.cos(np.arange(6) * 1.05), np.sin(np.arange(6) * 1.05)), 1)
                y = float(np.min(layout.ground(np.r_[xz[0], ring[:, 0]], np.r_[xz[1], ring[:, 1]])))
            else:
                y = float(layout.ground(np.array([xz[0]]), np.array([xz[1]]))[0])
            yaw = piece.yaw + element.yaw
            rotation = _rotation(yaw)
            position = np.array((xz[0], y - element.sink, xz[1]))
            obj_id = OBJ_PIECE
            if occludes is not None and element.template[0] in ("structure", "tree"):
                extent = np.ptp(vertices[..., [0, 2]].reshape(-1, 2), axis=0).max() * .45 * element.scale
                top = float(vertices[..., 1].max()) * element.scale
                if occludes(xz, y, top, extent):
                    obj_id = OBJ_FADED
            batch.add(vertices @ rotation * element.scale + position, colors, obj_id=obj_id,
                      vertex_normals=normals @ rotation, material=materials)
            batch.emissive[-1] = np.asarray(emission).copy()
            stats["elements"] += 1
    return stats


def mask_at(layout, x, z):
    """Sample the painted ground-detail channels at world XZ (nearest pixel)."""
    image = getattr(layout, "mask_image", None)
    if image is None or layout.mask is None:
        return np.zeros(np.shape(x) + (4,), np.float32)
    origin, size, res = layout.mask["origin"], layout.mask["size"], layout.mask["resolution"]
    col = np.clip(((np.asarray(x) - origin[0]) / size * res).astype(int), 0, res - 1)
    row = np.clip(((np.asarray(z) - origin[1]) / size * res).astype(int), 0, res - 1)
    return image[row, col].astype(np.float32) / 255


def meadow_tufts(layout, batch, eye, *, radius=42.0, spacing=1.35, salt=0):
    """World-anchored grass and flower patches near the camera.

    Density follows a clumping field and is suppressed on paths and paving,
    so open ground reads as meadow patches rather than an even scatter.
    """
    cx, cz = np.floor(np.asarray(eye)[[0, 2]] / spacing).astype(int)
    span = int(radius / spacing)
    ix, iz = np.meshgrid(np.arange(cx - span, cx + span + 1), np.arange(cz - span, cz + span + 1))
    ix, iz = ix.ravel(), iz.ravel()
    x = (ix + _hash(ix, iz, 501 + salt)) * spacing
    z = (iz + _hash(ix, iz, 502 + salt)) * spacing
    near = np.hypot(x - eye[0], z - eye[2]) < radius
    clump = fbm(x, z, 11, 2, salt=503 + salt)
    keep = near & (clump > .64) & (_hash(ix, iz, 504 + salt) < (clump - .64) * 5.5)
    if layout.allowed is not None and keep.any():
        keep[keep] = layout.allowed(np.stack((x[keep], z[keep]), 1))
    if keep.any():
        m = mask_at(layout, x[keep], z[keep])
        keep[keep] = (m[:, 0] < .25) & (m[:, 2] < .2)
    x, z, ix, iz = x[keep], z[keep], ix[keep], iz[keep]
    if not len(x):
        return 0
    y = np.asarray(layout.ground(x, z), float)
    flowers = value_noise(x, z, 17, 505 + salt) > .72
    for k in range(len(x)):
        variant = int(_hash(ix[k], iz[k], 506 + salt) * 24) % 24
        vertices, colors, normals, materials, emission = tuft_template(variant, bool(flowers[k]))
        yaw = float(_hash(ix[k], iz[k], 507 + salt) * 2 * np.pi)
        scale = .8 + .5 * float(_hash(ix[k], iz[k], 508 + salt))
        rotation = _rotation(yaw)
        batch.add(vertices @ rotation * scale + (x[k], y[k] - .02, z[k]), colors, obj_id=OBJ_PIECE,
                  vertex_normals=normals @ rotation, material=materials)
        batch.emissive[-1] = np.asarray(emission).copy()
    return len(x)


# ---------------------------------------------------------------------------
# Environment adapters
# ---------------------------------------------------------------------------

_CACHE: dict = {}


def _cached(key, build):
    if key not in _CACHE:
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[key] = build()
    return _CACHE[key]


def _with_mask(layout):
    layout.mask_image = paint_ground(layout)
    return layout


def voxel_layout(native, *, identity, sites, routes, region, allowed, paths=(), courts=()):
    """Layout for a voxel world (Wildlands/Skylands) from its top-surface heights."""
    world = native.world

    def ground(x, z):
        x = np.clip(np.floor(np.asarray(x)).astype(int), 0, world.size_x - 1)
        z = np.clip(np.floor(np.asarray(z)).astype(int), 0, world.size_z - 1)
        return world.height[x, z].astype(float) + 1.0

    points = np.array([np.asarray(xz, float) for _, xz, _ in sites]).reshape(-1, 2)
    layout = Layout(identity=identity, kit=VOXEL_KIT, ground=ground, region=region,
                    routes=np.asarray(routes, float).reshape(-1, 2, 2), points=points, obstacles=[],
                    sites=list(sites), paths=list(paths), courts=list(courts), allowed=allowed,
                    route_margin=2.5, point_margin=9.0)
    return layout


def layout_summary(layout):
    counts = {}
    for piece in layout.pieces:
        counts[piece.kind] = counts.get(piece.kind, 0) + 1
    summary = dict(version=LAYOUT_VERSION, kit=layout.kit.name, pieces=len(layout.pieces), kinds=counts,
                   route_margin=layout.route_margin, point_margin=layout.point_margin,
                   collision=False, observation=False)
    if layout.landmark is not None:
        summary["landmark"] = layout.landmark.summary()
    return summary


def min_clearance(layout, positions):
    """Smallest XZ distance from any trajectory position to any set-piece footprint."""
    positions = np.asarray(positions, float).reshape(-1, 2)
    best = np.inf
    footprints = [(piece.xz, piece.radius) for piece in layout.pieces]
    if layout.landmark is not None:
        footprints += [(d[:2], d[2]) for d in layout.landmark.discs()]
    for xz, radius in footprints:
        d = np.linalg.norm(positions - xz, axis=1) - radius
        best = min(best, float(d.min()))
    return best


def voxel_allowed(world, forbid, *, sea_level, min_clear=3):
    """Natural, dry, open ground outside ``forbid`` (a boolean XZ mask)."""
    from ..core import blocks as B
    natural = np.zeros(256, bool)
    natural[[B.GRASS, B.DIRT, B.MOSS_STONE, B.STONE, B.SAND, B.GRAVEL]
            if hasattr(B, "GRAVEL") else [B.GRASS, B.DIRT, B.MOSS_STONE, B.STONE, B.SAND]] = True
    canopy = np.isin(world.vox, (B.LOG, B.LEAVES))

    def allowed(xz):
        x = np.clip(np.floor(xz[:, 0]).astype(int), 0, world.size_x - 1)
        z = np.clip(np.floor(xz[:, 1]).astype(int), 0, world.size_z - 1)
        y = world.height[x, z].astype(int)
        top = world.vox[x, np.clip(y, 0, world.size_y - 1), z]
        ok = (~forbid[x, z]) & natural[top] & (y >= sea_level + 1) & (world.water_height[x, z] < y)
        above = np.clip(y[:, None] + np.arange(1, min_clear + 1)[None, :], 0, world.size_y - 1)
        ok &= ~canopy[x[:, None], above, z[:, None]].any(axis=1)
        return ok
    allowed.forbid = forbid
    return allowed


def wildlands_reference_layout(native):
    """Set pieces on the natural ground around the Wildlands reference course."""
    from scipy import ndimage
    from ..env import wildlands_reference as W
    from ..world import mainland
    world = native.world
    # One world for every task and run: keyed to the facility map and WORLD_SEED.
    surface, _, _ = W.course_ground(world.vox.shape[::2], set(W.FACILITIES), W.WORLD_SEED)
    river = W.RIVER.mask(world.vox.shape[::2])
    # Keep pieces off the course, its banks and the river valley.
    forbid = ndimage.binary_dilation(surface, iterations=5) | ndimage.binary_dilation(river, iterations=4)
    # ... and off natural ground level with the course and joined to it, where a
    # rider can leave the road.
    from ..world.organic import top_solid
    level = top_solid(world) == int(W.Y) - 1
    joined, _ = ndimage.label(surface | level)
    flat = np.isin(joined, np.unique(joined[surface])) & (joined > 0)
    forbid |= ndimage.binary_dilation(flat, iterations=5)
    roads = world.meta.get("course_roads", [])
    segments = [np.stack((np.asarray(r["points"])[:-1], np.asarray(r["points"])[1:]), 1) for r in roads]
    segments = np.concatenate(segments) if segments else np.zeros((0, 2, 2))
    # Worn wheel tracks and verges painted along each curved road.
    paths = [dict(points=r["points"], halfwidth=r["halfwidth"]) for r in roads]
    roles = {"court": "survey", "balance": "lift", "thermal": "crossing", "depot": "exchange",
             "flow": "workshop", "kitchen": "lesson", "deck": "relay"}
    sites = [(f"{x},{z}", (x + 1.5, z), roles[kinds[0]]) for (x, z), kinds in sorted(W.FACILITIES.items())]
    layout = voxel_layout(native, identity=("wildlands-reference-botw-v2", W.WORLD_SEED, LAYOUT_VERSION),
                          sites=sites, routes=np.asarray(segments, float), paths=paths,
                          region=(4, world.size_x - 4, 4, world.size_z - 4),
                          allowed=voxel_allowed(world, forbid, sea_level=world.sea_level))
    layout.kit = WILDLANDS_KIT
    layout.point_margin = 12.0
    layout.footprint, layout.relief = .45, 1.2
    plan_pieces(layout, ambient_spacing=11.0, ambient_density=.70)
    # Upgrade ambient pieces and add regional BotW landmarks (Hylian ruins,
    # ancient monoliths, sandstone mesas, basalt crags, frost ruins, river reeds).
    reg_map = mainland.regions((world.size_x, world.size_z))
    placed = list(layout.pieces)
    for idx, piece in enumerate(placed):
        ix = int(np.clip(piece.xz[0], 0, world.size_x - 1))
        iz = int(np.clip(piece.xz[1], 0, world.size_z - 1))
        reg = mainland.REGIONS[int(reg_map[ix, iz])]
        rng = _rng(layout.identity, "regional", piece.identity)
        new_kind = None
        if reg == "frostcrown" and piece.kind in ("outcrop", "boulders", "ruin_wall"):
            new_kind = "frost_ruin" if piece.kind == "ruin_wall" else "frost_crag"
        elif reg == "shelf" and piece.kind in ("outcrop", "boulders", "thicket"):
            new_kind = "sandstone_mesa"
        elif reg == "greywall" and piece.kind in ("outcrop", "boulders"):
            new_kind = "basalt_crag"
        elif reg == "reedmere" and piece.kind in ("thicket", "boulders"):
            new_kind = "reeds_cluster"
        elif piece.kind == "ruin_wall" and rng.random() < 0.72:
            new_kind = "hylian_ruin"
        elif piece.kind == "cairn" and rng.random() < 0.65:
            new_kind = "ancient_monolith"
        elif piece.kind == "column_pair" and rng.random() < 0.60:
            new_kind = "hylian_ruin"
        if new_kind is not None:
            cand = _build_piece(layout, piece.identity, new_kind, piece.xz, piece.yaw)
            if cand.radius <= piece.radius + 0.1:
                # Re-tune grove/ruin tree species for regional character.
                placed[idx] = cand
        # Retune tree species inside groves/ruins to match each mainland region.
        p_cur = placed[idx]
        if reg == "frostcrown":
            for el in p_cur.elements:
                if el.template[0] == "tree":
                    el.template = ("tree", "frost_pine")
        elif reg == "shelf":
            for el in p_cur.elements:
                if el.template[0] == "tree":
                    el.template = ("tree", "acacia")
        elif reg == "reedmere":
            for el in p_cur.elements:
                if el.template[0] == "tree":
                    el.template = ("tree", "willow")
    # Scatter compact regional accents (ancient monoliths, signposts, supply camps)
    # strictly in already-cleared spaces so recorded traces retain full clearance.
    rng_extra = _rng(layout.identity, "botw-accents")
    for s_idx, (sid, sxz, srole) in enumerate(sites):
        accent_kind = ("supply_camp" if srole in ("exchange", "lesson")
                       else "ancient_monolith" if srole in ("crossing", "relay")
                       else "wood_signpost")
        probe = _build_piece(layout, f"accent:{sid}", accent_kind, sxz, 0.0)
        for dist in (12.5, 15.0, 18.0):
            done = False
            base_a = float(rng_extra.uniform(0, 2 * np.pi))
            for k in range(12):
                a = base_a + k * (np.pi / 6.0)
                pt = np.asarray(sxz, float) + dist * np.array((np.cos(a), np.sin(a)))
                if _clear(layout, pt, probe.radius, placed):
                    toward = np.asarray(sxz, float) - pt
                    placed.append(_build_piece(layout, f"accent:{sid}", accent_kind, pt,
                                               float(np.arctan2(toward[0], toward[1]))))
                    done = True
                    break
            if done:
                break
    layout.pieces = placed
    layout.mask_image = paint_ground(layout, resolution=1024, margin=8)
    return layout


def wildlands_hidden_voxels(native):
    """Voxel boxes the presentation redraws itself: the courtyard gate shafts
    and horizontal brick lintels.

    They stay solid in the simulation. The Cycles export leaves them out of the
    voxel mesh and :func:`wildlands_course_trim` draws differentiated BotW-style
    timber stables, ancient shrines, aqueduct arches, workshops, and weathered
    Hylian ruins inside the same footprint."""
    from ..env import wildlands_reference as W
    boxes = [((x + dx, 29, z + 6), (x + dx + 1, 33, z + 7)) for x, z in W.PADS for dx in (-5, 5)]
    boxes += [((x - 5, 34, z + 6), (x + 6, 34, z + 7)) for x, z in W.PADS]
    return boxes


#: Courtyard gate style for each facility kind (first match wins), so each site
#: has an unmistakable BotW landmark silhouette instead of 20 identical gates.
GATE_STYLES = (("thermal", "shrine"), ("balance", "workshop"), ("flow", "aqueduct"),
               ("kitchen", "pavilion"), ("depot", "ruin"), ("court", "ruin"))


def gate_style(kinds, site=None):
    if site == (24, 24):
        return "stable"
    return next((style for kind, style in GATE_STYLES if kind in kinds), "ruin")


def _wildlands_region_stone(x, z):
    """Regional stone tint matching the shared mainland plan."""
    from ..world import mainland
    reg = mainland.REGIONS[int(mainland.regions((160, 160))[int(np.clip(x, 0, 159)), int(np.clip(z, 0, 159))])]
    return dict(
        shelf=(.66, .54, .37),
        greywall=(.32, .33, .36),
        frostcrown=(.62, .65, .70),
        reedmere=(.45, .48, .41),
        westwood=(.49, .48, .42),
        heartland=(.55, .52, .45),
        downs=(.53, .50, .44),
    ).get(reg, (.53, .50, .44)), reg


def _pitched_roof(batch, rng, cx, y0, cz, length, depth, ridge_h, *, along_x=True,
                  wood=(.34, .23, .14), shingle=(.28, .31, .35), snow=False, gable_finial=False):
    """A timber-framed pitched gabled roof with layered slate/cedar shingles."""
    from .fixtures import rounded_box
    dark = np.asarray(wood) * .68
    half_span = (depth if along_x else length) * .5
    run = length if along_x else depth
    # Exposed ridge beam & wall plates
    batch.current_material = BARK
    if along_x:
        rounded_box(batch, (cx, y0 + ridge_h, cz), (run + .55, .22, .22), dark, radius=.04)
        for s in (-1, 1):
            rounded_box(batch, (cx, y0 + .08, cz + s * (half_span - .15)), (run + .35, .18, .20), dark, radius=.04)
    else:
        rounded_box(batch, (cx, y0 + ridge_h, cz), (.22, .22, run + .55), dark, radius=.04)
        for s in (-1, 1):
            rounded_box(batch, (cx + s * (half_span - .15), y0 + .08, cz), (.20, .18, run + .35), dark, radius=.04)
    # Rafter pairs along the length
    n_rafters = max(3, int(round(run / 1.55)) + 1)
    for k in range(n_rafters):
        u = -run * .48 + run * .96 * (k / max(n_rafters - 1, 1))
        for s in (-1, 1):
            if along_x:
                a = (cx + u, y0 + ridge_h, cz)
                b = (cx + u, y0 - .14, cz + s * (half_span + .35))
            else:
                a = (cx, y0 + ridge_h, cz + u)
                b = (cx + s * (half_span + .35), y0 - .14, cz + u)
            batch.tube(a, b, .075, _stone(rng, wood, .07), sides=6)
    # Overlapping shingle courses up both roof slopes
    rows = max(3, int(round(half_span / .42)))
    slope_len = np.hypot(half_span + .38, ridge_h + .14)
    pitch_y = (ridge_h + .14) / slope_len
    pitch_h = (half_span + .38) / slope_len
    for s in (-1, 1):
        for r in range(rows):
            f0 = r / rows
            f1 = (r + 1.08) / rows
            # Slight overlap from eaves up to ridge
            t0 = f0 * (half_span + .36)
            t1 = min(f1, 1.02) * (half_span + .36)
            y_lo = y0 + ridge_h - f1 * (ridge_h + .16)
            y_hi = y0 + ridge_h - f0 * (ridge_h + .16)
            # Split along run into weathered slate/shingle tiles
            n_tiles = max(4, int(round(run / 1.1)))
            step = (run + .40) / n_tiles
            for i in range(n_tiles):
                u0 = -run * .5 - .20 + i * step
                u1 = u0 + step - .025
                col = _stone(rng, (.90, .94, .99) if (snow and r < rows - 1) else shingle, .10)
                batch.current_material = STONE
                if along_x:
                    p0 = (cx + u0, y_lo + .05, cz + s * t1)
                    p1 = (cx + u1, y_lo + .05, cz + s * t1)
                    p2 = (cx + u1, y_hi + .08, cz + s * t0)
                    p3 = (cx + u0, y_hi + .08, cz + s * t0)
                else:
                    p0 = (cx + s * t1, y_lo + .05, cz + u0)
                    p1 = (cx + s * t1, y_lo + .05, cz + u1)
                    p2 = (cx + s * t0, y_hi + .08, cz + u1)
                    p3 = (cx + s * t0, y_hi + .08, cz + u0)
                batch.quad(p0, p1, p2, p3, col)
                # Underside dark soffit
                off_y = -0.05
                batch.quad((p0[0], p0[1] + off_y, p0[2]), (p3[0], p3[1] + off_y, p3[2]),
                           (p2[0], p2[1] + off_y, p2[2]), (p1[0], p1[1] + off_y, p1[2]), dark * .8)
    # Gable end timber triangles + optional BotW crossed stable finials
    batch.current_material = BARK
    for end in (-1, 1):
        u = end * (run * .5)
        if along_x:
            apex = (cx + u, y0 + ridge_h, cz)
            eL = (cx + u, y0 + .05, cz - half_span)
            eR = (cx + u, y0 + .05, cz + half_span)
            batch.add([[eL, eR, apex], [eR, eL, apex]], _stone(rng, wood * .85, .06))
            if gable_finial:
                for s in (-1, 1):
                    batch.tube((cx + u, y0 + ridge_h - .25, cz - s * .38),
                               (cx + u, y0 + ridge_h + .72, cz + s * .55), .07, (.74, .58, .25), sides=6)
        else:
            apex = (cx, y0 + ridge_h, cz + u)
            eL = (cx - half_span, y0 + .05, cz + u)
            eR = (cx + half_span, y0 + .05, cz + u)
            batch.add([[eL, eR, apex], [eR, eL, apex]], _stone(rng, wood * .85, .06))


def _gate_shaft(batch, rng, style, cx, cz, tone, side=1):
    """One gate support from y = 29 to the lintel at y = 34, inside the 2 m
    square voxel footprint (which the presentation leaves undrawn)."""
    from .fixtures import rounded_box
    dark = np.asarray(tone) * .78
    wood = np.array((.37, .26, .15))
    wood_dark = wood * .68
    iron = (.18, .18, .19)
    if style == "stable":
        # Hyrule Stable timber pier on a dressed stone plinth with diagonal knee brace.
        batch.current_material = STONE
        rounded_box(batch, (cx, 29.45, cz), (2.15, .90, 2.15), _stone(rng, tone, .06), radius=.06)
        rounded_box(batch, (cx, 29.96, cz), (2.30, .18, 2.30), _stone(rng, dark, .05), radius=.04)
        batch.current_material = BARK
        rounded_box(batch, (cx, 31.95, cz), (1.05, 3.90, 1.05), _stone(rng, wood, .08), radius=.06)
        for sx in (-.48, .48):
            for sz in (-.48, .48):
                batch.tube((cx + sx, 30.02, cz + sz), (cx + sx, 33.90, cz + sz), .13, _stone(rng, wood_dark, .06), sides=8)
        # Diagonal timber knee brace pointing inward toward the gateway span.
        batch.tube((cx - side * .45, 32.35, cz), (cx - side * 1.95, 33.95, cz), .15, _stone(rng, wood_dark, .06), sides=8)
        batch.current_material = METAL
        for y in (30.65, 32.20, 33.55):
            rounded_box(batch, (cx, y, cz), (1.16, .11, 1.16), iron, radius=.02)
        batch.current_material = STONE
        return
    if style == "pavilion":
        # Rustic stone base + warm four-post timber pergola pier.
        batch.current_material = STONE
        y, k = 29.0, 0
        for h in rng.uniform(.46, .62, 3):
            top = min(y + h, 30.6)
            w = 2.02 if k % 2 == 0 else 1.84
            rounded_box(batch, (cx, (y + top) / 2, cz), (w, top - y - .025, w), _stone(rng, tone, .09), radius=.05)
            y, k = top, k + 1
        rounded_box(batch, (cx, 30.68, cz), (2.16, .16, 2.16), _stone(rng, dark, .05), radius=.04)
        batch.current_material = BARK
        for sx in (-.52, .52):
            for sz in (-.52, .52):
                batch.tube((cx + sx, 30.72, cz + sz), (cx + sx, 33.95, cz + sz), .17, _stone(rng, wood, .08), end_radius=.15, sides=8)
        batch.tube((cx - side * .50, 32.50, cz), (cx - side * 1.75, 33.95, cz), .12, wood_dark, sides=7)
        batch.current_material = STONE
        return
    if style == "shrine":
        # Ancient Sheikah-inspired tapered basalt pylon with glowing filigree collar.
        slate = np.asarray(tone) * .88
        batch.current_material = STONE
        rounded_box(batch, (cx, 29.22, cz), (2.55, .44, 2.55), _stone(rng, slate * .82, .05), radius=.06)
        rounded_box(batch, (cx, 29.62, cz), (2.18, .36, 2.18), _stone(rng, slate, .05), radius=.05)
        rounded_box(batch, (cx, 31.78, cz), (1.88, 3.96, 1.88), _stone(rng, slate, .06), radius=.07, taper=.24)
        # Carved horizontal rune band with subtle Sheikah cyan glow
        batch.current_material = METAL
        batch.box((cx, 31.35, cz), (1.76, .10, 1.76), (.22, .84, .92), emissive=.85)
        batch.box((cx, 32.85, cz), (1.58, .08, 1.58), (.22, .84, .92), emissive=.75)
        batch.current_material = STONE
        rounded_box(batch, (cx, 33.76, cz), (2.25, .36, 2.25), _stone(rng, slate * 1.08, .05), radius=.06)
        return
    if style == "aqueduct":
        # Weathered Hylian limestone aqueduct pier with clustered shafts & cutwater plinth.
        batch.current_material = STONE
        rounded_box(batch, (cx, 29.24, cz), (2.60, .48, 2.60), _stone(rng, dark, .06), radius=.06)
        rounded_box(batch, (cx, 29.62, cz), (2.24, .30, 2.24), _stone(rng, tone, .05), radius=.05)
        for sx in (-.50, .50):
            for sz in (-.50, .50):
                batch.tube((cx + sx, 29.75, cz + sz), (cx + sx, 33.45, cz + sz), .38, _stone(rng, tone, .07), end_radius=.35, sides=14)
        for y in (31.05, 32.55):
            rounded_box(batch, (cx, y, cz), (1.92, .16, 1.92), _stone(rng, dark, .05), radius=.05)
        rounded_box(batch, (cx, 33.68, cz), (2.32, .38, 2.32), _stone(rng, tone, .05), radius=.06)
        return
    if style == "workshop":
        # Octagonal stone & iron-banded industrial workshop pier with timber bolster.
        batch.current_material = STONE
        rounded_box(batch, (cx, 29.22, cz), (2.55, .44, 2.55), _stone(rng, dark, .05), radius=.06)
        batch.tube((cx, 29.42, cz), (cx, 33.42, cz), .96, _stone(rng, tone, .06), end_radius=.88, sides=8)
        batch.current_material = METAL
        for y in (30.45, 31.65, 32.85):
            r = .96 - .08 * (y - 29.42) / 4.0 + .018
            batch.tube((cx, y - .07, cz), (cx, y + .07, cz), r, iron, sides=8)
        batch.current_material = BARK
        batch.tube((cx - side * .62, 32.25, cz), (cx - side * 1.90, 33.90, cz), .14, wood_dark, sides=7)
        batch.current_material = STONE
        rounded_box(batch, (cx, 33.68, cz), (2.30, .42, 2.30), _stone(rng, tone, .05), radius=.06)
        return
    # "ruin": weathered Hylian ashlar stone pier with stepped plinth & moss accents.
    batch.current_material = STONE
    rounded_box(batch, (cx, 29.22, cz), (2.48, .44, 2.48), _stone(rng, dark, .06), radius=.06)
    y, k = 29.44, 0
    while y < 33.52:
        h = min(float(rng.uniform(.52, .72)), 33.52 - y)
        w = 1.94 if k % 2 == 0 else 1.80
        c = _stone(rng, tone, .09)
        if k in (1, 4) and rng.random() < .45:
            c = c * .72 + np.array((.28, .42, .18)) * .28   # mossy weathered block
        rounded_box(batch, (cx + rng.uniform(-.03, .03), y + h * .5, cz + rng.uniform(-.02, .02)),
                    (w, h - .025, w), c, radius=.05)
        y += h
        k += 1
    rounded_box(batch, (cx, 33.76, cz), (2.34, .36, 2.34), _stone(rng, dark, .05), radius=.06)


def _gate_crown(batch, rng, style, x, z, tone, reg="heartland"):
    """Sculpted lintel & crown replacing the hidden y=34 brick voxels."""
    from .fixtures import rounded_box
    cx, cz = x + 1.0, z + 7.0
    dark = np.asarray(tone) * .80
    wood = np.array((.38, .26, .16))
    wood_dark = wood * .68
    snow = reg == "frostcrown"

    if style == "stable":
        # Heavy oak lintel truss + pitched cedar-shingle gabled roof + Hyrule pennants!
        batch.current_material = BARK
        rounded_box(batch, (cx, 34.35, cz), (12.4, .56, 1.75), _stone(rng, wood_dark, .06), radius=.06)
        rounded_box(batch, (cx, 34.82, cz), (12.8, .30, 2.15), _stone(rng, wood, .06), radius=.05)
        _pitched_roof(batch, rng, cx, 34.96, cz, 12.6, 3.0, 1.95, along_x=True,
                      wood=wood, shingle=(.50, .28, .17), snow=snow, gable_finial=True)
        # Decorative Hyrule teal-and-gold pennant flags hanging beneath the eave
        batch.current_material = CLOTH
        for k in range(5):
            px = cx - 3.6 + k * 1.8
            col = (.15, .48, .56) if k % 2 == 0 else (.82, .65, .24)
            for face_z in (cz - 1.15, cz + 1.15):
                batch.add([[(px - .36, 34.22, face_z), (px + .36, 34.22, face_z), (px, 33.32, face_z)],
                           [(px + .36, 34.22, face_z), (px - .36, 34.22, face_z), (px, 33.32, face_z)]], col)
        batch.current_material = STONE
        return

    if style == "pavilion":
        # Warm rustic timber pergola lintel with thatched/cedar pitched roof & signage!
        batch.current_material = BARK
        rounded_box(batch, (cx, 34.30, cz), (12.2, .48, 1.65), _stone(rng, wood_dark, .06), radius=.05)
        for k in range(9):
            bx = cx - 5.2 + 1.3 * k
            rounded_box(batch, (bx, 34.68, cz), (.24, .24, 2.55), _stone(rng, wood, .08), radius=.04)
        _pitched_roof(batch, rng, cx, 34.84, cz, 12.4, 2.6, 1.55, along_x=True,
                      wood=wood, shingle=(.60, .50, .30), snow=snow, gable_finial=False)
        batch.current_material = STONE
        return

    if style == "shrine":
        # Ancient Sheikah carved basalt architrave with glowing rune strip & twin fire bowls.
        # Keep z-depth <= 2.15 so it stays completely clear of the thermal loft deck at z+3..z+6!
        slate = np.asarray(tone) * .88
        batch.current_material = STONE
        rounded_box(batch, (cx, 34.36, cz), (12.2, .72, 1.92), _stone(rng, slate, .06), radius=.06)
        rounded_box(batch, (cx, 34.88, cz), (12.6, .34, 2.12), _stone(rng, slate * 1.10, .05), radius=.06)
        batch.current_material = METAL
        batch.box((cx, 34.36, cz), (11.6, .10, 1.98), (.22, .84, .92), emissive=.85)
        batch.current_material = STONE
        # Stepped ancient stone pediment + twin glowing stone brazier bowls
        for k, (w, h) in enumerate(((8.6, .34), (5.2, .36), (2.4, .40))):
            rounded_box(batch, (cx, 35.20 + .34 * k, cz), (w, h, 1.85 - .22 * k),
                        _stone(rng, slate * (.88 if k % 2 else 1.05), .05), radius=.06)
        for ex in (-5.0, 5.0):
            batch.current_material = STONE
            batch.tube((cx + ex, 35.05, cz), (cx + ex, 35.42, cz), .36, slate * .85, end_radius=.58, sides=14)
            batch.current_material = 0
            batch.ellipsoid((cx + ex, 35.54, cz), (.32, .22, .32), (1.0, .60, .18), sides=10, rings=5)
            batch.emissive[-1][:] = 1.6
        batch.current_material = STONE
        return

    if style == "aqueduct":
        # Graceful multi-voussoir limestone aqueduct arch + upper water channel cornice!
        batch.current_material = STONE
        rounded_box(batch, (cx, 34.56, cz), (12.4, .58, 1.96), _stone(rng, tone, .06), radius=.06)
        # Segmental stone arch voussoirs curving underneath the lintel between the piers
        n_v = 11
        for k in range(n_v):
            t = (k + .5) / n_v
            ang = np.pi * (1.0 - t)
            vx = cx + np.cos(ang) * 4.25
            vy = 33.48 + np.sin(ang) * 0.96
            rounded_box(batch, (vx, vy, cz), (.88, .54, 1.82), _stone(rng, dark if k % 2 else tone, .08), radius=.04)
        # Aqueduct parapet walls along top edges framing a shallow stone trough
        for sz in (-.82, .82):
            rounded_box(batch, (cx, 35.10, cz + sz), (12.6, .52, .34), _stone(rng, dark, .06), radius=.05)
        batch.current_material = METAL
        batch.box((cx, 34.92, cz), (11.8, .08, 1.24), (.16, .62, .72))   # aqueduct water channel glint
        batch.current_material = STONE
        return

    if style == "workshop":
        # Heavy oak gantry beams + pitched slate shed roof + wrought-iron brackets.
        batch.current_material = BARK
        rounded_box(batch, (cx, 34.34, cz), (12.5, .64, 1.78), _stone(rng, wood_dark, .06), radius=.06)
        for k in range(7):
            bx = cx - 4.8 + 1.6 * k
            rounded_box(batch, (bx, 34.62, cz), (.30, .30, 2.45), _stone(rng, wood, .08), radius=.05)
        _pitched_roof(batch, rng, cx, 34.86, cz, 12.6, 2.5, 1.35, along_x=True,
                      wood=wood, shingle=(.30, .33, .37), snow=snow)
        batch.current_material = STONE
        return

    # "ruin": weathered Hylian stone lintel with segmental arch, broken battlements & moss!
    batch.current_material = STONE
    # Segmented weathered stone blocks across the lintel span
    xs = cx - 6.0
    while xs < cx + 5.95:
        w = min(float(rng.uniform(1.1, 1.85)), cx + 6.0 - xs)
        c = _stone(rng, tone, .10)
        if rng.random() < .30:
            c = c * .74 + np.array((.28, .44, .18)) * .26
        rounded_box(batch, (xs + w * .5, 34.42 + rng.uniform(-.03, .03), cz),
                    (w - .03, .82, 1.92), c, radius=.05)
        xs += w
    # Decorative arched corbel stones underneath each end
    for side in (-1, 1):
        rounded_box(batch, (cx + side * 4.35, 33.86, cz), (1.45, .44, 1.76), _stone(rng, dark, .06), radius=.05)
        rounded_box(batch, (cx + side * 3.55, 34.08, cz), (1.10, .34, 1.70), _stone(rng, dark, .06), radius=.05)
    # Asymmetric weathered merlons/battlements along the top (broken ruin silhouette!)
    for k in range(5):
        if rng.random() < .28:
            continue
        mx = cx - 4.4 + k * 2.2 + rng.uniform(-.15, .15)
        mh = float(rng.uniform(.42, .88))
        rounded_box(batch, (mx, 34.84 + mh * .5, cz), (1.35, mh, 1.55),
                    _stone(rng, (.90, .94, .99) if snow else dark, .08), radius=.06)
    # Keystone medallion
    rounded_box(batch, (x + .5, 34.48, z + 5.98), (.95, 1.05, .18),
                _stone(rng, np.clip(np.asarray(tone) * 1.12, 0, 1), .05), radius=.04)


def wildlands_course_trim(native, batch):
    """Differentiated BotW architectures for the courtyard gateways & lanterns.

    The voxel columns and lintels remain solid collision geometry in the
    simulation, while Cycles renders them as distinct BotW timber stables,
    ancient basalt shrines, limestone aqueducts, workshops, pavilions, and
    weathered regional Hylian ruins."""
    from ..env import wildlands_reference as W
    batch.current_material = STONE
    for x, z in W.PADS:
        rng = _rng("wildlands-gate-v2", W.WORLD_SEED, x, z)
        style = gate_style(W.FACILITIES[(x, z)], site=(x, z))
        reg_stone, reg = _wildlands_region_stone(x, z)
        style_tones = dict(
            stable=reg_stone,
            shrine=(.25, .27, .31),
            aqueduct=(.52, .53, .49) if reg != "shelf" else reg_stone,
            workshop=reg_stone,
            pavilion=(.54, .49, .41),
            ruin=reg_stone,
        )
        tone = np.asarray(style_tones[style]) * rng.uniform(.92, 1.08) + rng.uniform(-.015, .015, 3)
        for side, dx in ((-1, -5), (1, 5)):
            _gate_shaft(batch, rng, style, x + dx + 1.0, z + 7.0, tone, side=side)
        _gate_crown(batch, rng, style, x, z, tone, reg=reg)
    # Wrought-iron hanging lanterns under each gateway; warm glow after dusk.
    lit = 2.2 if hasattr(native, "lantern_positions") and (native.elements.climate.time > .70 or native.elements.climate.time < .28) else 0.25
    for lx, ly, lz in getattr(native, "lantern_positions", lambda: [])():
        batch.current_material = METAL
        batch.tube((lx, 34.05, lz), (lx, ly + .36, lz), .018, (.18, .17, .16), sides=6)
        batch.cone((lx, ly + .32, lz), .26, .16, (.18, .18, .19), sides=6, taper=.25)
        batch.cone((lx, ly - .24, lz), .18, .08, (.18, .18, .19), sides=6, taper=1.2)
        for a in np.arange(4) * (np.pi / 2) + .78:
            p = np.array((lx + np.cos(a) * .16, ly - .20, lz + np.sin(a) * .16))
            batch.tube(p, p + (0, .52, 0), .014, (.18, .18, .19), sides=5)
        batch.current_material = 0
        batch.cone((lx, ly - .18, lz), .14, .46, (1.0, .80, .44), sides=6, taper=1.08, emissive=lit)
    batch.current_material = 0


def _timber_gate(batch, rng, lo, hi, wood):
    """Dress a one-block-thick plank wall as a framed timber gate.

    ``lo``/``hi`` are the wall's world bounds; it is thin along x. Boards, a
    top rail and jambs cover every voxel face, so no flat slab shows."""
    from .fixtures import rounded_box
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    wood = np.asarray(wood)
    dark, iron = wood * .55, (.17, .16, .15)
    boards = int(round((z1 - z0) / .5))
    width = (z1 - z0) / boards
    for face, out in ((x0, -1), (x1, 1)):
        batch.current_material = BARK
        for k in range(boards):
            tone = np.clip(wood * rng.uniform(.80, 1.08) + rng.uniform(-.02, .02, 3), 0, 1)
            rounded_box(batch, (face + out * .03, (y0 + y1) / 2, z0 + (k + .5) * width),
                        (.09, y1 - y0 - .02, width - rng.uniform(.015, .04)), tone, radius=.022)
        # A diagonal brace and two iron straps with studs.
        batch.tube((face + out * .11, y0 + .55, z0 + .45), (face + out * .11, y1 - .55, z1 - .45), .075, dark, sides=10)
        batch.current_material = METAL
        for y in (y0 + .62, y1 - .62):
            rounded_box(batch, (face + out * .085, y, (z0 + z1) / 2), (.035, .17, z1 - z0 - .12), iron, radius=.012)
            for k in range(boards):
                batch.ellipsoid((face + out * .11, y, z0 + (k + .5) * width), (.03, .035, .035), (.30, .29, .27))
    batch.current_material = BARK
    cx = (x0 + x1) / 2
    for z in (z0, z1):   # squared jambs with a cap and a chamfered foot
        rounded_box(batch, (cx, (y0 + y1) / 2 + .2, z), (x1 - x0 + .24, y1 - y0 + .4, .34), dark * rng.uniform(.9, 1.1), radius=.05)
        rounded_box(batch, (cx, y1 + .46, z), (x1 - x0 + .36, .12, .46), dark * .85, radius=.04)
        rounded_box(batch, (cx, y0 + .12, z), (x1 - x0 + .36, .24, .46), dark * .85, radius=.05)
    rounded_box(batch, (cx, y1 + .09, (z0 + z1) / 2), (x1 - x0 + .16, .2, z1 - z0 + .1), dark * rng.uniform(.95, 1.1), radius=.05)
    batch.current_material = 0


def _paving(batch, rng, x0, x1, z0, z1, y, base):
    """Irregular flagstones laid in courses over a flat top."""
    from .fixtures import rounded_box
    rows = max(1, int(round(x1 - x0)))
    depth = (x1 - x0) / rows
    for i in range(rows):
        z = z0
        while z < z1 - 1e-6:
            w = min(float(rng.uniform(.8, 1.7)), z1 - z)
            if z1 - z - w < .5:
                w = z1 - z
            rounded_box(batch, (x0 + (i + .5) * depth, y + .02, z + w / 2),
                        (depth - rng.uniform(.03, .07), .05, w - rng.uniform(.03, .07)), _stone(rng, base, .09), radius=.02)
            z += w


def _masonry_block(batch, rng, lo, hi, base=(.52, .50, .45), quoins=True):
    """Plinth, string course, cornice, corner quoins and a paved top around a
    solid voxel block. Everything sits on or just outside the voxel faces."""
    from .fixtures import rounded_box
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    cx, cz, sx, sz = (x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, z1 - z0
    batch.current_material = STONE

    def band(y, height, out, tone):
        # Four mitred lengths; the half inside the voxels is never seen.
        for center, size in (((cx, y, z0), (sx + 2 * out, height, 2 * out)), ((cx, y, z1), (sx + 2 * out, height, 2 * out)),
                             ((x0, y, cz), (2 * out, height, sz + 2 * out)), ((x1, y, cz), (2 * out, height, sz + 2 * out))):
            rounded_box(batch, center, size, _stone(rng, tone, .04), radius=min(.05, height * .3))

    tall = y1 - y0
    if tall >= 2:
        band(y0 + .17, .34, .2, base)
        band(y0 + .40, .12, .12, np.asarray(base) * .9)
        band(y0 + tall * .52, .13, .07, np.asarray(base) * .92)
    band(y1 - .24, .14, .10, np.asarray(base) * .9)
    band(y1 - .08, .16, .20, base)
    if quoins and tall >= 2:
        course = tall / max(1, int(round(tall / .5)))
        for qx, sxn in ((x0, -1), (x1, 1)):
            for qz, szn in ((z0, -1), (z1, 1)):
                y, k = y0 + .46, 0
                while y + course <= y1 - .3:
                    long_x = k % 2 == 0
                    lx, lz = (.9, .5) if long_x else (.5, .9)
                    rounded_box(batch, (qx - sxn * (lx / 2 - .05), y + course / 2, qz - szn * (lz / 2 - .05)),
                                (lx, course - .03, lz), _stone(rng, np.asarray(base) * 1.08, .06), radius=.03)
                    y += course; k += 1
    _paving(batch, rng, x0 + .02, x1 - .02, z0 + .02, z1 - .02, y1, np.asarray(base) * 1.05)
    batch.current_material = 0


def _plank_deck(batch, rng, lo, hi, wood):
    """Boards, edge beams and joist ends over a one-block plank slab."""
    from .fixtures import rounded_box
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    wood = np.asarray(wood)
    along_x = (x1 - x0) >= (z1 - z0)          # boards run across the short side
    length, span = (x1 - x0, z1 - z0) if along_x else (z1 - z0, x1 - x0)
    boards = max(2, int(round(length / .34)))
    step = length / boards
    batch.current_material = BARK
    for k in range(boards):
        tone = np.clip(wood * rng.uniform(.78, 1.08), 0, 1)
        over = rng.uniform(.04, .12)
        a = (x0 if along_x else z0) + (k + .5) * step
        center = (a, y1 + .015, (z0 + z1) / 2) if along_x else ((x0 + x1) / 2, y1 + .015, a)
        size = (step - .02, .07, span + 2 * over) if along_x else (span + 2 * over, .07, step - .02)
        rounded_box(batch, center, size, tone, radius=.02)
    dark = wood * .58
    for side in (0, 1):                        # edge beams under the boards, both long sides
        if along_x:
            z = z0 if side == 0 else z1
            rounded_box(batch, ((x0 + x1) / 2, y1 - .2, z), (length + .3, .34, .22), dark, radius=.05)
            rounded_box(batch, ((x0 + x1) / 2, y0 + .16, z), (length + .1, .3, .16), dark * .9, radius=.05)
        else:
            x = x0 if side == 0 else x1
            rounded_box(batch, (x, y1 - .2, (z0 + z1) / 2), (.22, .34, length + .3), dark, radius=.05)
            rounded_box(batch, (x, y0 + .16, (z0 + z1) / 2), (.16, .3, length + .1), dark * .9, radius=.05)
    for k in range(int(length) + 1):           # round joist ends through the beams
        a = (x0 if along_x else z0) + min(k + .0, length)
        for side in (0, 1):
            if along_x:
                z = z0 - .16 if side == 0 else z1 + .16
                batch.tube((a, y1 - .52, z - .06), (a, y1 - .52, z + .06), .09, dark * 1.15, sides=10)
            else:
                x = x0 - .16 if side == 0 else x1 + .16
                batch.tube((x - .06, y1 - .52, a), (x + .06, y1 - .52, a), .09, dark * 1.15, sides=10)
    batch.current_material = 0


def _brick_wall(batch, rng, lo, hi, brick=(.55, .33, .24)):
    """Staggered brick courses on both long faces, end piers and coping
    stones over a thin voxel wall (thin along x)."""
    from .fixtures import rounded_box
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    batch.current_material = STONE
    courses = int(round((y1 - y0) / .25))
    h = (y1 - y0) / courses
    for face, out in ((x0, -1), (x1, 1)):
        for c in range(courses):
            z = z0 - (.3 if c % 2 else 0)
            while z < z1 - 1e-6:
                w = float(rng.uniform(.52, .66))
                a, b = max(z, z0), min(z + w, z1)
                if b - a > .08:
                    rounded_box(batch, (face + out * .025, y0 + (c + .5) * h, (a + b) / 2), (.09, h - .03, b - a - .03),
                                np.clip(np.asarray(brick) * rng.uniform(.78, 1.15) + rng.uniform(-.02, .02, 3), 0, 1), radius=.018)
                z += w
    cx, stone = (x0 + x1) / 2, (.56, .54, .49)
    for z in (z0, z1):
        rounded_box(batch, (cx, (y0 + y1) / 2 + .1, z), (x1 - x0 + .3, y1 - y0 + .2, .5), _stone(rng, stone, .05), radius=.06)
        rounded_box(batch, (cx, y1 + .3, z), (x1 - x0 + .44, .2, .64), _stone(rng, stone, .05), radius=.06)
    z = z0 + .25
    while z < z1 - .25 - 1e-6:                  # coping stones
        w = min(float(rng.uniform(.9, 1.3)), z1 - .25 - z)
        rounded_box(batch, (cx, y1 + .07, z + w / 2), (x1 - x0 + .28, .16, w - .03), _stone(rng, stone, .06), radius=.05)
        z += w
    batch.current_material = 0


def _dress_stores_warehouse(batch, rng, W):
    """Dress the stores warehouse exterior (pitched timber-and-slate roof,
    framed brick walls, stone dock, awning) and interior aisles (oak ceiling
    beams, stocked timber racks, stone baseboards)."""
    from .fixtures import rounded_box
    x0, z0, x1, z1 = W.STORES
    F = float(W.STORES_FLOOR)
    wood = np.array((.37, .26, .16))
    wood_dark = wood * .66
    # Stone loading dock masonry trim (y = 29..32)
    _masonry_block(batch, rng, (x0, 29.0, z0), (x1 + 1.0, F, z1 + 1.0), base=(.50, .48, .44), quoins=True)
    # Timber framing pilasters & horizontal wall plates around exterior brick walls (y = 32..34)
    batch.current_material = BARK
    for z_face, sz in ((z0, -1), (z1 + 1.0, 1)):
        for x in range(x0, x1 + 2, 2):
            rounded_box(batch, (x, F + 1.0, z_face + sz * .05), (.24, 2.04, .18), _stone(rng, wood_dark, .07), radius=.03)
        rounded_box(batch, ((x0 + x1 + 1.0) / 2, F + 1.96, z_face + sz * .06), (x1 - x0 + 1.3, .22, .22), wood_dark, radius=.03)
    for x_face, sx in ((x0, -1), (x1 + 1.0, 1)):
        for z in range(z0, z1 + 2, 2):
            if sx == 1 and z == W.STORES_DOOR[1]:
                continue
            rounded_box(batch, (x_face + sx * .05, F + 1.0, z), (.18, 2.04, .24), _stone(rng, wood_dark, .07), radius=.03)
        rounded_box(batch, (x_face + sx * .06, F + 1.96, (z0 + z1 + 1.0) / 2), (.22, .22, z1 - z0 + 1.3), wood_dark, radius=.03)
    # Timber doorway lintel & awning above east loading door (120, 57)
    dx, dz = W.STORES_DOOR
    rounded_box(batch, (dx + 1.10, F + 1.95, dz + .5), (.30, .20, 1.32), wood_dark, radius=.03)
    for side in (-.58, .58):
        batch.tube((dx + 1.06, F + 1.45, dz + .5 + side), (dx + 1.85, F + 2.08, dz + .5 + side), .06, wood_dark, sides=6)
    rounded_box(batch, (dx + 1.55, F + 2.18, dz + .5), (1.05, .10, 1.55), _stone(rng, (.32, .34, .37), .08), radius=.02)
    # Pitched gabled cedar-and-slate roof crowning the flat voxel roof (y = 35..38.0)
    _pitched_roof(batch, rng, (x0 + x1 + 1.0) / 2, F + 3.02, (z0 + z1 + 1.0) / 2,
                  float(x1 - x0 + 1.0), float(z1 - z0 + 1.0), 2.85,
                  along_x=True, wood=wood, shingle=(.31, .34, .38), gable_finial=False)
    # Interior aisles (A07/A08): warm oak ceiling rafters, baseboards & shelf uprights!
    batch.current_material = BARK
    for ax in range(x0 + 2, x1, 2):
        # Cross beams snugly against ceiling (y = 33.88..34.0) across all four aisles
        rounded_box(batch, (ax + .5, F + 1.92, (z0 + z1 + 1.0) / 2), (.16, .14, float(z1 - z0 - 1.0)), wood_dark, radius=.02)
    # Framed timber uprights & horizontal shelf rails hugging each rack face (<= 0.06 m protrusion)
    for rz, gap in W.STORES_RACKS:
        for side in (-.04, 1.04):
            # Two horizontal shelf battens per aisle side (skipping the aisle gap cell)
            for seg_a, seg_b in ((x0 + 1, gap), (gap + 1, x1)):
                if seg_b <= seg_a:
                    continue
                for sy in (F + .52, F + 1.22):
                    rounded_box(batch, ((seg_a + seg_b) / 2, sy, rz + side), (seg_b - seg_a, .06, .08), wood_dark, radius=.015)
            for ux in range(x0 + 1, x1 + 1, 2):
                if ux == gap:
                    continue
                rounded_box(batch, (ux, F + .96, rz + side), (.08, 1.90, .08), wood_dark, radius=.015)
    # Stone skirting baseboards along the interior perimeter walls
    batch.current_material = STONE
    for z_wall in (z0 + 1.04, z1 - .04):
        rounded_box(batch, ((x0 + x1 + 1.0) / 2, F + .10, z_wall), (float(x1 - x0 - 1.0), .20, .07), (.42, .41, .38), radius=.02)
    batch.current_material = 0


def _dress_bay_store(batch, rng, W):
    """Dress the coupling-bay storehouse with a pitched slate roof & bay framing."""
    from .fixtures import rounded_box
    x0, z0, x1, z1 = W.BAY_STORE
    wood = np.array((.36, .25, .15))
    wood_dark = wood * .66
    batch.current_material = BARK
    # Timber framing dividers between the 6 bay doors (leaving bay numbers & labels clear)
    for bx in range(x0 + 1, x1 + 1):
        rounded_box(batch, (float(bx), 30.0, float(z1) + 1.03), (.12, 1.94, .10), wood_dark, radius=.02)
    rounded_box(batch, ((x0 + x1 + 1.0) / 2, 31.86, float(z1) + 1.05), (float(x1 - x0 + 1.2), .18, .16), wood_dark, radius=.03)
    # Pitched roof starting cleanly above y = 32.0 (above the bay number plates at y = 31.2)
    _pitched_roof(batch, rng, (x0 + x1 + 1.0) / 2, 32.02, (z0 + z1 + 1.0) / 2,
                  float(x1 - x0 + 1.0), float(z1 - z0 + 1.0), 1.55,
                  along_x=True, wood=wood, shingle=(.30, .33, .37))
    batch.current_material = 0


def _dress_river_bridges(batch, rng, world, W):
    """Weathered mossy stone arch ribs & bank piers where roads cross the river.

    Placed strictly below deck height (y <= 28.88) along the river banks so
    no geometry ever intrudes onto walkable road cells."""
    from .fixtures import rounded_box
    from ..core import blocks as B
    # Roads cross the north-south river at z ≈ 60, 96, 128 (x ≈ 43) and east-west at x ≈ 24 (z ≈ 38.5).
    crossings = ((43.0, 60.5, True), (43.0, 96.5, True), (43.5, 128.5, True), (24.5, 38.5, False))
    stone = (.47, .46, .41)
    moss_stone = (.38, .44, .30)
    batch.current_material = STONE
    for cx, cz, ns_river in crossings:
        # Check that water actually flows near this crossing
        ix, iz = int(np.clip(cx, 2, world.size_x - 3)), int(np.clip(cz, 2, world.size_z - 3))
        if not (world.vox[ix - 2:ix + 3, 22:29, iz - 2:iz + 3] == B.WATER).any():
            continue
        for side in (-1, 1):
            if ns_river:
                # Two stone abutment piers flanking the river channel on the north/south sides of the bridge
                for bank in (-1, 1):
                    px = cx + bank * 2.45
                    pz = cz + side * 2.55
                    rounded_box(batch, (px, 27.6, pz), (.95, 2.4, .95), _stone(rng, stone, .07), radius=.06)
                    rounded_box(batch, (px, 28.84, pz), (1.12, .22, 1.12), _stone(rng, moss_stone, .07), radius=.04)
                # Stone arch voussoir header spanning across the water channel under the road lip
                for k in range(7):
                    t = -1.0 + 2.0 * (k / 6.0)
                    rounded_box(batch, (cx + t * 2.0, 28.35 + .22 * (1.0 - t * t), cz + side * 2.55),
                                (.72, .42, .56), _stone(rng, stone, .08), radius=.04)
            else:
                for bank in (-1, 1):
                    px = cx + side * 2.55
                    pz = cz + bank * 2.45
                    rounded_box(batch, (px, 27.6, pz), (.95, 2.4, .95), _stone(rng, stone, .07), radius=.06)
                    rounded_box(batch, (px, 28.84, pz), (1.12, .22, 1.12), _stone(rng, moss_stone, .07), radius=.04)
                for k in range(7):
                    t = -1.0 + 2.0 * (k / 6.0)
                    rounded_box(batch, (cx + side * 2.55, 28.35 + .22 * (1.0 - t * t), cz + t * 2.0),
                                (.56, .42, .72), _stone(rng, stone, .08), radius=.04)
    batch.current_material = 0


def wildlands_structures(native, batch):
    """Presentation dressing for the facilities' voxel structures.

    Counterweight gates become framed timber gates, service towers get ancient
    masonry buttresses and rune bands, plank slabs get boards and beams, the
    stores warehouse and coupling-bay store get pitched BotW slate-and-timber
    roofs plus beamed warehouse interiors, and river crossings get stone bridge
    arches. Every piece sits on or outside its voxel faces and never collides."""
    from ..env import wildlands_reference as W
    from ..core import blocks as B
    from . import palette as P
    from .fixtures import rounded_box
    world = native.world
    wood = np.asarray(P.COLOR_F[B.PLANK][:3], float)

    def solid(cell, block):
        return int(world.get(*cell)) == block

    for (x, z), kinds in sorted(W.FACILITIES.items()):
        if "balance" in kinds:
            if solid((x + 6, 30, z), B.PLANK):
                _timber_gate(batch, _rng("wildlands-balance-gate", W.WORLD_SEED, x, z),
                             (x + 6, 29, z - 2), (x + 7, 33, z + 3), wood)
            if "lift" in kinds:
                for y in (29, 32):
                    if solid((x + 8, y, z), B.BRICK):
                        _masonry_block(batch, _rng("wildlands-lift", W.WORLD_SEED, x, z), (x + 7, y, z - 2),
                                       (x + 11, y + 1, z + 3), base=(.55, .47, .40), quoins=False)
        if "thermal" in kinds:
            if solid((x + 10, 32, z), B.BRICK):
                rng_t = _rng("wildlands-tower", W.WORLD_SEED, x, z)
                reg_stone, _ = _wildlands_region_stone(x, z)
                _masonry_block(batch, rng_t, (x + 8, 29, z - 3), (x + 14, 33, z + 4), base=reg_stone)
                # Corner stone buttresses & subtle recessed Sheikah slate/cyan inlay band
                batch.current_material = STONE
                for bx, sx in ((x + 8, -1), (x + 14, 1)):
                    for bz, sz in ((z - 3, -1), (z + 4, 1)):
                        rounded_box(batch, (bx + sx * .18, 30.2, bz + sz * .18), (.72, 2.35, .72),
                                    _stone(rng_t, np.asarray(reg_stone) * .85, .05), radius=.06, taper=.25)
                batch.current_material = METAL
                batch.box((x + 11.0, 31.45, z + 0.5), (6.16, .09, 7.16), (.22, .84, .92), emissive=.65)
                batch.current_material = 0
            if solid((x + 1, 35, z + 4), B.PLANK):
                _plank_deck(batch, _rng("wildlands-loft", W.WORLD_SEED, x, z), (x - 1, 35, z + 3), (x + 5, 36, z + 6), wood)
    lo, hi = W.DECK_PARAPET
    if solid(lo, B.BRICK):                      # the wind deck's parapet
        _brick_wall(batch, _rng("wildlands-parapet", W.WORLD_SEED), lo, (hi[0] + 1, hi[1] + 1, hi[2] + 1))
    if solid((129, 28, 96), B.PLANK):           # the storm bridge
        _plank_deck(batch, _rng("wildlands-bridge", W.WORLD_SEED), (127, 28, 95), (132, 29, 98), wood)
    # Stores warehouse (exterior + beamed interior), coupling-bay store, and river bridge stonework
    if solid((W.STORES[0], int(W.STORES_FLOOR), W.STORES[1]), B.BRICK):
        _dress_stores_warehouse(batch, _rng("wildlands-stores-v2", W.WORLD_SEED), W)
    if solid((W.BAY_STORE[0], 29, W.BAY_STORE[1]), B.BRICK):
        _dress_bay_store(batch, _rng("wildlands-baystore-v2", W.WORLD_SEED), W)
    _dress_river_bridges(batch, _rng("wildlands-bridges-v2", W.WORLD_SEED), world, W)


def skylands_campaign_layout(env):
    """Surface-layer set pieces for a Skylands campaign world (static, whole world)."""
    world = env.world
    surface = env.levels[1]
    forbid = np.zeros((world.size_x, world.size_z), bool)
    road = getattr(env, "_road_mask", None)
    if road is not None:
        grown = road.copy()
        for axis in (0, 1):
            for shift in (-3, -2, -1, 1, 2, 3):
                grown |= np.roll(road, shift, axis=axis)
        forbid |= grown
    sites = []
    # Every site in the world (all tasks' in the shared world), so the dressing
    # does not move between tasks.
    for sid, _, x, z, elevation in env.world_sites():
        forbid[max(0, x - 14):x + 15, max(0, z - 14):z + 15] = True
        if abs(elevation - surface) < 2:
            sites.append((sid, (x + .5, z + .5), "workshop"))
    for x, z in (env.vertical_xy, env.descent_xy):
        forbid[max(0, x - 16):x + 17, max(0, z - 16):z + 17] = True
    forbid |= world.height > surface + 8   # sky islands overhead; keep the surface only
    roles = ("relay", "survey", "lift", "workshop", "sentinel", "crossing")
    sites = [(sid, xz, roles[k % len(roles)]) for k, (sid, xz, _) in enumerate(sites)]
    world_id = ((int(env.world_seed),) if getattr(env, "shared_world", False) else (int(env._seed), env.task))
    layout = voxel_layout(env, identity=("skylands-campaign", *world_id, LAYOUT_VERSION),
                          sites=sites, routes=np.empty((0, 2, 2)),
                          region=(12, world.size_x - 12, 12, world.size_z - 12),
                          allowed=voxel_allowed(world, forbid, sea_level=surface - 6))
    layout.point_margin = 10.0
    layout.footprint, layout.relief = .6, .8
    plan_pieces(layout, ambient_spacing=19.0, ambient_density=.55)
    layout.mask_image = paint_ground(layout, resolution=2048, margin=8)
    return layout


def teyvat_island_layout(native):
    """Genshin-inspired regional presentation dressing for the shared Teyvat island.

    Presentation only: never collides, enters policy observations, or reads the
    simulation RNG. Every piece clears all task fixtures, pairwise corridors,
    buildings, and camp roads so verified traces stay completely unobstructed.
    """
    from open_world_bench.architecture import RADII
    from open_world_bench.campaign_world import (
        PLAZA_RADIUS, ROAD_WIDTH, TASKS, TOWN_RADIUS, WORLD_VERSION, region_weights)
    island = getattr(native, "island", None)
    if island is None:
        return None
    scale = float(island.scale)
    terrain = island.terrain
    # Gather protected geometry from ALL three regions so the island dressing is
    # identical regardless of which task is active.
    all_points = np.concatenate([island.regions[t].points for t in TASKS])
    route_segs = []
    for t in TASKS:
        pts = island.regions[t].points
        if len(pts) > 1:
            pairs = np.array([(a, b) for i, a in enumerate(pts) for b in pts[i + 1:]]).reshape(-1, 2, 2)
            route_segs.append(pairs)
    camps = np.array([island.regions[t].spawn for t in TASKS])
    route_segs.append(np.stack((camps[:-1], camps[1:]), 1))
    for road in island.roads:
        if len(road) > 1:
            route_segs.append(np.stack((road[:-1], road[1:]), 1))
    if island.town is not None:
        tc = np.asarray(island.town, float)
        route_segs.append(np.array([[(tc[0] - TOWN_RADIUS, tc[1]), (tc[0] + TOWN_RADIUS, tc[1])]]))
    routes = np.concatenate(route_segs) if route_segs else np.empty((0, 2, 2))
    obstacles = [(np.asarray(b.pos)[[0, 2]], RADII[b.kind] + 2.2) for b in island.buildings]

    # Painted ground detail: camp roads, Emberwick cobblestone square, shrine courts,
    # and winding connecting trails between sites.
    paths = [dict(points=r, halfwidth=np.full(len(r), ROAD_WIDTH * .52)) for r in island.roads]
    courts = []
    if island.town is not None:
        tc = np.asarray(island.town, float)
        courts.append((tc + (0.0, 3.0), PLAZA_RADIUS + 2.0, 0.0, "round"))
        # Paved Emberwick main street through the town.
        street_pts = np.stack((np.linspace(tc[0] - TOWN_RADIUS * .72, tc[0] + TOWN_RADIUS * .72, 18),
                               np.full(18, tc[1])), axis=1)
        paths.append(dict(points=street_pts, halfwidth=np.full(18, ROAD_WIDTH * .56)))
    for t in TASKS:
        plan = island.regions[t]
        # Subtle footpath from regional camp to consecutive sites.
        chain = [plan.spawn] + [np.asarray(center, float) for _, center in plan.sites]
        for a, b in zip(chain[:-1], chain[1:]):
            n_seg = max(4, int(np.linalg.norm(b - a) / 28))
            u = np.linspace(0, 1, n_seg)
            line = a + (b - a) * u[:, None]
            paths.append(dict(points=line, halfwidth=np.full(n_seg, 1.65)))
        for _, center in plan.sites:
            r = 12.0 if t == "cleansing" else 9.0
            courts.append((np.asarray(center, float), r, 0.0, "round"))

    # Tight bounding box around the dry island for high ground-detail resolution.
    pad = 80.0 * scale
    lo = all_points.min(0) - pad
    hi = all_points.max(0) + pad
    if island.town is not None:
        tc = np.asarray(island.town, float)
        lo = np.minimum(lo, tc - TOWN_RADIUS - 40)
        hi = np.maximum(hi, tc + TOWN_RADIUS + 40)
    half = float(terrain._half) - 24.0
    region = (max(-half, float(lo[0])), min(half, float(hi[0])),
              max(-half, float(lo[1])), min(half, float(hi[1])))

    sea = float(terrain.cfg.sea_level) + 2.0

    def allowed(xz):
        h = np.asarray(terrain.height_at(xz[:, 0], xz[:, 1]), float)
        s = np.asarray(terrain.slope_at(xz[:, 0], xz[:, 1]), float)
        return (h > sea) & (s < np.radians(38.0))

    def ground(x, z):
        return np.asarray(terrain.height_at(x, z), float)

    layout = Layout(
        identity=("teyvat-island", WORLD_VERSION, round(scale, 3), LAYOUT_VERSION),
        kit=TEYVAT_KIT, ground=ground, region=region, routes=routes, points=all_points,
        obstacles=obstacles, sites=[], paths=paths, courts=courts, allowed=allowed,
        route_margin=5.5, point_margin=9.5, footprint=.65, relief=.65,
    )

    placed = []
    # 1. Region-specific site vignettes (shrine torii + stone lanterns in Blightroot;
    #    Dragonspine ruins & jagged crags in Frostfall; obelisks in Zenith).
    for t in TASKS:
        plan = island.regions[t]
        for s_idx, (sid, center) in enumerate(plan.sites):
            cx = np.asarray(center, float)
            rng = _rng(layout.identity, "site", t, sid)
            phase = rng.uniform(0, 2 * np.pi)
            if t == "cleansing":
                vignettes = ("torii_gate", "stone_lantern", "stone_lantern", "karst_crag", "grove")
                dists = (13.0, 15.5, 18.5, 22.0, 26.0)
            elif t == "summit":
                vignettes = ("frost_ruin", "frost_crag", "frost_crag", "cairn")
                dists = (14.0, 17.5, 21.0, 25.0, 30.0)
            else:
                vignettes = ("desert_obelisk", "ruin_wall", "outcrop")
                dists = (14.0, 18.0, 22.0, 27.0)
            for n, kind in enumerate(vignettes):
                probe = _build_piece(layout, f"{t}:{sid}:{n}", kind, cx, 0.0)
                done = False
                for dist in dists:
                    for k in range(16):
                        a = phase + n * 1.35 + k * np.pi / 8
                        p = cx + dist * np.array((np.cos(a), np.sin(a)))
                        if _clear(layout, p, probe.radius, placed):
                            toward = cx - p
                            yaw = float(np.arctan2(toward[0], toward[1]))
                            placed.append(_build_piece(layout, f"{t}:{sid}:{n}", kind, p, yaw))
                            done = True
                            break
                    if done:
                        break
        # Framing lantern / ruin markers near each regional camp.
        camp = np.asarray(plan.spawn, float)
        camp_kinds = ("stone_lantern", "stone_lantern", "karst_crag") if t == "cleansing" else (
            ("frost_crag", "frost_ruin") if t == "summit" else ("desert_obelisk",))
        for n, kind in enumerate(camp_kinds):
            probe = _build_piece(layout, f"camp:{t}:{n}", kind, camp, 0.0)
            for dist in (12.0, 15.0, 19.0):
                done = False
                for k in range(12):
                    a = n * 2.1 + k * np.pi / 6
                    p = camp + dist * np.array((np.cos(a), np.sin(a)))
                    if _clear(layout, p, probe.radius, placed):
                        toward = camp - p
                        placed.append(_build_piece(layout, f"camp:{t}:{n}", kind, p, float(np.arctan2(toward[0], toward[1]))))
                        done = True
                        break
                if done:
                    break

    # 2. Emberwick town dressing: Mondstadt streetlamps, plaza fountain, perimeter groves.
    if island.town is not None:
        tc = np.asarray(island.town, float)
        # Central fountain positioned just north-east of the street clear of buildings & routes.
        for candidate in ((tc[0] - 12.0, tc[1] + 9.0), (tc[0] + 12.0, tc[1] + 9.0), (tc[0], tc[1] - 20.0)):
            p = np.asarray(candidate, float)
            if _clear(layout, p, 3.6, placed):
                placed.append(_build_piece(layout, "town:fountain", "town_fountain", p, 0.0))
                break
        for idx, along in enumerate((-42.0, -22.0, -8.0, 10.0, 24.0, 42.0)):
            for side in (-1, 1):
                p = np.array((tc[0] + along, tc[1] + side * 7.2))
                if _clear(layout, p, 1.0, placed):
                    yaw = -np.pi / 2 if side > 0 else np.pi / 2
                    placed.append(_build_piece(layout, f"town:lamp:{idx}:{side}", "street_lamp", p, yaw))

    # 3. Region-aware ambient landmarks across the island (breaks up flat expanses).
    spacing = 36.0 * max(0.75, scale * .5)
    xmin, xmax, zmin, zmax = layout.region
    snow_y = float(terrain.cfg.snow_line) - 18.0
    for gx in np.arange(xmin + spacing * .5, xmax, spacing):
        for gz in np.arange(zmin + spacing * .5, zmax, spacing):
            cell = (int(round(gx / spacing)), int(round(gz / spacing)))
            jitter = np.array((_hash(cell[0], cell[1], 171), _hash(cell[0], cell[1], 172))) - .5
            p = np.array((gx, gz)) + spacing * .72 * jitter
            if fbm(p[0], p[1], 110.0, 3, salt=711) < .46:
                continue
            y = float(terrain.height_at(p[0], p[1]))
            if y <= sea:
                continue
            w = region_weights(p[0] / scale, p[1] / scale)
            choice = _hash(cell[0], cell[1], 173)
            if float(w["desert"]) >= 0.5:
                kind = "desert_obelisk" if choice < .28 else "outcrop" if choice < .68 else "boulders"
            elif float(w["summit"]) >= 0.5 and y >= snow_y:
                kind = "frost_crag" if choice < .64 else "frost_ruin" if choice < .84 else "cairn"
            elif float(w["summit"]) >= 0.5:
                kind = "frost_crag" if choice < .36 else "grove" if choice < .70 else "outcrop"
            else:  # Blightroot Valley: lush groves, mossy karst crags, occasional ruins
                kind = "grove" if choice < .42 else "karst_crag" if choice < .70 else "thicket" if choice < .86 else "ruin_wall"
            probe = _build_piece(layout, f"ambient:{cell}", kind, p, 0.0)
            if _clear(layout, p, probe.radius, placed):
                yaw = float(_hash(cell[0], cell[1], 174) * 2 * np.pi)
                placed.append(_build_piece(layout, f"ambient:{cell}", kind, p, yaw))

    layout.pieces = placed
    layout.mask_image = paint_ground(layout, resolution=2048, margin=24.0)
    return layout
