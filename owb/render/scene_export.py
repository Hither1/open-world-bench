"""Detached scene snapshots for offline rendering, independent of agent controls.

The NPZ format contains only numeric arrays and a JSON manifest (no pickle).
Positions and normals stay in the simulators' right-handed, Y-up coordinates.
Blender converts these to Z-up; its glTF exporter converts back to Y-up.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from copy import deepcopy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np


def _presentation_batch():
    from open_world_bench.render.meshes import MeshBatch

    class PresentationBatch(MeshBatch):
        """Spend more triangles on the same shapes for offline presentation."""
        presentation_detail = True
        def ellipsoid(self, center, radii, color, yaw=0, obj_id=1, sides=8, rings=4):
            super().ellipsoid(center, radii, color, yaw, obj_id, max(sides, 18), max(rings, 8))

        def cone(self, base, radius, height, color, sides=7, obj_id=1, emissive=0, taper=0):
            super().cone(base, radius, height, color, max(sides, 16), obj_id, emissive, taper)

        def tube(self, start, end, radius, color, obj_id=1, end_radius=None, sides=6):
            super().tube(start, end, radius, color, obj_id, end_radius, max(sides, 12))

        def box(self, center, size, color, yaw=0.0, obj_id=1, emissive=0.0):
            # Rounded edges inside the same bounds; hairline parts stay plain.
            from .fixtures import MIN_THICKNESS, rounded_box
            if float(np.min(size)) < MIN_THICKNESS:
                return super().box(center, size, color, yaw, obj_id, emissive)
            rounded_box(self, center, size, color, yaw, obj_id, emissive)

    return PresentationBatch()


@dataclass
class SceneSnapshot:
    metadata: dict
    meshes: list[dict] = field(default_factory=list)
    textures: dict = field(default_factory=dict)

    def add_texture(self, name, pixels, **mapping):
        """A uint8 RGBA image plus its world mapping (e.g. ground detail)."""
        pixels = np.ascontiguousarray(pixels, np.uint8)
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("textures must be (rows, cols, 4) uint8")
        self.textures[name] = (pixels, dict(mapping))

    def add(self, name, triangles, colors, *, normals=None, emission=None, smooth=False, water=False,
            material="surface", occluder=False, blend=False, glow=False):
        """``blend`` averages the per-triangle colours onto shared vertices in
        the renderer, so natural terrain shades smoothly instead of flipping
        colour from one small triangle to the next. ``glow`` makes ``emission``
        an absolute per-triangle emission strength; otherwise any value above
        0.1 selects the shared glow material at its fixed strength."""
        triangles = np.asarray(triangles, np.float32).reshape(-1, 3, 3)
        if not len(triangles):
            return
        colors = np.broadcast_to(colors, (len(triangles), 3)).astype(np.float32).copy()
        self.meshes.append(dict(name=name, triangles=triangles.copy(), colors=colors,
                                normals=np.zeros_like(triangles) if normals is None else np.asarray(normals, np.float32).copy(),
                                emission=np.zeros(len(triangles), np.float32) if emission is None else np.asarray(emission, np.float32).copy(),
                                smooth=bool(smooth), water=bool(water), material=material,
                                occluder=bool(occluder), blend=bool(blend), glow=bool(glow)))

    def save(self, path):
        """Write a new snapshot, refusing to overwrite an existing artifact."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(self.metadata, meshes=[])
        arrays = {}
        if self.textures:
            metadata["textures"] = {}
            for name, (pixels, mapping) in self.textures.items():
                metadata["textures"][name] = mapping
                arrays[f"texture_{name}"] = pixels
        for i, mesh in enumerate(self.meshes):
            spec = {k: mesh[k] for k in ("name", "smooth", "water", "material")}
            for flag in ("occluder", "prototype", "blend", "glow"):
                if mesh.get(flag):
                    spec[flag] = True
            metadata["meshes"].append(spec)
            for key in ("triangles", "colors", "normals", "emission"):
                arrays[f"mesh_{i}_{key}"] = mesh[key]
        with path.open("xb") as handle:
            np.savez_compressed(handle, metadata=json.dumps(metadata), **arrays)
        return path


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def natural_terrain_colors(lookup, triangles):
    """Per-triangle colour of a smooth natural-terrain mesh.

    ``lookup(points)`` returns the block ids at world points. The block just
    inside the surface sets the colour; where that sample lands in air or a
    built block (common on smoothed one-block risers), deeper and straight-down
    samples are tried before falling back to stone, so risers do not show as
    grey seams. Level and moderately sloped soil reads as grass.
    """
    from .landscape import _NATURAL
    from . import palette as P
    from ..core import blocks as B
    p = triangles.mean(axis=1)
    n = _unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]))
    down = np.array((0.0, 1.0, 0.0), np.float32)
    block = np.asarray(lookup(p - n * 0.6)).copy()
    for probe in (lambda q, m: q[m] - n[m] * 1.4, lambda q, m: q[m] - down * 0.6, lambda q, m: q[m] - down * 1.6):
        missing = ~_NATURAL[block]
        if not missing.any():
            break
        block[missing] = lookup(probe(p, missing))
    block[~_NATURAL[block]] = B.STONE
    color = P.COLOR_F[block].copy()
    grass = np.clip((n[:, 1] - 0.5) / 0.35, 0, 1)
    grass[~np.isin(block, (B.GRASS, B.DIRT, B.MOSS_STONE))] = 0
    return color * (1 - grass[:, None]) + np.array((0.46, 0.59, 0.24)) * grass[:, None]


def _grid_triangles(points):
    """Triangulate an X/Z grid, with winding toward +Y."""
    a, b, c, d = points[:-1, :-1], points[:-1, 1:], points[1:, 1:], points[1:, :-1]
    return np.stack((np.stack((a, b, c), -2), np.stack((a, c, d), -2)), -3).reshape(-1, 3, 3)


def _isosurface(density, level=0.5):
    """March tetrahedra at voxel centres; preserve caves and disconnected layers.

    Process only boundary cells so memory scales with surface area. Input has
    one padding sample on each side, matching LandscapeRenderer._density.
    """
    offsets = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
    shape = np.array(density.shape) - 1
    low = density[:-1, :-1, :-1].copy()
    high = low.copy()
    for off in offsets[1:]:
        values = density[tuple(slice(int(o), int(o + n)) for o, n in zip(off, shape))]
        np.minimum(low, values, out=low)
        np.maximum(high, values, out=high)
    cells = np.argwhere((low < level) & (high >= level))
    if not len(cells):
        return np.empty((0, 3, 3), np.float32)
    corners = cells[:, None, :] + offsets
    values = density[tuple(corners.transpose(2, 0, 1))]
    points = corners.astype(np.float32) - 0.5
    output = []
    # Six tetrahedra sharing the same body diagonal, consistent across cells.
    for tetra in ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
                  (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)):
        p, v = points[:, tetra], values[:, tetra]
        codes = ((v >= level) * (1 << np.arange(4))).sum(axis=1)
        for code in range(1, 15):
            select = codes == code
            if not select.any():
                continue
            pp, vv = p[select], v[select]
            inside = [i for i in range(4) if code & (1 << i)]
            outside = [i for i in range(4) if not code & (1 << i)]

            def edge(a, b):
                t = (level - vv[:, a]) / (vv[:, b] - vv[:, a])
                return pp[:, a] + t[:, None] * (pp[:, b] - pp[:, a])

            if len(inside) == 2:
                a, b = inside
                c, d = outside
                q = np.stack((edge(a, c), edge(b, c), edge(b, d), edge(a, d)), axis=1)
                tris = np.stack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]), axis=1)
            else:
                single, others = (inside[0], outside) if len(inside) == 1 else (outside[0], inside)
                tris = np.stack([edge(single, j) for j in others], axis=1)[:, None]
            outward = pp[:, outside].mean(axis=1) - pp[:, inside].mean(axis=1)
            normal = np.cross(tris[:, :, 1] - tris[:, :, 0], tris[:, :, 2] - tris[:, :, 0])
            flip = (normal * outward[:, None]).sum(axis=-1) < 0
            tris[flip] = tris[flip][:, [0, 2, 1]]
            output.append(tris.reshape(-1, 3, 3))
    triangles = np.concatenate(output)
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    return triangles[area > 1e-8]


def _presentation_density(renderer, native):
    """Terrain density for the Cycles mesh of the one Redpine world, and the
    per-column weight of the change (``None`` when nothing changes).

    The policy renderer keeps voxel-sharp terraces. For presentation, hill and
    mountain slopes are relaxed into continuous rock with a little crag noise,
    so a peak no longer reads as stacked blocks. Only raised ground connected
    to a peak is touched. The graded course (roads, courtyards: height 29),
    every facility structure and every built block keep their exact surface. Collision and observations are unchanged; the result is a pure
    function of the fixed world.
    """
    density = renderer._density
    if not hasattr(native, "world_seed"):
        return density, None
    from scipy import ndimage
    from . import dressing
    from .landscape import _NATURAL
    from ..core import blocks as B
    from ..env import redpine_reference as W
    height, vox = renderer._height, native.world.vox
    slopes = ndimage.binary_propagation(height > 37, mask=height > 30)
    built = ((vox != B.AIR) & B.SOLID[vox] & ~_NATURAL[vox])[:, 28:].any(axis=1)
    # A structure is a footprint of several built columns. Lone blocks set on
    # a mountainside (hay tufts) must not hold a whole flank back.
    labels, count = ndimage.label(built)
    if count:
        built = (ndimage.sum(built, labels, np.arange(count + 1)) >= 6)[labels]
    keep = ndimage.binary_dilation(built, iterations=2)
    # Structures made of natural stone: gate columns and lintels, service
    # towers and their hearths, support plates, the stores dock and bay store.
    for (x, z), kinds in W.FACILITIES.items():
        keep[max(0, x - 7):x + 9, z + 4:z + 10] = True
        if "thermal" in kinds:
            keep[max(0, x - 3):x + 16, max(0, z - 5):z + 8] = True
        if "balance" in kinds:
            keep[x + 1:x + 13, max(0, z - 4):z + 7] = True
    for x0, z0, x1, z1 in (W.STORES, W.BAY_STORE):
        keep[max(0, x0 - 2):x1 + 3, max(0, z0 - 2):z1 + 3] = True
    slopes &= ~keep
    # Full strength right up to the foot of a slope: on a steep flank the outer
    # columns are most of what is seen. Level ground itself is never touched.
    weight = np.clip(ndimage.gaussian_filter(slopes.astype(np.float32), .8) * 2, 0, 1)
    weight[keep | (height <= 30)] = 0
    if not weight.any():
        return density, None
    core = density[1:-1, 1:-1, 1:-1]
    smooth = ndimage.gaussian_filter(core, (1.5, 1.1, 1.5), mode="nearest")
    xs, ys, zs = np.meshgrid(*(np.arange(n, dtype=np.float32) for n in core.shape), indexing="ij")
    crag = dressing.fbm(xs + .6 * ys, zs - .5 * ys, 5.5, octaves=3, salt=int(native.world_seed) & 0xFFFF) - .5
    w = weight[:, None, :]
    out = density.copy()
    out[1:-1, 1:-1, 1:-1] = core * (1 - w) + (smooth + .16 * crag) * w
    return out, weight


def _slope_colors(color, triangles, weight, salt):
    """Recolour relaxed slopes by slope and height instead of per voxel, so
    rock and turf follow the smooth surface and not the block grid."""
    from . import dressing
    p = triangles.mean(axis=1)
    n = _unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]))
    ix = np.clip(p[:, 0].astype(int), 0, weight.shape[0] - 1)
    iz = np.clip(p[:, 2].astype(int), 0, weight.shape[1] - 1)
    w = weight[ix, iz]
    touched = w > 0
    if not touched.any():
        return color
    q, up = p[touched], np.abs(n[touched, 1])
    broad = dressing.fbm(q[:, 0], q[:, 2], 14.0, octaves=3, salt=salt)
    fine = dressing.fbm(q[:, 0] + .7 * q[:, 1], q[:, 2] - .4 * q[:, 1], 2.6, octaves=2, salt=salt + 7)
    strata = .5 + .5 * np.sin(q[:, 1] * 1.9 + broad * 5.0)
    rock = (np.array((.36, .36, .35)) * (.86 + .3 * fine[:, None])
            + np.array((.06, .045, .02)) * strata[:, None] * .7 + np.array((.03, .02, .0)) * (broad[:, None] - .5))
    turf = np.array((.40, .53, .22)) * (.85 + .3 * broad[:, None]) + np.array((.05, .03, -.02)) * (fine[:, None] - .5)
    # Turf holds on gentle ground and thins out with height; cliffs stay rock.
    cover = np.clip((up - .66 + .16 * (fine - .5)) / .16, 0, 1) * np.clip((52 - q[:, 1] + 6 * (broad - .5)) / 8, 0, 1)
    mixed = rock * (1 - cover[:, None]) + turf * cover[:, None]
    out = color.copy()
    out[touched] = color[touched] * (1 - w[touched, None]) + mixed * w[touched, None]
    return out


def _voxel_faces(voxels, occupied):
    """Exposed faces only, retaining architecture and water boundaries."""
    from open_world_bench.render.meshes import _CUBE_V, _CUBE_F
    output, blocks = [], []
    for axis, sign, face in ((2, -1, 0), (2, 1, 1), (0, -1, 2),
                             (0, 1, 3), (1, 1, 4), (1, -1, 5)):
        neighbor = np.roll(occupied, -sign, axis=axis)
        boundary = [slice(None)] * 3
        boundary[axis] = -1 if sign == 1 else 0
        neighbor[tuple(boundary)] = False
        indices = np.argwhere(occupied & ~neighbor)
        if len(indices):
            faces = _CUBE_V[_CUBE_F[face * 2:face * 2 + 2]] + 0.5
            output.append((indices[:, None, None] + faces).reshape(-1, 3, 3))
            blocks.append(np.repeat(voxels[tuple(indices.T)], 2))
    if not output:
        return np.empty((0, 3, 3), np.float32), np.empty(0, np.uint8)
    return np.concatenate(output).astype(np.float32), np.concatenate(blocks)


def _water_surface(world):
    """Smooth water surface following the voxel water exactly where it is
    open to the air, with rounded outlines; it extends a cell into adjacent
    ground so shorelines meet the terrain without seams."""
    from scipy import ndimage
    from ..core import blocks as B
    water = world.vox == B.WATER
    if not water.any():
        return np.empty((0, 3, 3), np.float32)
    solid = B.SOLID[world.vox]
    extended = water.copy()
    for axis in (0, 2):
        for shift in (1, -1):
            extended |= np.roll(water, shift, axis=axis) & solid
    extended |= np.roll(water, 1, axis=1) & solid   # bed under the water
    lo = np.maximum(np.argwhere(extended).min(0) - 3, 0)
    hi = np.minimum(np.argwhere(extended).max(0) + 4, extended.shape)
    sub = extended[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    density = ndimage.gaussian_filter(np.pad(sub, 1), sigma=(0.8, 0.3, 0.8))
    triangles = _isosurface(density) + lo.astype(np.float32)
    # Sit a few centimetres below the physical top so flush banks never
    # share a plane with the water.
    triangles[..., 1] -= 0.06
    return triangles.astype(np.float32)


def _add_batch(scene, batch, faded=(), fade_triangles=None):
    """Export a batch grouped by material. Triangles whose object id is in
    ``faded`` (or selected by ``fade_triangles(triangles, ids)``) become
    separate occluder meshes the presentation fades for camera rays only."""
    triangles, colors, emission, ids = batch.finish()
    if len(triangles):
        normals = np.concatenate(getattr(batch, "smooth_normals", batch.normals))
        # Legacy primitives were shaded two-sided by the CPU rasterizer. Some
        # wind inward, which breaks ray-traced shading and glTF backface culling.
        # Each add() is one convex primitive or a planar patch. Orient convex
        # faces away from their local centre; authored normals take precedence.
        triangles, normals = triangles.copy(), normals.copy()
        start = 0
        for part in batch.verts:
            end = start + len(part)
            face = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
            authored = normals[start:end].mean(axis=1)
            outward = part.mean(axis=1) - part.reshape(-1, 3).mean(axis=0)
            reference = np.where(np.linalg.norm(authored, axis=1, keepdims=True) > 0, authored, outward)
            flip = (face * reference).sum(axis=1) < -1e-7
            triangles[start:end][flip] = part[flip][:, [0, 2, 1]]
            normals[start:end][flip] = normals[start:end][flip][:, [0, 2, 1]]
            start = end
        from open_world_bench.render.meshes import MATERIAL_NAMES
        material_ids=np.concatenate(batch.material_ids)
        fade=np.isin(ids, np.asarray(sorted(faded), np.int64)) if len(faded) else np.zeros(len(ids), bool)
        if fade_triangles is not None:
            fade|=fade_triangles(triangles, ids)
        for material_id in np.unique(material_ids):
            name=MATERIAL_NAMES[int(material_id)]
            for occluder in (False, True):
                mask=(material_ids==material_id)&(fade==occluder)
                if not mask.any():
                    continue
                label=("Faded occluders: " if occluder else "Characters and props: ")+name
                scene.add(label, triangles[mask], colors[mask], normals=normals[mask],
                          emission=emission[mask], material=name, occluder=occluder)


VIEWS = ("presentation", "chase", "first_person")

#: Sparshoal ``chase`` view: the orbit camera's boom shortened to this length
#: (metres from the shoulder pivot; the policy's orbit camera sits at 7 m).
SPARSHOAL_CHASE_DISTANCE = 5.0


def sparshoal_camera(native, view="presentation"):
    """Eye and target for a Sparshoal presentation view; never changes the env.

    ``presentation`` is the policy's own orbit camera. ``chase`` keeps that
    camera's direction and pivot but moves the eye in along the boom to
    :data:`SPARSHOAL_CHASE_DISTANCE`, so the traveler reads larger in walkthroughs;
    the shorter boom lies on the orbit camera's already-cleared line of sight.
    ``first_person`` puts the eye at the active character's eye height, looking
    level along the character's heading (its facing, not the freely orbiting
    camera yaw).
    """
    if view == "presentation":
        return native.cam.eye.copy(), native.cam.pivot.copy()
    if view == "chase":
        pivot = np.asarray(native.cam.pivot, np.float32).copy()
        boom = np.asarray(native.cam.eye, np.float32) - pivot
        length = float(np.linalg.norm(boom))
        scale = min(1.0, SPARSHOAL_CHASE_DISTANCE / length) if length > 1e-6 else 1.0
        return (pivot + boom * scale).astype(np.float32), pivot
    if view == "first_person":
        from open_world_bench.math3d import yaw_pitch_to_dir
        eye = (native.char.pos + np.array([0.0, native.cfg.character.eye_height, 0.0])).astype(np.float32)
        return eye, (eye + yaw_pitch_to_dir(native.char.yaw, 0.0)).astype(np.float32)
    raise ValueError(f"view must be one of {VIEWS}")


def _road_surface(island, terrain, step=2.0, lift=0.12):
    """Triangles and colours of the island's roads and square, draped on the terrain."""
    from open_world_bench.campaign_world import PLAZA_RADIUS, ROAD_COLOR, ROAD_EDGE, ROAD_WIDTH
    from . import dressing
    across = np.linspace(-1, 1, 7) * (ROAD_WIDTH / 2 + ROAD_EDGE * .5)
    grids = []
    for road in island.roads:
        seg = np.linalg.norm(np.diff(road, axis=0), axis=1)
        s = np.concatenate(((0,), np.cumsum(seg)))
        t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
        line = np.stack((np.interp(t, s, road[:, 0]), np.interp(t, s, road[:, 1])), 1)
        tangent = np.gradient(line, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        side = np.stack((-tangent[:, 1], tangent[:, 0]), 1)
        grids.append(line[:, None] + side[:, None] * across[None, :, None])
    if island.town is not None:
        angle = np.linspace(0, 2 * np.pi, 49)
        radius = np.linspace(0, PLAZA_RADIUS + ROAD_EDGE * .5, 7)
        centre = np.asarray(island.town) + (0.0, 3.0)
        grids.append(centre + np.stack((radius[:, None] * np.cos(angle), radius[:, None] * np.sin(angle)), -1))
    triangles = []
    for xz in grids:
        y = terrain.height_at(xz[..., 0], xz[..., 1]) + lift
        triangles.append(_grid_triangles(np.stack((xz[..., 0], y, xz[..., 1]), -1)))
    triangles = np.concatenate(triangles).astype(np.float32)
    p = triangles.mean(axis=1)
    grain = dressing.fbm(p[:, 0], p[:, 2], 3.0, octaves=3, salt=911)
    worn = dressing.fbm(p[:, 0], p[:, 2], 17.0, octaves=2, salt=912)
    color = np.asarray(ROAD_COLOR, np.float32) * (.86 + .2 * grain[:, None]) + np.array((.03, .02, 0)) * (worn[:, None] - .5)
    return triangles, color.astype(np.float32)


def _sparshoal(native, size, view="presentation"):
    from open_world_bench.render.soft_renderer import SoftRenderer
    from open_world_bench.render.style import BIOME_ALBEDO, sky_keys_at
    from open_world_bench.terrain import MEADOW, FOREST, CLIFF, SNOW, BEACH
    from open_world_bench.math3d import smoothstep

    world, terrain = native.world, native.world.terrain
    eye, target = sparshoal_camera(native, view)
    keys = sky_keys_at(world.time_of_day)
    lighting = dict(direction=world.sun_direction.tolist(), color=list(keys.sun),
                    strength=keys.sun_strength, sky=list(keys.zenith), horizon=list(keys.horizon))
    night = getattr(native, "presentation_night", None)
    if night is not None:
        # Presentation-only night: the simulated clock and the policy's
        # observations keep the world's own time of day.
        keys = sky_keys_at(float(night.get("time_of_day", 0.0)))
        moon = np.asarray(night.get("moon_direction", (.45, .62, -.64)), float)
        lighting = dict(direction=(moon / np.linalg.norm(moon)).tolist(), color=list(keys.sun),
                        strength=keys.sun_strength, sky=list(keys.zenith), horizon=list(keys.horizon))
    scene = SceneSnapshot(dict(version=1, environment="sparshoal", seed=native._episode_seed, view=view,
        time_of_day=float(world.time_of_day), coordinates="Y-up, metres", size=list(size),
        camera=dict(eye=eye.tolist(), target=target.tolist(), fov_y=native.cfg.camera.fov_y),
        lighting=lighting))
    if night is not None:
        scene.metadata["presentation_time_of_day"] = float(night.get("time_of_day", 0.0))
        scene.metadata["night_grade"] = dict(moon=float(night.get("moon", .55)), sky=float(night.get("sky", 1.6)),
                                             exposure=float(night.get("exposure", 1.6)))
        scene.metadata["night_sky"] = dict(stars=float(night.get("stars", 1.0)), seed=int(native._episode_seed))
    # Presentation-only coastal Cycles look (clouds, sunlit warmth, painterly fill).
    style = getattr(native, "presentation_style", {"name": "sparshoal"})
    if style is not None:
        scene.metadata["style"] = dict(style)
    # Regional presentation dressing (torii gates, stone lanterns, frost crags/ruins,
    # shrine courts, cobblestone town square, seamless camp roads); cached per island.
    layout = getattr(native, "presentation_layout", None)
    island = getattr(native, "island", None)
    if layout is None and island is not None and not getattr(native, "disable_presentation_layout", False):
        from . import dressing
        from open_world_bench.campaign_world import WORLD_VERSION
        key = ("sparshoal-island", WORLD_VERSION, round(float(island.scale), 3), dressing.SPARSHOAL_LAYOUT_VERSION)
        layout = dressing._cached(key, lambda: dressing.sparshoal_island_layout(native))
    axis = np.linspace(-terrain.cfg.size / 2, terrain.cfg.size / 2, terrain.cfg.resolution)
    x, z = np.meshgrid(axis, axis, indexing="ij")
    triangles = _grid_triangles(np.stack((x, terrain.height, z), axis=-1))
    p = triangles.mean(axis=1)
    normals = terrain.normal_at(p[:, 0], p[:, 2])
    slope = np.arccos(np.clip(normals[:, 1], -1, 1))
    wet = smoothstep(0.44, 0.66, terrain.moisture_at(p[:, 0], p[:, 2]))[:, None]
    color = BIOME_ALBEDO[MEADOW] * (1 - wet) + BIOME_ALBEDO[FOREST] * wet
    for weight, albedo in (
        (smoothstep(np.radians(26), np.radians(48), slope), BIOME_ALBEDO[CLIFF]),
        (smoothstep(terrain.cfg.snow_line - 28, terrain.cfg.snow_line + 2, p[:, 1])
         * np.clip(1 - slope / np.radians(52), 0, 1), BIOME_ALBEDO[SNOW]),
        (smoothstep(4.2, 0.6, p[:, 1]) * np.clip(1 - slope / np.radians(34), 0, 1), BIOME_ALBEDO[BEACH]),
    ):
        color = color * (1 - weight[:, None]) + albedo * weight[:, None]
    if hasattr(world, "campaign"):
        from open_world_bench.campaign_tasks import SUITE_VERSION
        from open_world_bench.campaign_world import sand_weight
        scene.metadata["campaign"] = dict(version=SUITE_VERSION, task=world.campaign.task,
            geography_scale=native.geography_scale, state_digest=native.state_digest(),
            active_seals=deepcopy(world.architecture.active()),
            closed_seals=deepcopy(world.architecture.closed()), island=native.island.metadata())
        # The desert is a region of the shared island, not a per-task recolour.
        weight = smoothstep(np.radians(28), np.radians(50), slope)[:, None]
        sand = np.array((.84, .69, .44)) * (1 - weight) + np.array((.62, .45, .30)) * weight
        dry = sand_weight(p[:, 0], p[:, 2], native.geography_scale)[:, None]
        color = color * (1 - dry) + sand * dry
    color = _sparshoal_terrain(color, p, terrain.cfg.snow_line)
    scene.add("Island terrain", triangles, color, smooth=True, material="terrain", blend=True)
    if layout is None and island is not None and getattr(island, "roads", ()):
        # Fallback when ground-detail dressing is disabled.
        scene.add("Roads", *_road_surface(island, terrain, lift=0.03), smooth=True, material="terrain")
    if world.architecture is not None:
        scene.metadata["architecture"] = dict(
            revision=1, collision="structural boxes; roofs are not traversal platforms",
            buildings=[b.metadata() for b in world.architecture.buildings])
    extent = terrain.cfg.size * 4
    plane = np.array([[[-extent, terrain.cfg.sea_level, -extent], [-extent, terrain.cfg.sea_level, extent]],
                      [[extent, terrain.cfg.sea_level, -extent], [extent, terrain.cfg.sea_level, extent]]])
    scene.add("Ocean", _grid_triangles(plane), (0.12, 0.62, 0.74), water=True)
    if layout is not None:
        from . import dressing
        scene.metadata["presentation_landscape"] = dressing.layout_summary(layout)
        scene.add_texture("ground_detail", layout.mask_image, **layout.mask)
        prototypes = []
        for k in range(dressing.CARPET_VARIANTS):
            vertices, colors, normals, _, _ = dressing.sparshoal_carpet_template(k)
            name = f"Meadow grass prototype {k}"
            scene.add(name, vertices, colors, normals=normals, material="foliage")
            scene.meshes[-1]["prototype"] = True
            prototypes.append(name)
        cover = dict(target="Island terrain", prototypes=prototypes, radius=46.0, density=14.0,
                     seed=int(world.cfg.seed), min_up=0.72, min_height=float(terrain.cfg.sea_level) + 1.5,
                     max_height=float(terrain.cfg.snow_line) - 18.0, clump_floor=0.38)
        if hasattr(world, "campaign"):
            cover["max_x"] = float(165.0 * native.geography_scale)
        scene.metadata["ground_cover"] = cover
    half = terrain.cfg.size / 2
    # Two-layer coastal mountain horizon (karst foothills + distant snow peaks).
    _add_ridges(scene, ("sparshoal-island-v2", int(world.cfg.seed)),
                [dict(center=(0, 0), half_extent=half, inner_gap=half * .36, depth=half * .85, floor=-14,
                      peak=185, gaps=True, shoreline=terrain.cfg.sea_level + .4, snow=160),
                 dict(center=(0, 0), half_extent=half, inner_gap=half * 1.05, depth=half * 1.7, floor=-12,
                      peak=360, gaps=False, snow=210)])
    scene.metadata["haze"] = dict(start=110.0, distance=1350.0, amount=.78)
    # Observation budgets must not reduce presentation geometry or vegetation.
    settings = replace(native.cfg.render, width=size[0], height=size[1],
                       draw_props=True, draw_entities=True,
                       # A caller that draws its own character sets ``presentation_hides_character``.
                       draw_character=view != "first_person" and not getattr(native, "presentation_hides_character", False),
                       ground_cover=layout is None,
                       prop_draw_distance=max(300, native.cfg.render.prop_draw_distance))
    forward = _unit(target - eye)
    from . import pose
    batch = SoftRenderer(settings)._build_meshes(
        world, native.char, eye, forward, batch=_presentation_batch(), full_detail=True,
        character_gesture=pose.sparshoal_gesture(native))     # the action just taken: presentation only
    faded = set()
    head = native.char.pos + np.array((0.0, 1.25, 0.0))
    third_person = view in ("presentation", "chase")
    if third_person:
        for n, entity in enumerate(world.entities.values()):
            if entity.alive and _occludes(eye, head, entity.pos[[0, 2]], entity.pos[1], 4.2, 0.85):
                faded.add(100 + n)
    if layout is not None:
        from . import dressing
        occludes = None
        if third_person:
            occludes = lambda xz, base, height, radius: _occludes(eye, head, xz, base, height, radius)
        scene.metadata["presentation_landscape"]["visible"] = dressing.emit_pieces(
            layout, batch, eye, forward, max_distance=380.0, near_detail=110.0, occludes=occludes)
        if island is not None and layout.kit is dressing.SPARSHOAL_KIT:
            from .sparshoal_scenery import ground_patches
            scene.metadata["presentation_landscape"]["visible"]["ground_patches"] = ground_patches(
                layout, island, batch, eye)
        faded.add(dressing.OBJ_FADED)
    lights = _sparshoal_point_lights(world, layout, eye)
    if lights:
        scene.metadata["point_lights"] = lights
    if faded:
        scene.metadata["faded_occluders"] = len(faded)
    _add_batch(scene, batch, faded)
    return scene


def _sparshoal_terrain(color, points, snow_line):
    """Vibrant painterly terrain variation: sunlit emerald meadows, crisp ice-white snow."""
    from .dressing import fbm
    broad = fbm(points[:, 0], points[:, 2], 62.0, 3, salt=91)[:, None]
    fine = fbm(points[:, 0], points[:, 2], 14.0, 2, salt=92)[:, None]
    out = color.copy()
    # Meadow & forest greens: lift sunlit patches toward golden-chartreuse, deepen valleys slightly.
    greenness = np.clip((color[:, 1] - color[:, 0]) * 4.0, 0.0, 1.0)[:, None]
    sunlit = np.array((.54, .78, .28), np.float32)
    deep = np.array((.26, .52, .22), np.float32)
    meadow_tint = deep * (1.0 - broad) + sunlit * broad
    out = out * (1.0 - 0.36 * greenness) + meadow_tint * (0.36 * greenness)
    # Alpine snow: subtle wind-swept blue shadow variation without dulling white brilliance.
    snow = np.clip((points[:, 1] - (snow_line - 24.0)) / 24.0, 0.0, 1.0)[:, None]
    ice_tint = np.array((.84, .91, .99), np.float32)
    out = out * (1.0 - 0.14 * snow * (1.0 - broad)) + ice_tint * (0.14 * snow * (1.0 - broad))
    return np.clip(out * (.95 + .10 * fine), 0.0, 1.0).astype(np.float32)


def _sparshoal_point_lights(world, layout, eye, max_distance=75.0):
    """Warm local Cycles lights on nearby campfires, glowing shrines, and lanterns."""
    eye = np.asarray(eye, float)
    lights = []
    for e in world.entities.values():
        if not e.alive:
            continue
        if float(np.linalg.norm((e.pos - eye)[[0, 2]])) > max_distance:
            continue
        role = getattr(e, "visual_role", "")
        if role == "campaign_campfire":
            lights.append(dict(pos=(float(e.pos[0]), float(e.pos[1]) + 1.1, float(e.pos[2])),
                               color=[1.0, 0.56, 0.20], power=650.0, radius=0.45))
        elif role == "campaign_spire":
            lights.append(dict(pos=(float(e.pos[0]), float(e.pos[1]) + 4.8, float(e.pos[2])),
                               color=[0.32, 0.84, 1.0], power=1400.0 if e.used else 550.0, radius=0.9))
        elif role == "campaign_quartz":
            lights.append(dict(pos=(float(e.pos[0]), float(e.pos[1]) + 1.2, float(e.pos[2])),
                               color=[1.0, 0.28, 0.16], power=320.0, radius=0.4))
        elif role == "campaign_ice" and not e.used:
            lights.append(dict(pos=(float(e.pos[0]), float(e.pos[1]) + 2.0, float(e.pos[2])),
                               color=[0.35, 0.85, 1.0], power=380.0, radius=0.6))
    if layout is not None:
        for piece in layout.pieces:
            if piece.kind not in ("stone_lantern", "street_lamp"):
                continue
            if float(np.linalg.norm(piece.xz - eye[[0, 2]])) > max_distance:
                continue
            y = float(layout.ground(np.array([piece.xz[0]]), np.array([piece.xz[1]]))[0])
            h = 3.15 if piece.kind == "street_lamp" else 1.75
            lights.append(dict(pos=(float(piece.xz[0]), y + h, float(piece.xz[1])),
                               color=[1.0, 0.78, 0.42], power=260.0 if piece.kind == "street_lamp" else 190.0,
                               radius=0.35))
    return lights[:24]


def _graded_meadow(color, points):
    """Presentation grading: deeper, less saturated grass with restrained variation."""
    from .dressing import fbm
    luminance = color @ np.array((.3, .55, .15))
    graded = (color * .82 + luminance[:, None] * .18) * .8
    variation = fbm(points[:, 0], points[:, 2], 55, 3, salt=91)[:, None]
    dry = np.array((.40, .41, .23))
    greenness = np.clip((color[:, 1] - color[:, 0]) * 4, 0, 1)[:, None]
    graded = graded * (1 - .35 * variation * greenness) + dry * .35 * variation * greenness
    return np.clip(graded * (.94 + .12 * fbm(points[:, 0], points[:, 2], 9, 2, salt=92))[:, None], 0, 1)


def _occludes(eye, head, center_xz, base_y, height, radius):
    """Whether a vertical cylinder blocks the camera's line to the character.

    Stops short of the character (t <= 0.72) so interactive fixtures the traveler
    is standing beside stay solid instead of turning ghostly."""
    t = np.linspace(.0, .72, 28)[:, None]
    line = eye + (head - eye) * t
    near = np.linalg.norm(line[:, [0, 2]] - np.asarray(center_xz), axis=1) < radius
    within = (line[:, 1] > base_y - .3) & (line[:, 1] < base_y + height)
    return bool(np.any(near & within))


_RIDGES = {}


def _add_ridges(scene, identity, layers):
    """Horizon ridges outside the walkable world; cached per world identity."""
    from .dressing import horizon_ridges
    from open_world_bench.render.meshes import MeshBatch
    key = (identity, repr(layers))
    if key not in _RIDGES:
        if len(_RIDGES) > 6:
            _RIDGES.clear()
        batch = MeshBatch()
        for n, layer in enumerate(layers):
            horizon_ridges(batch, identity=(identity, n), **layer)
        triangles, colors, _, _ = batch.finish()
        _RIDGES[key] = (triangles, colors, np.concatenate(batch.normals))
    triangles, colors, normals = _RIDGES[key]
    scene.add("Horizon ridges (presentation only)", triangles, colors, normals=normals, material="terrain")
    scene.metadata.setdefault("presentation_landscape", {})["horizon_layers"] = len(layers)


def weather_metadata(native):
    """The simulated weather a Cycles snapshot presents; see ``blender_scene.apply_weather``."""
    cl = native.elements.climate
    return dict(kind=cl.weather, flash=float(cl.flash), seconds=float(native.elapsed),
                seed=int(native._seed), wind=[float(v) for v in cl.wind])


def _redpine_terrain_colors(color, triangles, world):
    """Painterly Redpine terrain colour variation: sunlit Foothill meadows, crisp
    alpine snow, and warm sandstone/moss variation without altering voxels."""
    from .dressing import fbm
    p = triangles.mean(axis=1)
    broad = fbm(p[:, 0], p[:, 2], 36.0, 3, salt=311)[:, None]
    fine = fbm(p[:, 0], p[:, 2], 8.5, 2, salt=317)[:, None]
    out = color.copy()
    # Lift meadow greens into sunlit Foothill emerald-to-chartreuse sweeps.
    greenness = np.clip((color[:, 1] - color[:, 0]) * 3.8, 0.0, 1.0)[:, None]
    sunlit = np.array((0.48, 0.70, 0.23), np.float32)
    deep = np.array((0.23, 0.45, 0.17), np.float32)
    meadow_tint = deep * (1.0 - broad) + sunlit * broad
    out = out * (1.0 - 0.34 * greenness) + meadow_tint * (0.34 * greenness)
    # Keep frostcrown snow bright and crisp with subtle cool sky shadow.
    whiteness = np.clip((color.min(axis=1) - 0.72) / 0.18, 0.0, 1.0)[:, None]
    ice_tint = np.array((0.86, 0.92, 0.99), np.float32)
    out = out * (1.0 - 0.14 * whiteness * (1.0 - broad)) + ice_tint * (0.14 * whiteness * (1.0 - broad))
    return np.clip(out * (0.94 + 0.12 * fine), 0.0, 1.0).astype(np.float32)


def _redpine_presentation_meshes(renderer, world, eye, forward, entities, ticks):
    """Build Redpine presentation meshes using Redpine botanical trees & props.

    Policy observations keep ``renderer._meshes`` unchanged; Cycles replaces
    sphere-blob trees, cone campfires and sparse CPU grass with multi-branch
    botanical trees, realistic camp props and Geometry Nodes meadow grass."""
    from . import fixtures, models, redpine_assets as WA
    from ..core import blocks as B, noise as N
    from ..world import mainland

    class _RedpinePresentationBatch(models.ModelBatch):
        presentation_detail = True
        def ellipsoid(self, center, radii, color, yaw=0, obj_id=1, sides=8, rings=4):
            super().ellipsoid(center, radii, color, yaw, obj_id, max(sides, 18), max(rings, 8))
        def cone(self, base, radius, height, color, sides=7, obj_id=1, emissive=0, taper=0):
            super().cone(base, radius, height, color, max(sides, 16), obj_id, emissive, taper)
        def tube(self, start, end, radius, color, obj_id=1, end_radius=None, sides=6):
            super().tube(start, end, radius, color, obj_id, end_radius, max(sides, 12))
        def box(self, center, size, color, yaw=0.0, obj_id=1, emissive=0.0):
            if float(np.min(size)) < fixtures.MIN_THICKNESS:
                return super().box(center, size, color, yaw, obj_id, emissive)
            fixtures.rounded_box(self, center, size, color, yaw, obj_id, emissive)

    batch = _RedpinePresentationBatch()
    reach = min(renderer.cfg.max_dist, 135)
    reg_map = mainland.regions((world.size_x, world.size_z))

    def visible(p, radius=2, limit=reach):
        delta = np.asarray(p) - eye
        return np.linalg.norm(delta) < limit + radius and np.dot(delta, forward) > -radius

    for p, height, kind in renderer._trees:
        distance = float(np.linalg.norm(np.asarray(p) - eye))
        if distance < 52 or visible(np.asarray(p) + (0, height / 2, 0), height):
            ix = int(np.clip(p[0], 0, world.size_x - 1))
            iz = int(np.clip(p[2], 0, world.size_z - 1))
            reg = mainland.REGIONS[int(reg_map[ix, iz])]
            detail = 2 if distance < 34 else (1 if distance < 72 else 0)
            snowy = reg == "frostcrown" or world.get(ix, max(0, int(p[1]) - 1), iz) in (B.SNOW, B.SNOW_PACK)
            redpine_kind = kind
            if kind == "oak":
                h_u = float(N.hash_unit(np.array([ix]), np.array([iz]), 97)[0])
                if reg == "frostcrown":
                    redpine_kind = "frost_pine"
                elif reg == "shelf":
                    redpine_kind = "acacia"
                elif reg == "reedmere" and h_u < 0.65:
                    redpine_kind = "willow"
                elif h_u > 0.84:
                    redpine_kind = "autumn"
                elif h_u > 0.68:
                    redpine_kind = "birch"
            WA.redpine_tree(batch, p, height, redpine_kind, ("world-tree", ix, int(p[1]), iz),
                         detail=detail, snowy=snowy, sid=B.SEM_TREE)
    for x, y, z in renderer._props:
        p = (x + 0.5, y, z + 0.5)
        if visible(p):
            WA.redpine_prop(batch, world.get(x, y, z), p, ticks * 0.1, identity=(x, y, z))
    if renderer.cfg.entity_impostors:
        for e in entities or ():
            if visible(e["pos"], e.get("height", 2)):
                models.entity(batch, e, ticks * 0.1)
    return batch


def _redpine(native, size):
    from .landscape import LandscapeRenderer, _NATURAL
    from .camera import Camera, resolve_third_person
    from . import palette as P
    from ..core import blocks as B

    world, cfg, agent = native.world, native.cfg, native.agent
    from .models import PATROL_COAT, FREIGHT_COAT
    is_redpine = world.meta.get("theme") != "rivetcliff"
    settings = replace(cfg.render_cfg, width=size[0], height=size[1], quality="high")
    renderer = LandscapeRenderer(settings)
    renderer._prepare(world)
    eye = agent.pos + (0, cfg.sim_cfg.eye_height, 0)
    cam = Camera(eye, agent.yaw, agent.pitch)
    if hasattr(native, "presentation_camera"):
        camera_eye, camera_target = native.presentation_camera()
        direction = np.asarray(camera_target) - np.asarray(camera_eye)
        cam = Camera(np.asarray(camera_eye, np.float32),
                     float(np.arctan2(direction[2], direction[0])),
                     float(np.arctan2(direction[1], np.linalg.norm(direction[[0, 2]]))))
    elif cfg.render_cfg.third_person:
        cam = resolve_third_person(world, eye, agent.yaw, agent.pitch,
                                   cfg.render_cfg.cam_distance, cfg.render_cfg.cam_pitch_offset)
    forward = cam.basis()[0]
    keys = P.sky_colors(native.elements.climate.time, native.elements.climate.weather)
    fov_y = np.degrees(2 * np.arctan(np.tan(np.radians(cfg.render_cfg.fov) / 2) * size[1] / size[0]))
    scene = SceneSnapshot(dict(version=1, environment="redpine", seed=native._seed,
        time_of_day=float(native.elements.climate.time), coordinates="Y-up, metres", size=list(size),
        camera=dict(eye=cam.pos.tolist(), target=(cam.pos + forward).tolist(), fov_y=float(fov_y)),
        lighting=dict(direction=keys["sun"]["dir"].tolist(), color=keys["sun"]["color"].tolist(),
                      strength=keys["sun"]["intensity"], sky=keys["zenith"].tolist(), horizon=keys["horizon"].tolist()),
        weather=weather_metadata(native)))
    if is_redpine:
        style = getattr(native, "presentation_style", {"name": "redpine"})
        if style is not None:
            scene.metadata["style"] = dict(style)
    density, relaxed = _presentation_density(renderer, native)
    occupied = renderer._detail.vox != B.AIR
    if hasattr(native, "world_seed"):
        # The replacement gates cover two mesh sources. Moss-stone shafts
        # are in the padded density field, brick lintels in the voxel mesh.
        from . import dressing
        density = density.copy()
        core = density[1:-1, 1:-1, 1:-1]
        for lo, hi in dressing.redpine_hidden_voxels(native):
            region = tuple(slice(a, b + 1) for a, b in zip(lo, hi))
            occupied[region] = False
            core[region] = 0
    triangles = _isosurface(density)
    color = natural_terrain_colors(world.blocks_at, triangles)
    if relaxed is not None:
        color = _slope_colors(color, triangles, relaxed, int(native.world_seed) & 0xFFFF)
        scene.metadata["relaxed_slopes"] = dict(columns=int((relaxed > 0).sum()), collision=False, observation=False)
    if is_redpine:
        color = _redpine_terrain_colors(color, triangles, world)
    scene.add("Terrain with caves", triangles, color, smooth=True, material="terrain", blend=True)
    triangles, block = _voxel_faces(renderer._detail.vox, occupied)
    scene.add("Architecture", triangles, P.COLOR_F[block], material="stone")
    # Presentation grade for dusk, night and storms: atmospheric and clearly
    # readable like Redpine moonlit rainstorms. Policy observations are unaffected.
    sun_elevation = float(P.sky_colors(native.elements.climate.time)["sun"]["elevation"])
    weather_kind = native.elements.climate.weather
    if getattr(native, "presentation_kind", "") == "redpine_reference":
        if sun_elevation < 0.12 or weather_kind in ("rain", "storm"):
            k = float(np.clip((0.12 - sun_elevation) / 0.28, 0, 1))
            storm_lift = 0.45 if weather_kind == "storm" else (0.25 if weather_kind == "rain" else 0.0)
            scene.metadata["night_grade"] = dict(
                moon=1.0 + 2.4 * k,
                sky=1.0 + 3.8 * k + storm_lift * 1.4,
                exposure=0.82 * k + storm_lift * 0.45,
                tint=[0.64, 0.75, 1.0],
            )
            if sun_elevation < -0.02 and weather_kind == "clear":
                scene.metadata["night_sky"] = dict(stars=0.85, seed=int(native.world_seed))
    triangles = _water_surface(world)
    scene.add("Water", triangles, (0.16, 0.61, 0.66), smooth=True, water=True)
    scene.metadata["water_volume"] = True
    from . import creatures
    living = native.npcs.render_list(agent.pos)
    drawn = [e for e in living if e.get("kind") in creatures.DRAW or e.get("kind") in creatures.MONSTERS
             or e.get("kind") in ("bird", "fish", "frog")]
    pickups = native.gameplay.render_list()
    apples = [e for e in pickups if e.get("item") == "apple"]
    loose = native.bodies.render_list()
    entities = ([e for e in living if e not in drawn] + loose
                + [e for e in pickups if e.get("item") != "apple"])
    if world.meta.get("theme") == "rivetcliff":
        entities += native._extra_entities()
        scene.metadata["environment"] = "rivetcliff"
    if hasattr(native, "presentation_lights"):
        scene.metadata["point_lights"] = native.presentation_lights()
    riding = getattr(native, "riding", None)
    mounted = riding is not None and riding.mounted
    if cfg.render_cfg.third_person and not mounted:
        from . import pose          # action and movement poses: presentation only
        height = 1.75
        entities.append(dict(pos=tuple(agent.pos + (0, height / 2, 0)), radius=0.35, height=height,
            color=(PATROL_COAT if is_redpine else FREIGHT_COAT), semantic=B.SEM_SELF, yaw=agent.yaw,
            gliding=agent.gliding, phase=agent.distance_travelled * 2.5, pose=pose.of(native)))
    # Human figures get the finer presentation body (open_world_bench.render.figure).
    entities = [dict(e, fine=True) if isinstance(e, dict) else e for e in entities]
    # Box impostors are what a policy sees. The presentation draws the same
    # fixtures, at the same size and colour, as crafted forms (see fixtures).
    from . import fixtures
    boxes = [e for e in entities if fixtures.is_box(e)]
    non_boxes = [e for e in entities if not fixtures.is_box(e)]
    if is_redpine:
        batch = _redpine_presentation_meshes(renderer, world, cam.pos, forward, non_boxes, native.ticks)
    else:
        batch = renderer._meshes(world, cam.pos, forward, non_boxes, native.ticks)
    if settings.entity_impostors:
        for e in boxes:
            if np.linalg.norm(np.asarray(e["pos"]) - cam.pos) < 137 + e.get("height", 2):
                fixtures.box_entity(batch, e, loose=any(e is body for body in loose))
        scene.metadata["presentation_fixtures"] = dict(count=len(boxes), collision=False, observation=False)
    night = bool(native.elements.climate.is_night)
    seat = creatures.emit(batch, drawn, float(native.elapsed), night=night)
    if mounted and seat is not None and cfg.render_cfg.third_person:
        creatures.rider(batch, seat[0], seat[1], np.array((PATROL_COAT if is_redpine else FREIGHT_COAT)) / 255, agent.distance_travelled, fine=True)
    dens = {tuple(n.data["den"]) for n in native.npcs.npcs if n.alive and n.data.get("den")}
    for den in sorted(dens):
        if np.linalg.norm(np.asarray(den) - cam.pos) < 150:
            creatures.den(batch, den, ("den", int(native._seed)) + tuple(np.round(den, 1)))
    orchard = getattr(native, "orchard", None)
    if orchard is not None:
        for tree in orchard.trees:
            if tree["apples"] and np.linalg.norm(np.asarray(tree["trunk"]) - cam.pos) < 150:
                creatures.apples_on_tree(batch, tree, tree["apples"])
    for e in apples:
        creatures.apple(batch, np.asarray(e["pos"]) - (0, 0.45, 0))
    _redpine_landscape(scene, native, batch, cam.pos, forward)
    focus = agent.pos + np.array((0.0, 1.0, 0.0))
    fade = None
    if cfg.render_cfg.third_person or hasattr(native, "presentation_camera"):
        from .dressing import OBJ_FADED
        def fade(triangles, ids, eye=np.asarray(cam.pos, float), head=focus):
            # Foliage and props between the presentation camera and the traveler.
            centre = triangles.mean(axis=1).astype(float)
            line = head - eye
            t = np.clip(((centre - eye) @ line) / max(line @ line, 1e-9), 0, 1)
            near = np.linalg.norm(centre - (eye + t[:, None] * line), axis=1) < 2.2
            tall = np.isin(ids, (B.SEM_TREE, B.SEM_ROCK, B.SEM_STRUCTURE, 11))
            return (near & tall & (t > .02) & (t < .9)) | (ids == OBJ_FADED)
        scene.metadata["faded_occluders"] = "camera-to-traveler cylinder, camera rays only"
    _add_batch(scene, batch, fade_triangles=fade)
    if hasattr(native, "presentation_meshes"):
        batch = _presentation_batch()
        native.presentation_meshes(batch)
        _add_batch(scene, batch)
        scene.metadata["reference_task"] = native.task
    return scene


def _redpine_landscape(scene, native, batch, eye, forward):
    """Presentation landscape around voxel worlds; never collision or observation."""
    from . import dressing, redpine_assets as WA
    world = native.world
    half = max(world.size_x, world.size_z) / 2
    center = (world.size_x / 2, world.size_z / 2)
    sea = float(world.sea_level)
    # The one Redpine world keeps one horizon for every task and run.
    ridge_id = (("redpine-world", int(native.world_seed)) if hasattr(native, "world_seed")
                else (type(native).__name__, int(native._seed)))
    _add_ridges(scene, ("voxel",) + ridge_id + (world.size_x, world.size_z),
                [dict(center=center, half_extent=half, inner_gap=max(10, half * .12), depth=max(200, half * 2.5),
                      floor=sea - 6, peak=sea + max(55, half * .8), gaps=True, shoreline=sea + .4),
                 dict(center=center, half_extent=half, inner_gap=max(260, half * 3.2), depth=max(420, half * 5),
                      floor=sea - 4, peak=sea + max(170, half * 2.2), gaps=False, snow=sea + max(140, half * 1.8))])
    # Open sea around the square world (not under it: caves stay dry).
    far = half * 14
    x0, x1, z0, z1 = 0.0, float(world.size_x), 0.0, float(world.size_z)
    cx, cz = center
    quads = [((cx - far, cz - far), (x0, cz + far)), ((x1, cz - far), (cx + far, cz + far)),
             ((x0, cz - far), (x1, z0)), ((x0, z1), (x1, cz + far))]
    for (a, b), (c, d) in quads:
        plane = np.array([[[a, sea + .45, b], [a, sea + .45, d]], [[c, sea + .45, b], [c, sea + .45, d]]])
        scene.add("Open sea (presentation only)", _grid_triangles(plane), (0.16, 0.61, 0.66), water=True)
    scene.metadata["haze"] = dict(start=45.0, distance=max(520.0, half * 6), amount=.82)
    if hasattr(native, "world_seed"):   # the one Redpine world, with or without a course
        key = ("redpine-reference-redpine-v2", int(native.world_seed))
        layout = dressing._cached(key, lambda: dressing.redpine_reference_layout(native))
        scene.add_texture("ground_detail", layout.mask_image, **layout.mask)
        # Cycles Geometry Nodes windswept Foothill meadow grass & wildflowers (off roads & paving).
        prototypes = []
        for k in range(WA.REDPINE_CARPET_VARIANTS):
            vertices, colors, normals, _, _ = WA.redpine_carpet_template(k)
            name = f"Foothill grass prototype {k}"
            scene.add(name, vertices, colors, normals=normals, material="foliage")
            scene.meshes[-1]["prototype"] = True
            prototypes.append(name)
        scene.metadata["ground_cover"] = dict(
            target="Terrain with caves", prototypes=prototypes, radius=44.0, density=13.5,
            seed=int(native.world_seed), min_up=0.72, min_height=float(sea) + 1.2,
            max_height=40.5, clump_floor=0.38,
        )
        dressing.emit_pieces(layout, batch, eye, forward, max_distance=260, near_detail=65)
        dressing.redpine_course_trim(native, batch)
        dressing.redpine_structures(native, batch)
        summary = dressing.layout_summary(layout)
        scene.metadata["presentation_landscape"] = dict(scene.metadata.get("presentation_landscape", {}), **summary)


def capture_scene(env, *, width=960, height=540, view="presentation"):
    """Capture a reset Sparshoal or Redpine env, including a shared-framework env.

    This is a camera-specific presentation snapshot, not a complete savegame.
    It doesn't advance physics or replace the renderer used for observations.
    """
    from open_world_bench.env import OpenWorldEnv
    from ..env.redpine import RedpineEnv

    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
        raise ValueError("width and height must be positive integers")
    base = env.unwrapped
    native = getattr(base, "native", base)
    if getattr(native, "world", None) is None:
        raise gym.error.ResetNeeded("call reset() before exporting a scene")
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}")
    if isinstance(native, OpenWorldEnv):
        return _sparshoal(native, (width, height), view)
    if view != "presentation":
        raise ValueError("chase and first-person scene export are implemented for Sparshoal here; "
                         "Rivetcliff campaigns use owb.render.rivetcliff_campaign")
    # Deliberately exclude subclasses with extra scene content until adapted.
    from ..env.redpine_reference import RedpineReferenceEnv, RedpineWorldEnv
    from ..env.rivetcliff import RivetcliffEnv
    from ..env.rivetcliff_reference import RivetcliffReferenceEnv
    if type(native) in (RedpineEnv, RedpineWorldEnv, RedpineReferenceEnv, RivetcliffEnv, RivetcliffReferenceEnv):
        return _redpine(native, (width, height))
    raise ValueError("scene export currently supports sparshoal, redpine, and rivetcliff")


def export_scene(env, path, *, width=960, height=540, view="presentation"):
    return capture_scene(env, width=width, height=height, view=view).save(path)
