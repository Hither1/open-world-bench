"""Redpine Patrol inspired presentation assets for Wildlands Cycles renders.

Provides multi-branch botanical trees (Foothill oak, Akkala autumn oak, silver
birch, whorled highland/frost pine, marsh willow, sandstone-shelf acacia,
gnarled deadwood), lush windswept meadow grass and wildflower prototypes for
Blender Geometry Nodes instancing, realistic campfires, tripod cookpots,
leafy shrubs, helical thermal updraft wind ribbons, and regional Upland/ancient
architectural set pieces.

Presentation only: never collides, never enters policy observations, and keys
all variation to deterministic hashes of world/entity identity (never consuming
the simulation RNG).
"""
from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np

from open_world_bench.render.assets import STONE, BARK, FOLIAGE, METAL, CLOTH, SKIN
from open_world_bench.render.meshes import MeshBatch
from .fixtures import rounded_box


# Painterly Redpine Foothill palette
UPLAND_STONE = np.array((0.55, 0.52, 0.45), dtype=np.float32)
UPLAND_STONE_DARK = np.array((0.38, 0.36, 0.32), dtype=np.float32)
UPLAND_MOSS = np.array((0.30, 0.44, 0.20), dtype=np.float32)
RELAY_SLATE = np.array((0.23, 0.25, 0.29), dtype=np.float32)
RELAY_CYAN = np.array((0.99, 0.76, 0.39), dtype=np.float32)
RELAY_AMBER = np.array((0.96, 0.62, 0.16), dtype=np.float32)
FOOTHILL_TIMBER = np.array((0.40, 0.28, 0.17), dtype=np.float32)
FOOTHILL_TIMBER_DARK = np.array((0.25, 0.18, 0.11), dtype=np.float32)
FOOTHILL_BRONZE = np.array((0.56, 0.43, 0.21), dtype=np.float32)
FOOTHILL_IRON = np.array((0.18, 0.18, 0.19), dtype=np.float32)
FOOTHILL_CANVAS = np.array((0.86, 0.81, 0.68), dtype=np.float32)
FOOTHILL_TEAL = np.array((0.73, 0.24, 0.16), dtype=np.float32)
SANDSTONE_OCHRE = np.array((0.72, 0.56, 0.36), dtype=np.float32)
BASALT_DARK = np.array((0.22, 0.22, 0.25), dtype=np.float32)
SNOW_WHITE = np.array((0.92, 0.95, 0.99), dtype=np.float32)


def stable_rng(*identity):
    digest = hashlib.blake2s(repr(identity).encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _jitter(color, rng, spread=0.09):
    return np.clip(np.asarray(color, np.float32) * rng.uniform(1.0 - spread, 1.0 + spread, 3), 0.02, 0.98)


def _pack(batch):
    verts, cols, emis, _ = batch.finish()
    nrms = np.concatenate(getattr(batch, "smooth_normals", batch.normals)) if len(verts) else np.empty((0, 3, 3), np.float32)
    mats = np.concatenate(batch.material_ids) if len(verts) else np.empty(0, np.uint8)
    return verts, cols, nrms, mats, emis


def _add_leaves(batch, rng, center, extent, color, count, *, narrow=False, droop=0.0, sid=1):
    """Layered folded leaf clusters with open sky gaps and soft upward-biased normals."""
    local = np.random.default_rng(int(rng.integers(0, 2**32)))
    prev_mat = batch.current_material
    batch.current_material = FOLIAGE
    center = np.asarray(center, np.float32)
    extent = np.asarray(extent, np.float32)
    dirs = local.normal(size=(count, 3)).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    pts = center + dirs * extent * (local.uniform(0.24, 1.0, (count, 1)).astype(np.float32) ** 0.44)
    angles = local.uniform(0.0, 2.0 * np.pi, count).astype(np.float32)
    lengths = (local.uniform(0.22, 0.44, count) * (float(np.linalg.norm(extent)) ** 0.35)).astype(np.float32)
    pitch = local.uniform(-0.52 - droop, 0.42 - droop * 0.5, count).astype(np.float32)
    axis = np.stack((np.cos(angles), pitch, np.sin(angles)), axis=1) * lengths[:, None]
    side = np.stack((-np.sin(angles), np.zeros(count, np.float32), np.cos(angles)), axis=1)
    side *= lengths[:, None] * (0.20 if narrow else 0.46)
    fold = pts + np.array((0.0, 0.042, 0.0), np.float32)
    a, b, c, d = pts - axis, pts + side, pts + axis, pts - side
    tris = np.stack(
        (np.stack((a, b, fold), 1),
         np.stack((b, c, fold), 1),
         np.stack((c, d, fold), 1),
         np.stack((d, a, fold), 1)),
        axis=1,
    ).reshape(-1, 3, 3)
    # Sunlit crown gradient: upper leaves lift subtly warmer/brighter.
    height_lift = np.clip((pts[:, 1] - center[1]) / max(float(extent[1]), 0.25), -1.0, 1.0)
    tint = local.uniform(0.80, 1.18, (count, 1)).astype(np.float32) + 0.10 * height_lift[:, None]
    cols = np.clip(np.asarray(color, np.float32) * tint, 0.02, 0.96)
    nrm = dirs * 0.30 + np.array((0.0, 1.0, 0.0), np.float32)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    nrm = np.repeat(np.repeat(nrm[:, None, :], 4, axis=1).reshape(-1, 1, 3), 3, axis=1)
    batch.add(tris, np.repeat(cols, 4, axis=0), obj_id=sid, vertex_normals=nrm)
    batch.current_material = prev_mat


def _crag_rock(batch, rng, center, radii, base_color, *, moss=0.0, snow=0.0, sid=1):
    """Faceted, irregular layered rock mass with optional moss or snow cap."""
    prev_mat = batch.current_material
    batch.current_material = STONE
    c = np.asarray(center, np.float32)
    rx, ry, rz = (float(v) for v in radii)
    yaw = float(rng.uniform(0.0, 2.0 * np.pi))
    cy, sy = np.cos(yaw), np.sin(yaw)
    rot = np.array(((cy, 0.0, -sy), (0.0, 1.0, 0.0), (sy, 0.0, cy)), np.float32)
    # Distorted icosahedron-like faceted boulder built from latitude rings.
    rings = [(-1.0, 0.0), (-0.52, 0.88), (0.06, 1.02), (0.58, 0.78), (1.0, 0.0)]
    sides = 8
    ring_pts = []
    for ri, (vy, vr) in enumerate(rings):
        if vr == 0.0:
            pt = np.array((0.0, vy * ry, 0.0), np.float32)
            ring_pts.append([pt])
            continue
        pts = []
        for si in range(sides):
            a = si * (2.0 * np.pi / sides) + ri * 0.38
            warp = float(rng.uniform(0.76, 1.24))
            # Flatten bottom slightly so rock embeds firmly.
            y_off = vy * ry * (0.72 if vy < 0 else float(rng.uniform(0.86, 1.14)))
            pts.append(np.array((np.cos(a) * rx * vr * warp, y_off, np.sin(a) * rz * vr * warp), np.float32))
        ring_pts.append(pts)
    tris, cols = [], []
    base = np.asarray(base_color, np.float32)

    def push(p0, p1, p2):
        q0, q1, q2 = c + p0 @ rot.T, c + p1 @ rot.T, c + p2 @ rot.T
        n = np.cross(q1 - q0, q2 - q0)
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            return
        n = n / ln
        # Orient outward from center.
        if float(np.dot(n, (q0 + q1 + q2) / 3.0 - c)) < 0:
            q1, q2 = q2, q1
            n = -n
        col = _jitter(base, rng, 0.07)
        up = float(n[1])
        if snow > 0 and up > 0.56:
            t = np.clip((up - 0.56) / 0.25, 0.0, 1.0) * snow
            col = col * (1.0 - t) + SNOW_WHITE * t
        elif moss > 0 and up > 0.58:
            t = np.clip((up - 0.58) / 0.28, 0.0, 1.0) * moss
            col = col * (1.0 - t) + UPLAND_MOSS * t
        tris.append((q0, q1, q2))
        cols.append(col)

    # Bottom cap
    bot = ring_pts[0][0]
    for si in range(sides):
        push(bot, ring_pts[1][(si + 1) % sides], ring_pts[1][si])
    # Middle bands
    for ri in (1, 2):
        r0, r1 = ring_pts[ri], ring_pts[ri + 1]
        for si in range(sides):
            sj = (si + 1) % sides
            push(r0[si], r0[sj], r1[sj])
            push(r0[si], r1[sj], r1[si])
    # Top cap
    top = ring_pts[-1][0]
    for si in range(sides):
        push(ring_pts[-2][si], ring_pts[-2][(si + 1) % sides], top)
    if tris:
        batch.add(np.asarray(tris, np.float32), np.asarray(cols, np.float32), obj_id=sid)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# Multi-branch Redpine botanical trees (zero sphere blobs, zero stacked cones)
# ---------------------------------------------------------------------------

def redpine_tree(batch, pos, height, kind, identity, *, detail=2, snowy=False, sid=1):
    """Add a realistic multi-branch upland tree anchored into the slope."""
    rng = stable_rng("wildlands-redpine-tree", kind, identity)
    p = np.asarray(pos, np.float32)
    h = float(np.clip(height, 4.4, 11.0))
    prev_mat = batch.current_material

    if kind in ("pine", "frost_pine"):
        trunk_col = _jitter((0.27, 0.20, 0.14), rng, 0.08)
        leaf_col = _jitter(((0.15, 0.30, 0.19), (0.18, 0.34, 0.21), (0.13, 0.26, 0.18))[int(rng.integers(0, 3))], rng, 0.08)
        lean = rng.uniform(-0.20, 0.20, 2).astype(np.float32)
        h = max(h, 6.4)
    elif kind == "birch":
        trunk_col = _jitter((0.72, 0.70, 0.64), rng, 0.05)
        leaf_col = _jitter(((0.46, 0.62, 0.20), (0.58, 0.66, 0.22), (0.76, 0.64, 0.19))[int(rng.integers(0, 3))], rng, 0.08)
        lean = rng.uniform(-0.35, 0.35, 2).astype(np.float32)
    elif kind == "autumn":
        # Akkala-inspired fiery amber / crimson-gold oak
        trunk_col = _jitter((0.29, 0.22, 0.16), rng, 0.08)
        leaf_col = _jitter(((0.78, 0.36, 0.14), (0.86, 0.56, 0.16), (0.72, 0.26, 0.15))[int(rng.integers(0, 3))], rng, 0.08)
        lean = rng.uniform(-0.42, 0.42, 2).astype(np.float32)
    elif kind == "willow":
        trunk_col = _jitter((0.28, 0.24, 0.18), rng, 0.08)
        leaf_col = _jitter(((0.28, 0.44, 0.19), (0.34, 0.48, 0.22))[int(rng.integers(0, 2))], rng, 0.08)
        lean = rng.uniform(-0.48, 0.48, 2).astype(np.float32)
    elif kind == "acacia":
        trunk_col = _jitter((0.39, 0.31, 0.22), rng, 0.08)
        leaf_col = _jitter(((0.34, 0.44, 0.19), (0.42, 0.47, 0.21))[int(rng.integers(0, 2))], rng, 0.08)
        lean = rng.uniform(-0.55, 0.55, 2).astype(np.float32)
        h = min(h, 6.8)
    elif kind == "dead":
        trunk_col = _jitter((0.36, 0.32, 0.27), rng, 0.08)
        leaf_col = None
        lean = rng.uniform(-0.42, 0.42, 2).astype(np.float32)
    elif kind == "golden":
        trunk_col = _jitter((0.52, 0.46, 0.36), rng, 0.07)
        leaf_col = _jitter((0.84, 0.64, 0.18), rng, 0.08)
        lean = rng.uniform(-0.40, 0.40, 2).astype(np.float32)
    else:
        # Classic Foothill sunlit oak / broadleaf
        species = int(rng.integers(0, 4))
        trunk_col = _jitter(((0.29, 0.22, 0.15), (0.35, 0.28, 0.20), (0.25, 0.19, 0.13), (0.33, 0.24, 0.16))[species], rng, 0.08)
        leaf_col = _jitter(((0.24, 0.45, 0.15), (0.32, 0.51, 0.17), (0.19, 0.39, 0.15), (0.39, 0.54, 0.19))[species], rng, 0.08)
        lean = rng.uniform(-0.42, 0.42, 2).astype(np.float32)
        h = max(h, 5.2)

    batch.current_material = BARK
    base_r = (0.20 if kind == "birch" else 0.28) + 0.015 * h
    t_vals = (0.0, 0.24, 0.50, 0.76, 1.0)
    joints = [p + np.array((lean[0] * t * t, h * t, lean[1] * t * t), np.float32) for t in t_vals]
    # Root anchor skirt below ground so sloped trees never hover.
    batch.tube(p + (0.0, -0.75, 0.0), joints[0] + (0.0, 0.18, 0.0), base_r * 1.25, trunk_col * 0.85,
               obj_id=sid, end_radius=base_r * 1.05, sides=8)
    for i in range(4):
        r0 = base_r * (1.0 - 0.19 * i)
        r1 = base_r * (1.0 - 0.19 * (i + 1))
        batch.tube(joints[i], joints[i + 1], r0, _jitter(trunk_col, rng, 0.05),
                   obj_id=sid, end_radius=max(r1, 0.05), sides=8)
        if kind == "birch" and i < 3:
            # Dark horizontal birch bark lenticel rings.
            mid = joints[i] * 0.5 + joints[i + 1] * 0.5
            batch.tube(mid - (0.0, 0.04, 0.0), mid + (0.0, 0.04, 0.0), r0 * 0.94, (0.20, 0.19, 0.17), obj_id=sid, sides=8)

    # Flared surface roots gripping the ground.
    n_roots = 5 if detail >= 1 else 3
    for k in range(n_roots):
        a = k * (2.0 * np.pi / n_roots) + float(rng.uniform(-0.30, 0.30))
        reach = float(rng.uniform(0.65, 1.02)) * (base_r / 0.34)
        knee = p + np.array((np.cos(a) * reach * 0.52, 0.22, np.sin(a) * reach * 0.52), np.float32)
        foot = p + np.array((np.cos(a) * reach, -0.38, np.sin(a) * reach), np.float32)
        batch.tube(joints[0] + (0.0, 0.52, 0.0), knee, base_r * 0.40, trunk_col * 0.92, obj_id=sid, end_radius=base_r * 0.22, sides=6)
        batch.tube(knee, foot, base_r * 0.22, trunk_col * 0.82, obj_id=sid, end_radius=base_r * 0.07, sides=6)

    if kind in ("pine", "frost_pine"):
        is_snowy = snowy or kind == "frost_pine"
        tiers = 7 if detail >= 2 else 5
        leaf_n = 28 if detail >= 2 else 14
        for level in range(tiers):
            frac = level / max(tiers - 1, 1)
            y = h * (0.22 + 0.68 * frac)
            reach = max(0.60, (h - y) * 0.36 * (1.06 - 0.18 * frac))
            arms = 5 if level < tiers - 2 else 4
            for arm in range(arms):
                a = arm * (2.0 * np.pi / arms) + level * 1.18 + float(rng.uniform(-0.26, 0.26))
                start = p + np.array((lean[0] * (y / h) ** 2, y, lean[1] * (y / h) ** 2), np.float32)
                droop = -0.34 * (1.0 - frac) + float(rng.uniform(-0.16, 0.12))
                tip = start + np.array((np.cos(a) * reach, droop, np.sin(a) * reach), np.float32)
                batch.current_material = BARK
                batch.tube(start, tip, 0.072 * (1.1 - 0.5 * frac), trunk_col, obj_id=sid, end_radius=0.015, sides=6)
                for u in (0.48, 0.88):
                    c = start * (1.0 - u) + tip * u + np.array((0.0, 0.09, 0.0), np.float32)
                    _add_leaves(batch, rng, c, (reach * 0.45, 0.30, reach * 0.42),
                                leaf_col * (0.86 + 0.22 * frac), leaf_n, narrow=True, droop=0.24, sid=sid)
                    if is_snowy and frac > 0.22 and u > 0.7:
                        batch.current_material = STONE
                        batch.ellipsoid(c + (0.0, 0.16, 0.0), (reach * 0.28, 0.10, reach * 0.24), SNOW_WHITE,
                                        yaw=a, obj_id=sid, sides=8, rings=4)
        _add_leaves(batch, rng, joints[-1] + (0.0, 0.24, 0.0), (0.44, 0.76, 0.44),
                    leaf_col * 1.08, 30 if detail >= 2 else 15, narrow=True, sid=sid)
        batch.current_material = prev_mat
        return

    if kind == "dead":
        for k in range(5):
            a = k * 1.32 + float(rng.uniform(-0.3, 0.3))
            fork = joints[2] + np.array((0.0, float(rng.uniform(-0.3, 0.7)), 0.0), np.float32)
            reach = float(rng.uniform(1.0, 2.1))
            mid = fork + np.array((np.cos(a) * reach * 0.55, reach * 0.44, np.sin(a) * reach * 0.55), np.float32)
            tip = mid + np.array((np.cos(a + 0.45) * reach * 0.52, reach * 0.34, np.sin(a + 0.45) * reach * 0.52), np.float32)
            batch.tube(fork, mid, 0.10, trunk_col, obj_id=sid, end_radius=0.052, sides=6)
            batch.tube(mid, tip, 0.052, trunk_col * 0.90, obj_id=sid, end_radius=0.013, sides=5)
        batch.current_material = prev_mat
        return

    # Broadleaf / Birch / Autumn / Willow / Acacia / Golden
    n_boughs = 6 if detail < 2 else (8 if kind in ("acacia", "willow") else 7)
    spread = (2.7 if kind == "acacia" else 2.25) * (h / 6.6)
    leaf_per_bough = 82 if detail >= 2 else (44 if detail == 1 else 26)
    for k in range(n_boughs):
        a = k * 2.39996 + float(rng.uniform(-0.28, 0.28))
        radial = spread * float(rng.uniform(0.58, 1.15))
        y_end = h * float(rng.uniform(0.84, 1.02) if kind == "acacia" else rng.uniform(0.68, 1.02))
        fork = joints[2] + np.array((0.0, float(rng.uniform(-0.42, 0.50)), 0.0), np.float32)
        end = p + np.array((np.cos(a) * radial + lean[0], y_end, np.sin(a) * radial + lean[1]), np.float32)
        mid = fork * 0.45 + end * 0.55 + np.array((0.0, 0.24, 0.0), np.float32)
        batch.current_material = BARK
        batch.tube(fork, mid, 0.115, trunk_col, obj_id=sid, end_radius=0.065, sides=7)
        batch.tube(mid, end, 0.065, trunk_col, obj_id=sid, end_radius=0.016, sides=6)
        extent = np.array((1.24, 0.56 if kind == "acacia" else 0.80, 1.12), np.float32) * float(rng.uniform(0.82, 1.16))
        _add_leaves(batch, rng, end, extent, leaf_col * float(rng.uniform(0.88, 1.14)),
                    leaf_per_bough, narrow=(kind == "willow"), droop=0.35 if kind == "willow" else 0.06, sid=sid)
        if detail >= 2:
            twig = end + rng.uniform(-0.55, 0.55, 3).astype(np.float32) + np.array((0.0, 0.42, 0.0), np.float32)
            batch.current_material = BARK
            batch.tube(mid, twig, 0.032, trunk_col, obj_id=sid, end_radius=0.010, sides=5)
            _add_leaves(batch, rng, twig, (0.74, 0.54, 0.74), leaf_col * 1.08, 34, narrow=(kind == "willow"), sid=sid)
        if kind == "willow" and detail >= 1:
            # Hanging willow leaf fronds
            for drop_i in range(2):
                vt = end + np.array((rng.uniform(-0.4, 0.4), -0.1, rng.uniform(-0.4, 0.4)), np.float32)
                vlen = float(rng.uniform(1.3, 2.3))
                batch.current_material = FOLIAGE
                batch.tube(vt, vt - (0.0, vlen, 0.0), 0.04, leaf_col * 0.92, obj_id=sid, end_radius=0.012, sides=4)

    _add_leaves(batch, rng, joints[-1] + (0.0, 0.30, 0.0), (1.42, 0.62 if kind == "acacia" else 0.88, 1.42),
                leaf_col * 1.06, 72 if detail >= 2 else 30, narrow=(kind == "willow"), sid=sid)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# Redpine meadow grass & wildflower prototypes for Cycles Geometry Nodes carpet
# ---------------------------------------------------------------------------

WILDLANDS_CARPET_VARIANTS = 12


@lru_cache(maxsize=24)
def wildlands_carpet_template(variant):
    """Windswept Foothill meadow grass and wildflower clump for Blender instancing."""
    rng = np.random.default_rng(9413 + int(variant))
    batch = MeshBatch()
    batch.current_material = FOLIAGE
    hue = rng.uniform(0.0, 1.0)
    # Sunlit Redpine Foothill Field green with warm chartreuse tips and slight dry-straw accents.
    base = np.array((0.20, 0.38, 0.13)) * (1.0 - 0.25 * hue) + np.array((0.28, 0.42, 0.15)) * (0.25 * hue)
    tip = np.array((0.46, 0.66, 0.21)) * (1.0 - 0.30 * hue) + np.array((0.64, 0.68, 0.25)) * (0.30 * hue)
    # Consistent gentle Foothill breeze lean across blades in a clump.
    wind_dir = np.array((0.78, 0.0, 0.62), np.float32)
    n_blades = int(rng.integers(11, 17))
    for _ in range(n_blades):
        a = float(rng.uniform(0.0, 2.0 * np.pi))
        h = float(rng.uniform(0.14, 0.34))
        root = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.0, 0.20))
        radial = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.03, 0.11))
        lean = radial + wind_dir * float(rng.uniform(0.05, 0.14))
        side = np.array((-np.sin(a), 0.0, np.cos(a)), np.float32)
        w = float(rng.uniform(0.018, 0.032))
        p0 = root
        p1 = root + lean * 0.36 + np.array((0.0, h * 0.56, 0.0), np.float32)
        p2 = root + lean + np.array((0.0, h, 0.0), np.float32)
        b_col = np.clip(base * rng.uniform(0.88, 1.12), 0.02, 0.98)
        t_col = np.clip(tip * rng.uniform(0.90, 1.14), 0.02, 0.98)
        nrm = np.array((0.0, 1.0, 0.0), np.float32)
        batch.add([[p0 - side * w, p0 + side * w, p1 + side * w * 0.62],
                   [p0 - side * w, p1 + side * w * 0.62, p1 - side * w * 0.62]],
                  b_col, vertex_normals=np.tile(nrm, (2, 3, 1)))
        batch.add([[p1 - side * w * 0.62, p1 + side * w * 0.62, p2]],
                  t_col, vertex_normals=np.tile(nrm, (1, 3, 1)))
    # Wildflowers on roughly a third of clumps: Silent Princess blue, gold dandelion, crimson poppy, white daisy.
    if variant % 3 == 0:
        palettes = (
            (0.62, 0.88, 0.98),  # Silent Princess pale cyan-blue
            (0.96, 0.82, 0.24),  # Foothill golden dandelion
            (0.92, 0.34, 0.26),  # Warm crimson poppy
            (0.96, 0.95, 0.90),  # White meadow daisy
        )
        petal = np.asarray(palettes[(variant // 3) % len(palettes)], np.float32)
        for _ in range(int(rng.integers(1, 3))):
            a = float(rng.uniform(0.0, 2.0 * np.pi))
            root = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.02, 0.16))
            top = root + np.array((float(rng.uniform(-0.04, 0.04)), float(rng.uniform(0.24, 0.40)), float(rng.uniform(-0.04, 0.04))), np.float32)
            batch.tube(root, top, 0.006, (0.24, 0.46, 0.16), sides=4)
            for k in range(5):
                b = k * (2.0 * np.pi / 5.0)
                d = np.array((np.cos(b), 0.0, np.sin(b)), np.float32) * 0.048
                e = np.array((-np.sin(b), 0.0, np.cos(b)), np.float32) * 0.020
                batch.add([[top, top + d + e, top + d * 1.45],
                           [top, top + d * 1.45, top + d - e]],
                          np.clip(petal * rng.uniform(0.92, 1.06), 0.02, 0.98))
    batch.current_material = 0
    return _pack(batch)


# ---------------------------------------------------------------------------
# Realistic Redpine campfires, tripod cookpots, bushes, crystals & wind ribbons
# ---------------------------------------------------------------------------

def _flame_tongues(batch, center, scale, time, rng, sid=1):
    """Layered organic flame tongues + glowing ember bed + rising sparks."""
    c = np.asarray(center, np.float32)
    prev_mat = batch.current_material
    batch.current_material = 0
    # Glowing coal & ember mound at base
    batch.ellipsoid(c + (0.0, 0.05 * scale, 0.0), (0.28 * scale, 0.08 * scale, 0.28 * scale),
                    (0.95, 0.28, 0.06), obj_id=sid, sides=10, rings=5)
    # 7 curving tapered flame tongues (outer crimson-orange, mid amber, inner bright gold)
    specs = (
        (0.00, 0.00, 0.14, 0.78, (1.00, 0.84, 0.36), 2.4),
        (0.08, 0.06, 0.12, 0.62, (1.00, 0.56, 0.14), 2.0),
        (-0.09, 0.05, 0.11, 0.58, (1.00, 0.48, 0.12), 1.9),
        (0.04, -0.09, 0.11, 0.54, (0.98, 0.42, 0.10), 1.8),
        (-0.07, -0.08, 0.10, 0.50, (0.96, 0.34, 0.09), 1.7),
        (0.13, -0.02, 0.08, 0.42, (0.95, 0.32, 0.08), 1.6),
        (-0.12, 0.01, 0.08, 0.38, (0.95, 0.36, 0.10), 1.6),
    )
    for idx, (ox, oz, rad, h, col, em) in enumerate(specs):
        flick = 0.09 * np.sin(time * 5.2 + idx * 1.9)
        sway_x = 0.07 * np.sin(time * 3.8 + idx * 2.3)
        sway_z = 0.07 * np.cos(time * 4.1 + idx * 1.7)
        base = c + np.array((ox * scale, 0.05 * scale, oz * scale), np.float32)
        mid = base + np.array((sway_x * scale * 0.5, h * 0.48 * scale, sway_z * scale * 0.5), np.float32)
        tip = base + np.array((sway_x * scale, (h + flick) * scale, sway_z * scale), np.float32)
        # 5-sided curved flame spire
        sides = 5
        ang = np.arange(sides) * (2.0 * np.pi / sides) + idx * 0.7
        r_base = np.stack((np.cos(ang), np.zeros(sides), np.sin(ang)), axis=1).astype(np.float32) * (rad * scale)
        r_mid = r_base * 0.58
        b_ring = base + r_base
        m_ring = mid + r_mid
        tris = []
        for s in range(sides):
            sn = (s + 1) % sides
            tris.append((b_ring[s], b_ring[sn], m_ring[sn]))
            tris.append((b_ring[s], m_ring[sn], m_ring[s]))
            tris.append((m_ring[s], m_ring[sn], tip))
        batch.add(np.asarray(tris, np.float32), col, obj_id=sid, emissive=em)
    # Floating ember sparks
    for k in range(5):
        phase = (time * 0.9 + k * 0.21 + float(rng.uniform(0.0, 0.2))) % 1.0
        a = k * 1.3 + time * 1.4
        r = (0.08 + 0.18 * phase) * scale
        sp = c + np.array((np.cos(a) * r, (0.35 + 0.95 * phase) * scale, np.sin(a) * r), np.float32)
        batch.ellipsoid(sp, (0.022 * scale, 0.026 * scale, 0.022 * scale), (1.0, 0.72, 0.24),
                        obj_id=sid, sides=6, rings=3)
        batch.emissive[-1][:] = 2.2
    batch.current_material = prev_mat


def redpine_prop(batch, block, pos, time=0.0, identity=None):
    """High-detail Redpine presentation meshes for natural/camp voxel props."""
    from ..core import blocks as B
    p = np.asarray(pos, np.float32)
    rng = stable_rng("wildlands-prop", int(block), identity if identity is not None else tuple(np.round(p, 1)))
    prev_mat = batch.current_material

    if block == B.COOKPOT:
        sid = B.SEM_INTERACTIVE
        # Stone fire ring + glowing embers
        for k in range(9):
            a = k * (2.0 * np.pi / 9.0) + float(rng.uniform(-0.14, 0.14))
            _crag_rock(batch, rng, p + (np.cos(a) * 0.56, 0.09, np.sin(a) * 0.56),
                       (float(rng.uniform(0.13, 0.18)), float(rng.uniform(0.08, 0.13)), float(rng.uniform(0.12, 0.17))),
                       UPLAND_STONE_DARK, sid=sid)
        # Crossed firewood logs under the pot
        batch.current_material = BARK
        for a in (0.3, 1.4, 2.5):
            d = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * 0.42
            batch.tube(p - d + (0.0, 0.08, 0.0), p + d + (0.0, 0.14, 0.0), 0.055, (0.24, 0.16, 0.10), obj_id=sid, sides=7)
        _flame_tongues(batch, p + (0.0, 0.04, 0.0), 0.52, time, rng, sid=B.SEM_FIRE)
        # Wide hammered cast-iron cooking wok/cauldron suspended over embers
        batch.current_material = METAL
        batch.ellipsoid(p + (0.0, 0.44, 0.0), (0.50, 0.24, 0.50), (0.16, 0.17, 0.18), obj_id=sid, sides=18, rings=8)
        batch.tube(p + (0.0, 0.54, 0.0), p + (0.0, 0.60, 0.0), 0.52, (0.22, 0.22, 0.23), obj_id=sid, end_radius=0.50, sides=18)
        # Simmering hearty broth inside
        batch.current_material = 0
        batch.ellipsoid(p + (0.0, 0.55, 0.0), (0.44, 0.04, 0.44), (0.76, 0.50, 0.22), obj_id=sid, sides=14, rings=4)
        # Sturdy lashed timber tripod poles (iconic Redpine camp cooking pot silhouette)
        apex = p + np.array((0.0, 1.48, 0.0), np.float32)
        batch.current_material = BARK
        for k in range(3):
            a = k * (2.0 * np.pi / 3.0) + 0.4
            foot = p + np.array((np.cos(a) * 0.72, -0.04, np.sin(a) * 0.72), np.float32)
            tip = apex + np.array((-np.cos(a) * 0.18, 0.22, -np.sin(a) * 0.18), np.float32)
            batch.tube(foot, tip, 0.045, _jitter(FOOTHILL_TIMBER, rng, 0.08), obj_id=sid, end_radius=0.032, sides=7)
        # Rope lashing + iron chain holding the pot
        batch.current_material = CLOTH
        batch.tube(apex - (0.0, 0.08, 0.0), apex + (0.0, 0.08, 0.0), 0.085, (0.64, 0.52, 0.34), obj_id=sid, sides=10)
        batch.current_material = METAL
        for side in (-1, 1):
            batch.tube(apex - (0.0, 0.04, 0.0), p + (side * 0.46, 0.58, 0.0), 0.015, FOOTHILL_IRON, obj_id=sid, sides=6)

    elif block in (B.CAMPFIRE, B.CAMPFIRE_LIT):
        sid = B.SEM_INTERACTIVE
        # Irregular ring of weathered hearthstones
        for k in range(9):
            a = k * (2.0 * np.pi / 9.0) + float(rng.uniform(-0.16, 0.16))
            r = float(rng.uniform(0.42, 0.52))
            _crag_rock(batch, rng, p + (np.cos(a) * r, 0.08, np.sin(a) * r),
                       (float(rng.uniform(0.13, 0.18)), float(rng.uniform(0.08, 0.14)), float(rng.uniform(0.12, 0.17))),
                       UPLAND_STONE_DARK, sid=sid)
        # Charred crossed split logs arranged in a teepee/star hearth
        batch.current_material = BARK
        for k in range(5):
            a = k * (2.0 * np.pi / 5.0) + float(rng.uniform(-0.15, 0.15))
            outer = p + np.array((np.cos(a) * 0.44, 0.07, np.sin(a) * 0.44), np.float32)
            inner = p + np.array((-np.cos(a) * 0.08, 0.28 + float(rng.uniform(-0.04, 0.06)), -np.sin(a) * 0.08), np.float32)
            col = (0.18, 0.13, 0.10) if block == B.CAMPFIRE_LIT else _jitter(FOOTHILL_TIMBER, rng, 0.10)
            batch.tube(outer, inner, 0.068, col, obj_id=sid, end_radius=0.052, sides=7)
        if block == B.CAMPFIRE_LIT:
            _flame_tongues(batch, p + (0.0, 0.06, 0.0), 1.0, time, rng, sid=B.SEM_FIRE)

    elif block == B.BUSH:
        sid = B.SEM_PLANT
        # Woody forked stems + layered folded-leaf shrub clusters + occasional wild berries
        batch.current_material = BARK
        for k in range(4):
            a = k * (np.pi / 2.0) + float(rng.uniform(-0.35, 0.35))
            tip = p + np.array((np.cos(a) * 0.38, float(rng.uniform(0.32, 0.56)), np.sin(a) * 0.38), np.float32)
            batch.tube(p + (0.0, -0.05, 0.0), tip, 0.038, (0.28, 0.21, 0.14), obj_id=sid, end_radius=0.012, sides=5)
        leaf_col = _jitter((0.26, 0.45, 0.16), rng, 0.12)
        _add_leaves(batch, rng, p + (0.0, 0.42, 0.0), (0.64, 0.44, 0.62), leaf_col, 34, sid=sid)
        if rng.random() < 0.45:
            berry_col = (0.86, 0.18, 0.16) if rng.random() < 0.65 else (0.24, 0.36, 0.78)
            batch.current_material = 0
            for _ in range(5):
                a = float(rng.uniform(0.0, 6.28))
                r = float(rng.uniform(0.22, 0.48))
                batch.ellipsoid(p + (np.cos(a) * r, float(rng.uniform(0.32, 0.60)), np.sin(a) * r),
                                (0.045, 0.045, 0.045), berry_col, obj_id=sid, sides=6, rings=3)

    elif block in (B.FIRE, B.TORCH_WALL):
        sid = B.SEM_FIRE
        if block == B.TORCH_WALL:
            batch.current_material = BARK
            batch.tube(p, p + (0.0, 0.68, 0.0), 0.065, FOOTHILL_TIMBER_DARK, obj_id=sid, end_radius=0.052, sides=7)
            batch.current_material = METAL
            batch.tube(p + (0.0, 0.62, 0.0), p + (0.0, 0.76, 0.0), 0.09, FOOTHILL_IRON, obj_id=sid, end_radius=0.14, sides=8)
            _flame_tongues(batch, p + (0.0, 0.72, 0.0), 0.55, time, rng, sid=sid)
        else:
            _flame_tongues(batch, p + (0.0, 0.06, 0.0), 0.85, time, rng, sid=sid)

    elif block == B.CRYSTAL:
        sid = B.SEM_ORE
        # Dark rocky ore matrix + cluster of 6 angled hexagonal crystal shards
        _crag_rock(batch, rng, p + (0.0, 0.16, 0.0), (0.42, 0.24, 0.38), BASALT_DARK, sid=sid)
        batch.current_material = METAL
        for k in range(6):
            a = k * (2.0 * np.pi / 6.0) + float(rng.uniform(-0.25, 0.25))
            tilt = float(rng.uniform(0.18, 0.55)) if k > 0 else 0.06
            length = float(rng.uniform(0.55, 1.25)) if k == 0 else float(rng.uniform(0.38, 0.88))
            rad = float(rng.uniform(0.08, 0.15))
            base = p + np.array((np.cos(a) * 0.14, 0.14, np.sin(a) * 0.14), np.float32)
            tip = base + np.array((np.cos(a) * np.sin(tilt) * length, np.cos(tilt) * length, np.sin(a) * np.sin(tilt) * length), np.float32)
            col = _jitter((0.36, 0.84, 0.90), rng, 0.08)
            batch.tube(base, tip, rad, col, obj_id=sid, end_radius=0.012, sides=6)
            batch.emissive[-1][:] = 0.45

    elif block == B.VINE:
        sid = B.SEM_PLANT
        batch.current_material = BARK
        for side in (-1, 1):
            a0 = p + np.array((side * 0.18, 0.0, 0.0), np.float32)
            a1 = p + np.array((side * 0.14, 0.52, side * 0.06), np.float32)
            a2 = p + np.array((side * 0.10, 1.02, -side * 0.04), np.float32)
            batch.tube(a0, a1, 0.028, (0.28, 0.36, 0.16), obj_id=sid, end_radius=0.022, sides=5)
            batch.tube(a1, a2, 0.022, (0.28, 0.36, 0.16), obj_id=sid, end_radius=0.016, sides=5)
        _add_leaves(batch, rng, p + (0.0, 0.52, 0.0), (0.32, 0.46, 0.18), (0.28, 0.48, 0.16), 14, sid=sid)

    elif block == B.GLASS:
        batch.current_material = METAL
        rounded_box(batch, p + (0.0, 0.5, 0.0), (0.98, 0.98, 0.98), (0.51, 0.74, 0.78), obj_id=B.SEM_STRUCTURE)

    batch.current_material = prev_mat


def thermal_updraft(batch, x, y, z, elapsed, *, safe=True, active=True):
    """Carved stone/bronze vent grate + helical Redpine wind ribbons when heated."""
    prev_mat = batch.current_material
    # Circular carved ancient vent grate flush with the shaft floor.
    batch.current_material = STONE
    batch.tube((x, y + 0.02, z), (x, y + 0.14, z), 0.95, RELAY_SLATE, end_radius=0.88, sides=16)
    batch.current_material = METAL
    batch.tube((x, y + 0.13, z), (x, y + 0.17, z), 0.86, FOOTHILL_BRONZE, end_radius=0.84, sides=16)
    for k in range(6):
        a = k * (np.pi / 3.0)
        batch.tube((x + np.cos(a) * 0.82, y + 0.14, z + np.sin(a) * 0.82),
                   (x - np.cos(a) * 0.82, y + 0.14, z - np.sin(a) * 0.82), 0.032, FOOTHILL_IRON, sides=6)
    if not active:
        batch.current_material = prev_mat
        return
    # Rising swirling wind ribbons (crisp luminous sky-ivory/cyan when safe, fiery orange-red when hot).
    batch.current_material = 0
    if safe:
        col_a, col_b, glow = (0.76, 0.95, 0.98), (0.34, 0.86, 0.94), 0.85
    else:
        col_a, col_b, glow = (1.00, 0.52, 0.16), (0.94, 0.22, 0.08), 1.35
    n_streams = 3
    segs = 22
    h_total = 6.2
    for s in range(n_streams):
        phase = float(elapsed) * 1.45 + s * (2.0 * np.pi / n_streams)
        pts = []
        for i in range(segs + 1):
            u = i / segs
            yy = y + 0.35 + ((u + (float(elapsed) * 0.42 + s * 0.33)) % 1.0) * h_total
            # Use continuous non-wrapping u for clean helical ribbons that gently pulse upward
            yy = y + 0.35 + u * h_total
            ang = phase + u * 2.8 * np.pi
            rad = 0.48 + 0.36 * np.sin(u * np.pi)
            pts.append(np.array((x + np.cos(ang) * rad, yy, z + np.sin(ang) * rad), np.float32))
        # Build flat thin wind ribbon quads along the helix
        for i in range(segs):
            u = (i + 0.5) / segs
            w = 0.095 * np.sin(u * np.pi)
            if w < 0.012:
                continue
            p0, p1 = pts[i], pts[i + 1]
            col = tuple(col_a[k] * (1.0 - u) + col_b[k] * u for k in range(3))
            up_v = np.array((0.0, w, 0.0), np.float32)
            batch.add([[p0 - up_v, p1 - up_v, p1 + up_v],
                       [p0 - up_v, p1 + up_v, p0 + up_v]], col, emissive=glow)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# Regional Redpine dressing structures (ruins, ancient monoliths, reeds, crags)
# ---------------------------------------------------------------------------

def redpine_structure(batch, kind, seed):
    """Build one regional Redpine set-piece structure into ``batch``."""
    rng = np.random.default_rng(int(seed))
    prev_mat = batch.current_material

    if kind == "upland_ruin":
        # Mossy weathered Upland ruined archway with broken voussoirs & fallen rubble.
        base = _jitter(UPLAND_STONE, rng, 0.06)
        dark = base * 0.78
        span = float(rng.uniform(3.2, 4.0))
        h_left = float(rng.uniform(3.2, 4.2))
        h_right = float(rng.uniform(2.0, 3.6))
        batch.current_material = STONE
        for side, h in ((-1.0, h_left), (1.0, h_right)):
            px = side * span * 0.5
            rounded_box(batch, (px, 0.18, 0.0), (1.32, 0.44, 1.24), _jitter(dark, rng, 0.05), radius=0.05)
            # Ashlar stone courses
            y = 0.40
            while y < h - 0.15:
                ch = min(float(rng.uniform(0.46, 0.68)), h - y)
                w = float(rng.uniform(0.96, 1.08))
                rounded_box(batch, (px + rng.uniform(-0.03, 0.03), y + ch * 0.5, rng.uniform(-0.02, 0.02)),
                            (w, ch - 0.025, 0.96), _jitter(base, rng, 0.08), radius=0.04)
                y += ch
            rounded_box(batch, (px, h + 0.10, 0.0), (1.22, 0.22, 1.14), _jitter(dark, rng, 0.05), radius=0.05)
        # Broken semicircular stone voussoir arch springing from the taller pier.
        arch_r = span * 0.5
        arch_cy = min(h_left, h_right) + 0.15
        n_v = 11
        stop = n_v if abs(h_left - h_right) < 0.45 else int(rng.integers(5, 8))
        for k in range(stop):
            a = np.pi - (k + 0.5) * (np.pi / n_v)
            vx = np.cos(a) * arch_r
            vy = arch_cy + np.sin(a) * (arch_r * 0.78)
            rounded_box(batch, (vx, vy, 0.0), (0.58, 0.52, 0.92), _jitter(base, rng, 0.09), yaw=0.0, radius=0.04)
        # Fallen rubble stones & mossy ground cover at the base.
        for _ in range(int(rng.integers(3, 6))):
            _crag_rock(batch, rng, (float(rng.uniform(-span * 0.7, span * 0.7)), 0.18, float(rng.uniform(-1.3, 1.3))),
                       (float(rng.uniform(0.28, 0.58)), float(rng.uniform(0.18, 0.34)), float(rng.uniform(0.26, 0.50))),
                       base, moss=0.65)
        _add_leaves(batch, rng, (-span * 0.5, h_left * 0.72, 0.48), (0.65, 0.75, 0.32), UPLAND_MOSS * 1.1, 20)

    elif kind == "ancient_monolith":
        # Relay-inspired carved dark slate waystone with subtle glowing rune band.
        slate = _jitter(RELAY_SLATE, rng, 0.07)
        accent = RELAY_CYAN if rng.random() < 0.72 else RELAY_AMBER
        h = float(rng.uniform(3.4, 4.8))
        batch.current_material = STONE
        rounded_box(batch, (0.0, 0.18, 0.0), (1.85, 0.38, 1.85), slate * 0.85, radius=0.06)
        rounded_box(batch, (0.0, 0.48, 0.0), (1.42, 0.28, 1.42), slate * 0.95, radius=0.05)
        rounded_box(batch, (0.0, 0.62 + h * 0.45, 0.0), (1.02, h * 0.90, 0.86), slate, radius=0.06, taper=0.34)
        # Carved horizontal stone collars & recessed luminous filigree bands.
        for frac in (0.34, 0.64):
            yy = 0.62 + h * frac
            w = 1.02 * (1.0 - 0.34 * frac) + 0.06
            d = 0.86 * (1.0 - 0.34 * frac) + 0.06
            batch.current_material = METAL
            batch.box((0.0, yy, 0.0), (w + 0.02, 0.07, d + 0.02), accent, emissive=0.95)
            batch.current_material = STONE
            rounded_box(batch, (0.0, yy + 0.12, 0.0), (w + 0.08, 0.14, d + 0.08), slate * 1.12, radius=0.03)
        # Crown finial ring
        batch.current_material = STONE
        rounded_box(batch, (0.0, 0.62 + h * 0.94, 0.0), (0.68, 0.24, 0.58), slate * 1.08, radius=0.05)
        batch.current_material = METAL
        batch.ellipsoid((0.0, 0.62 + h * 1.08, 0.0), (0.14, 0.20, 0.14), accent, sides=10, rings=5)
        batch.emissive[-1][:] = 1.1

    elif kind == "wood_signpost":
        # Weathered oak roadside signpost with pitched cap and directional boards.
        wood = _jitter(FOOTHILL_TIMBER, rng, 0.08)
        dark = wood * 0.68
        batch.current_material = STONE
        for k in range(4):
            a = k * 1.57 + 0.3
            _crag_rock(batch, rng, (np.cos(a) * 0.26, 0.08, np.sin(a) * 0.26), (0.16, 0.11, 0.15), UPLAND_STONE_DARK, moss=0.4)
        batch.current_material = BARK
        batch.tube((0.0, -0.1, 0.0), (0.0, 2.55, 0.0), 0.11, dark, end_radius=0.095, sides=8)
        for idx, (yy, yaw_b) in enumerate(((2.15, 0.25), (1.78, -0.85))):
            c_y, s_y = np.cos(yaw_b), np.sin(yaw_b)
            rounded_box(batch, (c_y * 0.42, yy, s_y * 0.42), (0.98, 0.24, 0.07), _jitter(wood, rng, 0.08), yaw=yaw_b, radius=0.018)
        # Small pitched cap
        rounded_box(batch, (0.0, 2.62, 0.0), (0.42, 0.10, 0.42), dark * 0.85, radius=0.025)

    elif kind == "supply_camp":
        # Lashed crates, banded oak barrels, and firewood stack.
        wood = _jitter(FOOTHILL_TIMBER, rng, 0.08)
        batch.current_material = BARK
        # Two oak barrels with iron hoops
        for bx, bz, bh in ((-0.75, 0.25, 0.92), (-0.15, -0.62, 0.86)):
            batch.current_material = BARK
            batch.tube((bx, 0.0, bz), (bx, bh * 0.5, bz), 0.30, _jitter(wood, rng, 0.08), end_radius=0.35, sides=12)
            batch.tube((bx, bh * 0.5, bz), (bx, bh, bz), 0.35, _jitter(wood, rng, 0.08), end_radius=0.30, sides=12)
            batch.current_material = METAL
            for frac in (0.22, 0.78):
                batch.tube((bx, bh * frac - 0.025, bz), (bx, bh * frac + 0.025, bz), 0.34, FOOTHILL_IRON, sides=12)
        # Two timber supply crates
        batch.current_material = BARK
        rounded_box(batch, (0.68, 0.40, 0.18), (0.82, 0.80, 0.82), _jitter(wood * 1.15, rng, 0.08), yaw=0.22, radius=0.03)
        rounded_box(batch, (0.58, 1.05, 0.24), (0.56, 0.52, 0.56), _jitter(wood * 0.92, rng, 0.08), yaw=-0.35, radius=0.025)

    elif kind == "reeds_cluster":
        # Tall marsh reeds & dark-brown cattails for Reedmere and river edges.
        batch.current_material = FOLIAGE
        for k in range(int(rng.integers(14, 22))):
            a = float(rng.uniform(0.0, 2.0 * np.pi))
            r = float(rng.uniform(0.0, 1.15))
            h = float(rng.uniform(0.95, 1.75))
            lean = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.12, 0.38))
            base = np.array((np.cos(a) * r, -0.05, np.sin(a) * r), np.float32)
            mid = base + lean * 0.4 + (0.0, h * 0.55, 0.0)
            tip = base + lean + (0.0, h, 0.0)
            col = _jitter((0.28, 0.44, 0.18), rng, 0.14)
            batch.tube(base, mid, 0.022, col * 0.85, end_radius=0.016, sides=5)
            batch.tube(mid, tip, 0.016, col * 1.05, end_radius=0.006, sides=4)
            if k % 3 == 0:
                # Cattail seed head
                batch.current_material = BARK
                batch.tube(tip - (0.0, 0.28, 0.0), tip - (0.0, 0.06, 0.0), 0.036, (0.28, 0.17, 0.11), sides=6)
                batch.current_material = FOLIAGE

    elif kind == "sandstone_mesa":
        # Terraced golden-ochre sandstone outcrop for the NE shelf.
        tone = _jitter(SANDSTONE_OCHRE, rng, 0.07)
        h = float(rng.uniform(2.6, 4.6))
        w = float(rng.uniform(1.8, 3.0))
        _crag_rock(batch, rng, (0.0, h * 0.28, 0.0), (w, h * 0.56, w * 0.88), tone)
        _crag_rock(batch, rng, (w * 0.22, h * 0.62, -w * 0.12), (w * 0.66, h * 0.34, w * 0.58), tone * 1.08)
        for k in range(3):
            a = k * 2.1 + float(rng.uniform(-0.4, 0.4))
            _crag_rock(batch, rng, (np.cos(a) * w * 0.85, 0.42, np.sin(a) * w * 0.85),
                       (float(rng.uniform(0.6, 1.1)), float(rng.uniform(0.45, 0.85)), float(rng.uniform(0.55, 1.0))),
                       tone * 0.90)

    elif kind == "basalt_crag":
        # Jagged dark volcanic quarry crag for SE greywall.
        tone = _jitter(BASALT_DARK, rng, 0.08)
        h = float(rng.uniform(2.8, 5.2))
        w = float(rng.uniform(1.6, 2.8))
        _crag_rock(batch, rng, (0.0, h * 0.30, 0.0), (w, h * 0.65, w * 0.82), tone)
        for k in range(3):
            a = k * 2.15 + float(rng.uniform(-0.4, 0.4))
            sh = h * float(rng.uniform(0.32, 0.58))
            _crag_rock(batch, rng, (np.cos(a) * w * 0.72, sh * 0.24, np.sin(a) * w * 0.72),
                       (w * 0.52, sh * 0.50, w * 0.48), tone * float(rng.uniform(0.86, 1.14)))

    batch.current_material = prev_mat
