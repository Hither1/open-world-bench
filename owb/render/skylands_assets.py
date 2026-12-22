"""TotK-inspired presentation assets for Skylands Cycles renders.

Includes multi-branch botanical trees (broadleaf, conifer, golden sky birch),
Depths Lightroot sanctuaries, giant bioluminescent fungi, multi-shard Zonaite
crystal clusters, 24 biome-aware ground-cover prototypes, a Sky-layer cloud sea,
and carved Zonai stone-and-jade mechanisms/platforms/cores.

Pure presentation: never collides, never enters policy observations, and keys
all variation to deterministic hashes of world/entity identity (never consuming
the simulation RNG).
"""
from __future__ import annotations

import hashlib

import numpy as np

from open_world_bench.render.assets import STONE, BARK, FOLIAGE, METAL, CLOTH, SKIN
from open_world_bench.render.meshes import MeshBatch


# Signature Tears of the Kingdom inspired PBR material palette
ZONAI_STONE = np.array((0.62, 0.60, 0.52), dtype=np.float32)
ZONAI_STONE_DARK = np.array((0.40, 0.40, 0.35), dtype=np.float32)
ZONAI_GOLD = np.array((0.76, 0.60, 0.25), dtype=np.float32)
ZONAI_BRONZE = np.array((0.48, 0.37, 0.19), dtype=np.float32)
ZONAI_JADE = np.array((0.16, 0.78, 0.64), dtype=np.float32)
ZONAI_JADE_DARK = np.array((0.12, 0.42, 0.36), dtype=np.float32)
ZONAI_AMBER = np.array((0.92, 0.62, 0.18), dtype=np.float32)
DEPTHS_BASALT = np.array((0.14, 0.15, 0.19), dtype=np.float32)
DEPTHS_ROOT = np.array((0.20, 0.16, 0.15), dtype=np.float32)
LIGHTROOT_GLOW = np.array((0.96, 0.72, 0.34), dtype=np.float32)
DEPTHS_CYAN = np.array((0.22, 0.85, 0.82), dtype=np.float32)


def stable_rng(*identity):
    digest = hashlib.blake2s(repr(identity).encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _jitter(color, rng, spread=0.10):
    return np.clip(np.asarray(color, np.float32) * rng.uniform(1.0 - spread, 1.0 + spread), 0.02, 0.98)


def _add_leaves(batch, rng, center, extent, color, count, *, narrow=False, droop=0.0):
    """Layered folded leaf clusters with open sky gaps and upward-biased normals."""
    local = np.random.default_rng(int(rng.integers(0, 2**32)))
    prev_mat = batch.current_material
    batch.current_material = FOLIAGE
    center = np.asarray(center, np.float32)
    extent = np.asarray(extent, np.float32)
    dirs = local.normal(size=(count, 3)).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    pts = center + dirs * extent * (local.uniform(0.22, 1.0, (count, 1)).astype(np.float32) ** 0.42)
    angles = local.uniform(0.0, 2.0 * np.pi, count).astype(np.float32)
    lengths = (local.uniform(0.24, 0.46, count) * (float(np.linalg.norm(extent)) ** 0.36)).astype(np.float32)
    pitch = local.uniform(-0.55 - droop, 0.45 - droop * 0.5, count).astype(np.float32)
    axis = np.stack((np.cos(angles), pitch, np.sin(angles)), axis=1) * lengths[:, None]
    side = np.stack((-np.sin(angles), np.zeros(count, np.float32), np.cos(angles)), axis=1)
    side *= lengths[:, None] * (0.20 if narrow else 0.48)
    fold = pts + np.array((0.0, 0.045, 0.0), np.float32)
    a, b, c, d = pts - axis, pts + side, pts + axis, pts - side
    tris = np.stack(
        (np.stack((a, b, fold), 1),
         np.stack((b, c, fold), 1),
         np.stack((c, d, fold), 1),
         np.stack((d, a, fold), 1)),
        axis=1,
    ).reshape(-1, 3, 3)
    cols = np.clip(np.asarray(color, np.float32) * local.uniform(0.76, 1.24, (count, 1)).astype(np.float32), 0.02, 0.96)
    nrm = dirs * 0.28 + np.array((0.0, 1.0, 0.0), np.float32)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    nrm = np.repeat(np.repeat(nrm[:, None, :], 4, axis=1).reshape(-1, 1, 3), 3, axis=1)
    batch.add(tris, np.repeat(cols, 4, axis=0), vertex_normals=nrm)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# Multi-branch botanical trees (zero placeholder cones or sphere blobs)
# ---------------------------------------------------------------------------

def botanical_tree(batch, pos, height, kind, identity, detail=2):
    """Add a realistic multi-branch tree at ``pos`` (Y-up metres).

    Roots anchor 0.85 m below ``pos.y`` so trees on smoothed slopes never hover.
    """
    rng = stable_rng("skylands-tree", kind, identity)
    p = np.asarray(pos, np.float32)
    h = float(np.clip(height, 4.5, 11.5))
    prev_mat = batch.current_material

    if kind == "golden":
        # Great Sky Island signature tree: pale ivory/birch bark, sweeping arched limbs,
        # luminous golden-amber to honey-ochre canopy & delicate hanging moss.
        trunk_col = _jitter((0.66, 0.62, 0.54), rng, 0.08)
        leaf_palettes = (
            (0.86, 0.63, 0.16),
            (0.91, 0.72, 0.21),
            (0.82, 0.52, 0.15),
            (0.76, 0.64, 0.20),
        )
        leaf_col = _jitter(leaf_palettes[int(rng.integers(0, len(leaf_palettes)))], rng, 0.08)
        lean = rng.uniform(-0.55, 0.55, 2).astype(np.float32)
        h = max(h, 6.2)
    elif kind == "pine":
        trunk_col = _jitter((0.28, 0.21, 0.15), rng, 0.10)
        leaf_col = _jitter(((0.16, 0.30, 0.20), (0.19, 0.34, 0.22), (0.14, 0.26, 0.19))[int(rng.integers(0, 3))], rng, 0.09)
        lean = rng.uniform(-0.22, 0.22, 2).astype(np.float32)
        h = max(h, 7.0)
    elif kind == "dead":
        trunk_col = _jitter((0.34, 0.30, 0.25), rng, 0.10)
        leaf_col = None
        lean = rng.uniform(-0.45, 0.45, 2).astype(np.float32)
    else:
        species = int(rng.integers(0, 4))
        trunk_col = _jitter(((0.30, 0.22, 0.15), (0.37, 0.31, 0.23), (0.26, 0.20, 0.14), (0.33, 0.25, 0.17))[species], rng, 0.09)
        leaf_col = _jitter(((0.25, 0.42, 0.14), (0.34, 0.47, 0.17), (0.20, 0.36, 0.15), (0.42, 0.49, 0.18))[species], rng, 0.09)
        lean = rng.uniform(-0.45, 0.45, 2).astype(np.float32)
        h = max(h, 5.5)

    # Segmented curved trunk anchored into the slope below pos.y.
    batch.current_material = BARK
    base_r = 0.30 + 0.015 * h
    t_vals = (0.0, 0.24, 0.50, 0.76, 1.0)
    joints = [p + np.array((lean[0] * t * t, h * t, lean[1] * t * t), np.float32) for t in t_vals]
    # Subterranean anchor skirt so roots grip sloped terrain smoothly.
    batch.tube(p + (0.0, -0.85, 0.0), joints[0] + (0.0, 0.18, 0.0), base_r * 1.28, trunk_col * 0.85,
               end_radius=base_r * 1.05, sides=8)
    for i in range(4):
        r0 = base_r * (1.0 - 0.19 * i)
        r1 = base_r * (1.0 - 0.19 * (i + 1))
        batch.tube(joints[i], joints[i + 1], r0, _jitter(trunk_col, rng, 0.06), end_radius=max(r1, 0.055), sides=8)

    # Flared surface roots hugging the terrain downward.
    for k in range(5):
        a = k * (2.0 * np.pi / 5.0) + float(rng.uniform(-0.32, 0.32))
        reach = float(rng.uniform(0.68, 1.05)) * (base_r / 0.35)
        knee = p + np.array((np.cos(a) * reach * 0.55, 0.24, np.sin(a) * reach * 0.55), np.float32)
        foot = p + np.array((np.cos(a) * reach, -0.42, np.sin(a) * reach), np.float32)
        batch.tube(joints[0] + (0.0, 0.55, 0.0), knee, base_r * 0.42, trunk_col * 0.92, end_radius=base_r * 0.24, sides=6)
        batch.tube(knee, foot, base_r * 0.24, trunk_col * 0.80, end_radius=base_r * 0.08, sides=6)

    if kind == "pine":
        tiers = 7 if detail >= 2 else 5
        leaf_n = 34 if detail >= 2 else 18
        for level in range(tiers):
            frac = level / max(tiers - 1, 1)
            y = h * (0.20 + 0.68 * frac)
            reach = max(0.65, (h - y) * 0.36 * (1.05 - 0.20 * frac))
            arms = 5 if level < tiers - 2 else 4
            for arm in range(arms):
                a = arm * (2.0 * np.pi / arms) + level * 1.18 + float(rng.uniform(-0.28, 0.28))
                start = p + np.array((lean[0] * (y / h) ** 2, y, lean[1] * (y / h) ** 2), np.float32)
                droop = -0.35 * (1.0 - frac) + float(rng.uniform(-0.18, 0.14))
                tip = start + np.array((np.cos(a) * reach, droop, np.sin(a) * reach), np.float32)
                batch.current_material = BARK
                batch.tube(start, tip, 0.075 * (1.1 - 0.5 * frac), trunk_col, end_radius=0.015, sides=6)
                for u in (0.48, 0.88):
                    c = start * (1.0 - u) + tip * u + np.array((0.0, 0.10, 0.0), np.float32)
                    _add_leaves(batch, rng, c, (reach * 0.46, 0.32, reach * 0.42),
                                leaf_col * (0.86 + 0.24 * frac), leaf_n, narrow=True, droop=0.25)
        _add_leaves(batch, rng, joints[-1] + (0.0, 0.25, 0.0), (0.48, 0.80, 0.48),
                    leaf_col * 1.08, 38 if detail >= 2 else 18, narrow=True)
        batch.current_material = prev_mat
        return

    if kind == "dead":
        for k in range(5):
            a = k * 1.35 + float(rng.uniform(-0.3, 0.3))
            fork = joints[2] + np.array((0.0, float(rng.uniform(-0.3, 0.8)), 0.0), np.float32)
            reach = float(rng.uniform(1.1, 2.2))
            mid = fork + np.array((np.cos(a) * reach * 0.55, reach * 0.45, np.sin(a) * reach * 0.55), np.float32)
            tip = mid + np.array((np.cos(a + 0.4) * reach * 0.55, reach * 0.35, np.sin(a + 0.4) * reach * 0.55), np.float32)
            batch.tube(fork, mid, 0.11, trunk_col, end_radius=0.055, sides=6)
            batch.tube(mid, tip, 0.055, trunk_col * 0.9, end_radius=0.014, sides=5)
        batch.current_material = prev_mat
        return

    # Broadleaf or Golden Sky Tree: spreading multi-tier boughs + open folded-leaf crown.
    n_boughs = 8 if kind == "golden" else 7
    spread = (2.8 if kind == "golden" else 2.3) * (h / 6.8)
    leaf_per_bough = 105 if detail >= 2 else 42
    for k in range(n_boughs):
        a = k * 2.39996 + float(rng.uniform(-0.28, 0.28))
        radial = spread * float(rng.uniform(0.55, 1.15))
        y_end = h * float(rng.uniform(0.68, 1.04))
        fork = joints[2] + np.array((0.0, float(rng.uniform(-0.45, 0.55)), 0.0), np.float32)
        end = p + np.array((np.cos(a) * radial + lean[0], y_end, np.sin(a) * radial + lean[1]), np.float32)
        mid = fork * 0.45 + end * 0.55 + np.array((0.0, 0.32 if kind == "golden" else 0.18, 0.0), np.float32)
        batch.current_material = BARK
        batch.tube(fork, mid, 0.125, trunk_col, end_radius=0.070, sides=7)
        batch.tube(mid, end, 0.070, trunk_col, end_radius=0.018, sides=6)
        extent = np.array((1.28, 0.82, 1.12), np.float32) * float(rng.uniform(0.82, 1.18))
        if kind == "golden":
            extent *= np.array((1.18, 0.78, 1.18), np.float32)  # graceful layered umbrella
        _add_leaves(batch, rng, end, extent, leaf_col * float(rng.uniform(0.88, 1.14)),
                    leaf_per_bough + (30 if kind == "golden" else 0), narrow=False, droop=0.14 if kind == "golden" else 0.0)
        if detail >= 2:
            twig = end + rng.uniform(-0.65, 0.65, 3).astype(np.float32) + np.array((0.0, 0.48, 0.0), np.float32)
            batch.current_material = BARK
            batch.tube(mid, twig, 0.035, trunk_col, end_radius=0.010, sides=5)
            _add_leaves(batch, rng, twig, (0.78, 0.60, 0.78), leaf_col * 1.08, 44, narrow=False)
            if kind == "golden" and k % 2 == 0:
                # Hanging golden moss / vine tendril from outer sky boughs.
                batch.current_material = FOLIAGE
                v_top = end - np.array((0.0, 0.15, 0.0), np.float32)
                v_len = float(rng.uniform(1.1, 2.2))
                batch.tube(v_top, v_top - (0.0, v_len, 0.0), 0.032, (0.72, 0.60, 0.20), end_radius=0.008, sides=5)

    # Crown apex cluster.
    _add_leaves(batch, rng, joints[-1] + (0.0, 0.35, 0.0), (1.50, 0.92, 1.50), leaf_col * 1.06,
                92 if detail >= 2 else 34, narrow=False)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# Depths bioluminescent ecosystem: Lightroots, giant fungi & Zonaite crystals
# ---------------------------------------------------------------------------

def depths_lightroot_tree(batch, pos, height, identity):
    """Iconic TotK Depths Lightroot tree: gnarled obsidian roots flaring into
    a luminous golden-cyan canopy with hanging glowing root tendrils."""
    rng = stable_rng("depths-lightroot", identity)
    p = np.asarray(pos, np.float32)
    h = float(np.clip(height, 6.5, 13.0))
    prev_mat = batch.current_material

    # Intertwined braided trunk strands rising into an arched bulb.
    for k in range(5):
        a0 = k * (2.0 * np.pi / 5.0) + float(rng.uniform(-0.2, 0.2))
        a1 = a0 + 0.85
        r_foot = float(rng.uniform(1.6, 2.4))
        p0 = p + np.array((np.cos(a0) * r_foot, -0.4, np.sin(a0) * r_foot), np.float32)
        p1 = p + np.array((np.cos(a0 + 0.35) * 0.65, h * 0.35, np.sin(a0 + 0.35) * 0.65), np.float32)
        p2 = p + np.array((np.cos(a1) * 0.50, h * 0.72, np.sin(a1) * 0.50), np.float32)
        p3 = p + np.array((np.cos(a1 + 0.2) * (1.8 + 0.3 * (k % 2)), h * 0.96, np.sin(a1 + 0.2) * (1.8 + 0.3 * (k % 2))), np.float32)
        batch.current_material = BARK
        batch.tube(p0, p1, 0.32, _jitter(DEPTHS_ROOT, rng, 0.12), end_radius=0.22, sides=7)
        batch.tube(p1, p2, 0.22, _jitter(DEPTHS_ROOT, rng, 0.12), end_radius=0.16, sides=7)
        batch.tube(p2, p3, 0.16, _jitter(DEPTHS_ROOT, rng, 0.12), end_radius=0.06, sides=6)
        # Glowing Lightroot vein pulsing down the inner curve.
        batch.tube(p2, p3 - (0.0, 0.18, 0.0), 0.05, LIGHTROOT_GLOW, end_radius=0.025, sides=6)
        # Hanging luminous root filaments from the canopy tips.
        drop = float(rng.uniform(1.8, 3.4))
        batch.tube(p3, p3 - (0.0, drop, 0.0), 0.035, LIGHTROOT_GLOW, end_radius=0.012, sides=5)
        batch.cone(p3 - (0.0, drop + 0.22, 0.0), 0.11, 0.26, LIGHTROOT_GLOW, sides=6, emissive=1.8)

    # Central radiant heart-bulb cradled inside the braided roots.
    heart = p + np.array((0.0, h * 0.68, 0.0), np.float32)
    batch.current_material = STONE
    batch.ellipsoid(heart, (0.58, 0.82, 0.58), LIGHTROOT_GLOW * 0.9, sides=14, rings=7)
    for k in range(6):
        a = k * np.pi / 3.0
        off = np.array((np.cos(a) * 0.42, 0.0, np.sin(a) * 0.42), np.float32)
        batch.cone(heart + off - (0.0, 0.45, 0.0), 0.15, 0.90, LIGHTROOT_GLOW, sides=5, emissive=2.2)

    # Wide glowing umbrella crown woven above the Lightroot.
    crown = p + np.array((0.0, h * 0.94, 0.0), np.float32)
    _add_leaves(batch, rng, crown, (2.6, 0.75, 2.6), (0.34, 0.54, 0.48), 85, narrow=True, droop=0.25)
    batch.current_material = prev_mat


def depths_giant_mushroom(batch, pos, height, identity):
    """Sculpted giant bioluminescent Depths fungus with curved stalk, layered cap,
    and softly glowing underside gill ring."""
    rng = stable_rng("depths-mushroom", identity)
    p = np.asarray(pos, np.float32)
    h = float(np.clip(height, 2.2, 6.2))
    cap_r = h * float(rng.uniform(0.42, 0.60))
    lean = rng.uniform(-0.35, 0.35, 2).astype(np.float32) * (h * 0.22)
    prev_mat = batch.current_material

    palette = (
        ((0.18, 0.34, 0.44), (0.28, 0.86, 0.80)),
        ((0.30, 0.22, 0.46), (0.56, 0.52, 0.95)),
        ((0.36, 0.28, 0.22), (0.94, 0.66, 0.28)),
    )
    cap_col, gill_col = palette[int(rng.integers(0, len(palette)))]
    stalk_col = _jitter((0.32, 0.36, 0.38), rng, 0.10)

    # Curved 3-segment organic stalk anchored below ground.
    s0 = p + np.array((0.0, -0.35, 0.0), np.float32)
    s1 = p + np.array((lean[0] * 0.4, h * 0.42, lean[1] * 0.4), np.float32)
    s2 = p + np.array((lean[0], h * 0.82, lean[1]), np.float32)
    r_stem = max(0.14, h * 0.075)
    batch.current_material = BARK
    batch.tube(s0, s1, r_stem * 1.45, stalk_col * 0.85, end_radius=r_stem * 0.95, sides=10)
    batch.tube(s1, s2, r_stem * 0.95, stalk_col, end_radius=r_stem * 1.25, sides=10)

    # Sculpted umbrella cap (outer fluted dome + glowing gill underside).
    sides = 14
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    wobble = 1.0 + 0.09 * np.sin(angles * 3.0 + float(rng.uniform(0, 6.28)))
    rim_r = cap_r * wobble
    mid_r = cap_r * 0.58 * wobble
    rim = np.stack((s2[0] + np.cos(angles) * rim_r, np.full(sides, s2[1] - h * 0.04), s2[2] + np.sin(angles) * rim_r), 1)
    mid = np.stack((s2[0] + np.cos(angles) * mid_r, np.full(sides, s2[1] + h * 0.16), s2[2] + np.sin(angles) * mid_r), 1)
    apex = s2 + np.array((0.0, h * 0.26, 0.0), np.float32)
    batch.current_material = FOLIAGE
    for i in range(sides):
        j = (i + 1) % sides
        batch.quad(rim[i], rim[j], mid[j], mid[i], _jitter(cap_col, rng, 0.07))
        batch.add([[mid[i], mid[j], apex]], _jitter(cap_col, rng, 0.06))
        # Glowing underside gill wedge (emissive).
        batch.add([[rim[j], rim[i], s2 - np.array((0.0, h * 0.03, 0.0), np.float32)]], gill_col, emissive=0.9)

    # Luminous spore spots on the cap top.
    for k in range(5):
        a = k * 1.28 + float(rng.uniform(-0.2, 0.2))
        rr = cap_r * float(rng.uniform(0.28, 0.68))
        spot = s2 + np.array((np.cos(a) * rr, h * (0.20 - 0.15 * (rr / cap_r)), np.sin(a) * rr), np.float32)
        batch.ellipsoid(spot, (cap_r * 0.09, cap_r * 0.04, cap_r * 0.09), gill_col, sides=8, rings=4)
    batch.current_material = prev_mat


def crystal_cluster(batch, pos, identity, *, layer=0):
    """Multi-shard hexagonal Zonaite / luminous crystal formation on a rock base."""
    rng = stable_rng("crystal-cluster", layer, identity)
    p = np.asarray(pos, np.float32)
    prev_mat = batch.current_material

    # Dark fractured mineral matrix base.
    batch.current_material = STONE
    base_col = (0.13, 0.14, 0.18) if layer == 0 else (0.38, 0.40, 0.37)
    batch.ellipsoid(p + (0.0, 0.10, 0.0), (0.62, 0.26, 0.56), base_col, float(rng.uniform(0, 6.28)), sides=8, rings=4)

    # 5-7 angled prismatic shards radiating from the cluster core.
    glow_palettes = (
        (0.24, 0.86, 0.82),
        (0.20, 0.90, 0.68),
        (0.42, 0.78, 0.96),
    )
    shard_col = glow_palettes[int(rng.integers(0, len(glow_palettes)))]
    n_shards = int(rng.integers(5, 8))
    for k in range(n_shards):
        is_main = k == 0
        a = k * (2.0 * np.pi / max(n_shards - 1, 1)) + float(rng.uniform(-0.3, 0.3))
        tilt = 0.08 if is_main else float(rng.uniform(0.26, 0.62))
        length = float(rng.uniform(1.35, 2.15)) if is_main else float(rng.uniform(0.65, 1.35))
        rad = float(rng.uniform(0.18, 0.25)) if is_main else float(rng.uniform(0.10, 0.17))
        d = np.array((np.cos(a) * np.sin(tilt), np.cos(tilt), np.sin(a) * np.sin(tilt)), np.float32)
        base = p + np.array((np.cos(a) * 0.18, 0.05, np.sin(a) * 0.18), np.float32) * (0.0 if is_main else 1.0)
        mid = base + d * (length * 0.72)
        tip = base + d * length
        col = _jitter(shard_col, rng, 0.08)
        batch.tube(base, mid, rad, col * 0.68, end_radius=rad * 0.88, sides=6)
        # Faceted pointed glowing tip.
        side1 = np.cross(d, (0.0, 0.0, 1.0))
        if np.linalg.norm(side1) < 0.05:
            side1 = np.cross(d, (1.0, 0.0, 0.0))
        side1 = (side1 / np.linalg.norm(side1)).astype(np.float32)
        side2 = np.cross(d, side1).astype(np.float32)
        ring = [mid + (np.cos(i * np.pi / 3.0) * side1 + np.sin(i * np.pi / 3.0) * side2) * (rad * 0.88) for i in range(6)]
        for i in range(6):
            batch.add([[ring[i], ring[(i + 1) % 6], tip]], col, emissive=1.35 if is_main else 0.85)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# 24 Biome-differentiated ground-cover prototypes
# ---------------------------------------------------------------------------

def _curved_blade(batch, base, angle, height, width, arch, color, emissive=0.0):
    """Two-triangle arched grass/reed blade with constant upward normal
    (compatible with both instanced and baked full-world ground cover)."""
    fwd = np.array((np.cos(angle), 0.0, np.sin(angle)), np.float32)
    right = np.array((-fwd[2], 0.0, fwd[0]), np.float32) * (width * 0.5)
    b = np.asarray(base, np.float32)
    m = b + fwd * (arch * 0.36) + np.array((0.0, height * 0.56, 0.0), np.float32)
    t = b + fwd * arch + np.array((0.0, height, 0.0), np.float32)
    n = np.tile(np.array((0.0, 1.0, 0.0), np.float32), (2, 3, 1))
    batch.add(
        [[b - right, b + right, m + right * 0.6],
         [b - right, m + right * 0.6, t]],
        color,
        emissive=emissive,
        vertex_normals=n,
    )


def _blossom_star(batch, center, radius, color, emissive=0.0):
    """Two-triangle crossed diamond blossom with constant upward normal."""
    c = np.asarray(center, np.float32)
    r = float(radius)
    n = np.tile(np.array((0.0, 1.0, 0.0), np.float32), (2, 3, 1))
    a = c + (-r, 0.015, 0.0)
    b = c + (0.0, 0.025, r)
    d = c + (r, 0.015, 0.0)
    e = c + (0.0, 0.025, -r)
    batch.add([[a, b, d], [a, d, e]], color, emissive=emissive, vertex_normals=n)


def ground_cover_prototype(variant):
    """Build one of 24 distinct biome ground-cover prototypes (~20-24 tris each,
    even triangle count, single FOLIAGE material, constant upward normals).

    * 0..7   Surface meadow grass (variants 5..7 include Hyrule wildflowers)
    * 8..9   Highland dry ochre meadow tufts
    * 10..11 Marsh tall sedge & cattails
    * 12..19 Golden Sky Island meadow (17..19 include glowing Sundelion blossoms)
    * 20..23 Depths bioluminescent mini-mushrooms, cavern ferns & Brightbloom buds
    """
    rng = stable_rng("ground-cover-proto", int(variant))
    batch = MeshBatch()
    batch.current_material = FOLIAGE

    if variant < 8:
        base_col = np.array(((0.32, 0.49, 0.16), (0.38, 0.54, 0.19), (0.28, 0.44, 0.15))[variant % 3], np.float32)
        n_blades = 10 if variant < 5 else 8
        for k in range(n_blades):
            a = k * 2.39996 + float(rng.uniform(-0.25, 0.25))
            off = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.05, 0.27))
            h = float(rng.uniform(0.24, 0.54))
            _curved_blade(batch, off, a, h, 0.068, h * 0.52, _jitter(base_col, rng, 0.14))
        if variant >= 5:
            bloom_cols = ((0.96, 0.94, 0.86), (0.95, 0.80, 0.24), (0.42, 0.68, 0.96))
            bc = bloom_cols[variant - 5]
            for f in range(2):
                fa = f * 3.1 + float(rng.uniform(-0.4, 0.4))
                fp = np.array((np.cos(fa) * 0.16, 0.0, np.sin(fa) * 0.16), np.float32)
                fh = float(rng.uniform(0.38, 0.54))
                _curved_blade(batch, fp, fa, fh, 0.030, 0.06, (0.26, 0.44, 0.15))
                _blossom_star(batch, fp + (np.cos(fa) * 0.06, fh, np.sin(fa) * 0.06), 0.085, bc)

    elif variant < 10:
        base_col = np.array((0.55, 0.49, 0.22), np.float32)
        for k in range(10):
            a = k * 2.4 + float(rng.uniform(-0.3, 0.3))
            off = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.04, 0.24))
            h = float(rng.uniform(0.22, 0.44))
            _curved_blade(batch, off, a, h, 0.060, h * 0.65, _jitter(base_col, rng, 0.16))

    elif variant < 12:
        reed_col = np.array((0.24, 0.38, 0.16), np.float32)
        n_blades = 10 if variant == 10 else 8
        for k in range(n_blades):
            a = k * 2.2 + float(rng.uniform(-0.2, 0.2))
            off = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.05, 0.26))
            h = float(rng.uniform(0.58, 1.05))
            _curved_blade(batch, off, a, h, 0.062, h * 0.26, _jitter(reed_col, rng, 0.12))
        if variant == 11:
            # Two tall cattail stalks with dark brown heads.
            for c in range(2):
                ca = c * 3.0 + 0.5
                cp = np.array((np.cos(ca) * 0.12, 0.0, np.sin(ca) * 0.12), np.float32)
                _curved_blade(batch, cp, ca, 0.88, 0.032, 0.05, (0.28, 0.40, 0.18))
                _curved_blade(batch, cp + (0.0, 0.62, 0.0), ca, 0.26, 0.075, 0.01, (0.34, 0.18, 0.10))

    elif variant < 20:
        pal = ((0.76, 0.60, 0.18), (0.64, 0.55, 0.18), (0.84, 0.69, 0.22), (0.56, 0.52, 0.19))
        base_col = np.array(pal[(variant - 12) % 4], np.float32)
        n_blades = 10 if variant < 17 else 8
        for k in range(n_blades):
            a = k * 2.39996 + float(rng.uniform(-0.25, 0.25))
            off = np.array((np.cos(a), 0.0, np.sin(a)), np.float32) * float(rng.uniform(0.05, 0.28))
            h = float(rng.uniform(0.28, 0.60))
            _curved_blade(batch, off, a, h, 0.068, h * 0.55, _jitter(base_col, rng, 0.12))
        if variant >= 17:
            # Radiant golden Sundelion-style sky blossoms (emissive).
            for f in range(2):
                fa = f * 2.8 + 0.4
                fp = np.array((np.cos(fa) * 0.14, 0.0, np.sin(fa) * 0.14), np.float32)
                _curved_blade(batch, fp, fa, 0.48, 0.032, 0.05, (0.50, 0.54, 0.22))
                _blossom_star(batch, fp + (np.cos(fa) * 0.05, 0.48, np.sin(fa) * 0.05), 0.11,
                              (0.98, 0.86, 0.34), emissive=0.65)

    else:
        # Depths bioluminescent mini-mushrooms, dark cavern ferns & Brightbloom buds.
        if variant in (20, 21):
            glow = DEPTHS_CYAN if variant == 20 else np.array((0.64, 0.52, 0.96), np.float32)
            for k in range(3):
                a = k * 2.1 + float(rng.uniform(-0.2, 0.2))
                mp = np.array((np.cos(a) * 0.16, 0.0, np.sin(a) * 0.16), np.float32)
                mh = float(rng.uniform(0.20, 0.40))
                mr = mh * 0.52
                _curved_blade(batch, mp, a, mh, mr * 0.36, 0.04, (0.24, 0.28, 0.32))
                _blossom_star(batch, mp + (np.cos(a) * 0.04, mh, np.sin(a) * 0.04), mr, glow, emissive=1.15)
        else:
            for k in range(8):
                a = k * (2.0 * np.pi / 8.0) + float(rng.uniform(-0.2, 0.2))
                h = float(rng.uniform(0.24, 0.48))
                _curved_blade(batch, (0.0, 0.0, 0.0), a, h, 0.088, h * 0.82, _jitter((0.12, 0.28, 0.26), rng, 0.14))
            if variant == 23:
                _blossom_star(batch, (0.0, 0.28, 0.0), 0.11, LIGHTROOT_GLOW, emissive=1.1)
    return batch


# ---------------------------------------------------------------------------
# Sky-layer cloud sea & floating island rock debris (presentation-only)
# ---------------------------------------------------------------------------

def sky_cloud_sea_mesh(center, half_extent, y_base, identity, *, holes=()):
    """Multi-tier wispy cloud sea around ``y_base`` separating Sky from Surface.

    Leaves clear openings around ``holes`` (vertical shafts/lifts) so descent
    and ascent corridors stay crisp.
    """
    rng = stable_rng("sky-cloud-sea", identity)
    cx, cz = float(center[0]), float(center[1])
    span = float(half_extent) * 2.15
    tris = []
    cols = []
    # Two softly undulating cloud strata at slightly different altitudes.
    for tier, (dy, grid_n, tint) in enumerate((
        (0.0, 48, np.array((0.92, 0.94, 0.98), np.float32)),
        (5.5, 40, np.array((0.98, 0.97, 0.94), np.float32)),
    )):
        xs = np.linspace(cx - span, cx + span, grid_n)
        zs = np.linspace(cz - span, cz + span, grid_n)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        gy = (y_base + dy
              + 2.8 * np.sin(gx * 0.009 + tier * 1.7) * np.cos(gz * 0.008 - tier)
              + 1.4 * np.sin((gx + gz) * 0.017 + float(rng.uniform(0, 6.28))))
        pts = np.stack((gx, gy, gz), axis=-1).astype(np.float32)
        a, b, c, d = pts[:-1, :-1], pts[:-1, 1:], pts[1:, 1:], pts[1:, :-1]
        quad_center = (a + b + c + d) * 0.25
        keep = np.ones(quad_center.shape[:2], bool)
        for hx, hz, hr in holes:
            keep &= (quad_center[..., 0] - hx) ** 2 + (quad_center[..., 2] - hz) ** 2 > hr * hr
        t1 = np.stack((a[keep], b[keep], c[keep]), axis=1)
        t2 = np.stack((a[keep], c[keep], d[keep]), axis=1)
        tier_tris = np.concatenate((t1, t2), axis=0)
        tris.append(tier_tris)
        cols.append(np.broadcast_to(tint, (len(tier_tris), 3)).copy())
    return np.concatenate(tris, axis=0), np.concatenate(cols, axis=0)


def sky_island_underside_dressing(batch, center_xz, top_y, rx, rz, depth, identity):
    """Hanging fractured stalactites, orbiting sky boulders and vines below a sky island."""
    rng = stable_rng("sky-underside", identity)
    cx, cz = float(center_xz[0]), float(center_xz[1])
    prev_mat = batch.current_material

    # Orbiting fractured floating stone debris chunks around the island skirt.
    for k in range(10):
        a = k * (2.0 * np.pi / 10.0) + float(rng.uniform(-0.25, 0.25))
        dist = float(rng.uniform(1.06, 1.38))
        px = cx + np.cos(a) * rx * dist
        pz = cz + np.sin(a) * rz * dist
        py = top_y - float(rng.uniform(4.0, depth * 0.92))
        sr = float(rng.uniform(1.4, 3.8))
        batch.current_material = STONE
        col = _jitter(ZONAI_STONE, rng, 0.14)
        batch.ellipsoid((px, py, pz), (sr, sr * 0.65, sr * 0.85), col, float(rng.uniform(0, 6.28)), sides=7, rings=4)
        batch.cone((px, py - sr * 1.1, pz), sr * 0.72, sr * 1.2, col * 0.82, sides=6)

    # Hanging mossy stone stalactites & trailing golden-green sky vines under the rim.
    for k in range(12):
        a = k * (2.0 * np.pi / 12.0) + float(rng.uniform(-0.2, 0.2))
        rad = float(rng.uniform(0.76, 0.96))
        px = cx + np.cos(a) * rx * rad
        pz = cz + np.sin(a) * rz * rad
        drop_y = top_y - float(rng.uniform(3.5, 8.5))
        v_len = float(rng.uniform(6.0, 14.0))
        batch.current_material = FOLIAGE
        vcol = _jitter((0.36, 0.48, 0.19), rng, 0.15)
        batch.tube((px, drop_y, pz), (px + float(rng.uniform(-0.5, 0.5)), drop_y - v_len, pz + float(rng.uniform(-0.5, 0.5))),
                   0.12, vcol, end_radius=0.03, sides=5)
    batch.current_material = prev_mat


# ---------------------------------------------------------------------------
# Zonai-inspired carved mechanisms, hover platforms, cores & beacons
# ---------------------------------------------------------------------------

def zonai_control_terminal(batch, pos, *, done=False, identity="ctrl"):
    """Carved Zonai stone-and-bronze pedestal with inlaid jade ring, floating
    glyph crystal and ceremonial activation lever. Replaces plain 2-box posts."""
    q = np.asarray(pos, np.float32)
    base_y = float(q[1]) - 1.2
    prev_mat = batch.current_material
    accent = ZONAI_JADE if done else ZONAI_AMBER
    glow = 1.6 if done else 1.1

    # Stepped chamfered limestone plinth.
    batch.current_material = STONE
    batch.box((q[0], base_y + 0.08, q[2]), (1.06, 0.16, 0.96), ZONAI_STONE_DARK)
    batch.box((q[0], base_y + 0.22, q[2]), (0.86, 0.14, 0.78), ZONAI_STONE)
    # Fluted tapered altar shaft.
    batch.box((q[0], base_y + 0.72, q[2]), (0.64, 0.88, 0.58), ZONAI_STONE)
    # Recessed dark jade relief panels on the four faces.
    for dx in (-0.33, 0.33):
        batch.box((q[0] + dx, base_y + 0.72, q[2]), (0.04, 0.58, 0.34), ZONAI_JADE_DARK)
    for dz in (-0.30, 0.30):
        batch.box((q[0], base_y + 0.72, q[2] + dz), (0.38, 0.58, 0.04), ZONAI_JADE_DARK)
    # Ornate cantilevered console capital.
    batch.box((q[0], base_y + 1.20, q[2]), (0.88, 0.14, 0.78), ZONAI_STONE * 1.04)

    # Gilded bronze corner brackets & glowing trim ring.
    batch.current_material = METAL
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            batch.tube((q[0] + sx * 0.35, base_y + 0.28, q[2] + sz * 0.31),
                       (q[0] + sx * 0.38, base_y + 1.16, q[2] + sz * 0.33),
                       0.045, ZONAI_GOLD, end_radius=0.038, sides=8)
    batch.box((q[0], base_y + 1.14, q[2]), (0.90, 0.05, 0.80), ZONAI_BRONZE)
    # Glowing Zonai hand/glyph crystal & sculpted activation handle.
    batch.box((q[0], base_y + 1.30, q[2]), (0.46, 0.06, 0.40), accent, emissive=glow)
    # Floating crystal prism & curved brass arch frame over the console.
    batch.cone((q[0] - 0.10, base_y + 1.38, q[2]), 0.10, 0.28, accent, sides=6, emissive=glow)
    batch.tube((q[0] + 0.10, base_y + 1.30, q[2]), (q[0] + 0.34, base_y + 1.66, q[2]),
               0.042, ZONAI_GOLD, end_radius=0.032, sides=8)
    batch.ellipsoid((q[0] + 0.35, base_y + 1.68, q[2]), (0.075, 0.075, 0.075), accent, sides=10, rings=6)
    batch.current_material = prev_mat


def zonai_hover_platform(batch, pos, *, kind="shuttle", reverse=False, top_y=108.0):
    """Crafted Zonai hover-stone / lift deck keeping the exact 3 x 3 walking footprint."""
    q = np.asarray(pos, np.float32)
    prev_mat = batch.current_material
    accent = ZONAI_JADE if (kind != "shuttle" or reverse) else ZONAI_AMBER

    # Carved beveled limestone slab with concentric bronze/jade inlay.
    batch.current_material = STONE
    batch.box(q + (0.0, -0.14, 0.0), (2.98, 0.26, 2.98), ZONAI_STONE)
    batch.box(q + (0.0, -0.32, 0.0), (2.48, 0.14, 2.48), ZONAI_STONE_DARK)

    # Gilded bronze rim trim & corner energy bollards.
    batch.current_material = METAL
    for s in (-1.44, 1.44):
        batch.box(q + (s, -0.10, 0.0), (0.10, 0.16, 2.96), ZONAI_BRONZE)
        batch.box(q + (0.0, -0.10, s), (2.96, 0.16, 0.10), ZONAI_BRONZE)

    # Central glowing Zonai directional glyph ring on the deck floor.
    batch.box(q + (0.0, -0.005, 0.0), (1.38, 0.03, 1.38), ZONAI_JADE_DARK)
    batch.box(q + (0.0, 0.005, 0.0), (1.02, 0.03, 1.02), accent, emissive=1.0)
    batch.box(q + (0.0, 0.012, 0.0), (0.62, 0.03, 0.62), ZONAI_STONE)

    # Sculpted corner guide bollards on the -X rail edge.
    for dz in (-1.28, 1.28):
        p0 = q + (-1.30, 0.0, dz)
        batch.current_material = STONE
        batch.box(p0 + (0.0, 0.10, 0.0), (0.28, 0.20, 0.28), ZONAI_STONE_DARK)
        batch.current_material = METAL
        batch.tube(p0 + (0.0, 0.20, 0.0), p0 + (0.0, 1.12, 0.0), 0.068, ZONAI_BRONZE, end_radius=0.052, sides=10)
        batch.cone(p0 + (0.0, 1.12, 0.0), 0.085, 0.20, accent, sides=6, emissive=1.3)
    # Bronze handrail bar connecting the two bollards.
    batch.tube(q + (-1.30, 0.92, -1.24), q + (-1.30, 0.92, 1.24), 0.036, ZONAI_GOLD, sides=8)

    # Underside hover-stone glowing ring emitter (or braided lift cables for vertical hoists).
    batch.box(q + (0.0, -0.40, 0.0), (1.75, 0.07, 1.75), accent, emissive=1.35)
    if kind != "shuttle":
        for dx, dz in ((-1.36, -1.36), (1.36, 1.36), (-1.36, 1.36), (1.36, -1.36)):
            batch.tube(q + (dx, 0.05, dz), (float(q[0]) + dx, float(top_y), float(q[2]) + dz),
                       0.038, ZONAI_BRONZE, sides=8)
    batch.current_material = prev_mat


def zonai_navigation_core(batch, pos):
    """Armillary gilded-bronze Zonai astrolabe enclosing a faceted glowing turquoise core."""
    q = np.asarray(pos, np.float32)
    prev_mat = batch.current_material
    batch.current_material = STONE
    batch.box(q + (0.0, 0.14, 0.0), (1.52, 0.28, 1.52), ZONAI_STONE_DARK)
    batch.box(q + (0.0, 0.30, 0.0), (1.16, 0.10, 1.16), ZONAI_STONE)
    batch.current_material = METAL
    # Six arched gilded bronze cradle ribs.
    for k in range(6):
        a = k * (np.pi / 3.0)
        c, s = float(np.cos(a)), float(np.sin(a))
        p0 = q + (c * 0.56, 0.32, s * 0.56)
        p1 = q + (c * 0.66, 1.02, s * 0.66)
        p2 = q + (c * 0.38, 1.72, s * 0.38)
        batch.tube(p0, p1, 0.065, ZONAI_GOLD, end_radius=0.058, sides=8)
        batch.tube(p1, p2, 0.058, ZONAI_GOLD, end_radius=0.042, sides=8)
    # Equatorial bronze astrolabe band.
    seg = 18
    for i in range(seg):
        a0, a1 = i * 2.0 * np.pi / seg, (i + 1) * 2.0 * np.pi / seg
        batch.tube(q + (np.cos(a0) * 0.68, 1.02, np.sin(a0) * 0.68),
                   q + (np.cos(a1) * 0.68, 1.02, np.sin(a1) * 0.68), 0.045, ZONAI_BRONZE, sides=6)
    # Faceted double-pyramid glowing turquoise crystal core suspended inside.
    batch.cone(q + (0.0, 1.02, 0.0), 0.42, 0.66, ZONAI_JADE, sides=6, emissive=1.8)
    batch.cone(q + (0.0, 1.02, 0.0), 0.42, -0.62, ZONAI_JADE, sides=6, emissive=1.8)
    batch.current_material = prev_mat


def zonai_cargo_crate(batch, pos):
    """Expedition bronze-strapped cargo chest with glowing jade seal."""
    q = np.asarray(pos, np.float32)
    prev_mat = batch.current_material
    batch.current_material = STONE
    batch.box(q + (0.0, 0.14, 0.0), (1.46, 0.26, 1.46), ZONAI_STONE_DARK)
    batch.current_material = BARK
    batch.box(q + (0.0, 0.72, 0.0), (1.22, 0.96, 1.22), (0.40, 0.27, 0.15))
    batch.current_material = METAL
    for dx in (-0.46, 0.46):
        batch.box(q + (dx, 0.72, 0.0), (0.11, 1.02, 1.28), ZONAI_BRONZE)
    batch.box(q + (0.0, 1.24, 0.0), (1.28, 0.10, 1.28), ZONAI_GOLD)
    batch.box(q + (0.0, 1.32, 0.0), (0.48, 0.08, 0.48), ZONAI_JADE, emissive=1.1)
    batch.current_material = prev_mat


def depths_lightroot_lantern(batch, pos, identity="lamp"):
    """Carved Zonai Depths lantern obelisk with glowing crystal brazier (replaces
    plain grey poles with glowing cubes)."""
    p = np.asarray(pos, np.float32)
    prev_mat = batch.current_material
    batch.current_material = STONE
    # Stepped basalt plinth & tapered carved obelisk shaft.
    batch.box(p + (0.0, 0.18, 0.0), (1.10, 0.36, 1.10), DEPTHS_BASALT * 1.15)
    batch.box(p + (0.0, 0.50, 0.0), (0.82, 0.30, 0.82), ZONAI_STONE_DARK)
    batch.tube(p + (0.0, 0.62, 0.0), p + (0.0, 3.65, 0.0), 0.24, DEPTHS_BASALT * 1.25, end_radius=0.16, sides=8)
    batch.current_material = METAL
    # Ornate bronze brazier cage holding a radiant cyan-jade crystal core.
    top = p + np.array((0.0, 3.72, 0.0), np.float32)
    batch.box(top, (0.72, 0.14, 0.72), ZONAI_BRONZE)
    batch.box(top + (0.0, 0.92, 0.0), (0.78, 0.12, 0.78), ZONAI_BRONZE)
    batch.cone(top + (0.0, 1.00, 0.0), 0.46, 0.34, ZONAI_GOLD, sides=4)
    for sx in (-0.30, 0.30):
        for sz in (-0.30, 0.30):
            batch.tube(top + (sx, 0.06, sz), top + (sx, 0.88, sz), 0.036, ZONAI_GOLD, sides=6)
    batch.cone(top + (0.0, 0.48, 0.0), 0.26, 0.42, DEPTHS_CYAN, sides=6, emissive=3.2)
    batch.cone(top + (0.0, 0.48, 0.0), 0.26, -0.38, DEPTHS_CYAN, sides=6, emissive=3.2)
    batch.current_material = prev_mat
