"""Phase 2 three-layer worldgen for the shared Skylands world.

Expands the Skylands world into a Tears of the Kingdom-inspired three-layer
geography while strictly preserving every authored site, trail, canal, shaft,
settlement, and protected box (Aster Bridge Trial, Tempest works, vault):

  1. Sky Archipelago (`author_sky_archipelago`):
     ~28 organic multi-lobed floating islands arranged in tiered regional
     clusters (including a grand central "Great Sky Reach" sanctuary above the
     Heartland), satellite rocky islets, ancient Zonai masonry arches, golden
     sky-tree groves, glowing crystals, hanging cliff vines, and stone viaduct
     corbel piers beneath long sky bridges.

  2. Depths Cavern Ecosystem (`author_depths_ecosystem`):
     Inverted-topography tiered basalt cavern ridges and basins between routes,
     flared floor-to-ceiling cavern columns, hanging ceiling stalactites,
     surface-aligned Lightroot sanctuary plinths ringed with luminous crystals,
     and volcanic basalt crags framing the Surface-to-Depths chasm rim.

  3. Surface Overlook Ruins (`author_surface_ruins`):
     Ancient mossy stone ruin rings and hilltop shrine arches on clear Surface
     overlooks, tying the Surface landscape visually to the Sky ruins above.

Every shape is deterministic from stable world identity (never touches sim RNG).
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..core import blocks as B, noise as N
from .skylands import _tree


def _seed(*identity) -> int:
    return int.from_bytes(hashlib.blake2s(repr(identity).encode("utf-8"), digest_size=4).digest(), "little")


def _dilate_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast disc dilation usable with or without scipy."""
    if radius <= 0 or not mask.any():
        return mask.copy()
    try:
        from scipy.ndimage import binary_dilation
        yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        return binary_dilation(mask, structure=(xx * xx + yy * yy) <= radius * radius)
    except Exception:
        out = mask.copy()
        for _ in range(radius):
            p = np.pad(out, 1, mode="constant")
            out = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | out
        return out


# ---------------------------------------------------------------------------
# 1. Multi-Tier Sky Archipelago
# ---------------------------------------------------------------------------

def _organic_sky_island(w, cx, cz, rx, rz, top, depth, seed, *, terraced=False, arch=False, trees=True):
    """Build an irregular, multi-lobed floating sky island with a sculpted rocky
    underside, optional stepped upper terrace, golden trees, ruined arch & vines."""
    sx, sy, sz = w.size_x, w.size_y, w.size_z
    pad = int(max(rx, rz) * 1.35) + 3
    x0, x1 = max(2, int(cx - pad)), min(sx - 2, int(cx + pad) + 1)
    z0, z1 = max(2, int(cz - pad)), min(sz - 2, int(cz + pad) + 1)
    if x1 <= x0 or z1 <= z0:
        return 0
    rng = np.random.default_rng(seed)
    p1, p2, p3 = rng.uniform(0, 2 * np.pi, 3)
    a1, a2, a3 = float(rng.uniform(0.14, 0.24)), float(rng.uniform(0.08, 0.15)), float(rng.uniform(0.04, 0.09))
    yaw = float(rng.uniform(0, np.pi))
    cy, sy_ = np.cos(yaw), np.sin(yaw)

    gx, gz = np.meshgrid(np.arange(x0, x1, dtype=np.float32) + 0.5,
                         np.arange(z0, z1, dtype=np.float32) + 0.5, indexing="ij")
    dx0, dz0 = gx - cx, gz - cz
    dx = (dx0 * cy - dz0 * sy_) / max(rx, 1.0)
    dz = (dx0 * sy_ + dz0 * cy) / max(rz, 1.0)
    ang = np.arctan2(dz, dx)
    # Multi-harmonic organic outline (crescent / clover / peninsula silhouettes, never plain discs).
    contour = 1.0 + a1 * np.sin(ang * 2.0 + p1) + a2 * np.cos(ang * 3.0 + p2) + a3 * np.sin(ang * 5.0 + p3)
    noise_r = 0.12 * N.fbm2(gx / 18.0, gz / 18.0, seed % 100003, octaves=3)
    radius = np.hypot(dx, dz) / np.maximum(contour + noise_r, 0.45)
    inside = radius <= 1.0
    if not inside.any():
        return 0

    # Tapered rocky crag underside modulated by noise so islands look fractured from below.
    under_n = 0.72 + 0.48 * np.clip(0.5 + 0.7 * N.fbm2(gx / 11.0, gz / 11.0, (seed + 17) % 100003, octaves=3), 0.0, 1.0)
    thick = np.maximum(2, np.rint(2.0 + depth * (np.maximum(0.0, 1.0 - radius) ** 0.78) * under_n).astype(np.int32))
    # Optional stepped upper temple terrace in the inner core of major islands.
    lift = np.zeros_like(thick)
    if terraced and min(rx, rz) >= 16:
        lift = np.where(radius < 0.46, 3, np.where(radius < 0.68, 1, 0))

    placed = 0
    ixs, izs = np.nonzero(inside)
    for ii, jj in zip(ixs, izs):
        x, z = x0 + int(ii), z0 + int(jj)
        t_y = min(sy - 8, int(top + lift[ii, jj]))
        b_y = max(88, int(top - thick[ii, jj]))
        if b_y >= t_y:
            continue
        col = w.vox[x, :, z]
        col[b_y:t_y] = B.STONE
        col[max(b_y, t_y - 2):t_y] = B.MOSS_STONE
        col[t_y] = B.GRASS
        placed += 1

    # Carved ancient Zonai brick plaza / ruined colonnade arch on terraced sanctuary islands.
    icx, icz = int(round(cx)), int(round(cz))
    top_c = min(sy - 8, int(top + (3 if terraced and min(rx, rz) >= 16 else 0)))
    if arch and 6 <= icx < sx - 6 and 6 <= icz < sz - 6 and w.get(icx, top_c, icz) == B.GRASS:
        w.fill_box((icx - 4, top_c, icz - 4), (icx + 4, top_c, icz + 4), B.BRICK)
        for s in (-3, 3):
            h_p = 6 if s < 0 else 5
            w.fill_box((icx + s, top_c + 1, icz - 1), (icx + s, top_c + h_p, icz), B.BRICK)
            w.fill_box((icx + s - 1, top_c + 1, icz - 1), (icx + s + 1, top_c + 1, icz + 1), B.MOSS_STONE)
        w.fill_box((icx - 3, top_c + 6, icz - 1), (icx + 1, top_c + 6, icz), B.BRICK)
        w.set_block(icx, top_c + 1, icz + 2, B.CRYSTAL)

    # Golden sky trees on the meadow rim.
    if trees and min(rx, rz) >= 9:
        n_trees = max(1, min(6, int((rx * rz) / 140)))
        for k in range(n_trees):
            a = k * (2.0 * np.pi / n_trees) + float(rng.uniform(-0.35, 0.35))
            rr = float(rng.uniform(0.35, 0.72)) if not arch else float(rng.uniform(0.55, 0.78))
            tx = int(round(cx + np.cos(a) * rx * rr))
            tz = int(round(cz + np.sin(a) * rz * rr))
            if not (4 <= tx < sx - 4 and 4 <= tz < sz - 4):
                continue
            band = w.vox[tx, max(88, top - 2):min(sy - 4, top + 6), tz]
            hits = np.flatnonzero(band == B.GRASS)
            if len(hits):
                ty = max(88, top - 2) + int(hits[-1])
                if w.get(tx, ty + 1, tz) == B.AIR:
                    _tree(w, tx, ty + 1, tz, int(rng.integers(4, 7)))

    # Trailing vines draped over the outer cliff rim.
    edge = inside & _dilate_2d(~inside, 1)
    edge_pts = np.argwhere(edge)
    if len(edge_pts):
        n_vines = min(10, max(2, int(len(edge_pts) / 18)))
        picks = rng.choice(len(edge_pts), size=min(n_vines, len(edge_pts)), replace=False)
        for idx in picks:
            ii, jj = edge_pts[idx]
            x, z = x0 + int(ii), z0 + int(jj)
            vlen = int(rng.integers(5, 13))
            for dy in range(1, vlen + 1):
                yy = top - dy
                if yy > 86 and w.get(x, yy, z) == B.AIR:
                    w.set_block(x, yy, z, B.VINE)
    return placed


def _sky_bridge_corbels(w, env, seed):
    """Hang tapered stone viaduct corbel piers underneath long sky stone bridges
    so elevated crossings look like ancient Zonai aqueducts instead of thin ribbons."""
    sky_y = env.levels[2] - 1
    road = env._layer_roads[2]
    sx, sz = road.shape
    solid_below = B.SOLID[w.vox[:, sky_y - 3, :]]
    bridge_only = road & ~solid_below
    ys_x, ys_z = np.nonzero(bridge_only)
    if not len(ys_x):
        return 0
    buckets = {}
    for x, z in zip(ys_x, ys_z):
        key = (int(x) // 42, int(z) // 42)
        buckets.setdefault(key, []).append((int(x), int(z)))
    count = 0
    for key, pts in sorted(buckets.items()):
        if len(pts) < 6:
            continue
        cx, cz = pts[len(pts) // 2]
        if not (6 <= cx < sx - 6 and 6 <= cz < sz - 6):
            continue
        if any(np.hypot(cx - px, cz - pz) < 22 for px, pz in (env.vertical_xy, env.descent_xy, env.point(460, 520))):
            continue
        if any(hi[1] >= 84 and lo[0] - 8 <= cx <= hi[0] + 8 and lo[2] - 8 <= cz <= hi[2] + 8
               for lo, hi in getattr(env, "_protect_boxes", [])):
            continue
        for dy in range(1, 9):
            r = 2 if dy <= 2 else (1 if dy <= 5 else 0)
            y = sky_y - dy
            if y < 90:
                break
            sub = w.vox[cx - r:cx + r + 1, y, cz - r:cz + r + 1]
            sub[sub == B.AIR] = B.MOSS_STONE if dy <= 3 else B.STONE
        count += 1
    return count


def author_sky_archipelago(w, env, identity):
    """Populate the Sky layer with tiered Tears of the Kingdom floating island
    clusters, satellite rocky islets, ancient arches, golden groves, and bridge piers."""
    sx, sz = w.size_x, w.size_z
    seed = _seed("sky-archipelago", *identity)
    rng = np.random.default_rng(seed)

    # Strict exclusion mask: sky roads, sky sites, shafts, bridge trial, Tempest engine.
    forbid = _dilate_2d(env._layer_roads[2], 14)
    sky_sites = [(x, z) for _, layer, x, z, _ in env.world_sites() if layer == 2]
    xx, zz = np.ogrid[:sx, :sz]
    for px, pz in sky_sites:
        forbid |= (xx - px) ** 2 + (zz - pz) ** 2 <= 62 ** 2
    for px, pz in (env.vertical_xy, env.descent_xy, (env.descent_xy[0] + 19, env.descent_xy[1]), env.point(460, 520)):
        forbid |= (xx - px) ** 2 + (zz - pz) ** 2 <= 36 ** 2
    for lo, hi in getattr(env, "_protect_boxes", []):
        if hi[1] >= 84:
            forbid[max(0, lo[0] - 18):min(sx, hi[0] + 19), max(0, lo[2] - 18):min(sz, hi[2] + 19)] = True
    existing_sky = B.SOLID[w.vox[:, 88:min(w.size_y, 140), :]].any(axis=1)
    forbid |= _dilate_2d(existing_sky, 14)

    # Authored regional sky clusters (u, v, rx, rz, top_y, depth, terraced, arch).
    # Scaled for the 1280x1408 shared world so the Great Sky Reach & regional
    # archipelagos read as dramatic TotK landmarks from both Surface and Sky.
    clusters = [
        # Central Great Sky Reach sanctuary (grand 5-island multi-tier cluster)
        (0.49, 0.44, 52, 42, 118, 24, True, True),
        (0.40, 0.49, 28, 22, 110, 17, False, True),
        (0.59, 0.38, 32, 24, 124, 19, True, True),
        (0.54, 0.55, 24, 19, 103, 14, False, False),
        (0.44, 0.34, 24, 18, 121, 15, False, True),
        # NW Westwood Sky Archipelago
        (0.24, 0.25, 36, 28, 114, 21, True, True),
        (0.16, 0.33, 22, 18, 106, 15, False, False),
        (0.32, 0.18, 22, 17, 122, 14, False, True),
        # North Sky Ridge
        (0.50, 0.14, 34, 24, 117, 19, True, True),
        (0.61, 0.17, 22, 16, 109, 14, False, False),
        # NE Sandstone Shelf Sky Archipelago
        (0.76, 0.22, 38, 29, 116, 22, True, True),
        (0.86, 0.29, 24, 19, 108, 16, False, False),
        (0.69, 0.13, 20, 16, 124, 14, False, False),
        # West Coast Sky Dive Archipelago
        (0.19, 0.54, 34, 25, 112, 19, True, True),
        (0.14, 0.64, 22, 17, 104, 14, False, False),
        (0.26, 0.67, 25, 20, 119, 16, False, True),
        (0.28, 0.42, 21, 17, 115, 15, False, False),
        # Central-South & Frostcrown Sky Ring
        (0.42, 0.72, 36, 27, 115, 20, True, True),
        (0.56, 0.77, 28, 22, 122, 18, True, True),
        (0.33, 0.82, 23, 18, 107, 15, False, False),
        (0.67, 0.68, 30, 23, 113, 18, True, True),
        (0.48, 0.86, 22, 17, 110, 14, False, False),
        # East Highland Overlook Isles
        (0.86, 0.48, 32, 25, 117, 19, True, True),
        (0.88, 0.63, 24, 19, 109, 15, False, True),
        (0.66, 0.29, 25, 19, 111, 16, False, True),
        (0.78, 0.83, 24, 18, 114, 15, False, True),
    ]

    islands_built = 0
    satellites_built = 0
    placed_centers = []
    for idx, (u, v, rx, rz, top_y, depth, terraced, arch) in enumerate(clusters):
        cx, cz = float(u * sx), float(v * sz)
        check_r = int(max(rx, rz) * 1.42) + 4
        x0, x1 = max(0, int(cx - check_r)), min(sx, int(cx + check_r) + 1)
        z0, z1 = max(0, int(cz - check_r)), min(sz, int(cz + check_r) + 1)
        if x1 <= x0 or z1 <= z0:
            continue
        disc = (xx[x0:x1, :] - cx) ** 2 + (zz[:, z0:z1] - cz) ** 2 <= check_r ** 2
        if (forbid[x0:x1, z0:z1] & disc).any():
            continue
        if _organic_sky_island(w, cx, cz, rx, rz, top_y, depth, _seed("sky-isle", *identity, idx),
                               terraced=terraced, arch=arch, trees=True):
            islands_built += 1
            placed_centers.append([round(cx, 1), round(cz, 1), int(top_y), int(rx), int(rz), int(depth)])
            forbid[x0:x1, z0:z1] |= disc
            if terraced:
                for s_k in range(3):
                    for attempt in range(6):
                        ang = float(rng.uniform(0, 2 * np.pi))
                        dist = max(rx, rz) * 1.48 + float(rng.uniform(18.0, 34.0))
                        scx, scz = cx + np.cos(ang) * dist, cz + np.sin(ang) * dist
                        srx, srz = float(rng.uniform(10.0, 15.0)), float(rng.uniform(8.5, 13.0))
                        sy_top = int(np.clip(top_y + rng.integers(-8, 7), 96, 128))
                        s_check_r = int(max(srx, srz) * 1.42) + 4
                        sx0, sx1 = max(0, int(scx - s_check_r)), min(sx, int(scx + s_check_r) + 1)
                        sz0, sz1 = max(0, int(scz - s_check_r)), min(sz, int(scz + s_check_r) + 1)
                        if sx1 <= sx0 or sz1 <= sz0 or sx0 == 0 or sx1 == sx or sz0 == 0 or sz1 == sz:
                            continue
                        s_disc = (xx[sx0:sx1, :] - scx) ** 2 + (zz[:, sz0:sz1] - scz) ** 2 <= s_check_r ** 2
                        if (forbid[sx0:sx1, sz0:sz1] & s_disc).any():
                            continue
                        if _organic_sky_island(w, scx, scz, srx, srz, sy_top, 11,
                                               _seed("sky-sat", *identity, idx, s_k, attempt),
                                               terraced=False, arch=False, trees=(s_k < 2)):
                            satellites_built += 1
                            forbid[sx0:sx1, sz0:sz1] |= s_disc
                            break

    corbels = _sky_bridge_corbels(w, env, seed)
    w.meta["sky_archipelago"] = placed_centers
    return dict(islands=islands_built, satellites=satellites_built, bridge_corbels=corbels)


# ---------------------------------------------------------------------------
# 2. Depths Cavern Ecosystem (Inverted Relief, Stalactites & Lightroots)
# ---------------------------------------------------------------------------

def author_depths_ecosystem(w, env, identity):
    """Transform the flat Depths floor into a cavernous TotK subterranean realm:
    tiered basalt ridges, flared floor-to-ceiling pillars, hanging stalactites,
    and surface-aligned Lightroot sanctuary plinths ringed with luminous crystals."""
    sx, sy, sz = w.size_x, w.size_y, w.size_z
    seed = _seed("depths-ecosystem", *identity)
    rng = np.random.default_rng(seed)

    keep = _dilate_2d(env._layer_roads[0], 7)
    depths_water = (w.vox[:, 1:28, :] == B.WATER).any(axis=1)
    keep |= _dilate_2d(depths_water, 8)
    xx, zz = np.ogrid[:sx, :sz]
    for _, layer, px, pz, _ in env.world_sites():
        if layer == 0:
            keep |= (xx - px) ** 2 + (zz - pz) ** 2 <= 22 ** 2
    for px, pz in (env.vertical_xy, env.descent_xy):
        keep |= (xx - px) ** 2 + (zz - pz) ** 2 <= 20 ** 2
    for lo, hi in getattr(env, "_protect_boxes", []):
        if lo[1] <= 30:
            keep[max(0, lo[0] - 8):min(sx, hi[0] + 9), max(0, lo[2] - 8):min(sz, hi[2] + 9)] = True
    for rec in getattr(env, "architecture", []):
        if int(rec.get("layer", 1)) == 0:
            rx, _, rz = rec["pos"]
            keep[max(0, int(rx) - 16):min(sx, int(rx) + 17), max(0, int(rz) - 16):min(sz, int(rz) + 17)] = True

    gx, gz = np.meshgrid(np.arange(sx, dtype=np.float32), np.arange(sz, dtype=np.float32), indexing="ij")
    try:
        from scipy.ndimage import distance_transform_edt
        dist = distance_transform_edt(~keep)
    except Exception:
        dist = np.where(keep, 0.0, 30.0)
    ramp = np.clip((dist - 4.0) / 22.0, 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)

    ridge = N.ridged2(gx / 115.0, gz / 115.0, seed % 100003, octaves=4)
    terrace = N.fbm2(gx / 72.0, gz / 72.0, (seed + 31) % 100003, octaves=3)
    raw_h = 18.0 * np.clip((ridge - 0.36) / 0.64, 0.0, 1.0) ** 1.35 + 5.0 * np.clip(0.5 + 0.5 * terrace, 0.0, 1.0)
    stepped = np.round(raw_h / 2.5) * 2.5
    top_y = 7 + np.rint(stepped * ramp).astype(np.int32)
    top_y = np.where(keep, 7, np.clip(top_y, 7, 25))
    raised = top_y > 7
    if raised.any():
        max_y = int(top_y[raised].max())
        moss_n = N.fbm2(gx / 38.0, gz / 38.0, (seed + 53) % 100003, octaves=3)
        for y in range(8, max_y + 1):
            sel = raised & (y <= top_y) & (w.vox[:, y, :] == B.AIR)
            if not sel.any():
                continue
            is_top = y == top_y
            blk = np.where(is_top & (moss_n > 0.25), B.MOSS_STONE, B.BASALT)
            w.vox[:, y, :] = np.where(sel, blk, w.vox[:, y, :])

    # Surface-aligned Lightroot Sanctuaries beneath Surface sites (placed before
    # columns so basalt pillars never crowd a Lightroot clearing).
    lightroots = 0
    seen_lr = set()
    for _, layer, px, pz, _ in env.world_sites():
        if layer != 1:
            continue
        best = None
        for ox, oz in ((0, 0), (14, 0), (-14, 0), (0, 14), (0, -14), (16, 16), (-16, -16)):
            qx, qz = int(np.clip(px + ox, 16, sx - 17)), int(np.clip(pz + oz, 16, sz - 17))
            if dist[qx, qz] >= 9.0 and all(np.hypot(qx - a, qz - b) >= 55 for a, b in seen_lr):
                best = (qx, qz)
                break
        if best is None:
            continue
        qx, qz = best
        seen_lr.add((qx, qz))
        for dx in range(-7, 8):
            for dz in range(-7, 8):
                if dx * dx + dz * dz <= 46:
                    if w.vox[qx + dx, 7, qz + dz] == B.WATER:
                        continue
                    if w.vox[qx + dx, 6, qz + dz] == B.AIR:
                        w.vox[qx + dx, 6, qz + dz] = B.BASALT
                    w.vox[qx + dx, 7, qz + dz] = B.MOSS_STONE
                    w.vox[qx + dx, 8:18, qz + dz] = B.AIR
        for k in range(5):
            ang = k * (2.0 * np.pi / 5.0)
            cx_, cz_ = int(round(qx + np.cos(ang) * 4.5)), int(round(qz + np.sin(ang) * 4.5))
            if w.get(cx_, 8, cz_) == B.AIR and B.SOLID[w.get(cx_, 7, cz_)]:
                w.set_block(cx_, 8, cz_, B.CRYSTAL)
        lightroots += 1

    # Flared floor-to-ceiling cavern columns & hanging ceiling stalactites.
    ceil_band = B.SOLID[w.vox[:, 32:47, :]]
    has_ceil = ceil_band.any(axis=1)
    ceil_y = np.where(has_ceil, 32 + np.argmax(ceil_band, axis=1), 0)

    columns_built = 0
    for _ in range(95):
        cx = int(rng.integers(24, sx - 24))
        cz = int(rng.integers(24, sz - 24))
        if dist[cx, cz] < 14.0:
            continue
        if any(np.hypot(cx - a, cz - b) < 16.0 for a, b in seen_lr):
            continue
        if not has_ceil[cx - 2:cx + 3, cz - 2:cz + 3].all():
            continue
        cy_top = int(ceil_y[cx, cz])
        if cy_top < 35:
            continue
        r_mid = float(rng.uniform(2.2, 4.2))
        for y in range(8, cy_top + 1):
            frac = (y - 8) / max(cy_top - 8, 1)
            flare = 1.0 + 0.65 * max(0.0, 1.0 - frac * 3.2) ** 2 + 0.55 * max(0.0, (frac - 0.72) / 0.28) ** 2
            rad = int(np.ceil(r_mid * flare))
            for dx in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    if dx * dx + dz * dz <= (r_mid * flare) ** 2:
                        if 2 <= cx + dx < sx - 2 and 2 <= cz + dz < sz - 2:
                            if w.vox[cx + dx, y, cz + dz] == B.AIR:
                                w.vox[cx + dx, y, cz + dz] = B.BASALT
        for s_dx, s_dz in ((int(r_mid) + 2, 0), (-int(r_mid) - 2, 0)):
            px, pz = cx + s_dx, cz + s_dz
            if 2 <= px < sx - 2 and 2 <= pz < sz - 2 and w.get(px, 8, pz) == B.AIR and B.SOLID[w.get(px, 7, pz)]:
                w.set_block(px, 8, pz, B.CRYSTAL)
        columns_built += 1

    stalactites = 0
    for _ in range(180):
        cx = int(rng.integers(18, sx - 18))
        cz = int(rng.integers(18, sz - 18))
        if any(np.hypot(cx - px, cz - pz) < 22 for px, pz in (env.vertical_xy, env.descent_xy)):
            continue
        if any(lo[1] <= 44 and hi[1] >= 24 and lo[0] - 6 <= cx <= hi[0] + 6 and lo[2] - 6 <= cz <= hi[2] + 6
               for lo, hi in getattr(env, "_protect_boxes", [])):
            continue
        if not has_ceil[cx - 1:cx + 2, cz - 1:cz + 2].all():
            continue
        cy_top = int(ceil_y[cx, cz])
        max_len = min(12, cy_top - 27)
        if cy_top < 36 or max_len < 5:
            continue
        length = int(rng.integers(5, max_len + 1))
        base_r = float(rng.uniform(1.4, 3.0))
        for dy in range(1, length + 1):
            y = cy_top - dy
            r = base_r * (1.0 - dy / (length + 0.5))
            ir = int(np.ceil(r))
            for dx in range(-ir, ir + 1):
                for dz in range(-ir, ir + 1):
                    if dx * dx + dz * dz <= r * r + 0.25 and w.vox[cx + dx, y, cz + dz] == B.AIR:
                        w.vox[cx + dx, y, cz + dz] = B.BASALT
        stalactites += 1

    w.meta["crystal_lights"] = [tuple(p + 0.5) for p in np.argwhere(w.vox == B.CRYSTAL)]
    w.meta["depths_lightroots"] = [list(p) for p in sorted(seen_lr)]
    return dict(columns=columns_built, stalactites=stalactites, lightroots=lightroots)


# ---------------------------------------------------------------------------
# 3. Surface Overlook Ruins (Environmental Storytelling Linking Surface & Sky)
# ---------------------------------------------------------------------------

def author_surface_ruins(w, T, keep, identity, *, count=10):
    """Place ancient mossy stone ruin circles & ruined Zonai arches on clear
    elevated Surface overlooks (never colliding with roads, sites, or settlements)."""
    sx, sz = w.size_x, w.size_z
    rng = np.random.default_rng(_seed("surface-ruins", *identity))
    try:
        from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
        clear = distance_transform_edt(~keep) >= 16.0
        flat = (maximum_filter(T, size=9) - minimum_filter(T, size=9)) <= 2
    except Exception:
        clear = ~_dilate_2d(keep, 16)
        pad_t = np.pad(T, 4, mode="edge")
        tmax = pad_t[4:-4, 4:-4].copy()
        tmin = pad_t[4:-4, 4:-4].copy()
        for ox in range(9):
            for oz in range(9):
                sl = pad_t[ox:ox + sx, oz:oz + sz]
                np.maximum(tmax, sl, out=tmax)
                np.minimum(tmin, sl, out=tmin)
        flat = (tmax - tmin) <= 2
    ok = flat & clear & (T >= 50) & (T <= 76)
    ok[:24] = ok[-24:] = False
    ok[:, :24] = ok[:, -24:] = False
    cells = np.argwhere(ok)
    placed = []
    min_sep = min(120.0, max(40.0, min(sx, sz) * 0.14))
    for idx in rng.permutation(len(cells)):
        if len(placed) >= count:
            break
        x, z = map(int, cells[idx])
        if any(np.hypot(x - a, z - b) < min_sep for a, b in placed):
            continue
        y = int(T[x, z])
        if not B.SOLID[w.get(x, y, z)] or w.get(x, y, z) == B.WATER:
            continue
        for dx in range(-4, 5):
            for dz in range(-4, 5):
                if dx * dx + dz * dz <= 18:
                    w.vox[x + dx, y, z + dz] = B.MOSS_STONE
                    w.vox[x + dx, y + 1:y + 8, z + dz] = B.AIR
        for k in range(4):
            a = k * (np.pi / 2.0) + 0.4
            px, pz = int(round(x + np.cos(a) * 3.5)), int(round(z + np.sin(a) * 3.5))
            ph = int(rng.integers(3, 6))
            w.fill_box((px, y + 1, pz), (px, y + ph, pz), B.BRICK)
        w.set_block(x, y + 1, z, B.CRYSTAL)
        placed.append((x, z))
    w.meta["surface_ruins"] = [[int(x), int(z)] for x, z in placed]
    return placed
