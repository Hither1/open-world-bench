"""Organic shaping for the full-scale Rivetcliff campaign world.

Trails that curve through jittered waypoints instead of running as straight
chords, raft lanes that follow a smooth meander as a fine staircase of
axis-aligned legs (the craft steers one axis at a time) inside a river band
that follows the smooth curve, and soft, noise-edged relief limits instead
of flat plateaus with straight edges. Every shape is keyed to stable world
identity (hashes of the authoring identity); nothing here consumes a
simulation random generator.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..core.rng import RIVETCLIFF_SEED_TAG
from . import organic as O
from ..core.noise import fbm2


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _segment_clear(a, b, blocked, step=1.0, ignore=()):
    """No blocked cell on the centreline from ``a`` to ``b`` or one cell to
    either side, except within ``(point, radius)`` discs of ``ignore`` (a
    trail may start on an apron beside water or a shaft)."""
    if blocked is None:
        return True
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = float(np.hypot(*d))
    side = np.array((-d[1], d[0])) / max(n, 1e-9)
    sx, sz = blocked.shape
    for t in np.linspace(0, 1, max(2, int(n / step) + 1)):
        for o in (0.0, 1.0, -1.0):
            p = a + d * t + side * o
            if any(np.hypot(*(p - c)) <= r for c, r in ignore):
                continue
            q = np.floor(p).astype(int)
            if not (0 <= q[0] < sx and 0 <= q[1] < sz) or blocked[q[0], q[1]]:
                return False
    return True


def curve_legs(points, identity, *, spacing, frac, max_offset, blocked=None, bounds=None,
               field=(RIVETCLIFF_SEED_TAG + "-trails",), field_scale=90.0, min_length=None):
    """Insert jittered waypoints along every long leg of a trail.

    Legs longer than ``1.6 * spacing`` get a waypoint about every ``spacing``
    metres, pushed sideways by smooth noise of up to ``min(max_offset, frac *
    length)`` (tapering to nothing at the leg ends) and nudged along the leg,
    so the trail bends through varied angles. A leg whose bent route would
    cross a ``blocked`` cell (water, protected shafts, built walls) is tried
    again with a smaller bend, and kept straight if none fits.
    """
    pts = [np.asarray(p, float) for p in points]
    out = [pts[0]]
    for k, (a, b) in enumerate(zip(pts, pts[1:])):
        chord = b - a
        length = float(np.hypot(*chord))
        if length < (min_length if min_length is not None else 1.6 * spacing):
            out.append(b)
            continue
        n = max(2, int(round(length / spacing)))
        key = (*identity, "leg", k, tuple(np.round(a, 1)), tuple(np.round(b, 1)))
        t = np.arange(1, n) / n
        t = t + (np.array([O.unit(*key, "along", i) for i in range(1, n)]) - 0.5) * 0.3 / n
        normal = np.array((-chord[1], chord[0])) / length
        if normal[0] < 0 or (normal[0] == 0 and normal[1] < 0):
            normal = -normal                     # one side whichever way the leg runs
        amplitude = min(max_offset, frac * length)
        base = [a + ti * chord for ti in t] + [b]
        # The bend at each waypoint comes from a smooth field over the world
        # (keyed to ``field``), so trails along nearly the same line bend
        # together and merge instead of braiding.
        seed = O.stable_seed(*field, "bend") % 100003
        lateral = np.array([np.clip(1.7 * fbm2(np.array([q[0] / field_scale]), np.array([q[1] / field_scale]), seed, octaves=2)[0], -1, 1)
                            for q in base[:-1]]) * np.sqrt(np.sin(np.pi * t))
        # Greedy per waypoint: the largest bend (either side) whose run from the
        # previous point, and on to the next straight-line point, stays clear.
        ends = ((a, 10.0), (b, 10.0))
        prev, best = a, []
        for i, (ti, li) in enumerate(zip(t, lateral)):
            pick = base[i]
            for scale in (1.0, -0.7, 0.6, -0.4, 0.3):
                c = base[i] + amplitude * scale * (li if abs(li) > 0.35 else np.sign(li or 1) * 0.35) * normal
                if bounds is not None:
                    c = np.clip(c, bounds[0], bounds[1])
                if _segment_clear(prev, c, blocked, ignore=ends) and _segment_clear(c, base[i + 1], blocked, ignore=ends):
                    pick = c
                    break
            best.append(pick)
            prev = pick
        out.extend(best or [])
        out.append(b)
    return out


def meander_lane(a, b, identity, *, keep, clear, amplitude=(10.0, 19.0), wavelength=(90.0, 170.0), step=2.0):
    """A raft lane from ``a`` to ``b`` (an axis-aligned leg) that follows a
    smooth meander as a fine staircase of whole-cell, axis-aligned legs.

    The meander is a function of the absolute coordinate along the line, so
    legs that share a line share their river where they overlap. The first
    and last ``keep`` metres stay on the authored line (docks, yards and
    aprons are unchanged). If any lane point would come near a site, target,
    dock or protected structure (``clear`` returns False) the meander is
    scaled down, and dropped if even a small one does not fit.

    Returns ``(legs, centre, halfwidth_extra)``: lane corner points, the
    smooth centreline (one point per metre) and, per centreline point, the
    0..1 weight for widening the river band around the meandering stretch.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = 0 if a[1] == b[1] else 1
    side = 1 - axis
    length = abs(b[axis] - a[axis])
    sign = np.sign(b[axis] - a[axis])
    amp = amplitude[0] + (amplitude[1] - amplitude[0]) * O.unit(*identity, "amplitude")
    wl = wavelength[0] + (wavelength[1] - wavelength[0]) * O.unit(*identity, "wavelength")

    def taper(u):
        return _smoothstep((u - keep) / 22.0) * _smoothstep((length - keep - u) / 22.0)

    def offset(u, scale):
        c = a[axis] + sign * u                   # absolute coordinate along the line
        return scale * amp * O.wobble(c / wl, *identity, "meander") * taper(u)

    def at(u, off):
        p = a.copy()
        p[axis] = a[axis] + sign * round(u)
        p[side] = a[side] + round(off)
        return p

    us = np.arange(keep, length - keep + 1e-6, step)
    chosen = 0.0
    if length >= 2 * keep + 40 and len(us) >= 3:
        for scale in (1.0, 0.6, 0.35):
            offs = offset(us, scale)
            if all(clear(at(u, o)) for u, o in zip(us[::2], offs[::2])):
                chosen = scale
                break
    if not chosen:
        u = np.arange(0, length + 1e-6, 1.0)
        centre = np.stack([a + sign * ui * (np.eye(2)[axis]) for ui in u])
        return [a, b], centre, np.zeros(len(u))
    legs = [a]
    current = 0.0
    for u, o in zip(us, np.rint(offset(us, chosen))):
        if o != current:
            legs += [at(u, current), at(u, o)]
            current = o
    if current:
        legs += [at(us[-1], current), at(us[-1], 0.0)]
    legs.append(b)
    clean = [legs[0]]
    for p in legs[1:]:
        if np.allclose(p, clean[-1]):
            continue
        if len(clean) >= 2:
            d1, d2 = clean[-1] - clean[-2], p - clean[-1]
            if abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-9 and d1 @ d2 > 0:
                clean[-1] = p
                continue
        clean.append(p)
    u = np.arange(0, length + 1e-6, 1.0)
    centre = np.zeros((len(u), 2))
    centre[:, axis] = a[axis] + sign * u
    centre[:, side] = a[side] + offset(u, chosen)
    return clean, centre, taper(u)


def noisy_reach(distance, base, extra, identity, *, scale=30.0):
    """``distance <= base + extra * n`` with ``n`` in 0..1 from smooth noise:
    an outline at a varying distance from a shape, so dilated rectangles and
    corridors get irregular edges."""
    sx, sz = distance.shape
    gx, gz = np.meshgrid(np.arange(sx, dtype=float), np.arange(sz, dtype=float), indexing="ij")
    n = np.clip(0.5 + 0.6 * fbm2(gx / scale, gz / scale, O.stable_seed(*identity, "reach") % 100003, octaves=3), 0, 1)
    return distance <= base + extra * n, base + extra * n


def soft_glide_cap(islands, sky, identity, *, island_reach=135.0, sky_reach=70.0, value=57, rise=0.28, dip=8.0):
    """Ground limit under the sky layer's glide corridors without flat
    plateaus. Inside the corridors (never narrower than the authored reach,
    widened by up to 45 m of smooth noise) ground stays at or below ``value``;
    beyond them the limit rises gently with distance, so there is no straight
    terrace edge. Returns ``(corridor mask, limit per column)``."""
    di = distance_transform_edt(~islands)
    ds = distance_transform_edt(~sky)
    _, ri = noisy_reach(di, island_reach, 45.0, (*identity, "islands"), scale=55.0)
    _, rs = noisy_reach(ds, sky_reach, 35.0, (*identity, "bridges"), scale=40.0)
    beyond = np.minimum(di - ri, ds - rs)
    corridor = beyond <= 0
    # Below the corridor ceiling the limit itself undulates (up to ``dip``
    # metres lower), so ridges that reach it get rolling, not flat, tops.
    sx, sz = di.shape
    gx, gz = np.meshgrid(np.arange(sx, dtype=float), np.arange(sz, dtype=float), indexing="ij")
    roll = np.clip(0.5 + 0.7 * fbm2(gx / 32.0, gz / 32.0, O.stable_seed(*identity, "roll") % 100003, octaves=3), 0, 1)
    limit = np.floor(value - dip * roll + rise * np.maximum(beyond, 0)).astype(np.int32)
    return corridor, limit
