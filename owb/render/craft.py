"""Presentation meshes for Rivetcliff river craft: lashed log rafts.

Cycles stills and walkthroughs only. The simulated craft is unchanged: a 3 x 3
plank deck one cell below the rider's feet (``_write_deck``) plus four mount
slots (two floats, a wind fan, an engine core). The model keeps that footprint
and walking height, so it still matches collision, and it sits low in the
water like a real log raft. Every variation (log girth, length, bark tone,
lashing positions) is keyed to the craft's id, never to a simulation RNG, so
a raft looks the same from every camera and in every frame.
"""
from __future__ import annotations

import numpy as np

from ..world.organic import unit

BARK = np.array((.36, .25, .15))
HEARTWOOD = np.array((.62, .47, .30))
ROPE = (.71, .62, .43)
TAR = (.18, .14, .10)
BRASS = (.62, .48, .22)
SAIL = (.86, .80, .66)


def _tone(base, *identity, spread=.10):
    k = 1 + spread * (2 * unit(*identity) - 1)
    return tuple(np.clip(base * k, 0, 1))


def _lash(batch, at, across, radius, half_width):
    """A rope binding wrapped across the deck logs at ``at`` (x) along z."""
    x, y, z = at
    batch.tube((x, y, z - half_width), (x, y, z + half_width), radius, ROPE)
    for dz in np.linspace(-half_width + .2, half_width - .2, 5):
        batch.tube((x - .06, y - .02, z + dz), (x + .06, y - .02, z + dz), radius * 1.4, ROPE)


def deck(batch, centre, ident, *, rocking=0.0):
    """Eight lashed logs along x, tops flush with the rider's feet (centre.y)."""
    cx, top, cz = (float(v) for v in centre)
    logs = 8
    for k in range(logs):
        r = .155 + .03 * unit('raft-log-r', ident, k)
        z = cz - 1.30 + k * (2.60 / (logs - 1)) + .04 * (2 * unit('raft-log-z', ident, k) - 1)
        lean = rocking * (k - (logs - 1) / 2) / logs
        y = top - r + .03 + lean
        x0 = cx - 1.52 - .18 * unit('raft-log-a', ident, k)
        x1 = cx + 1.52 + .18 * unit('raft-log-b', ident, k)
        bark = _tone(BARK, 'raft-bark', ident, k)
        batch.tube((x0, y, z), (x1, y, z), r, bark, end_radius=r * (.88 + .1 * unit('raft-taper', ident, k)))
        # Cut ends show pale heartwood.
        for x in (x0, x1):
            batch.ellipsoid((x, y, z), (.025, r * .92, r * .92), _tone(HEARTWOOD, 'raft-end', ident, k, x > cx))
    # Two cross-spars under the logs, bound with rope at each crossing.
    for s, sx in enumerate((-1.05, 1.05)):
        x = cx + sx + .08 * (2 * unit('raft-spar', ident, s) - 1)
        batch.tube((x, top - .40, cz - 1.55), (x, top - .40, cz + 1.55), .075, _tone(BARK * .8, 'raft-spar-t', ident, s))
        _lash(batch, (x, top + .015, cz), 'z', .018, 1.38)
    # A short steering oar trailing off the stern.
    stern = cx - 1.6
    batch.tube((stern + .3, top + .35, cz + .9), (stern - .9, top - .25, cz + 1.15), .035, _tone(HEARTWOOD, 'raft-oar', ident))
    batch.box((stern - 1.0, top - .28, cz + 1.18), (.38, .03, .16), _tone(HEARTWOOD, 'raft-blade', ident), yaw=.2)


def floats(batch, centre, ident, side):
    """A buoyant float log slung under one deck edge (mount 0: -z, 1: +z).

    Kept inside the deck's 3 m width so the craft never reads wider than its
    collision footprint in a narrow canal."""
    cx, top, cz = (float(v) for v in centre)
    z = cz + side * 1.12
    y = top - .58
    batch.tube((cx - 1.55, y, z), (cx + 1.75, y + .04, z), .2, _tone(BARK * .9, 'float', ident, side),
               end_radius=.13)
    batch.ellipsoid((cx + 1.75, y + .04, z), (.13, .13, .13), _tone(BARK * .9, 'float-tip', ident, side))
    for ax in (-1.05, 1.05):
        # Rope slings from the deck spar down round the float.
        batch.tube((cx + ax, top - .30, z), (cx + ax, y + .05, z), .022, ROPE)
        batch.tube((cx + ax - .07, y + .2, z), (cx + ax + .07, y + .2, z), .21, ROPE)


def fan(batch, centre, ident, phase):
    """Depot shrouded stone-and-bronze turbine fan at the stern/port deck corner."""
    cx, top, cz = (float(v) for v in centre)
    base = np.array((cx - 1.1, top, cz))
    hub = base + (0, 0.88, 0)
    stone = np.asarray(_tone(np.array((.52, .52, .46)), 'fan-stone', ident))
    jade = (.16, .84, .68)
    # Stone cradle & bronze support struts gripping the turbine shroud.
    batch.box(base + (0, .14, 0), (.56, .28, .92), stone * .82)
    for sz in (-.38, .38):
        batch.tube(base + (0, .20, sz), hub + (0, -.32, sz * 1.1), .055, BRASS, sides=8)
    # Cylindrical Depot stone-and-bronze cowling ring (16 segments around X axis).
    r_ring = .56
    seg = 16
    for i in range(seg):
        a0, a1 = i * 2 * np.pi / seg, (i + 1) * 2 * np.pi / seg
        p0 = hub + (0, np.cos(a0) * r_ring, np.sin(a0) * r_ring)
        p1 = hub + (0, np.cos(a1) * r_ring, np.sin(a1) * r_ring)
        batch.tube(p0, p1, .11, stone, sides=8)
        batch.tube(p0 + (.10, 0, 0), p1 + (.10, 0, 0), .05, BRASS, sides=6)
    # Glowing emerald Depot intake core & 6 pitched bronze turbine blades.
    batch.tube(hub - (.18, 0, 0), hub + (.12, 0, 0), .13, TAR, sides=12)
    batch.ellipsoid(hub + (.14, 0, 0), (.07, .12, .12), jade, sides=10, rings=6)
    batch.ellipsoid(hub - (.20, 0, 0), (.05, .10, .10), jade, sides=10, rings=6)
    for angle in np.arange(6) * (np.pi / 3) + phase:
        d = np.array((0, np.cos(angle), np.sin(angle)))
        tip = hub + d * .47
        batch.tube(hub + d * .10, tip, .032, BRASS, end_radius=.018, sides=6)
        mid = hub + d * .30
        batch.box(mid + (.02, 0, 0), (.04, .26, .11) if abs(d[1]) > .5 else (.04, .11, .26),
                  _tone(np.array((.22, .56, .48)), 'fan-blade', ident))


def engine(batch, centre, ident, *, lit):
    """Depot Energy Cell battery pack: stone base, bronze cage & glowing emerald vial."""
    cx, top, cz = (float(v) for v in centre)
    p = np.array((cx, top, cz - .72))
    stone = np.asarray(_tone(np.array((.52, .51, .45)), 'cell-stone', ident))
    jade = (.16, .92, .68)
    batch.tube(p, p + (0, .18, 0), .34, stone * .85, end_radius=.30, sides=10)
    batch.tube(p + (0, .18, 0), p + (0, .74, 0), .20, jade, end_radius=.20, sides=10)
    for k in range(4):
        a = k * (np.pi / 2) + .4
        off = np.array((np.cos(a) * .27, 0, np.sin(a) * .27))
        batch.tube(p + off + (0, .16, 0), p + off + (0, .78, 0), .036, BRASS, sides=6)
    for h in (.24, .50, .76):
        batch.tube(p + (0, h, 0), p + (0, h + .045, 0), .30, BRASS, sides=12)
    batch.cone(p + (0, .80, 0), .16, .26, jade, sides=6, emissive=1.5 if lit else .35)


def loose(batch, kind, at, ident):
    """A part waiting on the shore or carried: the same pieces, unmounted."""
    q = np.asarray(at, float)
    if kind == 'pontoon':
        batch.tube(q + (-.8, .2, 0), q + (.8, .2, 0), .17, _tone(BARK, 'loose-float', ident), end_radius=.12)
        _lash(batch, q + (0, .38, 0), 'z', .015, .2)
    elif kind == 'fan':
        fan(batch, q + (1.1, 0.0, 0.0), ident, 0.3)
    else:
        engine(batch, q + (0.0, 0.0, 0.72), ident, lit=False)


def raft(batch, r, ident, parts, elapsed):
    """The whole craft for ``r`` (a RivetcliffReferenceEnv raft dict).

    ``parts`` maps mount index to part kind for the occupied mounts."""
    top = np.asarray(r['pos'], float) + (.5, 0, .5)    # deck centre, rider's feet height
    moving = bool(r.get('throttle') or r.get('driving'))
    rocking = .03 * np.sin(elapsed * 1.7 + 6.28 * unit('raft-rock', ident)) if moving else 0.0
    deck(batch, top, ident, rocking=rocking)
    for k, kind in parts.items():
        if k < 2:
            floats(batch, top, ident, -1 if k == 0 else 1)
        elif k == 2:
            fan(batch, top, ident, elapsed * 12 if moving else .3)
        else:
            engine(batch, top, ident, lit=moving or r.get('charge', 0) > 0)
