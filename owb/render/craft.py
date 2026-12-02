"""Presentation meshes for Skylands river craft: lashed log rafts.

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
    """Wind fan at the bow-port corner: a slim mast and a light four-blade rotor."""
    cx, top, cz = (float(v) for v in centre)
    base = np.array((cx - 1.1, top, cz))
    hub = base + (0, 1.45, 0)
    pole = _tone(HEARTWOOD, 'fan-mast', ident)
    # Tripod mast lashed to the deck.
    for a in (0, 2.1, 4.2):
        foot = base + (.38 * np.cos(a), 0, .38 * np.sin(a))
        batch.tube(foot, hub - (0, .1, 0), .03, pole)
    batch.tube(hub - (.18, 0, 0), hub + (.10, 0, 0), .06, TAR)
    batch.ellipsoid(hub + (.12, 0, 0), (.07, .07, .07), BRASS)
    for angle in np.arange(4) * np.pi / 2 + phase:
        d = np.array((0, np.cos(angle), np.sin(angle)))
        tip = hub + d * .78
        batch.tube(hub + d * .08, tip, .018, pole)
        # Thin cloth vane stretched on each spoke, set at a slight pitch.
        mid = hub + d * .5
        batch.box(mid + (.04, 0, 0), (.015, .5, .2) if abs(d[1]) > .5 else (.015, .2, .5), SAIL)


def engine(batch, centre, ident, *, lit):
    """Engine core in a rope-bound barrel at the stern-starboard corner."""
    cx, top, cz = (float(v) for v in centre)
    p = np.array((cx, top, cz - .7))
    batch.tube(p, p + (0, .62, 0), .27, _tone(HEARTWOOD * .85, 'barrel', ident), end_radius=.25)
    for h in (.12, .5):
        batch.tube(p + (0, h, 0), p + (0, h + .035, 0), .285, BRASS)
    batch.cone(p + (0, .62, 0), .13, .28, (.25, .9, .72), sides=6, emissive=1.0 if lit else .25)


def loose(batch, kind, at, ident):
    """A part waiting on the shore or carried: the same pieces, unmounted."""
    q = np.asarray(at, float)
    if kind == 'pontoon':
        batch.tube(q + (-.8, .2, 0), q + (.8, .2, 0), .17, _tone(BARK, 'loose-float', ident), end_radius=.12)
        _lash(batch, q + (0, .38, 0), 'z', .015, .2)
    elif kind == 'fan':
        batch.tube(q + (0, 0, 0), q + (0, .9, 0), .035, _tone(HEARTWOOD, 'loose-mast', ident))
        for angle in np.arange(4) * np.pi / 2:
            d = np.array((0, np.cos(angle), np.sin(angle)))
            batch.tube(q + (0, .9, 0) + d * .06, q + (0, .9, 0) + d * .6, .018, _tone(HEARTWOOD, 'loose-spoke', ident))
            batch.box(q + (.03, .9, 0) + d * .38, (.02, .36, .12) if abs(d[1]) > .5 else (.02, .12, .36), SAIL)
    else:
        batch.tube(q, q + (0, .55, 0), .24, _tone(HEARTWOOD * .85, 'loose-barrel', ident), end_radius=.22)
        batch.cone(q + (0, .55, 0), .11, .24, (.25, .9, .72), sides=6, emissive=.4)


def raft(batch, r, ident, parts, elapsed):
    """The whole craft for ``r`` (a SkylandsReferenceEnv raft dict).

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
