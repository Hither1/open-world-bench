"""A finer humanoid for presentation renders: smooth, slender, with a face and hands.

The Sparshoal adventurer (``meshes._humanoid``) and the Redpine / Rivetcliff
traveler (``owb.render.models.traveler``) keep their own skeletons, poses and
accessories. When their batch is a presentation batch they hand the posed
joints to :func:`draw`, which builds the body in place of the coarse
primitives used for policy observations. Policy observations never call this.

Everything is positioned through the caller's ``P(x, y, z)``: body-local
(right, up, forward) in figure units -> world, already leaned and scaled.
"""
from __future__ import annotations

import numpy as np


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _grid(batch, points, normals, color, obj_id, closed=True):
    """Triangles of a (rows, cols, 3) grid of points with smooth normals."""
    rows, cols = points.shape[:2]
    tris, smooth = [], []
    for r in range(rows - 1):
        for c in range(cols if closed else cols - 1):
            n = (c + 1) % cols
            for a, b, d in (((r, c), (r + 1, c), (r, n)), ((r, n), (r + 1, c), (r + 1, n))):
                tri = np.array((points[a], points[b], points[d]))
                if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) < 1e-12:
                    continue                      # collapsed at a pole
                tris.append(tri)
                smooth.append((normals[a], normals[b], normals[d]))
    if tris:
        batch.add(np.asarray(tris, np.float32), color, obj_id, vertex_normals=np.asarray(smooth, np.float32))


def ellipsoid(batch, center, axes, color, obj_id, sides=12, rings=8):
    """Smooth ellipsoid with world-space semi-axis vectors ``axes`` (3 rows)."""
    axes = np.asarray(axes, float)
    lat = np.linspace(0, np.pi, rings + 1)[:, None]
    lon = np.linspace(0, 2 * np.pi, sides, endpoint=False)[None, :]
    unit = np.stack(np.broadcast_arrays(np.sin(lat) * np.cos(lon), np.cos(lat) * np.ones_like(lon),
                                        np.sin(lat) * np.sin(lon)), axis=-1)
    points = unit @ axes + np.asarray(center, float)
    lengths = np.maximum(np.linalg.norm(axes, axis=1), 1e-9)
    normals = (unit / lengths) @ (axes / lengths[:, None])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    _grid(batch, points, normals, color, obj_id)


def limb(batch, a, b, ra, rb, color, obj_id, sides=10, caps=True):
    """Smooth tapered tube from ``a`` to ``b`` with rounded ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = _unit(b - a)
    helper = np.array((1.0, 0, 0)) if abs(axis[1]) > 0.9 else np.array((0, 1.0, 0))
    u = _unit(np.cross(axis, helper))
    v = np.cross(axis, u)
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    radial = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    points = np.stack((a + radial * ra, b + radial * rb))
    _grid(batch, points, np.stack((radial, radial)), color, obj_id)
    if caps:
        for centre, r in ((a, ra), (b, rb)):
            if r > 1e-4:
                ellipsoid(batch, centre, np.stack((u, axis, v)) * r, color, obj_id, sides=sides, rings=4)


def lathe(batch, rings, right, forward, color, obj_id, sides=14):
    """Smooth body of stacked elliptical rings ``(centre, half_width, half_depth)``."""
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    points, normals = [], []
    for centre, rx, rz in rings:
        points.append(np.asarray(centre, float) + np.cos(angles)[:, None] * right * rx
                      + np.sin(angles)[:, None] * forward * rz)
        n = np.cos(angles)[:, None] * right / max(rx, 1e-6) + np.sin(angles)[:, None] * forward / max(rz, 1e-6)
        normals.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
    _grid(batch, np.stack(points), np.stack(normals), color, obj_id)


def draw(batch, P, obj_id, *, legs, arms, hip_y, shoulder_y, neck_y, palette,
         hair_style=0, materials=None, skirt=True):
    """Build the body.

    ``legs`` and ``arms`` are per-side ``(hip, knee, ankle)`` and
    ``(shoulder, elbow, hand)`` world points, left then right. ``palette`` has
    tunic, trousers, boots, skin, hair, trim and eye colours. ``materials`` is
    an optional ``dict(cloth=..., skin=...)`` of batch material tags.
    """
    origin = P(0, 1, 0)
    R, U, F = P(1, 1, 0) - origin, P(0, 2, 0) - origin, P(0, 1, 1) - origin
    s = float(np.linalg.norm(R))
    r_hat, u_hat, f_hat = R / s, _unit(U), _unit(F)
    pal = {k: np.asarray(v, float) for k, v in palette.items()}

    def use(kind):
        if materials:
            batch.current_material = materials[kind]

    def E(x, y, z, rx, ry, rz, color, sides=10, rings=6):
        ellipsoid(batch, P(x, y, z), np.stack((R * rx, U * ry, F * rz)), color, obj_id, sides, rings)

    def L(a, b, ra, rb, color, sides=10, caps=True):
        limb(batch, a, b, ra * s, rb * s, color, obj_id, sides, caps)

    use("cloth")
    for side, (hip, knee, ankle) in zip((-1, 1), legs):
        hip, knee, ankle = (np.asarray(q, float) for q in (hip, knee, ankle))
        L(hip, knee, .074, .056, pal["trousers"])
        shin = knee + (ankle - knee) * .42
        L(knee, shin, .056, .047, pal["trousers"])
        L(shin, ankle, .054, .043, pal["boots"])                     # a tall, close-fitting boot
        L(shin - _unit(ankle - knee) * .012 * s, shin + _unit(ankle - knee) * .03 * s,
          .06, .058, pal["boots"] * 1.25, caps=False)                # its turned cuff
        foot = ankle + f_hat * .065 * s - u_hat * .035 * s
        ellipsoid(batch, foot, np.stack((r_hat * .048, u_hat * .04, f_hat * .118)) * s, pal["boots"], obj_id, 10, 6)
        ellipsoid(batch, foot - u_hat * .03 * s, np.stack((r_hat * .05, u_hat * .014, f_hat * .122)) * s,
                  pal["boots"] * .6, obj_id, 10, 4)                  # the sole

    # Torso: hips, a drawn-in waist, chest and sloped shoulders.
    span = shoulder_y - hip_y
    level = lambda t: hip_y + span * t
    lathe(batch, [(P(0, level(-.06), 0), .135 * s, .10 * s), (P(0, level(.10), 0), .142 * s, .102 * s),
                  (P(0, level(.34), 0), .118 * s, .084 * s), (P(0, level(.70), .008), .158 * s, .104 * s),
                  (P(0, level(.93), 0), .168 * s, .092 * s), (P(0, level(1.08), 0), .10 * s, .07 * s),
                  (P(0, level(1.15), 0), .05 * s, .048 * s)], r_hat, f_hat, pal["tunic"], obj_id)
    if skirt:      # the tunic's skirt flares from the belt and stays open below
        lathe(batch, [(P(0, level(.30), 0), .124 * s, .09 * s), (P(0, level(.05), 0), .165 * s, .125 * s),
                      (P(0, level(-.28), 0), .215 * s, .17 * s), (P(0, level(-.40), 0), .235 * s, .19 * s)],
              r_hat, f_hat, pal["tunic"] * .86, obj_id, sides=16)
        lathe(batch, [(P(0, level(-.375), 0), .238 * s, .193 * s), (P(0, level(-.41), 0), .24 * s, .195 * s)],
              r_hat, f_hat, pal["trim"], obj_id, sides=16)           # hem band
    lathe(batch, [(P(0, level(.385), 0), .127 * s, .093 * s), (P(0, level(.30), 0), .13 * s, .096 * s)],
          r_hat, f_hat, pal["belt"], obj_id)
    E(0, level(.342), .096, .026, .024, .01, pal["trim"], 8, 4)      # buckle
    lathe(batch, [(P(0, level(1.19), 0), .058 * s, .056 * s), (P(0, level(1.07), .004), .088 * s, .074 * s)],
          r_hat, f_hat, pal["trim"], obj_id, sides=12)               # collar

    for side, (shoulder, elbow, hand) in zip((-1, 1), arms):
        shoulder, elbow, hand = (np.asarray(q, float) for q in (shoulder, elbow, hand))
        use("cloth")
        L(shoulder, elbow, .06, .046, pal["tunic"])
        wrist = elbow + (hand - elbow) * .82
        cuff = elbow + (hand - elbow) * .55
        L(elbow, cuff, .046, .04, pal["tunic"])
        L(cuff, wrist, .041, .033, pal["bracer"])
        L(cuff - _unit(hand - elbow) * .01 * s, cuff + _unit(hand - elbow) * .02 * s, .045, .044, pal["trim"], caps=False)
        use("skin")
        along = _unit(hand - elbow)
        across = _unit(np.cross(along, u_hat) if abs(along @ u_hat) < .95 else np.cross(along, f_hat))
        flat = np.cross(along, across)
        ellipsoid(batch, hand, np.stack((across * .03, along * .042, flat * .018)) * s, pal["skin"], obj_id, 8, 5)
        ellipsoid(batch, hand + along * .05 * s, np.stack((across * .027, along * .036, flat * .014)) * s,
                  pal["skin"], obj_id, 8, 5)                         # fingers, held together
        thumb = hand + (across * -side * .026 + along * .012) * s
        limb(batch, thumb, thumb + (along * .034 + across * -side * .012) * s, .011 * s, .008 * s, pal["skin"], obj_id, 6)

    # Neck and head, with a small chin, ears, nose, eyes, brows and mouth.
    use("skin")
    L(P(0, neck_y - .03, 0), P(0, neck_y + .10, .005), .041, .037, pal["skin"], caps=False)
    hy = neck_y + .215
    E(0, hy, 0, .112, .128, .118, pal["skin"], 16, 10)
    E(0, hy - .068, .028, .078, .07, .082, pal["skin"], 12, 6)       # jaw narrowing to the chin
    for side in (-1, 1):
        E(side * .108, hy - .012, -.012, .016, .03, .02, pal["skin"], 6, 4)
        E(side * .043, hy + .004, .104, .023, .019, .008, (.96, .96, .94), 8, 4)
        E(side * .043, hy + .002, .109, .0135, .016, .006, pal["eye"], 8, 4)
        E(side * .043, hy + .001, .113, .006, .008, .003, (.05, .06, .08), 6, 3)
        L(P(side * .02, hy + .034, .108), P(side * .068, hy + .038, .098), .0055, .004, pal["hair"] * .7, 5)
    E(0, hy - .028, .118, .011, .017, .012, pal["skin"] * .96, 6, 4)
    E(0, hy - .066, .104, .02, .0055, .006, (.72, .40, .38), 6, 3)

    # Hair: a cap over the crown and back, a parted fringe and tapering locks.
    use("cloth")
    hair = pal["hair"]
    E(0, hy + .03, -.022, .122, .118, .128, hair, 16, 8)
    for i, x in enumerate((-.085, -.045, -.005, .04, .08)):
        L(P(x * .7, hy + .125, .05), P(x, hy + .036 + .012 * (i % 2), .112), .03, .006, hair * (.94 + .04 * (i % 2)), 6)
    for side in (-1, 1):
        L(P(side * .1, hy + .07, .04), P(side * .118, hy - .10, .05), .03, .006, hair, 6)
    if hair_style in (0, 1):
        length = .30 if hair_style == 0 else .16
        for i, x in enumerate(np.linspace(-.105, .105, 7)):
            drop = length * (1 - .25 * abs(x) / .105) + .015 * (i % 2)
            L(P(x, hy + .04, -.10), P(x * 1.12, hy - drop, -.105 - .02 * (i % 3)), .034, .007,
              hair * (.92 + .04 * (i % 3)), 6)
    elif hair_style == 2:     # tied back in a long tail
        E(0, hy + .05, -.135, .04, .04, .04, hair, 8, 5)
        L(P(0, hy + .04, -.15), P(.02, hy - .22, -.21), .042, .03, hair, 8)
        L(P(.02, hy - .22, -.21), P(.03, hy - .42, -.17), .03, .006, hair * .94, 8)
        L(P(0, hy + .045, -.142), P(0, hy + .03, -.158), .046, .046, pal["trim"], 8, caps=False)
    else:                     # cropped at the nape, for figures that wear a hat
        for i, x in enumerate(np.linspace(-.1, .1, 5)):
            L(P(x, hy + .02, -.105), P(x * 1.05, hy - .10, -.10), .032, .008, hair * (.93 + .04 * (i % 2)), 6)
    if materials:
        batch.current_material = 0
