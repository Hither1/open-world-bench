"""Presentation-only shapes for box impostors (Cycles export).

Policy observations draw task fixtures as strict boxes (``models.entity``).
The offline presentation replaces them with softened, crafted forms that keep
the same footprint, height and colour, so each fixture still reads as the same
object. Nothing here collides, is observed by a policy, or uses a random
generator: every shape is a pure function of the fixture's size and colour.
"""
from __future__ import annotations

import numpy as np

_T = float(np.tan(np.pi / 8))
#: Boxes thinner than this stay plain: paper notes, glyph bars, inlays.
MIN_THICKNESS = 0.035


def _rounded_box_mesh(size, radius, taper):
    half = np.asarray(size, np.float64) / 2
    r = float(min(radius, 0.49 * half.min()))
    inner = half - r
    # Per-axis samples: the flat run, then two steps across the rounded edge.
    axes = [np.array((-h, -(a + r * _T), -a, a, a + r * _T, h)) for h, a in zip(half, inner)]
    tris, normals = [], []
    for d in range(3):
        u, v = (d + 1) % 3, (d + 2) % 3
        gu, gv = np.meshgrid(axes[u], axes[v], indexing="ij")
        for sign in (-1.0, 1.0):
            q = np.zeros(gu.shape + (3,))
            q[..., u], q[..., v], q[..., d] = gu, gv, sign * half[d]
            core = np.clip(q, -inner, inner)
            n = q - core
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
            p = core + r * n
            a, b, c, e = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
            na, nb, nc, ne = n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]
            tris += [np.stack((a, b, c), -2).reshape(-1, 3, 3), np.stack((a, c, e), -2).reshape(-1, 3, 3)]
            normals += [np.stack((na, nb, nc), -2).reshape(-1, 3, 3), np.stack((na, nc, ne), -2).reshape(-1, 3, 3)]
    tris, normals = np.concatenate(tris), np.concatenate(normals)
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    tris, normals = tris[area > 1e-10], normals[area > 1e-10]
    if taper:
        # Narrow toward the top; the base keeps the full footprint.
        k = 1 - taper * (tris[..., 1] + half[1]) / (2 * half[1])
        tris = tris.copy()
        tris[..., 0] *= k
        tris[..., 2] *= k
    return tris, normals


def rounded_box(batch, center, size, color, yaw=0.0, obj_id=1, emissive=0.0, radius=None, taper=0.0):
    """A box with rounded edges and smooth edge normals, inside the same bounds."""
    size = np.asarray(size, np.float64)
    if radius is None:
        radius = min(0.16 * float(size.min()), 0.06)
    tris, normals = _rounded_box_mesh(size, radius, taper)
    if yaw:
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        tris, normals = tris @ rot.T, normals @ rot.T
    batch.add(tris + np.asarray(center, np.float64), color, obj_id, emissive, vertex_normals=normals)


def is_box(e):
    return e.get("kind") == "build_preview" or e.get("shape") == "box"


def box_entity(batch, e, loose=False):
    """Draw one box impostor as a crafted fixture of the same size and colour.

    Slender boxes become turned posts with a collar and a cap. Stocky ones
    become a plinth, a slightly tapered body and a cap slab. Small plates and
    tags only lose their sharp edges. ``loose`` physics bodies keep their full
    box so stacked crates still meet flush."""
    p = np.asarray(e["pos"], np.float64)
    height, radius = float(e.get("height", 1)), float(e.get("radius", 0.4))
    sid = e.get("semantic", 1)
    col = np.asarray(e.get("color", (150, 160, 90)), np.float64) / 255
    glow = 1.0 if e.get("emissive") else 0.0
    yaw = float(e.get("yaw", 0.0))
    width = 2 * radius
    base, top = p - (0, height / 2, 0), p + (0, height / 2, 0)
    dark, light = col * 0.62, np.clip(col * 1.12 + 0.03, 0, 1)
    if e.get("kind") == "build_preview" or min(width, height) < 0.3:
        rounded_box(batch, p, (width, height, width), col, yaw, sid, glow)
    elif height >= 3 * width and radius <= 0.3:
        collar, cap = min(0.12 * height, 0.14), min(0.5 * radius, 0.09)
        batch.tube(base, base + (0, collar, 0), radius * 1.3, dark, sid, end_radius=radius * 1.12, sides=14)
        batch.tube(base + (0, collar, 0), top - (0, cap, 0), radius, col, sid, end_radius=radius * 0.86, sides=14)
        batch.ellipsoid(top - (0, cap, 0), (radius * 1.08, cap * 1.6, radius * 1.08), light, 0.0, sid)
    elif loose:
        # Carved ancient iron/stone counterweight block inside the exact same
        # footprint & height (stacked crates still meet flush, tests stay exact).
        prev_mat = getattr(batch, "current_material", 0)
        batch.current_material = 4
        inner_col = np.clip(col * 0.78 + np.array((0.04, 0.04, 0.05)), 0, 1)
        frame_col = np.clip(col * 0.45 + np.array((0.06, 0.05, 0.04)), 0, 1)
        rune_col = (0.24, 0.76, 0.84) if float(col.mean()) > 0.55 else (0.76, 0.56, 0.24)
        # Recessed beveled core inside the exact outer frame bounds.
        rounded_box(batch, p, (width * 0.90, height * 0.90, width * 0.90), inner_col, yaw, sid, glow, radius=min(width, height) * 0.08)
        # Top/bottom forged iron collar rims reaching exact full bounds.
        rim_h = min(height * 0.14, 0.14)
        rounded_box(batch, base + (0, rim_h / 2, 0), (width, rim_h, width), frame_col, yaw, sid, radius=rim_h * 0.25)
        rounded_box(batch, top - (0, rim_h / 2, 0), (width, rim_h, width), frame_col, yaw, sid, radius=rim_h * 0.25)
        # Four vertical corner brackets flush with the outer bounds.
        bw = min(width * 0.16, 0.14)
        off = width / 2 - bw / 2
        c_y, s_y = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]])
        for sx in (-off, off):
            for sz in (-off, off):
                cp = p + np.array((sx, 0.0, sz)) @ rot.T
                rounded_box(batch, cp, (bw, height, bw), frame_col, yaw, sid, radius=bw * 0.2)
        # Central Magnesis-inspired inlaid glyph band across the recessed body.
        batch.current_material = 0
        rounded_box(batch, p, (width * 0.93, min(height * 0.12, 0.10), width * 0.93), rune_col, yaw, sid,
                    emissive=0.45, radius=0.02)
        batch.current_material = prev_mat
    else:
        plinth, cap = min(0.1 * height, 0.12), min(0.08 * height, 0.09)
        body = height - plinth - cap
        rounded_box(batch, base + (0, plinth / 2, 0), (width, plinth, width), dark, yaw, sid, radius=plinth * 0.3)
        rounded_box(batch, base + (0, plinth + body / 2, 0), (width * 0.9, body, width * 0.9), col, yaw, sid,
                    glow, taper=0.06)
        rounded_box(batch, top - (0, cap / 2, 0), (width * 0.97, cap, width * 0.97), light, yaw, sid,
                    radius=cap * 0.35)


def signal_inlay(batch, pos, color):
    """Walkable reporting beacon with a brass rim and a coloured annulus.

    The start court doubles as the reporting station. One signal can share
    the spawn and another the inspection post, so keep the band visible
    outside the post's square foot even when the centre is occupied.
    """
    x, y, z = (float(v) for v in pos)
    floor = y - 1.0
    material = batch.current_material
    batch.current_material = 4
    bronze = (.54, .38, .16)
    batch.tube((x, floor, z), (x, floor + .004, z), .51, bronze, sides=48)
    batch.current_material = 0
    batch.tube((x, floor + .003, z), (x, floor + .006, z), .47, color, sides=48)
    batch.current_material = 4
    batch.tube((x, floor + .005, z), (x, floor + .008, z), .38, bronze, sides=48)
    batch.current_material = 1
    batch.tube((x, floor + .007, z), (x, floor + .009, z), .35, (.35, .33, .29), sides=48)
    batch.current_material = material


def control_post(batch, pos, color, *, wheel=False, tone=1.0):
    """A control post: stone foot, turned timber shaft with iron collars and a
    bronze bezel holding the coloured state lens (which faces +-z, as the plain
    disc did). ``wheel`` adds a valve hand-wheel behind the lens. ``pos`` is the
    lens centre, one metre above the floor in the reference courses."""
    x, y, z = (float(v) for v in pos)
    wood, iron, bronze = np.array((.40, .29, .18)) * tone, (.17, .16, .15), (.50, .37, .17)
    material = getattr(batch, "current_material", 0)
    batch.current_material = 1
    rounded_box(batch, (x, y - .95, z), (.52, .1, .52), np.array((.50, .48, .43)) * tone, radius=.03)
    rounded_box(batch, (x, y - .87, z), (.4, .07, .4), np.array((.44, .42, .38)) * tone, radius=.025)
    batch.current_material = 2
    batch.tube((x, y - .84, z), (x, y - .70, z), .15, wood * .85, end_radius=.105, sides=14)
    batch.tube((x, y - .70, z), (x, y - .22, z), .105, wood, end_radius=.095, sides=14)
    batch.tube((x, y - .22, z), (x, y - .10, z), .095, wood * .92, end_radius=.14, sides=14)
    rounded_box(batch, (x, y + .33, z), (.74, .05, .34), wood * .7, radius=.02)      # weather hood
    batch.current_material = 4
    for collar in (y - .70, y - .22):
        batch.tube((x, collar - .018, z), (x, collar + .018, z), .118, iron, sides=14)
    batch.tube((x, y, z - .085), (x, y, z + .085), .31, bronze, sides=24)                # bezel
    batch.tube((x, y, z - .10), (x, y, z + .10), .27, np.asarray(bronze) * .55, sides=24)
    if wheel:
        for face in (-.15, .15):
            ring = [(x + .4 * np.cos(a), y + .4 * np.sin(a), z + face) for a in np.linspace(0, 2 * np.pi, 17)]
            for a, b in zip(ring[:-1], ring[1:]):
                batch.tube(a, b, .026, iron, sides=8)
            for a in ring[:-1:4]:
                batch.tube((x, y, z + face), a, .018, iron, sides=8)
    batch.current_material = 0
    batch.ellipsoid((x, y, z), (.235, .235, .135), color)
    batch.current_material = material
