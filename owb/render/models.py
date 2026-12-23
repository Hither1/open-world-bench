"""Original procedural foliage, camp props and traveler meshes for Wildlands."""
from __future__ import annotations

import numpy as np

from open_world_bench.render.meshes import MeshBatch

from ..core import blocks as B
from ..core import noise as N


class ModelBatch(MeshBatch):
    """MeshBatch plus optional smooth normals for rounded organic shapes."""
    def __init__(self):
        super().__init__()
        self.smooth_normals = []

    def add(self, tris, color, obj_id=1, emissive=0.0, normals=None, vertex_normals=None, material=None):
        tris = np.asarray(tris, np.float32).reshape(-1, 3, 3)
        if not len(tris):
            return
        super().add(tris, color, obj_id, emissive, material=material)
        normals = normals if normals is not None else vertex_normals
        self.smooth_normals.append(np.zeros_like(tris) if normals is None else np.asarray(normals, np.float32))

    def extend(self, other):
        for name in ("verts", "colors", "emissive", "ids", "normals", "smooth_normals", "material_ids"):
            getattr(self, name).extend(getattr(other, name))

# Subdivided octahedron: a rounded silhouette with only 32 faces.
_V = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
               (0, 0, 1), (0, 0, -1)], np.float32)
_F = np.array([(2, 0, 4), (2, 4, 1), (2, 1, 5), (2, 5, 0),
               (3, 4, 0), (3, 1, 4), (3, 5, 1), (3, 0, 5)])
_TRIS = []
for a, b, c in _V[_F]:
    ab, bc, ca = (a + b) / np.sqrt(2), (b + c) / np.sqrt(2), (c + a) / np.sqrt(2)
    _TRIS.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
_SPHERE = np.asarray(_TRIS, np.float32)


def ellipsoid(batch, pos, radii, color, semantic, yaw=0):
    vertices = _SPHERE * np.asarray(radii, np.float32)
    normals = _SPHERE / np.maximum(np.asarray(radii, np.float32), 1e-6)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-6)
    if yaw:
        c, s = np.cos(yaw), np.sin(yaw)
        vertices = vertices @ np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)), np.float32)
        normals = normals @ np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)), np.float32)
    batch.add(vertices + np.asarray(pos, np.float32), color, semantic, vertex_normals=normals)


def branch(batch, start, end, radius, color, semantic, taper=0.7):
    start, end = np.asarray(start), np.asarray(end)
    axis = end - start
    axis = axis / max(np.linalg.norm(axis), 1e-6)
    right = np.cross(axis, (0, 0, 1))
    if np.linalg.norm(right) < 0.01:
        right = np.cross(axis, (1, 0, 0))
    right /= max(np.linalg.norm(right), 1e-6)
    other = np.cross(axis, right)
    angles = np.arange(6) * (np.pi / 3)
    ring = (np.cos(angles)[:, None] * right + np.sin(angles)[:, None] * other) * radius
    low, high = start + ring, end + ring * taper
    for i in range(6):
        j = (i + 1) % 6
        batch.quad(low[i], low[j], high[j], high[i], color, semantic)


def leaf_spray(batch, center, radius, color, seed, count=24):
    """Folded, pointed leaves with open space between them, rather than a solid ball."""
    i = np.arange(count)
    u, v = N.hash_unit(i, i, seed), N.hash_unit(i, i, seed + 9)
    a = i * 2.39996 + seed
    y = 2 * u - 1
    d = np.stack((np.cos(a) * np.sqrt(1 - y*y), y, np.sin(a) * np.sqrt(1 - y*y)), axis=1)
    centers = np.asarray(center) + d * radius * (0.55 + 0.45 * v[:, None])
    length = radius * (0.22 + 0.16 * v)
    tangent = np.stack((-np.sin(a), np.zeros(count), np.cos(a)), axis=1)
    axis = d * length[:, None]
    side = tangent * length[:, None] * 0.42
    for k in range(count):
        mid = centers[k] + (0, length[k] * 0.18, 0)
        batch.add([[centers[k] - axis[k], centers[k] + side[k], mid],
                   [centers[k] + side[k], centers[k] + axis[k], mid],
                   [centers[k] + axis[k], centers[k] - side[k], mid],
                   [centers[k] - side[k], centers[k] - axis[k], mid]],
                  np.asarray(color) * (0.80 + u[k] * 0.38), B.SEM_TREE,
                  vertex_normals=np.tile((d[k] + (0, 1.8, 0)) / np.linalg.norm(d[k] + (0, 1.8, 0)), (4, 3, 1)))


def tree(batch, pos, height, kind, variation, detail=1):
    p = np.asarray(pos, np.float32)
    trunk = (0.29, 0.24, 0.17)
    leaf = np.array((0.28, 0.43, 0.16)) * (0.88 + variation * 0.22)
    if kind == "golden":
        leaf = np.array((0.80, 0.63, 0.20)) * (0.9 + variation * 0.16)
        trunk = (0.45, 0.40, 0.29)
    sid = B.SEM_TREE
    lean = np.array((np.cos(variation * 13), 0, np.sin(variation * 13))) * height * 0.055
    fork = p + (0, height * 0.56, 0) + lean
    branch(batch, p, fork, 0.36, trunk, sid, taper=0.68)
    branch(batch, fork, p + (0, height, 0) + lean * 1.8, 0.24, trunk, sid, taper=0.22)
    if detail:
        for a in np.arange(5) * 1.256 + variation * 6:
            root = p + (np.cos(a) * 0.85, 0.02, np.sin(a) * 0.85)
            branch(batch, root, p + (0, 0.75, 0), 0.09, trunk, sid, taper=2.2)
    if kind == "pine":
        for level in range(5):
            y = height * (0.20 + level * 0.15)
            radius = height * (0.32 - level * 0.052)
            col = np.array((0.19, 0.34, 0.23)) * (0.85 + level * 0.07)
            batch.cone(p + (0, y, 0), radius, height * 0.34, col, sides=9, obj_id=sid)
            if detail:
                for a in np.arange(5) * 1.257 + level:
                    tip = p + (np.cos(a) * radius * 0.75, y + 0.1, np.sin(a) * radius * 0.75)
                    leaf_spray(batch, tip, radius * 0.45, col, level * 91 + int(a * 9), 7)
    elif kind == "dead":
        for side in (-1, 1):
            branch(batch, p + (0, height * 0.65, 0), p + (side * 1.2, height * 0.9, 0.4),
                   0.16, trunk, sid, taper=0.3)
    elif kind == "palm":
        for angle in np.arange(7) * (2 * np.pi / 7):
            d = np.array((np.cos(angle), 0, np.sin(angle)))
            r = np.array((-d[2], 0, d[0])) * 0.55
            base = p + (0, height, 0)
            tip = base + d * 3.1 - (0, 0.7, 0)
            mid = base + d * 1.5 + (0, 0.5, 0)
            batch.quad(base, mid + r, tip, mid - r, leaf, sid)
    else:
        radius = min(3.3, height * 0.48 + 0.4)
        count = (7, 11, 16)[detail]
        for k in range(count):
            a = k * 2.39996 + variation * 6.28
            v = (k + 0.5) / count
            ring = np.sqrt(v) * radius * 0.8
            center = p + lean + (np.cos(a) * ring, height + radius * (0.62 - 0.9 * v), np.sin(a) * ring)
            size = radius * (0.42 if detail else 0.59) * (0.83 + 0.22 * np.sin(k * 7 + variation))
            col = leaf * (0.78 + 0.28 * (1 - v) + 0.15 * np.sin(k * 3.1))
            ellipsoid(batch, center, (size, size * 0.68, size * 0.9), col, sid, a)
            if k % 3 == 0:
                branch(batch, fork, center, 0.13, trunk, sid, taper=0.18)
            if detail:
                leaf_spray(batch, center, size * 1.12, col * 1.07,
                           k * 73 + int(variation * 10000), 9 if detail == 1 else 16)


def grass(batch, pos, variation, time, flower=False, detail=1):
    p = np.asarray(pos, np.float32)
    bend = np.sin(time * 1.8 + p[0] * 0.35 + p[2] * 0.2) * 0.12
    for k in range((4, 7, 10)[detail]):
        angle = variation * 6.28 + k * 2.4
        offset = np.array((np.cos(angle), 0, np.sin(angle))) * 0.25
        right = np.array((-np.sin(angle), 0, np.cos(angle))) * 0.035
        base = p + offset
        h = (0.28 + variation * 0.37) * (0.7 + 0.3 * np.sin(k * 5.1))
        mid = base + offset * 0.32 + (bend * 0.3, h * 0.58, 0)
        tip = base + offset * 0.9 + (bend, h, 0.08)
        col = np.array((0.42, 0.55, 0.22)) * (0.78 + 0.035 * k + variation * 0.28)
        batch.add([[base - right, base + right, mid + right * 0.6],
                   [base - right, mid + right * 0.6, tip]], col, B.SEM_PLANT,
                  vertex_normals=np.tile((0, 1, 0), (2, 3, 1)))
    if flower:
        ellipsoid(batch, p + (0, 0.6, 0), (0.13, 0.10, 0.13), (0.92, 0.80, 0.47), B.SEM_PLANT)


PATROL_COAT = (185, 61, 39)
FREIGHT_COAT = (226, 146, 36)


def field_kit(batch, p, sid, scale, freight):
    """Local-frame gear works on foot, in the saddle and on a moving deck."""
    shell = (.16, .19, .27) if freight else (.11, .24, .18)
    band = (.98, .74, .20) if freight else (.94, .88, .68)
    # A ribbed hardhat or a short-brimmed forestry hat.
    ellipsoid(batch, p(0, 1.735, -.01), np.array((.20, .13, .20))*scale,
              band if freight else shell, sid)
    brim = .215 if freight else .276
    ellipsoid(batch, p(0, 1.69, .035), np.array((brim, .028, brim))*scale, shell, sid)
    # Canvas rucksack or a rigid battery case, with a reflective twin stripe.
    for x in (-.09, 0, .09):
        branch(batch, p(x, .88, -.21), p(x, 1.29, -.21), .108*scale, shell, sid, taper=1)
    for y in (1.025, 1.105):
        branch(batch, p(-.16, y, -.31), p(.16, y, -.31), .018*scale, band, sid, taper=1)
    if freight:
        for x in (-.14, .14):
            branch(batch, p(x, .89, -.30), p(x, 1.31, -.30), .028*scale, band, sid, taper=1)
        ellipsoid(batch, p(0, 1.75, .19), np.array((.065, .05, .065))*scale, (.96,.94,.83), sid)
    else:
        # Bedroll across the pack and a whip aerial on the left strap.
        branch(batch, p(-.25, 1.34, -.27), p(.25, 1.34, -.27), .087*scale, band, sid, taper=1)
        for x in (-.16, .16):
            branch(batch, p(x-.02, 1.34, -.27), p(x+.02, 1.34, -.27), .092*scale, shell, sid, taper=1)
        branch(batch, p(-.19, 1.18, -.19), p(-.32, 1.93, -.19), .012*scale, shell, sid)


def traveler(batch, feet, yaw, height=1.75, color=np.asarray(FREIGHT_COAT)/255,
             semantic=B.SEM_SELF, phase=0, gliding=False, pose=None, fine=False):
    """Tapered cloth, rounded head, articulated limbs, field gear.

    ``pose`` (owb.render.pose, presentation only) poses the limbs for an action
    or a way of moving; without it this is the walk cycle or the glide.
    ``fine`` (presentation only) builds the smooth, slender body of
    open_world_bench.render.figure on the same joints."""
    fine = fine or bool(getattr(batch, "presentation_detail", False))
    legs, arms = [], []
    feet, scale = np.asarray(feet), height / 1.75
    forward = np.array((np.cos(yaw), 0, np.sin(yaw)))
    right = np.array((-forward[2], 0, forward[0]))
    kind = pose["kind"] if pose else None
    t = pose.get("t", phase) if pose else phase
    if kind == "climb" and pose and pose.get("wall_yaw") is not None:
        yaw = float(pose["wall_yaw"])
        forward = np.array((np.cos(yaw), 0, np.sin(yaw)))
        right = np.array((-forward[2], 0, forward[0]))
    # Lean of the whole figure (radians, forward positive) about ``pivot``
    # metres up, and how far the body above the knees sinks.
    lean, pivot, sink = dict(sprint=(.2, 0, 0), swim=(1.05, .8, 0), pull=(-.2, 0, 0), crouch=(.3, 0, .3),
                             strike=(-.08, 0, 0), two_hand=(.1, 0, 0), reach=(.07, 0, 0),
                             air=(.1, 0, 0), climb=(.09, .75, 0)).get(kind, (0, 0, 0))

    def p(x, y, z=0):
        if sink and y > 0.5:
            y = y - sink
        if lean:
            d = y - pivot
            y, z = pivot + d * np.cos(lean) - z * np.sin(lean), z * np.cos(lean) + d * np.sin(lean)
        return feet + scale * (right * x + np.array((0, y, 0)) + forward * z)

    def aimed(sign, pitch, spread=.20, length=.56):
        """Elbow and hand of an arm held out along the view direction."""
        up, out = np.sin(pitch), np.cos(pitch)
        return ((sign * (spread + .05), 1.30 + up * .28 - .05, out * .28),
                (sign * spread, 1.30 + up * length, out * length))

    def arm(sign, swing):
        if gliding:
            return (sign * 0.48, 1.46, -swing * 0.6), (sign * 0.65, 1.58, -swing)
        pitch = float(np.clip(pose.get("pitch", 0), -.9, .6)) if pose else 0
        a = np.sin(t) * sign
        if kind == "two_hand": return aimed(sign, pitch, .13)
        if kind == "pull": return aimed(sign, -.5, .12, .6)
        if kind == "climb":
            # Braced 4-point cliff grip sized to agent_radius=0.35 m so hands and
            # toes meet the rock face cleanly without torso/knee wall clipping.
            c_a = (0.45 * sign) if (pose and pose.get("hanging")) else a
            reach_z = 0.04 * max(c_a, 0.0)
            return ((sign * 0.35, 1.44 + 0.11 * c_a, 0.16 + reach_z * 0.6),
                    (sign * 0.25, 1.76 + 0.20 * c_a, 0.28 + reach_z))
        if kind == "swim": return (sign * .36, 1.52, .12), (sign * (.3 + .2 * max(a, 0)), 1.86 + .1 * a, .10)
        if kind == "air": return (sign * .50, 1.40, 0), (sign * .72, 1.52, .05)
        if sign > 0:
            if kind == "reach": return aimed(sign, pitch)
            if kind == "crouch": return aimed(sign, -.95)
            if kind == "strike": return (.36, 1.52, .05), (.30, 1.78, -.10)
            if kind in ("eat", "call"): return (.34, 1.12, .18), (.10, 1.50, .20)
            if kind == "shoulder": return (.40, 1.50, -.05), (.30, 1.55, -.24)
        elif kind == "strike": return (-.30, 1.15, .20), (-.22, 1.20, .42)
        elif kind == "crouch": return (-.30, 1.10, .15), (-.20, .92, .30)
        return (sign * 0.30, 1.08, -swing * 0.6), (sign * 0.33, 0.86, -swing)

    def leg(sign, swing):
        """Knee, ankle and boot centre."""
        a = np.sin(t) * sign
        if kind == "crouch": return (sign * .16, .38, .24), (sign * .15, .10, 0), (sign * .15, .08, .08)
        if kind == "air": return (sign * .15, .50, .16), (sign * .15, .26, -.10), (sign * .15, .22, -.04)
        if kind == "climb":
            # Opposite-limb coordination: knee rises with the opposite reaching hand.
            c_a = (0.45 * sign) if (pose and pose.get("hanging")) else a
            step = -c_a
            push_z = 0.04 * max(step, 0.0)
            return ((sign * 0.25, 0.56 + 0.14 * step, 0.18 + push_z),
                    (sign * 0.20, 0.20 + 0.16 * step, 0.15 + push_z),
                    (sign * 0.20, 0.18 + 0.16 * step, 0.24 + push_z))
        if kind == "swim":
            k = np.sin(t * 1.5) * .12 * sign
            return (sign * .13, .43, -k * .5), (sign * .15, .10, k), (sign * .15, .04, k)
        if kind in ("pull", "strike", "two_hand", "reach"):
            s = (.22 if kind == "pull" else .10) * sign
            return (sign * .15, .43, s * .6 + .04), (sign * .16, .10, s), (sign * .16, .08, .08 + s)
        # The fine figure draws its sole .035 + .030 + .014 m below
        # the ankle. Anchor a neutral stance at the supplied feet position.
        ankle_y = .079 if fine and not lean else .10
        return (sign * 0.14, 0.43, swing * 0.6), (sign * 0.15, ankle_y, swing), (sign * 0.15, 0.08, 0.08 + swing)

    boot, skin, leather = (0.25, 0.23, 0.19), (0.82, 0.66, 0.46), (0.37, 0.27, 0.17)
    for sign in (-1, 1):
        swing = np.sin(phase) * (0.32 if kind == "sprint" else 0.16) * sign
        knee, ankle, sole = leg(sign, swing)
        knee = p(*knee)
        shoulder = p(sign * (0.20 if fine else 0.27), 1.30)
        elbow, hand = arm(sign, swing)
        elbow, hand = p(*elbow), p(*hand)
        legs.append((p(sign * 0.10, 0.79), knee, p(*ankle))); arms.append((shoulder, elbow, hand))
        if not fine:
            branch(batch, p(sign * 0.13, 0.79), knee,
                   0.09 * scale, (0.63, 0.61, 0.46), semantic, taper=0.85)
            branch(batch, knee, p(*ankle),
                   0.085 * scale, boot, semantic, taper=0.8)
            ellipsoid(batch, p(*sole), (0.105 * scale, 0.08 * scale, 0.18 * scale),
                      boot, semantic, -yaw)
            branch(batch, shoulder, elbow, 0.09 * scale, color, semantic)
            branch(batch, elbow, hand, 0.065 * scale, leather, semantic, taper=0.8)
            ellipsoid(batch, hand, (0.075 * scale,) * 3, skin, semantic)
        if kind == "strike" and sign > 0:      # the drawn blade, raised
            branch(batch, hand, p(.27, 1.92, -.16), 0.03 * scale, leather, semantic)
            branch(batch, p(.27, 1.92, -.16), p(.22, 2.42, -.58), 0.028 * scale,
                   (0.71, 0.73, 0.74), semantic, taper=0.35)
    if fine:
        from open_world_bench.render import figure
        figure.draw(batch, p, semantic, legs=legs, arms=arms, hip_y=0.80, shoulder_y=1.30, neck_y=1.37,
                    palette=dict(tunic=color, trousers=(0.63, 0.61, 0.46), boots=boot, skin=skin, hair=(0.15, 0.11, 0.10),
                                 trim=(0.70, 0.53, 0.27), belt=leather, bracer=leather, eye=(0.15, 0.30, 0.32)))
    else:
        batch.ellipsoid(p(0, 1.16), np.array((0.17, 0.28, 0.23)) * scale,
                        color, -yaw, semantic, sides=12, rings=6)
        batch.cone(p(0, 0.68), 0.28 * scale, 0.32 * scale, np.asarray(color) * 0.9,
                   sides=10, obj_id=semantic, taper=0.70)
        batch.cone(p(0, 0.94), 0.205 * scale, 0.06 * scale, leather, sides=10, obj_id=semantic, taper=1)
        branch(batch, p(0, 1.37), p(0, 1.48), 0.07 * scale, skin, semantic)
        batch.ellipsoid(p(0, 1.56, 0.015), np.array((0.15, 0.195, 0.15)) * scale,
                        skin, -yaw, semantic, sides=12, rings=6)
        hair = (0.15, 0.11, 0.10)
        batch.ellipsoid(p(0, 1.69, -0.025), np.array((0.165, 0.125, 0.17)) * scale,
                        hair, -yaw, semantic, sides=12, rings=5)
        for sign in (-1, 1):
            branch(batch, p(sign * 0.14, 1.67), p(sign * 0.16, 1.44, -0.03),
                   0.065 * scale, hair, semantic, taper=0.12)
            branch(batch, p(sign * 0.10, 1.73, 0.10), p(sign * 0.12, 1.60, 0.15),
                   0.055 * scale, hair, semantic, taper=0.06)
            ellipsoid(batch, p(sign * 0.065, 1.57, 0.15), np.array((0.023, 0.027, 0.012)) * scale,
                      (0.15, 0.26, 0.27), semantic, -yaw)
    if semantic == B.SEM_SELF:
        field_kit(batch, p, semantic, scale, freight=color[1] > .46)
    if gliding:
        # Sculpted wooden-framed Upland paraglider with cambered sail panels.
        branch(batch, p(-0.62, 1.58, 0.0), p(0.62, 1.58, 0.0), 0.024, leather, semantic)
        branch(batch, p(0.0, 2.38, -0.52), p(0.0, 2.40, 0.92), 0.030, leather, semantic)
        for sign in (-1, 1):
            # Inner & outer cambered cloth panels + leading/trailing spars.
            batch.quad(p(0, 2.40, -0.48), p(sign * 0.95, 2.24, -0.36),
                       p(sign * 0.82, 2.28, 0.98), p(0, 2.40, 0.88), (0.86, 0.79, 0.58), semantic)
            batch.quad(p(sign * 0.95, 2.24, -0.36), p(sign * 1.78, 1.98, -0.18),
                       p(sign * 1.36, 2.08, 1.12), p(sign * 0.82, 2.28, 0.98), color, semantic)
            branch(batch, p(0, 2.40, -0.48), p(sign * 1.78, 1.98, -0.18), 0.026, leather, semantic)
            branch(batch, p(0, 2.40, 0.20), p(sign * 1.52, 2.04, 0.46), 0.018, leather, semantic)
            branch(batch, p(sign * 0.60, 1.58, 0.0), p(sign * 1.05, 2.22, 0.12), 0.018, leather, semantic)


def prop(batch, block, pos, time=0):
    p = np.asarray(pos, np.float32)
    stone, sid = (0.40, 0.43, 0.39), B.SEM_INTERACTIVE
    if block == B.COOKPOT:
        ellipsoid(batch, p + (0, 0.35, 0), (0.48, 0.34, 0.48), (0.22, 0.26, 0.25), sid)
        batch.cone(p + (0, 0.52, 0), 0.43, 0.07, (0.12, 0.16, 0.15), 12, sid, taper=1)
        for x, z in ((-0.3, -0.2), (0.3, -0.2), (0, 0.3)):
            branch(batch, p + (x, 0, z), p + (x * 0.8, 0.3, z * 0.8), 0.06, stone, sid)
    elif block in (B.CAMPFIRE, B.CAMPFIRE_LIT):
        for angle in np.arange(8) * np.pi / 4:
            ellipsoid(batch, p + (np.cos(angle) * 0.42, 0.08, np.sin(angle) * 0.42),
                      (0.16, 0.12, 0.15), stone, sid)
        for side in (-1, 1):
            branch(batch, p + (-0.32, 0.15, side * 0.24), p + (0.32, 0.15, -side * 0.24),
                   0.10, (0.35, 0.25, 0.14), sid)
        if block == B.CAMPFIRE_LIT:
            batch.cone(p + (0, 0.12, 0), 0.3, 0.7 + 0.12 * np.sin(time * 6),
                       (1, 0.57, 0.17), 7, B.SEM_FIRE, emissive=1)
    elif block == B.BUSH:
        ellipsoid(batch, p + (0, 0.4, 0), (0.65, 0.55, 0.6), (0.36, 0.49, 0.20), B.SEM_PLANT)
    elif block in (B.FIRE, B.TORCH_WALL):
        if block == B.TORCH_WALL:
            branch(batch, p, p + (0, 0.65, 0), 0.07, (0.32, 0.24, 0.13), B.SEM_FIRE)
        batch.cone(p + (0, 0.25, 0), 0.25, 0.8 + 0.1 * np.sin(time * 7),
                   (1, 0.57, 0.16), 7, B.SEM_FIRE, emissive=1)
    elif block == B.CRYSTAL:
        batch.cone(p, 0.4, 1.3, (0.47, 0.79, 0.82), 5, B.SEM_ORE, emissive=0.35)
    elif block == B.VINE:
        for side in (-1, 1):
            branch(batch, p + (side * 0.18, 0, 0), p + (side * 0.12, 1, 0.06),
                   0.035, (0.35, 0.49, 0.18), B.SEM_PLANT)
    elif block == B.GLASS:
        batch.box(p + (0, 0.5, 0), (1, 1, 1), (0.51, 0.72, 0.73), obj_id=B.SEM_STRUCTURE)


def entity(batch, e, time):
    p = np.asarray(e["pos"], np.float32)
    height, radius = e.get("height", 1), e.get("radius", 0.4)
    sid = e.get("semantic", B.SEM_MONSTER)
    col = np.asarray(e.get("color", (150, 160, 90))) / 255
    if sid == B.SEM_MONSTER and e.get("kind") in ("thorn_runner", "crag_beetle", "spore_crab", "fire_spore_crab", "ice_spore_crab", "electro_spore_crab"):
        from .creatures import carapace
        carapace(batch, e, time, False)
    elif sid in (B.SEM_SELF, B.SEM_NPC) or (sid == B.SEM_MONSTER and height > 1.3):
        traveler(batch, p - (0, height / 2, 0), e.get("yaw", 0), height, col, sid,
                 e.get("phase", 0), e.get("gliding", False), e.get("pose"), e.get("fine", False))
    elif e.get("kind") == "sky_mushroom":
        branch(batch, p, p + (0, height * 0.8, 0), 0.22, (0.42, 0.55, 0.48), sid)
        ellipsoid(batch, p + (0, height * 0.82, 0), (radius, height * 0.22, radius), col, sid)
        batch.cone(p + (0, height * 0.68, 0), radius * 0.9, 0.12,
                   (0.44, 0.82, 0.72), 12, sid, emissive=0.45, taper=1)
    elif e.get("kind") == "sky_ring":
        # An original segmented relic, suspended inside the masonry arch.
        for i in range(24):
            angle, end = i * np.pi / 12, (i + 0.75) * np.pi / 12
            a = p + np.array((0, np.sin(angle), np.cos(angle))) * radius
            b = p + np.array((0, np.sin(end), np.cos(end))) * radius
            branch(batch, a, b, 0.10, (0.24, 0.58, 0.51), sid, taper=1)
            if i % 3 == 0:
                batch.box(a, (0.16, 0.16, 0.16), col, obj_id=sid, emissive=0.8)
        batch.cone(p - (0, 0.65, 0), 0.26, 1.1, col, 5, sid, emissive=0.7)
    elif e.get("kind") == "build_preview" or e.get("shape") == "box":
        batch.box(p, (radius * 2, height, radius * 2), col, obj_id=sid)
    elif e.get("kind") == "chest":
        batch.box(p, (0.9, 0.5, 0.65), (0.40, 0.27, 0.13), obj_id=sid)
        ellipsoid(batch, p + (0, 0.25, 0), (0.46, 0.22, 0.33), (0.55, 0.42, 0.20), sid)
        for x in (-0.28, 0.28):
            batch.box(p + (x, 0.12, 0), (0.06, 0.58, 0.69), (0.70, 0.59, 0.30), obj_id=sid)
    elif e.get("kind") == "plant":
        branch(batch, p - (0, 0.4, 0), p + (0, 0.1, 0), 0.035, (0.29, 0.43, 0.13), sid)
        ellipsoid(batch, p + (0.08, 0, 0), (0.16, 0.20, 0.16), (0.79, 0.28, 0.13), sid)
        ellipsoid(batch, p + (-0.11, -0.12, 0), (0.19, 0.07, 0.12), (0.43, 0.58, 0.20), sid)
    else:
        ellipsoid(batch, p, (radius, height / 2, radius), col, sid)
