"""Camera model and screen-ray generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    pos: np.ndarray
    yaw: float = 0.0
    pitch: float = 0.0
    fov: float = 75.0

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward / right / up unit vectors.

        ``yaw`` 0 looks toward +x and increases toward +z, so increasing yaw
        turns the camera to its right.
        """
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        f = np.array([cp * cy, sp, cp * sy], dtype=np.float32)
        f /= np.linalg.norm(f)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        r = np.cross(f, world_up)
        n = np.linalg.norm(r)
        if n < 1e-5:                      # looking straight up or down
            r = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            r = r / n
        u = np.cross(r, f)
        return f, r.astype(np.float32), u.astype(np.float32)


_SCREEN_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def screen_offsets(width: int, height: int, fov_deg: float):
    """Cached per-pixel (sx, sy) tangent-space offsets, flattened row-major."""
    key = (width, height, round(float(fov_deg), 3))
    hit = _SCREEN_CACHE.get(key)
    if hit is not None:
        return hit
    tan_half = float(np.tan(np.deg2rad(fov_deg) * 0.5))
    aspect = width / max(height, 1)
    i = (np.arange(width, dtype=np.float32) + 0.5) / width
    j = (np.arange(height, dtype=np.float32) + 0.5) / height
    sx = (2.0 * i - 1.0) * tan_half
    sy = (1.0 - 2.0 * j) * tan_half / aspect
    SX = np.broadcast_to(sx[None, :], (height, width)).ravel().astype(np.float32)
    SY = np.broadcast_to(sy[:, None], (height, width)).ravel().astype(np.float32)
    out = (np.ascontiguousarray(SX), np.ascontiguousarray(SY))
    if len(_SCREEN_CACHE) < 64:
        _SCREEN_CACHE[key] = out
    return out


def ray_dirs(cam: Camera, width: int, height: int) -> np.ndarray:
    """``(N, 3)`` unit ray directions in world space, row-major over pixels."""
    f, r, u = cam.basis()
    sx, sy = screen_offsets(width, height, cam.fov)
    d = (f[None, :] + sx[:, None] * r[None, :] + sy[:, None] * u[None, :])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d.astype(np.float32)


def resolve_third_person(world, eye: np.ndarray, yaw: float, pitch: float,
                         distance: float, pitch_offset: float = -0.12):
    """Pull the camera back behind the agent, stopping short of geometry."""
    cam = Camera(eye, yaw, pitch + pitch_offset)
    f, _, _ = cam.basis()
    back = -f
    hit = world.raycast(eye, back, distance + 0.6)
    d = distance
    if hit.hit:
        d = max(0.6, hit.dist - 0.45)
    return Camera((eye + back * d).astype(np.float32), yaw, pitch + pitch_offset,
                  cam.fov)


# Presentation chase framing (Cycles stills and walkthroughs only; never policy
# observations). A low three-quarter view a few metres behind the traveler,
# looking slightly down at the chest, so the figure fills roughly 40% of the
# frame height and the landscape and objective stay visible behind it.
CHASE_DISTANCE = 5.2      # metres from the look-at point, before clearance
CHASE_RISE = 1.25         # eye height above the look-at point (~2.3 m above the feet)
CHASE_SIDE = 0.55         # radians off directly-behind, for a three-quarter view
CHASE_CHEST = 1.05        # look-at height above the feet
CHASE_FOV_Y = 46.0


def _box_entry(origin, direction, center, half):
    """Distance along a unit ray to an axis-aligned box, or ``None``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / direction
        a = (center - half - origin) * inv
        b = (center + half - origin) * inv
    near = np.nanmax(np.minimum(a, b))
    far = np.nanmin(np.maximum(a, b))
    return near if far >= max(near, 0.0) else None


def entity_boxes(entities):
    """``(center, half_extents)`` for drawn box impostors (props without voxels)."""
    # Padded slightly: plaques and caps are drawn a little wider than the box.
    return [(np.asarray(e["pos"], float), np.array((e["radius"] + 0.15, e["height"] / 2 + 0.05, e["radius"] + 0.15)))
            for e in entities if e.get("shape") == "box"]


#: Creatures too small to hide the traveler from a chase view.
_SMALL_CREATURES = frozenset(("bird", "fish", "frog", "spore_crab", "fire_spore_crab", "ice_spore_crab", "electro_spore_crab"))


def creature_boxes(entities, near, radius: float = 14.0):
    """``(center, half_extents)`` around creatures near ``near`` (render-list dicts).

    A parked horse or a grazing deer beside a mechanism otherwise fills a close
    chase view. Quadrupeds use their drawn body length along their yaw (the
    largest per-creature size, with head and neck); other creatures use their
    collision cylinder. A ridden horse is skipped: it carries the traveler.
    """
    from .creatures import SPECIES
    near = np.asarray(near, float)
    out = []
    for e in entities:
        kind = e.get("kind")
        if e.get("ridden") or kind in _SMALL_CREATURES:
            continue
        center = np.asarray(e["pos"], float)
        if np.linalg.norm((center - near)[[0, 2]]) > radius:
            continue
        feet_y = center[1] - e.get("height", 1.0) / 2
        sp = SPECIES.get(kind)
        if sp is not None:
            # Three boxes along the body (haunch, barrel, neck and head): a
            # single axis-aligned box round a diagonal horse would be far too big.
            size = 1.08
            half_len = size * (sp["L"] / 2 + 0.45 * sp["neck"][0] + 0.5 * sp["head"][0])
            half_wide = size * sp["body"][2] + 0.1
            top = size * (sp["leg"] + sp["body"][1] * 1.6 + sp["neck"][0] * np.sin(sp["neck"][1]) + sp["head"][1])
            yaw = float(e.get("yaw", 0.0))
            forward = np.array((np.cos(yaw), 0.0, np.sin(yaw)))
            c, s = abs(forward[0]), abs(forward[2])
            piece = half_len / 3
            half = np.array((c * piece + s * half_wide, top / 2, s * piece + c * half_wide))
            for k in (-1, 0, 1):
                mid = center + forward * (2 * piece * k)
                out.append((np.array((mid[0], feet_y + half[1], mid[2])), half))
        else:
            r = float(e.get("radius", 0.4)) + 0.1
            top = float(e.get("height", 1.0))
            half = np.array((r, top / 2, r))
            out.append((np.array((center[0], feet_y + half[1], center[2])), half))
    return out


def chase_camera(world, feet, heading, *, distance: float = CHASE_DISTANCE,
                 rise: float = CHASE_RISE, side: float = CHASE_SIDE,
                 chest: float = CHASE_CHEST, obstacles=()):
    eye, target, _ = _chase(world, feet, heading, distance, rise, side, chest, obstacles, None)
    return eye, target


def _chase(world, feet, heading, distance, rise, side, chest, obstacles, prefer):
    """``(eye, target)`` for a presentation chase view of the traveler at ``feet``.

    ``heading`` is the horizontal direction the view should face (the agent's
    yaw, or the direction toward the objective). Candidate eyes are tried at
    the preferred three-quarter angle first, then mirrored and swung further
    round, and the one with the clearest view of the traveler and the frame
    corners near the eye wins; a blocked view pulls in before rising.
    ``obstacles`` are ``(center, half_extents)`` boxes for drawn props that
    have no voxels (see :func:`entity_boxes`); a box enclosing the look-at
    point is ignored. Pure read-only queries: the world and any RNG are
    untouched.
    """
    target = np.asarray(feet, float) + (0.0, chest, 0.0)
    boxes = [(np.asarray(c, float), np.asarray(h, float)) for c, h in obstacles]
    boxes = [(c, h) for c, h in boxes if np.any(np.abs(target - c) > h + 0.15)]
    flat = np.asarray(heading, float)[[0, 2]] if len(heading) == 3 else np.asarray(heading, float)
    base = float(np.arctan2(flat[1], flat[0])) + np.pi  # directly behind
    hips = np.asarray(feet, float) + (0.0, 0.45, 0.0)

    def clearance(direction, length, origin=target):
        hit = world.raycast(origin, direction, length)
        reach = hit.dist if hit.hit else length
        for c, h in boxes:
            t = _box_entry(origin, direction, c, h)
            if t is not None and t < reach:
                reach = t
        return max(0.6, reach - 0.45) if reach < length else length

    best = None
    swings = (side, -side, side + 0.6, -side - 0.6, 0.0, side + 1.2, -side - 1.2, np.pi)
    if prefer is not None:
        # Keep last frame's side while it stays open (no flip-flopping).
        gap = lambda w: abs((base + w - prefer + np.pi) % (2 * np.pi) - np.pi)
        swings = tuple(sorted(swings, key=gap))
    for lift in (1.0, 2.2):                              # rise only if every angle is blocked
        for swing in swings:
            a = base + swing
            delta = np.array((np.cos(a) * distance, rise * lift, np.sin(a) * distance))
            length = float(np.linalg.norm(delta))
            direction = delta / length
            clear = clearance(direction, length)
            right = np.cross(direction, (0.0, 1.0, 0.0))
            right /= max(np.linalg.norm(right), 1e-6)
            up = np.cross(right, direction)
            worst = clear / length
            # The legs must be visible too, not only the chest.
            low = target + direction * clear - hips
            n = float(np.linalg.norm(low))
            worst = min(worst, clearance(low / n, n, hips) / n)
            for offset in (right * 1.4, -right * 1.4, -up * 0.9, up * 0.9):
                corner = delta + offset
                n = float(np.linalg.norm(corner))
                worst = min(worst, clearance(corner / n, n) / n)
            score = (worst >= 0.85, lift == 1.0, worst, clear)
            if best is None or score > best[0]:
                best = (score, target + direction * clear, a)
            if worst >= 0.85:
                return best[1], target, best[2]
    return best[1], target, best[2]


class ChaseRig:
    """Temporal smoothing of :func:`chase_camera` for continuous walkthroughs.

    The facing direction turns at most ``max_turn`` radians per rendered
    frame and the camera keeps its previous side while that view is open.
    State resets after a gap of more than ``reset_steps`` simulation steps,
    so sparse calls behave like independent stills. Presentation only.
    """

    def __init__(self, max_turn: float = 0.35, reset_steps: int = 120):
        self.max_turn, self.reset_steps = max_turn, reset_steps
        self.yaw = self.azimuth = self.step = None

    def __call__(self, world, feet, heading, step, *, obstacles=()):
        h = np.asarray(heading, float)
        want = float(np.arctan2(h[2], h[0]))
        if self.yaw is None or self.step is None or not 0 <= step - self.step <= self.reset_steps:
            self.yaw, self.azimuth = want, None
        else:
            turn = (want - self.yaw + np.pi) % (2 * np.pi) - np.pi
            self.yaw += float(np.clip(turn, -self.max_turn, self.max_turn))
        self.step = step
        eye, target, self.azimuth = _chase(world, feet, (np.cos(self.yaw), 0.0, np.sin(self.yaw)),
                                           CHASE_DISTANCE, CHASE_RISE, CHASE_SIDE, CHASE_CHEST,
                                           obstacles, self.azimuth)
        return eye, target
