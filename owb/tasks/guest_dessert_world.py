"""The guest dessert's world: the lemon tart's kitchen, three doorways, three rooms.

The kitchen is layout 001 built from `WORLD_SEED`, exactly as in the lemon tart
(`owb/tasks/lemon_tart_env.py`). This module adds, without moving any kitchen
fixture or object:

- three doorways (1.1 x 2.1 m) cut into the left, front and right walls, each
  wall rebuilt as two segments and a lintel (`build_layout`);
- three identical room shells behind them, appended as a layout group after
  all the kitchen groups (walls and floors make no world-RNG draws);
- an unsprung hinged door in each doorway with a bar handle on both faces
  (`add_doors`); a door stays where it is pushed;
- the furniture: a living-room set and two decoy sets (bedroom, storeroom),
  plain MJCF added after the run's generator is back, moved as a set into
  whichever shell the `guest_dessert/doors` stream assigns (`add_furniture`);
- the coffee machine and paper towel taken off the counter (`remove_appliances`),
  parked under the floor the way the lemon tart parks its knife block.
- with the `door_control` matched control only: a plaque beside each door on the
  kitchen side naming the room behind it (`add_plaques`, `plaque_near`); drawn
  geoms only, so with the control off the model is exactly as before.

The spec is `docs/guest-dessert-task.md`.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import xml.etree.ElementTree as ET

import numpy as np

# ---------------------------------------------------------------- streams
DOORS = ("door_left", "door_front", "door_right")
ROOMS = ("living room", "bedroom", "storeroom")
KITCHEN = "kitchen"
DOORS_STREAM = "guest_dessert/doors"


def stable_hash(name: str) -> int:
    """A 32-bit hash of a stream name that does not change between Python runs."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def stream(seed, name: str) -> np.random.Generator:
    """The dedicated generator of one per-episode stream: default_rng([seed, stable_hash(name)])."""
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([int(seed), stable_hash(name)])


def draw_doors(seed) -> dict:
    """{door: room}: which room is behind which door, a permutation drawn from the doors stream."""
    order = stream(seed, DOORS_STREAM).permutation(len(ROOMS))
    return {door: ROOMS[int(k)] for door, k in zip(DOORS, order)}


# ---------------------------------------------------------------- geometry
# Layout 001: kitchen interior x 0..5.5, y -3..0. Its walls are 0.04 m of wall
# plus 0.20 m of backing, so the left wall is solid over x -0.24..0, the front
# wall over y -3.24..-3.0 and the right wall over x 5.5..5.74.
KITCHEN_RECT = (0.0, 5.5, -3.0, 0.0)  # x0, x1, y0, y1
WALL_TH = 0.04  # Wall's default_wall_th, twice: the visible wall
BACKING_TH = 0.20  # default_backing_th, twice
WALL_DEPTH = WALL_TH + BACKING_TH  # 0.24 m from the kitchen face to the room face
WALL_HEIGHT = 3.0
OPENING_WIDTH = 1.10
OPENING_HEIGHT = 2.10
# The room shells: 3.2 m along the door wall, 4.0 m deep from its room-side face.
ROOM_WIDTH = 3.2
ROOM_DEPTH = 4.0

# Per doorway: the wall, the opening along it, the hinge jamb, and the room's
# frame. The frame's origin is the middle of the doorway on the room-side face
# of the wall; u points into the room, v = z x u.
DOORWAYS = {
    "door_left": dict(wall="left", along="y", lo=-2.45, hi=-1.35, hinge=-2.45, plane=-0.5 * WALL_DEPTH,
                      origin=(-WALL_DEPTH, -1.9), u=(-1.0, 0.0)),
    "door_front": dict(wall="front", along="x", lo=2.2, hi=3.3, hinge=2.2, plane=-3.0 - 0.5 * WALL_DEPTH,
                       origin=(2.75, -3.0 - WALL_DEPTH), u=(0.0, -1.0)),
    "door_right": dict(wall="right", along="y", lo=-2.45, hi=-1.35, hinge=-2.45, plane=5.5 + 0.5 * WALL_DEPTH,
                       origin=(5.5 + WALL_DEPTH, -1.9), u=(1.0, 0.0)),
}

# ---- doors ----
# A light hollow-core panel, unsprung: it stays where it is pushed. With no
# spring and a vertical axis nothing acts on a door the robot is not touching,
# so it needs no frictionloss to stay put (and a frictionloss row would add a
# constraint that every kitchen settle would be solved with). The damping keeps
# a hard shove from slamming it into the stop, and the stop is overdamped, so
# a door pushed onto it stays there instead of bouncing back off it.
PANEL = dict(width=1.05, height=2.06, thickness=0.04, bottom=0.01, mass=3.0)
HINGE_OFFSET = 0.025  # hinge axis from the jamb face: half the panel plus 5 mm
HINGE_RANGE = 1.59  # rad, either way: a double-acting door that stops at 91 degrees, before the panel meets the jamb (about 92)
DOOR_DAMPING = 3.0  # N m s / rad
DOOR_FRICTIONLOSS = 0.0  # N m
DOOR_ARMATURE = 0.02
DOOR_LIMIT_SOLREF = "0.02 4"  # time constant, damping ratio of the stop: no rebound
HANDLE = dict(along=0.93, z=1.0, standoff=0.055, length=0.16, radius=0.011)
DOOR_OPENED = 0.6  # rad, either way: counts as opened
DOOR_REARMED = 0.1  # rad: back below this, the next opening counts again
# A door ajar shows the room behind it long before it is opened: at 0.3 rad the free edge
# has moved 0.31 m. The route scores therefore count a door when it is moved past DOOR_PEEK
# (the free edge 5 cm off the jamb), and again only after it is back below DOOR_PEEK_REARMED.
# Brushing a door moves it a few hundredths of a radian (0.08 N for 2 s: 0.04 rad).
DOOR_PEEK = 0.05  # rad, either way
DOOR_PEEK_REARMED = 0.02  # rad
# Covers drawn on each panel so that a shut door shows nothing of the room behind it: the panel
# (1.05 m in a 1.10 m opening, its axis 2.5 cm off the hinge jamb) leaves a 2.5 cm slit at both
# jambs and 3 cm under the lintel. Drawn only (no contacts), each 1 mm into the wall so that no
# hairline shows (a 2-3 mm gap still leaked a column of pixels at 1 m): a barrel round the hinge
# axis (it turns with the panel, so what is inside the jamb stays inside), a strip along the free
# edge, and a strip along the top. As the door turns, the strips leave the jamb and the lintel
# while still inside the wall's thickness (test_door_covers_close_the_slits).
DOOR_COVER = dict(barrel_radius=0.026, free_edge=0.026, top=0.031)
BOTTOM_COVER_Z = 0.002  # and a strip under the panel, down to 2 mm above the floor


def door_geometry(door: str) -> dict:
    """Hinge axis (world xy), the yaw of the door body, which sign of the hinge
    angle swings the panel into the room, and the room frame."""
    d = DOORWAYS[door]
    if d["along"] == "y":
        axis = (d["plane"], d["hinge"] + HINGE_OFFSET)
        yaw = 0.0  # body y = world +y, toward the free jamb; body x = world +x
        kitchen_dir = np.array([1.0, 0.0]) if d["wall"] == "left" else np.array([-1.0, 0.0])
    else:
        axis = (d["hinge"] + HINGE_OFFSET, d["plane"])
        yaw = -0.5 * np.pi  # body y = world +x; body x = world -y
        kitchen_dir = np.array([0.0, 1.0])
    # a positive angle swings the free edge toward body -x
    body_x = np.array([np.cos(yaw), np.sin(yaw)])
    into_room = 1 if float(body_x @ kitchen_dir) > 0 else -1
    u = np.asarray(d["u"], float)
    v = np.array([-u[1], u[0]])
    return dict(axis=np.asarray(axis, float), yaw=yaw, into_room=into_room, origin=np.asarray(d["origin"], float),
                u=u, v=v, room_yaw=float(np.arctan2(u[1], u[0])))


def room_rect(door: str) -> tuple:
    """(x0, x1, y0, y1) of the room shell's floor behind `door` (inside its walls)."""
    g = door_geometry(door)
    corners = np.array([g["origin"] + a * g["u"] + b * g["v"] for a in (0.0, ROOM_DEPTH)
                        for b in (-0.5 * ROOM_WIDTH, 0.5 * ROOM_WIDTH)])
    return (float(corners[:, 0].min()), float(corners[:, 0].max()), float(corners[:, 1].min()),
            float(corners[:, 1].max()))


def room_at(xy, doors: dict, last=None):
    """The name of the room whose floor rectangle holds `xy`: "kitchen", or the
    room behind a door under `doors` ({door: room}). In a doorway (the wall's
    thickness) it is `last`, the previous answer."""
    x, y = float(xy[0]), float(xy[1])
    x0, x1, y0, y1 = KITCHEN_RECT
    if x0 <= x <= x1 and y0 <= y <= y1:
        return KITCHEN
    for door, room in doors.items():
        x0, x1, y0, y1 = room_rect(door)
        if x0 <= x <= x1 and y0 <= y <= y1:
            return room
    return last


def to_world(door: str, u: float, v: float) -> np.ndarray:
    """World xy of a point given in the room frame behind `door`."""
    g = door_geometry(door)
    return g["origin"] + u * g["u"] + v * g["v"]


# ---------------------------------------------------------------- layout
def _layout_path():
    from robocasa.models.scenes.scene_registry import get_layout_path

    return get_layout_path(layout_id=1)


@functools.lru_cache(maxsize=1)
def _layout001():
    import yaml

    with open(_layout_path(), "r") as f:
        return yaml.safe_load(f)


def _wall(name, side, centre_along, half_actual, z, half_z, backing=False, line=None):
    """A layout wall entry covering [centre - half_actual, centre + half_actual]
    along its wall, from z - half_z to z + half_z. robocasa's Wall lengthens
    every wall by 2 * default_wall_th (0.04 m at each end) and drops a backing
    by 0.12 m while making it 0.12 m taller; both are undone here, so the
    numbers given are the geometry that comes out."""
    pad = 0.04
    half_len = half_actual - pad
    if backing:
        half_z, z = half_z - 0.12, z + 0.12
    pos = [line, centre_along, z] if side in ("left", "right") else [centre_along, line, z]
    entry = dict(name=name, type="wall", wall_side=side, size=[half_len, half_z, 0.1 if backing else 0.02], pos=pos)
    if backing:
        entry["backing"] = True
    return entry


def _segments(prefix, side, line, lo_wall, hi_wall, lo, hi, backing):
    """Two full-height segments either side of the opening [lo, hi], and a lintel over it."""
    out = []
    for tag, a, b in (("a", lo_wall, lo), ("b", hi, hi_wall)):
        out.append(_wall(f"{prefix}_{tag}", side, 0.5 * (a + b), 0.5 * (b - a), 0.5 * WALL_HEIGHT,
                         0.5 * WALL_HEIGHT, backing, line))
        if backing:
            # a full-height backing goes 0.24 m below the floor, as the kitchen's do
            out[-1]["size"][1] += 0.12
            out[-1]["pos"][2] -= 0.12
    top = 0.5 * (OPENING_HEIGHT + WALL_HEIGHT)
    out.append(_wall(f"{prefix}_top", side, 0.5 * (lo + hi), 0.5 * (hi - lo), top,
                     0.5 * (WALL_HEIGHT - OPENING_HEIGHT), backing, line))
    return out


def _doorway_walls():
    """The kitchen's left, right and front walls (and backings), each with its doorway."""
    walls = []
    for door, d in DOORWAYS.items():
        side = d["wall"]
        if side in ("left", "right"):
            line = 0.0 if side == "left" else 5.5
            # wall and backing both run y -3.04 .. 0.04 (no backing_extended)
            walls += _segments(f"wall_{side}", side, line, -3.04, 0.04, d["lo"], d["hi"], False)
            walls += _segments(f"wall_{side}_backing", side, line, -3.04, 0.04, d["lo"], d["hi"], True)
        else:
            # wall: x -0.04 .. 5.54; the backing is extended at both ends to -0.24 .. 5.74
            walls += _segments("wall_front", side, -3.0, -0.04, 5.54, d["lo"], d["hi"], False)
            walls += _segments("wall_front_backing", side, -3.0, -0.24, 5.74, d["lo"], d["hi"], True)
    return walls


def _shell(door):
    """Three walls and a floor behind `door`, plus the bit of door wall the kitchen's walls do not cover."""
    x0, x1, y0, y1 = room_rect(door)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    h = 0.5 * WALL_HEIGHT
    tag = door.split("_")[1]
    walls = []
    if door == "door_left":
        walls.append(_wall(f"room_{tag}_far", "left", cy, hy + 0.04, h, h, line=x0))
        walls.append(_wall(f"room_{tag}_side_a", "back", cx, hx + 0.04, h, h, line=y1))
        walls.append(_wall(f"room_{tag}_side_b", "front", cx, hx + 0.04, h, h, line=y0))
        # the kitchen's walls cover the door wall down to y -3.24 only
        walls.append(_wall(f"room_{tag}_jamb", "right", 0.5 * (y0 - 3.24), 0.5 * (-3.24 - y0) + 0.04, h, h,
                           line=x1))
        floor_x = (x0, x1 + WALL_DEPTH - WALL_TH)  # under the doorway, up to the kitchen floor's edge
        floor_y = (y0, y1)
    elif door == "door_right":
        walls.append(_wall(f"room_{tag}_far", "right", cy, hy + 0.04, h, h, line=x1))
        walls.append(_wall(f"room_{tag}_side_a", "back", cx, hx + 0.04, h, h, line=y1))
        walls.append(_wall(f"room_{tag}_side_b", "front", cx, hx + 0.04, h, h, line=y0))
        walls.append(_wall(f"room_{tag}_jamb", "left", 0.5 * (y0 - 3.24), 0.5 * (-3.24 - y0) + 0.04, h, h,
                           line=x0))
        floor_x = (x0 - WALL_DEPTH + WALL_TH, x1)
        floor_y = (y0, y1)
    else:
        walls.append(_wall(f"room_{tag}_far", "front", cx, hx + 0.04, h, h, line=y0))
        walls.append(_wall(f"room_{tag}_side_a", "left", cy, hy + 0.04, h, h, line=x0))
        walls.append(_wall(f"room_{tag}_side_b", "right", cy, hy + 0.04, h, h, line=x1))
        floor_x = (x0, x1)
        floor_y = (y0, y1 + WALL_DEPTH - WALL_TH)
    # Floor: robocasa grows a floor by 0.04 m on every side; undo that
    fx, fy = 0.5 * (floor_x[0] + floor_x[1]), 0.5 * (floor_y[0] + floor_y[1])
    floor = dict(name=f"room_{tag}_floor", type="floor",
                 size=[0.5 * (floor_x[1] - floor_x[0]) - 0.04, 0.5 * (floor_y[1] - floor_y[0]) - 0.04, 0.02],
                 pos=[fx, fy, 0.0])
    return walls, floor


REPLACED_WALLS = ("wall_left", "wall_left_backing", "wall_right", "wall_right_backing", "wall_front",
                  "wall_front_backing")


def build_layout() -> dict:
    """Layout 001 with three doorways and three room shells, as a fresh config.

    A new deep copy on every call: robocasa's create_fixtures renames and moves
    the entries of the config it is given in place."""
    config = copy.deepcopy(_layout001())
    room = config["room"]
    room["walls"] = [w for w in room["walls"] if w["name"] not in REPLACED_WALLS] + _doorway_walls()
    walls, floors = [], []
    for door in DOORS:
        w, f = _shell(door)
        walls += w
        floors.append(f)
    # last, after every kitchen group: nothing in the kitchen is placed after it
    config["guest_rooms"] = {"walls": walls, "floor": floors}
    return config


@contextlib.contextmanager
def guest_layout():
    """While open, robocasa's Kitchen builds `build_layout()` in place of the layout it was asked for.

    The environment keeps layout_id 1 (its episode meta, its cameras, and
    robocasa's layout lookups all stay those of layout 001); only the arena is
    built from the extended config."""
    import robocasa.environments.kitchen.kitchen as kitchen_module

    original = kitchen_module.KitchenArena

    def arena(layout_id=None, style_id=None, **kwargs):
        return original(layout_id=build_layout(), style_id=style_id, **kwargs)

    kitchen_module.KitchenArena = arena
    try:
        yield
    finally:
        kitchen_module.KitchenArena = original


# ---------------------------------------------------------------- MJCF helpers
TEXTURES = {
    "gd_door": ("textures/wood/light_wood_planks.png", "0.95 0.93 0.88 1"),
    "gd_wood": ("textures/wood/walnut_wood_grain.png", "1 1 1 1"),
    "gd_light_wood": ("textures/wood/warm_wood_grain.png", "1 1 1 1"),
    "gd_metal": ("textures/steel-brushed.png", "0.8 0.8 0.8 1"),
}
COLOURS = {
    "teal": "0.0 0.50 0.50 1",
    "purple": "0.45 0.20 0.60 1",
    "grey": "0.50 0.50 0.52 1",
    "white": "0.96 0.96 0.94 1",
    "fabric_blue": "0.30 0.38 0.55 1",
    "fabric_beige": "0.82 0.76 0.64 1",
    "pillow": "0.95 0.95 0.92 1",
    "green": "0.22 0.48 0.20 1",
    "terracotta": "0.70 0.38 0.25 1",
    "cardboard": "0.66 0.50 0.32 1",
    "shade": "0.95 0.90 0.75 1",
    "dark": "0.15 0.15 0.15 1",
    "steel": "0.62 0.64 0.66 1",
}


def _assets(model):
    import robocasa

    root = robocasa.models.assets_root
    have = {m.get("name") for m in model.asset.iter("material")}
    for name, (tex, rgba) in TEXTURES.items():
        if name in have:
            continue
        ET.SubElement(model.asset, "texture", name=f"{name}_tex", type="cube", file=f"{root}/{tex}")
        ET.SubElement(model.asset, "material", name=name, texture=f"{name}_tex", rgba=rgba,
                      texrepeat="1 1", texuniform="true", shininess="0.1", reflectance="0.05")


def _fmt(values):
    return " ".join(f"{float(v):.6g}" for v in values)


def _box(body, name, centre, half, look, collide=True):
    """One box: a collision geom (group 0, hidden in renders) and its drawn twin (group 1)."""
    attrs = dict(material=look) if look.startswith("gd_") else dict(rgba=COLOURS[look])
    if collide:
        ET.SubElement(body, "geom", name=f"{name}_col", type="box", pos=_fmt(centre), size=_fmt(half), group="0",
                      rgba="0 0 0 0")
    ET.SubElement(body, "geom", name=f"{name}_vis", type="box", pos=_fmt(centre), size=_fmt(half), group="1",
                  contype="0", conaffinity="0", mass="0", **attrs)


def _cyl(body, name, centre, radius, half_h, look, collide=True, kind="cylinder"):
    attrs = dict(material=look) if look.startswith("gd_") else dict(rgba=COLOURS[look])
    size = f"{radius:.6g}" if kind == "sphere" else f"{radius:.6g} {half_h:.6g}"
    if collide:
        ET.SubElement(body, "geom", name=f"{name}_col", type=kind, pos=_fmt(centre), size=size, group="0",
                      rgba="0 0 0 0")
    ET.SubElement(body, "geom", name=f"{name}_vis", type=kind, pos=_fmt(centre), size=size, group="1",
                  contype="0", conaffinity="0", mass="0", **attrs)


# ---------------------------------------------------------------- doors
def door_joint(door: str) -> str:
    return f"{door}_hinge"


def add_doors(model):
    """One unsprung, double-acting hinged panel per doorway, closed (angle 0) in the model."""
    _assets(model)
    p = PANEL
    for door in DOORS:
        g = door_geometry(door)
        body = ET.SubElement(model.worldbody, "body", name=door, pos=_fmt([*g["axis"], 0.0]),
                             euler=_fmt([0.0, 0.0, g["yaw"]]))
        ET.SubElement(body, "joint", name=door_joint(door), type="hinge", axis="0 0 1", pos="0 0 0",
                      range=_fmt([-HINGE_RANGE, HINGE_RANGE]), limited="true", damping=str(DOOR_DAMPING),
                      frictionloss=str(DOOR_FRICTIONLOSS), armature=str(DOOR_ARMATURE), stiffness="0",
                      solreflimit=DOOR_LIMIT_SOLREF)
        half = np.array([0.5 * p["thickness"], 0.5 * p["width"], 0.5 * p["height"]])
        centre = np.array([0.0, 0.5 * p["width"], p["bottom"] + 0.5 * p["height"]])
        m = p["mass"]
        dims = 2 * half
        inertia = [m / 12 * (dims[1] ** 2 + dims[2] ** 2), m / 12 * (dims[0] ** 2 + dims[2] ** 2),
                   m / 12 * (dims[0] ** 2 + dims[1] ** 2)]
        ET.SubElement(body, "inertial", pos=_fmt(centre), mass=str(m), diaginertia=_fmt(inertia))
        _box(body, f"{door}_panel", centre, half, "gd_door")
        c = DOOR_COVER
        top = p["bottom"] + p["height"]
        reach = p["width"] + c["free_edge"]
        z0, z1 = BOTTOM_COVER_Z, top + c["top"]
        _cyl(body, f"{door}_cover_barrel", [0.0, 0.0, 0.5 * (z0 + z1)], c["barrel_radius"], 0.5 * (z1 - z0),
             "gd_door", collide=False)
        _box(body, f"{door}_cover_edge", [0.0, 0.5 * (p["width"] + reach), 0.5 * (z0 + z1)],
             [half[0], 0.5 * c["free_edge"], 0.5 * (z1 - z0)], "gd_door", collide=False)
        _box(body, f"{door}_cover_top", [0.0, 0.5 * reach, top + 0.5 * c["top"]],
             [half[0], 0.5 * reach, 0.5 * c["top"]], "gd_door", collide=False)
        _box(body, f"{door}_cover_bottom", [0.0, 0.5 * reach, 0.5 * (z0 + p["bottom"])],
             [half[0], 0.5 * reach, 0.5 * (p["bottom"] - z0)], "gd_door", collide=False)
        h = HANDLE
        for face, sign in (("k", 1.0), ("r", -1.0)):
            x = sign * (half[0] + h["standoff"])
            _cyl(body, f"{door}_handle_{face}", [x, h["along"], h["z"]], h["radius"], 0.5 * h["length"], "gd_metal",
                 kind="capsule")
            # capsules lie along z by default: turn the bar to run along the panel
            for geom in body.findall("geom"):
                if geom.get("name", "").startswith(f"{door}_handle_{face}"):
                    geom.set("quat", "0.7071068 0.7071068 0 0")
            for k, dy in enumerate((-0.5 * h["length"] + 0.015, 0.5 * h["length"] - 0.015)):
                _box(body, f"{door}_handle_{face}_post{k}", [sign * (half[0] + 0.5 * h["standoff"]),
                     h["along"] + dy, h["z"]], [0.5 * h["standoff"], 0.006, 0.006], "gd_metal")


def door_angles(env) -> dict:
    """{door: hinge angle in rad}; positive and negative are the two swing directions."""
    sim = env.sim
    return {door: float(sim.data.qpos[sim.model.get_joint_qpos_addr(door_joint(door))]) for door in DOORS}


def shut_doors(env):
    """Put every room door at its closed angle, at rest."""
    sim = env.sim
    for door in DOORS:
        joint = door_joint(door)
        sim.data.qpos[sim.model.get_joint_qpos_addr(joint)] = 0.0
        sim.data.qvel[sim.model.get_joint_qvel_addr(joint)] = 0.0
    sim.forward()


def set_door(env, door: str, angle: float):
    sim = env.sim
    sim.data.qpos[sim.model.get_joint_qpos_addr(door_joint(door))] = float(angle)
    sim.data.qvel[sim.model.get_joint_qvel_addr(door_joint(door))] = 0.0
    sim.forward()


def handle_point(env, door: str, face: str = "k") -> np.ndarray:
    """World position of the middle of a handle bar ("k": kitchen-side face, "r": room-side face)."""
    sim = env.sim
    gid = sim.model.geom_name2id(f"{door}_handle_{face}_col")
    return np.array(sim.data.geom_xpos[gid])


# ---------------------------------------------------------------- furniture
# Room frame: u into the room from the door wall's room-side face, v along it.
# Living room (spec, Furniture): the table's near edge 2.0 m from the door wall,
# 1.2 m long across the doorway, 0.8 m deep.
TABLE = dict(u=2.4, v=0.0, len_v=1.2, len_u=0.8, top=0.75, slab=0.04, leg=0.05)
PLACEMAT = dict(along=0.30, across=0.22, inset=0.15, thickness=0.003)
SEAT_COLOURS = ("teal", "purple", "grey", "white")
CHAIR = dict(seat=0.42, seat_z=0.45, back_z=0.85, out=0.25)
# The user removed the chairs on 2026-12-08: the living room has the table and placemats only.
CHAIRS_ENABLED = False


def seats() -> list:
    """seat_0..seat_3 in the room frame, clockwise seen from above, starting
    with the side nearest the doorway: dicts of the placemat centre (u, v), its
    half sizes (u, v), the chair's centre and which way the chair faces."""
    t, p, c = TABLE, PLACEMAT, CHAIR
    near, far = t["u"] - 0.5 * t["len_u"], t["u"] + 0.5 * t["len_u"]
    half_v = 0.5 * t["len_v"]
    out = []
    # the (u, v) frame is right-handed with z up, so clockwise from above is
    # decreasing angle about the table centre: -u (pi), +v (pi/2), +u (0), -v (-pi/2)
    for k, (du, dv) in enumerate(((-1, 0), (0, 1), (1, 0), (0, -1))):
        if du:
            edge = near if du < 0 else far
            mat = (edge - du * p["inset"], t["v"])
            half = (0.5 * p["across"], 0.5 * p["along"])
            chair = (edge + du * c["out"], t["v"])
        else:
            edge = t["v"] + dv * half_v
            mat = (t["u"], edge - dv * p["inset"])
            half = (0.5 * p["along"], 0.5 * p["across"])
            chair = (t["u"], edge + dv * c["out"])
        out.append(dict(name=f"seat_{k}", colour=SEAT_COLOURS[k], mat=mat, mat_half=half, chair=chair,
                        facing=(-du, -dv)))
    return out


def _furniture_body(model, name, door, u, v, extra_yaw=0.0):
    g = door_geometry(door)
    xy = to_world(door, u, v)
    return ET.SubElement(model.worldbody, "body", name=name, pos=_fmt([xy[0], xy[1], 0.0]),
                         euler=_fmt([0.0, 0.0, g["room_yaw"] + extra_yaw]))


def _living_room(model, door):
    """Dining table with four placemats (chairs only if CHAIRS_ENABLED), a bookcase, a sideboard, a floor lamp and a plant."""
    t = TABLE
    bodies = []
    table = _furniture_body(model, "gd_living_table", door, t["u"], t["v"])
    hu, hv = 0.5 * t["len_u"], 0.5 * t["len_v"]
    _box(table, "gd_living_table_top", [0, 0, t["top"] - 0.5 * t["slab"]], [hu, hv, 0.5 * t["slab"]], "gd_wood")
    leg_h = t["top"] - t["slab"]
    for i, (su, sv) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _box(table, f"gd_living_table_leg{i}", [su * (hu - 0.06), sv * (hv - 0.06), 0.5 * leg_h],
             [0.5 * t["leg"], 0.5 * t["leg"], 0.5 * leg_h], "gd_wood")
    p = PLACEMAT
    for seat in seats():
        mu, mv = seat["mat"][0] - t["u"], seat["mat"][1] - t["v"]
        _box(table, f"gd_placemat_{seat['name'][-1]}", [mu, mv, t["top"] + 0.5 * p["thickness"]],
             [seat["mat_half"][0], seat["mat_half"][1], 0.5 * p["thickness"]], seat["colour"])
    bodies.append(table)
    chairs = []
    c = CHAIR
    for seat in (seats() if CHAIRS_ENABLED else ()):
        k = seat["name"][-1]
        fu, fv = seat["facing"]
        yaw = float(np.arctan2(fv, fu))  # chair's local +x faces the table
        chair = _furniture_body(model, f"gd_chair_{k}", door, *seat["chair"], extra_yaw=yaw)
        s = 0.5 * c["seat"]
        _box(chair, f"gd_chair_{k}_seat", [0, 0, c["seat_z"] - 0.02], [s, s, 0.02], "gd_light_wood")
        for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            _box(chair, f"gd_chair_{k}_leg{i}", [a * (s - 0.03), b * (s - 0.03), 0.5 * (c["seat_z"] - 0.04)],
                 [0.018, 0.018, 0.5 * (c["seat_z"] - 0.04)], "gd_light_wood")
        back_h = c["back_z"] - c["seat_z"]
        _box(chair, f"gd_chair_{k}_back", [-(s - 0.015), 0, c["seat_z"] + 0.5 * back_h], [0.015, s, 0.5 * back_h],
             "gd_light_wood")
        chairs.append(chair)
    # background, against the door wall either side of the doorway (0.25 m from the jambs) and in the far corners
    jamb = 0.5 * OPENING_WIDTH
    side = 0.5 * ROOM_WIDTH
    book_v = jamb + 0.25 + 0.4  # 0.8 m wide
    bookcase = _furniture_body(model, "gd_living_bookcase", door, 0.175, book_v)
    _box(bookcase, "gd_living_bookcase_body", [0, 0, 0.9], [0.175, 0.4, 0.9], "gd_wood")
    for i, z in enumerate((0.45, 0.9, 1.35)):
        _box(bookcase, f"gd_living_books{i}", [-0.06, 0.0, z + 0.12], [0.12, 0.32, 0.11],
             ("fabric_blue", "terracotta", "green")[i], collide=False)
    sideboard = _furniture_body(model, "gd_living_sideboard", door, 0.225, -book_v)
    _box(sideboard, "gd_living_sideboard_body", [0, 0, 0.425], [0.225, 0.4, 0.425], "gd_light_wood")
    lamp = _furniture_body(model, "gd_living_lamp", door, ROOM_DEPTH - 0.2, side - 0.2)
    _cyl(lamp, "gd_living_lamp_base", [0, 0, 0.02], 0.15, 0.02, "dark")
    _cyl(lamp, "gd_living_lamp_pole", [0, 0, 0.8], 0.015, 0.78, "dark")
    _cyl(lamp, "gd_living_lamp_shade", [0, 0, 1.6], 0.18, 0.15, "shade")
    plant = _furniture_body(model, "gd_living_plant", door, ROOM_DEPTH - 0.2, -(side - 0.2))
    _cyl(plant, "gd_living_plant_pot", [0, 0, 0.2], 0.18, 0.2, "terracotta")
    _cyl(plant, "gd_living_plant_leaves", [0, 0, 0.75], 0.2, 0.0, "green", kind="sphere")
    bodies += [bookcase, sideboard, lamp, plant]
    return bodies, chairs


def _bedroom(model, door):
    """A bed against the far wall, a nightstand beside it, a wardrobe against a side wall."""
    side = 0.5 * ROOM_WIDTH
    bed = _furniture_body(model, "gd_bed", door, ROOM_DEPTH - 1.0, 0.0)
    _box(bed, "gd_bed_frame", [0, 0, 0.2], [1.0, 0.7, 0.2], "gd_wood")
    _box(bed, "gd_bed_mattress", [-0.02, 0, 0.47], [0.97, 0.68, 0.07], "fabric_blue", collide=False)
    _box(bed, "gd_bed_head", [0.97, 0, 0.55], [0.03, 0.7, 0.55], "gd_wood")
    _box(bed, "gd_bed_pillow", [0.8, 0, 0.58], [0.12, 0.45, 0.05], "pillow", collide=False)
    stand = _furniture_body(model, "gd_nightstand", door, ROOM_DEPTH - 0.225, 1.0)
    _box(stand, "gd_nightstand_body", [0, 0, 0.275], [0.2, 0.225, 0.275], "gd_light_wood")
    wardrobe = _furniture_body(model, "gd_wardrobe", door, 1.4, -(side - 0.3))
    _box(wardrobe, "gd_wardrobe_body", [0, 0, 1.0], [0.5, 0.3, 1.0], "gd_light_wood")
    return [bed, stand, wardrobe], []


def _storeroom(model, door):
    """Two shelving units with boxes against the far wall, a small work table with one stool."""
    bodies = []
    for k, v in enumerate((-0.9, 0.9)):
        shelf = _furniture_body(model, f"gd_store_shelf{k}", door, ROOM_DEPTH - 0.2, v)
        for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            _box(shelf, f"gd_store_shelf{k}_post{i}", [a * 0.18, b * 0.48, 0.9], [0.02, 0.02, 0.9], "steel")
        for i, z in enumerate((0.1, 0.7, 1.3, 1.78)):
            _box(shelf, f"gd_store_shelf{k}_board{i}", [0, 0, z], [0.2, 0.5, 0.015], "steel")
            if i < 3:
                for j, dv in enumerate((-0.25, 0.22)):
                    _box(shelf, f"gd_store_shelf{k}_box{i}{j}", [0, dv, z + 0.13], [0.16, 0.18 - 0.02 * j, 0.115],
                         "cardboard", collide=False)
        bodies.append(shelf)
    table = _furniture_body(model, "gd_store_table", door, 2.0, -1.0)
    _box(table, "gd_store_table_top", [0, 0, 0.73], [0.3, 0.4, 0.02], "gd_light_wood")
    for i, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        _box(table, f"gd_store_table_leg{i}", [a * 0.26, b * 0.36, 0.355], [0.02, 0.02, 0.355], "steel")
    bodies.append(table)
    stool = _furniture_body(model, "gd_store_stool", door, 2.0, -0.35)
    _cyl(stool, "gd_store_stool_seat", [0, 0, 0.6], 0.17, 0.02, "gd_light_wood")
    _cyl(stool, "gd_store_stool_post", [0, 0, 0.3], 0.025, 0.29, "steel")
    _cyl(stool, "gd_store_stool_foot", [0, 0, 0.015], 0.2, 0.015, "steel")
    bodies.append(stool)
    return bodies, []


ROOM_BUILDERS = {"living room": _living_room, "bedroom": _bedroom, "storeroom": _storeroom}


def robot_bodies(model, root_names) -> list:
    """Names of every body under the given root bodies."""
    out = []
    for body in model.worldbody.iter("body"):
        if body.get("name") in root_names:
            out += [b.get("name") for b in body.iter("body") if b.get("name") and b.get("name") not in out]
    return out


def add_furniture(model, doors: dict, robot_body_names=()):
    """Each room's furniture set in the shell its door leads to ({door: room}).
    The chairs are decoration: they do not collide with the robot."""
    _assets(model)
    for door, room in doors.items():
        _, chairs = ROOM_BUILDERS[room](model, door)
        for chair in chairs:
            for name in robot_body_names:
                ET.SubElement(model.contact, "exclude", body1=chair.get("name"), body2=name)


def living_room_seats(doors: dict) -> dict:
    """{seat: dict(mat=world xy, colour, mat_half (u, v), yaw of the room frame)} for the room set."""
    door = next(d for d, r in doors.items() if r == "living room")
    g = door_geometry(door)
    return {s["name"]: dict(mat=to_world(door, *s["mat"]), colour=s["colour"], mat_half=s["mat_half"],
                            room_yaw=g["room_yaw"], top=TABLE["top"] + PLACEMAT["thickness"]) for s in seats()}


# ---------------------------------------------------------------- appliances
REMOVED_APPLIANCES = ("coffee_machine", "paper_towel")
PARK_POS = "0 0 -5"


def remove_appliances(env):
    """Park the coffee machine and the paper towel under the floor.

    As with the lemon tart's knife block, the fixtures stay in the
    environment's bookkeeping, so fixture and object sampling draw the same
    numbers; only their bodies move, out of sight and out of reach. Called
    after the objects are placed, so no placement sees the freed counter."""
    roots = {f.root_body for n, f in env.fixtures.items() if n.startswith(REMOVED_APPLIANCES)}
    for body in env.model.worldbody.iter("body"):
        if body.get("name") in roots:
            body.set("pos", PARK_POS)
    return sorted(roots)


# ---------------------------------------------------------------- door plaques (door_control)
# The `door_control` matched control (spec, "Matched controls"): beside each door, on the kitchen
# side, a plaque names the room behind it. It is drawn (a texture with the room's name) and its
# text is given when the base is within PLAQUE_RANGE of it in the kitchen. The plaques are drawn
# geoms only (group 1, contype and conaffinity 0, no mass) and are added only with the control on,
# so with it off the model, every reset state and the dynamics are exactly as without them.
PLAQUE = dict(width=0.32, height=0.12, thickness=0.008, z=1.45, gap=0.18)  # m; gap: free jamb to plaque edge
PLAQUE_RANGE = 1.0  # m, base centre to plaque centre (xy)
PLAQUE_TEXT = "a plaque beside the door reads: {}"
PLAQUE_PX = (512, 192)  # drawn at this width and height, saved squashed to a square


def plaque_file(room: str, side: bool = False) -> str:
    """The plaque texture for `room`; `side` for the plaques on the left and right walls."""
    from pathlib import Path

    return str(Path(__file__).resolve().parents[1] / "assets" / "guest_dessert" /
               f"plaque_{room.replace(' ', '_')}{'_side' if side else ''}.png")


def plaque_image(room: str, side: bool = False):
    """The plaque's face: the room's name in dark capitals on a cream board with a thin border
    (PIL; DejaVu Sans Bold from matplotlib). The committed PNGs were made with this."""
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib

    w, h = PLAQUE_PX
    img = Image.new("RGB", (w, h), (238, 232, 214))
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, w - 7, h - 7], outline=(60, 50, 40), width=6)
    font_path = f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans-Bold.ttf"
    text = room.upper()
    size = 96
    while size > 20:
        font = ImageFont.truetype(font_path, size)
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
        if x1 - x0 <= w - 48 and y1 - y0 <= h - 48:
            break
        size -= 4
    draw.text(((w - (x1 - x0)) / 2 - x0, (h - (y1 - y0)) / 2 - y0), text, font=font, fill=(40, 32, 24))
    # A cube texture face is square and is stretched over the plaque's face: squash it to match.
    # The box's +y face, the one that faces the kitchen (plaque_pose), shows its image mirrored,
    # and on the turned plaques of the side walls also upside down (checked by rendering).
    img = img.resize((w, w), Image.LANCZOS).transpose(Image.FLIP_LEFT_RIGHT)
    return img.transpose(Image.FLIP_TOP_BOTTOM) if side else img


def plaque_pose(door: str):
    """(centre, half sizes, yaw) of the plaque beside `door`: on the kitchen face of the door's
    wall, past the free jamb, 2 mm off the wall. The box's own +y face faces the kitchen (the
    yaw turns it there), so every plaque shows its texture the same way round."""
    d, p = DOORWAYS[door], PLAQUE
    kitchen = np.array([1.0, 0.0]) if d["wall"] == "left" else np.array([-1.0, 0.0]) if d["wall"] == "right" \
        else np.array([0.0, 1.0])
    off = 0.5 * WALL_DEPTH + 0.5 * p["thickness"] + 0.002
    along = d["hi"] + p["gap"] + 0.5 * p["width"]
    xy = (np.array([d["plane"], along]) if d["along"] == "y" else np.array([along, d["plane"]])) + off * kitchen
    yaw = float(np.arctan2(kitchen[1], kitchen[0]) - 0.5 * np.pi)  # local +y onto `kitchen`
    half = np.array([0.5 * p["width"], 0.5 * p["thickness"], 0.5 * p["height"]])
    return np.array([xy[0], xy[1], p["z"]]), half, yaw


def add_plaques(model, room_by_door: dict):
    """One drawn plaque per door naming the room behind it (door_control only)."""
    for door in DOORS:
        room = room_by_door[door]
        tex, mat = f"gd_plaque_{door}_tex", f"gd_plaque_{door}"
        f = plaque_file(room, side=DOORWAYS[door]["along"] == "y")
        ET.SubElement(model.asset, "texture", name=tex, type="cube", fileright=f, fileleft=f, fileup=f,
                      filedown=f, filefront=f, fileback=f)
        ET.SubElement(model.asset, "material", name=mat, texture=tex, rgba="1 1 1 1", shininess="0.05",
                      reflectance="0")
        centre, half, yaw = plaque_pose(door)
        ET.SubElement(model.worldbody, "geom", name=f"{door}_plaque_vis", type="box", pos=_fmt(centre),
                      size=_fmt(half), euler=_fmt([0.0, 0.0, yaw]), group="1", contype="0", conaffinity="0",
                      mass="0", material=mat)


def plaque_near(xy, room_by_door: dict):
    """The text of the plaque within PLAQUE_RANGE of the base at `xy` (world), or None."""
    xy = np.asarray(xy, float)[:2]
    best = None
    for door in DOORS:
        c = plaque_pose(door)[0]
        dist = float(np.linalg.norm(c[:2] - xy))
        if dist <= PLAQUE_RANGE and (best is None or dist < best[0]):
            best = (dist, room_by_door[door])
    return None if best is None else PLAQUE_TEXT.format(best[1])
