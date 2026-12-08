"""The guest dessert's objects: four of every vessel, fruit for four tarts, name cards.

Phase 2 of docs/guest-dessert-task.md ("Objects" and "Initial placement").
`GuestPrepKit(PrepKit)` takes the place of the lemon tart's `PrepKit` in
`GuestDessert`. It keeps the lemon tart's mechanisms (grains that pour, halves
held by a weld that a knife releases, the oven lock and knobs are untouched)
and generalises them to many instances:

- 16 cuttable pieces: butters x4 (the lemon-tart stick at 0.6 scale), lemons x3
  and "strawberries" x9 (the lemon builder with smaller semi-axes). Instance 0
  of butter and lemon stays the RoboCasa object the lemon-tart code knows by
  name; every other piece is a raw body. Each piece is half A (`{name}`) and
  half B (`{name}_half_b`) joined by the weld `{name}_weld`;
- 21 "blueberries": one free body each, a box drawn as a sphere, not cuttable;
- grain containers enlarged for a dosed pour: flour 64, sugar 112, egg 56;
- 4 mini tart pans and 4 small saucepans (the fixed `pan/pan_22` model at
  `SAUCEPAN_SCALE`), 4 name cards: RoboCasa objects (`tart_pan`, `tart_pan_1`
  ... `saucepan_3`, `name_card_0` ... `name_card_3`), so that `vessel_geometry`,
  `obj_body_id` and robocasa's object helpers work for every instance;
- two punnets on a raised insert, fixed to the fridge drawer `fridge_drawer0`.

Nothing is placed by RoboCasa's sampler apart from the lemon-tart objects it
already samples; `GuestPrepKit.reset()` puts every guest object in a fixed
slot (`place`), with a small offset for each fruit piece drawn from the
`guest_dessert/jitter` stream. Run this file to rebuild the generated assets
in `owb/assets/guest_dessert/`.
"""
from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from owb.tasks import lemon_tart_flow as flow
from owb.tasks import lemon_tart_prep as prep
from owb.tasks.guest_dessert_world import stream

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "guest_dessert"
JITTER_STREAM = "guest_dessert/jitter"
GUESTS_STREAM = "guest_dessert/guests"


def indexed(base: str, k: int) -> str:
    """Instance k of a kind: instance 0 keeps the lemon-tart name."""
    return base if k == 0 else f"{base}_{k}"


# ---------------------------------------------------------------- counts and names
N_TARTS = 4
KINDS = ("lemon", "strawberry", "blueberry")
PER_TART = {"lemon": 0.5, "strawberry": 2, "blueberry": 5}  # whole fruit per tart
STOCK = {"lemon": 3, "strawberry": 9, "blueberry": 21}  # the most ever needed, plus one
BUTTERS = tuple(indexed("butter", k) for k in range(N_TARTS))
LEMONS = tuple(indexed("lemon", k) for k in range(STOCK["lemon"]))
STRAWBERRIES = tuple(f"strawberry_{k}" for k in range(STOCK["strawberry"]))
BLUEBERRIES = tuple(f"blueberry_{k}" for k in range(STOCK["blueberry"]))
FRUIT = LEMONS + STRAWBERRIES + BLUEBERRIES  # 33
CUT_PIECES = BUTTERS + LEMONS + STRAWBERRIES  # 16, every one welded in two halves
TART_PANS = tuple(indexed("tart_pan", k) for k in range(N_TARTS))
SAUCEPANS = tuple(indexed("saucepan", k) for k in range(N_TARTS))
NAME_CARDS = tuple(f"name_card_{k}" for k in range(N_TARTS))
# objects added next to the lemon tart's own eleven
EXTRA_OBJECTS = TART_PANS[1:] + SAUCEPANS[1:] + NAME_CARDS


def kind_of(name: str) -> str:
    """butter, lemon, strawberry or blueberry (the piece's kind, from its name)."""
    for kind in ("butter", "lemon", "strawberry", "blueberry"):
        if name == kind or name.startswith(kind + "_"):
            return kind
    raise KeyError(name)


def needed(counts: dict) -> dict:
    """Whole fruit to take out of the fridge for {kind: number of tarts}."""
    return {
        "lemon": int(np.ceil(PER_TART["lemon"] * counts.get("lemon", 0))),
        "strawberry": int(PER_TART["strawberry"] * counts.get("strawberry", 0)),
        "blueberry": int(PER_TART["blueberry"] * counts.get("blueberry", 0)),
    }


# ---------------------------------------------------------------- guests
GUEST_NAMES = ("Ana", "Ben", "Chloe", "David", "Emma", "Felix", "Grace", "Hugo", "Iris", "Jonas", "Kenji", "Lena")
# the 15 ways to split 4 tarts over the three kinds
COMPOSITIONS = tuple((a, b, N_TARTS - a - b) for a in range(N_TARTS + 1) for b in range(N_TARTS + 1 - a))


def draw_guests(seed) -> dict:
    """{seat_k: {"name", "kind"}} from the guests stream: four distinct names, the
    kind counts uniform over the 15 compositions of 4, dealt to the seats by a
    random permutation."""
    rng = stream(seed, GUESTS_STREAM)
    names = [GUEST_NAMES[int(i)] for i in rng.choice(len(GUEST_NAMES), N_TARTS, replace=False)]
    counts = COMPOSITIONS[int(rng.integers(len(COMPOSITIONS)))]
    kinds = [kind for kind, n in zip(KINDS, counts) for _ in range(n)]
    kinds = [kinds[int(i)] for i in rng.permutation(N_TARTS)]
    return {f"seat_{k}": {"name": names[k], "kind": kinds[k]} for k in range(N_TARTS)}


def name_card_text(guest: dict) -> str:
    return f"{guest['name']}: {guest['kind']} tart"


def order_counts(guests: dict) -> dict:
    return {kind: sum(1 for g in guests.values() if g["kind"] == kind) for kind in KINDS}


# ---------------------------------------------------------------- homes
PANS_DRAWER_ONLY = ("saucepan",)


def assign_homes(drawers, cabinets, rng) -> dict:
    """The lemon tart's `assign_homes` with the saucepans kept to a drawer, and the
    tart pans in the saucepans' drawer.

    The draw loop is the lemon tart's: the same generator gives the same homes
    whenever its draw already put the saucepan in a drawer; otherwise the draw
    is thrown away and redrawn from the same generator. The four tart pans do
    not fit in a row on the dishwasher rack beside the bowl (see the spec,
    Initial placement), so they share the pans drawer."""
    drawer_set = set(drawers)
    for _ in range(10_000):
        hand = list(flow.HAND_TOOLS)
        rng.shuffle(hand)
        stored = ["flour", "sugar", flow.CARD, "knife", hand[1], hand[2]]
        places = list(drawers) + list(cabinets)
        rng.shuffle(places)
        if hand[0] not in flow.NOT_WASHER and all(
            place in drawer_set for name, place in zip(stored, places) if name in PANS_DRAWER_ONLY
        ):
            break
    else:
        raise RuntimeError("could not draw homes with the saucepans in a drawer")
    homes = {name: flow.FRIDGE for name in ("butter", "egg", "lemon")}
    homes[hand[0]] = flow.DISHWASHER
    for name, place in zip(stored, places):
        homes[name] = place
    homes["tart_pan"] = homes["saucepan"]
    return homes


# ---------------------------------------------------------------- sizes
BUTTER_SCALE = 0.6
BUTTER = tuple(BUTTER_SCALE * h for h in prep.BUTTER)  # half sizes: 1.62 x 7.92 x 1.80 cm
LEMON = prep.LEMON  # semi-axes, 6.0 x 9.0 x 5.5 cm
STRAWBERRY = (0.015, 0.021, 0.015)  # semi-axes, 3.0 x 4.2 x 3.0 cm
BLUEBERRY_HALF = 0.012  # collision box half size
BLUEBERRY_RADIUS = 0.014  # drawn sphere
BLUEBERRY_MASS = 0.003
# The seam is the local xz plane through the piece's origin; half A (y < 0) is
# the piece itself, half B (y > 0) its welded twin. Centres of half B.
CUT_SPEC = {
    "butter": dict(height=2 * BUTTER[2], centre=np.array([0.0, BUTTER[1] / 2, 0.0]), bottom=BUTTER[2]),
    "lemon": dict(height=2 * LEMON[2], centre=np.array([0.0, 0.375 * LEMON[1], 0.0]), bottom=LEMON[2]),
    "strawberry": dict(height=2 * STRAWBERRY[2], centre=np.array([0.0, 0.375 * STRAWBERRY[1], 0.0]),
                       bottom=STRAWBERRY[2]),
}
STRAWBERRY_RGBA = "0.86 0.10 0.14 1"
STRAWBERRY_FLESH_RGBA = "0.98 0.62 0.62 1"
CALYX_RGBA = "0.20 0.55 0.18 1"
BLUEBERRY_RGBA = "0.16 0.20 0.45 1"

# Grain containers for a dosed pour (spec, Objects): `pour` stops after a dose
# of about DOSE grains; DOSE_MIN grains in a vessel count. Four flour doses use
# 48 of 64, eight sugar doses 96 of 112, four egg doses 48 of 56. Every
# container stays 6 cm across, as the lemon tart's widest, so that the
# gripper still closes round it; sugar is taller instead (7 layers of 16).
GRAIN_GRID = (4, 4)  # grains per layer
GRAINS = {
    "flour": dict(mjcf="flour_bag_open.xml", width=0.060, height=0.090, count=64, rgba=prep.GRAINS["flour"]["rgba"],
                  colour="0.82 0.70 0.50 1", band="0.55 0.25 0.15 1"),
    "sugar": dict(mjcf="sugar_bag_open.xml", width=0.060, height=0.105, count=112, rgba=prep.GRAINS["sugar"]["rgba"],
                  colour="0.92 0.94 0.98 1", band="0.20 0.40 0.75 1"),
    "egg": dict(mjcf="egg_cup_open.xml", width=0.060, height=0.075, count=56, rgba=prep.GRAINS["egg"]["rgba"],
                colour="0.80 0.88 0.92 1", band="0.95 0.60 0.10 1"),
}
DOSE = 12
DOSE_MIN = 8
DOSES = {"flour": 4, "sugar": 8, "egg": 4}

# mini tart pan (spec, Objects): 0.095 m across, 0.022 m tall, 16 flutes
TART_PAN_MJCF = "tart_pan_mini.xml"
TART_PAN_RADIUS = 0.0475
TART_PAN_HEIGHT = 0.022
TART_PAN_BOTTOM = 0.003
TART_PAN_FLUTES = 16
# small saucepan: the lemon tart's fixed model, smaller
SAUCEPAN_MODEL = "objaverse/pan/pan_22/model.xml"
SAUCEPAN_SCALE = 0.50
BUTTER_MJCF = "butter_halves_small.xml"
NAME_CARD_MJCF = "name_card.xml"
NAME_CARD_RGBA = "0.90 0.95 0.99 1"  # pale blue: the recipe card is cream
STRAWBERRY_MESHES = ("strawberry_half_a.obj", "strawberry_half_a_col.obj", "strawberry_half_b.obj",
                     "strawberry_half_b_col.obj")

# ---------------------------------------------------------------- placement
# Fridge upper shelf fridge_shelf1, in the shelf's frame: a across from its left
# end, b back from its front edge (metres). Long sides along the depth.
SHELF = "fridge_shelf1"
BUTTER_SLOTS = tuple((0.12 + 0.07 * k, 0.07) for k in range(4))
EGG_SLOT = (0.45, 0.07)
LEMON_SLOTS = tuple((0.17 + 0.13 * k, 0.20) for k in range(3))
# The fridge drawer fridge_drawer0: two punnets side by side on a raised
# insert, so that the fruit tops are about 3 cm below the drawer's rim.
DRAWER = "fridge_drawer0"
PUNNET_WALL = 0.005
PUNNET_WALL_HEIGHT = 0.020
PUNNET_FLOOR = 0.004
PUNNETS = {
    # inside size (across, depth), centre across from the drawer's left inner face
    "strawberry": dict(inside=(0.17, 0.20), rgba="0.94 0.94 0.92 1"),
    "blueberry": dict(inside=(0.29, 0.19), rgba="0.42 0.62 0.36 1"),
}
PUNNET_GAP = 0.02
FRUIT_TOP_BELOW_RIM = 0.03
INSERT_RGBA = "0.86 0.88 0.89 1"
STRAWBERRY_PITCH = (0.055, 0.065)  # 3 x 3 grid: 2.5 cm gaps across, 2.3 cm along
BLUEBERRY_PITCH = 0.05  # 6 x 4 grid, the first 21 slots filled, front row first
REST_GAP = 0.0005  # placed this far above the surface it rests on
JITTER_XY = 0.003
JITTER_YAW = 0.08
# The pans drawer (the saucepans' home): saucepans 2 x 2, handles toward the
# drawer front, and the four tart pans in a column beside them.
PANS_GAP = 0.012  # between the rows of saucepans, between tart pans, from the drawer front
PANS_COLUMN_GAP = 0.03  # between the two columns of saucepans
TART_COLUMN_GAP = 0.03  # between the saucepans and the tart-pan column
# The dishwasher's upper rack has no floor: its tines are a sawtooth of slanted
# slats (tops 0.495-0.56 m), so a small pot leans wherever it lands, and four in
# a row right of the cutlery tray (7 mm apart) do not come to rest. Spots where
# one does come to rest level (within about 1 degree), handle toward the door,
# found by a scan in 1 cm steps (guest_dessert_posed.py): x from the rack body's
# centre, the pot 1.2 cm behind the rack's front wall. Three per batch.
RACK_SPOTS = (-0.079, 0.051, 0.161)
# Name cards: standing on the placemat, at its edge nearest the guest, face toward the guest.
CARD_EDGE_INSET = 0.004

# Grain sleep. Loose grains are most of the scene's contacts (232 grains: about
# 560 grain-grain and 180 grain-wall contacts, against 400 for everything
# else). The grains inside a container at rest sleep: no contacts, no gravity,
# held where they are. They wake, moved with the container, as soon as it has
# moved or turned (it is picked up, its drawer is opened, it is knocked), and
# they go back to sleep once the container and they have been still for a while.
SLEEP_SPEED = 0.005  # m/s: container and grains slower than this count as still
SLEEP_SPIN = 0.05  # rad/s: the container's turning speed
SLEEP_TILT = 0.15  # rad: the container stands upright
SLEEP_AFTER = 5  # control steps still before the grains sleep
WAKE_MOVE = 0.0015  # m: the container has moved this far from where its grains fell asleep
WAKE_TURN = 0.01  # rad: or turned this far

# Where the raw bodies and added objects wait before reset() puts them in place:
# in the air, far from everything, so the settling steps of a reset do not see them.
PARK_ORIGIN = np.array([-30.0, 30.0, 2.0])
PARK_PITCH = 0.25


def park_pos(k: int) -> np.ndarray:
    return PARK_ORIGIN + np.array([PARK_PITCH * (k % 40), PARK_PITCH * (k // 40), 0.0])


def mjcf(name: str) -> str:
    return str(ASSETS / name)


def is_guest_asset(groups) -> bool:
    return isinstance(groups, str) and groups.startswith(str(ASSETS))


# ---------------------------------------------------------------- generated assets
def _write(name, rows, asset=""):
    ASSETS.mkdir(parents=True, exist_ok=True)
    text = prep.HEAD.format(asset=asset, body="\n".join("        " + row for row in rows))
    text = text.replace("owb/tasks/lemon_tart_prep.py for LemonTart(usable_ingredients=True)",
                        "owb/tasks/guest_dessert_prep.py for GuestDessert")
    (ASSETS / name).write_text(text)


def _container_rows(width, height, rgba, band):
    """The lemon tart's open container (prep._container), any size."""
    wall = prep.WALL
    hw, hh = width / 2, height / 2
    walls = [
        ((0, 0, -hh + wall / 2), (hw, hw, wall / 2)),
        ((hw - wall / 2, 0, 0), (wall / 2, hw, hh)),
        ((-hw + wall / 2, 0, 0), (wall / 2, hw, hh)),
        ((0, hw - wall / 2, 0), (hw - wall, wall / 2, hh)),
        ((0, -hw + wall / 2, 0), (hw - wall, wall / 2, hh)),
    ]
    rows = [prep._bbox((hw, hw, hh))]
    for pos, half in walls:
        rows += prep._box(pos, half, rgba)
    for pos, half in walls[1:]:
        out = [c + np.sign(c) * 0.0006 for c in pos[:2]]
        grow = (0.0004 if half[0] > half[1] else 0.0, 0.0004 if half[1] > half[0] else 0.0)
        rows.append(
            f'<geom class="visual" type="box" pos="{prep._fmt((out[0], out[1], 0.0))}" '
            f'size="{prep._fmt((half[0] + grow[0], half[1] + grow[1], hh * 0.3))}" rgba="{band}"/>'
        )
    return rows


def half_mesh(axes, sign, rings=8, segments=20, power=2.0, power_y=2.0) -> str:
    """`prep._lemon_mesh` with the semi-axes as an argument: half an ellipsoid on
    the +y (sign=1) or -y side, closed by a flat face at y = 0 (an OBJ file's text)."""
    a, b, c = axes
    verts = [(0.0, sign * b, 0.0)]
    for i in range(1, rings + 1):
        theta = 0.5 * np.pi * i / rings
        for j in range(segments):
            phi = 2 * np.pi * j / segments
            cx = np.sign(np.cos(phi)) * abs(np.cos(phi)) ** (2.0 / power)
            cz = np.sign(np.sin(phi)) * abs(np.sin(phi)) ** (2.0 / power)
            wide = np.sin(theta) ** (2.0 / power_y)
            verts.append((a * wide * cx, sign * b * np.cos(theta) ** (2.0 / power_y), c * wide * cz))
    verts.append((0.0, 0.0, 0.0))
    centre = len(verts) - 1
    ring = lambda i, j: 1 + (i - 1) * segments + j % segments
    faces = []
    for j in range(segments):
        faces.append((0, ring(1, j), ring(1, j + 1)))
        for i in range(1, rings):
            faces.append((ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)))
            faces.append((ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)))
        faces.append((centre, ring(rings, j + 1), ring(rings, j)))
    v = np.array(verts)
    volume = sum(np.dot(v[f[0]], np.cross(v[f[1]], v[f[2]])) for f in faces)
    if volume < 0:
        faces = [(f[0], f[2], f[1]) for f in faces]
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}" for f in faces]
    return "\n".join(lines) + "\n"


def tart_pan_rows(radius=TART_PAN_RADIUS, height=TART_PAN_HEIGHT, bottom=TART_PAN_BOTTOM, flutes=TART_PAN_FLUTES):
    """`prep._tart_pan_rows` with the size as arguments: a disk floor and a wall of overlapping flutes."""
    tin, inside = "0.72 0.74 0.78 1", "0.55 0.57 0.60 1"
    r, h, b = radius, height, bottom
    z0 = -h / 2
    rows = [prep._bbox((r + 0.004, r + 0.004, h / 2))]
    for cls in ("visual", "collision"):
        extra = prep.GRIP if cls == "collision" else ""
        rows.append(
            f'<geom class="{cls}" type="cylinder" pos="0 0 {z0 + b / 2:.5f}" '
            f'size="{r - 0.006:.5f} {b / 2:.5f}" rgba="{inside}"{extra}/>'
        )
    wall_h = (h - b) / 2
    wall_z = z0 + b + wall_h
    thick = 0.0035
    half_arc = np.pi * (r - thick) / flutes + 0.001
    for i in range(flutes):
        a = 2 * np.pi * i / flutes
        pos = ((r - thick) * np.cos(a), (r - thick) * np.sin(a), wall_z)
        quat = (np.cos(a / 2), 0.0, 0.0, np.sin(a / 2))
        half = (thick, half_arc, wall_h)
        for cls in ("visual", "collision"):
            extra = prep.GRIP if cls == "collision" else ""
            rows.append(
                f'<geom class="{cls}" type="box" pos="{prep._fmt(pos)}" quat="{prep._fmt(quat)}" '
                f'size="{prep._fmt(half)}" rgba="{tin}"{extra}/>'
            )
    return rows


def name_card_rows():
    half = flow.CARD_HALF
    rows = [prep._bbox(half)]
    rows += prep._box((0, 0, 0), half, NAME_CARD_RGBA)
    for k, (width, z) in enumerate(((0.020, 0.022), (0.016, 0.010), (0.024, -0.004))):  # a name, an order
        for y in (-half[1] - 0.0003, half[1] + 0.0003):
            rows.append(
                f'<geom class="visual" type="box" pos="0 {y:.5f} {z:.5f}" size="{width:.4f} 0.0003 0.0018" '
                f'rgba="0.20 0.22 0.35 1"/>'
            )
    return rows


def build_assets():
    """Write every generated model of the guest dessert into owb/assets/guest_dessert/."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    for spec in GRAINS.values():
        _write(spec["mjcf"], _container_rows(spec["width"], spec["height"], spec["colour"], spec["band"]))
    half = f' contype="{prep.HALF_CONTYPE}" conaffinity="{prep.HALF_UNCUT}"'
    rows = [prep._bbox(BUTTER)]
    rows += prep._box((0, -BUTTER[1] / 2, 0), (BUTTER[0], BUTTER[1] / 2, BUTTER[2]), prep.BUTTER_RGBA, prep.GRIP + half)
    _write(BUTTER_MJCF, rows)
    for sign, tag in ((-1.0, "a"), (1.0, "b")):
        (ASSETS / f"strawberry_half_{tag}.obj").write_text(half_mesh(STRAWBERRY, sign))
        (ASSETS / f"strawberry_half_{tag}_col.obj").write_text(
            half_mesh(STRAWBERRY, sign, rings=10, segments=24, power=4.0, power_y=4.0))
    _write(TART_PAN_MJCF, tart_pan_rows())
    _write(NAME_CARD_MJCF, name_card_rows())


def ensure_assets():
    files = [spec["mjcf"] for spec in GRAINS.values()] + [BUTTER_MJCF, TART_PAN_MJCF, NAME_CARD_MJCF,
                                                          *STRAWBERRY_MESHES]
    if not all((ASSETS / f).exists() for f in files):
        build_assets()


# ---------------------------------------------------------------- small helpers
def _quat_yaw(yaw: float) -> np.ndarray:
    """wxyz quaternion of a rotation about world z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _attr_vec(el, key, default):
    v = el.get(key)
    return np.array([float(s) for s in v.split()]) if v else np.array(default, float)


def body_world_pose(model, name):
    """(position, rotation) of the body `name` as the model XML places it (all joints at zero)."""
    parent = {child: el for el in model.worldbody.iter() for child in el}
    target = next(b for b in model.worldbody.iter("body") if b.get("name") == name)
    chain = []
    el = target
    while el is not None and el is not model.worldbody:
        chain.append(el)
        el = parent.get(el)
    pos, rot = np.zeros(3), np.eye(3)
    for el in reversed(chain):
        p = _attr_vec(el, "pos", (0, 0, 0))
        if el.get("euler"):
            raise ValueError(f"body {el.get('name')} uses euler; not handled")
        q = _attr_vec(el, "quat", (1, 0, 0, 0))
        pos = pos + rot @ p
        rot = rot @ _quat_mat(q / np.linalg.norm(q))
    return pos, rot


def _fmt(values):
    return " ".join(f"{float(v):.6g}" for v in values)


# ---------------------------------------------------------------- the kit
class GuestPrepKit(prep.PrepKit):
    """Builds, places and steps the guest dessert's ingredients and vessels for one GuestDessert."""

    def __init__(self, env, cut_rule=prep.DEFAULT_CUT_RULE):
        super().__init__(env, cut_rule)
        ensure_assets()
        self.cut = {name: False for name in CUT_PIECES}
        self.cut_step = {}
        self.slots = {}  # name -> where reset put it (world position)
        self._ids = None
        self.grain_sleep = True
        self._sleep = {}  # container -> dict(idx, local, pos, rot) while its grains sleep
        self._still = {name: 0 for name in GRAINS}
        self.sleep_count = 0  # times a container's grains went to sleep (diagnostic)
        # containers whose grains never sleep right now (a carry that writes them itself:
        # the middle interface's hand); a callable, so it follows the carry without state
        self.keep_awake = lambda: ()
        # grains taken out of the scene by mixing (guest_dessert_mix): parked
        # under the floor with no contacts and no gravity until the next reset
        self.frozen = {name: np.zeros(spec["count"], bool) for name, spec in GRAINS.items()}

    # ---------- model ----------
    def sources(self):
        out = {name: mjcf(spec["mjcf"]) for name, spec in GRAINS.items()}
        out["butter"] = mjcf(BUTTER_MJCF)
        out["lemon"] = prep.mjcf(prep.CUTTABLE["lemon"]["mjcf"])
        out["tart_pan"] = mjcf(TART_PAN_MJCF)
        return out

    def _root(self, name):
        """The body that is half A of a piece (or the piece): the RoboCasa object's root for instance 0."""
        objects = self.env.objects
        return objects[name].root_body if name in objects else name

    def add_bodies(self):
        """Grains, the cuttable pieces and their welds, blueberries, the added vessels
        and name cards, and the punnets in the fridge drawer."""
        env = self.env
        self.remove_knife_block()
        model = env.model
        world = model.worldbody
        park = itertools.count()
        # ---- grains ----
        inertia = 0.4 * prep.GRAIN_MASS * prep.GRAIN_RADIUS**2
        for name, spec in GRAINS.items():
            for i in range(spec["count"]):
                # at the origin, as in the lemon tart: a slide joint's qpos is then the
                # grain's world position (Baker parks grains by writing it). park_grains()
                # moves them out of the way before a reset's settling steps.
                body = ET.SubElement(world, "body", name=f"{name}_grain_{i}", pos="0 0 0")
                for axis, vec in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
                    ET.SubElement(body, "joint", name=f"{name}_grain_{i}_{axis}", type="slide", axis=vec,
                                  damping="0.002")
                ET.SubElement(body, "inertial", pos="0 0 0", mass=str(prep.GRAIN_MASS),
                              diaginertia=f"{inertia} {inertia} {inertia}")
                ET.SubElement(body, "geom", name=f"{name}_grain_{i}_g", type="sphere", size=str(prep.GRAIN_RADIUS),
                              rgba=spec["rgba"], group="1", condim="1", priority="1", solref="0.006 1")
        # MuJoCo computes gravity compensation only if some body had it when the
        # model was compiled; sleeping grains (update_sleep) switch theirs on at run time
        ET.SubElement(world, "body", name="gd_gravcomp_anchor", pos="0 0 -6", gravcomp="1")
        # ---- meshes ----
        for tag in ("a", "b"):
            ET.SubElement(model.asset, "mesh", name=f"gd_lemon_half_{tag}", file=prep.mjcf(f"lemon_half_{tag}.obj"))
            ET.SubElement(model.asset, "mesh", name=f"gd_lemon_half_{tag}_col",
                          file=prep.mjcf(f"lemon_half_{tag}_col.obj"))
            ET.SubElement(model.asset, "mesh", name=f"gd_strawberry_half_{tag}", file=mjcf(f"strawberry_half_{tag}.obj"))
            ET.SubElement(model.asset, "mesh", name=f"gd_strawberry_half_{tag}_col",
                          file=mjcf(f"strawberry_half_{tag}_col.obj"))
        # ---- cuttable pieces ----
        for name in CUT_PIECES:
            kind = kind_of(name)
            if name not in env.objects:  # instance 0 of butter and lemon is the RoboCasa object
                body = ET.SubElement(world, "body", name=name, pos=_fmt(park_pos(next(park))))
                ET.SubElement(body, "freejoint", name=f"{name}_joint")
                self._half_geoms_xml(body, name, kind, "a")
            body = ET.SubElement(world, "body", name=f"{name}_half_b", pos=_fmt(park_pos(next(park))), gravcomp="0")
            ET.SubElement(body, "freejoint", name=f"{name}_half_b_joint")
            self._half_geoms_xml(body, f"{name}_half_b", kind, "b")
            ET.SubElement(model.equality, "weld", name=f"{name}_weld", body1=self._root(name), body2=f"{name}_half_b",
                          relpose="0 0 0 1 0 0 0", solref="0.004 1", solimp="0.99 0.999 0.001", active="false")
            # The two halves of one piece never collide with each other: welded, their
            # flat faces lie on each other (4 contacts per strawberry for nothing),
            # and once cut they only need to collide with everything else.
            ET.SubElement(model.contact, "exclude", body1=self._root(name), body2=f"{name}_half_b")
        # ---- blueberries ----
        for name in BLUEBERRIES:
            body = ET.SubElement(world, "body", name=name, pos=_fmt(park_pos(next(park))))
            ET.SubElement(body, "freejoint", name=f"{name}_joint")
            h = BLUEBERRY_HALF
            ET.SubElement(body, "geom", name=f"{name}_col", type="box", size=_fmt((h, h, h)), group="0",
                          mass=str(BLUEBERRY_MASS), friction="0.95 0.3 0.1", condim="4")
            ET.SubElement(body, "geom", name=f"{name}_vis", type="sphere", size=str(BLUEBERRY_RADIUS), group="1",
                          contype="0", conaffinity="0", rgba=BLUEBERRY_RGBA, mass="0")
        # ---- added vessels and name cards: RoboCasa objects ----
        for name in EXTRA_OBJECTS:
            self._add_object(name, park_pos(next(park)))
        # ---- punnets ----
        self._add_punnets()

    def _half_geoms_xml(self, body, prefix, kind, which):
        """The collision and drawn geoms of one half (`which`: "a" or "b") of a piece of `kind`."""
        sign = -1.0 if which == "a" else 1.0
        half = dict(contype=str(prep.HALF_CONTYPE), conaffinity=str(prep.HALF_UNCUT), density="100",
                    friction="0.95 0.3 0.1")
        drawn = dict(group="1", contype="0", conaffinity="0", mass="0")
        if kind == "butter":
            size = _fmt((BUTTER[0], BUTTER[1] / 2, BUTTER[2]))
            pos = _fmt((0.0, sign * BUTTER[1] / 2, 0.0))
            ET.SubElement(body, "geom", name=f"{prefix}_col", type="box", size=size, pos=pos, group="0", condim="4",
                          **half)
            ET.SubElement(body, "geom", type="box", size=size, pos=pos, rgba=prep.BUTTER_RGBA, **drawn)
            return
        axes, skin, flesh = ((LEMON, prep.LEMON_RGBA, prep.LEMON_FLESH_RGBA) if kind == "lemon"
                             else (STRAWBERRY, STRAWBERRY_RGBA, STRAWBERRY_FLESH_RGBA))
        ET.SubElement(body, "geom", name=f"{prefix}_col", type="mesh", mesh=f"gd_{kind}_half_{which}_col", group="0",
                      condim="6", **half)
        ET.SubElement(body, "geom", type="mesh", mesh=f"gd_{kind}_half_{which}", rgba=skin, **drawn)
        ET.SubElement(body, "geom", type="cylinder", size=f"{min(axes[0], axes[2]) - 0.002:.5f} 0.0004",
                      pos=f"0 {sign * 0.0002:.5f} 0", quat="0.7071068 0.7071068 0 0", rgba=flesh, **drawn)
        if kind == "strawberry" and which == "a":  # the green calyx at the stem end, drawn only
            ET.SubElement(body, "geom", type="cylinder", size="0.009 0.0012", pos=f"0 {-axes[1] + 0.0015:.5f} 0",
                          quat="0.7071068 0.7071068 0 0", rgba=CALYX_RGBA, **drawn)

    def _add_object(self, name, park):
        """One more RoboCasa object, built exactly as the lemon tart builds instance 0 of its kind."""
        import robocasa
        from robocasa.environments.kitchen.kitchen import Kitchen
        from robocasa.models.objects.objects import MJCFObject
        import os

        env = self.env
        kind = name.rsplit("_", 1)[0]
        if kind == "saucepan":
            path = os.path.join(robocasa.models.assets_root, "objects", SAUCEPAN_MODEL)
            saved = env.rng
            env.rng = np.random.default_rng(0)  # a direct path draws nothing; keep the run's generator out of it
            try:
                kwargs, _ = Kitchen.sample_object(env, path, object_scale=SAUCEPAN_SCALE)
            finally:
                env.rng = saved
        elif kind == "tart_pan":
            kwargs = dict(mjcf_path=mjcf(TART_PAN_MJCF), scale=1.0)
        else:
            kwargs = dict(mjcf_path=mjcf(NAME_CARD_MJCF), scale=1.0)
        obj = MJCFObject(name=name, **kwargs)
        obj.get_obj().set("pos", _fmt(park))
        env.objects[name] = obj
        env.model.merge_objects([obj])

    def _drawer_body(self):
        names = [b.get("name") for b in self.env.model.worldbody.iter("body")]
        return next(n for n in names if n and n.startswith(self.env.fridge.name) and n.endswith(DRAWER))

    def punnet_frame(self):
        """The fridge drawer's interior in its own body frame (the drawer shut):
        (body name, interior low corner, high corner)."""
        env = self.env
        body = self._drawer_body()
        p0, px, py, pz = [np.asarray(p, float) for p in env.fridge.get_int_sites(relative=False)[DRAWER][:4]]
        pos, rot = body_world_pose(env.model, body)
        corners = np.array([p0, px, py, pz]) - pos
        local = corners @ rot  # into the body frame
        return body, local.min(axis=0), local.max(axis=0)

    def _punnet_layout(self, lo, hi):
        """Centres (body frame) of the two punnets, their floor's top z, and the insert box."""
        widths = {k: v["inside"][0] + 2 * PUNNET_WALL for k, v in PUNNETS.items()}
        total = sum(widths.values()) + PUNNET_GAP
        x = 0.5 * (lo[0] + hi[0]) - 0.5 * total
        centres = {}
        for kind in ("strawberry", "blueberry"):
            centres[kind] = np.array([x + 0.5 * widths[kind], 0.5 * (lo[1] + hi[1])])
            x += widths[kind] + PUNNET_GAP
        tallest = 2 * STRAWBERRY[2]
        floor_top = hi[2] - FRUIT_TOP_BELOW_RIM - tallest
        return centres, floor_top

    def _add_punnets(self):
        body_name, lo, hi = self.punnet_frame()
        drawer = next(b for b in self.env.model.worldbody.iter("body") if b.get("name") == body_name)
        centres, floor_top = self._punnet_layout(lo, hi)
        self._punnet = dict(body=body_name, centres=centres, floor_top=floor_top)
        # the insert: one block from the bin's floor up to the punnets' floors
        span = [min(c[0] - 0.5 * PUNNETS[k]["inside"][0] - PUNNET_WALL for k, c in centres.items()),
                max(c[0] + 0.5 * PUNNETS[k]["inside"][0] + PUNNET_WALL for k, c in centres.items())]
        depth = max(v["inside"][1] for v in PUNNETS.values()) + 2 * PUNNET_WALL
        bottom = lo[2] + 0.002
        top = floor_top - PUNNET_FLOOR
        icentre = (0.5 * (span[0] + span[1]), 0.5 * (lo[1] + hi[1]), 0.5 * (bottom + top))
        ihalf = (0.5 * (span[1] - span[0]), 0.5 * depth, 0.5 * (top - bottom))
        self._geom_pair(drawer, "gd_punnet_insert", icentre, ihalf, INSERT_RGBA, mass=0.3)
        for kind, c in centres.items():
            ix, iy = PUNNETS[kind]["inside"]
            w, h = PUNNET_WALL, PUNNET_WALL_HEIGHT
            rgba = PUNNETS[kind]["rgba"]
            parts = [((c[0], c[1], floor_top - 0.5 * PUNNET_FLOOR), (0.5 * ix + w, 0.5 * iy + w, 0.5 * PUNNET_FLOOR))]
            for s in (-1, 1):
                parts.append(((c[0] + s * (0.5 * ix + 0.5 * w), c[1], floor_top + 0.5 * h), (0.5 * w, 0.5 * iy + w, 0.5 * h)))
                parts.append(((c[0], c[1] + s * (0.5 * iy + 0.5 * w), floor_top + 0.5 * h), (0.5 * ix, 0.5 * w, 0.5 * h)))
            for i, (p, hh) in enumerate(parts):
                self._geom_pair(drawer, f"gd_punnet_{kind}_{i}", p, hh, rgba, mass=0.02)

    @staticmethod
    def _geom_pair(body, name, centre, half, rgba, mass):
        ET.SubElement(body, "geom", name=f"{name}_col", type="box", pos=_fmt(centre), size=_fmt(half), group="0",
                      mass=str(mass), rgba="0 0 0 0")
        ET.SubElement(body, "geom", name=f"{name}_vis", type="box", pos=_fmt(centre), size=_fmt(half), group="1",
                      contype="0", conaffinity="0", mass="0", rgba=rgba)

    # ---------- ids (after the model is compiled) ----------
    def ids(self):
        import mujoco

        sim = self.env.sim
        key = sim.model._model  # the object: an id() can be reused after a hard reset frees the old model
        if self._ids is not None and self._ids["key"] is key:
            return self._ids
        m = sim.model._model
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        a = {name: bid(self._root(name)) for name in CUT_PIECES}
        b = {name: bid(f"{name}_half_b") for name in CUT_PIECES}
        eq = {name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{name}_weld") for name in CUT_PIECES}
        geoms = {}
        for name in CUT_PIECES:
            roots = {m.body_rootid[a[name]], b[name]}
            geoms[name] = [g for g in range(m.ngeom) if m.geom_contype[g] == prep.HALF_CONTYPE
                           and (m.body_rootid[m.geom_bodyid[g]] in roots)]
        grains = {name: np.array([bid(f"{name}_grain_{i}") for i in range(spec["count"])])
                  for name, spec in GRAINS.items()}
        grain_adr = {name: np.array([[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT,
                                                                       f"{name}_grain_{i}_{ax}")] for ax in "xyz"]
                                     for i in range(spec["count"])]) for name, spec in GRAINS.items()}
        grain_dof = {name: np.array([[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT,
                                                                      f"{name}_grain_{i}_{ax}")] for ax in "xyz"]
                                     for i in range(spec["count"])]) for name, spec in GRAINS.items()}
        grain_geom = {name: np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_grain_{i}_g")
                                      for i in range(spec["count"])]) for name, spec in GRAINS.items()}
        blue = {name: bid(name) for name in BLUEBERRIES}
        self._ids = dict(key=key, a=a, b=b, eq=eq, geoms=geoms, grains=grains, grain_adr=grain_adr,
                         grain_dof=grain_dof, grain_geom=grain_geom, blue=blue,
                         grain_contact=(int(m.geom_contype[grain_geom["flour"][0]]),
                                        int(m.geom_conaffinity[grain_geom["flour"][0]])),
                         a_arr=np.array([a[n] for n in CUT_PIECES]), b_arr=np.array([b[n] for n in CUT_PIECES]),
                         height=np.array([CUT_SPEC[kind_of(n)]["height"] for n in CUT_PIECES]))
        return self._ids

    def _pose(self, name):
        data = self.env.sim.data
        ids = self.ids()
        bid = ids["a"][name] if name in ids["a"] else ids["blue"][name] if name in ids["blue"] else self.env.obj_body_id[name]
        return np.array(data.body_xpos[bid]), np.array(data.body_xmat[bid]).reshape(3, 3)

    def _half_geoms(self, name):
        return self.ids()["geoms"][name]

    def _set_cut(self, name, cut):
        ids = self.ids()
        model = self.env.sim.model._model
        self.env.sim.data._data.eq_active[ids["eq"][name]] = 0 if cut else 1
        for g in ids["geoms"][name]:
            model.geom_conaffinity[g] = prep.HALF_CUT if cut else prep.HALF_UNCUT
        self.cut[name] = bool(cut)

    # ---------- reset ----------
    def park_grains(self):
        """Every grain in the air far from the kitchen, at rest: called before a reset's
        settling steps, so that the grains do not start out piled at the origin."""
        ids = self.ids()
        data = self.env.sim.data
        k = 1000
        for name in GRAINS:
            for adr, dof in zip(ids["grain_adr"][name], ids["grain_dof"][name]):
                data.qpos[adr] = park_pos(k)
                data.qvel[dof] = 0.0
                k += 1

    def _free_joint(self, name):
        """The free joint that moves `name` (an object, a raw piece, half B, a blueberry)."""
        objects = self.env.objects
        return objects[name].joints[0] if name in objects else f"{name}_joint"

    def _set_free(self, name, pos, quat):
        sim = self.env.sim
        joint = self._free_joint(name)
        adr = sim.model.get_joint_qpos_addr(joint)[0]
        vadr = sim.model.get_joint_qvel_addr(joint)[0]
        sim.data.qpos[adr:adr + 3] = pos
        sim.data.qpos[adr + 3:adr + 7] = quat
        sim.data.qvel[vadr:vadr + 6] = 0.0
        self.slots[name] = np.array(pos, float)

    def _bottom(self, name):
        """How far below its origin the object's lowest point is (positive)."""
        objects = self.env.objects
        if name in CUT_PIECES:
            return CUT_SPEC[kind_of(name)]["bottom"]
        if name in BLUEBERRIES:
            return BLUEBERRY_HALF
        if name.startswith("saucepan"):
            return -self.saucepan_geometry()["zmin"]
        return -float(objects[name].bottom_offset[2])

    def saucepan_geometry(self):
        """The small saucepan in its own frame, read off its collision geoms: z of its
        lowest point, the pot's centre (x, y) and the end of the handle along the
        object's long axis (y)."""
        cache = self.__dict__.setdefault("_pan_geo", {})
        key = id(self.env.sim.model._model)
        if key in cache:
            return cache[key]
        import mujoco

        env = self.env
        m = env.sim.model._model
        d = env.sim.data._data
        root = env.obj_body_id["saucepan"]
        rot0 = np.array(d.xmat[root]).reshape(3, 3)
        pos0 = np.array(d.xpos[root])
        pts = []
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != m.body_rootid[root] or not m.geom_contype[g]:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = m.geom_dataid[g]
                verts = m.mesh_vert[m.mesh_vertadr[mesh]: m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
                world_pts = verts @ np.array(d.geom_xmat[g]).reshape(3, 3).T + d.geom_xpos[g]
            else:
                world_pts = np.array(d.geom_xpos[g])[None]
            pts.append((world_pts - pos0) @ rot0)
        pts = np.concatenate(pts)
        geo = env.vessel_geometry("saucepan")
        out = dict(zmin=float(pts[:, 2].min()), zmax=float(pts[:, 2].max()), ymin=float(pts[:, 1].min()),
                   ymax=float(pts[:, 1].max()), xmin=float(pts[:, 0].min()), xmax=float(pts[:, 0].max()),
                   centre=np.asarray(geo["centre"], float), radius=float(geo["radius"]))
        # the handle is on the side of the long axis where the points reach furthest from the cup's centre
        out["handle_sign"] = 1.0 if out["ymax"] - out["centre"][1] > out["centre"][1] - out["ymin"] else -1.0
        cache[key] = out
        return out

    PLACED = BUTTERS + ("egg",) + LEMONS + STRAWBERRIES + BLUEBERRIES + SAUCEPANS + TART_PANS + NAME_CARDS

    def surface_z(self, xy, z_from):
        """Height of the first collision surface straight below (x, y, z_from)."""
        import mujoco

        m, d = self.env.sim.model._model, self.env.sim.data._data
        geomid = np.zeros(1, dtype=np.int32)
        groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # collision geoms only
        dist = mujoco.mj_ray(m, d, np.array([xy[0], xy[1], z_from], float), np.array([0.0, 0.0, -1.0]), groups, 1, -1,
                             geomid)
        if dist < 0:
            raise RuntimeError(f"no surface under {xy} from z {z_from}")
        return z_from - dist

    def place(self):
        """Put every guest object in its slot (spec, Initial placement), resting on the
        surface found under it (a fixture's interior site can sit a few mm off its floor)."""
        env = self.env
        rng = stream(getattr(env, "seed", None), JITTER_STREAM)
        sim = env.sim
        # first everything out of the way, so that no ray finds a piece where RoboCasa sampled it
        for k, name in enumerate(self.PLACED):
            self._set_free(name, park_pos(2000 + k), np.array([1.0, 0.0, 0.0, 0.0]))
        sim.forward()
        # ---- fridge, upper shelf: butters, the egg cup, lemons ----
        p0, px, py, pz = [np.asarray(p, float) for p in env.fridge.get_int_sites(relative=False)[SHELF][:4]]
        u = (px - p0) / np.linalg.norm(px - p0)
        v = (py - p0) / np.linalg.norm(py - p0)
        yaw = float(np.arctan2(u[1], u[0]))
        shelf = lambda a, b: p0 + a * u + b * v
        top = self.surface_z(shelf(0.5 * np.linalg.norm(px - p0), 0.2)[:2], p0[2] + 0.1)
        self.shelf_top = top
        for name, (a, b) in zip(BUTTERS, BUTTER_SLOTS):
            p = shelf(a, b)
            p[2] = top + BUTTER[2] + REST_GAP
            self._set_free(name, p, _quat_yaw(yaw))
        p = shelf(*EGG_SLOT)
        p[2] = top + self._bottom("egg") + REST_GAP
        self._set_free("egg", p, _quat_yaw(yaw))
        for name, (a, b) in zip(LEMONS, LEMON_SLOTS):
            dx, dy, dyaw = self._jitter(rng)
            p = shelf(a + dx, b + dy)
            p[2] = top + LEMON[2] + REST_GAP
            self._set_free(name, p, _quat_yaw(yaw + dyaw))
        # ---- fridge drawer: the punnets ----
        drawer_id = sim.model.body_name2id(self._punnet["body"])
        dpos = np.array(sim.data.body_xpos[drawer_id])
        drot = np.array(sim.data.body_xmat[drawer_id]).reshape(3, 3)
        dyaw = float(np.arctan2(drot[1, 0], drot[0, 0]))
        floor = self._punnet["floor_top"]
        sx, sy = STRAWBERRY_PITCH
        for k, name in enumerate(STRAWBERRIES):
            i, j = k % 3, k // 3  # across, then rows from the front
            c = self._punnet["centres"]["strawberry"]
            dx, dy, dz = self._jitter(rng)
            local = np.array([c[0] + (i - 1) * sx + dx, c[1] + (j - 1) * sy + dy, floor + STRAWBERRY[2] + REST_GAP])
            self._set_free(name, dpos + drot @ local, _quat_yaw(dyaw + dz))
        for k, name in enumerate(BLUEBERRIES):
            i, j = k % 6, k // 6
            c = self._punnet["centres"]["blueberry"]
            dx, dy, dz = self._jitter(rng)
            local = np.array([c[0] + (i - 2.5) * BLUEBERRY_PITCH + dx, c[1] + (j - 1.5) * BLUEBERRY_PITCH + dy,
                              floor + BLUEBERRY_HALF + REST_GAP])
            self._set_free(name, dpos + drot @ local, _quat_yaw(dyaw + 2.5 * dz))
        # ---- the pans drawer: saucepans 2 x 2, tart pans in a column beside them ----
        self._place_pans(env._storage(env.homes["saucepan"]))
        # ---- living room: a name card at the near edge of each placemat ----
        from owb.tasks import guest_dessert_world as world

        for name, (seat, s) in zip(NAME_CARDS, world.living_room_seats(env.room_by_door).items()):
            d, axis = self._seat_outward(env.room_by_door, seat)
            half_out = s["mat_half"][0] if axis == "u" else s["mat_half"][1]
            p = np.array([*(s["mat"] + d * (half_out - flow.CARD_HALF[1] - CARD_EDGE_INSET)),
                          s["top"] + flow.CARD_HALF[2] + REST_GAP])
            card_yaw = float(np.arctan2(-d[0], d[1]))  # the card's local +y (its face) points at the guest
            self._set_free(name, p, _quat_yaw(card_yaw))
        sim.forward()

    @staticmethod
    def _seat_outward(doors, seat):
        """(world xy unit vector from the table centre toward the seat's guest, "u" or "v": the room axis it is along)."""
        from owb.tasks import guest_dessert_world as world

        door = next(d for d, r in doors.items() if r == "living room")
        g = world.door_geometry(door)
        s = next(x for x in world.seats() if x["name"] == seat)
        fu, fv = s["facing"]  # the chair faces the table: the guest is the other way
        return (-(fu * g["u"] + fv * g["v"]), "u" if fu else "v")

    def _jitter(self, rng):
        dx, dy = rng.uniform(-JITTER_XY, JITTER_XY, 2)
        return float(dx), float(dy), float(rng.uniform(-JITTER_YAW, JITTER_YAW))

    def pans_layout(self, drawer):
        """World (position, yaw) of each saucepan and tart pan in `drawer`, and the drawer's interior corners."""
        p0, px, py, pz = [np.asarray(p, float) for p in drawer.get_int_sites(relative=False)["int"][:4]]
        width = float(np.linalg.norm(px - p0))
        u = (px - p0) / width
        v = (py - p0) / np.linalg.norm(py - p0)
        geo = self.saucepan_geometry()
        pot_r = max(geo["centre"][0] - geo["xmin"], geo["xmax"] - geo["centre"][0])
        length = geo["ymax"] - geo["ymin"]
        # the pan's long axis along the drawer's depth, handle toward the front (-v)
        yaw = float(np.arctan2(u[1], u[0])) + (0.0 if geo["handle_sign"] < 0 else np.pi)
        block = 2 * (2 * pot_r) + PANS_COLUMN_GAP + TART_COLUMN_GAP + 2 * TART_PAN_RADIUS
        a0 = 0.5 * (width - block)
        out = {}
        for k, name in enumerate(SAUCEPANS):
            col, row = k % 2, k // 2
            a = a0 + pot_r + col * (2 * pot_r + PANS_COLUMN_GAP)
            # the handle end at the front of its row; the pot centre behind it
            front = PANS_GAP + row * (length + PANS_GAP)
            handle_to_centre = (geo["centre"][1] - geo["ymin"]) if geo["handle_sign"] < 0 else (geo["ymax"] - geo["centre"][1])
            b = front + handle_to_centre
            out[name] = (a, b, yaw)
        a = a0 + 2 * (2 * pot_r) + PANS_COLUMN_GAP + TART_COLUMN_GAP + TART_PAN_RADIUS
        for k, name in enumerate(TART_PANS):
            out[name] = (a, PANS_GAP + TART_PAN_RADIUS + k * (2 * TART_PAN_RADIUS + PANS_GAP), 0.0)
        return out, (p0, u, v)

    def _place_pans(self, drawer):
        layout, (p0, u, v) = self.pans_layout(drawer)
        geo = self.saucepan_geometry()
        floor = self.surface_z((p0 + 0.5 * (np.linalg.norm(drawer.get_int_sites(relative=False)["int"][1] - p0)) * u
                                + 0.25 * v)[:2], p0[2] + 0.08)
        self.pans_floor = floor
        for name, (a, b, yaw) in layout.items():
            if name.startswith("saucepan"):
                # (a, b) is the cup's centre: the object's origin is offset from it
                rot = _quat_mat(_quat_yaw(yaw))
                p = p0 + a * u + b * v - rot @ np.array([geo["centre"][0], geo["centre"][1], 0.0])
                p[2] = floor - geo["zmin"] + REST_GAP
            else:
                p = p0 + a * u + b * v
                p[2] = floor + 0.5 * TART_PAN_HEIGHT + REST_GAP
            self._set_free(name, p, _quat_yaw(yaw))

    def reset(self):
        """Place the guest objects, fill the containers and join the halves. Runs at reset only."""
        import robosuite.utils.transform_utils as T

        env = self.env
        sim = env.sim
        self.slots = {}
        self.wake_all()
        self.place()
        ids = self.ids()
        model, data = sim.model, sim.data
        for name, spec in GRAINS.items():
            obj = env.objects[name]
            pos, rot = np.array(data.body_xpos[env.obj_body_id[name]]), np.array(data.body_xmat[env.obj_body_id[name]]).reshape(3, 3)
            nx, ny = GRAIN_GRID
            floor = obj.bottom_offset[2] + prep.WALL + prep.GRAIN_RADIUS + 0.001
            adr, dof = ids["grain_adr"][name], ids["grain_dof"][name]
            for i in range(spec["count"]):
                k, r = divmod(i, nx * ny)
                a, b = divmod(r, ny)
                local = np.array([(a - 0.5 * (nx - 1)) * prep.GRAIN_PITCH, (b - 0.5 * (ny - 1)) * prep.GRAIN_PITCH,
                                  floor + k * prep.GRAIN_PITCH])
                data.qpos[adr[i]] = pos + rot @ local
                data.qvel[dof[i]] = 0.0
        sim.forward()
        for name in CUT_PIECES:
            pos, rot = self._pose(name)
            adr = model.get_joint_qpos_addr(f"{name}_half_b_joint")[0]
            vadr = model.get_joint_qvel_addr(f"{name}_half_b_joint")[0]
            data.qpos[adr:adr + 3] = pos
            data.qpos[adr + 3:adr + 7] = T.convert_quat(T.mat2quat(rot), to="wxyz")
            data.qvel[vadr:vadr + 6] = 0.0
            self._set_cut(name, False)
        self.cut_step = {}
        sim.forward()

    # ---------- every step ----------
    def cut_report(self, name):
        """As the lemon tart's, for any piece."""
        a, b, normal = self.blade_edge()
        height = CUT_SPEC[kind_of(name)]["height"]
        pos, rot = self._pose(name)
        seam = rot[:, 1]
        ab = b - a
        t = float(((pos - a)[:2] @ ab[:2]) / max(ab[:2] @ ab[:2], 1e-12))
        q = a + np.clip(t, 0.0, 1.0) * ab
        return {
            "angle_deg": float(np.degrees(np.arccos(np.clip(abs(seam @ normal), 0.0, 1.0)))),
            "max_angle_deg": self.limits["angle_deg"],
            "offset_mm": 1000 * float(max(abs((a - pos) @ seam), abs((b - pos) @ seam))),
            "max_offset_mm": self.limits["offset_mm"],
            "along_edge": t,
            "centre_mm": 1000 * float(np.linalg.norm((q - pos)[:2])),
            "max_centre_mm": self.limits["centre_mm"],
            "height_frac": float((q[2] - (pos[2] - 0.5 * height)) / height),
            "max_height_frac": self.limits["height_frac"],
        }

    def cut_mask(self):
        """Which pieces the blade is cutting now (the lemon tart's rule, vectorised over all 16)."""
        ids = self.ids()
        data = self.env.sim.data
        a, b, normal = self.blade_edge()
        pos = np.array(data.body_xpos[ids["a_arr"]])
        seam = np.array(data.body_xmat[ids["a_arr"]]).reshape(-1, 3, 3)[:, :, 1]
        ab = b - a
        t = ((pos - a)[:, :2] @ ab[:2]) / max(float(ab[:2] @ ab[:2]), 1e-12)
        q = a + np.clip(t, 0.0, 1.0)[:, None] * ab
        lim = self.limits
        angle = np.degrees(np.arccos(np.clip(np.abs(seam @ normal), 0.0, 1.0)))
        offset = 1000 * np.maximum(np.abs(np.einsum("ij,ij->i", a - pos, seam)),
                                   np.abs(np.einsum("ij,ij->i", b - pos, seam)))
        centre = 1000 * np.linalg.norm((q - pos)[:, :2], axis=1)
        h = ids["height"]
        height = (q[:, 2] - (pos[:, 2] - 0.5 * h)) / h
        return ((angle <= lim["angle_deg"]) & (offset <= lim["offset_mm"]) & (t > 0.05) & (t < 0.95)
                & (centre <= lim["centre_mm"]) & (height <= lim["height_frac"]))

    def update(self):
        """Release a weld once the blade has come down through its seam; let the grains of
        a container at rest sleep, and wake them when it moves."""
        if self.grain_sleep:
            self.update_sleep()
        if all(self.cut.values()):
            return
        hits = self.cut_mask()
        for name, hit in zip(CUT_PIECES, hits):
            if hit and not self.cut[name]:
                self._set_cut(name, True)
                self.cut_step[name] = int(self.env.timestep)

    # ---------- grain sleep ----------
    def _container(self, name):
        env = self.env
        bid = env.obj_body_id[name]
        data = env.sim.data
        pos = np.array(data.body_xpos[bid])
        rot = np.array(data.body_xmat[bid]).reshape(3, 3)
        dof = env.sim.model._model.jnt_dofadr[env.sim.model.joint_name2id(env.objects[name].joints[0])]
        v = np.array(data.qvel[dof:dof + 3])
        w = rot @ np.array(data.qvel[dof + 3:dof + 6])  # a free joint's angular velocity is in the body frame
        return pos, rot, v, w

    def _inside(self, name, points, pos, rot):
        half = 0.5 * np.asarray(self.env.objects[name].size)
        return np.all(np.abs((points - pos) @ rot) < half + 0.002, axis=1)

    def _set_grains_live(self, name, idx, live):
        ids = self.ids()
        model = self.env.sim.model._model
        geoms = ids["grain_geom"][name][idx]
        ct, ca = ids["grain_contact"] if live else (0, 0)
        model.geom_contype[geoms] = ct
        model.geom_conaffinity[geoms] = ca
        model.body_gravcomp[ids["grains"][name][idx]] = 0.0 if live else 1.0

    def _sleep_grains(self, name, pos, rot):
        ids = self.ids()
        data = self.env.sim.data
        points = np.array(data.body_xpos[ids["grains"][name]])
        idx = np.flatnonzero(self._inside(name, points, pos, rot))
        if not len(idx):
            return
        data.qvel[ids["grain_dof"][name][idx].ravel()] = 0.0
        self._set_grains_live(name, idx, False)
        self._sleep[name] = dict(idx=idx, local=(points[idx] - pos) @ rot, pos=pos, rot=rot)
        self.sleep_count += 1

    def _wake_grains(self, name, pos=None, rot=None, v=None, w=None):
        """Wake a container's sleeping grains, carried to where the container is now and
        given its velocity there."""
        rec = self._sleep.pop(name, None)
        self._still[name] = 0
        if rec is None:
            return
        ids = self.ids()
        data = self.env.sim.data
        idx = rec["idx"]
        if pos is not None:
            world = pos + rec["local"] @ rot.T
            data.qpos[ids["grain_adr"][name][idx]] = world
            vel = v + np.cross(w, world - pos)
            data.qvel[ids["grain_dof"][name][idx]] = vel
        self._set_grains_live(name, idx, True)

    def wake_all(self, keep_frozen=False):
        """Every grain live (reset, or before a simulator state is restored); with
        `keep_frozen`, grains frozen by mixing stay frozen."""
        for name in list(self._sleep):
            self._wake_grains(name)
        if not keep_frozen:
            self.frozen = {name: np.zeros(spec["count"], bool) for name, spec in GRAINS.items()}
        if self.env.sim is not None:
            for name in GRAINS:
                self._set_grains_live(name, np.flatnonzero(~self.frozen[name]), True)
                if self.frozen[name].any():
                    self._set_grains_live(name, np.flatnonzero(self.frozen[name]), False)
        self._still = {name: 0 for name in GRAINS}

    def freeze_grains(self, name, idx):
        """Grains parked by mixing: no contacts, no gravity, never woken, until the next reset."""
        idx = np.atleast_1d(idx)
        self.frozen[name][idx] = True
        rec = self._sleep.get(name)
        if rec is not None:  # a frozen grain is not one of the container's sleeping grains any more
            keep = ~np.isin(rec["idx"], idx)
            rec["idx"], rec["local"] = rec["idx"][keep], rec["local"][keep]
        self.env.sim.data.qvel[self.ids()["grain_dof"][name][idx].ravel()] = 0.0
        self._set_grains_live(name, idx, False)

    def update_sleep(self):
        ids = self.ids()
        data = self.env.sim.data
        woke = False
        awake = set(self.keep_awake())
        for name in GRAINS:
            if name in awake:
                self._still[name] = 0
                continue
            pos, rot, v, w = self._container(name)
            rec = self._sleep.get(name)
            if rec is not None:
                turn = np.arccos(np.clip(0.5 * (np.trace(rec["rot"].T @ rot) - 1.0), -1.0, 1.0))
                if np.linalg.norm(pos - rec["pos"]) > WAKE_MOVE or turn > WAKE_TURN:
                    self._wake_grains(name, pos, rot, v, w)
                    woke = True
                continue
            still = (np.linalg.norm(v) < SLEEP_SPEED and np.linalg.norm(w) < SLEEP_SPIN and rot[2, 2] > np.cos(SLEEP_TILT))
            if still:
                points = np.array(data.body_xpos[ids["grains"][name]])
                inside = self._inside(name, points, pos, rot)
                speed = np.linalg.norm(data.qvel[ids["grain_dof"][name][inside]], axis=-1) if inside.any() else np.zeros(1)
                still = bool(speed.max() < SLEEP_SPEED)
            self._still[name] = self._still[name] + 1 if still else 0
            if self._still[name] >= SLEEP_AFTER:
                self._sleep_grains(name, pos, rot)
        if woke:
            self.env.sim.forward()

    def sleep_state(self):
        """Which containers' grains sleep, and where they sleep (to save with a simulator state)."""
        return {"sleeping": {n: {k: np.array(v) for k, v in rec.items()} for n, rec in self._sleep.items()},
                "still": dict(self._still), "count": self.sleep_count,
                "frozen": {n: np.array(v) for n, v in self.frozen.items()}}

    def restore_sleep(self, state):
        """Put the sleep bookkeeping and the grains' contact flags back after a simulator state was restored."""
        self.frozen = {n: np.array(v, bool) for n, v in state.get("frozen", {}).items()} or {
            name: np.zeros(spec["count"], bool) for name, spec in GRAINS.items()}
        self.wake_all(keep_frozen=True)
        for name, rec in state["sleeping"].items():
            self._sleep[name] = {k: np.array(v) for k, v in rec.items()}
            self._set_grains_live(name, self._sleep[name]["idx"], False)
        self._still = dict(state["still"])
        self.sleep_count = int(state.get("count", 0))

    # ---------- reading ----------
    def grain_positions(self):
        data = self.env.sim.data
        return {name: np.array(data.body_xpos[ids]) for name, ids in self.ids()["grains"].items()}

    def half_poses(self, name):
        data = self.env.sim.data
        bid = self.ids()["b"][name]
        return self._pose(name), (np.array(data.body_xpos[bid]), np.array(data.body_xmat[bid]).reshape(3, 3))

    def piece_positions(self):
        """{name: world position} of every fruit piece and butter (half A for the cut ones) and blueberry."""
        data = self.env.sim.data
        ids = self.ids()
        out = {name: np.array(data.body_xpos[bid]) for name, bid in ids["a"].items()}
        out.update({name: np.array(data.body_xpos[bid]) for name, bid in ids["blue"].items()})
        return out

    def state(self):
        ids = self.ids()
        data = self.env.sim.data
        gaps = np.linalg.norm(data.body_xpos[ids["a_arr"]] - data.body_xpos[ids["b_arr"]], axis=1)
        return {"cut": dict(self.cut), "cut_step": dict(self.cut_step),
                "half_gap": {n: float(g) for n, g in zip(CUT_PIECES, gaps)}, "cut_rule": self.cut_rule}


if __name__ == "__main__":
    build_assets()
    print(f"wrote {sorted(p.name for p in ASSETS.iterdir())}")
