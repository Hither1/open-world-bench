"""Original timber, courtyard, and ruin architecture shared by both renderers."""
from functools import lru_cache

import numpy as np

from ..architecture import RADII, solid_parts
from .assets import _pack, STONE, BARK, METAL, CLOTH
from .meshes import MeshBatch


WOOD = (.22, .105, .055)
STONE_COLOR = np.array((.49, .48, .40))
GOLD = (.72, .48, .18)


def _box(batch, center, size, color, material=STONE):
    batch.current_material = material
    batch.box(center, size, color)


def _beam(batch, start, end, radius=.09, color=WOOD, material=BARK):
    batch.current_material = material
    batch.tube(start, end, radius, color, sides=6)


def _tile(batch, corners, color, material=STONE, thickness=.09):
    """Closed tile slab; top, underside and edges all survive glTF export."""
    top = np.asarray(corners)
    normal = np.cross(top[1]-top[0], top[2]-top[0])
    normal /= max(np.linalg.norm(normal), 1e-8)
    bottom = top-normal*thickness
    vertices = np.concatenate((top, bottom))
    faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
    for i in range(4):
        j = (i+1) % 4
        faces.extend(([i, j, j+4], [i, j+4, i+4]))
    batch.add(vertices[faces], color, material=material)


def _gable(batch, rng, width, depth, eave, rise, color):
    for side in (-1, 1):
        for row in range(7):
            t0, t1 = row/7, (row+1)/7
            for col in range(14):
                z0, z1 = -depth+2*depth*col/14, -depth+2*depth*(col+1)/14-.018
                def point(t, z):
                    return (side*width*t, eave+rise*(1-t), z)
                corners = [point(t0, z0), point(t0, z1), point(t1, z1), point(t1, z0)]
                _tile(batch, corners, np.clip(np.asarray(color)*rng.uniform(.88, 1.12), 0, 1))
        for z in (-depth, depth):
            _beam(batch, (0, eave+rise, z), (side*width, eave, z), .13)
        _beam(batch, (side*width, eave, -depth), (side*width, eave, depth), .13)
    _beam(batch, (0, eave+rise+.06, -depth-.1), (0, eave+rise+.06, depth+.1), .12,
          color=(.31, .29, .24), material=STONE)


def _hip_roof(batch, rng, width, eave, rise, color):
    # Four curved tiled slopes with raised corners and gold hip ribs.
    def point(side, t, u):
        edge = np.array((width*t, width*t*u))
        angle = side*np.pi/2
        x, z = edge @ np.array(((np.cos(angle), np.sin(angle)), (-np.sin(angle), np.cos(angle))))
        y = eave+rise*(1-t)**1.6+.38*t**6*abs(u)**3
        return (x, y, z)
    for side in range(4):
        for row in range(8):
            t0, t1 = .06+.94*row/8, .06+.94*(row+1)/8
            for col in range(10):
                u0, u1 = -1+2*col/10, -1+2*(col+1)/10-.008
                _tile(batch, [point(side, t0, u0), point(side, t0, u1),
                              point(side, t1, u1), point(side, t1, u0)],
                      np.asarray(color)*rng.uniform(.88, 1.12))
        for t0, t1 in zip(np.linspace(.06, 1, 10)[:-1], np.linspace(.06, 1, 10)[1:]):
            _beam(batch, point(side, t0, 1), point(side, t1, 1), .065, GOLD, METAL)
    batch.current_material = METAL
    batch.cone((0, eave+rise-.15, 0), .19, .65, GOLD, sides=8)


def _window(batch, x, y, z, width=.95, height=1.2):
    _box(batch, (x, y, z), (width, height, .07), (.09, .19, .20), METAL)
    for dx in (-width/2, 0, width/2):
        _box(batch, (x+dx, y, z-.07), (.07, height+.12, .12), WOOD, BARK)
    for dy in (-height/2, 0, height/2):
        _box(batch, (x, y+dy, z-.07), (width+.12, .07, .12), WOOD, BARK)
    for side in (-1, 1):
        _box(batch, (x+side*(width/2+.25), y, z), (.35, height, .12), (.26, .36, .31), BARK)
        for dy in (-.4, .35):
            _box(batch, (x+side*(width/2+.25), y+dy, z-.07), (.36, .055, .06), WOOD, BARK)


def _masonry(batch, rng, half_width, height, half_depth):
    # Individual shallow facing stones with staggered joints on all four walls.
    for side in range(4):
        angle = side*np.pi/2
        c, s = np.cos(angle), np.sin(angle)
        width, depth = (half_width, half_depth) if side % 2 == 0 else (half_depth, half_width)
        for row in range(int(height/.48)):
            for col in range(int(2*width/.8)+1):
                x = -width+.4+col*.8-(row % 2)*.4
                lo, hi = max(-width, x-.38), min(width, x+.38)
                if hi-lo < .06:
                    continue
                local = np.array(((lo+hi)/2, row*.48+.23, -depth-.025))
                center = (local[0]*c+local[2]*s, local[1], -local[0]*s+local[2]*c)
                batch.current_material = STONE
                batch.box(center, (hi-lo, .44, .075), np.asarray(STONE_COLOR)*rng.uniform(.83, 1.15), yaw=angle)


@lru_cache(maxsize=256)
def _template(kind, appearance, foundation_depth=0.0):
    rng = np.random.default_rng(appearance)
    batch = MeshBatch()
    plaster = np.asarray(((.83, .74, .55), (.77, .79, .68), (.88, .77, .62))[appearance % 3])
    roof = np.asarray(((.18, .30, .34), (.40, .19, .12), (.24, .31, .22))[appearance % 3])
    wood = np.asarray(WOOD)*(.85+.1*(appearance % 4))
    palette = dict(plaster=(plaster, STONE), stone=(STONE_COLOR, STONE), wood=(wood, BARK))
    for center, size, material in solid_parts(kind, foundation_depth):
        color, tag = palette[material]
        _box(batch, center, size, color, tag)
    if kind == "timber_house":
        _box(batch, (0, -.35-foundation_depth/2, 0), (6.12, 1.3+foundation_depth, 5.12), STONE_COLOR)
        for x in (-2.92, 0, 2.92):
            for z in (-2.53, 2.53):
                _box(batch, (x, 2, z), (.18, 4, .18), wood, BARK)
        for y in (.4, 2.65, 3.92):
            for z in (-2.54, 2.54):
                _box(batch, (0, y, z), (6.15, .17, .16), wood, BARK)
            for x in (-3.03, 3.03):
                _box(batch, (x, y, 0), (.16, .17, 5.1), wood, BARK)
        for z in (-2.56, 2.56):
            for side in (-1, 1):
                _beam(batch, (side*.15, 2.7, z), (side*2.85, 3.85, z), .085, wood)
            batch.add(np.array([[[-3, 4, z], [3, 4, z], [0, 6.1, z]]]), plaster, material=STONE)
            for side in (-1, 1):
                _beam(batch, (0, 6.1, z), (side*3, 4, z), .12, wood)
        _box(batch, (0, 1.1, -2.57), (1.25, 2.2, .14), wood, BARK)
        for x in np.linspace(-.5, .5, 6):
            _box(batch, (x, 1.1, -2.66), (.12, 2.1, .05), wood*1.2, BARK)
        _box(batch, (.4, 1.1, -2.72), (.1, .12, .07), GOLD, METAL)
        for x in (-1.9, 1.9):
            _window(batch, x, 1.7, -2.58)
        _gable(batch, rng, 3.6, 3.05, 3.9, 2.3, roof)
        _box(batch, (1.8, 5.3, 1.2), (.75, 2.5, .8), STONE_COLOR)
        _box(batch, (1.8, 6.6, 1.2), (.95, .2, 1.0), STONE_COLOR*.8)
    elif kind == "windmill":
        _masonry(batch, rng, 2.3, 3.1, 2.3)
        _box(batch, (0, 5.1, 0), (4.68, 3.9, 4.68), plaster)
        for x in (-2.36, 2.36):
            for z in (-2.36, 2.36):
                _box(batch, (x, 5.1, z), (.18, 4, .18), wood, BARK)
        _gable(batch, rng, 2.95, 2.8, 7.05, 1.9, roof)
        _window(batch, 0, 1.7, -2.37, 1.0, 1.4)
        hub = np.array((0, 6.25, -2.95))
        batch.current_material = METAL
        batch.ellipsoid(hub, (.32, .32, .25), GOLD)
        for angle in np.arange(4)*np.pi/2+.32:
            direction = np.array((np.cos(angle), np.sin(angle), 0))
            across = np.array((-np.sin(angle), np.cos(angle), 0))
            _beam(batch, hub, hub+direction*4.6, .11, wood)
            for length in np.linspace(1.3, 4.5, 8):
                _beam(batch, hub+direction*length-across*.1,
                      hub+direction*length+across*.9, .035, wood)
            _tile(batch, [hub+direction*1.3, hub+direction*4.5,
                          hub+direction*4.5+across*.85, hub+direction*1.3+across*.65],
                  (.84, .79, .62), CLOTH, thickness=.025)
            _beam(batch, hub+direction*1.3+across*.9, hub+direction*4.5+across*.9, .055, wood)
    elif kind == "pavilion":
        for x in (-2.6, 2.6):
            for z in (-2.6, 2.6):
                _box(batch, (x, -.35-foundation_depth/2, z), (.62, 1.25+foundation_depth, .62), STONE_COLOR)
                for dx, dz in ((-np.sign(x)*.8, 0), (0, -np.sign(z)*.8)):
                    _beam(batch, (x, 2.65, z), (x+dx, 3.65, z+dz), .12, wood)
                _box(batch, (x, 3.55, z), (.8, .18, .8), wood, BARK)
        _hip_roof(batch, rng, 3.5, 3.85, 2.0, (.12, .33, .30))
        for x in (-2, 2):
            _beam(batch, (x, 3.5, -2.3), (x, 2.9, -2.3), .02, GOLD, METAL)
            _box(batch, (x, 2.75, -2.3), (.28, .4, .28), (.78, .37, .15), CLOTH)
    elif kind == "market_stall":
        for stripe in range(12):
            x0, x1 = -2.2+4.4*stripe/12, -2.2+4.4*(stripe+1)/12
            color = (.72, .28, .15) if stripe % 2 else (.88, .80, .60)
            for row in range(6):
                z0, z1 = -1.9+3.8*row/6, -1.9+3.8*(row+1)/6
                def p(x, z):
                    return (x, 3.25-.17*abs(z)-.12*(1-(x/2.2)**2), z)
                _tile(batch, [p(x0, z0), p(x1, z0), p(x1, z1), p(x0, z1)], color, CLOTH, .025)
            _tile(batch, [(x0, 2.92, -1.9), (x1, 2.92, -1.9),
                          (x1, 2.65, -1.9), (x0, 2.65, -1.9)], color, CLOTH, .025)
        for x in (-1.2, -.4, .4, 1.2):
            _box(batch, (x, 1.15, 1), (.65, .25, .55), wood*1.3, BARK)
            batch.current_material = STONE
            batch.cone((x, 1.28, 1), .16, .35, (.65, .30, .15), sides=10, taper=.65)
        for x in np.linspace(-1.6, 1.6, 12):
            _box(batch, (x, .5, .68), (.22, 1.0, .06), wood*1.15, BARK)
    elif kind == "ruin_gate":
        for x in (-3.1, 3.1):
            for y in np.arange(.2, 4, .5):
                _box(batch, (x, y, -.93), (1.4, .44, .09), np.asarray(STONE_COLOR)*rng.uniform(.85, 1.1))
            _box(batch, (x, .05, 0), (1.85, .35, 2.1), STONE_COLOR)
            _box(batch, (x, 3.8, 0), (1.85, .32, 2.15), STONE_COLOR)
        for i in range(13):
            a0, a1 = i*np.pi/13+.012, (i+1)*np.pi/13-.012
            corners = [(r*np.cos(a), 4.6+r*np.sin(a), -.92)
                       for r, a in ((1.1, a0), (1.1, a1), (1.8, a1), (1.8, a0))]
            # Decorative sun arch above the solid lintel; the passage stays open.
            _tile(batch, corners, np.asarray(STONE_COLOR)*rng.uniform(.85, 1.1), thickness=.16)
        _box(batch, (0, 4.35, -1.01), (.65, .45, .15), (.18, .40, .41), METAL)
        for x in (-3.1, 3.1):
            _box(batch, (x, 2.7, -.99), (.2, .7, .09), (.25, .34, .24))
    elif kind == "watchtower":
        _masonry(batch, rng, 2.25, 5.4, 2.25)
        for y in (.4, 4.95):
            _box(batch, (0, y, 0), (4.85, .25, 4.85), STONE_COLOR*.9)
        for x in (-1.9, 0, 1.9):
            for z in (-2.15, 2.15):
                h = rng.uniform(.65, 1.05)
                _box(batch, (x, 5.4+h/2, z), (.72, h, .65), STONE_COLOR)
        for x in (-2.15, 2.15):
            _box(batch, (x, 5.85, 0), (.65, .9, .72), STONE_COLOR)
        _window(batch, 0, 3.8, -2.32, .45, 1.3)
        _box(batch, (0, 1.15, -2.32), (1.3, 2.3, .14), wood, BARK)
        for x in (-.45, 0, .45):
            _box(batch, (x, 1.15, -2.42), (.05, 2.3, .06), (.20, .23, .24), METAL)
    return _pack(batch)


def _presentation_window(batch, x, y, z, yaw=0.0, width=.95, height=1.22, glow=0.85, flowers=True, rng=None, snowy=False):
    """Multi-pane Mondstadt window with warm glowing glass, shutters, and flower box."""
    c, s = np.cos(yaw), np.sin(yaw)
    def at(lx, ly, lz):
        return (x + lx * c + lz * s, y + ly, z - lx * s + lz * c)
    def box(lx, ly, lz, size, color, material=STONE, emissive=0.0):
        batch.current_material = material
        batch.box(at(lx, ly, lz), size, color, yaw=yaw, emissive=emissive)
    # Recessed warm amber window glass.
    box(0, 0, -.03, (width, height, .06), (1.0, .82, .46) if glow > 0 else (.12, .24, .30), METAL, emissive=glow)
    # Timber frame & diamond/cross mullions.
    for dx in (-width / 2, 0, width / 2):
        box(dx, 0, -.08, (.08, height + .14, .11), WOOD, BARK)
    for dy in (-height / 2, 0, height / 2):
        box(0, dy, -.08, (width + .16, .08, .11), WOOD, BARK)
    # Stone sill & lintel.
    box(0, -height / 2 - .07, -.11, (width + .30, .11, .18), (.74, .71, .64), STONE)
    box(0, height / 2 + .09, -.10, (width + .28, .13, .16), (.72, .69, .62), STONE)
    # Painted wooden shutters.
    shutter = (.24, .42, .44) if not snowy else (.32, .40, .48)
    for side in (-1, 1):
        box(side * (width / 2 + .24), 0, -.06, (.36, height, .09), shutter, BARK)
        for dy in (-.36, .34):
            box(side * (width / 2 + .24), dy, -.11, (.38, .055, .05), WOOD, BARK)
    # Window flower box (or snow drift on sill in Frostfall).
    if snowy:
        box(0, -height / 2 - .01, -.16, (width + .18, .09, .14), (.93, .96, 1.0), STONE)
    elif flowers and rng is not None:
        box(0, -height / 2 - .18, -.20, (width * .92, .18, .20), (.38, .24, .14), BARK)
        bloom = ((.94, .30, .28), (.98, .82, .26), (.48, .72, .96))[int(rng.integers(3))]
        for dx in np.linspace(-width * .34, width * .34, 4):
            batch.current_material = 3  # FOLIAGE
            batch.ellipsoid(at(dx, -height / 2 - .06, -.21), (.13, .10, .12), (.26, .54, .22), yaw=yaw, sides=7, rings=4)
            batch.ellipsoid(at(dx + rng.uniform(-.04, .04), -height / 2 - .01, -.22), (.07, .06, .07), bloom, yaw=yaw, sides=6, rings=3)


def _hanging_lantern(batch, pos, chain_len=.55, color=(1.0, .78, .36)):
    """Warm glowing lantern suspended on a bronze chain."""
    px, py, pz = pos
    _beam(batch, (px, py, pz), (px, py - chain_len, pz), .018, GOLD, METAL)
    y = py - chain_len
    batch.current_material = METAL
    batch.cone((px, y - .04, pz), .22, .12, (.20, .18, .17), sides=6, taper=.3)
    batch.cone((px, y - .38, pz), .16, .34, color, sides=6, taper=1.08, emissive=2.6)
    batch.cone((px, y - .46, pz), .11, .08, (.20, .18, .17), sides=6, taper=1.4)


def _hip_roof_genshin(batch, rng, width, eave, rise, color, snowy=False):
    """Gracefully sweeping double-curved Genshin pavilion roof with upturned eaves & gold finial."""
    def point(side, t, u):
        edge = np.array((width * t, width * t * u))
        angle = side * np.pi / 2
        x, z = edge @ np.array(((np.cos(angle), np.sin(angle)), (-np.sin(angle), np.cos(angle))))
        y = eave + rise * (1 - t) ** 1.65 + .58 * t ** 5 * abs(u) ** 2.6
        return (x, y, z)
    for side in range(4):
        for row in range(9):
            t0, t1 = .05 + .95 * row / 9, .05 + .95 * (row + 1) / 9
            for col in range(12):
                u0, u1 = -1 + 2 * col / 12, -1 + 2 * (col + 1) / 12 - .008
                tile_col = np.asarray((.92, .96, 1.0) if (snowy and row < 7) else color) * rng.uniform(.90, 1.10)
                _tile(batch, [point(side, t0, u0), point(side, t0, u1),
                              point(side, t1, u1), point(side, t1, u0)], np.clip(tile_col, 0, 1))
        # Sweeping golden hip ribs + upturned corner ornaments.
        ts = np.linspace(.05, 1.0, 12)
        for t0, t1 in zip(ts[:-1], ts[1:]):
            _beam(batch, point(side, t0, 1), point(side, t1, 1), .075, GOLD, METAL)
        tip = point(side, 1.0, 1.0)
        batch.current_material = METAL
        batch.cone(tip, .09, .34, GOLD, sides=6, taper=.1)
    # Sculpted gilded lotus finial at the apex.
    batch.current_material = METAL
    batch.cone((0, eave + rise - .12, 0), .34, .22, GOLD, sides=8, taper=.65)
    batch.ellipsoid((0, eave + rise + .22, 0), (.20, .26, .20), GOLD, sides=10, rings=6)
    batch.cone((0, eave + rise + .42, 0), .12, .48, GOLD, sides=8, taper=.05)


@lru_cache(maxsize=256)
def _presentation_template(kind, appearance, foundation_depth=0.0, snowy=False):
    """High-fidelity Genshin-inspired presentation architecture inside the same collision bounds."""
    rng = np.random.default_rng(appearance + (777 if snowy else 0))
    batch = MeshBatch()
    plaster_pal = ((.94, .89, .78), (.90, .91, .84), (.96, .87, .76))
    roof_pal = ((.62, .23, .16), (.20, .37, .48), (.18, .44, .36))
    plaster = np.asarray(plaster_pal[appearance % 3])
    roof = np.asarray(roof_pal[appearance % 3])
    wood = np.asarray((.30, .17, .10)) * (.88 + .08 * (appearance % 4))
    stone = np.asarray((.52, .56, .63) if snowy else (.70, .67, .60))
    dark_stone = stone * .76
    snow = np.asarray((.93, .96, 1.0))

    if kind == "timber_house":
        # Dressed stone plinth, foundation skirt, and corner quoins.
        _box(batch, (0, -.32 - foundation_depth / 2, 0), (6.24, 1.4 + foundation_depth, 5.24), stone)
        _box(batch, (0, 2.25, 0), (5.96, 3.65, 4.96), plaster, STONE)
        for sx in (-1, 1):
            for sz in (-1, 1):
                for row in range(4):
                    w = .65 if row % 2 == 0 else .42
                    d = .42 if row % 2 == 0 else .65
                    _box(batch, (sx * (3.02 - w / 2), .48 + row * .36, sz * (2.52 - d / 2)),
                         (w, .32, d), np.clip(stone * rng.uniform(.90, 1.08), 0, 1))
        # Rich Mondstadt half-timber frame: posts, crossbars, diagonal braces.
        for x in (-2.96, 0, 2.96):
            for z in (-2.52, 2.52):
                _box(batch, (x, 2.15, z), (.20, 3.85, .20), wood, BARK)
        for z in (-2.52, 0, 2.52):
            for x in (-2.96, 2.96):
                _box(batch, (x, 2.15, z), (.20, 3.85, .20), wood, BARK)
        for y in (.48, 2.55, 3.96):
            for z in (-2.54, 2.54):
                _box(batch, (0, y, z), (6.22, .19, .18), wood, BARK)
            for x in (-3.04, 3.04):
                _box(batch, (x, y, 0), (.18, .19, 5.18), wood, BARK)
        for z in (-2.56, 2.56):
            for side in (-1, 1):
                _beam(batch, (side * .15, 2.62, z), (side * 2.86, 3.88, z), .09, wood)
                _beam(batch, (side * 2.86, .55, z), (side * 2.15, 1.35, z), .075, wood)
            # Gable infill triangles + timber rafters.
            batch.add(np.array([[[-3.0, 4.0, z], [3.0, 4.0, z], [0, 6.25, z]]]), plaster, material=STONE)
            for side in (-1, 1):
                _beam(batch, (0, 6.25, z), (side * 3.05, 4.0, z), .13, wood)
                _beam(batch, (side * 1.45, 4.0, z), (side * 1.45, 5.15, z), .09, wood)
            _beam(batch, (-1.65, 5.05, z), (1.65, 5.05, z), .09, wood)
        # Side wall X-braces so side elevations read like Mondstadt cottages.
        for x in (-3.06, 3.06):
            for side in (-1, 1):
                _beam(batch, (x, 2.62, side * .12), (x, 3.88, side * 2.40), .085, wood)
        # Front oak doorway with stone threshold steps, porch hood, and warm lantern.
        _box(batch, (0, .14, -2.86), (1.75, .28, .66), stone)
        _box(batch, (0, 1.22, -2.56), (1.30, 2.25, .14), wood * .85, BARK)
        for x in np.linspace(-.52, .52, 6):
            _box(batch, (x, 1.22, -2.65), (.13, 2.12, .05), wood * 1.15, BARK)
        _box(batch, (.44, 1.22, -2.72), (.10, .14, .08), GOLD, METAL)
        # Porch overhang & knee braces.
        _tile(batch, [(-1.05, 2.75, -2.50), (1.05, 2.75, -2.50),
                      (1.05, 2.38, -3.28), (-1.05, 2.38, -3.28)], snow if snowy else roof, STONE, .10)
        for side in (-1, 1):
            _beam(batch, (side * .92, 1.85, -2.56), (side * .92, 2.42, -3.12), .075, wood)
        _hanging_lantern(batch, (.92, 2.40, -3.08), chain_len=.32)
        # Warm glowing Mondstadt windows on front, both sides, back, and front attic gable!
        for x in (-1.88, 1.88):
            _presentation_window(batch, x, 1.68, -2.58, 0.0, .92, 1.15, glow=.95, flowers=True, rng=rng, snowy=snowy)
        _presentation_window(batch, 0.0, 4.78, -2.58, 0.0, .74, .82, glow=.85, flowers=False, rng=rng, snowy=snowy)
        for x, yaw in ((-3.06, -np.pi / 2), (3.06, np.pi / 2)):
            _presentation_window(batch, x, 1.68, 0.0, yaw, .92, 1.15, glow=.85, flowers=True, rng=rng, snowy=snowy)
        _presentation_window(batch, 0.0, 1.68, 2.58, np.pi, .95, 1.15, glow=.75, flowers=True, rng=rng, snowy=snowy)
        # Steep overhanging gable roof + chimney with clay pots.
        _gable(batch, rng, 3.72, 3.18, 3.92, 2.42, snow if snowy else roof)
        _box(batch, (1.82, 5.45, 1.18), (.84, 2.65, .86), stone)
        _box(batch, (1.82, 6.82, 1.18), (1.06, .22, 1.08), dark_stone)
        if snowy:
            _box(batch, (1.82, 6.98, 1.18), (1.00, .14, 1.02), snow)
        else:
            for dx in (-.20, .20):
                batch.current_material = STONE
                batch.cone((1.82 + dx, 6.92, 1.18), .14, .38, (.64, .34, .22), sides=8, taper=.78)
    elif kind == "windmill":
        # Iconic Mondstadt cylindrical/octagonal stone windmill with wooden gallery & conical turret roof.
        base_h = 4.2
        batch.current_material = STONE
        if foundation_depth > 0:
            batch.cone((0, -foundation_depth - .25, 0), 2.95, foundation_depth + .5, dark_stone, sides=12, taper=.96)
        batch.cone((0, -.15, 0), 2.82, base_h + .15, stone, sides=12, taper=.86)
        # Stone courses & decorative rings around the lower tower.
        for y in (.35, 1.65, 2.95, 4.10):
            r = 2.82 * (1 - .14 * y / base_h) + .08
            batch.cone((0, y, 0), r, .18, dark_stone, sides=12, taper=.98)
        # Upper plaster & timber drum.
        batch.cone((0, base_h, 0), 2.46, 3.25, plaster, sides=12, taper=.94)
        for a in np.arange(8) * np.pi / 4:
            p0 = (np.cos(a) * 2.48, base_h, np.sin(a) * 2.48)
            p1 = (np.cos(a) * 2.34, base_h + 3.25, np.sin(a) * 2.34)
            _beam(batch, p0, p1, .11, wood)
        # Wrapping timber gallery balcony at y = 4.25 m.
        batch.current_material = BARK
        batch.cone((0, base_h - .08, 0), 3.02, .18, wood * 1.1, sides=12, taper=1.0)
        for a in np.arange(12) * np.pi / 6:
            pa = (np.cos(a) * 2.92, base_h + .10, np.sin(a) * 2.92)
            pb = (np.cos(a) * 2.92, base_h + .95, np.sin(a) * 2.92)
            _beam(batch, pa, pb, .055, wood)
            _beam(batch, (np.cos(a) * 2.42, base_h - .68, np.sin(a) * 2.42), pa, .07, wood)
            na = a + np.pi / 6
            _beam(batch, pb, (np.cos(na) * 2.92, base_h + .95, np.sin(na) * 2.92), .055, wood)
        # Steep conical Mondstadt shingled roof + gilded spire finial.
        roof_col = snow if snowy else roof
        for tier in range(5):
            t0, t1 = tier / 5, (tier + 1) / 5
            r0 = 2.98 * (1 - .82 * t0)
            h = 3.15 / 5
            batch.current_material = STONE
            batch.cone((0, 7.35 + t0 * 3.15, 0), r0, h + .08,
                       np.clip(roof_col * rng.uniform(.90, 1.08), 0, 1), sides=12, taper=(1 - .82 * t1) / max(1 - .82 * t0, .1))
        batch.current_material = METAL
        batch.cone((0, 10.45, 0), .24, .95, GOLD, sides=8, taper=.05)
        batch.ellipsoid((0, 10.65, 0), (.18, .18, .18), GOLD, sides=8, rings=5)
        # Front oak door + warm glowing windows around the tower.
        _box(batch, (0, 1.15, -2.72), (1.28, 2.25, .24), wood * .85, BARK)
        _presentation_window(batch, 0, 5.75, 2.42, np.pi, .82, 1.05, glow=.95, flowers=False, rng=rng, snowy=snowy)
        _presentation_window(batch, 2.42, 5.75, 0, np.pi / 2, .82, 1.05, glow=.90, flowers=False, rng=rng, snowy=snowy)
        _presentation_window(batch, -2.42, 5.75, 0, -np.pi / 2, .82, 1.05, glow=.90, flowers=False, rng=rng, snowy=snowy)
        # Iconic Genshin 4-sail windmill rotor with gilded hub and gold-trimmed canvas sails.
        hub = np.array((0, 6.25, -2.98))
        _beam(batch, (0, 6.25, -2.15), hub, .20, wood)
        batch.current_material = METAL
        batch.ellipsoid(hub, (.38, .38, .30), GOLD, sides=12, rings=6)
        for angle in np.arange(4) * np.pi / 2 + .34:
            direction = np.array((np.cos(angle), np.sin(angle), 0))
            across = np.array((-np.sin(angle), np.cos(angle), 0))
            _beam(batch, hub, hub + direction * 4.85, .11, wood)
            for length in np.linspace(1.15, 4.75, 9):
                _beam(batch, hub + direction * length - across * .12,
                      hub + direction * length + across * 1.05, .036, wood)
            _tile(batch, [hub + direction * 1.15, hub + direction * 4.72,
                          hub + direction * 4.72 + across * .98, hub + direction * 1.15 + across * .72],
                  (.95, .91, .78), CLOTH, thickness=.028)
            # Decorative crimson/gold trim stripe along the outer sail edge.
            _tile(batch, [hub + direction * 1.15 + across * .72, hub + direction * 4.72 + across * .98,
                          hub + direction * 4.72 + across * 1.06, hub + direction * 1.15 + across * .80],
                  (.74, .24, .18) if not snowy else (.26, .62, .78), CLOTH, thickness=.03)
            _beam(batch, hub + direction * 1.15 + across * 1.05, hub + direction * 4.75 + across * 1.05, .055, wood)
    elif kind == "pavilion":
        # Liyue / Inazuma sacred shrine pavilion: vermilion columns, dougong brackets,
        # sweeping double-curved jade-tiled roof, gold finials, and 4 glowing paper lanterns.
        lacquer = (.68, .18, .13) if appearance % 2 == 0 else (.36, .15, .09)
        jade_roof = (.11, .43, .42) if appearance % 2 == 0 else (.18, .35, .44)
        for x in (-2.6, 2.6):
            for z in (-2.6, 2.6):
                # Stepped stone plinth at each corner (central passage remains completely open).
                _box(batch, (x, -.35 - foundation_depth / 2, z), (.82, 1.25 + foundation_depth, .82), stone)
                batch.current_material = STONE
                batch.cone((x, .24, z), .36, .26, dark_stone, sides=8, taper=.76)
                # Lacquered round pillar with gold base and top collars.
                _beam(batch, (x, .48, z), (x, 3.68, z), .20, lacquer, BARK)
                batch.current_material = METAL
                batch.cone((x, .50, z), .23, .10, GOLD, sides=10, taper=1.0)
                batch.cone((x, 3.45, z), .23, .12, GOLD, sides=10, taper=1.0)
                # Ornate corner brackets (dougong) supporting the wide eaves.
                for dx, dz in ((-np.sign(x) * .92, 0), (0, -np.sign(z) * .92)):
                    _beam(batch, (x, 2.68, z), (x + dx, 3.68, z + dz), .11, lacquer, BARK)
                _box(batch, (x, 3.66, z), (.95, .20, .95), lacquer, BARK)
                _box(batch, (x, 3.82, z), (1.18, .16, 1.18), GOLD, METAL)
        # Upper perimeter tie beams & decorative carved frieze.
        for s in (-2.6, 2.6):
            _box(batch, (0, 3.62, s), (5.5, .28, .28), lacquer, BARK)
            _box(batch, (s, 3.62, 0), (.28, .28, 5.5), lacquer, BARK)
            _box(batch, (0, 3.30, s), (4.6, .14, .12), GOLD, METAL)
            _box(batch, (s, 3.30, 0), (.12, .14, 4.6), GOLD, METAL)
        # Lower eave skirt + sweeping upper Genshin pagoda hip roof.
        _hip_roof_genshin(batch, rng, 3.95, 3.88, 2.35, jade_roof, snowy=snowy)
        # Four warm glowing red-and-gold shrine lanterns hanging under the eaves.
        for x in (-2.05, 2.05):
            for z in (-2.38, 2.38):
                _hanging_lantern(batch, (x, 3.55, z), chain_len=.48, color=(1.0, .64, .22))
    elif kind == "market_stall":
        # Vibrant Mondstadt festival stall with scalloped striped awning, produce crates,
        # sunsettia/apple fruit piles, ceramic amphorae, bunting, and warm lantern.
        for center, size, mat in solid_parts(kind, foundation_depth):
            _box(batch, center, size, wood * 1.05 if mat == "wood" else stone, BARK if mat == "wood" else STONE)
        stripe_a = (.78, .22, .16) if appearance % 2 == 0 else (.18, .44, .68)
        stripe_b = (.96, .91, .76)
        for stripe in range(12):
            x0, x1 = -2.35 + 4.7 * stripe / 12, -2.35 + 4.7 * (stripe + 1) / 12
            color = stripe_a if stripe % 2 else stripe_b
            for row in range(6):
                z0, z1 = -2.05 + 4.1 * row / 6, -2.05 + 4.1 * (row + 1) / 6
                def p(x, z):
                    return (x, 3.32 - .18 * abs(z) - .10 * (1 - (x / 2.35) ** 2), z)
                _tile(batch, [p(x0, z0), p(x1, z0), p(x1, z1), p(x0, z1)], color, CLOTH, .028)
            # Scalloped valance flaps along front and back eaves.
            for ze in (-2.05, 2.05):
                _tile(batch, [(x0, 2.95, ze), (x1, 2.95, ze), (x1, 2.62, ze), (x0, 2.62, ze)], color, CLOTH, .025)
        # Planked front counter + stocked crates, bright fruit piles, and glazed ceramic jars.
        for x in np.linspace(-1.62, 1.62, 12):
            _box(batch, (x, .52, .68), (.24, 1.02, .07), wood * 1.18, BARK)
        fruits = ((.90, .20, .14), (.96, .66, .16), (.42, .74, .24), (.88, .46, .16))
        for idx, x in enumerate((-1.25, -.42, .42, 1.25)):
            _box(batch, (x, 1.14, 1.0), (.68, .24, .56), wood * 1.35, BARK)
            if idx % 2 == 0:
                for fx in (-.16, 0, .16):
                    for fz in (-.10, .10):
                        batch.current_material = STONE
                        batch.ellipsoid((x + fx, 1.32, 1.0 + fz), (.09, .085, .09), fruits[idx], sides=8, rings=5)
            else:
                batch.current_material = STONE
                batch.cone((x - .12, 1.25, 1.0), .17, .38, (.68, .32, .18), sides=10, taper=.62)
                batch.cone((x + .16, 1.25, 1.04), .14, .32, (.24, .52, .56), sides=10, taper=.70)
        _hanging_lantern(batch, (0.0, 2.92, -.75), chain_len=.35)
    elif kind == "ruin_gate":
        # Monumental ancient Genshin ruin archway with fluted piers, deep 3D stone voussoir arch,
        # weathered pediment cornice, and glowing ancient cyan/gold runic accents.
        rune_col = (.28, .86, .98) if snowy else (.24, .76, .74)
        for center, size, _ in solid_parts(kind, foundation_depth):
            _box(batch, center, size, stone)
        for x in (-3.1, 3.1):
            # Stepped monumental plinth & capital.
            _box(batch, (x, .14, 0), (2.05, .44, 2.28), dark_stone)
            _box(batch, (x, .48, 0), (1.82, .26, 2.04), stone)
            _box(batch, (x, 3.78, 0), (2.05, .36, 2.28), dark_stone)
            # Engaged fluted columns on front & back of each pier.
            for dz in (-.92, .92):
                batch.current_material = STONE
                batch.tube((x, .60, dz), (x, 3.62, dz), .36, np.clip(stone * 1.06, 0, 1), end_radius=.32, sides=10)
            # Recessed glowing ancient rune channels on front & back faces.
            for dz in (-1.04, 1.04):
                _box(batch, (x, 2.25, dz), (.18, 1.75, .08), rune_col, METAL)
                batch.emissive[-1][:] = .85
        # True 3D deep stone voussoir arch (full 1.65 m depth!) crowning the lintel.
        _box(batch, (0, 4.78, 0), (8.25, .32, 2.24), dark_stone)
        for i in range(13):
            a = (i + .5) * np.pi / 13
            vx, vy = 2.05 * np.cos(a), 4.82 + 1.85 * np.sin(a)
            batch.current_material = STONE
            batch.box((vx, vy, 0), (.56, .66, 1.72), np.clip(stone * rng.uniform(.88, 1.10), 0, 1), yaw=0.0)
        # Glowing ancient keystone emblem on both faces.
        for dz in (-1.02, 1.02):
            _box(batch, (0, 4.35, dz), (.76, .54, .18), GOLD, METAL)
            _box(batch, (0, 4.35, dz * 1.06), (.42, .32, .12), rune_col, METAL)
            batch.emissive[-1][:] = 1.2
        if snowy:
            _box(batch, (0, 5.00, 0), (8.05, .18, 2.05), snow)
    elif kind == "watchtower":
        # In Frostfall snow: ancient Sal Vindagnyr ruin tower with glowing runic bands & snowdrifts.
        # Elsewhere: Mondstadt Knights stone spire with buttresses, warm windows, and crimson banner.
        for center, size, _ in solid_parts(kind, foundation_depth):
            _box(batch, center, size, stone)
        _masonry(batch, rng, 2.28, 5.45, 2.28)
        # Corner stone buttresses & string courses.
        for sx in (-2.18, 2.18):
            for sz in (-2.18, 2.18):
                _box(batch, (sx, 2.65, sz), (.66, 5.4, .66), dark_stone)
        for y in (.42, 3.10, 5.05):
            _box(batch, (0, y, 0), (5.05, .28, 5.05), dark_stone)
        # Parapet battlements + corner turrets/merlons.
        for x in (-2.0, 0, 2.0):
            for z in (-2.28, 2.28):
                h = rng.uniform(.72, 1.08)
                _box(batch, (x, 5.42 + h / 2, z), (.76, h, .68), stone)
        for x in (-2.28, 2.28):
            _box(batch, (x, 5.90, 0), (.68, .92, .76), stone)
        if snowy:
            # Dragonspine runic frieze, snowdrifts on parapet, and icy top brazier crystal.
            _box(batch, (0, 3.55, 0), (4.86, .18, 4.86), (.30, .86, .98), METAL)
            batch.emissive[-1][:] = .85
            _box(batch, (0, 5.52, 0), (4.35, .18, 4.35), snow)
            batch.current_material = METAL
            batch.cone((0, 5.65, 0), .42, 1.45, (.36, .84, .98), sides=6, taper=.12, emissive=.95)
        else:
            # Mondstadt steep conical slate turret cap + waving crimson-gold pennant banner.
            batch.current_material = STONE
            batch.cone((0, 5.55, 0), 2.55, 2.65, (.22, .36, .48), sides=8, taper=.08)
            batch.current_material = METAL
            _beam(batch, (0, 8.10, 0), (0, 9.65, 0), .055, GOLD, METAL)
            _tile(batch, [(0, 9.55, 0), (1.35, 9.32, .12), (1.20, 8.75, .18), (0, 8.88, 0)],
                  (.78, .20, .18), CLOTH, .025)
            # Warm glowing arched tower windows on all four sides.
            for wx, wz, yaw in ((0, -2.35, 0.0), (0, 2.35, np.pi), (-2.35, 0, -np.pi / 2), (2.35, 0, np.pi / 2)):
                _presentation_window(batch, wx, 3.85, wz, yaw, .58, 1.32, glow=.95, flowers=False, rng=rng, snowy=False)
        # Iron-studded arched oak doorway.
        _box(batch, (0, 1.18, -2.36), (1.36, 2.32, .16), wood, BARK)
        for x in (-.46, 0, .46):
            _box(batch, (x, 1.18, -2.46), (.06, 2.30, .06), (.20, .22, .24), METAL)
    else:
        return _template(kind, appearance, foundation_depth)
    return _pack(batch)


def add_architecture(batch, architecture, eye, max_distance):
    if architecture is None:
        return
    fine = bool(getattr(batch, "presentation_detail", False))
    for index, building in enumerate(architecture.buildings):
        if np.linalg.norm((np.asarray(building.pos)-eye)[[0, 2]]) > max_distance+RADII[building.kind]:
            continue
        if fine:
            snowy = float(building.pos[1]) >= 44.0
            vertices, colors, normals, materials, emission = _presentation_template(
                building.kind, building.appearance, building.foundation_depth, snowy)
        else:
            vertices, colors, normals, materials, emission = _template(
                building.kind, building.appearance, building.foundation_depth)
        rotation = building.rotation
        batch.add(vertices @ rotation.T+building.pos, colors, 20000+index,
                  vertex_normals=normals @ rotation.T, material=materials)
        batch.emissive[-1] = emission.copy()
