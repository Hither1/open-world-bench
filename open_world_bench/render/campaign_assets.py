"""Original campaign fixtures, shared by observations and Cycles export."""
from functools import lru_cache
import numpy as np
from .meshes import MeshBatch
from .assets import _pack, _rock, appearance_seed, ring, STONE, METAL, BARK


def _tilted_crystal(batch, base, direction, radius, length, color, *, sides=6, emissive=0.0):
    """Faceted crystal prism growing along an arbitrary tilted direction with a pointed tip."""
    a = np.asarray(base, float)
    d = np.asarray(direction, float)
    d /= max(float(np.linalg.norm(d)), 1e-8)
    shaft = a + d * (length * .76)
    tip = a + d * length
    batch.tube(a, shaft, radius, color, end_radius=radius * .72, sides=sides)
    if emissive > 0:
        batch.emissive[-1][:] = emissive
    batch.tube(shaft, tip, radius * .72, np.clip(np.asarray(color) * 1.12, 0, 1), end_radius=radius * .06, sides=sides)
    if emissive > 0:
        batch.emissive[-1][:] = emissive * 1.2


@lru_cache(maxsize=256)
def _fixture(role, seed, used, version, detail=0):
    b = MeshBatch(); rng = np.random.default_rng(seed)
    b.current_material = STONE
    stone = (.56,.55,.50) if detail else (.46,.45,.40)
    dark_stone = (.36,.38,.44)
    gold = (.86,.66,.26)
    if detail:
        if role in ('ice','quartz'):
            is_ice = role == 'ice'
            rock_col = (.32,.37,.45) if is_ice else (.24,.21,.24)
            _rock(b, rng, (0,.18,0), (1.28,.44,1.12), rock_col, detail=1)
            for k in range(3):
                a = k * 2.1 + rng.uniform(-.3,.3)
                _rock(b, rng, (np.cos(a)*.85,.10,np.sin(a)*.85), (.38,.22,.34), rock_col, detail=0)
            b.current_material = METAL
            outer = (.16,.60,.86) if is_ice else (.74,.10,.10)
            mid = (.28,.76,.94) if is_ice else (.90,.18,.12)
            inner = (.58,.95,1.0) if is_ice else (1.0,.42,.18)
            if is_ice and used:
                # Thawed ancient rime: shattered low crystalline stumps + glowing thaw pool.
                b.cone((0,.22,0), 1.05, .06, (.45,.88,.98), sides=16, taper=1.0, emissive=.45)
                for i in range(6):
                    a = i * 1.05 + rng.uniform(-.2,.2)
                    d = np.array((np.cos(a)*.45, 1.0, np.sin(a)*.45))
                    _tilted_crystal(b, (np.cos(a)*.52,.18,np.sin(a)*.52), d, .18, rng.uniform(.45,.95), outer, emissive=0.0)
            else:
                # Faceted crystalline outer prisms (lit by Cycles for crisp ice/ruby planes)
                # around a slender luminous energy core.
                h0 = rng.uniform(3.4,4.2) if is_ice else rng.uniform(1.35,1.85)
                _tilted_crystal(b, (0,.22,0), (rng.uniform(-.10,.10), 1.0, rng.uniform(-.10,.10)),
                                .40 if is_ice else .28, h0, mid, emissive=0.0)
                _tilted_crystal(b, (0,.40,0), (rng.uniform(-.08,.08), 1.0, rng.uniform(-.08,.08)),
                                .16 if is_ice else .12, h0 * .78, inner, emissive=.85 if is_ice else 1.4)
                for i in range(6):
                    a = i * np.pi / 3 + rng.uniform(-.22,.22)
                    rad = rng.uniform(.32,.68) if is_ice else rng.uniform(.26,.54)
                    tilt = rng.uniform(.20,.46)
                    h = rng.uniform(1.9,3.3) if is_ice else rng.uniform(.85,1.45)
                    d = np.array((np.cos(a)*tilt, 1.0, np.sin(a)*tilt))
                    _tilted_crystal(b, (np.cos(a)*rad,.20,np.sin(a)*rad), d,
                                    .25 if is_ice else .18, h, outer if i%2 else mid,
                                    emissive=0.0)
                if is_ice and version > 1:
                    ring(b, (0,.95,0), .98, (.68,.92,1.0), tube=.045)
                    b.emissive[-1][:] = .65
                    ring(b, (0,1.75,0), .72, (.55,.90,1.0), tube=.032)
                    b.emissive[-1][:] = .85
                elif not is_ice:
                    # Floating crimson energy diamond motes above scarlet quartz.
                    for k in range(3):
                        a = k * 2.1 + .4
                        b.ellipsoid((np.cos(a)*.42, 1.75 + k*.22, np.sin(a)*.42), (.07,.11,.07), (1.0,.46,.22), sides=6, rings=3)
                        b.emissive[-1][:] = 2.2
        elif role == 'campfire':
            for a in np.arange(10) * np.pi / 5:
                _rock(b, rng, (np.cos(a)*.74,.14,np.sin(a)*.74), (.26,.20,.24), dark_stone, detail=0)
            # Glowing ember bed + crossed charred logs.
            b.current_material = METAL
            b.cone((0,.08,0), .56, .12, (.95,.26,.06), sides=12, taper=.85, emissive=1.8)
            b.current_material = BARK
            for a in (0.15, 1.25, 2.35, 3.65):
                p = np.array((np.cos(a)*.55,.22,np.sin(a)*.55))
                b.tube(p, -p * .6 + (0,.48,0), .09, (.22,.13,.08), sides=7)
            # Layered bright golden inner flame + curving orange outer tongues.
            b.current_material = METAL
            _tilted_crystal(b, (0,.26,0), (0, 1.0, 0), .20, .92, (1.0,.86,.26), sides=7, emissive=2.8)
            for i in range(4):
                a = i * np.pi / 2 + .4
                _tilted_crystal(b, (np.cos(a)*.16,.24,np.sin(a)*.16),
                                (np.cos(a)*.22, 1.0, np.sin(a)*.22), .16, .68 + .16*(i%2),
                                (1.0,.40,.08), sides=6, emissive=2.4)
        elif role in ('lens','slate','mural'):
            # Carved ancient Genshin shrine stele with stepped plinth, recessed frame,
            # gilded celestial astrolabe ring, and glowing runic glyphs.
            b.box((0,.16,0), (1.58,.32,1.22), dark_stone)
            b.box((0,.42,0), (1.28,.22,.96), stone)
            # Tapered bevelled monolith slab + side stone pilasters.
            b.box((0,1.22,0), (.96,1.42,.30), (.70,.67,.58))
            b.box((0,1.98,0), (1.10,.18,.38), dark_stone)
            for sx in (-.52, .52):
                b.box((sx,1.22,0), (.16,1.46,.36), stone)
            # Glowing rune strip + bronze celestial rings on both faces so it reads from any approach.
            b.current_material = METAL
            for face_z in (-.20, .20):
                ring(b, (0,1.38,face_z), .34, gold, vertical=True, tube=.052)
                ring(b, (0,1.38,face_z), .24, gold, vertical=True, tube=.025)
                if role == 'lens':
                    b.ellipsoid((0,1.38,face_z), (.19,.19,.09), (.24,.84,.94), sides=12, rings=6)
                    b.emissive[-1][:] = 1.35
                else:
                    rune = (.28,.86,.94) if used else (.24,.56,.62)
                    rz = face_z * .85
                    for i in range(3):
                        b.box((-.28 + i*.28, .82, rz), (.11,.22,.05), rune, emissive=.95 if used else .22)
        elif role == 'spire':
            # Monumental Dragonspine Skyfrost Nail / Genshin Spire!
            b.cone((0,-.08,0), 1.72, .36, dark_stone, sides=8, taper=.92)
            b.cone((0,.28,0), 1.32, .30, stone, sides=8, taper=.88)
            # Four carved ruin corner plinth obelisks framing the hovering celestial pillar.
            for a in np.arange(4) * np.pi / 2 + np.pi / 4:
                px, pz = np.cos(a) * 1.18, np.sin(a) * 1.18
                b.cone((px,.54,pz), .22, 1.35, stone, sides=4, taper=.65)
                b.current_material = METAL
                b.box((px,1.22,pz), (.20,.38,.20), (.32,.86,.98), emissive=1.1 if used else .35)
                b.current_material = STONE
            # Hovering split ancient celestial pillar (Skyfrost Nail silhouette).
            glow_col = (.42,.92,1.0) if used else (.28,.72,.86)
            emit = 2.2 if used else .75
            b.cone((0,1.45,0), .48, 2.35, (.46,.52,.60), sides=8, taper=.76)
            b.current_material = METAL
            b.cone((0,3.82,0), .34, .58, glow_col, sides=8, taper=.95, emissive=emit)
            b.current_material = STONE
            b.cone((0,4.52,0), .38, 1.95, (.54,.60,.68), sides=8, taper=.12)
            # Interlocking gilded bronze armillary rings encircling the floating core.
            b.current_material = METAL
            ring(b, (0,3.95,0), 1.18, gold, vertical=True, tube=.075)
            ring(b, (0,3.95,0), 1.32, gold, vertical=False, tube=.065)
            b.ellipsoid((0,6.68,0), (.24,.38,.24), glow_col, sides=8, rings=5)
            b.emissive[-1][:] = emit * 1.1
        elif role == 'seal':
            # Ornate lotus-carved shrine ritual seal with twin gilded rings & faceted crystal.
            b.cone((0,-.06,0), 1.24, .32, dark_stone, sides=12, taper=.88)
            b.cone((0,.26,0), .86, .28, stone, sides=10, taper=.82)
            b.cone((0,.54,0), .48, .92, stone, sides=8, taper=.72)
            b.current_material = METAL
            ring(b, (0,1.88,0), .76, gold, vertical=True, tube=.075)
            ring(b, (0,1.88,0), .56, gold, vertical=False, tube=.048)
            _tilted_crystal(b, (0,1.42,0), (0, 1.0, 0), .24, .95, (.22,.78,.94), sides=6,
                            emissive=.95 if used else 0.0)
        else:
            raise ValueError('unknown campaign fixture: ' + role)
        return _pack(b)
    if role in ('ice','quartz'):
        _rock(b,rng,(0,.13,0),(1.05,.35,.9),stone,detail=1)
        color = (.26,.60,.76) if role=='ice' else (.76,.17,.10)
        for i in range(5):
            angle = i*2.4
            radius = .18 if i==0 else rng.uniform(.35,.7)
            height = rng.uniform(2.1,3.9) if role=='ice' else rng.uniform(.8,1.6)
            if used and role=='ice': height *= .25
            p = (np.cos(angle)*radius,.2,np.sin(angle)*radius)
            b.current_material = METAL
            b.cone(p,.32 if role=='ice' else .22,height,color,sides=6,taper=.12,
                   emissive=.35 if role=='quartz' or used else .06)
        if role=='ice' and version>1:
            ring(b,(0,.8,0),.85,(.78,.91,.95),tube=.04)
    elif role=='campfire':
        for a in np.arange(8)*np.pi/4:
            _rock(b,rng,(np.cos(a)*.7,.15,np.sin(a)*.7),(.28,.22,.25),stone,detail=0)
        b.current_material = BARK
        for a in (.2,1.7,3.4):
            p = np.array((np.cos(a)*.5,.3,np.sin(a)*.5))
            b.tube(p,-p+(0,.6,0),.10,(.24,.13,.07),sides=7)
        b.current_material = METAL
        for i in range(3):
            b.cone((.18*(i-1),.38,0),.22,.65+.2*(i%2),(.95,.35,.06),sides=7,emissive=1.2)
    elif role in ('lens','slate','mural'):
        b.box((0,.28,0),(1.35,.55,1),stone)
        b.box((0,1.05,0),(.9,1.1,.25),(.60,.56,.44))
        b.current_material = METAL
        ring(b,(0,1.25,-.18),.28,(.76,.56,.22),vertical=True,tube=.05)
        if role=='lens':
            b.ellipsoid((0,1.25,-.2),(.21,.21,.055),(.21,.52,.56))
        else:
            for i in range(3):
                b.box((-.27+i*.27,.8,-.16),(.10,.15,.04),(.23,.46,.50),emissive=.18 if used else 0)
    elif role in ('seal','spire'):
        b.cone((0,0,0),1.1,.4,stone,sides=12,taper=.9)
        b.cone((0,.4,0),.55,2.2 if role=='spire' else .8,stone,sides=8,taper=.75)
        y = 2.9 if role=='spire' else 1.4
        b.current_material = METAL
        ring(b,(0,y,0),.65,(.70,.52,.24),vertical=True,tube=.09)
        b.cone((0,y-.35,0),.24,.85,(.25,.62,.66),sides=6,emissive=.8 if used else .15)
    else:
        raise ValueError('unknown campaign fixture: '+role)
    return _pack(b)


def add_campaign_fixture(batch, role, pos, yaw, used, version, identity, obj_id):
    detail = int(getattr(batch, 'presentation_detail', False))
    vertices,colors,normals,materials,emission = _fixture(role,appearance_seed(identity),bool(used),version,detail)
    c,s = np.cos(yaw),np.sin(yaw)
    rotation = np.array(((c,0,-s),(0,1,0),(s,0,c)))
    batch.add(vertices@rotation+pos,colors,obj_id,vertex_normals=normals@rotation,material=materials)
    batch.emissive[-1] = emission.copy()


def add_campaign_seals(batch, world):
    if not hasattr(world,'campaign'): return
    architecture = world.architecture
    seals = architecture.closed() if hasattr(architecture,'closed') else architecture.active()
    for i,gate in enumerate(seals):
        center = np.asarray(gate['position'])+(0,gate['size'][1]/2,0)
        batch.current_material = METAL
        batch.box(center,gate['size'],(.19,.40,.51),obj_id=30000+i,emissive=.12)
        for x in (-2,-1,0,1,2):
            batch.box(center+(x,0,-.3),(.055,gate['size'][1]-.25,.06),(.55,.84,.84),
                      obj_id=30000+i,emissive=.4)
