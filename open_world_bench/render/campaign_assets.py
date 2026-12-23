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
    if role in ('meter', 'logbook', 'radio'):
        # Enamel cases, oilskin charts and a guyed radio mast. The mast light
        # follows the transmitter state in both observations and presentation.
        ink, brass, paper = (.10,.23,.29), (.77,.46,.21), (.97,.88,.67)
        signal = (.24,.86,.66) if used else (.91,.32,.16)
        b.current_material = METAL
        if role == 'meter':
            b.box((0,.35,0), (1.3,.68,.8), ink)
            b.box((0,.75,0), (1.34,.12,.84), brass)
            for x in (-.34,.34):
                b.tube((x,.78,0), (x,1.15,0), .046, ink)
            b.tube((-.34,1.15,0), (.34,1.15,0), .05, ink)
            ring(b,(0,.40,-.42),.205,paper,vertical=True,tube=.03)
            b.tube((0,.40,-.45),(.12,.51,-.45),.018,signal)
        elif role == 'logbook':
            for x in (-.45,.45):
                b.box((x,.86,0),(.095,1.72,.12),ink)
            b.box((0,1.28,0),(1.30,.86,.14),brass)
            for side in (-1,1):
                b.box((side*.29,1.28,0),(.54,.73,.17),paper)
                for k in range(4):
                    b.box((side*.29,1.1+k*.13,0),(.40-.04*k,.03,.19),ink)
            b.box((0,1.77,0),(1.48,.09,.44),signal)
        else:
            b.box((0,.47,0),(.98,.94,.74),ink)
            for k in range(5):
                b.box((0,.19+k*.09,0),(.75,.033,.8),brass)
            b.box((0,.78,0),(.72,.12,.80),signal,emissive=.7)
            b.tube((0,.91,0),(0,3.32,0),.07,brass,end_radius=.032)
            for k in range(3):
                y=2.1+.38*k
                width=.85-.16*k
                b.tube((-width,y,0),(width,y,0),.03,ink)
            b.ellipsoid((0,3.34,0),(.09,.12,.09),signal)
            b.emissive[-1][:] = 1.4
            if detail:
                for side in (-1,1):
                    b.tube((side*.46,.94,0),(0,2,0),.013,brass)
                    for z in (-.3,.3):
                        b.box((side*.47,.45,z),(.08,.94,.08),brass)
        return _pack(b)
    if detail:
        if role == 'campfire':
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
            # Carved ancient Tideglass shrine stele with stepped plinth, recessed frame,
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
    if role=='campfire':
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
