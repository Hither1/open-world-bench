"""Seeded botanical and architectural meshes shared by observations and Cycles.

Appearance uses local generators and stable identities, never simulation RNG.
Templates are cached in object coordinates; placement and interaction stay native.
"""
from functools import lru_cache
import hashlib

import numpy as np

from .meshes import MeshBatch

STONE, BARK, FOLIAGE, METAL, CLOTH, SKIN = range(1, 7)


def appearance_seed(identity):
    return int.from_bytes(hashlib.blake2s(str(identity).encode(), digest_size=4).digest(), "little")


def _tag(batch, material):
    batch.current_material = material


def _color(rgb, rng, amount=.12):
    return np.clip(np.asarray(rgb) * rng.uniform(1-amount, 1+amount), .025, .95)


def _pack(batch):
    """Repair each primitive before caching it as one compound object."""
    vertices,colors,emission,_=batch.finish()
    normals=np.concatenate(batch.normals).copy()
    vertices=vertices.copy()
    start=0
    for part in batch.verts:
        end=start+len(part)
        face=np.cross(part[:,1]-part[:,0],part[:,2]-part[:,0])
        authored=normals[start:end].mean(axis=1)
        outward=part.mean(axis=1)-part.reshape(-1,3).mean(axis=0)
        reference=np.where(np.linalg.norm(authored,axis=1,keepdims=True)>0,authored,outward)
        flip=(face*reference).sum(axis=1)<-1e-7
        vertices[start:end][flip]=part[flip][:,[0,2,1]]
        normals[start:end][flip]=normals[start:end][flip][:,[0,2,1]]
        face[flip]*=-1
        face/=np.maximum(np.linalg.norm(face,axis=1,keepdims=True),1e-8)
        missing=np.linalg.norm(normals[start:end],axis=-1,keepdims=True)==0
        normals[start:end]=np.where(missing,face[:,None,:],normals[start:end])
        start=end
    return vertices,colors,normals,np.concatenate(batch.material_ids),emission


def _leaves(batch, rng, center, extent, color, count, *, narrow=False):
    """Individual folded leaves, with gaps, asymmetry, and upward-biased normals."""
    # Leaf density must not change the random stream that defines branch shape.
    rng=np.random.default_rng(int(rng.integers(0,2**32)))
    _tag(batch, FOLIAGE)
    center, extent = np.asarray(center), np.asarray(extent)
    directions = rng.normal(size=(count, 3))
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    points = center + directions * extent * rng.uniform(.25, 1, (count, 1)) ** .4
    angles = rng.uniform(0, 2*np.pi, count)
    lengths = rng.uniform(.21, .40, count) * np.linalg.norm(extent) ** .35
    axis = np.stack((np.cos(angles), rng.uniform(-.55, .6, count), np.sin(angles)), axis=1)
    axis *= lengths[:, None]
    side = np.stack((-np.sin(angles), np.zeros(count), np.cos(angles)), axis=1)
    side *= lengths[:, None] * (.18 if narrow else .46)
    fold = points + np.array([0, .04, 0])
    a, b, c, d = points-axis, points+side, points+axis, points-side
    triangles = np.stack((np.stack((a,b,fold),1), np.stack((b,c,fold),1),
                          np.stack((c,d,fold),1), np.stack((d,a,fold),1)),1).reshape(-1,3,3)
    colors = np.asarray(color) * rng.uniform(.73, 1.23, (count,1))
    normals = directions * .25 + (0, 1, 0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    batch.add(triangles, np.repeat(np.clip(colors,.02,.95),4,axis=0),
              vertex_normals=np.repeat(np.repeat(normals[:,None,:],4,axis=1).reshape(-1,1,3),3,axis=1))


def _rock(batch, rng, center, radii, color, *, detail=1):
    """Fractured, asymmetric rock; no repeated stretched sphere silhouettes."""
    _tag(batch, STONE)
    sides, rings = (9, 5) if detail else (7, 4)
    latitude = np.linspace(0, np.pi, rings+1)
    longitude = np.linspace(0, 2*np.pi, sides, endpoint=False)
    unit = np.stack(np.broadcast_arrays(np.sin(latitude[:,None])*np.cos(longitude),
        np.cos(latitude[:,None])*np.ones(sides),np.sin(latitude[:,None])*np.sin(longitude)),axis=-1)
    deformation = rng.uniform(.78,1.16,(rings+1,sides,1))
    deformation[0] = deformation[0,0]; deformation[-1] = deformation[-1,0]
    vertices = unit * deformation * radii
    vertices[...,0] += vertices[...,1]*rng.uniform(-.22,.22)
    vertices[...,1] = np.maximum(vertices[...,1], -np.asarray(radii)[1]*.68)
    vertices += center
    triangles = []
    for row in range(rings):
        for col in range(sides):
            nxt=(col+1)%sides
            if row: triangles.append([vertices[row,col],vertices[row+1,col],vertices[row,nxt]])
            if row<rings-1: triangles.append([vertices[row,nxt],vertices[row+1,col],vertices[row+1,nxt]])
    triangles=np.asarray(triangles)
    colors=np.asarray(color)*rng.uniform(.86,1.13,(len(triangles),1))
    top=triangles.mean(axis=1)[:,1] > np.asarray(center)[1]+np.asarray(radii)[1]*.28
    colors[top]=colors[top]*.65+np.array((.22,.29,.12))*.35
    batch.add(triangles,np.clip(colors,0,1))


def _tree(batch, rng, kind, detail):
    species = int(rng.integers(4))
    height = rng.uniform(5.6,7.8) if kind!="pine" else rng.uniform(8.2,11.2)
    lean = rng.uniform(-.42,.42,2)
    trunk = (.56,.50,.40) if species==1 and kind=="broadleaf" else (.36,.24,.15)
    # Lush Genshin-inspired foliage palettes (emerald oak, sunlit chartreuse, jade, golden-autumn maple).
    leaf = ((.24,.56,.20),(.38,.66,.24),(.18,.48,.24),(.68,.54,.20))[species]
    if kind=="sakura": leaf=(.94,.62,.74)
    if kind=="pine": leaf=(.14,.42,.28)
    leaf=_color(leaf,rng,.10)
    _tag(batch,BARK)
    joints=[np.array((lean[0]*t*t,height*t,lean[1]*t*t)) for t in (0,.22,.46,.72,1)]
    for i in range(4):
        batch.tube(joints[i],joints[i+1],(.32-i*.06),_color(trunk,rng),end_radius=.24-i*.056,sides=8)
    for angle in rng.uniform(0,2*np.pi,5):
        root=np.array((np.cos(angle)*.72,.025,np.sin(angle)*.72))
        batch.tube(root,joints[1]*.35,.065,trunk,end_radius=.19,sides=6)
    if kind=="pine":
        if detail:
            # Lush layered alpine conifer: overlapping drooping boughs + sculpted crown spire.
            levels=8
            sun_leaf = np.clip(np.asarray(leaf) * np.array((1.18, 1.24, 1.06)), .03, .95)
            for level in range(levels):
                frac = level / max(levels - 1, 1)
                y = height * (.16 + .72 * frac)
                reach = (height - y) * .42 + .45
                arms = 6 if level < 5 else 5
                tier_leaf = np.asarray(leaf) * (1.0 - frac * .5) + sun_leaf * (frac * .5)
                for arm in range(arms):
                    a = arm * 2 * np.pi / arms + level * .78 + rng.uniform(-.25, .25)
                    start = np.array((lean[0] * (y / height) ** 2, y, lean[1] * (y / height) ** 2))
                    droop = -.38 * (1.0 - frac) + .12 * frac
                    tip = start + (np.cos(a) * reach, droop + rng.uniform(-.15, .15), np.sin(a) * reach)
                    _tag(batch, BARK)
                    batch.tube(start, tip, .072 * (1.0 - .4 * frac), trunk, end_radius=.016, sides=6)
                    for t in (.32, .65, .92):
                        c_pos = start * (1 - t) + tip * t + (0, .14, 0)
                        _leaves(batch, rng, c_pos, (reach * .44, .42, reach * .44), tier_leaf, 42, narrow=True)
            _leaves(batch, rng, joints[-1] + (0, .15, 0), (.55, .95, .55), sun_leaf, 68, narrow=True)
            return
        levels=6
        for level in range(levels):
            y=height*(.21+.64*level/max(levels-1,1))
            reach=(height-y)*.34
            for arm in range(4):
                a=arm*np.pi/2+level*1.13+rng.uniform(-.3,.3)
                start=np.array((lean[0]*y/height,y,lean[1]*y/height))
                tip=start+(np.cos(a)*reach,rng.uniform(-.25,.3),np.sin(a)*reach)
                _tag(batch,BARK)
                batch.tube(start,tip,.075,trunk,end_radius=.014,sides=6)
                for t in (.45,.86):
                    _leaves(batch,rng,start*(1-t)+tip*t,(reach*.47,.30,reach*.40),
                            leaf,18,narrow=True)
        _leaves(batch,rng,joints[-1],(.33,.65,.33),leaf,18,narrow=True)
        return
    count=9
    width=(2.25,1.75,2.75,2.35)[species]
    branch_seeds=rng.integers(0,2**32,size=count)
    for k in range(count):
        rng=np.random.default_rng(int(branch_seeds[k]))
        a=k*2.39996+rng.uniform(-.3,.3)
        radial=width*rng.uniform(.5,1.12)
        y=height*rng.uniform(.58,.98)
        end=np.array((np.cos(a)*radial+lean[0],y,np.sin(a)*radial+lean[1]))
        fork=joints[2]+(0,rng.uniform(-.5,.5),0)
        mid=fork*.42+end*.58+(0,.22,0)
        _tag(batch,BARK)
        batch.tube(fork,mid,.115,trunk,end_radius=.068,sides=7)
        batch.tube(mid,end,.068,trunk,end_radius=.016,sides=6)
        extent=np.array((1.28,.95,1.12))*rng.uniform(.85,1.18)
        if species==2: extent[1]*=1.45
        top_bias = np.clip((y / height - .55) / .45, 0.0, 1.0)
        sun_tone = np.clip(np.asarray(leaf) * (1.0 + .22 * top_bias), .03, .97)
        _leaves(batch,rng,end,extent,sun_tone,195 if detail else 45,narrow=species==2)
        if detail:
            twig=end+rng.uniform(-.55,.55,3)+(0,.48,0)
            _tag(batch,BARK);batch.tube(mid,twig,.028,trunk,end_radius=.009,sides=5)
            _leaves(batch,rng,twig,(.68,.58,.68),np.clip(sun_tone*1.08,.03,.98),56,narrow=species==2)


def _grass(batch,rng,detail):
    _tag(batch,FOLIAGE)
    for _ in range(12 if detail else 5):
        a=rng.uniform(0,2*np.pi); h=rng.uniform(.19,.60)
        base=np.array((np.cos(a)*rng.uniform(0,.18),0,np.sin(a)*rng.uniform(0,.18)))
        side=np.array((-np.sin(a),0,np.cos(a)))*rng.uniform(.012,.025)
        bend=np.array((np.cos(a),0,np.sin(a)))*rng.uniform(.10,.28)
        mid=base+bend*.32+(0,h*.58,0);tip=base+bend+(0,h,0)
        batch.add([[base-side,base+side,mid+side*.55],
                   [base-side,mid+side*.55,mid-side*.55],
                   [mid-side*.55,mid+side*.55,tip]],
                  _color((.37,.46,.19),rng,.25))


@lru_cache(maxsize=256)
def _prop_template(kind,seed,detail):
    rng=np.random.default_rng(seed)
    batch=MeshBatch()
    if kind in ("broadleaf","sakura","pine"):
        _tree(batch,rng,kind,detail)
    elif kind=="bamboo":
        for stem in range(int(rng.integers(3,6))):
            a=stem*2.4;start=np.array((np.cos(a)*.30,0,np.sin(a)*.30))
            height=rng.uniform(4.2,6.3);bend=np.array((rng.uniform(-.45,.45),height,rng.uniform(-.45,.45)))
            for section in range(7):
                p=start+bend*section/7;q=start+bend*(section+1)/7
                _tag(batch,BARK);batch.tube(p,q,.075,(.39,.46,.24),end_radius=.067,sides=7)
                batch.tube(p,p+(0,.045,0),.086,(.59,.61,.36),sides=7)
                if section>3:_leaves(batch,rng,q+(np.cos(a)*.4,0,np.sin(a)*.4),(.6,.35,.6),
                                             (.30,.43,.16),24 if detail else 9,narrow=True)
    elif kind in ("rock","boulder"):
        radius=.52 if kind=="rock" else 1.35
        radii=radius*np.array((rng.uniform(.8,1.12),rng.uniform(.5,.94),rng.uniform(.68,1.1)))
        _rock(batch,rng,(0,radii[1]*.55,0),radii,(.43,.43,.39),detail=detail)
        if detail:
            for a in rng.uniform(0,2*np.pi,3):
                _rock(batch,rng,(np.cos(a)*radius,.04,np.sin(a)*radius),(.13,.10,.17),(.38,.39,.34),detail=0)
    elif kind=="bush":
        for k in range(5):
            a=k*2.4;tip=np.array((np.cos(a)*.45,rng.uniform(.35,.8),np.sin(a)*.45))
            _tag(batch,BARK);batch.tube((0,0,0),tip,.025,(.31,.27,.16),end_radius=.008,sides=5)
            _leaves(batch,rng,tip,(.4,.35,.4),(.30,.40,.16),45 if detail else 13)
    elif kind=="grass":
        _grass(batch,rng,detail)
    elif kind=="crystal":
        _tag(batch,STONE)
        _rock(batch,rng,(0,.08,0),(.45,.18,.36),(.37,.38,.40),detail=0)
        for k in range(4):
            a=k*2.4;r=.16 if k else 0;h=rng.uniform(.6,1.8)
            _tag(batch,METAL);batch.cone((np.cos(a)*r,.12,np.sin(a)*r),rng.uniform(.10,.22),h,
                                        (.41,.68,.72),sides=6,emissive=.18)
    return _pack(batch)


def add_detailed_prop(batch,kind,pos,yaw,scale,obj_id):
    seed=appearance_seed((kind,round(float(pos[0]),3),round(float(pos[2]),3),round(yaw,3)))
    detail=int(getattr(batch,"presentation_detail",False))
    vertices,colors,normals,materials,emission=_prop_template(kind,seed,detail)
    c,s=np.cos(yaw),np.sin(yaw);rotation=np.array(((c,0,-s),(0,1,0),(s,0,c)))
    # All arrays are copied/transformed; cached templates never alias live state.
    batch.add(vertices@rotation*scale+pos,colors,obj_id,vertex_normals=normals@rotation,material=materials)
    batch.emissive[-1]=emission.copy()


def ring(batch,center,radius,color,*,vertical=False,tube=.055,segments=20,obj_id=1):
    """A modeled metal or stone ring, not a camera-facing icon."""
    center=np.asarray(center);angles=np.linspace(0,2*np.pi,segments,endpoint=False)
    for a,b in zip(angles,np.roll(angles,-1)):
        p=np.array((np.cos(a)*radius,np.sin(a)*radius,0)) if vertical else np.array((np.cos(a)*radius,0,np.sin(a)*radius))
        q=np.array((np.cos(b)*radius,np.sin(b)*radius,0)) if vertical else np.array((np.cos(b)*radius,0,np.sin(b)*radius))
        batch.tube(center+p,center+q,tube,color,sides=5,obj_id=obj_id)


def _pedestal(batch,rng,height=.45,radius=.72):
    _tag(batch,STONE)
    for tier in range(2):
        batch.cone((0,tier*height*.5,0),radius*(1-tier*.18),height*.48,
                   _color((.48,.47,.41),rng),sides=8,taper=.96)


def _foundation(batch,rng,size=1.7,tiers=2):
    """Stepped square footing: every relay part is built on prepared ground."""
    _tag(batch,STONE)
    y=-.12
    for tier in range(tiers):
        s=size*(1-.17*tier);h=.26 if tier else .34
        batch.box((0,y+h/2,0),(s,h,s),_color((.52,.50,.44),rng,.06))
        y+=h
    # Corner kerbs break the silhouette of the plain slab.
    for x in (-1,1):
        for z in (-1,1):
            batch.box((x*size*.43,.25,z*size*.43),(size*.16,.16,size*.16),_color((.47,.45,.40),rng,.06))
    return y


def _crystal(batch,base,radius,height,color,emissive,sides=6):
    """A cut crystal (bipyramid), held point-up; replaces bare glowing cones."""
    lower=height*.32
    batch.cone(np.asarray(base)+(0,lower,0),radius,-lower,color,sides=sides,emissive=emissive)
    batch.cone(np.asarray(base)+(0,lower,0),radius,height-lower,color,sides=sides,emissive=emissive)


def _cradle(batch,center,radius,height,metal,prongs=4):
    _tag(batch,METAL)
    center=np.asarray(center)
    ring(batch,center,radius*.8,metal,tube=.035,segments=16)
    for a in np.arange(prongs)*2*np.pi/prongs+np.pi/prongs:
        d=np.array((np.cos(a),0,np.sin(a)))
        batch.tube(center+d*radius*.8,center+d*radius*1.05+(0,height*.55,0),.03,metal,sides=5)
        batch.tube(center+d*radius*1.05+(0,height*.55,0),center+d*radius*.55+(0,height,0),.025,metal,sides=5)


def _fixture(batch,rng,kind,used,role,version):
    stone=(.50,.48,.42);dark=(.36,.35,.31);metal=(.43,.32,.16);glow=(.34,.70,.72)
    lit=lambda on,off: on if used else off
    if role in ("drain","vane","core","source") or kind=="pillar":
        top=_foundation(batch,rng)
    else:
        _pedestal(batch,rng);top=.45
    if role=="drain":
        # A sunken basin with a bronze grate: reads as an outflow, not a post.
        _tag(batch,STONE);ring(batch,(0,top+.14,0),.62,stone,tube=.14)
        batch.cone((0,top,0),.52,.12,(.17,.22,.22),sides=16,taper=1)
        for a in np.arange(4)*np.pi/2+np.pi/4:
            batch.box((np.cos(a)*.62,top+.32,np.sin(a)*.62),(.16,.36,.16),_color(dark,rng,.05),a)
        _tag(batch,METAL)
        for a in np.arange(6)*np.pi/3:
            batch.tube((np.cos(a)*.18,top+.16,np.sin(a)*.18),(np.cos(a)*.55,top+.16,np.sin(a)*.55),
                       .033,metal,sides=6)
        ring(batch,(0,top+.36,0),.28,metal,tube=.035)
    elif role=="vane":
        # A bronze mast and sail wheel stepped into a stone collar.
        _tag(batch,STONE);batch.cone((0,top,0),.34,.5,_color(stone,rng),sides=8,taper=.75)
        _tag(batch,METAL);batch.tube((0,top+.45,0),(0,top+2.7,0),.09,metal,end_radius=.06,sides=10)
        ring(batch,(0,top+1.8,0),.63,metal,vertical=True,tube=.045)
        for a in np.arange(4)*np.pi/2:
            direction=np.array((np.cos(a),np.sin(a),0));side=np.array((-np.sin(a),np.cos(a),0))
            center=np.array((0,top+1.8,0))
            _tag(batch,METAL);batch.tube(center,center+direction*.88,.028,metal,sides=5)
            _tag(batch,CLOTH)
            batch.quad(center+direction*.24,center+direction*.86,center+direction*.75+side*.27+(0,0,.10),
                       center+direction*.30+side*.17,(.63,.68,.48))
        _tag(batch,METAL);batch.ellipsoid((0,top+2.78,0),(.1,.1,.1),metal)
    elif role=="core":
        # A squat drum holding an armillary gimbal around a floating crystal.
        _tag(batch,STONE)
        batch.cone((0,top,0),.52,.75,_color(stone,rng),sides=12,taper=.86)
        batch.cone((0,top+.75,0),.58,.14,_color(dark,rng),sides=12,taper=.95)
        _tag(batch,METAL)
        ring(batch,(0,top+1.55,0),.50,metal,vertical=True)
        ring(batch,(0,top+1.55,0),.56,metal)
        for a in (0,np.pi):
            batch.tube((np.cos(a)*.56,top+.9,np.sin(a)*.56),(np.cos(a)*.56,top+1.55,np.sin(a)*.56),.035,metal,sides=5)
        _crystal(batch,(0,top+1.25,0),.17,.6,glow,lit(.6,.14))
    elif role=="vent":
        _tag(batch,STONE);ring(batch,(0,top+.05,0),.64,stone,tube=.11)
        _tag(batch,METAL)
        for a in np.arange(8)*np.pi/4:
            d=np.array((np.cos(a),0,np.sin(a)))
            batch.quad(d*.15+(0,top,0),d*.59+(0,top,0),d*.57+(0,top+.15,.08),d*.18+(0,top+.07,.08),metal)
    elif kind=="waypoint":
        _tag(batch,STONE)
        for side in (-1,1):
            batch.cone((side*.53,top,0),.20,2.55,stone,sides=6,taper=.7)
            batch.tube((side*.53,top+2.4,0),(0,top+2.8,0),.14,stone,sides=8)
        _tag(batch,METAL);ring(batch,(0,top+1.75,0),.47,metal,vertical=True,tube=.06)
        _crystal(batch,(0,top+1.35,0),.2,.75,glow,lit(.35,.14))
    elif kind=="beacon":
        _tag(batch,STONE);batch.cone((0,top,0),.38,1.8,stone,sides=8,taper=.75)
        batch.box((0,top+1.86,0),(.62,.14,.62),_color(dark,rng))
        _cradle(batch,(0,top+1.95,0),.36,.55,metal,prongs=5)
        _crystal(batch,(0,top+2.0,0),.2,.7,(.94,.58,.20),lit(.8,.04))
    else:
        # Source stele: a banded, gently tapering shaft with a capital that
        # holds a cut crystal in a bronze cradle. Bronze bands count the rule version.
        height=rng.uniform(1.85,2.15)
        _tag(batch,STONE)
        batch.box((0,top+.12,0),(.82,.24,.82),_color(dark,rng,.05))
        sections=3
        for level in range(sections):
            y=top+.24+level*height/sections
            r=.33-level*.03
            batch.cone((0,y,0),r,height/sections-.06,_color(stone,rng,.06),sides=4,taper=.94)
            batch.cone((0,y+height/sections-.06,0),r*.9,.06,_color(dark,rng,.05),sides=4,taper=1)
        capital=top+.24+height
        batch.box((0,capital+.09,0),(.66,.18,.66),_color(stone,rng,.05),np.pi/4)
        batch.box((0,capital+.23,0),(.5,.1,.5),_color(dark,rng,.05),np.pi/4)
        _tag(batch,METAL)
        for level in range(version if role=="source" else 1):
            ring(batch,(0,top+.62+level*.22,0),.34,metal,tube=.055)
        _cradle(batch,(0,capital+.28,0),.24,.5,metal)
        _crystal(batch,(0,capital+.3,0),.15,.55,glow,lit(.6,.15))


@lru_cache(maxsize=256)
def _fixture_template(kind,seed,used,role,version):
    batch=MeshBatch();rng=np.random.default_rng(seed)
    _fixture(batch,rng,kind,used,role,version)
    return _pack(batch)


def add_fixture(batch,kind,pos,yaw,used,obj_id,identity,role="",version=1):
    vertices,colors,normals,materials,emission=_fixture_template(kind,appearance_seed(identity),bool(used),role,version)
    c,s=np.cos(yaw),np.sin(yaw);rotation=np.array(((c,0,-s),(0,1,0),(s,0,c)))
    batch.add(vertices@rotation+pos,colors,obj_id,vertex_normals=normals@rotation,material=materials)
    batch.emissive[-1]=emission.copy()


def add_detailed_entity(batch,kind,pos,yaw,used,obj_id,bob=0,*,identity=None,visual_role="",visual_version=1):
    from .meshes import _humanoid
    from .style import ENTITY_ALBEDO
    if visual_role.startswith("campaign_"):
        from .campaign_assets import add_campaign_fixture
        add_campaign_fixture(batch,visual_role.removeprefix("campaign_"),pos,yaw,used,
                             visual_version,identity,obj_id)
        return
    p=np.asarray(pos,dtype=np.float32)
    identity=identity if identity is not None else (kind,tuple(np.round(p,3)))
    rng=np.random.default_rng(appearance_seed(identity))
    if kind in ("pillar","waypoint","beacon"):
        add_fixture(batch,kind,p,yaw,used,obj_id,identity,visual_role,visual_version)
        return
    c,s=np.cos(yaw),np.sin(yaw)
    def local(x,y,z):
        return p+np.array((c*x-s*z,y,s*x+c*z))
    if kind=="npc":
        clothes=((.40,.47,.31),(.40,.34,.26),(.27,.39,.46),(.56,.38,.29),(.57,.54,.40))
        hairs=((.16,.12,.09),(.36,.24,.15),(.62,.54,.38),(.26,.27,.25))
        skins=((.75,.58,.43),(.58,.40,.28),(.86,.70,.54),(.43,.29,.21))
        style=int(rng.integers(4));size=float(rng.uniform(.93,1.08))
        cloth=clothes[int(rng.integers(len(clothes)))]
        _humanoid(batch,p,yaw,obj_id,tunic=cloth,hair=hairs[int(rng.integers(4))],phase=0,
                  scale=size,skin=skins[int(rng.integers(4))],hair_style=style)
        _tag(batch,BARK)
        if style%2:
            batch.ellipsoid(local(.24,.87,.04),(.13,.17,.08),(.32,.23,.14),yaw,obj_id)
            batch.tube(local(-.17,1.42,.15),local(.24,.84,.12),.025,(.25,.18,.11),obj_id,sides=5)
        else:
            batch.tube(local(.4,.1,-.1),local(.4,1.6,-.1),.032,(.32,.25,.15),obj_id,sides=6)
    elif kind=="chest":
        wood=np.array((.40,.29,.18))*rng.uniform(.88,1.14)
        _tag(batch,BARK)
        for i in range(5):
            batch.box(local((i-2)*.21,.35,0),(.20,.65,.73),wood*rng.uniform(.9,1.1),yaw,obj_id)
        lid_y,lid_z=(.79,0) if not used else (1.0,-.35)
        for i in range(5):
            batch.box(local((i-2)*.21,lid_y,lid_z),(.20,.20,.76),wood*1.12,yaw,obj_id)
        _tag(batch,METAL)
        for x in (-.38,.38):
            for z in (-.39,.39):
                batch.box(local(x,.42,z),(.07,.73,.035),(.30,.28,.23),yaw,obj_id)
            batch.box(local(x,lid_y+.12,lid_z),(.075,.035,.78),(.30,.28,.23),yaw,obj_id)
        batch.box(local(0,.57,-.405),(.16,.21,.05),(.52,.42,.23),yaw,obj_id)
        for x in (-.38,.38):
            for y in (.18,.60):
                batch.ellipsoid(local(x,y,-.415),(.026,.026,.018),(.54,.49,.34),yaw,obj_id,sides=5,rings=3)
    elif kind=="boss" and getattr(batch,"presentation_detail",False):
        # Imposing Genshin-style Ancient Corrupted Blightroot Sentinel construct.
        stone = np.array((.24,.23,.29))
        bronze = np.array((.66,.48,.22))
        core_glow = np.array((.96,.24,.48))
        violet_glow = np.array((.68,.28,.96))
        # Ground arcane sigil ring.
        _tag(batch,METAL)
        ring(batch,local(0,.12,0),1.75,core_glow,tube=.055,segments=20,obj_id=obj_id)
        batch.emissive[-1][:]=1.2
        # Floating corrupted stone pedestal/legs.
        _tag(batch,STONE)
        for side in (-1,1):
            batch.tube(local(side*.52,.22,0),local(side*.46,1.18,0),.24,stone,obj_id,end_radius=.19,sides=8)
            batch.box(local(side*.52,.22,-.08),(.42,.24,.56),stone*.85,yaw,obj_id)
        # Armored stone torso plates enclosing a pulsing Blightroot Heart core.
        hover = 1.85 + .10 * np.sin(bob * 1.4)
        batch.box(local(0,hover,0),(.96,1.08,.76),stone*1.04,yaw,obj_id)
        batch.box(local(0,hover+.18,0),(1.18,.48,.84),stone*.92,yaw,obj_id)
        _tag(batch,METAL)
        batch.ellipsoid(local(0,hover+.05,-.32),(.28,.34,.22),core_glow,yaw,obj_id,sides=12,rings=6)
        batch.emissive[-1][:]=2.2
        batch.ellipsoid(local(0,hover+.05,.32),(.28,.34,.22),core_glow,yaw,obj_id,sides=12,rings=6)
        batch.emissive[-1][:]=2.2
        for a in np.arange(4)*np.pi/2+np.pi/4:
            p0 = local(np.cos(a)*.66, hover-.56, np.sin(a)*.66)
            p1 = local(np.cos(a)*.78, hover, np.sin(a)*.78)
            p2 = local(np.cos(a)*.62, hover+.56, np.sin(a)*.62)
            batch.tube(p0,p1,.065,bronze,obj_id,sides=6)
            batch.tube(p1,p2,.065,bronze,obj_id,sides=6)
        ring(batch,local(0,hover,0),.86,bronze,tube=.055,segments=16,obj_id=obj_id)
        # Horned ancient stone guardian head with glowing crimson visor.
        _tag(batch,STONE)
        batch.box(local(0,hover+.92,0),(.68,.62,.62),stone*1.08,yaw,obj_id)
        for side in (-1,1):
            batch.tube(local(side*.28,hover+1.16,0),local(side*.64,hover+1.78,.10),.11,stone*.9,obj_id,end_radius=.025,sides=6)
            batch.box(local(side*1.05,hover+.42,0),(.54,.44,.64),stone,yaw,obj_id)
            # Floating armored guardian fists.
            sway = .14*np.sin(bob*1.8+side)
            batch.box(local(side*1.32,hover-.32+sway,-.22),(.44,.52,.44),stone*.95,yaw,obj_id)
            _tag(batch,METAL)
            batch.box(local(side*1.32,hover-.32+sway,-.46),(.26,.14,.06),violet_glow,yaw,obj_id,emissive=1.6)
            _tag(batch,STONE)
        _tag(batch,METAL)
        batch.box(local(0,hover+.94,-.33),(.50,.11,.08),core_glow,yaw,obj_id,emissive=2.4)
        # Four hovering runic monolith shield slabs orbiting behind/beside the construct.
        for k in range(4):
            a = np.pi/4 + k*np.pi/2 + bob*.35
            rad = 1.55
            center = local(np.cos(a)*rad, hover+.15+.12*np.sin(bob+k), np.sin(a)*rad)
            _tag(batch,STONE)
            batch.box(center,(.46,1.18,.16),stone*1.12,yaw-a,obj_id)
            _tag(batch,METAL)
            batch.box(center+(0,0,0),(.14,.86,.20),violet_glow if k%2 else core_glow,yaw-a,obj_id,emissive=1.4)
    elif kind in ("enemy","boss"):
        size=(1.0 if kind=="enemy" else 1.7)*rng.uniform(.96,1.04)
        cloth=np.asarray(ENTITY_ALBEDO[kind])*rng.uniform(.79,1.07)
        if getattr(batch,"presentation_detail",False) and kind=="enemy":
            # Sleek masked Abyss / Shadow Knight warrior instead of plain bowling-ball shoulders.
            _humanoid(batch,p,yaw,obj_id,tunic=(.24,.17,.34),hair=(.14,.12,.18),phase=bob*1.3,
                      scale=size,hair_style=int(rng.integers(4)))
            _tag(batch,METAL)
            for side in (-1,1):
                batch.box(local(side*.27*size,1.38*size,0),(.20*size,.14*size,.24*size),
                          (.30,.28,.38),yaw+side*.25,obj_id)
                batch.box(local(side*.28*size,1.44*size,0),(.22*size,.04*size,.26*size),
                          (.78,.62,.28),yaw+side*.25,obj_id)
            # Glowing violet mask visor & dark abyss sword in right hand.
            batch.box(local(0,1.64*size,-.14*size),(.16*size,.05*size,.05*size),
                      (.78,.32,1.0),yaw,obj_id,emissive=1.8)
            batch.tube(local(.32*size,.92*size,-.10*size),local(.26*size,.58*size,-.72*size),
                       .032*size,(.26,.22,.34),obj_id,end_radius=.01*size,sides=4)
        else:
            _humanoid(batch,p,yaw,obj_id,tunic=cloth,hair=(.18,.14,.12),phase=bob*1.3,
                      scale=size,hair_style=int(rng.integers(4)))
            _tag(batch,METAL)
            for side in (-1,1):
                batch.ellipsoid(local(side*.25*size,1.37*size,0),(.15*size,.11*size,.18*size),
                                (.40,.39,.33),yaw,obj_id,sides=7,rings=3)
    elif kind=="altar":
        _tag(batch,STONE)
        for tier in range(3):
            extent=2.2-tier*.32
            batch.box(local(0,.16+tier*.29,0),(extent,.27,extent),np.array((.49,.48,.41))*rng.uniform(.92,1.08),yaw,obj_id)
        _tag(batch,METAL)
        ring(batch,local(0,.91,0),.53,(.45,.36,.19),tube=.04,obj_id=obj_id)
        batch.cone(local(0,.91,0),.23,.50,(.39,.66,.67),sides=6,obj_id=obj_id,emissive=.45 if used else .1)
    elif kind=="collectible":
        _tag(batch,STONE)
        for k in range(3):
            a=k*2.4;r=.12 if k else 0
            batch.cone(local(np.cos(a)*r,.08+.03*np.sin(bob*2),np.sin(a)*r),.11,
                       .32+rng.uniform(0,.14),(.54,.73,.72),sides=6,obj_id=obj_id,emissive=.12)
    _tag(batch,0)
