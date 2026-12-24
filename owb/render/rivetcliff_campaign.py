"""Full-world campaign export: exact collision surfaces, stable botanical assets.

Coplanar voxel faces are merged losslessly. No spatial culling, LOD, or terrain
replacement is used. Static meshes and instanced ground cover are exported once;
only characters, mechanism state, gates, camera and lighting vary during replay.
"""
from __future__ import annotations
import numpy as np
from .scene_export import SceneSnapshot,_add_batch,_presentation_batch,weather_metadata
from . import models,pose,palette as P
from .camera import ChaseRig,CHASE_FOV_Y
from .landscape import _NATURAL,_MODELED
from ..core import blocks as B,noise as N
from ..world.biomes import BIOMES


def rectangles(labels):
    """Disjoint constant-label rectangles, preserving every occupied pixel."""
    labels=labels.copy(); height,width=labels.shape
    for u in range(height):
        while True:
            occupied=np.flatnonzero(labels[u])
            if not len(occupied): break
            v=int(occupied[0]); value=labels[u,v]
            end=v+1
            while end<width and labels[u,end]==value: end+=1
            bottom=u+1
            while bottom<height and np.all(labels[bottom,v:end]==value): bottom+=1
            labels[u:bottom,v:end]=0
            yield u,v,bottom,end,int(value)


def exact_surfaces(vox):
    """Merge only coplanar, same-material exposed faces; retain exact bounds."""
    structural=~_MODELED[vox] & (vox!=B.AIR)
    opaque=structural | (vox==B.WATER)
    triangles=[]; blocks=[]; water_tri=[]; natural_tri=[]; natural_blocks=[]
    face_area=0
    for axis in range(3):
        other=[a for a in range(3) if a!=axis]
        for index in range(vox.shape[axis]):
            here=np.take(vox,index,axis=axis)
            own=np.take(opaque,index,axis=axis)
            for sign in (-1,1):
                neighbor=index+sign
                if 0<=neighbor<vox.shape[axis]:
                    nxt=np.take(opaque,neighbor,axis=axis)
                    # Water does not hide the shoreline from underwater views.
                    visible=own & (~nxt | ((here!=B.WATER)&(np.take(vox,neighbor,axis=axis)==B.WATER)))
                else: visible=own
                labels=np.where(visible,here,0)
                face_area+=int(visible.sum())
                for u,v,uu,vv,block in rectangles(labels):
                    q=np.zeros((4,3),np.float32); q[:,axis]=index+(sign==1)
                    q[:,other[0]]=(u,uu,uu,u); q[:,other[1]]=(v,v,vv,vv)
                    normal=np.cross(q[1]-q[0],q[2]-q[0])
                    if normal[axis]*sign<0: q=q[[0,3,2,1]]
                    tri=q[[[0,1,2],[0,2,3]]]
                    if block==B.WATER: water_tri.append(tri)
                    elif _NATURAL[block]: natural_tri.append(tri); natural_blocks.extend([block,block])
                    else: triangles.append(tri); blocks.extend([block,block])
    cat=lambda x: np.concatenate(x) if x else np.empty((0,3,3),np.float32)
    return cat(natural_tri),np.array(natural_blocks),cat(triangles),np.array(blocks),cat(water_tri),face_area


def safe_camera(env):
    """Low three-quarter chase view of the traveler, clear of terrain and roofs,
    including after vertical gallery transitions."""
    feet=env.agent.pos.astype(float)
    heading=np.array((np.cos(env.agent.yaw),0.,np.sin(env.agent.yaw)))
    # Smoothed across consecutive exported frames (presentation-only state).
    rig=env.__dict__.setdefault('_presentation_chase_rig',ChaseRig())
    eye,target=rig(env.world,feet,heading,int(env.steps),obstacles=env.presentation_camera_obstacles(feet))
    return dict(eye=eye.tolist(),target=target.tolist(),fov_y=CHASE_FOV_Y)


def camera_obscures_traveler(env,camera):
    head=env.agent.pos.astype(float)+np.array((0.,1.,0.))
    eye=np.asarray(camera['eye']);target=np.asarray(camera['target'])
    delta=eye-head;distance=np.linalg.norm(delta)
    hit=env.world.raycast(head,delta/max(distance,1e-6),distance)
    if hit.hit and hit.dist<distance-.8:return True
    forward=target-eye;forward/=max(np.linalg.norm(forward),1e-6)
    right=np.cross(forward,(0.,1.,0.));right/=max(np.linalg.norm(right),1e-6)
    up=np.cross(right,forward);relative=head-eye;depth=np.dot(relative,forward)
    if depth<=.5:return True
    halfheight=depth*np.tan(np.radians(camera['fov_y'])/2)
    return abs(np.dot(relative,up))>halfheight*.75 or abs(np.dot(relative,right))>halfheight*16/9*.8


def first_person_camera(env,width=1280,height=720):
    """The traveler's own eyes: eye height, its yaw and pitch, the policy's FOV."""
    from .camera import Camera
    eye=env.agent.pos.astype(float)+np.array((0.,env.cfg.sim_cfg.eye_height,0.))
    forward=Camera(eye.astype(np.float32),float(env.agent.yaw),float(env.agent.pitch)).basis()[0].astype(float)
    # The policy camera's FOV is horizontal; Blender needs the vertical angle.
    fov_y=np.degrees(2*np.arctan(np.tan(np.radians(env.cfg.render_cfg.fov)/2)*height/width))
    return dict(eye=eye.tolist(),target=(eye+forward).tolist(),fov_y=float(fov_y))


def smooth_terrain(vox,chunk=64):
    """Natural terrain as a smooth surface (marching tetrahedra over a
    relaxed density field), computed in x slabs to bound memory.
    Level walking surfaces stay crisp while steep slopes and sky-island
    undersides relax out of stair-stepped terraces. Collision stays voxel-exact."""
    from .scene_export import _isosurface
    sx,sy,sz=vox.shape; out=[]
    for c0 in range(0,sx+1,chunk):
        c1=min(c0+chunk,sx+1)
        lo,hi=max(c0-4,0),min(c1+2,sx)
        density=_NATURAL[vox[lo:hi]].astype(np.float32)
        # Two horizontal smoothing passes remove blocky hillside & cliff facets.
        for _ in range(2):
            for axis in (0,2):
                pad=[(0,0)]*3; pad[axis]=(1,1)
                padded=np.pad(density,pad,mode='edge')
                a,b=[slice(None)]*3,[slice(None)]*3
                a[axis],b[axis]=slice(0,-2),slice(2,None)
                density=density*.64+(padded[tuple(a)]+padded[tuple(b)])*.18
        # Gentle vertical relaxation + 3D ridged crag sculpting on sloped hills
        # and sky undersides (never shifting flat walking decks at y=7, 47, 111).
        pad_y=np.pad(density,((0,0),(1,1),(0,0)),mode='edge')
        vert=density*.76+(pad_y[:,:-2,:]+pad_y[:,2:,:])*.12
        flat_band=np.zeros(sy,bool)
        for level in (7,47,111):
            if 0<=level<sy: flat_band[max(0,level-1):min(sy,level+2)]=True
        # Carve organic rocky ledges & crag relief on non-flat sloped surfaces.
        xs=np.arange(lo,hi,dtype=np.float32)[:,None,None]
        ys=np.arange(sy,dtype=np.float32)[None,:,None]
        zs=np.arange(sz,dtype=np.float32)[None,None,:]
        crag=(np.sin(xs*.21+ys*.14)*np.cos(zs*.19-ys*.11)
              +.55*np.sin((xs+zs)*.43+ys*.29)
              +.30*np.cos((xs-zs)*.77-ys*.37))*.11
        boundary=(vert>.08)&(vert<.92)
        vert=np.where(boundary,np.clip(vert+crag,0.0,1.0),vert)
        density[:,~flat_band,:]=vert[:,~flat_band,:]
        index=np.arange(c0,c1+1)-1
        slab=np.zeros((len(index),sy+2,sz+2),np.float32)
        valid=(index>=0)&(index<sx)
        slab[valid,1:-1,1:-1]=density[index[valid]-lo]
        tri=_isosurface(slab)
        if len(tri):
            tri[...,0]+=c0
            out.append(tri.astype(np.float32))
    return np.concatenate(out) if out else np.empty((0,3,3),np.float32)


def terrain_colors(vox,triangles):
    """Per-triangle colour from the block just inside the surface, as in the
    Redpine export (see ``natural_terrain_colors``)."""
    from .scene_export import natural_terrain_colors
    hi=np.array(vox.shape)-1
    return natural_terrain_colors(lambda q:vox[tuple(np.clip(np.floor(q).astype(int),0,hi).T)],triangles)


def _camera_layer(camera,levels=(8,48,112)):
    eye_y=float(camera['eye'][1])
    if eye_y<levels[0]+22: return 0
    if eye_y>levels[2]-24: return 2
    return 1


def metadata(env,width=1280,height=720,camera=None):
    camera=safe_camera(env) if camera is None else camera
    keys=P.sky_colors(env.elements.climate.time,env.elements.climate.weather)
    lights=env.presentation_lights()+[dict(pos=list(pos),color=[.24,.84,.82],power=650.,radius=1.4) for pos in env.world.meta['crystal_lights']]
    layer=_camera_layer(camera,getattr(env,'levels',(8,48,112)))
    half=max(env.world.size_x,env.world.size_z)/2
    sun_dir=keys['sun']['dir'].tolist()
    sun_col=keys['sun']['color'].tolist()
    sun_str=float(keys['sun']['intensity'])
    zenith=keys['zenith'].tolist()
    horizon=keys['horizon'].tolist()
    weather=weather_metadata(env)
    sky_strength=0.68
    clouds=0.48
    haze=dict(start=95.,distance=max(950.,half*2.2),amount=.78)
    haze_color=horizon
    haze_strength=sky_strength
    if layer==0:
        # Subterranean Depths: block exterior sky/sun/rain and enclose in cavern indigo mist.
        sun_str=0.0
        zenith=[0.014,0.018,0.042]
        horizon=[0.032,0.042,0.086]
        sky_strength=0.34
        clouds=0.0
        haze=dict(start=10.,distance=105.,amount=.96)
        haze_color=[0.032,0.040,0.078]
        haze_strength=0.34
        weather=dict(kind='clear',seconds=0.0,seed=int(env._seed))
    elif layer==2:
        # High-altitude Sky archipelago: crisper sun, cerulean zenith, sunlit cumulus banks.
        sun_str*=1.12
        sky_strength=0.74
        clouds=0.56
        haze=dict(start=120.,distance=max(1200.,half*2.6),amount=.70)
        haze_strength=sky_strength
    return dict(version=1,environment=getattr(env,'presentation_kind','rivetcliff_campaign'),seed=env._seed,
        reference_task=getattr(env,'objective',env.task),layer=layer,
        rivetcliff_pbr=dict(depths_top=float(getattr(env,'levels',(8,48,112))[0]+22),
                          sky_base=float(getattr(env,'levels',(8,48,112))[2]-28),
                          sky_top=float(getattr(env,'levels',(8,48,112))[2]+24),
                          world_bounds=[float(env.world.size_x),float(env.world.size_z)],
                          clouds=clouds),
        sky_strength=sky_strength,clouds=clouds,haze=haze,haze_color=haze_color,haze_strength=haze_strength,
        time_of_day=float(env.elements.climate.time),coordinates='Y-up, metres',size=[width,height],
        camera=camera,
        lighting=dict(direction=sun_dir,color=sun_col,strength=sun_str,sky=zenith,horizon=horizon),
        point_lights=lights,weather=weather)


def static_scene(env):
    w=env.world; vox=w.vox.copy()
    for obj in [*env.movers.values(),*env.rafts.values()]:
        for cell,value in obj['under'].items(): vox[cell]=value
    dynamic_bounds=[env.vault_gate] if env.task=='a' else [env.closure_bounds()]
    for lo,hi in dynamic_bounds: vox[tuple(slice(a,b+1) for a,b in zip(lo,hi))]=B.AIR
    scene=SceneSnapshot(metadata(env)); natural,nb,architecture,ab,water,area=exact_surfaces(vox)
    organic=getattr(env,'organic_world',False)
    if organic:
        # Smooth natural terrain and water surfaces; trails and banks read as
        # landforms rather than voxel terraces. Architecture stays exact.
        from .scene_export import _water_surface
        terrain=smooth_terrain(vox)
        scene.add('Smooth regional terrain',terrain,terrain_colors(vox,terrain),smooth=True,material='terrain',blend=True)
        held=type('World',(),{'vox':vox})()
        scene.add('All waterways',_water_surface(held),(.16,.61,.66),smooth=True,water=True)
        scene.metadata['water_volume']=True
    else:
        scene.add('Exact regional terrain',natural,P.COLOR_F[nb],material='terrain')
    scene.add('Exact architecture and regional trails',architecture,P.COLOR_F[ab],material='stone')
    if not organic:
        scene.add('All waterways',water,(.16,.61,.66),water=True)
    scene.metadata['geometry_contract']=dict(method='lossless coplanar voxel face merging',exposed_face_area=area,
        world_shape=list(vox.shape),spatial_culling=False,tree_detail=2,ground_cover_repeats=4)
    from . import rivetcliff_assets as SA
    batch=_presentation_batch(); logs=vox==B.LOG; below=np.zeros_like(logs); below[:,1:]=logs[:,:-1]
    apple_trunks={(int(t['trunk'][0]),int(t['trunk'][2])) for t in env.orchard.trees} if organic and getattr(env,'orchard',None) else set()
    trees=[]
    for x,y,z in np.argwhere(logs & ~below):
        top=int(y)
        while top<w.size_y and logs[x,top,z]: top+=1
        if top-y<2:
            batch.box((x+.5,y+.5,z+.5),(1,1,1),P.COLOR_F[B.LOG]);continue
        kind=BIOMES[int(w.biome[x,z])].tree_kind
        if organic:
            # Some stands are conifers, by a stable hash of their map region
            # (never per frame). Apple trees stay broadleaf.
            if (x,z) not in apple_trunks and N.hash_unit(np.array([x//28]),np.array([z//28]),191)[0]<.4: kind='pine'
            if y>env.levels[2]-20: kind='golden'
        elif y>env.levels[1]+6: kind='golden'
        leaves=vox[max(0,x-3):x+4,max(y,top-4):top+4,max(0,z-3):z+4]==B.LEAVES
        if not leaves.any(): kind='dead'
        pos=(x+.5,float(y),z+.5)
        SA.botanical_tree(batch,pos,top-y,kind,(int(x),int(y),int(z)),detail=2); trees.append(pos)
    for x,y,z in np.argwhere(np.isin(vox,[B.BUSH,B.COOKPOT,B.CAMPFIRE,B.CAMPFIRE_LIT,B.TORCH_WALL,B.CRYSTAL,B.VINE,B.GLASS])):
        blk=int(vox[x,y,z])
        if blk==B.CRYSTAL:
            layer=0 if y<30 else (2 if y>88 else 1)
            SA.crystal_cluster(batch,(x+.5,float(y),z+.5),(int(x),int(y),int(z)),layer=layer)
            # In the Depths, pair scattered crystals with giant bioluminescent fungi.
            if layer==0 and N.hash_unit(np.array([x]),np.array([z]),509)[0]<.55:
                ox=2.4 if (x%2==0) else -2.4
                oz=2.2 if (z%2==0) else -2.2
                mx,mz=int(np.clip(x+ox,2,w.size_x-3)),int(np.clip(z+oz,2,w.size_z-3))
                if vox[mx,int(y),mz]==B.AIR and B.SOLID[vox[mx,max(0,int(y)-1),mz]]:
                    mh=2.6+3.2*float(N.hash_unit(np.array([mx]),np.array([mz]),521)[0])
                    SA.depths_giant_mushroom(batch,(mx+.5,float(y),mz+.5),mh,(mx,int(y),mz))
        else:
            models.prop(batch,blk,(x+.5,y,z+.5),0)
    # Presentation-only Strata layer set pieces: Depths Lampwood trees & Sky underside crags.
    if organic:
        seen_sites=set()
        for sid,layer,sx_p,sz_p,elev in env.world_sites():
            if (layer,sx_p,sz_p) in seen_sites: continue
            seen_sites.add((layer,sx_p,sz_p))
            if layer==0:
                # Place a dramatic Lampwood sanctuary tree off to one side of each Depths site.
                lx,lz=int(np.clip(sx_p+14,8,w.size_x-9)),int(np.clip(sz_p-14,8,w.size_z-9))
                if not env._layer_roads[0][max(0,lx-3):lx+4,max(0,lz-3):lz+4].any():
                    SA.depths_lampwood_tree(batch,(lx+.5,float(elev),lz+.5),9.5,(sid,lx,lz))
            elif layer==2:
                SA.sky_island_underside_dressing(batch,(sx_p+.5,sz_p+.5),float(elev-1),48.0,42.0,27.0,(sid,sx_p,sz_p))
        for lx,lz in w.meta.get('depths_lampwoods',()):
            SA.depths_lampwood_tree(batch,(lx+.5,float(env.levels[0]),lz+.5),11.5,('lr-map',lx,lz))
        for cx,cz,top_y,rx,rz,depth in w.meta.get('sky_archipelago',()):
            SA.sky_island_underside_dressing(batch,(cx,cz),float(top_y),float(rx),float(rz),float(depth),('arch',cx,cz))
        from . import creatures
        dens={tuple(n.data['den']) for n in env.npcs.npcs if n.data.get('den')}
        for den in sorted(dens):
            creatures.den(batch,den,('den',int(env._seed))+tuple(np.round(den,1)))
    _add_batch(scene,batch)
    _landscape(scene,env)
    # Presentation-only Sky-layer cloud sea floating between Surface and Sky (zero shadow cast).
    if organic:
        dx,dz=env.descent_xy; vx,vz=env.vertical_xy
        holes=[(dx,dz,28.0),(dx+19,dz,28.0),(vx,vz,32.0)]
        cloud_tris,cloud_cols=SA.sky_cloud_sea_mesh((w.size_x/2,w.size_z/2),max(w.size_x,w.size_z)/2,
                                                    float(env.levels[1])+30.0,('cloud-sea',int(env.world_seed)),holes=holes)
        scene.add('Sky cloud sea',cloud_tris,cloud_cols,smooth=True,material='cloud')
    if hasattr(env, 'static_presentation_meshes'):
        architecture_batch = _presentation_batch()
        env.static_presentation_meshes(architecture_batch)
        _add_batch(scene, architecture_batch)
        scene.metadata['geometry_contract']['architecture'] = env.architecture
    # Match high-tier native ground-cover density, but keep the entire world.
    # Instance geometry in Blender instead of replicating millions of blades.
    # Biome-aware 24-variant instancing: lush Foothill meadows & wildflowers on Surface,
    # golden meadows & Sundelions on Sky, bioluminescent fungi/ferns in Depths.
    found=[]
    for start in range(0,w.size_x,32):
        sub=vox[start:start+32]; above=sub[:,1:]
        surface_or_sky=(sub[:,:-1]==B.GRASS)&~B.SOLID[above]&(above!=B.WATER)
        depths_moss=(sub[:,:-1]==B.MOSS_STONE)&~B.SOLID[above]&(above!=B.WATER)
        depths_moss[:,26:]=False
        exposed=surface_or_sky | depths_moss
        x,y,z=np.nonzero(exposed); found.append(np.stack((x+start,y,z),axis=1))
    gx,gy,gz=np.concatenate(found).T
    # Slightly sparser organic clusters in Depths so glowing flora punctuates dark slate.
    thresh=np.where(gy<26,0.72,0.12)
    keep=N.hash_unit(gx,gz,731)>thresh; gx,gy,gz=gx[keep],gy[keep],gz[keep]
    points=np.stack((gx+.5,gy+1.,gz+.5),axis=1).astype(np.float32)
    points=np.repeat(points,4,axis=0); py_rep=np.repeat(gy,4); px_rep=np.repeat(gx,4); pz_rep=np.repeat(gz,4)
    i=np.arange(len(points))
    points[:,0]+=(N.hash_unit(i,i,84)-.5)*.8;points[:,2]+=(N.hash_unit(i,i,32)-.5)*.8
    u=N.hash_unit(i,i,12)
    # Assign biome variant range by world layer and mainland region:
    # 0..7 surface meadow+flowers, 8..9 dry highland, 10..11 marsh reeds, 12..19 golden sky, 20..23 depths flora.
    variants=np.floor(u*8).astype(np.int32).clip(0,7)
    # Surface highland dry patches (NE shelf / SE greywall) & SW reedmere marsh
    u_norm=px_rep/max(float(w.size_x),1.0); v_norm=pz_rep/max(float(w.size_z),1.0)
    dry_zone=(py_rep>=26)&(py_rep<=env.levels[2]-18)&(((u_norm>0.74)&(v_norm<0.42))|(py_rep>env.levels[1]+10))
    marsh_zone=(py_rep>=26)&(py_rep<=env.levels[1]+2)&(u_norm<0.32)&(v_norm>0.62)
    variants=np.where(dry_zone&(u>0.45),8+np.floor(u*2).astype(np.int32).clip(0,1),variants)
    variants=np.where(marsh_zone&(u>0.40),10+np.floor(u*2).astype(np.int32).clip(0,1),variants)
    sky_mask=py_rep>env.levels[2]-18
    variants=np.where(sky_mask,12+np.floor(u*8).astype(np.int32).clip(0,7),variants)
    depths_mask=py_rep<26
    variants=np.where(depths_mask,20+np.floor(u*4).astype(np.int32).clip(0,3),variants)
    scene.metadata['geometry_contract'].update(trees=len(trees),grass_instances=len(points))
    return scene,points,variants


def _landscape(scene,env):
    """Presentation-only horizon ridges and surface set pieces (see dressing)."""
    from . import dressing
    from .scene_export import _add_ridges
    w=env.world; half=max(w.size_x,w.size_z)/2; center=(w.size_x/2,w.size_z/2); ground=float(env.levels[1])
    # The shared Rivetcliff world keeps one horizon for every task and run.
    ridge_id=('rivetcliff-world',int(env.world_seed)) if getattr(env,'shared_world',False) else (type(env).__name__,int(env._seed))
    _add_ridges(scene,('rivetcliff',)+ridge_id+(w.size_x,w.size_z),
        [dict(center=center,half_extent=half,inner_gap=4,depth=half*1.6,floor=ground-4,peak=ground+150,gaps=False),
         dict(center=center,half_extent=half,inner_gap=half*1.9,depth=half*2.6,floor=ground-10,peak=ground+380,gaps=False,snow=ground+300)])
    layout=dressing.rivetcliff_campaign_layout(env)
    batch=_presentation_batch()
    everywhere=np.array((center[0],ground,center[1]))
    dressing.emit_pieces(layout,batch,everywhere,np.array((1.,0,0)),max_distance=1e9,near_detail=1e9,tufts_within=1e9)
    _add_batch(scene,batch)
    scene.add_texture('ground_detail',layout.mask_image,**layout.mask)
    scene.metadata['haze']=dict(start=90.,distance=max(900.,half*2.2),amount=.8)
    scene.metadata['presentation_landscape']=dict(scene.metadata.get('presentation_landscape',{}),**dressing.layout_summary(layout))
    scene.metadata['geometry_contract']['presentation_landscape']='horizon ridges and surface set pieces; no collision, not observed'


def dynamic_scene(env,first_person=False):
    """Replay-state meshes. ``first_person`` views from the traveler's eyes and
    omits its own body; every material then gets a slot (possibly empty) in a
    fixed order, because the Blender replay loader keys meshes by slot index."""
    camera=first_person_camera(env) if first_person else None
    scene=SceneSnapshot(metadata(env,camera=camera)); batch=_presentation_batch()
    env.presentation_meshes(batch)
    # Lifts and platforms draw crafted Depot hover-decks in presentation_meshes;
    # keep the legacy plank deck only for non-organic runs.
    if not getattr(env,'organic_world',False):
        for obj in env.movers.values():
            if obj['under']: batch.box(obj['pos']+(.5,-.5,.5),(3,1,3),P.COLOR_F[B.PLANK])
    bounds=[env.vault_gate] if env.task=='a' else [env.closure_bounds()]
    for lo,hi in bounds:
        for x in range(lo[0],hi[0]+1):
            for y in range(lo[1],hi[1]+1):
                for z in range(lo[2],hi[2]+1):
                    block=env.world.get(x,y,z)
                    if B.SOLID[block]: batch.box((x+.5,y+.5,z+.5),(1,1,1),P.COLOR_F[block])
    _add_batch(scene,batch)
    if first_person:
        from open_world_bench.render.meshes import MATERIAL_NAMES
        names=['Characters and props: '+name for name in MATERIAL_NAMES]
        by_name={mesh['name']:mesh for mesh in scene.meshes}
        if len(by_name)!=len(scene.meshes) or set(by_name)-set(names): raise RuntimeError('Unexpected dynamic mesh slots')
        empty=lambda name,material: dict(name=name,triangles=np.empty((0,3,3),np.float32),colors=np.empty((0,3),np.float32),
            normals=np.empty((0,3,3),np.float32),emission=np.empty(0,np.float32),smooth=False,water=False,material=material)
        scene.meshes=[by_name.get(name) or empty(name,material) for name,material in zip(names,MATERIAL_NAMES)]
        scene.metadata['view']='first_person'
        return scene
    character=models.ModelBatch(); character.presentation_detail=True   # the finer traveler: presentation only
    if not getattr(env,'organic_world',False):
        models.traveler(character,env.agent.pos,env.agent.yaw,phase=env.agent.distance_travelled*2.5,gliding=env.agent.gliding,pose=pose.of(env))
        _add_batch(scene,character)
        return scene
    # Creatures near the camera, the horse and rider, and apples. Every
    # material keeps a fixed slot (possibly empty): the replay loader keys
    # dynamic meshes by slot, and creatures come and go between frames.
    from . import creatures
    focus=np.asarray(scene.metadata['camera']['eye'],float)
    living=[e for e in env.npcs.render_list(focus,radius=160.0)]
    night=bool(env.elements.climate.is_night)
    seat=creatures.emit(character,living,float(env.elapsed),night=night)
    if env.riding is not None and env.riding.mounted and seat is not None:
        creatures.rider(character,seat[0],seat[1],np.array(models.FREIGHT_COAT)/255,env.agent.distance_travelled,fine=True)
    else:
        models.traveler(character,env.agent.pos,env.agent.yaw,phase=env.agent.distance_travelled*2.5,gliding=env.agent.gliding,pose=pose.of(env))
    if env.orchard is not None:
        for tree in env.orchard.trees:
            if tree['apples'] and np.linalg.norm(np.asarray(tree['trunk'])-focus)<160:
                creatures.apples_on_tree(character,tree,tree['apples'])
    for item in env.gameplay.render_list():
        if item.get('item')=='apple': creatures.apple(character,np.asarray(item['pos'])-(0,.45,0))
    _add_batch(scene,character)
    from open_world_bench.render.meshes import MATERIAL_NAMES
    merged={}
    for mesh in scene.meshes:
        if mesh['name'] in merged:
            m=merged[mesh['name']]
            for key in ('triangles','colors','normals','emission'):
                m[key]=np.concatenate([m[key],mesh[key]])
        else: merged[mesh['name']]=dict(mesh)
    empty=lambda name,material: dict(name=name,triangles=np.empty((0,3,3),np.float32),colors=np.empty((0,3),np.float32),
        normals=np.empty((0,3,3),np.float32),emission=np.empty(0,np.float32),smooth=False,water=False,material=material)
    names=['Characters and props: '+name for name in MATERIAL_NAMES]
    extra=[n for n in merged if n not in names]
    if extra: raise RuntimeError(f'Unexpected dynamic mesh slots: {extra}')
    scene.meshes=[merged.get(name) or empty(name,material) for name,material in zip(names,MATERIAL_NAMES)]
    sun=float(P.sky_colors(env.elements.climate.time)['sun']['elevation'])
    if sun<.08 and scene.metadata.get('layer',1)!=0:
        k=float(np.clip((.08-sun)/.25,0,1))
        scene.metadata['night_grade']=dict(moon=1+2.2*k,sky=1+3.2*k,exposure=.55*k)
    return scene


def grass_prototypes():
    from . import rivetcliff_assets as SA
    scene=SceneSnapshot(dict(version=1))
    for k in range(24):
        batch=SA.ground_cover_prototype(k)
        before=len(scene.meshes);_add_batch(scene,batch)
        for mesh in scene.meshes[before:]: mesh['name']=f'Grass variant {k:02}'
    return scene
