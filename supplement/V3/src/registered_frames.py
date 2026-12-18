"""Cycles rendering with the measured static, ray-indexed triangle meshes.
Use only training photos, never a held-out view. This renderer is downstream of Isaac.
"""
import bpy,sys,os,json,hashlib,struct
import numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'src'))
import blender_frames as bf
from blender_take import setup,make_group,make
ROOT=B/'web/survey'
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(index):
    f=next(q for q in json.loads((ROOT/'lenses.json').read_text()) if q['i']==index)
    path=ROOT/f'S{index:03d}.bin'
    photo=ROOT/f'S{index:03d}.jpg'
    assert filehash(path)==f['depth'] and filehash(photo)==f['image']
    raw=path.read_bytes()
    w,h,e,n=struct.unpack_from('<IIII',raw)
    k=w*h
    D=np.frombuffer(raw,'<u2',k,16)*.00025
    a=np.frombuffer(raw,'u1',k,16+2*k)
    first=16+((k*3+3)//4)*4
    special=np.frombuffer(raw,'<u4',e,first)
    xyz=np.frombuffer(raw,'<f4',e*3,first+e*4).reshape(-1,3)
    px,py=(np.arange(k)%w+.5)/w,(np.arange(k)//w+.5)/h
    uv=np.c_[px,1.-py]
    C=np.array(f['pose']);K=np.array(f['k'])
    rays=np.c_[px*f['w'],py*f['h'],np.ones(k)]@np.linalg.inv(K).T@C[:3,:3].T
    p=C[:3,3]+rays*D[:,None]
    p[a&12>0,2]=.00013;p[special]=xyz
    left,right=np.flatnonzero(a&1),np.flatnonzero(a&2)
    t=np.vstack((np.c_[left,left+w,left+1],np.c_[right+w,right+w+1,right+1]))
    assert len(t)==n==f['rendered'] and t.max()<k
    floor=((a[t]&4)>0).all(1)
    # Use the calibrated physical plane for all floor receivers.
    shot=np.unique(t);proj=(p[shot]-C[:3,3])@C[:3,:3]@K.T
    pp=np.c_[px[shot]*f['w'],py[shot]*f['h']]
    err=np.linalg.norm(proj[:,:2]/proj[:,2,None]-pp,axis=1)
    print('MEAS',index,'faces',len(t),'points',len(shot),'cals',np.percentile(err,[50,90,99,100]).tolist(),flush=True)
    return f,photo,C,K,p,uv,t,floor
def surface(name,photo,sc,floor):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    nodes=m.node_tree.nodes;link=m.node_tree.links.new
    nodes.clear()
    def add(name,x,y):
        a=nodes.new('ShaderNode'+name);a.location=(x,y);return a
    tex=add('TexImage',-720,50);tex.image=photo
    tex.interpolation='Linear';tex.extension='EXTEND'
    tx=add('TexCoord',-940,50);link(tx.outputs['UV'],tex.inputs['Vector'])
    value=tex.outputs['Color']
    if floor:
        ao=add('AmbientOcclusion',-370,220)
        ao.inputs['Distance'].default_value=.416;ao.samples=3
        ao.only_local=False
        # The metric camera surface must not cast a shadow of itself.
        mod=add('MixRGB',-144,60);mod.blend_type='MULTIPLY'
        mod.inputs[0].default_value=.82
        link(value,mod.inputs[1]);link(ao.outputs['AO'],mod.inputs[2])
        value=mod.outputs[0]
    source=add('Emission',46,85)
    link(value,source.inputs['Color'])
    source.inputs['Strength'].default_value=2.**(-sc.view_settings.exposure)
    out=add('OutputMaterial',279,93)
    link(source.outputs[0],out.inputs['Surface'])
    return m
def asset(name,g,p,t,uv,mat):
    ii,tri=np.unique(t.flatten(),return_inverse=True)
    me=bpy.data.meshes.new(name)
    me.vertices.add(len(ii));me.vertices.foreach_set('co',np.ascontiguousarray(p[ii],'f').ravel())
    me.loops.add(t.size);me.loops.foreach_set('vertex_index',np.ascontiguousarray(tri,'i').ravel())
    me.polygons.add(len(t));me.polygons.foreach_set('loop_start',np.arange(0,t.size,3,dtype='i'))
    me.update(calc_edges=True)
    layer=me.uv_layers.new(name='Calibrated rays')
    layer.data.foreach_set('uv',np.ascontiguousarray(uv[t.ravel()],'f').ravel())
    me.materials.append(mat)
    ob=make(g,name,me)
    for k in ('diffuse','glossy','transmission','volume_scatter','shadow'):
        setattr(ob,'visible_'+k,False)
    return ob
def visible_static(sc,sensor):
    # Static panels continue to illuminate the physical objects. The recorded mesh
    # provides the camera-visible material, leaving the opening and the chair movable.
    for o in sc.collection.objects:
        if o.type not in ('MESH','FONT','CURVE','CURVES','SURFACE'):continue
        chain=[x.name.lower() for x in (o,*o.parent_recursive)] if hasattr(o,'parent_recursive') else []
        a=o
        while a is not None and not hasattr(o,'parent_recursive'):
            chain.append(a.name.lower());a=a.parent
        c=' '.join(chain)
        keep=any(k in c for k in ('door_a','west_hall','corridor','threshold','jamb','retractable','entry_rail','wall_system','vinyl_floor','door_jamb'))
        if sensor==5:keep|=any(s in c for s in ('beverage','hopper','appliance','brew','led','key_','machine','spout','coffee','decal','load'))
        if not keep:
            o.visible_camera=False
            if 'recycling' in c or 'printers' in c:
                o.hide_render=True
        if sensor in (3,166,167) and 'wall_system' in c and 'west_hall' not in c:
            o.visible_camera=False
def corridor(sc,g,im,C,K,f,index):
    """Unphotographed hall beyond the threshold. Architectural finishes only."""
    from mathutils import Vector
    # Leave the operational hinge and all trajectory keys unchanged.
    def block(label,center,size,shade):
        a=np.array(center);r=.5*np.array(size)
        pts=[a+r*np.array([x,y,z]) for z in (-1.,1.) for y in (-1.,1.) for x in (-1.,1.)]
        me=bpy.data.meshes.new(label)
        me.from_pydata(pts,[],[(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)])
        me.materials.append(shade)
        ob=make(g,label,me)
        bevel=ob.modifiers.new('Corner','BEVEL');bevel.width=.0025;bevel.segments=3
        return ob
    def paint(name,col,rough=.55):
        p=bpy.data.materials.new(name);p.use_nodes=True
        s=p.node_tree.nodes.get('Principled BSDF')
        s.inputs['Base Color'].default_value=(*col,1.);s.inputs['Roughness'].default_value=rough
        return p
    mat=paint('Hall · eggshell',(.67,.651,.595),.78)
    silver=paint('Hall · edge',(.46,.47,.472),.32)
    charcoal=paint('Hall · plinth',(.074,.066,.054),.64)
    leaf=bpy.data.objects['Door_leaf']
    leaf.data.materials.clear();leaf.data.materials.append(paint('Door · neutral',(.264,.276,.284),.456))
    for o in ('West_hall_backing','West_hall_ceiling'):
        if o in bpy.data.objects:
            sh=bpy.data.objects[o].data.materials
            sh.clear();sh.append(mat)
    block('Hall · base',(-2.173,6.46,.071),(.034,3.49,.141),charcoal)
    block('Hall · rail',(-2.126,6.52,.9),(.088,3.49,.084),silver)
    block('Hall · lower edge',(-2.125,6.52,.857),(.062,3.49,.013),charcoal)
    for x,y,watts,edge in [(-1.23,6.48,104,1.23),(-.42,7.61,42,.83)]:
        d=bpy.data.lights.new('Corridor fluorescent','AREA')
        d.shape='RECTANGLE';d.size=.43;d.size_y=edge;d.energy=watts;d.color=(.934,.976,1.)
        ob=make(g,d.name,d);ob.location=(x,y,2.546)
        block('Hall · panel',(x,y,2.568),(.452,edge+.08,.021),mat)
    sc['hall']='No photographs beyond the door. The lighting and railing are modeled. Geometry of the moving door is unchanged.'
def calibrated(index,C):
    fit=json.loads((B/'Twin/entrance_fit.json').read_text())
    s=fit['scale'];m=np.eye(3);m[:2,:2]=fit['rotation']
    T=C.copy()
    T[:3,3]=s*(C[:3,3]-[0.,0.,fit['raw_floor']])@m.T+np.r_[fit['offset'],0.]
    T[:3,:3]=m@C[:3,:3]
    return T,s,m
def align_aperture(f,C,K,p,uv,t,floor):
    # Fit one rigidly oriented, uniformly scaled coordinate frame to surveyed jambs.
    # This operation is independent of robot poses and trial outcomes.
    w,h=f['raster']
    T,s,M=calibrated(f['i'],C)
    cam=T[:3,3]
    fxy=np.c_[uv[:,0]*f['w'],(1.-uv[:,1])*f['h'],np.ones(len(p))]
    direction=fxy@np.linalg.inv(K).T@T[:3,:3].T
    verts=cam+s*(p-C[:3,3])@M.T
    assert np.max(np.abs(M[:2]@M[:2].T-np.eye(2)))<1.e-6
    plane=(.083-cam[0])/direction[:,0]
    mat=(.000135-cam[2])/np.where(np.abs(direction[:,2])<.00001,.00001,direction[:,2])
    mat[mat<0]=1.e6
    plane[plane<0]=1.e6
    image=cam+direction*np.minimum(mat,plane)[:,None]
    occupied=np.zeros(len(p),bool);occupied[t]=True
    ground=np.zeros(len(p),bool);ground[t[floor]]=True
    ground|=(p[:,2]>=.00010)&(p[:,2]<.00016)
    verts[ground]=cam+direction[ground]*mat[ground,None]
    # The original ray-indexed layer omits a rectangular safety envelope for both hinges.
    # Fill the static part of that envelope using a plane and the matched paving.
    # Keep actual foreground objects, including the coat rail and chair, intact.
    X,Y,Z=image.T
    sample=cam+direction*plane[:,None]
    fringe=(Y>4.99)&(Y<7.61)&(Z<2.246)&(Z>=-.001)&(X<.97)
    floor_plane=(mat<plane)
    clear=~occupied|(verts[:,0]<.63)|ground
    far_wall=(X<.103)&(Z>.002)&(Z<2.68)&(Y>0.)&(Y<11.6)
    restore=(clear&fringe)|(~occupied&far_wall)
    verts[restore]=image[restore];ground[restore]=floor_plane[restore]
    hole=(sample[:,1]>6.249)&(sample[:,1]<7.142)&(sample[:,2]>-.0002)&(sample[:,2]<2.048)&~floor_plane
    keep=(occupied|restore)&~(restore&hole)
    b=np.arange(len(p)).reshape(h,w)[:-1,:-1].ravel()
    tri=np.vstack((np.c_[b,b+w,b+1],np.c_[b+w,b+w+1,b+1]))
    valid=keep[tri].all(1)
    original=np.zeros((2,len(p)),bool)
    original[(t[:,1]==t[:,0]+1).astype('i'),np.minimum(t[:,0],t[:,2]-1)]=True
    mask=np.concatenate([original[0,b],original[1,b]])
    out=tri[valid&(mask|restore[tri].any(1))]
    assert len(out)>len(t)*.92
    print('MEAS FIT',f['i'],len(t),len(out),int(restore.sum()),int(hole.sum()),flush=True)
    return T,verts,out,ground[out].all(1)
def doorface(sc,g):
    path=ROOT/'S003.jpg'
    view=next(d for d in json.loads((ROOT/'lenses.json').read_text()) if d['i']==3)
    assert filehash(path)==view['image']
    C,s,M=calibrated(3,np.array(view['pose']))
    K=np.array(view['k'])
    im=bpy.data.images.load(str(path),check_existing=True)
    if os.environ.get('SAVE_MEAS') and not im.packed_file:im.pack()
    parent=bpy.data.objects['Door_A_____hinge']
    for x in ('Access_rules','Safety_manual','Service_notice'):
        if x in bpy.data.objects:bpy.data.objects[x].visible_camera=False
    # Printed region from view 003. Its rigid parent is the measured moving leaf.
    c0=sc.frame_current;sc.frame_set(1)
    a=np.indices((64,56));y=6.301+a[1].ravel()*.789/55.;z=1.024+a[0].ravel()*.987/63.
    xyz=np.c_[np.full_like(y,.092),y,z]
    p=(xyz-C[:3,3])@C[:3,:3]@K.T
    uv=np.c_[p[:,0]/p[:,2]/view['w'],1.-p[:,1]/p[:,2]/view['h']]
    b=np.arange(len(y)).reshape(64,56)[:-1,:-1].flatten()
    faces=np.vstack((np.c_[b,b+1,b+56],np.c_[b+1,b+57,b+56]))
    m=surface('Survey · signage',im,sc,False)
    o=asset('Moving placards',g,xyz,faces,uv,m)
    o.parent=parent;o.matrix_parent_inverse=parent.matrix_world.inverted()
    o.visible_shadow=False
    # Measured kick panel edge is a rail bonded to the leaf.
    rail=make(g,'Brushed aluminium strip',bpy.data.meshes.new('Sill'))
    y0,y1=6.283,7.109
    rail.data.from_pydata([(x,y,z) for z in (1.014,1.032) for y in (y0,y1) for x in (.089,.098)],[],[(0,2,3,1),(4,5,7,6),(0,1,5,4),(1,3,7,5),(3,2,6,7),(2,0,4,6)])
    mat=bpy.data.materials.new('Door rail');mat.use_nodes=True
    q=mat.node_tree.nodes.get('Principled BSDF')
    q.inputs['Base Color'].default_value=(.34,.345,.37,1.);q.inputs['Roughness'].default_value=.33;q.inputs['Metallic'].default_value=.26
    rail.data.materials.append(mat)
    bev=rail.modifiers.new('Satin corner','BEVEL');bev.width=.002;bev.segments=3
    rail.parent=parent;rail.matrix_parent_inverse=parent.matrix_world.inverted()
    # From the hallway the solid door leaf naturally occludes these signs.
    sc.frame_set(c0)
def install(sc,index,tag):
    f,path,C,K,p,uv,t,floor=read(index)
    if index in (3,166,167):C,p,t,floor=align_aperture(f,C,K,p,uv,t,floor)
    g=make_group('10   Image-based reconstruction   /   S%03d'%index)
    visible_static(sc,index)
    sc.view_settings.view_transform='Standard'
    sc.view_settings.look='None';sc.view_settings.exposure=float(os.getenv('GAIN','-1.88'))
    sc.view_settings.gamma=1.
    sc.render.resolution_x=int(f['w']);sc.render.resolution_y=int(f['h'])
    sc.render.film_transparent=False
    im=bpy.data.images.load(str(path),check_existing=True)
    im.colorspace_settings.name='sRGB'
    if index in (3,166,167):
        if not sc.get('hinge_right'):
            corridor(sc,g,im,C,K,f,index)
            doorface(sc,g)
    for k,mask in enumerate((~floor,floor)):
        if not mask.any():continue
        name=('Survey · Interior','Survey · Paving')[k]
        ob=asset(name,g,p,t[mask],uv,surface(name,im,sc,k==1))
        ob['surface_digest']=f['depth'];ob['view_index']=index
    cam=make(g,'Take · Measured %03d'%index,bpy.data.cameras.new('Registered optical centre'))
    cam.data.type='PERSP';cam.data.lens=float(K[0,0]*36./f['w']);cam.data.sensor_width=36.
    cam.data.sensor_fit='HORIZONTAL';cam.data.clip_start=.05;cam.data.clip_end=100.
    cam.data.dof.use_dof=False
    cam.data.lens*=float(os.getenv('MEASURE_ZOOM','1.040' if index>=6 else '1.0'))
    # CV camera coordinates right/down/forward to Blender right/up/backward.
    cam.matrix_world=Matrix((C@np.diag([1.,-1.,-1.,1.])).tolist())
    sc.timeline_markers.clear()
    m=sc.timeline_markers.new('Registration S%03d'%index,frame=1);m.camera=cam
    sc.camera=cam
    sc['measured_lens']=index;sc['survey_depth']=f['depth']
    sc['survey_image']=f['image']
    if os.environ.get('SAVE_MEAS'):
        if not im.packed_file:im.pack()
        out=B/'visual'/('Registered_%s_%03d.blend'%(tag,index))
        assert not out.exists()
        sc.frame_set(3750)
        bpy.ops.file.pack_all()
        for obj in bpy.data.images:
            if obj.source=='FILE' and not obj.packed_file:raise ValueError(obj.name)
        sc.render.filepath='//frames/Survey_'+tag+'_'
        bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
    return sc
if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    index=int(args.pop(0))
    def registered(x,tag):return install(setup(x,tag),index,tag)
    bf.setup=registered
    bf.main(args)
