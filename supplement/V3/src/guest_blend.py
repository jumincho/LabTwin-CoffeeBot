"""Blender animation for the non-robot actors. No procedural access to robot or cup keys."""
import bpy,sys,os,json,numpy as np,hashlib
from pathlib import Path
from mathutils import Matrix
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blender_take import make,make_group,animate,drive,mat,B
def rgb(hex):
    a=np.array([int(str(hex)[i:i+2],16) for i in (0,2,4)])/255.
    return np.where(a<.04045,a/12.92,((a+.055)/1.055)**2.4)
def textile(name,tone,rough,metal,kind,folder,slot):
    m=mat(name,rgb(tone),rough,metal)
    n=m.node_tree.nodes;wire=m.node_tree.links.new
    bs=n.get('Principled BSDF')
    def plug(node,x,y=0):
        t=n.new('ShaderNode'+node);t.location=(x,y);return t
    if kind=='face':
        pic=plug('TexImage',-865,110)
        pic.image=bpy.data.images.load(str(folder/f'face{slot}.png'),check_existing=False)
        pic.image.colorspace_settings.name='Non-Color'
        pic.image.pack()
        gain=plug('VectorMath',-540,120)
        gain.operation='MULTIPLY_ADD';gain.inputs[1].default_value=(.842,.548,.361);gain.inputs[2].default_value=(.017,.012,.008)
        wire(pic.outputs['Color'],gain.inputs[0]);wire(gain.outputs[0],bs.inputs['Base Color'])
        bs.inputs['Subsurface Weight'].default_value=.054
        bs.inputs['Subsurface Scale'].default_value=.002
    elif kind in ['pants','shirt','knit']:
        bs.inputs['Sheen Weight'].default_value=.21
        bs.inputs['Sheen Roughness'].default_value=.66
        uv=plug('TexCoord',-1030,30)
        grain=plug('TexNoise',-799,0)
        wire(uv.outputs['UV'],grain.inputs['Vector'])
        grain.inputs['Scale'].default_value=395 if kind=='shirt' else 245
        grain.inputs['Detail'].default_value=1.77
        bump=plug('Bump',-414,0)
        bump.inputs['Strength'].default_value=.3
        bump.inputs['Distance'].default_value=.00035
        wire(grain.outputs['Fac'],bump.inputs['Height']);wire(bump.outputs['Normal'],bs.inputs['Normal'])
    elif kind=='eye':
        c=plug('Attribute',-383,64);c.attribute_name='Eyes';wire(c.outputs['Color'],bs.inputs['Base Color'])
    elif kind=='hair':bs.inputs['Sheen Weight'].default_value=.12
    return m
def group_skin(ob,w,i,names):
    # Baking all four weights to independent bone influences avoids any mesh keyframes.
    groups=[ob.vertex_groups.new(name=str(name)) for name in names]
    ag=np.zeros((len(w),len(names)),'f')
    for j in range(w.shape[1]):np.add.at(ag,(np.arange(len(w)),i[:,j]),w[:,j])
    for k,x in enumerate(ag.T):
        group=groups[k]
        if x.max()==0:continue
        rigid=np.flatnonzero(x==1.)
        if len(rigid):group.add(rigid.tolist(),1.,'REPLACE')
        for j in np.flatnonzero((x>0.)&(x!=1.)):
            group.add([int(j)],float(x[j]),'REPLACE')
def load_part(g,arm,data,j,k,m):
    a=lambda key:data[str(j)+'_'+key]
    vertices=a('vertices');faces=a('faces');loops=a('corners')
    name=arm.name+' · '+k+'.%02d'%j
    mesh=bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices));mesh.vertices.foreach_set('co',vertices.reshape(-1))
    mesh.loops.add(len(loops));mesh.loops.foreach_set('vertex_index',loops.astype('i',copy=False))
    mesh.polygons.add(len(faces));mesh.polygons.foreach_set('loop_start',np.r_[0,faces.cumsum()[:-1]].astype('i'))
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),dtype=np.bool_))
    mesh.update(calc_edges=True)
    if str(j)+'_uv' in data:
        uv=mesh.uv_layers.new(name='Texture')
        uv.data.foreach_set('uv',a('uv').ravel())
    if k=='eye':
        col=mesh.color_attributes.new(name='Eyes',type='FLOAT_COLOR',domain='POINT')
        x,y,z=vertices.T
        d=np.hypot(x-.5*(x.min()+x.max()),z-.5*(z.min()+z.max()))
        shade=np.tile(np.float32([.65,.66,.625,1.]),(len(x),1))
        shade[d<.00556,:3]=[.061,.043,.032];shade[d<.0026,:3]=[.005,.004,.006]
        col.data.foreach_set('color',shade.ravel())
    mesh.materials.append(m)
    ob=make(g,name,mesh,arm)
    group_skin(ob,a('weights'),a('indices'),data['names'])
    mod=ob.modifiers.new('Skin','ARMATURE');mod.object=arm;mod.use_vertex_groups=True
    return ob
def rig(g,p,armname):
    arm=make(g,armname,bpy.data.armatures.new(armname))
    bpy.context.view_layer.objects.active=arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for joint,origin in zip(p['names'],p['rest']):
        b=arm.data.edit_bones.new(str(joint))
        b.head=origin;b.tail=origin+np.array([0.,.077,0.])
        b.use_deform=True
    bpy.ops.object.mode_set(mode='POSE')
    for j,name in enumerate(p['names']):
        bb=arm.pose.bones[str(name)]
        bb.rotation_mode='QUATERNION'
        M=np.asarray(bb.bone.matrix_local)
        assert np.max(np.abs(M[:3,:3]-np.eye(3)))<1e-6
        # Supply a key at every source time where motion capture is active.
        ix=np.searchsorted(p['ticks'],np.arange(len(p['root'])),side='right')-1
        v=p['change'][ix,j]
        r=v[:,[6,3,4,5]].copy()
        flips=np.where((r[1:]*r[:-1]).sum(1)<0.,-1.,1.)
        r[1:]*=flips.cumprod()[:,None]
        drive(arm,bb.path_from_id('location'),v[:,:3]);drive(arm,bb.path_from_id('rotation_quaternion'),r)
    bpy.ops.object.mode_set(mode='OBJECT');arm.select_set(False)
    arm.scale=(float(p['factor']),)*3
    arm.data.display_type='STICK'
    animate(arm,p['root'])
    return arm
def put(sc,g,p,folder,slot):
    desc=('Seated' if bool(p['seat']) else 'Passing')+' %02d'%(slot+1)
    arm=rig(g,p,desc)
    colors=dict(phone='212338',hair='291C19',eye='382725',face='D19A79',specs='312D35',shoe='282930',
                 shirt=p['kit'][0],knit=p['kit'][0],pants=p['kit'][1])
    palette={};nodes=[]
    for j,k in enumerate(p['kinds']):
        k=str(k)
        if k not in palette:
            rough=.56 if k=='face' else .37 if k in ['hair','shoe','phone'] else .16 if k=='eye' else .71
            palette[k]=textile(desc+' · '+k,colors[k],rough,.28 if k in ('specs','phone') else 0.,k,folder,slot)
        nodes.append(load_part(g,arm,p,j,k,palette[k]))
    if os.getenv('MATERIAL_PASS')=='2':
        from cast_finish import look
        look(sc,p,nodes,slot)
    sc.frame_set(1)
    dev=[];root=[]
    for t,f in enumerate(p['verify_at']):
        sc.frame_set(int(f)+1)
        dg=bpy.context.evaluated_depsgraph_get()
        root.append(np.linalg.norm(np.array(arm.matrix_world.translation)-p['root'][f,:3]))
        for j,ob in enumerate(nodes):
            x=ob.evaluated_get(dg).data.vertices
            xyz=np.array([x[int(i)].co for i in p[str(j)+'_probe']])
            dev.extend(np.linalg.norm(xyz-p[str(j)+'_test'][t],axis=1))
    print('SKIN',desc,'points',len(dev),'max_m',float(max(dev)),float(max(root)),flush=True)
    assert max(dev)<1.e-5 and max(root)<.000005
def cast(sc,rec,tag):
    folder=B/'records'/('guests_'+tag)
    manifest=folder/'manifest.json'
    if not manifest.is_file():
        if os.environ.get('CAST')=='required':raise RuntimeError('Missing guest export for '+tag)
        return
    a=json.loads(manifest.read_text());assert int(rec['uid'])==a['uid']
    assert a['source']==hashlib.sha256((B/'records'/('take_'+tag+'.npz')).read_bytes()).hexdigest()
    g=make_group('07   People    /    motion capture')
    for item in a['actors']:
        slot=item['slot'];f=folder/f'person{slot}.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256']
        with np.load(f,allow_pickle=False) as d:p={k:d[k] for k in d.files}
        assert np.array_equal(p['root'][:,:2],rec['actors'][:,2*slot:2*slot+2])
        put(sc,g,p,folder,slot)
    sc['cast_count']=len(a['actors'])
    sc['cast_note']='Measured centres at 50 Hz. Mocap passes only visualize the human actors. Collision geometry is tracked separately.'
    print('GUEST ANIMATIONS',sc['cast_count'],flush=True)
if __name__=='__main__':
    tag=sys.argv[sys.argv.index('--')+1]
    with np.load(B/'records'/('take_'+tag+'.npz')) as a:r={k:a[k] for k in a.files}
    cast(bpy.context.scene,r,tag)
