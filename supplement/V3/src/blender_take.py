"""Create native editable Blender animation channels from lossless Isaac Lab samples."""
from pathlib import Path
import sys,os,bpy,time,json,struct,hashlib
import numpy as np
from mathutils import Vector,Matrix,Quaternion
B=Path(__file__).resolve().parents[1]
def make_group(name):
    g=bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(g)
    return g
def make(g,name,data=None,parent=None):
    o=bpy.data.objects.new(name,data)
    if data is None:o.empty_display_type='PLAIN_AXES';o.empty_display_size=.019
    g.objects.link(o)
    if parent is not None:o.parent=parent
    return o
def mat(name,color,r=.38,m=.1):
    a=bpy.data.materials.get(name)
    if a:return a
    a=bpy.data.materials.new(name);a.use_nodes=True
    c=[max(0.,float(i)) for i in color];bs=a.node_tree.nodes.get('Principled BSDF')
    a.diffuse_color=(*c,1.)
    for k,v in [('Base Color',(*c,1.)),('Roughness',r),('Metallic',m)]:bs.inputs[k].default_value=v
    return a
def mesh(g,name,v,f,material,parent=None,smooth=False):
    data=bpy.data.meshes.new(name)
    data.from_pydata(v.tolist(),[],f.tolist() if isinstance(f,np.ndarray) else f)
    data.materials.append(material);data.update()
    obj=make(g,name,data,parent)
    if smooth:
        # Retain the hard edges of the machining and gripper pads.
        data.set_sharp_from_angle(angle=.62)
        data.polygons.foreach_set('use_smooth',np.ones(len(data.polygons),dtype=np.bool_))
    return obj
def drive(o,k,array,constant=False):
    assert np.isfinite(array).all()
    n=len(array)
    arr=np.array(array,np.float32).reshape(n,-1)
    ad=o.animation_data_create()
    if not ad.action:ad.action=bpy.data.actions.new(name=o.name+' · measured')
    action=ad.action;columns=np.empty((n,2),'f')
    columns[:,0]=np.arange(1,n+1)
    for i in range(arr.shape[1]):
        fc=action.fcurves.new(data_path=k,index=i)
        q=fc.keyframe_points
        q.add(n);columns[:,1]=arr[:,i]
        q.foreach_set('co',columns.ravel())
        ip='CONSTANT' if constant else 'LINEAR'
        code=bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items[ip].value
        q.foreach_set('interpolation',np.full(n,code,np.int32))
        fc.update()
    # Explicitly bind the legacy action slot on Blender 4.5.
    if hasattr(ad,'action_slot') and ad.action_slot is None and len(action.slots):ad.action_slot=action.slots[0]
def animate(o,x):
    drive(o,'location',x[:,:3])
    o.rotation_mode='QUATERNION'
    q=x[:,[6,3,4,5]].copy()
    # q and -q have the same SO(3) transform. Keep a continuous quaternion hemisphere.
    negative=(q[1:]*q[:-1]).sum(1)<0
    q[1:]*=np.where(negative,-1.,1.).cumprod()[:,None]
    drive(o,'rotation_quaternion',q)
def load_robot(rec):
    g=make_group('03   G1    /    measured links')
    c=make_group('04   Vessels    /    measured')
    links=[make(g,'G1 | '+k) for k in rec['body_names']]
    cups=[make(c,k) for k in ['01 · Espresso','02 · Rinse','03 · Used']]
    nodes=links+cups
    with (B/'web/export/browser/body.bin').open('rb') as f:
        count=struct.unpack('<I',f.read(4))[0]
        for j in range(count):
            i,n,m,*col=struct.unpack('<III3f',f.read(24))
            v=np.frombuffer(f.read(12*n),'<f4').reshape(-1,3)
            tri=np.frombuffer(f.read(4*m),'<u4').reshape(-1,3)
            group=g if i<len(links) else c
            color=tuple(round(float(a),4) for a in col)
            name='Finish | %03d %03d %03d'%tuple(round(a*255) for a in color)
            bright=np.mean(color)>.2
            m=mat(name,color,.33 if bright else .29,.235 if bright else .12)
            obj=mesh(group,'Shell %02d.%03d'%(i,j),v,tri,m,nodes[i],len(tri)>65)
        assert not f.read(1)
    frames=np.concatenate([rec['body'],rec['cups']],1)
    assert len(nodes)==frames.shape[1]
    for i,obj in enumerate(nodes):animate(obj,frames[:,i])
    return nodes,frames,cups,c
def vessel(c,parent,i,rec):
    n=80
    u=2*np.pi*np.arange(n)/n
    q=np.c_[np.cos(u),np.sin(u)]
    r=np.zeros(n);h=r+.047
    for _ in range(25):
        t=.5*(h+r);d=np.linalg.norm(np.maximum(np.abs(q*t[:,None])-[.0206,.0186],0.),axis=1)
        ok=d<.012;r=np.where(ok,t,r);h=np.where(ok,h,t)
    def ring(z,r):return np.c_[q*np.asarray(r).reshape(-1,1),np.zeros(n)+z]
    verts=np.vstack((ring(.041,r),ring(.041,.0235),ring(-.034,.0235),[0.,0.,-.034]))
    strips=lambda a,b:[(a+j,a+(j+1)%n,b+(j+1)%n,b+j) for j in range(n)]
    tris=lambda a,b:[(b,a+j,a+(j+1)%n) for j in range(n)]
    mesh(c,'Enamel',verts,strips(0,n)+strips(n,2*n)+tris(2*n,3*n),mat('Glazed rim',[.85,.81,.717],.2),parent)
    if i>1:return
    src=rec['rinse' if i else 'fluid']
    # The oscillator state encodes the rim elevation in the cup frame.
    # Two shape keys are linear in the x and y state components.
    v=np.vstack((ring(.0,.02345),ring(.0,.02079),[0.,0.,0.]))
    obj=mesh(c,'Water' if i else 'Espresso',v,strips(0,n)+tris(n,2*n),mat('Wash' if i else 'Crema',
        [.53,.71,.84] if i else [.432,.173,.041],.14),parent)
    if not i:
        obj.data.materials.append(mat('Dark roast',[.095,.019,.004],.117))
        for p in list(obj.data.polygons)[n:]:p.material_index=1
    obj.shape_key_add(name='Level')
    for axis,label in enumerate(['X','Y']):
        key=obj.shape_key_add(name='Elevation '+label)
        co=v.copy();co[:,2]=v[:,axis]/.0235*.05
        key.data.foreach_set('co',co.astype('f').ravel())
        key.slider_min=-4.;key.slider_max=4.
        drive(obj.data.shape_keys,key.path_from_id('value'),src[:,axis]/.05)
    z=src[:,4]-.034
    drive(obj,'location',np.c_[z*0,z*0,z])
    drive(obj,'hide_render',src[:,4]<.00015,True)
    drive(obj,'hide_viewport',src[:,4]<.00015,True)
    stream=mat('Rinse stream' if i else 'Pour',[.5,.65,.77] if i else [.23,.062,.013],.132)
    for side in (-1,1):
        v=np.vstack((ring(-.5,.00165),ring(.5,.00165)))
        ob=mesh(c,'Stream',v,strips(0,n),stream)
        start=.842+z;end=.9115;delta=end-start
        drive(ob,'location',np.c_[z*0+5.001+side*.014,z*0+11.057,.5*(start+end)])
        drive(ob,'scale',np.c_[z*0+1,z*0+1,delta])
        off=rec['status'][:,3 if i else 4]<.00001
        for key in ('hide_render','hide_viewport'):drive(ob,key,off,True)
def hopper_mechanics(rec):
    """The two native collision boxes of assets/Hopper.usda. No IK adjustment."""
    g=make_group('09   Hopper    /    52 mm prismatic slider')
    pivot=make(g,'Hopper | lid_link')
    u=rec['panel'][:,4]
    drive(pivot,'location',np.c_[u*0+5.001,11.060+u,1.139+u*0])
    pivot['source']='assets/Hopper.usda /Hopper/lid_link'
    pivot['drive']='Recorded Y translation, 50 Hz, sample n at Blender frame n+1'
    signs=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    polys=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    for name,c,size,m in [
       ('Cover',(0,.072,-.016),(.141,.145,.009),mat('Hopper | Paint',(.01266372,.023103556,.03561437),.295,.13)),
       ('Tab',(0.,0.,0.),(.080,.016,.038),mat('Hopper | Tab',(.41514808,.4936162,.5668097),.317,.58))]:
        o=mesh(g,'Hopper | '+name,signs*np.asarray(size)*.5,polys,m,pivot)
        o.location=c
        bevel=o.modifiers.new('Rolled edges','BEVEL')
        bevel.width=.00059;bevel.segments=3;bevel.harden_normals=True
    return pivot
def check_hopper(j,inputs):
    pos=np.array(bpy.data.objects['Hopper | Tab'].matrix_world.to_translation())
    other=np.array(bpy.data.objects['Hopper | Cover'].matrix_world.to_translation())
    target=np.array([5.001,11.060+float(inputs['panel'][j,4]),1.139])
    h=max(abs(target-pos).max(),abs(target+[0,.072,-.016]-other).max())
    assert h<.000003,(j,h,pos,target)
    return float(h)
def scenario(rec):
    hopper_mechanics(rec)
    q=rec['panel'];a=rec['actors']
    objs=bpy.data.objects
    for i,t in enumerate([1,4,5,5,6]):
        for key in ('hide_viewport','hide_render'):drive(objs['LED'+str(i)],key,rec['status'][:,0]<t,True)
    for i,k in enumerate(['KEY_1_____Power','KEY_2_____Double','KEY_3_____Aroma','KEY_4_____Espresso','BREW_____hopper_lid']):
        ob=objs[k];p=np.array(ob.location)
        # Convert the world-axis slider travel to this editable object's parent space.
        trans=np.linalg.inv(np.asarray(ob.parent.matrix_world@ob.matrix_parent_inverse))[:3,1]
        drive(ob,'location',p[None,:]+trans[None,:]*q[:,i,None])
    for tag,theta,xy in [('S04__Chair_04_____retractable',a[:,6],a[:,4:6]),('Door_A_____hinge',-a[:,9],None)]:
        ob=objs[tag];o=np.array(ob.location);r=np.array(ob.rotation_euler);ob.rotation_mode='XYZ'
        if xy is not None:
            change=xy-np.array([2.89,2.121])
            drive(ob,'location',o+np.c_[change,theta*0])
        drive(ob,'rotation_euler',r+np.c_[theta*0,theta*0,theta])
    marks=make_group('05   Actor centres    /    viewport guides')
    for i in [0,1]:
        ob=make(marks,'Measured pedestrian %s'%(i+1))
        ob.empty_display_type='CIRCLE';ob.empty_display_size=.215;ob.show_name=True
        drive(ob,'location',np.c_[a[:,2*i:2*i+2],a[:,0]*0+.85])
def verify(sc,nodes,traces):
    dpos=[];drot=[]
    for i in [0,102,777,969,994,1010,1044,1077,1088,1442,2189,2561,2777,3435,4208,4890,5287,len(traces)-1]:
        if i>=len(traces):continue
        sc.frame_set(i+1)
        x=np.array([o.matrix_world.to_translation() for o in nodes])
        qt=np.array([o.matrix_world.to_quaternion() for o in nodes])
        ref=traces[i][:,[6,3,4,5]]
        dpos+=np.linalg.norm(x-traces[i,:,:3],axis=1).tolist()
        drot+=np.minimum(np.linalg.norm(qt-ref,axis=1),np.linalg.norm(qt+ref,axis=1)).tolist()
    print('POSE_CHECK',len(dpos),max(dpos),max(drot),flush=True)
    assert max(dpos)<.00001 and max(drot)<.00002
def setup(rec,tag):
    sc=bpy.context.scene
    info=json.loads(str(rec['meta']))
    assert sc.get('desk_zone','observed')==info.get('desk_zone','original')
    if os.environ.get('SAVE')=='1':
        assert info['console']=='survey'
    sc['capture_key']=tag
    sc['capture_sha256']=info['source'];sc['condition']=str(int(rec['uid']));sc['episode']=int(info['index'])
    sc['outcome']='H1 pass' if bool(rec['success']) else 'H1 fail'
    sc['timing']='50 Hz. Native frame f corresponds to raw sample f-1.'
    sc['display_note']='Exact rigid body samples. Surface heights use the modal slosh estimate. Person markers indicate simulated actor centres in the viewport.'
    sc.frame_start=1;sc.frame_end=len(rec['body']);sc.render.fps=50;sc.render.fps_base=1.
    sc.render.resolution_x=1600;sc.render.resolution_y=1120;sc.render.resolution_percentage=100
    sc.render.use_motion_blur=False
    nodes,traces,cups,c=load_robot(rec)
    for i,o in enumerate(cups):vessel(c,o,i,rec)
    sys.path.insert(0,str(B/'src'))
    from guest_blend import cast
    from camera_track import cameras,witness
    from coating import enamel,wet_floor,liquid_colors
    scenario(rec)
    enamel(nodes);wet_floor(rec['scenarios']);liquid_colors()
    if bool(rec.get("station_only",False)):
        assert len(rec['body'])==2777 and not bool(rec['success'])
        sc['outcome']='Station control, transport not attempted'
    else:cast(sc,rec,tag)
    view=cameras(sc,rec)
    if os.environ.get("PRECISION")=="1" or tag.startswith(("a","r")):
        from instrument_finish import finish
        finish(sc,nodes)
    if 'bean_scan' in rec:
        from paper_skin import install
        install(sc,nodes,rec)
    verify(sc,nodes,traces)
    dh=[]
    for j in (0,966,985,1002,1010,1024,1046,1072,1090,1103,2414,len(traces)-1):
        sc.frame_set(j+1);dh.append(check_hopper(j,rec))
    print("POSE_CHECK Hopper",max(dh),flush=True)
    if os.environ.get('VISIBILITY')=='test':witness(sc,rec,view,tag)
    sc.frame_set(2695 if rec['station'] else 240)
    sc.render.filepath='//frames/'+tag+'_'
    sc.render.use_persistent_data=False
    bpy.context.preferences.filepaths.save_version=0
    sc.cycles.samples=96
    if os.environ.get('SAVE')=='1':
        assert info['console']=='survey'
        variant=os.environ.get('HOPPER_SAVE','')
        assert variant in ('','_slider','_instrument')
        path=B/'visual'/('Take_'+tag+variant+'.blend')
        assert not path.exists()
        bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)
    print('ANIMATED',info['name'],info['index'],sc.frame_end,len(nodes),len(bpy.data.actions),flush=True)
    return sc
if __name__=='__main__':
    tag=sys.argv[sys.argv.index('--')+1]
    with np.load(B/'records'/('take_'+tag+'.npz')) as a:r={k:a[k] for k in a.files}
    setup(r,tag)
