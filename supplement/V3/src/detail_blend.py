"""Blender Cycles QA of a USD imported from Isaac's reconstructed lab. No execution of embedded scripts."""
import bpy,numpy as np,json,sys,os,time
from pathlib import Path
from mathutils import Matrix,Vector
base=Path(__file__).resolve().parents[1]
v=base/'visual'
variant=os.environ.get('WORKSPACE','Detail')
assert variant in ('Detail','H1')
cfg=json.loads((v/'DetailCameras.json').read_text())
def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc['desk_zone']='original' if variant=='H1' else 'observed'
    result=bpy.ops.wm.usd_import(filepath=str(v/f'LabTwin_{variant}.usda'),import_cameras=False,import_lights=False,import_visible_only=True,
        import_materials=True,import_meshes=True,import_curves=True,import_shapes=True,create_world_material=False)
    print('IMPORT',result,len(bpy.data.objects),len(bpy.data.materials),len(bpy.data.images),flush=True)
    failed=[im.name for im in bpy.data.images if im.source=='FILE' and not im.has_data and not Path(bpy.path.abspath(im.filepath)).exists()]
    print('MISSING',failed,flush=True)
    sc.render.engine='CYCLES'
    sc.world=bpy.data.worlds.new('Interior')
    sc.world.use_nodes=True;sc.world.node_tree.nodes.get('Background').inputs[1].default_value=.22
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'
    sc.render.film_transparent=False
    sc.cycles.use_denoising=True;sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=3
    sc.cycles.use_adaptive_sampling=True;sc.cycles.adaptive_threshold=.02
    sc.render.use_persistent_data=True
    sc.render.threads_mode='FIXED';sc.render.threads=5
    sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast'
    sc.view_settings.exposure=-1.37
    def lamp(n,power,xyz,aim,size,width,clr):
        a=bpy.data.lights.new(n,'AREA')
        a.shape='RECTANGLE';a.energy=power;a.size=size;a.size_y=width;a.color=clr
        obj=bpy.data.objects.new(n,a);sc.collection.objects.link(obj)
        obj.location=xyz;obj.rotation_euler=(Vector(aim)-Vector(xyz)).to_track_quat('-Z','Y').to_euler()
    for j in range(5):
        for i in range(2):
            p=(1.45+3.13*i,1.08+2.29*j,2.39)
            lamp('LED%02d'%(2*j+i),85.,p,(p[0],p[1],0.),1.16,.34,(1.,.984,.948))
    lamp('Counter',18.,(4.59,10.16,1.95),(4.97,11.05,.94),.95,.25,(1.,.951,.909))
    lamp('CounterSide',12.,(5.62,10.48,1.42),(5.,11.,.97),.75,.45,(.85,.91,1.))
    lamp('DeskArea',17.,(3.26,1.8,1.8),(2.85,.58,.95),1.45,.74,(.925,.954,1.))
    for ob in list(bpy.data.objects):
        if ob.type=='EMPTY' and ob.name in cfg:bpy.data.objects.remove(ob,do_unlink=True)
    # The Blender 4.5 USD importer expands UsdGeom shape primitives as meshes
    # without their PreviewSurface bindings. Restore the corresponding USD values.
    for ob in list(bpy.data.objects):
        if ob.type!='MESH' or ob.active_material:continue
        label=ob.name.split('.')[0]
        color=dict(Plug='ecebe6',Scoop='18171a',ScoopHandle='211f23',Load0='f47539',Load1='f47539',Load2='f47539',Load3='f47539',PacketBase0='a18a68',PacketBase1='d7c8a6',Slide='232329',Case='946752',Stick='e9c2a7',Drop0='beddd8',Drop1='67a69d',Drop2='f4f7f5',Drop3='e5eae8',Loop0='bc7449',Loop1='bc7449').get(label)
        if not color:continue
        m=bpy.data.materials.new('Solid_'+label)
        m.use_nodes=True
        c=[(int(color[i:i+2],16)/255.)**2.2 for i in (0,2,4)]
        bs=m.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value=(*c,1.)
        bs.inputs['Roughness'].default_value=.24 if label in ('Slide','Case') else .46
        bs.inputs['Metallic'].default_value=.6 if label=='Slide' else .08
        ob.data.materials.append(m)
        if label in ('Case','Slide','Stick'):
            b=ob.modifiers.new(name='Small radius',type='BEVEL')
            b.width=.038 if label=='Slide' else .102
            b.segments=5
    cam=None
    for name,info in cfg.items():
        data=bpy.data.cameras.new(name)
        data.sensor_fit='HORIZONTAL';data.sensor_width=36.;data.lens=info['lens']
        data.clip_start=.016;data.clip_end=45.
        c=bpy.data.objects.new(name,data)
        sc.collection.objects.link(c);c.matrix_world=Matrix(info['matrix'])
        if name=='Counter2904':sc.camera=c
    sc.render.resolution_x=1080;sc.render.resolution_y=1920
    sc.render.resolution_percentage=100;sc.cycles.samples=64
    bpy.context.view_layer.update()
    from bpy_extras.object_utils import world_to_camera_view
    for n in ["Counter2904","D02_0012","Slide","Slide.001","Case","Rinse","Stickers","Glass","Tin_tab"]:
        ob=bpy.data.objects.get(n)
        if ob:print('INSPECT',n,ob.type,tuple(round(x,3) for x in ob.location),ob.active_material.name if ob.active_material else None,flush=True)
        if ob and ob.type=='CAMERA':
            print('CAM',ob.data.sensor_fit,ob.data.sensor_width,ob.data.sensor_height,ob.data.lens,sc.render.pixel_aspect_x,sc.render.pixel_aspect_y,
                tuple(world_to_camera_view(sc,ob,Vector([4.931,11.027,1.099]))),tuple(world_to_camera_view(sc,ob,Vector([2.652,.775,.74]))),flush=True)
    print('MAT',[(x.name,x.use_nodes) for x in bpy.data.materials if x.name in ('KeyFrames','Model','Cbc7449','Keys','Panel')],flush=True)
    if os.environ.get('SAVE')=='1':
        bpy.ops.file.pack_all()
        sc.render.use_persistent_data=False;sc.render.threads_mode='AUTO'
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(v/f'LabTwin_{variant}.blend'),compress=True)
    return sc
def start():
    sc=setup()
    names=sys.argv[sys.argv.index('--')+1:]
    if os.environ.get('DEVICE','CPU')!='CPU':
        use_gpu(sc)
    sc.render.resolution_percentage=int(os.environ.get('SCALE','35'))
    sc.cycles.samples=int(os.environ.get('SPP','6'))
    for name in names:
        sc.camera=bpy.data.objects[name]
        path=base/'movies'/('detail_'+name+'.png')
        sc.render.filepath=str(path)
        start=time.time()
        bpy.ops.render.render(write_still=True)
        print('RENDERED',path.name,round(time.time()-start,2),flush=True)
def use_gpu(sc):
    cp=bpy.context.preferences.addons['cycles'].preferences
    tp=os.environ['DEVICE'];cp.compute_device_type=tp
    cp.refresh_devices()
    ok=[]
    for d in cp.devices:
        d.use=d.type==tp
        if d.use:ok.append(d.name)
    assert len(ok)==1,ok
    print('RENDER_DEVICE',ok,flush=True)
    sc.cycles.device='GPU'
if __name__=='__main__':start()
