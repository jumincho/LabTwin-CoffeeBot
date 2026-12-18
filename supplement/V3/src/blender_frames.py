"""Render stills or stepped source frame indices. Never advance physics during the render."""
import bpy,time,os,sys,json,numpy as np,hashlib
from pathlib import Path
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'src'))
from blender_take import setup,check_hopper
def enable(sc,name):
    p=bpy.context.preferences.addons['cycles'].preferences
    t=os.environ.get('DEVICE','CPU')
    sc.cycles.device='CPU'
    if t!='CPU':
        p.compute_device_type=t;p.refresh_devices()
        devices=[x for x in p.devices if x.type==t]
        for x in p.devices:x.use=False
        print('BLENDER_CARDS',[(d.name,d.id) for d in devices],flush=True)
        assert len(devices)==1
        devices[0].use=True;sc.cycles.device='GPU'
def main(argv):
    name,outtag=argv[:2]
    with np.load(B/'records'/('take_'+name+'.npz')) as a:data={k:a[k] for k in a.files}
    sc=setup(data,name)
    enable(sc,name)
    sc.render.resolution_percentage=int(os.environ.get('SCALE','45'))
    sc.cycles.samples=int(os.environ.get('SPP','12'))
    sc.cycles.use_denoising=True
    sc.render.use_persistent_data=True
    fmt=os.environ.get('STILLS','PNG')
    sc.render.image_settings.file_format=fmt
    sc.render.image_settings.color_mode='RGB'
    sc.render.image_settings.quality=98
    sc.render.image_settings.compression=17
    sc.cycles.seed=514
    sc.cycles.use_animated_seed=False
    if os.environ.get('FRAMING')=='wide':
        sc.render.resolution_y=900
    if os.environ.get('DENOISE')=='optix':
        sc.cycles.denoiser='OPTIX';sc.cycles.denoising_input_passes='RGB_ALBEDO_NORMAL'
        if hasattr(sc.cycles,'denoising_use_gpu'):sc.cycles.denoising_use_gpu=True
        # Retain the camera position and geometric paths. Avoid scans of unused caustic paths.
        sc.cycles.caustics_reflective=False;sc.cycles.caustics_refractive=False
        sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=3
        if hasattr(sc.cycles,'use_light_tree'):sc.cycles.use_light_tree=False
        sc.cycles.adaptive_threshold=.032
    sc.render.threads_mode='FIXED';sc.render.threads=4
    out=B/'movies'/outtag

    out.mkdir(exist_ok=True)
    events=out/'history.jsonl'
    if events.exists():raise FileExistsError(events)
    log=[];cameras={}
    base=sc.frame_current
    cuts=[(m.frame,m.camera) for m in sc.timeline_markers if m.camera]
    cuts.sort(key=lambda x:x[0])
    for m in list(sc.timeline_markers):
        if m.camera:sc.timeline_markers.remove(m)
    for value in argv[2:]:
        if ':' in value:
            k,camera=value.split(':')
        else:k=value;camera=None
        for j in ([int(k)] if '-' not in k else range(*map(int,k.split('-')))):
            assert 0<=j<len(data['body'])
            sc.frame_set(j+1)
            cam=next(c for t,c in cuts[::-1] if t<=j+1)
            if camera:cam=bpy.data.objects['Take · '+camera.replace('_',' ')]
            sc.camera=cam
            target=out/(f'{j:05d}.'+('jpg' if fmt=='JPEG' else 'png'))
            assert not target.exists()
            # Guarantee that the rendered sample has exactly the stored 43 pose channels.
            objects=['G1 | '+s for s in data['body_names']]+['01 · Espresso','02 · Rinse','03 · Used']
            x=np.array([bpy.data.objects[k].matrix_world.to_translation() for k in objects])
            q=np.array([bpy.data.objects[k].matrix_world.to_quaternion() for k in objects])
            f=np.r_[data['body'][j],data['cups'][j]]
            err=np.linalg.norm(x-f[:,:3],axis=1).max()
            qr=f[:,[6,3,4,5]]
            rerr=np.minimum(np.linalg.norm(q-qr,axis=1),np.linalg.norm(q+qr,axis=1)).max()
            if err>=.00001 or rerr>=.00002:raise AssertionError((j,float(err),float(rerr)))
            hopper_error=check_hopper(j,data)
            cameras[cam.name]=dict(lens=float(cam.data.lens),matrix=[list(row) for row in cam.matrix_world])
            if hasattr(sc.cycles,'use_adaptive_sampling'):sc.cycles.use_adaptive_sampling=True
            sc.render.filepath=str(target)
            st=time.time();bpy.ops.render.render(write_still=True)
            assert sc.camera==cam and sc.frame_current==j+1 and target.stat().st_size>2048
            elapsed=round(time.time()-st,4)
            log.append(dict(source=j,camera=cam.name,file=target.name,seconds=elapsed,max_position=float(err),
                 max_quaternion=float(rerr),hopper_error=hopper_error,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            with events.open('a') as sample:sample.write(json.dumps(log[-1],ensure_ascii=False)+'\n')
            if len(log)<5 or len(log)%25==0:print('SHOT',outtag,j,sc.camera.name,elapsed,flush=True)
    items=dict(trial=json.loads(str(data['meta'])),uid=int(data['uid']),share=outtag,version=bpy.app.version_string,
        captures=log,cameras=cameras,frame_hz=int(data['hz']),format=fmt,engine=sc.render.engine,samples=sc.cycles.samples,
        take_hash=hashlib.sha256((B/'records'/('take_'+name+'.npz')).read_bytes()).hexdigest(),
        blend_hash=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest())
    path=out/'frames.json'
    with path.open('x') as f:json.dump(items,f,ensure_ascii=False,allow_nan=False)
    print('SHOT DONE',outtag,len(log),max(v['max_position'] for v in log),max(v['max_quaternion'] for v in log),flush=True)
if __name__=='__main__':main(sys.argv[sys.argv.index('--')+1:])
