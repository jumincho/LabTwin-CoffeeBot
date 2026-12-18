"""Isaac Sim / RTX path tracing of time samples from the independent USD recording."""
from pathlib import Path
import sys,json,hashlib,argparse,os,time
B=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def render(app,args):
    import numpy as np
    from PIL import Image
    import omni.usd,omni.timeline,omni.replicator.core as rep,carb
    from pxr import Usd,UsdGeom,UsdSkel
    t0=time.time()
    cfg=carb.settings.get_settings()
    cfg.set('/rtx/pathtracing/spp',4)
    cfg.set('/rtx/pathtracing/totalSpp',args.spp)
    cfg.set('/rtx/pathtracing/maxBounces',4)
    cfg.set('/rtx/pathtracing/optixDenoiser/enabled',True)
    root=B/'Replay'/(args.tag+'.usdc')
    dest=B/'movies'/args.label
    dest.mkdir(exist_ok=False,parents=True)
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(root))
    for _ in range(48):app.update()
    s=ctx.get_stage()
    stat=json.loads(root.with_suffix('.json').read_text())
    assert stat['dependencies']['V3/Replay/'+root.name]==digest(root)
    assert s.GetEndTimeCode()==6036 and s.GetTimeCodesPerSecond()==50.
    assert s.GetPrimAtPath('/World/Program')
    print('OPENED',root.stem,stat['rigid_poses'],sum(1 for p in s.Traverse()),digest(root),flush=True)
    tl=omni.timeline.get_timeline_interface()
    from isaacsim.core.api import World
    world=World(stage_units_in_meters=1.,physics_dt=.005,rendering_dt=.02)
    world.reset()
    print('FPS',s.GetTimeCodesPerSecond(),flush=True)
    assert abs(s.GetTimeCodesPerSecond()-50)<.0001
    tl.set_auto_update(False)
    tl.play()
    product=rep.create.render_product('/World/Program',(args.width,args.height))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    for _ in range(24):world.render()
    tl.pause();app.update();tl.set_auto_update(False)
    print('PRIMED',np.asarray(rgb.get_data()).shape,tl.is_playing(),flush=True)
    shots=[]
    if args.full:args.frames=range(0,6037,2)
    for frame in args.frames:
        tl.set_current_time(frame/50.)
        tl.commit()
        rep.orchestrator.step(rt_subframes=8+args.spp//4,delta_time=0.,pause_timeline=True)
        rgb0=np.asarray(rgb.get_data())
        if rgb0.ndim!=3:
            print('ANNOTATOR',rgb0.shape,tl.get_current_time(),flush=True)
            rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=True)
            for _ in range(10):app.update()
        clock=tl.get_current_time()*s.GetTimeCodesPerSecond()
        assert abs(clock-frame)<.01,(clock,frame)
        out=dest/('%05d.png'%frame)
        q=np.asarray(rgb.get_data())[:,:,:3].copy()
        print('RTX',frame,q.shape,q.mean(),q.std(),time.time()-t0,flush=True)
        assert q.shape==(args.height,args.width,3) and q.std()>6. and q.mean()>5.
        Image.fromarray(q).save(out)
        shots.append(dict(file=out.name,tick=frame,time_s=clock/50.,sha=digest(out)))
    rgb.detach([product]);product.destroy();tl.stop()
    doc=dict(engine='Isaac Sim RTX PathTracing',spp=args.spp,input=stat,width=args.width,height=args.height,captures=shots)
    (dest/'verified.json').write_text(json.dumps(doc,indent=1))
    print('CLOSED',args.label,len(shots),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('label')
    p.add_argument('frames',nargs='+',type=int)
    p.add_argument('--full',action='store_true')
    p.add_argument('--width',type=int,default=1400);p.add_argument('--height',type=int,default=980)
    p.add_argument('--spp',type=int,default=96)
    a=p.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=a.width,height=a.height,renderer='PathTracing',multi_gpu=False,active_gpu=0,
         enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=4))
    try:render(app,a)
    except Exception:
        import traceback
        traceback.print_exc();app.close();raise
    app.close()
