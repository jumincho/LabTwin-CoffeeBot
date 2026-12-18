"""Headless NVIDIA Isaac Sim rendering. Run from the experiment root via ./run.sh."""
import os,sys,json,traceback
from pathlib import Path
from isaacsim import SimulationApp
base=Path(__file__).resolve().parent

sel=os.getenv('VIEWS','').split()
width=int(os.getenv('WIDTH','1280'))
height=width*9//16
mode=os.getenv('MODE','RayTracedLighting')
app=SimulationApp(dict(headless=True,width=width,height=height,renderer=mode,multi_gpu=False,enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=2))
def main():
    import omni.usd,omni.replicator.core as rep,carb
    from PIL import Image
    import numpy as np
    from pxr import UsdGeom as G,Gf,UsdPhysics as P
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(base/'CoffeeDelivery.usda'))
    for i in range(8):app.update()
    stage=ctx.get_stage()
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation,Slerp
    from imageio_ffmpeg import write_frames
    from isaacsim.core.api import World
    # Render measured poses without stepping physics a second time.
    robot=stage.GetPrimAtPath('/World/Robot')
    for p in list(stage.Traverse()):
        if not str(p.GetPath()).startswith('/World/Robot'):continue
        if p.IsA(P.Joint):p.SetActive(False)
        for api in [P.ArticulationRootAPI,P.RigidBodyAPI,P.CollisionAPI]:
            if p.HasAPI(api):p.RemoveAPI(api)
    x=G.Xformable(robot)
    x.ClearXformOpOrder()
    transform=x.AddTransformOp()
    wheels=[stage.GetPrimAtPath('/World/Robot/'+side+'_wheel').GetAttribute('xformOp:orient') for side in ['left','right']]
    cam=G.Camera.Define(stage,'/World/Track')
    c_op=cam.AddTransformOp()
    cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.008,100))
    world=World(stage_units_in_meters=1.)
    world.reset()
    data=np.load(base/os.getenv('TRACE','evaluation/after.npz'))['track'][:,int(os.getenv('ENV_ID','0'))]
    data=data[:np.flatnonzero(data[:,4])[0]+1].astype(float)
    assert data[-1,4]==1
    t=np.arange(len(data))
    n=np.arange(0,len(t)-.5,.5)
    q=Slerp(t,Rotation.from_quat(data[:,10:14]))(n).as_quat()
    pos=np.stack([np.interp(n,t,data[:,k]) for k in [0,1,9]],axis=1)
    angles=np.stack([np.interp(n,t,np.unwrap(data[:,k],period=4*np.pi)) for k in [14,15]],axis=1)
    yaw=gaussian_filter1d(np.interp(n,t,np.unwrap(data[:,2])),12)
    sm=gaussian_filter1d(pos,3,axis=0)
    product=rep.create.render_product(cam.GetPath().pathString,(width,height))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    sample=int(os.getenv('SAMPLE','1'))
    enc=write_frames(str(base/os.getenv('MOVIE','delivery.mp4')),(width,height),fps=24,codec='libx264',macro_block_size=1,quality=None,output_params=['-crf','16','-preset','fast','-movflags','+faststart'])
    enc.send(None)
    for frame_id in range(0,len(n)+48,sample):
        i=min(frame_id,len(n)-1)
        a,b,h=pos[i]
        quat=Gf.Quatd(q[i,3],Gf.Vec3d(*q[i,:3]))
        transform.Set(Gf.Matrix4d().SetRotate(quat).SetTranslateOnly(Gf.Vec3d(a,b,h)))
        for j,attr in enumerate(wheels):
            angle=angles[i,j]/2
            attr.Set(Gf.Quatd(np.cos(angle),0.,np.sin(angle),0.)*Gf.Quatd(1-j,0,0,j))
        tm=i/24
        u,v=sm[i,:2]
        direction=Gf.Vec3d(np.cos(yaw[i]),np.sin(yaw[i]),0.)
        if frame_id>=len(n):
            eye=Gf.Vec3d(2.70,1.82,1.39)
            aim=Gf.Vec3d(3.26,.71,.674)
            f=14
        elif tm<2.1:
            eye=Gf.Vec3d(u-.56,v-.71,.428)
            aim=Gf.Vec3d(u,v,.295)
            f=18
        elif 9.0<=tm<15.:
            eye=Gf.Vec3d(2.68,6.04,2.48)
            aim=Gf.Vec3d(2.68,6.59,.02)
            f=14
        elif tm<26:
            eye=Gf.Vec3d(u,v,.40)-direction*.62
            aim=Gf.Vec3d(u,v,.168)+direction*.14
            f=19
        else:
            eye=Gf.Vec3d(u-.52,v+.225,.41)
            aim=Gf.Vec3d(u,v,.155)
            f=24
        c_op.Set(Gf.Matrix4d().SetLookAt(eye,aim,Gf.Vec3d(0,0,1)).GetInverse())
        cam.GetFocalLengthAttr().Set(float(f))
        for _ in range(32 if i==0 else (12 if sample>1 or frame_id in [51,216,360,624,len(n)] else 3)):world.render()
        frame=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
        enc.send(frame)
        if i%72==0:print('FRAME',i,a,b,flush=True)
        if sample==1 and frame_id in [24,170,300,512,len(n)-1,len(n)+24]:
            Image.fromarray(frame).save(base/'renders'/('step_%03d.png'%frame_id))
    enc.close()
    rgb.detach([product]);product.destroy()
    print('REPLAY_OK',len(n)+48)
try:main()
except Exception:traceback.print_exc();app.close();raise
app.close()
