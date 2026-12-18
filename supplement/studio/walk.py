"""Headless NVIDIA Isaac Sim rendering. Run from the experiment root via ./run.sh."""
import os,sys,json,traceback
from pathlib import Path
from isaacsim import SimulationApp
base=Path(__file__).resolve().parent
views=json.loads((base/'scan_layout.json').read_text())['cameras']
sel=os.getenv('VIEWS','').split()
width=int(os.getenv('WIDTH','1280'))
height=width*5//8
mode=os.getenv('MODE','RayTracedLighting')
app=SimulationApp(dict(headless=True,width=width,height=height,renderer=mode,multi_gpu=False,enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=2))
def main():
    import omni.usd,omni.replicator.core as rep,carb
    from PIL import Image
    import numpy as np
    from pxr import UsdGeom as G,Gf,UsdPhysics as P
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(base/os.getenv('STAGE','CoffeeLab.usdc')))
    for i in range(8):app.update()
    stage=ctx.get_stage()
    print('SCENE',sum(1 for p in stage.Traverse() if p.IsA(G.Mesh)),sum(1 for p in stage.Traverse() if p.HasAPI(P.CollisionAPI)),flush=True)
    from isaacsim.core.api import World
    world=World(stage_units_in_meters=1.)
    world.reset()
    print('WORLD READY',flush=True)
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    from imageio_ffmpeg import write_frames
    poses=json.loads((base/'capture.json').read_text())['poses']
    xy=np.array(sorted([[int(k[6:-4]),*v['eye'][:2]] for k,v in poses.items() if k.startswith('video/') and 3840<=int(k[6:-4])<=4248]))
    fps=24
    seconds=np.arange(16*fps)/fps
    # Follow the registered camera track, slowing the turn at the coffee maker.
    # Height and gaze are directed for a landscape walkthrough.
    points=np.array([[0,3869,1.36,73,-19,30],[1.4,3869,1.39,76,-19,29],[2.65,3879,1.5,161,-11,21],[4,3906,1.53,238,-13,20],[5.7,3957,1.51,235,-14,20],[7,3996,1.49,235,-13,21],[9.2,4062,1.5,263,-13,21],[10.6,4104,1.51,287,-12,21],[12,4146,1.5,321,-16,22],[13,4176,1.43,310,-19,23],[14.5,4194,1.31,295,-22,21],[16,4194,1.31,295,-23,21]])
    fid,z,yaw,pitch,foc=PchipInterpolator(points[:,0],points[:,1:])(seconds).T
    x,y=PchipInterpolator(xy[:,0],gaussian_filter1d(xy[:,1:],1.45,axis=0))(fid).T
    cam=G.Camera.Define(stage,'/Lab/Cameras/Walk')
    op=cam.AddTransformOp()
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateVerticalApertureAttr(22.5)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.028,500))
    product=rep.create.render_product(cam.GetPath().pathString,(width,height))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([product])
    output=base/os.getenv('MOVIE','walk.mp4')
    enc=write_frames(str(output),(width,height),fps=fps,codec='libx264',quality=None,macro_block_size=1,output_params=['-crf','16','-preset','fast','-movflags','+faststart'])
    enc.send(None)
    for i in range(len(seconds)):
        a,b=np.radians([yaw[i],pitch[i]])
        p=Gf.Vec3d(x[i],y[i],z[i])
        q=p+Gf.Vec3d(np.cos(a),np.sin(a),np.tan(b))
        op.Set(Gf.Matrix4d().SetLookAt(p,q,Gf.Vec3d(0,0,1)).GetInverse())
        cam.GetFocalLengthAttr().Set(float(foc[i]))
        for _ in range(32 if i==0 else int(os.getenv('STEPS','4'))):world.render()
        data=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
        assert data.std()>4
        enc.send(data)
        if i%24==0:print('FRAME',i,p,flush=True)
    enc.close()
    rgb.detach([product]);product.destroy()
    print('VIDEO_OK',len(seconds))
try:main()
except Exception:traceback.print_exc();app.close();raise
app.close()
