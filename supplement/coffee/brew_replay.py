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
    assert ctx.open_stage(str(base/'BrewDelivery.usda'))
    for i in range(8):app.update()
    stage=ctx.get_stage()
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation,Slerp
    from imageio_ffmpeg import write_frames
    from isaacsim.core.api import World
    # Render measured poses without stepping physics a second time.
    robot=stage.GetPrimAtPath('/World/Robot')
    for p in list(stage.Traverse()):
        if not str(p.GetPath()).startswith(('/World/Robot','/World/Panel')):continue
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
    from pxr import UsdShade as S,Sdf
    def loc(name):
        return stage.GetPrimAtPath('/World/'+name).GetAttribute('xformOp:translate')
    moving=[loc('Robot/'+k) for k in ['Lift','Tray','Select','Brew']]
    keys=[loc('Panel/'+k) for k in ['Select','Brew']]
    def display(p,c):
        m=S.Material.Define(stage,'/World/Metal'+p.GetName())
        sh=S.Shader.Define(stage,str(m.GetPath())+'/Surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c))
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.27)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        S.MaterialBindingAPI.Apply(p).Bind(m)
    rods=[]
    for j in range(3):
        rod=G.Cube.Define(stage,'/World/Robot/Rail'+str(j))
        rod.CreateSizeAttr(1)
        rods.append((rod.AddTranslateOp(),rod.AddScaleOp()))
        display(rod.GetPrim(),(.28,.33,.35))
    surface=G.Mesh.Define(stage,'/World/Robot/Tray/Liquid')
    surface.CreateSubdivisionSchemeAttr('none');surface.CreateDoubleSidedAttr(True)
    surface.CreatePointsAttr([Gf.Vec3f(0,0,.006)]+[Gf.Vec3f(.031*np.cos(j*np.pi/32),.031*np.sin(j*np.pi/32),.006) for j in range(64)])
    surface.CreateFaceVertexCountsAttr([3]*64)
    surface.CreateFaceVertexIndicesAttr([v for j in range(64) for v in [0,1+j,1+(j+1)%64]])
    display(surface.GetPrim(),(.165,.045,.009))
    circle=np.stack([np.cos(np.arange(64)*np.pi/32),np.sin(np.arange(64)*np.pi/32)],1)
    streams=[]
    for j in [-1,1]:
        stream=G.Cylinder.Define(stage,'/World/Pour'+str(j+1))
        stream.CreateRadiusAttr(.00225);stream.CreateHeightAttr(1)
        streams.append((stream,stream.AddTranslateOp(),stream.AddScaleOp(),j))
        display(stream.GetPrim(),(.275,.083,.013))
    world=World(stage_units_in_meters=1.)
    world.reset()
    data=np.load(base/os.getenv('TRACE','brewed/gentle.npz'))['track'][:,int(os.getenv('ENV_ID','0'))]
    data=data[:np.flatnonzero(data[:,4])[0]+1].astype(float)
    assert data[-1,4]==1
    t=np.arange(len(data))
    n=np.arange(0,len(t)-.5,.5)
    q=Slerp(t,Rotation.from_quat(data[:,10:14]))(n).as_quat()
    pos=np.stack([np.interp(n,t,data[:,k]) for k in [0,1,9]],axis=1)
    angles=np.stack([np.interp(n,t,np.unwrap(data[:,k],period=4*np.pi)) for k in [14,15]],axis=1)
    yaw=gaussian_filter1d(np.interp(n,t,np.unwrap(data[:,2])),12)
    sm=gaussian_filter1d(pos,3,axis=0)
    armstate=np.stack([np.interp(n,t,data[:,k]) for k in range(16,30)],axis=1)
    release=np.nonzero(data[:,25]==5)[0][0]/12
    print('RELEASE',release)
    (base/'renders').mkdir(exist_ok=True)
    product=rep.create.render_product(cam.GetPath().pathString,(width,height))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    sample=int(os.getenv('SAMPLE','1'))
    enc=write_frames(str(base/os.getenv('MOVIE','brew_delivery.mp4')),(width,height),fps=24,codec='libx264',macro_block_size=1,quality=None,output_params=['-crf','16','-preset','fast','-movflags','+faststart'])
    enc.send(None)
    for frame_id in range(0,len(n)+48,sample):
        i=min(frame_id,len(n)-1)
        a,b,h=pos[i]
        quat=Gf.Quatd(q[i,3],Gf.Vec3d(*q[i,:3]))
        transform.Set(Gf.Matrix4d().SetRotate(quat).SetTranslateOnly(Gf.Vec3d(a,b,h)))
        for j,attr in enumerate(wheels):
            angle=angles[i,j]/2
            attr.Set(Gf.Quatd(np.cos(angle),0.,np.sin(angle),0.)*Gf.Quatd(1-j,0,0,j))
        lift,tr,left,right,k1,k2,cx,cy,cz,phase,fill,spill,rx,ry=armstate[i]
        z=.278+lift
        for attr,p in zip(moving,[(0.,0.,z),(tr,0.,z),(.045+left,.032,z+.187),(.045+right,-.022,z+.187)]):
            attr.Set(Gf.Vec3d(*p))
        for attr,p in zip(keys,[(-.032,k1,0.),(.022,k2,0.)]):
            attr.Set(Gf.Vec3d(*p))
        for (mid,size),end,y,rail_z,diam in zip(rods,[tr,left+.045,right+.045],[0.,.032,-.022],[z,z+.187,z+.187],[.006,.009,.009]):
            mid.Set(Gf.Vec3d((end-.052)/2,y,rail_z))
            size.Set(Gf.Vec3f(end+.052,.014,diam))
        level=.006+.052*(fill-spill)
        rim=Rotation.from_quat(q[i]).inv().apply([rx,ry,0])[:2]
        surface.GetVisibilityAttr().Set('inherited' if fill>0 else 'invisible')
        surface.GetPointsAttr().Set([Gf.Vec3f(0,0,level)]+[Gf.Vec3f(.03095*x,.03095*y,max(.006,min(.063,level+rim[0]*x+rim[1]*y))) for x,y in circle])
        for stream,tra,scale,j in streams:
            stream.GetVisibilityAttr().Set('inherited' if 0<fill<1 else 'invisible')
            bottom=cz+level
            tra.Set(Gf.Vec3d(5.001+.012*j,11.057,(bottom+.876)/2))
            scale.Set(Gf.Vec3f(1,1,max(.001,.876-bottom)))
        tm=i/24
        u,v=sm[i,:2]
        direction=Gf.Vec3d(np.cos(yaw[i]),np.sin(yaw[i]),0.)
        if frame_id>=len(n):
            eye=Gf.Vec3d(2.70,1.82,1.39)
            aim=Gf.Vec3d(3.26,.71,.674)
            f=14
        elif tm<3.3:
            eye=Gf.Vec3d(6.16,9.94,.73)
            aim=Gf.Vec3d(5.,10.74,.57)
            f=21
        elif tm<7.2:
            eye=Gf.Vec3d(5.22,10.77,1.082)
            aim=Gf.Vec3d(4.99,10.983,.959)
            f=34
        elif tm<10.45:
            eye=Gf.Vec3d(5.182,10.898,.917)
            aim=Gf.Vec3d(5.,11.045,.847)
            f=44
        elif tm<release+4.1:
            eye=Gf.Vec3d(6.16,9.94,.724)
            aim=Gf.Vec3d(5.,10.69,.525)
            f=21
        elif release+11.0<=tm<release+17.:
            eye=Gf.Vec3d(2.68,6.04,2.48)
            aim=Gf.Vec3d(2.68,6.59,.02)
            f=14
        elif tm<release+27.5:
            eye=Gf.Vec3d(u,v,.78)-direction*.58+Gf.Vec3d(-direction[1],direction[0],0)*.275
            aim=Gf.Vec3d(u,v,.34)+direction*.098
            f=16
        else:
            eye=Gf.Vec3d(u-.49,v+.246,.78)
            aim=Gf.Vec3d(u,v,.33)
            f=15
        c_op.Set(Gf.Matrix4d().SetLookAt(eye,aim,Gf.Vec3d(0,0,1)).GetInverse())
        cam.GetFocalLengthAttr().Set(float(f))
        for _ in range(32 if i==0 else (12 if sample>1 or frame_id in [80,173,251,len(n)] else 3)):world.render()
        frame=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
        enc.send(frame)
        if i%72==0:print('FRAME',i,a,b,flush=True)
        if sample==1 and frame_id in [66,140,168,212,312,541,722,896,len(n)-1,len(n)+24]:
            Image.fromarray(frame).save(base/'renders'/('brew_%04d.png'%frame_id))
    enc.close()
    rgb.detach([product]);product.destroy()
    print('REPLAY_OK',len(n)+48)
try:main()
except Exception:traceback.print_exc();app.close();raise
app.close()
