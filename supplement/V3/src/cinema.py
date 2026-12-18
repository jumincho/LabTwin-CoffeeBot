"""Render untouched PhysX snapshots in Isaac Sim. There is no pose fitting or object reassignment."""
from pathlib import Path
import argparse,os,sys,traceback,math,time
import numpy as np
from scipy.spatial.transform import Rotation
BASE=Path(__file__).resolve().parents[1]
MOV=BASE/'movies';MOV.mkdir(exist_ok=True)
MACHINE='/World/Lab/Counter__Brew_counter/BREW_____machine'
def setup(path,gain):
    st=Usd.Stage.CreateNew(str(path))
    st.SetDefaultPrim(G.Xform.Define(st,'/World').GetPrim())
    G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.)
    for name,ref in [('Lab','../visual/usd/LabTwin_Editable.usdc'),('G1','../assets/G1Reach.usda'),('Lid','../assets/Hopper.usda')]+[('Cup'+str(i),'../assets/Tumbler.usda') for i in range(3)]:
        g=G.Xform.Define(st,'/World/'+name);g.GetPrim().GetReferences().AddReference(ref)
    st.GetPrimAtPath('/World/Lab/CUP_____payload').SetActive(False)
    def shift(p,v):
        g=G.Xformable(p);old=g.GetOrderedXformOps()
        op=g.AddTranslateOp(opSuffix='installation');op.Set(Gf.Vec3d(*v))
        g.SetXformOpOrder([op]+old)
    for p in st.GetPrimAtPath(MACHINE+'/Casework').GetChildren():
        if p.GetName().startswith('Nozzle') or p.GetName()=='Trim_lettering':shift(p,(0,0,.028))
        if p.GetName().startswith('Twin_spout'):shift(p,(0,0,.044))
    shift(st.GetPrimAtPath('/World/Lab/Counter__Brew_counter/Accessories__Counter_props/Accessories_____Cup_supply'),(-.14,0,0))
    for i,(k,z) in enumerate([(3,1.066),(4,1.082),(5,1.1),(8,1.119),(0,1.137),(1,1.159),(2,1.177)]):
        p=st.GetPrimAtPath('/World/Lab/Counter__Brew_counter/Accessories__Counter_props/Accessories_____PH_stationery_supplies8_'+str(k))
        if p:shift(p,(0,0,1.058+.0068*i-z))
    shift(st.GetPrimAtPath('/World/Lab/Counter__Brew_counter/Accessories__Counter_props/Accessories_____PH_stationery_supplies8_6'),(.042,-.021,-.096))
    # Graphite covers for the open cavities of the simplified research model; cosmetic only.
    def shell(name,p,scale,c,rough):
        q=G.Sphere.Define(st,'/World/G1/head_link/'+name);q.CreateRadiusAttr(1.)
        q.AddTranslateOp().Set(vec(p));q.AddScaleOp().Set(Gf.Vec3f(*scale))
        m=S.Material.Define(st,'/World/Covers/'+name)
        sh=S.Shader.Define(st,m.GetPath().AppendChild('Surface'));sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c))
        sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(.25)
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        S.MaterialBindingAPI.Apply(q.GetPrim()).Bind(m)
    shell('Cap',(-.013,0,.428),(.061,.057,.073),(.053,.063,.077),.38)
    shell('Faceplate',(.031,0,.419),(.030,.055,.049),(.007,.011,.019),.17)
    # USD delegates need a mutable xform on every replayed visual, including shared prototypes.
    for p in list(Usd.PrimRange(st.GetPrimAtPath('/World/G1'))):
        if p.IsInstance():p.SetInstanceable(False)
    for p in list(st.Traverse()):
        if p.IsA(G.BasisCurves):
            # Blender USD wrote unit-radius curves. Use the source file's bevel_depth.
            rad=dict(Pull=.0016,Conduit=.009,Umbrella=.009,Steam=.0055,Standby=.00058,
                     Shot=.0005,Drink=.00055,Handle=.012,Sorting=.0026,Woven=.0037,
                     Power=.004,Water=.006,Brush=.012,Earbud=.00155)
            q=G.BasisCurves(p)
            if p.GetName().endswith('_0'):p.SetActive(False);continue
            d=2*rad[p.GetName().split('_')[0]]
            pts=np.asarray(q.GetPointsAttr().Get())
            q.GetWidthsAttr().Set([d]*len(pts))
            q.GetExtentAttr().Set([Gf.Vec3f(*map(float,x)) for x in (pts.min(0)-d*.5,pts.max(0)+d*.5)])
        if p.IsA(P.Joint):p.SetActive(False);continue
        if p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.HasAPI(P.ArticulationRootAPI):p.RemoveAPI(P.ArticulationRootAPI)
        if p.HasAPI(P.CollisionAPI):P.CollisionAPI(p).CreateCollisionEnabledAttr(False)
        if p.GetTypeName().endswith('Light'):
            light=p.GetAttribute('inputs:intensity')
            light.Set(float(light.Get())*gain)
    g=UsdLux.DomeLight.Define(st,'/World/Ambient')
    g.CreateIntensityAttr(330.);g.CreateColorAttr(Gf.Vec3f(.94,.96,1.))
    g.CreateTextureFormatAttr('latlong')
    # Soft task lights reproduce the room's diffuse fill in the real-time renderer.
    for i,(p,power,r) in enumerate([((5.32,10.355,1.65),135,.38),((4.31,10.57,1.76),65,.3),((2.81,1.56,1.89),95,.35)]):
        l=UsdLux.SphereLight.Define(st,'/World/Bounce'+str(i))
        l.CreateIntensityAttr(float(power));l.CreateRadiusAttr(r);l.CreateNormalizeAttr(True)
        l.CreateColorAttr(Gf.Vec3f(1.,.959,.907))
        l.AddTranslateOp().Set(vec(p))
    for k,c in enumerate(['955a35','3e8088','414854']):
        mat=S.Shader.Get(st,'/World/Cup'+str(k)+'/Paint/M915331/Surface')
        if mat:mat.GetInput('diffuseColor').Set(Gf.Vec3f(*[(int(c[i:i+2],16)/255)**2.2 for i in (0,2,4)]))
    cam=G.Camera.Define(st,'/World/Film')
    cam.CreateHorizontalApertureAttr(36.)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
    st.GetRootLayer().Save()
def vec(x):return Gf.Vec3d(*map(float,x))
def axis(g):
    obj=G.Xformable(g)
    m=obj.MakeMatrixXform()
    def put(p):
        w=Gf.Quatd(float(p[6]),*map(float,p[3:6]))
        m.Set(Gf.Matrix4d().SetRotate(w).SetTranslateOnly(vec(p[:3])))
    return put
class Cinema:
    def __init__(self,st,args):
        self.st=st;self.args=args
        def prim(name):
            p=st.GetPrimAtPath(name);assert p,name
            return p
        self.cam=G.Camera(prim('/World/Film'))
        self.cam.GetVerticalApertureAttr().Set(36.*args.height/args.width)
        self.mat=self.cam.MakeMatrixXform()
        names=self.record=np.load(str(BASE/'records'/args.input))
        self.bones=[axis(prim('/World/G1/'+name)) for name in names['body_names']]
        self.cups=[axis(prim('/World/Cup'+str(i))) for i in range(3)]
        import json
        meta=json.loads(str(names["meta"])) if "meta" in names.files else {}
        layout=meta.get("params",{}).get("console","original")
        self.tactile=None
        if layout=="survey" and st.GetPrimAtPath('/World/Lab').GetAttribute('visibility').Get()!='invisible':
            from fascia import Tactile
            self.tactile=Tactile(st)
            import stock
            stock.install(st)
            import desktop_art
            desktop_art.fit(st,meta.get("params",{}).get("desk_zone","original"))
        self.key=[]
        for i,key in enumerate(('Power','Double','Aroma','Espresso')):
            attr=prim(MACHINE+f'/KEY_{i+1}_____'+key).GetAttribute('xformOp:translate')
            self.key.append((attr,attr.Get()))
        self.lid=prim('/World/Lid/lid_link').GetAttribute('xformOp:translate')
        self.cap=prim(MACHINE+'/BREW_____hopper_lid').GetAttribute('xformOp:translate')
        self.cap0=self.cap.Get()
        self.rich='fluid' in names.files
        if self.rich:
            from drinkfilm import CupView
            self.surfaces=[CupView(st,k) for k in range(3)]
    def select(self,n):
        self.n=n
        d=self.record
        self.body=d['body'][:,n] if d['body'].ndim==4 else d['body']
        multi=d['body'].ndim==4
        self.items=d['cups'][:,n] if multi else d['cups']
        self.panel=d['panel'][:,n] if multi else d['panel']
        if self.rich:
            import json,drinkfilm
            r=json.loads(str(d['meta']))
            self.lift=r['lift_frame']
            self.water=d['rinse'][:,n];self.brew=d['fluid'][:,n];self.status=d['status'][:,n]
            drinkfilm.frames(self)
        return len(self.body)
    def view(self,j):
        if self.rich:
            import drinkfilm
            self.surfaces[0].update(self.brew[j],self.status[j,4])
            self.surfaces[1].update(self.water[j],self.status[j,3])
            return drinkfilm.view(self,j)
        if j<236:return (5.357,10.754,1.017),(4.992,11.014,.868),46,0
        return (5.834,9.722,1.045),(4.91,10.682,.676),32,1
    def draw(self,j):
        rows=self.body[j]
        for update,row in zip(self.bones,rows):update(row)
        for update,row in zip(self.cups,self.items[j]):update(row)
        for (attr,p),v in zip(self.key,self.panel[j]):attr.Set(p+Gf.Vec3d(0,float(v),0))
        if self.tactile is not None and self.rich:self.tactile.set_state(int(self.status[j,0]))
        u=float(self.panel[j,4])
        self.lid.Set(Gf.Vec3d(5.001,11.060+u,1.139))
        self.cap.Set(self.cap0+Gf.Vec3d(0,u,0))
        eye,target,fl,cut=self.view(j)
        self.mat.Set(Gf.Matrix4d().SetLookAt(vec(eye),vec(target),Gf.Vec3d(0,0,1)).GetInverse())
        self.cam.GetFocalLengthAttr().Set(float(fl))
        return cut
def render(app,path,args):
    import omni.usd,omni.replicator.core as rep,carb
    from isaacsim.core.api import World
    from PIL import Image
    from imageio_ffmpeg import write_frames
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(path))
    for i in range(12):app.update()
    stage=ctx.get_stage()
    world=World(stage_units_in_meters=1.)
    world.reset()
    stage.SetEditTarget(stage.GetSessionLayer())
    film=Cinema(stage,args)
    w,h=args.width,args.height
    product=rep.create.render_product('/World/Film',(w,h))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([product])
    for n in args.ids:
        t0=time.monotonic()
        frames=film.select(n)
        movers=None
        if args.traffic:
            from movement import StageMotion
            assert len(args.ids)==1
            if args.chair:G.Imageable(stage.GetPrimAtPath('/World/Lab/S04__Chair_04_____retractable')).MakeInvisible()
            if args.entry:G.Imageable(stage.GetPrimAtPath('/World/Lab/Door_A_____hinge')).MakeInvisible()
            movers=StageMotion(stage,film,args)
            if args.wet:
                for s in range(2):
                    g=stage.GetPrimAtPath('/World/Traffic/Moist'+str(s))
                    if g:
                        # The editable floor is 1 mm above the collision plane.
                        op=g.GetAttribute('xformOp:translate')
                        op.Set(op.Get()+Gf.Vec3d(0.,0.,.001))
        if args.snap:steps=[min(i,frames-1) for i in args.snap]
        else:steps=list(range(args.start,min(args.stop,frames),2))
        encoder=None
        if not args.snap:
            encoder=write_frames(str(MOV/(args.tag+'_%03d.mp4'%n)),(w,h),fps=25,codec='libx264',macro_block_size=1,quality=None,
              output_params=['-crf','15','-preset','fast','-movflags','+faststart','-threads','4'])
            encoder.send(None)
        prev=-1000
        for j in steps:
            cut=film.draw(j)
            if movers:movers.apply(j)
            for _ in range(54 if prev==-1000 else (14 if prev!=cut or args.snap else args.subframes)):world.render()
            prev=cut
            img=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
            if encoder is not None:encoder.send(img)
            if args.snap or j%200==0:
                print('RENDER',n,j,img.shape,round(float(img.mean()),2),round(float(img.std()),2),round(time.monotonic()-t0,2),flush=True)
                Image.fromarray(img).save(str(MOV/(args.tag+'_%03d_%05d.png'%(n,j))))
        if encoder is not None:encoder.close()
        print('VIDEO',n,len(steps),round(time.monotonic()-t0,1),flush=True)
    rgb.detach([product]);product.destroy()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='proof.npz');p.add_argument('--tag',default='proof')
    p.add_argument('--ids',nargs='+',type=int,default=[0])
    p.add_argument('--width',type=int,default=600);p.add_argument('--height',type=int,default=810)
    p.add_argument('--snap',nargs='*',type=int);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=100000)
    p.add_argument('--gain',type=float,default=752);p.add_argument('--subframes',type=int,default=3)
    for key in ('traffic','entry','chair','seat','wet','blank'):p.add_argument('--'+key,action='store_true')
    p.add_argument('--persons',type=int,default=2)
    args=p.parse_args()
    path=MOV/(args.tag+'_replay.usda')
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=args.width,height=args.height,renderer='RayTracedLighting',
       multi_gpu=False,enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=2))
    global Usd,G,S,UsdLux,P,Gf,Sdf
    from pxr import Usd,UsdGeom as G,UsdShade as S,UsdLux,UsdPhysics as P,Gf,Sdf
    try:
        setup(path,args.gain)
        render(app,path,args)
    except Exception:traceback.print_exc();app.close();raise
    app.close()
if __name__=='__main__':main()
