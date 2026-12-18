"""Isaac Sim RTX view of the real reconstructed room and recorded robot. No image compositing."""
import argparse, os, time, json, numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
base=Path(__file__).resolve().parents[1];dest=base/'movies';twin=base/'Twin'
def run(app,args):
    import cinema
    from pxr import Usd,UsdGeom as G,UsdShade as S,UsdLux,UsdPhysics as P,Gf,Sdf,UsdVol as V
    for k,v in dict(Usd=Usd,G=G,S=S,UsdLux=UsdLux,P=P,Gf=Gf,Sdf=Sdf).items():setattr(cinema,k,v)
    from isaacsim.core.api import World
    import omni.usd,omni.replicator.core as rep,carb
    from PIL import Image
    name=args.field;root=dest/(args.tag+'_survey.usda')
    cinema.setup(root,0.)
    ctx=omni.usd.get_context()
    work=Usd.Stage.Open(str(root))
    G.Imageable(work.GetPrimAtPath('/World/Lab')).MakeInvisible()
    G.Imageable(work.GetPrimAtPath('/World/Lid')).MakeInvisible()
    work.GetPrimAtPath('/World/Ambient').GetAttribute('inputs:intensity').Set(args.dome)
    if args.led:
        import relight
        relight.install(work,args.led,args.window)
    q=G.Xform.Define(work,'/World/Scan')
    q.GetPrim().GetReferences().AddReference('../Twin/'+name+'_training.usda')
    if args.coat:
        import coat
        coat.install(work,args.coat)
        coat.panels(work,args.fill)
    panels={}
    if args.surfaces:
        for view in sorted(set(int(t.split(':')[0]) for t in args.pairs)):
            data=twin/'surfaces'/f'S{view:03d}.usdc'
            if not data.exists():continue
            path=f'/World/Detail/S{view:03d}'
            patch=G.Xform.Define(work,path)
            patch.GetPrim().GetReferences().AddReference('../Twin/surfaces/'+data.name)
            if args.edges:
                f=twin/'surfaces'/f'S{view:03d}_{args.edges}.usdc'
                assert f.exists(),f
                detail=G.Xform.Define(work,path+'/Edges')
                detail.GetPrim().GetReferences().AddReference('../Twin/surfaces/'+f.name)
            patch.CreateVisibilityAttr('invisible')
            if (args.entry and view not in (0,1)) or (args.chair and (view in (0,1) or view>=6)):
                item=work.GetPrimAtPath(path+'/Props')
                if item:G.Imageable(item).MakeInvisible()
            panels[view]=path
    if args.no_splat or args.edges:
        G.Imageable(work.GetPrimAtPath('/World/Scan/Vision/Survey')).MakeInvisible()
    if args.luma!=1.:
        for path in panels.values():
            for kind in ['Interior','Paving']:
                for mode in ('diffuseColor','emissiveColor'):
                    node=work.GetPrimAtPath(path+'/'+kind+'/'+mode)
                    if node:
                        attr=node.GetAttribute('inputs:scale');v=attr.Get()
                        attr.Set(Gf.Vec4f(v[0]*args.luma,v[1]*args.luma,v[2]*args.luma,1.))
    for p in work.Traverse():
        if str(p.GetPath()).startswith('/World/Scan') and p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    work.GetRootLayer().Save();work=None
    cfg=carb.settings.get_settings()
    if args.mode=='PathTracing':
        if args.raw:
            cfg.set('/rtx/pathtracing/optixDenoiser/enabled', False)
        cfg.set('/rtx/pathtracing/spp',4)
        cfg.set('/rtx/pathtracing/totalSpp',args.spp)
        cfg.set('/rtx/pathtracing/maxBounces',3)
    assert ctx.open_stage(str(root))
    for i in range(24):app.update()
    stage=ctx.get_stage()
    world=World(stage_units_in_meters=1.);world.reset()
    stage.SetEditTarget(stage.GetSessionLayer())
    film=cinema.Cinema(stage,args)
    film.select(args.id)
    film.draw(0)
    if args.person:
        from crowd import Human
        guest=Human(stage,'/World/TestGuest',args.person,args.style,1.,not args.blank)
        guest.pose((1.46,6.64,0.),.06,.37,1.674,False,1.)
    movers=StageMotion(stage,film,args) if args.traffic else None
    field=stage.GetPrimAtPath('/World/Scan/Vision/Survey')
    assert field
    print('FIELD',field.GetTypeName(),len(field.GetAttribute('positions').Get()),field.GetAttribute('radiance:sphericalHarmonicsDegree').Get(),flush=True)
    product=rep.create.render_product('/World/Film',(args.width,args.height))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    names=[G.Imageable(stage.GetPrimAtPath('/World/'+x)) for x in ['G1','Cup0','Cup1','Cup2']]
    encoder=None
    if args.clip:
        from imageio_ffmpeg import write_frames
        view,lo,hi=args.clip
        assert len(args.pairs) and 0<=lo<hi<=len(film.body)
        fn=dest/(args.tag+'.mp4')
        assert not fn.exists()
        encoder=write_frames(str(fn),(args.width,args.height),fps=25,codec='libx264',macro_block_size=1,quality=None,
                            output_params=['-crf','14','-preset','fast','-movflags','+faststart','-threads','3'])
        encoder.send(None)
        print('SEQUENCE',fn.name,args.input,args.id,args.clip,len(args.pairs),flush=True)
    for order,vj in enumerate(args.pairs):
        v,j=map(int,vj.split(':'));t0=time.time()
        film.draw(max(0,j))
        if movers:movers.apply(max(0,j))
        for idx,pn in panels.items():G.Imageable(stage.GetPrimAtPath(pn)).GetVisibilityAttr().Set('inherited' if idx==v else 'invisible')
        if args.person:
            guest.pose((1.19+.0072*(j%71),6.636,0.),(-.154 if j<0 else -.712),.17+.006*(j%101),1.674,j>4000,1.)
        for k,g in enumerate(names):g.GetVisibilityAttr().Set('inherited' if j>=0 and k<2 else 'invisible')
        for k in (0,1):
            for m in (1,2):G.Imageable(stage.GetPrimAtPath(f'/World/Water{k}_{m}')).MakeInvisible()
        src=G.Camera(stage.GetPrimAtPath(f'/World/Scan/Vision/Sensors/C{v:03d}'))
        ma=G.Xformable(src).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        if args.travel:
            ma.SetTranslateOnly(ma.ExtractTranslation()+ma.TransformDir(Gf.Vec3d(args.travel,.0,0.)))
        film.mat.Set(ma)
        fl=src.GetFocalLengthAttr().Get()/src.GetHorizontalApertureAttr().Get()*36.
        film.cam.GetFocalLengthAttr().Set(float(fl*args.zoom))
        frames=(20 if args.mode!='PathTracing' else 10+args.spp//4)
        if encoder is not None and order>0:
            frames=4 if args.mode!='PathTracing' else 3+args.spp//4
        for i in range(frames):world.render()
        first=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
        if args.mode=='RayTracedLighting' and args.spp>1:
            # Sample averaging only for a stationary exposure, with fixed robot and camera transforms.
            avg=first.astype('f')
            for _ in range(args.spp-1):
                world.render();avg+=np.asarray(rgb.get_data())[:,:,:3]
            first=np.rint(avg/args.spp).astype(np.uint8)
        if encoder is not None:
            encoder.send(first)
            if order%40:continue
        print('PHOTO',vj,first.shape,first.mean(),first.std(),time.time()-t0,flush=True)
        f=dest/f'{args.tag}_{v:03d}_{j:05d}.png';Image.fromarray(first).save(f)
    if encoder is not None:encoder.close()
    rgb.detach([product]);product.destroy()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--field',default='origin');a.add_argument('--input',default='retreat36.npz');a.add_argument('--id',default=0,type=int)
    a.add_argument('--tag',default='origin');a.add_argument('--width',type=int,default=588);a.add_argument('--height',type=int,default=784)
    a.add_argument('--pairs',nargs='+',default=['141:-1','141:3018','141:3382','139:3920','138:4260','137:5060'])
    a.add_argument('--dome',default=152.,type=float);a.add_argument('--spp',type=int,default=72)
    a.add_argument('--zoom',type=float,default=1.);a.add_argument('--mode',default='PathTracing')
    a.add_argument('--person',default='');a.add_argument('--style',default=2,type=int)
    a.add_argument('--blank',action='store_true');a.add_argument('--raw',action='store_true')
    a.add_argument('--led',type=float,default=0.);a.add_argument('--window',type=float,default=0.)
    a.add_argument('--surfaces',action='store_true');a.add_argument('--travel',type=float,default=0.)
    a.add_argument('--no-splat',action='store_true')
    a.add_argument('--luma',type=float,default=1.)
    a.add_argument('--edges',default='')
    a.add_argument('--coat',default='')
    a.add_argument('--fill',type=float,default=.7)
    for k in ('traffic','entry','chair','seat','wet'):a.add_argument('--'+k,action='store_true')
    a.add_argument('--persons',type=int,default=2)
    a.add_argument('--clip',nargs=3,type=int,help='Source camera index, first raw 50 Hz frame, exclusive last')
    args=a.parse_args()
    if args.clip:
        v,i,k=args.clip;args.pairs=[f'{v}:{j}' for j in range(i,k,2)]
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,width=args.width,height=args.height,renderer=args.mode,multi_gpu=False,
        enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=4))
    from movement import StageMotion
    try:run(app,args)
    except Exception:
        import traceback
        traceback.print_exc();app.close();raise
    app.close()
