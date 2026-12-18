"""Build a Z-up OpenUSD 3DGS radiance layer and a registered physics variant for Isaac Sim."""
from pathlib import Path
from pxr import Usd, UsdGeom as G, UsdVol as V, UsdPhysics as P, UsdShade as S, Gf,Vt,Sdf
import torch,math,numpy as np,json,sys,hashlib,os,argparse
base=Path(__file__).resolve().parents[1];src=base/'records/field';assets=base/'assets';dest=base/'Twin';dest.mkdir(exist_ok=True)
def new(fn):
    st=Usd.Stage.CreateNew(str(fn))
    st.SetDefaultPrim(G.Xform.Define(st,'/Twin').GetPrim())
    G.SetStageMetersPerUnit(st,1.);G.SetStageUpAxis(st,G.Tokens.z)
    return st
def vec(x):return Vt.Vec3fArray.FromNumpy(x.contiguous().numpy())
def field(st,p):
    f=V.ParticleField3DGaussianSplat.Define(st,'/Twin/Survey')
    q=torch.nn.functional.normalize(p['quats'],dim=-1)
    xyz=p['means'];sc=p['scales'].exp().clamp(max=.25);opacity=p['opacities'].sigmoid()
    dc=p['colors'].clamp(0,1)
    sh=(dc[:,None,:]-.5)/.28209479177387814
    if 'sh' in p:sh=torch.cat([sh,p['sh']],1)
    deg=int(math.sqrt(sh.shape[1]))-1
    assert sh.shape[1]==(deg+1)**2
    f.CreatePositionsAttr(vec(xyz));f.CreateScalesAttr(vec(sc))
    f.CreateOrientationsAttr(Vt.QuatfArray.FromNumpy(q[:,[1,2,3,0]].contiguous().numpy()))
    f.CreateOpacitiesAttr(Vt.FloatArray.FromNumpy(opacity.contiguous().numpy()))
    f.CreateRadianceSphericalHarmonicsDegreeAttr(deg)
    f.CreateRadianceSphericalHarmonicsCoefficientsAttr(vec(sh.reshape(-1,3)))
    f.CreateExtentAttr(vec(torch.stack((xyz.amin(0)-.75,xyz.amax(0)+.75))))
    f.CreateDisplayColorPrimvar('vertex').Set(vec(dc))
    print('NATIVE',len(xyz),deg,sh.shape,flush=True)
    return deg
def camera(st,v):
    c=G.Camera.Define(st,'/Twin/Sensors/C%03d'%v['i'])
    c.CreateHorizontalApertureAttr(24.)
    c.CreateVerticalApertureAttr(24.*v['h']/v['w'])
    c.CreateFocalLengthAttr(24.*v['K'][0][0]/v['w'])
    c.CreateClippingRangeAttr(Gf.Vec2f(.18,60))
    mat=np.array(v['pose'])@np.diag([1,-1,-1,1])
    c.AddTransformOp().Set(Gf.Matrix4d(*mat.T.ravel().tolist()))
    c.GetPrim().SetCustomDataByKey('rgbTest',bool(v['test']))
def reference(st,name,ref):
    g=G.Xform.Define(st,'/Twin/'+name)
    g.GetPrim().GetReferences().AddReference(ref)
    return g
def collision(st):
    reference(st,'Room','../assets/VariableRoom.usda')
    s=reference(st,'Seat','../assets/S04.usda')
    s.AddTranslateOp(opSuffix='measurement').Set(Gf.Vec3d(2.89,2.121,0.))
    P.RigidBodyAPI(s.GetPrim()).CreateKinematicEnabledAttr(True)
    door=G.Cube.Define(st,'/Twin/Entry')
    door.CreateSizeAttr(1.);door.CreateVisibilityAttr('invisible')
    door.AddTranslateOp().Set(Gf.Vec3d(.068,6.695,1.018))
    door.AddScaleOp().Set(Gf.Vec3f(.043,.856,2.025))
    P.CollisionAPI.Apply(door.GetPrim())
    for i in range(6):
        obj=G.Cube.Define(st,f'/Twin/DryTiles/T{i}')
        obj.CreateVisibilityAttr('invisible');obj.CreateSizeAttr(1.)
        obj.AddTranslateOp().Set(Gf.Vec3d(1.14+.72*(i%2),4.38+.72*(i//2),-.06))
        obj.AddScaleOp().Set(Gf.Vec3f(.72,.72,.12))
        P.CollisionAPI.Apply(obj.GetPrim())
    mat=S.Material.Define(st,'/Twin/Materials/Dry')
    friction=P.MaterialAPI.Apply(mat.GetPrim())
    friction.CreateStaticFrictionAttr(.95);friction.CreateDynamicFrictionAttr(.86)
    S.MaterialBindingAPI.Apply(st.GetPrimAtPath('/Twin/DryTiles')).Bind(mat,materialPurpose='physics')
    P.Scene.Define(st,'/Twin/Physics').CreateGravityMagnitudeAttr(9.81)
    return sum(p.HasAPI(P.CollisionAPI) for p in st.Traverse())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(name):
    folder=src/name
    meta=json.loads(((folder/'cameras.json') if (folder/'cameras.json').exists() else (src/'meta.json')).read_text())
    root=dest/(name+'_field.usdc')
    st=new(root)
    p=torch.load(folder/'scene.pt',weights_only=True,map_location='cpu')
    deg=field(st,p)
    for v in meta:camera(st,v)
    st.GetRootLayer().Save();st=None
    stage=dest/(name+'_twin.usda')
    prop=new(stage)
    prop.GetDefaultPrim().GetReferences().AddReference('../assets/VariableRoom.usda')
    visual=reference(prop,'Vision','./'+root.name)
    visual.GetPrim().SetInstanceable(True)
    prop.GetRootLayer().Save();prop=None
    destfile=dest/(name+'_training.usda')
    room=new(destfile)
    reference(room,'Vision','./'+root.name)
    count=collision(room)
    room.GetRootLayer().Save()
    s=Usd.Stage.Open(str(destfile))
    g=V.ParticleField3DGaussianSplat.Get(s,'/Twin/Vision/Survey')
    samples=len(g.GetPositionsAttr().Get())
    assert samples==len(p['means']) and len(g.GetRadianceSphericalHarmonicsCoefficientsAttr().Get())==samples*(deg+1)**2
    assert count>=180 and count==sum(p.HasAPI(P.CollisionAPI) for p in s.Traverse())
    env=Usd.Stage.Open(str(stage))
    assert V.ParticleField3DGaussianSplat.Get(env,'/Twin/Vision/Survey')
    nbase=sum(p.HasAPI(P.CollisionAPI) for p in env.Traverse())
    assert nbase==count-11,(nbase,count)
    check=dict(model=name,base_colliders=nbase,gaussians=samples,sh_degree=deg,calibrated_cameras=len(meta),physics_colliders=count,sha256={path.name:digest(path) for path in [folder/'scene.pt',root,destfile,stage,assets/'VariableRoom.usda',assets/'TrainingRoom.usdc',assets/'S04.usda']})
    print('COMPOSED',check)
    (dest/(name+'_audit.json')).write_text(json.dumps(check,indent=2))
if __name__=='__main__':run(sys.argv[1])
