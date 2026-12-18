"""Build portable particle field with collision proxies, plus matched legacy camera rig."""
from pxr import Usd,UsdGeom as G, UsdVol as V, UsdPhysics as P, Gf, Vt
import torch,numpy as np,json,sys
from pathlib import Path
import os
sdir=Path(sys.argv[1] if len(sys.argv)>1 else 'recon')
meta=json.load(open('recon/views.json'))
def rig(st):
    for i,d in enumerate(meta):
        if not d['test']:continue
        c=G.Camera.Define(st,f'/Bench/C{i:03d}')
        c.CreateHorizontalApertureAttr(18);c.CreateVerticalApertureAttr(32)
        c.CreateFocalLengthAttr(d['K'][0][0]*18/378)
        c.CreateClippingRangeAttr(Gf.Vec2f(.18,100))
        mat=np.array(d['pose'])@np.diag([1,-1,-1,1])
        c.AddTransformOp().Set(Gf.Matrix4d(*mat.T.ravel().tolist()))
def base(name):
    st=Usd.Stage.CreateNew(str(sdir/name));G.SetStageMetersPerUnit(st,1.)
    G.SetStageUpAxis(st,G.Tokens.z);st.SetDefaultPrim(G.Xform.Define(st,'/Bench').GetPrim())
    rig(st);return st
b=base('Legacy.usda')
b.DefinePrim('/Bench/Lab','Xform').GetReferences().AddReference('../../studio/CoffeeLab.usdc')
b.GetRootLayer().Save()
p=torch.load(sdir/'scene.pt',map_location='cpu',weights_only=True)
st=base('Linear.usdc' if os.getenv('LINEAR') else 'LabField.usdc')
f=V.ParticleField3DGaussianSplat.Define(st,'/Bench/Office')
xyz=p['means'];sc=p['scales'].exp().clamp(max=.25);a=p['opacities'].sigmoid()
q=torch.nn.functional.normalize(p['quats'],dim=-1)
rgb=p['colors'].clamp(0,1)
if os.getenv('LINEAR'):
    rgb=torch.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
def vec(x):return Vt.Vec3fArray.FromNumpy(x.contiguous().numpy())
f.CreatePositionsAttr(vec(xyz))
f.CreateScalesAttr(vec(sc))
f.CreateOrientationsAttr(Vt.QuatfArray.FromNumpy(q[:,[1,2,3,0]].contiguous().numpy()))
f.CreateOpacitiesAttr(Vt.FloatArray.FromNumpy(a.contiguous().numpy()))
f.CreateRadianceSphericalHarmonicsDegreeAttr(0)
f.CreateRadianceSphericalHarmonicsCoefficientsAttr(vec((rgb-.5)/.28209479177))
f.CreateExtentAttr(vec(torch.stack((xyz.amin(0)-.6,xyz.amax(0)+.6))))
f.CreateDisplayColorPrimvar('vertex').Set(vec(rgb))
phys=Usd.Stage.Open('../coffee/BrewFloor.usdc')
from pxr import Sdf
G.Xform.Define(st,'/Bench/Collision')
for ch in phys.GetDefaultPrim().GetChildren():
    if ch.HasAPI(P.CollisionAPI):
        Sdf.CopySpec(phys.GetRootLayer(),ch.GetPath(),st.GetRootLayer(),'/Bench/Collision/'+ch.GetName())
P.Scene.Define(st,'/Bench/Physics').CreateGravityMagnitudeAttr(9.81)
st.GetRootLayer().Save()
print(len(xyz),sum(1 for ch in st.Traverse() if ch.HasAPI(P.CollisionAPI)),str(f.GetOrientationsAttr().Get()[0]),q[0].tolist())
