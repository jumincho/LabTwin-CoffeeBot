"""Split existing floor and west wall. Single, coplanar low friction region."""
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
s=Usd.Stage.CreateNew('Wet.usda')
root=G.Xform.Define(s,'/Lab')
root.GetPrim().GetReferences().AddReference('./Traffic.usda')
s.SetDefaultPrim(root.GetPrim());G.SetStageMetersPerUnit(s,1.)
G.SetStageUpAxis(s,G.Tokens.z)
for i in [0,1]:s.OverridePrim('/Lab/box%d'%i).SetActive(False)
def box(name,x,y,w,d,z=-.06,h=.12):
    g=G.Cube.Define(s,'/Lab/'+name);g.CreateSizeAttr(1)
    g.AddTranslateOp().Set(Gf.Vec3d(x,y,z));g.AddScaleOp().Set(Gf.Vec3f(w,d,h))
    P.CollisionAPI.Apply(g.GetPrim())
    return g
box('south',4,2.10,8,4.2);box('north',4,8.3,8,6.6)
box('west',.475,4.6,.95,.80);box('east',4.72,4.6,6.56,.80)
g=box('wet',1.195,4.6,.49,.80)
m=S.Material.Define(s,'/Lab/Slick')
a=P.MaterialAPI.Apply(m.GetPrim())
a.CreateStaticFrictionAttr(.16);a.CreateDynamicFrictionAttr(.11);a.CreateRestitutionAttr(0.)
m.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
from pxr import Sdf
m.GetPrim().CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set('min')
S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m,materialPurpose='physics')
box('wallWestA',-.07,3.131,.14,6.262,1.34,2.68)
box('wallWestB',-.07,9.366,.14,4.468,1.34,2.68)
box('hall',-1.1,6.697,2.2,1.46)
s.GetRootLayer().Save()
