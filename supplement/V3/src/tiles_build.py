"""Split the west aisle into flush, physical material tiles. Wetness is chosen once at reset."""
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf,Sdf
A=Path(__file__).resolve().parents[1]/'assets'
s=Usd.Stage.CreateNew(str(A/'VariableRoom.usda'))
G.SetStageMetersPerUnit(s,1.);G.SetStageUpAxis(s,G.Tokens.z)
t=G.Xform.Define(s,'/Twin')
s.SetDefaultPrim(t.GetPrim())
t.GetPrim().GetReferences().AddReference('./TrainingRoom.usdc')
def size(k,x0,x1,y0,y1):
    b=s.GetPrimAtPath('/Twin/Collision/'+k)
    b.GetAttribute('xformOp:translate').Set(Gf.Vec3d((x0+x1)/2,(y0+y1)/2,-.06))
    b.GetAttribute('xformOp:scale').Set(Gf.Vec3f(x1-x0,y1-y0,.12))
size('North',0,8,6.18,11.6)
size('South',0,8,0,4.02)
size('West',0,.78,4.02,6.18)
size('East',2.22,8,4.02,6.18)
s.GetPrimAtPath('/Twin/Collision/Wet').SetActive(False)
s.GetRootLayer().Save()
print('ROOM',sum(p.HasAPI(P.CollisionAPI) for p in s.Traverse()))
