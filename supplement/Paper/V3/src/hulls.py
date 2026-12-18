"""Attach conservative non-visual contact envelopes to the existing G1 links.
All inertial properties and drives are inherited from the same physical G1Reach robot."""
from pxr import Usd,UsdGeom as G,UsdPhysics as P,Gf,Sdf
from pathlib import Path
s=Usd.Stage.CreateNew(str(Path(__file__).resolve().parents[1]/'assets'/'WholeBody.usda'))
G.SetStageMetersPerUnit(s,1.);G.SetStageUpAxis(s,G.Tokens.z)
s.SetDefaultPrim(G.Xform.Define(s,'/g1').GetPrim())
s.GetDefaultPrim().GetReferences().AddReference('./G1Reach.usda')
def capsule(link,pt,r,h,axis='Z',yrot=0):
    p=s.GetPrimAtPath('/g1/'+link)
    assert p and p.HasAPI(P.RigidBodyAPI),link
    g=G.Capsule.Define(s,p.GetPath().AppendChild('ImpactHull'))
    g.CreateRadiusAttr(r);g.CreateHeightAttr(h);g.CreateAxisAttr(axis)
    g.AddTranslateOp().Set(Gf.Vec3d(*pt))
    if yrot:g.AddRotateYOp().Set(float(yrot))
    g.CreateVisibilityAttr('invisible')
    prim=g.GetPrim()
    P.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema('PhysxCollisionAPI')
    for key,v in [('restOffset',0.),('contactOffset',.0015)]:
        prim.CreateAttribute('physxCollision:'+key,Sdf.ValueTypeNames.Float).Set(v)
capsule('pelvis',(0,0,-.054),.081,.095,'Y')
capsule('head_link',(0,0,.402),.062,.081)
for k in ['left','right']:
    capsule(k+'_hip_roll_link',(.01,0,-.068),.058,.08)
    capsule(k+'_hip_yaw_link',(-.042,0,-.095),.053,.15,'Z',24.)
    capsule(k+'_knee_link',(0,0,-.14),.043,.208)
    capsule(k+'_shoulder_roll_link',(0,0,-.093),.043,.144)
    capsule(k+'_elbow_pitch_link',(.097,0,0),.035,.143,'X')
capsule('left_palm_link',(.065,0,0),.037,.071,'X')
s.GetRootLayer().Save()
print('Collision primitives',sum(p.HasAPI(P.CollisionAPI) for p in s.Traverse()))
