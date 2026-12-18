"""The cluttered D02 transfer set, in the local frame registered by desktop_metric.
The landing patch and desk are fixed. Motions in the camera footage are never replayed as robot commands.
"""
import json,hashlib,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parents[1]
asset=base/'assets/D02Clutter.usda'
info=base/'Twin/clutter.json'
anchor=(2.85,.530,.740)
# x, y centre, full x, full y, height, yaw in degrees, base above tabletop, shape.
# The small items use additional backprojections in 4254.png. Sizes are approximate.
items={
 'Tin':(2.803,.548,.060,.060,.119,0.,.0004,'cylinder'),
 'Bottle':(2.772,.405,.083,.057,.224,7.,.0004,'box'),
 'Vial':(2.757,.496,.027,.027,.074,0.,.0004,'cylinder'),
 'Case':(2.869,.664,.048,.046,.022,6.,.0004,'box'),
 'Charm':(2.879,.608,.024,.047,.013,-16.,.0004,'box'),
 'Stick':(2.933,.664,.021,.126,.006,-4.,.0004,'box'),
 'ToyLegs':(2.946,.426,.107,.078,.099,0.,.0004,'box'),
 'ToyHead':(2.947,.432,.160,.130,.126,0.,.092,'box')}
def make():
    from pxr import Usd,UsdGeom as G,UsdPhysics as P,Gf,Sdf
    st=Usd.Stage.CreateNew(str(asset))
    G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.)
    prim=G.Xform.Define(st,'/Clutter').GetPrim()
    st.SetDefaultPrim(prim)
    m=P.MassAPI.Apply(prim)
    m.CreateMassAttr(2.);m.CreateDiagonalInertiaAttr(Gf.Vec3f(.1,.1,.1))
    m.CreateCenterOfMassAttr(Gf.Vec3f(0.,0.,0.))
    m.CreatePrincipalAxesAttr(Gf.Quatf(1.,0.,0.,0.))
    P.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    for name,(x,y,w,d,h,a,b,kind) in items.items():
        route='/Clutter/'+name
        if kind=='cylinder':
            g=G.Cylinder.Define(st,route)
            g.CreateAxisAttr('Z');g.CreateRadiusAttr(w*.5);g.CreateHeightAttr(h)
        else:
            g=G.Cube.Define(st,route);g.CreateSizeAttr(1.)
        g.AddTranslateOp().Set(Gf.Vec3d(x-anchor[0],y-anchor[1],b+h*.5))
        g.AddRotateZOp().Set(a)
        if kind=='box':g.AddScaleOp().Set(Gf.Vec3f(w,d,h))
        g.CreateVisibilityAttr('invisible')
        q=g.GetPrim()
        P.CollisionAPI.Apply(q);q.AddAppliedSchema('PhysxCollisionAPI')
        for key,v in [('contactOffset',.0008),('restOffset',0.)]:
            q.CreateAttribute('physxCollision:'+key,Sdf.ValueTypeNames.Float).Set(v)
    st.GetRootLayer().Save()
    recipe=dict(origin=anchor,items=items,source='desktop.json',
                desktop_sha256=hashlib.sha256((base/'Twin/desktop.json').read_bytes()).hexdigest(),
                asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest())
    info.write_text(json.dumps(recipe,indent=1))
    print('D02',recipe['asset_sha256'],len(items))
def instrument(room,zone):
    if zone=='original':return room
    assert zone=='observed'
    from lab import sim,configclass,RigidObjectCfg
    from proof import watch
    data=json.loads(info.read_text())
    assert hashlib.sha256(asset.read_bytes()).hexdigest()==data['asset_sha256']
    assert hashlib.sha256((base/'Twin/desktop.json').read_bytes()).hexdigest()==data['desktop_sha256']
    @configclass
    class Clutter(room):
        clutter=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Clutter',spawn=sim.UsdFileCfg(
            usd_path=str(asset),activate_contact_sensors=True,rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=anchor))
        clutter_impact=watch('Clutter',[],False)
        def __post_init__(self):
            room.__post_init__(self)
            self.clutter_impact.history_length=4
    return Clutter
def maximum(e):
    data=e.scene['clutter_impact'].data.net_forces_w_history.torch
    return data.reshape(e.n,-1,3).norm(dim=2).max(1).values
if __name__=='__main__':make()
