"""Optional tactile proxy of the appliance measured in the supplied video.
Four XY contact locations are estimated from image landmarks. The machine's
static base, switch travel (13 mm), spring, cabinet and arm remain unchanged.
"""
import numpy as np, json,hashlib
from pathlib import Path
import functools
root=Path(__file__).resolve().parents[1]
asset=root/'assets'/'SurveyKeys.usda'
report=root/'Twin'/'keys.json'
labels=('Power','Double','Aroma','Espresso')
origin=np.array([5.001,11.018,.992])
def positions():
    record=json.loads((root/'Twin'/'station.json').read_text())
    xyz=np.array(record['cad_local'])
    panel=xyz[:4].mean(0)
    base=xyz[[12,11],2].mean()
    q=xyz[[12,11,8,5]].copy()
    q[:,0]+=5.001-panel[0]
    q[:,2]+=.992-base
    q[:,1]=origin[1]
    return q.round(4)
def build():
    from pxr import Usd,Gf,UsdGeom as G,UsdPhysics as P
    file=root.parent/'g1'/'Controls.usda'
    st=Usd.Stage.Open(str(file));assert st
    q=positions()
    for name,row in zip(labels,q-origin):
        body=st.GetPrimAtPath('/Panel/'+name)
        body.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*row.tolist()))
        key=st.GetPrimAtPath('/Panel/'+name+'/Key')
        key.GetAttribute('xformOp:scale').Set(Gf.Vec3f(.0235,.012,.022))
        assert key.HasAPI(P.CollisionAPI)
        axis=P.PrismaticJoint.Get(st,'/Panel/'+name+'_slide')
        axis.GetLocalPos0Attr().Set(Gf.Vec3f(*row.tolist()))
        np.testing.assert_allclose(axis.GetLocalPos0Attr().Get(),row,atol=.00001)
        print(name,row,axis.GetLowerLimitAttr().Get(),axis.GetUpperLimitAttr().Get())
    st.GetRootLayer().Export(str(asset))
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    report.write_text(json.dumps(dict(names=labels,locations=q.tolist(),image_fit=digest(root/'Twin/station.json'),
        width_mm=23.5,height_mm=22.,source=digest(file),asset=digest(asset),origin=origin.tolist()),indent=1))
    print('KEYS',q.tolist(),digest(asset))
@functools.lru_cache(None)
def keys():
    info=json.loads(report.read_text())
    assert hashlib.sha256(asset.read_bytes()).hexdigest()==info['asset']
    return [(x,z) for x,y,z in info['locations']]
def installed(e):
    return Path(e.cfg.scene.panel.spawn.usd_path).name==asset.name
def targets(e,spots,ready=None):
    if installed(e):
        spots=list(spots)
        for j,(x,z) in enumerate(keys()):
            spots[3+j]=(x-.016,10.970,z+.002)
        if ready is not None:
            ready=list(ready)
            for j,(x,z) in enumerate(keys()):
                ready[3+j]=(x-.016,10.929,z+.002)
    return (spots,ready) if ready is not None else spots
def console_class(room,layout):
    if layout=='original':return room
    if layout!='survey':raise ValueError(layout)
    from isaaclab.utils import configclass
    keys()
    @configclass
    class Console(room):
        def __post_init__(self):
            room.__post_init__(self)
            self.panel.spawn.usd_path=str(asset)
    return Console
if __name__=='__main__':build()
