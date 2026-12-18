"""A stand-alone USD for reviewing the reconstructed appliance and D02 clutter.
No robot or result overlays. The camera poses are derived from the source MP4.
"""
from pathlib import Path
import numpy as np,json
from pxr import Usd,UsdGeom as G,UsdShade as S,UsdLux,UsdPhysics as P,Gf,Sdf
import cinema,desktop_art,fascia
from station_metric import cameras,pose_to_station
from desktop_metric import local_camera
base=Path(__file__).resolve().parents[1]
def take(st,name,v,pose):
    g=G.Camera.Define(st,'/World/SurveyCameras/'+name)
    w,h=v['w'],v['h']
    fx=v['K'][0][0]
    g.CreateHorizontalApertureAttr(36.);g.CreateVerticalApertureAttr(36.*h/w)
    g.CreateFocalLengthAttr(36.*fx/w)
    g.CreateClippingRangeAttr(Gf.Vec2f(.017,40.))
    m=pose@np.diag([1.,-1.,-1.,1.])
    g.AddTransformOp().Set(Gf.Matrix4d(*m.T.ravel().tolist()))
    return dict(file=v['source'],matrix=m.tolist(),width=w,height=h,lens=36.*fx/w)
def build(zone='observed'):
    assert zone in ('original','observed')
    for k,v in dict(Usd=Usd,G=G,S=S,UsdLux=UsdLux,P=P,Gf=Gf,Sdf=Sdf).items():setattr(cinema,k,v)
    f=base/('visual/LabTwin_Detail.usda' if zone=='observed' else 'visual/LabTwin_H1.usda')
    cinema.setup(f,752.)
    st=Usd.Stage.Open(str(f))
    for name in ('Cup0','Cup1','Cup2','G1','Covers','Film','Lid','Ambient'):
        st.RemovePrim('/World/'+name)
    st.GetPrimAtPath('/World/Lab').GetReferences().SetReferences([Sdf.Reference('./usd/LabTwin_Editable.usdc')])
    panel=fascia.Tactile(st);panel.set_state(7)
    desktop_art.fit(st,zone)
    import stock
    stock.install(st)
    t=json.loads((base/'Twin/desktop.json').read_text())['map']
    theta=json.loads((base/'Twin/station.json').read_text())['q']
    views=cameras()
    index={}
    for v in views:
        if v['source'][6:10] in ('0300','0306','1464','0948','2412','2904','3648'):
            name='Counter'+v['source'][6:10]
            matrix=pose_to_station(v['pose'],theta)
        elif v['i'] in (6,10,425,431,442):
            name='D02_'+v['source'][6:10]
            matrix=local_camera(v,t)
        else:continue
        index[name]=take(st,name,v,matrix)
    print('CAMERA_IDS',list(index.keys()))
    if zone=='observed':(f.parent/'DetailCameras.json').write_text(json.dumps(index,indent=1))
    else:assert list(index)==list(json.loads((f.parent/'DetailCameras.json').read_text()))
    st.GetRootLayer().Save()
    st=None
    check=Usd.Stage.Open(str(f))
    assert not check.GetPrimAtPath('/World/G1')
    assert len(check.GetPrimAtPath('/World/SurveyCameras').GetChildren())==12
    for p in check.Traverse():
        if p.GetTypeName()=='Shader' and p.GetAttribute('inputs:file'):
            assert p.GetAttribute('inputs:file').Get().resolvedPath,p.GetPath()
    print('CLEAN_USD',f.name,f.stat().st_size,sum(1 for _ in check.Traverse()))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--zone',default='observed')
    build(p.parse_args().zone)
