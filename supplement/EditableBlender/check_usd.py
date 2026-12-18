"""Restore Blender's camera formats with --cameras, then verify the USD independently."""
from pathlib import Path
from collections import Counter
import hashlib,json,math,sys
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'tools/openusd'))
from pxr import Usd, UsdGeom, Gf
def read(stage):
    return Usd.Stage.Open(str(stage))
path=B/'usd/LabTwin_Editable.usdc'
s=read(path)
if '--cameras' in sys.argv:
    # Blender 4.5 exports this orthographic camera's transform without a lens.
    plan=UsdGeom.Camera.Define(s,'/Lab/Top')
    plan.CreateProjectionAttr().Set(UsdGeom.Tokens.orthographic)
    plan.CreateClippingRangeAttr().Set(Gf.Vec2f(17.30,120.0))
    plan.CreateHorizontalApertureAttr().Set(125.7)
    # Blender sensors are set to HORIZONTAL. Preserve each target's own aspect ratio.
    for prim in s.Traverse():
        if prim.GetTypeName()!='Camera':continue
        cam=UsdGeom.Camera(prim)
        w,h=prim.GetAttribute('userProperties:frame_px').Get()
        cam.GetVerticalApertureAttr().Set(cam.GetHorizontalApertureAttr().Get()*h/w)
    plan.CreateFocusDistanceAttr().Set(19.8)
    s.GetRootLayer().Save()
    del plan, prim, cam, s
    s=read(path)
assert str(s.GetDefaultPrim().GetPath())=='/Lab'
assert str(UsdGeom.GetStageUpAxis(s))=='Z' and UsdGeom.GetStageMetersPerUnit(s)==1.
rows=json.loads((B/'objects.json').read_text(encoding='utf8'))
ref={o['name']:o['origin'] for o in rows}
ref.update(json.loads((B/'validation.json').read_text(encoding='utf8'))['panel_rest_m'])
assets={}; imgs=set(); delta=0.
for p in s.Traverse():
    assert not p.GetName().startswith('COL_'),p.GetPath()
    if p.GetTypeName()=='Camera':
        w,h=p.GetAttribute('userProperties:frame_px').Get()
        assert abs(p.GetAttribute('horizontalAperture').Get()/p.GetAttribute('verticalAperture').Get()-w/h)<1e-6
    if p.GetTypeName()=='Shader' and p.GetAttribute('inputs:file'):
        asset=p.GetAttribute('inputs:file').Get()
        assert asset.resolvedPath and asset.path.startswith('./textures/'),asset.path
        imgs.add(asset.path)
    key=p.GetAttribute('userProperties:source_id').Get()
    if key not in ref:continue
    if not p.GetAttribute('userProperties:asset_root').Get() and p.GetAttribute('userProperties:role').Get()!='Push button':continue
    assert key not in assets,key
    spot=UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    err=math.dist(spot,ref[key])
    assert err<1e-5,(key,spot,ref[key])
    delta=max(delta,err)
    assets[key]=dict(path=str(p.GetPath()),world_m=[round(v,6) for v in spot])
assert set(assets)==set(ref),set(ref)-set(assets)
assert len(imgs)>=7
counts=Counter(p.GetTypeName() for p in s.Traverse())
assert counts['Camera']==json.loads((B/'validation.json').read_text(encoding='utf8'))['cameras']
info=dict(checks='PASS',engine=Usd.GetVersion(),root='/Lab',axis='Z',meters_per_unit=1.,types=counts,
          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),world_error_m=delta,texture_files=sorted(imgs),
          transforms=assets,note='Static reference layer. OpenUSD transform and file-resolution checks only.')
(B/'usd_validation.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
print('USD PASS',counts,len(assets),'world points,',len(imgs),'relative textures. Max error (m)',delta)
