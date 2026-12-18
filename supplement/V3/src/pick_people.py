from people_assets import *
from pxr import Sdf,Usd,UsdShade as S,UsdGeom as G
from pathlib import PurePosixPath
import re,posixpath
selected=['f50e69','a87772','83673a','d63572']
def clients():
    return [next((root/'DH_Characters').glob(k+'*')).name for k in selected]
def findmaps(f):
    l=Sdf.Layer.FindOrOpen(str(f))
    s=Usd.Stage.Open(l,load=Usd.Stage.LoadNone)
    textures=set()
    for p in s.Traverse():
        for a in p.GetAttributes():
            if a.GetTypeName()!=Sdf.ValueTypeNames.Asset or not a.HasAuthoredValue():continue
            x=a.Get()
            if not x:continue
            name=x.path
            if not name.lower().endswith(('.png','.jpg','.dds','.jpeg','.exr','.tif','.tga')):continue
            if '://' in name:continue
            path=posixpath.normpath((f.parent.relative_to(root)/name).as_posix())
            if path.startswith('DH_Characters/Common/') or path.startswith('DH_Characters/'+f.parent.name+'/'):textures.add(path)
    print('STAGE',f.name[:6],len(textures),[p.GetName()[:29] for p in s.Traverse() if p.IsA(G.Mesh) and (p.GetName().startswith('c_') or 'Hair' in p.GetName())],flush=True)
    return sorted(textures)
if __name__=='__main__':
    files=[f'DH_Characters/{k}/{k}.usd' for k in clients()]
    collect(files)
    maps=sorted(set(n for f in files for n in findmaps(root/f)))
    print('TEX',len(maps))
    (root/'maps.txt').write_text('\n'.join(maps)+'\n')
