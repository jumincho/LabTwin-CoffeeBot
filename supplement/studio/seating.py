"""Convert NVIDIA ArchVis seating into lower poly geometry for multiple workstations."""
import os,requests,numpy as np,trimesh
from pathlib import Path
from pxr import Usd, UsdGeom as G
os.chdir(Path(__file__).resolve().parent)
for name in ['Steelbook','Phineas','Basic']:
    path=Path('assets')/(name+'.usd')
    if not path.exists():
        r=requests.get('https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/ArchVis/Commercial/Seating/'+path.name,timeout=120)
        r.raise_for_status();path.write_bytes(r.content)
    s=Usd.Stage.Open(str(path));a={}
    for p in s.Traverse():
        if not p.IsA(G.Mesh):continue
        g=G.Mesh(p)
        mat=np.array(g.ComputeLocalToWorldTransform(0))
        v=np.asarray(g.GetPointsAttr().Get())@mat[:3,:3]+mat[3,:3]
        ns=np.asarray(g.GetFaceVertexCountsAttr().Get())
        idx=np.asarray(g.GetFaceVertexIndicesAttr().Get())
        first=np.cumsum(ns)-ns
        f=np.concatenate([np.stack([idx[i],idx[i+k],idx[i+k+1]],1) for k in range(1,min(ns.max()-1,24)) if len(i:=first[ns>k+1])])
        if g.GetOrientationAttr().Get()=='leftHanded':f=f[:,::-1]
        ob=trimesh.Trimesh(v*.01,f)
        if len(f)>2500:ob=ob.simplify_quadric_decimation(face_count=max(1600,int(len(ob.faces)*.055)))
        a[p.GetName()+'_v']=ob.vertices
        a[p.GetName()+'_f']=ob.faces
    np.savez('assets/'+name+'.npz',**a)
    print(name,sum(len(x) for x in a.values()))
