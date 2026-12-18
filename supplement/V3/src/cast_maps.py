"""Material routing from the private stock bystander assets. No policy or episode data."""
from crowd import *
import hashlib
from pxr import UsdGeom
B=Path(__file__).resolve().parents[1]
def hasharray(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def gather(identifier,folder):
    asset=next(root.rglob(identifier+'*.usd'))
    stage=Usd.Stage.Open(str(asset))
    rows={'asset':identifier,'version':2,'usd':hasharray(asset.read_bytes())}
    for p in stage.Traverse():
        if not p.IsA(G.Mesh):continue
        k=pick_surface(p.GetName())
        if k not in ('face','specs','hair') or 'beardHair' in p.GetName():continue
        if k=='specs' and identifier not in ['83673a','a87772']:continue
        mesh=G.Mesh(p)
        vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype='f')
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype='i')
        index=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype='i')
        assert k+'_vertices' not in rows
        rows[k+'_vertices']=hasharray(vertices)
        take=np.ones(len(counts),bool)
        if k=='face':
            take=np.maximum.reduceat(vertices[index,2],np.r_[0,counts.cumsum()[:-1]])>.205
            tex=G.PrimvarsAPI(p).GetPrimvar('st1')
            assert tex and str(tex.GetInterpolation())=='faceVarying'
            st=np.array(tex.ComputeFlattened(),dtype='f')
            assert st.shape==(len(index),2)
            st=st[np.repeat(take,counts)]
            st[:,0]/=3
            assert st.min()>=0 and st.max()<=1.
            rows['diffuse_uv']=st
        labels=np.zeros(len(take),'i')
        for sub in p.GetChildren():
            if not sub.IsA(G.Subset):continue
            ids=np.asarray(sub.GetAttribute('indices').Get(),dtype='i')
            nm=sub.GetName()
            if k=='specs':
                labels[ids]={'screwSG':2,'frameSG':0,'glassesSG':1}[nm]
            elif k=='face' and 'HIDDEN' in nm:
                labels[ids]=1
        rows[k+'_labels']=labels[take]
        rows[k+'_faces']=hasharray(index[np.repeat(take,counts)])
        print(identifier,k,len(counts),np.bincount(labels[take]),flush=True)
    assert 'diffuse_uv' in rows
    f=folder/(identifier+'.npz')
    if f.exists():
        z=np.load(f,allow_pickle=False)
        assert set(z.files)==set(rows) and all(np.array_equal(z[k],v) for k,v in rows.items())
    else:np.savez_compressed(f,**rows)
    return hasharray(f.read_bytes())
if __name__=='__main__':
    folder=B/'visual'/'wardrobe'
    folder.mkdir(exist_ok=True)
    table={k:gather(k,folder) for k in selected}
    (folder/'index.json').write_text(json.dumps(table,indent=2))
    print('CAPTURED',table,flush=True)
