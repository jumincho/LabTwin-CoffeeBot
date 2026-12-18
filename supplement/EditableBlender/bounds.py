"""Read back exact mesh components from the saved .blend in metre coordinates."""
import bpy, numpy as np, json, os, math
from pathlib import Path
from mathutils import Vector as V
B=Path(__file__).resolve().parent
scene=bpy.context.scene
def get_bounds(obj):
    n=obj.data
    xx=np.empty(len(n.vertices)*3,dtype=np.float32)
    n.vertices.foreach_get('co',xx);xx=xx.reshape((-1,3))
    mw=np.array(obj.matrix_world)
    xx=xx@mw[:3,:3].T+mw[:3,3]
    labels=np.arange(len(xx),dtype=np.int32)
    ab=np.empty(len(n.edges)*2,dtype=np.int32);n.edges.foreach_get('vertices',ab)
    edges=ab.reshape((-1,2))
    for _ in range(64):
        a=labels[edges[:,0]];b=labels[edges[:,1]]
        if np.all(a==b):break
        np.minimum.at(labels,np.maximum(a,b),np.minimum(a,b));labels=labels[labels]
    labels=labels[labels]
    si=np.argsort(labels)
    chunks=np.split(xx[si],np.where(np.diff(labels[si]))[0]+1)
    return [(c.min(0),c.max(0)) for c in chunks if len(c)>2]
def measure():
    roots={o:o['source_id'] for o in scene.objects if o.get('asset_root',False)}
    assert roots
    data={o:[] for o in roots}
    for m in scene.objects:
        if m.type!='MESH' or m.hide_render or m.name.startswith('COL_'):continue
        u=m
        while u and u not in roots:u=u.parent
        if u:
            for lo,hi in get_bounds(m):
                data[u].append((m.name,lo,hi))
    rows=[]
    for o,key in sorted(roots.items(),key=lambda p:p[1]):
        allb=data[o]
        if not allb:continue
        lo,hi=np.min([r[1] for r in allb],axis=0),np.max([r[2] for r in allb],axis=0)
        parts=[]
        for mesh,p,q in allb:
            size=q-p
            # Ignore tiny decorative features and zero-thickness display decals.
            if size.min()<.003 or np.prod(size)<1.e-5:continue
            parts.append(dict(mesh=mesh,min=p.round(5).tolist(),max=q.round(5).tolist()))
        if not parts:parts=[dict(min=lo.round(5).tolist(),max=hi.round(5).tolist(),mesh='Aggregate')]
        rows.append(dict(name=key,label=o.name,role=o.get('role',''),min=lo.round(5).tolist(),max=hi.round(5).tolist(),origin=np.array(o.matrix_world.translation).round(5).tolist(),parts=parts))
    (B/'objects.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding='utf8')
    print('Measured',len(rows),'assemblies and',sum(len(q['parts']) for q in rows),'components')
if __name__=='__main__':measure()
