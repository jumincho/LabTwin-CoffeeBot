import numpy as np,json
from pathlib import Path
meta=json.load(open('recon/views.json'))
for name in ('depth','pi3'):
    out=Path('metric_'+name);out.mkdir(exist_ok=True)
    for i,v in enumerate(meta):
        if v['test']:continue
        c=np.array(v['pose'])
        xyz=np.load(f'recon/{i:03d}_landmarks.npy')
        q=(xyz-c[:3,3])@c[:3,:3]
        uv=q@np.array(v['K']).T
        u,w=np.round(uv[:,:2]/uv[:,2:]).astype(int).T
        k=(u>=0)&(w>=0)&(u<378)&(w<672)&(q[:,2]>.1)
        d=np.load(f'{name}/{i:03d}.npz')
        z=d['z']
        sc=np.median(q[k,2]/z[w[k],u[k]])
        np.savez(out/f'{i:03d}.npz',z=z*sc,conf=d['conf'])
