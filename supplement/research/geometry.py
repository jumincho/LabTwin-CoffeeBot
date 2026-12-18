"""Cross-fit metric scale on alternating sparse observations, score remaining landmarks.
Sparse points were triangulated from the same sequence. These are agreement checks, not depth truth."""
import numpy as np,json
from pathlib import Path
meta=json.load(open('recon/views.json'))
models=['recon','depth','pi3']
metrics={k:[] for k in models+['consensus']}
out=Path('consensus');out.mkdir(exist_ok=True)
for i,v in enumerate(meta):
    if v['test']:continue
    c=np.array(v['pose'])
    xyz=np.load(f'recon/{i:03d}_landmarks.npy')
    q=(xyz-c[:3,3])@c[:3,:3]
    uv=q@np.array(v['K']).T
    u,w=np.round(uv[:,:2]/uv[:,2:]).astype(int).T
    k=(u>=0)&(w>=0)&(u<378)&(w<672)&(q[:,2]>.35)
    u,w,gt=u[k],w[k],q[k,2]
    def score(name,z):
        err=np.abs(z[w,u]/gt-1)[1::2]
        metrics[name].append([i,len(err),np.median(err),err.mean(),(err<.05).mean()])
    def align(name):
        z=np.load(f'{name}/{i:03d}.npz')['z']
        sc=np.median((gt/z[w,u])[::2])
        z=(sc*z).astype('f')
        score(name,z)
        return z
    a=np.stack([align(name) for name in models])
    z=np.median(a,axis=0)
    score('consensus',z)
    confidence=1./(.005+np.std(a,axis=0)/z.clip(.05))
    np.savez(out/f'{i:03d}.npz',z=z,conf=confidence)
for k,r in metrics.items():print(k,np.mean(r,axis=0))
json.dump(metrics,open('geometry.json','w'),indent=1)
