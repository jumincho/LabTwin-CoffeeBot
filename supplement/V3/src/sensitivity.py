"""Numerical sensitivity study on raw, unfiltered measured motion.
The same start pose and measured velocities are used at all sampling rates.
"""
from pathlib import Path
import numpy as np,torch,time,sys,json
from wavecup import Wave
torch.set_num_threads(1)
def series(p):
    j=json.loads(str(p['meta']))['lift_frame']
    c=np.concatenate((p['subcup'],p['cups'][-1:,:,0]),axis=0).astype('float64')
    assert np.allclose(p['cups'][j-1:,:,0],c[::4],rtol=0,atol=1.e-6)
    return c,j
def assess(p,out):
    c,j=series(p)
    n=c.shape[1]
    base=p['fluid'][j-1].astype('float64')
    vol=p['status'][j-1,:,2].astype('float64')
    grid=[(.09,.0235),(.135,.0235),(.20,.0235),(.135,.022),(.135,.025)]
    D=torch.tensor(np.repeat([d for d,r in grid],n))
    R=torch.tensor(np.repeat([r for d,r in grid],n))
    def tile(s):return torch.as_tensor(np.tile(s,(len(grid),)+(1,)*(s.ndim-1)))
    x=tile(np.transpose(c,(1,0,2))).transpose(0,1)
    f=tile(vol);rows=[]
    for hz in [50,100,200]:
        stride=200//hz
        w=Wave(x[0],f,1./hz,D,R,48)
        w.u=tile(base[:,:2]);w.w=tile(base[:,2:4])
        w.v=tile((c[0,:,:3]-p['cups'][j-2,:,0,:3])/.02)
        w.seen=1
        for t in range(stride,len(c),stride):
            w.observe(x[t])
        def vals(t):return t.numpy().reshape(len(grid),n)
        a=np.stack((vals(w.spill),vals(w.peak)*1000,vals(w.minmargin)*1000),axis=-1)
        rows.append(a)
        print(hz,'Hz / median loss mL, peak mm and min margin mm',np.median(a,1).round(3).tolist(),'lost>1uL',np.sum(a[:,:,0]>.001,1).tolist(),flush=True)
    np.savez(out,summary=np.stack(rows),grid=grid,vol=vol,live=p['fluid'][-1,:,6],dt=1./np.array([50,100,200]))
if __name__=='__main__':
    for k in sys.argv[1:]:
        path=Path('../records')/(k+'.npz')
        assess(np.load(path),path.with_stem(k+'_sensitivity'))
