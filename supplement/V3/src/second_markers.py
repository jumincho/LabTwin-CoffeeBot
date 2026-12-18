"""Recover positions for one additional visualization from the original batch.
Reject any difference in every measured array before a new marker stream is used.
"""
import numpy as np,json,sys,subprocess
from pathlib import Path
from particlecheck import solve,BASE,hashlib
from types import SimpleNamespace
R=BASE/'records'
def produce(prefix,src,start,id):
    tag=prefix+'M'+str(id)
    folder=R/tag;folder.mkdir(exist_ok=False)
    z=np.load(R/src)
    idx=np.arange(start,min(start+16,len(z['uid'])))
    col=int(np.flatnonzero(idx==id)[0])
    assert z['sample_hz']==200
    p=SimpleNamespace(spacing=2.75,substeps=4,iters=6,visc=.038,sigma=48.,eps=.035,relax=.65,density=1.,wet=.5,every=8,settle=.8,moving=0)
    dest=folder/('trial%03d.npz'%start)
    np.save(dest.with_suffix('.index.npy'),idx)
    solve(z['pose'][:,idx],z['fill'][idx],p,dest,[col])
    subprocess.run([sys.executable,'pack_results.py',tag,'records/'+tag],check=True)
def verify(prefix,start,id):
    tag=prefix+'M'+str(id)
    filename='trial%03d.npz'%start
    f,g=[R/v/filename for v in [prefix+'_standard',tag]]
    with np.load(f) as x,np.load(g) as y:
        assert set(x.files)==set(y.files)
        for k in x.files:
            if k in ['duration_s','captured']:continue
            if k=='params':
                px,py=[json.loads(str(d[k])) for d in (x,y)]
                for key,val in py.items():assert px[key]==val
            else:assert np.array_equal(x[k],y[k],equal_nan=x[k].dtype.kind=='f'),k
        for k in ('source','overflow','remaining','raw','time','invalid','truncation'):assert k in x
        a,b=[np.load(j.with_suffix('.index.npy')) for j in (f,g)]
        assert np.array_equal(a,b)
        assert b[y['captured']].tolist()==[id]
        print('IDENTICAL',prefix,start,id,str(x['source']),len(a),flush=True)
    return g.with_suffix('.markers.npz')
def compare(prefix,start,id):
    """A second solve is a separate experiment. Do not mix its data with the original trial."""
    tag=prefix+'M'+str(id)
    f,g=[R/v/('trial%03d.npz'%start) for v in [prefix+'_standard',tag]]
    with np.load(f) as x,np.load(g) as y:
        px,py=[json.loads(str(d['params'])) for d in (x,y)]
        for key,val in py.items():assert px[key]==val
        for k in ('source','fill','count','mass','time','invalid','truncation','spacing'):
            assert np.array_equal(x[k],y[k]),k
        a,b=[np.load(j.with_suffix('.index.npy')) for j in (f,g)]
        assert np.array_equal(a,b) and b[y['captured']].tolist()==[id]
        j=int(np.flatnonzero(a==id)[0])
        assert not x['truncation'].any() and not x['invalid'].any()
        u,v=x['overflow'],y['overflow']
        assert np.isfinite(v).all() and np.isfinite(u).all()
        assert np.array_equal(y['remaining'],y['raw'][:,:,0].astype('i'))
        assert np.array_equal((y['count']-y['remaining'])*y['mass'],v)
        assert np.all(np.diff(v,axis=0)>=0.)
        def onset(loss):return float(x['time'][np.flatnonzero(loss[:,j]>0)[0]]) if loss[-1,j]>0 else None
        out=dict(first=float(u[-1,j]),repeat=float(v[-1,j]),first_time=onset(u),repeat_time=onset(v),
             peak_change=float(abs(u[:,j]-v[:,j]).max()),mass_per_marker=float(x['mass'][j]),
             all_ids=a.tolist(),all_first=u[-1].tolist(),all_repeat=v[-1].tolist(),
             all_decision_flips=int(((u[-1]>0)!=(v[-1]>0)).sum()),maximum_final_change=float(abs(u[-1]-v[-1]).max()),
             start=start,chosen=id)
        print('DIFFERENT_SOLVE',prefix,start,id,out['first'],out['repeat'],out['peak_change'],flush=True)
    return g,out
if __name__=='__main__':
    mode,pre,source,start,i=sys.argv[1:]
    if mode=='produce':produce(pre,source,int(start),int(i))
    elif mode=='compare':
        g,out=compare(pre,int(start),int(i))
        with (R/'analysis'/(g.parent.name+'_repeat.json')).open('x') as fp:json.dump(out,fp,indent=1,allow_nan=False)
    else:print(verify(pre,int(start),int(i)))
