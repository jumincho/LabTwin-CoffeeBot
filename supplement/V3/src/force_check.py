"""Telemetry audit on raw, full-body captures. Assessment only; never feeds rewards or alters H1."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from benchmark import checksum
b=Path(__file__).resolve().parents[1]
def norm(y):return np.linalg.norm(y,axis=-1)
def scalar(x):
    a=float(x)
    return a if np.isfinite(a) else None
def ranges(mask):
    d=np.diff(np.r_[0,mask.astype('i'),0])
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
def foot_events(grf):
    # One end of swing per foot after >= 60 ms below 1 N.
    events=[]
    for j in range(2):
        x=grf[:,j]
        for lo,hi in ranges(x<1.):
            if hi-lo>=3 and lo>0 and hi<len(x)-2 and np.max(x[hi:hi+3])>=30.:
                events.append((int(hi),j))
    ev=np.asarray(sorted(events),dtype=int).reshape(-1,2)
    gap=max([end-start for start,end in ranges((grf<1.).all(-1))] or [0])
    return dict(left=int((ev[:,1]==0).sum()),right=int((ev[:,1]==1).sum()),
        alternation=scalar(np.mean(np.diff(ev[:,1])!=0)) if len(ev)>1 else None,
        airborne_max_s=gap*.02)
def audit(name):
    base=b/'records'/name
    raw=base.with_suffix('.npz')
    manifest=json.loads((base/'report.json').read_text())
    assert checksum(base/'outcomes.npz')==manifest['data_sha256']
    key=checksum(raw)
    assert key==(base/'trajectory.sha256').read_text().split()[0]
    outcome=dict(np.load(base/'outcomes.npz'))
    with np.load(raw) as z:
        idx=[list(z['body_names']).index(k) for k in ['right_outer_link','right_inner_link','pelvis']]
        pose=z['body'][:,:,idx,:3].astype('d')
        cup=z['cups'][:,:,0,:3].astype('d')
        meta=json.loads(str(z['meta']));l=int(meta['lift_frame'])
        # finger is the measured contact on each gripper finger, filtered to cup contacts.
        # The opposing net force is from the separate contact sensor on the coffee cup.
        fp=z['finger'].astype('d').reshape(len(pose),len(pose[0]),4,3)
        ft=z['foot'][:,:,:,2]
        force=z['support'][:,:,0].astype('d')
        case=z['scenarios'][:,0].astype(np.int64)
        assert np.array_equal(case,outcome['uid'])
        assert int(z['hz'])==50
        targets=z['goal']
    normal=fp[:,:,[0,2]]
    grip=fp[:,:,[1,3]]+normal
    jaw=norm(normal)
    bilateral=(jaw.min(2)>.1)
    res=norm(grip.sum(2)+force)
    angle=(grip[:,:,0]*grip[:,:,1]).sum(2)/np.prod(norm(grip),axis=-1).clip(1.e-9)
    mid=pose[:,:,:2].mean(2)
    error=1000.*norm(mid-cup)
    aperture=1000.*norm(pose[:,:,0]-pose[:,:,1])
    out=[]
    for i,uid in enumerate(case):
        a=outcome['arrival'][i]
        stop=l+round(float(a)*50)+1 if np.isfinite(a) and a>=0 else len(cup)
        stop=min(len(cup),max(l+1,stop))
        x=slice(l,stop)
        z=slice(-50,None)
        expected=(.145+.001*outcome['filled_ml'][i])*9.81
        # Single-run diagnostics have all stationary/non-stationary failures in the denominator.
        v=dict(id=int(uid),index=i,h1=bool(outcome['success'][i]),station=bool(outcome['station'][i]),
           fall=bool(outcome['fall'][i]),drop=bool(outcome['drop'][i]),arrival_s=scalar(a),
           goal_xy_m=targets[i,:2].tolist(),duration_samples=stop-l,
           both_rate=scalar(bilateral[x,i].mean()),bilateral_count=int(bilateral[x,i].sum()),
           opposed_rate=scalar(((angle[x,i]<-.9)&bilateral[x,i]).mean()),
           cup_at_center_rate=scalar((error[x,i]<15.).mean()),
           min_jaw_n=scalar(jaw[x,i].min()),center_p99_mm=scalar(np.quantile(error[x,i],.99)),
           jaw_axis_mm=scalar(np.median(aperture[x,i])),final_jaw_axis_mm=scalar(np.median(aperture[z,i])),
           p99_residual_n=scalar(np.quantile(res[x,i],.99)),max_residual_n=scalar(res[x,i].max()),
           balanced_fraction=scalar((res[x,i]<.02).mean()),max_final_finger_n=scalar(norm(fp[z,i].reshape(50,-1)).max()),
           expected_n=scalar(expected),mean_final_cup_n=scalar(force[z,i,2].mean()),
           error_final_n=scalar(abs(expected-force[z,i,2].mean())),final_cup_min_n=scalar(force[z,i,2].min()),
           double_support_fraction=scalar((ft[x,i]>30.).all(1).mean()),**foot_events(ft[x,i]))
        v['strict']=bool(v['station'] and not outcome['invalid'][i] and a>=0 and v['both_rate']>=.99 and
            v['balanced_fraction']>=.99 and v['cup_at_center_rate']>=.99 and v['max_final_finger_n']<=.02
            and v['error_final_n']<.05 and v['left']>=2 and v['right']>=2 and v['final_cup_min_n']>.4)
        out.append(v)
    all_ok=[v for v in out if v['h1']]
    def distribution(key):
        q=[v[key] for v in all_ok if v[key] is not None]
        return np.percentile(q,[0,10,50,90,100]).tolist() if q else []
    summary=dict(rows=len(out),strict=sum(x['strict'] for x in out),h1=len(all_ok),joint=sum(x['strict'] for x in all_ok),
       both=distribution('both_rate'),left=distribution('left'),right=distribution('right'),alternating=distribution('alternation'),
       residual=distribution('p99_residual_n'),support=distribution('error_final_n'),max_center=distribution('center_p99_mm'))
    result=dict(source=name,sha256=key,definition='Subsampled contact forces at 50 Hz, inclusive to arrival or all remaining samples when not reached.',summary=summary,rows=out)
    dest=b/'records'/'analysis';dest.mkdir(exist_ok=True,parents=True)
    (dest/(name+'_force.json')).write_text(json.dumps(result,indent=1,allow_nan=False))
    print('CONTACT',name,summary,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:audit(name)
