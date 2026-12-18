"""Read-only numerical quality screen, supplementary to H1.
Flags indicate where physical interpretation deserves caution. No result is repaired
or removed. Both the original counts and a first-event sensitivity are retained.
"""
import numpy as np, json, argparse, hashlib, zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'records'
def first(m):
    return np.where(m.any(0),m.argmax(0),-1).astype(int)
def earliest(*series):
    x=np.stack(series)
    v=np.min(np.where(x<0,10**9,x),0)
    return np.where(v>=10**9,-1,v)
def audit(p,full=False):
    # A jump of 50 cm / sample means more than 25 m/s at this rate.
    # A 1 m margin around the floor allows for contact margins and root offsets.
    z=np.load(p/'outcomes.npz');e=np.load(p/'evidence.npz')
    n=len(z['uid'])
    bad=[];times={};extent={};detail={}
    def inspect(k,x):
        ok=np.isfinite(x).reshape(x.shape[0],n,-1).all(-1)
        if not ok.all():
            ind=first(~ok)
            for i in np.where(ind>=0)[0]:
                detail.setdefault(int(i),{})[k]=int(ind[i])
            bad.append(ind)
    for k in ('base','cup'):
        x=e[k]
        inspect(k,x)
        h=x[:,:,:3]
        with np.errstate(invalid='ignore',over='ignore'):
            jump=(np.square(np.diff(h.astype('d'),axis=0)).sum(-1)>.25)
        times[k+'_jump']=first(np.concatenate((np.zeros((1,n),bool),jump)))
        times[k+'_escape']=first(((h<[-1.,-1.,-.25])|(h>[9.1,12.7,3.25])).any(-1))
        times[k+'_rotation']=first(abs(np.square(x[:,:,3:].astype('d')).sum(-1)-1.)>.01)
    force=e['hazard']
    inspect('hazard',force)
    times['large_force']=first((force>30000.).any(-1))
    if full or z['invalid'].any():
        for k in ('fluid','wash','finger_n','support_z','panel','pilot','route','actors'):
            inspect(k,e[k])
    times['nonfinite']=earliest(*bad) if bad else np.full(n,-1)
    times['flag']=earliest(*times.values())
    times['motion']=earliest(*(v for k,v in times.items() if k not in ['flag','large_force']))
    keys=['first_hit','first_drop','first_fall','first_spill','first_rinse_loss']
    times.update({k:z[k] for k in keys})
    times['failure']=earliest(*(times[k] for k in keys))
    times['foreign']=np.where(z['invalid']&(times['nonfinite']<0),0,-1)
    times['caution']=earliest(times['flag'],times['foreign'])
    times['only_motion']=earliest(times['motion'],times['foreign'])
    d=dict(uid=z['uid'],family=z['family'],h1=z['success'],invalid=z['invalid'],**times)
    for label in ('caution','only_motion'):
        flag=times[label]
        d['prior_to_'+label]=(times['failure']>=0)&(flag>=0)&(times['failure']<flag)
        d['tie_'+label]=(times['failure']==flag)&(flag>=0)
        d['first_'+label]=(flag>=0)&(times['failure']>flag)
        d['later_none_'+label]=(flag>=0)&(times['failure']<0)
        assert np.array_equal((flag>=0),d['prior_to_'+label]|d['tie_'+label]|d['first_'+label]|d['later_none_'+label])
    for k in keys:
        d['strict_'+k]=(times[k]>=0)&((times['caution']<0)|(times[k]<times['caution']))
    d['clear_h1']=d['h1']&(times['caution']<0)
    d['clean_failure']=~d['h1']&((times['caution']<0)|d['prior_to_caution'])
    d['unknown']=~d['clear_h1']&~d['clean_failure']
    d['h1_motion_clear']=d['h1']&(times['only_motion']<0)
    return d, {str(int(z['uid'][i])):v for i,v in detail.items()}
def stats(d,mask=None):
    if mask is not None:d={k:v[mask] for k,v in d.items()}
    n=len(d['uid'])
    assert len(np.unique(d['uid']))==n
    s={k:int(v.sum() if v.dtype==bool else (v>=0).sum()) for k,v in d.items() if k not in ['family','uid']}
    s.update(n=n,h1_extreme_bounds=[s['clear_h1'],n-s['clean_failure']])
    assert n==s['clear_h1']+s['clean_failure']+s['unknown']
    return s
def main(tag,modes,subsets,full):
    out=R/'analysis';out.mkdir(exist_ok=True)
    obj=dict(notes=[
       'H1 unchanged. Counts, not time averages. Flags defined after reviewing nominal blocks 0 and 512.',
       'motion = any position step >0.50 m at 50 Hz, squared quaternion norm error >0.01, escape below -0.25 m or above 3.25 m or out of generous XY extent, or nonfinite sensor.',
       'caution adds forces above 30 kN and invalid of unknown origin. No injury or realism interpretation.',
       'strict counts use only events before first caution. Joint events within one sample are ambiguous.',
       'In the extreme bounds any unverified case may be either a success or a failure. They are not confidence intervals. No rows are removed.'],
       subsets={},full_other_checks=full)
    raw={}
    for split in subsets:
        for m in modes:
            paths=sorted(d for d in R.glob(f'survey_{split}_{m}_[0-9][0-9][0-9][0-9]') if (d/'report.json').exists())
            assert paths,(split,m)
            ds=[];checks={};provenance={}
            for p in paths:
                d,extra=audit(p,full)
                provenance[p.name]=hashlib.sha256((p/'outcomes.npz').read_bytes()).hexdigest()
                ds.append(d);checks.update(extra)
                print('BLOCK',p.name,len(d['uid']),'H1',d['h1'].sum(),'flags',(d['caution']>=0).sum(),'ambiguous',d['unknown'].sum(),flush=True)
            union={k:np.concatenate([q[k] for q in ds]) for k in ds[0]}
            key=split+'_'+m
            obj['subsets'][key]=dict(total=stats(union),by_family={str(int(f)):stats(union,union['family']==f) for f in np.unique(union['family'])},nonfinite_first=checks,outcomes_sha256=provenance)
            raw.update({key+'__'+k:v for k,v in union.items()})
    (out/(tag+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))
    np.savez_compressed(out/(tag+'.npz'),**raw)
    print('VERIFIED',tag,len(obj['subsets']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('mode',nargs='+')
    p.add_argument('--split',nargs='+',default=['test','ood'])
    p.add_argument('--full',action='store_true')
    a=p.parse_args();main(a.tag,a.mode,a.split,a.full)
