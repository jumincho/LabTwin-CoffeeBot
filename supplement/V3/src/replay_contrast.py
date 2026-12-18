"""Difference of paired differences for the timing experiment and its command replay."""
from pathlib import Path
import json,numpy as np
from slide_clock import B,schedule,main as confirm
from audit_runs import check,pair,checksum
R=B/'records'
P='ae7c6d4c0f7ad18604962bd5c05f5d29897202ac8d6a522e78c947b5add32f17'
def fetch(tag):
    root=R/tag
    q,id=check(root,True)
    with np.load(root/'evidence.npz') as log:
        cfg=json.loads(str(log['meta']))
        assert cfg['lift_frame']==2777 and len(q['uid'])==512
        trial=cfg['params']
        assert trial['steps']==3260 and trial['seed']==551200
        x={k:log[k][2777:3097,:,:3].copy() for k in ['base','cup']}
        x.update(u=log['pilot'][2777:],ext=log['actors'][2777:])
        x['args']=trial
    v=json.loads((root/'config.json').read_text())
    return q,id,x,v
def compare(ref,x,label,trace,expected):
    q,id,z,c=x
    q0,id0,z0,c0=ref
    assert np.array_equal(q['scenarios'],expected)
    for k in ['uid','family','seed','scenario_seed','goal','speed','fill','base0','cup0']:
        assert np.array_equal(q0[k],q[k]),k
    for k in ['navigation','place','skill','balance','n','offset','steps','stability','release','pilot','field','console','desk_zone']:
        assert z0['args'][k]==z['args'][k],k
    for key in ('skill','place','balance','navigation'):
        model=z['args'][key]
        assert c['hashes'][model]==c0['hashes'][model]==checksum(B/'src'/model),key
    sealed=json.loads((B/'frozen/primary.json').read_text())
    assert c['hashes']==sealed['sha256']
    if trace:
        assert c['trace']==id0['raw'] and c['protocol']==P
        assert np.array_equal(z0['u'],z['u']),label
    r={}
    for k in ['base','cup']:
        err=1000.*np.linalg.norm(z[k]-z0[k],axis=-1)
        r[k]=dict(peak_mm=float(err.max()),rms_mm=float(np.sqrt((err**2).mean())),
                  beyond_1mm=int((err.max(0)>1.).sum()))
    changed=np.linalg.norm(z['u']-z0['u'],axis=2)>.05
    first=np.where(changed.any(0),changed.argmax(0),-1);active=first>=0
    r['changed_residual']=int(active.sum())
    r['median_change_seconds_after_lift']=float(.02*np.median(first[active])) if active.any() else None
    return r
def compare_metric(mat,families,mask):
    # 4 x N, order feedback-repeat, tape-repeat, feedback-shift, tape-shift.
    a=mat[:,mask].astype(np.int32)
    f=families[mask]
    fixed=a[0]-a[1];shift=a[2]-a[3]
    labels=['fixed','shift','difference']
    y=np.stack((fixed,shift,shift-fixed))
    rng=np.random.default_rng(208091)
    total=np.zeros((3,10000),dtype=np.int32)
    for g in np.unique(f):
        u=y[:,f==g];n=u.shape[1]
        total+=u[:,rng.integers(n,size=(10000,n))].sum(2,dtype=np.int32)
    ci=np.percentile(total/len(f),[2.5,97.5],axis=1)
    r=dict(n=len(f),counts=a.sum(1).tolist(),wins=[int((fixed>0).sum()),int((shift>0).sum())],
           losses=[int((fixed<0).sum()),int((shift<0).sum())])
    for i,key in enumerate(labels):
        r[key]=dict(delta=float(y[i].mean()),ci95=ci[:,i].tolist())
    return r
def main():
    path=R/'analysis'/'replay_clock.json'
    assert checksum(B/'REPLAY.md')==P
    confirm()
    original,changed,offset=schedule()
    ref=fetch('survey_test_trained_0000')
    names=['clock_repeat','replay_repeat','clock_shift','replay_shift']
    all_info=dict(protocol=P,source=ref[1],order=names,proof={},results={},hashes={})
    samples=[]
    for j,name in enumerate(names):
        x=fetch(name)
        all_info['proof'][name]=compare(ref,x,name,j%2,original if j<2 else changed)
        all_info['hashes'][name]=x[1]
        if j%2:
            assert np.array_equal(x[2]['ext'],ref_extra)
        else:
            ref_extra=x[2]['ext']
        samples.append(x[0])
        del x
    family=ref[0]['family']
    record=dict(family=family,uid=ref[0]['uid'],time_shift=offset)
    metrics=['success','contact','fall','dry','drop','placed','invalid']
    for m in metrics:
        record[m]=np.stack([s[m] for s in samples])
    record['loss']=~record['dry'];metrics.append('loss')
    for label,flag in [('variable',offset!=0),('fixed',offset==0),('earlier',offset<0),('later',offset>0)]:
        all_info['results'][label]=group={k:compare_metric(record[k],family,flag) for k in metrics}
        print('PAIRED',label,group['success'],flush=True)
    np.savez(path.with_suffix('.npz'),**record)
    all_info['data']=checksum(path.with_suffix('.npz'))
    path.write_text(json.dumps(all_info,indent=1,allow_nan=False))
    print('VALIDATED',path,checksum(path))
if __name__=='__main__':main()
