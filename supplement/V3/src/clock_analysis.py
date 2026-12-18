"""Matched effect of translating actor clocks, relative to a fresh identical rerun."""
import json,numpy as np,sys
from slide_clock import B,schedule,main as confirm
from audit_runs import check,pair,checksum
from pathlib import Path
def data(p):
    out,_=check(p,True)
    with np.load(p/'evidence.npz') as d:
        meta=json.loads(str(d['meta']));k=int(meta['lift_frame'])
        cfg=meta['params']
        assert k==2777 and cfg['seed']==551200
        obs={q:d[q][k:] for q in ['pilot','base','actors','hazard']}
    return dict(out=out,obs=obs,cfg=cfg,origin=checksum(p/'evidence.npz'))
def norm(z):return np.linalg.norm(z,axis=-1)
def onset(a,b,unchanged):
    x=a['actors']-b['actors']
    delta=norm(x[:,:,[0,1,2,3,4,5,7,8]].reshape(*x.shape[:2],4,2)).max(-1)
    mask=delta>.01
    if not np.array_equal(~mask.any(0),unchanged):raise ValueError('space/time difference')
    k=mask.argmax(0);k[unchanged]=1000
    assert k.min()>=100 and k.max()+250<len(mask)
    return k
def traces(a,b,k):
    x=a['obs'];y=b['obs']
    n=len(k)
    d=np.arange(-100,250)[:,None]+k
    q=np.arange(n)
    u=norm(x['pilot'][d,q]-y['pilot'][d,q])
    body=norm(x['base'][d,q,:2]-y['base'][d,q,:2])
    hit=(x['hazard'].max(2)>1.)|(y['hazard'].max(2)>1.)
    precontact=(np.cumsum(hit,axis=0)==0)[d,q]
    bad=a['out']['invalid']|b['out']['invalid']|~np.isfinite(u).all(0)|~np.isfinite(body).all(0)
    signal=(u[100:]>.05)
    first=signal.argmax(0)
    return dict(pre=np.max(u[:100],0),post=np.max(u[100:],0),post_contact_free=np.where(precontact[100:],u[100:],0.).max(0),
       body_pre_mm=1000.*body[:100].max(0),body_post_mm=1000.*body[100:].max(0),
       before=(u[:100]>.05).any(0),after=signal.any(0),response_time=np.where(signal.any(0),first/50.,-1.),
       precedes_contact=(signal&precontact[100:]).any(0),hit_by_window=~precontact[-1],bad=bad)
def ci(v,f):
    # Resample complete scenario pairs preserving family counts.
    total=np.zeros(10000)
    g=np.random.default_rng(737410)
    for family in np.unique(f):
        z=v[family==f];total+=g.choice(z,(10000,len(z)),replace=True).sum(1)
    return dict(average=float(v.mean()),median=float(np.median(v)),mean95=np.percentile(total/len(v),[2.5,97.5]).tolist())
def aggregate(x,y,mask,f):
    ok=mask&~(x['bad']|y['bad'])
    s=dict(total=int(sum(mask)),valid=int(sum(ok)),invalid=int(sum(mask&~ok)))
    if not ok.any():return s
    for k in ['post','pre','post_contact_free','before','after','precedes_contact','body_pre_mm','body_post_mm','hit_by_window']:
        first=x[k][ok].astype('d');second=y[k][ok].astype('d')
        s[k]=dict(changed=float(first.mean()),repeat=float(second.mean()),difference=ci(first-second,f[ok]))
    for k,v in [('changed',x),('repeat',y)]:
        use=ok&v['after']
        s['median_latency_'+k]=float(np.median(v['response_time'][use])) if use.any() else None
        s['early_response_'+k]=int(sum(ok&~v['before']&v['precedes_contact']))
    return s
def main():
    root=B/'records';original,alt,delay=schedule();confirm()
    a,b,c=[data(root/s) for s in ('survey_test_trained_0000','clock_repeat','clock_shift')]
    for d in (b,c):
        for k in ['uid','goal','base0','cup0','fill','speed','seed']:
            assert np.array_equal(a['out'][k],d['out'][k]),k
        for k in ['skill','navigation','place','balance','console','pilot','release','desk_zone','field','stability','stress']:
            assert d['cfg'][k]==a['cfg'][k],k
    for d,plan in ((a,original),(b,original),(c,alt)):assert np.array_equal(d['out']['scenarios'],plan)
    assert np.array_equal(a['obs']['actors'],b['obs']['actors'])
    k=onset(a['obs'],c['obs'],delay==0)
    x=traces(a,c,k);y=traces(a,b,k)
    f=original[:,1].astype(int)
    groups={'moving':delay!=0,'still':delay==0,'earlier':delay<0,'later':delay>0}
    groups.update({str(i):f==i for i in range(10)})
    results={n:aggregate(x,y,m,f) for n,m in groups.items()}
    report=dict(sha=[d['origin'] for d in [a,b,c]],clock=list(map(int,k)),groups=results)
    for j,d in [('rerun',b),('shifted',c)]:
        report[j]={key:pair(d['out'],a['out'],key) for key in ['success','contact','dry','placed','fall']}
    dest=root/'analysis'
    (dest/'timing.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    np.savez(dest/'timing.npz',uid=a['out']['uid'],offset=delay,frame=k,**{'changed_'+key:v for key,v in x.items()},**{'repeat_'+key:v for key,v in y.items()})
    for n in ['moving','still','earlier','later']:
        print(n,results[n]['total'],results[n].get('precedes_contact'),results[n].get('early_response_changed'))
    print('OUTCOME',report['shifted']['success'],report['rerun']['success'])
if __name__=='__main__':main()
