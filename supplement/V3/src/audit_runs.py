"""Score the frozen held-out trials and paired baselines without selecting checkpoints.
Counts retain numerical failures and use identical case IDs. Intervals describe episode sampling
within one lab. They do not measure variation across different training seeds or labs.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from benchmark import describe,checksum,outcome
root=Path(__file__).resolve().parents[1]
def check(folder,verify):
    source=folder/'evidence.npz'
    if not source.exists():source=folder.with_suffix('.npz')
    raw=(folder/'trajectory.sha256').read_text().split()[0]
    if verify:assert checksum(source)==raw,folder.name
    with np.load(folder/'outcomes.npz',allow_pickle=False) as f:
        q={k:f[k] for k in f}
    with np.load(source,allow_pickle=False) as log:
        meta=json.loads(str(log['meta']))
        cfg=meta['params']
        scenarios=log['scenarios']
        y=outcome(log) if verify else None
        if verify:
            assert q.keys()==y.keys()
            for k in q:
                assert np.array_equal(y[k],q[k],equal_nan=True),(source,k)
        assert np.array_equal(scenarios[:,0],q['uid'])
        if cfg['data'] in ('test','ood','valid'):
            rows=np.loadtxt(root/'suite'/(cfg['data']+'.csv'),delimiter=',',skiprows=1)
            assert np.allclose(rows[cfg['offset']:cfg['offset']+cfg['n']],scenarios,atol=1.e-6,rtol=1.e-6),folder.name
        if 'body' in log:
            # The first frame precedes any skill-dependent interaction.
            q['base0']=log['body'][0,:,0,:]
            q['cup0']=log['cups'][0,:,0,:]
        else:q['base0']=log['base'][0];q['cup0']=log['cup'][0]
        q['scenarios']=scenarios
        for name in ('seed','scenario_seed'):q[name]=np.repeat(int(cfg.get(name,0)),len(scenarios))
    count=len(q['uid']);assert count==cfg['n']
    stamp=dict(name=folder.name,raw=raw,outcome=checksum(folder/'outcomes.npz'),count=count,seed=cfg['seed'])
    q['lift']=np.broadcast_to(q['lift'],(count,))
    for k in list(q):
        if len(q[k].shape)==0 or q[k].shape[0]!=count:del q[k]
    return q,stamp
def folders(prefix,split,mode):
    if split=='demo':return [root/'records'/f'{prefix}{split}_{mode}']
    n=dict(test=1280,ood=768,valid=1280)[split]
    return [root/'records'/f'{prefix}{split}_{mode}_{j:04d}' for j in range(0,n,512)]
def union(groups):
    assert all(d.keys()==groups[0].keys() for d in groups)
    q={k:np.concatenate([t[k] for t in groups]) for k in groups[0]}
    assert len(np.unique(q['uid']))==len(q['uid'])
    return q
def fixed(q):
    return q['station'] & q['dry'] & ~q['contact'] & ~q['invalid'] & ~q['fall'] & ~q['drop'] & q['placed']
def ci(n,s):
    if n==0:return None
    z=1.959963984540054;p=s/n
    a=p+z*z/(2*n);b=z*math.sqrt(p*(1.-p)/n+z*z/(4*n*n))
    return [max(0.,(a-b)/(1.+z*z/n)),min(1.,(a+b)/(1.+z*z/n))]
def count(v):
    n=v.size;s=int(np.count_nonzero(v))
    return dict(n=n,success=s,rate=s/n if n else None,wilson95=ci(n,s))
def group(q,mask):
    def one(k):return q[k][mask]
    def num(k):return int(one(k).sum())
    s=one('success')
    a=count(s)
    boiled=one('station')
    handled=boiled&~one('invalid')
    risk=one('contact')
    a.update({k:num(k) for k in ['station','contact','safe','fall','drop','dry','stationary','placed','invalid','timed_out','no_volume_loss']})
    a.update(loss=int((one('coffee_loss_ml')>.001).sum()),rinse=int((one('rinse_loss_ml')>.001).sum()),
        loss_on_valid_brews=int((handled&(one('coffee_loss_ml')>.001)).sum()),wet_exposed=int((one('wet_s')>0.).sum()),
        contact_and_fall=int((risk&one('fall')).sum()),contact_and_wet=int((risk&(one('wet_s')>0.)).sum()),
        contact_and_spill=int((risk&~one('dry')).sum()),zero_loss_and_h1=int((one('no_volume_loss')&s).sum()))
    a['contacts_by_actor']=(one('actors_n')>1.).sum(0).tolist()
    for k in ['min_load_n','lat_mm','drift_mm','walk_m','arrival','tilt','grip','peak_mm','rim_mm','slip_mm','speed','fill','peak_n','coffee_loss_ml']:
        x=one(k);ok=np.isfinite(x)
        for tag,m in [('all',ok),('ok',ok&s),('brew',ok&handled)]:
            if np.any(m):
                v=x[m].astype('d')
                a[k+'_'+tag]=dict(n=int(v.size),mean=float(v.mean()),q=np.percentile(v,[10,50,90]).tolist(),maximum=float(v.max()))
    if 'desktop_peak_n' in q:a.update(clutter_success=num('clutter_success'),desk_contact=int((one('desktop_peak_n')>1).sum()))
    return a
def measure(q):
    assert np.array_equal(fixed(q),q['success'])
    stats=group(q,np.ones_like(q['success']))
    stats['by_family']={str(int(f)):group(q,q['family']==f) for f in np.unique(q['family'])}
    return stats
def pair(x,y,key,seed=981317):
    a=x[key];b=y[key];f=x['family']
    diff=a.astype('i')-b.astype('i');n=len(a)
    # There are no repeated scene IDs. Sample with replacement preserving each family count.
    rng=np.random.default_rng(seed);draws=10000
    sums=np.zeros(draws,'d')
    for k in sorted(np.unique(f)):
        w=diff[f==k];sums+=rng.choice(w,(draws,len(w)),replace=True).sum(1)
    pct=np.percentile(sums/n,[2.5,97.5])
    win,loss=int(np.sum(diff>0)),int(np.sum(diff<0))
    m=win+loss
    prob=min(1.,2*sum(math.comb(m,j) for j in range(min(win,loss)+1))/(1<<m))
    return dict(key=key,n=n,delta=float(diff.mean()),paired_bootstrap95=pct.tolist(),only_first=win,only_second=loss,
        both=int((a&b).sum()),neither=int((~a&~b).sum()),mcnemar_two_sided=prob)
def compare(x,y):
    for k in ('uid','family','seed','scenario_seed','fill','speed','lift','scenarios','goal'):
        assert np.array_equal(x[k],y[k]),(k,x[k][:2],y[k][:2])
    # Report any numerical variation at the beginning, without changing the traces.
    result={}
    for k in ('base0','cup0'):
        a=x[k];b=y[k];delta=np.linalg.norm(a[:,:3]-b[:,:3],axis=1)*1000.
        r=np.minimum(np.linalg.norm(a[:,3:]-b[:,3:],axis=1),np.linalg.norm(a[:,3:]+b[:,3:],axis=1))
        result[k]=[float(np.median(delta)),float(delta.max()),float(np.degrees(4*np.arcsin((r*.5).clip(0,1))).max())]
    return dict(initial_mm_deg=result,comparisons={k:pair(x,y,k) for k in ['success','contact','dry','fall','placed','station']})
def analyze(a):
    data={};checks={};summaries={}
    prefix='desk_survey_' if a.desk else 'survey_'
    for mode in a.modes:
        targets=[root/'records'/mode] if a.split=='manual' else folders(prefix,a.split,mode)
        samples,stamps=zip(*(check(p,not a.light) for p in targets))
        q=data[mode]=union(samples);checks[mode]=list(stamps)
        summaries[mode]=measure(q)
        r=summaries[mode]
        print('OUTCOME',mode,r['success'],r['n'],'contact',r['contact'],'drop',r['drop'],'loss',r['loss'],'invalid',r['invalid'],flush=True)
    ref=a.modes[0]
    paired={k:compare(data[ref],data[k]) for k in a.modes[1:]}
    for k,v in paired.items():print('PAIR',ref,k,v['comparisons']['success'],v['initial_mm_deg'],flush=True)
    result=dict(assessment='paired descriptive',ref=ref,split=a.split,verified=not a.light,checks=checks,summary=summaries,paired=paired)
    out=root/'records'/'analysis';out.mkdir(exist_ok=True)
    path=out/(a.name+'.json');path.write_text(json.dumps(result,indent=1,allow_nan=False))
    print('AUDIT',path,checksum(path))
if __name__=='__main__':
    z=argparse.ArgumentParser()
    z.add_argument('name');z.add_argument('split',choices=['test','ood','demo','manual','valid']);z.add_argument('modes',nargs='+')
    z.add_argument('--desk',action='store_true');z.add_argument('--light',action='store_true')
    analyze(z.parse_args())
