"""Paired bootstrap on frozen scenario rows. No independence claim across training seeds."""
import numpy as np, json, csv
from pathlib import Path
from cases import families,fields
dir=Path('heldout');run=Path('run71');rng=np.random.default_rng(9298)
def read(path):
    a=np.loadtxt(path,delimiter=',',skiprows=1)
    assert a.shape[1]==11 and np.isfinite(a).all()
    assert np.all(a[:,1:5].sum(1)>=1)
    assert np.all(a[:,1]+a[:,2:5].sum(1).clip(max=1)==1)
    return a
def pass0(a):return (a[:,1]==1)&(a[:,6]==0)
def stats(a):
    return dict(n=len(a),pass_rate=a[:,1].mean(),no_spill_pass=pass0(a).mean(),
      tight_offset_pass=(pass0(a)&(a[:,10]<=.18)).mean(),contact_proxy=a[:,2].mean(),fall=a[:,3].mean(),timeout=a[:,4].mean(),
      spill_mean_ml=a[:,6].mean(),spill_p95_ml=np.quantile(a[:,6],.95),max_offset_median_m=np.median(a[:,10]),
      success_time_s=a[a[:,1]==1,8].mean() if a[:,1].sum() else None)
def boot(x):
    b=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    return [float(x.mean()),*np.quantile(b,[.025,.975]).tolist()]
curves={}
for name in ('train','val'):
    curves[name]={p.stem:stats(read(p)) for p in sorted(run.glob(name+'*.csv'))}
report={'curves':curves}
for k in ('id','ood'):
    cases=np.load('suite/'+k+'.npy')
    assert len(cases)==1024
    x={m:read(dir/f'{k}_{m}.csv') for m in ['constant','rule','initial','ppo','masked']}
    for m,a in x.items():
        assert np.all(a[:,0]==cases[:,0])
        traces=np.concatenate([np.load(dir/f'{k}_{m}_{i}.npz')['states'] for i in range(0,1024,256)],1)
        assert traces.shape==(55,1024,15)
        assert np.max(np.abs(traces[0,:,:2]-cases[:,1:3]))<.001
        if m=='constant':ref=traces[:,:,3:10].copy()
        else:assert np.allclose(ref,traces[:,:,3:10],atol=.00005)
    agg={m:stats(a) for m,a in x.items()}
    ci={m:boot(pass0(x['ppo'])*1.-pass0(a)) for m,a in x.items() if m!='ppo'}
    by={families[j]:{m:stats(a[a[:,0]==j]) for m,a in x.items()} for j in np.unique(cases[:,0]).astype(int)}
    report[k]=dict(overall=agg,paired_diff_ci95=ci,by_family=by)
    print(k,[(m,s['no_spill_pass']) for m,s in agg.items()],ci)
Path('report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
