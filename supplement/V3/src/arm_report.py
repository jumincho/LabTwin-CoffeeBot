"""Compare causal arm controllers on identical held-out rollout starts."""
from pathlib import Path
import numpy as np,json,hashlib,math
from audit_runs import ci
root=Path(__file__).resolve().parents[1]
def summarize():
    srcs={'initial':'steady813_eval0000/policy','final':'steady813_eval0126/policy',
          'fixed':'steady813_eval0000/fixed','short':'steady813_eval0000/short',
          'legacy':'steady813_eval0000/legacy','legacy_zero':'firstArm0000/policy'}
    data={};model={};initial=None
    for tag,file in srcs.items():
        name,mode=file.split('/')
        p=root/'models'/name/f'test_{mode}_0000.npz'
        q=np.load(p,allow_pickle=False)
        now=q['indices']
        if initial is None:initial=now;fill=q['fill']
        assert np.array_equal(initial,now) and np.array_equal(fill,q['fill'])
        assert hashlib.sha256(q['pose'].tobytes()).hexdigest()==str(q['source'])
        label=q['solver'];pbf=label[-1,:,0]
        mode=q['alive']&(q['spill']<=.001)
        both=mode&(pbf==0.)
        data[tag]=dict(joint=both,mode=mode,dry=pbf==0,loss=pbf)
        model[tag]=dict(rows=len(both),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),condition=json.loads(str(q['parameters'])),
                  joint_success=int(both.sum()),modal=int(mode.sum()),particle=int((pbf==0).sum()),joint_wilson95=ci(len(both),int(sum(both))),
                  peak_mean_mm=float(1000.*q['peak'].mean()),peak_median_mm=float(1000.*np.median(q['peak'])),
                  loss_ml=float(q['spill'].mean()),particle_loss_ml=float(pbf.mean()),mean_wave_mm=float(1000.*q['wave'].mean()),
                  qmin_mean_rad=float(q['qmin'].mean()),n_within_limit=int((q['qmin']<-.2).sum()))
        print('CHECKED',tag,int(both.sum()),int(mode.sum()),int((pbf==0.).sum()),*[round(model[tag][k],5) for k in ['loss_ml','particle_loss_ml','mean_wave_mm']])
    pairs={}
    for a,b in [('final','initial'),('initial','fixed'),('initial','legacy'),('short','initial'),('legacy','legacy_zero')]:
        u=data[a]['joint'];v=data[b]['joint']
        win=int((u&~v).sum());lost=int((v&~u).sum());n=win+lost
        prob=min(1.,2*sum(math.comb(n,i) for i in range(min(win,lost)+1))/(1<<n))
        # Intervals resample the parent walking trials. A trial contributes all of its sampled starts.
        ids=initial[:,1];clusters=np.unique(ids)
        assert len(np.unique(initial,axis=0))==len(initial)
        sums=np.array([[np.sum(u[ids==j].astype(int)-v[ids==j].astype(int)),int(np.sum(ids==j))] for j in clusters])
        idx=np.random.default_rng(878313).integers(len(clusters),size=(30000,len(clusters)))
        boot=sums[idx].sum(1)
        pct=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5]).tolist()
        pairs[a+' vs '+b]=dict(only_first=win,only_second=lost,both=int((u&v).sum()),parent_clusters=len(clusters),cluster_interval95=pct,
                 better_ids=np.flatnonzero(u&~v).tolist(),worse_ids=np.flatnonzero(v&~u).tolist())
        print('JOINT',a,b,win,lost,np.round(pct,4))
    out=root/'records'/'analysis'
    out.mkdir(exist_ok=True)
    (out/'arm_test.json').write_text(json.dumps(dict(seed=43178,arms=model,pairs=pairs),indent=1,allow_nan=False))
if __name__=='__main__':summarize()
