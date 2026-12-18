"""A restricted, conservative execution ledger reconstructed from saved weight files on CPU.

Every row covers a checkpoint-to-checkpoint interval. Partial updates not leading
to a persisted checkpoint and all evaluation episodes are excluded from train counts.
The elapsed field includes validation between the checkpoints and is not GPU seconds.
"""
from __future__ import annotations
import hashlib,json,sys,time,math,argparse,os
from pathlib import Path
from datetime import timezone,datetime
from collections import Counter
import numpy as np
import torch
home=Path(__file__).resolve().parents[1]
# engine, program, last update (inclusive), configured PPO minibatches.
order={
 'reach44':('isaac','skill.py',150,4),
 'reach151':('isaac','skill.py',150,4),
 'touch918':('isaac','touch_train.py',24,5),
 'balance111':('isaac','balance.py',180,6),
 'place43':('isaac','place.py',84,4),
 'place43b':('isaac','place.py',156,4),
 'gentle761':('isaac','place.py',60,4),
 'steady813':('isaac','meniscus.py',126,5),
 'react197':('isaac','challenge.py',216,7),
 'adapt412':('isaac','transfer.py',120,7),
 'wide191':('proxy','wide.py',3700,12),
 'long263':('proxy','duration.py',3600,17),
 'long492':('proxy','duration.py',3600,17),
 'delivery6109':('isaac','delivery_train.py',24,24),
}
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def utc(x):return datetime.fromtimestamp(x,tz=timezone.utc).isoformat(timespec='seconds')
def snapshot(p):
    d=torch.load(p,weights_only=True,map_location='cpu')
    steps=[int(v['step']) for v in d['optimizer']['state'].values()] or [0]
    assert max(steps)==min(steps)
    assert all(torch.isfinite(t).all() for t in d['state'].values())
    h=hashlib.sha256()
    for key,t in sorted(d['state'].items()):
        if key.startswith('policy.'):
            h.update(key.encode());h.update(t.contiguous().numpy().tobytes())
    params=sum(t.numel() for key,t in d['state'].items() if key.startswith('policy.'))
    return dict(step=int(d['iteration']),seed=int(d['seed']),adam=min(steps),actor=h.hexdigest(),
                checkpoint=sha(p),architecture=d['config'],parameters=params)
def ticks(r,a,cmd):
    if cmd in ('skill.py','touch_train.py'):return 150
    if cmd=='place.py':return a['horizon']
    if cmd=='delivery_train.py':return 2777+a['steps']
    if cmd=='duration.py':
        assert bool(r['short'])==(np.random.default_rng(a['seed']*10+r['iter']).uniform()<a['local_mix'])
        return a['local_steps'] if r['short'] else a['full_steps']
    if cmd=='wide.py':return a['horizon']
    return a['period']*a['horizon']
def run(name,strict):
    engine,cmd,end,batches=order[name]
    root=home/'models'/name
    meta=json.loads((root/'meta.json').read_bytes())
    assert Path(meta['command'][0]).name==cmd
    a=meta['args']
    assert a['run']==name and end==min(end,a.get('updates',a['steps']))
    if cmd in ['duration.py','delivery_train.py']:assert a['batches']==batches
    raw=(root/'log.jsonl').read_bytes()
    raw=raw[:raw.rfind(b'\n')+1]
    journal=[json.loads(x) for x in raw.splitlines()]
    assert all(r['elapsed']>=0. and math.isfinite(r['elapsed']) for r in journal)
    trained=[r for r in journal if r['split'].endswith('train') and r['iter']<=end]
    assert trained
    start=int(trained[0]['iter'])-1
    assert start==(84 if name=='place43b' else 0)
    assert [v['iter'] for v in trained]==list(range(start+1,trained[-1]['iter']+1))
    ids=[int(k.stem[4:]) for k in root.glob('iter[0-9][0-9][0-9][0-9].pt')]
    ids=sorted(set(ids)&set(range(start,trained[-1]['iter']+1)))
    assert ids[0]==start
    done=ids[-1]==end
    if strict:assert done,name
    states=[snapshot(root/('iter%04d.pt'%k)) for k in ids]
    by_step={r['iter']:r for r in trained}
    traces=[r for r in trained if r['iter']<=ids[-1]]
    for k,u in zip(ids,states):
        assert k==u['step'] and a['seed']==u['seed']
        assert u['architecture']==states[0]['architecture']
    for x,y in zip(states,states[1:]):
        update_interval=range(x['step']+1,y['step']+1)
        assert y['adam']-x['adam']==sum(by_step[k]['epochs'] for k in update_interval)*batches,(name,x['step'],y['step'],x['adam'],y['adam'])
        assert y['actor']!=x['actor'],(name,x['step'])
    assert traces and len(traces)==ids[-1]-start
    for t in traces:
        assert t['epochs']>0 and np.isfinite([t['policy'],t['critic'],t['grad'],t['kl'],t['entropy']]).all()
    per_update=[ticks(r,a,cmd) for r in traces]
    samples=len(traces)*a['n'];simulated=a['n']*sum(per_update)
    last=max(r['elapsed'] for r in journal if r['iter']<=ids[-1])
    t0=float(np.median([r['timestamp']-r['elapsed'] for r in journal]))
    keys=['iter','elapsed','epochs','policy','critic','grad','entropy','kl','clipped','active','short','model_success','success','joint','total','soft','placed','dry','contact','fall','drop','reward','return_avg','actions','iteration_s']
    curve=[{k:r[k] for k in keys if k in r} for r in traces]
    if cmd=='delivery_train.py':
        for s in states:assert s['architecture']['obs']==188
    scene=root/'scene.json'
    proof=None
    if scene.is_file():
        p=json.loads(scene.read_bytes())
        proof={k:p[k] for k in ['model','gaussians','physics_colliders','base_colliders','calibrated_cameras','n'] if k in p}
        proof['scene_sha256']=sha(scene)
    # Only the documented suspension interval is deducted from the clock.
    pause=None
    if name=='delivery6109' and ids[-1]>=13:
        pause={'from':'2026-12-18T01:37:14.875+00:00','until':'2026-12-18T02:10:20.989+00:00','s':1986.114}
        assert t0<1797557834.875<1797559820.989<t0+last
        for r in curve:
            if r['iter']>=13:
                r['elapsed']-=pause['s']
                if r['iter']==13 and 'iteration_s' in r:r['iteration_s']-=pause['s']
        assert np.all(np.diff([r['elapsed'] for r in curve])>0)
    out=dict(name=name,pause=pause,engine=engine,command=cmd,configured=end,complete=done,checkpoint_range=[start,ids[-1]],batches=batches,
          n=a['n'],updates=len(traces),episodes=samples,simulated_control_steps=simulated if engine=='isaac' else None,
          virtual_seconds=simulated/50. if engine=='isaac' else None,proxy_steps=simulated if engine=='proxy' else None,
          adam_steps=states[-1]['adam']-states[0]['adam'],epochs=sum(r['epochs'] for r in traces),
          checkpoint_count=len(states),trace_s=last-(pause['s'] if pause else 0),time_anchor=utc(t0),trace_end=utc(t0+last),
          log_sha256=hashlib.sha256(raw).hexdigest(),meta_sha256=sha(root/'meta.json'),saved=states,
          controller_ticks_by_batch={str(k):v for k,v in Counter(per_update).items()},
          validation_lines=sum(1 for t in journal if not t['split'].endswith('train') and t['iter']<=ids[-1]),copy_verified=proof)
    assert out['adam_steps']>0
    return out,curve
def compile_all(strict=False):
    runs=[];charts={}
    for name in order:
        info,charts[name]=run(name,strict)
        runs.append(info)
        print('AUDITED',name,info['checkpoint_range'],info['adam_steps'],info['episodes'],round(info['trace_s'],2),flush=True)
    data={r['name']:r for r in runs}
    def edge(src,num,tgt):
        a=next(x for x in data[src]['saved'] if x['step']==num)
        b=data[tgt]['saved'][0]
        return dict(source=src,checkpoint=num,destination=tgt,identical=a['actor']==b['actor'])
    inheritance=[edge('place43',84,'place43b'),edge('reach44',150,'touch918'),edge('wide191',1520,'adapt412'),
                 edge('long263',880,'delivery6109')]
    assert all(x['identical'] for x in inheritance),inheritance
    totals={}
    for engine in ('isaac','proxy'):
        group=[q for q in runs if q['engine']==engine]
        totals[engine]={k:sum(q[k] or 0 for q in group) for k in ['episodes','updates','checkpoint_count','adam_steps','simulated_control_steps','proxy_steps','trace_s']}
    summary=dict(runs=runs,totals=totals,identical_actor=inheritance,complete=all(r['complete'] for r in runs),
         exclusions=['rollout evaluation','incomplete epochs or updates beyond a persisted checkpoint',
                  'place43 after iter 84, which was superseded by place43b','unlisted auxiliary or pilot jobs'],
         timing='Per-process elapsed seconds include inline evaluation and exclude the documented pause. Jobs overlap and must not be added as wall-clock hours.',
         units='Recorded post-initialization 50 Hz control steps in Isaac. Proxy counts are vectorized model slots, including masked inactive samples.')
    print('TOTALS',totals)
    dest=home/'records'/'analysis';dest.mkdir(exist_ok=True,parents=True)
    for title,object_ in {'training_ledger':summary,'training_history':charts}.items():
        f=dest/(title+'.json')
        temp=f.with_suffix('.partial')
        temp.write_text(json.dumps(object_,separators=(',',':'),allow_nan=False))
        temp.replace(f);print('WROTE',title,f.stat().st_size,sha(f))
if __name__=='__main__':
    torch.set_num_threads(2);compile_all('--complete' in sys.argv[1:])
