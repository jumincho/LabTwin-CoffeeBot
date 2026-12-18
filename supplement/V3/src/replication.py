"""Quantify pre-intervention drift without dropping any trial from scoring."""
from audit_runs import check,compare,checksum,root,count
from trial import verify
from pathlib import Path
import json,argparse,subprocess,sys
import numpy as np
BRIEF='c318463725aaaf8c248dbf5cc49c9a6630d68ec251db603be8742204cf2a7aa2'
RUN=root/'models'/'delivery6109'
RECS=root/'records'
H=3097
def start(step,dry):
    assert step in (6,12,18,24)
    ref=verify('start6109')
    file=RUN/('iter%04d.pt'%step)
    name='fresh_valid_%04d'%step
    dst=RECS/name
    assert not dst.exists()
    switches=['--n','512','--seed','730600','--tag',name,'--data','valid','--offset','0','--steps','3260',
              '--field','ultra','--console','survey','--hz200','--summary']
    for k,v in ref['models'].items():
        switches+=['--'+k,('../models/delivery6109/'+file.name) if k=='navigation' else v]
    cmd=[sys.executable,'-u','flight.py']+switches
    print('LAUNCH',cmd,BRIEF,flush=True)
    if not dry:
        assert file.is_file() and (RUN/f'valid_{step:04d}/hashes.json').is_file()
        digest=checksum(file)
        subprocess.run(cmd,check=True)
        assert digest==checksum(file)
        q,a=check(dst,True)
        assert q['uid'].shape==(512,) and q['seed'].min()==q['seed'].max()==730600
        print('COMPLETED',name,a,int(q['success'].sum()),digest,flush=True)
def stats(d):
    return dict(n=len(d),nonzero=int((d!=0).sum()),above_1mm=int((d>1.).sum()),q50_90_99_max=np.percentile(d,[50,90,99,100]).tolist())
def stat_pair(p,q):
    x,a=check(p,True)
    y,b=check(q,True)
    d=compare(x,y)
    assert (x['lift']==2777).all() and len(x['uid'])==512
    wobble=np.zeros(512,bool)
    pre={};first=np.full(512,H);full={};raw={}
    with np.load(p/'evidence.npz') as s,np.load(q/'evidence.npz') as t:
        for k in ('base','cup','panel','actors','finger_n','support_z','fluid','route','wash','hazard','pilot'):
            u=s[k];v=t[k]
            assert u.shape[:2]==(6037,512) and u.shape==v.shape
            full[k]=bool(np.array_equal(u,v,equal_nan=True))
            neq=(u[:H]!=v[:H]).reshape(H,512,-1).any(-1)
            if k in ('actors','pilot'):
                assert not neq.any()
                if k=='pilot':assert np.count_nonzero(u[:H])==0
            changed=neq.any(0)
            w=np.where(changed,neq.argmax(0),H)
            first=np.minimum(w,first)
            pre[k]=dict(changed=int(changed.sum()),first=int(w.min()) if changed.any() else None)
            if k in ('base','cup'):
                mm=np.linalg.norm(u[:H,:,:3]-v[:H,:,:3],axis=2)*1000
                mm_max=mm.max(0)
                pre[k].update(initial=stats(mm[0]),brew=stats(mm[:2777].max(0)),move=stats(mm[2777:].max(0)))
                wobble|=mm_max>1.
                raw[k+'_max_mm']=mm_max
            del u,v
    d.update(stamps=[a,b],pre=pre,full_equal=full,pre_change=int((first<H).sum()),over1=int(wobble.sum()))
    for k,m in [('all',np.ones(512,bool)),('same',first==H),('changed',first<H),('submm',~wobble),('over1mm',wobble)]:
        s=x['success'][m];t=y['success'][m]
        d[k]=dict(n=len(s),first=int(s.sum()),second=int(t.sum()),both=int((s&t).sum()),
            first_only=int((s&~t).sum()),second_only=int((t&~s).sum()),neither=int((~s&~t).sum()))
    raw.update(uid=x['uid'],first=np.where(first==H,-1,first),a=x['success'],b=y['success'])
    d['discordant']=[]
    for i in np.flatnonzero(x['success']!=y['success']):
        loser=y if x['success'][i] else x
        d['discordant'].append(dict(uid=int(x['uid'][i]),family=int(x['family'][i]),first_diff=int(raw['first'][i]),
            new_failure=bool(x['success'][i]),**{k:int(loser[k][i]) for k in ['first_hit','first_spill','first_drop','first_fall']}))
    print('PAIRED',a['name'],b['name'],d['pre_change'],d['over1'],d['all'],d['same'],flush=True)
    return d,raw
def analyze(out,limit,fresh):
    assert limit in (6,12,18,24)
    zero=RUN/'valid_0000'
    anchor=RECS/'dev_dev263'
    sets=[('independent',zero,anchor)]
    for j in range(6,limit+1,6):
        prev=RUN/f'valid_{j:04d}'
        new=RECS/f'fresh_valid_{j:04d}'
        sets+=[(f'within_{j}',zero,prev)]
        if j<=fresh:sets+=[(f'fresh_{j}',anchor,new),(f'paired_{j}',prev,new)]
    r={};traces={}
    for k,p,q in sets:
        r[k],f=stat_pair(p,q)
        traces.update({k+'_'+n:v for n,v in f.items()})
    dst=RECS/'analysis'/out
    np.savez(dst.with_suffix('.npz'),**traces)
    dst.with_suffix('.json').write_text(json.dumps(dict(pairs=r,hash=checksum(dst.with_suffix('.npz')),brief=BRIEF),indent=1,allow_nan=False))
    print('VERIFIED',dst,checksum(dst.with_suffix('.json')),flush=True)
if __name__=='__main__':
    assert checksum(root/'REPEAT.md')==BRIEF
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',nargs='+',type=int)
    parser.add_argument('--dry',action='store_true')
    parser.add_argument('--out')
    parser.add_argument('--limit',type=int,default=24)
    parser.add_argument('--fresh',type=int,default=24)
    a=parser.parse_args()
    for j in a.run or []:start(j,a.dry)
    if a.out:analyze(a.out,a.limit,a.fresh)
