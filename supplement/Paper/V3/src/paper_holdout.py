"""New paper-cup holdout with 16 equal strata. No development or model selection from these rows."""
from pathlib import Path
import argparse,hashlib,sys,json,numpy as np
from scenes import suite,COLS
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'frozen';T=D/'paper_eval.npy';P=ROOT/'PAPER.md'
def sha(p):
    with Path(p).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def freeze():
    ids=np.repeat(np.arange(16),64)
    np.random.default_rng(97721).shuffle(ids)
    q=suite(len(ids),57721,'hard',ids)
    assert np.isfinite(q).all() and len(np.unique(q[:,0]))==1024
    for k in ('train','valid','test','ood'):
        other=np.loadtxt(ROOT/'suite'/(k+'.csv'),delimiter=',',skiprows=1)
        assert not np.isin(other[:,0],q[:,0]).any()
    with T.open('xb') as f:np.save(f,q)
    proof=dict(procedure=sha(P),digest=sha(T),seeds=[640211,640723],categories=np.bincount(q[:,1].astype(int)).tolist(),columns=COLS)
    with T.with_suffix('.json').open('x') as h:json.dump(proof,h,indent=1)
    print('DATASET',proof['digest'],proof['categories'],sha(T.with_suffix('.json')))
def go(a):
    import flight
    from flight import pilot,audit_launch,instrument,rl
    protocol=json.loads(T.with_suffix('.json').read_bytes())
    assert protocol['digest']==sha(T) and protocol['procedure']==sha(P)
    part=np.load(T)[a.begin:a.begin+512].copy()
    tag=f'h2_{a.mode}_{a.begin:04d}'
    if a.mode=='before':
        skill='reach44/iter0000';place='matched_zero/place'
    else:
        skill=json.loads((D/'paper_choice.json').read_bytes())['skill']
        place='gentle761/iter0040'
    nav={'before':'matched_zero/navigation','pre':'matched_zero/navigation','warm':'long263/iter0880',
         'mix':'mix779/iter2400','blind':'mix779/iter2400','single':a.single}[a.mode]
    if nav is None:raise ValueError('Missing selected A')
    def file(k):return '../models/'+k+'.pt'
    p=flight.arguments()
    p.set_defaults(n=len(part),seed=640211+a.begin,scenario_seed=57721,tag=tag,steps=3260,field='ultra',console='survey',
        desk_zone='original',data='h2',offset=a.begin,summary=True,hz200=a.mode in ('mix','warm','single','blind'),
        pilot='blind' if a.mode=='blind' else 'policy',skill=file(skill),place=file(place),
        balance=file('steady813/iter0000'),navigation=file(nav))
    v=p.parse_args([])
    flight.dataset=lambda _:part.copy()
    dest=ROOT/'records'/tag
    print('DATA',tag,sha(T),sha(P),file(skill),file(nav),sha(file(skill)),sha(file(nav)),flush=True)
    assert not dest.exists()
    rl.seed_all(v.seed)
    def run(e,x):
        pilot(e,x)
        assert np.array_equal(np.load(dest/'cases.npy'),part)
        r=np.load(ROOT/'records'/(tag+'_range.npz'))
        z=np.load(dest/'outcomes.npz')
        assert not np.any(z['success']&~r['accept'])
        assert np.array_equal(z['uid'],part[:,0])
        print('RESULT',tag,int(r['scanned'].sum()),int(r['accept'].sum()),int(z['success'].sum()),sha(dest/'outcomes.npz'),flush=True)
    audit_launch(v,run,cls=instrument(v.field,v.console,v.desk_zone))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['data','before','pre','warm','mix','single','blind'])
    p.add_argument('--begin',type=int,default=0,choices=[0,512])
    p.add_argument('--single',default=None)
    a=p.parse_args()
    if a.mode=='data':freeze()
    else:go(a)
