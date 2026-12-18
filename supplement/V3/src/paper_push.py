"""A targeted, preregistered follow-up. All six original H2 columns remain intact."""
from pathlib import Path
import argparse,hashlib,sys,json,numpy as np
from scenes import suite,COLS
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'frozen';T=D/'wide_time.npy';P=ROOT/'WIDE_TIME.md'
def sha(p):
    with Path(p).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def design():
    rng=np.random.default_rng(571397)
    bins=np.tile(np.arange(4),256)
    f=np.repeat(np.arange(16),64)
    order=rng.permutation(1024)
    bins=bins[order];f=f[order]
    base=suite(1024,57725,'hard',f)
    q=base.copy()
    shift=(bins-1)*4.+rng.uniform(0.,4.,len(bins))
    shift[np.isin(f,[0,7])]=0.
    for col,m in [(11,~np.isin(f,[0,5,7])),(20,np.isin(f,[9,14])),(21,np.isin(f,[4,11,12,14])),(24,np.isin(f,[5,11,13]))]:
        q[m,col]+=shift[m]
    assert np.array_equal((base==q).all(1),np.isin(f,[0,7]))
    for i in range(4):assert ((shift!=0.)&(bins==i)).sum()==224
    assert np.all(q[:,[11,20,21,24]]>0.)
    return q,shift,bins
def freeze():
    q,shift,bins=design()
    assert not np.any(np.isin(q[:,0],np.load(D/'paper_eval.npy')[:,0]))
    with T.open('xb')as f:np.save(f,q)
    m=ROOT/'models/mix779/iter2400.pt'
    proof=dict(procedure=sha(P),digest=sha(T),seeds=[811325,811837],source=sha(__file__),policy=sha(m),columns=COLS)
    with T.with_suffix('.json').open('x') as f:json.dump(proof,f,indent=1)
    print('WIDE',proof['digest'],sha(T.with_suffix('.json')))
def go(a):
    import flight
    from flight import pilot,audit_launch,instrument,rl
    protocol=json.loads(T.with_suffix('.json').read_bytes())
    assert protocol['digest']==sha(T) and protocol['procedure']==sha(P)
    assert protocol['source']==sha(__file__) and protocol['policy']==sha(ROOT/'models/mix779/iter2400.pt')
    part=np.load(T)[a.begin:a.begin+512].copy()
    tag=f'wide_{a.mode}_{a.begin:04d}'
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
    p.set_defaults(n=len(part),seed=811325+a.begin,scenario_seed=57725,tag=tag,steps=3260,field='ultra',console='survey',
        desk_zone='original',data='h2',offset=a.begin,summary=True,hz200=False,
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
    p.add_argument('mode',choices=['data','mix','blind'])
    p.add_argument('--begin',type=int,default=0,choices=[0,512])
    p.add_argument('--single',default=None)
    a=p.parse_args()
    if a.mode=='data':freeze()
    else:go(a)
