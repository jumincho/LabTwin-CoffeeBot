"""Three-way follow-up on the frozen transfer set and uncensored demonstration draws."""
import flight
from flight import arguments,rl,pilot,audit_launch,instrument
from benchmark import score,checksum
from trial import verify
from compound_data import B,sha,contents,P
from compound_train import DESIGN
import argparse,json,numpy as np
from pathlib import Path

def data():
    folder=B/'frozen/compound_split'
    assert sha(folder/'design.json')==DESIGN and sha(B/'COMPOUND.md')==P
    d=json.loads((folder/'design.json').read_text())
    rows=np.load(folder/'test.npy',allow_pickle=False)
    assert d['test']==sha(folder/'test.npy') and contents(rows)==d['sources']['test']['digest']
    assert len(rows)==512 and len(np.unique(rows[:,0]))==512 and d['seed']==491607
    return rows
def models(kind):
    m=dict(verify('start6109')['models'])
    assert m['navigation']=='../models/long263/iter0880.pt'
    if kind=='initial':return m
    path=Path('../models')/dict(A='single779',B='mix779')[kind]
    log=[json.loads(v) for v in (path/'log.jsonl').read_text().splitlines()]
    val=[v for v in log if v['split']=='route_valid' and v['iter']]
    assert [r['iter'] for r in val]==list(range(160,2561,160))
    assert [r['iter'] for r in log if r['split']=='route_train']==list(range(1,2561))
    win=min(val,key=lambda v:(-v['model_success'],v['hit'],v['duration'],v['iter']))
    info=json.loads((path/'choice.json').read_text())
    assert info['selected']==win and info['last']==val[-1] and info['design']==DESIGN and info['kind']==kind
    w=path/('iter%04d.pt'%win['iter'])
    assert w.name==info['checkpoint'] and sha(w)==info['digest']
    m['navigation']=str(w)
    return m
def run(kind,demo,dry):
    cfg=models(kind)
    p=arguments()
    p.set_defaults(**cfg,field='ultra',console='survey',seed=580031 if demo else 491607,steps=3260,
                   n=48 if demo else 512,scenario_seed=360731 if demo else 47915,
                   data='demo' if demo else 'compound',summary=not demo,hz200=True,save_obs=demo)
    args=p.parse_args([])
    args.tag=('survey_demo_compound' if demo else 'compound_')+kind
    folder=B/'records'/args.tag
    if not demo:
        def frozen(a):
            assert a.n==512 and a.data=='compound'
            return data()
        flight.dataset=frozen
    rows=flight.dataset(args)
    assert args.desk_zone=='original' and args.pilot==args.stability==args.release=='policy' and not args.quiet
    print('TRIAL',args,contents(rows),DESIGN,flush=True)
    if dry:return
    assert not folder.exists() and not folder.with_suffix('.npz').exists()
    rl.seed_all(args.seed)
    def execute(e,a):
        pilot(e,a)
        assert np.array_equal(rows,np.load(folder/'cases.npy'))
        if demo:
            with np.load(folder.with_suffix('.npz')) as f:score(f,folder)
        print('COMPOUND_END',args.tag,checksum(folder/'outcomes.npz'),flush=True)
    audit_launch(args,execute,cls=instrument(args.field,args.console,args.desk_zone))
if __name__=='__main__':
    s=argparse.ArgumentParser()
    s.add_argument('kind',choices=['initial','A','B'])
    s.add_argument('--demo',action='store_true')
    s.add_argument('--dry',action='store_true')
    x=s.parse_args()
    run(x.kind,x.demo,x.dry)
