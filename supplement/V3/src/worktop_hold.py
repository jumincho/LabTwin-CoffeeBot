"""Protocol for one fresh, held-out 16x32 paired study of clutter at the D02 drop-off point."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from scenes import suite
ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'frozen'
X=F/'worktop_hold.npy'
K=X.with_suffix('.json')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cases(seed):
    ids=np.tile(np.arange(16),32)
    np.random.default_rng(seed+495700).shuffle(ids)
    return suite(512,seed,'hard',ids)
def build():
    assert not X.exists() and not K.exists()
    v=cases(57727)
    for arr in [cases(57726)]+[np.load(F/k)for k in ('wide_time.npy','paper_eval.npy')]:
        assert not np.isin(v[:,0],arr[:,0]).any()
    np.save(X,v)
    manifest=dict(seed=57727,shuffle=553427,trial_seed=917520,table=sha(X),train_source_seed=57726,
        split='worktop_bank source index <400 is training, the remaining source rollouts are validation',
        criterion='H2 and peak summed clutter reaction <=1N. All rows. 16 families, 32 pairs each.',
        policies='gentle761/40 vs worktop614, other networks fixed as in H2 mix',
        ranking='validation joint, placement, smaller median xy error, earlier step',
        desk=sha(ROOT/'Twin/clutter.json'),trainer=sha(Path('worktop_ppo.py')),evaluator=sha(Path(__file__)))
    K.write_text(json.dumps(manifest,indent=2))
    print('FROZEN',sha(K),sha(X),flush=True)
def evaluate(kind):
    import flight
    from flight import rl
    assert kind in ('old','new')
    z=json.loads(K.read_text())
    assert z['desk']==sha(ROOT/'Twin/clutter.json') and z['evaluator']==sha(Path(__file__))
    v=np.load(X)
    assert np.array_equal(v,cases(z['seed'])) and z['table']==sha(X)
    assert np.all(np.bincount(v[:,1].astype(int))==32)
    path=ROOT/'models'
    placed=path/'gentle761/iter0040.pt'
    if kind=='new':
        import worktop_ppo
        desc=json.loads((path/'worktop614/selected.json').read_text())
        assert -max(desc['ranking'])[-1]==desc['iteration']
        placed=path/'worktop614'/('iter%04d.pt'%desc['iteration'])
        assert sha(placed)==desc['sha256']
        assert z['trainer']==sha(Path('worktop_ppo.py')) or sha(Path('worktop_ppo.py'))==json.loads((path/'worktop614/meta.json').read_text())['files']['worktop_ppo.py']
        flight.Landing=worktop_ppo.Workspace
    tag='worktop_'+kind
    p=flight.arguments()
    p.set_defaults(n=512,seed=z['trial_seed'],scenario_seed=z['seed'],steps=3260,tag=tag,field='ultra',console='survey',
        desk_zone='observed',data='worktop',offset=0,summary=True,hz200=True,pilot='policy',
        skill='../models/paper285/iter0042.pt',place=str(placed),balance='../models/steady813/iter0000.pt',
        navigation='../models/mix779/iter2400.pt')
    a=p.parse_args([])
    flight.dataset=lambda _:v.copy()
    dest=ROOT/'records'/tag
    assert not dest.exists()
    print('HOLD',kind,sha(X),sha(K),sha(placed),flush=True)
    rl.seed_all(a.seed)
    def run(e,a):
        flight.pilot(e,a)
        r=np.load(ROOT/'records'/(tag+'_range.npz'))
        s=np.load(dest/'outcomes.npz')
        assert np.array_equal(np.load(dest/'cases.npy'),v) and np.array_equal(s['uid'],v[:,0])
        assert not np.any(s['success']&~r['accept'])
        joint=s['success']&r['accept']&(s['desktop_peak_n']<=1.)
        assert np.array_equal(s['clutter_success'],joint)
        print('HOLD_RESULTS',kind,s['success'].sum(),joint.sum(),s['clear_desktop'].sum(),sha(dest/'outcomes.npz'),flush=True)
    flight.audit_launch(a,run,cls=flight.instrument(a.field,a.console,a.desk_zone))
if __name__=='__main__':
    if sys.argv[1]=='freeze':build()
    else:evaluate(sys.argv[1])
