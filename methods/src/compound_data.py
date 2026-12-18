"""Additional distributions and a disjoint, precommitted benchmark."""
from pathlib import Path
import hashlib,json
import numpy as np
from scenes import suite,COLS
B=Path(__file__).resolve().parents[1]
P='1077e91717e251a25245178cc43004afadd7207370f64aa143c2069b28f93610'
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def partition(seed=47913):
    rng=np.random.default_rng(seed+150101)
    first=np.repeat(np.arange(10),np.array([2,4,4,4,11,15,8,4,6,6])*1024)
    extra=np.repeat(np.arange(10,16),np.array([6,8,9,7,20,14])*1024)
    assert len(first)==len(extra)==65536
    alternatives={10:[8],11:[4,5],12:[4,7],13:[5,6],14:[4,9],15:[7,8]}
    alt=extra.copy()
    for k,f in alternatives.items():
        sel=extra==k
        alt[sel]=np.resize(f,int(sel.sum()))
    perm=rng.permutation(len(first)+len(extra))
    A=np.r_[first,alt][perm]
    B=np.r_[first,extra][perm]
    return A,B
def generate(kind):
    if kind in ('A','B'):
        f=partition()[int(kind=='B')]
        rows=suite(len(f),47913,'hard',f)
        # Our 131,072-row generation exceeds the original generator's 100,000-ID stride.
        # Allocate a separate numeric range. No random draw, factor or policy input changes.
        rows[:,0]=47_913_000_000+np.arange(len(f),dtype=np.int64)
        return rows
    if kind=='validation':
        f=np.repeat(np.arange(16),80)
        np.random.default_rng(97215).shuffle(f)
        return suite(len(f),47914,'hard',f)
    if kind=='test':
        f=np.r_[np.resize(np.arange(10),128),np.repeat(np.arange(10,16),[48,48,48,48,128,64])]
        assert len(f)==512
        np.random.default_rng(97151).shuffle(f)
        return suite(len(f),47915,'hard',f)
    raise ValueError(kind)
def contents(a):return hashlib.sha256(np.ascontiguousarray(a,'<f8').tobytes()).hexdigest()
def freeze():
    dest=B/'frozen'/'compound_split'
    dest.mkdir(exist_ok=False,parents=True)
    assert sha(B/'COMPOUND.md')==P
    trials={k:generate(k) for k in ['A','B','validation','test']}
    stem={k:dict(rows=len(a),digest=contents(a),counts=np.bincount(a[:,1].astype('i')).tolist(),
        ids=[int(a[:,0].min()),int(a[:,0].max())]) for k,a in trials.items()}
    assert all(np.isfinite(v).all() for v in trials.values())
    z=trials['A'];y=trials['B']
    paired=(z==y).all(1)
    assert paired.sum()==65536 and np.all(z[:,1]<10)
    assert np.all(z[:,[0,2,3,29]]==y[:,[0,2,3,29]])
    np.save(dest/'test.npy',trials['test'])
    np.save(dest/'validation.npy',trials['validation'])
    assert not np.isin(trials['test'][:,0],trials['validation'][:,0]).any()
    assert not np.isin(trials['test'][:,0],z[:,0]).any()
    # The condition identifier is an integer kept here in float64; use the row index
    # if the disposable proxy tensor (float32) cannot represent the full identifier.
    assert not np.isin(trials['validation'][:,0],z[:,0]).any()
    assert len(np.unique(z[:,0]))==len(z)
    for k in ['train','valid','test','ood']:
        raw=np.loadtxt(B/'suite'/(k+'.csv'),delimiter=',',skiprows=1)
        assert not np.isin(raw[:,0],trials['test'][:,0]).any()
        assert not np.isin(raw[:,0],trials['validation'][:,0]).any()
        assert not np.isin(raw[:,0],z[:,0]).any()
    info={'protocol':P,'columns':COLS,'sources':stem,'shared':int(paired.sum()),'prior':'../models/long263/iter0880.pt',
          'seed':491607,'warm':sha(B/'models/long263/iter0880.pt'),'bank':sha(B/'records/bank.npz'),
          'motor':sha(B/'models/response/motion.pt'),'map':sha(B/'suite/volume.npz'),
          'test':sha(dest/'test.npy'),'validation':sha(dest/'validation.npy')}
    (dest/'design.json').write_text(json.dumps(info,indent=2))
    print('FROZEN',json.dumps(stem),sha(dest/'design.json'),flush=True)
if __name__=='__main__':freeze()
