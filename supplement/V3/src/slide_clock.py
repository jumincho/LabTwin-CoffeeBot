"""Pre-fixed paired time-shift perturbations, no outcome data read."""
from pathlib import Path
import numpy as np,hashlib,json,sys
B=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def schedule():
    src=B/'suite'/'test.csv'
    names=src.read_text().splitlines()[0].split(',')
    original=np.loadtxt(src,delimiter=',',skiprows=1)[:512]
    a=original.copy()
    families=a[:,1].astype(int)
    rng=np.random.default_rng(572190)
    advance=np.zeros(512,'f')
    # 0 and 7 have no dynamic event. They are within-batch negative controls.
    for f in (1,2,3,4,5,6,8,9):
        mask=np.flatnonzero(families==f)
        order=rng.permutation(mask)
        advance[order]=(1-2*(np.arange(len(order))%2))*rng.uniform(1.4,3.4,len(order))
    for name in ('start','start_b','door_t','chair_t'):
        j=names.index(name)
        valid={'start':~np.isin(families,[0,5,7]),'start_b':families==9,'door_t':families==4,'chair_t':families==5}
        q=valid[name]
        a[q,j]+=advance[q]
        assert a[q,j].min()>6.4 and a[q,j].max()<55.
    assert set(np.flatnonzero((a!=original).any(0)))=={11,20,21,24}
    assert np.all((a==original).all(1)==np.isin(families,[0,7]))
    return original,a,advance
def main():
    original,a,offset=schedule()
    out=B/'frozen'/'timing.json'
    m=dict(source=sha(B/'suite'/'test.csv'),n=len(a),seed=572190,split='test[:512]',dtype='float64',
           columns=[11,20,21,24],original=hashlib.sha256(original.tobytes()).hexdigest(),changed=hashlib.sha256(a.tobytes()).hexdigest(),
           earlier=int((offset<0).sum()),later=int((offset>0).sum()),fixed=int((offset==0).sum()))
    if not out.exists():
        with out.open('x') as f:json.dump(m,f,indent=1)
    assert m==json.loads(out.read_text())
    print('SHIFT',m,sha(out))
    return m
if __name__=='__main__':main()
