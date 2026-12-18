"""H2 extension. Move time, not positions. 2x2 observations versus action replay."""
from flight import *
import flight
from benchmark import checksum
from replay_clock import Recorded,stream
B=Path(__file__).resolve().parents[1];R=B/'records';F=B/'frozen'
def condition():
    f=np.repeat(np.arange(16),32)
    rng=np.random.default_rng(913841)
    rng.shuffle(f)
    a=suite(512,57724,'hard',f)
    assert not np.intersect1d(a[:,0],np.load(F/'paper_eval.npy')[:,0]).size
    seconds=np.zeros(len(f))
    for family in range(16):
        if family in (0,7):continue
        loc=rng.permutation(np.flatnonzero(f==family))
        seconds[loc]=(2*(np.arange(len(loc))%2)-1)*rng.uniform(1.4,3.4,len(loc))
    b=a.copy()
    for col,m in [(11,~np.isin(f,[0,5,7])),(20,np.isin(f,[9,14])),(21,np.isin(f,[4,11,12,14])),(24,np.isin(f,[5,11,13]))]:
        b[m,col]+=seconds[m]
    assert np.array_equal(np.unique(np.sign(seconds),return_counts=True)[1],[224,64,224])
    assert set(np.flatnonzero((a!=b).any(0)))=={11,20,21,24}
    assert np.array_equal((a==b).all(1),seconds==0)
    return a,b,seconds
def main(k):
    a,b,s=condition()
    book=F/'stock_timing.json'
    spec=dict(seed=644211,source=checksum(__file__),intent=checksum(B/'PAPER_CLOCK.md'),
            table=[hashlib.sha256(t.tobytes()).hexdigest() for t in (a,b,s)])
    if k=='freeze':
        with book.open('x') as fp:json.dump(spec,fp,indent=2)
        print(spec)
        return
    assert k in ('base','shift','play','copy') and spec==json.loads(book.read_text())
    cases=a if k in ('base','play') else b
    tag='h2_time_'+k
    p=arguments()
    p.set_defaults(tag=tag,n=512,field='ultra',console='survey',data='h2time',scenario_seed=57724,seed=644211,
        steps=3260,summary=True,hz200=False,pilot='policy',balance='../models/steady813/iter0000.pt',
        skill='../models/paper285/iter0042.pt',place='../models/gentle761/iter0040.pt',navigation='../models/mix779/iter2400.pt')
    v=p.parse_args([])
    flight.dataset=lambda _:cases.copy()
    if k in ('play','copy'):
        supply,sha,src=stream(R/'h2_time_base',a)
        for x in ('skill','navigation','balance','place','release','stability','pilot','console','field','n','steps','offset','desk_zone','seed'):
            assert getattr(v,x)==src[x],x
        class Use(Recorded):pass
        Use.supply=supply
        flight.Operator=Use
        print('READ',sha,flush=True)
    rl.seed_all(v.seed)
    def run(e,x):
        pilot(e,x)
        u,h,cfg=stream(R/tag,cases)
        if k in ('play','copy'):assert np.array_equal(u,supply)
        score=np.load(R/tag/'outcomes.npz')
        assert np.array_equal(score['uid'],a[:,0])
        print('FINISHED',k,score['success'].sum(),h,flush=True)
    audit_launch(v,run,cls=instrument(v.field,v.console,v.desk_zone))
if __name__=='__main__':main(sys.argv[1])
