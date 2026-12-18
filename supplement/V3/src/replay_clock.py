"""Open-loop test of the learned navigation residual only. Each run has its own PhysX trajectory."""
from flight import *
from social import motion_adapter
from slide_clock import schedule,main as confirm
from trial import verify
from benchmark import checksum,episode
B=Path(__file__).resolve().parents[1]
R=B/'records'
P='ae7c6d4c0f7ad18604962bd5c05f5d29897202ac8d6a522e78c947b5add32f17'
class Recorded(Operator):
    def configure(self,e):
        super().configure(e)
        assert type(self.agent)==Adaptive
        self.incoming=torch.as_tensor(self.supply,device=self.z.device)
        self.used=0
    def __call__(self,trip,t,command):
        # Calling agent.decide() in before() is unchanged. Never set the state of the robot or cup.
        assert self.used==self.j and abs(t-.02*self.j)<1e-6
        self.agent.u=self.incoming[self.j]
        self.used+=1
        return motion_adapter(self.agent.u,command)
def stream(folder,original):
    path=folder/'evidence.npz'
    h=checksum(path)
    assert h==(folder/'trajectory.sha256').read_text().split()[0]
    with np.load(path) as z:
        assert np.array_equal(z['scenarios'],original)
        m=json.loads(str(z['meta']))
        assert m['lift_frame']==2777
        u=z['pilot'][2777:].copy()
    assert u.shape==(3260,512,3) and u.dtype==np.float32
    assert np.isfinite(u).all() and not u[:320].any() and abs(u).max()<=1.00001
    return u,h,m['params']
def run(e,a):
    manifest=verify('primary')
    folder=R/'survey_test_trained_0000'
    original,changed,seconds=schedule()
    confirm()
    assert checksum(B/'REPLAY.md')==P
    a.data='test';d=Recorded(a);a.data='clock'
    d.supply,sha,source=stream(folder,original)
    for k in ('skill','navigation','balance','place','release','stability','pilot','console','field','n','steps','offset','desk_zone','seed'):
        assert getattr(a,k)==source[k],k
    assert np.array_equal(d.cases,original)
    if a.condition=='shift':d.cases=changed.copy()
    out=R/a.tag
    out.mkdir(exist_ok=False)
    audit(e,a.field,out)
    np.save(out/'cases.npy',d.cases)
    np.save(out/'seconds.npy',seconds if a.condition=='shift' else np.zeros_like(seconds))
    hashes={q.name:checksum(q) for q in sorted(Path('.').glob('*.py'))}
    (out/'config.json').write_text(json.dumps(dict(args=vars(a),manifest=manifest['models'],source=hashes,hashes=manifest['sha256'],
                  trace=sha,protocol=P,firmware='replay after smoothing at 50 Hz'),indent=1))
    episode(e,a,d,out)
    assert d.used==3260
    u,h,_=stream(out,d.cases)
    assert np.array_equal(u,d.supply)
    print('REPEAT_VERIFIED',out.name,h,flush=True)
def main():
    init=verify('primary')
    p=arguments()
    p.set_defaults(n=512,field='ultra',console='survey',data='clock',seed=551200,steps=3260,summary=True,hz200=False,**init['models'])
    p.add_argument('condition',choices=['repeat','shift'])
    a=p.parse_args()
    assert a.n==512 and a.seed==551200 and a.steps==3260 and a.console=='survey' and a.field=='ultra'
    assert a.pilot=='policy' and a.desk_zone=='original' and all(getattr(a,k)==v for k,v in init['models'].items())
    a.tag='replay_'+a.condition
    rl.seed_all(a.seed)
    audit_launch(a,run,cls=instrument(a.field,a.console))
if __name__=='__main__':main()
