"""The uninterrupted fresh-start benchmark. Never uses the partial-state Bank.
One reset occurs before the station. Machine controls, cup state and body motion are measured.
Only scenario actors are subsequently driven with prescribed poses.
"""
from capture import *
from challenge import Pilot,readings,Stage,leg_distance
from scenes import suite,FAMILIES,COLS
from social import Adaptive
from transfer import room,audit
from place import Landing,GOAL
from pathlib import Path
import hashlib,sys,os

def instrument(field,console='original',desk_zone='original'):
    base=room(field)
    @configclass
    class Instrumented(base):
        inner=watch('Robot/right_inner_link',['Mug','Rinse','Spare'])
        outer=watch('Robot/right_outer_link',['Mug','Rinse','Spare'])
        support=watch('Mug',[],False)
        feet=watch('Robot/.*ankle_roll_link',[],False)
        def __post_init__(self):
            base.__post_init__(self)
            self.support.history_length=4
    from appliance import console_class
    import clutter
    return clutter.instrument(console_class(Instrumented,console),desk_zone)

def dataset(a):
    if a.data in ('valid','ood','test','train'):
        file=Path('../suite')/(a.data+'.csv')
        z=np.loadtxt(file,skiprows=1,delimiter=',')
        if a.offset<0 or a.offset+a.n>len(z):raise ValueError('The requested batch leaves the registered split')
        c=z[a.offset:a.offset+a.n].copy()
    else:
        # Pilot and camera studies use new draws disjoint from the fixed test suite.
        if a.data not in ('pilot','hard','demo','stress','early','crowd'):raise ValueError(a.data)
        ids=np.resize(np.array([int(i) for i in a.families.split(',')]),a.n)
        c=suite(a.n,a.scenario_seed,'hard' if a.data in ('hard','stress') else 'validation',ids)
        if a.data=='early':c[:,[11,20,21,24]]-=np.random.default_rng(a.scenario_seed+78).uniform(.4,3.8,(len(c),1))
    return c
class Operator:
    def __init__(self,a):
        self.a=a;self.mode=a.pilot
        self.cases=dataset(a)
        self.net=rl.Agent.load(a.navigation)
        self.placement=rl.Agent.load(a.place)
        self.rng=np.random.default_rng(a.seed+65431)
        self.j=-1
    def initialize(self,e,fill,speed):
        self.e=e;self.z=e.zeros
        self.c=T(self.cases)
        self.rise=e.zeros.bool()
        self.offset=T(self.rng.uniform(-1.,1.,(e.n,2)))*T([.032,.021])*self.a.goal_range
        self.noise=T(self.rng.uniform(-1.,1.,(e.n,2)))*.00085
        return self.c[:,3].clone(),self.c[:,2].clone()
    def configure(self,e):
        self.stage=Stage(e,self.c,0.,self.a.steps+2);self.stage.set(0)
        driver=Adaptive if self.net.config['obs']>=64 and self.mode not in ['brake','nominal'] else Pilot
        self.agent=driver(e,self.stage,self.net,self.mode,self.a.seed+29103,period=10)
        self.pad=self.z[:,None].repeat(1,3)
        self.hits=self.z[:,None].repeat(1,4)
        self.forces=self.hits.clone()
        self.danger=self.z.bool();self.fault=self.z.bool()
        self.land=None
        self.slip=self.z.clone();self.wet=self.z.clone()
        self.observations=[];self.frames=[]
        self.furniture=[]
        if getattr(self.a,'desk_zone','original')=='observed':
            from clutter import maximum
            self.read_desktop=maximum
        else:self.read_desktop=None
    def landing(self,trip):
        # Optional independent workspace transfer. Define the local desk reference
        # BEFORE the first base command. No measured object or body state is edited.
        zone=getattr(self.a,'desk_zone','original')
        if zone=='original':
            return Landing(trip,self.placement,self.offset+T(GOAL[:2]),self.noise,mode=self.a.release)
        assert zone=='observed' and self.a.data!='train'
        sample=json.loads(Path('../Twin/desktop.json').read_text())['coffee_rim_sensitivity']
        anchor=T(np.round(np.median(np.asarray(sample)[:,:2],axis=0),3))
        delta=anchor-T(GOAL[:2])
        assert np.linalg.norm(delta.cpu().numpy())<.16
        trip.nav.route=trip.nav.route.clone()
        trip.nav.route[-3]+=delta*.5;trip.nav.route[-2:]+=delta
        trip.goal=trip.nav.route[-1]
        print('TRANSFER_DESK',anchor.cpu().numpy(),trip.nav.route[-3:].cpu().numpy(),flush=True)
        return Landing(trip,self.placement,self.offset+anchor,self.noise,mode=self.a.release,anchor=anchor)
    def before(self,j,trip):
        self.j=j
        if j==0:
            self.land=self.landing(trip)
            self.feet,self.contact=leg_distance(self.e,self.stage)
        self.stage.set(j)
        if j%10==0 and j>=320:
            choice=self.agent.decide(trip)
            self.fault|=self.agent.obs_failure
            if choice is not None and self.a.save_obs:
                self.observations.append(choice[0].half())
                self.frames.append(j)
    def __call__(self,trip,t,command):
        return self.agent(trip,t,command)
    def after(self,j,trip):
        self.forces=readings(self.e)
        if self.read_desktop is not None:
            m=self.read_desktop(self.e)
            self.furniture.append(m)
            self.fault|=~torch.isfinite(m)
        self.hits=self.hits.maximum(self.forces)
        self.fault|=~torch.isfinite(self.forces).all(1)
        if j%2==1:
            feet,active=leg_distance(self.e,self.stage)
            self.slip+=((feet[:,:,:2]-self.feet[:,:,:2]).norm(dim=2)*active*self.contact).sum(1)
            self.wet+=active.any(1)*.04
            self.feet,self.contact=feet,active
        if (j+1)%500==0:
            M=trip.nav
            print('MONITOR',j,'route',torch.bincount(M.i,minlength=16).tolist(),'contacts',int((self.hits.amax(1)>1).sum()),
                'liquid',int((trip.wave.spill>.001).sum()),'placed_commands',int(self.land.ready.sum()),
                'numerical',int(self.fault.sum()),flush=True)
    def log(self):
        return {'actors':self.stage.pos,'hazard':self.forces,'pilot':torch.nn.functional.pad(self.agent.u,(0,3-self.agent.u.shape[1])),
                'controller':(self.land.params if self.land is not None else self.pad[:,0:1].expand(-1,self.placement.config['act']))}
    def info(self):
        raw=dict(scenarios=self.cases,scenario_columns=np.array(COLS),family_names=np.array(FAMILIES),goal=self.land.goal.cpu().numpy(),
            chair_time=self.cases[:,24],invalid=self.fault.cpu().numpy(),hit=self.hits.cpu().numpy(),wet=self.wet.cpu().numpy(),
            slip=self.slip.cpu().numpy(),landing=self.land.ready.cpu().numpy(),result=self.land.params.cpu().numpy())
        if self.furniture:raw.update(desktop_n=torch.stack(self.furniture).cpu().numpy())
        if self.observations:raw.update(sensor=torch.stack(self.observations).cpu().numpy(),sensor_indices=np.array(self.frames))
        return raw
def pilot(e,a):
    dest=Path('../records')/a.tag;dest.mkdir(exist_ok=False)
    audit(e,a.field,dest)
    d=Operator(a)
    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (a.skill,a.balance,a.place,a.navigation) if p and p!='hand'}
    sources={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(Path('.').glob('*.py'))}
    (dest/'config.json').write_text(json.dumps(dict(args=vars(a),cmd=sys.argv,hashes=hashes,source=sources,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),time=time.time()),indent=2))
    np.save(dest/'cases.npy',d.cases)
    if a.summary:
        from benchmark import episode
        return episode(e,a,d,dest)
    collect_full(e,a,d)
    ps=Path('../records',a.tag+'.npz')
    with ps.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    (dest/'trajectory.sha256').write_text(h+'  '+ps.name+'\n')
    print('RECORDED',ps,ps.stat().st_size,h,flush=True)
def arguments():
    p=options()
    p.set_defaults(n=48,seed=44171,tag='pilot240',balance='../models/balance111/iter0180.pt',steps=3260)
    p.add_argument('--field',default='grade')
    p.add_argument('--console',choices=['original','survey'],default='original')
    p.add_argument('--navigation',default='../models/wide191/iter0240.pt')
    p.add_argument('--place',default='../models/place43b/iter0096.pt')
    p.add_argument('--pilot',default='policy')
    p.add_argument('--release',default='policy')
    p.add_argument('--scenario-seed',type=int,default=16214)
    p.add_argument('--data',default='pilot')
    p.add_argument('--families',default=','.join(map(str,range(16))))
    p.add_argument('--desk-zone',choices=['original','observed'],default='original')
    p.add_argument('--goal-range',type=float,default=1.)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--save-obs',action='store_true')
    p.add_argument('--summary',action='store_true')
    return p
if __name__=='__main__':
    a=arguments().parse_args()
    assert not a.quiet
    rl.seed_all(a.seed)
    audit_launch(a,pilot,cls=instrument(a.field,a.console,a.desk_zone))
