"""Task-level PPO using uninterrupted Isaac Lab episodes, from power-on to release.
Wrist, physical button approach, learned grasp, gait and release policies are frozen.
Only the social navigation actor/value model is updated, using measured end results.
One reset per trial. No resets at stage boundaries, retries, stitches or 'success' overrides.
"""
from flight import *
from benchmark import Recorder,describe,checksum
import credit,copy,gc
from balance import gae,TRAVEL
from social import MEMORY
def save_json(path,value):
    f=path.with_suffix('.json.new')
    f.write_text(json.dumps(value,indent=2,allow_nan=False))
    f.replace(path)
class Rollout(Operator):
    def __init__(self,a,net,training,batch):
        super().__init__(a)
        self.cases=batch
        self.net=net
        self.training=training;self.samples=[];self.usage=[]
        self.slip_total=[]
    def before(self,j,trip):
        self.j=j
        if j==0:
            self.land=self.landing(trip)
            self.feet,self.contact=leg_distance(self.e,self.stage)
        self.stage.set(j)
        if j%10==0 and j>=320:
            v=self.agent.decide(trip,self.training)
            self.fault|=self.agent.obs_failure
            self.samples.append(v)
            self.usage.append(j)
            self.slip_total.append(self.slip.clone())
    def compile(self,quality,dest):
        z=self.z;agent=self.net
        obs,act,old,value=[torch.stack(parts) for parts in zip(*self.samples)]
        assert np.array_equal(np.asarray(self.usage),np.arange(320,self.a.steps,10))
        r=T(quality['reward'])
        again=T(quality['keep']).bool()
        use=T(quality['mask']).bool()
        assert value.shape==old.shape==r.shape
        if not all(torch.isfinite(x).all() for x in (obs,act,old,value)):
            raise ArithmeticError('nonfinite actor output before policy update')
        # Pinned to action-time observations; terminal labels may be delayed by the docking sequence.
        tensors=gae(list(zip(obs,act,old,value,r,again,use)),z,gamma=self.a.gamma,lam=self.a.lam)
        np.savez(dest/'rollout.npz',frame=np.asarray(self.usage),action=act.cpu().numpy(),
                 value=value.cpu().numpy(),old_log_prob=old.cpu().numpy(),**quality)
        np.save(dest/'inputs.npy',obs.cpu().numpy())
        return tensors
def scored(e,a,net,folder,train,step,cases):
    b=copy.copy(a)
    b.seed=(a.seed*6127+step) if train else a.valid_seed
    b.offset=0
    b.data='train' if train else 'valid'
    b.tag=folder.name
    b.hz200=(not train) and bool(a.hz200)
    b.summary=True
    folder.mkdir(exist_ok=False,parents=True)
    save_json(folder/'config.json',vars(b));np.save(folder/'cases.npy',cases)
    d=Rollout(b,net,train,cases)
    rec=Recorder()
    fill,speed,st=collect_full(e,b,d,recorder=rec)
    e._apply_action=Coffee._apply_action.__get__(e)
    legs(e,None)
    res=rec.end(b,st,fill,speed,d,folder)
    points=credit.terms(credit.unpack(rec.output),res,TRAVEL)
    data=d.compile(points,folder)
    info=describe(res)
    info.update(actions=int(points['mask'].sum()),return_avg=float(points['reward'].sum(0).mean()),
                rate=float(res['success'].mean()),stage_reward=float(points['credit'].mean()),
                seconds=float(np.mean(np.maximum(res['arrival'],0.))))
    paths=['cases.npy','config.json','outcomes.npz','inputs.npy','rollout.npz','evidence.npz']
    if b.hz200:paths.append('measurements.npz')
    save_json(folder/'hashes.json',{x:checksum(folder/x) for x in paths})
    return data,info
def select_train(pool,n,seed,step):
    # Fixed permutations cover the training suite without sharing validation or test scenes.
    g=np.random.default_rng(seed)
    epoch,phase=divmod(step-1,len(pool)//n)
    for _ in range(epoch+1):order=g.permutation(len(pool))
    return pool[order[phase*n:(phase+1)*n]].copy()
def verify_bank(file):
    data=np.loadtxt(file,delimiter=',',skiprows=1)
    assert len(np.unique(data[:,0]))==len(data)
    assert set(data[:,1].astype(int))==set(range(10))
    return data
def train(e,a):
    rl.seed_all(a.seed)
    assert a.desk_zone=='original'
    assert a.steps%10==0 and a.pilot=='policy' and not a.quiet and not a.save_obs
    net=rl.Agent.load(a.navigation).requires_grad_(True).train()
    assert net.config['obs']==MEMORY
    net.logstd.fill_(math.log(a.sigma))
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1.e-5)
    folder=rl.start(a.run,a)
    audit(e,a.field,folder)
    pool=verify_bank('../suite/train.csv')
    valid=verify_bank('../suite/valid.csv')
    assert not np.intersect1d(pool[:,0],valid[:,0]).size and a.n<=len(valid)
    files=[a.navigation,a.place,a.balance,a.skill,'../suite/train.csv','../suite/valid.csv','../suite/volume.npz']
    save_json(folder/'initial.json',{x:checksum(x) for x in files})
    pos=rl.restart(a.restart,net,opt,a.seed)
    start=time.time()
    def execute(j,training):
        split='train' if training else 'valid'
        cases=select_train(pool,e.n,a.seed+706,j) if training else valid[:e.n].copy()
        dest=folder/f'{split}_{j:04d}'
        print('EPISODES',j,split,len(cases),int(cases[0,0]),flush=True)
        st=time.time()
        data,summary=scored(e,a,net,dest,training,j,cases)
        if training:
            assert summary['actions']>e.n*20
            opt.param_groups[0]['lr']=a.lr*(1.-.76*(j-1)/max(1,a.updates-1))
            with torch.enable_grad():
                stats=rl.trainstep(net,opt,*data,epochs=a.epochs,batches=a.batches,
                                      epsilon=.16,kl_target=.011,ent=.0017)
            summary.update(stats)
            rl.checkpoint(folder,net,opt,a.seed,j)
        rl.note(folder,dict(iter=j,split=split,elapsed=time.time()-start,iteration_s=time.time()-st,**summary))
    rl.checkpoint(folder,net,opt,a.seed,pos)
    if not a.skip_initial:execute(pos,False)
    gc.collect()
    for j in range(pos+1,a.updates+1):
        execute(j,True)
        gc.collect()
        if not j%a.every or j==a.updates:
            execute(j,False)
            gc.collect()
if __name__=='__main__':
    parser=arguments()
    parser.set_defaults(n=512,field='ultra',seed=6109)
    for k,d in dict(lr=.000046,batches=24,epochs=4,updates=30,every=6,valid_seed=730600,run='delivery6109',
               restart='',sigma=.172,gamma=.996,lam=.966).items():
        parser.add_argument('--'+k.replace('_','-'),type=type(d),default=d)
    parser.add_argument('--skip-initial',action='store_true')
    a=parser.parse_args()
    audit_launch(a,train,cls=instrument(a.field,a.console))
