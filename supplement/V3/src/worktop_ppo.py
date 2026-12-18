"""Additional D02 clutter experiment. Each rollout begins from an independent paper training trial.
9 continuous actions. 7 inherited parameters, residual release height and wrist pitch.
Within an episode G1 can only act through joint drives. No changes to object dynamics.
"""
from place import *
from kin import qmul
from calm import Calm
from pathlib import Path
import flight,clutter,json,hashlib
from benchmark import checksum
def anchor_xy():
    points=json.loads(Path('../Twin/desktop.json').read_text())['coffee_rim_sensitivity']
    return np.round(np.median(np.asarray(points)[:,:2],axis=0),3)
centre=anchor_xy()
class Workspace(Landing):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.net.config['act']==9
        self.soft=True
        trip=self.trip
        command=trip.sm.command
        def adjusted(point,yaw,tilt=None):
            theta=self.params[:,8]*ease((trip.phase-.65)/1.05)
            correction=stack(self.z,(theta*.5).sin(),self.z,(theta*.5).cos())
            if tilt is None:tilt=correction
            else:tilt=qmul(correction,tilt)
            command(point,yaw,tilt)
        trip.sm.command=adjusted
    def profile(self,nav,t,elapsed,lift,up,withdraw):
        if self.count%4==0:
            obs=self.read()
            value=self.net.decide(obs,self.train)
            u=value[0].tanh()
            commit=(elapsed>=0.)&(~self.ready)
            if self.mode=='centred':u=u*0
            shift=self.origin+.047*u[:,:2]
            if self.mode=='target':shift=self.observed[:,:2]
            height=.791+.014*u[:,2]
            opened=2.28+.54*u[:,3]
            width=.042+.012*u[:,4]
            if self.soft:
                # Approach time and descent duration are learned jointly with the final pose and release.
                # The lower-level servo still issues only ordinary joint-space motor commands.
                height=.7832+.0048*u[:,2]+.014*u[:,7]
                opened=2.76+.170*u[:,3]
                begin=1.342+.094*u[:,5]
                length=1.226+.231*u[:,6]
                opened=torch.maximum(opened,begin+length-.04)
            if self.mode=='expert':
                shift=self.observed[:,:2]+T([0.,.002])
                height=self.z+.789;opened=self.z+2.64;width=self.z+.054
            physical=stack(shift[:,0],shift[:,1],height,opened,width)
            if self.soft:
                physical=torch.cat((physical,stack(begin,length,.014*u[:,7],.155*u[:,8])),1)
            self.params=torch.where(commit[:,None],physical,self.params)
            self.ready=self.ready|commit
            packet=(obs,)+value
            if self.record is None:self.record=tuple(x*0 for x in packet)
            self.record=tuple(torch.where(commit[:,None] if v.ndim==2 else commit,v,a) for a,v in zip(self.record,packet))
        self.count+=1
        x,y,h,t0,width=self.params[:,:5].T
        if self.soft:
            begin,length=self.params[:,5:7].T
            lift=ease((elapsed-begin)/length.clamp_min(.5))
        self.width=width
        s=ease((elapsed-t0)/.50)
        return stack(x,y+.118*withdraw,.866+(h-.866)*lift+.115*up),s

def initialize_from_physics(e,x,gain=.69,torso=0.,reach=.405):
    """One partial-episode reset, using a recorded checkpoint with all PD state."""
    parts=[7,6,34,34,37,7,6,3,3,3,7,7,9,2,2,3,5,7,7,3]
    (base,v,q,dq,prev,cup,cv,ref,vel,data,prevq,qv,goal0,u,w,vl,liquid,water,used,cmd)=[p.contiguous() for p in x.split(parts,dim=1)]
    # e.begin writes position, velocities and joint state once before the first control.
    e.begin(base=base[:,:3],yaw=yawof(base),leg=q,cups=[cup,water,used])
    e.b.write_root_pose_to_sim_index(root_pose=torch.cat((base[:,:3]+e.origins,base[:,3:]),1))
    e.b.write_root_velocity_to_sim_index(root_velocity=v)
    e.b.write_joint_velocity_to_sim_index(velocity=dq)
    e.cups[0].write_root_velocity_to_sim_index(root_velocity=cv)
    e.prev=prev.clone()
    level,loss,peak,fill,speed=liquid.T
    mass(e.cups[0],.014+.001*(fill-loss).relu())
    mass(e.cups[1],e.zeros+.059)
    mass(e.cups[2],e.zeros+.014)
    e.sim.forward()
    legs(e,None)
    dummy=type('Start',(),{})()
    dummy.last=goal0;dummy.gap=data[:,2];dummy.brew=type('Load',(),{})()
    wave=dummy.brew.wave=Wave(cup,fill)
    wave.u=u;wave.w=w;wave.v=vl;wave.level=level;wave.spill=loss.clone();wave.peak=peak.clone();wave.seen=1
    dummy.brew.fill=fill
    trip=Trip(e,dummy,speed,gain,torso,reach)
    n=trip.nav
    n.i=data[:,1].long()
    n.c.ref=ref;n.c.v=vel;n.c.yaw=data[:,0];n.a=n.c.yaw;n.u=cmd
    trip.sm.goal=goal0;trip.sm.previous=prevq;trip.sm.vel=qv
    return trip

def assess_batch(e,b,net,stabilizer,rng,seed,sz,mode,split,steps,rich=False):
    tr=split=='train'
    rows=np.flatnonzero((b['source']<400)==tr)
    ix=rng.choice(rows,e.n)
    trip=initialize_from_physics(e,T(b['states'][ix]))
    anchor=T(centre)
    delta=anchor-T(GOAL[:2])
    trip.nav.route=trip.nav.route.clone()
    trip.nav.route[-3]+=delta*.5
    trip.nav.route[-2:]+=delta
    trip.goal=trip.nav.route[-1]
    wet_tiles(e,e.zeros.long()-1,e.zeros.long()-1)
    d=Calm(e,stabilizer)
    # Uniform over a real, empty zone around the marked desk position.
    xy=anchor+T(rng.uniform(-1.,1.,(e.n,2)))*T([.032,.021])*sz
    noise=T(rng.uniform(-1.,1.,(e.n,2)))*.00085
    controller=Workspace(trip,net,xy,noise,tr,mode,anchor)
    clutter_peak=e.zeros.clone()
    dz=maxgap=impact=peak=speed=e.zeros.clone()
    first=e.zeros-1
    last=None;start=e.cup()
    released=e.zeros.bool()
    ys=[]
    for j in range(steps):
        if j%9==0:d.choose(trip)
        d.apply(trip)
        trip.step(10.+j*.02)
        clutter_peak=clutter_peak.maximum(clutter.maximum(e))
        c=e.cup();hand=grip(e.body(e.pi));base=e.base()
        zc=c[:,2]
        v=(c[:,:3]-start[:,:3])/.02
        support=e.scene['support'].data.net_forces_w_history.torch[:,:,:,2].amax((1,2))
        desk=(zc<.798)&(trip.phase>1.)
        touch=desk&(support>.9)
        first=torch.where(touch&(first<0.),trip.phase,first)
        impact=impact.maximum(torch.where(desk,support,0.))
        peak=peak.maximum(trip.wave.u.norm(dim=1))
        speed=speed.maximum(torch.where(desk,-v[:,2],0.))
        xf=(c[:,:3]-hand[:,:3]).norm(dim=1)
        released|=(xf>.047)&(trip.phase>2.)
        if j==steps-41:last=c.clone()
        if rich and j%5==0:
            ys.append(torch.cat((c,hand,base,trip.fluid,stack(controller.width,trip.gap,trip.phase,support,v[:,2])),1))
        start=c
    error=(c[:,:2]-controller.goal[:,:2]).norm(dim=1)
    vertical=(c[:,2]-.781).abs()
    gravity=c[:,3:5].norm(dim=1)
    stationary=(c[:,:3]-last[:,:3]).norm(dim=1)
    good=(base[:,2]>.50)&controller.ready&(trip.phase>4.25)
    free=(xf>.075)&released
    placed=good&free&(vertical<.0035)&(stationary<.003)&(gravity<.042)&(first>0.)&(trip.wave.spill<.001)
    success=placed&(error<.015)
    soft=success&(speed<.11)&(impact<16.)
    bonus=1.1*torch.exp(-error*66.)+2.1*torch.exp(-error*29.)
    touchreward=.91*torch.exp(-speed*6.)+.92*torch.exp(-.058*(impact-2.1).abs())
    reward=bonus+.80*torch.exp(-vertical*130.)+.95*placed+.7*success+.45*soft
    reward+=touchreward*placed+.42*free-.7*~good-.85*(trip.wave.spill>.001)
    reward-=.12*(peak/.024).square().clamp_max(4.)+.024*(impact-22.).relu().clamp_max(40.)
    reward-=.45*(first<0.)
    if controller.soft:
        # The downwards-speed statistic covers the entire fragile last 17 mm, before a possible bounce.
        reward+=1.45*soft+.84*placed*torch.exp(-8.*speed)-8.*(speed-.088).relu().clamp_max(.25)
        reward+=.92*torch.exp(-error*142.)-.08*(impact-6.).relu().clamp_max(18.)
    clear=clutter_peak<=1.
    joint=success&clear
    reward=.63*reward+2.9*clear*placed+6.4*joint+1.5*success-.31*torch.log1p(clutter_peak).clamp_max(7.)
    reward-=.65*(error/.015).clamp_max(3.)
    obs,act,lp,v=controller.record
    mask=controller.ready&torch.isfinite(reward)
    data=(obs,act,lp,v,reward,reward-v,mask)
    def avg(x):return float(x.float().mean())
    stat=dict(clear=avg(clear),joint=avg(joint),success=avg(success),placed=avg(placed),soft=avg(soft),reached=avg(controller.ready),
              spill=avg(trip.wave.spill>.001),released=avg(free),reward=avg(reward),
              impact_n=avg(impact),p90_impact_n=float(torch.quantile(impact,.9)),downward_mm_s=avg(speed)*1e3,
              median_error_mm=float(error.median()*1000),p90_error_mm=float(torch.quantile(error,.90)*1000),
              avg_command=controller.params.mean(0).tolist())
    extra=dict(clear=clear,joint=joint,peak_clutter=clutter_peak,success=success,placed=placed,soft=soft,error=error,height=vertical,angle=gravity,impact=impact,descent=speed,
        measured_goal=controller.observed,true_goal=controller.goal,first=first,peak=peak,release=free,travel=stationary,hand_distance=xf,
        policy_action=controller.params,ids=ix,spill=trip.wave.spill,obs=obs,act=act,valid=mask)
    if rich:extra['trace']=torch.stack(ys)
    trip.sm.stop()
    return data,stat,extra

def train(e,a):
    rl.seed_all(a.seed)
    f=Path('../records/worktop_sources.npz')
    b=dict(np.load(f))
    y=b['trial_id'];g=b['source']<400
    assert g.sum()>300 and (~g).sum()>80 and not np.isin(y[g],y[~g]).any()
    a.digest=checksum(f)
    a.centre=centre.tolist()
    a.checksum=checksum(Path(a.place))
    net=rl.Agent(21,9,96,.58).to(D)
    old=rl.Agent.load(a.place).state_dict()
    weights=net.state_dict()
    for name,param in weights.items():
        param.zero_()
        param[:len(old[name])].copy_(old[name])
    weights['logstd'].copy_(T([-2.45,-2.85,-2.0,-1.84,-1.25,-2.,-1.84,-.62,-.32]))
    net.load_state_dict(weights)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1.e-5)
    stabilizer=rl.Agent.load(a.balance)
    logs=rl.start(a.run,a)
    start=time.time();choices=[]
    def assess(i):
        rl.checkpoint(logs,net,opt,a.seed,i)
        _,info,data=assess_batch(e,b,net,stabilizer,np.random.default_rng(771044),0,1.,'policy','valid',a.horizon)
        np.savez(logs/f'valid_{i:04d}.npz',**arrays(data))
        rl.note(logs,dict(iter=i,split='valid',elapsed=time.time()-start,**info))
        choices.append((info['joint'],info['success'],-info['median_error_mm'],-i))
    assess(0)
    for i in range(1,a.steps+1):
        seed=a.seed*19000+i
        data,info,_=assess_batch(e,b,net,stabilizer,np.random.default_rng(seed),seed,1.,'policy','train',a.horizon)
        opt.param_groups[0]['lr']=a.lr*(1.-.78*i/a.steps)
        with torch.enable_grad():
            stats=rl.trainstep(net,opt,*data,epochs=5,batches=4,ent=.001)
        rl.note(logs,dict(iter=i,split='train',elapsed=time.time()-start,**info,**stats))
        if i%a.every==0 or i==a.steps:assess(i)
    chosen=-max(choices)[-1]
    digest=checksum(logs/f'iter{chosen:04d}.pt')
    (logs/'selected.json').write_text(json.dumps(dict(iteration=chosen,sha256=digest,ranking=choices),indent=2))
    print('SELECTED',chosen,digest,flush=True)
if __name__=='__main__':
    p=flight.arguments()
    p.set_defaults(n=512,seed=53614,place='../models/gentle761/iter0040.pt',balance='../models/steady813/iter0000.pt',steps=72,
                   field='ultra',console='survey',desk_zone='observed')
    p.add_argument('--run',default='worktop614')
    p.add_argument('--horizon',type=int,default=345)
    p.add_argument('--lr',type=float,default=.00094)
    p.add_argument('--every',type=int,default=8)
    a=p.parse_args()
    rl.seed_all(a.seed)
    flight.audit_launch(a,train,cls=flight.instrument(a.field,a.console,a.desk_zone))
