"""Learned desk landing. Samples a placement command after a real signal from the docking controller.
Goals are randomized on the unobstructed patch of D02. The wrist is controlled only by motor targets.
"""
from balance import *
from proof import watch
from nav import GOAL,OPEN
from tiles import Variable
@configclass
class Platform(Variable):
    support=watch('Mug',[],False)
    def __post_init__(self):
        self.mug.spawn.activate_contact_sensors=True
        self.support.history_length=4
class Landing:
    def __init__(self,trip,net,xy=None,noise=None,train=False,mode='policy',anchor=None):
        self.e=e=trip.e;self.trip=trip
        self.net=net;self.train=train;self.mode=mode
        self.origin=T(GOAL[:2]) if anchor is None else anchor
        self.stance=T([3.074,1.105,.665])
        if anchor is not None:self.stance[:2]+=self.origin-T(GOAL[:2])
        self.goal=T(GOAL).repeat(e.n,1)
        if xy is not None:self.goal[:,:2]=xy
        self.observed=self.goal.clone()
        if noise is not None:self.observed[:,:2]+=noise
        self.ready=e.zeros.bool()
        self.width=e.zeros+.042
        self.record=None;self.count=0;self.z=e.zeros
        self.soft=(net.config['act']==7)
        self.params=torch.zeros(e.n,net.config['act'],device=D)
        self.wheel=trip.nav
        trip.nav.landing=self
    def read(self):
        e=self.e;b=e.base();a=yawof(b)+math.pi/2.
        v=e.a.root_link_lin_vel_b.torch;g=e.a.projected_gravity_b.torch
        c=e.cup();h=grip(e.body(e.pi))
        features=torch.cat(((b[:,:3]-self.stance)*10.,a.sin()[:,None]*6.,v*2.,g[:,:2]*5.,
                 (c[:,:3]-b[:,:3]-T([-.16,-.40,.163]))*6.,(h[:,:3]-c[:,:3])*100.,
                 (self.observed[:,:2]-self.origin)*35.,self.trip.wave.u*60.,
                 stack((self.trip.wave.level-.04)*60.,(e.a.joint_pos.torch[:,e.ri[-1]]-.033)*200.)),1)
        return features.clamp(-4.,4.)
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
                height=.7832+.0048*u[:,2]
                opened=2.76+.170*u[:,3]
                begin=1.342+.094*u[:,5]
                length=1.226+.231*u[:,6]
                opened=torch.maximum(opened,begin+length-.04)
            if self.mode=='expert':
                shift=self.observed[:,:2]+T([0.,.002])
                height=self.z+.789;opened=self.z+2.64;width=self.z+.054
            physical=stack(shift[:,0],shift[:,1],height,opened,width)
            if self.soft:
                physical=torch.cat((physical,stack(begin,length)),1)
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
def assess_batch(e,b,net,stabilizer,rng,seed,sz,mode,split,steps,rich=False):
    tr=split=='train';idx=b.progress==15
    ttl=b.arrive[None,:]-b.t[:,None]
    x,ix=b.draw(e.n,split,seed,idx&(ttl>.015)&(ttl<.7))
    trip=initialize_from_physics(e,x)
    wet_tiles(e,e.zeros.long()-1,e.zeros.long()-1)
    d=Damping(e,stabilizer)
    # Uniform over a real, empty zone around the marked desk position.
    xy=T(GOAL[:2])+T(rng.uniform(-1.,1.,(e.n,2)))*T([.032,.021])*sz
    noise=T(rng.uniform(-1.,1.,(e.n,2)))*.00085
    controller=Landing(trip,net,xy,noise,tr,mode)
    dz=maxgap=impact=peak=speed=e.zeros.clone()
    first=e.zeros-1
    last=None;start=e.cup()
    released=e.zeros.bool()
    ys=[]
    for j in range(steps):
        if j%9==0:d.choose(trip)
        d.apply(trip)
        trip.step(10.+j*.02)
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
    obs,act,lp,v=controller.record
    mask=controller.ready&torch.isfinite(reward)
    data=(obs,act,lp,v,reward,reward-v,mask)
    def avg(x):return float(x.float().mean())
    stat=dict(success=avg(success),placed=avg(placed),soft=avg(soft),reached=avg(controller.ready),
              spill=avg(trip.wave.spill>.001),released=avg(free),reward=avg(reward),
              impact_n=avg(impact),p90_impact_n=float(torch.quantile(impact,.9)),downward_mm_s=avg(speed)*1e3,
              median_error_mm=float(error.median()*1000),p90_error_mm=float(torch.quantile(error,.90)*1000),
              avg_command=controller.params.mean(0).tolist())
    extra=dict(success=success,placed=placed,soft=soft,error=error,height=vertical,angle=gravity,impact=impact,descent=speed,
        measured_goal=controller.observed,true_goal=controller.goal,first=first,peak=peak,release=free,travel=stationary,hand_distance=xf,
        policy_action=controller.params,ids=ix,spill=trip.wave.spill,obs=obs,act=act,valid=mask)
    if rich:extra['trace']=torch.stack(ys)
    trip.sm.stop()
    return data,stat,extra
def train(e,args):
    rl.seed_all(args.seed)
    b=Bank();net=rl.Agent(21,7 if args.soft else 5,96,.58).to(D);opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1e-5)
    if args.warm:
        assert args.soft and not args.restart
        ck=torch.load(args.warm,map_location='cpu',weights_only=True)
        old=ck['state'];target=net.state_dict()
        with torch.no_grad():
            for key,dst in target.items():
                src=old[key]
                if dst.shape==src.shape:dst.copy_(src)
                else:
                    assert dst.shape[0]==7 and src.shape[0]==5
                    dst[:5].copy_(src)
                    if key!='logstd':dst[5:].zero_()
            target['logstd'][:2]=target['logstd'][:2].clamp(-3.5,-2.5)
            target['logstd'][2:5].fill_(-1.74)
            target['logstd'][5:].fill_(-.78)
        net.load_state_dict(target)
        print('TRANSFERRED',args.warm,'from',ck['iteration'],'actions',net.config,flush=True)
    stabilizer=rl.Agent.load(args.balance)
    p=rl.start(args.run,args)
    start=time.time()
    def assess(i,stage='valid',mode='policy',seed=127880,sz=1.):
        if stage=='valid':rl.checkpoint(p,net,opt,args.seed,i)
        _,info,data=assess_batch(e,b,net,stabilizer,np.random.default_rng(seed+1),seed,sz,mode,stage,args.horizon,True)
        np.savez(p/f'{stage}_{mode}_{i:04d}.npz',**arrays(data))
        rl.note(p,dict(iter=i,split=stage,mode=mode,elapsed=time.time()-start,**info))
    if args.evaluate:
        net=rl.Agent.load(args.evaluate)
        for mode in args.modes.split(','):assess(0,'test',mode,190482,args.range)
        return
    at=rl.restart(args.restart,net,opt,args.seed)
    assess(at)
    for i in range(at+1,args.steps+1):
        z=args.seed*19000+i
        data,info,_=assess_batch(e,b,net,stabilizer,np.random.default_rng(z+1),z,1.,'policy','train',args.horizon)
        opt.param_groups[0]['lr']=args.lr*(1.-.78*i/args.steps)
        with torch.enable_grad():stats=rl.trainstep(net,opt,*data,epochs=6,batches=4,ent=.0018)
        rl.note(p,dict(iter=i,split='train',elapsed=time.time()-start,**info,**stats))
        if i%args.every==0 or i==args.steps:assess(i)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--restart',default='')
    p.add_argument('--warm',default='');p.add_argument('--soft',action='store_true')
    p.add_argument('--run',default='place43');p.add_argument('--n',type=int,default=512)
    p.add_argument('--seed',type=int,default=43);p.add_argument('--steps',type=int,default=156)
    p.add_argument('--horizon',type=int,default=321);p.add_argument('--every',type=int,default=12)
    p.add_argument('--lr',type=float,default=.00175)
    p.add_argument('--range',type=float,default=1.)
    p.add_argument('--modes',default='policy,expert,target,centred');p.add_argument('--evaluate',default='')
    p.add_argument('--balance',default='../models/balance111/iter0084.pt')
    args=p.parse_args()
    variable(args.n,train,args,cls=Platform,seed=args.seed)
