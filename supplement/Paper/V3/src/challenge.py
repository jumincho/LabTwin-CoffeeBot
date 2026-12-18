"""PPO for dynamic encounters. No time, event index/type, future poses, or risk table in the policy."""
from balance import *
from impact import MeasuredRoom,readings
from scenes import Stage,FAMILIES,COLS
import hashlib
def basis(v,ang):
    # v: batch x objects x xy
    x,y=v.unbind(-1);c=ang[:,None].cos();s=ang[:,None].sin()
    return torch.stack((c*x+s*y,c*y-s*x),-1)
class Pilot:
    def __init__(self,e,stage,net,mode,seed,noise_scale=1.,period=10):
        self.e=e;self.stage=stage;self.net=net;self.mode=mode
        self.period=period
        self.last=None
        self.u=torch.zeros(e.n,2,device=D);self.target=self.u.clone()
        self.rg=torch.Generator(device=D).manual_seed(seed)
        self.sigma=stage.c[:,29:30,None]*noise_scale
        self.last_seen=None
        self.speed=e.zeros+1.;self.shift=e.zeros
    def sense(self,trip):
        e=self.e;g=self.stage;z=e.zeros
        b=e.base();a=yawof(b)
        wet=g.wet[:,:2];damp=g.damp[:,:2]
        loc=torch.cat((g.pos[:,0:6],g.pos[:,7:9],wet,damp),1).reshape(e.n,6,2)
        loc=loc+torch.randn(loc.shape,device=D,generator=self.rg)*self.sigma
        rel=basis(loc-b[:,None,:2],a)
        # A bounded-range virtual tracker. A person behind the west wall is occluded.
        visible=(rel.norm(dim=2)<2.65)&(loc[:,:,0]>.01)&(rel[:,:,0]>-.72)
        if self.last is None:self.last=loc;self.last_seen=visible
        valid=(visible&self.last_seen).unsqueeze(2)
        vel=basis((loc-self.last)/(.02*self.period),a)*valid
        self.last=loc;self.last_seen=visible
        tracks=torch.cat((rel*.78,vel*.77,visible[:,:,None].float()),2)*visible[:,:,None]
        self.tracks=tracks
        n=trip.nav
        local=local2(n.route[n.i]-b[:,:2],a)
        body=e.a.root_link_lin_vel_b.torch
        cup=e.cup()
        wave=trip.wave
        return torch.cat((tracks.flatten(1),body[:,:2]*2,e.a.projected_gravity_b.torch[:,:2]*7,
               local*1.5,n.u*1.6,self.u,stack(wave.u.norm(dim=1)*70,(wave.level-.04)*60,
               (cup[:,2]-.83)*16,trip.speed*2),wave.w*2.4),1).clamp(-4.,4.)
    def decide(self,trip,train=False):
        o=self.sense(trip)
        self.obs_failure=~torch.isfinite(o).all(1)
        o=torch.where(self.obs_failure[:,None],0.,o)
        if self.mode=='nominal':
            self.target=self.u*0
        elif self.mode=='brake':
            # Independent hand-written baseline. Never used to train or shield PPO.
            tracks=self.tracks[:,:3]
            loc=tracks[:,:,:2]/.78;vel=tracks[:,:,2:4]/.77
            path=loc[:,:,None,:]+vel[:,:,None,:]*torch.linspace(0,1.45,9,device=D)[None,None,:,None]
            alert=((path[:,:,:,0]>.05)&(path[:,:,:,0]<1.08)&(path[:,:,:,1].abs()<.565)&(tracks[:,:,4:]>0)).any((1,2))
            self.target=stack(torch.where(alert,-1.,0.),self.e.zeros)
        else:
            if self.mode=='blind':o[:,:30]=0.
            act,log,base=self.net.decide(o,train)
            self.target=act.tanh()
            return o,act,log,base
    def __call__(self,trip,t,cmd):
        active=(trip.nav.i<14)&(t>=6.4)
        self.u=self.u+.19*(self.target*active[:,None]-self.u)
        # Controls are longitudinal scaling and body-frame lateral velocity, with low-pass motor commands.
        self.speed=(1.+1.30*self.u[:,0]).clamp(-.06,1.12)
        self.shift=.245*self.u[:,1]
        return stack(cmd[:,0]*self.speed,cmd[:,1]+self.shift,cmd[:,2])
class Episodes:
    def __init__(self,bank):
        self.b=bank
        a=bank.a
        y=a[:,:,1];x=a[:,:,0]
        # Physical pre-contact reset bands for west-door encounters, low aisle,
        # sliding chair, wet tiles, and undisturbed locomotion respectively.
        bands=[(y>7.848)&(y<8.08)&(x>3.94)&(x<4.365),(y>3.96)&(y<4.26),
               (y>2.72)&(y<3.09),(y>6.29)&(y<6.7),(y>8.27)&(y<9.92)&(bank.t[:,None]>7.5)]
        self.pool={(split,i):np.argwhere(band&bank.good&mask[None,:]) for split,mask in bank.splits.items() for i,band in enumerate(bands)}
        self.sets={}
        for k in ['train','valid','test','ood']:
            path=Path('../suite')/(k+'.csv')
            self.sets[k]=np.loadtxt(path,delimiter=',',skiprows=1)
        print('POOLS',[len(a) for a in self.pool.values()],flush=True)
    def pick(self,n,split,seed,offset=None):
        rng=np.random.default_rng(seed)
        raw=self.sets[split]
        if offset is None:
            chosen=rng.choice(len(raw),n,replace=False)
        else:chosen=(np.arange(n)+offset)%len(raw)
        cases=raw[chosen].copy()
        f=cases[:,1].astype(int)
        zone=np.where(f==0,rng.integers(0,5,n),np.where(np.isin(f,[6,13]),1,np.where(f==5,2,np.where(f==7,3,0))))
        ids=np.zeros((n,2),int)
        for k in range(5):
            p=self.pool['test' if split=='ood' else split,k]
            mask=zone==k
            ids[mask]=p[rng.integers(0,len(p),mask.sum())]
        frame,episode=ids.T
        start=self.b.t[frame]
        x=self.b.a[frame,episode]
        # Match the independent clock to the nominal pace of the recorded start.
        # This uses only the reference run; a policy slowing down cannot delay a hazard.
        ds=x[:,174]-cases[:,2]
        cases[:,11]-=np.where(np.isin(f,[6,13]),59,32)*ds
        cases[:,20]-=32*ds;cases[:,21]-=32*ds;cases[:,24]-=76*ds
        # Independent onset jitter on a third of the training encounters.
        if split=='train':
            dt=rng.uniform(-2.75,3.5,n)*(rng.random(n)<.35)
            cases[:,[11,20,21,24]]+=dt[:,None]
        return T(x),T(cases),T(start),torch.tensor(zone,device=D),np.c_[chosen,ids]
def close_to_actor(e,positions):
    b=e.base();c=e.cup()
    centers=positions[:,:6].reshape(e.n,3,2)
    # Conservative geometric clearance used only for analysis and dense training feedback.
    base_gap=(centers-b[:,None,:2]).norm(dim=2)-T([.475,.461,.50])
    hand_gap=(centers-c[:,None,:2]).norm(dim=2)-T([.335,.325,.376])
    return torch.minimum(base_gap,hand_gap).min(1).values
def leg_distance(e,stage):
    lt=e.body(e.b.body_names.index('left_ankle_roll_link'))[:,:3]
    rt=e.body(e.b.body_names.index('right_ankle_roll_link'))[:,:3]
    feet=torch.stack([lt,rt],1)
    tiles=torch.stack([stage.wet[:,:2],stage.damp[:,:2]],1)
    wet=((feet[:,:,None,:2]-tiles[:,None,:,:]).abs().amax(3)<.36).any(2)
    grounded=feet[:,:,2]<.047
    return feet,wet&grounded
def progress(trip):
    n=trip.nav
    if not hasattr(n,'cumulative'):
        n.cumulative=torch.cat((n.i[:1]*0,(n.route[1:]-n.route[:-1]).norm(dim=1).cumsum(0)))
    return n.cumulative[n.i]-(n.route[n.i]-trip.e.base()[:,:2]).norm(dim=1)
def crossed(e,z):
    x,y,_=e.base()[:,:3].T
    return ((z==0)&(y<5.48))|((z==1)&(y<2.05)&(x>1.60))|((z==2)&(x>2.96)&(y<1.48))|((z==3)&(y<3.78))|((z==4)&(y<7.54)&(x<3.21))

def means(t):return float(t.float().mean())
class Course:
    def __init__(self,e,args):
        self.e=e;self.args=args
        self.b=Episodes(Bank(args.bank))
        self.balance=rl.Agent.load(args.balance)
        self.period=args.period;self.steps=args.horizon
    def collect(self,net,seed,split,mode='policy',offset=None):
        e=self.e;z=e.zeros;n=e.n
        x,case,t0,zone,idx=self.b.pick(n,split,seed,offset)
        trip=initialize_from_physics(e,x)
        d=Damping(e,self.balance)
        stage=Stage(e,case,t0,self.steps*self.period+2)
        from social import Adaptive
        controller=Adaptive if net.config['obs']>=64 and mode not in ('nominal','brake') else Pilot
        pilot=controller(e,stage,net,mode,seed+705,period=self.period)
        train=split=='train'
        stage.set(0)
        w=trip.wave
        active=z==0;failed=~active
        invalid=failed.clone();postinvalid=failed.clone()
        collisions=failed.clone();fall=failed.clone();dropped=failed.clone();spilled=failed.clone()
        passed=failed.clone()
        first=failed.clone()
        p=initial=progress(trip)
        buff=[];last=pilot.u
        peak=z.clone();impact=z.clone();area=z.clone();rewards=z.clone()
        slip=z.clone();dose=z.clone();clear=z+8.
        duration=z.clone();moved=z.clone()
        acts=torch.zeros_like(pilot.u)
        trace=[];actuation=[]
        feet,wet=leg_distance(e,stage)
        for i in range(self.steps):
            packet=pilot.decide(trip,train)
            prev=active.clone()
            near_min=clear+50.
            r=z.clone()
            inj=z.clone()
            wet_stride=z.clone()
            been=z.clone()
            pk=z.clone()
            for sub in range(self.period):
                j=i*self.period+sub
                stage.set(j)
                if j%9==0:d.choose(trip)
                d.apply(trip)
                trip.step(10.+j*.02,pilot)
                k=readings(e).amax(1)
                if not j:first=(k>1.)
                inj=inj.maximum(k)
                pk=pk.maximum(w.u.norm(dim=1))
                if sub%2==1:
                    near_min=near_min.minimum(close_to_actor(e,stage.pos))
                    at,ww=leg_distance(e,stage)
                    wet_stride+=((at[:,:,:2]-feet[:,:,:2]).norm(dim=2)*wet*ww).sum(1)
                    feet=at;wet=ww
                    been+=wet.any(1)*.04
            peak=peak.maximum(torch.where(prev,pk.nan_to_num(),0.))
            impact=impact.maximum(torch.where(prev,inj.nan_to_num(),0.))
            clear=clear.minimum(torch.where(prev,near_min.nan_to_num(),100.))
            slip+=torch.where(prev,wet_stride.nan_to_num(),0.);dose+=been*prev
            duration+=prev*(self.period*.02)
            hand=grip(e.body(e.pi));cup=e.cup();b=e.base()
            lost=((cup[:,:3]-hand[:,:3]).norm(dim=1)>.047)|(cup[:,2]<.605)
            down=(b[:,2]<.49)|(e.a.projected_gravity_b.torch[:,2]>-.72)
            hit=inj>1.
            spill=w.spill>.001
            go=crossed(e,zone)
            finite=torch.isfinite(torch.cat((b,cup,trip.fluid,stack(inj,wet_stride,near_min,pk)),1)).all(1)&~pilot.obs_failure
            invalid|=prev&~finite
            postinvalid|=~prev&~finite
            collisions|=hit&prev;fall|=down&prev;dropped|=lost&prev;spilled|=spill&prev
            failed|=prev&(down|hit|lost|spill|~finite)
            passed|=prev&go&~failed
            active=~(failed|passed)
            now=progress(trip)
            dp=now-p
            p=now
            moved+=torch.where(prev&finite,dp,0.)
            # Progress, clearance and grip safety; no reference control targets or event labels.
            threshold=(.32-near_min).relu().clamp_max(.48)
            r=3.2*dp.clamp(-.15,.22)-.048-2.4*threshold-.29*been-2.*wet_stride
            r-=.062*(pilot.u-last).square().sum(1)+.061*pilot.u[:,0].square()+.088*pilot.u[:,1].square()
            if pilot.u.shape[1]==3:
                r-=.074*pilot.u[:,2].square()+3.*spill+.049*(pk/.0175).square().clamp_max(5.)
            r-=.032*(pk/.018).square().clamp_max(4.)
            r+=6.*(go&~failed)-9.*hit-6.*((down|lost)&~hit)-3.7*spill
            if i==self.steps-1:r-=3.*active
            # A nonfinite active row terminates as a numerical failure and earns a penalty.
            # After termination rows have no gradient or score; IEEE NaN * 0 is still NaN.
            r=torch.where(prev,torch.where(finite,r,-12.),0.)
            last=pilot.u
            acts+=last*prev[:,None]
            rewards+=r*prev
            if train:buff.append((*packet,r,active.clone()&(i<self.steps-1),prev))
            else:
                trace.append(torch.cat((b,cup,stage.pos,trip.cmd,trip.fluid,pilot.u,
                    stack(inj,near_min,wet_stride,been,prev,passed,down,lost)),1))
        if train:
            batch=gae(buff,z,gamma=.991,lam=.949)
        else:batch=None
        stat=dict(invalid=int(invalid.sum()),postinvalid=int(postinvalid.sum()),success=means(passed),hit=means(collisions),fall=means(fall),drop=means(dropped),spill=means(spilled),
                 timeout=means(active),start_hit=means(first),distance=means(moved),duration=means(duration),
                 reward=means(rewards),wet_slip_mm=means(slip)*1000.,peak_mm=means(peak)*1000.,
                 action=(acts.sum(0)*self.period*.02/duration.sum()).tolist(),active=int(duration.sum()/(self.period*.02)+.5))
        evidence=dict(invalid=invalid,postinvalid=postinvalid,indices=idx,idx=idx[:,0],cases=case,source_time=t0,zone=zone,success=passed,hit=collisions,
                lost=dropped,fall=fall,spill=spilled,timeout=active,initial=first,peak=peak,clear=clear,impact=impact,wet_distance=slip,
                wet_seconds=dose,dist=moved,duration=duration,fill=trip.fill,speed=trip.speed)
        if not train:
            evidence['trace']=torch.stack(trace)
            f=case[:,1].long()
            stat['by_family']=[round(means(passed[f==k]),3) if (f==k).any() else None for k in range(16)]
        trip.sm.stop()
        return batch,stat,evidence
def train_course(e,args):
    rl.seed_all(args.seed)
    sim=Course(e,args)
    net=rl.Agent(47,2,128,.575).to(D)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1.e-5)
    p=rl.start(args.run,args)
    t0=time.time()
    if args.resume:
        ck=torch.load(args.resume,weights_only=True)
        net.load_state_dict(ck['state'])
        opt.load_state_dict(ck['optimizer'])
    def assess(i,split='valid',mode='policy',seed=4455,offset=0):
        if mode=='policy' and split=='valid':rl.checkpoint(p,net,opt,args.seed,i)
        _,out,extra=sim.collect(net,seed,split,mode=mode,offset=offset)
        np.savez(p/f'{split}_{mode}_{i:04d}.npz',**arrays(extra))
        rl.note(p,dict(iter=i,split=split,mode=mode,elapsed=time.time()-t0,**out))
    if args.evaluate:
        net=rl.Agent.load(args.evaluate)
        for split in args.splits.split(','):
            n=len(sim.b.sets[split])
            for offset in range(0,n,args.n):
                for mode in args.modes.split(','):
                    assess(offset,split,mode,args.test_seed+offset,offset)
                if args.single:return
        return
    assess(0)
    for i in range(1,args.steps+1):
        data,out,extra=sim.collect(net,args.seed*51000+i,'train')
        opt.param_groups[0]['lr']=args.lr*(1.-.78*i/args.steps)
        with torch.enable_grad():
            stats=rl.trainstep(net,opt,*data,epochs=args.epochs,batches=7,ent=.0055,kl_target=.016)
        rl.note(p,dict(iter=i,split='train',elapsed=time.time()-t0,**out,**stats))
        if i%4==0:rl.save(p/"recent.pt",net,opt,args.seed,i)
        if i%args.every==0 or i==args.steps:assess(i)
def options():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='react197');p.add_argument('--n',type=int,default=512)
    p.add_argument('--steps',type=int,default=216);p.add_argument('--seed',type=int,default=197)
    p.add_argument('--period',type=int,default=10);p.add_argument('--horizon',type=int,default=79)
    p.add_argument('--bank',default='bank');p.add_argument('--every',type=int,default=12)
    p.add_argument('--lr',type=float,default=.00085);p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--balance',default='../models/balance111/iter0036.pt')
    p.add_argument('--test-seed',type=int,default=234125)
    p.add_argument('--evaluate',default='');p.add_argument('--splits',default='test,ood')
    p.add_argument('--single',action='store_true');p.add_argument('--resume',default='')
    p.add_argument('--modes',default='policy,nominal,blind,brake')
    return p
if __name__=='__main__':
    args=options().parse_args()
    variable(args.n,train_course,args,cls=MeasuredRoom,seed=args.seed)
