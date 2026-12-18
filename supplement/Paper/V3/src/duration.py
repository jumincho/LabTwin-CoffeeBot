"""Long and local PPO curricula in a learned walking model.
All reported end-to-end metrics come from fresh simulations, not this approximate engine.
"""
from wide import step_progress,actor_margin,complete,grid,response
from social import *
from pathlib import Path
import hashlib, argparse
def expand(net,path,sigma):
    # Copy an existing actor exactly, with zero coefficients for the new causal history.
    ck=torch.load(path,map_location='cpu',weights_only=True)
    base=ck['config']['obs']
    assert base in (TRAITS+72,MEMORY)
    new=net.state_dict()
    for k,v in ck['state'].items():
        if v.shape==new[k].shape:new[k].copy_(v)
        else:
            assert k in ('policy.0.weight','value.0.weight') and new[k].size(1)>v.size(1)
            new[k].zero_();new[k][:,:base]=v.to(D)
    net.load_state_dict(new)
    net.logstd.data.fill_(float(np.log(sigma)))
    print('INITIAL',path,hashlib.sha256(Path(path).read_bytes()).hexdigest(),flush=True)
class Route:
    def __init__(self,args):
        self.args=args
        self.bank=Bank()
        self.pool=Episodes(self.bank)
        self.response=response.model('../models/response/motion.pt')
        self.map=Occupancy()
        self.path=T(TRAVEL)
        self.s=torch.cat((T([0.]),(self.path[1:]-self.path[:-1]).norm(dim=1).cumsum(0)))
        self.slots=T([[1.14+.72*(j%2),4.38+.72*(j//2)] for j in range(6)]+[[-2.,1.]])
        raw=self.pool.sets['train']
        assert set(np.unique(raw[:,1]).astype(int))==set(range(10))
        # Class weighting is used by the sampler. It is hidden from the actor and critic.
        self.pool.sets['train']=np.concatenate([raw]+[raw[raw[:,1]==5]]*4+[raw[raw[:,1]==6]]*2+[raw[raw[:,1]==4]]*2)
    def sample(self,n,seed,train,short):
        x,c,t0,zone,ids=self.pool.pick(n,'train' if train else 'valid',seed,None if train else 0)
        gen=torch.Generator(device=D).manual_seed(13*seed+59)
        rand=lambda *args:torch.rand(*args,generator=gen,device=D)
        r=self.bank
        # Between 6.4 s and 8 s in trajectories recorded after the real grasp.
        cut=(r.t[:,None]>=6.4)&(r.t[:,None]<=8.0)
        if not short:
            # Recover timestamps of the sampled states from the bank, independently of the policy.
            y,yt=r.draw(n,'train' if train else 'valid',seed+43,cut)
            swap=(rand(n)<.68) if train else torch.ones(n,device=D,dtype=torch.bool)
            # Undo the bank's speed adjustment for old states and recompute it for these starts.
            dt=x[:,174]-y[:,174]
            change=dt*swap
            c[:,11]+=torch.where(zone==1,59.,32.)*change
            c[:,20]+=32.*change;c[:,21]+=32.*change;c[:,24]+=76.*change
            t0=torch.where(swap,T(r.t[yt[:,0]]),t0)
            x=torch.where(swap[:,None],y,x)
        if train:
            # Delayed starts and variations in the onset, direction and duration.
            # Once sampled the actor clocks have no dependence on actions or body state.
            drift=(rand(n)*2.-1.)
            t=drift*3.8*(rand(n)<.46)
            c[:,11]+=t;c[:,21]+=t;c[:,20]+=t+(rand(n)-.5)*1.75
            c[:,24]+=torch.where(rand(n)<.59,rand(n)*4.5-3.9,rand(n)*3.9-.95)
            c[:,28]+=(rand(n)-.48)*1.26
            c[:,25]*=.88+rand(n)*.43
            c[:,29]=c[:,29]*(.81+rand(n)*1.2)
            # Exercise the doorway with a wider distribution of closure delays and running speeds.
            c[:,23]+=(rand(n)-.43)*1.15
            c[:,10]*=.92+rand(n)*.26
            c[:,8]+=torch.where(zone==1,.18,.38)*(rand(n)-.5)
            c[:,26]*=.90+.21*rand(n)
        return x,c,t0,zone,gen
    @torch.no_grad()
    def rollout(self,net,seed,train=True,short=False,mode='policy'):
        args=self.args
        n=args.n if train else min(1280,args.n)
        steps=args.local_steps if short else args.full_steps
        x,c,t0,zone,gen=self.sample(n,seed,train,short)
        rand=lambda *args:torch.rand(*args,generator=gen,device=D)
        times=torch.arange(2*steps+1,device=D)[:,None]*.1+t0
        actors=grid(c,times);actor=actors[:,:,:6].reshape(steps*2+1,n,3,2)
        points=torch.cat([actor,actors[:,:,7:9].unsqueeze(2)],2)
        tiles=torch.stack((self.slots[c[:,4].long()],self.slots[c[:,5].long()]),1)
        tracker=HistoryTracker(c[:,29],seed+231,self.map)
        path=self.path;last=len(path)-1
        xy=x[:,:2];a=yawof(x[:,:7]);speed=x[:,174]
        vel=x[:,-3:];cup=x[:,118:120];cupr=rot(cup-xy,a)
        u=torch.zeros(n,3,device=D);hist=vel.repeat(1,4)
        j=x[:,138].long()
        z=x[:,0]*0;active=z==0.
        ok=~active;hit=~active;wall=~active;wet=~active
        dis=total=duration=peak=active_steps=z
        # Calibrated body/cup margins with a distribution over body envelopes.
        r=T([.474,.464,.502])[None,:].repeat(n,1)
        if train:r+=T([.065,.062,.072])*(rand(n,3)-.38)
        halfdoor=T([.022,.428])
        alpha=1.-.81**10;avg=1.-.81*alpha/(10*.19)
        gain=1.+(rand(n,3)-.50)*T([.14,.18,.162]) if train else 1.
        noise=torch.randn(steps,n,3,generator=gen,device=D)*T([.024,.026,.089])*(1. if train else .75)
        bias=(rand(n,3)-.5)*T([.022,.02,.065]) if train else 0.
        p=step_progress(xy,j,path[j],self.s)
        buff=[];steering=torch.zeros_like(u)
        dock=z-1.
        for i in range(steps):
            loc=torch.cat([points[2*i],tiles],1)
            o=tracker.observe(xy,a,vel,loc,path[j],path[(j+1).clamp_max(last)],u,cupr,speed,mode)
            act,lp,v=net.decide(o,train)
            enabled=(j<14)
            target=act.tanh()*enabled[:,None]
            prev=u
            av=u+avg*(target-u)
            u=u+alpha*(target-u)
            dist=(path[j]-xy).norm(dim=1)
            j=(j+((dist<torch.where(j<last-2,.27,.167))&(j<last))).long()
            delta=path[j]-xy
            angle=diff(torch.atan2(delta[:,1],delta[:,0])-a)
            vnom=(delta.norm(dim=1)*1.72).minimum(speed)*angle.cos().relu().square()
            nearfinal=rot(path[-1]-xy,a)
            final=stack((1.45*nearfinal[:,0]).clamp(-.13,.235),(1.28*nearfinal[:,1]).clamp(-.16,.16),(2.08*diff(-math.pi/2-a)).clamp(-.72,.72))
            cmd=motion_adapter(av,torch.where((j==last)[:,None],final,stack(vnom,z,(2.05*angle).clamp(-.775,.775))))
            dst=(xy[:,None,:]-tiles).abs().amax(2).amin(1)
            water=((.56-dst)*4.).clamp(0.,1.)
            y=self.response(response.pack(hist,cmd,water[:,None]))
            hist=torch.cat((cmd,hist[:,:9]),1)
            vel=y[:,:3]*gain+noise[i]+bias
            theta=diff(a+vel[:,2]*.2)
            nx=xy+rot(vel[:,:2]*.2,-a)
            cupr=y[:,3:5].clamp(-.49,.49)
            nc=nx+rot(cupr,-theta)
            x2=torch.stack([(xy+nx)*.5,nx]);c2=torch.stack([(cup+nc)*.5,nc])
            gap=actor_margin(x2,c2,r,points[i*2+1:i*2+3],-actors[i*2+1:i*2+3,:,9],halfdoor)
            wd=self.map.margin(nx,nc)
            # Look through the blind hand-off to the terminal approach, penalizing late contact.
            # The future is evaluated by advancing dynamics only. Nothing is shown to the agent early.
            dock=torch.where((j==last)&(dock<0),z+i,dock)
            parked=(dock>=0.)&((i-dock)>=9.)&((path[-1]-nx).norm(dim=1)<.305)
            passed=torch.where(zone==2,parked,complete(nx,zone)) if short else parked
            q=step_progress(nx,j,path[j],self.s)
            dp=(q-p).clamp(-.135,.18);p=q
            hurt=gap<0.
            blocked=wd<-.034
            done=hurt|blocked
            clear=passed&~done
            slosh=(y[:,5]/.018).clamp(0,2.7)
            reg=(u-prev).square().sum(1)
            # No teacher action, route clock or event-conditioned control.
            # Efficiency is a weak preference relative to task completion.
            reward=2.65*dp-.027-1.5*(.19-gap).relu().clamp_max(.34)-1.2*(.065-wd).relu().clamp_max(.18)
            reward=reward-.222*water-.095*reg-.030*u[:,0].square()-.055*u[:,1:].square().sum(1)
            reward=reward-.017*slosh.square()-.205*(slosh-1.07).relu()
            reward=reward-19.*hurt-16.*blocked+12.*clear
            if i==steps-1:reward-=8.*~(done|passed)
            total=total+reward*active
            duration=duration+.2*active
            active_steps=active_steps+(active&enabled)
            dis=dis+dp*active
            peak=torch.maximum(peak,y[:,5]*active)
            steering+=u*active[:,None]*enabled[:,None]
            ok|=active&clear;hit|=active&hurt;wall|=active&blocked
            wet|=active&(water>.72)
            was=active;active=active&~(done|passed)
            if train:
                # Keep terminal approach transitions in the GAE chain. Actions masked out by the
                # docking controller cannot generate an actor gradient.
                buff.append((o,act,lp,v,reward*was,active&(i<steps-1),was&enabled))
            xy=nx;a=theta;cup=nc
        md=dict(model_success=means(ok),hit=means(hit),wall=means(wall),timeout=means(active),duration=means(duration),
           short=bool(short),steering=(steering.sum(0)/active_steps.sum()).tolist(),wet=means(wet),predicted_peak_mm=means(peak)*1000.,
           reward=means(total),active=int(active_steps.sum()),dist=means(dis))
        if train:return gae(buff,z,gamma=.994,lam=.964),md
        f=c[:,1]
        md.update(by_family=[round(means(ok[f==k]),4) for k in range(10)])
        return None,md
def train(args):
    rl.seed_all(args.seed)
    net=rl.Agent(MEMORY,3,192,.561).to(D)
    if args.warm:expand(net,args.warm,args.sigma)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1.e-5)
    dest=rl.start(args.run,args)
    sim=Route(args)
    start=time.time()
    def assess(i):
        rl.checkpoint(dest,net,opt,args.seed,i)
        for mode in ['policy','blind']:
            _,answer=sim.rollout(net,args.valid_seed,train=False,short=False,mode=mode)
            rl.note(dest,dict(iter=i,mode=mode,split='route_valid',elapsed=time.time()-start,**answer))
    at=rl.restart(args.restart,net,opt,args.seed)
    assess(at)
    for i in range(at+1,args.steps+1):
        progress=i/args.steps
        short=np.random.default_rng(args.seed*10+i).uniform()<args.local_mix
        data,out=sim.rollout(net,args.seed*28200+i,short=short)
        opt.param_groups[0]['lr']=args.lr*(1.-.88*progress)
        result=rl.trainstep(net,opt,*data,epochs=4,batches=args.batches,epsilon=.17,ent=.0048,kl_target=.013)
        rl.note(dest,dict(iter=i,split='route_train',elapsed=time.time()-start,**out,**result))
        if not i%10:rl.save(dest/'recent.pt',net,opt,args.seed,i)
        if not i%args.every or i==args.steps:assess(i)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key,d in dict(seed=263,n=2048,steps=4100,local_steps=104,full_steps=258,every=80,run='long263',
            valid_seed=76251,lr=.000345,batches=17,local_mix=.42,sigma=.36,restart='',warm='../models/wide191/iter1520.pt').items():
        p.add_argument('--'+key.replace('_','-'),default=d,type=type(d))
    train(p.parse_args())
