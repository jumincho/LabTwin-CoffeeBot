"""Policy pre-training in the measured kinematics model. No scores below are Isaac performance."""
from social import *
import response
from scenes import grid
from types import SimpleNamespace
from pathlib import Path
import hashlib
def step_progress(x,j,target,path_lengths):
    return path_lengths[j]-(target-x).norm(dim=1)
def complete(xy,z):
    x,y=xy.unbind(1)
    return ((z==0)&(y<5.48))|((z==1)&(y<2.05)&(x>1.60))|((z==2)&(x>2.96)&(y<1.48))|((z==3)&(y<3.78))|((z==4)&(y<7.54)&(x<3.21))
def actor_margin(x,c,r,actor,door,mid):
    # Two substeps per decision catch most fast crossings.
    # Robot yaw faces a capsule footprint. The gripper and carried cup also need clearance.
    pc=actor[:,:,:3,:]
    gap0=(pc-x[:,:,None,:]).square().sum(-1).clamp_min(1e-9).sqrt()-r
    gap1=(pc-c[:,:,None,:]).square().sum(-1).clamp_min(1e-9).sqrt()-(r-.121)
    arm=c*.57+x*.43
    gap2=(pc-arm[:,:,None,:]).square().sum(-1).clamp_min(1e-9).sqrt()-(r-.117)
    cross=torch.minimum(gap0,torch.minimum(gap1,gap2)).amin((0,2))
    def rect(pt,margin):
        local=rot(pt-actor[:,:,3],door)
        return (local.abs()-mid).relu().square().sum(2).clamp_min(1e-9).sqrt()-margin
    return torch.minimum(cross,torch.minimum(rect(x,.229),rect(c,.088)).amin(0))
class Rehearsal:
    def __init__(self,args):
        self.args=args
        self.pool=Episodes(Bank())
        if args.focus:
            # Training rows only. Oversample the confined walking bands without exposing their type to the policy.
            raw=self.pool.sets['train']
            self.pool.sets['train']=np.concatenate([raw,*( [raw[raw[:,1]==6]]*6+[raw[raw[:,1]==5]]*4 )])
        self.response=response.model('../models/response/motion.pt')
        self.map=Occupancy()
        self.route=T(TRAVEL)
        self.routeLength=torch.cat([T([0.]),(self.route[1:]-self.route[:-1]).norm(dim=1).cumsum(0)])
        self.slots=T([[1.14+.72*(j%2),4.38+.72*(j//2)] for j in range(6)]+[[-2.,1.]])
    @torch.no_grad()
    def run(self,net,seed,train=True,mode='policy',progress=0.):
        args=self.args
        n=args.n if train else min(1280,args.n)
        steps=args.horizon
        x,c,t0,zone,ids=self.pool.pick(n,'train' if train else 'valid',seed,None if train else 0)
        gen=torch.Generator(device=D).manual_seed(seed*7+11)
        rand=lambda *a:torch.rand(*a,generator=gen,device=D)
        route=self.route
        if train:
            # Spread the kinematic clocks independently of the policy. No retiming during a rollout.
            dt=(rand(n)-.40)*(1.1+3.9*min(progress*3.25,1.))*(rand(n)<.39)
            if args.focus:
                # Sample both open and already-moving arrivals, plus long stationary occupancy before crossing.
                mix=rand(n);near=(zone==1)|(zone==2)
                dt=torch.where(near&(mix<.40),-.20-rand(n)*3.75,dt)
                dt=torch.where(near&(mix>.83),.3+rand(n)*2.25,dt)
            c[:,[11,20,21,24]]+=dt[:,None]
            c[:,29]=c[:,29]*(.8+rand(n)*.81)
        times=torch.arange(steps*2+1,device=D)[:,None]*.1+t0
        actors=grid(c,times)
        wet=self.slots[c[:,4].long()];damp=self.slots[c[:,5].long()]
        tiles=torch.stack((wet,damp),1)
        track=RangeTracker(c[:,29],seed+231,self.map)
        xy=x[:,:2];a=yawof(x[:,:7]);speed=x[:,174]
        vel=x[:,-3:]
        cup=x[:,118:120];cupr=rot(cup-xy,a)
        u=torch.zeros(n,3,device=D)
        j=x[:,138].long()
        active=torch.ones(n,dtype=torch.bool,device=D)
        ok,hit,wall,wetTouched=[~active for _ in range(4)]
        dis=total=steps_used=speed*0
        # FIR command history, initialized to the last recorded walking command.
        hist=vel.repeat(1,4)
        radii=T([.475,.461,.489]) if not args.focus else T([.464,.458,.545])
        mid=T([.022,.428])
        alpha=1.-.81**10;avg=1.-.81*alpha/(10*.19)
        gain=1.+(rand(n,3)-.5)*T([.138,.165,.145]) if train else 1.
        noise=torch.randn(steps,n,3,generator=gen,device=D)*T([.023,.023,.093])*(1. if train else .75)
        bias=(rand(n,3)-.5)*T([.021,.019,.072]) if train else 0.
        buff=[];mean_steer=torch.zeros_like(u)
        actor=actors[:,:,:6].reshape(steps*2+1,n,3,2)
        points=torch.cat([actor,actors[:,:,7:9].unsqueeze(2)],2)
        jlast=len(route)-1
        p=step_progress(xy,j,route[j],self.routeLength)
        for i in range(steps):
            loc=torch.cat([points[2*i],tiles],1)
            layout=track.observe(xy,a,vel,loc,route[j],route[(j+1).clamp_max(jlast)],u,cupr,speed,mode)
            act,log,val=net.decide(layout,train)
            target=act.tanh()*(j<14)[:,None]
            prev_u=u;av=u+avg*(target-u);u=u+alpha*(target-u)
            # Integrate the low-level navigation law at start and midpoint for changes of waypoint.
            delta=route[j]-xy;dist=delta.norm(dim=1)
            j=(j+((dist<torch.where(j<jlast-2,.27,.167))&(j<jlast))).long()
            r=route[j]-xy
            angle=diff(torch.atan2(r[:,1],r[:,0])-a)
            cmd=motion_adapter(av,stack((r.norm(dim=1)*1.72).minimum(speed)*angle.cos().relu().square(),a*0.,(2.05*angle).clamp(-.775,.775)))
            dst=(xy[:,None,:]-tiles).abs().amax(2).amin(1)
            water=((.56-dst)*4.).clamp(0.,1.)
            y=self.response(response.pack(hist,cmd,water[:,None]))
            hist=torch.cat((cmd,hist[:,:9]),1)
            vel=y[:,:3]*gain+noise[i]+bias
            turn=vel[:,2]*.2
            nx=xy+rot(vel[:,:2]*.2,-a);theta=diff(a+turn)
            cupr=y[:,3:5].clamp(-.49,.49)
            nc=nx+rot(cupr,-theta)
            x2=torch.stack([(xy+nx)*.5,nx])
            c2=torch.stack([(cup+nc)*.5,nc])
            gap=actor_margin(x2,c2,radii,points[i*2+1:i*2+3],-actors[i*2+1:i*2+3,:,9],mid)
            wallDist=self.map.margin(nx,nc)
            passed=complete(nx,zone)
            q=step_progress(nx,j,route[j],self.routeLength)
            dp=(q-p).clamp(-.13,.18);p=q
            hurt=gap<0;blocked=wallDist<-.035
            done=hurt|blocked
            cleared=passed&~done
            reward=3.2*dp-.038-1.67*(.208-gap).relu().clamp_max(.35)
            reward-=1.15*(.078-wallDist).relu().clamp_max(.18)
            reward-=water*.227+.083*(u-prev_u).square().sum(1)+.048*u[:,0].square()+.056*u[:,1:].square().sum(1)
            reward-=.07*(y[:,5]/.017).square().clamp_max(6.)+.18*((y[:,5]-.019).relu()/.008).clamp_max(3.)
            if args.focus:
                reward=reward+.022-.107*((.13-gap).relu()/.19).clamp_max(1.)
                reward=reward-.027*(vel[:,0]-.40).relu().square()/.04
                reward-=.18*((y[:,5]-.0172).relu()/.007).clamp_max(3.)
            reward=reward-16.*hurt-12.*blocked+10.*cleared
            if i==steps-1:reward-=5.*~(done|passed)
            total=total+reward*active
            steps_used=steps_used+active
            dis=dis+dp*active
            mean_steer+=u*active[:,None]
            ok|=active&cleared;hit|=active&hurt;wall|=active&blocked
            wetTouched|=active&(water>.72)
            prev=active
            active=active&~(done|passed)
            if train:buff.append((layout,act,log,val,reward*prev,active&(i<steps-1),prev))
            xy=nx;a=theta;cup=nc
        md=dict(model_success=means(ok),hit=means(hit),wall=means(wall),timeout=means(active),duration=means(steps_used)*.2,steering=(mean_steer.sum(0)/steps_used.sum()).tolist(),wet=means(wetTouched),reward=means(total),active=int(steps_used.sum()),dist=means(dis))
        if train:return gae(buff,speed*0.,gamma=.993,lam=.955),md
        f=c[:,1]
        md.update(by_family=[round(means(ok[f==k]),4) for k in range(10)])
        return None,md
def train(args):
    rl.seed_all(args.seed)
    net=rl.Agent(TRAITS+72,3,192,.561).to(D)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1.e-5)
    if args.warm:
        cp=torch.load(args.warm,map_location='cpu',weights_only=True)
        net.load_state_dict(cp['state'])
        with torch.no_grad():net.logstd.fill_(float(np.log(args.sigma)))
    dest=rl.start(args.run,args)
    sim=Rehearsal(args)
    t=time.time()
    def assess(it):
        rl.checkpoint(dest,net,opt,args.seed,it)
        for mode in ['policy','blind']:
            _,m=sim.run(net,args.valid_seed,False,mode)
            rl.note(dest,dict(iter=it,mode=mode,split='model_valid',elapsed=time.time()-t,**m))
    assess(0)
    for i in range(1,args.steps+1):
        data,m=sim.run(net,args.seed*12000+i,progress=i/args.steps)
        opt.param_groups[0]['lr']=args.lr*(1.-.903*i/args.steps)
        r=rl.trainstep(net,opt,*data,epochs=4,batches=12,ent=.0051,kl_target=.019)
        rl.note(dest,dict(iter=i,split='model_train',elapsed=time.time()-t,**m,**r))
        if i%args.every==0 or i==args.steps:assess(i)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k,q in dict(seed=191,n=2560,steps=3700,horizon=86,every=80,run='wide191',valid_seed=4103,lr=.00094).items():p.add_argument('--'+k,type=type(q),default=q)
    p.add_argument('--focus',action='store_true')
    p.add_argument('--sigma',type=float,default=.49)
    p.add_argument('--warm',default='')
    train(p.parse_args())
