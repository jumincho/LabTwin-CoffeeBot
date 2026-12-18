"""Online PPO for arm/waist stabilization while carrying a physically pinched cup.
Each decision changes motor feedback and wrist orientation, never body pose.
"""
from bank import *
import rl
def local2(v,a):
    x,y=v[:,0],v[:,1]
    return stack(x*a.cos()+y*a.sin(),y*a.cos()-x*a.sin())
def world2(v,a):
    x,y=v[:,0],v[:,1]
    return stack(x*a.cos()-y*a.sin(),y*a.cos()+x*a.sin())
def z4(e):return torch.zeros((e.n,4),device=D)
class Damping:
    def __init__(self,e,agent=None,mode='policy'):
        self.e=e;self.net=agent;self.mode=mode
        self.u=z4(e);self.wanted=self.u.clone()
    def observation(self,trip):
        e=self.e;b=e.base();cup=e.cup();w=trip.wave
        yaw=yawof(b)
        v=e.a.root_link_lin_vel_b.torch
        da=e.a.root_link_ang_vel_b.torch
        r=trip.nav.c.ref-cup[:,:3]
        grav=e.a.projected_gravity_b.torch
        rel=local2(cup[:,:2]-b[:,:2],yaw)
        gap=e.a.joint_pos.torch[:,e.ri[-2:]]
        o=torch.cat((v*1.8,da*.45,grav[:,:2]*9,trip.nav.u*1.6,
              local2(r,yaw)*40.,r[:,2:3]*40.,(rel-T([.36,-.17]))*8.,
              w.u*80.,w.w*2.6,mat(cup[:,3:])[:,2,:2]*20.,
              stack((w.level-.04)*65.,(gap[:,1]-gap[:,0]-.067)*350.),self.u),1)
        return o.clamp(-4.,4.)
    def choose(self,trip,training=False):
        o=self.observation(trip)
        if self.mode=='engineered':
            self.wanted[:]=T([.30,-1.,0.,0.])
            return None
        if self.mode=='no_compensation':
            self.wanted[:]=T([-.75,1.,0.,0.])
            return None
        a,l,v=self.net.decide(o,training)
        self.wanted=a.tanh()
        if self.mode=='ablate':self.wanted[:,0:2]=T([-.75,1.])
        if self.mode=='level':self.wanted[:,2:4]=0.
        return o,a,l,v
    def apply(self,trip):
        self.u=self.u+.23*(self.wanted-self.u)
        trip.sm.gain=(.48+.64*self.u[:,0]).clamp(-.1,1.12)
        trip.sm.torso=(.47+.54*self.u[:,1]).clamp(0.,1.)
        tilt=world2(.034*self.u[:,2:4],trip.nav.c.yaw)
        trip.tilt=stack(tilt[:,0],tilt[:,1],self.e.zeros,(1.-tilt.square().sum(1)).clamp_min(.01).sqrt())
def gae(buffer,values,gamma=.985,lam=.93):
    xs=[torch.stack(item) for item in zip(*buffer)]
    obs,act,lp,v,r,keep,valid=xs
    adv=torch.zeros_like(r)
    g=torch.zeros_like(values)
    for t in reversed(range(len(r))):
        d=r[t]+gamma*keep[t]*values-v[t]
        g=d+gamma*lam*keep[t]*g
        adv[t]=g
        values=v[t]
    return tuple(u.flatten(0,1) for u in [obs,act,lp,v,adv+v,adv,valid])
class Practice:
    def __init__(self,e,bank,period=9,steps=26):
        self.e=e;self.bank=bank;self.period=period;self.steps=steps
    def collect(self,net,seed,split,mode='policy'):
        e=self.e;z=e.zeros;n=e.n
        x,idx=self.bank.moving(n,split,seed)
        trip=initialize_from_physics(e,x)
        wet_tiles(e,z.long()-1,z.long()-1)
        d=Damping(e,net,mode)
        train=split=='train'
        w=trip.wave
        mask=z==0
        initial=e.base()[:,:2]
        buff=[];last=d.u
        peak=z.clone();amax=z.clone();area=z.clone();rewards=z.clone()
        resets=[];means=[]
        for i in range(self.steps):
            packet=d.choose(trip,train)
            before=mask.clone()
            reward=z.clone()
            lost=w.spill.clone()
            for sub in range(self.period):
                t=(i*self.period+sub)*.02
                d.apply(trip)
                trip.step(10.+t)
                wave=w.u.norm(dim=1)
                acc=w.last_accel[:,:2].norm(dim=1)
                tilt=trip.fluid[:,7]
                # Directly optimize freeboard and damp oscillatory motion.
                energy=((wave/.018).square()+.28*(w.w.norm(dim=1)/.5).square()).clamp_max(5.)
                motion=.16*(acc/4.).square().clamp_max(5.)+.12*(tilt/.07).square().clamp_max(5.)
                reward+=(1.-energy-motion-.3*(trip.fluid[:,5]<.009).float())/self.period
                peak=peak.maximum(wave)
                area+=wave
                amax=amax.maximum(acc)
            hand=grip(e.body(e.pi));cup=e.cup()
            pos=e.base()
            held=((cup[:,:3]-hand[:,:3]).norm(dim=1)<.031)&(cup[:,2]>.61)
            good=(pos[:,2]>.49)&held&(trip.fluid[:,7]<.43)
            spill=w.spill-lost
            reward-=.10*(d.u-last).square().sum(-1)+.025*d.u[:,2:].square().sum(-1)
            last=d.u
            reward-=1.15*(spill>.001).float()+.46*spill.clamp_max(6.)+6.*(~good)
            mask&=good&(w.spill<5.)
            rewards+=reward*before
            if train:buff.append((*packet,reward,mask.clone(),before))
            if not train:resets.append(torch.cat((cup,trip.fluid,d.u,pos),1))
            means.append(stack(trip.sm.gain,trip.sm.torso,d.u[:,2],d.u[:,3]))
        if train:
            _,boot=net(d.observation(trip))
            batch=gae(buff,boot,gamma=.962,lam=.935)
        else:batch=None
        control=torch.stack(means).mean((0,1))
        dist=(pos[:,:2]-initial).norm(dim=1)
        stats=dict(success=float((mask&(w.spill<.001)).float().mean()),held=float(held.float().mean()),
                 stood=float((pos[:,2]>.49).float().mean()),reward=float(rewards.mean()),loss_ml=float(w.spill.mean()),
                 peak_mm=float(peak.mean()*1000),wave_mm=float(area.mean()*1000/(self.steps*self.period)),
                 p90_mm=float(torch.quantile(peak,.90)*1e3),distance=float(dist.mean()),mean_action=control.tolist())
        evidence=dict(indices=idx,peak=peak,spill=w.spill,dist=dist,held=held,alive=mask,acc=amax,fill=trip.fill)
        if not train:evidence['trace']=torch.stack(resets)
        trip.sm.stop()
        return batch,stats,evidence
def arrays(d):return {k:v.cpu().numpy() if isinstance(v,torch.Tensor) else v for k,v in d.items()}
def train(e,args):
    rl.seed_all(args.seed)
    bank=Bank(args.bank)
    sim=Practice(e,bank,args.period,args.horizon)
    net=rl.Agent(28,4,96,.58).to(D)
    opt=torch.optim.Adam(net.parameters(),lr=.001,eps=1.e-5)
    p=rl.start(args.run,args)
    t0=time.time()
    def assess(i,split='valid',mode='policy',seed=92852):
        if mode=='policy' and split=='valid':rl.checkpoint(p,net,opt,args.seed,i)
        _,out,extra=sim.collect(net,seed,split,mode=mode)
        np.savez(p/f'{split}_{mode}_{i:04d}.npz',**arrays(extra))
        rl.note(p,dict(iter=i,split=split,mode=mode,elapsed=time.time()-t0,**out))
    if args.evaluate:
        for mode in args.modes.split(','):
            net=rl.Agent.load(args.evaluate)
            assess(0,'test',mode,args.test_seed)
        return
    at=rl.restart(args.restart,net,opt,args.seed)
    assess(at)
    for i in range(at+1,args.steps+1):
        data,out,extra=sim.collect(net,args.seed*51000+i,'train')
        opt.param_groups[0]['lr']=args.lr*(1.-.82*i/args.steps)
        with torch.enable_grad():
            stats=rl.trainstep(net,opt,*data,epochs=5,batches=6,ent=.004,kl_target=.022)
        rl.note(p,dict(iter=i,split='train',elapsed=time.time()-t0,**out,**stats))
        if i%args.every==0 or i==args.steps:assess(i)
def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--restart',default='')
    p.add_argument('--run',default='balance111');p.add_argument('--n',type=int,default=512)
    p.add_argument('--steps',type=int,default=180);p.add_argument('--seed',type=int,default=111)
    p.add_argument('--period',type=int,default=9);p.add_argument('--horizon',type=int,default=26)
    p.add_argument('--bank',default='bank');p.add_argument('--every',type=int,default=12)
    p.add_argument('--lr',type=float,default=.00085)
    p.add_argument('--evaluate',default='');p.add_argument('--test-seed',type=int,default=6211)
    p.add_argument('--modes',default='policy,no_compensation,engineered,ablate,level')
    return p
if __name__=='__main__':
    args=parser().parse_args()
    variable(args.n,train,args,seed=args.seed)
