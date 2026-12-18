"""PPO with trajectory-level CUDA particle rewards and online PhysX/Isaac Lab.
A sampled action is held for period*0.02 s. The solver sees 4 body substeps per
control. Its outputs are used in the training reward only, never in the actor.
"""
from calm import *
from arm_id import attach
import wetgrade
from pathlib import Path
from transfer import room,audit
import hashlib

def particles(pose,fill,steps,period,settings,batch):
    # Compute loss/crest over the exact interval associated with each action.
    # One initial comoving settlement per sampled segment, none between actions.
    n=len(fill)
    y=wetgrade.labels(pose,fill,settings,batch=batch)
    assert y.shape==(4*steps*period,n,7)
    v=y.reshape(steps,period*4,n,7)
    amount=v[:,-1,:,0]
    new=np.diff(amount,axis=0,prepend=np.zeros_like(amount[:1]))
    nominal=fill[None,:]*1.e3/(np.pi*23.5**2)
    crest=v[:,:,:,1].max(1)-nominal
    com=v[:,:,:,5].max(1)
    lip=v[:,:,:,4].max(1)
    return np.stack((amount,new,crest,com,lip),-1)
class PracticeFluid:
    def __init__(self,e,a):
        self.e=e;self.a=a;self.bank=Bank(a.bank)
        self.legacy=rl.Agent.load(a.reference)
    def collect(self,net,split,seed,mode='policy',particle=None):
        e=self.e;a=self.a;n=e.n;z=e.zeros
        train=(split=='train')
        x,idx=self.bank.moving(n,split,seed)
        trip=initialize_from_physics(e,x)
        wet_tiles(e,z.long()-1,z.long()-1)
        controller=stabilizer(e,self.legacy if mode=='legacy' else net,mode='policy' if mode=='legacy' else mode)
        raw=attach(e,trip)
        w=trip.wave
        mask=z==0
        valid=[];rwd=[];packets=[];logs=[];means=[];flags=[]
        start=time.time()
        peak=z.clone();qmin=z+2.
        last=controller.u
        for j in range(a.horizon):
            packet=controller.choose(trip,train)
            valid.append(mask.clone())
            if train:packets.append(packet)
            reward=z.clone();ma=z.clone();cm=z.clone()
            for k in range(a.period):
                controller.apply(trip)
                t=10.+(j*a.period+k)*.02
                trip.step(t)
                crest=w.u.norm(dim=1)
                peak=peak.maximum(crest);ma=ma.maximum(crest)
                cup=e.cup();p=e.base()
                q=e.a.joint_pos.torch[:,e.ri[3]]
                qmin=qmin.minimum(q)
                tilt=trip.fluid[:,7]
                distance=(trip.ref-cup[:,:3]).norm(dim=1)
                motion=.07*(w.last_accel.norm(dim=1)/3.).square().clamp_max(5.)
                liquid=.24*(crest/.006).square().clamp_max(5.)+.082*(w.w.norm(dim=1)/.18).square().clamp_max(5.)
                pose_cost=.065*(tilt/.024).square().clamp_max(4.)
                pose_cost+=.12*((distance-.005).relu()/.015).clamp_max(3.)+.065*((-.10-q).relu()/.1).clamp_max(2.)
                reward+=(.84-motion-liquid-pose_cost)/a.period
                cm+=crest/a.period
            hand=grip(e.body(e.pi))
            held=((cup[:,:3]-hand[:,:3]).norm(dim=1)<.031)&(cup[:,2]>.61)
            good=(p[:,2]>.49)&held&(tilt<.43)
            reward-=.036*(controller.u-last).square().sum(-1)
            reward-=.018*controller.u[:,2:4].square().sum(-1)
            last=controller.u
            reward-=1.5*(w.spill>.001).float()+.46*w.spill.clamp_max(6.)+5.*(~good)
            mask&=good&(w.spill<5.)
            flags.append(mask.clone())
            rwd.append(reward);means.append(cm)
            if not train:logs.append(torch.cat((cup,trip.fluid,controller.u,p,stack(q,ma,cm)),1))
        raw.append(e.cup())
        trip.sm.stop()
        raw=torch.stack(raw).cpu().numpy()
        fill=trip.fill.cpu().numpy()
        # The independent solver observes the executed motor command's consequences.
        # Keep reward-only metrics separate from the actor and terminal score.
        timing=time.time()
        pm=wetgrade.params(*(particle or (0,0.)))
        sol=particles(raw,fill,a.horizon,a.period,pm,a.chunk)
        risk=T(sol)
        amount,new,high,cmx,lip=risk.unbind(-1)
        pcost=.21*((high-3.).relu()/8.).square().clamp_max(8.)+.17*(cmx/1.).square().clamp_max(5.)
        pcost+=.30*(lip>0.)+1.65*(new>0.)+.52*(10.*new).clamp_max(3.)
        r=torch.stack(rwd)-pcost*a.particle_weight
        keep=torch.stack(valid)
        assert torch.isfinite(r).all() and torch.isfinite(keep).all()
        if train:
            _,boot=net(controller.observation(trip))
            buff=[(*packets[j],r[j],flags[j],valid[j]) for j in range(len(packets))]
            batch=gae(buff,boot,gamma=.966,lam=.928)
        else:batch=None
        dist=(p[:,:2]-x[:,:2]).norm(dim=1)
        mean_wave=torch.stack(means).mean(0)
        mean=lambda v:float(v.float().mean())
        stats=dict(success=mean(mask&(w.spill<=.001)),dry_markers=mean(amount[-1]==0),
           joint=mean(mask&(w.spill<=.001)&(amount[-1]==0)),held=mean(held),stood=mean(p[:,2]>.49),
           reward=mean((r*keep).sum(0)),loss_ml=mean(w.spill),loss_markers_ml=mean(amount[-1]),
           crest_pbf_mm=mean(high.amax(0)),pbf_com_mm=mean(cmx),near_limit=mean(qmin<-.2),
           peak_mm=mean(peak*1000.),wave_mm=mean(mean_wave*1000.),
           wave_last_mm=mean(torch.stack(means)[8:]*1000.),distance=mean(dist),
           particle_s=time.time()-timing,physx_s=timing-start,spacing=pm.spacing,tension=pm.sigma)
        extra=dict(indices=idx,peak=peak,spill=w.spill,dist=dist,held=held,alive=mask,fill=fill,solver=sol,
            wave=mean_wave,qmin=qmin,source=hashlib.sha256(raw.tobytes()).hexdigest(),parameters=json.dumps(vars(pm)))
        if not train:extra.update(trace=torch.stack(logs),pose=raw)
        return batch,stats,extra

def train(e,a):
    rl.seed_all(a.seed)
    net=rl.Agent(OBS,ACT,128,.44).to(D)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1.e-5)
    folder=rl.start(a.run,a)
    audit(e,a.field,folder)
    physics=PracticeFluid(e,a)
    start=time.time()
    def assess(i,mode='policy',split='valid',particle=(0,0.)):
        if split=='valid' and mode=='policy':rl.checkpoint(folder,net,opt,a.seed,i)
        _,out,evidence=physics.collect(net,split,a.test_seed if split=='test' else 145182,mode,particle)
        np.savez(folder/f'{split}_{mode}_{i:04d}.npz',**arrays(evidence))
        rl.note(folder,dict(iter=i,split=split,mode=mode,elapsed=time.time()-start,**out))
    if a.evaluate:
        net=rl.Agent.load(a.evaluate)
        for mode in a.modes.split(','):assess(0,mode,a.split,(a.resolution,a.sigma))
        return
    pos=rl.restart(a.restart,net,opt,a.seed)
    assess(pos)
    if not pos:
        for mode in a.initial.split(','):
            if mode:assess(pos,mode)
    rng=np.random.default_rng(a.seed+527)
    sigma=rng.choice([0.,0.,0.,24.,48.],a.steps+1)
    for i in range(pos+1,a.steps+1):
        # A random coefficient is used for the whole batch, never chosen by performance.
        data,out,trace=physics.collect(net,'train',a.seed*85801+i,particle=(a.resolution,float(sigma[i])))
        opt.param_groups[0]['lr']=a.lr*(1.-.78*i/a.steps)
        with torch.enable_grad():
            stats=rl.trainstep(net,opt,*data,epochs=5,batches=5,ent=.0017,kl_target=.019)
        np.savez(folder/f'train_{i:04d}.npz',**arrays(trace))
        rl.note(folder,dict(iter=i,split='train',elapsed=time.time()-start,**out,**stats))
        if i%a.every==0 or i==a.steps:assess(i)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(run='steady813',field='ultra',n=128,horizon=26,period=9,seed=813,steps=126,every=9,
        chunk=64,lr=.00057,particle_weight=1.,split='test',resolution=0,sigma=0.,bank='bank',
        test_seed=43178,initial='fixed,legacy',evaluate='',modes='policy,zero,fixed,short,legacy',restart='',
        reference='../models/balance111/iter0180.pt').items():p.add_argument('--'+k.replace('_','-'),type=type(d),default=d)
    a=p.parse_args()
    variable(a.n,train,a,cls=room(a.field),seed=a.seed)
