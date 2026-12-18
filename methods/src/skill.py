"""Short-horizon contact policy. Each PPO action specifies one complete contact primitive.
No force attaches the object. Reward and success use the measured pose and switch stroke.
"""
from kitchen import *
from nav import mix,ease
import rl,argparse
SPOTS=[TRAY,SOURCE,NEW]+[(x-.016,10.970,z+.002) for x,z in KEYS]+[(4.985,11.010,1.143)]
READY=[(5.001,10.937,.848),(SOURCE[0],SOURCE[1],.875),(NEW[0],NEW[1],.875)]+[(x-.016,10.929,z+.002) for x,z in KEYS]+[(4.985,10.954,1.143)]
def features(k,base,nominal,measured):
    """Estimated target errors, measured base pose and task-space command class.
    No seed, family, target action or simulator time as input."""
    bias=measured-nominal
    yaw=yawof(base)-math.pi/2
    return stack((k<3).float(),((k>=3)&(k<7)).float(),(k==7).float(),
        (nominal[:,0]-5.00)*4.,(nominal[:,1]-11.)*8.,(nominal[:,2]-.9)*4.,
        (base[:,0]-4.842)*23.,(base[:,1]-10.586)*23.,yaw*8.,
        bias[:,0]*65.,bias[:,1]*65.,bias[:,2]*65.).clamp(-3,3)
def decode(k,action):
    a=action.tanh()
    z=k*0.
    # At zero output the pad pair touches the nominal width and a tip just meets the button.
    # The policy must choose pressure, contact depth, and centre alignment.
    cup=stack(a[:,0]*.018,a[:,1]*.020,.0025+a[:,2]*.008,.034-.0058*a[:,3])
    tip=stack(a[:,0]*.015,torch.where(k==7,.061*a[:,3],.015*a[:,3]),a[:,2]*.015,z+.010)
    return torch.where((k<3)[:,None],cup,tip)
def collect(e,agent,seed,sample=True,scale=1.,debug=False):
    rg=torch.Generator(device=D).manual_seed(seed)
    n=e.n;z=e.zeros
    r=torch.rand((n,16),generator=rg,device=D)*2-1.
    k=torch.randint(0,8,(n,),generator=rg,device=D)
    iscup=k<3;tray=k==0;lid=k==7
    from appliance import targets
    spots,ready=targets(e,SPOTS,READY)
    home=T(ready)[k];nom=T(spots)[k]
    start=stack(4.842+.011*r[:,0],10.573+.010*r[:,1],.727+.0005*r[:,2])
    yaw=z+math.pi/2+.03*r[:,3]
    offset=stack(.012*r[:,4],.010*r[:,5],z)*scale
    target=nom+offset
    cup0=torch.where(iscup[:,None],target,T(TRAY))
    state=[cup0,torch.where((k==1)[:,None],T(NEW),T(SOURCE)),T(USED)]
    g0=torch.where(iscup,z+OPEN,z+.010)
    q=ik(torch.cat((start,heading(yaw)),1),goal(e,home,g0))
    qp=e.begin(base=start,yaw=yaw,arm=q,cups=state)
    legs(e,1400,64)
    for j in range(20):
        qp[:,e.ri]=ik(e.body(e.ti),goal(e,home,g0))
        e.tick(qp)
    measured=torch.where(iscup[:,None],e.cup()[:,:3],nom)+.0012*r[:,6:9]
    obs=features(k,e.base(),nom,measured)
    act,lp,v=agent.decide(obs,sample)
    a=decode(k,act)
    # Contact positions are decided before motion. There is no re-centring in response to failure.
    aim=nom+a[:,:3]
    peak=z.clone();other=z.clone();stay=z.clone();bottom=z.clone()
    mid=stack(z+5.001,z+11.055,z+.860)
    end=torch.where(tray[:,None],T([5.001,10.960,.86]),stack(nom[:,0],nom[:,1],z+.874))
    co=k.clamp(3,7)-3
    qhot=torch.nn.functional.one_hot(co,5).float()
    for j in range(130):
        pos=mix(home,aim,ease(z+j/36.))
        gap=mix(g0,a[:,3],ease(z+(j-43)/17.))
        above=aim.clone();above[:,2]+=.016
        pickup=mix(mix(pos,above,ease(z+(j-68)/18.)),end,ease(z+(j-87)/38.))
        press=mix(pos,home,ease(z+(j-54)/33.))
        pos=torch.where(iscup[:,None],pickup,press)
        q=ik(e.body(e.ti),goal(e,pos,gap))
        qp[:,e.ri]=q
        e.tick(qp)
        if j==42:
            before=e.cup()[:,:3]
            where=grip(e.body(e.pi))[:,:3]
        if j==65:
            after=e.cup()[:,:3]
            jaw=e.a.joint_pos.torch[:,e.ri[-2:]].clone()
        if 22<=j<=86 and j%2==0:
            keys=keyread(e)
            vv=(keys*qhot).sum(1)
            wrong=(keys*(1-qhot)).max(1).values
            peak=peak.maximum(vv);other=other.maximum(wrong)
            stay+=((vv>torch.where(lid,.028,.006))).float()
            bottom+=((vv>torch.where(lid,.051,.01275))).float()
    c=e.cup();hand=grip(e.body(e.pi))
    roll=c[:,3:5].norm(dim=1)
    delta=(c[:,:3]-hand[:,:3]).norm(dim=1)
    move=(c[:,:3]-end).norm(dim=1)
    cent=(where[:,:2]-before[:,:2]).norm(dim=1)
    side=(after[:,:2]-cup0[:,:2]).norm(dim=1)
    elev=c[:,2]-cup0[:,2]
    grasp=(delta<.016)&(move<.017)&(roll<.085)&(elev>torch.where(tray,.008,.065))&(side<.015)
    effort=(jaw[:,1]-jaw[:,0])*.5-a[:,3]
    gscore=(1.4*torch.exp(-move*65)+.65*torch.exp(-delta*90)+.31*torch.exp(-cent*90)+
            .18*torch.exp(-side*110)+.34*torch.exp(-((effort-.0035)/.0018)**2)+.75*grasp-.45*(roll>.10))
    goodkey=(stay>=3)&(other<.004)&(keyread(e).amax(1)<.0025)
    goaldepth=torch.where(lid,.043,.010)
    serr=(peak-goaldepth).abs()/goaldepth
    pscore=1.2*goodkey+1.33*torch.exp(-serr*2.4)+.3*(stay/9).clamp_max(1)-.6*(other>.004)-.13*bottom.clamp_max(4)
    stable=(e.base()[:,2]>.64)&((e.base()[:,:2]-start[:,:2]).norm(dim=1)<.065)
    success=torch.where(iscup,grasp,goodkey)&stable
    rew=torch.where(iscup,gscore,pscore)-.015*a.norm(dim=1)-.6*(~stable)
    def percent(m):return float(success[m].float().mean())
    out=dict(total=float(success.float().mean()),grasp=percent(iscup),buttons=percent((~iscup)&(~lid)),lid=percent(lid),
             success_by_kind=[percent(k==j) for j in range(8)],mean_reward=float(rew.mean()),peak_mm=float(peak[(~iscup)&(~lid)].mean()*1000),
             aperture_mm=float(a[iscup,3].mean()*2000),bias_mm=float(cent[iscup].mean()*1e3))
    evidence=dict(obs=obs,actions=act,control=a,kind=k,success=success,peak=peak,other=other,
                  duration=stay,delta=delta,err=move,center=cent,side=side,elev=elev,world=c,hand=hand,stable=stable)
    return (obs,act,lp,v,rew,rew-v),out,evidence
def run(e,args):
    rl.seed_all(args.seed)
    p=rl.start(args.run,args)
    net=rl.Agent(12,4,64,.62).to(D)
    opt=torch.optim.Adam(net.parameters(),lr=.0023,eps=1.e-5)
    t0=time.time()
    def evaluate(i):
        rl.checkpoint(p,net,opt,args.seed,i)
        _,out,extra=collect(e,net,730001,False)
        np.savez(p/f'valid{i:04d}.npz',**{k:v.cpu().numpy() for k,v in extra.items()})
        rl.note(p,dict(iter=i,split='validation',elapsed=time.time()-t0,**out))
    at=rl.restart(args.restart,net,opt,args.seed)
    evaluate(at)
    for i in range(at+1,args.steps+1):
        scale=min(1.,.42+.58*i/(args.steps*.35))
        data,out,extra=collect(e,net,args.seed*53000+i,True,scale)
        opt.param_groups[0]['lr']=.0021*(1-.77*i/args.steps)
        with torch.enable_grad():
            stats=rl.trainstep(net,opt,*data,epochs=6,batches=4,ent=.002)
        rl.note(p,dict(iter=i,split='train',elapsed=time.time()-t0,scale=scale,**out,**stats))
        if i%args.every==0 or i==args.steps:evaluate(i)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--restart',default='')
    p.add_argument('--run',default='reach44');p.add_argument('--n',type=int,default=512)
    p.add_argument('--steps',type=int,default=150);p.add_argument('--seed',type=int,default=44)
    p.add_argument('--every',type=int,default=10)
    args=p.parse_args()
    launch(args.n,run,args,seed=args.seed)
