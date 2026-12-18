"""Online G1 + PhysX PPO. Fixed-duration batches with terminal masks."""
from live import Wet,DeliveryCfg,Env,actor,launch_simulation
import torch, numpy as np, argparse,time,json
from pathlib import Path
from cases import families
from torch import nn
D='cuda'
def T(x):return torch.as_tensor(x,dtype=torch.float,device=D)
def clip(x):return x.clamp(0.,1.)
def stack(*x):return torch.stack(x,1)
def events(a,t):
    kind,x0,y0,yaw,c,y,t0,s,h,dx,dy,lag,s2,fill,noise,swing=a.T
    u=(t-t0).relu();door=(kind==5)|(kind==8)|(kind==11)
    chair=(kind==4)|(kind==8)
    second=(kind==7)|(kind==9)|(kind==10)
    reverse=kind==2
    hold=((kind==3)|(kind==6)|(kind==10))
    path=u*s
    reach=c-.38
    path=torch.where(hold,path-(path-reach).relu().minimum(h*s),path)
    path=torch.where((kind==6)|(kind==10),reach-(reach-path).abs(),path)
    x=torch.where(reverse,3.28-path,.38+path).clamp(.32,3.45)
    x=torch.where(door,(-.6+(u-.18).relu()*(s+1)).clamp(max=3.35),x)
    yy=torch.where(door,6.69+dy*.8,y+dy*(x-c))
    x=torch.where((kind==0)|(kind==4),-3.,x)
    v=(u-lag).relu()*s2
    xx=torch.where(kind==7,.36+v,3.32-v).clamp(.32,3.45)
    xx=torch.where(second,xx,-3.)
    ch=clip((u-(kind==8)*lag)*s*1.3)-clip((u-(kind==8)*lag-1/(s*1.3)-h)*s*1.15)
    xx=torch.where(chair,2.78+dx-ch*1.14,xx)
    y2=y-.42+dy
    theta=door*1.52*(clip(u/swing)-clip((u-h-1.45)/.92))
    return stack(x,yy,xx,y2,.068+.428*theta.sin(),6.267+.428*theta.cos(),theta)
class Model(nn.Module):
    def __init__(self,n):
        super().__init__()
        def net(k):return nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh(),nn.Linear(96,k))
        self.pi=net(2);self.v=net(1)
        nn.init.orthogonal_(self.pi[-1].weight,.03);nn.init.zeros_(self.pi[-1].bias)
        self.std=nn.Parameter(torch.tensor([-.24,-.45]))
    def forward(self,o):
        return torch.distributions.Normal(self.pi(o),self.std.clamp(-1.65,.1).exp()),self.v(o).squeeze(1)
class Trial:
    def __init__(self,e):
        self.e=e; self.g=actor().requires_grad_(False);self.b=b=e.b
        self.ri=[b.joint_names.index('right_'+j+'_joint') for j in 'shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_roll zero one two three four five six'.split()]
        self.pi=b.body_names.index('right_palm_link')
        self.weights=json.load(open('../g1/hand_policy.json'))['records'][-1]['weights']
        self.size=T([.308,.295])
        self.n=e.num_envs;self.off=e.scene.env_origins
        e.ri=self.ri
        e.rq=T([-.623,-.576,.272,.02,.477,0.,-.5,-1.47,.83,1.27,.83,1.27]).expand(self.n,-1)
    def put(self,l):
        z=self.zero
        for k,name,h in [(0,'person',.85),(2,'seat',.665),(4,'door',1.018)]:
            a=-.5*l[:,6] if k==4 else z
            pose=stack(l[:,k],l[:,k+1],z+h,z,z,a.sin(),a.cos())
            pose[:,:3]+=self.off
            self.e.scene[name].write_root_pose_to_sim_index(root_pose=pose)
    def root(self):
        b=self.b.data
        p=b.root_link_pose_w.torch
        yaw=torch.atan2(2*(p[:,6]*p[:,5]+p[:,3]*p[:,4]),1-2*(p[:,4]**2+p[:,5]**2))
        return p[:,:3]-self.off, yaw+np.pi/2
    def palm(self):
        p=self.b.data.body_link_pose_w.torch[:,self.pi]
        return p[:,:2]-self.off[:,:2]
    @torch.no_grad()
    def collect(self,a,model=None,mode='ppo',seed=0,trace=False):
        e=self.e;b=self.b;n=self.n
        z=self.zero=a[:,0]*0
        rg=torch.Generator(device=D).manual_seed(seed)
        noise=torch.randn((56,n,6),generator=rg,device=D)*a[:,14:15]
        timegrid=torch.arange(551,device=D)[:,None]*.02
        locations=events(a.repeat(551,1),timegrid.expand(-1,n).reshape(-1)).reshape(551,n,7)
        e.reset();e.actions.zero_();e.command.zero_()
        yaw=(a[:,3]-np.pi/2)/2
        p=stack(a[:,1],a[:,2],z+.736,z,z,yaw.sin(),yaw.cos())
        p[:,:3]+=self.off
        b.write_root_pose_to_sim_index(root_pose=p)
        q=e.default.clone();q[:,self.ri]=e.rq
        b.write_joint_position_to_sim_index(position=q)
        self.put(locations[0]);e.sim.forward()
        obs=e._get_observations()
        buf=[];alive=z==0;fall=z.bool();hit=fall.clone();win=fall.clone()
        tot=z.clone();clear=z+9;peak=z.clone();lost=z.clone();duration=z+11
        vel=stack(z,z);prev=vel.clone();rate=vel.clone();eta=vel.clone()
        cup=self.palm().clone();ref=cup.clone();rv=vel.clone();acc=vel.clone();offset=z.clone();u=vel.clone();last=locations[0,:,:6]+noise[0]
        rec=[];joints=[];tracks=[];start=self.root()[0][:,1].clone()
        for j in range(55):
            xyz,err=self.root();x,y,h=xyz.T
            pos=locations[10*j,:,:6]+noise[j]
            rel=pos-xyz[:,:2].repeat(1,3)
            dv=(pos-last)*5;last=pos
            # Observation is noisy object tracks, base state, wave, cup fill and relative wet patch.
            bo=b.data.root_link_lin_vel_b.torch
            o=torch.cat((stack(x-1.61,(y-4.03)/3,err.sin(),err.cos(),bo[:,0],bo[:,1],h-.65,1.195-x,4.6-y,(a[:,13]-.05)*100),u,eta*100,rate*5,rel,dv,locations[j*10,:,6:7]),1).clamp(-4,4)
            if model is None:return o.shape[1]
            if mode=='masked':
                o[:,16:]=0.
            dist,v=model(o)
            action=dist.sample() if mode=='train' else dist.mean
            request=stack(.34+.35*action[:,0].tanh(),.255*action[:,1].tanh())
            if mode in ('constant','rule'):
                request=stack(z+.47,((1.63-x)*.9).clamp(-.20,.20))
                if mode=='rule':
                    sweep=rel.reshape(n,3,1,2)+dv.reshape(n,3,1,2)*torch.linspace(0,1.35,8,device=D)[None,None,:,None]
                    hazard=((sweep[...,0].abs()<.69)&(sweep[...,1]<.12)&(sweep[...,1]>-1.19)).any((1,2))
                    request[hazard]=0.
            if trace:rec.append(torch.cat((xyz,locations[10*j],u,eta,alive[:,None]),1).cpu().numpy())
            prev=u.clone();pay=z.clone();valid=alive.clone();ystart=y.clone()
            for sub in range(10):
                k=10*j+sub;l=locations[k];self.put(l)
                xyz,err=self.root()
                u=u+.17*(request-u)
                cmd=stack(u[:,0],u[:,1],(-1.7*err.sin()).clamp(-.58,.58))
                obs['policy'][:,9:12]=cmd
                obs['policy'][:,[i+m for i in self.ri for m in (12,49,86)]]=0.
                obs,_,done,_,_=e.step(self.g(obs['policy']))
                if trace and seed==90173 and mode in ('constant','rule','initial','ppo') and k%2==0:
                    frame=b.data.body_link_pose_w.torch[:32].clone()
                    frame[:,:,:3]-=self.off[:32,None]
                    joints.append(frame)
                    tracks.append(torch.cat((l[:32],alive[:32,None],cup[:32],eta[:32],lost[:32,None]),1))
                xyz,err=self.root();x,y,h=xyz.T
                d1=(l[:,:2]-xyz[:,:2]).norm(dim=1)-.54
                d2=(l[:,2:4]-xyz[:,:2]).abs()-self.size
                d2=d2.relu().norm(dim=1)-.27
                r=l[:,6];dx=x-l[:,4];dy=y-l[:,5]
                d3=((dx*r.cos()-dy*r.sin()).square()+((dx*r.sin()+dy*r.cos()).abs()-.428).relu().square()).sqrt()-.29
                gap=d1.minimum(d2).minimum(d3)
                clear=torch.where(alive,gap.minimum(clear),clear)
                # compliant horizontal holder driven by simulated palm, analytic first slosh mode
                target=self.palm()
                demand=104*(target-ref)-15*rv
                rv=rv+.02*demand*(1.2/demand.norm(dim=1,keepdim=True).clamp_min(1.2))
                ref=ref+.02*rv
                w=self.weights
                acc=acc*.6+1.44*torch.tanh(w[0]*(ref-cup)/.035+w[1]*(rv-vel)/.22+w[2]*eta/.004+w[3]*rate/.08+w[4]*acc/2)
                offset=torch.where(alive,offset.maximum((cup-target).norm(dim=1)),offset)
                vel=vel+.02*acc;cup=cup+.02*vel
                rate=(rate+.02*579*(-acc*.031/9.81-eta))/1.173
                eta=eta+.02*rate
                amp=eta.norm(dim=1)

                peak=torch.where(alive,amp.maximum(peak),peak)
                overflow=(a[:,13]-lost/.003019+amp-.059).relu()
                lost+=alive*.02*.0926*overflow.pow(1.5)
                f=done|(h<.48)|(b.data.projected_gravity_b.torch[:,2]>-.68)
                c=gap<0
                success=(y<4.03)&((x-1.54).abs()<.37)
                pay+=alive*(-.009-.028*(.24-gap).relu()/.24-.009*(amp/.007).square()-.08*(overflow*1000).clamp_max(3.)-.02*((cup-target).norm(dim=1)-.16).relu()*10-.016*(x-1.64).abs()-12*c.float()-13*f.float()+9*(success&~c&~f))
                fall|=alive&f;hit|=alive&c;win|=alive&success&~c&~f
                end=alive&(f|c|success)
                duration[end]=(k+1)*.02
                alive=alive&~end
            pay+=valid*(5*(ystart-y).clamp(-.20,.20)-.25*(request-prev).square().sum(1))
            tot+=pay
            buf.append((o,action,dist.log_prob(action).sum(1),v,pay,valid,alive))
        if joints:
            self.audit=dict(link=torch.stack(joints).cpu().numpy(),events=torch.stack(tracks).cpu().numpy(),names=np.array(b.body_names))
        metrics=stack(a[:,0],win,hit,fall,alive,peak*1000,lost*1e6,clear,duration,tot,offset)
        return [torch.stack(t) for t in zip(*buf)],metrics.cpu().numpy(),np.asarray(rec)
def update(m,opt,buf):
    o,a,lp,v,r,valid,alive=buf
    adv=torch.zeros_like(v);gae=0
    for i in reversed(range(len(v))):
        nv=v[i+1] if i+1<len(v) else 0.
        gae=r[i]+.985*alive[i]*(nv+.95*gae)-v[i]
        adv[i]=gae
    o,a,lp,val,ret,A=[x[valid] for x in (o,a,lp,v,v+adv,adv)]
    A=(A-A.mean())/(A.std()+1.e-7)
    for epoch in range(5):
        for k in torch.randperm(len(A),device=D).split(2048):
            d,p=m(o[k]);ratio=(d.log_prob(a[k]).sum(1)-lp[k]).exp()
            pol=-torch.minimum(A[k]*ratio,A[k]*ratio.clamp(.8,1.2)).mean()
            loss=pol+.25*(p-ret[k]).square().mean()-.005*d.entropy().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),.7);opt.step()
def main(e,args):
    run=Path(args.run);run.mkdir(exist_ok=True)
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    tr=Trial(e);n=args.n
    load=lambda k:np.load('suite/'+k+'.npy')
    train=load('train');m=Model(tr.collect(T(train[:n]))).to(D)
    opt=torch.optim.Adam(m.parameters(),lr=.00065)
    if args.load:m.load_state_dict(torch.load(args.load,weights_only=True))
    else:torch.save(m.state_dict(),run/'init.pt')
    def save(label,x):
        np.savetxt(run/(label+'.csv'),x,delimiter=',',header='family,pass,contact_proxy,fall,timeout,peak_mm,spill_ml,clearance_m,time_s,return,max_holder_offset_m',comments='',fmt='%.7g')
        print(label,np.round(x.mean(0),4),round(time.time()-t0,1),flush=True)
    t0=time.time()
    if args.eval:
        initial=Model(29).to(D)
        initial.load_state_dict(torch.load(Path(args.load).parent/'init.pt',weights_only=True))
        for k in args.eval.split(','):
            data=load(k)
            for mode in args.modes.split(','):
                rows=[]
                for i in range(0,len(data),n):
                    _,x,rec=tr.collect(T(data[i:i+n]),initial if mode=='initial' else m,mode,90173+i,True)
                    if i==0 and mode in ('constant','rule','initial','ppo'):
                        np.savez_compressed(run/f'links_{k}_{mode}.npz',**tr.audit)
                    rows.append(x)
                    np.savez_compressed(run/f'{k}_{mode}_{i}.npz',states=rec)
                save(k+'_'+mode,np.concatenate(rows))
        return
    for j in range(1,args.steps+1):
        a=train[rng.integers(len(train),size=n)]
        buf,x,_=tr.collect(T(a),m,'train',args.seed*1000+j)
        update(m,opt,buf);save(f'train{j:03d}',x)
        if j==1 or j%10==0 or j==args.steps:
            torch.save(m.state_dict(),run/f'epoch{j:03d}.pt')
            if j%10==0 or j==args.steps:
                _,x,_=tr.collect(T(load('val')[:n]),m,'ppo',90173)
                save(f'val{j:03d}',x)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=256);p.add_argument('--steps',type=int,default=90)
    p.add_argument('--seed',type=int,default=71);p.add_argument('--run',default='run71')
    p.add_argument('--eval');p.add_argument('--load');p.add_argument('--modes',default='constant,rule,ppo')
    args=p.parse_args()
    cfg=DeliveryCfg();cfg.seed=args.seed
    cfg.scene=Wet(num_envs=args.n,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    with launch_simulation(cfg):
        e=Env(cfg)
        try:main(e,args)
        finally:e.close()
