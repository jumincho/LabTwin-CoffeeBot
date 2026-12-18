"""Batched PPO with progress saved after every rollout. Shared by the independent skill learners."""
import torch,random,json,time,os,numpy as np,hashlib,sys
import torch.nn as nn
from pathlib import Path
D='cuda:0'
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
def mlp(n,h,m,scale=.02):
    a=nn.Sequential(nn.Linear(n,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,m))
    for k in [0,2,4]:
        nn.init.orthogonal_(a[k].weight,np.sqrt(2) if k!=4 else scale)
        nn.init.zeros_(a[k].bias)
    return a
class Agent(nn.Module):
    def __init__(self,obs,act,h=96,sigma=.53):
        super().__init__();self.config=dict(obs=obs,act=act,h=h,sigma=sigma)
        self.policy=mlp(obs,h,act);self.value=mlp(obs,h,1,1.)
        self.logstd=nn.Parameter(torch.full((act,),np.log(sigma),dtype=torch.float32))
    def forward(self,o):
        return torch.distributions.Normal(self.policy(o),self.logstd.clamp(-3.,.25).exp(),validate_args=False),self.value(o).squeeze(-1)
    @torch.no_grad()
    def decide(self,o,sample=False):
        d,v=self(o)
        u=d.sample() if sample else d.mean
        return u,d.log_prob(u).sum(-1),v
    @classmethod
    def load(cls,p):
        info=torch.load(p,weights_only=True,map_location=D)
        m=cls(**info['config']).to(D)
        m.load_state_dict(info['state'])
        return m.requires_grad_(False).eval()
def trainstep(agent,opt,o,u,log,v,ret,adv,mask=None,epochs=5,batches=4,epsilon=.20,kl_target=.026,ent=.003):
    # Tensors flattened over time and environment, terminal rows masked before normalization.
    if mask is not None:
        o,u,log,v,ret,adv=[x[mask] for x in (o,u,log,v,ret,adv)]
    adv=(adv-adv.mean())/(adv.std()+1.e-6)
    n=len(o);total=[]
    for k in range(epochs):
        for j in torch.randperm(n,device=D).chunk(batches):
            d,x=agent(o[j])
            lr=d.log_prob(u[j]).sum(-1)-log[j];r=lr.exp()
            pi=-(adv[j]*r).minimum(adv[j]*r.clamp(1.-epsilon,1.+epsilon)).mean()
            vf=.5*(x-ret[j]).square().mean()
            en=d.entropy().sum(-1).mean()
            loss=pi+.6*vf-ent*en
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn=nn.utils.clip_grad_norm_(agent.parameters(),.7)
            opt.step()
            with torch.no_grad():
                kl=((r-1)-lr).mean()
                total.append(torch.stack([pi,vf,en,gn,kl,((r-1).abs()>epsilon).float().mean()]))
        if float(kl)>kl_target*1.5:break
    stats=dict(zip(['policy','critic','entropy','grad','kl','clipped'],torch.stack(total).mean(0).tolist()))
    stats['epochs']=k+1
    stats['std']=agent.logstd.exp().detach().tolist()
    return stats
def save(p,net,opt,seed,iteration):
    path=Path(p);tmp=path.with_suffix('.tmp')
    torch.save(dict(config=net.config,state=net.state_dict(),optimizer=opt.state_dict(),seed=seed,iteration=iteration,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
    tmp.replace(path)
def checkpoint(run,net,opt,seed,iteration):
    save(run/f'iter{iteration:04d}.pt',net,opt,seed,iteration)
def note(folder,row):
    row['timestamp']=time.time()
    with (folder/'log.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print('STAT',json.dumps(row),flush=True)
def start(run,params):
    p=Path('../models')/run
    p.mkdir(exist_ok=False,parents=True)
    paths=sorted(Path('.').glob('*.py'))+sorted(Path('../assets').glob('*'))
    meta=dict(args=vars(params),t0=time.time(),command=sys.argv,torch_version=str(torch.__version__),
              gpu=torch.cuda.get_device_name(),files={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in paths if k.is_file()})
    (p/'meta.json').write_text(json.dumps(meta,indent=2))
    return p

def restart(file,net,opt,seed):
    if not file:return 0
    cp=torch.load(file,map_location='cpu',weights_only=True)
    assert cp['seed']==seed and cp['config']==net.config
    net.load_state_dict(cp['state']);opt.load_state_dict(cp['optimizer'])
    torch.set_rng_state(cp['torch_rng'])
    torch.cuda.set_rng_state(cp['cuda_rng'])
    print('CONTINUING',file,'completed',cp['iteration'],'optimizer/RNG restored',flush=True)
    return int(cp['iteration'])
