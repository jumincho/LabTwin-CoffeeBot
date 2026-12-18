"""PPO on the 50 Hz Cartesian hand + two-axis free-surface model. No motion files are used."""
import math, torch, numpy as np, json, os
from pathlib import Path
B=Path(__file__).resolve().parent
G=9.81;R=.031;D=.052;H=.059
K=G*1.841/R*math.tanh(1.841*D/R)
DT=.02
# Per-axis, odd policy. Shared parameters preserve symmetry in x/y.
def features(err,dv,eta,rate,acc):
    return [err/.035,dv/.22,eta/.004,rate/.08,acc/2.]
def infer(weights,err,dv,eta,rate,acc):
    o=np.stack(features(err,dv,eta,rate,acc),-1)
    return 3.6*np.tanh(o@weights)
def train(seed=431):
    torch.manual_seed(seed)
    dev='cuda'
    ns=2048;N=80
    rand=lambda *s:torch.randn(*s,device=dev)
    policy=torch.nn.Linear(5,1,bias=False,device=dev)
    policy.weight.data.zero_()
    critic=torch.nn.Sequential(torch.nn.Linear(10,64),torch.nn.ELU(),torch.nn.Linear(64,64),torch.nn.ELU(),torch.nn.Linear(64,1)).to(dev)
    ao=torch.optim.Adam(policy.parameters(),lr=.006)
    co=torch.optim.Adam(critic.parameters(),lr=.002)
    records=[]
    for it in range(401):
        sigma=.20*(1-it/490)
        with torch.no_grad():
            err=rand(ns,2)*.028
            dv=rand(ns,2)*.10
            eta=rand(ns,2)*.001
            rate=rand(ns,2)*.024
            acc=rand(ns,2)*.45
            peak=eta.norm(dim=1)
            history=[]
            freq=torch.rand(ns,1,device=dev)*3+1.
            phase=rand(ns,2)*math.pi
            perturb=rand(ns,2).clamp(-2,2)*.48
            def sensor():return torch.stack(features(err,dv,eta,rate,acc),-1).clamp(-6,6)
            for j in range(N):
                obs=sensor()
                mu=policy(obs).squeeze(-1)
                noise=rand(ns,2)
                action=mu+sigma*noise
                old=-(noise**2).sum(-1)*.5
                v=critic(obs.flatten(1)).squeeze(-1)
                cmd=3.6*action.tanh()
                acc=acc+.40*(cmd-acc)
                dv+=DT*(perturb*torch.cos(phase+freq*(j*DT))-acc)
                err+=DT*dv
                for _ in range(4):
                    rate=(rate+.005*K*(-acc*R/G-eta))/(1+.005*.36*math.sqrt(K))
                    eta=eta+.005*rate
                h=eta.norm(dim=1);peak=torch.maximum(peak,h)
                cost=(.50*(err/.03).square().sum(-1)+.22*(dv/.17).square().sum(-1)+
                      .085*(h/.004)**2+.018*(acc**2).sum(-1)+5.*((h-.0055).relu()/.002)**2)
                reward=-.08*cost.clamp_max(55)
                history.append((obs,action,old,v,reward))
            obs,act,old,values,rewards=[torch.stack(t) for t in zip(*history)]
            adv=torch.zeros_like(rewards);nextv=critic(sensor().flatten(1)).squeeze(-1);gae=0.
            for j in reversed(range(N)):
                gae=rewards[j]+.984*nextv-values[j]+.984*.941*gae
                adv[j]=gae;nextv=values[j]
            ret=(adv+values).flatten()
            adv=((adv-adv.mean())/(adv.std()+1e-5)).flatten()
            obs=obs.flatten(0,1);act=act.flatten(0,1);old=old.flatten()
        for epoch in range(4):
            for idx in torch.randperm(N*ns,device=dev).chunk(4):
                o=obs[idx];a=policy(o).squeeze(-1)
                logp=-.5*((a-act[idx])/sigma).square().sum(-1)
                ratio=(logp-old[idx]).exp()
                loss=-torch.minimum(adv[idx]*ratio,adv[idx]*ratio.clamp(.82,1.18)).mean()
                ao.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.);ao.step()
                loss=(critic(o.flatten(1)).squeeze(-1)-ret[idx]).square().mean()
                co.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(critic.parameters(),5.);co.step()
        if it%10==0:
            rec=dict(update=it+1,return_mean=rewards.sum(0).mean().item(),peak_mm=peak.mean().item()*1000,
                     final_gap_mm=1000*err.norm(dim=-1).mean().item(),std=sigma,weights=policy.weight[0].tolist())
            print(rec,flush=True);records.append(rec)
            tmp=B/'ppo.tmp'
            tmp.write_text(json.dumps(dict(seed=seed,batch=ns,horizon=N,records=records),indent=2))
            tmp.replace(B/'hand_policy.json')
    torch.save(dict(actor=policy.state_dict(),critic=critic.state_dict(),actor_optimizer=ao.state_dict(),critic_optimizer=co.state_dict()),B/'hand_ppo.pt')
if __name__=='__main__':train()
