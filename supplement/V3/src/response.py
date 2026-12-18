"""Identification of the 5 Hz planar response to motor commands, only for pretraining.
Closed-loop results are measured independently with full G1 PhysX contacts.
"""
from pathlib import Path
import json,hashlib,time,math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
root=Path(__file__).resolve().parents[1]
def rot(x,t):
    a,b=x.unbind(-1);s,c=t.sin(),t.cos()
    return torch.stack([c*a+s*b,c*b-s*a],-1)
def diff(a):
    return torch.atan2(a.sin(),a.cos())
def pack(v,cmd,wet):
    # 5 recent motor commands (including current) and the foot's proximity to the slippery tile.
    return torch.cat([cmd,v,wet],-1)
def data(k):
    path=root/'records'/f'excite{k}.npz'
    d=np.load(path)
    def T(q):return torch.tensor(d[q]).float()
    x=T('states')
    cmd=T('cmd')
    vel=rot(x[1:,:,:2]-x[:-1,:,:2],x[:-1,:,3])/.2
    yaw=diff(x[1:,:,3]-x[:-1,:,3])/.2
    wet=T('wet')[None,:,:2]
    distance=(x[:-1,:,:2]-wet).abs().amax(2)
    terrain=((.56-distance)*4.).clamp(0.,1.)[:,:,None]
    cup=rot(x[1:,:,9:11]-x[1:,:,:2],x[1:,:,3])
    y=torch.cat((vel,yaw[:,:,None],cup,T('peak')[:,:,None]),-1)
    w=torch.cat([cmd.roll(i,0) for i in range(1,5)],-1)
    a=pack(w,cmd,terrain)
    active=((x[:,:,2]>.52)&(x[:,:,11]>.70)&(x[:,:,8].abs()<.43)&torch.isfinite(x).all(-1)).cumprod(0).bool()
    ok=active[1:]&torch.isfinite(y).all(-1)&(x[:-1,:,17]<14)&(y[:,:,0].abs()<.95)&(y[:,:,1].abs()<.8)&(yaw.abs()<2.)
    ok[:4]=False
    return a,y,ok,x,cmd
class Response(nn.Module):
    def __init__(self):
        super().__init__()
        for k,n in [('mx',16),('sx',16),('my',6),('sy',6)]:self.register_buffer(k,torch.zeros(n))
        self.layers=nn.Sequential(nn.Linear(16,80),nn.SiLU(),nn.Linear(80,80),nn.SiLU(),nn.Linear(80,6))
    def fit_transform(self,x,y):
        self.mx.copy_(x.mean(0));self.sx.copy_(x.std(0).clamp_min(.02))
        self.my.copy_(y.mean(0));self.sy.copy_(y.std(0).clamp_min(.0001))
    def forward(self,x):
        u=((x-self.mx)/self.sx).clamp(-4.5,4.5)
        return self.layers(u)*self.sy+self.my
def model(path,device='cuda:0'):
    m=Response()
    d=torch.load(path,weights_only=True,map_location='cpu')
    m.load_state_dict(d['state']);return m.eval().requires_grad_(False).to(device)
def errors(x,y,sel,dt,state):
    err=(x-y)[sel]
    result=dict(rmse=err.square().mean(0).sqrt().tolist(),mae=err.abs().mean(0).tolist())
    # Open loop using recorded control commands, evaluated against the recorded future pelvis path.
    for t in [5,10,20,32]:
        i=torch.arange(4,len(x)-t+1,2,device=x.device)[:,None]
        a=state[i,:,3].squeeze(1);xy=state[i,:,:2].squeeze(1)
        alive=torch.ones_like(a,dtype=torch.bool)
        for j in range(t):
            v=x[i[:,0]+j]
            xy=xy+rot(v[:,:,:2],-a)*dt
            a=a+v[:,:,2]*dt
            alive=alive&sel[i[:,0]+j]
        true=state[i[:,0]+t]
        d=(true[:,:,:2]-xy).norm(dim=2)
        result[f'seconds_{dt*t:.1f}']=dict(n=int(alive.sum()),median_mm=float(d[alive].median()*1000),p90_mm=float(d[alive].quantile(.9)*1000),yaw_deg=float(diff(a-true[:,:,3])[alive].abs().median()*180/math.pi))
    return result
def train():
    device='cpu';torch.set_num_threads(3);torch.manual_seed(2026)
    files=[root/'records'/f'excite{k}.npz' for k in range(5)]
    parts=[data(i) for i in range(4)]
    x,y=[torch.cat([d[k][d[2]] for d in parts],0).to(device) for k in [0,1]]
    val=data(4);vx,vy,mask,st,cmd=[q.to(device) for q in val]
    print('DATA',len(x),len(vx[mask]),flush=True)
    net=Response().to(device);net.fit_transform(x,y)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0007)
    start=time.time()
    for i in range(36):
        opt.param_groups[0]['lr']=.002*.075**(i/36)
        for j in torch.randperm(len(x),device=device).split(4096):
            o=net(x[j])
            loss=F.smooth_l1_loss((o-y[j])/net.sy,torch.zeros_like(o),beta=.88,reduction='none')
            loss=loss.mean(0)@x.new_tensor([1.25,1.5,1.6,.36,.36,.44])
            opt.zero_grad(set_to_none=True);loss.backward()
            opt.step()
        if not i%6:print('FIT',i,loss.item(),time.time()-start)
    with torch.no_grad():
        report=dict(train_n=len(x),test_n=int(mask.sum()),condition='test excitation seed 557522, training-source initial states',sha256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files])
        pred=net(vx);prior=pred.clone();prior[:,:,:3]=cmd
        report['learned']=errors(pred,vy,mask,.2,st)
        report['baseline']=errors(prior,vy,mask,.2,st)
        print(json.dumps(report))
        d=root/'models/response';d.mkdir(exist_ok=True)
        torch.save(dict(state=net.state_dict()),d/'motion.pt')
        (d/'metrics.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':train()
