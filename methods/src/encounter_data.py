"""Tensor-only parts of the controller and episode distributions used by both engines."""
import torch,rl,numpy as np,time,math,json
from pathlib import Path
D='cuda:0'
def T(x):return torch.as_tensor(x,dtype=torch.float32,device=D)
def ids(x):return torch.as_tensor(x,dtype=torch.long,device=D)
def stack(*args):return torch.stack(args,-1)
def yawof(p):
    x,y,z,w=p[...,-4:].unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def heading(x):return stack(x*0,x*0,torch.sin(x*.5),torch.cos(x*.5))

def clamp01(x):return x.clamp(0.,1.)
def ease(x):
    t=clamp01(x)
    return t*t*(3.-2.*t)

def motion_adapter(u,cmd):
    vx=cmd[:,0]*(1.+.29*u[:,0].clamp_min(0.))
    vx=vx+.551*u[:,0].clamp_max(0.)
    return stack(vx.clamp(-.17,.53),cmd[:,1]+.255*u[:,1],cmd[:,2]+.474*u[:,2])

class Bank:
    def __init__(self,name='bank'):
        p=np.load('../records/'+name+'.npz')
        self.a=p['states']
        t=p['frame']
        self.t=t*.02
        self.good=p['valid']
        self.row=np.arange(self.a.shape[1])
        self.progress=self.a[:,:,138]
        self.name=name
        self.speed=p['speed']
        self.arrive=p['history'][-1,:,-3]
        self.land=p['history'][-1,:,-2]
        self.splits={'train':self.row<76,'valid':(self.row>=76)&(self.row<92),'test':self.row>=92}
        print('CHECKPOINTS',self.a.shape,self.good.sum(),[sum(m&(self.arrive>0)) for m in self.splits.values()],flush=True)
    def draw(self,n,split,seed,subset=None):
        rng=np.random.default_rng(seed)
        mask=self.good&self.splits[split][None,:]
        if subset is not None:mask&=subset
        rows=np.argwhere(mask)
        if not len(rows):raise ValueError('No recorded states match')
        j=rows[rng.choice(len(rows),n,replace=n>len(rows))]
        f,e=j.T
        return T(self.a[f,e]),j
    def moving(self,n,split,seed):
        eligible=((self.progress<12)&(self.t[:,None]>1.0))&((self.arrive[None,:]-self.t[:,None])>6.5)
        return self.draw(n,split,seed,eligible)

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

def means(t):return float(t.float().mean())

TRAVEL=np.array([[4.51,9.68],[4.43,8.51],[4.28,7.95],[3.80,7.68],[3.11,7.50],
      [1.90,6.05],[1.52,5.45],[1.47,4.46],[1.50,4.02],[1.22,3.46],
      [1.18,2.36],[1.54,1.884],[2.32,1.644],[2.86,1.50],[3.071,1.356],[3.074,1.105]])
