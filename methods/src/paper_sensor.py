"""Simulated near-field range array on the gripper. No mass input to the decision.
Units are metres, kilograms and seconds except g and grams_per_m explicitly marked.
The range renderer sees the fill plane, the aperture and the measured slider. It
does not model every bean, specular reflections, grinding or granular flow.
"""
import torch,os,numpy as np
from kin import mat
# Model parameters. A double shot needs 18 g, the controller also requires a 2 g reserve.
floor=1.083
deck=1.117
grams_per_m=.112*.090*350000.
minimum=18.0
reserve=2.0
# Local extrinsics of the optical axis on the inner digit.
mount=(-.008,.014,.032)
axis=(.48,.143,-1.)
class Range:
    def __init__(self,e):
        self.e=e
        self.link=e.a.body_names.index('right_inner_link')
        z=e.zeros
        t=lambda a:torch.as_tensor(a,device=z.device,dtype=z.dtype)
        v=torch.arange(e.n,device=z.device)
        self.mount=t(mount)
        self.axes=t([(axis[0]+x,axis[1]+y,-1.)for x in (-.042,0.,.042)for y in (-.046,0.,.046)])
        self.axes/=self.axes.norm(dim=1,keepdim=True)
        # For the paired low-stock intervention only the input supply changes.
        self.mode=os.environ.get('PAPER_STOCK','regular')
        trial=np.random.default_rng(903115)
        amount=trial.uniform(37.,97.,e.n)
        if self.mode=='low':amount=trial.uniform(2.,13.,e.n)
        if self.mode=='mix':amount=np.resize([0,6,14,17,19,20,21,23,30,50,90,103],e.n)
        assert self.mode in ('regular','low','mix','covered')
        self.truth=t(amount)
        self.offset=t(trial.normal(0.,.00011,e.n))
        self.tare=t(trial.normal(0.,.00013,(100,e.n,9)))
        self.count=z.long();self.accept=z.bool();self.scanned=z.bool()
        self.total=z.clone();self.readings=z.clone()
        self.est=z-1.;self.block=z.bool();self.samples=[]
        self.level=floor+self.truth/grams_per_m
        self.opened=z.bool()
    def scan(self,j,q,ready):
        if j<974 or j>=1074:return
        # Forward range to the smooth top of the grounds through a rectangular opening.
        p=self.e.body(self.link);R=mat(p[:,3:])
        o=p[:,:3]+R@self.mount
        rays=(R@self.axes.T).transpose(1,2)
        k=(-rays[:,:,2]).clamp_min(1.e-5)
        d=(o[:,2]-self.level)[:,None]/k
        high=(o[:,2]-deck)[:,None]/k
        entry=o[:,None,:2]+rays[:,:,:2]*high[:,:,None]
        target=o[:,None,:2]+rays[:,:,:2]*d[:,:,None]
        def inside(a):
            return (a[:,:,0]>=4.945)&(a[:,:,0]<=5.057)&(a[:,:,1]>=11.062)&(a[:,:,1]<=11.152)
        # The sliding cover starts at 11.0595 m plus its measured displacement.
        # The narrow handle sits above it, and masks a ray through its x/y extent.
        front=11.0595+q
        y0=o[:,None,1]+rays[:,:,1]*((o[:,2]-1.128)[:,None]/k)
        ylim=front[:,None]-.008
        valid=inside(entry)&inside(target)&(entry[:,:,1]<front[:,None]-.001)&(y0<ylim)
        valid&=(k>.70)&(d>.014)&(d<.124)&(high>0)&(q[:,None]>.030)&ready[:,None]
        if self.mode=='covered':valid&=False
        # All controller state below this point is computed from valid range readings only.
        tof=(d+self.tare[j-974]+self.offset[:,None]).clamp(.001,.15)
        measured=o[:,2,None]-k*tof
        h=torch.nanmedian(torch.where(valid,measured,torch.nan),1).values
        ok=(valid.long().sum(1)>=5)&torch.isfinite(h)
        g=torch.where(ok,(h-floor)*grams_per_m,-1.)
        self.count=torch.where(ok,self.count+1,0)
        self.total=torch.where(ok,self.total+g,0.)
        use=(self.count>=6)&~self.scanned
        self.est=torch.where(use,self.total/6.,self.est)
        self.accept|=use&(self.est>=minimum+reserve)
        self.scanned|=use
        self.opened|=ready&(q>.028)
        self.samples.append(torch.cat((torch.stack((q,g,self.est,self.count.float(),self.accept.float()),1),o,
            torch.where(valid,tof,-1.)),1))
    def save(self,tag):
        from pathlib import Path
        dst=Path('../records')/(tag+'_range.npz')
        assert not dst.exists() and len(self.samples)==100
        to=lambda a:a.detach().cpu().numpy()
        np.savez(dst,frames=np.arange(974,1074),truth=to(self.truth),scan=to(torch.stack(self.samples)),
            accept=to(self.accept),estimate=to(self.est),scanned=to(self.scanned),opened=to(self.opened),mode=self.mode)
        print('RANGE',self.mode,'opened',int(self.opened.sum()),'valid',int(self.scanned.sum()),'allow',int(self.accept.sum()),
              'low_allowed',int((self.accept&(self.truth<minimum)).sum()),'first',to(self.est)[:8],flush=True)
