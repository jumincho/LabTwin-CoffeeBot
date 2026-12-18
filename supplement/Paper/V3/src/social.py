"""Causal social navigation. This adapter is identical in pre-training and PhysX.
Observations expose current measurements, pose history, and the next two route points.
The policy cannot inspect event clocks, scenario names or precomputed future actor paths.
"""
from encounter_data import *
from response import rot,diff
import torch.nn.functional as F
TRAITS=6*8+16
class Tracker:
    def __init__(self,noise,seed):
        self.last=None;self.trend=None
        self.noise=noise[:,None,None]
        self.generator=torch.Generator(device=D).manual_seed(seed)
        self.history=None
    def observe(self,xy,yaw,vel,loc,here,next,wanted,cupr,pace,mode='policy'):
        noisy=loc+torch.randn(loc.shape,device=D,generator=self.generator)*self.noise
        rel=rot(noisy-xy[:,None,:],yaw[:,None])
        distance=rel.norm(dim=2)
        vis=(distance<2.65)&(noisy[:,:,0]>.01)&(rel[:,:,0]>-.72)
        if self.last is None:
            self.last=noisy;self.visible=vis;self.trend=torch.zeros_like(rel)
        valid=vis&self.visible
        self.trend=(.72*(noisy-self.last)/.2+.28*self.trend)*valid[:,:,None]
        self.last=noisy;self.visible=vis
        v=rot(self.trend,yaw[:,None])
        r=(rel-cupr[:,None,:]).norm(dim=2)
        speed=(rel*v).sum(2)/distance.clamp_min(.12)
        features=torch.cat((rel*.84,v*.78,stack(vis,(distance-.8)*1.5,(r-.68)*1.5,speed)),2)*vis[:,:,None]
        if mode=='blind':features=features*0
        if mode=='no_velocity':features[:,:,2:4]=0.;features[:,:,7]=0.
        if mode=='mask_humans':features[:,:2]=0.
        if mode=='mask_floor':features[:,4:]=0.
        if mode=='shuffle':features=features.roll(1,0)
        self.tracks=features
        p=rot(here-xy,yaw);g=rot(next-xy,yaw)
        yaw_error=torch.atan2(p[:,1],p[:,0])
        heading=stack(yaw_error.sin(),yaw_error.cos())
        body=torch.cat((p,g*.68,heading,vel*1.65,wanted,cupr*2.,stack(p.norm(dim=1),pace*2.)),1)
        # 48 actor attributes and 16 proprioception/route attributes.
        return torch.cat((features.flatten(1),body),1).clamp(-4,4)
def locations(stage):
    return torch.cat((stage.pos[:,0:6],stage.pos[:,7:9],stage.wet[:,:2],stage.damp[:,:2]),1).reshape(-1,6,2)
class Adaptive:
    def __init__(self,e,stage,net,mode,seed,noise_scale=1.,period=10):
        assert period==10
        self.e=e;self.g=stage;self.net=net;self.mode=mode
        tracker={TRAITS:Tracker,TRAITS+72:RangeTracker,MEMORY:HistoryTracker}[net.config['obs']]
        self.track=tracker(stage.c[:,29]*noise_scale,seed)
        self.u=torch.zeros(e.n,3,device=D);self.target=self.u.clone();self.start=None
        self.obs_failure=e.zeros.bool();self.vel=torch.zeros_like(self.u)
    def decide(self,trip,train=False):
        e=self.e;b=e.base();a=yawof(b);xy=b[:,:2];n=trip.nav
        if self.start is None:
            self.vel=n.u
        else:
            self.vel=torch.cat([rot(xy-self.start,self.ya),diff(a-self.ya)[:,None]],1)/.2
        self.start=xy.clone();self.ya=a
        first=n.route[n.i];second=n.route[(n.i+1).clamp_max(len(n.route)-1)]
        o=self.track.observe(xy,a,self.vel,locations(self.g),first,second,self.u,
               rot(e.cup()[:,:2]-xy,a),trip.speed,self.mode)
        self.obs_failure=~torch.isfinite(o).all(1)
        o=torch.where(self.obs_failure[:,None],0.,o)
        act,log,base=self.net.decide(o,train)
        self.target=act.tanh()
        return o,act,log,base
    def __call__(self,trip,t,cmd):
        active=(trip.nav.i<14)&(t>=6.4)
        self.u=self.u+.19*(self.target*active[:,None]-self.u)
        return motion_adapter(self.u,cmd)
class Occupancy:
    def __init__(self):
        a=np.load('../suite/volume.npz')
        self.dx=float(a['dx'])
        self.sdf=T(a['sdf'])
        self.h,self.w=self.sdf.shape[1:]
    def margin(self,x,cup):
        def indices(t):
            i,j=(t/self.dx+.5).long().unbind(1)
            return j.clamp(0,self.h-1),i.clamp(0,self.w-1)
        j,i=indices(x);v,u=indices(cup)
        return torch.minimum(torch.minimum(self.sdf[0,j,i]-.176,self.sdf[1,j,i]-.223),self.sdf[2,v,u]-.046)

class RangeTracker(Tracker):
    """Four causal motion estimates per visible target and short-range map queries.
    The extrapolation is constant velocity and only uses measurements known at the decision.
    It is neither a collision shield nor a constraint on the learned action.
    """
    def __init__(self,noise,seed,map_=None):
        super().__init__(noise,seed)
        self.ts=T([.4,.85,1.35,1.95])
        self.map=map_ if map_ is not None else Occupancy()
        a=torch.arange(12,device=D)*2*math.pi/12
        self.probe=stack(a.cos(),a.sin())[None,:,:]*T([.36,.72])[:,None,None]
        self.probe=self.probe.reshape(24,2)
    def observe(self,xy,yaw,vel,loc,here,next,wanted,cupr,pace,mode='policy'):
        o=super().observe(xy,yaw,vel,loc,here,next,wanted,cupr,pace,mode)
        tracks=self.tracks
        sel=tracks[:,:,4:5]
        px=tracks[:,:,:2]/.84
        v=tracks[:,:,2:4]/.78
        rv=v-vel[:,None,:2]
        pred=px[:,:,None,:]+rv[:,:,None,:]*self.ts[None,None,:,None]
        dst=pred.norm(dim=3)
        # A smoothed range profile, expressed in the current torso frame.
        future=torch.cat(((dst-.65).neg()*2.2, (pred-cupr[:,None,None,:]).norm(dim=3).neg()*2.+1.25),2)
        future=(future.tanh()*sel).flatten(1)
        footprint=xy[:,None,:]+rot(self.probe[None,:,:],-yaw[:,None])
        ix,iy=(footprint/self.map.dx+.5).long().unbind(2)
        d=self.map.sdf[1,iy.clamp(0,self.map.h-1),ix.clamp(0,self.map.w-1)]
        if mode=='no_map':d=torch.zeros_like(d)
        return torch.cat((o,future,(d*2.).clamp(-1.5,1.75)),1)


# Width 188 identifies the causal history augmentation. A legacy 136-vector network
# has exactly the original pretraining inputs and behavior.
MEMORY=TRAITS+72+52
class HistoryTracker(RangeTracker):
    """Two history taps, a filtered range rate and motion in the mapped room frame."""
    def __init__(self,noise,seed,map_=None):
        super().__init__(noise,seed,map_)
        self.taps=[]
        self.vsmooth=None
    def observe(self,xy,yaw,vel,loc,here,next,wanted,cupr,pace,mode='policy'):
        o=super().observe(xy,yaw,vel,loc,here,next,wanted,cupr,pace,mode)
        # Features of the four tracked solids. Tiles are already in the spatial field.
        raw=self.tracks[:,:4]
        q=raw[:,:,[0,1,4,5,6]].flatten(1)
        if not self.taps:self.taps=[q]*7
        vx=raw[:,:,2:4]
        if self.vsmooth is None:self.vsmooth=vx*0.
        self.vsmooth=.7*self.vsmooth+.3*vx
        hist=torch.cat((self.taps[-3],self.taps[-7],self.vsmooth.flatten(1),
                          stack(yaw.sin(),yaw.cos(),xy[:,0]*.47-1.,xy[:,1]*.25-1.)),1)
        self.taps=self.taps[1:]+[q]
        # no_history is the original removal of all 52 added attributes (including pose).
        # The following two interventions split the 48 temporal and 4 pose attributes.
        if mode=='no_history':hist=0.*hist
        if mode=='no_lags':hist[:,:48]=0.
        if mode=='no_pose':hist[:,48:]=0.
        return torch.cat((o,hist.clamp(-4.,4.)),1)
