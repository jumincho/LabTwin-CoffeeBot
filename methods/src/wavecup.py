"""Offline and live two-degree-of-freedom liquid observer driven by measured rigid cup poses.
First lateral mode of an equivalent cylindrical vessel, small-angle wall elevation,
empirical circular weir overflow. Not a liquid particle solver."""
import math,torch,numpy as np
from kin import mat
G=9.81;R=.0245;H=.073;FLOOR=-.034
RT=.03225;SLOPE=(RT-R)/H
def volume(h):return math.pi*h*(R*R+R*SLOPE*h+(SLOPE*h)**2/3.)
def height(v):return (((v.clamp_min(0)*3*SLOPE/math.pi+R**3)**(1./3)-R)/SLOPE).clamp_min(0.)
AREA=math.pi*R**2
CAPACITY=volume(H)*1.e6
class Wave:
    def __init__(self,pose,fill,dt=.02,drag=.135,radius=R,samples=24):
        self.dt=dt;self.radius=radius;self.area=math.pi*radius**2
        self.drag=drag
        self.p=pose[:,:3].clone()
        self.b=mat(pose[:,3:])
        self.v=pose[:,:3]*0
        self.u=self.p[:,:2]*0;self.w=self.u.clone()
        self.z=self.p[:,0]*0
        self.level=height(self.z+fill*1e-6)
        self.peak=self.z.clone();self.spill=self.z.clone()
        self.minmargin=self.z+H;self.max_tilt=self.z.clone()
        self.grid=torch.arange(samples,dtype=self.z.dtype,device=pose.device)*(math.pi*2/samples)
        self.cos=self.grid.cos()
        self.last_accel=self.p*0
        self.gravity=self.p*0;self.gravity[:,2]=-G
        self.seen=0
    def observe(self,pose,added=0.):
        # The inertial acceleration is estimated from raw positions. No future sample.
        dt=self.dt
        B=mat(pose[:,3:])
        v=(pose[:,:3]-self.p)/dt
        accel=(v-self.v)/dt
        if self.seen==0:accel.zero_()
        self.seen+=1
        self.v=v;self.p=pose[:,:3]
        self.last_accel=accel
        body=((self.gravity-accel)[:,None,:] @ B).squeeze(1)
        wetvol=volume(self.level)+added*1e-6
        depth=height(wetvol) if torch.is_tensor(added) else self.level
        self.radius=R+SLOPE*depth
        # Rotate the two horizontal components by the measured change of heading.
        C=B.transpose(1,2)@self.b
        co,si=C[:,0,0]+C[:,1,1],C[:,1,0]-C[:,0,1]
        s=(co.square()+si.square()).clamp_min(1.e-9).rsqrt()
        co=co*s;si=si*s
        def turn(a):
            return torch.stack((a[:,0]*co-a[:,1]*si,a[:,1]*co+a[:,0]*si),1)
        eta=turn(self.u);rate=turn(self.w)
        self.b=B
        k=1.84118378/self.radius
        wn=(G*k*torch.tanh(k*depth.clamp_min(.0002))).sqrt()
        d=self.drag*wn;wd=(wn.square()-d.square()).clamp_min(0.0001).sqrt()
        # Equilibrium surface normal is aligned with effective vertical.
        radius=self.radius[:,None] if torch.is_tensor(self.radius) else self.radius
        eq=radius*body[:,:2]/(-body[:,2:3]).clamp_min(G*.36)
        eq=eq*(2*radius/eq.norm(dim=1,keepdim=True).clamp_min(2*radius))
        x=eta-eq;ec=(-dt*d).exp();c=(ec*torch.cos(wd*dt))[:,None];ss=(ec*torch.sin(wd*dt)/wd)[:,None]
        self.u=eq+c*x+ss*(rate+d[:,None]*x)
        self.w=c*rate-ss*(wn.square()[:,None]*x+d[:,None]*rate)
        # Integrate excess head around the circular rim. Dimensionally m^3 per second.
        amp=self.u.norm(dim=1)
        margin=H-depth-amp
        head=torch.relu(amp[:,None]*self.cos+depth[:,None]-H)
        flux=(2/3)*.61*math.sqrt(2*G)*(2*math.pi*RT)*(head*head.sqrt()).mean(1)
        tilt=torch.acos(B[:,2,2].clamp(-1.,1.))
        # Beyond the small-angle model, a toppled cup drains. Report topples separately.
        drainage=wetvol*((tilt-1.05)*6.).clamp(0.,8.)
        loss=torch.minimum(wetvol,dt*torch.maximum(drainage,flux))
        self.level=torch.where(loss>0,height(wetvol-loss),depth)
        self.spill+=loss*1.e6
        wet=self.level>.0002
        self.u*=wet[:,None];self.w*=wet[:,None]
        self.max_tilt=torch.maximum(self.max_tilt,tilt)
        self.peak=torch.where(wet,torch.maximum(self.peak,amp),self.peak)
        self.minmargin=torch.where(wet,torch.minimum(self.minmargin,margin),self.minmargin)
        return torch.cat((self.u,self.w,self.level[:,None],margin[:,None],self.spill[:,None],tilt[:,None]),1)
def replay(x,fill=60.,drag=.135,dt=.02):
    x=torch.as_tensor(x,dtype=torch.float64)
    wave=Wave(x[0],fill,dt,drag)
    return torch.stack([wave.observe(t) for t in x]).numpy()
if __name__=='__main__':
    data=np.load('../records/nav.npz')['a']
    x=data[:,:,14:21];good=data[-1,:,2]>.5
    def summary(d):
        return np.round(np.percentile(d,[0,10,50,90,100]),2)
    xx=np.tile(x,(1,8,1))
    f=np.repeat([60,82,95,101,108,113,117,121],len(good))
    tr=replay(xx,torch.tensor(f))
    for b in range(8):
        t=tr[:,b*len(good):(b+1)*len(good)][:,good]
        print('VOLUME',f[b*len(good)],'ml','losses',sum(t[-1,:,6]>.01),summary(t[-1,:,6]),'excursion',summary(np.linalg.norm(t[:,:,:2],axis=2).max(0)*1e3),'margin',summary(t[:,:,5].min(0)*1e3))
    np.save('../records/waves.npy',tr[:,3*len(good):4*len(good)])
