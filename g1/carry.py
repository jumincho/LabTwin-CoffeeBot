"""Streaming hand controller. Inputs consist of the latest torso pose, task phase and measured hand state."""
from learn import *
from arm import X,Y,Z,A,p0,GRIP,Rot
import math
def unit(a):return np.array([math.cos(a),math.sin(a)])
def wrap(a):return math.atan2(math.sin(a),math.cos(a))
def limit(x,m):return x*(m/max(m,np.linalg.norm(x)))
def ease(t):
    t=np.clip(t,0,1);return t*t*t*(10+t*(-15+6*t))
def ik(torso,goal,q):
    target=Rot.from_quat(torso[3:]).inv().apply(goal-torso[:3])
    for it in range(14):
        r=A@Y(q[0]);p1=p0-.052*r[:,1]
        r1=r@A.T@X(q[1]);p2=p1+r1@[-.00354,-.0062424,-.1032]
        r2=r1@Z(q[2]);p3=p2+r2@[0,-.00189,-.0855]
        r3=r2@Y(q[3]);r4=r3@X(q[4])
        pt=p3+r4@[.304,.042,0.]
        err=target-pt
        if it and err@err < 1.e-14:break
        axes=np.stack([A[:,1],r1[:,0],r2[:,2],r3[:,1],r4[:,0]])
        J=np.cross(axes,pt-np.stack([p0,p1,p2,p3,p3])).T
        rest=(np.array([-.68,-.45,.4,.5,.41])-q)*(.105 if it==0 else 0)
        dq=rest+J.T@np.linalg.solve(J@J.T+.000085*np.eye(3),err-J@rest)
        if q[3]<-.225 and dq[3]<0:
            J[:,3]=0.;rest[3]=0.
            dq=rest+J.T@np.linalg.solve(J@J.T+.000012*np.eye(3),err-J@rest)
        q=np.clip(q+limit(dq,.28),[-2.96,-2.25,-2.61,-.226,-2.09],[2.79,1.58,2.61,3.41,2.09])
    return q,np.linalg.norm(err)
def angle(torso):
    x,y,z,w=torso[3:]
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def handle(palm):
    return palm[:3]+Rot.from_quat(palm[3:]).apply(GRIP)
class Wave:
    def __init__(self,xy):
        self.xy=xy.copy();self.v=np.zeros(2);self.eta=np.zeros(2);self.rate=np.zeros(2)
        self.loss=0.;self.h=D;self.peak=0.
    def step(self,xy):
        v=(xy-self.xy)/DT
        acc=(v-self.v)/DT
        self.xy=xy.copy();self.v=v
        area=math.pi*R*R
        k=G*1.841/R*math.tanh(1.841*self.h/R)
        for _ in range(4):
            self.rate=(self.rate+.005*k*(-acc*R/G-self.eta))/(1+.005*.36*math.sqrt(k))
            self.eta+=.005*self.rate
            amp=np.linalg.norm(self.eta)
            self.peak=max(self.peak,amp)
            self.loss+=min(self.h*area,.55*.038*math.sqrt(19.62)*max(0.,self.h+amp-H)**1.5*.005)
            self.h=max(0.,D-self.loss/area)
        return [self.h,*self.eta,self.loss*1e6]
class Controller:
    def __init__(self,p,q,w):
        self.start=p.copy();self.a=math.pi/2;self.q=q.copy()
        self.wave=Wave(p[:2]);self.w=w
        self.ref=p[:2].copy();self.vel=np.zeros(2);self.acc=np.zeros(2)
        self.h=p[2];self.place=None;self.err=0.
    def step(self,t,torso,place=None):
        angle0=angle(torso)
        self.a+=np.clip(wrap(angle0-self.a)*.30,-.03,.03)
        d=unit(self.a)
        target=torso[:2]+.465*d+.185*np.array([d[1],-d[0]])
        if t<3.42:
            target=self.start[:2]+[.223*ease((t-.69)/1.56),-.093*ease((t-.33)/.85)]
        elif t<5.4:
            target[1]=min(target[1],10.977)
            target[0]=max(target[0],5.224)
        if place is not None:
            if self.place is None:self.place=(self.ref.copy(),self.a)
            start,head=self.place
            u=ease(place/1.55)
            target=start+u*(np.array([2.914,.679])-start)
            self.a=head+wrap(-math.pi/2-head)*u
        # Causal trajectory generator, accounting for gait ripple in the pelvis measurements.
        demand=limit(104*(target-self.ref)-15*self.vel,.925)
        self.vel+=DT*demand;self.ref+=DT*self.vel
        self.h=self.start[2]+(.841-self.start[2])*ease((t-.24)/.46)+.039*ease((t-2.05)/.95)
        if place is not None:self.h=.88-.107*ease((place-1.8)/1.4)
        s=self.wave
        obs=features(self.ref-s.xy,self.vel-s.v,s.eta,s.rate,self.acc)
        self.obs=np.stack(obs,-1)
        cmd=infer(self.w,self.ref-s.xy,self.vel-s.v,s.eta,s.rate,self.acc)
        self.acc+=.4*(cmd-self.acc)
        self.request=s.xy+DT*(s.v+DT*self.acc)
        goal=np.r_[self.request-.070*unit(self.a),self.h]
        self.q,self.err=ik(torso,goal,self.q)
        return self.q
    def measure(self,palm):
        pt=handle(palm);cup=pt.copy();cup[:2]+=.07*unit(self.a)
        return cup,self.wave.step(cup[:2])
def policy():
    return np.array(json.loads((B/'hand_policy.json').read_text())['records'][-1]['weights'])
if __name__=='__main__':
    from arm import fk
    d=np.load(B/'recipe.npz')
    for weights in [policy(),np.array([.24,.4,0.,0.,0.])]:
        c=Controller(np.array([5.001,11.055,.833]),d['arm'][2114,:5],weights)
        for i,r in enumerate(d['poses'][2114:,4].astype(float)):
            q=c.step(i*.02,r);p,M=fk(q);h=r[:3]+Rot.from_quat(r[3:]).apply(p+M@GRIP)
            c.wave.step(h[:2]+.07*unit(c.a))
            if i%250==0 or c.err>.005:
                print(i, np.round(c.wave.xy,3),q.round(2),c.err,round(c.wave.peak*1000,3),round(c.wave.loss*1e6,4))
            if c.err>.025:break
        print('result',c.wave.peak,c.wave.loss*1e6)
