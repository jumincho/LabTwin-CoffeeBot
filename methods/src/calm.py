"""Closed-loop arm controller. The action only alters future motor targets.
Once installed, it uses the same causal observation/control law in training and test.
"""
from balance import *
from suspension import Suspension
OBS=49
ACT=8
class Calm(Damping):
    def __init__(self,e,net,mode='policy'):
        super().__init__(e,net,mode)
        self.u=torch.zeros(e.n,ACT,device=D);self.wanted=self.u.clone()
        self.axes=e.ri[[0,3,5]]
        self.ready=False
        self.since=0
        self.slew=e.zeros.clone()
        self.speed=e.zeros.clone()
    def observation(self,trip):
        x=super().observation(trip)
        w=trip.wave;e=self.e
        b=e.base();a=yawof(b)
        cv=local2(w.v[:,:2],a)
        acc=local2(w.last_accel[:,:2],a)
        p=e.a.joint_pos.torch[:,self.axes]
        dp=e.a.joint_vel.torch[:,self.axes]
        hand=grip(e.body(e.pi))
        delta=e.cup()[:,:3]-hand[:,:3]
        disp=local2(delta[:,:2],a)
        x=torch.cat((x,cv*2.5,w.v[:,2:]*10.,acc*.32,w.last_accel[:,2:]*.25,
            p*T([2.,3.,2.]),dp*.5,disp*300.,delta[:,2:]*300.,stack(self.slew,self.speed)),dim=1)
        assert x.shape==(e.n,OBS)
        return x.nan_to_num().clamp(-4.,4.)
    def choose(self,trip,training=False):
        o=self.observation(trip)
        if self.mode in ('zero','fixed'):
            self.wanted.zero_()
            return None
        a,l,v=self.net.decide(o,training)
        self.wanted=a.tanh()
        if self.mode=='level':self.wanted[:,2:4]=0.
        return o,a,l,v
    def apply(self,trip):
        if not self.ready:
            self.car=Suspension(trip)
            self.ratio=trip.sm.ratio.clone()
            self.ready=True
            self.since=0
        self.since+=1
        self.u=self.u+.118*(self.wanted-self.u)
        u=self.u;sm=trip.sm;c=self.car
        self.speed=self.speed+.13*(trip.nav.u[:,0]-self.speed)
        go=ease((self.speed+.003)/.218)
        self.slew+=.088*(go-self.slew)
        alpha=self.slew
        # Modify the longitudinal set point and target filter as motion builds.
        # This is not a correction to the measured hand or cup pose.
        c.atten=alpha*(.88+.12*u[:,7])
        c.rate=math.sqrt(125.)+alpha*(1.8+2.*u[:,4])
        c.lead=alpha*(.074+.045*u[:,6])
        trip.nav.reach=.405+alpha*(.027+.019*u[:,5])
        if self.mode=='fixed':
            c.atten=alpha
            c.rate=math.sqrt(125.)+alpha*(13.-math.sqrt(125.))
        if self.mode=='short':
            c.lead*=0.;trip.nav.reach=.405
        sm.gain=.71+(.07+.15*u[:,0])*alpha
        sm.torso*=0.
        sm.acc=((.025+.016*u[:,1])*alpha)[:,None]
        if self.mode=='fixed':sm.acc=(alpha*.027)[:,None]
        tilt=world2(.018*alpha[:,None]*u[:,2:4],trip.nav.c.yaw)
        trip.tilt=stack(tilt[:,0],tilt[:,1],self.e.zeros,(1.-tilt.square().sum(1)).clamp_min(.01).sqrt())
def stabilizer(e,net,mode='policy'):
    if net.config['act']==4:return Damping(e,net,mode)
    assert net.config['obs']==OBS and net.config['act']==ACT
    return Calm(e,net,mode)
