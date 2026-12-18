"""Causal filtering of *target commands* before inverse kinematics. Never filters state, sensors or recordings."""
from testwalk import yawof,Carry,stack,smooth,wrap,limitvec
from servo import set_servo
import torch,math
class Suspension(Carry):
    def __init__(self,trip):
        self.__dict__.update(trip.nav.c.__dict__)
        trip.nav.c=self
        self.e=trip.e
        z=self.e.zeros
        self.rate=z+math.sqrt(125.)
        self.atten=z.clone()
        self.lead=z.clone()
        self.rateyaw=z+.16
        self.dv=self.v.clone();self.u1=None
        self.clock=0
        # Biquad notch, Q=1.25, at the 2.92 Hz footfall line measured in development.
        omega=2.*math.pi*2.92/50.
        beta=math.tan(omega/(2.*1.25))
        self.b=1./(1.+beta)
        self.a=-2.*self.b*math.cos(omega)
        self.c=2.*self.b-1.
    def guide(self,t,h=.833,reach=.389,lateral=.176):
        e=self.e
        b=e.base();a=yawof(b)
        self.yaw=self.yaw+self.rateyaw*wrap(a-self.yaw)
        x,y=b[:,0],b[:,1]
        ris=smooth(t/.85)
        r=.361+(reach-.361)*ris
        l=.159+(lateral-.159)*ris
        raw=stack(x+r*self.yaw.cos()+l*self.yaw.sin(),y+r*self.yaw.sin()-l*self.yaw.cos(),e.zeros+.86+(h-.86)*ris)
        if self.u1 is None:
            self.u1=raw-.02*self.v;self.u2=raw-.04*self.v
            self.f1=self.u1;self.f2=self.u2
        # Direct form I with two previous target samples. No look-ahead.
        self.dv=.925*self.dv+.075*(raw-self.u1)*50.
        filtered=self.b*(raw+self.u2)+self.a*(self.u1-self.f1)-self.c*self.f2
        self.f1,self.f2=filtered,self.f1
        self.u1,self.u2=raw,self.u1
        dest=raw+self.atten[:,None]*(filtered-raw)+self.lead[:,None]*self.dv
        rate=self.rate[:,None]
        acc=(dest-self.ref)*rate.square()-self.v*(rate*(22./math.sqrt(125.)))
        self.v=self.v+limitvec(acc,4.)*.02
        self.ref=self.ref+self.v*.02
        self.clock+=1
        return self.ref,self.yaw
