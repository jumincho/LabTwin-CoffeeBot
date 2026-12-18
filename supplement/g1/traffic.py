"""Scripted obstacles, causal supervisor. Internal progress clocks are not sent to the supervisor."""
import numpy as np
from carry import ease
class Events:
    def __init__(self,late=False):
        self.late=late
        self.enter=[None,None]
    def locations(self,t,p):
        if self.enter[0] is None and p[1]<(6.98 if self.late else 7.37):self.enter[0]=t
        if self.enter[1] is None and p[1]<2.18 and p[0]>1.35:self.enter[1]=t
        u=t-(self.enter[0] or t);v=t-(self.enter[1] or t)
        person=[.89+3.04*np.clip(u/(7.7 if self.late else 4.65),0,1),6.18]
        chair=[2.89,2.121-.64*(ease(v/.63)-ease((v-1.82)/.85))]
        return np.array([person,chair])
class Yield:
    def __init__(self):
        self.prev=None;self.speed=1.;self.stop=0;self.clear=0
    def react(self,xy,yaw,points,dt=.02):
        if self.prev is None:self.prev=points.copy()
        speed=(points-self.prev)/dt;self.prev=points.copy()
        # Look ahead along a finite corridor. The pedestrian may occupy it during the next 2 seconds.
        axis=np.array([np.cos(yaw),np.sin(yaw)])
        moving=points[0]+np.linspace(0,2.25,15)[:,None]*speed[0]-xy
        cross=(moving@axis>.12)&(moving@axis<1.94)&(np.abs(moving@[-axis[1],axis[0]])<.78)
        chair=points[1]-xy
        projected=chair+.48*speed[1]
        alert1=(cross.any() and speed[0,0]>.1 and points[0,0]<3.25)
        alert2=(points[1,1]<2.07 and 0.1<chair[0]<1.65 and projected[1]<1.895 and xy[1]<2.35)
        if alert1 or alert2:
            self.stop=1 if alert1 else 2;self.clear=0
        elif self.stop:
            self.clear+=1
            if self.clear>15:self.stop=0
        self.speed=np.clip(self.speed+(-.035 if self.stop else .023),0,1)
        return self.stop,self.speed

class Door:
    def __init__(self):self.trigger=None;self.gate=False;self.clear=0;self.mult=1.
    def positions(self,t,p):
        if self.trigger is None and p[1]<7.58:self.trigger=t
        u=t-(self.trigger or t)
        a=1.56*(ease(u/.56)-ease((u-2.75)/1.1))
        x=-.62+min(3.47,max(0.,u-.28)*2.19)
        y=6.718-1.83*ease((u-1.60)/1.75)
        return np.array([x,y]),a
    def brake(self,a,runner,p):
        # Stop on opening within the path ahead, only clear when the pedestrian is moving away.
        if a>.035 and runner[0]<2.81 and p[1]>6.5:self.gate=True
        if self.gate and runner[0]>=2.81 and runner[1]<6.36:self.gate=False
        self.mult=np.clip(self.mult+(-.035 if self.gate else .023),0.,1.)
        return self.gate,self.mult
