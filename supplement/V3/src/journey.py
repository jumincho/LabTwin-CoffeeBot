"""Continuous trial and exact-state training curriculum.

The only reset in a full trial precedes clearing the machine. Partial training
tasks start from states recorded on independent full trials, never from an
invented in-air relative grasp. No checkpoint is used to rescue a failed rollout.
"""
from dispenser import *
from servo import Servo
from nav import Nav,ease
from tiles import variable,wet_tiles
import argparse
TRAVEL=np.array([[4.51,9.68],[4.43,8.51],[4.28,7.95],[3.80,7.68],[3.11,7.50],
      [1.90,6.05],[1.52,5.45],[1.47,4.46],[1.50,4.02],[1.22,3.46],
      [1.18,2.36],[1.54,1.884],[2.32,1.644],[2.86,1.50],[3.071,1.356],[3.074,1.105]])
class Trip:
    def __init__(self,e,st,speed=.41,gain=.69,torso=0.,reach=.405):
        self.e=e;z=e.zeros
        self.nav=nav=Nav(e,st.last,reach,st.gap)
        self.speed=speed+z
        self.sm=Servo(e,gain,2.5,2.5**.5,0.,torso=torso)
        self.wave=st.brew.wave
        nav.route=T(TRAVEL)
        self.goal=nav.route[-1]
        self.fill=st.brew.fill
        self.offset=torch.zeros(e.n,3,device=D)
    def step(self,t,driver=None):
        e=self.e;nav=self.nav
        cmd=nav.guide(t,self.speed,.104)
        if driver is not None:cmd=driver(self,t,cmd)
        qp,ref,gap=nav.target(t,cmd)
        # Interpolate from relative transport to a fixed desk target.
        self.phase=torch.where(nav.arrival<0,e.zeros-10,t-nav.arrival)
        yaw=nav.a+wrap(e.zeros-math.pi/2-nav.a)*ease((self.phase-.35)/1.05)
        self.sm.command(ref+self.offset,yaw,getattr(self,"tilt",None))
        e.tick(qp)
        self.fluid=self.wave.observe(e.cup())
        self.cmd=cmd
        self.ref=ref
        self.gap=gap
    def state(self):
        e=self.e;n=self.nav
        return torch.cat((e.base(),e.a.root_com_vel_w.torch,e.a.joint_pos.torch,e.a.joint_vel.torch,e.prev,
            e.cup(),e.cups[0].data.root_com_vel_w.torch,n.c.ref,n.c.v,stack(n.c.yaw,n.i,n.gap+e.zeros),
            self.sm.previous,self.sm.vel,self.sm.goal,self.wave.u,self.wave.w,self.wave.v,
            stack(self.wave.level,self.wave.spill,self.wave.peak,self.fill,self.speed),
            e.cup(1),e.cup(2),self.cmd),1)
def initialize_from_physics(e,x,gain=.69,torso=0.,reach=.405):
    """One partial-episode reset, using a recorded checkpoint with all PD state."""
    parts=[7,6,34,34,37,7,6,3,3,3,7,7,9,2,2,3,5,7,7,3]
    (base,v,q,dq,prev,cup,cv,ref,vel,data,prevq,qv,goal0,u,w,vl,liquid,water,used,cmd)=[p.contiguous() for p in x.split(parts,dim=1)]
    # e.begin writes position, velocities and joint state once before the first control.
    e.begin(base=base[:,:3],yaw=yawof(base),leg=q,cups=[cup,water,used])
    e.b.write_root_pose_to_sim_index(root_pose=torch.cat((base[:,:3]+e.origins,base[:,3:]),1))
    e.b.write_root_velocity_to_sim_index(root_velocity=v)
    e.b.write_joint_velocity_to_sim_index(velocity=dq)
    e.cups[0].write_root_velocity_to_sim_index(root_velocity=cv)
    e.prev=prev.clone()
    level,loss,peak,fill,speed=liquid.T
    mass(e.cups[0],.145+.001*(fill-loss).relu())
    e.sim.forward()
    legs(e,None)
    dummy=type('Start',(),{})()
    dummy.last=goal0;dummy.gap=data[:,2];dummy.brew=type('Load',(),{})()
    wave=dummy.brew.wave=Wave(cup,fill)
    wave.u=u;wave.w=w;wave.v=vl;wave.level=level;wave.spill=loss.clone();wave.peak=peak.clone();wave.seen=1
    dummy.brew.fill=fill
    trip=Trip(e,dummy,speed,gain,torso,reach)
    n=trip.nav
    n.i=data[:,1].long()
    n.c.ref=ref;n.c.v=vel;n.c.yaw=data[:,0];n.a=n.c.yaw;n.u=cmd
    trip.sm.goal=goal0;trip.sm.previous=prevq;trip.sm.vel=qv
    return trip
def metrics(e,trip):
    cup=e.cup()
    return torch.cat((e.base(),grip(e.body(e.pi)),cup,trip.ref,trip.cmd,trip.fluid,
                      stack(trip.nav.i,trip.nav.arrival,trip.nav.dock,trip.gap+e.zeros)),1)
def status(label,j,e,st,st_time,trip=None):
    x=st.brew
    cup=e.cup()
    upright=e.base()[:,2]>.49
    print(label,j,round(time.time()-st_time,2),'stage',np.bincount(x.stage.cpu().numpy(),minlength=8),'fault',int(x.fault.sum()),'raised',int(x.raised.sum()),'balance',int(upright.sum()),'clear',int((x.wave.spill<.001).sum()),'desk',int(near(cup,T([2.914,.679,.781]),.05,.004).sum()),flush=True)
def build_bank(e,args):
    t0=time.time()
    net=rl.Agent.load(args.skill)
    st=Brew(e,net)
    dry=e.zeros.long()-1
    rng=np.random.default_rng(args.seed+2)
    vol=T(rng.choice([58.,60.,63.,68.,75.,80.],size=e.n))
    st.begin(*station_inputs(e.n,args.seed,args.stress),fill=vol)
    wet_tiles(e,dry,dry)
    def track(st,j):
        if j%400==0:status('BREW',j,e,st,t0)
    st.run(track)
    status('LIFT',st.steps,e,st,t0)
    speed=T(rng.uniform(.378,.46,e.n))
    trip=Trip(e,st,speed=speed)
    m=[];bank=[];clean=(st.brew.stage==7)&(~st.brew.fault)&st.brew.raised
    valid=[];train=[]
    # Store every fifth decision so different footfall phases are represented.
    for j in range(args.steps):
        t=j*.02
        trip.step(t)
        m.append(metrics(e,trip))
        clean&=(e.base()[:,2]>.50)&(e.cup()[:,2]>.69)&(trip.wave.spill<.001)
        if j%5==0:
            bank.append(trip.state())
            valid.append(clean.clone()&(trip.nav.arrival<0))
            train.append(j)
        if j%250==0 or j==args.steps-1:
            status('TRANSPORT',j,e,st,t0,trip)
            if j in (0,1000,2000,args.steps-1):
                a=torch.stack(bank).cpu().numpy()
                np.savez('../records/'+args.tag+'.npz',states=a,valid=torch.stack(valid).cpu().numpy(),frame=np.array(train),
                    history=torch.stack(m).cpu().numpy(),fill=vol.cpu().numpy(),speed=speed.cpu().numpy(),choices=torch.stack(st.log).cpu().numpy())
                print('BANK',a.shape,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--skill',default='../models/reach44/iter0150.pt')
    p.add_argument('--n',type=int,default=96);p.add_argument('--seed',type=int,default=21971)
    p.add_argument('--steps',type=int,default=2925);p.add_argument('--stress',type=float,default=1.)
    p.add_argument('--tag',default='bank')
    args=p.parse_args()
    variable(args.n,build_bank,args,seed=args.seed)
