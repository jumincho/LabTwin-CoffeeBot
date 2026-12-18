"""Closed-loop Cartesian stabilization at every physics substep. PD drive targets only."""
from nav import *
def set_servo(e,k_scale,d_scale,torso_k=None):
    k,d=[v.clone() for v in e.standing]
    k[:,e.ri[:7]]*=k_scale[:,None]
    d[:,e.ri[:7]]*=d_scale[:,None]
    if torso_k is not None:
        k[:,2]=torso_k;d[:,2]=5.*(torso_k/200.).sqrt()
    e.b.write_joint_stiffness_to_sim_index(stiffness=k)
    e.b.write_joint_damping_to_sim_index(damping=d)
    return (d[:,e.ri[:7]]/k[:,e.ri[:7]])
class Servo:
    def __init__(self,e,gain=1.,p=1.,d=1.,tau=.005,scale=1.,torso=1.,acc=0.):
        self.e=e;self.dt=.02/SUB
        self.r=ids([e.ri[j].item() for j in range(7)])
        self.gain=gain+e.zeros;self.torso=torso+e.zeros
        self.ratio=set_servo(e,e.zeros+p,e.zeros+d)
        self.adv=(e.zeros+scale)*self.dt
        self.tau=(self.dt/(self.dt+tau+e.zeros))[:,None]
        self.acc=(e.zeros+acc)[:,None]
        self.yaw=yawof(e.base())
        self.ref=grip(e.body(e.pi))[:,:3].clone()
        self.goal=torch.cat((self.ref,heading(self.yaw),stack(e.zeros+PINCH,e.zeros)),1)
        self.previous=ik(e.body(e.ti),self.goal)[:,:7].clone()
        self.vel=torch.zeros_like(self.previous)
        self.sub=0
        self.calls=0
        e._apply_action=self.step
    def command(self,ref,yaw,tilt=None):
        self.sub=0
        t=heading(yaw)
        if tilt is not None:t=qmul(tilt,t)
        self.endpoint=torch.cat((ref,t,self.goal[:,7:]),1)
        flip=(self.endpoint[:,3:7]*self.goal[:,3:7]).sum(-1,keepdim=True)<0
        self.endpoint[:,3:7]*=(1.-2.*flip.float())
        self.dx=(self.endpoint-self.goal)/SUB
    def step(self):
        e=self.e;sub=self.sub
        self.goal=self.goal+self.dx if sub!=SUB-1 else self.endpoint
        qi=ik(e.body(e.ti),self.goal)[:,:7]
        ff=((qi-self.previous)/self.dt).clamp(-13.,13.)
        prev=self.vel
        self.vel=prev+(ff-prev)*self.tau
        v=self.vel
        pre=v*(self.gain[:,None]*self.ratio+self.adv[:,None])+self.acc*(v-prev)
        qdrive=qi+pre.clamp(-.36,.36)
        e.targets[:,self.r]=qdrive
        if sub==0:e.targets[:,2]*=self.torso
        e.b.set_joint_position_target_index(target=e.targets)
        self.previous=qi
        self.sub+=1;self.calls+=1
    def stop(self):
        self.e._apply_action=Coffee._apply_action.__get__(self.e)
        legs(self.e,None)
def test(e):
    import itertools
    params=list(itertools.product([.0,.6,1.,1.26],[1.,2.5,4.],[.0,.007],[1.,.32,.0],[10.572,10.581]))
    gain,p,tau,torso,y=T(params).T
    z=e.zeros
    states=[];t0=time.time()
    b0=stack(z+4.842,y,z+.727)
    g=extraction(e,b0)
    nav=Nav(e,g,.403)
    srv=Servo(e,gain,p,p.sqrt(),tau,torso=torso)
    print('SERVO',e._physics_handles_decimation,time.time()-t0,flush=True)
    for j in range(860):
        t=j*.02
        cmd=nav.guide(t,.39,.11)
        qp,ref,gap=nav.target(t,cmd)
        srv.command(ref,nav.a)
        states.append(torch.cat((e.base(),e.body(e.ti),grip(e.body(e.pi)),e.cup(),ref,cmd,e.a.joint_pos.torch[:,e.ri]),1))
        e.tick(qp)
        if j%100==0:
            print('S',j,srv.calls,int((e.base()[:,2]>.5).sum()),int((e.cup()[:,2]>.65).sum()),e.cup()[79,:3].cpu().numpy(),round(time.time()-t0,1),flush=True)
            if j%300==0 and j:np.savez('../records/servo.npz',a=torch.stack(states).cpu().numpy(),cfg=params)
    np.savez('../records/servo.npz',a=torch.stack(states).cpu().numpy(),cfg=params)
if __name__=='__main__':launch(144,test)
