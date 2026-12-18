"""Map-based approach, G1 velocity adapter and desk placement servo."""
from kitchen import *
def clamp01(x):return x.clamp(0.,1.)
def ease(x):
    t=clamp01(x)
    return t*t*(3.-2.*t)
def mix(a,b,u):
    if u.ndim<a.ndim:u=u[:,None]
    return a+(b-a)*u
PATH=[[4.51,9.68],[4.43,8.51],[4.28,7.95],[3.80,7.68],[3.11,7.50],
      [1.90,6.05],[1.74,5.45],[1.77,4.46],[1.68,4.02],[1.22,3.46],
      [1.19,2.27],[1.51,1.79],[2.30,1.59],[2.86,1.50],[3.071,1.356],[3.074,1.105]]
GOAL=(2.914,.679,.781)
class Nav:
    def __init__(self,e,g,reach=.403,gap=PINCH):
        self.e=e;self.z=z=e.zeros
        self.route=T(PATH)
        self.u=stack(z,z,z)
        self.i=z.long()
        self.c=Carry(e,g)
        self.arrival=z-1.
        self.dock=z-1.
        self.ref=g[:,:3].clone()
        self.a=yawof(g[:,3:7])
        self.reach=reach;self.gap=gap
    def guide(self,t,speed=.41,side=.11,back=-.24):
        b=self.e.base()
        z=self.z
        theta=yawof(b)
        xy=b[:,:2];r=self.route[self.i,:]-xy
        last=len(self.route)-1
        dst=r.norm(dim=1)
        if t>5.:
            self.i=torch.minimum(self.i+(dst<torch.where(self.i>=last-2,.167,.27)).long(),self.i*0+last)
        r=self.route[self.i,:]-xy;d=r.norm(dim=1)
        err=wrap(torch.atan2(r[:,1],r[:,0])-theta)
        turn=(2.05*err).clamp(-.775,.775)
        vx=(d*1.72).minimum(z+speed)*err.cos().clamp_min(0).square()
        if t<6.:
            start=stack(z+back*(1-smooth((t-1.25)/.65))+.27*smooth((t-5.75)/1.4),
                        z+side*smooth((t-1.25)/.6)*(1-smooth((t-4.25)/1.1)),
                        z+.78*smooth((t-1.2)/.75) if t<4.75 else (-1.9*wrap(theta+1.63)).clamp(-.76,.76))
            return start
        if t<7.5:vx=vx*smooth((t-5.75)/1.4)
        # Align to a stance facing the open section of desk D02.
        end=self.i>=last
        diff=self.route[-1]-xy
        dyaw=wrap(-math.pi/2-theta)
        du=stack((1.45*(diff[:,0]*theta.cos()+diff[:,1]*theta.sin())).clamp(-.13,.235),
                 (1.28*(diff[:,1]*theta.cos()-diff[:,0]*theta.sin())).clamp(-.16,.16),
                 (2.08*dyaw).clamp(-.72,.72))
        self.dock=torch.where(end&(self.dock<0),z+t,self.dock)
        lock=end&(self.arrival<0)&(dyaw.abs()<.225)&(diff[:,1].abs()<.058)&(diff[:,0].abs()<.075)&(t-self.dock>.6)
        self.arrival=torch.where(lock,z+t,self.arrival)
        return torch.where(end[:,None],du,stack(vx,z,turn))
    def target(self,t,cmd,offset=None,pre=None):
        e=self.e;z=self.z
        self.u=cmd
        # Retreat above both cups on the counter, then blend to transport height.
        high=getattr(self,'departure',.904)
        h=.833+(high-.833)*(1.-smooth((t-4.1)/1.35))
        self.ref,self.a=self.c.guide(t,h=h,reach=self.reach)
        if offset is not None:self.ref=self.ref+offset
        elapsed=torch.where(self.arrival<0,z-10,t-self.arrival)
        reaching=ease((elapsed-.35)/1.05)
        lift=ease((elapsed-1.55)/.85)
        opening=ease((elapsed-2.64)/.50)
        up=ease((elapsed-3.40)/.88)
        withdraw=ease((elapsed-4.35)/.81)
        target=stack(z+GOAL[0],z+GOAL[1]+.002+.118*withdraw,z+.866-.077*lift+.115*up)
        if hasattr(self,'landing'):
            target,opening=self.landing.profile(self,t,elapsed,lift,up,withdraw)
        ref=mix(self.ref,target,reaching)
        yaw=self.a+wrap(z-math.pi/2-self.a)*reaching
        gap=self.gap+((self.landing.width if hasattr(self,'landing') else OPEN)-self.gap)*opening
        qp=e.walk(cmd)
        qp[:,e.ri]=self.c.q(ref,yaw,gap)
        return qp,ref,gap
def extraction(e,base):
    z=e.zeros
    q=ik(torch.cat((base,heading(z+math.pi/2)),1),goal(e,route[0][1:4]))
    qp=e.begin(base=base,arm=q,cups=[TRAY,NEW,USED])
    legs(e,1400,64)
    for j in range(250):
        g=path(j*.02,route)
        a=goal(e,g[:3],g[3])
        qp[:,e.ri]=ik(e.body(e.ti),a)
        e.tick(qp)
    legs(e,None)
    return a
def main(e):
    import itertools
    params=list(itertools.product([.34,.41,.49],[.065,.11],[.395,.404],[10.563,10.575,10.585,10.593]))
    speed,side,r,y=T(params).T
    z=e.zeros
    p=stack(z+4.842,y,z+.727)
    s=time.time()
    g=extraction(e,p)
    nav=Nav(e,g,r)
    data=[]
    for j in range(2850):
        t=j*.02
        cmd=nav.guide(t,speed,side)
        qp,ref,gap=nav.target(t,cmd)
        b=e.base();cup=e.cup();hand=grip(e.body(e.pi))
        data.append(torch.cat((b,hand,cup,cmd,ref,stack(nav.i,nav.arrival,nav.dock),e.a.joint_pos.torch[:,e.ri]),1))
        if j%100==0:
            vals=torch.cat((b[:,:3],yawof(b)[:,None],cup[:,:3],cmd,stack(nav.i,nav.arrival)),1)
            print('ROUTE',j,*(vals[21].cpu().numpy().round(3)),int((b[:,2]>.53).sum()),float(nav.i.float().mean()),round(time.time()-s,1),flush=True)
            if j%500==0 or j>2350:np.savez('../records/nav.npz',a=torch.stack(data).cpu().numpy(),cfg=params)
        e.tick(qp)
    np.savez('../records/nav.npz',a=torch.stack(data).cpu().numpy(),cfg=params)
if __name__=='__main__':launch(48,main)
