from lift import *
def wrap(y):return torch.atan2(y.sin(),y.cos())
def sat(x):return min(1.,max(0.,x))
def smooth(x):x=sat(x);return x*x*(3.-2*x)
def limitvec(v,s):
    return v*(s/v.norm(dim=1,keepdim=True).clamp(min=s))
class Carry:
    def __init__(self,e,g):
        self.e=e;self.yaw=yawof(g[:,3:7]);self.ref=g[:,:3].clone();self.v=self.ref*0
        self.prev=None
    def guide(self,t,h=.833,reach=.389,lateral=.176):
        e=self.e
        b=e.base();a=yawof(b)
        self.yaw=self.yaw+.16*wrap(a-self.yaw)
        x,y=b[:,0],b[:,1]
        ris=smooth(t/.85)
        r=.361+(reach-.361)*ris
        l=.159+(lateral-.159)*ris
        raw=stack(x+r*self.yaw.cos()+l*self.yaw.sin(),y+r*self.yaw.sin()-l*self.yaw.cos(),e.zeros+.86+(h-.86)*ris)
        acc=(raw-self.ref)*125-self.v*22.
        self.v=self.v+limitvec(acc,4.)*.02
        self.ref=self.ref+self.v*.02
        return self.ref,self.yaw
    def q(self,ref,a,gap):
        e=self.e
        g=torch.cat((ref,heading(a),stack(e.zeros+gap,e.zeros)),1)
        return ik(e.body(e.ti),g)
def main(e):
    np.set_printoptions(suppress=True,linewidth=250,precision=4)
    z=e.zeros
    y=T([10.565,10.575,10.585,10.595]*4)
    p=stack(z+4.842,y,z+.727)
    q=ik(torch.cat((p,heading(z+math.pi/2)),1),goal(e,route[0][1:4]))
    qp=e.begin(base=p,arm=q)
    legs(e,1400,64)
    data=[]
    n=250
    hold=[.023,.023,.023,.023,.03,.03,.03,.03,.016,.016,.016,.016,.020,.020,.020,.020]
    gap=T(hold)
    for j in range(1101):
        t=(j-n)*.02;cmd=stack(z,z,z)
        if j<n:
            g=path(j*.02,route)
            a=goal(e,g[:3],g[3]);a[:,7]=.054+(gap-.054)*smooth((j-115)/17.5)
            q=ik(e.body(e.ti),a)
        else:
            if j==n:
                legs(e,None)
                c=Carry(e,a)
            ref,yaw=c.guide(t)
            q=c.q(ref,yaw,gap)
            cmd[:,0]=-.23*(1-smooth((t-1.5)/.45))+.36*smooth((t-5.8)/1.4)
            cmd[:,2]=-.73*smooth((t-1.5)/.6)*(1-smooth((t-5.25)/.6)) if t<5.85 else (-1.9*wrap(yawof(e.base())+1.76)).clamp(-.65,.65)
            qp=e.walk(cmd)
        qp[:,e.ri]=q
        hand=grip(e.body(e.pi));cup=e.cup();base=e.base()
        if j%50==0:
            vals=torch.cat((base[:,:3],yawof(base)[:,None],hand[:,:3],cup[:,:3],cup[:,3:5],e.a.joint_pos.torch[:,e.ri[-2:]]),1)
            print('FRAME',j,*vals[1].cpu().numpy().round(3),int(((cup[:,2]>.55)&((cup[:,:3]-hand[:,:3]).norm(dim=1)<.03)).sum()),flush=True)
        data.append(torch.cat((base,e.body(e.ti),hand,cup,e.a.joint_pos.torch[:,e.ri],q,cmd),1))
        e.tick(qp)
    np.save('../records/walk.npy',torch.stack(data).cpu().numpy())
if __name__=='__main__':launch(16,main)
