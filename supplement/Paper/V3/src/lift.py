from stance import *
from kin import *
def goal(e,pos,gap=.054):
    n=e.n
    a=e.zeros
    return torch.cat((T(pos).expand(n,-1),heading(a+math.pi/2),stack(a+gap,a)),1)
def path(t,x):
    a=x[0]
    for b in x[1:]:
        if t<=b[0]:
            u=max(0,min(1,(t-a[0])/(b[0]-a[0])));u=u*u*(3-2*u)
            return np.array(a[1:])*(1-u)+np.array(b[1:])*u
        a=b
    return np.array(a[1:])
route=[(0,5.001,10.939,.842,.054),(1,5.001,10.939,.842,.054),(2,5.001,11.055,.842,.054),
       (2.3,5.001,11.055,.842,.054),(2.65,5.001,11.055,.842,.023),(3,5.001,11.055,.842,.023),
       (3.42,5.001,11.055,.856,.023),(4.5,5.001,10.959,.856,.023),(5,5.001,10.959,.86,.023),(12,5.001,10.959,.86,.023),(12.45,5.001,10.959,.86,.054)]
def main(e):
    np.set_printoptions(suppress=True,linewidth=250,precision=4)
    z=e.zeros
    y=T([10.555,10.565,10.575,10.585,10.595,10.605,10.615,10.625])
    p=stack(z+4.842,y,z+.727)
    q=ik(torch.cat((p,heading(z+math.pi/2)),1),goal(e,route[0][1:4]))
    qp=e.begin(base=p,arm=q)
    legs(e,1400,64)
    data=[]
    for j in range(651):
        g=path(j*.02,route)
        a=goal(e,g[:3],g[3])
        torso=e.body(e.ti)
        q=ik(torso,a)
        qp[:,e.ri]=q
        hand=grip(e.body(e.pi));cup=e.cup();base=e.base()
        if j in [0,50,100,148,175,225,300,500,600,645]:
            print('FRAME',j,'\n',torch.cat((base[:,:3],hand[:,:3],cup[:,:3],cup[:,3:6],e.a.joint_pos.torch[:,e.ri[-2:]],q[:,3:4]),1).cpu().numpy())
        data.append(torch.cat((base,torso,hand,cup,e.a.joint_pos.torch[:,e.ri],q,a),1))
        e.tick(qp)
    np.save('../records/lift.npy',torch.stack(data).cpu().numpy())
if __name__=='__main__':launch(8,main)
