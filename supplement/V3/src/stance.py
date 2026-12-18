from lab import *
def legs(e,kp=1500,kd=70):
    if not hasattr(e,'standing'):
        e.standing=(e.a.joint_stiffness.torch.clone(),e.a.joint_damping.torch.clone())
    m=ids([j for j,n in enumerate(e.b.joint_names) if 'hip' in n or 'ankle' in n or 'knee' in n or n=='torso_joint'])
    k,d=[v.clone() for v in e.standing]
    if kp is not None:
        k[:,m]=kp;d[:,m]=kd
    e.b.write_joint_stiffness_to_sim_index(stiffness=k)
    e.b.write_joint_damping_to_sim_index(damping=d)
def test(e):
    np.set_printoptions(suppress=True,linewidth=240,precision=4)
    qp=e.begin(arm=[-.06,-.12,0,.15,0,-.09,0,-.054,.054])
    kp=T([600,900,1200,1500,1800,2100,2400,2700])[:,None]
    legs(e,kp,kp*.043)
    foot=e.b.body_names.index('right_ankle_roll_link')
    for j in range(241):
        if j in (0,20,50,100,240):
            t=e.body(e.ti);v=e.body(foot)
            print('STEP',j,'\n',torch.cat((e.base()[:,:3],t[:,3:],v[:,:3],e.body(e.pi)[:,:3]),dim=1).cpu().numpy(),flush=True)
        e.tick(qp)
if __name__=='__main__':launch(8,test)
