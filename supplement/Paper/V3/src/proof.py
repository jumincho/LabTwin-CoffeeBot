"""Pre-registered release controls. Object and arm poses below come straight from PhysX."""
from nav import *
from isaaclab.sensors import ContactSensorCfg
import argparse
def watch(prim,filters=(),friction=True):
    return ContactSensorCfg(prim_path='{ENV_REGEX_NS}/'+prim,history_length=0,force_threshold=.02,
           filter_prim_paths_expr=['{ENV_REGEX_NS}/'+x for x in filters],track_friction_forces=friction,
           max_contact_data_count_per_prim=64)
@configclass
class MeterRoom(Room):
    inner=watch('Robot/right_inner_link',['Mug'])
    outer=watch('Robot/right_outer_link',['Mug'])
    support=watch('Mug',[],False)
def make(n,fn,*args,seed=44):
    cfg=Cfg();cfg.seed=seed
    cfg.scene=MeterRoom(num_envs=n,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    cfg.scene.robot.spawn.activate_contact_sensors=True
    cfg.scene.mug.spawn.activate_contact_sensors=True
    with launch_simulation(cfg):
        e=Coffee(cfg)
        try:
            with torch.no_grad():fn(e,*args)
        finally:e.close()
def mass(o,value):
    v=value.contiguous().reshape(-1,1)
    o.set_masses_index(masses=v)
    o.set_inertias_index(inertias=T([.0000148,0,0,0,.0000148,0,0,0,.0000112])[None,None,:]*(v[:,:,None]/.014))
def value(a):
    return a.torch if hasattr(a,'torch') else a
def contact(e):
    parts=[]
    for tag in ('outer','inner'):
        a=e.scene[tag].data
        for name in ('normal_force_matrix_w','friction_force_matrix_w'):
            v=value(getattr(a,name))
            parts.append(v.reshape(e.n,-1,3).sum(1))
    return torch.cat(parts,1)
def bodies(e):
    state=e.a.body_link_pose_w.torch.clone()
    state[:,:,:3]-=e.origins[:,None,:]
    return state
def header(e):
    return dict(joint_names=e.b.joint_names,body_names=e.b.body_names,hz=50,keys=e.scene['panel'].joint_names)
def record(e):
    return dict(body=bodies(e),joints=e.a.joint_pos.torch.clone(),cups=torch.stack([e.cup(i) for i in range(3)],1),
                panel=keyread(e),finger=contact(e))
def test(e):
    z=e.zeros
    p=stack(z+4.842,z+10.582,z+.727)
    q=ik(torch.cat((p,heading(z+math.pi/2)),1),goal(e,route[0][1:4]))
    qp=e.begin(base=p,arm=q,cups=[TRAY,NEW,USED])
    legs(e,1400,64)
    mass(e.cups[0],z+.205)
    print('SENSORS',list(e.scene.sensors.keys()),[k for k in dir(e.scene['inner'].data) if 'force' in k and k[0]!='_'])
    data=[]
    for j in range(430):
        t=(j-250)*.02
        if j<250:
            g=path(j*.02,route)
            a=goal(e,g[:3],g[3])
            a[2,7]=.054
            qp[:,e.ri]=ik(e.body(e.ti),a)
        else:
            if j==250:
                legs(e,None);n=Nav(e,a)
            n.gap=T([.023,.023+.031*smooth((t-1.2)/.20),.054])
            qp,ref,gap=n.target(t,n.guide(t))
        e.tick(qp)
        data.append(record(e))
        if j%50==0:
            print('PROOF',j,e.cup()[:,2].cpu().numpy().round(3),contact(e)[0].cpu().numpy().round(3),flush=True)
    np.savez_compressed('../records/proof.npz',**header(e),**{k:torch.stack([f[k] for f in data]).cpu().numpy() for k in data[0]})
if __name__=='__main__':make(3,test)
