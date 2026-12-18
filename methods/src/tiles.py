"""Material randomization in the west aisle. No hidden dynamics applied to the robot."""
from lab import *
def tile_cfg(j):
    a,b=((.95,.86) if j<=5 else ((.096,.064) if j==6 else (.155,.104)))
    wet=j>5
    return RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Tile'+str(j),
        spawn=sim.CuboidCfg(size=(.72,.72,.12),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                mass_props=sim.MassPropertiesCfg(mass=55.),collision_props=sim.CollisionPropertiesCfg(contact_offset=.002,rest_offset=0.),
                physics_material=sim.RigidBodyMaterialCfg(static_friction=a,dynamic_friction=b,restitution=0.,friction_combine_mode='min' if wet else 'average')),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.14+.72*(j%2),4.38+.72*(j//2),-.06) if not wet else (-2.,j-5.,-1.)))
@configclass
class Variable(Room):
    twin=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Twin',spawn=sim.UsdFileCfg(usd_path=str(A/'VariableRoom.usda')))
    tile0=tile_cfg(0)
    tile1=tile_cfg(1)
    tile2=tile_cfg(2)
    tile3=tile_cfg(3)
    tile4=tile_cfg(4)
    tile5=tile_cfg(5)
    watery=tile_cfg(6)
    damp=tile_cfg(7)
def wet_tiles(e,v,w):
    # Integer slots in [0..5], -1 = park below floor outside room. No double coverage.
    slot=T([[1.14+.72*(j%2),4.38+.72*(j//2),-.06] for j in range(6)]+[[-2.,1.,-1.],[-2.,2.,-1.]])
    if ((v==w)&(v>=0)).any():raise ValueError('duplicate slot')
    q=heading(e.zeros)
    def put(obj,i):
        e.scene[obj].write_root_pose_to_sim_index(root_pose=torch.cat((slot[i]+e.origins,q),1))
    for k in range(6):put('tile'+str(k),torch.where(v==k,6,torch.where(w==k,7,k)))
    put('watery',torch.where(v<0,6,v))
    put('damp',torch.where(w<0,7,w))
    return slot[torch.where(v<0,6,v)],slot[torch.where(w<0,7,w)]
def variable(n,fn,*args,cls=Variable,seed=44):
    cfg=Cfg();cfg.seed=seed
    cfg.scene=cls(num_envs=n,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    if os.environ.get('BODY','1')=='1':cfg.scene.robot.spawn.usd_path=str(A/'WholeBody.usda')
    print('ACTOR_FILE',cfg.scene.robot.spawn.usd_path)
    with launch_simulation(cfg):
        e=Coffee(cfg)
        try:
            with torch.no_grad():fn(e,*args)
        finally:e.close()
def probe(e):
    z=e.zeros
    qp=e.begin(base=stack(z+4.842,z+10.575,z+.727),cups=[(1.14,4.167,.0411),(.98,4.167,.0411),(1.29,4.167,.0411)])
    n=e.n;idx=torch.arange(n,device=D)
    wet_tiles(e,torch.where(idx%3==1,0,-1),torch.where(idx%3==2,0,-1))
    for o in e.cups:o.write_root_velocity_to_sim_index(root_velocity=stack(z,z+.72,z,z,z,z))
    e.sim.forward()
    rows=[]
    for j in range(48):
        rows.append(torch.stack([e.cup(k) for k in range(3)],1))
        e.tick(qp)
    a=torch.stack(rows).cpu().numpy()
    np.save('../records/tiles.npy',a)
    for k in range(3):
        v=a[-1,k::3,:,1]-a[0,k::3,:,1]
        print('MATERIAL',k,np.percentile(v,[0,50,100]).round(4),a[-1,k::3,:,2].mean(),flush=True)
if __name__=='__main__':variable(24,probe)
