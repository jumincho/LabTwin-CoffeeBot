"""Run a frozen hand policy with live NVIDIA leg policy. No post-processing of joint positions."""
from task import *
from traffic import Events,Yield,Door
from carry import Controller,handle,angle,unit,wrap,policy,ease,ik
from isaaclab.assets import RigidObjectCfg
import argparse
# A free rigid cylinder represents the mug after opening the fingers.
@configclass
class DeliveryScene(Scene):
    mug=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/FreeCup',
        spawn=sim.CylinderCfg(radius=.034,height=.064,rigid_props=sim.RigidBodyPropertiesCfg(),
            mass_props=sim.MassPropertiesCfg(mass=.29),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(6.,6.,.032)))
@configclass
class Crossing(DeliveryScene):
    lab=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Lab',spawn=sim.UsdFileCfg(usd_path=str(BASE/'Traffic.usda')))
    person=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Pedestrian',
        spawn=sim.CapsuleCfg(radius=.27,height=1.15,rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim.MassPropertiesCfg(mass=70.),collision_props=sim.CollisionPropertiesCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.89,6.18,.85)))
    seat=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Seat',
        spawn=sim.CuboidCfg(size=(.616,.59,1.32),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim.MassPropertiesCfg(mass=85.),collision_props=sim.CollisionPropertiesCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.89,2.121,.665)))
@configclass
class Wet(Crossing):
    lab=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Lab',spawn=sim.UsdFileCfg(usd_path=str(BASE/'Wet.usda')))
    door=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Door',
        spawn=sim.CuboidCfg(size=(.043,.856,2.025),rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim.MassPropertiesCfg(mass=28.),collision_props=sim.CollisionPropertiesCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.068,6.695,1.018)))
@configclass
class DeliveryCfg(Cfg):
    scene=DeliveryScene(num_envs=1,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    episode_length_s=120.
course=np.array(PATH[:-1]+[[2.95,1.47],[3.226,1.32],[3.245,1.127]])
@torch.inference_mode()
def run(cfg,args):
    e=Env(cfg);net=actor();obs,_=e.reset()
    b=e.b;panel=e.scene['panel'];mug=e.scene['mug']
    ri=[b.joint_names.index('right_'+j+'_joint') for j in 'shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_roll zero one two three four five six'.split()]
    e.ri=ri
    demo=np.load(BASE/'recipe.npz')
    arm=demo['arm']
    ni=b.body_names.index('right_palm_link')
    ti=b.body_names.index('torso_link')
    w=policy()
    if args.no_wave:w[2:4]=0.
    grip=np.array([0.,-.5,-1.47,.83,1.27,.83,1.27])
    opened=np.array([0.,-.5,-.55,.04,.12,.04,.12])
    place=release=arrive=None;target=0;seen=[];ready=True
    alpha=0;records=[];stage=0;start=2025 if args.short else 0
    def T(vals):return torch.as_tensor(vals,dtype=torch.float32,device=e.device)
    if args.short:
        b.write_joint_position_to_sim_index(position=T(arm[start][None]),joint_ids=ri)
        e.sim.forward()
    door=Door();route=course.copy();detour=False
    scene=Events(args.late);guard=Yield();log=[]
    u=np.zeros(3);q=None
    risk=np.array(json.loads((BASE/'risk.json').read_text())['table'])
    if args.blind:risk*=0
    gate=1.;fails=0
    for i in range(start,5700):
        t=(i-2114)*.02
        def poses():return b.data.body_link_pose_w.torch[0].cpu().numpy().astype(float)
        P=poses();torso=P[ti];a=angle(torso);xy=torso[:2]
        palm=P[ni];hand=handle(palm)
        keys=panel.data.joint_pos.torch[0].cpu().numpy().copy()
        if keys.max()<.002:ready=True
        if keys.max()>.006 and ready:seen.append((i,int(keys.argmax())));ready=False
        cup=np.array([5.001,11.055,.833]);yaw=math.pi/2;wave=np.zeros(4)
        error=0.;act=np.zeros(2);sense=np.zeros((2,5));free=np.zeros(7)
        if i<=2114:
            rq=arm[i].copy()
            if i==2114:
                print('GRASP',hand,seen,flush=True)
                assert args.short or [k for j,k in seen]==[0,1,2,3]
                assert np.linalg.norm(hand-[5.001,10.985,.833])<.018
                c=Controller(cup,rq[:5],w)
        if i>=2114:
            stage=1
            if t>=3.25:
                stage=2
                if args.wet and risk[4].argmax()==2 and not args.direct and not detour and target==4 and xy[1]<6.68:
                    # On water detection, insert a lateral bypass with extra clearance for the feet.
                    route=np.vstack([course[:4],[[1.752,5.54],[1.767,4.86],[1.741,4.04],[1.24,3.49]],course[6:]])
                    print('DETOUR',i,xy,flush=True);detour=True
                while target<len(route)-1 and np.linalg.norm(route[target]-xy)<(.245 if target<9 else .145):
                    target+=1
                goal=route[target];r=goal-xy;dist=np.linalg.norm(r)
                delta=wrap(math.atan2(r[1],r[0])-a)
                if t<6.9 and a>.4:delta=-1.4
                turn=np.clip(2*delta,-.70,.70)
                vx=min(args.speed,1.6*dist)*max(0.,math.cos(delta))**2
                if target==len(route)-1 and (dist<.165 or arrive!=None):
                    if arrive is None:arrive=t;print('APPROACH',t,xy,a)
                    stage=3;delta=wrap(-np.pi/2-a)
                    turn=np.clip(1.85*delta,-.60,.60)
                    vx=np.clip(1.4*(xy[1]-1.105),-.06,.17)*max(0.,math.cos(delta))
                    if place is None and abs(delta)<.18 and t-arrive>1.3 and abs(xy[1]-1.105)<.073:
                        place=t;print('LOWER',t,xy,a,flush=True)
                    if place!=None:vx=0.;turn=0.
                u=np.array([vx,0.,turn])
            if release==None:
                if place!=None:stage=4
                q=c.step(t,torso,None if place==None else t-place)
                error=c.err;sense=c.obs;act=c.acc.copy()
                closing=ease(t/.32)
                rq=np.r_[q,opened+closing*(grip-opened)]
            else:
                stage=5
                lag=t-release
                aim=last_handle+ease(lag/.56)*np.array([-.046,.068,.091])+ease((lag-.50)/.68)*np.array([-.045,.074,.041])
                q,err=ik(torso,aim,q)
                rq=np.r_[q,grip+ease((lag-.075)/.61)*(opened-grip)]
            b.write_joint_position_to_sim_index(position=T(q[None]),joint_ids=ri[:5])
            b.write_joint_velocity_to_sim_index(velocity=T(np.zeros((1,5))),joint_ids=ri[:5])
            e.sim.forward()
            P=poses();hand=handle(P[ni])
            if release==None:
                cup,wave=c.measure(P[ni]);yaw=c.a
                error=max(error,np.linalg.norm(cup[:2]-c.request))
                if place!=None and t-place>3.40 and np.linalg.norm(c.wave.v)<.012 and np.linalg.norm(cup-[2.914,.679,.773])<.006:
                    print('RELEASE',i,cup,c.wave.v,flush=True)
                    last_handle=hand.copy();release=t
                    free=np.r_[cup,0,0,np.sin(yaw/2),np.cos(yaw/2)]
                    mug.write_root_pose_to_sim_index(root_pose=T(free[None]))
                    mug.write_root_velocity_to_sim_index(root_velocity=T(np.r_[c.wave.v,0.,0.,0.,0.][None]))
            else:
                free=mug.data.root_link_pose_w.torch[0].cpu().numpy().astype(float)
                cup=free[:3];yaw=angle(free);wave=c.wave.step(cup[:2])
            if i%100==0 or (error>.0005 and i%10==0):
                print('RUN',i,target,stage,xy.round(3),round(a,2),cup.round(3),'ik mm',round(error*1e3,3),'peak',round(c.wave.peak*1000,2),'lost',round(c.wave.loss*1e6,3),flush=True)
            if error>.012 and not args.blind and not args.direct:print('IKFAIL',i,error,torso,c.q,c.request,hand);break
        if args.traffic:
            loc=scene.locations(t,xy)
            da=0.
            if args.wet:
                loc[0],da=door.positions(t,xy)
                if args.direct:
                    da=0.;loc[0]=[-.62,6.718];loc[1]=[2.89,2.121]
                e.scene['door'].write_root_pose_to_sim_index(root_pose=T([[.068+.428*math.sin(da),6.267+.428*math.cos(da),1.018,0,0,-math.sin(da/2),math.cos(da/2)]]))
            for obj,(px,py),pz in zip([e.scene['person'],e.scene['seat']],loc,[.85,.665]):
                obj.write_root_pose_to_sim_index(root_pose=T([[px,py,pz,0,0,0,1]]))
            stop,factor=guard.react(xy,a,loc)
            if args.wet and xy[1]>4.2:
                pause,factor=door.brake(da,loc[0],xy)
                stop=3 if pause else 0
            choice=int(risk[stop].argmax())
            gate=np.clip(gate+(-.035 if choice==1 else .023),0.,1.)
            factor=gate
            log.append([*loc.ravel(),stop,factor,u[0],u[2],da,int(detour),choice])
            if stop and (len(log)==1 or log[-2][4]!=stop):print('YIELD',stop,i,xy,loc,flush=True)
            u=u*factor
        e.rq=T(rq[None]);e.command[0]=T(u)
        e.stand=torch.tensor([t<2.46],device=e.device)
        obs['policy'][:,9:12]=e.command
        obs['policy'][:,[j+k for j in ri for k in (12,49,86)]]=0.
        action=net(obs['policy'])
        if t<2.46:action.zero_()
        records.append((i,P,keys,rq,u.copy(),stage,cup,yaw,wave,hand,error,act,sense,free))
        if release!=None and t-release>=2.2:break
        obs,_,done,_,_=e.step(action)
        if done[0]:print('FALL',i);break
    result=dict(zip('step poses switch arm control stage cup yaw wave hand error act sense free'.split(),[np.array(a) for a in zip(*records)]))
    np.savez_compressed(BASE/(args.tag+'.npz'),**result,traffic=log,names=b.body_names,weights=w)
    print('END',i,stage,release,result['cup'][-1],result['wave'][-1],result['error'].max(),flush=True)
    e.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--short',action='store_true')
    parser.add_argument('--tag',default='live')
    parser.add_argument('--speed',type=float,default=.43)
    parser.add_argument('--no-wave',action='store_true')
    parser.add_argument('--traffic',action='store_true')
    parser.add_argument('--wet',action='store_true')
    parser.add_argument('--direct',action='store_true')
    parser.add_argument('--blind',action='store_true')
    parser.add_argument('--late',action='store_true')
    args=parser.parse_args()
    if args.wet:args.traffic=True
    cfg=DeliveryCfg()
    if args.traffic:cfg.scene=Crossing(num_envs=1,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    if args.wet:cfg.scene=Wet(num_envs=1,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    with launch_simulation(cfg):run(cfg,args)
