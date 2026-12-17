"""Unitree G1 locomotion in Version B with NVIDIA's 123-input flat policy."""
from pathlib import Path
import numpy as np,torch,json,math,os
from isaaclab.app import launch_simulation
from isaaclab.envs import DirectRLEnvCfg,DirectRLEnv
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass,replace
from isaaclab_assets.robots.unitree import G1_MINIMAL_CFG
from isaaclab_physx.physics import PhysxCfg
import isaaclab.sim as sim
BASE=Path(__file__).resolve().parent
BOT=replace(G1_MINIMAL_CFG,prim_path='{ENV_REGEX_NS}/Robot')
BOT.spawn.usd_path=str(BASE/'hand.usda')
BOT.spawn.activate_contact_sensors=False
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
BOT.actuators['arms'].joint_names_expr=[name.replace('.*_', 'left_') for name in BOT.actuators['arms'].joint_names_expr]
BOT.actuators['arms'].armature={'left_.*':.004}
BOT.actuators['reach']=ImplicitActuatorCfg(joint_names_expr=['right_(shoulder|elbow)_.*'],joint_effort_limit=110,stiffness=440.,damping=22.,armature=.02)
BOT.actuators['grip']=ImplicitActuatorCfg(joint_names_expr=['right_(zero|one|two|three|four|five|six)_joint'],joint_effort_limit=12,stiffness=24.,damping=.8,armature=.001)
@configclass
class Scene(InteractiveSceneCfg):
    lab=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Lab',spawn=sim.UsdFileCfg(usd_path=str(BASE.parent/'coffee/BrewFloor.usdc')))
    robot=BOT
    panel=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Panel',spawn=sim.UsdFileCfg(usd_path=str(BASE/'Controls.usda')),
        init_state=ArticulationCfg.InitialStateCfg(pos=(5.001,11.018,.992),joint_pos={'.*':0.}),
        actuators={'spring':ImplicitActuatorCfg(joint_names_expr=['.*_slide'],stiffness=23.,damping=1.1,joint_effort_limit=3.)})
@configclass
class Cfg(DirectRLEnvCfg):
    scene=Scene(num_envs=1,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    sim=sim.SimulationCfg(dt=.005,render_interval=4,physics=PhysxCfg(),device='cuda:0')
    decimation=4
    action_space=37
    observation_space=123
    state_space=0
    seed=42
    episode_length_s=92.
class Env(DirectRLEnv):
    def __init__(self,cfg,**kw):
        super().__init__(cfg,**kw)
        self.b=self.scene['robot']
        self.command=torch.zeros(self.num_envs,3,device=self.device)
        self.actions=torch.zeros(self.num_envs,37,device=self.device)
        self.default=self.b.data.default_joint_pos.torch.clone()
        print(self.b.joint_names,self.b.body_names,flush=True)
    def _reset_idx(self,ids):
        super()._reset_idx(ids)
        p=self.b.data.default_root_pose.torch[ids].clone()
        p[:,0]=4.858;p[:,1]=10.624;p[:,2]=.736;p[:,5:7]=.70710678
        p[:,:3]+=self.scene.env_origins[ids]
        self.b.write_root_pose_to_sim_index(root_pose=p,env_ids=ids)
        self.b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids),6,device=self.device),env_ids=ids)
        self.b.write_joint_position_to_sim_index(position=self.default[ids],env_ids=ids)
        self.b.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.default[ids]),env_ids=ids)
        self.actions[ids]=0.
    def _pre_physics_step(self,actions):
        self.actions=actions.clone()
        self.targets=self.default+.5*self.actions
        if hasattr(self,'rq'):self.targets[:,self.ri]=self.rq
        if hasattr(self,'stand'):self.hold(self.stand)
    def hold(self,mask):
        ids=mask.nonzero().flatten()
        if not len(ids):return
        p=self.b.data.default_root_pose.torch[ids].clone()
        p[:,0]=4.858;p[:,1]=10.624;p[:,2]=.736;p[:,5:7]=.70710678
        p[:,:3]+=self.scene.env_origins[ids]
        self.b.write_root_pose_to_sim_index(root_pose=p,env_ids=ids)
        self.b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids),6,device=self.device),env_ids=ids)
        self.targets[ids]=self.default[ids]
        self.targets[:,self.ri]=self.rq
    def _apply_action(self):self.b.set_joint_position_target_index(target=self.targets)
    def _get_observations(self):
        a=self.b.data
        return {'policy':torch.cat((a.root_link_lin_vel_b.torch,a.root_link_ang_vel_b.torch,a.projected_gravity_b.torch,self.command,
              a.joint_pos.torch-self.default,a.joint_vel.torch,self.actions),dim=1)}
    def _get_dones(self):return (self.b.data.root_link_pos_w.torch[:,2]<.43),self.episode_length_buf>=self.max_episode_length
    def _get_rewards(self):return self.command[:,0]
def actor():
    model=torch.nn.Sequential(torch.nn.Linear(123,256),torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,128),torch.nn.ELU(),torch.nn.Linear(128,37))
    params=torch.load(next(BASE.glob('Isaac-Velocity*.pt')),weights_only=True,map_location='cpu')['actor_state_dict']
    model.load_state_dict({k[4:]:v for k,v in params.items() if k.startswith('mlp.')})
    return model.to('cuda:0').eval()
PATH=[[4.50,9.8],[4.41,8.45],[3.81,7.81],[2.94,7.42],[1.38,5.37],[1.19,3.42],[1.31,2.31],[1.74,1.71],[2.40,1.58],[3.09,1.24]]
from arm import *
from recipe import *
press=[(t,*p) for t,p,_,_ in sequence]
@torch.inference_mode()
def run(cfg):
    e=Env(cfg)
    net=actor()
    obs,_=e.reset()
    b=e.b;panel=e.scene['panel']
    data=[];switch=[]
    names=['right_'+j+'_joint' for j in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow_pitch','elbow_roll','zero','one','two','three','four','five','six']]
    e.ri=[b.joint_names.index(n) for n in names]
    q=np.array([-.9,-.35,.15,.7,0])
    bias=np.zeros(3)
    drinks=[];state=0;target=0;filled=0.;acquire=999.;arrive=999.
    cup=np.array([5.001,10.985,.833])
    raw=[];goals=[];ctrl=[];poses_c=[];state=-1;held=-1
    transfers=0;inspected=False;closed_lid=False
    coords=np.array(init);water=0;start=999;released=True
    bids=[panel.joint_names.index(k+'_slide') for k,x,z in KEYS]
    print('PANEL',bids)
    for i in range(4500):
        t=i*.02
        poses=b.data.body_link_pose_w.torch[0].cpu().numpy()
        body=lambda k:poses[b.body_names.index(k)]
        finger=body('right_four_link')
        tip=finger[:3]+Rot.from_quat(finger[3:]).apply([.043,0,0])
        base=body('torso_link')
        aim=sample(press,t)
        palm=body('right_palm_link')
        center=palm[:3]+Rot.from_quat(palm[3:]).apply(GRIP)
        buttons=panel.data.joint_pos.torch[0,bids].cpu().numpy().copy()
        pointing=10.62<t<13.45 or 31.52<t<37.95
        if held>=0:coords[held]=center
        if buttons.max()<.002:released=True
        if buttons.max()>.006 and released:
            idx=int(buttons.argmax());released=False
            print('KEY',t,idx,buttons.round(4),state,flush=True)
            if idx==0 and state==-1 and transfers==4:state=0;start=t
            if idx==1 and state==0 and transfers==10 and water>=1 and closed_lid:state=1
            if idx==2 and state==1:state=2
            if idx==3 and state==2:state=3
        water=np.clip((t-start-5.1)/3.8,0.,1.)
        if state==3:
            filled=min(1.,filled+1/150)
            if filled>=1.:state=4
        for ts,p,kind,j in sequence:
            if i==round(50*ts) and kind in ('pick','place','open','close','grasp'):
                print('EVENT',ts,kind,j,np.round(center,3),round(np.linalg.norm(center-p)*1000,1),flush=True)
                if np.linalg.norm(center-p)>.031:
                    print('OUT_OF_RANGE',t,flush=True)
                    continue
                if kind=='open' and state==0:inspected=True
                if kind=='close' and inspected:closed_lid=True
                if kind=='pick':
                    if held!=-1 or (t==23.6 and water<1) or np.linalg.norm(coords[j]-center)>.031:continue
                    held=j;transfers+=1
                if kind=='place' and held==j:coords[j]=p;held=-1;transfers+=1
        if t<42.12:
            if t>1.65:bias=np.clip(bias+.067*(aim-(tip if pointing else center)),-.035,.035)
            if i%2==0:q=solve(base,aim+bias,q,TIP if pointing else GRIP)
            close=0.
            for ts,p,kind,j in sequence:
                if kind=='pick':close=max(close,min(np.clip((t-ts)/.3,0,1),np.clip((ts+2.95-t)/.3,0,1)))
            opened=np.array([0.,-.5,-.55,.04,.12,.04,.12])
            closed=np.array([0.,-.5,-1.47,.83,1.27,.83,1.27])
            hand=opened+(closed-opened)*close
            h=max(min((t-10.65)*2.6,(13.85-t)*2.6),min((t-31.55)*2.6,(38.38-t)*2.6))
            h=np.clip(h,0,1)
            hand=hand*(1-h)+h*np.array([.12,-.92,-.62,0,0,1.22,1.20])
            alpha=np.clip((i-10)/70,0,1)
            e.rq=torch.tensor(np.r_[q,hand],device=e.device,dtype=torch.float32)*alpha+(1-alpha)*e.default[:,e.ri]
        else:
            if state<5:
                target_c=cup
                bias=np.clip(bias+.055*(target_c-center),-.032,.032)
                if i%2==0:q=solve(base,target_c+bias,q,GRIP)
                if state==4 and t>=42.28 and np.linalg.norm(center-cup)<.018:
                    state=5;acquire=t
                    print('CATCH',i,center,np.linalg.norm(center-cup),q)
                    bias*=0
            else:
                elapsed=t-acquire
                if elapsed<2.1:
                    target_c=sample([(0.,*cup),(.30,*cup),(1.46,5.025,10.80,.865),(2.1,5.04,10.78,.836)],elapsed)
                    bias=np.clip(bias+.04*(target_c-center),-.012,.012)
                    if i%2==0:q=solve(base,target_c+bias,q,GRIP)
                    from_q=q.copy()
                else:
                    u=np.clip((elapsed-2.1)/1.2,0,1)
                    q=(1-u)*from_q+u*np.array([-.40,-.18,.24,.158,.12])
                    if u>=1 and state==5:state=6
            close=np.clip((t-acquire)/.3,0,1) if state>=5 else 0.
            opened=np.array([0.,-.5,-.55,.04,.12,.04,.12])
            closed=np.array([0.,-.5,-1.47,.83,1.27,.83,1.27])
            hand=opened+(closed-opened)*close
            e.rq=torch.tensor(np.r_[q,hand],device=e.device,dtype=torch.float32)
        x,y,z,qx,qy,qz,qw=body('pelvis')
        yaw=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
        if state==6:
            goal=np.array(PATH[target])
            dist=np.linalg.norm(goal-[x,y])
            if dist<.26 and target<len(PATH)-1:target+=1
            ang=math.atan2(goal[1]-y,goal[0]-x)-yaw
            ang=math.atan2(math.sin(ang),math.cos(ang))
            vx=min(float(os.getenv('SPEED','.53')),dist*1.6)*max(0.,math.cos(ang))**2
            w=np.clip(2*ang,-.9,.9)
            if target==len(PATH)-1 and dist<.15:state=7;arrive=t;print('ARRIVED',i)
            e.command[:,0]=float(vx);e.command[:,2]=float(w)
        if state==7:
            e.command.zero_()
            if t-arrive>1.5:break
        if i%50==0:print('G',i,state,base[:3].round(3),center.round(3),np.round(q,2),flush=True)
        if state<5 and i>2200:print('MISSED');break
        obs['policy'][:,9:12]=e.command
        poses_c.append(coords.copy());raw.append([water,held,*center,*tip])
        ctrl.append(e.command[0].cpu().numpy().copy());goals.append(e.rq.ravel().cpu().numpy().copy())
        data.append(poses.copy());switch.append(buttons)
        drinks.append([state,filled,*(center if state>=5 else cup),target])
        obs['policy'][:,[j+k for j in e.ri for k in (12,49,86)]]=0.
        e.stand=torch.tensor([t<44.74],device=e.device)
        act=net(obs['policy'])
        if t<44.74:act.zero_()
        obs,r,done,_,_=e.step(act)
        if done[0]:print('FALL',i);break
    print('MAX',np.max(switch,0))
    np.savez(BASE/os.getenv('RECORD','recipe.npz'),extras=raw,objects=poses_c,control=ctrl,arm=goals,poses=data,names=b.body_names,switch=switch,drinks=drinks)
    e.close()
if __name__=='__main__':
    cfg=Cfg()
    with launch_simulation(cfg):run(cfg)
