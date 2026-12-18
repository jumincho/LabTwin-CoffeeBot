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
BOT.spawn.usd_path=str(BASE/'g1_minimal.usd')
BOT.spawn.activate_contact_sensors=False
@configclass
class Scene(InteractiveSceneCfg):
    lab=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Lab',spawn=sim.UsdFileCfg(usd_path=str(BASE.parent/'coffee/BrewFloor.usdc')))
    robot=BOT
@configclass
class Cfg(DirectRLEnvCfg):
    scene=Scene(num_envs=1,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    sim=sim.SimulationCfg(dt=.005,render_interval=4,physics=PhysxCfg(),device='cuda:0')
    decimation=4
    action_space=37
    observation_space=123
    state_space=0
    seed=42
    episode_length_s=65.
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
        p[:,0]=5.00;p[:,1]=10.55;p[:,5:7]=.70710678
        p[:,:3]+=self.scene.env_origins[ids]
        self.b.write_root_pose_to_sim_index(root_pose=p,env_ids=ids)
        self.b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids),6,device=self.device),env_ids=ids)
        self.b.write_joint_position_to_sim_index(position=self.default[ids],env_ids=ids)
        self.b.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.default[ids]),env_ids=ids)
        self.actions[ids]=0.
    def _pre_physics_step(self,actions):
        self.actions=actions.clone()
        self.targets=self.default+.5*self.actions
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
@torch.inference_mode()
def run(cfg):
    e=Env(cfg)
    net=actor()
    obs,_=e.reset()
    b=e.b
    data=[]
    target=0
    for i in range(2100):
        x,y,z,qx,qy,qz,qw=b.data.root_link_pose_w.torch[0].cpu().tolist()
        yaw=math.atan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
        goal=np.array(PATH[target])
        dist=np.linalg.norm(goal-[x,y])
        if dist<.26 and target<len(PATH)-1:target+=1
        a=math.atan2(goal[1]-y,goal[0]-x)-yaw
        a=math.atan2(math.sin(a),math.cos(a))
        vx=min(.57,dist*1.6)*max(0.,math.cos(a))**2
        w=np.clip(2*a,-.9,.9)
        if i<75 or target==len(PATH)-1 and dist<.15:vx=w=0.
        e.command[:,0]=float(vx);e.command[:,2]=float(w)
        obs['policy'][:,9:12]=e.command
        act=net(obs['policy'])
        obs,r,done,_,_=e.step(act)
        if done[0]:print('FALL',i);break
        data.append(b.data.body_link_pose_w.torch[0].clone())
        if i%50==0:print('POSE',i,target,np.round([x,y,z,yaw,vx,w],3))
        if target==len(PATH)-1 and dist<.15:print('ARRIVED',i);break
    if data:np.savez(BASE/'walk.npz',poses=torch.stack(data).cpu().numpy(),names=b.body_names)
    e.close()
if __name__=='__main__':
    cfg=Cfg()
    with launch_simulation(cfg):run(cfg)
