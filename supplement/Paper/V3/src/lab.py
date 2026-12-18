"""Isaac Lab 3 environment. All controlled joints are force-limited PD drives.
Root and object state writes are confined to reset. Outside reset only exogenous
human, chair and door actors can be prescribed by the scenario generator.
"""
from pathlib import Path
import numpy as np,torch,math,os,json,time
from isaaclab.app import launch_simulation
from isaaclab.envs import DirectRLEnvCfg,DirectRLEnv
from isaaclab.assets import AssetBaseCfg,ArticulationCfg,RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg as PD
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass,replace
from isaaclab_assets.robots.unitree import G1_MINIMAL_CFG
from isaaclab_physx.physics import PhysxCfg
import isaaclab.sim as sim
BASE=Path(__file__).resolve().parents[1];A=BASE/'assets';OLD=BASE.parent/'g1'
BOT=replace(G1_MINIMAL_CFG,prim_path='{ENV_REGEX_NS}/Robot')
BOT.spawn.usd_path=str(A/'G1Reach.usda')
BOT.spawn.activate_contact_sensors=False
BOT.spawn.articulation_props[0].solver_position_iteration_count=int(os.environ.get('ITERS','12'))
BOT.spawn.articulation_props[0].solver_velocity_iteration_count=4
BOT.init_state.joint_pos={k:v for k,v in BOT.init_state.joint_pos.items() if k not in ['right_one_joint','right_two_joint']}
BOT.init_state.joint_pos.update({'right_inner_joint':.054,'right_outer_joint':-.054})
BOT.actuators['arms'].joint_names_expr=[x.replace('.*_', 'left_') for x in BOT.actuators['arms'].joint_names_expr]
BOT.actuators['arms'].armature={'left_.*':.004}
BOT.actuators['reach']=PD(joint_names_expr=['right_(shoulder|elbow)_.*'],joint_effort_limit=58,stiffness=850.,damping=37.,armature=.025)
BOT.actuators['wrist']=PD(joint_names_expr=['right_wrist_.*'],joint_effort_limit=20,stiffness=410.,damping=9.,armature=.009)
BOT.actuators['pinch']=PD(joint_names_expr=['right_(outer|inner)_joint'],joint_effort_limit=42,stiffness=2600.,damping=16.,armature=.02)
def cup(name,pos):
    return RigidObjectCfg(prim_path='{ENV_REGEX_NS}/'+name,
        spawn=sim.UsdFileCfg(usd_path=str(A/'PaperCup.usda'),
           rigid_props=sim.RigidBodyPropertiesCfg(linear_damping=.01,angular_damping=.06,max_depenetration_velocity=.6,solver_position_iteration_count=12,solver_velocity_iteration_count=4)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos))
def movable(name,pos,size,weight):
    opts=dict(rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),mass_props=sim.MassPropertiesCfg(mass=weight),
              collision_props=sim.CollisionPropertiesCfg(contact_offset=.002,rest_offset=0.))
    return RigidObjectCfg(prim_path='{ENV_REGEX_NS}/'+name,
        spawn=sim.CapsuleCfg(radius=size[0],height=size[1],**opts) if len(size)==2 else sim.CuboidCfg(size=size,**opts),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos))
# Cup dimensions and calibration points in metres.
START=(4.842,10.648,.742);TRAY=(5.001,11.055,.8425)
LEFT=(4.795,10.981,.7815);RIGHT=(5.213,10.981,.7815)
@configclass
class Room(InteractiveSceneCfg):
    twin=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Twin',spawn=sim.UsdFileCfg(usd_path=str(A/'TrainingRoom.usdc')))
    robot=BOT
    panel=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Panel',spawn=sim.UsdFileCfg(usd_path=str(OLD/'Controls.usda')),
        init_state=ArticulationCfg.InitialStateCfg(pos=(5.001,11.018,.992),joint_pos={'.*':0.}),
        actuators={'spring':PD(joint_names_expr=['.*_slide'],stiffness=42.,damping=1.45,joint_effort_limit=4.)})
    lid=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Hopper',spawn=sim.UsdFileCfg(usd_path=str(A/'Hopper.usda')),
        init_state=ArticulationCfg.InitialStateCfg(pos=(5.001,11.060,1.139),joint_pos={'.*':0.}),
        actuators={'spring':PD(joint_names_expr=['lid_joint'],stiffness=17.,damping=2.,joint_effort_limit=4.)})
    mug=cup('Mug',TRAY)
    rinse=cup('Rinse',RIGHT)
    spare=cup('Spare',LEFT)
    seat=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Seat',spawn=sim.UsdFileCfg(usd_path=str(A/'S04.usda'),
        rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.89,2.121,0.)))
    person=movable('Person',(-1.,6.,.86),(.254,1.205),69.)
    other=movable('Other',(-1.,4.,.86),(.24,1.18),63.)
    door=movable('Door',(.068,6.695,1.018),(.043,.856,2.025),28.)
SUB=int(os.environ.get('SUB','4'))
@configclass
class Cfg(DirectRLEnvCfg):
    scene=Room(num_envs=1,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    sim=sim.SimulationCfg(dt=.02/SUB,render_interval=SUB,physics=PhysxCfg(friction_offset_threshold=.002,friction_correlation_distance=.01),device='cuda:0')
    decimation=SUB
    action_space=34
    observation_space=8
    state_space=0
    seed=42
    episode_length_s=200.
G1_NAMES=[n+'_joint' for n in ('left_hip_pitch right_hip_pitch torso left_hip_roll right_hip_roll left_shoulder_pitch right_shoulder_pitch left_hip_yaw right_hip_yaw left_shoulder_roll right_shoulder_roll left_knee right_knee left_shoulder_yaw right_shoulder_yaw left_ankle_pitch right_ankle_pitch left_elbow_pitch right_elbow_pitch left_ankle_roll right_ankle_roll left_elbow_roll right_elbow_roll left_five left_three left_zero right_five right_three right_zero left_six left_four left_one right_six right_four right_one left_two right_two').split()]
ARM=['right_'+n+'_joint' for n in 'shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_roll wrist_pitch wrist_yaw outer inner'.split()]
D='cuda:0'
def T(x):return torch.as_tensor(x,dtype=torch.float32,device=D)
def ids(x):return torch.as_tensor(x,dtype=torch.long,device=D)
def stack(*args):return torch.stack(args,-1)
def yawof(p):
    x,y,z,w=p[...,-4:].unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def heading(x):return stack(x*0,x*0,torch.sin(x*.5),torch.cos(x*.5))
def actor():
    model=torch.nn.Sequential(torch.nn.Linear(123,256),torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,128),torch.nn.ELU(),torch.nn.Linear(128,37))
    params=torch.load(next(OLD.glob('Isaac-Velocity*.pt')),weights_only=True,map_location='cpu')['actor_state_dict']
    model.load_state_dict({k[4:]:v for k,v in params.items() if k.startswith('mlp.')})
    return model.to(D).requires_grad_(False).eval()
class Coffee(DirectRLEnv):
    def __init__(self,cfg,**kw):
        super().__init__(cfg,**kw)
        self.b=b=self.scene['robot']
        self.a=b.data;self.n=self.num_envs
        self.default=b.data.default_joint_pos.torch.clone()
        self.origins=self.scene.env_origins
        self.act=actor()
        self.prev=torch.zeros((self.n,37),device=D)
        self.zeros=self.prev[:,0]*0
        self.map=ids([b.joint_names.index(t) if t in b.joint_names else 0 for t in G1_NAMES])
        self.rev=ids([G1_NAMES.index(t) if t in G1_NAMES else 0 for t in b.joint_names])
        self.mask=T([(t in b.joint_names and t not in ARM) for t in G1_NAMES])
        self.ri=ids([b.joint_names.index(x) for x in ARM])
        self.ti=b.body_names.index('torso_link');self.pi=b.body_names.index('right_wrist_yaw_link')
        self.fingers=[b.body_names.index('right_'+k+'_link') for k in ('outer','inner')]
        self.cups=[self.scene[x] for x in ['mug','rinse','spare']]
        self.frame=0
        print('READY',self.n,b.joint_names,self.scene['panel'].joint_names,flush=True)
    def _reset_idx(self,idx):
        super()._reset_idx(idx)
        # Environment is reset explicitly between trials, never on failure.
        self.prev.zero_()
    def begin(self,base=None,yaw=None,arm=None,cups=None,leg=None):
        self.reset()
        z=self.zeros;n=self.n
        def tile(x):return T(x).expand(n,-1).contiguous()
        p=tile(START if base is None else base)
        q=heading(z+(math.pi/2 if yaw is None else yaw))
        self.b.write_root_pose_to_sim_index(root_pose=torch.cat((p+self.origins,q),1))
        self.b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n,6,device=D))
        qp=self.default.clone() if leg is None else leg.clone()
        if arm is not None:qp[:,self.ri]=tile(arm)
        self.b.write_joint_position_to_sim_index(position=qp)
        self.b.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qp))
        for o,v in zip(self.cups,[TRAY,RIGHT,LEFT] if cups is None else cups):
            a=tile(v)
            pos=a[:,:3]+self.origins
            rot=heading(z) if a.shape[1]==3 else a[:,3:]
            o.write_root_pose_to_sim_index(root_pose=torch.cat((pos,rot),1))
            o.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n,6,device=D))
        for name in ('panel','lid'):
            o=self.scene[name];x=o.data.default_joint_pos.torch*0
            o.write_joint_position_to_sim_index(position=x)
            o.write_joint_velocity_to_sim_index(velocity=x)
            o.set_joint_position_target_index(target=x)
        self.targets=qp.clone();self.prev.zero_();self.frame=0
        self.sim.forward()
        return qp
    def _pre_physics_step(self,actions):self.targets=actions
    def _apply_action(self):self.b.set_joint_position_target_index(target=self.targets)
    def _get_observations(self):return {'policy':self.a.root_link_pose_w.torch}
    def _get_dones(self):return self.zeros.bool(),self.zeros.bool()
    def _get_rewards(self):return self.zeros
    def local(self,p):return torch.cat((p[...,:3]-self.origins,p[...,3:]),-1)
    def body(self,i):return self.local(self.a.body_link_pose_w.torch[:,i,:])
    def base(self):return self.local(self.a.root_link_pose_w.torch)
    def cup(self,i=0):return self.local(self.cups[i].data.root_link_pose_w.torch)
    def walk(self,cmd):
        a=self.a
        obs=torch.cat((a.root_link_lin_vel_b.torch,a.root_link_ang_vel_b.torch,a.projected_gravity_b.torch,cmd,
            (a.joint_pos.torch-self.default).index_select(1,self.map)*self.mask,
            a.joint_vel.torch.index_select(1,self.map)*self.mask,self.prev*self.mask),1)
        self.prev=self.act(obs)
        return self.default+.5*self.prev.index_select(1,self.rev)
    def tick(self,targets):
        self.step(targets);self.frame+=1
def launch(n,func,*args,seed=42):
    cfg=Cfg();cfg.seed=seed
    cfg.scene=Room(num_envs=n,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    with launch_simulation(cfg):
        e=Coffee(cfg)
        try:
            with torch.no_grad():func(e,*args)
        finally:e.close()
