from config import *
from isaaclab.utils import replace
BTASK='LabTwin-Brew-Deliver-v0'
gym.register(id=BTASK,entry_point='brew:Brew',disable_env_checker=True,
 kwargs={'env_cfg_entry_point':'brew_config:BrewCfg','rsl_rl_cfg_entry_point':'config:PPO','default_agent':'rsl_rl'})

def actuator(joint,k,d,f):
    return ImplicitActuatorCfg(joint_names_expr=[joint],stiffness=k,damping=d,joint_effort_limit=f)
@configclass
class Workcell(InteractiveSceneCfg):
    lab=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Lab',spawn=sim.UsdFileCfg(usd_path=str(BASE/'BrewFloor.usdc')))
    robot=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',spawn=sim.UsdFileCfg(usd_path=str(BASE/'BrewBot.usda')),
        init_state=ArticulationCfg.InitialStateCfg(pos=(5.001,10.649,.034),rot=(0.,0.,.70710678,.70710678),joint_pos={'.*':0.}),
        actuators={'drive':actuator('.*_wheel_joint',0.,1.,1.),'lift':actuator('Lift_slide',1650.,29.,25.),
                   'tray':actuator('Tray_slide',1200.,25.,12.),'push':actuator('(Select|Brew)_slide',230.,4.,3.)})
    panel=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Panel',spawn=sim.UsdFileCfg(usd_path=str(BASE/'Switches.usda')),
        init_state=ArticulationCfg.InitialStateCfg(pos=(5.001,11.018,.992),joint_pos={'.*':0.}),
        actuators={'spring':actuator('.*_slide',23.,1.1,3.)})

@configclass
class BrewCfg(DeliveryCfg):
    scene=Workcell(num_envs=8,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    episode_length_s=65.
    curriculum=False
    action_space=6
    observation_space=26
    smooth=True
