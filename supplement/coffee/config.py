"""Coffee delivery with NVIDIA Jetbot in LabTwin B. Isaac Lab 3.0."""
from pathlib import Path
import gymnasium as gym
import isaaclab.sim as sim
from isaaclab.assets import AssetBaseCfg,ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlMLPModelCfg,RslRlPpoAlgorithmCfg
BASE=Path(__file__).resolve().parent
TASK='LabTwin-CoffeeDelivery-Jetbot-v0'
gym.register(id=TASK,entry_point='delivery:Delivery',disable_env_checker=True,
             kwargs={'env_cfg_entry_point':'config:DeliveryCfg','rsl_rl_cfg_entry_point':'config:PPO','default_agent':'rsl_rl'})

@configclass
class Room(InteractiveSceneCfg):
    lab=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Lab',spawn=sim.UsdFileCfg(usd_path=str(BASE/'Obstacles.usdc')))
    robot=ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',spawn=sim.UsdFileCfg(usd_path=str(BASE/'Loaded.usda')),
        init_state=ArticulationCfg.InitialStateCfg(pos=(4.94,10.48,.035),joint_pos={'.*':0.}),
        actuators={'drive':ImplicitActuatorCfg(joint_names_expr=['.*_wheel_joint'],stiffness=0.,damping=1.,joint_effort_limit=1.)})

@configclass
class DeliveryCfg(DirectRLEnvCfg):
    decimation=5
    episode_length_s=55.
    action_space=2
    observation_space=12
    state_space=0
    seed=42
    sim=sim.SimulationCfg(dt=1/60,render_interval=decimation,physics=PhysxCfg(),device='cuda:0')
    scene=Room(num_envs=128,env_spacing=15.,replicate_physics=True,clone_in_fabric=True)
    curriculum=True

@configclass
class PPO(RslRlOnPolicyRunnerCfg):
    device='cuda:0'
    experiment_name='coffee_jetbot'
    num_steps_per_env=48
    max_iterations=300
    save_interval=25
    actor=RslRlMLPModelCfg(hidden_dims=[64,64],activation='elu',obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.5))
    critic=RslRlMLPModelCfg(hidden_dims=[64,64],activation='elu',obs_normalization=False)
    algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.2,
        entropy_coef=.003,num_learning_epochs=5,num_mini_batches=4,learning_rate=.001,schedule='adaptive',
        gamma=.99,lam=.95,desired_kl=.01,max_grad_norm=1.)
