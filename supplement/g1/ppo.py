from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg,RslRlMLPModelCfg,RslRlPpoAlgorithmCfg
@configclass
class PPO(RslRlOnPolicyRunnerCfg):
    device='cuda:0'
    experiment_name='g1_espresso'
    num_steps_per_env=48
    max_iterations=300
    save_interval=25
    actor=RslRlMLPModelCfg(hidden_dims=[64,64],activation='elu',obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.5))
    critic=RslRlMLPModelCfg(hidden_dims=[64,64],activation='elu',obs_normalization=False)
    algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.2,
        entropy_coef=.003,num_learning_epochs=5,num_mini_batches=4,learning_rate=.001,schedule='adaptive',
        gamma=.99,lam=.95,desired_kl=.01,max_grad_norm=1.)
