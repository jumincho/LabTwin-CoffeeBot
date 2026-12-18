"""Negative controls, all slots start docked and empty."""
import torch,gymnasium as gym
from brew_config import BrewCfg,BTASK
from isaaclab.app import launch_simulation
cfg=BrewCfg()
cfg.scene.num_envs=4
with launch_simulation(cfg):
    env=gym.make(BTASK,cfg=cfg)
    obs,_=env.reset()
    r=env.unwrapped
    for i in range(125):
        act=r.sequence(torch.zeros((4,2),device=r.device))
        # 0 no buttons, 1 brew only, 2 select only, 3 complete sequence
        act[0,4:]=-1
        act[1,4]=-1
        act[1,5]=1 if 62<=i<88 else -1
        act[2,5]=-1
        obs,rew,done,time,_=env.step(act)
        assert not (done|time).any()
    print('BUTTON_TEST',r.events,r.fill,r.phase)
    assert r.events[1,1]>.006 and r.events[2,0]>.006
    assert r.fill.tolist()==[0,0,0,1] and r.phase.tolist()==[0,0,2,4]
    assert not r.prepared.any()
    # Egress without brewing must never count as success.
    print('NO_BYPASS_OK')
    env.close()
