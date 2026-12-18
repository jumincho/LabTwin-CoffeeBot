import argparse,json,os
from pathlib import Path
import numpy as np,torch
from brew_config import BrewCfg,BTASK,BASE,PPO
from isaaclab.app import launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,create_rsl_rl_runner,handle_deprecated_rsl_rl_cfg
from importlib.metadata import version
import gymnasium as gym
parser=argparse.ArgumentParser()
parser.add_argument('--envs',type=int,default=16)
parser.add_argument('--seed',type=int,default=937)
parser.add_argument('--dir',default='brewed')
parser.add_argument('--visual',action='store_true')
parser.add_argument('--train',type=int,default=0)
parser.add_argument('--skip-compare',action='store_true')
parser.add_argument('--policy',default='pilot/after.pt')
args=parser.parse_args()
cfg=BrewCfg()
cfg.scene.num_envs=args.envs;cfg.seed=args.seed
if args.visual:cfg.scene.lab.spawn.usd_path=str(BASE/'BrewRoom.usda')
out=BASE/args.dir;out.mkdir(exist_ok=True,parents=True)
def load_drive():
    ck=torch.load(BASE/args.policy,weights_only=True,map_location=cfg.sim.device)
    model=torch.nn.Sequential(torch.nn.Linear(12,64),torch.nn.ELU(),torch.nn.Linear(64,64),torch.nn.ELU(),torch.nn.Linear(64,2))
    model.load_state_dict({k[4:]:v for k,v in ck['actor_state_dict'].items() if k.startswith('mlp.')})
    return model.to(cfg.sim.device).eval()
@torch.inference_mode()
def evaluate(vec,policy,smooth):
    r=vec.unwrapped;r.cfg.smooth=smooth
    r.generator.manual_seed(args.seed)
    obs,_=vec.reset()
    start=r.state()[0].cpu().numpy()
    name='gentle' if smooth else 'direct'
    track=[]
    active=torch.ones(args.envs,dtype=torch.bool,device=r.device)
    for i in range(r.max_episode_length):
        act=r.sequence(policy(obs['policy'][:,:12]))
        obs,reward,done,_=vec.step(act)
        track.append(torch.cat([r.last_xy,r.last_yaw[:,None],r.old_idx[:,None],r.outcome[:,None],reward[:,None],r.last_gap[:,None],r.record],1))
        if i%30==0:print('BREW',name,i,*np.round(track[-1][0,[0,1,2,16,17,18,19,20,21,24,25,26,27,30]].cpu().numpy(),4))
        active&=~done.bool()
        if i%20==19 and not active.any():break
    arr=torch.stack(track).cpu().numpy()
    assert np.isfinite(arr).all()
    episodes=[]
    for j in range(args.envs):
        t=arr[:,j]
        t=t[:np.flatnonzero(t[:,4])[0]+1]
        final=t[-1]
        if final[4]==1:
            assert np.allclose(np.unique(t[:,25]),np.arange(6))
            assert t[:,20].max()>.006 and t[:,21].max()>.006 and final[26]==1
            assert final[27]<=.10 and t[:,6].min()>0 and np.all(t[-6:,7]<.055) and np.all(abs(t[-6:,8])<.35)
            assert (np.linalg.norm(t[-6:,:2]-np.array([3.11,1.21]),axis=1)<=.1801).all()
        episodes.append(dict(env=j,result=['','success','unsafe','timeout','incomplete'][int(final[4])],
            seconds=len(t)/12,phase=int(final[25]),start=start[j].tolist(),end=final[:2].tolist(),
            max_press_mm=(t[:,20:22].max(0)*1000).tolist(),peak_rim_mm=float(final[30]*1000),
            fill_ml=float(final[26]*r.volume),spill_ml=float(final[27]*r.volume),
            delivered_ml=float((final[26]-final[27])*r.volume) if final[4]==1 else 0.,
            min_safety_gap_m=float(t[:,6].min()),distance_m=float(np.linalg.norm(np.diff(t[:,:2],axis=0),axis=1).sum())))
    summary={k:sum(e['result']==k for e in episodes) for k in ('success','unsafe','timeout','incomplete')}
    for key in ['seconds','peak_rim_mm','fill_ml','spill_ml','delivered_ml','min_safety_gap_m','distance_m']:
        summary[key]=float(np.mean([e[key] for e in episodes]))
    print('SUMMARY',name,summary,flush=True)
    np.savez_compressed(out/(name+'.npz'),track=arr,starts=start,columns='x y yaw target result reward gap speed yaw_rate z qx qy qz qw left right lift tray push1 push2 switch1 switch2 cupx cupy cupz phase fill spill rim_x rim_y peak speed_cmd yaw_cmd')
    (out/(name+'.json')).write_text(json.dumps(dict(seed=args.seed,summary=summary,episodes=episodes),indent=2))
with launch_simulation(cfg):
    env=gym.make(BTASK,cfg=cfg)
    vec=RslRlVecEnvWrapper(env,clip_actions=1.)
    if args.train:
        agent=handle_deprecated_rsl_rl_cfg(PPO(),version('rsl-rl-lib'))
        runner=create_rsl_rl_runner(vec,agent,log_dir=str(out))
        runner.save(str(out/'initial.pt'))
        runner.learn(num_learning_iterations=args.train,init_at_random_ep_len=False)
        runner.save(str(out/'joint.pt'))
    else:
        pol=load_drive()
        evaluate(vec,pol,True)
        if not args.skip_compare:evaluate(vec,pol,False)
    vec.close()
