import argparse,json,time,os
from pathlib import Path
import torch
import gymnasium as gym
from isaaclab.app import launch_simulation
from config import DeliveryCfg,PPO,TASK,BASE
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,create_rsl_rl_runner

parser=argparse.ArgumentParser()
parser.add_argument('mode',choices=['test','train','eval'])
parser.add_argument('--envs',type=int,default=64)
parser.add_argument('--steps',type=int,default=300)
parser.add_argument('--seed',type=int,default=42)
parser.add_argument('--dir',default='run01')
parser.add_argument('--checkpoint')
parser.add_argument('--compare',nargs='+')
parser.add_argument('--visual',action='store_true',help='Use complete Version B geometry for each lab')
parser.add_argument('--full',action='store_true')
args=parser.parse_args()
cfg=DeliveryCfg()
cfg.scene.num_envs=args.envs
if args.visual:
    cfg.scene.lab.spawn.usd_path=str(BASE/'Room.usda')
cfg.seed=args.seed
cfg.curriculum=args.mode=='train' and not args.full
out=BASE/args.dir
out.mkdir(parents=True,exist_ok=True)
@torch.inference_mode()
def evaluate(vec,policy,label):
    """One full route per environment. Ignore all steps after that environment first ends."""
    import numpy as np
    raw=vec.unwrapped
    raw.training_starts=False
    raw.generator.manual_seed(args.seed)
    obs,_=vec.reset()
    n=args.envs
    start_xy,start_yaw,*_=raw.state()
    starts=torch.cat([start_xy,start_yaw[:,None]],1).cpu().numpy()
    finished=torch.zeros(n,dtype=torch.bool,device=raw.device)
    track=[]
    for i in range(raw.max_episode_length):
        act=policy(obs) if policy is not None else raw.controller()
        obs,r,done,info=vec.step(act)
        track.append(torch.cat((raw.last_xy,raw.last_yaw[:,None],raw.old_idx[:,None],raw.outcome[:,None],
                                r.view(-1,1),raw.last_gap[:,None],raw.trace,act),dim=1))
        finished|=done.bool()
        if i%40==39 and finished.all():break
    assert finished.all()
    data=torch.stack(track).cpu().numpy()
    assert np.isfinite(data).all()
    records=[]
    for j in range(n):
        stop=np.nonzero(data[:,j,4])[0][0]+1
        t=data[:stop,j]
        code=int(t[-1,4])
        assert code in (1,2,3)
        if code==1:
            assert (t[-6:,3]==raw.goal).all() and (t[-6:,7]<.055).all() and (abs(t[-6:,8])<.35).all()
            assert (np.linalg.norm(t[-6:,:2]-np.array([3.11,1.21]),axis=1)<=.1801).all()
            assert t[:,6].min()>0
        records.append(dict(env=j,start=starts[j].tolist(),result=['','success','unsafe','timeout'][code],
            seconds=round(float(stop*raw.step_dt),3),passed=int(t[-1,3])-1,
            return_sum=float(t[:,5].sum()),min_gap=float(t[:,6].min()),end_xy=t[-1,:2].tolist(),
            goal_distance=float(np.linalg.norm(t[-1,:2]-np.array([3.11,1.21]))),
            path_length=float(np.linalg.norm(np.diff(np.vstack([starts[j,:2],t[:,:2]]),axis=0),axis=1).sum())))
    summary={k:sum(row['result']==k for row in records) for k in ('success','unsafe','timeout')}
    for k in ('return_sum','seconds','passed','goal_distance','path_length'):
        summary[k]=float(np.mean([row[k] for row in records]))
    print('EVALUATION',label,summary,flush=True)
    (out/(label+'.json')).write_text(json.dumps(dict(seed=args.seed,summary=summary,episodes=records),indent=2))
    np.savez_compressed(out/(label+'.npz'),track=data,starts=starts,
        columns='x y yaw target outcome reward gap speed yaw_rate height qx qy qz qw left_angle right_angle throttle steer')
    return summary

def verify_resets(vec):
    """Force safety and timeout events in two distinct slots, leaving the others running."""
    if args.envs<3:return
    env=vec.unwrapped
    vec.reset()
    ids=torch.tensor([0],device=env.device,dtype=torch.int32)
    p=env.bot.data.default_root_pose.torch[ids].clone()
    p[0,0]=.12
    p[0,1]=2.0
    p[:,:3]+=env.scene.env_origins[ids]
    env.bot.write_root_pose_to_sim_index(root_pose=p,env_ids=ids)
    env.episode_length_buf[1]=env.max_episode_length-1
    obs,r,done,_=vec.step(torch.zeros(args.envs,2,device=env.device))
    assert env.outcome[:3].tolist()==[2,3,0],env.outcome
    assert done[:3].tolist()==[1,1,0]
    assert env.episode_length_buf[:3].tolist()==[0,0,1]
    assert env.state()[0][0,0]>4 and torch.isfinite(obs['policy']).all()
    print('PARTIAL_RESET_OK safety timeout ongoing',flush=True)

def main():
    env=gym.make(TASK,cfg=cfg)
    raw=env.unwrapped
    vec=RslRlVecEnvWrapper(env,clip_actions=1.)
    if args.mode=='test':
        verify_resets(vec)
        summary=evaluate(vec,None,'reference')
        assert summary['success']==args.envs
    else:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
        from importlib.metadata import version
        agent=handle_deprecated_rsl_rl_cfg(PPO(),version('rsl-rl-lib'))
        agent.seed=cfg.seed
        runner=create_rsl_rl_runner(vec,agent,log_dir=str(out))
        if args.checkpoint:runner.load(args.checkpoint,map_location=raw.device)
        if args.mode=='eval':
            assert args.compare or args.checkpoint
            for file in args.compare or [args.checkpoint]:
                runner.load(file,map_location=raw.device)
                evaluate(vec,runner.get_inference_policy(),Path(file).stem)
        if args.mode=='train':
            if (out/'before.pt').exists():raise FileExistsError('Use a new --dir for each training run')
            runner.save(str(out/'before.pt'))
            runner.learn(num_learning_iterations=args.steps,init_at_random_ep_len=False)
            runner.save(str(out/'after.pt'))
            print('TRAIN_STATS',raw.stats)
    vec.close()
with launch_simulation(cfg):
    main()
print('COMPLETE')
