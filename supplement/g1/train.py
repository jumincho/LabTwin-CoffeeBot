"""Residual PPO over a G1 demonstration. Invoke from the project root with Isaac Lab 3."""
from task import *
import gymnasium as gym, argparse
from importlib.metadata import version
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper,create_rsl_rl_runner,handle_deprecated_rsl_rl_cfg
from ppo import PPO
from recipe import sequence
TASK='LabTwin-G1-Espresso-v0'
@configclass
class TrainCfg(Cfg):
    action_space=14
    observation_space=123+12+4+3+2+1+1+1+1+1+2+2+1
    episode_length_s=88.
    practice=False
class Barista(Env):
    def __init__(self,cfg,**kw):
        super().__init__(cfg,**kw)
        self.net=actor().requires_grad_(False)
        self.ri=[self.b.joint_names.index('right_'+n+'_joint') for n in 'shoulder_pitch shoulder_roll shoulder_yaw elbow_pitch elbow_roll zero one two three four five six'.split()]
        self.pi=self.b.body_names.index('right_palm_link')
        self.panel=self.scene['panel']
        self.bid=[self.panel.joint_names.index(k+'_slide') for k,x,z in KEYS]
        self.course=self.T(PATH)
        demo=np.load(BASE/'recipe.npz')
        self.qa=self.T(demo['arm']);self.goal=self.T(demo['extras'][:,2:5])
        self.xy=self.T(demo['poses'][:,0,:2])
        self.off=self.T([.084,.042,0.]).expand(self.num_envs,3)
        self.checks=[(round(t*50),self.T(p)) for t,p,k,j in sequence if k in ['pick','place','open','close']]
        self.pos0=self.T(tray)
        for key in ['stage','tick','check','wp','stable']:
            setattr(self,key,torch.zeros(self.num_envs,dtype=torch.long,device=self.device))
        for key in ['water','fill','spill','delta','bonus','error']:
            setattr(self,key,torch.zeros(self.num_envs,device=self.device))
        for key in ['pos','vel','wave','rate']:
            setattr(self,key,torch.zeros(self.num_envs,2,device=self.device))
        self.ready=torch.ones_like(self.stage,dtype=torch.bool)
        self.clock=torch.zeros_like(self.stage)
        self.hand=self.pos0.repeat(self.num_envs,1)
        self.dwell=torch.zeros_like(self.stage);self.reached=torch.zeros_like(self.stage)
        self.maxstage=torch.zeros_like(self.stage)
        self.maxchecks=torch.zeros_like(self.stage)
        self.outcomes=torch.zeros(4,dtype=torch.long,device=self.device)
        self.u=torch.zeros(self.num_envs,14,device=self.device)
    def T(self,x):return torch.as_tensor(x,device=self.device,dtype=torch.float32)
    def _reset_idx(self,ids):
        super()._reset_idx(ids)
        for key in 'stage tick check wp stable dwell water fill spill delta bonus error pos vel wave rate u command clock'.split():getattr(self,key)[ids]=0
        if self.cfg.practice:
            # Start at a filled tray, before the final reach. Explicitly exclude these
            # resets from full-recipe results.
            self.stage[ids]=4;self.tick[ids]=1849;self.check[ids]=12
            self.water[ids]=1.;self.fill[ids]=1.;self.episode_length_buf[ids]=2025
            q=self.default[ids].clone();q[:,self.ri]=self.qa[2025]
            self.b.write_joint_position_to_sim_index(position=q,env_ids=ids)
        self.ready[ids]=True;self.hand[ids]=self.pos0
        z=torch.zeros(len(ids),4,device=self.device)
        self.panel.write_joint_position_to_sim_index(position=z,env_ids=ids)
        self.panel.write_joint_velocity_to_sim_index(velocity=z,env_ids=ids)
    def _pre_physics_step(self,actions):
        self.u=.75*self.u+.25*actions.clamp(-1,1)
        j=self.episode_length_buf.clamp(max=len(self.qa)-1)
        self.clock=j
        self.stand=j<2237
        self.rq=self.qa[j]+self.u[:,:12]*.055
        if self.cfg.practice:
            # Smooth the joint-space reference while pulling the cup from the tray.
            frames=(j[:,None]+torch.arange(-8,9,device=self.device)).clamp(0,len(self.qa)-1)
            self.rq[:,:5]=self.qa[frames,:5].mean(1)+self.u[:,:5]*.055
        p=self.b.data.root_link_pose_w.torch
        x,y,z,w=p[:,3:].unbind(1)
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        v=self.course[self.wp]-(p[:,:2]-self.scene.env_origins[:,:2])
        d=v.norm(dim=1);a=torch.atan2(v[:,1],v[:,0])-yaw
        going=(self.stage==5)&(j>=2279)
        self.wp+=(going&(d<.26)&(self.wp<len(PATH)-1)).long()
        self.command.zero_()
        self.command[:,0]=torch.minimum(.53+.12*self.u[:,12],1.6*d)*a.cos().relu().square()*going
        self.command[:,2]=(2*torch.atan2(a.sin(),a.cos())+.15*self.u[:,13]).clamp(-.9,.9)*going
        o=super()._get_observations()['policy']
        o[:,[j+k for j in self.ri for k in (12,49,86)]]=0.
        self.actions=self.net(o)
        self.actions[self.stand]=0.
        self.targets=self.default+.5*self.actions
        self.targets[:,self.ri]=self.rq
        self.hold(self.stand)
    def _get_observations(self):
        j=self.episode_length_buf.clamp(max=len(self.qa)-1)
        o=super()._get_observations()['policy']
        p=self.b.data.root_link_pos_w.torch[:,:2]-self.scene.env_origins[:,:2]
        return {'policy':torch.cat([o,self.qa[j],self.panel.data.joint_pos.torch[:,self.bid]*80,(self.hand-self.goal[j]).clamp(-1,1),
                self.course[self.wp]-p,(self.stage/5)[:,None],(self.check/12)[:,None],self.water[:,None],self.fill[:,None],self.spill[:,None],
                self.wave*30,self.rate,(j/4000)[:,None]],1)}
    def _get_dones(self):
        j=self.episode_length_buf
        p=self.b.data.body_link_pose_w.torch[:,self.pi]
        axis=p[:,3:6]
        self.hand=p[:,:3]-self.scene.env_origins+self.off+2*torch.cross(axis,torch.cross(axis,self.off,dim=1)+p[:,6:7]*self.off,dim=1)
        prev=self.stage.clone();cnt=self.check.clone()
        for k,(at,goal) in enumerate(self.checks):
            ok=(j==at)&(self.check==k)&((self.hand-goal).norm(dim=1)<.031)
            if k in (4,5):ok&=self.stage==1
            if k==8:ok&=self.water>=1.
            self.check+=ok.long()
        b=self.panel.data.joint_pos.torch[:,self.bid]
        mx,idx=b.max(dim=1)
        self.ready|=mx<.002
        hit=(mx>.006)&self.ready
        self.ready&=~hit
        accepted=hit&(idx==self.stage)&(((idx==0)&(self.check==4))|((idx>0)&(self.check==12)&(self.water>=1.)))
        self.stage+=accepted.long()
        self.tick=torch.where(accepted,j,self.tick)
        self.water=torch.where(self.stage==1,((j-self.tick-255)/190).clamp(0,1),self.water)
        self.fill=torch.where(self.stage==4,((j-self.tick)/150).clamp(0,1),self.fill)
        self.stage+=((self.stage==4)&(self.fill==1)&(j>=2114)&((self.hand-self.pos0).norm(dim=1)<.018)).long()
        self.bonus=(self.stage-prev)*6.+(self.check-cnt)*3.
        carry=self.stage==5
        # Low-pass acceleration proxy and first lateral mode for PPO shaping.
        pos=(self.hand[:,:2]-self.pos0[:2])*carry[:,None]*(j[:,None]>2129)
        vel=.75*self.vel+.25*(pos-self.pos)/.02
        accel=((vel-self.vel)/.02).clamp(-15,15)
        self.pos=pos;self.vel=vel
        self.rate=(self.rate+.02*578*(-accel*.031/9.81-self.wave))/1.173
        self.wave+=.02*self.rate
        self.delta=(self.wave.norm(dim=1)-.007-.052*self.spill).relu().pow(1.5)*11.8
        self.spill=(self.spill+self.delta).clamp(max=1.)
        xyz=self.b.data.root_link_pos_w.torch-self.scene.env_origins
        self.error=(xyz[:,:2]-self.xy[self.clock]).norm(dim=1)
        at_desk=(xyz[:,:2]-self.course[-1]).norm(dim=1)<.18
        self.stable=torch.where(at_desk&carry&(self.wp==len(PATH)-1)&(self.spill<.1),self.stable+1,0)
        self.win=self.stable>=15
        self.fail=(xyz[:,2]<.43)|((j>2180)&~carry)|(self.spill>=.1)
        self.maxstage=torch.maximum(self.maxstage,self.stage)
        self.maxchecks=torch.maximum(self.maxchecks,self.check)
        if self.cfg.practice:
            # Track a stopped outcome once. A spill loses the trial at arrival
            # but the policy still experiences heading control and the route.
            arrived=at_desk&carry&(self.wp==len(PATH)-1)
            self.stable=torch.where(arrived,self.dwell+1,0)
            self.dwell=self.stable.clone()
            self.win=(self.dwell>=15)&(self.spill<.1)
            self.fail=(xyz[:,2]<.43)|((j>2180)&~carry)|((self.dwell>=15)&~self.win)
            self.reached+=(self.dwell>=15).long()
        self.outcomes+=torch.stack([self.win.sum(),(self.fail&(self.spill>=.1)).sum(),(self.fail&(self.stage<5)).sum(),(self.fail&(xyz[:,2]<.43)).sum()])
        return self.win|self.fail,j>=self.max_episode_length
    def _get_rewards(self):
        reach=(self.hand-self.goal[self.clock]).norm(dim=1)
        return (.06*torch.exp(-20*reach)+.03*torch.exp(-4*self.error)+self.bonus+30.*self.win-12.*self.fail-
                .012*self.u.square().mean(1)-70*self.delta-.5*self.wave.norm(dim=1))
gym.register(id=TASK,entry_point=Barista,disable_env_checker=True,order_enforce=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--train',type=int,default=4)
    parser.add_argument('--dir',default='ppo_check')
    parser.add_argument('--load')
    parser.add_argument('--practice',action='store_true')
    args=parser.parse_args()
    cfg=TrainCfg();cfg.scene.num_envs=args.envs;cfg.practice=args.practice
    out=BASE/args.dir;out.mkdir(exist_ok=True,parents=True)
    with launch_simulation(cfg):
        env=gym.make(TASK,cfg=cfg)
        vec=RslRlVecEnvWrapper(env,clip_actions=1.)
        agent=handle_deprecated_rsl_rl_cfg(PPO(),version('rsl-rl-lib'))
        runner=create_rsl_rl_runner(vec,agent,log_dir=str(out))
        if args.load:runner.load(str(BASE/args.load))
        runner.save(str(out/'initial.pt'))
        runner.learn(num_learning_iterations=args.train,init_at_random_ep_len=False)
        runner.save(str(out/'trained.pt'))
        results=dict(practice=args.practice,desk_arrivals=env.reached.tolist(),updates=args.train,num_envs=args.envs,samples=args.train*args.envs*48,peak_stage=env.maxstage.tolist(),
            peak_checks=env.maxchecks.tolist(),delivery_spill_incomplete_fall=env.outcomes.tolist())
        print('TRAIN_DONE',results)
        (out/'report.json').write_text(json.dumps(results,indent=2))
        vec.close()
