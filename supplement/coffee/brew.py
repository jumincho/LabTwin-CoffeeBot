import math
import torch
from delivery import Delivery,norm
from brew_config import BrewCfg
from isaaclab.envs import DirectRLEnv

class Brew(Delivery):
    cfg:BrewCfg
    def __init__(self,cfg,render_mode=None,**kw):
        super().__init__(cfg,render_mode,**kw)
        n=self.num_envs;d=self.device
        self.panel=self.scene['panel']
        self.arm=torch.tensor(self.bot.find_joints(['Lift_slide','Tray_slide','Select_slide','Brew_slide'],preserve_order=True)[0],device=d)
        self.buttons=torch.tensor(self.panel.find_joints(['Select_slide','Brew_slide'],preserve_order=True)[0],device=d)
        self.cup=self.bot.find_bodies('Tray')[0][0]
        self.target=torch.zeros(n,4,device=d)
        self.limit=torch.tensor([.495,.405,.330,.330],device=d)
        self.rate=torch.tensor([.020,.013,.023,.023],device=d)
        self.phase=torch.zeros_like(self.idx)
        self.fill=torch.zeros(n,device=d)
        self.delay=torch.zeros_like(self.idx)
        self.prepared=torch.zeros(n,dtype=torch.bool,device=d)
        self.nozzle=torch.tensor([5.001,11.057],device=d)
        self.events=torch.zeros(n,2,device=d)
        self.tilt=torch.zeros(n,2,device=d)
        self.spill=torch.zeros_like(self.fill)
        self.turning=torch.ones_like(self.prepared)
        assert self.bot.body_names[0]=='chassis'
        self.liquid_v=torch.zeros_like(self.tilt)
        self.prev_vel=torch.zeros_like(self.tilt)
        self.ref_rate=torch.zeros_like(self.target)
        self.peak=torch.zeros_like(self.fill)
        self.nozzle_steps=torch.zeros_like(self.idx)
        self.nozzle_ok=torch.zeros_like(self.prepared)
        self.arm_tick=0
        self.omega=math.sqrt(9.81*1.841/.031*math.tanh(1.841*.052/.031))
        self.radius=.031
        self.area=math.pi*self.radius**2
        self.volume=self.area*.052*1e6
        self.depth=.057
        self.swing=torch.zeros_like(self.fill)
        print('LINKS',self.bot.body_names,self.bot.joint_names,self.panel.joint_names)
    def _reset_idx(self,ids):
        if ids is None:ids=torch.arange(self.num_envs,device=self.device,dtype=torch.int32)
        DirectRLEnv._reset_idx(self,ids)
        for a in [self.peak,self.liquid_v,self.prev_vel,self.ref_rate,self.nozzle_steps,self.nozzle_ok,self.swing,self.fill,self.delay,self.target,self.prepared,self.events,self.tilt,self.spill,self.hold,self.cmd,self.phase]:
            a[ids]=0
        self.idx[ids]=1
        self.turning[ids]=True
        n=len(ids)
        p=self.bot.data.default_root_pose.torch[ids].clone()
        p[:,:2]+=(torch.rand(n,2,device=self.device,generator=self.generator)-.5)*.002
        p[:,:3]+=self.scene.env_origins[ids]
        self.bot.write_root_pose_to_sim_index(root_pose=p,env_ids=ids)
        self.bot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n,6,device=self.device),env_ids=ids)
        for a in (self.bot,self.panel):
            z=torch.zeros(n,a.num_joints,device=self.device)
            a.write_joint_position_to_sim_index(position=z,env_ids=ids)
            a.write_joint_velocity_to_sim_index(velocity=z,env_ids=ids)
            a.set_joint_position_target_index(target=z,env_ids=ids)
            a.set_joint_velocity_target_index(target=z,env_ids=ids)

    def read(self):
        return (self.bot.data.joint_pos.torch[:,self.arm],self.panel.data.joint_pos.torch[:,self.buttons],
          self.bot.data.body_link_pos_w.torch[:,self.cup]-self.scene.env_origins)
    def _get_observations(self):
        arm,buttons,cup=self.read()
        return {'policy':torch.cat([super()._get_observations()['policy'],arm/self.limit,buttons*100,
                      (cup[:,:2]-self.nozzle).clamp(-.4,.4),self.fill[:,None],self.phase[:,None]/6,
                      self.tilt,self.spill[:,None],self.prepared[:,None]],1)}
    def _pre_physics_step(self,actions):
        super()._pre_physics_step(actions[:,:2])
        self.previous_phase=self.phase.clone()
        self.previous_fill=self.fill.clone()
        self.previous_spill=self.spill.clone()
        if self.cfg.smooth:
            lim=self.cmd.new_tensor([.043,.32])
            self.cmd=self.prev+(self.cmd-self.prev).clamp(-lim,lim)
            v,w=self.cmd.unbind(1)
            self.wheels=torch.stack((v-.0602*w,v+.0602*w),1)/.0335
        diff=(actions[:,2:].clamp(-1,1)+1)*.5*self.limit-self.target
        step=diff.clamp(-self.rate,self.rate)
        # S-curve-like rate limits for withdrawing a full open cup
        if self.cfg.smooth:
            desired=(diff*.30).clamp(-self.rate,self.rate)
            soft=self.ref_rate+(desired-self.ref_rate).clamp(-.002,.002)
            step=torch.where((self.phase>=4)[:,None],soft,step)
        self.ref_rate=step
        self.start_target=self.target
        self.target=(self.target+step).clamp_min(0).minimum(self.limit)
        self.arm_tick=0

    def _apply_action(self):
        if self.arm_tick:self.liquid()
        self.arm_tick+=1
        super()._apply_action()
        setpoint=self.target
        if self.cfg.smooth:
            fraction=self.arm_tick/self.cfg.decimation
            setpoint=torch.where((self.phase>=4)[:,None],self.start_target.lerp(self.target,fraction),self.target)
            v,w=self.prev.lerp(self.cmd,fraction).unbind(1)
            self.bot.set_joint_velocity_target_index(target=torch.stack([v-.0602*w,v+.0602*w],1)/.0335,joint_ids=self.joints)
        self.bot.set_joint_position_target_index(target=setpoint,joint_ids=self.arm)

    def liquid(self):
        # Linear first-mode surface elevation at the rim, in world horizontal coordinates.
        # Vertical cup acceleration and fluid reaction on the arm are neglected.
        dt=self.physics_dt
        vel=self.bot.data.body_link_vel_w.torch[:,self.cup,:2]
        acc=(vel-self.prev_vel)/dt
        self.prev_vel=vel.clone()
        active=self.fill>.0
        q=self.bot.data.root_link_quat_w.torch
        x,y,z,w=q.unbind(-1)
        slope=2*torch.stack([x*z+y*w,y*z-x*w],1)
        equilibrium=self.radius*(slope-acc/9.81)
        omega=self.omega
        self.liquid_v=(self.liquid_v+(equilibrium-self.tilt)*(omega*omega*dt))/(1+2*.18*omega*dt)
        self.liquid_v*=active[:,None]
        self.tilt=(self.tilt+self.liquid_v*dt)*active[:,None]
        self.swing=norm(self.tilt)
        self.peak=self.peak.maximum(self.swing)
        height=.052*(self.fill-self.spill)
        overflow=(height+self.swing-self.depth).relu()
        # Loss across a short wetted arc of rim, not a CFD solve.
        loss=.55*.038*math.sqrt(2*9.81)*overflow.pow(1.5)*dt/(self.area*.052)
        self.spill=(self.spill+loss).minimum(self.fill)

    def _get_dones(self):
        self.liquid()
        a,b,c=self.read()
        self.events=self.events.maximum(b)
        centered=(norm(c[:,:2]-self.nozzle)<.016)&((c[:,2]-.805).abs()<.007)
        self.nozzle_ok=centered
        old=self.phase
        # Require separate strokes, a release, then 36 valid 12 Hz fill ticks.
        selected=(old==0)&centered&(b[:,0]>.006)&(b[:,1]<.002)
        released=(old==1)&(b[:,0]<.002)&(b[:,1]<.002)
        pressed=(old==2)&centered&(b[:,1]>.006)&(b[:,0]<.002)
        pouring=(old==3)&centered
        self.nozzle_steps+=pouring.long()
        self.fill=(self.nozzle_steps/36.).clamp_max(1.)
        ready=(old==3)&(self.nozzle_steps>=36)
        retracted=(old==4)&(a[:,1:]<.005).all(1)&(a[:,0]<.008)&(b<.002).all(1)
        self.phase=old+(selected|released|pressed|ready|retracted).long()
        self.prepared=self.phase>=5
        stopped,timeout=super()._get_dones()
        unsafe=(self.outcome==2)|((old==3)&~centered)
        success=(self.outcome==1)&self.prepared&(self.spill<=.10)
        failed=(self.outcome==1)&~success
        timeout=timeout&~unsafe
        self.outcome=success.long()+unsafe.long()*2+timeout.long()*3+(failed&~unsafe).long()*4
        driving=self.prepared
        self.reward=torch.where(driving,self.reward,-.01+.025*centered+.01*(a[:,0]/.495)
                          -9.*unsafe-10.*failed)
        self.reward+=3.*(self.phase-self.previous_phase)+8.*(self.fill-self.previous_fill)
        self.reward-=120.*(self.spill-self.previous_spill)+.015*(self.swing/.005).square()
        self.reward-=30.*failed
        self.reward+=success*(8.-40.*self.spill)
        self.record=torch.cat([self.trace[:,:7],self.bot.data.joint_pos.torch[:,self.joints],a,b,c,
                   self.phase[:,None],self.fill[:,None],self.spill[:,None],self.tilt,
                   self.peak[:,None],self.cmd],1)
        return success|unsafe|failed,timeout

    def sequence(self,drive):
        # State feedback for the instrumented dispenser. PPO controls navigation.
        a,b,c=self.read()
        ph=self.phase
        extend=(ph<4)&(a[:,0]>.49)
        up=(ph<4)|((ph==4)&(a[:,1]>.004))
        key1=(ph==0)&self.nozzle_ok
        key2=(ph==2)&self.nozzle_ok
        v=torch.full_like(self.fill,-1.)
        w=torch.zeros_like(v)
        xy,yaw,*_=self.state()
        delta=self.route[1]-xy
        err=torch.atan2(delta[:,1],delta[:,0])-yaw
        err=torch.atan2(err.sin(),err.cos())
        self.turning&=~(self.prepared&(err.abs()<.09))
        command=torch.stack([v,torch.where(self.prepared,(err*1.45).clamp(-.6,.6),w)],1)
        command=torch.where((~self.turning&self.prepared)[:,None],drive,command)
        return torch.cat([command,torch.stack([up,extend,key1,key2],1).float()*2-1],1)
