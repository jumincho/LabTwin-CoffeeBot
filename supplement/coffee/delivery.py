"""PhysX differential-drive task. The policy receives map-relative local waypoint features."""
from pathlib import Path
import json, math
import torch
from isaaclab.envs import DirectRLEnv
from config import BASE,DeliveryCfg

ROUTE=[[4.94,10.48],[4.39,9.75],[4.28,8.55],[3.84,7.86],[3.05,7.51],
       [2.17,6.52],[1.26,5.28],[1.20,3.61],[1.31,2.36],[1.70,1.72],[2.39,1.58],[3.11,1.21]]
RADIUS=.135
def norm(x):return torch.linalg.vector_norm(x,dim=-1)

class Delivery(DirectRLEnv):
    cfg: DeliveryCfg
    def __init__(self,cfg,render_mode=None,**kw):
        super().__init__(cfg,render_mode,**kw)
        n=self.num_envs
        d=self.device
        self.bot=self.scene['robot']
        ids,names=self.bot.find_joints(['left_wheel_joint','right_wheel_joint'],preserve_order=True)
        print('JOINTS',names,ids,flush=True)
        assert names==['left_wheel_joint','right_wheel_joint']
        self.joints=torch.tensor(ids,device=d)
        self.route=torch.tensor(ROUTE,device=d)
        self.goal=len(ROUTE)-1
        boxes=json.loads((BASE.parent/'studio/layout.json').read_text())['colliders']
        boxes=[b for b in boxes if 0 < b['center'][2]+b['size'][2]/2 and b['center'][2]-b['size'][2]/2<.255]
        self.centers=torch.tensor([b['center'][:2] for b in boxes],device=d)
        self.half=torch.tensor([b['size'][:2] for b in boxes],device=d)/2
        ang=torch.tensor([math.radians(b['yaw']) for b in boxes],device=d)
        self.c,self.s=ang.cos(),ang.sin()
        self.idx=torch.ones(n,device=d,dtype=torch.long)
        self.hold=torch.zeros_like(self.idx)
        self.cmd=torch.zeros(n,2,device=d)
        self.training_starts=cfg.curriculum
        self.outcome=torch.zeros_like(self.idx)
        self.last_xy=torch.zeros_like(self.cmd)
        self.last_yaw=torch.zeros(n,device=d)
        self.stats=torch.zeros(5,device=d)
        self.generator=torch.Generator(device=d).manual_seed(cfg.seed)
        print('OBSTACLES',len(boxes),'MIN_ROUTE_CLEARANCE',float(self.clearance(
            torch.lerp(self.route[:-1,None],self.route[1:,None],torch.linspace(0,1,101,device=d)[None,:,None]).reshape(-1,2)).min()))

    def clearance(self,xy):
        # Distance to oriented furniture footprints. Exclude the floor and high objects.
        x,y=(xy[:,None,:]-self.centers).unbind(-1)
        u=(self.c*x+self.s*y).abs()-self.half[:,0]
        v=(self.c*y-self.s*x).abs()-self.half[:,1]
        return (u.relu().square()+v.relu().square()).amin(1).sqrt()-RADIUS

    def state(self):
        p=self.bot.data.root_link_pose_w.torch
        x,y,z,w=p[:,3:7].unbind(-1)
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        v=self.bot.data.root_link_vel_w.torch
        return p[:,:2]-self.scene.env_origins[:,:2],yaw,norm(v[:,:2]),v[:,5],2*(x*x+y*y)

    def _reset_idx(self,env_ids):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device,dtype=torch.int32)
        super()._reset_idx(env_ids)
        n=len(env_ids)
        rand=torch.rand(n,5,generator=self.generator,device=self.device)
        start=torch.zeros(n,dtype=torch.long,device=self.device)
        if self.training_starts:
            # Mix full deliveries with local practice, including docking.
            start=torch.where(rand[:,0]<.28,start,(rand[:,1]*self.goal).long())
            start=torch.where(rand[:,0]>.83,self.goal-1,start)
        self.idx[env_ids]=start+1
        self.hold[env_ids]=0
        self.cmd[env_ids]=0.
        pos=self.route[start]+(rand[:,2:4]-.5)*torch.where(start==0,.16,.074)[:,None]
        delta=self.route[start+1]-pos
        angle=torch.atan2(delta[:,1],delta[:,0])+(rand[:,4]-.5)*(.85 if self.training_starts else .48)
        pose=self.bot.data.default_root_pose.torch[env_ids].clone()
        pose[:,:2]=pos
        pose[:,:3]+=self.scene.env_origins[env_ids]
        pose[:,3:5]=0.
        pose[:,5]=(angle*.5).sin()
        pose[:,6]=(angle*.5).cos()
        self.bot.write_root_pose_to_sim_index(root_pose=pose,env_ids=env_ids)
        self.bot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n,6,device=self.device),env_ids=env_ids)
        self.bot.write_joint_position_to_sim_index(position=torch.zeros(n,2,device=self.device),env_ids=env_ids)
        self.bot.write_joint_velocity_to_sim_index(velocity=torch.zeros(n,2,device=self.device),env_ids=env_ids)
        self.bot.set_joint_velocity_target_index(target=torch.zeros(n,2,device=self.device),env_ids=env_ids)

    def _pre_physics_step(self,actions):
        pos=self.state()[0]
        self.old_dist=norm(self.route[self.idx]-pos)
        self.prev=self.cmd.clone()
        a=actions.clamp(-1,1)
        self.cmd=torch.stack((.2*(a[:,0]+1.),2.*a[:,1]),1)
        v,omega=self.cmd.unbind(1)
        self.wheels=torch.stack((v-.0602*omega,v+.0602*omega),1)/.0335

    def _apply_action(self):
        self.bot.set_joint_velocity_target_index(target=self.wheels,joint_ids=self.joints)

    def _get_observations(self):
        xy,yaw,v,w,_=self.state()
        diff=self.route[self.idx]-xy
        dist=norm(diff)
        err=torch.atan2(diff[:,1],diff[:,0])-yaw
        rel=self.route[(self.idx+1).clamp_max(self.goal)]-xy
        ahead=torch.atan2(rel[:,1],rel[:,0])-yaw
        last=self.idx==self.goal
        obs=torch.stack([err.cos(),err.sin(),dist.clamp_max(2.),last.float(),v*2.5,w*.5,
                      self.clearance(xy).clamp_max(1.),ahead.cos()*(~last),ahead.sin()*(~last),
                      (dist-.16).clamp(-.16,.3)*3.,self.cmd[:,0]*2.5,self.cmd[:,1]*.5],1)
        return {'policy':obs}

    def _get_dones(self):
        xy,yaw,v,w,tilt=self.state()
        self.last_xy=xy.clone()
        self.last_yaw=yaw.clone()
        gap=self.clearance(xy)
        diff=self.route[self.idx]-xy
        dist=norm(diff)
        self.last_gap=gap
        self.trace=torch.cat([v[:,None],w[:,None],self.bot.data.root_link_pose_w.torch[:,2:7],
                              self.bot.data.joint_pos.torch],dim=1)
        self.old_idx=self.idx.clone()
        last=self.idx==self.goal
        reached=(dist<.22)&(~last)
        self.idx+=reached.long()
        dock=last&(dist<=.18)
        stopped=dock&(v<.055)&(w.abs()<.35)
        self.hold=torch.where(stopped,self.hold+1,0)
        fall=(tilt>.24)|(~torch.isfinite(xy).all(1))
        unsafe=(gap<=0.)|fall
        success=(self.hold>=6)&~unsafe
        timeout=(self.episode_length_buf>=self.max_episode_length)&~unsafe&~success
        self.outcome=success.long()+unsafe.long()*2+timeout.long()*3
        self.stats+=torch.stack([success.sum(),unsafe.sum(),timeout.sum(),reached.sum(),fall.sum()])
        heading=(torch.atan2(diff[:,1],diff[:,0])-yaw).cos()
        self.reward=12*(self.old_dist-dist)+1.2*reached+15*success-9*unsafe-.012
        self.reward+=torch.where(dock,.15+stopped.float()*.6-v*1.1-w.abs()*.1,
                                .06*(heading-1)-.03*(.4-v).relu())
        self.reward-=.015*(self.prev[:,1]-self.cmd[:,1]).square()+.4*(.11-gap).relu()
        return success|unsafe, timeout

    def _get_rewards(self):return self.reward

    def controller(self):
        # Used only for the scripted traversability test, never in PPO.
        xy,yaw,*_=self.state()
        vec=self.route[self.idx]-xy
        e=torch.atan2(vec[:,1],vec[:,0])-yaw
        e=torch.atan2(e.sin(),e.cos())
        stop=(self.idx==self.goal)&(norm(vec)<.135)
        v=.36*e.cos().relu().square()
        return torch.stack((v/.2-1.,(e*2.).clamp(-1.,1.)),1).masked_fill(stop[:,None],0.)-torch.stack([stop.float(),torch.zeros_like(v)],1)
