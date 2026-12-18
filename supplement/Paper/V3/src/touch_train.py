"""Transfer grasp and panel PPO to camera-calibrated controls.
Evaluation uses the same gripper and dynamics even when the correct key has moved.
"""
from balance import *
from transfer import room,audit
from appliance import keys,installed,console_class
import skill
def fit(e,a):
    rl.seed_all(a.seed)
    dest=rl.start(a.run,a);audit(e,a.field,dest)
    assert installed(e)
    print('ASSEMBLY',e.cfg.scene.panel.spawn.usd_path,keys(),flush=True)
    init=rl.Agent.load(a.init)
    net=rl.Agent.load(a.warm).requires_grad_(True).train()
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1.e-5)
    t=time.time()
    def assess(agent,i,split):
        if split=='valid':rl.checkpoint(dest,net,opt,a.seed,i)
        _,s,d=skill.collect(e,agent,730001,False)
        key=(d['kind']>=3)&(d['kind']<7)
        s.update(wrong_neighbor=int(((d['other']>.004)&key).sum()),buttons_n=int(key.sum()),
            button_fail=int((key&~d['success']).sum()))
        np.savez(dest/f'{split}_{i:04d}.npz',**arrays(d))
        rl.note(dest,dict(split=split,iter=i,elapsed=time.time()-t,**s))
    assess(init,0,'before')
    assess(net,0,'valid')
    # A deliberately small exploration std for a warm start on a narrower target.
    net.logstd.clamp_(min=-2.68,max=-1.9)
    for j in range(1,a.steps+1):
        data,summary,d=skill.collect(e,net,a.seed*53000+j,True)
        opt.param_groups[0]['lr']=a.lr*(1.-.71*j/a.steps)
        with torch.enable_grad():
            result=rl.trainstep(net,opt,*data,epochs=5,batches=5,ent=.0005,epsilon=.17,kl_target=.014)
        rl.note(dest,dict(iter=j,split='train',elapsed=time.time()-t,**summary,**result))
        if j%a.every==0 or j==a.steps:assess(net,j,'valid')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(run='touch918',seed=918,n=512,field='ultra',steps=24,every=6,lr=.00026,
            warm='../models/reach44/iter0150.pt',init='../models/reach44/iter0000.pt').items():
        p.add_argument('--'+k,type=type(d),default=d)
    a=p.parse_args()
    variable(a.n,fit,a,cls=console_class(room(a.field),'survey'),seed=a.seed)
