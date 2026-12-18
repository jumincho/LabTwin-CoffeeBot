"""Train the socially aware policy using the measured twin and live G1 dynamics."""
from challenge import *
from social import Adaptive,TRAITS
from lab import AssetBaseCfg,sim,configclass
import os,hashlib
from pathlib import Path
def room(field):
    if field=='collision':return MeasuredRoom
    path=Path('../Twin',field+'_twin.usda').resolve()
    assert path.exists(),path
    @configclass
    class SurveyRoom(MeasuredRoom):
        twin=AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Twin',spawn=sim.UsdFileCfg(usd_path=str(path)))
    print('ROOM',path,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    return SurveyRoom

def audit(e,field,folder):
    if field=='collision':return
    import omni.usd
    from pxr import UsdPhysics
    stage=omni.usd.get_context().get_stage()
    parts=[]
    for i in sorted(set([0,e.n//2,e.n-1])):
        p=stage.GetPrimAtPath(f'/World/envs/env_{i}/Twin')
        if p:
            g=p.GetChild('Vision').GetChild('Survey')
            if g:parts.append([i,str(g.GetPath()),str(g.GetTypeName()),g.IsInstanceProxy()])
    print('SURVEY_GEOMETRY',parts,flush=True)
    assert parts and 'Gaussian' in parts[0][2],parts
    origin=Path('../Twin',field+'_audit.json')
    auditdata=json.loads(origin.read_text())
    for name,h in auditdata['sha256'].items():
        if name=='scene.pt':continue
        path=(Path('../Twin') if name.startswith(field) else Path('../assets'))/name
        if path.exists():
            with open(path,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,path
    auditdata.update(loaded=parts,n=e.n)
    (folder/'scene.json').write_text(json.dumps(auditdata,indent=2))

def train(e,args):
    rl.seed_all(args.seed)
    sim=Course(e,args)
    assert not (args.warm and args.resume), 'Select a warm start OR an optimizer restart'
    init=args.warm or args.resume
    ck=torch.load(init,weights_only=True,map_location='cpu') if init else None
    if ck is not None:
        print('INITIAL_STATE',init,ck['config'],hashlib.sha256(Path(init).read_bytes()).hexdigest(),flush=True)
        assert ck['config']['obs'] in (TRAITS,TRAITS+72,TRAITS+124) and ck['config']['act']==3
    net=(rl.Agent(**ck['config']) if ck else rl.Agent(TRAITS,3,160,.561)).to(D)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1.e-5)
    p=rl.start(args.run,args)
    audit(e,args.field,p)
    t0=time.time()
    if args.warm:
        (p/'warm.json').write_text(json.dumps(dict(configuration=ck['config'],source=args.warm,sha256=hashlib.sha256(Path(args.warm).read_bytes()).hexdigest()),indent=2))
        net.load_state_dict(ck['state'])
        with torch.no_grad():net.logstd.fill_(np.log(args.sigma))
    def assess(i,split='valid',mode='policy',seed=4455,offset=0,prefix=''):
        if not args.evaluate and split=='valid' and mode=='policy':rl.checkpoint(p,net,opt,args.seed,i)
        _,out,extra=sim.collect(net,seed,split,mode=mode,offset=offset)
        np.savez(p/f'{prefix}{split}_{mode}_{i:04d}.npz',**arrays(extra))
        rl.note(p,dict(iter=i,split=split,mode=mode,model=prefix,elapsed=time.time()-t0,**out))
    if args.evaluate:
        for file in args.evaluate.split(','):
            net=rl.Agent.load(file)
            for split in args.splits.split(','):
                n=len(sim.b.sets[split])
                for offset in range(0,n,args.n):
                    for mode in args.modes.split(','):
                        part=Path(file)
                        assess(offset,split,mode,args.test_seed+offset,offset,part.parent.name+'_'+part.stem+'_')
                    if args.single:break
        return
    start=rl.restart(args.resume,net,opt,args.seed)
    assess(start)
    for i in range(start+1,args.steps+1):
        data,out,extra=sim.collect(net,args.seed*51000+i,'train')
        opt.param_groups[0]['lr']=args.lr*(1.-.78*i/args.steps)
        with torch.enable_grad():
            stats=rl.trainstep(net,opt,*data,epochs=args.epochs,batches=7,ent=.0045,kl_target=.016)
        rl.note(p,dict(iter=i,split='train',elapsed=time.time()-t0,**out,**stats))
        if i%4==0:rl.save(p/"recent.pt",net,opt,args.seed,i)
        if i%args.every==0 or i==args.steps:assess(i)
if __name__=='__main__':
    p=options()
    p.set_defaults(lr=.00026,epochs=4,horizon=83,steps=120,run='adapt641',seed=641,balance='../models/balance111/iter0180.pt')
    p.add_argument('--field',default='origin')
    p.add_argument('--warm',default='')
    p.add_argument('--sigma',type=float,default=.257)
    a=p.parse_args()
    variable(a.n,train,a,cls=room(a.field),seed=a.seed)
