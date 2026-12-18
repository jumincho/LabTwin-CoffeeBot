"""Controlled change of the training distribution, with frozen inputs and no access to test episodes."""
from duration import *
from compound_data import B,sha,contents,P
import subprocess,sys
DESIGN='2d67123d0496300a157d9790ef5e7d96503a49c6c278031209178f0fb60a0dd5'

def verified(kind):
    base=B/'frozen/compound_split'
    assert sha(base/'design.json')==DESIGN and sha(B/'COMPOUND.md')==P
    info=json.loads((base/'design.json').read_text())
    assert info['warm']==sha(B/'models/long263/iter0880.pt')
    assert info['map']==sha(B/'suite/volume.npz') and info['bank']==sha(B/'records/bank.npz')
    assert info['motor']==sha(B/'models/response/motion.pt')
    data={}
    for label,name,k in [('train','learn'+kind,kind),('valid','validation','validation')]:
        a=np.load(base/(name+'.npy'),allow_pickle=False)
        assert contents(a)==info['sources'][k]['digest']
        assert len(np.unique(a[:,0]))==len(a)==info['sources'][k]['rows']
        data[label]=a
    assert not np.isin(data['valid'][:,0],data['train'][:,0]).any()
    print('INPUTS',DESIGN,kind,contents(data['train']),contents(data['valid']),flush=True)
    return data

class Design(Episodes):
    def __init__(self,bank,kind):
        self.b=bank
        a=bank.a
        y=a[:,:,1];x=a[:,:,0]
        # Physical pre-contact reset bands for west-door encounters, low aisle,
        # sliding chair, wet tiles, and undisturbed locomotion respectively.
        bands=[(y>7.848)&(y<8.08)&(x>3.94)&(x<4.365),(y>3.96)&(y<4.26),
               (y>2.72)&(y<3.09),(y>6.29)&(y<6.7),(y>8.27)&(y<9.92)&(bank.t[:,None]>7.5)]
        self.pool={(split,i):np.argwhere(band&bank.good&mask[None,:]) for split,mask in bank.splits.items() for i,band in enumerate(bands)}
        self.sets=verified(kind)
class Mixture(Route):
    def __init__(self,args):
        self.args=args
        self.bank=Bank()
        self.pool=Design(self.bank,args.kind)
        self.response=response.model('../models/response/motion.pt')
        self.map=Occupancy()
        self.path=T(TRAVEL)
        self.s=torch.cat((T([0.]),(self.path[1:]-self.path[:-1]).norm(dim=1).cumsum(0)))
        self.slots=T([[1.14+.72*(j%2),4.38+.72*(j//2)] for j in range(6)]+[[-2.,1.]])

def train(args):
    rl.seed_all(args.seed)
    net=rl.Agent(MEMORY,3,192,.561).to(D)
    if args.warm:expand(net,args.warm,args.sigma)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1.e-5)
    dest=rl.start(args.run,args)
    sim=Mixture(args)
    start=time.time()
    validation=[]
    def assess(i):
        rl.checkpoint(dest,net,opt,args.seed,i)
        _,answer=sim.rollout(net,args.valid_seed,train=False,short=False,mode='policy')
        answer.pop('by_family',None) # legacy summary limited to 10 groups. Full-batch counts use 16.
        r=dict(iter=i,mode='policy',split='route_valid',elapsed=time.time()-start,**answer)
        rl.note(dest,r)
        if i:validation.append(r)
    at=rl.restart(args.restart,net,opt,args.seed)
    assess(at)
    for i in range(at+1,args.steps+1):
        progress=i/args.steps
        short=np.random.default_rng(args.seed*10+i).uniform()<args.local_mix
        data,out=sim.rollout(net,args.seed*28200+i,short=short)
        opt.param_groups[0]['lr']=args.lr*(1.-.88*progress)
        result=rl.trainstep(net,opt,*data,epochs=4,batches=args.batches,epsilon=.17,ent=.0048,kl_target=.013)
        rl.note(dest,dict(iter=i,split='route_train',elapsed=time.time()-start,**out,**result))
        if not i%10:rl.save(dest/'recent.pt',net,opt,args.seed,i)
        if not i%args.every or i==args.steps:assess(i)
    assert len(validation)==16
    win=min(validation,key=lambda x:(-x['model_success'],x['hit'],x['duration'],x['iter']))
    model=dest/('iter%04d.pt'%win['iter'])
    note=dict(kind=args.kind,design=DESIGN,selected=win,last=validation[-1],checkpoint=model.name,digest=sha(model))
    (dest/'choice.json').write_text(json.dumps(note,indent=2,allow_nan=False))
    print('SELECTED',json.dumps(note),flush=True)
    subprocess.run([sys.executable,'pack_results.py',args.run,'models/'+args.run],check=True)
    print('FINISHED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--kind',choices=['A','B'],required=True)
    p.add_argument('--check',action='store_true')
    p.set_defaults(seed=779,n=1792,steps=2560,local_steps=104,full_steps=258,every=160,
          valid_seed=47914,lr=.000165,batches=17,local_mix=.39,sigma=.31,restart='',warm='../models/long263/iter0880.pt')
    args=p.parse_args()
    assert args.run.isidentifier()
    if args.check:verified(args.kind)
    else:train(args)
