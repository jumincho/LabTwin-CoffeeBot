"""Selection on perturbed validation scenarios, never using final ID or OOD scores.
Coordinates and fill/speed come from the measured twin. The walking dynamics here
are learned and approximate. This stage only ranks candidates for real simulation.
"""
from duration import *
from types import SimpleNamespace
import sys,os
class Screening(Route):
    def sample(self,n,seed,train,short):
        assert not train
        # Preserve original scene clocks in row order. Change all four traffic clocks
        # by the same amount before starting each stress trial, independently of actions.
        _,cases,_,zones,_=self.pool.pick(n,'valid',seed,0)
        c=T(self.pool.sets['valid'][:n].copy())
        gen=torch.Generator(device=D).manual_seed(13*seed+59)
        first=6.4
        start=(self.bank.t[:,None]>=first)&(self.bank.t[:,None]<first+.101)
        x,indices=self.bank.draw(n,'valid',seed+43,start)
        stamps=T(self.bank.t[indices[:,0]])
        x[:,174]=c[:,2]
        c[:,[11,20,21,24]]+=self.delay
        c[:,29]*=self.noise
        return x,c,stamps,zones,gen
def main(name):
    rl.seed_all(35141)
    a=SimpleNamespace(n=1280,full_steps=258,local_steps=104)
    base=Path('../models')/name
    folder=Path('../models')/('screen_'+name)
    folder.mkdir(exist_ok=False)
    variants=[(0.,1.),(-1.8,1.),(1.8,1.),(-3.6,1.45),(3.6,1.45),(0.,2.),(.6,1.)]
    sim=Screening(a)
    assert len(sim.pool.sets['valid'])==a.n
    options=sorted(base.glob('iter*.pt'))
    print('SCANNING',len(options),name,flush=True)
    t=time.time();results=[]
    for path in options:
        net=rl.Agent.load(path)
        results0=[]
        for i,(delay,scale) in enumerate(variants):
            sim.delay=delay;sim.noise=scale
            _,x=sim.rollout(net,62781+i,False,False)
            x.update(delay=delay,noise=scale,seed=62781+i)
            results0.append(x)
        s=np.array([x['model_success'] for x in results0])
        f=np.array([x['by_family'] for x in results0])
        d=float(np.mean([x['duration'] for x in results0]))
        rank=.53*s.mean()+.27*s.min()+.2*f.mean(0).min()
        item=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rank=rank,mean=s.mean(),worst=s.min(),weakest=f.mean(0).min(),
            duration=d,results=results0)
        results.append(item)
        print('SCREEN',name,path.name,round(rank,6),s.round(4),round(d,2),round(time.time()-t,1),flush=True)
        (folder/(path.stem+'.json')).write_text(json.dumps(item,indent=1,allow_nan=False))
    top=sorted(results,key=lambda x:(-x['rank'],x['duration'],x['path']))
    (folder/'order.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='results'} for x in top],indent=1,allow_nan=False))
    print('TOP3',[(x['path'],x['rank']) for x in top[:3]],flush=True)
    for item in top[:2]:
        net=rl.Agent.load(item['path'])
        sim.delay=0.;sim.noise=1.
        data={}
        for mode in ['policy','blind','no_history','no_map']:
            _,answer=sim.rollout(net,62781,False,False,mode)
            data[mode]=answer
        print('PROXY_ABLATION',item['path'],{k:v['model_success'] for k,v in data.items()},flush=True)
        (folder/(Path(item['path']).stem+'_matched.json')).write_text(json.dumps(data,indent=1,allow_nan=False))
if __name__=='__main__':main(sys.argv[1])
