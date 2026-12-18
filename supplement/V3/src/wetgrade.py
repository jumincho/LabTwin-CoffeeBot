"""Replay each carried cup through an independent marker solver. No manually excluded trajectories."""
from types import SimpleNamespace
from particlecheck import *
def params(index=0,sigma=0.,init=.35):
    d,subs,it,vis=[(3.55,3,5,.046),(2.75,4,6,.038),(2.10,5,7,.030)][index]
    return SimpleNamespace(spacing=d,substeps=subs,iters=it,visc=vis,relax=.65,density=1.,eps=.035,every=8,
        settle=init,moving=1,wet=.5,sigma=sigma)
def labels(pose,fill,p,batch=64):
    parts=[]
    for i in range(0,len(fill),batch):
        result=solve(pose[:,i:i+batch],fill[i:i+batch],p)
        cut=int(p.settle*200)
        assert (result['overflow'][:cut]==0).all()
        a=slice(cut,None)
        # Track the highest side and any marker approaching the lip, plus center-of-mass deflection.
        z=result['raw'][a]
        parts.append(np.stack([result['overflow'][a],result['highest'][a],result['wall'][a],z[:,:,6],z[:,:,7],
            np.linalg.norm(result['com'][a,:,:2],axis=2),result['com'][a,:,2]],2).astype('f'))
    return np.concatenate(parts,1)
def report(group,key):
    q=np.load(group)
    meta=q['settings'];rows=q['option']
    W=np.load(key)['fluid'];loss=W[-1,:,0]
    height=W[60:,:,1].max(0)-q['fill']*1000./(np.pi*23.5**2)
    p99=np.quantile(W[60:,:,1],.99,axis=0)-q['fill']*1000./(np.pi*23.5**2)
    for j in range(len(meta)):
        s=rows==j
        print('ARM_GRADE',j,float((loss[s]>0).mean()),np.round([np.mean(loss[s]),np.median(loss[s]),np.mean(p99[s]),np.median(height[s]),W[60:,s,5].mean()],4),flush=True)
def main(a):
    dest=BASE/'records'/a.run
    dest.mkdir(exist_ok=False,parents=True)
    for g in sorted((BASE/'records'/a.input).glob('group*.npz')):
        x=np.load(g)
        for condition in a.cases.split(','):
            index,sigma=condition.split('_');p=params(int(index),float(sigma))
            st=time.time()
            v=labels(x['pose'],x['fill'],p,batch=a.batch)
            out=dest/(g.stem+'_'+condition+'.npz')
            np.savez(out,fluid=v,params=json.dumps(vars(p)),source=hashlib.sha256(g.read_bytes()).hexdigest())
            print('FINISHED_MARKERS',out.name,time.time()-st,flush=True)
            report(g,out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(input='id_arm',run='grade_arm',cases='0_0,1_48',batch=64).items():p.add_argument('--'+k,type=type(d),default=d)
    main(p.parse_args())
