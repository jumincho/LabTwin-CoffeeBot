"""Independent slow-pour and spatial-refinement controls for the particle solver.
No transport episode influences these cases or the reference formula. Time units are seconds.
"""
from particlecheck import *
from types import SimpleNamespace
levels=[(3.55,3,5,.046,24),(2.75,4,6,.038,24),(2.10,5,7,.030,12),
        (1.70,6,8,.024,12),(1.40,8,9,.020,6)]
def setting(i,s):
    d,j,k,v,_=levels[i]
    return SimpleNamespace(spacing=d,substeps=j,iters=k,visc=v,sigma=s,eps=.035,relax=.65,
        density=1.,wet=.50,every=8,settle=.8,moving=0)
def capacity(theta,r=23.5,h=73.):
    # Integral of water columns, bounded below by the cup bottom and above by
    # the horizontal plane through the lowest lip point, assuming zero capillarity.
    y=np.linspace(-r,r,16385)
    width=2.*np.sqrt((r*r-y*y).clip(0.))
    area=width*(h-(y+r)*np.tan(np.deg2rad(theta))).clip(min=0.)
    return np.sum((area[1:]+area[:-1])*.5)*(2.*r/(len(y)-1))*.001
def tilt():
    fill=np.repeat(np.array([60.,82.]),12)
    angle=np.tile(np.array([0.,30.,44.,48.,52.,56.,60.,64.,68.,72.,76.,80.]),2)
    t=np.arange(1201)*.005
    q=np.zeros((len(t),len(fill),7),'d')
    f=((t-.25)/4.).clip(0.,1.)
    amp=f**3*(10.-15.*f+6.*f**2)
    a=amp[:,None]*np.deg2rad(angle[None,:])*.5
    q[:,:,4]=np.sin(a);q[:,:,6]=np.cos(a)
    target=np.array([max(0.,u-capacity(v)) for u,v in zip(fill,angle)])
    assert abs(capacity(0)-np.pi*23.5**2*.073)<.001
    return q,fill,angle,target
def run(batch):
    folder=BASE/'records'/('tipping_'+batch)
    folder.mkdir(exist_ok=False)
    q,fill,angle,target=tilt()
    np.savez(folder/'reference.npz',pose=q,fill=fill,degrees=angle,reference_ml=target)
    st=time.time();stats=[]
    for i in map(int,batch):
        n=levels[i][-1]
        for s in (0,48):
            p=setting(i,s);data=[]
            for a in range(0,len(fill),n):
                dest=folder/f'level{i}_s{s:02d}_from{a:02d}.npz'
                z=solve(q[:,a:a+n],fill[a:a+n],p,dest)
                assert (z['overflow'][z['time']<=.25]==0.).all()
                data.append(z['overflow'][-1].tolist())
            obs=np.concatenate(data)
            row=dict(res=i,mm=p.spacing,sigma=s,measured=obs.tolist(),mae=float(abs(obs-target).mean()),
                bias=float(np.mean(obs-target)),final_seconds=time.time()-st)
            stats.append(row)
            print('TILT_RESULT',i,s,row['mae'],row['bias'],row['final_seconds'],flush=True)
            (folder/'tilt.json').write_text(json.dumps(stats,indent=1,allow_nan=False))
    print('TILT_COMPLETE',batch,flush=True)
def swept(i):
    # Every trajectory in the original development pilot, successful or otherwise.
    raw=np.load(BASE/'records'/'pilot240_cups.npz')
    ids=np.arange(48);n=levels[i][-1];assert len(raw['fill'])==48
    folder=BASE/'records'/('resolution_'+str(i));folder.mkdir(exist_ok=False)
    for a in range(0,len(ids),n):
        idx=ids[a:a+n]
        path=folder/('trial%03d.npz'%a)
        np.save(path.with_suffix('.index.npy'),idx)
        solve(raw['pose'][:,idx],raw['fill'][idx],setting(i,48),path)
def main(branch):
    def pack(tag,parts):subprocess.run([sys.executable,'pack_results.py',tag,*parts],check=True)
    run(branch)
    i=int(branch[-1]);assert i in [3,4]
    pack('tipping_'+branch,['records/tipping_'+branch])
    swept(i)
    pack('resolution_'+str(i),['records/resolution_'+str(i)])
if __name__=='__main__':main(sys.argv[1])
