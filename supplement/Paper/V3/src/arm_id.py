"""Paired arm identification using physically carried, independently recorded states.
No outcome-selected starts and no position/velocity overwrite within a trajectory.
"""
from balance import *
from servo import set_servo
import itertools
from pathlib import Path
def grid():
    # Each variant varies the same four groups of arm controls.
    space=[(.69,2.50,0.,0.,1.,1.,1.)]
    for g in (.36,.48,.58,.63,.75,.82,.92,1.,1.10):
        space.append((g,2.5,0.,0.,1.,1.,1.))
    for s in (1.35,1.90,3.50,4.8):
        for g in (.56,.70,.84):
            space.append((g,s,0.,0.,1.,1.,1.))
    for w in (.0015,.003,.006,-.0015,-.003):
        space.append((.69,2.5,0.,w,1.,1.,1.))
    for tc in (.0015,.003,.005,.01):
        space.append((.69,2.5,tc,0.,1.,1.,1.))
    space.append((.69,2.50,0.,0.,1.,1.,.76))
    return np.asarray(space)
def grid2():
    space=[]
    for g in [.65,.80,.95,1.10]:
        for m,l,q in itertools.product([.75,1.15],[.8,1.2],[.72,1.]):
            space.append((g,3.50,0.,0.,m,l,q))
    return np.array(space)
def grid3():
    # stiffness, gain, target bandwidth (rad/s), notch depth, velocity lead, angular bandwidth, drive-acceleration lead
    rows=[]
    for w,z in [(125**.5,0.),(125**.5,1.),(8.,0.),(8.,1.),(6.2,.85),(5.5,0.),(13.,1.),(10.,.8)]:
        for extra,ac in [(0.,.0),(1.,.0),(1.,.006),(1.,.012)]:
            lead=extra*min(.112,1.97/w-.176+.044*z)
            rows.append((2.50,.69,w,z,lead,.16,ac))
    return np.array(rows)
def grid4():
    # Cross an acceleration lead with arm speed compensation and the arm extension setting.
    rows=[]
    for g in (.62,.78,.92,1.):
        for x in (.009,.016,.023,.031):
            for r in (.405,.357):
                rows.append((2.50,g,13.,1.,.020,r,x))
    return np.asarray(rows)
def grid5():
    rows=[]
    for reach in (.405,.432,.458,.482):
        for lead in (.02,.074,.134,.18):
            for accel in (.012,.027):
                rows.append((2.5,.78,13.,1.,lead,reach,accel))
    return np.asarray(rows)
def attach(e,trip):
    raw=[]
    orig=trip.sm.step
    def sub():
        raw.append(e.cup())
        orig()
    e._apply_action=sub
    return raw
def metrics_a(pose,fluid,dist):
    p=pose[:,:,:3].astype('d')
    acc=np.diff(p,n=2,axis=0)*4e4
    # allow 0.3 s to transition from the checkpoint's recorded control law
    acc=acc[60:]
    def rms(x):return np.sqrt(np.mean(np.sum(x**2,axis=2),axis=0))
    lo=np.fft.rfftfreq(len(acc),.005);s=np.fft.rfft(acc,axis=0)/len(acc)
    def band(a,b):return (np.sum(np.abs(s[(lo>=a)&(lo<b)])**2,axis=(0,2))*2.).clip(0.)**.5
    f=fluid[15:]
    crest=np.linalg.norm(f[:,:,:2],axis=2)*1000.
    return np.stack([dist,rms(acc),rms(acc[:,:,:2]),rms(acc[:,:,2:]),band(1.5,3.6),band(3.6,5.2),band(5.2,7.),band(7.,20.),band(20.,101.),
            crest.max(0),crest.mean(0),np.rad2deg(f[:,:,7].max(0)),fluid[-1,:,6],pose[:,:,2].min(0)],1)
def config(e,trip,cfg):
    g,k,tau,acc,m,l,q=cfg.T
    srv=trip.sm
    ratio=set_servo(e,k,k.sqrt())
    ratio[:,3]*=m;ratio[:,4:]*=l[:,None]
    srv.ratio=ratio
    srv.gain=g
    srv.tau=(srv.dt/(srv.dt+tau))[:,None]
    srv.acc=acc[:,None]
    trip.speed*=q
    return srv
def config3(e,trip,cfg):
    from suspension import Suspension
    k,g,w,z,lead,rate,acc=cfg.T
    srv=trip.sm
    srv.ratio=set_servo(e,k,k.sqrt())
    srv.gain=g;srv.acc=acc[:,None]
    ref=Suspension(trip)
    ref.rate=w;ref.atten=z;ref.lead=lead
    if float(rate[0])>.3:
        ref.extend=rate
    else:ref.rateyaw=rate
    return srv
def run(e,a):
    rl.seed_all(a.seed)
    bank=Bank()
    cfg={1:grid,2:grid2,3:grid3,4:grid4,5:grid5}[a.grid]()
    folder=Path('../records')/a.run
    folder.mkdir(exist_ok=False,parents=True)
    for b in range(a.repeat):
        x,ix=bank.moving(a.n,'train',a.seed+b)
        j=np.random.default_rng(21901+b).permutation(e.n)
        starts=j%a.n;option=j//a.n
        st=x[torch.as_tensor(starts,device=D)]
        trip=initialize_from_physics(e,st)
        wet_tiles(e,e.zeros.long()-1,e.zeros.long()-1)
        (config3 if a.grid>=3 else config)(e,trip,T(cfg[option]))
        if a.grid==5:base_lead=trip.nav.c.lead
        raw=attach(e,trip);fluid=[];act=[];ts=time.time()
        for i in range(a.length):
            if a.grid==5:trip.nav.c.lead=base_lead*ease(e.zeros+i/56.)
            if a.grid>=4:trip.nav.reach=.405+(trip.nav.c.extend-.405)*ease(e.zeros+i/42.)
            trip.step(10.+.02*i)
            if a.grid>=3:act.append(torch.cat((trip.ref,trip.nav.a[:,None],grip(e.body(e.pi)),e.base(),e.body(e.ti),trip.cmd,e.a.joint_pos.torch[:,e.ri]),1))
            fluid.append(trip.fluid)
        trip.sm.stop()
        raw.append(e.cup())
        raw=torch.stack(raw).cpu().numpy()
        fluid=torch.stack(fluid).cpu().numpy()
        fill=trip.fill.cpu().numpy()
        dist=(e.base()[:,:2]-st[:,:2]).norm(dim=-1).cpu().numpy()
        y=metrics_a(raw,fluid,dist)
        np.savez(folder/f'group{b:03d}.npz',pose=raw,fluid=fluid,fill=fill,dist=dist,indices=ix[starts],start=starts,option=option,settings=cfg,metrics=y,act=torch.stack(act).cpu().numpy() if act else [])
        print('GROUP',b,time.time()-ts,'valid',np.isfinite(y).all(1).sum(),'kept',sum(y[:,-1]>.60),flush=True)
        for u in range(len(cfg)):
            print('ARM',u,cfg[u].round(4),np.median(y[option==u],axis=0).round(3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(run='id_arm',seed=24057,grid=1,n=16,length=305,repeat=2).items():p.add_argument('--'+k,type=type(d),default=d)
    a=p.parse_args()
    variable(a.n*32,run,a,seed=a.seed)
