"""Independent particle validation. Replay measured 200 Hz cup transforms with no model feedback.
A closed vessel wall except at the rim, mass conserving accounting in integer markers.
"""
import numpy as np,time,math,ctypes as ct,hashlib,sys,subprocess,shutil,os,argparse,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
import functools
@functools.lru_cache(maxsize=2)
def library(kick=False):
    nv=shutil.which('nvcc')
    if not nv:raise RuntimeError('CUDA compiler missing')
    cu=Path(__file__).with_name('particles.cu')
    ver=subprocess.check_output([nv,'--version']).decode().strip().splitlines()[-2]
    lib=BASE/'tmp'/('pbf_'+hashlib.sha256(cu.read_bytes()+ver.encode()).hexdigest()[:18]+'.so')
    lib.parent.mkdir(exist_ok=True,parents=True)
    if kick:lib=lib.with_name(lib.stem+'_drop.so')
    if not lib.exists():
        subprocess.run([nv,*(['-DRAYLEIGH_KICK'] if kick else []),'-O3','-std=c++17','-arch=sm_86','--shared','-Xcompiler','-fPIC',str(cu),'-o',str(lib)],check=True)
    print('CUDA',ver,lib.name,flush=True)
    f=ct.CDLL(str(lib)).liquid
    f.argtypes=[ct.c_int]*8+[ct.c_float]*7+[ct.c_void_p]*6
    f.restype=ct.c_int
    return f
def make_beakers(fill,spacing):
    # Coordinates in units of particle spacing. Two fixed layers sample the cup's side and base.
    n=len(fill);r=23.5/spacing;lo=-34./spacing;top=39./spacing
    def xygrid(limit):
        pad=math.ceil(limit);x,y=np.mgrid[-pad:pad+1,-pad:pad+1]
        rows=np.stack([x,y],-1).reshape(-1,2).astype('f')
        return rows[np.sum(rows**2,axis=1)<limit**2]
    walls=[]
    for k in range(2):
        ring=r+.5+k
        segments=round(2*np.pi*ring)
        a0=np.arange(segments)*(2*np.pi/segments)
        for j,z in enumerate(np.arange(lo+.5,top,1.)):
            a=a0+np.pi*(j%2)/segments
            walls.append(np.stack([ring*np.cos(a),ring*np.sin(a),a*0.+z],1))
        xy=xygrid(r+1.36)
        walls.append(np.column_stack([xy,np.full(len(xy),lo-.5-k)]))
    shell=np.vstack(walls)
    num=np.rint(np.asarray(fill)*1e3/(spacing**3)).astype(int)
    F=int(num.max());K=F+len(shell)
    b=np.zeros((n,K,4),'f')
    b[:,F:,:3]=shell;b[:,F:,3]=2.
    xy=xygrid(r-.31);rng=np.random.default_rng(63901)
    layers=[]
    for j in range(math.ceil(F/len(xy))):
        rows=xy[rng.permutation(len(xy))]
        layers.append(np.column_stack((rows,np.full(len(rows),lo+j+.503))))
    init=np.vstack(layers)[:F];init+=rng.uniform(-.01,.01,init.shape)
    assert init[:,2].max()<top
    b[:,:F,:3]=init
    b[:,:F,3]=np.arange(F)[None,:]<num[:,None]
    return b,F,num
def orient(q):
    x,y,z,w=np.moveaxis(q,-1,0)
    n=2./(q*q).sum(-1)
    return np.stack([1-n*(y*y+z*z),n*(x*y-z*w),n*(x*z+y*w),
                     n*(x*y+z*w),1-n*(x*x+z*z),n*(y*z-x*w),
                     n*(x*z-y*w),n*(y*z+x*w),1-n*(x*x+y*y)],-1).reshape(q.shape[:-1]+(3,3))
def control(pose,a):
    assert np.isfinite(pose).all()
    M,n,_=pose.shape
    subs=a.substeps
    k=int(a.settle*200)
    d=a.spacing*.001
    u=(np.arange(subs)+1.)[:,None,None]/subs
    dt=.005/subs
    mat=np.empty(((M-1+k)*subs,n,15),'f')
    # Integrate in local coordinates with inertial velocities. Linear translation and
    # shortest-arc normalized quaternion interpolation only between adjacent recorded poses.
    for g in range(0,n,4):
        p=pose[:,g:g+4].astype('d')
        P=np.diff(p[:,:,:3],axis=0)/(subs*d)
        if getattr(a,'moving',0):
            # A Galilean frame change for curriculum segments only. This treats fluid and
            # cup as initially comoving rather than exposing both to a spurious impulse.
            P=P-P[:1]
        qa=p[:-1,:,3:];qb=p[1:,:,3:]
        qb=qb*np.where((qa*qb).sum(2,keepdims=True)<0.,-1.,1.)
        q=(qa[:,None]*(1-u)+qb[:,None]*u).reshape(-1,p.shape[1],4)
        q=np.concatenate([p[0:1,:,3:],q])
        R=orient(q)
        t=mat[k*subs:,g:g+4]
        t[:,:,:9]=(R[1:].swapaxes(-1,-2)@R[:-1]).reshape(t.shape[0],t.shape[1],9)
        t[:,:,9:12]=np.einsum('qnij,qni->qnj',R[1:],P.repeat(subs,axis=0))
        t[:,:,12:]=R[1:,:,2,:]*(-9.81*dt*dt/d)
        mat[:k*subs,g:g+4,:9]=np.eye(3).reshape(9)
        mat[:k*subs,g:g+4,9:12]=0.
        mat[:k*subs,g:g+4,12:]=R[0,:,2,:]*(-9.81*dt*dt/d)
    assert np.isfinite(mat).all()
    return mat
def cohesion(sigma,dt,spacing,rho=1000.):
    return 15./np.pi*(sigma*.001)*dt**2/(rho*(spacing*.001)**3)
def solve(pose,fill,a,path=None,save=()):
    start=time.time();run=library()
    B=len(fill);D=a.spacing
    initial,F,num=make_beakers(fill,D)
    updates=control(pose,a)
    N=initial.shape[1]
    watched=np.ascontiguousarray(save,dtype='i')
    assert ((watched>=0)&(watched<B)).all()
    stride=a.substeps
    sample=a.every*stride
    T=len(updates)//stride
    metrics=np.empty((T,B,10),'f');faults=np.zeros((2,B),'i')
    traj=np.zeros((len(updates)//sample,len(watched),F,4),'f')
    if path is not None:print('BATCH',B,'counts',num,'resolution',a.spacing,'substeps',stride,'iterations',a.iters,flush=True)
    arrays=[initial,updates,metrics,faults,traj,watched]
    assert all(f.flags['C_CONTIGUOUS'] for f in arrays)
    status=run(B,N,F,len(updates),a.iters,stride,sample,len(watched),D,a.relax,a.eps,a.visc,a.density,cohesion(getattr(a,"sigma",0.),.005/stride,D),getattr(a,"wet",.5),*[q.ctypes.data for q in arrays])
    assert status==0,status
    keep=metrics[:,:,0].astype('i')
    assert np.all(keep[1:]<=keep[:-1]) and (keep[:1]<=num).all()
    assert np.isfinite(metrics).all()
    mass=np.asarray(fill)/num
    loss=(num-keep)*mass
    level=metrics[:,:,8]*D+34.+D*.43
    side=metrics[:,:,9]*D+34.+D*.43
    level=np.where(keep>0,level,0.);side=np.where(keep>0,side,0.)
    cent=metrics[:,:,1:4]/keep.clip(1)[:,:,None]*D
    density=metrics[:,:,4]/keep.clip(1)
    clock=(np.arange(T)+1-int(a.settle*200))/200.
    out=dict(raw=metrics,overflow=loss,highest=level,wall=side,density=density,count=num,remaining=keep,invalid=faults[1],
            truncation=faults[0],mass=mass,fill=fill,time=clock,com=cent,spacing=D,duration_s=time.time()-start,
            params=json.dumps(vars(a)),source=hashlib.sha256(pose.tobytes()).hexdigest(),captured=watched)
    if path is not None:np.savez(path,**out)
    if path is not None and len(watched):
        pos=traj[...,:3]*D
        pos[traj[...,3]==0]=np.nan
        np.savez(path.with_suffix('.markers.npz'),p=pos.astype('f2'),t=clock[a.every-1::a.every],captured=watched,count=num[watched])
    if path is not None:print('DONE',str(path),round(time.time()-start,3),'seconds',flush=True)
    if path is not None:print('LOST',loss[-1].round(2).tolist(),'neighbour_overflow',faults[0].sum(),'numerical',faults[1].sum(),flush=True)
    assert int(faults[1].sum())==0 and int(faults[0].sum())==0,'Inspect numerical / list-capacity diagnostics'
    return out
def test(a,path):
    fill=np.array([60.,82.,60.,60.,60.,60.,72.,72.])
    t=np.arange(801)*.005
    px=np.zeros((len(t),len(fill),7),'d');px[:,:,-1]=1.
    ease=lambda f:(3-2*f.clip(0,1))*f.clip(0,1)**2
    for i,deg in [(2,21.),(3,78.),(4,145.)]:
        angle=np.radians(deg)*ease((t-.2)/1.65)
        px[:,i,4]=np.sin(angle*.5);px[:,i,6]=np.cos(angle*.5)
    for i,(dx,dur) in enumerate([(.009,.116),(.035,.092),(.014,.12)],5):
        px[:,i,0]=dx*ease((t-.2)/dur)
    d=solve(px,fill,a,path,[0,3,5] if a.markers else [])
    z=d['time']>2.35;f=d['time']>.318
    print('CHECK height_mm',np.round(np.median(d['highest'][z],axis=0),3),'nominal',(fill*1e3/(np.pi*23.5**2)).round(3))
    print('COM',np.median(d['com'][z,:,2],axis=0).round(2),'density',np.median(d['density'][z],axis=0).round(3))
    for i in [5,7]:
        x=d['com'][f,i,0]
        q=np.fft.rfftfreq(4096,.005);w=np.abs(np.fft.rfft((x-x.mean()),4096));peak=q[1+np.argmax(w[1:])]
        theory=math.sqrt(9.81*1.84118/.0235*math.tanh(1.84118*fill[i]*1e3/(math.pi*23.5**3)))/(2*math.pi)
        print('MODE',i,peak,theory,'range',np.ptp(x))
    return d
def main(a):
    name=BASE/'records'/a.run
    name.mkdir(exist_ok=False,parents=True)
    out=name/'controls.npz'
    test(a,out)
    if a.input:
        data=np.load(BASE/'records'/a.input)
        raw=data['pose'];rawfill=data['fill']
        selected=np.arange(len(rawfill)) if not a.ids else np.array([int(t) for t in a.ids.split(',')])
        for i in range(0,len(selected),a.batch):
            idx=selected[i:i+a.batch];p=raw[:,idx];f=rawfill[idx]
            if a.limit:p=p[:a.limit+1]
            save=[j for j,z in enumerate(idx) if str(z) in a.markers.split(',')]
            dest=name/f'trial{i:03d}.npz'
            np.save(dest.with_suffix('.index.npy'),idx)
            solve(p,f,a,dest,save)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(run='pbf',input='',spacing=3.55,substeps=3,iters=5,settle=.8,eps=.035,relax=.65,density=1.0,visc=.046,every=8,
            sigma=0.,wet=.5,moving=0,ids='',markers='',limit=0,batch=16).items():p.add_argument('--'+k,type=type(d),default=d)
    main(p.parse_args())
