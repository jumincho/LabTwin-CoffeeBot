"""Confidence-weighted MVS fusion and image-guided range correction from reserved-fold tracks.
Depth fitting uses only 70 percent of globally hashed tracks; predictions and alignment evaluated separately.
"""
from pyramid import *
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
target=metric/'fused'
models=['hy','da','pi']
def summary(v,a,cells=(24,36)):
    Z=np.stack([q['z'] for q in a])
    h,w=Z.shape[1:]
    confid=np.stack([q['conf'] for q in a])
    # Monotone robust rescaling avoids comparing unrelated uncertainty units.
    center=np.median(confid,axis=(1,2),keepdims=True)
    spread=np.quantile(np.abs(confid-center),.65,axis=(1,2),keepdims=True).clip(.0001,None)
    support=(.7+.3*np.tanh((confid-center)/spread)).astype('f')
    x,y,to,cal=pack(v,w,h)
    log=np.log(np.clip(Z,.02,30))
    targets=np.log(to)
    # Only calibration tracks set the per-view reliability.
    error=np.median(np.abs(log[:,y[cal],x[cal]]-targets[cal]),axis=1).astype('f')
    trust=1/(.006+error[:,None,None])
    med=np.median(log,axis=0)
    reweight=1/(1+(np.abs(log-med[None])/.056)**2)
    weight=support*reweight*trust
    fused=(log*weight).sum(0)/weight.sum(0)
    def stats(z):
        residual=np.abs(z[y[~cal],x[~cal]]/to[~cal]-1)
        return [np.median(residual),np.percentile(residual,90),np.mean(residual<.05)]
    init=np.exp(fused)
    before=stats(init)
    # Spatially smooth correction in log depth. Reject tracks close to motion boundaries.
    residual=targets-fused[y,x]
    use=cal&(abs(residual)<.13)
    xx=x[use];yy=y[use]
    r=residual[use]
    A=np.zeros((h,w),'f');B=A.copy()
    np.add.at(A,(yy,xx),r);np.add.at(B,(yy,xx),1.)
    N=max(9.,h/25.)
    # Evaluate kernel on a smaller grid, restore at sensor sample locations.
    def smooth(z):
        q=cv2.resize(z,(w//4,h//4),interpolation=cv2.INTER_AREA)*16.
        q=cv2.GaussianBlur(q,(0,0),N/4.)
        return cv2.resize(q,(w,h),interpolation=cv2.INTER_LINEAR)*2*np.pi*(N/4)**2
    n=smooth(B);correction=smooth(A)/(n+1.7)
    z=np.exp(fused+correction)
    after=stats(z)
    cf=support.mean(0)*np.mean(reweight,axis=0)
    cf*=.84+.16*np.clip(n/4,0,1)
    return z,cf,np.array([v['i'],len(x),int((~cal).sum()),*before,*after,*error],float)
def combine(v):
    a=[]
    for m in models:
        with np.load(metric/m/f"{v['i']:03d}.npz") as q:a.append(dict(z=q['z'],conf=q['conf']))
    return summary(v,a)
def reproject(args):
    index,views,neigh,zs,K,W=args
    z=zs[index][0];h,w=z.shape
    yy,xx=np.indices((h,w),'f')
    p=np.stack([(xx+.5)*z,(yy+.5)*z,z,np.ones_like(z)],0).reshape(4,-1)
    pts=np.linalg.inv(W[index]).astype('f')@p
    good=np.zeros_like(z);seen=good.copy();agree=good.copy()
    for j in neigh:
        nxt=zs[j][0];ww=nxt.shape[1];hh=nxt.shape[0]
        pred=(W[j].astype('f')@pts)[:3]
        dep=pred[2].reshape(h,w)
        xy=(pred[:2]/np.maximum(pred[2],.001)).reshape(2,h,w)-.5
        x,y=xy
        ok=(x>=1)&(x<ww-2)&(y>=1)&(y<hh-2)&(dep>.16)
        actual=cv2.remap(nxt,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        r=np.abs(actual-dep)/np.maximum(.10,dep)
        seen+=ok
        agree+=ok&(r<.047)
        good+=ok/(1+(r/.038)**2)
    # No free-space carving in unobserved regions. The multi-view score only changes confidence.
    bonus=np.where(seen>0,(good+.7)/(seen+.7),.78)
    cf=zs[index][1]*(.28+.72*bonus)
    v=views[index]
    np.savez(target/f"{v['i']:03d}.npz",z=z.astype('f'),conf=cf.astype('f'),support=agree.astype('u1'))
    return [v['i'],(seen>0).mean(),(agree>0).mean(),(agree>=2).mean()]
def fusion():
    target.mkdir(exist_ok=True);t=time.time()
    views=[x for x in cameras() if not x['test']]
    with ThreadPoolExecutor(max_workers=5) as pool:
        zs=[]
        for j,res in enumerate(pool.map(combine,views)):
            if j%50==0:print('CALIBRATE',j,time.time()-t)
            zs.append(res)
    reports=np.stack([q[2] for q in zs])
    np.savetxt(target/'depth.csv',reports,delimiter=',',header='id,total,fold,pre50,pre90,pre_5pct,p50,p90,under_5pct,hy,da,pi')
    print('DEPTH_CHECK',np.median(reports[:,3:],axis=0),np.mean(reports[:,3:],axis=0),'time',time.time()-t)
    C=np.array([v['pose'] for v in views])
    W=np.linalg.inv(C)
    K=[]
    for j,v in enumerate(views):
        h,w=zs[j][0].shape
        k=kmat(v,w,h)
        K.append(k)
        W[j,:3]=k@W[j,:3]
    jobs=[]
    for j,v in enumerate(views):
        pts=C[:,:3,3]
        dist=np.linalg.norm(pts-pts[j],axis=1)
        dot=C[:,:3,2]@C[j,:3,2]
        err=dist+.6*(1-dot)+np.maximum(.1-dist,0)*1.75
        err[j]=1.e3
        selected=[]
        for k in np.argsort(err):
            if k==j:continue
            if selected and np.min(np.linalg.norm(pts[selected]-pts[k],axis=1))<.038:continue
            if dot[k]<.23 and v['group']!='photo':continue
            selected.append(k)
            if len(selected)==6:break
        jobs.append((j,views,selected,zs,K,W))
    with ThreadPoolExecutor(max_workers=4) as pool:check=np.stack(list(pool.map(reproject,jobs)))
    print('CHECK_OVERLAP',np.mean(check[:,1:],axis=0),'photos',check[:6,1:],'time',time.time()-t)
    np.savetxt(target/'support.csv',check,delimiter=',',header='id,overlap_1,good_1,good_2')
if __name__=='__main__':fusion()
