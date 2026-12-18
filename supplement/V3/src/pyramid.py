"""Condition three trained MVS networks on a common solution, reserve tracks for calibration checks."""
from fielddata import *
import argparse, time
root=out/'native';metric=root/'metric'
sys.path[:0]=[str(R/'hy'),str(R/'pi3src')]
def cameras(add=False):
    meta=json.loads((metric/'views.json').read_text())
    if add:meta+=json.loads((metric/'holdout.json').read_text())
    return meta
def read_v(v,w=None,h=None):
    file=(root if v['group']=='query' else root/'images')/v['source']
    x=cv2.imread(str(file))
    assert x is not None and x.shape[:2]==(v['h'],v['w']),file
    k=np.array(v['K'])
    x=cv2.undistort(x,k,np.array([v['radial'],0.,0.,0.]))
    if w is not None:x=cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA)
    return x[:,:,::-1].copy()
def kmat(v,w,h):
    K=np.array(v['K'])
    K[0]*=w/v['w'];K[1]*=h/v['h']
    return K
def pack(v,w,h):
    path=metric/f"points_{v['i']:03d}.npy"
    xyz=np.load(path)
    C=np.array(v['pose'])
    q=(xyz-C[:3,3])@C[:3,:3]
    K=kmat(v,w,h)
    uv=q@K.T; u,p=np.floor(uv[:,:2]/uv[:,2:]).astype(int).T
    good=(u>=0)&(u<w)&(p>=0)&(p<h)&(q[:,2]>.13)
    sample=xyz.view(np.uint32).astype(np.uint64)
    # Identical world point => identical fold across all observations.
    split=((sample[:,0]*12347+sample[:,1]*8951+sample[:,2]*6841)%10)<7
    return u[good],p[good],q[good,2],split[good]
def condition(v,z,c):
    h,w=z.shape
    u,p,truth,mask=pack(v,w,h)
    d=z[p,u].clip(.01,None)
    scale=np.median(truth[mask]/d[mask])
    assert np.isfinite(scale) and mask.sum()>6,(v['i'],len(d),mask.sum())
    ratio=np.abs(d*scale/truth-1)
    report=[v['i'],len(d),np.sum(mask),scale,*np.percentile(ratio[~mask],[50,90]),(ratio[~mask]<.05).mean()]
    return (z*scale).astype('<f4'),c.astype('<f4'),report
def network(k):
    if k=='pi':
        from pi3.models.pi3x import Pi3X
        model=Pi3X.from_pretrained(str(R/'weights/pi3')).eval().cuda()
    elif k=='da':
        from depth_anything_3.api import DepthAnything3
        model=DepthAnything3.from_pretrained(str(R/'weights/da3')).eval().cuda()
    elif k=='hy':
        from hyworld2.worldrecon.pipeline import WorldMirrorPipeline
        m=WorldMirrorPipeline.from_pretrained(str(R/'weights'),disable_heads=['gs','normal','points'],enable_bf16=True)
        model=m.model
    else:raise ValueError(k)
    @torch.no_grad()
    def infer(ims,C,K):
        if k=='da':
            rgb=(ims-tensor([.485,.456,.406])[:,None,None])/tensor([.229,.224,.225])[:,None,None]
            y=model(rgb,extrinsics=model._normalize_extrinsics(torch.linalg.inv(C)),intrinsics=K,export_feat_layers=[])
            return y['depth'],y['depth_conf']
        if k=='pi':
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model(ims,intrinsics=K,poses=C)
            return y['local_points'][...,2],y['conf']
        y=model(views=dict(img=ims,camera_poses=torch.linalg.inv(C[:,0:1])@C,camera_intrs=K),cond_flags=[1,0,1],is_inference=True)
        return y['depth'],y['depth_conf']
    return infer
def save(v,f,z,c):
    z,c,r=condition(v,z,c)
    assert np.isfinite(z).all() and np.isfinite(c).all()
    cf=1/(1+np.exp(-np.clip(c,-8,8))) if np.min(c)<0 else c
    np.savez(f/f"{v['i']:03d}.npz",z=z,conf=cf,report=r)
def run(name,chunk=8):
    t=time.time();dest=metric/name;dest.mkdir(exist_ok=True)
    meta=cameras()
    torch.manual_seed(2049)
    net=network(name)
    groups=[[v for v in meta if v['group']==x and not v['test']] for x in ['photo','video']]
    for seq in groups:
        photo=seq[0]['group']=='photo'
        w,h=(504,672) if photo else (378,672)
        b=min(len(seq),chunk)
        for j in range(0,len(seq),b):
            vs=seq[min(j,len(seq)-b):min(j,len(seq)-b)+b]
            if all((dest/f"{v['i']:03d}.npz").exists() for v in vs):continue
            assert len(vs)>1
            images=tensor([read_v(v,w,h) for v in vs]).permute(0,3,1,2)[None]/255.
            C=tensor([v['pose'] for v in vs])[None]
            K=tensor([kmat(v,w,h) for v in vs])[None]
            Y,F=net(images,C,K)
            for k,v in enumerate(vs):
                z=Y[0,k].squeeze().float().cpu().numpy()
                c=F[0,k].squeeze().float().cpu().numpy()
                assert z.shape==c.shape==(h,w)
                save(v,dest,z,c)
            print('PACKAGE',vs[0]['i'],vs[-1]['i'],round(torch.cuda.max_memory_allocated()/1.e9,2),round(time.time()-t,1),flush=True)
            del Y,F
    report=np.stack([np.load(dest/f"{v['i']:03d}.npz")['report'] for v in meta if not v['test']])
    np.savetxt(dest/'stats.csv',report,delimiter=',',header='id,support,calibration,scale,median,p90,under_5pct')
    print('SUMMARY',name,'median',np.median(report[:,4:],axis=0),'mean',report[:,4:].mean(0),'photos',report[:6,4:])
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 8)
