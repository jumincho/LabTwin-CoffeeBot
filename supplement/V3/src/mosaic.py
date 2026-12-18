"""Recover a horizontal, metre-scale floor from multiview RGB-D, excluding all evaluation images.
World coordinates (m) have their origin at the bottom left of the texture. UV = (x/8.1,y/11.7).
Registration uses the depth surface only to decide visibility. It never changes a robot pose.
"""
from pyramid import *
import cv2, json, hashlib
import scipy.ndimage as ndi
from pathlib import Path
base=Path(__file__).resolve().parents[1];twin=base/'Twin'
def mat(x):return np.asarray(x,dtype='f')
def choose(i,z,imshape,k,p,conf,mask):
    # Find depth samples consistent with Z=0, with a separate tolerance for depth-scale errors.
    h,w=z.shape
    y,x=np.indices((h,w),dtype='f')
    x=(x+.5-k[0,2])/k[0,0];y=(y+.5-k[1,2])/k[1,1]
    dz=p[2,0]*x+p[2,1]*y+p[2,2]
    height=p[2,3]+z*dz
    f=(abs(height)<.11)&(dz<-.205)&np.isfinite(z)&(conf>.12)&~mask
    flat=np.logical_and.reduce([f,np.abs(np.gradient(height,axis=1))<.028,np.abs(np.gradient(height,axis=0))<.031])
    cs=np.clip(-dz,.1,1)
    wt=np.maximum(0,1-(height/.11)**2)**2*(conf+.04)**1.5*cs**2.1
    flat=cv2.erode(flat.astype('uint8'),np.ones((3,3),'uint8'))>0
    w=np.where(flat,wt,0.)
    return w,flat,height,x,y,dz
def raster(v,pack,d,sz):
    i=v['i'];p=mat(v['pose'])
    c=np.load(metric/'fused'/f'{i:03d}.npz')
    z=mat(c['z']);conf=mat(c['conf'])
    if i<6:z=z*json.loads((metric/'planes.json').read_text())[i]
    h,w=z.shape
    M,N=sz
    mask=np.zeros((h,w),bool)
    if i>=6:
        mask=cv2.resize(np.unpackbits(pack[str(i)],axis=1),(w,h),interpolation=cv2.INTER_NEAREST)
        mask=cv2.dilate(mask,np.ones((9,9),'uint8')).astype(bool)
    K=mat(kmat(v,w,h));weights,valid,err,x,y,dz=choose(i,z,(h,w),K,p,conf,mask)
    if valid.sum()<160:return
    t=-p[2,3]/dz[valid]
    pos=(np.stack((x[valid],y[valid],np.ones_like(t)),1)@p[:2,:3].T)*t[:,None]+p[:2,3]
    xmin,ymin=np.maximum(0,np.floor(pos.min(0)*d).astype(int)-3)
    xmax,ymax=np.minimum([N,M],np.ceil(pos.max(0)*d).astype(int)+3)
    if xmax<=xmin or ymax<=ymin:return
    # Inverse floor homography. Colour samples use the undistorted native image, never resized depth RGB.
    r=p[:3,:3].T;H=K@np.stack((r[:,0],r[:,1],-r@p[:3,3]),1)
    yy,xx=np.indices((ymax-ymin,xmax-xmin),dtype='f');xx=(xx+xmin+.5)/d;yy=(yy+ymin+.5)/d
    xx=xx.astype('f');yy=yy.astype('f')
    a,b,c=mat(H)
    depth=c[0]*xx+c[1]*yy+c[2];iv=1./np.maximum(.1,depth)
    u=(a[0]*xx+a[1]*yy+a[2])*iv;w1=(b[0]*xx+b[1]*yy+b[2])*iv
    weight=cv2.remap(weights,u-.5,w1-.5,cv2.INTER_LINEAR)
    ix,jx=np.where((weight>.00012)&(depth>.24))
    if len(ix)<60:return
    wt=weight[ix,jx]
    px=u[ix,jx]*v['w']/w-.5;py=w1[ix,jx]*v['h']/h-.5
    # A small number of saturated highlights and occluders produce inconsistent depth; reject chromatic outliers.
    rgb=read_v(v)
    # OpenCV remap has a signed 16-bit output dimension bound. Sample bilinearly in flat blocks.
    x0=px.astype(np.int32).clip(0,v['w']-2);y0=py.astype(np.int32).clip(0,v['h']-2)
    a=(px-x0)[:,None].clip(0,1).astype('f');b=(py-y0)[:,None].clip(0,1).astype('f')
    color=(rgb[y0,x0]*(1-a)+rgb[y0,x0+1]*a)*(1-b)+(rgb[y0+1,x0]*(1-a)+rgb[y0+1,x0+1]*a)*b
    luma=color.mean(1);chroma=np.ptp(color,axis=1)
    wt*=np.clip((49.-chroma)/32.,0.,1.)*np.clip((luma-42.)/56.,0.,1.)*np.clip((250.-luma)/35.,0.,1.)
    # Prefer sharp all-room stills where independent video frames do not show the ground.
    if v['group']=='photo':wt*=4.7
    pix=(ix+ymin)*N+(jx+xmin)
    return pix.astype('i'),wt.astype('f'),color.astype('f')
def finalise(d=200):
    t=time.monotonic()
    pack=np.load(metric/'transient.npz');M=round(11.7*d);N=round(8.1*d)
    agg=np.zeros((M*N,4),'f');count=np.zeros(M*N,'u2');cache=[]
    for v in cameras(True):
        if v['test']:continue
        stamp=raster(v,pack,d,(M,N))
        if not stamp:continue
        pix,wt,rgb=stamp;cache.append((v['i'],pix,wt,np.rint(rgb).astype('uint8')))
        count[pix]+=(wt>.002)
        agg[pix,:3]+=rgb*wt[:,None];agg[pix,3]+=wt
        if len(cache)%12==0:print('FLOOR',v['i'],len(cache),len(pix),time.monotonic()-t,flush=True)
    def normalized(a):return a[:,:3]/a[:,3:].clip(1.e-9)
    # Two Cauchy reweighting iterations reject people, feet, shadows and near-floor furniture.
    for tau in (28.,16.):
        center=normalized(agg)
        agg.fill(0)
        best=np.zeros(M*N,'f')
        top=np.zeros((M*N,3),'f')
        for i,q,w,col in cache:
            residual=(col-center[q]).mean(1)
            s=w/(1.+(residual/tau)**2)
            agg[q,:3]+=col*s[:,None];agg[q,3]+=s
            change=s>best[q];best[q[change]]=s[change];top[q[change]]=col[change]
    val=normalized(agg)
    rgb=np.minimum(.18*top+.82*val,255.).reshape(M,N,3).copy()
    w=agg[:,3].reshape(M,N);n=count.reshape(M,N);known=w>.0018
    # Fill only unseen floor pixels from a multiresolution normalized blur. Leave a coverage map for ablation.
    weight=np.minimum(w*20.,1.)*known
    layers=[(rgb,weight)]
    while min(weight.shape)>8:
        s=cv2.pyrDown(weight)
        rgb=cv2.pyrDown(rgb*weight[:,:,None])/s[:,:,None].clip(1e-8)
        weight=np.minimum(s*2.,1.)
        layers.append((rgb,weight))
    rgb=np.where((weight>.01)[:,:,None],rgb,np.median(val[agg[:,3]>.012],axis=0))
    for src,wg in layers[-2::-1]:
        rgb=cv2.resize(rgb,(src.shape[1],src.shape[0]),interpolation=cv2.INTER_LINEAR)
        a=np.sqrt(np.minimum(wg*8.,1.))[:,:,None]
        rgb=rgb+(src-rgb)*a
    im=np.rint(rgb.clip(0,255)).astype('u1')
    def write(name,ar):
        assert cv2.imwrite(str(twin/name),cv2.flip(ar,0))
    write('floor.png',im[:,:,::-1])
    write('floor_support.png',np.rint(np.minimum(255,n*8)).astype('u1'))
    np.savez_compressed(twin/'visibility.npz',confidence=w.astype('f2'),count=n,d=d)
    X=np.load(base/'suite/volume.npz');sdf=X['sdf'].min(0)
    aisle=cv2.resize(sdf,(N,M))>.15
    ratio=lambda x:round(float(known[x].mean()),5)
    route=cv2.resize(sdf*0.,(N,M))
    from encounter_data import TRAVEL
    cv2.polylines(route,[np.int32(TRAVEL*d)],False,1,round(.74*d))
    stats=dict(calibrated_inputs=len(cache),used_ids=[c[0] for c in cache],samples=sum(len(c[1]) for c in cache),
       ppm=d,width=N,height=M,known_m2=float(known.sum()/d**2),aisle=ratio(aisle),route=ratio(route>0),
       route_n=np.percentile(n[route>0],[0,5,25,50,90,100]).tolist(),luma_in_route=np.percentile(im[route>0].mean(1),[0,5,25,50,90,100]).tolist(),
       sha256=hashlib.sha256((twin/'floor.png').read_bytes()).hexdigest())
    (twin/'mosaic.json').write_text(json.dumps(stats,indent=2))
    print('MOSAIC',{k:v for k,v in stats.items() if k!='used_ids'})
if __name__=='__main__':finalise()
