"""Pack the same registered, textured metric surfaces used by Isaac for local WebGL.
Read static survey assets only. The person and cup trajectories are never accessed.
A camera ray is the implicit vertex address. Each ray has a uint16 depth, a floor flag
and two triangle-presence bits. No 2D image compositing, player-centred holes or optical flow.
"""
from pathlib import Path
from pxr import Usd,UsdGeom as G
import json,hashlib,struct,sys,cv2
import numpy as np
home=Path(__file__).resolve().parents[1]
surf=home/'Twin'/'surfaces';metric=home/'records'/'field'/'native'/'metric'
dest=home/'web'/'survey'
views=json.loads((metric/'views.json').read_text())
def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sample(i):
    v=views[i]
    assert not v.get('test') and v['group']!='query' and v['i']==i
    name=f'S{i:03d}'
    meta=json.loads((surf/(name+'.json')).read_text())
    texture=surf/(name+'.png');usd=surf/(name+'.usdc')
    assert digest(texture)==meta['texture'] and digest(usd)==meta['sha256']
    img=cv2.imread(str(texture))
    H,W=img.shape[:2]
    assert (W,H)==(v['w'],v['h'])
    C=np.array(v['pose']);K=np.array(v['K'])
    assert np.allclose(C,meta['pose']) and np.allclose(K,meta['intrinsics'])
    assert np.allclose((W/2,H/2),(K[0,2],K[1,2])) and abs(K[0,0]-K[1,1])<1.e-5
    h,w=np.load(metric/'fused'/(f'{i:03d}.npz'))['z'].shape
    st=Usd.Stage.Open(str(usd))
    depth=np.zeros(h*w,'f')
    flags=np.zeros_like(depth,dtype='u1')
    ground=np.zeros_like(flags)
    t=np.zeros((h*w,2),'u1')
    present={};discrepancies=[]
    raypos=np.zeros((h*w,3),'d')
    for key in ['Fixed','Floor']:
        q=st.GetPrimAtPath('/Patch/'+key)
        if not q:continue
        shape=G.Mesh(q)
        xyz=np.array(shape.GetPointsAttr().Get(),dtype='d')
        tr=np.array(shape.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
        uv=np.asarray(G.PrimvarsAPI(q).GetPrimvar('st').Get())
        ix=np.int32(uv[:,0]*w);iy=np.int32((1.-uv[:,1])*h)
        idx=iy*w+ix
        assert len(np.unique(idx))==len(idx) and (idx>=0).all() and (idx<w*h).all()
        z=(xyz-C[:3,3])@C[:3,2]
        assert np.min(z)>0
        a,b,c=idx[tr].T
        lower=(b==a+w)&(c==a+1)
        upper=(b==a+1)&(c==a+1-w)
        assert np.all(lower|upper)
        offset=np.where(lower,a,a-w)
        comp=(xyz-C[:3,3])@C[:3,:3]
        corners=(comp@K.T)[:,:2]/comp[:,2,None]
        dev=np.linalg.norm((uv*[W,-H]+[0,H])-corners,axis=1)
        discrepancies.append(dev)
        t[offset,upper.astype('i')]=1
        flags[idx]|=1
        depth[idx]=z;raypos[idx]=xyz
        if key=='Floor':ground[idx]=1
        present[key]=len(tr)
    x,y=np.meshgrid(np.arange(w),np.arange(h))
    coords=np.stack(((x.ravel()+.5)/w*W,(y.ravel()+.5)/h*H,np.ones(w*h)),axis=1)
    # Complete the fixed geometry on the original optical grid. All retained optical
    # depths on the Isaac surfaces are unchanged. New rays use the original MVS grid.
    raw=np.load(metric/'fused'/(f'{i:03d}.npz'))
    estimate=cv2.medianBlur(raw['z'].astype('f'),3).ravel()
    if i<6:estimate*=json.loads((metric/'planes.json').read_text())[i]
    rays=coords@np.linalg.inv(K).T@C[:3,:3].T
    guess=C[:3,3]+rays*estimate[:,None]
    X,Y,Z=guess.T
    missing=(flags==0)
    ok=np.isfinite(estimate)&(estimate>.16)&(estimate<14.)
    if i>=6:
        ma=np.load(metric/'transient.npz')
        transient=cv2.resize(np.unpackbits(ma[str(i)],axis=1),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
        ok&=~transient.ravel()
    # The physical prop footprints are independent of the robot and of every scenario.
    reserved=((X-2.89)**2+(Y-2.121)**2<.405**2)&(Z>.024)&(Z<1.191)
    # Camera 005's measured appliance, including the pre-existing cup at the spout.
    # Positions are in the undistorted sensor plane. Keep the surrounding worktop intact.
    u,vv=coords[:,:2].T
    if i==5:
        nozzles=np.zeros((h,w),'u1')
        machine=np.float32([(239,601),(280,596),(292,602),(301,630),(307,653),(268,657),(237,656),(230,610)])
        cv2.fillConvexPoly(nozzles,np.rint(machine*[w/W,h/H]).astype('i'),1)
        reserved|=nozzles.ravel().astype(bool)
        # No static photographed surface may occlude a control inside its physical appliance footprint.
        reserved|=(X>4.851)&(X<5.155)&(Y>10.97)&(Y<11.48)&(Z>.760)&(Z<1.16)
    # Preserve foreground chair edges in front of the opening. Carve the optical sheet
    # only near the measured west wall, up to the permanent jambs.
    if i in (3,166,167):
        door=(X<.63)&(Y>5.28)&(Y<7.26)&(Z>-.018)&(Z<2.092)
        reserved|=door
    ok&=~reserved
    add=ok&missing
    depth[add]=estimate[add]
    raypos[add]=guess[add]
    flags[add]=1
    puddle=add&(rays[:,2]<-.18)&(np.abs(Z)<.088)
    ground[puddle]=1
    depth[puddle]=(.00013-C[2,3])/rays[puddle,2]
    raypos[puddle]=C[:3,3]+depth[puddle,None]*rays[puddle]
    # The fixed-camera LOD closes cracks up to a grid cell wide. Do not connect across masked silhouettes.
    ix=np.arange(w*h).reshape(h,w)[:-1,:-1].ravel()
    nt=t.copy()
    for side,group in enumerate([[ix,ix+w,ix+1],[ix+w,ix+w+1,ix+1]]):
        ids=np.array(group)
        keep=ok[ids].all(0)
        off=ix[~keep]
        nt[off,side]=0
        nt[ix[keep],side]=1
    extra_count=int(((nt==1)&(t==0)).sum())
    removed_count=int(((nt==0)&(t==1)).sum())
    t=nt
    flags[~ok]=0
    assert int(t.sum())==sum(present.values())+extra_count-removed_count
    assert np.isfinite(depth).all()
    print('ADDED',i,int(add.sum()),extra_count,removed_count,'reserved',int(reserved.sum()),flush=True)
    qd=(depth*4000).round()
    assert np.max(qd)<65535
    qd=qd.astype('<u2')
    p=C[:3,3]+(coords@np.linalg.inv(K).T@C[:3,:3].T)*(qd.astype('d')/4000.)[:,None]
    p[ground!=0,2]=.00013
    represented=(flags&1)!=0
    # Rare clamped vertices in surface.py below the surveyed floor have different z.
    # Store those in one extra bit, avoiding projection changes due to clamping.
    floorclip=represented&(ground==0)&(raypos[:,2]<.00014)
    p[floorclip,2]=.00013
    special=represented&(np.linalg.norm(raypos-p,axis=1)>.0004)
    extra=np.flatnonzero(special).astype('<u4')
    xyz_special=raypos[extra].astype('<f4')
    # The fixed floor elevation is independent of the encoded optical depth.
    residual=np.linalg.norm(raypos[represented&~special]-p[represented&~special],axis=1)*1000.
    bits=t[:,0]+2*t[:,1]+4*ground+8*floorclip
    payload=dest/(name+'.bin')
    with payload.open('wb') as f:
        f.write(struct.pack('<IIII',w,h,len(extra),int(t.sum())))
        f.write(qd.tobytes());f.write(bits.astype('u1').tobytes())
        if len(bits)%4:f.write(bytes(4-len(bits)%4))
        f.write(extra.tobytes());f.write(xyz_special.tobytes())
    assert t.sum()==sum(present.values())+extra_count-removed_count
    path=dest/(name+'.jpg')
    assert cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,96])
    ret=dict(i=i,w=W,h=H,k=K.tolist(),pose=C.tolist(),raster=[w,h],counts=present,rendered=int(t.sum()),additional=extra_count,removed=removed_count,texture=meta['texture'],usd=meta['sha256'],
         image=digest(path),depth=digest(payload),corrections=len(extra),error_mm=np.percentile(residual,[50,99,100]).tolist(),
         reprojection_p99_px=float(np.quantile(np.concatenate(discrepancies),.99)),n=int(represented.sum()))
    print('REGISTERED',name,len(extra),int(t.sum()),ret['reprojection_p99_px'],ret['error_mm'],flush=True)
    return ret
if __name__=='__main__':
    dest.mkdir(exist_ok=True,parents=True)
    specs=[5,166,3,1,0,167]
    info=[sample(k) for k in specs]
    (dest/'lenses.json').write_text(json.dumps(info,indent=1,allow_nan=False))
