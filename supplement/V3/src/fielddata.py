"""Camera and metric depth ingestion for the extended radiance-field experiment.
Video and still sets use the intrinsics of their own COLMAP SIMPLE_RADIAL camera.
The original 12 comparison frames and 7 additional camera views are excluded from photometric training.
"""
import os,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=B.parent/'research'
sys.path[:0]=[str(R/'deps'),str(R/'da3/src'),str(R)]
import torch,cv2,numpy as np,json
cv2.setNumThreads(1)
out=B/'records'/'field';out.mkdir(exist_ok=True,parents=True)
def read(v,scale=1.):
    x=cv2.imread(str(R/'sfm/images'/v['source']))
    k=np.array(v['K'])
    x=cv2.undistort(x,k,np.array([v['radial'],0.,0.,0.]))
    if scale!=1.:
        x=cv2.resize(x,(round(scale*x.shape[1]),round(scale*x.shape[0])),interpolation=cv2.INTER_AREA)
    return x[:,:,::-1].copy()
def prepare():
    import pycolmap as pc
    r=pc.Reconstruction(str(R/'sfm/sparse/0'))
    cfg=json.load(open(B.parent/'studio/capture.json'))
    Q=np.array(cfg['rotation']); origin=np.array(cfg['origin']); s=cfg['scale']
    files={x.name:x for x in r.images.values() if x.has_pose}
    old=json.load(open(R/'recon/views.json'))+json.load(open(R/'still/views.json'))
    extra=sorted(set(files)-set(v['source'] for v in old))
    reserve=set(extra[3::7])
    print('ADDITIONS',len(extra),'HELD',sorted(reserve),flush=True)
    info=old+[dict(source=k,test=(k in reserve)) for k in extra]
    for i,v in enumerate(info):
        im=files[v['source']]; cam=im.camera
        K=cam.calibration_matrix()
        c=np.eye(4);c[:3,:3]=Q@im.cam_from_world().rotation.matrix().T
        c[:3,3]=Q@im.projection_center()*s+origin
        if 'pose' in v:assert abs(np.asarray(v['pose'])-c).max()<1.e-6
        group='photo' if im.name.startswith('still') else ('new' if i>=len(old) else 'path')
        v.update(i=i,radial=cam.params[3],K=K.tolist(),w=cam.width,h=cam.height,group=group,pose=c.tolist())
        pts=[k.point3D_id for k in im.points2D if k.has_point3D()]
        xyz=np.array([r.points3D[x].xyz for x in pts])@Q.T*s+origin
        np.save(out/f'points_{i:03d}.npy',xyz.astype('<f4'))
    (out/'meta.json').write_text(json.dumps(info,indent=1))
    print('REGISTERED',len(info),'HOLDOUT',sum(int(v['test']) for v in info),flush=True)
    return info
def tensor(x):return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)
def new_depth(info):
    from depth_anything_3.api import DepthAnything3
    m=DepthAnything3.from_pretrained(str(R/'weights/da3')).eval().cuda()
    chosen=sorted([x for x in info if not x['test'] and x['group']!='photo' and 300<=int(x['source'][6:10])<=3900],key=lambda v:v['source'])
    for u in range(0,len(chosen),10):
        p=min(u,len(chosen)-12)
        batch=chosen[p:p+12]
        data=tensor([read(v,378/576) for v in batch]).permute(0,3,1,2)[None]/255.
        c=tensor([v['pose'] for v in batch])[None]
        k=tensor([v['K'] for v in batch])[None]
        k[:,:,:2]*=378/576
        im=(data-tensor([.485,.456,.406])[:,None,None])/tensor([.229,.224,.225])[:,None,None]
        with torch.no_grad():
            y=m(im,extrinsics=m._normalize_extrinsics(torch.linalg.inv(c)),intrinsics=k,export_feat_layers=[])
            depth=y['depth'][0].squeeze().cpu().numpy();cf=y['depth_conf'][0].squeeze().cpu().numpy()
        for j,v in enumerate(batch):
            if v['group']!='new':continue
            idx=v['i'];C=np.array(v['pose'])
            z=depth[j];conf=cf[j]
            assert z.shape==conf.shape==(672,378) and np.isfinite(z).all()
            xyz=np.load(out/f'points_{idx:03d}.npy')
            q=(xyz-C[:3,3])@C[:3,:3];uv=q@k[0,j].cpu().numpy().T
            x,h=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
            mask=(x>=0)&(x<378)&(h>=0)&(h<672)&(q[:,2]>.12)
            d=z[h[mask],x[mask]]
            sc=np.median(q[mask,2]/np.maximum(d,.01))
            err=abs(d*sc/q[mask,2]-1.)
            print('DEPTH',idx,v['source'],len(d),round(sc,4),np.round(np.percentile(err,[50,90]),3),flush=True)
            np.savez(out/f'depth_{idx:03d}.npz',z=(z*sc).astype('f'),conf=conf.astype('f'))
        del y,im,data
def prior(v):
    idx=v['i']
    if v['group']=='path':
        a=np.load(R/f'metric_pi3/{idx:03d}.npz')
        c=np.load(R/f'consensus/{idx:03d}.npz')
        return (.7*a['z']+.3*c['z']).astype('f'),a['conf'].astype('f')
    if v['group']=='new':
        x=np.load(out/f'depth_{idx:03d}.npz')
    else:x=np.load(R/f'still/{idx-137:03d}.npz')
    return x['z'].astype('f'),x['conf'].astype('f')
if __name__=='__main__':
    torch.manual_seed(909)
    views=prepare()
    if 'poses' not in sys.argv:new_depth(views)
