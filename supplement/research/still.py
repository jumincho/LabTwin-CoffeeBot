from hyworld2.worldrecon.pipeline import WorldMirrorPipeline
import numpy as np, cv2, torch, pycolmap as pc, json
from pathlib import Path
out=Path('still');out.mkdir(exist_ok=True)
r=pc.Reconstruction('sfm/sparse/0')
cfg=json.load(open('../studio/capture.json'))
Q=np.array(cfg['rotation']); origin=np.array(cfg['origin']); s=cfg['scale']
files=sorted([x.name for x in r.images.values() if x.name.startswith('still')])
ims={x.name:x for x in r.images.values()}
# Restrict to moving walkthrough, remove stationary operator from the learned map.

H,W=784,588
data=[]
for i,f in enumerate(files):
    im=ims[f]; cam=im.camera; K=cam.calibration_matrix()
    dist=np.array([cam.params[3],0.,0.,0.])
    rgb=cv2.undistort(cv2.imread('sfm/images/'+f),K,dist)
    rgb=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out/f'{i:03d}.png'),rgb)
    c=np.eye(4);c[:3,:3]=Q@im.cam_from_world().rotation.matrix().T
    c[:3,3]=Q@im.projection_center()*s+origin
    points=[p.point3D_id for p in im.points2D if p.has_point3D()]
    xyz=np.array([r.points3D[p].xyz for p in points])@Q.T*s+origin
    K[:2]*=W/cam.width
    data.append(dict(source=f,pose=c.tolist(),K=K.tolist(),test=i%11==5))
    np.save(out/f'{i:03d}_landmarks.npy',xyz)
json.dump(data,open(out/'views.json','w'),indent=2)
print('frames',len(files))
pipe=WorldMirrorPipeline.from_pretrained('weights',disable_heads=['gs','normal','points'],enable_bf16=True)
def T(x):return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)[None]
for keys in [list(range(len(files)))]:
    for start in range(0,len(keys),10):
        ids=keys[min(start,max(0,len(keys)-10)):start+10]
        imgs=T([cv2.imread(str(out/f'{i:03d}.png'))[:,:,::-1] for i in ids]).permute(0,1,4,2,3)/255.
        cams=T([data[i]['pose'] for i in ids])
        K=T([data[i]['K'] for i in ids])
        with torch.no_grad():
            y=pipe.model(views=dict(img=imgs,camera_poses=torch.linalg.inv(cams[:,0:1])@cams,camera_intrs=K),cond_flags=[1,0,1],is_inference=True)
        print(ids,y['depth'].shape,torch.cuda.max_memory_allocated()/1e9)
        for j,i in enumerate(ids):
            z=y['depth'][0,j].squeeze().float().cpu().numpy()
            cf=y['depth_conf'][0,j].squeeze().float().cpu().numpy()
            c=np.array(data[i]['pose'])
            xyz=np.load(out/f'{i:03d}_landmarks.npy')
            q=(xyz-c[:3,3])@c[:3,:3]
            uv=q@np.array(data[i]['K']).T
            u,v=np.round(uv[:,:2]/uv[:,2:]).astype(int).T
            k=(u>=0)&(v>=0)&(u<W)&(v<H)&(q[:,2]>.1)
            ratio=q[k,2]/z[v[k],u[k]]
            scale=np.median(ratio)
            print(i,len(ratio),round(scale,4),round(np.median(abs(1-scale/ratio)),4))
            np.savez(out/f'{i:03d}.npz',z=z*scale,conf=cf)
        del y
