"""New, smoothed camera path inside the capture envelope. RGB entirely rasterized from fitted Gaussians."""
from pathlib import Path
import torch,numpy as np,json,imageio_ffmpeg
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp
from gsplat import rasterization
from PIL import Image
data=json.load(open('recon/views.json'))
root=Path('hq')
p=torch.load(root/'scene.pt',map_location='cuda',weights_only=True)
colors=p['colors'];scales=p['scales'].exp();alpha=p['opacities'].sigmoid()
def T(a):return torch.tensor(a,dtype=torch.float32,device='cuda')
W,H=720,1280
K=np.array(data[0]['K']);K[:2]*=W/378;K=T(K[None])
f=imageio_ffmpeg.write_frames(str(root/'Tour.mp4'),(W,H),fps=30,codec='libx264',quality=9,output_params=['-movflags','+faststart','-threads','4'])
f.send(None)
paths=[]
for start,stop,num in [(0,56,360),(58,136,465)]:
    key=np.array([v['pose'] for v in data[start:stop+1]])
    t=np.arange(len(key))
    smooth=gaussian_filter1d(key,1.13,axis=0,mode='nearest')
    rot=Rotation.from_matrix(smooth[:,:3,:3])
    time=np.linspace(0,t[-1],num)
    R=Slerp(t,rot)(time).as_matrix()
    xyz=np.stack([np.interp(time,t,u) for u in smooth[:,:3,3].T],1)
    xyz+=.038*np.sin(time[:,None]*.23)*R[:,:,0]
    for j in range(num):
        c=np.eye(4);c[:3,:3]=R[j];c[:3,3]=xyz[j];paths.append(c.tolist())
        pred,a,_=rasterization(p['means'],p['quats'],scales,alpha,colors,T(np.linalg.inv(c)[None]),K,W,H,packed=False,near_plane=.18,radius_clip=.35,backgrounds=T([[.17,.19,.21]]))
        arr=(pred[0].clamp(0.,1.)*255+.5).byte().cpu().numpy()
        f.send(arr.tobytes())
        if j%60==0:
            print(start,j,float(a.mean()))
            Image.fromarray(arr).save(root/f'tour_{start}_{j}.jpg',quality=93)
f.close()
json.dump(paths,open(root/'trajectory.json','w'))
