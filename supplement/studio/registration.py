from pathlib import Path
import numpy as np,pycolmap as c,os,json
os.chdir(Path(__file__).resolve().parent.parent/'sfm')
r=c.Reconstruction('sparse/0')
imgs={im.name:im for im in r.images.values() if im.has_pose}
a=np.array([i.projection_center() for i in imgs.values()])
v=np.array([p.xyz for p in r.points3D.values()])
up=np.linalg.svd(a-a.mean(0))[2][-1]
if up[-1]>0: up=-up
x=-np.array([1.,0,0]);y=np.cross(up,x);y=y/np.linalg.norm(y);x=np.cross(y,up)
def basis(angle):
 return np.array([x*np.cos(angle)+y*np.sin(angle),-x*np.sin(angle)+y*np.cos(angle),up])
def score(ang):
 vt=v@basis(ang).T
 return sum((np.histogram(axis,300,(-9,9))[0]**2).sum() for axis in vt.T[:2])
ang=max(np.linspace(-.55,.55,240),key=score)
Q=basis(ang)
u=v@Q.T

for iteration in range(3):
 u=v@Q.T
 # fit floor by SVD on inlier set near lowest horizontal peak
 floor=u[(u[:,2]<-.95)&(u[:,2]>-1.65)]
 d=np.linspace(-.15,.15,61)
 if not iteration:
    best=(0,None)
    for i in d[::2]:
        for j in d[::2]:
            z=floor[:,2]+i*floor[:,0]+j*floor[:,1]
            h,b=np.histogram(z,np.arange(-1.7,-.9,.055))
            if h.max()>best[0]:best=(h.max(),(i,j,b[h.argmax()]+.0275))
    i,j,k=best[1];up=np.array([i,j,1])@Q;up=up/np.linalg.norm(up)
 u=v@up
 z0=np.median(u[abs(u-k)<.07]);plane=v[abs(u-z0)<.045];up=np.linalg.svd(plane-plane.mean(0),full_matrices=False)[2][-1]
 if up[-1]>0:up=-up
 x=-np.array([1.,0,0]);y=np.cross(up,x);y=y/np.linalg.norm(y);x=np.cross(y,up)
 ang=max(np.linspace(-.55,.55,240),key=score)
 Q=basis(ang)
u=v@Q.T
scale=.985
angle=-.161
sn,cs=np.sin(angle),np.cos(angle)
Q=np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])@Q
origin=np.array([3.47,7.30,1.23])
def transform(v):return v@Q.T*scale+origin

results={}
for n in sorted(imgs):
 im=imgs[n]; m=Q@im.cam_from_world().rotation.matrix().T
 pos=transform(im.projection_center())
 results[n]=dict(eye=pos.tolist(),at=(pos+m[:,2]).tolist(),up=(-m[:,1]).tolist(),focal=36*im.camera.focal_length/im.camera.width)
 if n.startswith("still") or int(n[6:10])%30==0 and (int(n[6:10])>3800 or int(n[6:10])<340):print(n,pos.round(2),m[:,2].round(2))
Path('../studio/capture.json').write_text(json.dumps(dict(registered=len(imgs),points=r.num_points3D(),error_px=r.compute_mean_reprojection_error(),scale=scale,rotation=Q.tolist(),origin=origin.tolist(),poses=results),indent=2))
