"""Align the new COLMAP metric to the original lab coordinate system with RANSAC and Sim(3)."""
from native import *
from scipy.spatial.transform import Rotation
def solve(a,b):
    ac,bc=a.mean(0),b.mean(0)
    H=(a-ac).T@(b-bc);u,e,vt=np.linalg.svd(H)
    r=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
    z=((b-bc)*((a-ac)@r.T)).sum()/np.square(a-ac).sum()
    return r,z,bc-r@ac*z
def get():
    a=c.Reconstruction(d/'sparse/0')
    old=json.load(open(out/'meta.json'))
    files={x.name:x for x in a.images.values()}
    key=lambda n:n.replace('jpg','png') if n.startswith('video/') else n
    paired=[x for x in old if key(x['source']) in files]
    x=np.stack([files[key(v['source'])].projection_center() for v in paired])
    y=np.array([v['pose'] for v in paired])[:,:3,3]
    rng=np.random.default_rng(6611)
    m=0
    for _ in range(3200):
        i=rng.choice(len(x),4,replace=False);q,s,r=solve(x[i],y[i])
        err=np.linalg.norm(s*x@q.T+r-y,axis=1)
        score=np.exp(-np.square(err/.115)).sum()
        if score>m:m=score;keep=err<.18
    for _ in range(8):
        q,s,r=solve(x[keep],y[keep]);err=np.linalg.norm(s*x@q.T+r-y,axis=1)
        keep=err<.18
    print('MATCH',len(paired),keep.sum(),s,np.percentile(err,[0,25,50,80,90,95,99,100]))
    print('OLD_STILLS',[(v['i'],float(err[i])) for i,v in enumerate(paired) if v['group']=='photo'])
    angles=[]
    for i,v in enumerate(paired):
        prev=np.array(v['pose'])[:3,:3]
        now=q@files[key(v['source'])].cam_from_world().rotation.matrix().T
        angles.append(np.degrees(Rotation.from_matrix(prev.T@now).magnitude()))
    print('ANGLE',np.percentile(angles,[0,25,50,80,90,95,99,100]))
    dst=d/'metric';dst.mkdir(exist_ok=True)
    jlog=dict(rotation=q.tolist(),origin=r.tolist(),scale=float(s),residual=err.tolist(),rotation_deg=angles,ids=[v['i'] for v in paired])
    (dst/'transform.json').write_text(json.dumps(jlog,indent=1))
    src={key(v['source']):v for v in old};views=[]
    for i,(f,im) in enumerate(sorted(files.items())):
        k=src.get(f,{})
        cam=im.camera;pose=np.eye(4);pose[:3,:3]=q@im.cam_from_world().rotation.matrix().T
        pose[:3,3]=s*q@im.projection_center()+r
        xyz=np.array([a.points3D[z.point3D_id].xyz for z in im.points2D if z.has_point3D()])@q.T*s+r
        np.save(dst/f'points_{i:03d}.npy',xyz.astype('<f4'))
        is_still=f.startswith('still/')
        group='photo' if is_still else 'video'
        views.append(dict(i=i,source=f,test=k.get('test',False),old=k.get('i',-1),pose=pose.tolist(),K=cam.calibration_matrix().tolist(),radial=float(cam.params[3]),w=cam.width,h=cam.height,group=group,observations=len(xyz)))
        if is_still:print('PHOTO',i,f,len(xyz),np.round(pose[:3,3],4),np.round(pose[:3,2],4))
    print('MISSING',sorted(set('video/'+x.name for x in (imgs/'video').glob('*.png'))-set(files)))
    print('STATS',len(views),sum(v['test'] for v in views))
    (dst/'views.json').write_text(json.dumps(views,indent=1))
if __name__=='__main__':get()
