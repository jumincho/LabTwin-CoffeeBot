"""Inspect the packed measured scene after opening a fresh Blender process."""
from pathlib import Path
import sys,bpy,json,numpy as np
from mathutils import Matrix
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'src'))
from registered_frames import read,align_aperture,calibrated
import check_take as base
sc=base.sc;obs=base.obs;file=base.file
v=int(sc['measured_lens'])
f,path,C,K,p,uv,faces,floor=read(v)
if v in (3,166,167):C,p,faces,floor=align_aperture(f,C,K,p,uv,faces,floor)
assert f['depth']==sc['survey_depth'] and f['image']==sc['survey_image']
rigid=0.;offset=0.;cam_error=0.
with np.load(base.src) as r:
    driver=r['actors']
    static_cam=C@np.diag([1.,-1.,-1.,1.])
    relative=None
    leaf='Door_leaf_001' if sc.get('hinge_right') else 'Door_leaf'
    for j in sorted(set([0,1005,2287,2777,3741,4010,4733,len(driver)-2]+list(range(3380,4121,10)))):
        sc.frame_set(j+1)
        assert sc.camera.name=='Take · Measured %03d'%v
        cam_error=max(cam_error,float(np.abs(np.array(sc.camera.matrix_world)-static_cam).max()))
        focal=float(sc.camera.data.lens)*f['w']/36.
        L=np.array(obs[leaf].matrix_world)
        position=L[:2,3]
        offset=max(offset,float(np.linalg.norm(position-driver[j,7:9])))
        if 'Moving placards' in obs:
            delta=np.linalg.inv(L)@np.asarray(obs['Moving placards'].matrix_world)
            if relative is None:relative=delta.copy()
            rigid=max(rigid,float(np.abs(delta-relative).max()))
assert cam_error<.00001 and rigid<.00001 and offset<.00001,(cam_error,rigid,offset)
n=sum(len(obs[x].data.polygons) for x in ('Survey · Interior','Survey · Paving'))
assert n==len(faces)
base.stats.update(lens=v,zoom=focal/f['k'][0][0],paired_faces=n,camera_max=cam_error,door_error_m=offset,plate_rigidity=rigid,
   image_hash=f['image'],depth_hash=f['depth'],source_size=[f['w'],f['h']],survey_hall=bool(sc.get('hall')))
file.with_suffix('.json').write_text(json.dumps(base.stats,indent=1))
print('SURVEY_PASS',base.stats,flush=True)
