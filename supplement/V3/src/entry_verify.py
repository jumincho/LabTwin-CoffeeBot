"""Load saved entrance blend separately. Validate rigid door, source cameras, texture packing."""
import bpy,math,json,hashlib,numpy as np
from mathutils import Vector
from pathlib import Path
B=Path(__file__).resolve().parents[1]
file=Path(bpy.data.filepath)
assert file.stem in ['LabTwin_Entrance','LabTwin_EntranceR']
scene=bpy.context.scene
O=bpy.data.objects
H=O['Door_A_____hinge']
leaf=O['Door_leaf_001']
assert scene['hinge_right'] and H.parent.name=='Lab' and leaf.parent==H
assert scene.camera.name=='Entry · C003'
images=[q for q in bpy.data.images if q.source=='FILE']
assert all(q.packed_file and q.packed_file.size>0 for q in images)
cams=json.loads((B/'records/field/bundle/cameras.json').read_text())
fit=json.loads((B/'Twin/entrance_fit.json').read_text())
acc={}
for i in (3,31,34,363,369):
    o=O[f'Entry · C{i:03d}']
    a=cams[i]
    R=np.array(o.matrix_world)[:3,:3]@np.diag([1,-1,-1])
    m=np.eye(3);m[:2,:2]=fit['rotation']
    x=np.array(a['pose']);p=m@(x[:3,3]-np.r_[0.,0.,fit['raw_floor']])*fit['scale']+np.r_[fit['offset'],0.]
    assert np.max(abs(m@x[:3,:3]-R))<1.e-5
    assert np.linalg.norm(p-np.array(o.matrix_world)[:3,3])<1.e-5
    assert abs(o.data.lens/36.*a['w']-a['K'][0][0])<.0001
    acc[o.name]=dict(position=p.tolist(),lens=o.data.lens,source_resolution=list(o['source_resolution']))
assert H.rotation_euler.z==0.
cho={o.name:np.array(o.matrix_world) for o in H.children_recursive}
assert set(['Door_leaf_001','Handle_003','Blue_safety_poster','Closer','Kick_bar','Cylinder end','Closing linkage','Lock front panel']).issubset(cho)
fixed=np.array(O['Door_leaf'].matrix_world)
q=np.array([.068,7.123,0.]);peak=0.
for ang in np.linspace(0.,1.535,101):
    H.rotation_euler.z=ang
    bpy.context.view_layer.update()
    assert np.max(abs(fixed-np.array(O['Door_leaf'].matrix_world)))<1.e-6
    r=np.eye(4);s,c=math.sin(ang),math.cos(ang);r[:2,:2]=[[c,-s],[s,c]];r[:3,3]=q-r[:3,:3]@q
    residual=max(float(np.max(abs(r@v-np.array(O[n].matrix_world)))) for n,v in cho.items())
    pos=np.array(leaf.matrix_world.translation)
    peak=max(peak,residual,np.linalg.norm(pos-[.068+.428*s,7.123-.428*c,1.018]))
    assert peak<.00001,peak
H.rotation_euler.z=0.;bpy.context.view_layer.update()
def digest(f):
    with f.open('rb') as b:return hashlib.sha256(b.read()).hexdigest()
out=dict(sha256=digest(file),packed_files=len(images),packed_bytes=sum(x.packed_file.size for x in images),objects=len(O),materials=len(bpy.data.materials),rigid_children=len(cho),poses=101,max_abs_transform_error=float(peak),cameras=acc,blender=bpy.app.version_string)
(B/'visual'/(file.stem.replace('LabTwin_','')+'Check.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print('ENTRANCE_OK',json.dumps({k:v for k,v in out.items() if k!='cameras'}),flush=True)
