"""Bake non-animated mesh attributes of the paper cup version for the Isaac Sim replay layer."""
import os,sys,hashlib,json,math,re
from pathlib import Path
import bpy,numpy as np
from mathutils import Matrix
S=Path(__file__).resolve().parent
sys.path.insert(0,str(S))
from blender_take import setup,B
tag=sys.argv[sys.argv.index('--')+1]
f=B/'records'/('take_'+tag+'.npz')
data=dict(np.load(f))
assert 'bean_truth' in data
folder=B/'tmp'/'trim';folder.mkdir(exist_ok=True)
sc=setup(data,tag)
sc.frame_set(1017)
deps=bpy.context.evaluated_depsgraph_get()
stills=[];surf={};shots=[]
for item in sc.timeline_markers:
    if item.camera:shots.append([item.frame-1,item.camera.name.split(' · ')[-1],list(map(list,item.camera.matrix_world)),item.camera.data.lens])
for name in ['East','Crossing','Inspection','Paper','Desk B','Aisle B','Low','Door']:
    cam=bpy.data.objects.get('Take · '+name)
    if cam:shots.append([-1,name,list(map(list,cam.matrix_world)),cam.data.lens])
info=dict(shots=sorted(shots),meshes=stills,src=hashlib.sha256(f.read_bytes()).hexdigest())
def assign(ob):
    k=ob.name
    if k in ('Top_ledge','Top_grille','Front_cowling','Brew_group') or k.startswith(('Feed floor','Well wall','Lip.')) or k=='Lip':
        return 'Machine',None
    par=ob.parent
    while par:
        if par.name=='Beans at inspection':return 'Beans',par
        if par.name=='G1 | right_inner_link':return ('Sensor',par)if k.startswith(('Range','IR emitter','Depth housing'))else(None,None)
        if par.name=='Hopper | lid_link':return 'Lid',par
        if par.name in ('01 · Espresso','02 · Rinse','03 · Used') and not ob.hide_render and k not in ('Espresso','Water'):
            return 'Cup'+str(int(par.name[:2])-1),par
        par=par.parent
    return None,None
def material(mat):
    if not mat:return [.21,.235,.24,.44,.0]
    u=mat.node_tree.nodes.get('Principled BSDF') if mat.node_tree else None
    if u:return list(u.inputs['Base Color'].default_value)[:3]+[u.inputs['Roughness'].default_value,u.inputs['Metallic'].default_value]
    return list(mat.diffuse_color)[:3]+[mat.roughness,mat.metallic]
for ob in bpy.data.objects:
    if ob.type!='MESH':continue
    group,parent=assign(ob)
    if not group:continue
    o=ob.evaluated_get(deps)
    m=o.to_mesh()
    if not m.polygons:o.to_mesh_clear();continue
    mat=o.matrix_world
    if parent:mat=parent.evaluated_get(deps).matrix_world.inverted()@mat
    v=np.empty(3*len(m.vertices),'f');m.vertices.foreach_get('co',v)
    v=np.c_[v.reshape(-1,3),np.ones(len(m.vertices))]@np.asarray(mat).T
    t=np.empty(len(m.polygons),'i');m.polygons.foreach_get('loop_total',t)
    corners=np.empty(len(m.loops),'i');m.loops.foreach_get('vertex_index',corners)
    mx=np.empty(len(m.polygons),'i');m.polygons.foreach_get('material_index',mx)
    colors=list(map(material,m.materials)) or [material(None)]
    assert np.isfinite(v).all()and len(corners)==t.sum()
    j=str(len(stills))
    surf[j+'p']=v[:,:3].astype('f')
    surf[j+'f']=t;surf[j+'c']=corners;surf[j+'m']=mx
    stills.append([ob.name,group,colors])
    o.to_mesh_clear()
for key in sorted(set(k for _,k,_ in stills)):
    print('GROUP',key,[n for n,k,_ in stills if k==key][:20],flush=True)
np.savez_compressed(folder/(tag+'.npz'),doc=json.dumps(info),**surf)
print('TRIMMED',tag,len(shots),len(stills),flush=True)
