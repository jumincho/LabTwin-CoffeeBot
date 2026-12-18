"""Static irradiance on a matte floor receiver, prior to adding a robot or people.
No trajectory is read. Calibrates direct and indirect diffuse intensity for sensor views.
"""
import bpy,numpy as np,os,json,hashlib
from pathlib import Path
B=Path(__file__).resolve().parents[1];sc=bpy.context.scene
out=B/'web'/'survey'/'uncrowded.npz'
assert not out.exists()
# A 25 mm grid on a plane 0.2 mm above the surveyed floor.
x0,x1=-.4,6.
y0,y1=-.4,12.4
w,h=256,512
for ob in sc.objects:
    a=ob
    while a is not None:
        if any(v in a.name.lower() for v in ('recycling','printers','door_a','door_b','chair_','__chair','transition','desk','meeting_table','conferencetable','coatrack','coat_rack','partition','rolling_board','foldedseats','rolling_cart','presentation_screen','seat_storage')):
            ob.hide_render=True
            break
        a=a.parent
bpy.ops.object.select_all(action='DESELECT')
verts=[(x0,y0,.0002),(x1,y0,.0002),(x1,y1,.0002),(x0,y1,.0002)]
mesh=bpy.data.meshes.new('Irradiance plane')
mesh.from_pydata(verts,[],[(0,1,2,3)])
uv=mesh.uv_layers.new()
for p,r in zip(uv.data,[(0.,0.),(1.,0.),(1.,1.),(0.,1.)]):p.uv=r
o=bpy.data.objects.new('Receiver',mesh);sc.collection.objects.link(o)
bpy.context.view_layer.objects.active=o;o.select_set(True)
mat=bpy.data.materials.new('Unit albedo');mesh.materials.append(mat);mat.use_nodes=True
nodes=mat.node_tree.nodes;nodes.clear()
tex=nodes.new('ShaderNodeTexImage')
im=bpy.data.images.new('Static flux',width=w,height=h,alpha=True,float_buffer=True)
im.colorspace_settings.name='Non-Color';tex.image=im
d=nodes.new('ShaderNodeBsdfDiffuse');d.inputs['Color'].default_value=(1.,1.,1.,1.)
s=nodes.new('ShaderNodeOutputMaterial')
mat.node_tree.links.new(d.outputs[0],s.inputs[0]);nodes.active=tex
sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=84;sc.cycles.max_bounces=5
sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=3;sc.cycles.caustics_reflective=False;sc.cycles.caustics_refractive=False
sc.cycles.seed=514;sc.cycles.use_animated_seed=False;sc.cycles.use_adaptive_sampling=False
sc.render.threads_mode='FIXED';sc.render.threads=4
print('STATIC_FLOOR',out,sc.cycles.samples,flush=True)
bpy.ops.object.bake(type='DIFFUSE',pass_filter={'DIRECT','INDIRECT'},margin=0,use_clear=True,target='IMAGE_TEXTURES')
px=np.empty(w*h*4,dtype='f');im.pixels.foreach_get(px)
raw=px.reshape(h,w,4)[:,:,:3]
assert np.isfinite(raw).all() and np.median(raw)>.05
filtered=raw.copy()
for axis in (0,1,0,1):
    r=4
    filtered=sum(np.take(filtered,np.clip(np.arange(filtered.shape[axis])+k,0,filtered.shape[axis]-1),axis=axis) for k in range(-r,r+1))/(2*r+1)
print('RAW',np.percentile(raw,[10,50,90]),flush=True)
for x,y in [(1.6,6.6),(1.5,6.),(2.,6.8),(2.6,7.0),(1.3,5.3),(.20,6.7)]:
    u,v=int(w*(x-x0)/(x1-x0)),int(h*(y-y0)/(y1-y0))
    print('MEAS',x,y,filtered[v,u],flush=True)
np.savez(out,flux=filtered,raw=raw,low=[x0,y0],high=[x1,y1],samples=np.array(sc.cycles.samples),
         sha256=hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest())
print('BAKED',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
