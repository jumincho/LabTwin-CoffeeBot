"""Audit line-of-sight geometry and material name at known camera samples."""
from pathlib import Path
import bpy,sys,numpy as np
from mathutils import Vector
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'src'))
from flux_view import install
tag,v,j,*xy=sys.argv[sys.argv.index('--')+1:]
with np.load(B/'records'/('take_'+tag+'.npz')) as a:data={k:a[k] for k in a.files}
sc=install(data,tag,int(v));sc.frame_set(int(j)+1)
g=bpy.context.evaluated_depsgraph_get()
cam=sc.camera
world=cam.matrix_world
w,h=sc.render.resolution_x,sc.render.resolution_y
for p in xy:
    x,y=map(float,p.split(','))
    origin=world.translation
    direction=(world.to_3x3()@Vector([(x-.5)*36.,(.5-y)*36.*h/w,-cam.data.lens])).normalized()
    print('RAY',x,y,tuple(round(a,3) for a in direction))
    for _ in range(20):
        ok,point,n,idx,obj,mt=sc.ray_cast(g,origin,direction)
        if not ok:break
        if obj.visible_camera and not obj.hide_render:print('SURFACE',obj.name,tuple(round(a,6) for a in point))
        origin=point+direction*.000005
