import bpy
from mathutils import Vector
import os,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'src'))
from registered_frames import visible_static
sc=bpy.context.scene
visible_static(sc,3)
for o in bpy.data.objects:
 if o.type not in ['MESH','CURVE','SURFACE','FONT']:continue
 ps=[o.matrix_world@Vector(s) for s in o.bound_box]
 lo=[round(min(v[i] for v in ps),3) for i in range(3)];hi=[round(max(v[i] for v in ps),3) for i in range(3)]
 if lo[0]<.60 and lo[1]<6.32 and hi[1]>5.24 and lo[2]<.66 and hi[2]>.07:
  if o.visible_camera or '.0' not in o.name:
   print('MEAS',o.name,o.type,lo,hi,o.parent.name if o.parent else '',int(o.visible_camera),int(o.visible_shadow),int(o.hide_render))
