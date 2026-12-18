import bpy
from mathutils import Vector
sc=bpy.context.scene
cam=bpy.data.objects['P03'];sc.render.resolution_x=1050;sc.render.resolution_y=1400;sc.camera=cam
bpy.context.view_layer.update()
deps=bpy.context.evaluated_depsgraph_get()
tr,br,bl,tl=cam.data.view_frame(scene=sc)
for x in (237,241,243,245,246,248,252,258):
  for y in (208,250):
    v=cam.matrix_world @ tl.lerp(tr,x/472).lerp(bl.lerp(br,x/472),y/630)
    h,pt,no,id,obj,m=sc.ray_cast(deps,cam.location,v-cam.location)
    if h:print(x,y,pt,obj.name,obj.active_material.name if obj.active_material else None)
print([(o.name,o.type) for o in bpy.data.objects if o.name.startswith('D02 • ' ) and o.type=='EMPTY'])
print([(o.name,o.type) for o in bpy.data.objects if o.name.startswith('Recycling') and o.type=='EMPTY'])
