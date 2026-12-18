"""Export the registered editing twin to glTF, with physical installation changes.
This runs in-memory on the user's separate Blender export. The .blend is never saved.
"""
import bpy,sys,os
from pathlib import Path
base=Path(__file__).resolve().parents[1]
out=base/'web'/'raw'
out.mkdir(parents=True,exist_ok=True)
sc=bpy.context.scene
drop=bpy.data.objects.get("CUP • payload")
def remove_for_export(o):
    if o.type in ['CAMERA','LIGHT']:return True
    if drop and (o==drop or o in drop.children_recursive):return True
    return o.hide_render
for o in list(sc.objects):
    if remove_for_export(o):o.hide_set(True);continue
    if o.name.startswith(('Nozzle','Trim lettering','Twin spout','Accessories • Cup supply','Brew •')):
        print('INSTALL',o.name,o.location[:])
    if o.name.startswith(('Nozzle','Trim lettering')):o.location.z+=.028
    if o.name.startswith('Twin spout'):o.location.z+=.044
    if o.name.startswith('Accessories • Cup supply'):o.location.x-=.14
    if o.name.startswith('KEY '):print('KEY_MOVABLE',o.name)
    if o.name.startswith('Door_A'):print('DOOR',o.name,o.location[:])
    if o.name.startswith('S04  '):print('CHAIR',o.name,o.location[:])
bpy.context.view_layer.update()
r=bpy.ops.export_scene.gltf(filepath=str(out/'room.glb'),export_format='GLB',use_visible=True,export_yup=False,
   export_animations=False,export_cameras=False,export_lights=False,export_extras=False,export_apply=True,export_materials='EXPORT',
   export_texcoords=True,export_normals=True,export_image_format='AUTO')
print('EXPORTED',r,(out/'room.glb').stat().st_size,flush=True)
