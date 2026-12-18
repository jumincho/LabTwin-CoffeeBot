"""Export the editable hierarchy and the packed textures to a local USD layer."""
import bpy, json
from pathlib import Path
B=Path(__file__).resolve().parent
out=B/'usd'; out.mkdir(exist_ok=True)
assert bpy.app.background
sc=bpy.context.scene
assert sc.unit_settings.scale_length==1. and sc.name=='Coffee Lab · Editable'
for o in sc.objects:
    if o.type in ('LIGHT','CAMERA'):
        o.hide_set(False)
bpy.context.view_layer.update()
result=bpy.ops.wm.usd_export(filepath=str(out/'LabTwin_Editable.usdc'),
    visible_objects_only=True,export_animation=False,export_custom_properties=True,
    export_materials=True,generate_preview_surface=True,export_textures=True,
    overwrite_textures=True,relative_paths=True,root_prim_path='/Lab',
    allow_unicode=False,convert_world_material=False,export_cameras=True,
    export_lights=True,export_curves=True,author_blender_name=True,
    merge_parent_xform=True)
assert result=={'FINISHED'},result
print('USD export',result,flush=True)
