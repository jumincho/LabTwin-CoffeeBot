"""Render cameras from an existing editable file. Use -- Overview Door Brew Arrival P03."""
from pathlib import Path
import bpy, os, math, sys
B=Path(__file__).resolve().parent
sc=bpy.context.scene
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['Overview','Door','Brew','Arrival']
sc.cycles.samples=int(os.environ.get('LAB_SPP','12'))
sc.cycles.adaptive_threshold=.05;sc.cycles.use_denoising=True
sc.cycles.diffuse_bounces=4;sc.cycles.max_bounces=5;sc.cycles.use_adaptive_sampling=True
sc.render.resolution_percentage=int(os.environ.get('LAB_SCALE','100'))
sc.render.use_persistent_data=True;sc.render.image_settings.color_mode='RGB'
out=B/os.environ.get('LAB_OUT','renders');out.mkdir(exist_ok=True)
for name in args:
    opened=name.endswith('_open')
    k=name.replace('_open','')
    if opened:
        bpy.data.objects['Door_A • hinge'].rotation_euler.z=math.radians(-76)
        bpy.data.objects['S04  Chair 04 • retractable'].location.y=1.481
    sc.camera=bpy.data.objects[k]
    sc.render.resolution_x,sc.render.resolution_y=sc.camera['frame_px']
    if k in ('Top','10_plan','09_overview'):
        for o in bpy.data.collections['07   Ceiling'].objects:
            o.visible_camera=False
    sc.render.filepath=str(out/(name.replace(' ','_')+'.png'))
    print('RENDER',name,sc.cycles.samples,flush=True)
    bpy.ops.render.render(write_still=True)
    if k in ('Top','10_plan','09_overview'):
        for o in bpy.data.collections['07   Ceiling'].objects:
            o.visible_camera=True
    if opened:
        bpy.data.objects['Door_A • hinge'].rotation_euler.z=0
        bpy.data.objects['S04  Chair 04 • retractable'].location.y=2.121
