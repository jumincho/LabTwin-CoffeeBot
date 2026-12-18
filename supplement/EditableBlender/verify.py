"""Read back saved assets and check edits. This script never writes to the master .blend."""
import bpy, os,json, math,sys
from pathlib import Path
from mathutils import Vector, Matrix
B=Path(__file__).resolve().parent
assert bpy.app.background
sc=bpy.context.scene
assert sc.unit_settings.system=='METRIC' and sc.unit_settings.scale_length==1.
assert sc.name=='Coffee Lab · Editable'
out=dict(engine=bpy.app.version_string,objects=len(sc.objects),mesh_objects=sum(o.type=='MESH' for o in sc.objects),
         cameras=len([o for o in sc.objects if o.type=='CAMERA']),lights=len([o for o in sc.objects if o.type=='LIGHT']),
         pivots=sum(bool(o.get('asset_root')) for o in sc.objects),
         guides=sum(o.name.startswith('COL_') for o in sc.objects))
out['images']=[dict(name=im.name,packed=bool(im.packed_file)) for im in bpy.data.images if im.source=='FILE' and im.users]
assert len(out['images'])>=8 and all(x['packed'] for x in out['images']),out['images']
out['edits']=[]
# Blender excludes hidden guide collections from the viewport dependency graph.
bpy.data.collections["10   Collision guides"].hide_viewport=False
def update():bpy.context.view_layer.update()
def pos(o):return o.matrix_world.translation
def point(v):return [round(x,6) for x in v]
def object_by(n):return bpy.data.objects[n]
def error(a,b):return (Vector(a)-Vector(b)).length
def close(x,y,eps=1e-5):assert error(x,y)<=eps,(point(x),point(y))
def snapshot():return {o.name:o.matrix_world.copy() for o in sc.objects}
update()
base=snapshot()
handles=json.loads(sc['control_names'])
assert len(handles)==11,handles
def verify_one(o,delta,angle,limit=None):
    tr=o.location.copy();rot=o.rotation_euler.copy()
    before=snapshot();desc={t.name for t in o.children_recursive}|{o.name}
    o.location+=Vector(delta)
    o.rotation_euler=rot
    o.rotation_euler.x+=angle[0];o.rotation_euler.z+=angle[1];update()
    after=snapshot();motion=after[o.name]@before[o.name].inverted()
    max_child=0.;others=0.
    for k in before:
        expected=motion @ before[k] if k in desc else before[k]
        loss=max(abs(after[k][j][i]-expected[j][i]) for j in range(4) for i in range(4))
        if k in desc:max_child=max(max_child,loss)
        else:others=max(others,loss)
    assert max_child<1e-5 and others<1.e-6,(o.name,max_child,others)
    if limit is not None:close(pos(o)-before[o.name].translation,limit)
    row=dict(name=o.name,before_m=point(before[o.name].translation),after_m=point(after[o.name].translation),
        descendants=len(desc)-1,angle_command_rad=angle,propagation_error=float(max_child),unrelated_error=float(others))
    if o.name.startswith('Door'):
        sign=-1 if 'A ' in o.name else 1
        endpoint=after[o.name]@Vector((0.,-.856*sign,1.018))
        expected=before[o.name].translation+Vector((.856*math.sin(abs(angle[1])),-.856*sign*math.cos(angle[1]),1.018))
        close(endpoint,expected)
        row['free_edge_m']=point(endpoint)
    if o.get('role')=='Hinged lid':assert abs(after[o.name].to_euler().x-angle[0])<1.e-5
    o.location=tr;o.rotation_euler=rot;update()
    close(pos(o),base[o.name].translation)
    out['edits'].append(row)
for t in handles:
    o=object_by(t)
    if o.get('role')=='Push button':
        verify_one(o,(0.,.010,0.),(0.,0.),(0.,.010,0.))
        verify_one(o,(0.,.030,0.),(0.,0.),(0.,.013,0.))
    elif t.startswith('Door'):
        verify_one(o,(0.,0.,0.),(0.,math.radians(-76. if 'A ' in t else 76.)))
    elif t.startswith('S04'):
        verify_one(o,(0.,-.64,0.),(0.,0.),(0.,-.64,0.))
    elif o.get('role')=='Hinged lid':
        verify_one(o,(0.,0.,0.),(math.radians(-70),0.))
    elif t.startswith('CUP'):
        close(pos(o),(5.001,11.055,.833))
        d=Vector((2.914,.679,.773))-pos(o);verify_one(o,d,(0.,0.),d)
    elif t.startswith('BREW'):
        verify_one(o,(-.08,0.,0.),(0.,0.),(-.08,0.,0.))
coords={'Power':(5.073,11.018,.992),'Double':(5.021,11.018,.992),'Aroma':(4.958,11.018,1.010),'Espresso':(4.971,11.018,1.06)}
for o in sc.objects:
    if o.get('role')=='Push button':close(pos(o),coords[o['source_id']])
assert len(out['edits'])==14,len(out['edits'])
out['panel_rest_m']=coords
out['checks']='PASS'
out['limits']='Kinematic edits and file consistency only. Box contact dynamics are evaluated separately.'
(B/'validation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
print('CHECKS PASS',out['objects'],len(out['edits']),len(out['images']),out['cameras'])
