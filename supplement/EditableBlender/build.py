"""Build a separable, metric LabTwin scene in Blender 4.5 LTS.
Requires the existing LabTwin USD scene and COLMAP image folders one directory up.
Run Blender in background mode to avoid replacing a live working scene.
"""
from pathlib import Path
import bpy, bmesh, math, mathutils, json, os, sys, random, collections
from math import radians, sin,cos,pi
from mathutils import Vector as V, Matrix
import numpy as np
B=Path(__file__).resolve().parent
P=B.parent
os.chdir(B)
src=P/'LabTwin'
assert bpy.app.background
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=str(src/'LabTwin.usdc'),import_cameras=False,import_lights=False,import_visible_only=True)
sc=bpy.context.scene
sc.name='Coffee Lab · Editable'
sc.unit_settings.system='METRIC'
sc.unit_settings.length_unit='METERS'
sc.unit_settings.scale_length=1.
sc.render.engine='CYCLES'; sc.cycles.device='CPU';sc.cycles.samples=16
sc.cycles.max_bounces=6;sc.cycles.diffuse_bounces=4;sc.cycles.glossy_bounces=3
sc.cycles.use_denoising=True;sc.cycles.use_adaptive_sampling=True
sc.cycles.sample_clamp_indirect=5;sc.cycles.adaptive_threshold=.055
sc.render.resolution_x=1440;sc.render.resolution_y=900;sc.render.resolution_percentage=100
sc.render.film_transparent=False;sc.render.image_settings.file_format='PNG'
sc.render.image_settings.color_mode='RGB'
sc.render.fps=30;sc.frame_end=300
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.view_settings.exposure=-.19
sc.world=bpy.data.worlds.new('Cloudy sky');sc.world.use_nodes=True
sc.world.node_tree.nodes.get('Background').inputs[0].default_value=(.86,.921,.98,1.)
sc.world.node_tree.nodes.get('Background').inputs[1].default_value=.57
sc['origin_note']='Southwest wall, X towards windows, Y towards coffee station, Z up, metres'
sc['visual_model']='Editable approximations fitted to the captured laboratory. No baked background.'
sc['sources']='LabTwin.usdc / capture.json / layout.json / stills and video / G1 panel and door transforms'
# General organisation
def coll(title,tone,parent=None):
    g=bpy.data.collections.new(title)
    (parent or sc.collection).children.link(g)
    g.color_tag='COLOR_%02d'%tone
    return g
C={}
for j,(k,n,c) in enumerate([('task','Task handles',4),('coffee','Coffee and storage',3),('desk','Workstations',5),('seat','Independent chairs',2),('meeting','Meeting area',6),('west','Doors and corridor',1),('shell','Architecture',8),('ceiling','Ceiling',8),('light','Luminaires',3),('camera','Calibrated cameras',7),('proxy','Collision guides',4)]):
    C[k]=coll(f'{j:02d}   {n}',c)
L={};drivers=[];roots={};client={}
def selectcoll(where):
    return C[where] if isinstance(where,str) else where
def relink(o,g):
    for q in list(o.users_collection):q.objects.unlink(o)
    selectcoll(g).objects.link(o)
def new(n,d,loc,parent=None,where=None,rot=None):
    o=bpy.data.objects.new(n,d)
    g=selectcoll(where) if where else parent.users_collection[0]
    g.objects.link(o);o.parent=parent;o.location=loc
    if rot is not None:o.rotation_euler=rot
    return o
def ctrl(n,pos=(0,0,0),where='task',parent=None,kind=None,key=None,size=.10):
    o=new(n,None,pos,parent,where)
    o.empty_display_size=size;o.empty_display_type='PLAIN_AXES';o.show_in_front=True
    if kind:o['role']=kind
    if key:o['source_id']=key
    return o
def icon(o,text=None):
    o.empty_display_type='CIRCLE'
    o.show_name=False
    if text:o['how_to_edit']=text
    drivers.append(o)
    return o
def srgb(s):
    a=[int(s[k:k+2],16)/255 for k in (0,2,4)]
    return tuple(v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4 for v in a)+(1.,)
def bs(m):
    return next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED')
def plug(m,k,v):
    a=bs(m).inputs.get(k)
    if a:
        for edge in list(a.links):m.node_tree.links.remove(edge)
        a.default_value=v
def wire(m,a,x,b,y):m.node_tree.links.new(a.outputs[x],b.inputs[y])
def node(m,t,x,y):
    a=m.node_tree.nodes.new(t);a.location=(x,y)
    return a
def mat(n,s,r=.47,metal=0,em=0):
    m=bpy.data.materials.new(n);m.use_nodes=True
    q=srgb(s);m.diffuse_color=q
    for k,val in [('Base Color',q),('Metallic',metal),('Roughness',r)]:plug(m,k,val)
    if em:plug(m,'Emission Color',q);plug(m,'Emission Strength',em)
    return m
def wear(m,scale,a,b,amplitude=.002,detail=3.):
    tex=node(m,'ShaderNodeTexCoord',-1100,250)
    nz=node(m,'ShaderNodeTexNoise',-890,270)
    nz.inputs['Scale'].default_value=scale
    nz.inputs['Detail'].default_value=detail
    nz.inputs['Roughness'].default_value=.67
    wire(m,tex,'Object',nz,'Vector')
    ramp=node(m,'ShaderNodeValToRGB',-607,270)
    e,f=ramp.color_ramp.elements;e.color=srgb(a);f.color=srgb(b);e.position=.24;f.position=.74
    wire(m,nz,'Fac',ramp,0);wire(m,ramp,'Color',bs(m),'Base Color')
    if amplitude:
        bump=node(m,'ShaderNodeBump',-415,-50);bump.inputs['Strength'].default_value=.29
        bump.inputs['Distance'].default_value=amplitude
        wire(m,nz,'Fac',bump,'Height');wire(m,bump,'Normal',bs(m),'Normal')
    return m
def setmat(o,m):
    o.data.materials.clear();o.data.materials.append(m)
def soften(o,b=.002,seg=3,weighted=True):
    if b:
        mod=o.modifiers.new('Edge radius','BEVEL')
        mod.width=b;mod.segments=seg;mod.limit_method='ANGLE';mod.angle_limit=.57
        mod.harden_normals=True;mod.use_clamp_overlap=True
        if weighted:
            mod=o.modifiers.new('Face normals','WEIGHTED_NORMAL');mod.keep_sharp=True
    return o
def mesh(name,v,f,m,p,loc=(0,0,0),where=None,b=0):
    me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update()
    o=new(name,me,loc,p,where);setmat(o,m);soften(o,b)
    return o
def box(p,n,loc,dims,m,b=0,rot=None,where=None):
    a,d,h=[x*.5 for x in dims]
    pts=[(x,y,z) for z in [-h,h] for x,y in [(-a,-d),(a,-d),(a,d),(-a,d)]]
    faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    o=mesh(n,pts,faces,m,p,loc,where,min(b,min(dims)*.46))
    if rot:o.rotation_euler=rot
    return o
def lathe(p,n,loc,profile,m,N=48,cap=True):
    verts=[(r*cos(i*2*pi/N),r*sin(i*2*pi/N),z) for r,z in profile for i in range(N)]
    fs=[(k*N+j,k*N+(j+1)%N,(k+1)*N+(j+1)%N,(k+1)*N+j) for k in range(len(profile)-1) for j in range(N)]
    if cap:fs += [tuple(reversed(range(N))),tuple(range(len(verts)-N,len(verts)))]
    o=mesh(n,verts,fs,m,p,loc)
    for f in o.data.polygons:
        if len(f.vertices)==4:f.use_smooth=True
    return o
def cyl(p,n,loc,r,h,m,axis='Z',b=0,N=32):
    o=lathe(p,n,loc,[(r,-h/2),(r,h/2)],m,N)
    if axis=='Y':o.rotation_euler.x=pi/2
    if axis=='X':o.rotation_euler.y=pi/2
    if b:soften(o,b)
    return o
def sphere(p,n,loc,xyz,m):
    o=lathe(p,n,loc,[(xyz[0]*cos(q),xyz[2]*sin(q)) for q in np.linspace(-1.55,1.55,18)],m,32)
    o.scale.y=xyz[1]/xyz[0]
    return o
def pipe(p,n,path,r,m,loop=False):
    d=bpy.data.curves.new(n,'CURVE');d.dimensions='3D';d.fill_mode='FULL'
    d.bevel_depth=r;d.bevel_resolution=3;d.resolution_u=6;d.use_fill_caps=True
    s=d.splines.new('POLY');s.points.add(len(path)-1)
    for x,a in zip(s.points,path):x.co=(*a,1.)
    s.use_cyclic_u=loop;d.materials.append(m)
    return new(n,d,(0,0,0),p)
def label(p,n,loc,body,h,m,normal='Y',where=None):
    d=bpy.data.curves.new(n,'FONT');d.align_x='CENTER';d.align_y='CENTER'
    d.body=body;d.size=h;d.extrude=.00008;d.resolution_u=6
    d.materials.append(m)
    r={'Y':(pi/2,0,0),'X':(pi/2,0,pi/2),'-Y':(pi/2,0,pi),'Z':(0,0,0)}[normal]
    return new(n,d,loc,p,where,r)
def uvphoto(p,n,loc,w,h,image,corners,rot=0,em=0,tint='cccccc'):
    # Four measured corners in the source photo, clockwise from upper left.
    # No flat backplate, the texture stays attached to its moving panel.
    img=bpy.data.images.load(str(image),check_existing=True)
    matname='Recorded • '+image.stem
    if matname not in bpy.data.materials:
        mm=mat(matname,tint,.54)
        tex=node(mm,'ShaderNodeTexImage',-707,300);tex.image=img
        wire(mm,tex,'Color',bs(mm),'Base Color')
        if em:
            wire(mm,tex,'Color',bs(mm),'Emission Color');plug(mm,'Emission Strength',em)
    mm=bpy.data.materials[matname]
    verts=[(-w/2,0,h/2),(w/2,0,h/2),(w/2,0,-h/2),(-w/2,0,-h/2)]
    o=mesh(n,verts,[(3,2,1,0)],mm,p,loc);o.rotation_euler.z=rot
    uv=o.data.uv_layers.new(name='Photo')
    for l in o.data.loops:
        x,y=corners[l.vertex_index]
        uv.data[l.index].uv=(x/img.size[0],1-y/img.size[1])
    return o
# Textures are UV-mapped onto geometry and packed into the blend.
def still(k):return P/'sfm/images/still'/('still_%02d.jpg'%k)
def video(k):return P/'sfm/images/video'/('%04d.jpg'%k)
# Make imported surfaces respond to real light, retaining authored screen luminance.
for m in list(bpy.data.materials):
    if not m.use_nodes or not any(q.type=='BSDF_PRINCIPLED' for q in m.node_tree.nodes):continue
    if not m.name.startswith('M'):continue
    if m.name.endswith('_lit'):
        plug(m,'Emission Strength',.84)
    else:plug(m,'Emission Strength',0.)
    if m.name in ['M10141a','M21242a','M17181a','M202126','M393b40','M263859','M82373b']:
        plug(m,'Roughness',.61)
    elif m.name in ['M949ba0','Mc3c6c7']:
        plug(m,'Metallic',.73);plug(m,'Roughness',.34)
    elif m.name in ['Mf2f1ec','Mefece3','Mdadcde','Me5e9ee']:
        plug(m,'Roughness',.29)
# Architectural palette
black=mat('Nylon • ink','17191c',.45)
coal=mat('Powder coat • graphite','33363c',.32,.18)
gray=mat('Powder coat • slate','76777b',.41,.23)
metal=mat('Brushed aluminium','abafb2',.27,.74)
silver=mat('Polished chrome','d5d8da',.16,.93)
cream=mat('ABS • ivory','f1f0eb',.41)
white=mat('Paper • off white','faf9f4',.72)
wall=wear(mat('Plaster • warm gray','edece6',.82),49,'e9e8e1','f0efea',.00032)
rail=mat('Window extrusion','444449',.26,.56)
shade=mat('Blind • cotton','d9d7cd',.70)
blind=wear(mat('Oak slats','ad8052'),8.,'99734f','bd9364',.0009)
door=wear(mat('Fire door • gray','9e9e9d',.42,.21),9,'949493','a6a5a1',.00035)
green=mat('Exit green','4f957b',.55)
brass=mat('Aged brass','a88758',.33,.76)
red=mat('Signal red','ba3733',.35)
blue=mat('Petrol','29425f',.53)
gold=mat('Ochre','eeb342',.35)
led=mat('Frosted LED','fffdfa',.3,em=5.8)
cold=mat('White indicator','e2f8ff',.23,em=1.4)
lens=mat('Display glass','101118',.16,.23)
recess=mat('Rubber gasket','171616',.67)


# Recenter each inherited group on its real object. The source bakes vertices
# in world space and uses co-located Xforms, unsuitable for object rotation.
layout=json.load(open(src/'layout.json'))
guides=layout['colliders']
by_id=collections.defaultdict(list)
for j,g in enumerate(guides):by_id[g['path'].split('/')[3]].append(j)
sources={o.name:o for o in list(sc.objects) if o.type=='EMPTY'}
curated={'Bookshelf':('coffee','Bookcase'),'Accessories':('coffee','Counter props'),'Counter':('coffee','Brew counter'),'Fridges':('coffee','Cooling'),
    'Board':('meeting','Rolling board'),'ConferenceTable':('meeting','Meeting table'),'CoatRack':('meeting','Coat rack'),'Display':('meeting','Presentation screen'),
    'Extinguisher':('west','Fire extinguisher'),'Printers':('west','Printing station'),'Recycling':('west','Waste sorting'),'FoldedSeats':('meeting','Seat storage'),
    'Partition':('desk','Desk divider')}
for n in sources:
    if n[:1]=='S' and n[1:3].isdigit():curated[n]=('seat','Chair '+n[1:3]+(' • retractable' if n[1:3]=='04' else ''))
    if n[:1]=='D' and n[1:].isdigit():curated[n]=('desk','Desk '+n[1:]+(' • delivery' if n=='D02' else ''))
for o in list(sc.objects):
    if o.type=='MESH' and (not o.parent or o.parent.name not in curated):
        bpy.data.objects.remove(o,do_unlink=True)
for o in list(sources.values()):
    if o.name not in curated:bpy.data.objects.remove(o,do_unlink=True)
def group(key,name,spot,g):
    label=key+'  '+name
    c=coll(label, {'coffee':3,'seat':2,'desk':5,'meeting':6,'west':1}.get(g,8),C[g]);L[key]=c
    o=ctrl(label,spot,c,None,g,key,.15)
    roots[key]=o;return o
def moveobj(o,p):
    q=o.matrix_world.copy()
    o.parent=p
    q=p.matrix_world.inverted()@q
    o.matrix_parent_inverse=Matrix.Identity(4);o.matrix_basis=q
def center(o):
    a=np.array([list(x) for x in o.bound_box])
    return (a.min(0)+a.max(0))*.5
def adjust(o,p,origin):
    relink(o,p.users_collection[0])
    # Preserve geometry but give each mesh a meaningful local origin
    bb=center(o);o.data.transform(Matrix.Translation(-V(bb)))
    o.parent=p;o.matrix_parent_inverse=Matrix.Identity(4)
    o.location=V(bb)-V(origin)
def proxy(p,name,pos,dims,yaw=0):
    o=box(p,'COL_'+name,pos,dims,green,0,(0,0,radians(yaw)),'proxy')
    o.display_type='WIRE';o.hide_render=True;o.show_in_front=False
    o['shape']='box';o['guide_m']=list(map(float,dims))
    return o
# Split disconnected components even when the source grouped them by color.
def split(o,fn):
    n=o.data
    xx=np.empty(len(n.vertices)*3,dtype=np.float32)
    n.vertices.foreach_get('co',xx);xx=xx.reshape((-1,3))
    ids=np.arange(len(xx),dtype=np.int32)
    ab=np.empty(len(n.edges)*2,dtype=np.int32);n.edges.foreach_get('vertices',ab)
    edges=ab.reshape((-1,2))
    for _ in range(48):
        a=ids[edges[:,0]];b=ids[edges[:,1]]
        if np.all(a==b):break
        np.minimum.at(ids,np.maximum(a,b),np.minimum(a,b))
        ids=ids[ids]
    ids=ids[ids]
    classes={}
    for k in np.unique(ids):
        pts=xx[ids==k]
        classes[k]=fn((pts.max(0)+pts.min(0))/2,pts.max(0)-pts.min(0))
    unique=set(classes.values())
    if len(unique)==1:return [(next(iter(unique)),o)]
    out=[]
    for tag in sorted(unique):
        me=n.copy();bm=bmesh.new();bm.from_mesh(me)
        remove=[v for v in bm.verts if classes[ids[v.index]]!=tag]
        bmesh.ops.delete(bm,geom=remove,context='VERTS')
        bm.to_mesh(me);bm.free();me.update()
        no=bpy.data.objects.new(o.name+' '+tag,me);sc.collection.objects.link(no);out.append((tag,no))
    bpy.data.objects.remove(o,do_unlink=True)
    return out
def gloss(o):
    if not o.active_material:return
    name=o.active_material.name
    if o.name.startswith('PH_'):return
    if len(o.data.polygons)<1500:
        if len(o.data.polygons)<120:soften(o,.0013,2,False)
    if 'wheels' in o.name or 'Fabric' in o.name or 'seat' in o.name or 'cushion' in o.name:
        for poly in o.data.polygons:poly.use_smooth=True
def defseat(n):
    return 'S'+n[1:3] if n.startswith('S') and n[1:3].isdigit() else n
def guide_pos(g):return tuple(g['center'][:2]+[0.])
def child_obj(par,source,rel,role,pivot):
    return ctrl(source+' • '+role,V(pivot)-V(rel),par.users_collection[0],par,role,source,.04)
for n,(where,name) in curated.items():
    s=sources[n];entries=by_id[n];key=defseat(n)
    if n=='Counter':pivot=(3.56,11.236,0)
    elif n=='Accessories':pivot=(3.56,11.236,.740)
    elif n=='Partition':pivot=(4.36,3.226,.74)
    else:pivot=guide_pos(guides[entries[0]])
    root=group(key,name,pivot,where)
    parts={'base':(root,pivot)}
    def part(tag,loc):
        parts[tag]=(child_obj(root,key,pivot,tag,loc),loc)
    def classifier(a,d):return 'base'
    if n=='S04_Steelbook':
        icon(root,'Move along global -Y towards the aisle. Linked guide follows. Home (2.89,2.121,0).')
        root['home_m']=[2.89,2.121,0.];root['sample_offset_m']=[0.,-.64,0.]
        relink(root,'task')
    if key.startswith('D') and key[1:].isdigit():
        # Split tabletop electronics away from the surface on all 13 desks.
        ox,oy,_=pivot
        ang=radians(guides[entries[0]]['yaw'])
        def local(a,b,c):return (ox+a*cos(ang)-b*sin(ang),oy+b*cos(ang)+a*sin(ang),c)
        user=key=='D02'
        for role,x,y,z in [('Screens',0,.125,.818 if user else .740),('Keyboard',-.14,-.149,.744),('Mouse',.184,-.152,.744),('Tower',-.60,.1,0),('Desk items',0,0,.74)]:
            if n!='D01' or role=='Screens':part(role,local(x,y,z))
        if user:
            part('Mascot',local(.492,-.007,.742));part('Notes',local(.386,-.224,.741))
        def classifier(a,d):
            z=a[2];x,y=(a[0]-ox)*cos(ang)+(a[1]-oy)*sin(ang),-(a[0]-ox)*sin(ang)+(a[1]-oy)*cos(ang)
            if z<.735:
                if z<=.52 and d[2]<.61 and x<-.38 and n!='D01':return 'Tower'
                return 'base'
            if n=='D01':return 'Screens'
            if z<.805 and (abs(x+.14)<.219 and abs(y+.149)<.078 and d[0]<.47):return 'Keyboard'
            if z<.82 and abs(x-.184)<.04 and abs(y+.152)<.07:return 'Mouse'
            if user and .37<x<.611 and -.129<y<.083 and z<.976:return 'Mascot'
            if user and .26<x<.51 and -.369<y<-.124 and z<.758:return 'Notes'
            if z>.79 and y>-.105 and (abs(x)<.622 or z>.98):return 'Screens'
            if not user and y>0 and abs(x)<.54 and z<.79 and d[0]>.18:return 'Screens'
            return 'Desk items'
    if n=='Fridges':
        for j,k in [(43,'Fridge L'),(44,'Fridge R'),(45,'Dispenser')]:part(k,guide_pos(guides[j]))
        part('Cartons',(7.571,11.062,0.))
        def classifier(a,d):return ('Dispenser' if a[0]<6.012 else 'Fridge L' if a[0]<6.613 else 'Fridge R' if a[0]<7.265 else 'Cartons')
    if n=='Recycling':
        for j,k in enumerate(['Plastic','Can','Paper','General']):part(k,guide_pos(guides[50+j]))
        def classifier(a,d):return ['Plastic','Can','Paper','General'][int(np.argmin([abs(a[1]-guides[50+j]['center'][1]) for j in range(4)]))]
    if n=='Accessories':
        part('Laser printer',(4.845,11.146,0))
        part('Spare water',(5.445,11.355,0))
        part('Cup supply',(4.676,11.060,.740))
        part('Coffee packets',(4.427,11.28,.740))
        def classifier(a,d):
            if a[2]<.4:return 'Spare water' if a[0]>5.39 else ('Laser printer' if 4.6<a[0]<5.12 else 'base')
            if a[2]>.74 and a[0]>4.57 and a[1]<11.17:return 'Cup supply'
            if a[2]>.74 and 4.35<a[0]<4.86 and a[1]>11.18:return 'Coffee packets'
            return 'base'
    if n=='ConferenceTable':
        part('Stationery',(2.99,9.06,.746))
        def classifier(a,d):return 'Stationery' if a[2]>.747 else 'base'
    if n=='Bookshelf':
        part('Books',(.655,11.366,0.));part('Carton',(.831,10.836,0))
        def classifier(a,d):return 'Carton' if a[1]<11.17 else ('Books' if d[0]<.083 and d[2]<.34 else 'base')
    if n=='Printers':
        part('Print hardware',(.291,4.44,.548))
        def classifier(a,d):return 'Print hardware' if a[2]>.552 else 'base'
    for o in list(s.children):
        if o.type!='MESH':continue
        # Components from UV assets remain intact.
        pieces=split(o,classifier) if len(parts)>1 and not o.name.startswith('PH_') else [('Cartons' if n=='Fridges' else 'Carton' if n=='Bookshelf' else 'Stationery' if n=='ConferenceTable' else 'base',o)]
        for tag,t in pieces:
            par,pt=parts[tag]
            adjust(t,par,pt)
            gloss(t)
            t.name=key+' • '+t.name.replace('geo_','Finish ')
    for j in entries:
        g=guides[j]
        rel={43:'Fridge L',44:'Fridge R',45:'Dispenser',47:'Carton',50:'Plastic',51:'Can',52:'Paper',53:'General'}.get(j,'base')
        par,spot=parts[rel]
        if key=='D02':
            target=ctrl('DROP • target XYZ',V((2.914,.679,.773))-V(spot),'task',par,'Delivery target',size=.045)
            icon(target,'Cup center at handoff in the task reference, 0.033 m above desktop')
        proxy(par,key+'_%02d'%j,V(g['center'])-V(spot),g['size'],g['yaw'])
    for tag,(ob,pt) in parts.items():
        if tag!='base' and len(ob.children)==0:bpy.data.objects.remove(ob,do_unlink=True)
    bpy.data.objects.remove(s,do_unlink=True)
# Attach movable counter accessories without changing their world positions.
bpy.context.view_layer.update();moveobj(roots['Accessories'],roots['Counter'])
print('Imported groups',len(roots),len(sc.objects),flush=True)


# BUILDING ENVELOPE. The west wall has a real aperture, not a slab behind
# the two moving leaves. All sockets, hinges and frames are independent.
W,LENGTH,H=8.,11.60,2.68
wallset=ctrl('Wall system',where='shell')
floor=ctrl('Vinyl floor',where='shell')
ceiling=ctrl('Suspended ceiling',where='ceiling')
rng=random.Random(3004)
base=mat('Dark skirting','1c191d',.51)
tile=wear(mat('Mottled vinyl','9e9995',.39),4.3,'8f8d8c','afaca9',.0007,8)
vinyl=wear(mat('Warm floor','a5a19e',.39),6.4,'968e87','aca59f',.0005,7)
acoustic=wear(mat('Mineral fibre','d2d1cc',.85),218,'aeaba6','f1f0e9',.0018)
frame=mat('Powder coat • cloud','e2e0da',.43,.08)
box(floor,'Grout',(4,5.8,-.045),(8,11.6,.088),gray)
# Two distinct floor finishes, as visible at the boundary beside the entrance.
def tiled(p,n,x0,x1,y0,y1,nx,ny,matl,z,thick,joint):
    verts=[];faces=[]
    for u in range(nx):
        for v in range(ny):
            x=x0+(x1-x0)*u/nx;y=y0+(y1-y0)*v/ny;w=(x1-x0)/nx-joint;d=(y1-y0)/ny-joint
            f=len(verts)
            verts += [(x+i,y+j,z+k) for k in (-thick,0) for i,j in [(0,0),(w,0),(w,d),(0,d)]]
            faces.extend([tuple(f+i for i in q) for q in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
    return mesh(n,verts,faces,matl,p,b=.00032)
tiled(floor,'Warm tiles',0,8,0,7.55,16,15,vinyl,0,.008,.0012)
tiled(floor,'Cool tiles',0,8,7.55,LENGTH,16,8,tile,0,.008,.0011)
box(floor,'Transition',(4.,7.55,.0003),(8.,.009,.0006),metal)
proxy(floor,'Floor',(4,5.8,-.06),(8,11.6,.12))
# Shell detail
def panel(n,c,s):
    a=box(wallset,n,c,s,wall,.002);proxy(wallset,n,c,s)
for n,lo,hi in [('West S',0.,6.262),('West N',8.008,LENGTH)]:
    panel(n,(-.07,(lo+hi)/2,H/2),(.14,hi-lo,H))
    box(wallset,'Skirting',(0,(lo+hi)/2,.048),(.028,hi-lo,.096),base,.002)
for y in [3.54,8.28]:
    panel('Pier',(.088,y,H/2),(.176,.54,H))
    box(wallset,'Pier plinth',(.095,y,.048),(.19,.553,.096),base,.001)
panel('West lintel',(-.07,7.135,2.568),(.14,1.746,.224))
panel('North',(4.,LENGTH+.07,H/2),(8,.14,H))
panel('South',(4.,-.07,H/2),(8,.14,H))
panel('East',(8.07,5.8,H/2),(.14,11.6,H))
for y in (0.,LENGTH):box(wallset,'Skirting',(4,y,.048),(8,.03,.096),base,.001)
box(wallset,'Skirting',(8,5.8,.048),(.03,11.6,.096),base,.001)
box(wallset,'West hall floor',(-1.12,7.13,-.056),(2.24,3.8,.112),tile)
box(wallset,'West hall backing',(-2.24,7.13,1.36),(.1,4.9,2.72),wall)
box(wallset,'West hall ceiling',(-1.12,7.13,2.71),(2.24,4.9,.06),cream)
for y in (5.,9.3):box(wallset,'Wing',(-1.195,y,1.35),(2.09,.08,2.7),wall)
for x in (2.617,5.12):
    box(wallset,'Channel',(x,11.558,1.34),(.058,.035,H),frame,.004)
for y in (.89,2.8,4.7,6.6,8.5,10.4):
    box(wallset,'Wall edge strip',(7.917,y,1.34),(.19,.155,H),wall,.003)
def win(loc,angle,width,count,south=False):
    ward=ctrl('Window band',loc,'shell');ward.rotation_euler.z=angle
    box(ward,'Outer casing',(0,0,1.62),(width,.061,1.58),rail,.004)
    d=width/count
    for j in range(count):
        x=(j-(count-1)*.5)*d
        tint=mat('Daylight '+str(j),'cbe1f5',.3,em=1.7)
        box(ward,'Daylight',(x,-.035,1.62),(d-.036,.008,1.5),tint)
        # Small pieces of the original exterior view. No full-room background.
        patches=[[(742,515),(777,510),(775,598),(745,597)],[(870,563),(891,559),(889,602),(871,605)],[(963,546),(1011,540),(1003,583),(962,591)],[(706,499),(724,496),(724,523),(705,527)]]
        uvphoto(ward,'Outdoor view',(x,-.041,1.285),d-.039,.778,still(5),patches[(j+int(south)*2)%4],0,1.45)
        box(ward,'Mullion',(x-d/2,-.055,1.625),(.037,.055,1.568),rail,.002)
        for z in (1.63,1.955):box(ward,'Rail',(x,-.055,z),(d,.045,.045),rail,.002)
        box(ward,'Thumb latch',(x-d*.385,-.084,1.312),(.023,.042,.111),metal,.002)
    box(ward,'Stone sill',(0,-.091,.842),(width+.047,.202,.038),cream,.006)
    for j in range(count//2):
        step=width/(count//2)
        x=-width/2+step*(j+.5)
        height=[.576,.607,.719,.38,.612,.355][j%6]
        wooden=not south and j in (0,1,2,5)
        if south:height=(.68 if j==0 else 1.096)
        box(ward,'Blind rail',(x,-.103,2.39),(step-.01,.113,.088),frame,.003)
        box(ward,'Blind backing',(x,-.115,2.348-height*.5),(step-.045,.007,height-.014),blind if wooden else shade,.001)
        for k in range(round(height/.039)):
            box(ward,'Slat',(x,-.127,2.338-k*.039),(step-.046,.019,.0365),blind if wooden else shade,.0007,(.29,0,0))
        for q in (-1,1):cyl(ward,'Ladder cord',(x+q*(step*.5-.153),-.143,2.351-height*.5),.002,height+.006,coal,N=8)
        box(ward,'Blind end',(x,-.132,2.347-height),(step-.036,.033,.022),metal,.002)
        if not south:
            pipe(ward,'Pull loop',[(x+step/2-.02,-.128,2.29),(x+step/2-.023,-.128,1.21),(x+step/2-.042,-.128,1.18),(x+step/2-.052,-.128,2.29)],.0016,shade)
win((7.961,6.04,0),-pi/2,10.64,12)
win((6.477,.035,0),pi,2.87,4,True)
# Acoustic ceiling and LED panels
box(ceiling,'Backing',(4,5.8,H+.035),(8,11.6,.05),gray)
tiled(ceiling,'Acoustic tiles',0,8,0,11.6,13,19,acoustic,H+.021,.021,.003)
for x,y in [(3.82,2.74),(4.59,8.29)]:
    box(ceiling,'AC shroud',(x,y,H-.032),(.93,.93,.062),frame,.017)
    for j in (-1,1):
        box(ceiling,'Vent',(x+.381*j,y,H-.067),(.065,.633,.014),gray,.003)
        box(ceiling,'Vent',(x,y+.381*j,H-.067),(.633,.065,.014),gray,.003)
    box(ceiling,'Filter',(x,y,H-.069),(.58,.58,.014),gray,.002)
    for k in range(32):
        box(ceiling,'Return air',(x-.264+.017*k,y,H-.079),(.004,.55,.009),frame)
        box(ceiling,'Return air',(x,y-.264+.017*k,H-.083),(.55,.004,.009),frame)
for x,y in [(2.38,6.),(5.93,9.19),(5.42,2.026)]:
    cyl(ceiling,'Speaker trim',(x,y,H-.017),.102,.028,frame)
    cyl(ceiling,'Speaker fabric',(x,y,H-.032),.085,.004,gray)
def area(n,loc,size,x,watts,col=(1.,.974,.95),rot=(0,0,0)):
    d=bpy.data.lights.new(n,'AREA');d.shape='RECTANGLE';d.size=size;d.size_y=x;d.energy=watts;d.color=col
    return new(n,d,loc,None,'light',rot)
for i,x in enumerate([1.48,3.88,6.37]):
    for j,y in enumerate([1.24,3.61,6.012,8.41,10.55]):
        box(ceiling,'LED housing',(x,y,H-.02),(.374,1.179,.034),frame,.006)
        box(ceiling,'LED diffuser',(x,y,H-.041),(.343,1.147,.012),led,.005)
        area('Panel %s.%s'%(i+1,j+1),(x,y,H-.055),.48,1.14,35.,(.985,.995,1.))
area('Corridor',(-1.1,7.1,2.6),.68,1.22,55.)
for j in range(4):
    area('Daylight '+str(j),(7.576,1.72+j*2.612,1.53),1.36,2.35,29.,(.737,.846,1.),(0,pi/2,0))
# Entry, east-facing double fire doors. Local +Y is the opening span.
doorframe=ctrl('Door jamb',(.068,6.267,0),'west')
for y in (-.026,1.744):box(doorframe,'Door post',(0,y,1.224),(.113,.041,2.454),rail,.004)
for z in (2.049,2.441):box(doorframe,'Transom',(0,.861,z),(.092,1.74,.045),metal,.006)
for y in (.422,1.298):box(doorframe,'Transom glass',(0,y,2.242),(.032,.84,.332),mat('Tinted wired glass','9eaaa5',.14,.24))
box(doorframe,'Transom centre',(0,.861,2.242),(.072,.03,.368),rail)
for reverse in (False,True):
    sign=-1 if reverse else 1; k='Door_B' if reverse else 'Door_A'
    hinge=icon(ctrl(k+' • hinge',(.068,6.267+(1.72 if reverse else 0),0),'task',None,'Hinge',k,.132),
        'R Z '+('85' if reverse else '-85')+' then Enter to open. Set Z to 0 to close.')
    roots[k]=hinge
    hinge.lock_location=(True,True,True);hinge.lock_rotation=(True,True,False);hinge.lock_scale=(True,True,True)
    hinge['hinge_range_deg']=[0.,89.] if reverse else [-89.,0.]
    q=hinge.constraints.new('LIMIT_ROTATION');q.use_limit_z=True
    q.min_z=radians(0 if reverse else -89.5);q.max_z=radians(89.5 if reverse else 0)
    q.owner_space='LOCAL'
    def doorbox(n,x,y,z,w,d,h,m,b=.001):return box(hinge,n,(x,y*sign,z),(w,d,h),m,b,where='west')
    doorbox('Door leaf',0,.428,1.018,.043,.856,2.025,door,.002)
    proxy(hinge,k,(0,.428*sign,1.018),(.043,.856,2.025))
    for z in (.193,1.06,1.865):
        doorbox('Hinge leaf',.021,.017,z,.009,.034,.114,brass)
        cyl(hinge,'Knuckle',(.033,0,z),.011,.117,brass)
    for s in (-1,1):
        cyl(hinge,'Rosette',(.025*s,.785*sign,.934),.034,.007,silver,'X')
        cyl(hinge,'Lock stem',(.044*s,.785*sign,.934),.012,.035,metal,'X')
        sphere(hinge,'Handle',(.076*s,.785*sign,.934),(.032,.034,.034),silver)
    def placard(n,y,z,d,h,px):
        return uvphoto(hinge,n,(.0227,y*sign,z),d,h,still(3),px,pi/2)
    if reverse:
        placard('Exit sign',.582,1.971,.275,.074,[(765,423),(817,417),(817,432),(765,437)])
        placard('Blue safety poster',.548,1.531,.363,.577,[(752,465),(847,461),(833,586),(744,584)])
        doorbox('Closer',.058,.205,1.974,.071,.256,.069,metal,.012)
        doorbox('Kick bar',.051,.394,.988,.038,.761,.028,metal,.005)
        doorbox('Card reader',.044,.786,1.128,.045,.135,.078,black,.007)
        doorbox('Reader pad',.069,.752,1.128,.009,.041,.045,gray)
    else:
        placard('Work notice',.156,1.517,.179,.272,[(575,514),(602,511),(604,565),(575,565)])
        placard('Safety manual',.432,1.612,.295,.427,[(614,480),(663,476),(657,565),(611,564)])
        placard('Service notice',.432,1.273,.284,.215,[(615,572),(655,575),(654,609),(611,608)])
        placard('Access rules',.704,1.573,.174,.528,[(671,475),(697,470),(691,577),(661,576)])
box(wallset,'AC switch',(.018,6.019,1.278),(.048,.11,.132),cream,.008)
box(wallset,'AC screen',(.046,6.019,1.291),(.012,.087,.047),lens,.001)
pipe(wallset,'Conduit',[(.014,6.02,1.316),(.014,6.02,2.655)],.009,shade)
for y in (1.15,10.53):
    box(wallset,'Secondary jamb',(.025,y,1.202),(.055,.941,2.405),rail,.004)
    box(wallset,'Service door',(.053,y,1.01),(.035,.899,2.012),door,.003)
    box(wallset,'Glazed lintel',(.055,y,2.219),(.034,.889,.323),gray,.003)
    cyl(wallset,'Knob',(.091,y-.349,.94),.023,.064,metal,'X')
    sphere(wallset,'Doorknob',(.135,y-.349,.94),(.034,.034,.034),silver)
for z in (1.091,1.341,1.591):
    box(wallset,'Wire basket',(.151,1.073,z),(.161,.512,.012),black,.002)
    for k in range(4):box(wallset,'Basket rail',(.227,1.073,z+.015+.023*k),(.006,.512,.006),black,.001)
for y in (.82,1.326):cyl(wallset,'Rack pin',(.136,y,1.436),.008,.918,black)
pipe(wallset,'Umbrella',[(.142,1.385,.006),(.217,1.409,.65),(.215,1.419,.701),(.241,1.432,.72),(.264,1.44,.706),(.27,1.45,.678)],.009,brass)
lathe(wallset,'Canvas',(.18,1.41,.31),[(.012,-.28),(.053,.17),(.041,.21),(.063,.24)],blue)
print('Architecture',len(sc.objects),flush=True)


# Espresso machine. Controls and resting cup follow the measured task coordinate frame.
appliance=ctrl('BREW • machine',(5.001,11.202,.740),'task',None,'Coffee machine','Machine',.165)
roots['Machine']=appliance
icon(appliance,'Move the machine, buttons and hopper as a group. The cup is a separate payload.')
case=ctrl('Casework',where='coffee',parent=appliance)
body=mat('ABS • anthracite','35383c',.279,.22)
deck=mat('Smoke polycarbonate','1c1c23',.174,.21)
seal=mat('Grooves','0a0a0b',.382,.12)
trim=mat('Brushed steel • warm','a19d98',.226,.85)
plastic=mat('Textured plastic','24272d',.374,.12)
orange=mat('Service orange','e5a446',.25,em=.46)
indicator=mat('Status • red','ed2534',.22,em=1.4)
# Rounded vertical profile created as a loft, preserving the flat sides.
def rounded(p,n,loc,dims,r,m,edge=.001,steps=7):
    x,y,z=[a/2 for a in dims]
    r=min(r,x*.99,y*.99)
    rows=[]
    for zs,delta in [(-z,edge),(-z+edge,0),(z-edge,0),(z,edge)]:
        row=[]
        for k,(sx,sy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
            for t in np.linspace(k*.5*pi,(k+1)*.5*pi,steps):
                row.append((sx*(x-r)+(r-delta)*cos(t),sy*(y-r)+(r-delta)*sin(t),zs))
        rows.append(row)
    N=len(rows[0]);f=[(k*N+j,k*N+(j+1)%N,(k+1)*N+(j+1)%N,(k+1)*N+j) for k in range(3) for j in range(N)]
    f+=[tuple(range(N-1,-1,-1)),tuple(range(3*N,4*N))]
    o=mesh(n,sum(rows,[]),f,m,p,loc)
    for face in o.data.polygons:
        if len(face.vertices)==4:face.use_smooth=True
    return o
rounded(case,'Chassis',(0,.006,.023),(.251,.457,.046),.037,plastic,.005)
rounded(case,'Brew group',(0,.065,.191),(.247,.319,.336),.026,body,.005)
rounded(case,'Top ledge',(0,.015,.343),(.253,.353,.042),.027,body,.004)
rounded(case,'Drip support',(0,-.146,.048),(.249,.153,.013),.035,black,.003)
rounded(case,'Steel drip tray',(0,-.15,.0565),(.241,.14,.0085),.033,trim,.002)
for i in range(13):
    x=-.095+i*.016
    if i==1:continue
    rounded(case,'Return slot',(x,-.15,.061),(.007,.105,.0013),.0033,seal,.0003)
rounded(case,'Left tray aperture',(-.080,-.161,.061),(.023,.061,.0017),.0105,recess,.0003)
rounded(case,'Float marker',(.002,-.196,.061),(.003,.019,.0022),.0014,indicator,.0004)
rounded(case,'Front cowling',(0,-.108,.27),(.251,.129,.175),.028,body,.005)
box(case,'Touch glass',(0,-.172,.281),(.17,.0058,.133),lens,.0021)
rounded(case,'Rear bean bin',(0,.126,.378),(.229,.172,.033),.029,deck,.003)
rounded(case,'Top grille',(0,-.037,.366),(.213,.127,.006),.018,deck,.002)
for j in range(14):box(case,'Grille rim',(-.098+.015*j,-.037,.37),(.0019,.105,.0047),plastic,.0008)
for j in (-1,1):
    rounded(case,'Side stile',(.111*j,-.079,.141),(.021,.073,.183),.009,plastic,.002)
    for t in range(13):
        box(case,'Vent',(j*.1238,.063+.009*t,.161),(.0015,.003,.099),seal,.0006)
rounded(case,'Nozzle block',(0,-.129,.175),(.105,.064,.064),.014,deck,.004)
box(case,'Nozzle bezel',(0,-.16,.169),(.079,.005,.023),metal,.002)
box(case,'Nozzle logo base',(0,-.163,.169),(.074,.002,.018),plastic,.0008)
label(case,'Trim lettering',(0,-.1648,.169),'ESPRESSO',.009,cream)
for x in [-.014,.014]:cyl(case,'Twin spout',(x,-.145,.1375),.0059,.021,trim,b=.0007)
for x in (-.087,.087):cyl(case,'Chrome pillar',(x,-.125,.152),.009,.083,metal,b=.001)
pipe(case,'Steam wand',[(-.122,-.102,.251),(-.142,-.132,.245),(-.144,-.138,.194),(-.145,-.158,.15),(-.145,-.158,.085)],.0055,silver)
cyl(case,'Milk frother',(-.145,-.158,.114),.011,.089,black,b=.002)
cyl(case,'Steam valve',(-.127,-.096,.254),.027,.033,trim,'X',.002)
box(case,'Steam grip',(-.144,-.098,.253),(.016,.014,.042),recess,.004)
label(case,'Side print',(.1025,-.1721,.302),'MAGNIFICA',.006,white)
label(case,'Side print',(.104,-.1721,.295),'START',.005,white)
for j in range(4):
    cyl(case,'Beans',(-.024+.008*j,-.176,.267),.0018,.002,cold if j<2 else gray,'Y',.0003)
cyl(case,'Service light',(0,-.176,.333),.0025,.002,indicator,'Y')
# Prismatic button roots with local Y travel. The key cap is centered on the task joint.
for i,(name,x,z) in enumerate([('Power',.072,0.),('Double',.020,0.),('Aroma',-.043,.018),('Espresso',-.030,.068)]):
    key=ctrl('KEY '+str(i+1)+' • '+name,(x,-.184,.252+z),'task',appliance,'Push button',name,.012)
    key.empty_display_type='SPHERE'
    key.lock_location=(True,False,True);key.lock_rotation=(True,True,True);key.lock_scale=(True,True,True)
    key['travel_m']=.013;key['rest_y_m']=-.184
    key['how_to_edit']='G Y 0.010 for a 10 mm press, local rest Y is -0.184 m.'
    drivers.append(key)
    cons=key.constraints.new('LIMIT_LOCATION');cons.owner_space='LOCAL';cons.use_min_y=True;cons.use_max_y=True
    cons.min_y=-.184;cons.max_y=-.171
    cyl(case,'Recess '+name,(x,-.176,.252+z),.015,.0035,seal,'Y',.0005)
    grip=ctrl('Control cap '+name,where='coffee',parent=key)
    cyl(grip,'Button ring',(0,0,0),.013,.010,metal,'Y',.0005,48)
    cyl(grip,'Glass switch',(0,-.005,0),.012,.0016,deck,'Y',.0005,48)
    if name=='Power':
        pipe(grip,'Standby symbol',[(.0052*sin(v),-.0063,.0052*cos(v)) for v in np.linspace(.61,2*pi-.61,30)],.00058,cold)
        box(grip,'Standby line',(0,-.0064,.0037),(.0011,.001,.006),cold)
    elif name=='Aroma':
        for j in range(3):sphere(grip,'Bean',(-.004+j*.004,-.0066,-.001+j*.001),(.00146,.00051,.0026),cold)
    elif name=='Double':label(grip,'Double shot',(0,-.0062,0),'x2',.01,cold)
    elif name=='Espresso':
        pipe(grip,'Shot icon',[(-.005,-.0063,.003),(.004,-.0063,.003),(.003,-.0063,-.002),(-.003,-.0063,-.002)],.0005,cold,True)
        box(grip,'Saucer',(0,-.0066,-.004),(.011,.0007,.0007),cold)
    proxy(key,'Key_'+name,(0,0,0),(.03,.012,.028))
for x,caption in [(-.065,'Steam'),(-.03,'Espresso'),(.011,'Coffee'),(.054,'Americano')]:
    label(case,'Drink selection',(x,-.1755,.3),caption,.0056,cold)
    if x!=-.03:
        pipe(case,'Drink icon',[(x-.005,-.1754,.324),(x+.005,-.1754,.324),(x+.004,-.1754,.316),(x-.004,-.1754,.316)],.00055,cold,True)
        box(case,'Cup tray',(x,-.1757,.313),(.012,.0007,.0007),cold)
for x in (-.019,-.065):cyl(case,'Secondary key',(x,-.176,.252),.011,.0035,rail,'Y',.0006)
label(case,'Dial caption',(-.019,-.178,.252),'G',.0076,white)
label(case,'Dial caption',(-.065,-.178,.252),'II',.0076,white)
lid=icon(ctrl('BREW • hopper lid',(0,.204,.397),'task',appliance,'Hinged lid','Lid',.045),'Rotate X towards -85 degrees.')
lid.lock_location=(True,True,True);lid.lock_rotation=(False,True,True)
q=lid.constraints.new('LIMIT_ROTATION');q.use_limit_x=True;q.owner_space='LOCAL';q.min_x=-pi/2;q.max_x=0
upper=ctrl('Lid cover',where='coffee',parent=lid)
rounded(upper,'Bean lid',(0,-.079,.001),(.229,.167,.009),.023,deck,.002)
box(upper,'Refill hatch',(0,-.125,.0063),(.079,.053,.004),plastic,.0017)
for j in range(4):
    for i in (-1,1):box(upper,'Relief',(i*.018,-.135+j*.007,.0084),(.028,.002,.001),black,.0004)
cyl(upper,'Lift tab',(0,-.151,.0064),.008,.003,seal,b=.0006)
for i,(local,size) in enumerate([((0,.065,.205),(.247,.31,.318)),((0,-.136,.268),(.247,.07,.176)),((0,-.148,.03),(.245,.14,.061))]):
    proxy(appliance,'Machine_%d'%i,local,size)
# Coffee payload with separable surface. A thin ceramic wall, tapered base and rolled rim.
cup=icon(ctrl('CUP • payload',(5.001,11.055,.833),'task',None,'Carry payload','Cup',.048),
         'World cup centre. Pickup 5.001, 11.055, .833. Desk 2.914, .679, .773.')
cup['home_m']=[5.001,11.055,.833];cup['place_m']=[2.914,.679,.773]
roots['Cup']=cup
ceramic=mat('Ivory cup glaze','fffdf3',.215)
liquid=wear(mat('Rich crema','b96c24',.22),75.,'985125','e2a853',.00022,5)
surface=ctrl('Drink • fill level',where='coffee',parent=cup,size=.018)
cupdetail=ctrl('Cup and handle',where='coffee',parent=cup,size=.015)
lathe(cupdetail,'Cup body',(0,0,0),[(.024,-.032),(.027,-.032),(.028,-.0316),(.0289,-.030),(.034,.029),(.0345,.03),(.0343,.0317),(.033,.032),(.0317,.0318),(.031,.0307),(.031,.028),(.026,-.026),(.025,-.027),(.024,-.0273)],ceramic,80)
pipe(cupdetail,'Handle',[(0,-.0305-.04*cos(v),.025*sin(v)) for v in np.linspace(-pi/2-.12,pi/2+.097,48)],.004,ceramic)
cyl(surface,'Coffee',(0,0,.0189),.03096,.012,liquid,N=72)
cyl(surface,'Crema rim',(0,0,.0247),.0311,.00067,mat('Coffee rim','b67b3a',.25),N=80)
cyl(surface,'Crema',(0,0,.0251),.029,.00036,liquid,N=80)
proxy(cup,'Cup',(0,0,0),(.068,.068,.064))
bpy.context.view_layer.update();moveobj(appliance,roots['Counter'])
print('Brew geometry',len(sc.objects),flush=True)


# Remove interpenetrations identified during the initial contact audit. These
# changes are authored in the scene, not offsets applied to simulated output.
def align_z(root):
    # Only lift the direct children, preserving the floor-level handle.
    meshes=[o for o in root.children_recursive if o.type=='MESH' and not o.hide_render]
    z=min((o.matrix_world @ V(a)).z for o in meshes for a in o.bound_box)
    if abs(z)<.02:
        for o in root.children:
            if not o.name.startswith('COL_'):o.location.z-=z
for k,p in roots.items():
    if (k.startswith('S') and k[1:].isdigit()) or k in ('Bookshelf','Display','CoatRack','Board'):align_z(p)
# Raise only the bookcase carcass, keeping the carton settled separately.
shelf=roots['Bookshelf']
for o in shelf.children:
    if o.name.endswith('Carton'):
        o.location.z-=min((m.matrix_world @ V(v)).z for m in o.children for v in m.bound_box)
# Change the power cable routing at the backsplash so it passes below the wood.
for o in roots['Accessories'].children_recursive:
    if o.type!='MESH':continue
    mw=o.matrix_world
    if o.name.startswith('Accessories • Finish f2f1ec'):
        for v in o.data.vertices:
            x,y,z=mw@v.co
            if x>5.23 and y>11.27 and .59<z<.73:v.co.x+=.036
    if o.name.startswith('Accessories • Finish 393b40'):
        for v in o.data.vertices:
            x,y,z=mw@v.co
            if 3.14<x<3.56 and z>.737:v.co.z+=.001
            if 3.62<x<4.46 and z<.6:v.co.x+=.004
# Shift the entire printer bank and tower, including cables and guide boxes.
roots['Printers'].location+=V((.11,-.147,.001))
for o in roots['Printers'].children:
    if not o.name.startswith('COL_') and o.type=='MESH':
        for vert in o.data.vertices:
            w=o.matrix_world @ vert.co
            if w.z>=-.0001:vert.co.z-=.001
# Rubber pads at the lower ends of the chrome conference table supports.
for x in (-.776,.774):
    for a in (-1,1):
        for b in (-1,1):
            cyl(roots['ConferenceTable'],'Levelling foot',(x+.276*a,.399*b,.012),.026,.024,recess,b=.001)
bpy.context.view_layer.update()


# Observed details. Small fixtures stay with the furniture that supports them.
for j,(k,t,col) in enumerate([('Plastic','PLASTIC',blue),('Can','CAN',coal),('Paper','PAPER',coal)]):
    o=bpy.data.objects['Recycling • '+k]
    label(o,'Material label',(.17,0,.244),t,.027,col,'X')
    pipe(o,'Sorting graphic',[(.17,-.032,.095),(.17,.033,.095),(.17,.002,.155)],.0026,col,True)
    for q in (-1,1):
        pipe(o,'Woven straps',[(.134*q,-.08,.343),(.14*q,-.079,.406),(.14*q,.08,.407),(.134*q,.08,.341)],.0037,white)
ext=roots['Extinguisher']
cyl(ext,'Silver valve',(0,0,.446),.027,.044,silver,b=.003)
cyl(ext,'Band',(0,0,.25),.083,.124,white,b=.001)
cyl(ext,'Upper warning',(0,0,.292),.0835,.026,gold)
for z in np.linspace(.25,.21,6):cyl(ext,'Emergency instruction',(0,0,z),.0835,.002,red)
# Calendar and notices on west pier. The calendar uses fictional, non-identifying text.
paperplate=ctrl('Noticeboard',(.179,3.512,1.346),'west')
box(paperplate,'Calendar',(0,0,0),(.002,.267,.414),white)
box(paperplate,'Calendar art',(.0018,0,.115),(.0019,.245,.133),blue)
for t in np.arange(-.116,.109,.015):
    box(paperplate,'Skyline',(.003,t,.074),(.0017,.013,rng.uniform(.013,.059)),metal)
label(paperplate,'Month',(.005,-.099,.018),'12',.044,blue,'X')
for r in range(5):
    for k in range(7):
        d=r*7+k
        if d<31:label(paperplate,'Date',(.005,-.104+k*.0345,-.033-r*.034),str(d+1),.016,red if k==0 else coal,'X')
for j,side in enumerate((-.209,.226)):
    box(paperplate,'Note',(-.001,side,.005),(.005,.133,.181),cream)
    box(paperplate,'Note heading',(.002,side,.061),(.001,.105,.018),blue)
    for n in range(6):box(paperplate,'Line',(.002,side,.03-.014*n),(.001,.092-.007*(n%3),.0027),gray)
# Real labels on appliances and small service equipment.
for j,x in enumerate([6.306,6.929]):
    p=bpy.data.objects['Fridges • '+('Fridge L' if not j else 'Fridge R')]
    label(p,'Appliance label',(.156,-.453,1.814),'MICROWAVE',.017,white)
    label(p,'Timer',(.184,-.453,1.944),'00:00',.016,cold)
    for yy in [-.045,.047]:
        for m in range(3):box(p,'Guide marks',(.184+yy,-.449,1.874+m*.012),(.007,.003,.0018),cream)
    box(p,'Rating ticket',(-.189,-.456,1.358),(.122,.002,.16),cream)
    for m in range(5):box(p,'Energy marks',(-.212+m*.003,-.458,1.397-m*.012),(.048+m*.008,.002,.008),[green,green,gold,orange,red][m])
    for m in range(5):box(p,'Specs',(-.185,-.458,1.32-m*.007),(.094,.002,.002),gray)
    for n in range(3):
        cyl(p,'Magnet',(-.224+.083*n,-.462,1.624-.025*n),.012,.009,[green,gold,red][n],'Y',.0015)
        box(p,'Photo card',(-.224+.083*n,-.457,1.597-.025*n),(.043,.002,.029),[white,blue,rail][n])
    for n in (-1,1):
        box(p,'Recessed handles',(0,-.449,1.071+n*.021),(.361,.01,.018),black,.004)
# Pantry, rack, dustpan, outlet and consumables.
counter=roots['Accessories']
box(wallset,'Mirror frame',(5.06,11.568,1.549),(.612,.052,.483),metal,.004)
box(wallset,'Mirror',(5.06,11.537,1.548),(.57,.012,.439),mat('Silvered mirror','bfc4c5',.067,.88))
uvphoto(wallset,'Coffee reminder',(4.128,11.592,1.41),.191,.257,still(5),[(230,516),(251,518),(251,563),(230,559)])
wallplug=ctrl('Socket and wire',(5.186,11.574,.518),'coffee')
box(wallplug,'Wall outlet',(0,0,0),(.154,.021,.086),white,.005)
for j in (-1,1):cyl(wallplug,'Round socket',(j*.036,-.013,0),.021,.009,gray,'Y',.002)
pipe(wallplug,'Power cable',[(.036,-.021,0),(.037,-.116,-.015),(.091,-.153,-.364),(.124,-.311,-.488),(.143,-.501,-.488)],.004,black)
pipe(wallset,'Water feed',[(5.729,11.323,.593),(5.65,11.444,.296),(5.526,11.462,.056),(5.489,11.401,.437)],.006,white)
for j in range(4):
    x=.744+.129*j
    label(counter,'Roast label',(x,-.018,.093),['HOUSE','DARK','BLEND','MILD'][j],.012,deck)
    label(counter,'Weight',(x,-.018,.075),'200 g',.007,coal)
# Origin of this collection is z = .74 m.
for j in range(3):
    for i in range(5):
        x=.318+j*.141;zz=.036+.061*i
        label(counter,'Drawer label',(x,-.130,zz),f'{i+1}{chr(65+j)}',.012,cream)
box(counter,'Tape',(0.11,-.125,.021),(.138,.057,.036),gold,.004)
for i in range(4):
    x=-.845-.166*i
    box(counter,'Snack box',(x,-.124,.064),(.153,.113,.128),[gold,red,orange,blue][i],.004)
    box(counter,'Seam',(x,-.123,.131),(.153,.102,.004),cream,.0009)
    label(counter,'Flavour',(x,-.181,.075),['BISCUIT','LATTE','CORN','MILK'][i],.021,cream)
    box(counter,'Pack details',(x,-.182,.041),(.096,.001,.011),white)
# Bulky storage at the windows, visible from the entrance.
cleaner=ctrl('Cleaning tools',(7.225,9.14,0),'meeting')
box(cleaner,'Dustpan base',(0,-.04,.023),(.273,.253,.041),red,.008)
box(cleaner,'Dustpan back',(0,.063,.138),(.274,.041,.24),red,.007)
for s in (-1,1):
    box(cleaner,'Dustpan edge',(.127*s,-.04,.076),(.018,.212,.119),red,.003)
cyl(cleaner,'Upright handle',(0,.064,.553),.016,.845,red)
pipe(cleaner,'Handle grip',[(-.066,.063,.922),(-.064,.063,.99),(.064,.063,.99),(.066,.063,.922)],.012,red)
box(cleaner,'Brush',(-.217,.046,.044),(.136,.07,.087),coal,.004)
pipe(cleaner,'Brush handle',[(-.216,.051,.091),(-.199,.059,1.04)],.012,orange)
cyl(cleaner,'Brush head',(-.217,.052,.092),.024,.056,gold)
# The conference desk has the distinctive wrapped snacks and paper roll.
meet=bpy.data.objects['ConferenceTable • Stationery']
for j,(loc,col) in enumerate([((.126,-.225,.029),red),((.089,.122,.028),gold)]):
    x,y,z=loc
    box(meet,'Wrapper',loc,(.257,.079,.033),col,.013,(0,0,.038))
    for q in (-1,1):box(meet,'Crimp',(x+.133*q,y+.005*q,z),(.017,.067,.007),col,.003)
    label(meet,'Snack packet',(x,y,z+.017),'C R I S P',.025,cream,'Z')
cyl(meet,'Paper roll',(.49,.033,.049),.054,.097,white,b=.003)
cyl(meet,'Roll core',(.49,.033,.098),.017,.001,blind)
# An anonymized multi-window workspace. This does not embed actual monitor captures.
work=roots['D02']
screens=bpy.data.objects['D02 • Screens']
garden=wear(mat('Desktop • verdant','426653',.45),15.,'182615','84a456',0.,5)
inklit=mat('Screen • charcoal','181e28',.51,em=.22)
surf=mat('Screen • paper','e2e9f0',.48,em=.12)
muted=mat('Screen • slate','647289',.51,em=.18)
cyan=mat('Screen • teal','4f9fa7',.56,em=.28)
darkred=mat('Screen • salmon','d4797e',.48,em=.18)
for j,(x,ang) in enumerate([(-.325,8),(.316,-9)]):
    a=ctrl('LCD '+str(j+1),(-x,-.045,.126+.629*.588*.5),screens.users_collection[0],screens,size=.02)
    a.rotation_euler.z=pi+radians(ang)
    box(a,'Display content',(0,-.034,0),(.612,.003,.349),garden)
    box(a,'Dock',(0,-.036,-.162),(.612,.002,.019),surf)
    for k in range(12):box(a,'Icon',(-.112+.019*k,-.0375,-.162),(.012,.001,.011),[cyan,blue,metal,darkred,orange,gray][k%6])
    ww=.431 if not j else .504
    box(a,'Application',(0,-.037,.007),(ww,.0019,.273),surf if not j else inklit)
    box(a,'Browser bar',(0,-.039,.138),(ww,.0016,.026),white)
    box(a,'Search bar',(-.013,-.0402,.139),(ww*.75,.001,.012),shade)
    for k in range(3):box(a,'Control',(ww*.5-.012-.013*k,-.041,.139),(.006,.001,.006),[darkred,muted,cyan][k])
    if not j:
        for u in range(4):
            box(a,'Section',(-.118,-.039,.097-u*.059),(.069,.0015,.042),[coal,green,muted,orange][u])
            for k in range(5):
                w=rng.uniform(.108,.219)
                box(a,'Excerpt',(-.054+w*.5,-.039,.114-u*.059-.007*k),(w,.001,.0028),muted if k else blue)
        box(a,'Sidebar',(-.185,-.039,-.002),(.044,.0019,.242),frame)
    else:
        for u in range(3):
            box(a,'Section',(-.08+u*.151,-.039,.101),(.134,.0015,.015),coal)
            for j2 in range(8):
                for k in range(2):
                    w=rng.uniform(.026,.116)
                    box(a,'Excerpt',(-.144+u*.151+w*.5,-.039,.078-j2*.025-k*.008),(w,.001,.003),[cyan,muted,metal,gray,cream][rng.randrange(5)])
        box(a,'Sidebar',(-.204,-.039,-.002),(.085,.0015,.244),coal)
        for k in range(9):box(a,'Folder',(-.212,-.041,.091-k*.021),(.048,.001,.005),muted)
    if not j:
        box(a,'Webcam',(0,-.006,.206),(.106,.048,.039),black,.012)
        cyl(a,'Camera lens',(0,-.032,.207),.015,.009,lens,'Y',.002)
        cyl(a,'Camera LED',(.032,-.031,.207),.002,.003,green,'Y')
# A charging cable and desk tools, leaving the actual delivery target clear.
items=bpy.data.objects['D02 • Desk items']
for i in range(4):
    pipe(items,'Earbud cable',[(.567+.039*cos(t),.229+.031*sin(t),.008+i*.004) for t in np.linspace(0,2*pi,23)],.00155,white,True)
for k in range(6):
    box(items,'Memo tabs',(.009+.041*k,-.121,.083),(.038,.008,.017),[gold,cream,cyan,orange,blue,red][k],.0007)
for j in range(3):
    box(items,'Business card',(-.184+.03*j,-.074,.08+.002*j),(.089,.046,.0014),[green,muted,white][j],.00045,(0,0,rng.uniform(-.14,.26)))
box(items,'Clipboard clamp',(-.387,.124,.013),(.082,.019,.006),metal,.0017)
for k in range(8):box(items,'Progress band',(-.403,.151+.0084*k,.0098),(.077,.0027,.00055),[gray,gray,muted,gold,gray,metal,gray,muted][k])
box(items,'Wooden stir stick',(-.267,.223,.002),(.018,.167,.004),blind,.0017,(0,0,-.21))
cyl(items,'Tin rim',(-.604,.083,.118),.031,.005,silver,b=.0008)
cyl(items,'Tin tab',(-.604,.079,.121),.011,.002,metal)
label(items,'Tin label',(-.604,.114,.062),'COFFEE',.01,cream,'-Y')
# Freeze edit handles as independent controls, including their accessory transforms.
bpy.context.view_layer.update()


# Calibrated source cameras and composition cameras.
for obj in roots.values():obj['asset_root']=True
def camera(n,eye,at,lens,up=(0,0,1),aspect=(1440,900)):
    c=bpy.data.cameras.new(n);c.sensor_fit='HORIZONTAL';c.sensor_width=36.;c.lens=lens;c.clip_start=.01;c.clip_end=120;c.display_size=.10
    f=V(at)-V(eye);f.normalize();r=f.cross(V(up)).normalized();u=r.cross(f).normalized()
    o=new(n,c,eye,None,'camera');o.rotation_euler=Matrix([r,u,-f]).transposed().to_euler();o['frame_px']=list(aspect)
    return o
cams={};ref=json.load(open(src/'capture.json'))
for fn,l in ref['poses'].items():
    if fn.startswith('still'):
        num=fn.split('468')[-1].replace('.jpg','').replace('_','') or '00'
        name='P'+num
        cams[name]=camera(name,l['eye'],l['at'],l['focal'],l['up'],(1050,1400))
for name,(eye,at,f) in json.load(open(src/'scan_layout.json'))['cameras'].items():
    if not name.startswith('P'):cams[name]=camera(name,eye,at,f,up=(0,1,0) if name.startswith('10') else (0,0,1))
for k,eye,at,f in [('Brew',(4.716,10.499,1.297),(4.996,11.149,.919),28),
    ('Brew panel',(5.04,10.735,1.119),(5.004,11.081,.989),45),
    ('Arrival',(2.376,1.849,1.41),(3.458,.391,1.009),31),
    ('Door',(2.615,7.598,1.415),(.475,6.325,1.206),20),
    ('West aisle',(1.356,5.239,1.525),(1.702,1.157,1.009),22),
    ('Overview',(2.933,7.41,1.413),(4.507,10.994,1.073),20),
    ('Meeting',(4.713,10.416,1.378),(1.513,8.494,1.086),18),
    ('Top',(4.,5.81,19.8),(4.,5.81,0),35)]:
    cams[k]=camera(k,eye,at,f,up=(0,1,0) if k=='Top' else (0,0,1))
cams['Top'].data.type='ORTHO';cams['Top'].data.ortho_scale=12.57
cams['Top']['frame_px']=[1120,1540]
video_data=P/'research/V2/research/recon/views.json'
if video_data.is_file():
    for i,d in enumerate(json.load(open(video_data))):
        if not d['test']:continue
        m=np.array(d['pose']);lens=d['K'][0][0]*36/378
        k=f'V{i:03d}';cams[k]=camera(k,m[:3,3],m[:3,3]+m[:3,2],lens,-m[:3,1],(378,672))
sc.camera=cams['Overview']
C['camera'].hide_viewport=False
C['proxy'].hide_render=True;C['proxy'].hide_viewport=True
for o in sc.objects:
    if o.type in ('LIGHT','CAMERA'):o.hide_set(True)
for matl in list(bpy.data.materials):
    if matl.users==0:bpy.data.materials.remove(matl)
# Give a useful starting view in Blender without custom plug-ins.
bpy.ops.object.select_all(action='DESELECT')
bpy.context.view_layer.objects.active=appliance;appliance.select_set(True)
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type=='VIEW_3D':
            space=a.spaces.active;space.shading.type='SOLID';space.shading.color_type='MATERIAL'
            space.shading.show_cavity=True;space.shading.cavity_type='WORLD'
            space.shading.show_shadows=True
            space.overlay.show_floor=False;space.overlay.show_axis_x=False;space.overlay.show_axis_y=False
            space.overlay.show_relationship_lines=False;space.overlay.show_extras=True
            space.clip_start=.006;space.clip_end=150.
            space.region_3d.view_distance=4.2
            space.region_3d.view_location=(4.4,10.2,1.08)
            space.region_3d.view_rotation=cams['Overview'].rotation_euler.to_quaternion()
            space.region_3d.view_perspective='CAMERA';space.region_3d.view_camera_zoom=10.
bpy.context.view_layer.update()
bpy.context.preferences.filepaths.save_version=0
sc.render.filepath='//renders/preview.png'
sc['control_names']=json.dumps([q.name for q in drivers],ensure_ascii=False)
info=bpy.data.texts.new('README • LABTWIN')
if (B/'README.ko.md').is_file():info.write((B/'README.ko.md').read_text(encoding='utf8'))
else:info.write('Select the 00 Task handles collection to move doors, keys, cup, machine or chair. Unit is the metre.')
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(B/'LabTwin_Editable.blend'),compress=True)
print('SAVED',len(sc.objects),flush=True)
