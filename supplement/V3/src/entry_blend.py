"""Local, editable Blender edition for the independently measured entry cohort.
All changes are stationary assets, camera positions and materials, prior to importing a rollout.
"""
import bpy,sys,numpy as np,json,math,os,hashlib,time
from mathutils import Vector,Matrix
from pathlib import Path
B=Path(__file__).resolve().parents[1]
obs=bpy.data.objects
scene=bpy.context.scene
fit=json.loads((B/'Twin'/'entrance_fit.json').read_text())
view=json.loads((B/'records'/'field'/'bundle'/'cameras.json').read_text())
def bounds(o):
    a=np.array([o.matrix_world@Vector(c) for c in o.bound_box])
    return a.min(0),a.max(0)
def move(tag,axis,lo,hi):
    o=obs[tag];p,q=bounds(o)
    assert abs(o.rotation_euler.z)<1e-4 and abs(o.parent.matrix_world.translation[axis])<1e-5
    o.location[axis]=(o.location[axis]-(p[axis]+q[axis])/2)*(hi-lo)/(q[axis]-p[axis])+(lo+hi)/2.
    o.scale[axis]*=(hi-lo)/(q[axis]-p[axis])
def tint(name,c,rough=.52,metal=0.):
    ma=bpy.data.materials.get(name)
    if ma:return ma
    ma=bpy.data.materials.new(name);ma.use_nodes=True
    col=tuple(pow(max(0.,float(i)/255),2.2) for i in bytes.fromhex(c))+(1.,)
    ma.diffuse_color=col
    sh=ma.node_tree.nodes.get('Principled BSDF')
    sh.inputs['Base Color'].default_value=col
    sh.inputs['Roughness'].default_value=rough
    sh.inputs['Metallic'].default_value=metal
    return ma
def box(group,name,pos,sizes,mat,r=.0):
    verts=[(ix*.5*sizes[0],iy*.5*sizes[1],iz*.5*sizes[2]) for iz in [-1,1] for ix,iy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    faces=[(3,2,1,0),(4,5,6,7)]+[(j,(j+1)%4,(j+1)%4+4,j+4) for j in range(4)]
    q=bpy.data.meshes.new(name);q.from_pydata(verts,[],faces);q.materials.append(mat);q.update()
    o=obs.new(name,q);group.objects.link(o);o.location=pos
    if r>0:
        mod=o.modifiers.new('Machined radius','BEVEL');mod.width=r;mod.segments=3
        mm=o.modifiers.new('Weighted highlights','WEIGHTED_NORMAL')
    return o
def apply(o,mat):
    o.data.materials.clear();o.data.materials.append(mat)
def configure():
    assert scene['desk_zone']=='original'
    # The original right leaf is moved into the measured opening. The pivots
    # are also the origins used for exact rigid animation about the new jamb.
    a=obs['Door_A_____hinge'];b=obs['Door_B_____hinge']
    a.name='Door_Fixed_____west'
    b.name='Door_A_____hinge'
    a.location.y=5.403;b.location.y=7.123
    offset=-.864
    for n in ['Door_jamb','West_lintel','AC_switch','Conduit','AC_screen']:obs[n].location.y+=offset
    for n in ['Skirting','West_S']:move(n,1,0.,5.398)
    for n in ['Skirting_001','West_N']:move(n,1,7.144,11.6)
    for n in ['Pier','Pier_plinth']:
        move(n,1,3.512,4.065);move(n,0,0.,.198 if n=='Pier' else .205)
    recycle=obs['Recycling__Waste_sorting'];recycle.location[:]=(0.,0.,0.)
    for j,key in enumerate(['Plastic','Can','Paper','General']):
        parent=obs['Recycling_____'+key]
        l,r,b0,t,h=fit['rectangles']['box'+str(53+j)]
        parent.location[:]=(.5*(l+r),.5*(b0+t),0.)
        parent.scale[:]=((r-l)/.35,(t-b0)/.257,1.)
    printset=obs['Printers__Printing_station']
    printset.location.x=.25;printset.location.y=2.8345
    printset.scale[:]=(1.052,.802,1.)
    # The narrow black pedestal is separate from the main cabinet in the collision model.
    stand=obs['Printers_____Finish_21242a_027_base']
    stand.location.y=(3.449-2.8345)/.802;stand.scale.y*=.532
    bpy.context.view_layer.update()
    q=obs['Door_leaf_001']
    pos=np.asarray(q.matrix_world.translation)
    assert np.max(abs(pos-np.array([.068,6.695,1.018])))<2e-4
    assert q.parent==b and b.name=='Door_A_____hinge'
    scene['geometry_layer']='entrance_twin.usda / reference anchor at the movable door seam'
    scene['door_side']='positive Y hinge at 7.123 m, right in still 003'
    scene['scope']='Northern entry transfer only. Printer and column bounds approximate. Not used for southern pedestrian routes.'
    scene['hinge_right']=True
    scene['measured_bin_y']=float(fit['closest_bin_edge_m'])
def surfaces():
    # Tiled local appearance from highly covered (.8m x .8m) clear floor patches
    # of the measured atlas, so obscured furniture silhouettes are never baked as textures.
    tile=bpy.data.images.load(str(B/'Twin'/'floor.png'),check_existing=True)
    for name,ox,oy in [('Warm_tiles',1.26,5.61),('Cool_tiles',4.30,8.9)]:
        o=obs[name]
        material=tint('Measured vinyl · '+name,'aba79f',.42)
        links=material.node_tree.links;nodes=material.node_tree.nodes
        def node(k,x,y):
            q=nodes.new('ShaderNode'+k);q.location=(x,y)
            return q
        def vector(op,a,b,x,y):
            q=node('VectorMath',x,y);q.operation=op
            links.new(a,q.inputs[0])
            if b is not None:q.inputs[1].default_value=b
            return q.outputs[0]
        geo=node('NewGeometry',-1430,70);point=geo.outputs['Position']
        frac=vector('SCALE',point,None,-1230,280)
        frac.node.inputs['Scale'].default_value=1.25
        frac=vector('FRACTION',frac,None,-1040,290)
        local=vector('MULTIPLY',frac,(.80/8.1,.80/11.7,0.),-835,285)
        uv=vector('ADD',local,(ox/8.1,oy/11.7,0.),-645,288)
        img=node('TexImage',-429,397);img.image=tile;links.new(uv,img.inputs['Vector'])
        albedo=node('HueSaturation',-144,316)
        albedo.inputs['Saturation'].default_value=.79;albedo.inputs['Value'].default_value=1.33 if name=='Warm_tiles' else 1.19
        links.new(img.outputs['Color'],albedo.inputs['Color'])
        bs=nodes.get('Principled BSDF');bs.location=(135,161)
        links.new(albedo.outputs['Color'],bs.inputs['Base Color'])
        bs.inputs['Coat Weight'].default_value=.088
        bs.inputs['Coat Roughness'].default_value=.325
        grain=node('TexNoise',-928,-44);grain.inputs['Scale'].default_value=453.
        grain.inputs['Detail'].default_value=3.;grain.inputs['Roughness'].default_value=.575
        links.new(point,grain.inputs['Vector'])
        bump=node('Bump',-203,-96);bump.inputs['Strength'].default_value=.215;bump.inputs['Distance'].default_value=.00042
        links.new(grain.outputs[0],bump.inputs['Height']);links.new(bump.outputs[0],bs.inputs['Normal'])
        coat=node('TexNoise',-919,-432);coat.inputs['Scale'].default_value=5.14;coat.inputs['Detail'].default_value=7.
        links.new(point,coat.inputs['Vector'])
        remap=node('MapRange',-495,-451);remap.inputs['To Min'].default_value=.285;remap.inputs['To Max'].default_value=.613
        links.new(coat.outputs[0],remap.inputs[0]);links.new(remap.outputs[0],bs.inputs['Roughness'])
        nodes.get('Material Output').location=(450,182);apply(o,material)
    # Microtexture is a material detail. It has no collider displacement.
    for key,color,rate,strength in [('Mill finish','aaa9a7',245.,.054),('Pebbled coating','f0eeea',142.,.33),('Mineral fibre','e6e2db',184.,.81)]:
        m=tint(key,color,.36 if key=='Mill finish' else .73,.37 if key=='Mill finish' else .03)
        g=m.node_tree.nodes;link=m.node_tree.links;bs=g.get('Principled BSDF')
        for i,n in enumerate(['ShaderNodeTexCoord','ShaderNodeTexNoise','ShaderNodeBump']):
            out=g.new(n);out.location=(-795+i*205,-35)
            if i==0:xyz=out.outputs['Object']
            if i==1:
                link.new(xyz,out.inputs['Vector'])
                out.inputs['Scale'].default_value=rate;out.inputs['Detail'].default_value=4.
                height=out.outputs[0]
            if i==2:
                out.inputs['Strength'].default_value=strength;out.inputs['Distance'].default_value=.00215 if key=='Mineral fibre' else .0007
                link.new(height,out.inputs['Height']);link.new(out.outputs[0],bs.inputs['Normal'])
        applies={'Mill finish':['Door_leaf','Door_leaf_001'],'Pebbled coating':['West_S','West_N','Pier','Pier_001','West_lintel'],'Mineral fibre':['Acoustic_tiles']}[key]
        for n in applies:apply(obs[n],m)
def detail_grade():
    def noise(o,scale,near,far,low,high,radius):
        m=o.active_material;d=m.node_tree.nodes;ln=m.node_tree.links
        r=d.get("Principled BSDF")
        c=d.new('ShaderNodeNewGeometry');c.location=(-1220,379)
        speck=d.new('ShaderNodeTexNoise');speck.location=(-972,385)
        ln.new(c.outputs['Position'],speck.inputs['Vector'])
        speck.inputs['Scale'].default_value=scale;speck.inputs['Detail'].default_value=1.48
        speck.inputs['Roughness'].default_value=.614
        ramp=d.new('ShaderNodeValToRGB');ramp.location=(-600,360)
        ln.new(speck.outputs['Fac'],ramp.inputs[0])
        for slot,at,tint_ in zip(ramp.color_ramp.elements,[low,high],[near,far]):
            slot.position=at;slot.color=(*tint_,1.)
        ln.new(ramp.outputs[0],r.inputs['Base Color'])
        if radius:
            q=d.new('ShaderNodeBump');q.location=(-311,248)
            ln.new(ramp.outputs[0],q.inputs['Height']);q.inputs['Strength'].default_value=.44;q.inputs['Distance'].default_value=radius
            ln.new(q.outputs['Normal'],r.inputs['Normal'])
    noise(obs['Acoustic_tiles'],130.,(.052,.048,.045),(.845,.816,.80),.356,.384,.0015)
    noise(obs['Door_leaf_001'],47.,(.28,.277,.272),(.341,.331,.333),.186,.835,None)
    noise(obs['West_S'],16.,(.773,.770,.757),(.841,.838,.829),.223,.754,None)
    for n in ['Warm_tiles','Cool_tiles']:
        m=obs[n].active_material;d=m.node_tree.nodes;l=m.node_tree.links
        r=d.get("Principled BSDF")
        next(t for t in d if t.type=='HUE_SAT').inputs['Value'].default_value=.665 if n=='Warm_tiles' else .715
        r.inputs['Coat Weight'].default_value=.129;r.inputs['Coat Roughness'].default_value=.149
        f=next(t for t in d if t.type=='MAP_RANGE');f.inputs['To Min'].default_value=.21;f.inputs['To Max'].default_value=.459
        geo=next(t for t in d if t.type=='NEW_GEOMETRY')
        p0=r.inputs['Base Color'].links[0].from_socket
        pts=d.new('ShaderNodeTexNoise');pts.location=(-904,740)
        l.new(geo.outputs['Position'],pts.inputs['Vector']);pts.inputs['Scale'].default_value=133.
        pts.inputs['Detail'].default_value=2.3
        keyed=d.new('ShaderNodeValToRGB');keyed.location=(-675,740)
        keyed.color_ramp.elements[0].position=.23;keyed.color_ramp.elements[0].color=(.098,.079,.071,1.)
        keyed.color_ramp.elements[1].position=.632;keyed.color_ramp.elements[1].color=(1.,.965,.92,1.)
        l.new(pts.outputs[0],keyed.inputs[0])
        mix=d.new('ShaderNodeMixRGB');mix.location=(-140,690)
        mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.442
        l.new(p0,mix.inputs[1]);l.new(keyed.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],r.inputs['Base Color'])
    for n in [x for x in obs if x.name.startswith('Ceiling ') and x.type=='LIGHT']:
        n.data.color=(.935,.956,1.);n.data.energy*=.96
    di=bpy.data.materials['4000K · Opal'].node_tree.nodes.get('Principled BSDF')
    di.inputs['Emission Strength'].default_value=18.6
    for key in ['Hinge_leaf','Knuckle']:
        for o in [o for o in obs if o.name.startswith(key)]:apply(o,tint('Satin bronze','74624a',.32,.81))
    for i in ['Transom_glass','Transom_glass_001']:
        m=tint('Privacy glass','b5b2a6',.146,.30)
        sh=m.node_tree.nodes.get('Principled BSDF');sh.inputs['Coat Weight'].default_value=.49
        apply(obs[i],m)
def tube(g,n,points,r,material,loop=False):
    c=bpy.data.curves.new(n,'CURVE');c.dimensions='3D'
    c.bevel_resolution=2;c.bevel_depth=r;c.use_fill_caps=True
    q=c.splines.new('POLY');q.points.add(len(points)-1)
    q.points.foreach_set('co',np.c_[points,np.ones(len(points))].astype('f').ravel())
    q.use_cyclic_u=loop
    ob=obs.new(n,c);g.objects.link(ob);ob.data.materials.append(material)
    return ob
def lathe(g,n,profile,position,angle,material,dents=.0):
    st=56;V=[];F=[]
    for j,(z,r) in enumerate(profile):
        for k in range(st):
            a=2*math.pi*k/st
            wobble=1.+dents*(.41*math.cos(3*a+.1*j)+.40*math.sin(a*9-.7*j)+.19*math.cos(a*5+.79*j))
            V.append((math.cos(a)*r*wobble,math.sin(a)*r*wobble,z))
            if j:
                i=(j-1)*st;p=i+k;t=i+(k+1)%st
                F.append((p,t,t+st,p+st))
    F.extend([tuple(reversed(range(st))),tuple(range(st*(len(profile)-1),len(V)))])
    m=bpy.data.meshes.new(n);m.from_pydata(V,[],F)
    m.materials.append(material);m.update()
    for p in m.polygons:p.use_smooth=len(p.vertices)==4
    obj=obs.new(n,m);obj.location=position;obj.rotation_euler=angle;g.objects.link(obj)
    return obj
def waste():
    # The bin liners and the partial items inside are authored props. Their printed
    # front labels use projective texture coordinates in the original video frame.
    g=bpy.data.collections.new('13   Recycling · fabric and supplies');scene.collection.children.link(g)
    for o in obs:
        if o.parent and o.parent.name.startswith('Recycling_____'):
            if o.parent.name not in ['Recycling_____General'] or '21242' in o.name:o.hide_viewport=True;o.hide_render=True
    path=B/'records'/'field'/'native'/'images'/view[369]['source']
    photo=bpy.data.images.load(str(path),check_existing=True)
    coords=[[(223,321),(286,341),(289,234),(224,218)],[(164,298),(217,318),(219,215),(162,203)],
         [(112,277),(157,295),(154,207),(110,196)]]
    cloth=tint('Liner · RGB patches','efefef',.762)
    t=cloth.node_tree.nodes.new('ShaderNodeTexImage');t.image=photo;t.location=(-590,166)
    u=cloth.node_tree.nodes.new('ShaderNodeHueSaturation');u.location=(-272,161)
    u.inputs['Value'].default_value=1.59;u.inputs['Saturation'].default_value=.84
    m=cloth.node_tree.nodes.get('Principled BSDF')
    m.inputs['Sheen Weight'].default_value=.117
    for a,b in [(t.outputs['Color'],u.inputs['Color']),(u.outputs['Color'],m.inputs['Base Color'])]:cloth.node_tree.links.new(a,b)
    for j,k in enumerate(['Plastic','Can','Paper']):
        l,r,b,h,z=fit['rectangles']['box'+str(j+53)]
        mat=tint(k+' · cloth',['80bed2','d38587','c5b9ac'][j],.76)
        grey=tint('Recesses','333234',.72)
        box(g,k+' interior',((l+r)/2,(b+h)/2,.138),(r-l-.015,h-b-.021,.276),grey,.016)
        for edge,p0,p1 in [('front',(r,b),(r,h)),('back',(l,h),(l,b)),('left',(l,b),(r,b)),('right',(r,h),(l,h))]:
            V=[];F=[];UV=[]
            nx=36;ny=25;face=edge=='front'
            mark=np.array(coords[j],'f')+[405,353]
            mark=mark/[1080.,1920.];mark[:,1]=1.-mark[:,1]
            for row,y in enumerate(np.linspace(0.,1.,ny+1)):
                for col,x in enumerate(np.linspace(0.,1.,nx+1)):
                    a,b0=(1.-x)*np.array(p0)+x*np.array(p1)
                    dz=math.sin(3.14159*x)*(.006*math.sin(11*x+j)+.004*math.cos(5*x-j))
                    e0=(.0018*math.sin(x*45.+2.1*y)+.0034*math.cos(x*25.-y*7.2+j)+.0046*math.cos(x*6.+y*3.1))
                    e1=e0*math.sin(3.14159*x)
                    V.append((a+float(p1[1]-p0[1])*3.49*e1,b0-float(p1[0]-p0[0])*2.87*e1,.001+y*(z+dz)))
                    if face:UV.append((1.-y)*((1.-x)*mark[0]+x*mark[1])+y*(x*mark[2]+(1.-x)*mark[3]))
                    if col and row:
                        i=row*(nx+1)+col;F.append((i-nx-2,i-nx-1,i,i-1))
            q=bpy.data.meshes.new(k+' · '+edge);q.from_pydata(V,[],F);q.update()
            for p in q.polygons:p.use_smooth=True
            q.materials.append(cloth if face else mat)
            if face:
                tex=q.uv_layers.new(name='PhotoUV')
                for v in q.loops:tex.data[v.index].uv=UV[v.vertex_index]
            o=obs.new(q.name,q);g.objects.link(o)
            spec=o.modifiers.new('Coated fabric','SOLIDIFY');spec.thickness=.00096
            edgecord=list(np.array(V)[-(nx+1):])
            tube(g,'Seam',edgecord,.0026,mat)
            tube(g,'Upright',np.array(V)[::nx+1],.0022,mat)
            if edge in ['front','back']:
                assert abs(p0[0]-p1[0])<1e-9
                pts=[(p0[0]+.012*math.sin(i*math.pi),b+(h-b)*(.31+.38*i),z+.066*math.sin(i*math.pi)) for i in np.linspace(0,1,31)]
                tube(g,'Folded webbing',pts,.0046,tint('Off white','e3e0d1',.80))
    navy=tint('Navy polymer','282d41',.36)
    shell=tint('Grey receptacle','bbb7aa',.55)
    lid=tint('Swing lid','d2cfbf',.41)
    box(g,'Lid rim',(.188,4.237,.601),(.35,.292,.059),navy,.024)
    box(g,'Lid liner',(.188,4.237,.581),(.352,.294,.018),shell,.008)
    for dd in [1.,-1.]:
        q=box(g,'Lid bevel',(.187+dd*.077,4.237,.677),(.211,.283,.049),navy,.021)
        q.rotation_euler.y=dd*.716
    q=box(g,'Sliding top',(.269,4.236,.702),(.155,.245,.022),lid,.015);q.rotation_euler.y=.716
    for s in [-1,1]:
        t=box(g,'Bundle',(.231,4.558,.355+s*.019),(.327,.241,.035),tint('Saved paper','e5aece',.74),.006)
        t.rotation_euler.z=-.067
    pack=box(g,'Salmon sleeve',(.156,4.515,.405),(.225,.127,.035),tint('Coral box','da816c',.62),.004);pack.rotation_euler.z=.115
    band=box(g,'Band',(.156,4.515,.424),(.209,.035,.004),tint('Coral accent','7b3129',.65),.001);band.rotation_euler.z=.115
    bottle=tint('Recycled PET','bed8df',.21,.13)
    bs=bottle.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Transmission Weight'].default_value=.62;bs.inputs['IOR'].default_value=1.48
    bs.inputs['Coat Weight'].default_value=.18
    shape=[(-.097,.025),(-.094,.031),(-.089,.032),(-.081,.031),(-.076,.028),(-.065,.032),(-.04,.033),(-.03,.031),
        (.021,.031),(.029,.033),(.037,.033),(.046,.031),(.064,.026),(.072,.017),(.073,.012),(.091,.012),(.093,.014),(.097,.014)]
    for i in range(7):
        pos=np.array([.085+.079*(i%3),5.080+.106*(i%2),.311+.015*i])
        angle=(.92+.476*math.sin(i*3.62),.44*math.sin(i*1.75),.626*math.sin(i))
        lathe(g,'Returned bottle',shape,pos,angle,bottle,.17)
        if i in [1,2,4,6]:
            loc=pos+np.array(__import__('mathutils').Euler(angle).to_matrix()@Vector((0,0,.101)))
            lathe(g,'Bottle closure',[(-.007,.013),(-.006,.015),(.007,.015),(.008,.013)],loc,angle,tint('Bottle seal','c2c9cc',.53),.008)
    alu=tint('Thin aluminium','c1c2bc',.22,.88)
    for i in range(5):
        color=['3e3634','863e2b','73644e','323436','8d523e'][i]
        printcoat=tint('Drink can '+str(i),color,.28,.63)
        pos=np.array([.093+i*.043,4.794+.078*(i%2),.315+.013*i])
        ang=(1.52-.174*i,.17*i,.179*math.sin(i*4.))
        lathe(g,'Crushed can',[(-.057,.025),(-.054,.028),(-.042,.031),(-.028,.032),(.011,.03),(.049,.031),(.057,.026)],pos,ang,printcoat,.099)
        loc=pos+np.array(__import__('mathutils').Euler(ang).to_matrix()@Vector((0,0,.058)))
        lathe(g,'Can rim',[(-.002,.025),(.001,.026),(.002,.022)],loc,ang,alu)
    for j in [0,1]:
        t=np.linspace(0,math.pi*7,142)
        uv=np.stack((.396+.109*np.cos(t)+.014*np.sin(t*.57),3.704+.235*j+.088*np.sin(t),.009+t*.00084+.004*np.cos(4*t)),1)
        tube(g,'Coiled cable',uv,.0069,tint('Power cable','746f68',.6))
def lighting():
    # Align the area emitters to the 15 physical luminaires. Specular reflections and
    # fixture housings then agree across the calibrated and trajectory cameras.
    for k in range(10):
        o=obs['LED%02d'%k];o.hide_render=True;o.hide_viewport=True
    di=tint('4000K · Opal','fafaf6',.33)
    sh=di.node_tree.nodes.get('Principled BSDF')
    sh.inputs['Emission Color'].default_value=(1.,.984,.937,1.)
    sh.inputs['Emission Strength'].default_value=8.3
    group=bpy.data.collections.new('11   Fixtures · measured positions');scene.collection.children.link(group)
    def lamp(k,pos,width,height,power,clr):
        a=bpy.data.lights.new(k,'AREA')
        a.shape='RECTANGLE';a.size=width;a.size_y=height;a.energy=power;a.color=clr
        q=obs.new(k,a);group.objects.link(q);q.location=pos
        return q
    for j,o in enumerate(sorted([o for o in obs if o.name.startswith('LED_diffuser')],key=lambda o:o.name)):
        a,b=bounds(o);p=(a+b)/2;h=b-a
        apply(o,di)
        lamp('Ceiling %02d'%j,(p[0],p[1],a[2]-.014),h[0]-.015,h[1]-.015,[73.,77.,75.,74.,72.][j%5],(1.,.982,.949))
    wall=tint('Hall liner','eeebe7',.86)
    rail=tint('Hall base','423e3a',.49)
    metal=tint('Overhead frame','e7e6e2',.27,.58)
    apply(obs['West_hall_backing'],wall)
    box(group,'Clean edge',(-2.181,6.2,.077),(.024,2.52,.149),rail,.004)
    box(group,'Ceiling frame',(-1.1,6.695,2.625),(.41,1.2,.079),metal,.011)
    box(group,'Hall opal',(-1.1,6.695,2.582),(.38,1.16,.009),di,.004)
    lamp('Hall west',(-1.1,6.695,2.55),.37,1.12,123.,(.907,.944,1.))
    # Just beyond the door there is no survey. Keep that area sparse and unsigned.
    box(group,'Handrail',(-2.113,6.71,.909),(.075,3.11,.106),metal,.021)
    scene['hall_note']='Lighting and handrail beyond the doorway are approximate.'
def optics():
    gc=bpy.data.collections.new('12   Door · registered views');scene.collection.children.link(gc)
    m=np.eye(3);m[:2,:2]=fit['rotation']
    for i in (3,31,34,363,369):
        a=view[i];p=np.array(a['pose'])
        p[:3,3]=m@(p[:3,3]-np.array([0.,0.,fit['raw_floor']]))*fit['scale']+np.r_[fit['offset'],0.]
        p[:3,:3]=m@p[:3,:3]@np.diag([1.,-1.,-1.])
        name=f'Entry · C{i:03d}'
        data=bpy.data.cameras.new(name)
        data.sensor_fit='HORIZONTAL';data.sensor_width=36.;data.lens=36.*a['K'][0][0]/a['w'];data.clip_start=.025;data.clip_end=42.
        o=obs.new(name,data);gc.objects.link(o);o.matrix_world=Matrix(p.tolist())
        o['view']=i;o['source_resolution']=[a['w'],a['h']]
        o['alignment']='Pinhole / local double-door fit, height using the terrace floor marks'
        if i==3:scene.camera=o
    # A second optical path for close inspection, not used as a survey match.
    name='Entry · Detail'
    data=bpy.data.cameras.new(name);data.lens=28;data.sensor_width=36.
    c=obs.new(name,data);gc.objects.link(c)
    c.location=(1.84,6.42,1.217);c.rotation_euler=(Vector((.12,5.12,.665))-c.location).to_track_quat('-Z','Y').to_euler()
def finishing():
    # All sources are bundled for editing offline. Scripts are not embedded.
    scene.render.resolution_percentage=100
    scene.render.resolution_x=1050;scene.render.resolution_y=1400
    scene.cycles.samples=96;scene.cycles.seed=514;scene.cycles.use_denoising=True
    scene.view_settings.exposure=-1.79
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.filepath='//frames/Entry_'
    bpy.context.view_layer.update()
    bpy.ops.file.pack_all()
    missing=[i.name for i in bpy.data.images if i.source=='FILE' and not i.packed_file]
    assert not missing,missing
    body=obs['Door_leaf_001'];corner=obs['Door_A_____hinge']
    assert abs(corner.location.y-7.123)<.00001
    p=body.matrix_world.translation.copy()
    corner.rotation_euler.z=1.535;bpy.context.view_layer.update()
    m=body.matrix_world.translation.copy()
    assert math.hypot(m.x-.068-.428*math.sin(1.535),m.y-7.123+.428*math.cos(1.535))<.00001
    corner.rotation_euler.z=0.;bpy.context.view_layer.update()
    print('REGISTERED',p[:],m[:],len(obs),len(bpy.data.materials),len(bpy.data.images),flush=True)
def render(label,names,samples=12,scale=45):
    scene.cycles.samples=samples;scene.cycles.use_denoising=True;scene.render.use_persistent_data=True;scene.cycles.seed=514
    for name in names:
        sc=scene
        camera=obs['Entry · '+name];sc.camera=camera
        sc.render.resolution_x,sc.render.resolution_y=camera.get('source_resolution',(1248,900))
        sc.render.resolution_percentage=scale
        sc.render.filepath=str(B/'tmp'/(label+'_'+name+'.png'))
        bpy.ops.render.render(write_still=True)
        print('STILL',sc.render.filepath,flush=True)
if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    configure();surfaces();lighting();optics();waste();detail_grade()
    sys.path.insert(0,str(B/'src'))
    from entry_details import finish_atrium
    finish_atrium(globals())
    if 'adjust' in args:
        from entry_details import refine
        refine()
    finishing()
    if 'save' in args:
        out=B/'visual'/('LabTwin_EntranceR.blend' if 'adjust' in args else 'LabTwin_Entrance.blend')
        assert not out.exists()
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
        print('SAVED',out,out.stat().st_size)
    if 'review' in args:render('entry_refined' if 'adjust' in args else 'entry_final',['C003','Detail','C369'],56,100)
    if 'light' in args:render('entry_q'+args[0],['C003','C363'],24,63)
    if 'preview' in args:render('entry_q'+args[0],['C003','Detail','C369'],10,45)
