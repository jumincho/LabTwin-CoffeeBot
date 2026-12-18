"""Optical details for cinema and macro photography. All recorded parts remain read-only.
The added fasteners, scale divisions and textures are illustrative, with no simulation counterpart.
"""
import bpy,sys,os,json,numpy as np
from pathlib import Path
from mathutils import Vector
from blender_take import mesh,mat,make_group,make,drive
from camera_track import make_camera
def emboss(m,scale,strength,distance,coating=.18):
    n=m.node_tree.nodes;link=m.node_tree.links.new
    shader=n['Principled BSDF']
    tc=n.new('ShaderNodeTexCoord');tc.location=(-1030,-360)
    k=n.new('ShaderNodeTexNoise');k.location=(-750,-340)
    k.inputs['Scale'].default_value=scale;k.inputs['Roughness'].default_value=.65;k.inputs['Detail'].default_value=2.1
    grain=n.new('ShaderNodeBump');grain.location=(-371,-248)
    grain.inputs['Strength'].default_value=strength;grain.inputs['Distance'].default_value=distance
    link(tc.outputs['Object'],k.inputs['Vector']);link(k.outputs['Fac'],grain.inputs['Height'])
    link(grain.outputs['Normal'],shader.inputs['Normal'])
    shader.inputs['Coat Weight'].default_value=coating
    shader.inputs['Coat Roughness'].default_value=.249
    return m
def instrument(sc,nodes):
    # The decorative outlines stand less than 0.45 mm proud of non-contact faces.
    # Existing tactile surfaces of the tips and opposing pads are kept clear.
    g=make_group('10   Finish   /   optical details only')
    sc['ornament']='Surface finish, scale and fasteners are illustrative. Simulation uses the unmodified two-jaw model.'
    dark=mat('Rail · insert',(.013,.021,.024),.28,.36)
    bright=mat('Rail · glint',(.385,.435,.465),.259,.846)
    cut=mat('Rail · recess',(.004,.006,.008),.335,.192)
    pale=mat('Dial ink',(.717,.765,.743),.335,.273)
    brass=mat('Rail · contact',(.65,.322,.118),.344,.766)
    aqua=mat('Rail · oxide',(.007,.264,.247),.286,.391)
    on=mat('Operating · accent',(.006,.473,.382),.192,.141)
    lamp=on.node_tree.nodes['Principled BSDF']
    lamp.inputs['Emission Color'].default_value=(.067,.873,.692,1.)
    lamp.inputs['Emission Strength'].default_value=1.41
    for name in ['Passivated alloy','Ceramic clear · shell','Instrument graphite','Hopper | Tab','Hopper | Paint']:
        m=bpy.data.materials.get(name)
        if m:emboss(m,1300.,.093,.000148,.19)
    steel=emboss(mat('Gripper · machined nickel',(.378,.39,.4),.323,.77),1980.,.14,.000112,.21)
    cover=emboss(mat('Gripper · cap',(.813,.81,.764),.303,.226),1580.,.094,.00021,.28)
    shell=emboss(mat('Gripper · insulation',(.022,.029,.041),.383,.137),1840.,.195,.00016,.06)
    pads=emboss(mat('Gripper · friction strips',(.012,.014,.016),.62,.01),1760.,.27,.00014,.02)
    swatches={32:shell,33:cover,34:steel,35:aqua,39:steel,40:pads,41:aqua,43:steel,44:pads,45:aqua}
    for i in (33,37,38):
        for part in nodes[i].children:
            if part.type!='MESH' or not part.name.startswith('Shell'):continue
            j=int(part.name.split('.')[-1])
            if j in swatches:
                part.data.materials[0]=swatches[j]
                for b in part.modifiers:
                    if b.type=='BEVEL':
                        b.width=.00088 if j in (32,33) else .00033
                        b.segments=4
    def planar(o,name,points,color,axis='+Z'):
        q=np.array(points,dtype=float)*.001
        if axis.endswith('Y'):q=q[:,[0,2,1]]
        a=mesh(g,name,q,[tuple(range(len(q)))],color,o)
        if axis in ['+Y','-Z']:a.data.flip_normals()
        return a
    def patch(o,x,y,z,s,t,color=dark,axis='+Z'):
        return planar(o,'Machined detail',[(x-s/2,y-t/2,z),(x+s/2,y-t/2,z),(x+s/2,y+t/2,z),(x-s/2,y+t/2,z)],color,axis)
    def bolt(o,x,y,z,rad=2.1,axis='+Z'):
        sign=1. if axis[0]=='+' else -1.
        for r,d,m,k in [(1.,0.,cut,24),(.908,.041,bright,24),(.762,.067,steel,24),(.443,.082,cut,6)]:
            q=2.*np.pi*np.arange(k)/k+.17*(x+y)
            planar(o,'Hex recess',np.c_[x+rad*r*np.cos(q),y+rad*r*np.sin(q),q*0+z+d*sign],m,axis)
    top=nodes[33]
    for s in [-1,1]:
        for x in [10.,36.]:bolt(top,x,s*50.,26.12,2.8)
        for k in range(5):
            patch(top,11.+4.*k,35.*s,26.085,1.52,10.-.62*k,dark)
            patch(top,11.+4.*k,35.*s,26.155,.71,9.-.62*k,cut)
        patch(top,38.,24.*s,26.18,.65,42.,steel)
        for k in range(1,21):
            patch(top,36.2-(.5 if k%5==0 else 0.),2.*s*k,26.17,2.5 if k%5==0 else 1.55,.34,dark)
        axis='+Y' if s>0 else '-Y'
        for x in [11.,42.]:
            for z in [-15.,11.]:bolt(top,x,z,55.59*s,2.36,axis)
        patch(top,27.,-2.,55.59*s,24.,4.,dark,axis)
        patch(top,27.,-2.,55.69*s,22.,1.22,aqua,axis)
        for k in [0,1,2]:
            patch(top,20.+k*5.,-2.,55.74*s,2.,1.25,on if k==0 else brass,axis)
    patch(top,22.,0.,27.1,12.8,2.6,dark)
    patch(top,20.,0.,27.18,5.6,.91,on)
    for i,sgn in [(37,-1),(38,1)]:
        o=nodes[i]
        axis='+Y' if sgn>0 else '-Y'
        for x in [-51.,-40.,-26.,18.]:
            for z in [-12.,12.]:bolt(o,x,z,sgn*11.59,2.,axis)
        for x in [-26.5,12.5]:bolt(o,x,0.,sgn*12.56,1.62,axis)
        for j in range(6):
            patch(o,-16.+3.2*j,0.,sgn*12.61,.76,6.2,pale,axis)
        patch(o,-17.,sgn*7.,19.129,49.,1.41,dark)
        patch(o,-17.,sgn*7.,19.157,48.1,.46,bright)
    # Grip pattern on the non-contact top of the slider.
    tab=bpy.data.objects['Hopper | Tab']
    for x in [-34.,34.]:bolt(tab,x,0.,19.06,1.85)
    for x in np.arange(-18,18.25,4.):patch(tab,float(x),0,19.07,.57,7.32,dark)
    obj=bpy.data.objects['Hopper | Cover']
    for x in [-61.,61.]:
        for y in [-60,60]:bolt(obj,x,y,4.55)
    for j in range(9):
        patch(obj,0,24.+4.64*j,4.59,79.-j,1.26,cut)
        patch(obj,0,24.6+4.64*j,4.68,79.-j,.27,brass if j==0 else steel)
    return g
def merge_finish(g):
    # Combine decorative surfaces without merging distinct articulated links.
    parents={}
    for child in list(g.objects):
        parents.setdefault(child.parent,[]).append(child)
    for p,obs in parents.items():
        points=[];faces=[];mats=[];select=[]
        for ob in obs:
            m=ob.active_material
            if m not in mats:mats.append(m)
            i=mats.index(m);a=len(points)
            assert len(ob.data.polygons)==1
            points.extend(tuple(v.co) for v in ob.data.vertices)
            faces.append([int(v)+a for v in ob.data.polygons[0].vertices])
            select.append(i)
        fused=mesh(g,'Surface details · '+p.name,np.array(points),faces,mats[0],p)
        for m in mats[1:]:fused.data.materials.append(m)
        for face,j in zip(fused.data.polygons,select):face.material_index=j
        for ob in obs:bpy.data.objects.remove(ob,do_unlink=True)
def coating(nodes):
    # The measured rounded-rectangle envelope and mouth radii remain unchanged.
    sleeve={}
    glaze=emboss(mat('Glaze · porcelain',(.824,.756,.65),.231,.023),3030.,.067,.000072,.34)
    for k in range(3):
        for ob in nodes[40+k].children:
            if ob.name.startswith('Shell'):
                part=(int(ob.name.split('.')[-1])-47)%7
                if part in (0,1,2):
                    for poly in ob.data.polygons:poly.use_smooth=True
                if part==0:ob.data.materials[0]=glaze
                if part==1:
                    m=ob.data.materials[0].copy()
                    ob.data.materials[0]=m
                    m.name='Fibre · sleeve %d'%k
                    p=m.node_tree.nodes['Principled BSDF']
                    p.inputs['Metallic'].default_value=.01;p.inputs['Roughness'].default_value=.66
                    p.inputs['Sheen Weight'].default_value=.146
                    emboss(m,2560.,.63,.00028,.043)
                if part==2:ob.data.materials[0]=glaze
            if ob.name.startswith('Enamel'):
                ob.data.materials[0]=glaze
                for poly in list(ob.data.polygons)[80:160]:poly.use_smooth=True
    # A curved jet cross-section based on decreasing radius below the source.
    # The on/off samples, height and outlet positions are those of the measured machine.
    for ob in list(bpy.data.objects):
        if not ob.name.startswith('Stream') or ob.type!='MESH' or not ob.active_material:continue
        m=ob.active_material
        if m.name not in ('Rinse stream','Pour'):continue
        n=32;k=22
        js=np.arange(n)*np.pi*2./n
        pts=[];faces=[]
        for i in range(k+1):
            u=i/k
            rad=.00169*(1.+1.8*u)**(-.25)
            rr=rad*(1.+.025*np.cos(5.*js-u*12.)+.018*np.cos(3.*js+u*18.))
            for s in range(n):
                pts.append([rr[s]*np.cos(js[s]),rr[s]*np.sin(js[s]),.5-u])
                if i<k:
                    a=i*n+s;b=i*n+(s+1)%n
                    faces.append((a,a+n,b+n,b))
        data=bpy.data.meshes.new('Outlet stream')
        data.from_pydata(pts,[],faces);data.materials.append(m);data.update()
        for f in data.polygons:f.use_smooth=True
        ob.data=data
def optics(sc):
    # Fixed focus distances, common to every policy. No tracking or dynamic exposure.
    group=make_group('11   Inspection lenses')
    for name,p,t,lens,fnum in [
        ('Travel',(5.284,10.986,1.237),(5.001,11.086,1.127),51.,15.),
        ('Pinch',(5.254,10.877,.906),(5.001,11.046,.853),52.,17.),
        ('Index',(5.313,10.844,1.031),(5.006,11.003,1.017),58.,17.),
        ('Spout',(4.835,10.849,.904),(5.001,11.052,.873),61.,22.),
        ('Rest',(5.418,10.824,1.201),(5.012,10.961,.859),54.,12.)]:
        obj=make_camera(group,name,p,t,lens)
        d=obj.data.dof;d.use_dof=True;d.focus_distance=(Vector(t)-Vector(p)).length
        d.aperture_fstop=fnum;d.aperture_blades=8
    for name,t,f in [
        ('Lifted',(4.994,10.95,.858),16.),('Overview',(4.889,10.788,1.008),4.2),('Power',(5.049,11.011,.992),16.),
        ('Choices',(4.985,11.012,1.024),16.),('Rinse cup',(5.001,11.015,.879),7.7),
        ('Clear',(4.961,10.988,.867),9.5),('Hopper',(5.001,11.083,1.133),10.),
        ('Rinse',(5.001,11.045,.879),11.),('Grasp',(5.001,11.047,.855),12.),
        ('Pour',(5.001,11.054,.877),16.),('Under spout',(5.001,11.032,.866),10.),
        ('Move fresh',(5.035,10.957,.851),7.7),('Retire water',(4.935,10.991,.873),8.),
        ('Turn',(4.872,10.382,.912),3.8)]:
        o=bpy.data.objects.get('Take · '+name)
        if not o:continue
        d=o.data.dof;d.use_dof=True
        d.focus_distance=(Vector(t)-o.location).length
        d.aperture_fstop=f;d.aperture_blades=9
def finish(sc,nodes):
    merge_finish(instrument(sc,nodes))
    coating(nodes)
    optics(sc)
    print('POSE_CHECK Finish',len(nodes),flush=True)
