"""Paper-cup variant. Bind the new shells and hopper to the recorded poses."""
import math,bpy,os,json,numpy as np
from mathutils import Vector
from blender_take import mat,mesh,make,make_group,drive
from camera_track import make_camera
from instrument_finish import emboss
def lathe(g,key,rings,m,p,steps=112):
    a=np.arange(steps)*(math.tau/steps);co=np.cos(a);si=np.sin(a)
    v=np.vstack([np.c_[co*r,si*r,a*0+z]*.001 for z,r in rings])
    f=[(j*steps+i,j*steps+(i+1)%steps,(j+1)*steps+(i+1)%steps,(j+1)*steps+i)for j in range(len(rings)-1)for i in range(steps)]
    o=mesh(g,key,v,f,m,p,True)
    return o
def vessel(g,p,i,d):
    for o in list(p.children):
        if o.name.startswith(('Shell','Enamel')):o.hide_render=True;o.hide_set(True);o.hide_viewport=True
        if o.name in ('Espresso','Water'):
            h=d['rinse' if i else 'fluid'][:,4]
            r=(.0245+(.03225-.0245)*h/.073)/.02345
            drive(o,'scale',np.c_[r,r,np.ones(len(r))])
    paper=mat('Fibre · natural white',(.911,.868,.765),.71,0)
    sleeve=mat('Corrugated paper',(.55,.329,.157),.69,0)
    edge=mat('Warm white curl',(.971,.944,.878),.61,0)
    deep=mat('Pressed seam',(.31,.165,.060),.8,0)
    ink=mat('Plant ink',(.008,.114,.101),.79,.0)
    if i==0:
        emboss(paper,4162,.53,.00009,.043);emboss(edge,3858,.41,.000078,.026)
        emboss(sleeve,3825,.81,.00025,.021);emboss(ink,4869,.14,.000082,.05)
    lathe(g,'Thin tapered paper', [(-39,.001),(-39,24.58),(-40.82,24.58),(-41,25.12),(-40.93,25.55),(-39,25.66),(37.5,33.07),(39,33.04),(39,32.25),(-34,24.5),(-34,.001)],paper,p)
    lathe(g,'Paper crimp',[(-39,25.66),(-38.3,25.82),(-37.4,25.81)],edge,p)
    lathe(g,'Rolled rim',[(39+1.66*math.sin(z),33.06+1.66*math.cos(z))for z in np.linspace(0,math.tau,25)],edge,p)
    lathe(g,'Kraft wrap',[(-22,27.4),(-22,30.8),(-21.7,31),(-21.3,31),(20.1,31.22),(21,31.25),(21.22,30.9),(21.25,30.7)],sleeve,p)
    # Subtle ribs, two printed edges, a stylized coffee seed on each side.
    for j,h in enumerate((-21.4,-20,19.65,20.65)):
        r=31.03+(h+22)*.0058
        lathe(g,'Wrap edge',[(h-.16,r),(h+.16,r)],deep,p,68)
    for h in (-16.,15.):
        r=31.08+(h+22)*.0058
        lathe(g,'Printed rule',[(h-.36,r),(h+.36,r)],ink,p,96)
    for a in (0.,math.pi,math.pi/2,-math.pi/2):
        def curved(coords):
            x,y=coords.T
            t=x*.81+y*.586
            z=-x*.586+y*.81
            r=31.19+(z+22)*.0058
            u=t/r+a
            return np.c_[np.cos(u)*r,np.sin(u)*r,z]*.001
        th=np.linspace(0.,2*math.pi,73)
        for sign in [-1,1]:
            v=[];f=[]
            for j in range(25):
                x=j/24.*2-1
                y=np.sin(x*3)*1.5
                v.extend([(8*x,y+sign*.38),(8*x,y*.26+sign*4.83*math.sqrt(max(0.,1-x*x)))])
                if j:f.append((2*j-2,2*j-1,2*j+1,2*j))
            mesh(g,'Roaster mark',curved(np.array(v)),f,ink,p,True)
        v=curved(np.vstack((np.c_[np.cos(th)*11.35,np.sin(th)*11.35],np.c_[np.cos(th)*10.92,np.sin(th)*10.92])))
        mesh(g,'Roaster ring',v,[(j,j+1,j+74,j+73)for j in range(72)],ink,p,True)
    p['shell']='Paper, 14 g dry, 82 mm tall, rolled top with integral double-wall band'
def box(g,title,c,size,m,p=None,r=.00025):
    corners=np.array([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)])
    f=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(2,3,7,6),(1,2,6,5),(3,0,4,7)]
    o=mesh(g,title,corners*(.5*np.array(size)),f,m,p);o.location=c
    if r>0:
        mod=o.modifiers.new('Soft edge','BEVEL');mod.width=r;mod.segments=3;mod.harden_normals=True
    return o
def reservoir(g,d):
    dark=mat('Anodised well',(.023,.029,.035),.29,.35)
    edge=mat('Hopper edge',(.142,.165,.19),.26,.73)
    steel=mat('Iron feed screw',(.054,.071,.075),.32,.85)
    # Cut the visible opening in the fascia, leaving all recorded rig links in place.
    tool=box(g,'Hopper bore',(5.001,11.107,1.103),(.115,.093,.043),dark,r=0.)
    tool.hide_render=True;tool.display_type='WIRE';tool.hide_set(True)
    for name in ['Top_ledge','Top_grille','Front_cowling','Brew_group']:
        ob=bpy.data.objects.get(name)
        if ob is None or ob.type!='MESH':continue
        b=ob.modifiers.new('Hopper recess','BOOLEAN');b.object=tool;b.operation='DIFFERENCE';b.solver='EXACT'
    for k in range(3,11):
        ob=bpy.data.objects.get('Grille_rim_%03d'%k)
        if ob is not None:ob.hide_render=True;ob.hide_set(True)
    box(g,'Feed floor',(5.001,11.107,1.0824),(.113,.091,.0012),dark)
    for sign in (-1,1):
        box(g,'Well wall',(5.001+sign*.0588,11.107,1.099),(.0056,.1,.036),dark)
        box(g,'Well wall',(5.001,11.107+sign*.0478,1.099),(.114,.0056,.036),dark)
        box(g,'Lip',(5.001+sign*.059,11.107,1.117),(.0055,.101,.001),edge)
        box(g,'Lip',(5.001,11.107+sign*.0478,1.117),(.113,.0055,.001),edge)
    # One visible grain layer. Fill elevation uses the simulated volume sensor's units.
    mass=float(d['bean_truth']);floor=1.083;z=floor+mass/3528.
    rng=np.random.default_rng(931)
    mats=[mat('Espresso roast '+str(i),c,.384,0.) for i,c in enumerate([(.08,.022,.008),(.136,.046,.014),(.111,.035,.009),(.059,.017,.005),(.185,.069,.024)])]
    for m in mats:emboss(m,4700,.56,.00018,.19)
    coffee=make(g,'Beans at inspection')
    wet=box(g,'Bed',(5.001,11.107,z-.00345),(.112,.090,.004),mats[1],coffee)
    if mass<4:wet.hide_render=True
    # Per-grain longitudinal cleft and random orientations in a single batched mesh.
    verts=[];faces=[];tint=[]
    for u in range(11):
        for v in range(12):
            if mass<9 and rng.random()>mass/10.:continue
            center=np.array([4.9502+u*.01012,11.066+v*.0074,z-.0023])+rng.normal(0,.00042,3)
            rad=np.array([.00495,.00346,.00244])*rng.uniform(.9,1.08)
            angle=rng.uniform(-.56,.56);co,si=np.cos(angle),np.sin(angle)
            n=18;ofs=len(verts);color=int(rng.integers(len(mats)))
            for k in range(12):
                a=-1.563+k*(3.126/11)
                for h in range(n):
                    b=h*math.tau/n
                    x,y,w=np.array([np.sin(a),np.cos(a)*np.cos(b),np.cos(a)*np.sin(b)])*rad
                    w-=.00098*np.exp(-((y+.00034*np.sin(a*3))/.00056)**2)*(w>0)
                    verts.append(center+[x*co-y*si,x*si+y*co,w])
                    if k:
                        i=ofs+k*n+h;j=ofs+k*n+(h+1)%n
                        faces.append((i-n,j-n,j,i));tint.append(color)
    if verts:
        bean=mesh(g,'Whole beans',np.array(verts),faces,mats[0],coffee,True)
        for m in mats[1:]:bean.data.materials.append(m)
        bean.data.polygons.foreach_set('material_index',np.array(tint,dtype=np.int32))
    dose=np.clip(d['status'][:,2]/float(d['fill']),0,1)*float(d['bean_accept'])*18.
    drive(coffee,'location',np.c_[dose*0,dose*0,-dose/3528.])
    coffee['initial_g']=mass
def install(sc,nodes,d):
    g=make_group('13   Stock and paper   /   recorded geometry')
    for i,p in enumerate(nodes[40:]):vessel(g,p,i,d)
    reservoir(g,d)
    # Depth sensor optical centre and axes from paper_sensor.py. Indicator LED is driven by scan data.
    finger=bpy.data.objects['G1 | right_inner_link']
    metal=mat('Sensor titanium',(.123,.14,.158),.286,.68)
    optical=mat('IR glass',(.005,.019,.035),.137,.36)
    box(g,'Range mount',(-.009,.005,.026),(.015,.009,.014),metal,finger)
    box(g,'Depth housing',(-.009,.010,.034),(.015,.018,.007),metal,finger,.00086)
    o=make(g,'ToF array',None,finger);o.location=(-.008,.014,.032)
    o.rotation_euler=Vector((.48,.143,-1)).to_track_quat('-Z','Y').to_euler()
    box(g,'Range filter',(0.,0.,-.001),(.009,.007,.00185),optical,o)
    for i,x in enumerate((-.0022,.0022)):
        eye=lathe(g,'IR emitter', [(-2.2,.15),(-2.1,1.19),(-1.85,1.32)],metal,o,32);eye.location.x=x
    light=mat('Sensor status',(.028,.863,.602),.36,0.)
    light.node_tree.nodes['Principled BSDF'].inputs['Emission Color'].default_value=(.03,.95,.42,1.)
    light.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value=2.7
    b=box(g,'Range valid',(-.009,.015,.03756),(.008,.002,.0007),light,finger)
    t=d['bean_scan'];state=np.ones(len(d['body']),bool)
    state[974:1074]=t[:,1]<0
    for k in ['hide_render','hide_viewport']:drive(b,k,state,True)
    # The aperture is inspected obliquely. Include two extra editable cameras.
    cam=bpy.data.objects['Take · Hopper']
    cam.location=(5.133,10.924,1.402)
    cam.rotation_euler=(Vector((5.002,11.084,1.131))-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.lens=51;cam.data.dof.use_dof=False
    for n,p,tgt,focal in [('Inspection',(5.081,11.058,1.392),(5.008,11.094,1.123),54),
                          ('Inspection left',(4.857,11.122,1.345),(5.001,11.092,1.131),48),
                          ('Paper',(4.774,10.682,1.015),(4.936,10.965,.836),56)]:
        make_camera(g,n,p,tgt,focal)
    print('POSE_CHECK Paper',d['bean_truth'],d['bean_estimate'],d['bean_accept'],flush=True)
