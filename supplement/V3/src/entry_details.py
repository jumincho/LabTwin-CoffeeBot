"""Second material pass and measured mechanical details of the entry door.
Components are rigid children of the corresponding leaf. Only the lab-facing side has image references.
"""
import bpy, math, numpy as np
from mathutils import Vector
def finish_atrium(ctx):
    for n in ['B','obs','scene','tube','lathe','box','apply','tint','bounds','view','fit']:
        globals()[n]=ctx[n]
    g=bpy.data.collections.new('13   Entry · door hardware')
    scene.collection.children.link(g)
    worn=tint('Oiled alloy','634627',.365,.82)
    bronze=tint('Catch bolts','ad8a46',.29,.83)
    steel=tint('Brushed steel','c4c2bc',.228,.891)
    grey=tint('Aluminium edging','aaa8a1',.331,.74)
    cover=tint('Duct white','f6f6ec',.356)
    bakelite=tint('Old switches','c0af88',.33,.116)
    dark=tint('Frame powder coat','443c36',.371,.531)
    black=tint('Edge gasket','232122',.39)
    brown=tint('Worn finish','65513f',.49,.295)
    knob=tint('Polished stainless','b1b0aa',.167,.882)
    cap=tint('Pale enamel','cdc8bc',.325,.158)
    def cut(name,pos,siz,mat,r=.00095,parent=None):
        o=box(g,name,pos,siz,mat,r)
        if parent:o.parent=parent
        return o
    def cyl(name,base,end,r,mat,par=None):
        v=Vector(end)-Vector(base)
        q=lathe(g,name,[(-v.length/2,r*.927),(-v.length/2+.00038,r),(v.length/2-.00038,r),(v.length/2,r*.927)],(Vector(base)+Vector(end))/2,v.to_track_quat('Z','X').to_euler(),mat)
        if par:q.parent=par
        return q
    def screw(x,y,z,r,par):
        cyl('Fastener',(x,y,z),(x+.00171,y,z),r,steel,par)
        for k in (-.74,.83):
            q=cut('Pozidriv',(x+.00175,y,z),(.00021,1.48*r,.19*r),dark,.000075,par)
            q.rotation_euler.x=k
    a=obs['Door_Fixed_____west']
    b=obs['Door_A_____hinge']
    for n in ['Door_post','Door_post_001','Transom','Transom_centre','Transom_001']:apply(obs[n],dark)
    for n in ['Handle','Rosette','Lock_stem']:
        for o in [o for o in obs if o.name.startswith(n)]:apply(o,knob)
    for n in ['Kick_bar','Closer']:apply(obs[n],grey)
    # The closer arm is idealized as two pins and a rigid link. No
    # virtual position or force is applied to the simulated door.
    cut('Cylinder end',(.047,-.054,1.974),(.056,.031,.077),black,.004,b)
    cut('End plug',(.073,-.054,1.975),(.014,.019,.052),steel,.004,b)
    cyl('Closing joint',(.058,-.216,1.902),(.058,-.216,2.027),.0195,grey,b)
    cyl('Pinion cap',(.058,-.216,1.899),(.058,-.216,1.942),.0138,steel,b)
    cyl('Closing linkage',(.058,-.216,2.018),(.162,-.368,2.019),.0095,dark,b)
    cyl('Articulation',(.162,-.368,1.999),(.162,-.368,2.046),.013,steel,b)
    cyl('Spinner',(.162,-.368,2.039),(.047,-.433,2.018),.0085,dark,b)
    cut('Stop foot',(.036,-.433,2.019),(.03,.067,.019),steel,.002,b)
    for oy in (-.30,-.102):screw(.094,oy,1.973,.0043,b)
    # Fixed vertical bolt, strike and two extra lock plates.
    cut('Shoot bolt base',(.026,.817,1.976),(.012,.042,.105),worn,.002,a)
    for z in [1.933,1.989,2.011]:
        cut('Guide',(.048,.817,z),(.038,.045,.017),bronze,.002,a)
        screw(.067,.817,z,.003,a)
    cyl('Bolt',(.05,.817,1.895),(.05,.817,2.037),.008,bronze,a)
    cyl('Latch handle',(.05,.817,1.902),(.077,.817,1.906),.008,bronze,a)
    cut('Bottom flush bolt',(.025,.843,.075),(.012,.021,.139),dark,.001,a)
    for z in (.033,.131):screw(.031,.843,z,.003,a)
    cut('Lock front panel',(.070,-.763,1.128),(.012,.047,.06),cap,.003,b)
    cyl('Cylinder',(.077,-.762,1.128),(.081,-.762,1.128),.011,knob,b)
    cut('Slot',(.082,-.762,1.128),(.005,.002,.012),black,.0003,b)
    cut('Latch box',(.052,.844,1.129),(.056,.016,.099),dark,.002,a)
    for y in (-.84,-.746):
        for z in (1.097,1.159):screw(.068,y,z,.0025,b)
    cut('Lower trim',(.141,6.27,2.063),(.017,1.779,.016),steel,.00095)
    for y in (5.403,6.267,7.123):
        cut('Glass trim',(.092,y,2.244),(.014,.019,.35),dark)
    for y in (5.386,7.14):
        cut('Disclosure strip',(.121,y,1.201),(.014,.017,2.397),steel,.002)
    cut('Magnetic catch',(.097,6.186,2.045),(.041,.142,.029),dark,.002)
    for y in (6.133,6.24):screw(.118,y,2.044,.004,None)
    cut('Wall seal',(.017,7.192,1.787),(.034,.043,1.468),cover,.004)
    for y in (5.141,5.170):
        cut('Cable raceway',(.015,y,1.994),(.023,.011,1.344),cover,.004)
    cut('Switch plate',(.025,5.061,1.286),(.032,.048,.117),bakelite,.003)
    for z in (1.251,1.285,1.318):
        cut('Rocker',(.044,5.061,z),(.008,.037,.029),cap,.002)
    for k in range(4):
        cut('Thermostat button',(.0435,5.122+k*.023,1.244),(.007,.017,.011),grey,.001)
    cut('Sensor clamp',(.036,5.157,2.062),(.014,.072,.012),dark,.0007)
    # Add numbers to the readout without embedding fonts or scripts.
    for x,y in [(5.145,[1,1,0,1,1,0,1]),(5.167,[1,1,1,1,0,0,1])]:
        for j,on in enumerate(y):
            if on:
                p=[(0,1),(.5,.5),(.5,-.5),(0,-1),(-.5,-.5),(-.5,.5),(0,0)][j]
                m=j in [0,3,6]
                cut('LCD',(.0525,x+p[0]*.012,1.294+p[1]*.012),(.0009,.009 if m else .0014,.0014 if m else .009),cap,.00019)
    for n in ['Transom_glass','Transom_glass_001']:
        bs=obs[n].active_material.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Coat Roughness'].default_value=.067
        bs.inputs['Specular IOR Level'].default_value=.66
        bs.inputs['Emission Color'].default_value=(.811,.803,.711,1.)
        bs.inputs['Emission Strength'].default_value=.241
    # Ceiling seams are thin dark gaps on the underside of the panel. No
    # displacement is introduced into solid contact geometry.
    rng=np.random.default_rng(7301)
    line=tint('Deep mineral seams','746f6b',.97)
    for x in np.arange(.3,4.201,.6):
        cut('Tee rail',(x,5.79,2.67983),(.0024,11.541,.00029),line,0.)
    for j,x in enumerate(np.arange(.30,4.0,.60)):
        for i in range(14):
            y=1.2*i+.146+(j%2)*.6
            if y<11.53:cut('Panel join',(x+.3,y,2.67981),(.60,.00236,.00037),line,0.)
    # Small marks with world-space coordinates. They move with the door leaf.
    scuff=tint('Scuffs · painted steel','706d68',.68)
    for par,dy in [(a,1.),(b,-1.)]:
        for i in range(42):
            y=dy*rng.uniform(.018,.836);z=rng.uniform(.012,.82) if i>23 else rng.gamma(1.47,.043)
            r=rng.uniform(.0003,.0019)
            q=tube(g,'Mark',[(.02153,y,z),(.02153,y+.73*r,z+1.05*r),(.02152,y+1.31*r,z+3.94*r)],r,scuff)
            q.parent=par
    # Calendar and small printed reference sheet on the pier. The source is
    # the original camera, with UV corners set on two planar quads.
    mat=tint('Pier · photo details','efefeb',.74)
    tex=mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.location=(-343,405)
    tex.image=bpy.data.images.load(str(B/'records/field/native/images'/view[3]['source']),check_existing=True)
    sh=mat.node_tree.nodes.get('Principled BSDF')
    mat.node_tree.links.new(tex.outputs[0],sh.inputs['Base Color'])
    for j,(name,u,v,w,h,points) in enumerate([
      ('Calendar',3.891,1.452,.224,.367,[(334,514),(354,510),(360,590),(335,588)]),
      ('A5 reference',3.622,1.503,.185,.17,[(303,527),(329,524),(330,559),(303,557)])]):
        vertices=[(.199,u-w/2,v+h/2),(.199,u+w/2,v+h/2),(.206,u+w/2,v-h/2),(.206,u-w/2,v-h/2)]
        mesh=bpy.data.meshes.new(name);mesh.from_pydata(vertices,[],[(0,3,2,1)])
        mesh.materials.append(mat)
        uv=mesh.uv_layers.new(name='Still 03')
        for j,loop in enumerate(mesh.loops):
            px,py=points[loop.vertex_index];uv.data[j].uv=(px/1050.,1.-py/1400.)
        mesh.update();g.objects.link(obs.new(name,mesh))
    scene['entry_details']='Fixed side lock, reduced closer, thermostat, real pier image patches. Hallway elements and surface wear are modeled approximations.'

    # A pedestal in the measured desk envelope, a document tray and the rear-wall conduit.
    # Keep the modified desk and side chair's collision coordinates fixed for the trial.
    drawer=tint('Pedestal · pale beech','cfa778',.496)
    seals=tint('Pedestal inlay','7e7565',.41)
    white=tint('Cabinet enamel','deddd3',.35)
    cut('D07 pedestal',(2.462,3.68,.317),(.393,.482,.524),white,.014)
    for x in (2.314,2.602):
        for y in (3.513,3.849):
            cyl('Castor',(x-.028,y,.039),(x+.028,y,.039),.039,black)
    for k,(z,h) in enumerate([(.516,.104),(.263,.382)]):
        cut('Cabinet groove',(2.461,3.919,z),(.382,.012,h+.005),seals,.003)
        cut('Pull front',(2.461,3.931,z),(.371,.021,h),white if k==0 else drawer,.004)
    cut('Magazine slot',(2.461,3.871,.58),(.166,.045,.006),black)
    cyl('Ward',(2.329,3.937,.411),(2.329,3.96,.411),.014,steel)
    cyl('Cabinet key',(2.329,3.962,.41),(2.31,3.962,.378),.005,worn)
    q=[(2.307+.013*np.sin(i),3.963,.362+.016*np.cos(i)) for i in np.linspace(0.,2*math.pi,28)]
    tube(g,'Key ring',q,.00128,steel,True)
    cut('Cabinet fob',(2.298,3.967,.32),(.014,.006,.066),black).rotation_euler.y=.238
    # Perforated paper tray, cover, paper and a coiled power cable.
    indigo=tint('Bindings','364b7d',.456)
    sheet=tint('Used paper','eeeade',.597)
    for i in range(10):
        cut('Card divider',(2.39,3.381,.763+i*.011),(.257,.162,.011),sheet if i%4 else indigo,.0019).rotation_euler.z=-.074+.042*rng.standard_normal()
    cut('Magazine file',(2.228,3.373,.85),(.062,.23,.219),white,.009)
    for i in range(8):
        cut('Binder grooves',(2.228,3.490,.772+i*.017),(.044,.0013,.006),seals,.00024)
    # Behind the roller panel, stationary objects. No scripted human moves here.
    cut('Cable trunking',(.008,2.515,1.584),(.015,.019,2.184),white,.002)
    cut('Cable clamp',(.017,2.515,1.643),(.015,.044,.009),grey,.0006)
    for j in range(2):
        tube(g,'Rear cable',[(.217+t*.894,.178+.079*math.sin(8*t+j),.009) for t in np.linspace(0,1,54)],.005,cover)
    for j in range(3):
        r=.077+j*.012
        tube(g,'Ring',[(.282+r*math.cos(t),3.691+r*math.sin(t),.009+.00105*t) for t in np.linspace(0,4*math.pi,101)],.0056,white)
    # Linen-coated carton and loose sheets in the lower shelves. Limiting these to the original bounds
    # avoids a second, visibly inconsistent outline in the entry transfer trial.
    boxmat=tint('Lilac packaging','a089ba',.56)
    cut('Paper refill',(.273,3.219,.119),(.262,.165,.109),boxmat,.009)
    for j in range(22):
        cut('Stationery',(.274,3.219,.172+j*.0039),(.265,.174,.004),white if j%18 else indigo,.001).rotation_euler.z=.021*math.sin(j)
    for j in range(2):
        cut('Side grille',(.452,2.79+j*.156,.283),(.007,.154,.420),cap,.002)
    for j in range(31):
        cut('Slat',(.458,2.862,.087+j*.01276),(.005,.296,.0035),white,.0012)
    for j in range(4):
        cut('Archive volume',(.206,2.804+j*.035,.731),(.218,.035,.364),indigo if j%2 else white,.0016)
    tube(g,'Loose loop',[(.452,2.529,.583),(.474,2.601,.565),(.498,2.637,.345),(.489,2.62,.125),(.479,2.568,.056),(.496,2.466,.042),(.480,2.417,.117),(.456,2.489,.203),(.434,2.605,.304)],.005,black)
    # The umbrella on the back wall is visible beyond the fixed leaf of the small door.
    navy=tint('Umbrella fabric','181e32',.729)
    pos=(.219,.311)
    profile=[(-.351,.009),(-.266,.016),(-.123,.03),(.065,.037),(.17,.039),(.19,.035),(.231,.089),(.28,.056),(.348,.023)]
    lathe(g,'Furled umbrella',profile,(*pos,.39),(0.,0.,.11),navy,.296)
    cyl('Wooden shaft',(*pos,.005),(*pos,.843),.010,worn)
    arc=np.linspace(0,1.21*math.pi,24)
    tube(g,'Rattan hook',[(pos[0]+.057*(1.-math.cos(t)),pos[1],.843+.057*math.sin(t)) for t in arc],.012,brown)
    # Reinstate the hall-side appearance of the service door with removable trim.
    cut('Service door cap',(.089,.882,2.033),(.064,.812,.071),dark,.002)
    for y in (.524,1.244):cut('Service stile',(.089,y,2.243),(.047,.048,.422),dark,.002)
    cut('Service glazing',(.087,.886,2.269),(.034,.687,.388),obs['Transom_glass'].active_material,.003)
    for y in (.345,1.073):
        cut('Raised frame',(.058,y,2.56),(.024,.024,.144),grey,.004)
    # Use a matte red finish on the casing as seen under the desk.
    red=tint('Deep red powder coat','8b1924',.317,.234)
    apply(obs['Extinguisher_____Finish_c31b29'],red)

def refine():
    g=bpy.data.collections.new('14   Optical survey · finish')
    scene.collection.children.link(g)
    for n in list(obs):
        if n.name.startswith(('Service stile','Service glazing','Service door cap','Raised frame')):
            n.hide_render=True;n.hide_viewport=True
    # Align the secondary doorway with the existing jamb. Original upper trim penetrated past its south end.
    steel=tint('Deep bronze channel','675c50',.324,.532)
    black=tint('Rack enamel','242021',.367,.527)
    glass=obs['Transom_glass'].active_material
    apply(obs['Glazed_lintel'],glass)
    for tag in ['Transom_glass','Transom_glass_001']:
        sh=obs[tag].active_material.node_tree.nodes.get('Principled BSDF')
        sh.inputs['Roughness'].default_value=.038
        sh.inputs['Coat Weight'].default_value=.205
        sh.inputs['Coat Roughness'].default_value=.023
        sh.inputs['Emission Strength'].default_value=.349
        sh.inputs['Metallic'].default_value=.275
    for y in (.713,1.585):
        box(g,'Brass stile',(.079,y,2.196),(.016,.028,.367),steel,.002)
    for z in (2.036,2.382):
        box(g,'Brass edging',(.078,1.149,z),(.02,.911,.038),steel,.002)
    for y in (.713,1.585):
        box(g,'Long stile',(.075,y,1.009),(.013,.019,2.018),steel,.0012)
    # Loose tote on the small door. It is fixed, separate from the opening main door.
    white=tint('Washed cotton','d7d0b9',.821)
    for j,mat in enumerate([black,white]):
        x=.192+.041*j;y=1.201+.065*j
        points=np.linspace(0.,np.pi,37)
        tube(g,'Cotton handles',[(x+.014*np.sin(phi),y+.096*np.cos(phi),.671+.206*np.sin(phi)) for phi in points],.0083,mat)
        pt=[];faces=[]
        for i,t in enumerate(np.linspace(0.,1.,8)):
            for k,phi in enumerate(np.linspace(0.,2*math.pi,32,endpoint=False)):
                pt.append((x+.015*np.cos(phi)*(2.+.51*np.cos(phi*9.+t)+.33*np.cos(5*t+.6*phi)),y+.123*np.sin(phi)*(1+.102*t),.695-.293*t+.024*math.sin(phi*5)*(t-.65)))
                if i>=1:
                    a=(i-1)*32+k;b=(i-1)*32+(k+1)%32
                    faces.append((a,a+32,b+32,b))
        q=bpy.data.meshes.new('Canvas');q.from_pydata(pt,[],faces);q.materials.append(mat);q.update()
        for face in q.polygons:face.use_smooth=True
        o=obs.new('Canvas tote',q);g.objects.link(o)
        mod=o.modifiers.new('Lining','SOLIDIFY');mod.thickness=.00142
    # Avoid a luminous streak on the corridor side of the stationary panel.
    for t in ('Door_leaf','Door_leaf_001'):
        q=obs[t].active_material.node_tree.nodes.get('Principled BSDF')
        q.inputs['Roughness'].default_value=.405
    # Make the visible door closer attach to the actual lower transom. All links are cosmetic.
    apply(obs['Closing linkage'],steel)
