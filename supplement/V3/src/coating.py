"""Display materials and measured wet tiles. Kinematic tracks are read-only."""
import numpy as np,bpy
from blender_take import mat,make_group,mesh
def enamel(nodes):
    paint=mat('Ceramic clear · shell',[.73,.802,.86],.303,.129)
    frame=mat('Passivated alloy',[.403,.52,.6],.31,.56)
    grip=mat('Instrument graphite',[.069,.105,.127],.4,.3)
    ankle=mat('Vulcanized',[.017,.021,.033],.62,.02)
    ink=mat('Optic glass',[.008,.013,.019],.146,.52)
    aqua=mat('Teal lacquer',[.008,.24,.212],.274,.299)
    join=mat('Cap',[.016,.022,.034],.34,.25)
    ink.node_tree.nodes['Principled BSDF'].inputs['Coat Weight'].default_value=.48
    for o in nodes[:40]:
        for ob in o.children:
            if ob.type!='MESH':continue
            j=int(ob.name.split('.')[-1])
            if o.name.endswith(('right_outer_link','right_inner_link','right_wrist_yaw_link')):continue
            dark=np.mean(ob.active_material.diffuse_color[:3])<.325
            if 'head_link' in o.name:finish=ink if j in (7,69) else join
            elif 'ankle_roll' in o.name:finish=ankle
            elif dark:finish=join
            elif any(x in o.name for x in ('zero_','palm_','three_','one_','two_','five_','four_','six_')):finish=grip
            elif any(x in o.name for x in ('shoulder_pitch','hip_roll')):finish=aqua
            elif any(x in o.name for x in ('ankle_pitch','shoulder_yaw','hip_yaw')):finish=frame
            else:finish=paint
            ob.data.materials[0]=finish
    for o in nodes:
        for ob in o.children:
            if ob.type!='MESH' or len(ob.data.vertices)!=8:continue
            dims=np.ptp(np.array([i.co[:] for i in ob.data.vertices]),axis=0)
            if dims.min()<.002:continue
            b=ob.modifiers.new('Machined edge','BEVEL');b.width=min(.0005,float(dims.min())*.047)
            b.segments=3;b.harden_normals=True
def wet_floor(row):
    if min(row[4],row[5])<0. and max(row[4],row[5])<0.:return
    g=make_group('08   Wet floor    /    region guide')
    layer=mat('Floor · reflected light',[.288,.33,.352],.058,.065)
    bs=layer.node_tree.nodes['Principled BSDF']
    bs.inputs['IOR'].default_value=1.333
    bs.inputs['Transmission Weight'].default_value=.82
    bs.inputs['Coat Weight'].default_value=.49
    for i in range(2):
        k=int(row[4+i])
        if k<0:continue
        c=np.array([1.14+.72*(k%2),4.38+.72*(k//2)])
        rng=np.random.default_rng(int(row[0])+2*i)
        def drop(j,x,y,r,n,sq):
            a=np.arange(n)*np.pi*2./n
            d=np.ones(n)
            for h in range(1,11):d+=rng.uniform(.05,.14)*np.cos(h*a+6.28*rng.random())/np.sqrt(h)
            u=np.c_[x+r*d*np.cos(a),y+sq*r*d*np.sin(a)].clip(-.348,.348)
            top=.0016+.00004*i
            size=(1.-.0024/r) if r>.005 else .75
            v=np.vstack(([*(c+[x,y]),top],np.c_[c+size*u+(1.-size)*np.array([x,y]),np.full(n,top-.00025)],
                          np.c_[u+c,np.full(n,.00041)],np.c_[u+c,np.full(n,-.00013)]))
            f=[(0,l+1,(l+1)%n+1) for l in range(n)]
            for off in [1,1+n]:
                f+=[(off+l,off+n+l,off+n+(l+1)%n,off+(l+1)%n) for l in range(n)]
            ob=mesh(g,'Wet %02d · %02d'%(k,j),v,f,layer,smooth=True)
        drop(0,0.,0.,.301 if i==0 else .223,156,.861)
        for j in range(45):
            a=rng.uniform(-np.pi,np.pi);r=rng.uniform(.271,.336)
            drop(j+1,r*np.cos(a),r*np.sin(a),rng.uniform(.004,.032)*(1.-i*.25),22,rng.uniform(.6,1.3))
def liquid_colors():
    for name,col1,col2,noise in [('Crema',(.263,.076,.011),(.89,.563,.191),67.),
                               ('Dark roast',(.027,.004,.002),(.196,.04,.006),10.),
                               ('Pour',(.088,.013,.002),(.38,.116,.021),8.)]:
        m=bpy.data.materials.get(name)
        if m is None:continue
        tree=m.node_tree;n=tree.nodes;link=tree.links.new
        p=n['Principled BSDF'];p.inputs['Coat Weight'].default_value=.34;p.inputs['Coat Roughness'].default_value=.093
        p.inputs['IOR'].default_value=1.333
        q=n.new('ShaderNodeTexNoise');q.location=(-890,210)
        q.inputs['Scale'].default_value=noise;q.inputs['Roughness'].default_value=.64
        q.inputs['Distortion'].default_value=1.65 if name!='Crema' else .48
        c=n.new('ShaderNodeValToRGB');c.location=(-534,240)
        for a,x,t in zip(c.color_ramp.elements,[col1,col2],[.25,.68]):
            a.color=[*x,1.];a.position=t
        link(q.outputs['Fac'],c.inputs[0]);link(c.outputs[0],p.inputs['Base Color'])
    for name in ['Rinse stream','Wash']:
        m=bpy.data.materials.get(name)
        if m is None:continue
        p=m.node_tree.nodes['Principled BSDF']
        p.inputs['IOR'].default_value=1.333
        p.inputs['Coat Weight'].default_value=.47
        p.inputs['Transmission Weight'].default_value=.55
        p.inputs['Roughness'].default_value=.078
