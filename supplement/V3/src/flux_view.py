"""Use measured mesh albedo with normalized static diffuse bounce to cast shadows.
Source images are sampled on surfaces by Cycles. The floor calibration is a separate
unit-reflectance measurement made without any robot, moving prop or person.
"""
from pathlib import Path
import bpy,numpy as np,os,sys,hashlib
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'src'))
import registered_frames as reg
import blender_frames as bf
from blender_take import setup,make
def reflect(sc,g,index,filename='flux.npz',expected='bff8738fdfa7f0e34f694968276f0fe24de29bbb333951efbacee007d9c5c36b'):
    f=B/'web'/'survey'/filename
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest==expected
    obs=bpy.data.objects
    ob=obs['Survey · Paving'];me=ob.data
    p=np.empty(len(me.vertices)*3,'f')
    me.vertices.foreach_get('co',p)
    p=p.reshape(-1,3)
    with np.load(f) as d:
        lo=d['low'];hi=d['high'];flux=d['flux']
        assert int(d['samples'])==84
    h,w=flux.shape[:2]
    j=(p[:,:2]-lo)/(hi-lo)*[w,h]-.5
    c=np.clip(j,[0.,0.],[w-1.001,h-1.001])
    x,y=c.astype(int).T
    v=c[:,0:1]-x[:,None];u=c[:,1:2]-y[:,None]
    A=(1-u)*((1-v)*flux[y,x]+v*flux[y,x+1])+u*((1-v)*flux[y+1,x]+v*flux[y+1,x+1])
    a=np.clip(2.**(-sc.view_settings.exposure)/np.maximum(A,.1),.68,1.47)
    # Each vertex has an irradiance calibration. Channel gains are linear, not sRGB.
    attr=me.color_attributes.new(name='Irradiance gain',type='FLOAT_COLOR',domain='POINT')
    attr.data.foreach_set('color',np.ascontiguousarray(np.c_[a,np.ones(len(a))],'f').ravel())
    m=me.materials[0]
    t=m.node_tree;nodes=t.nodes;link=t.links.new
    def node(kind,x,y):
        n=nodes.new('ShaderNode'+kind);n.location=(x,y);return n
    gain=node('VertexColor',-451,-302);gain.layer_name=attr.name
    color=next(n for n in nodes if n.type=='TEX_IMAGE')
    prod=node('MixRGB',-149,-252);prod.blend_type='MULTIPLY';prod.inputs[0].default_value=1.
    link(color.outputs[0],prod.inputs[1]);link(gain.outputs[0],prod.inputs[2])
    bsdf=node('BsdfDiffuse',90,-171)
    link(prod.outputs[0],bsdf.inputs[0])
    target=next(n for n in nodes if n.type=='OUTPUT_MATERIAL');target.location=(584,58)
    emitted=next(n for n in nodes if n.type=='EMISSION')
    mix=node('MixShader',332,58);mix.inputs[0].default_value=.81
    link(emitted.outputs[0],mix.inputs[1]);link(bsdf.outputs[0],mix.inputs[2])
    link(mix.outputs[0],target.inputs['Surface'])
    sc['irradiance_guide']=digest
    sc['diffuse_fraction']=.81
    print('MEAS DIFFUSE',len(p),np.percentile(A,[5,50,95]),digest,flush=True)
    if index in (166,167) and not sc.get('hinge_right'):
        def surface(name,x0,y0,z0,x1,y1,z1,p):
            me=bpy.data.meshes.new(name)
            me.from_pydata([(x0,y0,z0),(x1,y1,z0),(x1,y1,z1),(x0,y0,z1)],[],[(0,1,2,3)])
            me.materials.append(bpy.data.materials[p]);make(g,name,me)
        surface('Hall return',-2.192,3.17,0.,-2.192,4.7,2.73,'Hall · eggshell')
        surface('Hall turn',-2.2,3.17,0.,0.,3.17,2.73,'Hall · eggshell')
        surface('Hall lower',-2.177,3.18,0.,-2.177,4.85,.143,'Hall · plinth')
        rect=bpy.data.meshes.new('Hall return paving')
        rect.from_pydata([(-2.2,3.16,0.),(0.,3.16,0.),(0.,4.69,0.),(-2.2,4.69,0.)],[],[(0,1,2,3)])
        rect.materials.append(bpy.data.materials['Hall · eggshell']);make(g,rect.name,rect)
        lamp=bpy.data.lights.new('Hall turn lamp','AREA');lamp.energy=65.;lamp.size=1.15
        place=make(g,lamp.name,lamp);place.location=(-1.23,4.60,2.58)
    return sc
def install(x,tag,index):
    sc=reg.install(setup(x,tag),index,tag)
    g=next(c for c in sc.collection.children if c.name.startswith('10   Image-based'))
    sc=reflect(sc,g,index)
    if os.environ.get('PACK_FLOOR'):
        sc.frame_set(3751)
        sc.render.filepath='//frames/Illumination_'+tag+'_'
        bpy.ops.file.pack_all()
        edition='Radiance' if os.environ.get('MATERIAL_PASS')=='2' else 'Light'
        path=B/'visual'/('%s_%s_%03d.blend'%(edition,tag,index))
        assert not path.exists()
        bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)
    return sc
if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    index=int(args.pop(0))
    bf.setup=lambda x,tag:install(x,tag,index)
    bf.main(args)
