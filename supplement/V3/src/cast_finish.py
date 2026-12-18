"""New rendering material bindings for the private stock characters.
Reads UVs and garment subsets. Animation curves, roots and collision bodies are never edited here.
"""
from pathlib import Path
import bpy,numpy as np,hashlib,json
B=Path(__file__).resolve().parents[1]
def digest(q):return hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest()
def new_mat(title,base,rough,metal=0.):
    from blender_take import mat
    m=mat(title,base,rough,metal)
    return m,m.node_tree.nodes.get('Principled BSDF')
def glass(name):
    m,bs=new_mat(name,(.058,.082,.103),.108,.13)
    n=m.node_tree.nodes;links=m.node_tree.links
    bs.inputs['Coat Weight'].default_value=.69
    bs.inputs['Coat Roughness'].default_value=.047
    bs.inputs['IOR'].default_value=1.51
    edge=n.new('ShaderNodeFresnel');edge.inputs['IOR'].default_value=1.52
    frac=n.new('ShaderNodeMath');frac.operation='MULTIPLY_ADD'
    frac.inputs[1].default_value=.77;frac.inputs[2].default_value=.112
    links.new(edge.outputs[0],frac.inputs[0])
    mix=n.new('ShaderNodeMixShader');vac=n.new('ShaderNodeBsdfTransparent')
    vac.inputs[0].default_value=(.968,.99,.993,1.)
    edge.location=(-356,344);frac.location=(-100,335);vac.location=(-38,158);mix.location=(245,245)
    out=n.get('Material Output');out.location=(470,245)
    links.new(frac.outputs[0],mix.inputs[0]);links.new(vac.outputs[0],mix.inputs[1])
    links.new(bs.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],out.inputs[0])
    return m
def hidden(name):
    m,bs=new_mat(name,(.26,.17,.13),.67)
    vac=m.node_tree.nodes.new('ShaderNodeBsdfTransparent')
    m.node_tree.links.new(vac.outputs[0],m.node_tree.nodes.get('Material Output').inputs[0])
    return m
def check(ob,p,j,part,book):
    v=p[str(j)+'_vertices'];idx=p[str(j)+'_corners'].astype('i')
    assert digest(v)==str(book[part+'_vertices']) and digest(idx)==str(book[part+'_faces'])
    assert len(ob.data.polygons)==len(book[part+'_labels'])
    assert len(ob.data.loops)==len(idx)
def look(sc,p,objects,slot):
    folder=B/'visual'/'wardrobe'
    book=json.loads((folder/'index.json').read_text())
    key=str(p['person']);path=folder/(key+'.npz')
    assert key in book and hashlib.sha256(path.read_bytes()).hexdigest()==book[key]
    with np.load(path) as z:bindings={k:z[k] for k in z}
    assert int(bindings['version'])==2
    for j,(k,obj) in enumerate(zip(p['kinds'],objects)):
        me=obj.data
        mat=me.materials[0];n=mat.node_tree.nodes;wire=mat.node_tree.links.new
        bs=n.get('Principled BSDF')
        if k in ('face','hair','specs'):check(obj,p,j,k,bindings)
        if k=='face':
            uv=bindings['diffuse_uv']
            me.uv_layers[0].name='Diffuse · st1'
            me.uv_layers[0].data.foreach_set('uv',np.ascontiguousarray(uv,dtype='f').reshape(-1))
            old=me.uv_layers.new(name='Base · st')
            old.data.foreach_set('uv',np.ascontiguousarray(p[str(j)+'_uv'],dtype='f').ravel())
            me.uv_layers.active_index=0;me.uv_layers[0].active_render=True
            tex=next(q for q in n if q.type=='TEX_IMAGE')
            uvn=n.new('ShaderNodeUVMap');uvn.uv_map='Diffuse · st1';uvn.location=(-1140,120)
            wire(uvn.outputs[0],tex.inputs['Vector'])
            base=next(q for q in n if q.type=='VECT_MATH')
            base.inputs[1].default_value=(.641,.363,.243) if slot!=1 else (.465,.261,.19)
            base.inputs[2].default_value=(.018,.009,.007)
            bs.inputs['Subsurface Weight'].default_value=.093
            bs.inputs['Subsurface Scale'].default_value=.00195
            bs.inputs['Roughness'].default_value=.476
            bs.inputs['Specular IOR Level'].default_value=.34
            me.materials.append(hidden(obj.name+' · garment mask'))
            me.polygons.foreach_set('material_index',bindings['face_labels'].astype('i'))
        if k=='specs':
            me.materials.append(glass(obj.name+' · optical'))
            me.materials.append(new_mat(obj.name+' · hinges',(.41,.39,.32),.26,.85)[0])
            me.polygons.foreach_set('material_index',bindings['specs_labels'].astype('i'))
            bs.inputs['Base Color'].default_value=(.025,.021,.024,1.)
            bs.inputs['Roughness'].default_value=.237
            bs.inputs['Coat Weight'].default_value=.32
        if k=='eye':
            bs.inputs['Coat Weight'].default_value=.54
            bs.inputs['Coat Roughness'].default_value=.056
            bs.inputs['Roughness'].default_value=.31
        if k=='hair':
            bs.inputs['Roughness'].default_value=.484
            bs.inputs['Base Color'].default_value=(.032,.019,.013,1.) if slot!=1 else (.010,.008,.009,1.)
            bs.inputs['Specular IOR Level'].default_value=.28
            bs.inputs['Sheen Weight'].default_value=.054
            if 'Anisotropic' in bs.inputs:bs.inputs['Anisotropic'].default_value=.35
            elif 'Anisotropic IOR Level' in bs.inputs:bs.inputs['Anisotropic IOR Level'].default_value=.35
        if k in ('pants','knit','shirt'):
            noise=next(a for a in n if a.type=='TEX_NOISE')
            mul=n.new('ShaderNodeMapRange');mul.location=(-493,-352)
            mul.inputs['To Min'].default_value=.73;mul.inputs['To Max'].default_value=1.005
            wire(noise.outputs['Fac'],mul.inputs['Value'])
            gain=n.new('ShaderNodeVectorMath');gain.location=(-280,129);gain.operation='SCALE'
            gain.inputs[0].default_value=bs.inputs['Base Color'].default_value[:3]
            wire(mul.outputs[0],gain.inputs['Scale']);wire(gain.outputs[0],bs.inputs['Base Color'])
            bs.inputs['Sheen Weight'].default_value=.129
        me.update()
    sc['cast_finish']='Diffuse st1 / clear optical subset / conforming garment masks'
    print('MATERIALS',key,slot,book[key],flush=True)
