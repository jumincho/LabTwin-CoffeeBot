"""Static shaders for physical contact and raking illumination, evaluated in Cycles."""
import bpy
def install(sc,lens):
    obj=bpy.data.objects['Survey · Paving']
    mat=obj.data.materials[0]
    tree=mat.node_tree;link=tree.links.new
    def add(kind,x,y):
        q=tree.nodes.new('ShaderNode'+kind);q.location=(x,y)
        return q
    def get(name):return next(n for n in tree.nodes if n.type==name)
    bsdf=get('BSDF_DIFFUSE')
    texture=bsdf.inputs[0].links[0].from_socket
    exposure=get('VERTEX_COLOR') # both receiver fields remain active
    mask=next(x for x in tree.nodes if x.type=='VERTEX_COLOR' and x.layer_name=='Diffuse factor')
    # Near-field occlusion is evaluated from the mesh, never from image coordinates.
    hit=add('AmbientOcclusion',-403,-590)
    hit.inputs['Distance'].default_value=.570
    hit.samples=3;hit.only_local=False
    mult=add('MixRGB',10,-560)
    mult.blend_type='MULTIPLY';mult.inputs[0].default_value=.59
    link(texture,mult.inputs[1]);link(hit.outputs['AO'],mult.inputs[2])
    link(mult.outputs[0],bsdf.inputs[0])
    # Smooth, low-energy reflections on the indoor resilient tile.
    gloss=add('BsdfAnisotropic',362,-189)
    gloss.inputs['Color'].default_value=(.61,.634,.662,1.)
    gloss.inputs['Roughness'].default_value=.395
    if 'Anisotropy' in gloss.inputs:gloss.inputs['Anisotropy'].default_value=.17
    light=add('Fresnel',330,-480);light.inputs['IOR'].default_value=1.406
    atten=add('Math',503,-492);atten.operation='MULTIPLY'
    link(light.outputs[0],atten.inputs[0]);link(mask.outputs[0],atten.inputs[1])
    atten2=add('Math',680,-441);atten2.operation='MULTIPLY'
    link(atten.outputs[0],atten2.inputs[0]);atten2.inputs[1].default_value=.31
    prev=get('MIX_SHADER')
    mix=add('MixShader',864,-147)
    link(atten2.outputs[0],mix.inputs[0]);link(prev.outputs[0],mix.inputs[1]);link(gloss.outputs[0],mix.inputs[2])
    out=get('OUTPUT_MATERIAL');out.location=(1076,-120)
    link(mix.outputs[0],out.inputs['Surface'])
    for name in ('Hall · eggshell','Hall · plinth','Hall · edge'):
        h=bpy.data.materials.get(name)
        if not h:continue
        tr=h.node_tree
        bs=tr.nodes.get('Principled BSDF')
        if not bs:continue
        n=tr.nodes.new('ShaderNodeTexNoise');n.location=(-606,-60)
        c=tr.nodes.new('ShaderNodeTexCoord');c.location=(-806,-81)
        n.inputs['Scale'].default_value=690.;n.inputs['Detail'].default_value=2.
        tr.links.new(c.outputs['Object'],n.inputs['Vector'])
        b=tr.nodes.new('ShaderNodeBump');b.location=(-349,-130)
        b.inputs['Distance'].default_value=.00024;b.inputs['Strength'].default_value=.184
        tr.links.new(n.outputs['Fac'],b.inputs['Height']);tr.links.new(b.outputs[0],bs.inputs['Normal'])
    sc['floor_finish']='.57 m ambient occlusion / restrained Fresnel lobe / procedural wall paint'
    print('FLOOR_MATERIAL',lens,sc['floor_finish'],flush=True)
