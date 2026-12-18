"""Separate the procedural baseboard from the photogrammetric skin.
The replacement garment is a purely visual child of the S04 movable chair.
"""
from pathlib import Path
import bpy,sys,os
import numpy as np
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'src'))
from blender_take import mat,make,make_group
from mathutils import Matrix
def finish(name,color):
    m=mat(name,color,.62,.0)
    t=m.node_tree;bs=t.nodes.get('Principled BSDF')
    p=bs.inputs
    p['IOR'].default_value=1.44
    p['Sheen Weight'].default_value=.18
    p['Sheen Roughness'].default_value=.56
    n=t.nodes.new('ShaderNodeTexNoise');n.location=(-780,-90)
    n.inputs['Scale'].default_value=241
    n.inputs['Detail'].default_value=2.9
    n.inputs['Roughness'].default_value=.61
    a=t.nodes.new('ShaderNodeTexCoord');a.location=(-1000,-90)
    t.links.new(a.outputs['Object'],n.inputs['Vector'])
    c=t.nodes.new('ShaderNodeBump');c.location=(-485,-150)
    c.inputs['Strength'].default_value=.14
    c.inputs['Distance'].default_value=.00072
    t.links.new(n.outputs[0],c.inputs['Height']);t.links.new(c.outputs[0],p['Normal'])
    return m
def signed(c,p):
    return np.sign(c)*np.abs(c)**p
def puffer():
    root=bpy.data.objects['S04__Chair_04_____retractable']
    parent=next(q for q in root.children_recursive if q.name.startswith('S04_____Finish_efece3'))
    parent.hide_render=True;parent.hide_set(True)
    group=make_group('11   Personal effects   /   jacket')
    liner=finish('Cotton binding',[.314,.30,.272])
    nylon=finish('Pale sand | ripstop',[.661,.631,.562])
    edge=finish('Lockstitch | ecru',[.487,.449,.379])
    def shape(label,p,seams,hem=None):
        m,n=p.shape[:2];indices=np.arange(m*n).reshape(m,n)
        nxt=np.roll(indices,-1,axis=1)
        f=np.stack((indices[:-1],nxt[:-1],nxt[1:],indices[1:]),-1).reshape(-1,4).tolist()
        f.extend([indices[0,::-1].tolist(),indices[-1].tolist()])
        data=bpy.data.meshes.new(label);data.from_pydata(p.reshape(-1,3).tolist(),[],f)
        for mtl in [nylon,edge,liner]:data.materials.append(mtl)
        data.update()
        s=np.broadcast_to(seams,(m,n)).astype('i')
        if hem is not None:s[np.broadcast_to(hem,(m,n))]=2
        data.polygons.foreach_set('material_index',np.r_[s[:-1].ravel(),np.int32([2,1])].astype('i'))
        data.polygons.foreach_set('use_smooth',np.ones(len(f),bool))
        ob=make(group,label,data,root);ob['reference']='S000 · chair 04'
        print('COAT',label,len(f),p.reshape(-1,3).min(0),p.reshape(-1,3).max(0))
        return ob
    # Vary the shoulder angle, the spacing of the stitches and the inflated edge.
    def ring(sleeve):
        side=sleeve
        m,n=(284,104) if side else (299,168)
        t=np.linspace(0.,1.,m)[:,None]
        a=(np.arange(n)*(2*np.pi/n))[None,:]
        co,si=np.cos(a),np.sin(a)
        phase=(.37*side+1.)*1.473
        baffle=t*(7.65 if side else 6.7)+.111*np.sin(2.31*t+2*a+phase)+.056*np.cos(16*t+3*a+phase)+.035*np.sin(28*t-a)
        fuzz=.063*np.sin(71*t+3*a+phase)+.031*np.sin(114*t-6*a+phase)
        wave=np.abs(np.sin(np.pi*baffle))
        puff=(.29+.71*(wave+.003)**.63)
        seam=wave<.131
        # Wrinkles in the bias direction and compression around each sewn channel.
        creases=(np.sin(8*a-12*t+phase)+.74*np.sin(13*a+7*t)+.53*np.sin(5*a+46*t+phase)+.34*np.sin(19*a+14*t+phase)+.3*np.cos(29*a-28*t))* (.00094+.0014*np.exp(-wave*3.4))
        creases+=.0013*np.cos(53*t-5*a+phase)+.00094*np.sin(103*t+9*a+phase)+.0007*np.sin(138*t+5*a-3*np.sin(6*a))
        creases+=.0024*np.abs(np.sin(3*a+4.3*t+phase))**16*np.cos(11*a-12*t)
        if side:
            scale=(np.clip((1.-t)*8.62,0.,1.))**.51
            scale*=np.minimum(1.,(.67+6.6*t))
            R=(.047+.022*puff+.013*t+.0045*np.sin(7*t))*(.77+.23*puff)+.008*fuzz
            R+=creases+.004*np.cos(3*a+phase)
            crease=(1.-.18*np.exp(-((t-.042)/.011)**2))
            x=side*(.274+.015*np.sin(7*t+phase*.52)-.045*t**5)+R*scale*co*crease
            y=-.175-.026*np.sin(3.8*t+phase)-.042*t-.034*t**3+R*scale*si*(1.03+.175*np.sin(5*t+.38))*crease
            z=.452+.627*t+.0104*si*np.cos(2.4*t-.63)+.009*np.sin(6*t+phase)*co-.029*side*(1.-t)**3+.0064*np.sin(3*a+phase)*np.exp(-13*t)
            seam|=np.broadcast_to(abs(t-.044)<.006,seam.shape)
            return shape('Quilted sleeve '+('right' if side==1 else 'left'),np.stack([x,y,z],-1),seam,t<.034)
        cap=(np.minimum(1.,(1.-t)*6.86))**.36
        cap*=np.minimum(1.,.75+12*t)
        margin=.005*np.sin(6*t+phase)+.004*np.sin(20*t)+.006*np.cos(14*t)
        R=(.243+.027*puff+margin+.003*fuzz)
        yy=(.037+.056*puff+.006*fuzz)*(.91+.28*t)
        edgeX=signed(co,.59);edgeY=signed(si,.64)
        x=(R+creases)*edgeX*cap-.003+.008*np.sin(12*t+.33)
        y=-.248-.011*np.cos(4*t)-.015*np.sin(5*t)-.017*np.cos(edgeX*np.pi)*cap+(.9*creases+yy)*edgeY*cap
        z=.448+.654*t+.012*np.cos(2*a+1.6+3*t)+.009*np.cos(5*a+phase+t**3)-.018*t*edgeX**2
        seam|=(np.abs(np.sin(2*a+.1+.036*np.sin(11*t)))<.029)
        return shape('Down jacket | panels',np.stack([x,y,z],-1),seam,t<.012)
    ring(0);ring(-1);ring(1)
    # Padded collar follows the top edge of the chair back.
    u=np.linspace(0,1,71)[:,None];a=np.arange(172)[None,:]*(2*np.pi/172)
    x=.181*np.cos(a)*(.79+.21*np.sin(2.59*u))+.009*np.sin(a*9+3*u)-.016
    y=-.235+.082*np.sin(a)*(.95+.15*np.sin(1.9*u))+.005*np.sin(11*a+4*u)
    z=1.011+.107*u+.018*np.sin(a*2+1.2*u)+.0021*np.cos(16*a-u)
    shape('Soft collar',np.stack([x,y,z],-1),np.abs(u-.92)<.03,u<.05)
    assert all(q.parent==root for q in group.objects)
def enable(sc,lens):
    obj=bpy.data.objects.get('Transition')
    if obj is not None:obj.hide_render=True
    for item in sc.collection.objects:
        if lens in (405,407) and item.type in ('MESH','FONT','CURVE','CURVES','SURFACE'):
            root=item
            stack=[]
            while root is not None:
                stack.append(root.name.lower())
                root=root.parent
            key=' '.join(stack)
            if 'retractable' not in key:
                item.visible_camera=False
                if any(marker in key for marker in ('desk','chair','partition','equipment','accessories','cabinet','rolling_cart','shelf','peripheral')):
                    item.visible_shadow=False
                    item.visible_diffuse=False
                    item.hide_render=True
        if item.visible_camera:continue
        node=item
        while node is not None:
            if 'chair_' in node.name.lower() or '__chair' in node.name.lower():
                item.hide_render=True
                break
            node=node.parent
    if lens in (0,1,405,407):puffer()
