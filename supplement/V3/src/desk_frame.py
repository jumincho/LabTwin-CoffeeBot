"""Local desktop calibration. The same fixed transform applies to the optical centre
and ray depths. Only survey measurements and independent control points are read.
"""
from pathlib import Path
import json,hashlib,struct,numpy as np
B=Path(__file__).resolve().parents[1]
def fit():
    src=B/'Twin'/'desktop.json'
    values=json.loads(src.read_text())
    a,s,*t=values['map']
    R=np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
    def convert(X):return ((X-[2.90,.93,.606])@R.T)*s+t
    assert np.max(np.abs(convert(np.array(values['source']))-values['mapped']))<1.e-8
    return convert,R,s
def desk_C(M):
    convert,R,s=fit()
    C=M.copy()
    C[:3,3]=convert(M[:3,3]);C[:3,:3]=R@M[:3,:3]
    return C,s
def transform(data):
    f,path,M,K,p,uv,t,floor=data
    assert f['i'] in (405,407)
    C,scale=desk_C(M)
    pix=np.c_[uv[:,0]*f['w'],(1.-uv[:,1])*f['h'],np.ones(len(uv))]
    rays=pix@np.linalg.inv(K).T@C[:3,:3].T
    # Use metric optical depth even where the global mesh had a floor clamp.
    raw=(B/'web'/'optics'/('S%03d.bin'%f['i'])).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==f['depth']
    w,h,extra,n=struct.unpack_from('<4I',raw)
    assert w*h==len(rays)
    d=np.frombuffer(raw,'<u2',w*h,16)*(.00025*scale)
    P=C[:3,3]+rays*d[:,None]
    X,Y,Z=P.T.copy()
    # Local anchors, independent of test poses and trajectories.
    floor=(np.abs(Z)<.123)&(rays[:,2]<-.17)&(Y>.72)
    sheet=(abs(Z-.740)<.072)&(rays[:,2]<-.13)&(X>2.6525)&(X<4.25)&(Y<.775)&(Y>.154)
    def plane(hit,z):
        p=(z-C[2,3])/rays[hit,2]
        P[hit]=rays[hit]*p[:,None]+C[:3,3]
    plane(floor,.00013);plane(sheet,.74016)
    # Preserve the measured background in disocclusions around the chair.
    pix_id=np.arange(w*h).reshape(h,w)[:-1,:-1].reshape(-1)
    faces=np.vstack([np.stack([pix_id,pix_id+w,pix_id+1],1),np.stack([pix_id+w,pix_id+w+1,pix_id+1],1)])
    ok=(d>.166)&(d<12.)&(pix[:,1]<=1266.)
    aperture=(~floor)&((X-2.89)**2+(Y-2.121)**2<.396**2)&(Z>.019)&(Z<1.19)
    ok&=~aperture
    faces=faces[ok[faces].all(1)]
    fl=floor[faces].all(1)
    tab=sheet[faces].all(1)
    # Rigid tie point and ray checks.
    used=np.unique(faces)
    ray=(P[used]-C[:3,3])@C[:3,:3]@K.T
    residual=np.max(abs(ray[:,:2]/ray[:,2,None]-pix[used,:2]))
    assert residual<.002
    print('LOCAL_DESK',f['i'],len(faces),int(fl.sum()),int(tab.sum()),round(float(residual),7),C[:3,3],flush=True)
    return f,path,C,K,P,uv,faces,fl
def table_material(sc):
    import bpy
    obj=bpy.data.objects['Survey · Interior']
    me=obj.data
    m=me.materials[0].copy();m.name='Desk · matte photograph'
    N=len(me.vertices)
    xyz=np.empty(3*N,'f');me.vertices.foreach_get('co',xyz)
    xyz=xyz.reshape(-1,3)
    tri=np.empty(len(me.loops),'i');me.loops.foreach_get('vertex_index',tri)
    table=(abs(xyz[:,2]-.74016)<.000001)[tri.reshape(-1,3)].all(1)
    assert table.sum()>30
    me.materials.append(m);me.polygons.foreach_set('material_index',table.astype('i'))
    # The receiver uses local short-range occlusion for physical contact shadows.
    t=m.node_tree;link=t.links.new
    tex=next(a for a in t.nodes if a.type=='TEX_IMAGE')
    ao=t.nodes.new('ShaderNodeAmbientOcclusion');ao.samples=6;ao.location=(-502,-332)
    ao.inputs['Distance'].default_value=.081
    mod=t.nodes.new('ShaderNodeMixRGB');mod.location=(-192,-118)
    mod.blend_type='MULTIPLY';mod.inputs[0].default_value=.60
    link(tex.outputs[0],mod.inputs[1]);link(ao.outputs['AO'],mod.inputs[2])
    src=next(a for a in t.nodes if a.type=='EMISSION')
    link(mod.outputs[0],src.inputs['Color'])
    sc['desk_sha']=hashlib.sha256((B/'Twin'/'desktop.json').read_bytes()).hexdigest()
    sc['receiver_area']=int(table.sum())
    print('DESK_RECEIVER',int(table.sum()),flush=True)
