"""Metric RGB-D meshes for nearby camera views. No image-space overlay or robot conditioning.
Each surface uses the six registered stills as high resolution albedo at the measured wavelengths.
At occlusions and rejected faces, ray tracing falls through to the shared 3DGS, or to other furniture.
"""
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdShade as S,UsdLux, Gf, Sdf, Vt
import numpy as np, cv2, json, argparse, hashlib
from pyramid import metric,kmat,read_v,cameras
home=Path(__file__).resolve().parents[1]
out=home/'Twin'/'surfaces'
T=Sdf.ValueTypeNames
def begin(dest,root):
    st=Usd.Stage.CreateNew(str(dest))
    G.SetStageMetersPerUnit(st,1.);G.SetStageUpAxis(st,G.Tokens.z)
    st.SetDefaultPrim(G.Xform.Define(st,root).GetPrim())
    return st
def tex(st,name,source,diff=.35,emit=.775,gloss=.77):
    mat=S.Material.Define(st,name)
    def n(k,t):
        a=S.Shader.Define(st,name+'/'+k);a.CreateIdAttr(t);return a
    surf=n('Surface','UsdPreviewSurface')
    surf.CreateInput('roughness',T.Float).Set(float(gloss))
    surf.CreateInput('metallic',T.Float).Set(0.)
    surf.CreateInput('ior',T.Float).Set(1.18)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),'surface')
    uv=n('UV','UsdPrimvarReader_float2');uv.CreateInput('varname',T.String).Set('st')
    out=uv.CreateOutput('result',T.Float2)
    for f,value in [('diffuseColor',diff),('emissiveColor',emit)]:
        if not value:
            surf.CreateInput(f,T.Color3f).Set(Gf.Vec3f(.0));continue
        node=n(f,'UsdUVTexture')
        node.CreateInput('file',T.Asset).Set(Sdf.AssetPath('./'+source))
        node.CreateInput('sourceColorSpace',T.Token).Set('sRGB')
        node.CreateInput('wrapS',T.Token).Set('clamp');node.CreateInput('wrapT',T.Token).Set('clamp')
        node.CreateInput('st',T.Float2).ConnectToSource(out)
        node.CreateInput('scale',T.Float4).Set(Gf.Vec4f(value,value,value,1.))
        surf.CreateInput(f,T.Color3f).ConnectToSource(node.CreateOutput('rgb',T.Float3))
    return mat
def attach(st,name,pts,idx,uv,mat,ns=None,twosided=False):
    ids=np.ascontiguousarray(idx,'i')
    xyz=np.ascontiguousarray(pts,'f')
    obj=G.Mesh.Define(st,name)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
    obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(ids),ids.shape[1],'i')))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(ids.ravel()))
    obj.CreateSubdivisionSchemeAttr('none')
    obj.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((xyz.min(0),xyz.max(0)))))
    if twosided:obj.CreateDoubleSidedAttr(True)
    if ns is not None:
        obj.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(ns,'f')))
        obj.SetNormalsInterpolation(G.Tokens.vertex)
    if uv is not None:
        val=G.PrimvarsAPI(obj).CreatePrimvar('st',T.TexCoord2fArray,'vertex')
        val.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv,'f')))
    S.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
    return obj
def rasterkey(v):
    i=v['i']
    return f'S{i:03d}'
def surface(v,args):
    i=v['i']
    assert not v.get('test') and v.get('group')!='query'
    name=rasterkey(v)
    raw=read_v(v)
    th,tw=raw.shape[:2]
    m=np.load(metric/'fused'/f'{i:03d}.npz')
    depth=m['z'].astype('f')
    if i<6:depth*=json.loads((metric/'planes.json').read_text())[i]
    depth=cv2.medianBlur(depth,3)
    h,w=depth.shape
    y,x=np.indices((h,w),dtype='f')
    K=kmat(v,w,h);C=np.array(v['pose']).astype('f')
    xx=(x+.5-K[0,2])/K[0,0]
    yy=(y+.5-K[1,2])/K[1,1]
    uv=np.stack(((x+.5)/w,1.-(y+.5)/h),2)
    ray=np.stack((xx,yy,np.ones_like(xx)),2)@C[:3,:3].T
    src=C[:3,3]
    pts=src+ray*depth[:,:,None]
    X,Y,Z=pts.transpose(2,0,1)
    finite=np.isfinite(depth)&(depth>.243)&(depth<11.9)
    inside=(X>=-.73)&(X<8.75)&(Y>-.68)&(Y<12.33)&(Z>-.19)&(Z<3.38)
    valid=finite&inside&(m['conf']>args.minimum)
    # A lower clip on depth discontinuities is used at silhouettes with a strong photographic edge.
    floor=(ray[:,:,2]<-.181)&(np.abs(Z)<.103)
    flat=(np.abs(np.gradient(Z,axis=1))+np.abs(np.gradient(Z,axis=0))<.056)
    floor&=flat
    around=~floor&(Z>.032)
    # If a moving door or chair is installed, the corresponding static shell is excluded.
    dynamic=(((np.abs(X-.07)<.40)&(Y>5.10)&(Y<7.22)&(Z<2.10)&(Z>.015))|
          (((X-2.89)**2+(Y-2.12)**2<.44**2)&(Z>.017)&(Z<1.19)))
    # Also reserve the physical control panel and directly manipulated surfaces at the machine.
    counter=(X>4.39)&(X<5.62)&(Y>10.81)&(Z>.723)&(Z<1.31)
    v_mask=np.zeros_like(dynamic)
    if i>=6:
        masks=np.load(metric/'transient.npz')
        mask=cv2.resize(np.unpackbits(masks[str(i)],axis=1),(w,h),interpolation=cv2.INTER_NEAREST)
        v_mask=cv2.dilate(mask,np.ones((7,7),'u1')).astype(bool)
    valid&=~v_mask
    # Left-handed camera y is down. The triangles' front normals face the source optical centre.
    ids=np.arange(h*w,dtype='i').reshape(h,w)[:-1,:-1].ravel()
    triangles=np.vstack([np.stack((ids,ids+w,ids+1),1),np.stack((ids+w,ids+w+1,ids+1),1)])
    z=depth.ravel()[triangles]
    sigma=np.ptp(z,axis=1)
    med=z.mean(1)
    base=valid.ravel()[triangles].all(1)&(sigma<.011+.029*med)
    validtri=triangles[base]
    key=name+'.png'
    assert cv2.imwrite(str(out/key),raw[:,:,::-1])
    file=out/(name+'.usdc');st=begin(file,'/Patch')
    mat=tex(st,'/Patch/Interior',key,args.diff,args.emit,.75)
    ground=tex(st,'/Patch/Paving',key,args.floor,args.glow,.602)
    record=dict(camera=i,source=v['source'],pose=v['pose'],vertices=0,faces=0,texture=hashlib.sha256((out/key).read_bytes()).hexdigest(),intrinsics=v['K'])
    around=~floor&(Z>-.128)
    wall=around&~dynamic&~counter
    overlay=around&dynamic&~counter
    for part,sel,surf in [('Fixed',wall,mat),('Props',overlay,mat),('Appliance',around&counter,mat),('Floor',floor,ground)]:
        # Use a shared face assignment at material cuts, without removing transition triangles.
        area=validtri[sel.ravel()[validtri].sum(1)>=2]
        if not len(area):continue
        selected,inv=np.unique(area.ravel(),return_inverse=True)
        dirs=ray.reshape(-1,3)[selected]
        if part=='Floor':
            alpha=(.00013-src[2])/np.minimum(-.13,dirs[:,2])
            xyz=src+alpha[:,None]*dirs
            normal=np.zeros_like(xyz);normal[:,2]=1.
        else:
            # Retain native 3D depth. A small depth bias resolves coincidences with the volume behind it.
            t=depth.ravel()[selected]
            xyz=src+dirs*(t-np.minimum(args.bias,.019*t))[:,None]
            xyz[:,2]=np.maximum(.00013,xyz[:,2])
            normal=None
        attach(st,'/Patch/'+part,xyz,inv.reshape(-1,3),uv.reshape(-1,2)[selected],surf,normal)
        record['faces']+=len(area);record['vertices']+=len(selected)
        record[part]=len(area)
    st.GetRootLayer().Save();st=None
    record['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    (out/(name+'.json')).write_text(json.dumps(record,indent=2))
    print('PATCH',i,record['vertices'],record['faces'],record.get('Floor',0),record.get('Props',0),file.stat().st_size,flush=True)
    return record
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--views',nargs='+',type=int,default=list(range(6)))
    for key,d in dict(diff=.38,emit=.79,floor=1.87,glow=0.,bias=.031,minimum=.091).items():p.add_argument('--'+key,type=float,default=d)
    args=p.parse_args()
    out.mkdir(parents=True,exist_ok=True)
    views=cameras()
    for i in args.views:surface(views[i],args)
