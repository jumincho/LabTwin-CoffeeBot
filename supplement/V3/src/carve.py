"""Remove observations in static free air and install the multiview ground.
Uses only calibration and the fixed USD room. There is no trajectory, avatar or animation input.
"""
import torch,cv2,json,hashlib,os,sys
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
import usdroom as ut
from pxr import Usd,UsdGeom as G,UsdShade as S,UsdLux, Gf, Sdf, Vt
import argparse
from encounter_data import TRAVEL
def disk(x,y,cx,cy,r):return (x-cx)**2+(y-cy)**2 <r*r
def clean(a):
    model=ut.src/a.field
    dest=ut.src/a.out;dest.mkdir(exist_ok=True)
    p=torch.load(model/'scene.pt',map_location='cpu',weights_only=True)
    cameras=json.loads(((model/'cameras.json') if (model/'cameras.json').exists() else (ut.src/'meta.json')).read_text())
    n=p['means'].shape[0]
    raw=p['means'].numpy()
    x,y,z=raw.T
    opacity=p['opacities'].sigmoid().numpy()
    logs=p['scales'].numpy()
    length=np.exp(logs.max(1))
    M=np.load(ut.base/'suite/volume.npz')
    d=M['sdf'].min(0);h,w=d.shape;step=float(M['dx'])
    def idx(x,y):
        ix=np.rint(x/step).astype('i').clip(0,w-1)
        iy=np.rint(y/step).astype('i').clip(0,h-1)
        return iy,ix
    iy,ix=idx(x,y);dist=d[iy,ix]
    # Static navigable band, drawn from room survey control points. The S04 chair is an independent collider.
    mask=np.zeros((h,w),'u1')
    cv2.polylines(mask,[np.int32(np.vstack(([4.91,10.636],TRAVEL))/step+.5)],False,1,int(2.12/step))
    space=mask[iy,ix]>0
    chair=disk(x,y,2.89,2.121,.367)
    inside=(x>.032)&(x<8.0)&(y>.025)&(y<11.6)
    space=space|((y>3.45)&(y<8.11)&(x>.0)&(x<2.99))
    open_air=(dist>.19)&~chair&space&inside
    floor=(z>-.33)&(z<.121)&(dist>.066)&~chair&space
    # Remove a planar layer only where rays observed the floor. Taper a narrow boundary by opacity.
    mapdata=np.load(ut.dest/'visibility.npz');ratio=int(mapdata['d'])
    conf=mapdata['confidence'].astype('f')
    Y,X=conf.shape
    q=conf[np.rint(y*ratio).astype(int).clip(0,Y-1),np.rint(x*ratio).astype(int).clip(0,X-1)]
    supported=(q>.0012)|(dist>.20)
    air=open_air&(z>.109)&(z<.48)&(dist>.172+.31*z)
    # Protect counter edge and worktops past the surveyed clearance at operating heights.
    edges=(y>10.57)&(z>.41)&(x>4.65)&(x<5.64)
    desk=(x>2.38)&(y<1.10)&(z>.44)
    air=air&~edges&~desk
    # For thin surfaces cap the longest radii that bleed between disconnected depths.
    trim=(dist>.089)&inside&space&(z<.23)&~chair
    clamp=np.where(trim,.052,np.where(space&inside&(z<.47),.105,.25))
    reduce=(length>clamp)
    logs[reduce]+=np.log(clamp[reduce]/length[reduce])[:,None]
    remove=(air|(floor&supported))&~edges&~desk
    # Transition from a planar surface to the retained appearance of real chair feet, skirting and objects.
    # Attenuation is spatial and fixed in the exported asset. The renderer never reads a foreground mask.
    dist_image=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    edge=dist_image[iy,ix]*step
    edge=np.maximum(edge,np.minimum.reduce((y-3.45,8.11-y,x,2.99-x)))
    factor=np.clip((dist-.024)/.17,0,1)*np.clip(edge/.265,0,1)
    factor*=np.clip((.51-z)/.39,0,1)*np.clip((z+.38)/.13,0,1)
    factor*=np.clip((np.sqrt((x-2.89)**2+(y-2.121)**2)-.333)/.16,0,1)
    factor[edges|desk]=0.
    # Dense radiance clusters at the edge taper geometrically, then disappear over the planar patch.
    mult=np.minimum(1.,np.exp(-6.1*factor))
    weight=np.where(remove & (factor>.75),0.,mult)
    cut=np.clip(weight*opacity,1.e-7,.9999999)
    p['opacities']=torch.from_numpy(np.log(cut/(1-cut)).astype('f'))
    remove=(weight==0.)|((weight<.055)&(cut<.0005))
    clean=~remove
    stats={'source':a.field,'splat_count_in':n,'splat_count_removed':int(remove.sum()),'air':int(air.sum()),
           'measured_ground':int((floor&supported).sum()),'bounded':int(reduce.sum()),'out':int(clean.sum()),'operation':'static free space at survey floor and fixed room routes'}
    print('STATIC_MASK',stats,flush=True)
    if a.hinges:
        # A specific experiment marks the moving actors empty; they receive rigid meshes instead.
        door=(np.abs(x-.068)<.19)&(y>6.259)&(y<7.125)&(z>.002)&(z<2.025)
        move=chair&(z>-.024)&(z<1.23)
        clean&=~(door|move)
        stats['rigid_replacement']=int((door|move).sum());stats['out']=int(clean.sum())
    for k,t in p.items():p[k]=t[torch.from_numpy(clean)].contiguous()
    torch.save(p,dest/'scene.pt')
    (dest/'cameras.json').write_text(json.dumps(cameras,indent=1))
    (dest/'geometry.json').write_text(json.dumps(stats,indent=2))
    return dest
def mesh(st,albedo,emission,roughness):
    mat=S.Material.Define(st,'/Twin/GroundMaterial')
    def shader(name,kind):
        s=S.Shader.Define(st,mat.GetPath().AppendChild(name));s.CreateIdAttr(kind);return s
    typ=Sdf.ValueTypeNames
    s=shader('Surface','UsdPreviewSurface')
    s.CreateInput('roughness',typ.Float).Set(float(roughness))
    s.CreateInput('metallic',typ.Float).Set(.0)
    s.CreateInput('ior',typ.Float).Set(1.44)
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    prim=shader('Map','UsdPrimvarReader_float2')
    prim.CreateInput('varname',typ.String).Set('st')
    prim.CreateOutput('result',typ.Float2)
    def connect(name,scale):
        node=shader(name+'Texture','UsdUVTexture')
        node.CreateInput('file',typ.Asset).Set(Sdf.AssetPath('./floor.png'))
        node.CreateInput('sourceColorSpace',typ.Token).Set('sRGB')
        node.CreateInput('wrapS',typ.Token).Set('clamp');node.CreateInput('wrapT',typ.Token).Set('clamp')
        node.CreateInput('st',typ.Float2).ConnectToSource(prim.ConnectableAPI(),'result')
        node.CreateInput('scale',typ.Float4).Set(Gf.Vec4f(scale,scale,scale,1.))
        out=node.CreateOutput('rgb',typ.Float3)
        s.CreateInput(name,typ.Color3f).ConnectToSource(out)
    connect('diffuseColor',albedo)
    if emission>0.:connect('emissiveColor',emission)
    obj=G.Mesh.Define(st,'/Twin/Ground')
    obj.CreatePointsAttr([(0.,0.,-.002),(8.10,0.,-.002),(8.10,11.7,-.002),(0.,11.7,-.002)])
    obj.CreateFaceVertexCountsAttr([4])
    obj.CreateFaceVertexIndicesAttr([0,1,2,3])
    obj.CreateSubdivisionSchemeAttr('none')
    obj.CreateExtentAttr([(0.,0.,-.002),(8.1,11.7,-.002)])
    obj.CreateNormalsAttr([(0.,0.,1.)]*4)
    obj.SetNormalsInterpolation(G.Tokens.vertex)
    uv=G.PrimvarsAPI(obj).CreatePrimvar('st',typ.TexCoord2fArray,'vertex')
    uv.Set([(0.,0.),(1.,0.),(1.,1.),(0.,1.)])
    S.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
def install(a):
    root=ut.dest/(a.out+'_field.usdc')
    st=Usd.Stage.Open(str(root))
    mesh(st,a.albedo,a.emission,a.roughness)
    st.GetRootLayer().Save();st=None
    af=ut.dest/(a.out+'_audit.json')
    m=json.loads(af.read_text())
    m['sha256'][root.name]=ut.digest(root)
    m['surface']={n:ut.digest(ut.dest/n) for n in ['floor.png','mosaic.json']}
    m['post']=vars(a)
    af.write_text(json.dumps(m,indent=2))
    print('RECORDED',m['surface'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n,d in dict(field='origin',out='level',albedo=1.05,emission=.0,roughness=.605).items():p.add_argument('--'+n,default=d,type=type(d))
    p.add_argument('--hinges',action='store_true')
    a=p.parse_args()
    assert a.out!=a.field
    torch.set_num_threads(3)
    clean(a)
    ut.run(a.out)
    install(a)
