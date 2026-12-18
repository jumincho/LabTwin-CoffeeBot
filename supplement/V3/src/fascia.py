"""Register real control legends to the measured sliding switch colliders.
Sample only the inside of the machine fascia. Preserve video frame provenance for each material.
"""
import json, numpy as np, hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[1]
path=base/'Twin/materials'
MACHINE='/World/Lab/Counter__Brew_counter/BREW_____machine'
bounds=(4.931,5.071,.966,1.099)
def bake():
    import cv2
    from scipy.interpolate import RBFInterpolator
    path.mkdir(exist_ok=True,parents=True)
    j=json.loads((base/'Twin/station.json').read_text())
    info=json.loads((base/'Twin/keys.json').read_text())
    xy=np.array(j['cad_local'])[:13,[0,2]]
    xy[:,0]+=5.001-xy[:4,0].mean();xy[:,1]+=.992-xy[[12,11],1].mean()
    xy[[12,11,8,5]]=np.array(info['locations'])[:,[0,2]]
    l,r,b,t=bounds
    xy[:4]=[[l,t],[r,t],[l,b],[r,b]]
    zi,xi=np.mgrid[t:b:512j,l:r:540j]
    print('controls',xy.round(4))
    out={}
    def read(fid):
        f=base/'records/field/native/images/video'/(fid+'.png')
        out[fid]=hashlib.sha256(f.read_bytes()).hexdigest()
        a=cv2.imread(str(f))
        assert a.shape==(1920,1080,3)
        return a
    def warp(name,frame,src,w,h):
        uv=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[0,h],[w,h]]),np.float32(src))
        img=cv2.warpPerspective(frame,uv,(w,h),flags=cv2.INTER_CUBIC+cv2.WARP_INVERSE_MAP)
        assert cv2.imwrite(str(path/(name+'.png')),img)
    img=read('2904')
    # Fit panel with soft internal constraints: real panel has a slight pitch relative to the case.
    def chart(fid):
        observed=np.array(j[fid]['observed'][:13],float)
        h=cv2.getPerspectiveTransform(np.float32(xy[:4]),np.float32(observed[:4]))
        def mapping(x):
            return cv2.perspectiveTransform(x[None],h)[0]
        m=RBFInterpolator((xy-xy[0])*1000,observed-mapping(xy),smoothing=22.)
        flat=np.stack([xi,zi],-1).reshape(-1,2)
        uv=(mapping(flat)+m((flat-xy[0])*1000)).reshape(*xi.shape,2).astype('float32')
        assert np.isfinite(uv).all()
        return cv2.remap(read(fid),uv,None,cv2.INTER_CUBIC)
    a=chart('2904');b=chart('2412')
    # Reproject the two sharpest front views into panel UVs and reject glare from the frame with a visible reflection.
    blend=np.minimum(b.astype('float32')*1.125,a.astype('float32')*1.08)
    avg=.72*a+.22*blend+.06*b
    # The selected LEDs are represented by emissive geometry, driven by the logged brew state.
    lum=avg.mean(axis=2)
    lmask=(lum>109)&(lum>cv2.GaussianBlur(lum,(0,0),18)*2.1)
    regions=(((zi>1.038)&(zi<1.05)&(xi>4.97)&(xi<5.0))|
        ((zi<1.009)&(zi>.997)&(xi>5.002))|
        ((zi>1.012)&(zi<1.025)&(xi>4.984)&(xi<5.012)))
    mask=cv2.dilate(np.uint8(lmask&regions),np.ones((7,7),np.uint8))
    c=cv2.inpaint(np.uint8(np.clip(avg,0,255)),mask,6,cv2.INPAINT_NS)
    assert cv2.imwrite(str(path/'fascia.png'),c)
    warp('brand',img,[[705,665],[793,645],[705,707],[793,689]],300,126)
    warp('logo',img,[[486,841],[594,841],[486,865],[594,865]],324,72)
    out.update(bounds=bounds,uv=xy.tolist(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.glob('*.png'))})
    (path/'machine.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':bake()
def finish(st,key,image,roughness=.25,reflection=.28,emit=.0):
    from pxr import UsdShade as S,Gf,Sdf
    m=S.Material.Define(st,'/World/SurveyLooks/'+key);ty=Sdf.ValueTypeNames
    surf=S.Shader.Define(st,m.GetPath().AppendChild('Surface'));surf.CreateIdAttr('UsdPreviewSurface')
    m.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),'surface')
    for prop,val in [('metallic',reflection),('roughness',roughness),('ior',1.44)]:
        surf.CreateInput(prop,ty.Float).Set(val)
    if image is not None:
        file=path/(image+'.png')
        assert file.is_file()
        reader=S.Shader.Define(st,m.GetPath().AppendChild('Reader'));reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',ty.String).Set('st')
        tex=S.Shader.Define(st,m.GetPath().AppendChild('Texture'));tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',ty.Asset).Set(Sdf.AssetPath(str(file) if st.GetEditTarget().GetLayer().anonymous else '../Twin/materials/'+file.name))
        tex.CreateInput('sourceColorSpace',ty.Token).Set('sRGB')
        tex.CreateInput('st',ty.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        tex.CreateInput('scale',ty.Float4).Set(Gf.Vec4f(1.1,1.1,1.1,1.))
        surf.CreateInput('diffuseColor',ty.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
    else:
        surf.CreateInput('diffuseColor',ty.Color3f).Set(Gf.Vec3f(.018,.018,.021))
        surf.CreateInput('emissiveColor',ty.Color3f).Set(Gf.Vec3f(emit,emit,emit*.91))
    return m
def rect(st,route,l,r,b,t,y,m,area=None):
    from pxr import UsdShade as S,UsdGeom as G,Sdf,Gf
    g=G.Mesh.Define(st,route)
    g.CreatePointsAttr([(l,y,b),(r,y,b),(r,y,t),(l,y,t)])
    g.CreateExtentAttr([(l,y,b),(r,y,t)])
    g.CreateFaceVertexCountsAttr([4]);g.CreateFaceVertexIndicesAttr([0,1,2,3])
    g.CreateSubdivisionSchemeAttr('none')
    if area is not None:
        u,v,p,q=area
        coords=[(u,p),(v,p),(v,q),(u,q)]
    else:coords=[(0.,0.),(1.,0.),(1.,1.),(0.,1.)]
    G.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.vertex).Set(coords)
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
    return g

class Tactile:
    def __init__(self,st):
        from pxr import Usd,UsdGeom as G,UsdShade as S,Gf,Sdf
        info=json.loads((base/'Twin/keys.json').read_text())
        case=st.GetPrimAtPath(MACHINE+'/Casework')
        assert case
        for p in case.GetChildren():
            if p.GetName().startswith(('Drink_icon','Drink_selection','Secondary_key','Side_print','Recess_','Beans','Service_light','Cup_tray','Dial_caption','Trim_lettering')):
                p.SetActive(False)
        l,r,b,t=bounds
        front=finish(st,'Panel','fascia',.23,.05)
        keylook=finish(st,'Keys','fascia',.21,.06)
        shell=finish(st,'KeyFrames',None,.24,.6)
        rect(st,'/World/Controls/Glass',l,r,b,t,11.0266,front)
        rect(st,'/World/Controls/Manufacturer',4.970,5.032,.949,.963,11.0262,finish(st,'Badge','logo',.28,.2))
        rect(st,'/World/Controls/Model',5.082,5.119,1.033,1.049,11.0283,finish(st,'Model','brand',.41,.15))
        for i,(key,(x,y,z)) in enumerate(zip(info['names'],info['locations'])):
            route=MACHINE+f'/KEY_{i+1}_____'+key
            p=st.GetPrimAtPath(route)
            for q in p.GetChildren():q.SetActive(False)
            xr=p.GetAttribute('xformOp:translate');old=xr.Get()
            mat=G.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            xr.Set(old+Gf.Vec3d(x,y,z)-mat.ExtractTranslation())
            w=info['width_mm']*.0005;h=info['height_mm']*.0005
            g=G.Cube.Define(st,route+'/Slide')
            g.CreateSizeAttr(1.)
            g.AddScaleOp().Set(Gf.Vec3f(2*w,.012,2*h))
            S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(shell)
            uv=[(x-w-l)/(r-l),(x+w-l)/(r-l),(z-h-b)/(t-b),(z+h-b)/(t-b)]
            rect(st,route+'/Label',-w,w,-h,h,-.00612,keylook,uv)
        self.lamps=[]
        m=finish(st,'Letters',None,.28,.1,5.2)
        for i,(x,y,z,level) in enumerate([(5.049,11.0117,1.0001,1),(5.017,11.0117,1.0001,4),
                                       (4.993,11.0262,1.020,5),(5.003,11.0262,1.020,5),(4.984,11.0262,1.045,6)]):
            path='/World/Controls/'
            if i<2:
                path=MACHINE+f'/KEY_{i+1}_____'+info['names'][i]+'/'
                x0,y0,z0=info['locations'][i];x-=x0;y-=y0;z-=z0
            w=.002 if i in (2,3) else .0032
            g=rect(st,path+'LED'+str(i),x-w,x+w,z-.00065,z+.00065,y,m)
            attr=g.CreateVisibilityAttr('invisible')
            self.lamps.append((attr,level))
        self.level=None
    def set_state(self,stage):
        if stage==self.level:return
        self.level=stage
        for attr,t in self.lamps:attr.Set('inherited' if stage>=t else 'invisible')
