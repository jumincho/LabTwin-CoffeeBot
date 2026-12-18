"""Build an Isaac Sim stage from the supplied textured scan, in metres Z up.
Run with lab.zip and capture.json next to this script. No changes to source archive."""
import os,json,math
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import numpy as np
from pxr import Usd,UsdGeom as G, UsdShade as S, UsdLux,UsdPhysics as P,Gf,Sdf,Vt
os.chdir(Path(__file__).resolve().parent)
dir=Path('scan');dir.mkdir(exist_ok=True)
with ZipFile('lab.zip') as z:
    for k in z.namelist():
        if k.lower().endswith(('.mtl','.obj','.jpg')):
            (dir/Path(k).name).write_bytes(z.read(k))
maps={}
for l in (dir/'lab.mtl').read_text().splitlines():
    if l.startswith('newmtl '):key=l.split()[1]
    if l.startswith('map_Kd '):maps[key]=Path(l.split()[1]).name
vv=[];uv=[];ff=defaultdict(list)
for l in (dir/'lab.obj').read_text().splitlines():
    if l.startswith('v '):vv.append(l.split()[1:])
    if l.startswith('vt '):uv.append(l.split()[1:])
    if l.startswith('usemtl '):key=l.split()[1]
    if l.startswith('f '):ff[key].append(l[2:].replace('/',' '))
v=np.asarray(vv,dtype='f')[:,[2,0,1]]+[4.08,5.84,1.15]
uv=np.asarray(uv,dtype='f')
st=Usd.Stage.CreateNew('CoffeeLab.usdc')
G.SetStageMetersPerUnit(st,1.)
G.SetStageUpAxis(st,G.Tokens.z)
st.SetDefaultPrim(G.Xform.Define(st,'/Lab').GetPrim())
P.Scene.Define(st,'/Lab/Physics').CreateGravityMagnitudeAttr(9.81)
t=Sdf.ValueTypeNames
def sh(path,kind):
    o=S.Shader.Define(st,path);o.CreateIdAttr(kind);return o
def geo(p,pts,f):
    m=G.Mesh.Define(st,p)
    m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts,dtype='f')))
    m.CreateExtentAttr([Gf.Vec3f(*pts.min(0).tolist()),Gf.Vec3f(*pts.max(0).tolist())])
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,dtype='i')))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f,dtype='i').ravel()))
    return m
for k,rows in ff.items():
    f=np.fromstring(' '.join(rows),sep=' ',dtype=np.int32).reshape(-1,3,3)-1
    vp=f[:,:,0];tp=f[:,:,1]
    x,y,z=v[vp].mean(1).T
    ceiling=(z>2.41)
    near=((y<.22)|(x<.20))&~ceiling
    path='/Lab/Looks/'+k
    mat=S.Material.Define(st,path)
    pbr=sh(path+'/PBR','UsdPreviewSurface')
    rd=sh(path+'/Reader','UsdPrimvarReader_float2')
    rd.CreateInput('varname',t.String).Set('st')
    tex=sh(path+'/Color','UsdUVTexture')
    tex.CreateInput('file',t.Asset).Set(Sdf.AssetPath('./scan/'+maps[k]))
    tex.CreateInput('sourceColorSpace',t.Token).Set('sRGB')
    tex.CreateInput('st',t.Float2).ConnectToSource(rd.ConnectableAPI(),'result')
    tex.CreateInput('scale',t.Float4).Set(Gf.Vec4f(.79,.79,.79,1.))
    pbr.CreateInput('emissiveColor',t.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
    pbr.CreateInput('diffuseColor',t.Color3f).Set(Gf.Vec3f(0))
    pbr.CreateInput('roughness',t.Float).Set(1.)
    pbr.CreateInput('ior',t.Float).Set(1.01)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(),'surface')
    for part,mask in [('Ceiling/Original',ceiling),('Shell/West',near),('Survey',~ceiling&~near)]:
        if not mask.any():continue
        ids,rev=np.unique(vp[mask].ravel(),return_inverse=True)
        g=geo('/Lab/'+part+'/'+k,v[ids],rev.reshape(-1,3))
        G.PrimvarsAPI(g).CreatePrimvar('st',t.TexCoord2fArray,'faceVarying').Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv[tp[mask].ravel()])))
        S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
# Shadows and illumination for new robot geometry; scan already contains baked lighting
for i,(x,y) in enumerate([(1.85,1.7),(5.8,1.7),(2,5.6),(6.1,5.6),(2,9.63),(6.08,9.63)]):
    light=UsdLux.RectLight.Define(st,'/Lab/Lights/L'+str(i))
    light.AddTranslateOp().Set(Gf.Vec3d(x,y,2.44))
    light.CreateWidthAttr(1.6);light.CreateHeightAttr(1.45);light.CreateIntensityAttr(1740.)
bounds=[]
def proxy(name,x,y,w,d,h,a=0,z=0.):
    key='/Lab/Colliders/'+name
    g=G.Cube.Define(st,key)
    g.CreateSizeAttr(1.);g.CreateVisibilityAttr('invisible')
    g.AddTranslateOp().Set(Gf.Vec3d(x,y,z+h/2));g.AddRotateZOp().Set(float(a))
    g.AddScaleOp().Set(Gf.Vec3f(w,d,h));P.CollisionAPI.Apply(g.GetPrim())
    bounds.append(dict(path=key,center=[x,y,z+h/2],size=[w,d,h],yaw=a))
proxy('Floor',4,5.82,8.42,11.98,.1,z=-.10)
proxy('DoorWall',-.015,5.81,.19,11.66,2.68)
proxy('WindowWall',8.075,5.81,.16,11.65,2.68)
proxy('DeskWall',4,-.05,8.15,.14,2.68)
proxy('CoffeeWall',4,11.69,8.18,.15,2.68)
proxy('CoffeeCounter',3.59,11.28,3.65,.746,.737)
proxy('CoffeeMaker',4.99,11.176,.269,.455,.366,z=.737)
proxy('Cardboard',4.17,10.832,.42,.458,.45)
proxy('Shelf',.555,11.20,1.076,.826,1.83)
proxy('RearShelves',1.446,11.297,.737,.574,1.28)
proxy('Fridge',6.548,11.226,1.657,.82,1.85)
proxy('Television',.401,9.834,.55,1.814,1.91)
proxy('ScreenBase',.34,8.481,.54,1.06,.72)
proxy('MeetingTable',2.847,9.078,2.04,.991,.751,-3)
proxy('MeetingChair1',1.832,8.055,.57,.564,1.109,32)
proxy('MeetingChair2',3.096,8.374,.59,.565,1.047,-7)
proxy('RollingBoard',6.366,9.286,2.087,.549,1.8,2)
proxy('FoldedSeats',7.59,9.916,.744,1.713,1.10)
proxy('Storage',7.765,8.43,.516,1.1,1.172)
proxy('CoatRack',3.801,6.577,.538,1.203,1.612,-5)
proxy('IslandNorth',6.064,7.318,3.437,.634,1.22)
proxy('IslandSouth',5.12,6.345,2.089,.72,1.23)
proxy('MainDesks',4.453,3.3,4.953,1.583,1.189)
proxy('SouthDesks',4.758,.409,5.995,.795,.736)
proxy('Monitors',4.759,.354,5.953,.281,.592,z=.736)
proxy('PrinterShelf',.379,4.527,.49,1.483,.823)
proxy('BinRow',.332,5.719,.372,1.064,.628)
proxy('Column',.205,3.539,.516,.89,2.683)
proxy('WallStorage',.194,1.61,.31,1.588,1.156)
for i,(x,y) in enumerate([(2.077,1.00),(3.91,1.092),(5.451,1.001),(7.018,1.044),(2.938,2.24),(4.44,2.315),(6.041,2.18),(2.882,4.406),(4.547,4.373),(6.059,4.213),(5.401,5.949),(5.112,7.81),(6.717,7.806)]):
    proxy('Chair%02d'%i,x,y,.563,.549,1.07)
# Fill unsurveyed voids behind the original surface with simple support geometry.
for parent in ['Shell','Shell/West','Ceiling','Survey','Backing','Lights','Colliders','Cameras']:
    G.Xform.Define(st,'/Lab/'+parent)
G.Imageable(G.Xform.Define(st,'/Lab/Ceiling/Original')).MakeInvisible()
palette={}
def panel(name,x,y,z,w,d,h,col,zone='Backing'):
    p='/Lab/'+zone+'/'+name
    g=G.Cube.Define(st,p);g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(x,y,z));g.AddScaleOp().Set(Gf.Vec3f(w,d,h))
    if col not in palette:
        path='/Lab/Looks/Fill'+col
        mat=S.Material.Define(st,path);pb=sh(path+'/PBR','UsdPreviewSurface')
        c=np.array([int(col[i:i+2],16)/255 for i in (0,2,4)])
        pb.CreateInput('emissiveColor',t.Color3f).Set(Gf.Vec3f(*((c**2.2)*.80).tolist()))
        pb.CreateInput('diffuseColor',t.Color3f).Set(Gf.Vec3f(0))
        pb.CreateInput('ior',t.Float).Set(1.01)
        pb.CreateInput('roughness',t.Float).Set(1.)
        mat.CreateSurfaceOutput().ConnectToSource(pb.ConnectableAPI(),'surface')
        palette[col]=mat
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(palette[col])
panel('Deck',4.03,5.846,-.108,8.35,11.97,.09,'b8b5b3')
panel('Studio',4,5.8,-.445,120,120,.025,'23303c','Background')
panel('Roof',4,5.8,2.45,8.6,12.2,.055,'e1deda','Ceiling')
for i in range(14):
    panel('JointX'+str(i),.6*i,5.8,2.421,.004,12.2,.004,'c4c2bd','Ceiling')
for i in range(20):
    panel('JointY'+str(i),4,.6*i,2.421,8.5,.004,.004,'c4c2bd','Ceiling')
for i in range(3):
    for j in range(4):
        panel('L%d_%d'%(i,j),1.5+i*2.4,1.2+j*3.,2.415,.565,1.147,.012,'ffffff','Ceiling')
panel('Cabinet',6.62,11.534,.784,1.087,.17,1.554,'d6d6d5')
panel('West',-.147,5.81,1.29,.08,12.02,2.79,'e6e3dc','Shell/West')
panel('South',4,-.156,1.29,8.48,.08,2.79,'e3e0d9','Shell/West')
panel('East',8.231,5.82,1.29,.08,11.98,2.79,'c6ccc9')
panel('North',4,11.815,1.29,8.48,.072,2.79,'e3e0d9')
for i in range(4):
    xx=5.4+.746*i
    panel('Window'+str(i),xx,-.07,1.549,.747,.04,1.38,'a7bece','Shell/West')
    panel('Blind'+str(i),xx,-.035,1.939,.74,.026,.649,'d4d3d4','Shell/West')
    panel('Frame'+str(i),xx+.361,-.041,1.53,.04,.037,1.4,'434341','Shell/West')
panel('Door',-.012,6.99,1.02,.043,.975,2.04,'979797','Shell/West')
panel('Notice',.014,6.967,1.424,.009,.313,.437,'749bb6','Shell/West')
panel('Poster',.019,6.967,1.408,.009,.215,.066,'e9dddd','Shell/West')
panel('Bar',.038,6.99,.964,.034,.841,.031,'c8c9c8','Shell/West')
panel('SideMonitor',1.914,.457,1.067,.63,.034,.364,'212127')
panel('MonitorFoot',1.914,.42,.833,.054,.056,.218,'424349')
panel('SideDesk',1.943,.37,.708,1.276,.729,.036,'ebeae4')

capture=json.loads(Path('capture.json').read_text())
views={
"01_panorama":((2.815,7.336,1.535),(5.17,10.274,1.016),18),
"02_desks":((1.29,2.037,1.55),(4.29,.877,1.093),17),
"03_corridor":((1.197,4.56,1.52),(1.59,1.5,.818),18),
"04_delivery":((2.79,1.879,1.372),(3.44,.508,.955),29),
"05_pickup":((4.581,10.115,1.351),(4.873,11.22,.963),31),
"06_meeting":((4.715,10.433,1.496),(1.314,8.865,1.071),18),
"07_coats":((2.72,7.769,1.54),(4.54,5.875,1.081),17),
"08_entry":((2.54,7.367,1.506),(.214,5.67,1.008),18),
"09_overview":((-6.6,-1.52,16.35),(4.03,5.732,.63),30),
"10_plan":((4,5.81,20.8),(4,5.81,0),33)}
for n,cam in capture['poses'].items():
    if n.startswith('still'):
        name='P'+(n.split('468')[-1].split('.')[0].strip('_') or '00')
        views[name]=(cam['eye'],cam['at'],cam['focal'])
for name,(eye,at,f) in views.items():
    cam=G.Camera.Define(st,'/Lab/Cameras/C'+name)
    cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(48. if name.startswith('P') else 22.5);cam.CreateFocalLengthAttr(float(f))
    cam.CreateClippingRangeAttr(Gf.Vec2f(.018,1000))
    up=Gf.Vec3d(0,1,0) if name=='10_plan' else Gf.Vec3d(0,0,1)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*at),up).GetInverse())
st.GetRootLayer().Save()
Path('scan_layout.json').write_text(json.dumps(dict(size_estimate_m=[8,11.6,2.68],colliders=bounds,cameras=views,triangles=sum(len(a) for a in ff.values()),vertices=len(vv),uv=len(uv)),indent=2))
print('SCAN',len(vv),len(bounds),len(views))
