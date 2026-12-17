"""Author a portable, time-sampled visualization of the measured link poses and hand plan."""
import os,math
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf,Sdf,Vt
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d as smooth
os.chdir(Path(__file__).resolve().parent)
tag=os.getenv('TAKE','run')
rec=np.load(tag+'.npz')
drink=rec
prep=np.load('recipe.npz')
poses=rec['poses'];N=len(poses)
names=list(rec['names'])
switch=rec['switch'].astype(float)
st=Usd.Stage.CreateNew(tag+'.usdc')
st.SetDefaultPrim(G.Xform.Define(st,'/World').GetPrim())
G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.)
st.SetTimeCodesPerSecond(50);st.SetFramesPerSecond(25)
st.SetStartTimeCode(0);st.SetEndTimeCode(N-1)
for name,ref in [('Room','../coffee/BrewRoom.usda'),('G1','./g1_minimal.usd'),('Keys','./Controls.usda')]:
    g=G.Xform.Define(st,'/World/'+name)
    g.GetPrim().GetReferences().AddReference(ref)
    if name=='Keys':g.AddTranslateOp().Set(Gf.Vec3d(5.001,11.018,.992))
for p in list(st.Traverse()):
    if p.IsA(P.Joint):p.SetActive(False)
    if p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    if p.HasAPI(P.ArticulationRootAPI):p.RemoveAPI(P.ArticulationRootAPI)
    if p.HasAPI(P.CollisionAPI):P.CollisionAPI(p).CreateCollisionEnabledAttr(False)
def paint(g,hex):
    c=tuple((int(hex[i:i+2],16)/255.)**2.2 for i in (0,2,4))
    m=S.Material.Define(st,'/World/Materials/M'+hex)
    sh=S.Shader.Define(st,str(m.GetPath())+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c))
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.43)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
mug=G.Xform.Define(st,'/World/Mug')
mt=mug.AddTranslateOp();my=mug.AddRotateZOp()
circle=np.stack([np.cos(np.arange(64)*np.pi/32),np.sin(np.arange(64)*np.pi/32)],1)
def lathe(name,profile,col):
    g=G.Mesh.Define(st,'/World/Mug/'+name)
    pts=[];fc=[];fv=[]
    for k,(r,z) in enumerate(profile):
        for j,(x,y) in enumerate(circle):
            pts.append((x*r,y*r,z))
            if k:
                a=64*(k-1)+j;b=64*(k-1)+(j+1)%64
                fc.append(4);fv.extend([a,b,b+64,a+64])
    g.CreateFaceVertexCountsAttr(fc);g.CreateFaceVertexIndicesAttr(fv)
    g.CreatePointsAttr(pts);g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True);paint(g,col)
lathe('Porcelain',[(0.,-.032),(.032,-.032),(.034,-.029),(.034,.031),(.033,.032),(.031,.031),(.031,-.028),(0,-.028)],'fff2d8')
lathe('Band',[(.0341,-.019),(.0341,-.005)],'138880')
def rod(name,p1,p2,r):
    g=G.Cylinder.Define(st,'/World/Mug/'+name)
    g.CreateHeightAttr(float(np.linalg.norm(p2-p1))+.002)
    g.CreateRadiusAttr(r);g.AddTranslateOp().Set(Gf.Vec3d(*((p1+p2)/2)))
    g.AddOrientOp(precision=G.PrecisionDouble if hasattr(G,'PrecisionDouble') else G.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*(p2-p1))).GetQuat())
    paint(g,'148880')
path=np.array([[-.032,0,.025],[-.063,0,.025],[-.07,0,.018],[-.07,0,-.018],[-.063,0,-.025],[-.032,0,-.025]])
for i in range(5):rod('Handle'+str(i),path[i],path[i+1],.005)
liquid=G.Mesh.Define(st,'/World/Mug/Coffee')
liquid.CreateSubdivisionSchemeAttr('none');liquid.CreateDoubleSidedAttr(True)
liquid.CreateFaceVertexCountsAttr([3]*64)
liquid.CreateFaceVertexIndicesAttr([v for j in range(64) for v in [0,1+j,1+(j+1)%64]])
paint(liquid,'632913')
flows=[]
for i in range(2):
    g=G.Cylinder.Define(st,'/World/Flow'+str(i))
    g.CreateHeightAttr(1);g.CreateRadiusAttr(.0022);paint(g,'88411a')
    flows.append((g,g.AddTranslateOp(),g.AddScaleOp(),i))
ops=[]
for j,name in enumerate(names):
    p=st.GetPrimAtPath('/World/G1/'+name)
    ops.append((p.GetAttribute('xformOp:translate'),p.GetAttribute('xformOp:orient')))
from recipe import KEYS,sequence
keys=[st.GetPrimAtPath('/World/Keys/'+k).GetAttribute('xformOp:translate') for k,x,z in KEYS]
def prim(path,xyz,sz,col):
    g=G.Cube.Define(st,path)
    g.CreateSizeAttr(1.)
    g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    g.AddScaleOp().Set(Gf.Vec3f(*sz));paint(g,col)
    return g
def instance(path,col):
    g=G.Xform.Define(st,path)
    g.AddRotateZOp().Set(90.)
    for name in ['Porcelain','Band']+['Handle'+str(i) for i in range(5)]:
        c=st.OverridePrim(path+'/'+name)
        c.GetReferences().AddInternalReference('/World/Mug/'+name)
        if name!='Porcelain':paint(G.Mesh(c),col)
    op=g.AddTranslateOp()
    g.SetXformOpOrder([op,g.GetOrderedXformOps()[0]])
    return op
used=instance('/World/Used','9b6540')
rinse=instance('/World/Rinse','308ccb')
def pool(name,col):
    a=G.Cylinder.Define(st,'/World/'+name+'/Pool')
    a.CreateHeightAttr(.001);a.CreateRadiusAttr(.0309);paint(a,col)
    return a.AddTranslateOp()
pool('Used','7a4423').Set(Gf.Vec3d(0,0,-.006))
water=pool('Rinse','96c4ce')
streams=[]
for j in [-1,1]:
    g=G.Cylinder.Define(st,'/World/Rinsing'+str(j+2))
    g.CreateHeightAttr(.077);g.CreateRadiusAttr(.0026);paint(g,'9acfe1')
    g.AddTranslateOp().Set(Gf.Vec3d(5.001+j*.012,11.057,.837))
    streams.append(g)
lights=[prim('/World/Indicator'+str(j),(5.001+x,11.013,1.011+z),(.019,.003,.003),'a4ffbd') for j,(n,x,z) in enumerate(KEYS)]
# Lift-off cover and a shallow bed of beans, visually approximated.
lid=G.Xform.Define(st,'/World/Lid')
lt=lid.AddTranslateOp()
prim('/World/Lid/Cover',(0,.108,0),(.207,.231,.014),'22242a')
prim('/World/Lid/Grip',(0,0,.009),(.070,.024,.017),'414549')
prim('/World/Hopper',(5.,11.216,1.135),(.202,.137,.008),'181820')
rng=np.random.default_rng(7)
for j in range(95):
    a=G.Sphere.Define(st,'/World/Beans/B'+str(j));a.CreateRadiusAttr(.006)
    a.AddTranslateOp().Set(Gf.Vec3d(5.+rng.uniform(-.087,.087),11.21+rng.uniform(-.054,.054),1.142))
    a.AddScaleOp().Set(Gf.Vec3f(1.3,1.,.73));paint(a,['794220','52280e','98522c'][j%3])
cam=G.Camera.Define(st,'/World/Film')
cam.CreateHorizontalApertureAttr(36.)
cam.CreateVerticalApertureAttr(20.25)
cam.CreateClippingRangeAttr(Gf.Vec2f(.012,150))
ct=cam.AddTransformOp()
track=smooth(poses[:,0,:3],10,axis=0)
yaw=smooth(np.unwrap(R.from_quat(poses[:,0,3:]).as_euler('xyz')[:,2]),15)
cups,head,waves=drink['cup'],drink['yaw'],drink['wave']
cuts=[0,2.25,4.0,5.6,8.03,10.4,14.8,19.6,24.2,29.8,34.1,38.8]
def camera(i):
    t=rec_step[i]/50;x,y,z=track[i];a=yaw[i];d=np.array([np.cos(a),np.sin(a),0.]);right=np.array([np.sin(a),-np.cos(a),0.])
    if os.getenv('MATCH') and tag in ('blind','careful'):return (.79,7.70,2.045),(2.225,6.637,.76),33
    if t<1.85:return (6.78,9.61,1.46),(4.81,10.74,.719),30
    if t<6.42:return (5.49,10.54,1.23),(4.93,10.97,.85),33
    if t<10.67:return (4.69,10.56,1.293),(4.94,11.012,.855),30
    if t<13.4:return (5.49,10.715,1.24),(5.035,10.999,1.012),49
    if t<17.9:return (5.43,10.95,1.65),(5.,11.148,1.14),37
    if t<19.15:return (5.19,10.89,.915),(5.,11.045,.846),46
    if t<22.5:return (5.57,10.46,1.34),(5.041,10.95,.883),32
    if t<27:return (5.34,10.57,1.22),(4.947,11.,.837),33
    if t<31.8:return (5.36,10.72,1.426),(5.063,11.,.84),29
    if t<35.96:return (4.719,10.615,1.155),(4.988,10.993,1.026),56
    if t<37.98:return (5.395,10.686,1.28),(4.979,11.,1.038),60
    if t<41.35:return (4.80,10.885,.915),(5.,11.038,.844),44
    if t<43.68:return (5.48,10.752,1.046),(5.,10.956,.85),45
    if tag in ('ablated','v2') and 43.68<t<56.5:
        return (6.69,9.69,1.32),(5.003,10.49,.852),47
    if t<48.6:return (6.74,9.83,1.26),(5.,10.54,.74),27
    if t<54.6:return (4.52,7.78,1.3),(x,y,.772),max(14,min(31,(y-7.78)*12))
    if traffic:
        if t<57.5:return (1.08,5.57,1.42),(x,y,.79),max(14,min(33,np.hypot(x-1.08,y-5.57)*13))
        if tag in ('rush','slip'):
            if y>6.42:return (3.32,5.225,2.095),(1.69,6.976,.948),18
            if y>3.51:return (.455,3.4,2.465),(1.47,4.676,.524),22
        if y>5.88:return (.95,4.61,2.12),(2.34,6.73,.83),21
        if y>3.42:return (x,y,1.49)-d*1.46+right*.18,(x,y,.73),21
        if y>2.24:return (.35,1.10,1.05),(x,y,.74),max(13,min(29,np.hypot(x-.52,y-1.46)*13))
        if i<approach-48:return (.59,.87,2.08),(2.26,1.85,.692),20
    else:
        if t<62.4:return (1.08,5.57,1.27),(x,y,.79),max(14,min(33,np.hypot(x-1.08,y-5.57)*13))
        if t<68.5:return (x,y,1.49)-d*1.46+right*.18,(x,y,.73),21
        if t<75.1:return (.35,1.10,1.05),(x,y,.74),max(13,min(29,np.hypot(x-.52,y-1.46)*13))
        if i<approach-48:return (1.04,3.69,1.41),(x,y,.74),max(15,min(32,np.hypot(x-1.04,y-3.69)*14))
    if i<lower+42:return (4.225,2.005,1.335),(3.064,1.12,.799),26
    if i<lift+42:return (2.42,.945,1.035),(2.941,.733,.794),43
    return (2.18,1.44,1.425),(3.04,.728,.884),30
rec_step=rec['step'];idx=np.minimum(2113,rec_step)
extras=prep['extras'][idx];objects=prep['objects'][idx]
cups[rec_step<1533]=objects[rec_step<1533,2]+np.array([0.,.07,0.])
ph=prep['drinks'][idx,0];fill=prep['drinks'][idx,1]
waves[rec_step<2114,0]=fill[rec_step<2114]*.052
approach,lower,lift=[np.flatnonzero(rec['stage']==j)[0] if (rec['stage']==j).any() else N+200 for j in (3,4,5)]
traffic=tag in ('social','rush','slip','careful','blind')
if traffic:
    from figures import people
    persons=people(st,paint,tag in ('rush','slip'),tag=='slip')
    scenario=rec['traffic']
for i in range(N):
    if traffic:persons(i,scenario[i])
    j0=int(rec_step[i])

    for (tr,ori),row in zip(ops,poses[i]):
        tr.Set(Gf.Vec3d(*row[:3]),i);ori.Set(Gf.Quatd(row[6],*row[3:6]),i)
    for j,k in enumerate(keys):
        k.Set(Gf.Vec3d(KEYS[j][1],switch[i,j],KEYS[j][2]),i)
        lights[j].GetVisibilityAttr().Set('inherited' if ph[i]>=j else 'invisible',i)
    for j,c in enumerate([used,rinse]):
        c.Set(Gf.Vec3d(*(objects[i,j]+[0,.07,0])),i)
    f=extras[i,0]
    water.Set(Gf.Vec3d(0,0,-.029+f*.028),i)
    for g in streams:g.GetVisibilityAttr().Set('inherited' if 0<f<1 else 'invisible',i)
    hpos=extras[i,2:5] if 748<=j0<=860 else [5.,11.06,1.155]
    lt.Set(Gf.Vec3d(*hpos),i)
    mt.Set(Gf.Vec3d(*cups[i]),i);my.Set(float(np.rad2deg(head[i])),i)
    h,rx,ry,loss=waves[i];a=head[i]
    rim=circle@np.array([rx*np.cos(a)+ry*np.sin(a),ry*np.cos(a)-rx*np.sin(a)])
    pts=np.column_stack([circle*.03098,np.clip(-.028+h+rim,-.028,.031)])
    liquid.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.vstack([[0,0,h-.028],pts]).astype('f')),i)
    liquid.GetVisibilityAttr().Set('inherited' if h>0 else 'invisible',i)
    for flow,tr,sc,j in flows:
        flow.GetVisibilityAttr().Set('inherited' if 0<fill[i]<1 else 'invisible',i)
        tr.Set(Gf.Vec3d(5.001+(.012 if j else -.012),11.057,(.876+.805+h)/2),i)
        sc.Set(Gf.Vec3f(1.,1.,.071-h),i)
    eye,at,f=camera(i)
    ct.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*at),Gf.Vec3d(0,0,1)).GetInverse(),i)
    cam.GetFocalLengthAttr().Set(float(f),i)
st.GetRootLayer().Save()
print('BAKED',tag,N)
