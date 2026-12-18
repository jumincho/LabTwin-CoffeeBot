"""Build BrewBot, moving switch panel and a collision-corrected copy of LabTwin B."""
from pathlib import Path
import os,math,json
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf,Sdf
os.chdir(Path(__file__).resolve().parent)
def stage(name,root):
    s=Usd.Stage.CreateNew(name)
    G.SetStageUpAxis(s,G.Tokens.z)
    G.SetStageMetersPerUnit(s,1.)
    s.SetDefaultPrim(G.Xform.Define(s,root).GetPrim())
    return s
def color(g,col):
    c=tuple((int(col[i:i+2],16)/255.)**2.2 for i in (0,2,4))
    g.CreateDisplayColorAttr([c])
    m=S.Material.Define(s,s.GetDefaultPrim().GetPath().pathString+'/Colors/M'+col)
    sh=S.Shader.Define(s,m.GetPath().pathString+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c))
    sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.42)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
def shape(p,xyz,dims,col,solid=False):
    if len(dims)==3:
        g=G.Cube.Define(s,p)
        g.CreateSizeAttr(1.);g.AddScaleOp().Set(Gf.Vec3f(*dims))
    elif len(dims)==2:
        g=G.Cylinder.Define(s,p);g.CreateRadiusAttr(dims[0]);g.CreateHeightAttr(dims[1])
    else:
        g=G.Sphere.Define(s,p);g.CreateRadiusAttr(dims[0])
    op=g.AddTranslateOp();op.Set(Gf.Vec3d(*xyz))
    g.SetXformOpOrder([op]+g.GetOrderedXformOps()[:-1])
    if col:color(g,col)
    else:g.CreateVisibilityAttr('invisible')
    if solid:
        prim=g.GetPrim()
        P.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema('PhysxCollisionAPI')
        prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(.001)
        prim.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(0.)
    return g
def link(p,x,m):
    g=G.Xform.Define(s,p);g.AddTranslateOp().Set(Gf.Vec3d(*x))
    P.RigidBodyAPI.Apply(g.GetPrim())
    a=P.MassAPI.Apply(g.GetPrim())
    a.CreateMassAttr(m);a.CreateCenterOfMassAttr(Gf.Vec3f(0))
    a.CreateDiagonalInertiaAttr(Gf.Vec3f(m*.002))
    return g
def slide(parent,child,axis,xyz,limit,k,d):
    j=P.PrismaticJoint.Define(s,child+'_slide')
    if parent:j.CreateBody0Rel().SetTargets([parent])
    j.CreateBody1Rel().SetTargets([child])
    j.CreateLocalPos0Attr(Gf.Vec3f(*xyz));j.CreateAxisAttr(axis)
    j.CreateLowerLimitAttr(0);j.CreateUpperLimitAttr(limit)
    a=P.DriveAPI.Apply(j.GetPrim(),'linear')
    a.CreateStiffnessAttr(k);a.CreateDampingAttr(d);a.CreateTargetPositionAttr(0.)
    return j
teal='0eb3a1'; ink='202e39'; steel='afbfc3';cream='fff2dd'
s=stage('Controls.usda','/Panel')
P.ArticulationRootAPI.Apply(s.GetDefaultPrim())
root='/Panel/Base'
link(root,(0,0,0),1)
joint=P.FixedJoint.Define(s,'/Panel/Anchor')
joint.CreateBody1Rel().SetTargets([root])
from recipe import KEYS
shape(root+'/Bezel',(0,.016,.024),(.204,.006,.109),ink)
for i,(name,x,z) in enumerate(KEYS):
    p='/Panel/'+name
    link(p,(x,0,z),.012)
    slide(root,p,'Y',(x,0,z),.013,23,1.1)
    shape(p+'/Key',(0,0,0),(.030,.012,.028),['e45842','4384bf',teal,'ef9232'][i],True)
    def bar(j,x,z,w,h,angle=0):
        g=shape(p+'/Mark'+str(j),(x,-.0065,z),(w,.001,h),cream)
        if angle:g.AddRotateYOp().Set(float(angle))
    if i==0:
        for j in range(18):
            a=math.radians(42+276*j/17)
            bar(j,.007*math.sin(a),.007*math.cos(a),.002,.002)
        bar(22,0,.005,.002,.009)
    elif i==1:
        for k in [-1,1]:bar(k+1,-.006,0,.002,.011,k*45)
        for j in range(3):bar(4+j,.005,(j-1)*.006,.009,.002)
        bar(7,.009,.003,.002,.006);bar(8,.001,-.003,.002,.006)
    elif i==2:
        for j in range(2):bar(j,.009*j-.0045,0,.005,.012,-25)
    else:
        bar(1,0,-.006,.022,.002);bar(2,0,.001,.013,.009);bar(3,.008,.002,.005,.004)
s.GetRootLayer().Save()
