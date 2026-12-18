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
s=stage('BrewBot.usda','/jetbot')
s.GetDefaultPrim().GetReferences().AddReference('./jet/jetbot.usda')
body='/jetbot/chassis'
s.GetDefaultPrim().RemoveAPI(P.ArticulationRootAPI)
P.ArticulationRootAPI.Apply(s.GetPrimAtPath(body))
s.GetDefaultPrim().RemoveAppliedSchema('PhysxArticulationAPI')
s.GetPrimAtPath(body).AddAppliedSchema('PhysxArticulationAPI')
s.GetPrimAtPath(body).CreateAttribute('physxArticulation:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(32)
# Low-mounted counterweight. Finger, tray and rail masses are approximate.
P.MassAPI(s.GetPrimAtPath(body)).CreateMassAttr(3.2)
shape(body+'/Anchor',(-.024,0,.099),(.111,.108,.017),ink)
for i,y in enumerate([-.044,.044]):
    shape(body+'/Column'+str(i),(-.057,y,.366),(.018,.014,.536),steel)
    shape(body+'/Guide'+str(i),(-.057,y,.353),(.021,.017,.435),ink)
shape(body+'/Top',(-.057,0,.637),(.025,.108,.018),teal)
lift='/jetbot/Lift'
link(lift,(0,0,.278),.065)
slide(body,lift,'Z',(0,0,.278),.51,1650,29)
shape(lift+'/Carriage',(-.057,0,0),(.035,.109,.039),teal)
shape(lift+'/Slide',(-.057,0,-.096),(.012,.023,.195),steel)
shape(lift+'/Bridge',(-.049,0,.086),(.025,.026,.208),ink)
shape(lift+'/Head',(-.047,0,.187),(.038,.106,.027),steel)
tray='/jetbot/Tray'
link(tray,(0,0,.278),.140)
slide(lift,tray,'X',(0,0,0),.424,1200,25)
shape(tray+'/Plate',(0,0,0),(.082,.079,.006),teal,True)
shape(tray+'/Rail',(-.065,0,0),(.062,.015,.006),steel)
shape(tray+'/Foot',(0,0,.005),(.031,.004),cream)
# Open cup wall with separate inner and outer surfaces.
pts=[];fv=[];fc=[]
for r,h in [(.032,.004),(.032,.063),(.031,.063),(.031,.006)]:
    for i in range(64):
        a=i*math.pi/32;pts.append((r*math.cos(a),r*math.sin(a),h))
for layer in range(3):
    for i in range(64):
        j=layer*64+i;k=layer*64+(i+1)%64
        fc.append(4);fv.extend([j,k,k+64,j+64])
cup=G.Mesh.Define(s,tray+'/Cup')
cup.CreatePointsAttr(pts);cup.CreateFaceVertexCountsAttr(fc);cup.CreateFaceVertexIndicesAttr(fv)
cup.CreateSubdivisionSchemeAttr('none');color(cup,cream)
shape(tray+'/Load',(0,0,.034),(.032,.057),None,True)
for i,y in enumerate([.032,-.022]):
    f='/jetbot/'+['Select','Brew'][i]
    link(f,(.045,y,.465),.014)
    slide(lift,f,'X',(.045,y,.187),.349,230,4.)
    shape(f+'/Rod',(-.04,0,0),(.073,.01,.01),steel)
    shape(f+'/Tip',(0,0,0),(.007,),[teal,'f78a36'][i],True)
s.GetRootLayer().Save()
s=stage('Switches.usda','/Panel')
P.ArticulationRootAPI.Apply(s.GetDefaultPrim())
root='/Panel/Base'
link(root,(0,0,0),1)
joint=P.FixedJoint.Define(s,'/Panel/Anchor')
joint.CreateBody1Rel().SetTargets([root])
shape(root+'/Bezel',(0,.011,0),(.101,.007,.042),ink)
for i,x in enumerate([-.032,.022]):
    p='/Panel/'+['Select','Brew'][i]
    link(p,(x,0,0),.012)
    slide(root,p,'Y',(x,0,0),.013,23,1.1)
    shape(p+'/Key',(0,0,0),(.029,.012,.031),[teal,'ef8032'][i],True)
    shape(p+'/Icon',(0,-.0063,0),(.011,.001,.003),cream)
s.GetRootLayer().Save()
lab=Path('../studio/BrewLab.usdc')
original=Usd.Stage.Open(str(lab))
s=stage('BrewFloor.usdc','/Lab')
count=0
for p in original.Traverse():
    if p.HasAPI(P.CollisionAPI):
        Sdf.CopySpec(original.GetRootLayer(),p.GetPath(),s.GetRootLayer(),Sdf.Path('/Lab/box%d'%count))
        count+=1
s.GetRootLayer().Save()
s=stage('BrewRoom.usda','/Lab')
s.GetDefaultPrim().GetReferences().AddReference('../studio/BrewLab.usdc')
s.OverridePrim('/Lab/Physics').SetActive(False)
s.GetRootLayer().Save()
s=stage('BrewDelivery.usda','/World')
for name,ref,pos,yaw in [('Lab','../studio/BrewLab.usdc',(0,0,0),0),('Robot','./BrewBot.usda',(5.001,10.649,.034),90),('Panel','./Switches.usda',(5.001,11.018,.992),0)]:
    prim=G.Xform.Define(s,'/World/'+name)
    prim.GetPrim().GetReferences().AddReference(ref)
    prim.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw:prim.AddRotateZOp().Set(float(yaw))
s.GetRootLayer().Save()
print('BREW_READY',count)
