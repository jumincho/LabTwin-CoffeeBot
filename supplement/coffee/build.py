"""Create a Jetbot payload and two references to the Version B lab."""
from pathlib import Path
import os,json
from pxr import Usd,UsdGeom as G,UsdPhysics as P,UsdShade as S,Gf,Sdf
os.chdir(Path(__file__).resolve().parent)
def stage(name,root):
    s=Usd.Stage.CreateNew(name)
    G.SetStageUpAxis(s,G.Tokens.z)
    G.SetStageMetersPerUnit(s,1.)
    s.SetDefaultPrim(G.Xform.Define(s,root).GetPrim())
    return s
s=stage('Loaded.usda','/jetbot')
s.GetDefaultPrim().GetReferences().AddReference('./jet/jetbot.usda')
base='/jetbot/chassis'
P.MassAPI(s.GetPrimAtPath(base)).GetMassAttr().Set(2.12)
def prim(name,kind,pos,dims,col):
    g=kind.Define(s,base+'/'+name)
    g.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if kind==G.Cube:
        g.CreateSizeAttr(1.);g.AddScaleOp().Set(Gf.Vec3f(*dims))
    else:
        g.CreateRadiusAttr(dims[0]);g.CreateHeightAttr(dims[1])
    if col:
        c=tuple((int(col[i:i+2],16)/255.)**2.2 for i in (0,2,4))
        g.CreateDisplayColorAttr([c])
        m=S.Material.Define(s,'/jetbot/Paint/M'+col)
        sh=S.Shader.Define(s,m.GetPath().pathString+'/Surface')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c))
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.44)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
    else:
        g.CreateVisibilityAttr('invisible');P.CollisionAPI.Apply(g.GetPrim())
prim('Tray',G.Cube,(-.012,0,.095),(.108,.11,.012),'223139')
prim('Rim',G.Cylinder,(-.012,0,.107),(.044,.014),'0aada2')
prim('PaperCup',G.Cylinder,(-.012,0,.154),(.033,.098),'fff5dc')
prim('Sleeve',G.Cylinder,(-.012,0,.156),(.034,.045),'b66a32')
prim('Lid',G.Cylinder,(-.012,0,.205),(.037,.009),'372421')
prim('LidTop',G.Cylinder,(-.012,0,.212),(.033,.006),'372421')
prim('CupCollision',G.Cylinder,(-.012,0,.157),(.037,.116),None)
s.GetRootLayer().Save()
lab=Path('../studio/LabTwin.usdc')
full=Usd.Stage.Open(str(lab))
bounds=json.loads(Path('../studio/layout.json').read_text())['colliders']
s=stage('Obstacles.usdc','/Lab')
assert len(bounds)==sum(p.HasAPI(P.CollisionAPI) for p in full.Traverse())==57
for i,row in enumerate(bounds):
    p=full.GetPrimAtPath(row['path'])
    assert p.HasAPI(P.CollisionAPI)
    Sdf.CopySpec(full.GetRootLayer(),p.GetPath(),s.GetRootLayer(),Sdf.Path('/Lab/box%d'%i))
s.GetRootLayer().Save()
s=stage('CoffeeDelivery.usda','/World')
G.Xform.Define(s,'/World/Lab').GetPrim().GetReferences().AddReference('./'+str(lab))
robot=G.Xform.Define(s,'/World/Robot')
robot.GetPrim().GetReferences().AddReference('./Loaded.usda')
robot.AddTranslateOp().Set(Gf.Vec3d(4.94,10.48,.035))
robot.AddRotateZOp().Set(-130.)
for name,eye,at,f in [('Start',(4.39,9.98,.41),(4.94,10.48,.155),35),('Counter',(4.11,9.35,.58),(4.96,10.72,.523),28),
('Desk',(2.37,1.79,.5),(3.12,1.16,.21),32)]:
    cam=G.Camera.Define(s,'/World/'+name)
    cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(22.5);cam.CreateFocalLengthAttr(f)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*at),Gf.Vec3d(0,0,1)).GetInverse())
s.GetRootLayer().Save()
print('BUILT',len(bounds))
