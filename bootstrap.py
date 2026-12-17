"""Build a small proxy environment and optionally fetch pinned NVIDIA assets."""
from pathlib import Path
import os,sys,urllib.request,hashlib,subprocess
from pxr import Usd,UsdGeom as G,Gf,UsdPhysics as P
B=Path(__file__).resolve().parent
os.chdir(B)
if '--assets' in sys.argv:
    base='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/'
    for path,digest in [('Robots/Unitree/G1/g1_minimal.usd','9dfe7a710aa791e49abf2d9ea74ad3163e291f02f21f59bda9bfcc40f3fab428'),
                        ('PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-G1_physx_none_rsl_rl.pt','6f74da5b8bee57b4038779e304e7f03232f3903a7bffe40c5b809548d33c4d98')]:
        dest=B/'g1'/Path(path).name
        data=dest.read_bytes() if dest.exists() else urllib.request.urlopen(base+path,timeout=90).read()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Unexpected asset revision '+path)
        if not dest.exists():dest.write_bytes(data)
Path('coffee').mkdir(exist_ok=True)
for visual in [False,True]:
    st=Usd.Stage.CreateNew('coffee/BrewRoom.usda' if visual else 'coffee/BrewFloor.usdc')
    p=G.Xform.Define(st,'/Lab');st.SetDefaultPrim(p.GetPrim());G.SetStageUpAxis(st,'Z');G.SetStageMetersPerUnit(st,1.)
    G.Xform.Define(st,'/Lab/Shell/Walls')
    G.Xform.Define(st,'/Lab/Seats/S04_Steelbook')
    def box(j,c,d,col=(.50,.53,.54)):
        g=G.Cube.Define(st,'/Lab/'+('Seats/S04_Steelbook/Seat' if j==23 and visual else 'box'+str(j)))
        g.CreateSizeAttr(1.);g.AddTranslateOp().Set(Gf.Vec3d(*c));g.AddScaleOp().Set(Gf.Vec3f(*d))
        g.CreateDisplayColorAttr([col])
        if not visual:P.CollisionAPI.Apply(g.GetPrim())
    box(0,(4,5.8,-.06),(8,11.6,.12))
    if not visual:box(1,(-.07,5.8,1.34),(.14,11.6,2.68))
    box(2,(3.42,.405,.37),(1.56,.74,.74),(.55,.33,.19))
    box(3,(4.6,11.25,.37),(1.8,.7,.74))
    box(4,(5.,11.27,.92),(.245,.30,.36),(.03,.03,.04))
    box(5,(5.,11.105,.77),(.222,.15,.055),(.12,.15,.16))
    box(23,(2.89,2.121,.48),(.616,.59,.10) if visual else (.616,.59,.96))
    if visual:
        box(6,(5.,11.1,1.015),(.25,.104,.151),(.06,.06,.06))
        from pxr import UsdLux
        UsdLux.DomeLight.Define(st,'/Lab/Light').CreateIntensityAttr(800.)
    st.GetRootLayer().Save()
for tool in ['panel','surface']:
    subprocess.run([sys.executable,'g1/'+tool+'.py'],check=True)
print('Built the proxy scene in coffee/.')
