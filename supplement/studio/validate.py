"""PhysX support checks. Only adds transient test bodies in memory."""
import os,traceback,json
from pathlib import Path
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,width=1280,height=800,renderer='RayTracedLighting',multi_gpu=False,enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=2))
base=Path(__file__).resolve().parent
name=os.getenv("STAGE","CoffeeLab.usdc")
def main():
    import omni.usd
    from pxr import UsdGeom as G,Gf,UsdPhysics as P,UsdUtils,Usd
    from isaacsim.core.api import World
    path=str(base/name)
    ctx=omni.usd.get_context()
    assert ctx.open_stage(path)
    for _ in range(8):app.update()
    st=ctx.get_stage()
    assert G.GetStageUpAxis(st)=='Z' and G.GetStageMetersPerUnit(st)==1.
    assert UsdUtils.ComputeAllDependencies(path)[2]==[]
    count=sum(1 for p in st.Traverse() if p.HasAPI(P.CollisionAPI))
    survey=name=='CoffeeLab.usdc'
    tests={'aisle':(1.28,4.29,0.),'counter':(4.56,11.07,.737 if survey else .740),'desk':(3.32,.612,.736 if survey else .740)}
    cubes={}
    for key,(x,y,top) in tests.items():
        g=G.Cube.Define(st,'/Probe/'+key)
        g.CreateSizeAttr(.07)
        g.AddTranslateOp().Set(Gf.Vec3d(x,y,top+.36))
        P.CollisionAPI.Apply(g.GetPrim())
        P.RigidBodyAPI.Apply(g.GetPrim())
        P.MassAPI.Apply(g.GetPrim()).CreateMassAttr(.12)
        cubes[key]=g
    world=World(stage_units_in_meters=1.,physics_dt=1/60.)
    world.reset()
    for i in range(150):world.step(render=False)
    world.render()
    result={'stage':name,'colliders':count,'height_m':{}}
    for k,g in cubes.items():
        pos=g.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        expected=tests[k][2]+.035
        print('DROP',name,k,pos,expected,flush=True)
        result['height_m'][k]={'expected':expected,'observed':float(pos[2])}
        assert abs(pos[2]-expected)<.006
    (base/(name[:-5]+'_test.json')).write_text(json.dumps(result,indent=2))
    print('PHYSICS_OK',flush=True)
try:main()
except Exception:traceback.print_exc();app.close();raise
app.close()
