from isaacsim import SimulationApp
from pathlib import Path
app=SimulationApp(dict(headless=True,multi_gpu=False,enable_crashreporter=False))
import traceback
try:
    import omni.usd, omni.replicator.core as rep
    from pxr import UsdPhysics as P, UsdGeom as G
    from isaacsim.core.api import World
    import numpy as np
    from PIL import Image
    root=Path(__file__).resolve().parent/'hq'
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(root/'Compound.usdc'))
    for _ in range(10):app.update()
    st=ctx.get_stage()
    count=sum(p.HasAPI(P.CollisionAPI) for p in st.Traverse())
    assert count==166
    b=G.Sphere.Define(st,'/Bench/DropTest')
    b.CreateRadiusAttr(.04);tr=b.AddTranslateOp()
    tr.Set((1.55,5.66,1.05));P.RigidBodyAPI.Apply(b.GetPrim());P.CollisionAPI.Apply(b.GetPrim())
    P.MassAPI.Apply(b.GetPrim()).CreateMassAttr(.15)
    world=World(stage_units_in_meters=1.)
    world.reset()
    for i in range(150):world.step(render=False)
    z=float(tr.Get()[2]);print('DROP',z,flush=True)
    assert abs(z-.04)<.01
    product=rep.create.render_product('/Bench/C038',(756,1344))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
    for j in range(50):world.render()
    im=np.asarray(rgb.get_data())[:,:,:3].copy()
    assert im.std()>10
    Image.fromarray(im).save(root/'CompoundTest.png')
    print('VERIFIED',count,im.shape,z,flush=True)
except Exception:traceback.print_exc()
app.close()
