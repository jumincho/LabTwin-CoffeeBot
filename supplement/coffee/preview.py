"""Headless NVIDIA Isaac Sim rendering. Run from the experiment root via ./run.sh."""
import os,sys,json,traceback
from pathlib import Path
from isaacsim import SimulationApp
base=Path(__file__).resolve().parent
views=['Start','Counter']
sel=os.getenv('VIEWS','').split()
width=int(os.getenv('WIDTH','1280'))
height=width*5//8
mode=os.getenv('MODE','RayTracedLighting')
app=SimulationApp(dict(headless=True,width=width,height=height,renderer=mode,multi_gpu=False,enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=2))
def main():
    import omni.usd,omni.replicator.core as rep,carb
    from PIL import Image
    import numpy as np
    from pxr import UsdGeom as G,Gf,UsdPhysics as P
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(base/'CoffeeDelivery.usda'))
    for i in range(8):app.update()
    stage=ctx.get_stage()
    print('SCENE',sum(1 for p in stage.Traverse() if p.IsA(G.Mesh)),sum(1 for p in stage.Traverse() if p.HasAPI(P.CollisionAPI)),flush=True)
    from isaacsim.core.api import World
    world=World(stage_units_in_meters=1.)
    world.reset()
    for _ in range(60):world.step(render=False)
    print('WORLD READY',flush=True)
    out=base/os.getenv('OUT','renders');out.mkdir(exist_ok=True)
    for name in views:
        if name.startswith('P'):continue
        if sel and name[:2] not in sel:continue
        if name[:2] in ('09','10'):
            for key in ['Ceiling','Shell/Walls','Shell/West','Shell/South']:
                p=stage.GetPrimAtPath('/Lab/'+key)
                if p:G.Imageable(p).MakeInvisible()
        if name[:2]=='10':
            for key in ['Shell/West','Shell/South','Shell/Walls']:
                p=stage.GetPrimAtPath('/Lab/'+key)
                if p:G.Imageable(p).MakeVisible()
        product=rep.create.render_product('/World/'+name,(width,height))
        rgb=rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([product])
        for i in range(int(os.getenv('FRAMES','30'))):
            if i % 5 ==0:print('FRAME',name,i,flush=True)
            world.render()
        a=np.asarray(rgb.get_data()).copy()
        print('SHOT',name,a.shape,a[:,:,:3].mean(),a[:,:,:3].std(),flush=True)
        assert a.shape[:2]==(height,width) and a[:,:,:3].std()>3
        Image.fromarray(a[:,:,:3]).save(out/(name+'.png'))
        rgb.detach([product]);product.destroy()
        for i in range(3):world.render()
    print('RENDER_OK',flush=True)
try:main()
except Exception:traceback.print_exc();app.close();raise
app.close()
