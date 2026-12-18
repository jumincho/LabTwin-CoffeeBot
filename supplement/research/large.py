from isaacsim import SimulationApp
from pathlib import Path
import os,json,numpy as np
from PIL import Image
w,h=1134,2016
mode=os.getenv('RENDER','PathTracing')
app=SimulationApp(dict(headless=True,width=w,height=h,renderer=mode,samples_per_pixel_per_frame=4,multi_gpu=False,enable_crashreporter=False,anti_aliasing=3))
def run():
    import omni.usd,omni.replicator.core as rep,carb
    from pxr import UsdGeom as G,UsdPhysics as P
    root=Path(__file__).resolve().parent
    folder=root/os.getenv('SRC','recon')
    if mode=='PathTracing':
        sets=carb.settings.get_settings()
        sets.set('/rtx/pathtracing/spp',4)
        sets.set('/rtx/pathtracing/totalSpp',112)
        sets.set('/rtx/pathtracing/maxBounces',2)
    for name in os.getenv('STAGES','Legacy.usda LabField.usdc').split():
        ctx=omni.usd.get_context()
        assert ctx.open_stage(str(folder/name))
        for _ in range(16):app.update()
        st=ctx.get_stage()
        print('STAGE',name,sum(ch.HasAPI(P.CollisionAPI) for ch in st.Traverse()))
        from isaacsim.core.api import World
        World.clear_instance()
        world=World(stage_units_in_meters=1.)
        world.reset()
        cams=[str(i.GetPath()) for i in st.Traverse() if i.IsA(G.Camera) and str(i.GetPath()).startswith('/Bench/C')]
        for key in cams:
            product=rep.create.render_product(key,(w,h))
            rgb=rep.AnnotatorRegistry.get_annotator('rgb')
            rgb.attach([product])
            for j in range(16):world.render()
            if mode=='RayTracedLighting':
                # Average independent RTX stochastic-transparency samples from a static camera.
                # This is restricted to still frames. No episode states are touched.
                frame=[]
                for _ in range(6):
                    world.render()
                    frame.append(np.array(rgb.get_data())[:,:,:3])
                a=np.rint(np.mean(frame,axis=0)).astype(np.uint8)
            else:
                a=np.array(rgb.get_data())[:,:,:3]
            print('PHOTO',name,key,a.mean(),a.std(),flush=True)
            Image.fromarray(a).save(folder/(('PT' if mode=='PathTracing' else 'Large')+name.split('.')[0]+key[-3:]+'.png'))
            rgb.detach([product]);product.destroy()
            for j in range(3):app.update()
try:run()
except Exception:
    import traceback
    traceback.print_exc()
app.close()
