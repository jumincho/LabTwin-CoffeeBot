"""Headless NVIDIA Isaac Sim rendering. Run from the experiment root via ./run.sh."""
import os,sys,json,traceback
from pathlib import Path
from isaacsim import SimulationApp
tag=os.getenv('TAKE','run')
base=Path(__file__).resolve().parent

sel=os.getenv('VIEWS','').split()
width=int(os.getenv('WIDTH','1280'))
height=width*9//16
mode=os.getenv('MODE','RayTracedLighting')
app=SimulationApp(dict(headless=True,width=width,height=height,renderer=mode,multi_gpu=False,enable_crashreporter=False,anti_aliasing=3,samples_per_pixel_per_frame=2))
def main():
    import omni.usd,omni.replicator.core as rep,carb
    from PIL import Image
    import numpy as np
    from pxr import UsdGeom as G,Gf,UsdPhysics as P
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(base/(tag+'.usdc')))
    for i in range(8):app.update()
    stage=ctx.get_stage()
    import omni.timeline
    from isaacsim.core.api import World
    from imageio_ffmpeg import write_frames
    world=World(stage_units_in_meters=1.)
    world.reset()
    tl=omni.timeline.get_timeline_interface()
    from pxr import Usd
    source=Usd.Stage.Open(str(base/(tag+'.usdc')))
    stage.SetEditTarget(stage.GetSessionLayer())
    attrs=[(a,stage.GetAttributeAtPath(a.GetPath())) for p in source.Traverse() for a in p.GetAttributes() if a.GetNumTimeSamples()>1]
    print('ATTRS',len(attrs))
    for a,b in attrs:b.Set(a.Get(0))
    out=base/(tag+'_frames');out.mkdir(exist_ok=True)
    product=rep.create.render_product('/World/Film',(width,height))
    rgb=rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach([product])
    proof=os.getenv('PROOF')
    end=int(stage.GetEndTimeCode())
    select=[40,224,486,640,804,914,1178,1510,1670,1760,1850,1960,2118,2180,2280,2410,2540,2680,2850,2990,3100,3290,3460,3610,3740,3890,3990,4050,4100,4150,4180,4210,4240,4260,4300,end-5]
    if tag!='run':select=[100,250,480,720]+list(range(850,1290,32))+[1380,1560,1770,1910]+list(range(2000,2500,40))+[end-170,end-100,end-40,end-4]
    if tag=='blind':select=[890,970,1020,1054,1090,1105,1118,1127,1134,1140,1150,1156]
    select=[x-x%2 for x in select]
    steps=[min(i,int(stage.GetEndTimeCode())-1) for i in select] if proof else range(0,int(stage.GetEndTimeCode()),2)
    if not proof and tag=='blind':steps=range(920,end+1,2)
    if not proof and tag=='ablated':steps=range(80,700,2)
    if not proof and tag=='v2':steps=range(end-290,end,2)
    movie='preview.mp4' if proof else tag+'.mp4'
    if os.getenv('MATCH') and tag in ['blind','careful']:
        steps=range(920,min(end+1,1460),2)
        movie=tag+'_match.mp4'
    enc=write_frames(str(base/movie),(width,height),fps=25,codec='libx264',macro_block_size=1,quality=None,output_params=['-crf','16','-preset','fast','-movflags','+faststart'])
    enc.send(None)
    prev=-1
    for i in steps:
        for a,b in attrs:b.Set(a.Get(float(i)))
        for _ in range(34 if prev<0 else (12 if proof or any(prev<k<=i for k in [93,321,534,670,895,958,1125,1350,1590,1798,1899,2068,2184,2430,2730,3120,3425,3755,3950,4110,4280]) else 3)):world.render()
        prev=i
        img=np.ascontiguousarray(np.asarray(rgb.get_data())[:,:,:3])
        assert img.std()>4
        enc.send(img)
        if proof or i%100==0:print('FRAME',i,tl.get_current_time(),round(float(img.mean()),1))
        if not proof and (i in select or i==len(steps)*2-8):
            Image.fromarray(img).save(out/('g1_%04d.png'%i))
    enc.close()
    rgb.detach([product]);product.destroy()
    print('MOVIE_OK',len(steps))
try:main()
except Exception:traceback.print_exc();app.close();raise
app.close()
