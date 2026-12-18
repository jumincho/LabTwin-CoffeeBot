"""Rendering entry point for the final measured material variants."""
from pathlib import Path
import os,sys,bpy
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'src'))
import flux_view as fv
import blender_frames as bf
import tailored_surface as ts
basic=fv.reflect
def refine(sc,g,index):
    sc=basic(sc,g,index,'sweep.npz','4bbe1f93d912dad06063ac4aa4b02defe2612bfe011cbc24f1e34201df064f44')
    ts.enable(sc,index)
    sc['fixture_edition']='S04.3'
    if index in (405,407):
        from desk_frame import table_material
        table_material(sc)
        # Square window of the video sensor, unchanged optical centre, extrinsics and rays.
        # Original width 1080. At the top, leave a constant guard band of 116 rows.
        width=1080;height=1080;zoom=1.068
        h0=1920.
        fp=next(n for n in __import__('json').loads((fv.reg.ROOT/'lenses.json').read_text()) if n['i']==index)
        assert fp['w']==width and fp['h']==h0
        cam=sc.camera.data
        sc.render.resolution_y=height
        cam.lens=36.*fp['k'][0][0]*zoom/width
        cam.shift_y=((h0*.5-116.)*zoom-height*.5)/width
        sc['sensor_window']=[width*.5*(1.-1./zoom),116.,width/zoom,height/zoom]
        print('CROP',index,cam.lens,cam.shift_y,list(sc['sensor_window']),flush=True)
    return sc
fv.reflect=refine
if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    index=int(args.pop(0))
    if index in (405,407):
        import desk_frame
        fv.reg.ROOT=B/'web'/'optics'
        uncorrected=fv.reg.read
        fv.reg.read=lambda index:desk_frame.transform(uncorrected(index))
    bf.setup=lambda x,tag:fv.install(x,tag,index)
    bf.main(args)
