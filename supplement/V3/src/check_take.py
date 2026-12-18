"""Reopen the saved, packed .blend in a new headless Blender process and re-read keyframes."""
import sys,bpy,json,hashlib,numpy as np
from pathlib import Path
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'src'))
from blender_take import verify
sc=bpy.context.scene;obs=bpy.data.objects
file=Path(bpy.data.filepath)
tag=sc.get('capture_key',file.stem[5:])
src=B/'records'/('take_'+tag+'.npz')
with np.load(src) as d:
    meta=json.loads(str(d['meta']))
    assert meta['source']==sc['capture_sha256'] and str(sc['condition'])==str(int(d['uid']))
    assert sc.frame_end==len(d['body']) and sc.render.fps==50
    objects=[obs['G1 | '+s] for s in d['body_names']]+[obs[k] for k in ('01 · Espresso','02 · Rinse','03 · Used')]
    trace=np.concatenate([d['body'],d['cups']],1)
    verify(sc,objects,trace)
    for k in [0,1005,2287,2777,3741,4010,4733,len(trace)-2]:
        sc.frame_set(k+1)
        assert sc.camera and sc.camera.name.startswith('Take')
    if 'Hopper | Tab' in obs:
        from blender_take import check_hopper
        errors=[]
        for j in range(965,1111):
            sc.frame_set(j+1);errors.append(check_hopper(j,d))
        print("MEASURED_SLIDE",len(errors),max(errors),flush=True)
    print("ACTORS",sc['cast_count'],flush=True)
bad=[i.name for i in bpy.data.images if i.source in ['FILE','TILED'] and not i.packed_file and not len(i.packed_files)]
print('LOOSE_FILES',bad[:5],flush=True)
assert not bad and not bpy.data.libraries
stats=dict(objects=len(obs),textures=len(bpy.data.images),meshes=len(bpy.data.meshes),actions=len(bpy.data.actions),file=file.name,
    cameras=len([o for o in obs if o.name.startswith('Take · ')]),hash=hashlib.sha256(file.read_bytes()).hexdigest(),take=hashlib.sha256(src.read_bytes()).hexdigest())
file.with_suffix('.json').write_text(json.dumps(stats,indent=1))
print('BLEND_PASS',stats,flush=True)
