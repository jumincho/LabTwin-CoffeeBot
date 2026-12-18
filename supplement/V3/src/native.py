"""High-resolution COLMAP photogrammetry. The original MP4 is only decoded here.
The five time blocks used for independent localization are absent from structure and texture fitting.
"""
from fielddata import *
import pycolmap as c
import hashlib,sqlite3,time,shutil
from itertools import combinations
d=out/'native';imgs=d/'images';db=d/'native.db'
# The legacy evaluation targets (RGB hold-out, shared pose geometry) stay unchanged.
# New frames are not added in their immediate vicinity. Keep existing training pairs for comparison.
native_targets=[780,1258,1885,2824,3580]
buffer=28
def run():
    assert hashlib.sha256((out/'source.mp4').read_bytes()).hexdigest()=='12b463b918a784e60592e466822071f35ec383cbaa8881494db1789bdb1bb907'
    for k in ['video','still']:(imgs/k).mkdir(exist_ok=True,parents=True)
    for f in (R/'sfm/images/still').glob("*.jpg"):shutil.copy2(f,imgs/'still')
    (d/'novel').mkdir(exist_ok=True)
    old=json.load(open(out/'meta.json'))
    fixed=[int(v['source'][6:10]) for v in old if v['group']!='photo']
    held=[int(v['source'][6:10]) for v in old if v['group']!='photo' and v['test']]
    times=sorted([i for i in range(4255) if (i in fixed or (min(abs(i-j) for j in held)>14 and
          (i%3==0 if i<356 or i>3756 else i%12==0 if i<960 or 1830<i<2260 or 3580<i<3756 else i%24==0))) and min(abs(i-j) for j in native_targets)>buffer])
    assert set(fixed)<=set(times),(set(fixed)-set(times))
    print('VIEWS',len(fixed),len(times),len(held),len(native_targets))
    (d/'frames.json').write_text(json.dumps(dict(train_times=[j for j in times if j not in held],held=held,novel=native_targets,buffer=buffer),indent=1))
    import imageio_ffmpeg as ff
    wanted=sorted(times+native_targets)
    stream=ff.read_frames(str(out/'source.mp4'),pix_fmt='bgr24',input_params=['-threads','4'],output_params=['-fps_mode','passthrough','-threads','2'])
    info=next(stream)
    print('STREAM',info)
    assert abs(info["fps"]-30)<.01
    cnt=0
    for i,raw in enumerate(stream):
        if i not in wanted:continue
        x=np.frombuffer(raw,'u1').reshape(1920,1080,3)
        path=imgs/'video' if i in times else d/'novel'
        assert cv2.imwrite(str(path/f'{i:04d}.png'),x,[cv2.IMWRITE_PNG_COMPRESSION,1])
        cnt+=1
        if i in fixed:
            prev=cv2.imread(str(R/'sfm/images/video'/f'{i:04d}.jpg'))
            mae=cv2.absdiff(prev,cv2.resize(x,(576,1024),interpolation=cv2.INTER_AREA)).mean()
            assert mae<6.,(i,mae)
    assert cnt==len(wanted)
    print('DECODE',len(times))
    assert len(list((imgs/'video').glob('*.png')))==len(times)
def sift():
    for name,params in [('video','947.380086,540,960,0.003385283'),('still','565.02513,525,700,-0.00198213')]:
        names=[f.relative_to(imgs).as_posix() for f in sorted((imgs/name).glob('*'))]
        op=c.FeatureExtractionOptions();op.num_threads=4;op.max_image_size=1960
        op.sift.max_num_features=5700 if name=='video' else 13000
        op.sift.peak_threshold=.0056 if name=='video' else .004
        op.sift.edge_threshold=12.
        opts=c.ImageReaderOptions(camera_params=params,camera_model='SIMPLE_RADIAL')
        c.extract_features(db,imgs,image_names=names,camera_mode=c.CameraMode.PER_FOLDER,reader_options=opts,extraction_options=op,device=c.Device.cpu)
    print('FEATURES_DONE',flush=True)
def pairs():
    names=[f.relative_to(imgs).as_posix() for f in sorted((imgs/'video').glob('*.png'))]
    shots=[f.relative_to(imgs).as_posix() for f in sorted((imgs/'still').glob('*.jpg'))]
    ts=np.array([int(n[6:10]) for n in names])
    p=set()
    def add(a,b):
        if a!=b:p.add(tuple(sorted([a,b])))
    for a,b in combinations(shots,2):add(a,b)
    for i,t in enumerate(ts):
        if (t<420 or t>3670) and t%6==0:
            for s in shots:add(s,names[i])
        for j in [1,2,3,4,5,7,10,16,23,40]:
            if i+j<len(names):add(names[i],names[i+j])
    # Loop constraints based only on the old geometric solution.
    old=[v for v in json.load(open(out/'meta.json')) if v['group']!='photo']
    p0=np.array([v['pose'] for v in old])
    for i,v in enumerate(old):
        err=np.linalg.norm(p0[:,:3,3]-p0[i,:3,3],axis=1)+.54*(1-p0[:,:3,2]@p0[i,:3,2])
        a=int(v['source'][6:10])
        js=sorted([j for j,q in enumerate(old) if abs(int(q['source'][6:10])-a)>105],key=lambda j:err[j])[:7]
        for j in js:
            if err[j]<1.6:add('video/%04d.png'%a,'video/'+old[j]['source'][6:10]+'.png')
    f=d/'pairs.txt';f.write_text(''.join(a+' '+b+'\n' for a,b in sorted(p)))
    print('PAIRS',len(p),flush=True)
    m=c.FeatureMatchingOptions();m.num_threads=5
    m.sift.max_ratio=.812
    c.match_image_pairs(db,matching_options=m,pairing_options=c.ImportedPairingOptions(match_list_path=f,block_size=200),device=c.Device.cpu)
    print('MATCHED',flush=True)
def reconstruct():
    spr=d/'sparse';spr.mkdir(exist_ok=True)
    opts=c.IncrementalPipelineOptions()
    opts.num_threads=4;opts.min_model_size=25;opts.ba_global_max_num_iterations=25
    opts.ba_global_max_refinements=2;opts.ba_global_frames_ratio=1.22
    opts.ba_local_max_num_iterations=20
    opts.mapper.abs_pose_min_num_inliers=22;opts.mapper.abs_pose_min_inlier_ratio=.17
    opts.ba_refine_principal_point=False
    models=c.incremental_mapping(db,imgs,spr,options=opts)
    for k,m in models.items():
        print('MODEL',k,m.summary(),flush=True)
        print('STILLS',[v.name for v in m.images.values() if v.name.startswith('still')],flush=True)
        for q in m.cameras.values():print('CALIBRATION',q,flush=True)
if __name__=='__main__':
    t0=time.time()
    for f in [run,sift,pairs,reconstruct]:
        if not sys.argv[1:] or f.__name__ in sys.argv[1:]:
            f();print('COMPLETE',f.__name__,time.time()-t0,flush=True)
