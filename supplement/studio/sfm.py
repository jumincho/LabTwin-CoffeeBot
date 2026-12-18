from pathlib import Path
import cv2,numpy as np,pycolmap as c,os,json
os.chdir(Path(__file__).resolve().parent.parent)
folder=Path('sfm');folder.mkdir(exist_ok=True)
os.chdir(folder)
src=Path.home()/'Downloads'/'hw2'
imgs=Path('images')
for k in ('video','still'):(imgs/k).mkdir(exist_ok=True,parents=True)
cap=cv2.VideoCapture(str(next(src.glob('*.mp4'))))
for i in range(5000):
    if not cap.grab():break
    t=i/30
    if (i%6==0 and (t<=11 or 80<t<86 or t>126)) or (i%30==0 and (43<t<51 or 10<t<20 or 65<t<75)):
        ok,im=cap.retrieve()
        if im.shape[1]>im.shape[0]:im=cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE)
        cv2.imwrite(str(imgs/'video'/f'{i:04}.jpg'),cv2.resize(im,(576,1024),interpolation=cv2.INTER_AREA))
for f in src.glob('*.jpg'):(imgs/'still'/f.name).write_bytes(f.read_bytes())
cap.release()
print('images',len(list(imgs.rglob('*.jpg'))),flush=True)
op=c.FeatureExtractionOptions();op.num_threads=5;op.max_image_size=1200;op.sift.max_num_features=1900
c.extract_features('db.db',imgs,camera_mode=c.CameraMode.PER_FOLDER,extraction_options=op,device=c.Device.cpu)
m=c.FeatureMatchingOptions();m.num_threads=5
c.match_exhaustive('db.db',matching_options=m,device=c.Device.cpu)
out=Path('sparse');out.mkdir(exist_ok=True)
opts=c.IncrementalPipelineOptions();opts.num_threads=5;opts.min_model_size=5
models=c.incremental_mapping('db.db',imgs,out,options=opts)
rec=[]
for idx,r in models.items():
    r.export_PLY(str(out/f'reconstruction_{idx}.ply'))
    rec.append(dict(index=idx,n=r.num_reg_images(),points=r.num_points3D(),error=r.compute_mean_reprojection_error(),cameras={v.name:v.projection_center().tolist() for v in r.images.values() if v.has_pose}))
    print(idx,rec[-1]['n'],rec[-1]['points'])
Path('report.json').write_text(json.dumps(rec,indent=2))
