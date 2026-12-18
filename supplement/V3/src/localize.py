"""Register reserved video frames to the frozen reconstruction, with no bundle adjustment."""
from native import *
from collections import defaultdict,Counter
work=d/'tracking.db'
metric=d/'metric'
def extract():
    if not work.exists():shutil.copy2(db,work)
    fns=['novel/%04d.png'%i for i in native_targets]
    op=c.FeatureExtractionOptions();op.num_threads=3;op.max_image_size=1960;op.sift.max_num_features=5700;op.sift.peak_threshold=.0056;op.sift.edge_threshold=12.
    opts=c.ImageReaderOptions(existing_camera_id=1)
    c.extract_features(work,d,image_names=fns,reader_options=opts,extraction_options=op,device=c.Device.cpu)
    frames=[i['source'] for i in json.load(open(metric/'views.json')) if i['group']=='video' and not i['test']]
    groups={f:sorted(frames,key=lambda a:abs(int(a[6:10])-int(f[6:10])))[:20] for f in fns}
    match=d/'query.txt';match.write_text(''.join(f'{a} {b}\n' for a,L in groups.items() for b in L))
    m=c.FeatureMatchingOptions();m.num_threads=4;m.sift.max_ratio=.803
    c.match_image_pairs(work,matching_options=m,pairing_options=c.ImportedPairingOptions(match_list_path=match),device=c.Device.cpu)
def pose():
    model=c.Reconstruction(d/'sparse/0')
    dbl=c.Database.open(work);dst=json.loads((metric/'transform.json').read_text())
    q=np.array(dst['rotation']);s=dst['scale'];r=np.array(dst['origin'])
    ans=[]
    for k,t in enumerate(native_targets):
        path=f'novel/{t:04d}.png'
        image=dbl.read_image_with_name(path);idx=image.image_id;kp=dbl.read_keypoints(idx)
        seen=defaultdict(list);tm=[]
        for x in (d/'query.txt').read_text().splitlines():
            u,w=x.split()
            if u!=path:continue
            im=dbl.read_image_with_name(w)
            tm.append(abs(t-int(w[6:10])))
            target=model.images[im.image_id]
            xy=dbl.read_two_view_geometry(idx,im.image_id).inlier_matches
            for i,j in xy:
                p=target.points2D[j]
                if p.has_point3D():seen[i].append(p.point3D_id)
        pairs=[]
        for i,ids in seen.items():
            votes=Counter(ids).most_common();pt,n=votes[0]
            if len(votes)==1 or n>votes[1][1]:pairs.append((n,i,pt))
        pts=[];pixels=[];taken=set()
        for n,i,pt in sorted(pairs,reverse=True):
            if pt in taken:continue
            taken.add(pt)
            pts.append(model.points3D[pt].xyz);pixels.append(kp[i,:2])
        pts=np.array(pts);pixels=np.array(pixels)
        print('QUERY',t,len(pts),'nearest',min(tm),flush=True)
        opts=c.AbsolutePoseEstimationOptions();opts.ransac.max_error=3.5;opts.ransac.random_seed=265+i
        cam=model.cameras[1]
        result=c.estimate_and_refine_absolute_pose(pixels,pts,cam,opts)
        if result is None:continue
        pose=result['cam_from_world']
        inlier=result['inlier_mask']
        uv=cam.img_from_cam(pose*pts)
        err=np.linalg.norm(uv-pixels,axis=1)
        quant=np.percentile(err[inlier],[50,90,99])
        xf=np.eye(4);xf[:3,:3]=q@pose.rotation.matrix().T
        xf[:3,3]=-s*xf[:3,:3]@pose.translation+r
        print('LOCALIZED',t,int(inlier.sum()),quant,xf[:3,3],flush=True)
        assert min(tm)>buffer
        ans.append(dict(i=k+443,source=path,K=cam.calibration_matrix().tolist(),radial=float(cam.params[3]),w=1080,h=1920,group='query',pose=xf.tolist(),old=-1,test=True,matches=len(pts),inliers=int(inlier.sum()),p50_px=quant[0],p90_px=quant[1],p99_px=quant[2],nearest=min(tm)))
    dbl.close()
    (metric/'holdout.json').write_text(json.dumps(ans,indent=1))
if __name__=='__main__':
    if 'pose' not in sys.argv:extract()
    pose()
