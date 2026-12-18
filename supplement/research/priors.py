from pathlib import Path
import torch,numpy as np,cv2,json,sys,time
name=sys.argv[1]
base=Path('recon');data=json.load(open(base/'views.json'))
out=Path(name);out.mkdir(exist_ok=True)
def T(x):return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)[None]
torch.manual_seed(941)
if name=='depth':
    sys.path.insert(0,'da3/src')
    from depth_anything_3.api import DepthAnything3
    m=DepthAnything3.from_pretrained('weights/da3').eval().cuda()
else:
    sys.path.insert(0,'pi3src')
    from pi3.models.pi3x import Pi3X
    m=Pi3X.from_pretrained('weights/pi3').eval().cuda()
for keys in [[i for i,v in enumerate(data) if not v['test'] and (int(v['source'][6:10])>1000)==back] for back in (False,True)]:
    for start in range(0,len(keys),10):
        ids=keys[min(start,max(0,len(keys)-10)):start+10]
        imgs=T([cv2.imread(str(base/f'{i:03d}.png'))[:,:,::-1] for i in ids]).permute(0,1,4,2,3)/255.
        cams=T([data[i]['pose'] for i in ids])
        K=T([data[i]['K'] for i in ids])
        with torch.no_grad():
            if name=='depth':
                im=(imgs-T([.485,.456,.406])[:,:,None,None])/T([.229,.224,.225])[:,:,None,None]
                y=m(im,extrinsics=m._normalize_extrinsics(torch.linalg.inv(cams)),intrinsics=K,export_feat_layers=[])
                zs=y['depth'];conf=y['depth_conf']
            else:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    y=m(imgs,intrinsics=K,poses=cams)
                zs=y['local_points'][...,2];conf=y['conf']
        print(ids,zs.shape,conf.shape,torch.cuda.max_memory_allocated()/1e9)
        for j,i in enumerate(ids):
            z=zs[0,j].squeeze().float().cpu().numpy()
            cf=conf[0,j].squeeze().float().cpu().numpy()
            assert z.shape==cf.shape==(672,378) and np.isfinite(z).all()
            np.savez(out/f'{i:03d}.npz',z=z,conf=cf)
        del y,zs,conf
