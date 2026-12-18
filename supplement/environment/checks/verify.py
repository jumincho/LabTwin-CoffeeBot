"""Check generated assets, PPO checkpoint and video independently of Kit."""
from pathlib import Path
import json
import numpy as np
import torch
import imageio_ffmpeg as ff
from PIL import Image
from importlib.metadata import version
root = Path(__file__).resolve().parents[1]
out = root / "output"
data = json.loads((out/"physics.json").read_text())
assert len(data['heights']) == 120 and abs(data['end_z'] - .23) < .01
frames = ff.read_frames(str(out/'drop.mp4'), pix_fmt='rgb24')
meta = next(frames)
w,h = meta['size']
assert (w,h)==(800,450)
centroids=[]
for frame in frames:
    rgb = np.frombuffer(frame,dtype=np.uint8).reshape(h,w,3).astype(float)
    red=(rgb[:,:,0]>rgb[:,:,1]*1.25)&(rgb[:,:,0]>rgb[:,:,2]*1.4)&(rgb[:,:,0]>100)
    ys,xs=np.where(red)
    if len(ys)<100: raise RuntimeError("Orange block is missing from the recorded frame")
    centroids.append(float(ys.mean()))
assert len(centroids)==60 and centroids[-1]-centroids[0]>40
print("VIDEO_OK",len(centroids),meta['fps'],meta['codec'],round(centroids[-1]-centroids[0],2))
logdir = max((root/'logs/rsl_rl/cartpole_direct').glob('*/model_4.pt'),key=lambda f:f.stat().st_mtime).parent
first,last=logdir/'model_0.pt',logdir/'model_4.pt'
a,b=[torch.load(p,map_location='cpu',weights_only=False) for p in [first,last]]
print("CHECKPOINT KEYS",list(b.keys()))
key=next(k for k in b if 'actor' in k or 'model_state_dict' == k)
weights=[k for k,t in b[key].items() if torch.is_tensor(t) and t.is_floating_point()]
changes=[float((b[key][k]-a[key][k]).abs().max()) for k in weights]
assert all(torch.isfinite(b[key][k]).all() for k in weights) and max(changes)>0
print("PPO_OK",key,len(weights),max(changes))
summary=dict(gpu=torch.cuda.get_device_name(0),versions={k:version(k) for k in ['isaacsim','isaaclab','torch','rsl-rl-lib']},video=dict(size=[w,h],fps=meta['fps'],frames=len(centroids),codec=meta['codec'],orange_centroid_y=centroids),
             checkpoints=[str(f.relative_to(root)) for f in (first,last)],diff_max=max(changes))
(out/"verification.json").write_text(json.dumps(summary,indent=2))
