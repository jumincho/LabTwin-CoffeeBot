"""DINOv2-B/14 proxy. Patch agreement = spatial descriptor consistency, CLS = global. No metric is an official benchmark score."""
from pathlib import Path
from transformers import Dinov2Model
import torch,numpy as np,cv2,json
from torch.nn.functional import cosine_similarity
import os
torch.set_num_threads(4)
model=Dinov2Model.from_pretrained('weights/dino',local_files_only=True).eval()
views=json.load(open('recon/views.json'))
ids=[i for i,v in enumerate(views) if v['test']]
@torch.no_grad()
def features(prefix):
    def one(i):
        image=cv2.imread(f'{prefix}{i:03d}.png')
        return cv2.resize(image,(252,448),interpolation=cv2.INTER_AREA)[:,:,::-1]/255.
    x=torch.from_numpy(np.stack([one(i) for i in ids])).float()
    x=((x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2)
    return torch.cat([model(pixel_values=part).last_hidden_state for part in x.split(3)])
r=features('recon/')
results={}
for prefix in ['hq/RT48Legacy','hq/RT48LabField','hq/novel','recon/novel','metric_depth/novel','metric_pi3/novel','consensus/novel']:
    cos=cosine_similarity(features(prefix),r,dim=-1)
    results[prefix]=np.stack((ids,cos[:,1:].mean(1).numpy(),cos[:,0].numpy()),1).tolist()
    print(prefix,np.mean(results[prefix],0))
json.dump(results,open('semantics.json','w'),indent=2)
