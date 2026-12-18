"""Robust support map for indoor 3DGS. DINOv2 point prototypes + SAM 2.1 per-component refinement.
All manually marked pixel centres below are on training images and expressed at 180 x 320.
They define classes to exclude from static reconstruction. No rendered frame receives a mask.
"""
from fielddata import *
from transformers import Sam2Model, Sam2Processor, Dinov2Model
import torch.nn.functional as F
from PIL import Image
# Independent point seeds for hand/sleeve, cup, and foot. Each point marks a foreground patch.
EXAMPLES=[
{53:[[10,232],[20,220],[5,255]],55:[[14,271],[34,261],[22,224]],69:[[46,269],[76,257],[31,296]],
 80:[[41,269],[52,236],[21,301]],89:[[20,273],[26,241],[63,260]],
 95:[[14,274],[45,292]],110:[[51,279],[73,309]],121:[[125,275],[100,303]],130:[[57,260],[41,281]],
 136:[[72,262],[30,291]],143:[[16,248],[41,241]],146:[[21,242],[40,205],[10,267]],153:[[57,225],[35,262]],
 156:[[100,291]],157:[[25,252],[14,278]],160:[[23,169],[51,133],[12,220]],161:[[16,183],[16,216]]},
{48:[[55,105]],53:[[48,190],[53,206]],55:[[40,243]],59:[[78,190],[77,201]],
 80:[[81,225],[93,229]],89:[[57,232]],95:[[47,265]],110:[[93,255]],
 121:[[160,232]],130:[[88,218]],136:[[91,216]],143:[[42,213]],144:[[37,188]],153:[[78,201]],157:[[47,216]],162:[[89,189]]},
{2:[[78,280],[74,302],[130,315]],10:[[86,311]],24:[[51,302]],32:[[95,300]],41:[[77,309]],
 53:[[59,316]],59:[[42,310],[98,314]],69:[[92,311]],
 153:[[49,307]],162:[[26,306],[92,311]]}
]
def encode(views):
    m=Dinov2Model.from_pretrained(str(R/'weights/dino')).eval().cuda()
    ids=[v['i'] for v in views if v['group']!='photo']
    w,h=392,700
    maps={}
    for i in range(0,len(ids),8):
        batch=ids[i:i+8]
        x=tensor([cv2.resize(read(views[k]),(w,h),interpolation=cv2.INTER_AREA) for k in batch]).permute(0,3,1,2)/255.
        x=(x-tensor([.485,.456,.406])[:,None,None])/tensor([.229,.224,.225])[:,None,None]
        with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            d=m(pixel_values=x).last_hidden_state[:,1:]
        f=F.normalize(d.float(),dim=2)
        for idx,v in zip(batch,f):maps[idx]=v.reshape(h//14,w//14,-1).clone()
        if i%40==0:print('DINO',i,len(ids),flush=True)
    return maps
def score(f,views):
    # Per-class top-3 cosine similarity. A background bank is sampled from nonmoving areas.
    h,w,_=f[2].shape
    ref=[]
    for examples in EXAMPLES:
        assert all(not views[i]['test'] for i in examples)
        ref.append(torch.stack([f[i][int(y*h/320),int(x*w/180)] for i,pts in examples.items() for x,y in pts]))
    g=np.random.default_rng(90823)
    bg=torch.cat([f[i].reshape(-1,768)[g.integers(0,w*h0,n)] for i,h0,n in [(0,35,100),(24,43,140),(41,40,120),(150,45,100),(149,50,100),(175,50,105),(110,31,120),(142,50,130),(59,25,80)]])
    result={}
    for i,d in f.items():
        n=(d@bg.T).topk(4,dim=2).values.mean(2)
        s=torch.stack([(d@r.T).topk(3,dim=2).values.mean(2) for r in ref],0)
        p=s-.67*n[None]
        result[i]=torch.stack([s,p]).cpu().numpy()
    return result
def components(fields):
    s,p=fields
    masks=[];prompts=[]
    for k in range(3):
        a,b=s[k],p[k]
        h,w=a.shape
        good=(b>[.253,.245,.237][k])&(a>[.47,.455,.475][k])
        if k==2:good[:int(.718*h)]=0
        elif k==0:good[:int(.17*h)]=0
        else:good[:int(.235*h)]=0
        count,lab,stats,_=cv2.connectedComponentsWithStats(good.astype('uint8'),8)
        for r in np.argsort(-stats[1:,-1])[:4]+1:
            target=lab==r
            if stats[r,-1]<2 or b[target].max()<.275:continue
            y,x=np.unravel_index((b*target).argmax(),target.shape)
            prompts.append([(x+.5)*576/w,(y+.5)*1024/h])
            masks.append((k,target))
    return prompts,masks
def segment(m,proc,im,fields,verbose=False):
    pts,masks=components(fields)
    if not pts:return np.zeros((1024,576),bool),[0.,0.,0.]
    x=proc(images=[Image.fromarray(im)],input_points=[[[x] for x in pts]],input_labels=[[[1] for x in pts]],return_tensors='pt').to('cuda')
    with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        result=m(**x,multimask_output=True)
    logits=result.pred_masks[0].float()
    outsize=(1024,576)
    scores=result.iou_scores[0].float()
    # Guard against a point on the sole becoming a mask of the entire carpet.
    confidence=F.interpolate(logits,size=(50,28),mode='bilinear',align_corners=False).sigmoid()
    seeds=tensor([g for _,g in masks])
    support=F.max_pool2d(seeds,5,1,2)
    overlap=(confidence*support[:,None]).sum((2,3))
    prec=overlap/confidence.sum((2,3)).clamp_min(1)
    recall=(confidence*seeds[:,None]).sum((2,3))/seeds.sum((1,2))[:,None]
    rank=.38*scores+.45*prec+.30*recall
    valid=(prec>.46)&(recall>.21)&(scores>.45)
    j=rank.masked_fill(~valid,-100.).argmax(1)
    i=torch.arange(len(masks),device='cuda')
    selected=logits[i,j]
    match=F.interpolate(selected[None],size=outsize,mode='bilinear',align_corners=False)[0]>-.6
    prior=F.interpolate(seeds[None],size=outsize,mode='nearest')[0].bool()
    match=(match&valid[i,j,None,None])|prior
    labels=tensor([k for k,g in masks]).long()
    layers=torch.stack([match[labels==k].any(0) for k in range(3)])
    binary=layers.any(0).cpu().numpy()
    return cv2.dilate(binary.astype('uint8'),np.ones((9,9),np.uint8))>0,layers.float().mean((1,2)).tolist()
def run():
    views=json.load(open(out/'meta.json'));desc=encode(views)
    density=score(desc,views)
    del desc
    # Read local safetensors only, without running any repository code.
    model_dir=str(B/'pretrained/sam2')
    model=Sam2Model.from_pretrained(model_dir,local_files_only=True,use_safetensors=True).eval().cuda()
    proc=Sam2Processor.from_pretrained(model_dir,local_files_only=True)
    parts={};counters=[]
    for i in density:
        transient,ratio=segment(model,proc,read(views[i]),density[i])
        parts[str(i)]=np.packbits(transient,axis=1)
        counters.append([i,transient.mean(),*ratio])
        if i%10==0 or transient.mean()>.25:print('MASK',i,*(round(float(x),4) for x in counters[-1][1:]),flush=True)
    np.savez_compressed(out/'transient.npz',**parts)
    np.savez_compressed(out/'dinoscores.npz',**{str(i):x for i,x in density.items()})
    np.savetxt(out/'mask_stats.csv',counters,fmt=['%d']+['%.6f']*4,delimiter=',',header="view,masked,arm,cup,shoes",comments='')
    print('MASK_COMPLETE',len(parts),np.percentile(np.asarray(counters)[:,1],[0,25,50,75,100]))
if __name__=='__main__':run()
