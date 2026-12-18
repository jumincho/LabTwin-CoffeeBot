import torch, math, numpy as np, cv2, json, time
from pathlib import Path
from gsplat import rasterization,DefaultStrategy
from scipy.spatial import cKDTree
from torch.nn.functional import avg_pool2d
torch.manual_seed(988)
rng=np.random.default_rng(988)
import sys
out=Path('hq');out.mkdir(exist_ok=True)
base=Path('recon')
meta=json.load(open('recon/views.json'))+json.load(open('still/views.json'))
def T(x):return torch.as_tensor(np.array(x),device='cuda',dtype=torch.float32)
orig=[];imgs=[];scales=[]
for i,v in enumerate(meta):
    if i<137:
        im=cv2.imread('sfm/images/'+v['source'])
        k=np.array(v['K']);k[:2]*=576/378
        im=cv2.undistort(im,k,np.array([.0033852829558559047,0,0,0]))
        orig.append(cv2.imread(str(base/f'{i:03d}.png'))[:,:,::-1])
        scales.append(576/378)
    else:
        im=cv2.imread(f'still/{i-137:03d}.png');orig.append(im[:,:,::-1]);scales.append(1.)
    imgs.append(T(im[:,:,::-1])/255.)
poses=np.stack([v['pose'] for v in meta])
K=np.stack([v['K'] for v in meta])
train=[i for i,v in enumerate(meta) if not v['test']]
test=[i for i,v in enumerate(meta) if v['test']]
X=[];C=[]
for i in train:
    d=np.load(f'metric_pi3/{i:03d}.npz' if i<137 else f'still/{i-137:03d}.npz')
    z=d['z']; cf=d['conf']
    if i<137:
        # Shrink only the depth residual towards robust three-way depth.
        med=np.load(f'consensus/{i:03d}.npz')['z']
        z=.7*z+.3*med
    mask=(cf>np.percentile(cf,14))&(z>.38)&(z<10)
    v,u=np.where(mask)
    k=rng.choice(len(v),min(len(v),7800 if i<137 else 42000),replace=False)
    v,u=v[k],u[k]
    cam=np.stack((u+.5,v+.5,np.ones(len(u))),1)@np.linalg.inv(K[i]).T*z[v,u,None]
    X.append(cam@poses[i,:3,:3].T+poses[i,:3,3])
    C.append(orig[i][v,u]/255.)
xyz=np.concatenate(X);colors=np.concatenate(C)
dist=cKDTree(xyz).query(xyz,4,workers=5)[0][:,1:].mean(1)
M=len(xyz)
print('initial',M,xyz.min(0),xyz.max(0))
P=torch.nn.ParameterDict({k:torch.nn.Parameter(v) for k,v in dict(means=T(xyz),quats=torch.randn(M,4,device='cuda'),scales=T(np.repeat(np.log(dist.clip(.002,.045))[:,None],3,axis=1)),opacities=torch.full((M,),-1.85,device='cuda'),colors=T(colors)).items()})
lr=dict(means=.0007,quats=.0015,scales=.006,opacities=.045,colors=.006)
O={k:torch.optim.Adam([v],lr=lr[k],eps=1.e-15,fused=True) for k,v in P.items()}
strat=DefaultStrategy(refine_start_iter=500,refine_stop_iter=6500,refine_every=200,reset_every=16000,grow_grad2d=.00045,prune_opa=.035,verbose=False)
state=strat.initialize_state(scene_scale=4.)
K[:,:2]*=np.array(scales)[:,None,None]
V=T(np.linalg.inv(poses));K=T(K)
def render(i):
    H,W=imgs[i].shape[:2]
    return rasterization(P['means'],P['quats'],P['scales'].exp(),P['opacities'].sigmoid(),P['colors'],V[i:i+1],K[i:i+1],W,H,packed=False,near_plane=.18,radius_clip=.35)
def ssim(a,b):
    f=lambda z:avg_pool2d(z,7,1)
    x,y=a.permute(0,3,1,2),b.permute(0,3,1,2)
    u,v=f(x),f(y)
    return (((2*u*v+.0001)*(2*(f(x*y)-u*v)+.0009))/((u*u+v*v+.0001)*(f(x*x)+f(y*y)-u*u-v*v+.0009))).mean()
def save(i,im,prefix):
    cv2.imwrite(str(out/f'{prefix}{i:03d}.png'),np.uint8(im.detach().clamp(0,1).cpu().numpy()[0,:,:,::-1]*255+.5))
@torch.no_grad()
def evaluate(step):
    rows=[]
    for i in test:
        y=render(i)[0].clamp(0,1);a=imgs[i][None]
        save(i,y,'novel')
        rows.append([i,float(-10*torch.log10(((y-a)**2).mean())),float(ssim(y,a))])
    print('eval',step,np.mean(rows,0),flush=True)
    json.dump(rows,open(out/f'metrics{step}.json','w'))
    torch.save({k:v.detach().cpu() for k,v in P.items()},out/'scene.pt')
t=time.time()
train+=list(range(137,142))*2
for step in range(1,12001):
    if (step-1)%len(train)==0:rng.shuffle(train)
    i=train[(step-1)%len(train)]
    O['means'].param_groups[0]['lr']=lr['means']*.035**(step/12000)
    pred,alpha,info=render(i)
    strat.step_pre_backward(P,O,state,step,info)
    a=imgs[i][None]
    loss=.81*(pred-a).abs().mean()+.19*(1-ssim(pred,a))
    loss.backward()
    for o in O.values():o.step();o.zero_grad(set_to_none=True)
    if len(P['means'])>1850000:strat.refine_stop_iter=step
    strat.step_post_backward(P,O,state,step,info,packed=False)
    if step%250==0 or step==1:print(step,len(P['means']),float(loss.detach()),round(time.time()-t,2))
    if step in [1000,6000,12000]:evaluate(step)
