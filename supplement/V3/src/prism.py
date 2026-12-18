"""Six photo + 437 video scene fit and 5 additional blind localizations. An indoor static field from registered, metrically aligned RGB, DINO/SAM masks and depth priors.
Geometry is shared across all views. The 24 reserved RGB targets never contribute an optimization step.
"""
from pyramid import *
read=read_v
def prior(v):
    c=np.load(metric/'fused'/f"{v['i']:03d}.npz")
    z=c['z']
    if v['group']=='photo':
        scale=json.loads((metric/'planes.json').read_text())[v['i']]
        z=z*scale
    return z,c['conf']
import math, time, argparse
from gsplat import rasterization,DefaultStrategy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch.nn.functional as F
C0=.28209479177387814
def masks(v,data):
    if v['group']=='photo':return np.zeros((v['h'],v['w']),bool)
    return cv2.resize(np.unpackbits(data[str(v['i'])],axis=1),(v['w'],v['h']),interpolation=cv2.INTER_NEAREST).astype(bool)

def local_axes(x,y,z,fx,fy,u,v,pose):
    sm=cv2.GaussianBlur(z,(5,5),1.)
    a,b=np.gradient(sm)
    d=z[y,x]
    px=np.stack((d/fx, np.zeros_like(d),np.zeros_like(d)),1)
    py=np.stack((np.zeros_like(d),d/fy,np.zeros_like(d)),1)
    q=np.stack((u,v,np.ones_like(d)),1)
    tx=px+q*b[y,x,None];ty=py+q*a[y,x,None]
    unit=lambda a:a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    n=unit(np.cross(tx,ty))
    X=unit(tx); Y=unit(np.cross(n,X))
    rot=pose[:3,:3]@np.stack((X,Y,n),axis=2)
    quat=Rotation.from_matrix(rot).as_quat()[:,[3,0,1,2]]
    return quat
def ingest(meta,rng,args):
    pack=np.load(metric/'transient.npz')
    X=[];col=[];Q=[];foot=[];photos={};valid={};depths={};weights={}
    for v in meta:
        if v.get('reserved',False):continue
        i=v['i'];m=masks(v,pack)
        rgb=read(v)
        photos[i]=torch.as_tensor(rgb,device='cuda',dtype=torch.uint8)
        valid[i]=torch.as_tensor(~m,device='cuda')
        if v['test']:continue
        z,conf=prior(v);h,w=z.shape
        K=np.array(v['K']);K[0]*=w/v['w'];K[1]*=h/v['h']
        pose=np.array(v['pose'])
        good=np.isfinite(z)&np.isfinite(conf)&(z>.21)&(z<11.)
        cutoff=np.percentile(conf[good],10 if v["group"]=="photo" else 18)
        good&=conf>=cutoff
        if not args.nomask:
            good&=cv2.resize(m.astype('uint8'),(w,h),interpolation=cv2.INTER_AREA)==0
        y,x=np.where(good)
        j=rng.choice(len(x),min(4200 if v['group']!='photo' else 65000,len(x)),replace=False)
        y,x=y[j],x[j]
        u=(x+.5-K[0,2])/K[0,0];b=(y+.5-K[1,2])/K[1,1]
        cam=np.stack((u,b,np.ones_like(u)),1)*z[y,x,None]
        X.append(cam@pose[:3,:3].T+pose[:3,3])
        Q.append(local_axes(x,y,np.nan_to_num(z),K[0,0],K[1,1],u,b,pose))
        foot.append(z[y,x]/K[0,0])
        small=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
        col.append(small[y,x].astype('f')/255.)
        depths[i]=tensor(np.where(good,z,1.))
        weights[i]=tensor(good)
    xyz=np.concatenate(X);colors=np.concatenate(col);quat=np.concatenate(Q)
    dist=cKDTree(xyz).query(xyz,4,workers=5)[0][:,1:].mean(1)
    M=len(xyz);d=np.clip(np.maximum(dist,np.concatenate(foot)*.74),.0014,.046)
    scales=np.log(np.stack([d,d,d*.43],1))
    print('INIT',M,np.percentile(d,[0,25,50,95,100]),xyz.min(0),xyz.max(0),flush=True)
    sh=torch.zeros((M,(args.sh+1)**2-1,3),device='cuda')
    P=torch.nn.ParameterDict({k:torch.nn.Parameter(v) for k,v in dict(means=tensor(xyz),quats=tensor(quat),scales=tensor(scales),opacities=torch.full((M,),-1.9,device='cuda'),colors=tensor((colors-.5)/C0),sh=sh).items()})
    return P,photos,valid,depths,weights

def ssim_map(x,y):
    # Box-window SSIM, same convention as the V2 reference.
    a,b=x.permute(0,3,1,2),y.permute(0,3,1,2)
    u,v,uu,vv,uv=F.avg_pool2d(torch.cat([a,b,a*a,b*b,a*b],1),7,1).chunk(5,1)
    return (((2*u*v+.0001)*(2*(uv-u*v)+.0009))/((u*u+v*v+.0001)*(uu+vv-u*u-v*v+.0009))).mean(1)[0]
def mean(x,m):
    return (x*m).sum()/m.sum().clamp_min(1)
def render(P,W,H,V,K,order=0,depth=False,absgrad=False,train=True):
    if order:
        sh_dc=P['colors'] if train else (P['colors']-.5)/C0
        c=torch.cat((sh_dc[:,None,:],P['sh']),1)
    else:c=.5+C0*P['colors'] if train else P['colors']
    return rasterization(P['means'],P['quats'],P['scales'].exp(),P['opacities'].sigmoid(),c,V,K,W,H,
       packed=False,near_plane=.18,radius_clip=.35,sh_degree=order if order else None,
       absgrad=absgrad,render_mode='RGB+ED' if depth else 'RGB')
def store_model(path,P,deg):
    data={k:v.detach().cpu() for k,v in P.items()}
    data['colors']=.5+C0*data['colors']
    if not deg:del data['sh']
    else:data['sh']=data['sh'][:,:(deg+1)**2-1,:].contiguous().clone()
    assert all(torch.isfinite(v).all() for v in data.values())
    torch.save(data,path.with_suffix('.tmp'));os.replace(path.with_suffix('.tmp'),path)
def score(y,a,m):
    e=(y.clamp(0,1)-a).square().mean(-1)[0];ss=ssim_map(y.clamp(0,1),a)
    border=F.avg_pool2d(m[None,None].float(),7,1)[0,0]>.999
    return torch.stack([-10*e.mean().log10(),ss.mean(),-10*mean(e,m).log10(),mean(ss,border)]).cpu().tolist()
@torch.no_grad()
def evaluate(P,meta,photos,valid,dest,V,K,degree,train,save=False):
    rows=[]
    for v in meta:
        i=v['i']
        if v['group']=='query' and not save:continue
        if not v['test'] and not (save and (v['group']=='photo' or i in [0,24,53,59,69,80,121,136,160,174])):continue
        y=render(P,v['w'],v['h'],V[i:i+1],K[i:i+1],degree,train=train)[0]
        if v['test']:
            rows.append([i,*score(y,photos[i][None].float()/255.,valid[i])])
        if save:
            cv2.imwrite(str(dest.parent/f'{dest.stem}_{i:03d}.png'),np.uint8(y.clamp(0,1).cpu().numpy()[0,:,:,::-1]*255+.5))
    json.dump(rows,open(dest,'w'),indent=1)
    for g in (['path','new','query'] if save else ['path','new']):
        q=np.array([x[1:] for x in rows if (meta[x[0]]['group'] if meta[x[0]]['group']=='query' else ('path' if 0<=meta[x[0]]['old']<137 else 'new'))==g])
        print('RGB_TEST',dest.stem,g,len(q),np.round(q.mean(0),5),flush=True)
def train(args,training_meta=None):
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    dest=out/args.name;dest.mkdir(exist_ok=True,parents=True)
    json.dump(vars(args),open(dest/'config.json','w'),indent=1)
    meta=cameras(True) if training_meta is None else training_meta
    assert len(meta)==448 and sum(1 for v in meta if v['test'])==(24 if training_meta is None else 104)
    json.dump(meta,open(dest/'cameras.json','w'),indent=1)
    P,photos,valid,depths,weights=ingest(meta,rng,args)
    V=tensor(np.linalg.inv(np.array([v['pose'] for v in meta])))
    K=tensor([v['K'] for v in meta])
    order=[v['i'] for v in meta if not v['test']]+[v['i'] for v in meta if v['group']=='photo' and not v['test']]*9
    if args.baseline:
        old=torch.load(R/'hq/scene.pt',map_location='cuda',weights_only=True)
        evaluate(old,meta,photos,valid,dest/'reference.json',V,K,0,False,True)
        del old
    lr=dict(means=.00043,quats=.0016,scales=.005,opacities=.038,colors=.019,sh=.0009)
    # Reload the exported scene + exposure. Adam moments and splitting statistics are reset.
    offset=args.offset
    if args.initial:
        old=out/args.initial
        ck=torch.load(old/'scene.pt',map_location='cuda',weights_only=True)
        ck['colors']=(ck['colors']-.5)/C0
        size=ck['means'].shape[0]
        if args.sh>0:
            sh2=ck['means'].new_zeros(size,(args.sh+1)**2-1,3)
            if 'sh' in ck:sh2[:,:ck['sh'].shape[1]]=ck['sh']
            ck['sh']=sh2
        P=torch.nn.ParameterDict({k:torch.nn.Parameter(val) for k,val in ck.items()})
        del ck
        print('WARM START',old,'points',size,offset,'new Adam')
    O={k:torch.optim.Adam([v],lr=lr[k],eps=1.e-15,fused=True) for k,v in P.items()}
    strat=DefaultStrategy(refine_start_iter=500,refine_stop_iter=args.refine,refine_every=200,
            reset_every=args.steps+1,grow_grad2d=args.grad,prune_opa=.033,verbose=False,absgrad=True)
    state=strat.initialize_state(scene_scale=4.)
    strat.check_sanity(P,O)
    exp=torch.nn.Parameter(torch.zeros((len(meta),6),device='cuda'))
    opt=torch.optim.Adam([exp],lr=.0012,fused=True)
    if args.initial:
        with torch.no_grad():exp.copy_(tensor(np.load(out/args.initial/'exposure.npy')))
        evaluate(P,meta,photos,valid,dest/'check.json',V,K,min(2,args.sh),True,False)
    # Replay the permutation RNG to keep the sampling order deterministic.
    for ix in range(0,offset,len(order)):rng.shuffle(order)
    t=time.monotonic()
    for step in range(1+offset,args.steps+1):
        if (step-1)%len(order)==0:rng.shuffle(order)
        i=order[(step-1)%len(order)]
        v=meta[i]
        deg=min(args.sh,int(step>2200)+int(step>6800)+int(step>16000))
        frac=step/args.steps
        O['means'].param_groups[0]['lr']=lr['means']*.028**frac
        O['colors'].param_groups[0]['lr']=lr['colors']*.24**frac
        with_z=step<args.geo_stop and args.geo>0
        y,alpha,info=render(P,v['w'],v['h'],V[i:i+1],K[i:i+1],deg,with_z,True)
        strat.step_pre_backward(P,O,state,step,info)
        a=photos[i][None].float()/255.
        valid_pixels=valid[i] if not args.nomask else torch.ones_like(valid[i])
        pred=y[:,:,:,:3]*exp[i,:3].exp()+exp[i,3:]*.22
        l1=(pred-a).abs().mean(-1)[0]
        robust=valid_pixels.float()
        if step>3600 and not args.plain:
            # Influence taper for large colour residuals on unmodelled moving surfaces.
            robust=robust*(.35+.65/(1+(l1.detach()/.165).square()))
        comp=torch.where(valid_pixels[None,:,:,None],pred,a)
        ssim=ssim_map(comp,a)
        loss=.81*mean(l1,robust)+.19*mean(1-ssim,robust[3:-3,3:-3])+.19*exp[i].square().mean()
        if with_z:
            z=depths[i]
            pz=F.interpolate(y[:,:,:,3].unsqueeze(1),size=z.shape,mode='bilinear',align_corners=False)[0,0]
            delta=(pz/z-1).abs()
            zr=mean(delta/(1+delta*5.),weights[i])
            loss=loss+args.geo*(.1**(step/args.geo_stop))*zr
        loss.backward()
        for o in [*O.values(),opt]:o.step();o.zero_grad(set_to_none=True)
        if len(P['means'])>args.cap:strat.refine_stop_iter=step
        strat.step_post_backward(P,O,state,step,info,packed=False)
        if step%250==0 or step==offset+1 or step in [1,10,25,100]:
            assert torch.isfinite(loss)
            print('STEP',step,len(P['means']),deg,round(float(loss.detach()),5),round(time.monotonic()-t,1),round(torch.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)
        if step in [1800,7000,15000,27000,36000,args.steps]:
            store_model(dest/'scene.pt',P,deg)
            np.save(dest/'exposure.npy',exp.detach().cpu().numpy())
            if training_meta is None:
                evaluate(P,meta,photos,valid,dest/f'score{step}.json',V,K,deg,True,step==args.steps)
    print('DONE',len(P['means']),time.monotonic()-t)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(seed=9383,steps=48000,sh=2,cap=3120000,refine=23500,grad=.00062,geo=.105,geo_stop=26000,name='prism',initial='',offset=0).items():
        p.add_argument('--'+k,default=d,type=type(d))
    for k in ['baseline','nomask','plain']:p.add_argument('--'+k,action='store_true')
    train(p.parse_args())
