"""Joint local camera and radiance refinement on the training subset only.
No evaluation image is aligned to a prediction and no test exposure is fitted.
Keeps recorded base poses; refined extrinsics are written as a separate file.
"""
from prism import *
import hashlib
def local_matrix(theta):
    w=theta[:3].tanh()*.017
    t=theta[3:6].tanh()*.038
    a,b,c=w*.5;z=a*0
    W=torch.stack((z,-c,b,c,z,-a,-b,a,z)).reshape(3,3)
    # Unit quaternion with real component 1 before normalization.
    E=torch.eye(4,device=w.device)
    R=E[:3,:3]+2.*(W+W@W)/(1.+torch.dot(w,w)*.25)
    return torch.cat((torch.cat((R,t[:,None]),1),E[3:4,:]),0)
def local_color(buf,photo):
    p=buf[6:12]
    field=buf[12:].reshape(1,3,6,4)
    shape=photo.shape[1:3]
    field=field-field.mean((2,3),keepdim=True)
    g=F.interpolate(field,size=shape,mode='bilinear',align_corners=True)
    y=photo*(p[:3]+.125*g[0].permute(1,2,0)).exp()+p[3:]*.22
    return y,p.square().mean()*.104+.021*field.square().mean()
def target_weight(a):
    x=a.mean(-1)[0]
    f=F.avg_pool2d(x[None,None],3,1,1)[0,0]
    return 1.+(x-f).abs().mul(11.).clamp_max(.88)
def load_data(meta):
    pack=np.load(metric/'transient.npz')
    pictures={};keep={}
    for v in meta:
        i=v['i']
        pictures[i]=torch.as_tensor(read(v),device='cuda',dtype=torch.uint8)
        keep[i]=torch.as_tensor(~masks(v,pack),device='cuda')
    return pictures,keep
def launch(a):
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    dest=out/a.name;dest.mkdir(exist_ok=True,parents=True)
    old=out/a.initial
    data=torch.load(old/'scene.pt',weights_only=True,map_location='cuda')
    data['colors']=(data['colors']-.5)/C0
    P=torch.nn.ParameterDict({k:torch.nn.Parameter(t) for k,t in data.items()})
    meta=cameras(True)
    V=tensor(np.linalg.inv(np.array([v['pose'] for v in meta])))
    K=tensor([v['K'] for v in meta])
    print('LOADING',len(P['means']),len(meta),flush=True)
    photos,valid=load_data(meta)
    eligible=[v['i'] for v in meta if not v['test']]
    # Equal optical weight per input, with an extra fraction for well-resolved overview stills.
    assert len(eligible)==424
    order=eligible+[i for i in eligible if i<6]*17
    sh=int(np.sqrt(P['sh'].shape[1]+1))-1
    init=np.load(old/'exposure.npy')
    tau=torch.zeros(len(meta),12+6*4*3,device='cuda')
    tau[:,6:12]=tensor(init)
    tau.requires_grad_(True)
    m=tau.detach().clone()*0.;s=m.clone();counts=[0]*len(meta)
    with open(old/'scene.pt','rb') as f:parent=hashlib.file_digest(f,'sha256').hexdigest()
    json.dump(dict(**vars(a),source=parent),open(dest/'config.json','w'),indent=1)
    base=dict(means=.000077,scales=.0017,quats=.00056,opacities=.014,colors=.0061,sh=.00055)
    optim={k:torch.optim.Adam([v],lr=base[k],eps=1.e-15,fused=True) for k,v in P.items()}
    strategy=DefaultStrategy(refine_start_iter=1100,refine_stop_iter=a.split,refine_every=240,
                    reset_every=a.steps+1,grow_grad2d=a.grad,prune_opa=.019,verbose=False,absgrad=True)
    state=strategy.initialize_state(scene_scale=4.0)
    strategy.check_sanity(P,optim)
    start=time.monotonic()
    for i in range(1,a.steps+1):
        if (i-1)%len(order)==0:rng.shuffle(order)
        k=order[(i-1)%len(order)];v=meta[k]
        assert not v['test']
        # Pose prior fixes the coordinate gauge and limits changes to the calibrated scan.
        theta=tau[k]
        Vt=local_matrix(theta)[None]@V[k:k+1]
        y,alpha,info=render(P,v['w'],v['h'],Vt,K[k:k+1],sh,False,True)
        strategy.step_pre_backward(P,optim,state,i,info)
        pred,reg=local_color(theta,y)
        observed=photos[k][None].float()/255.
        valid_pixels=valid[k]
        err=(pred-observed).abs().mean(-1)[0]
        robust=valid_pixels.float()*(.32+.68/(1+(err.detach()/.13).square()))
        w=robust*target_weight(observed)
        view=torch.where(valid_pixels[None,:,:,None],pred,observed)
        similarity=ssim_map(view,observed)
        loss=.755*mean(err,w)+.245*mean(1.-similarity,robust[3:-3,3:-3])+reg+.013*theta[:6].square().mean()
        if i%5==0:loss=loss+.0004*P['opacities'][::5].sigmoid().mean()
        loss.backward()
        f=i/a.steps
        # Independent sparse Adam per view. Non-sampled camera entries are untouched.
        with torch.no_grad():
            g=tau.grad[k]
            counts[k]+=1
            m[k].lerp_(g,.10);s[k].lerp_(g*g,.015)
            step=(.0175*.09**f)*math.sqrt(1-.985**counts[k])/(1-.9**counts[k])
            theta.addcdiv_(m[k],s[k].sqrt()+1e-8,value=-step)
            tau.grad=None
        if i>715:
            for name,o in optim.items():
                o.param_groups[0]['lr']=base[name]*((.059 if name=='means' else .165)**f)
                o.step();o.zero_grad(set_to_none=True)
            if len(P['means'])>a.cap:strategy.refine_stop_iter=i
            strategy.step_post_backward(P,optim,state,i,info,packed=False)
        else:
            for o in optim.values():o.zero_grad(set_to_none=True)
        if i in [1,20,120,720] or i%250==0:
            assert torch.isfinite(loss)
            with torch.no_grad():
                p=tau[:,:6].tanh()
                r=p[:,:3].norm(dim=1).mean()*.017*57.29578
                shift=p[:,3:].norm(dim=1).mean()*38.
                print('BUNDLE',i,len(P['means']),round(loss.item(),6),'pose',round(r.item(),4),'deg',round(shift.item(),3),'mm',round(time.monotonic()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2),'GB',flush=True)
        if i in (6000,15000,24000,a.steps):
            from copy import deepcopy
            calibrated=deepcopy(meta)
            with torch.no_grad():
                for j in range(len(meta)):
                    if meta[j]['test']:
                        assert counts[j]==0 and torch.count_nonzero(tau[j]).item()==0
                        continue
                    calibrated[j]['pose']=torch.linalg.inv(local_matrix(tau[j])@V[j]).cpu().tolist()
            np.save(dest/'camera_state.npy',tau.detach().cpu().numpy())
            np.save(dest/'exposure.npy',tau[:,6:12].detach().cpu().numpy())
            json.dump(calibrated,open(dest/'cameras.json','w'),indent=1)
            store_model(dest/'scene.pt',P,sh)
            evaluate(P,meta,photos,valid,dest/f'score{i}.json',V,K,sh,True,i==a.steps)
    print('FINISHED_BUNDLE',len(P['means']),time.monotonic()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,d in dict(name='bundle',initial='aurora',seed=883,steps=33600,split=15500,cap=2950000,grad=.000465).items():
        p.add_argument('--'+k,type=type(d),default=d)
    launch(p.parse_args())
