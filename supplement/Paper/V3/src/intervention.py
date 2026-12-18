"""Probe a frozen policy at the states logged during demo rollouts.
Removing a track includes its velocity, range forecast and lagged measurements.
Only a policy output is recomputed. The robot trajectory is never edited.
"""
from pathlib import Path
import torch,numpy as np,rl,json,hashlib,sys
from benchmark import checksum,compact
BASE=Path(__file__).resolve().parents[1]
def hide(x,tracks):
    y=x.clone()
    for i in tracks:
        y[...,8*i:8*i+8]=0
        y[...,64+8*i:72+8*i]=0
        if i<4 and y.shape[-1]==188:
            for j in (136,156):y[...,j+5*i:j+5*i+5]=0
            y[...,176+2*i:178+2*i]=0
    return y
@torch.inference_mode()
def run(name,stem='responses'):
    assert stem.isidentifier()
    dest=BASE/'records'/name
    src=dest.with_suffix('.npz')
    assert checksum(src)==(dest/'trajectory.sha256').read_text().split()[0]
    with np.load(src) as data:
        params=json.loads(str(data['meta']))
        cfg=params['params']
        assert cfg['save_obs'] and cfg['pilot']=='policy'
        model=Path(cfg['navigation'])
        q=compact(data)
        obs=torch.tensor(data['sensor'],device='cpu',dtype=torch.float)
        idx=data['sensor_indices']
        frames=idx+params['lift_frame']
    actual=np.load(dest/'outcomes.npz')
    rl.D='cpu'
    net=rl.Agent.load(model)
    assert obs.shape[-1]==net.config['obs']==188
    def infer(x):return net.policy(x).tanh().numpy()
    y=infer(obs)
    # The recorded feedback is the post-slew command at this 50 Hz step.
    steps=q['pilot']
    prev=steps[frames-1]
    u=steps[frames]
    # Nav.guide advances the index before Adaptive.__call__ applies this decision.
    used=q['route'][frames,:,0]<14
    got=prev+.19*(y*used[:,:,None]-prev)
    diff=np.max(np.abs(got-u),axis=-1)
    viable=(~actual['invalid'][None,:])&used&actual['station'][None,:]
    for key in ('first_hit','first_fall','first_spill','first_drop'):
        k=actual[key][None,:]
        viable&=((k<0)|(frames[:,None]<k))
    if np.any(viable):
        print('DELTA from half observations',np.percentile(diff[viable],[0,50,90,99.9,100]))
        assert np.percentile(diff[viable],99.9)<.006
    reports={};payload=dict(target=y,saved=steps[frames],used=used,sample=viable,frames=frames,error=diff,uid=actual['uid'])
    for label,ids in [('humans',[0,1]),('chair',[2]),('door',[3]),('tiles',[4,5]),('tracks',list(range(6)))]:
        z=hide(obs,ids);alt=infer(z)
        if label=='tracks':
            assert z[...,:48].abs().max()==0 and z[...,64:112].abs().max()==0 and z[...,136:184].abs().max()==0
            assert torch.equal(z[...,-4:],obs[...,-4:])
        seen=(obs!=z).any(-1).numpy()
        active=seen&viable
        mag=np.linalg.norm(alt-y,axis=-1)
        assert np.all(mag[~seen]<.0001)
        payload['masked_'+label]=alt
        payload['visible_'+label]=seen
        row=dict(n=int(active.sum()),episodes=int(active.any(0).sum()),changed=int((active&(mag>.05)).sum()))
        if np.any(active):
            row.update(norm_q=np.percentile(mag[active],[10,50,90]).tolist(),axis_mean_abs=np.mean(np.abs(alt-y)[active],axis=0).tolist())
        reports[label]=row
        print('INTERVENTION',label,row,flush=True)
    path=dest/(stem+'.npz')
    np.savez(path,**payload)
    (dest/(stem+'.json')).write_text(json.dumps(dict(sha256=checksum(path),policy=checksum(model),modes=reports),indent=2,allow_nan=False))
if __name__=='__main__':
    torch.set_num_threads(3)
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',nargs='+')
    parser.add_argument('--stem',default='responses')
    ns=parser.parse_args()
    for tag in ns.tag:run(tag,ns.stem)
