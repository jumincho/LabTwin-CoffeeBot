"""Zero-shot controls of the exact same controller widths as the final hierarchical system.
Transfer the actual zero-step ancestors via the same zero-padding as place/duration.
There are no learned weights in the new output actions or history links.
"""
from pathlib import Path
import torch,json,hashlib
from rl import Agent
root=Path(__file__).resolve().parents[1]/'models'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@torch.no_grad()
def architecture():
    torch.manual_seed(7931)
    torch.set_num_threads(1)
    folder=root/'matched_zero';folder.mkdir(exist_ok=True)
    record={}
    for name,source,obs,act in [('navigation','wide191',188,3),('place','place43',21,7),('skill','reach44',12,4),('balance','steady813',49,8)]:
        p=root/source/'iter0000.pt'
        cp=torch.load(p,weights_only=True,map_location='cpu')
        assert cp['iteration']==0 and not cp['optimizer']['state']
        old=Agent(**cp['config']);old.load_state_dict(cp['state'])
        new=Agent(**dict(cp['config'],obs=obs,act=act))
        result=new.state_dict()
        for key,dst in result.items():
            src=cp['state'][key]
            if key!='logstd':dst.zero_()
            dst[tuple(slice(0,k) for k in src.shape)].copy_(src)
        new.load_state_dict(result)
        z=torch.randn(256,obs)
        prev=old.decide(z[:,:cp['config']['obs']])[0]
        pred=new.decide(z)[0]
        m=prev.shape[1]
        drift=float((pred[:,:m]-prev).abs().max())
        assert drift<1e-6 and not torch.count_nonzero(pred[:,m:])
        file=p
        if name in ('navigation','place'):
            file=folder/(name+'.pt')
            if not file.exists():
                torch.save(dict(config=new.config,state=result,iteration=0,ancestor=sha(p),seed=cp['seed']),file)
            test=torch.load(file,map_location='cpu',weights_only=True)
            assert all(torch.equal(x,test['state'][k]) for k,x in result.items())
        record[name]=dict(source=str(p.relative_to(root)),before=str(file.relative_to(root)),parent_sha256=sha(p),before_sha256=sha(file),
            old=cp['config'],padded=new.config,ancestor_seed=cp['seed'],max_delta=drift)
        print(name,cp['config'],obs,act,drift,flush=True)
    (folder/'parents.json').write_text(json.dumps(record,indent=1))
if __name__=='__main__':architecture()
