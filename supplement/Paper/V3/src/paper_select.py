"""Select grasp policy on the declared local validation rows and check every stored optimizer."""
from pathlib import Path
import torch,hashlib,json,numpy as np
B=Path(__file__).resolve().parents[1];T=B/'models/paper285'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def go():
    m=json.loads((T/'meta.json').read_bytes())['args']
    assert m['n']==512 and m['steps']==48 and m['seed']==285
    log=list(map(json.loads,(T/'log.jsonl').read_text().splitlines()))
    val=[a for a in log if a['split']=='valid'];train=[a for a in log if a['split']=='train']
    assert [a['iter']for a in val]==list(range(0,49,6))
    assert [a['iter']for a in train]==list(range(1,49))
    win=min(val,key=lambda a:(-round(a['total']*512),a['wrong_neighbor'],-a['mean_reward'],a['iter']))
    base=torch.load(m['warm'],map_location='cpu',weights_only=True)['state']
    et=0;records=[]
    for row in val:
        k=row['iter'];p=T/f'iter{k:04d}.pt'
        store=torch.load(p,map_location='cpu',weights_only=True)
        if k==0:assert all(torch.equal(store['state'][key],base[key]) for key in base)
        assert k==store['iteration'] and all(torch.isfinite(v).all() for v in store['state'].values())
        steps=[int(s['step'])for s in store['optimizer']['state'].values()] or [0]
        assert min(steps)==max(steps)==sum(a['epochs'] for a in train[:k])*5
        z=dict(np.load(T/f'valid_{k:04d}.npz'))
        assert z['success'].sum()==round(row['total']*512)
        h=hashlib.sha256()
        for key,v in sorted(store['state'].items()):
            if key.startswith('policy.'):h.update(key.encode());h.update(v.contiguous().numpy().tobytes())
        records.append(dict(sha256=sha(p),steps=steps[0],policy=h.hexdigest(),iteration=k,summary=row))
    assert len(set(a['policy'] for a in records))==9
    name=f"paper285/iter{win['iter']:04d}"
    summary=dict(skill=name,source=sha(T/'log.jsonl'),init=log[0],selected=win,records=records,n=512*48,elapsed=val[-1]['elapsed'])
    dest=B/'frozen/paper_choice.json'
    with dest.open('x') as fp:json.dump(summary,fp,indent=1)
    print('CHOSEN',name,sha(dest),summary['n'],round(win['total']*512),win['mean_reward'],records[-1]['steps'])
if __name__=='__main__':go()
