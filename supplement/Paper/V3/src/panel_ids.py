"""Choose blinded particle subsets using scene IDs only, then extract unchanged captured poses."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
record=base/'records';plan=base/'frozen'/'ids.json'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def design():
    groups={};ids=[]
    for group in ('test','ood'):
        f=base/'suite'/(group+'.csv')
        z=np.loadtxt(f,delimiter=',',skiprows=1)
        pool=np.unique(z[:,1]).astype(int)
        rows=[]
        for k in pool:
            q=np.flatnonzero(z[:,1]==k)
            for idx in q[z[q,0].argsort()[:6]]:
                rows.append(dict(family=int(k),row=int(idx),offset=int(idx//512*512),uid=int(z[idx,0])))
        groups[group]=dict(sha256=sha(f),rows=rows)
        ids.extend(r['uid'] for r in rows)
    assert len(set(ids))==96
    plan.parent.mkdir(exist_ok=True)
    if not plan.exists():plan.write_text(json.dumps(groups,indent=1))
    assert json.loads(plan.read_text())==groups
    print('PANEL_IDS',len(ids),sha(plan))
    return groups
def extract(mode):
    data=design()
    name='panel_'+mode
    out=record/name;out.mkdir(exist_ok=False)
    uid=[];family=[];pose=[];fill=[];hit=[];loss=[];ok=[];bad=[];lo=[]
    sources={}
    for split,info in data.items():
        rows=info['rows']
        for offset in sorted(set(p['offset'] for p in rows)):
            folder=record/f'survey_{split}_{mode}_{offset:04d}'
            raw=folder/'measurements.npz'
            digest=sha(raw)
            assert digest==(folder/'measurements.sha256').read_text().split()[0]
            sources[str(folder.name)]=digest
            u=np.load(raw)
            m=np.load(folder/'outcomes.npz')
            assert int(u['sample_hz'])==200 and np.array_equal(u['uid'],m['uid'])
            batch=[v for v in rows if v['offset']==offset]
            where=[v['row']-offset for v in batch]
            assert u['uid'][where].tolist()==[v['uid'] for v in batch]
            pose.append(u['pose'][:,where]);fill.extend(u['fill'][where]);uid.extend(u['uid'][where])
            for key,result in [('success',ok),('coffee_loss_ml',loss),('family',family),('contact',hit),('invalid',bad),('fall',lo)]:result.extend(m[key][where])
    idx=np.lexsort((uid,family))
    assert len(idx)==96
    pos=np.concatenate(pose,axis=1)[:,idx]
    # Invalid executions stay in the denominator. Never repair a nonfinite trajectory.
    finite=np.isfinite(pos).all((0,2))
    np.savez(out/'outcomes.npz',uid=np.array(uid)[idx],family=np.array(family)[idx],success=np.array(ok)[idx],
        coffee_loss_ml=np.array(loss)[idx],contact=np.array(hit)[idx],fall=np.array(lo)[idx],
        invalid=np.array(bad)[idx],fill=np.array(fill)[idx],finite=finite)
    np.savez(record/(name+'.npz'),uid=np.array(uid)[idx],pose=pos,fill=np.array(fill)[idx],sample_hz=200,
        sha=hashlib.sha256(pos.tobytes()).hexdigest())
    (out/'provenance.json').write_text(json.dumps(dict(inputs=sources,ids=sha(plan),output=sha(record/(name+'.npz'))),indent=1))
    print('PANEL',mode,len(uid),np.sum(finite),np.sum(ok),np.sum(bad),flush=True)
    if not finite.all():raise ValueError('Nonfinite trials flagged. Pass only explicitly finite indices to the solver.')
if __name__=='__main__':
    if len(sys.argv)==1:design()
    for mode in sys.argv[1:]:extract(mode)
