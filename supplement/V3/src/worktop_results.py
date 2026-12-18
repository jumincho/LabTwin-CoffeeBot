"""Independent check of the predeclared landing intervention, using unmodified trial records."""
import sys, json, numpy as np
from paper_stats import verified,stock,P,D,R
from audit_runs import checksum,pair,compare,measure
def read(q):return json.loads(q.read_text())
lock=P/'frozen/worktop_hold.json'
design=read(lock);f=lock.with_suffix('.npy')
assert checksum(f)==design['table']
assert checksum(P/'src/worktop_ppo.py')==design['trainer']
assert checksum(P/'src/worktop_hold.py')==design['evaluator']
t=np.load(f)
assert len(np.unique(t[:,0]))==512
b=np.load(R/'worktop_sources.npz')
train=b['source']<400
assert len(train)==3952 and not np.intersect1d(b['trial_id'][train],b['trial_id'][~train]).size
assert not np.intersect1d(b['trial_id'],t[:,0]).size
folder=P/'models/worktop614'
def check_training():
    pick=read(folder/'selected.json')
    winning=pick['iteration']
    scores=[]
    for i in range(0,73,8):
        z=np.load(folder/f'valid_{i:04d}.npz')
        assert len(z['joint'])==512
        assert np.array_equal(z['joint'],z['success']&(z['peak_clutter']<=1.))
        assert np.all(~train[z['ids'].astype(int)])
        row=(z['joint'].mean(),z['success'].mean(),-float(np.sort(z['error'].ravel())[255])*1e3,-i)
        assert np.allclose(pick['ranking'][len(scores)],row,atol=.000001,rtol=.000001)
        scores.append(row)
    assert -max(scores)[-1]==winning
    path=folder/f'iter{winning:04d}.pt';assert checksum(path)==pick['sha256']
    return pick
def load(kind):
    path=R/('worktop_'+kind)
    v,stamp=verified(path,False)
    r=path.with_name(path.name+'_range.npz')
    a=stock(path,r,False)
    v.update(a)
    assert np.all(v['go']&v['opened']&v['examined'])
    assert np.array_equal(v['scenarios'],t) and np.array_equal(t,np.load(path/'cases.npy'))
    assert np.all(v['seed']==design['trial_seed']) and np.all(v['scenario_seed']==design['seed'])
    assert np.array_equal(v['clutter_success'],v['success']&(v['desktop_peak_n']<=1.))
    assert np.all(np.bincount(v['family'].astype(int))==32)
    cfg=read(path/'config.json')
    assert cfg['args']['desk_zone']=='observed'
    selected={n:cfg['hashes'][cfg['args'][n]] for n in ('place','balance','skill','navigation')}
    if kind=='new':assert selected['place']==check_training()['sha256']
    note=measure(v)
    note.update(raw=stamp,policies=selected,bean_sensors=checksum(r),
        peak_n=np.percentile(v['desktop_peak_n'],[50,75,90,95,99,100]).tolist(),
        desk_success_noncontact=int((v['success']&~v['clutter_success']).sum()))
    print(kind,{k:note[k] for k in ['n','success','clutter_success','desk_contact','loss','contact','invalid']},flush=True)
    return v,note
if __name__=='__main__':
    a,s=load('old')
    if 'early' in sys.argv:sys.exit()
    b,w=load('new')
    for k in ('skill','navigation','balance'):assert w['policies'][k]==s['policies'][k]
    for k in ('bean','estimate','go','examined','opened'):
        assert np.array_equal(a[k],b[k]),k
    result=compare(b,a)
    assert all(max(v)==0. for v in result['initial_mm_deg'].values())
    for k in ('clutter_success','clear_desktop'):result['comparisons'][k]=pair(b,a,k)
    print(result['comparisons']['clutter_success'])
    output=dict(before=s,after=w,design=checksum(lock),compare=result,chosen=check_training(),
      source_ids=int(np.unique(b['uid']).size),training_states=int(train.sum()),validation_states=int((~train).sum()))
    (D/'worktop.json').write_text(json.dumps(output,indent=1,allow_nan=False))
    print('VERIFIED',flush=True)
