"""Secondary paired endpoints. No tuning, no averaging over particle resolutions."""
import numpy as np
import argparse,json,hashlib
from audit_runs import pair,count
from panel_ids import record,base,design,sha
levels=('coarse','standard','fine')
tolerance=(0.,.01,.10,.25,.50,1.)
def load(label,evaluation):
    p=record/(label+'_comparison.npz')
    data=dict(np.load(p))
    stamps={'results':sha(p)}
    if evaluation.startswith('panel_'):
        f=record/evaluation/'provenance.json'
        info=json.loads(f.read_text())
        assert sha(base/'frozen'/'ids.json')==info['ids']
        assert sha(record/(evaluation+'.npz'))==info['output']
        stamps['provenance']=sha(f)
        expected=[(r['uid'],r['family']) for block in design().values() for r in block['rows']]
        assert set(expected)==set(zip(data['uid'],data['family'])) and len(expected)==len(data['uid'])==96
        sources=list(info['inputs'])
    else:sources=[evaluation]
    byid={}
    keys=('success','family','fill','invalid','station','no_volume_loss','coffee_loss_ml','rinse_loss_ml','contact','fall','drop')
    for d in sources:
        f=record/d/'outcomes.npz'
        stamps[d]=sha(f)
        with np.load(f) as z:
            rows={k:z[k] for k in keys}
            for i,u in enumerate(z['uid']):
                assert u not in byid
                byid[u]=[rows[k][i] for k in keys]
    rows=[byid[u] for u in data['uid']]
    assert len(np.unique(data['uid']))==len(rows)
    for j,k in enumerate(keys):
        vals=np.array([r[j] for r in rows])
        if k in data:assert np.array_equal(data[k],vals)
        data[k]=vals
    assert np.array_equal(data['ok'],data['success']) and np.array_equal(data['reference'],data['coffee_loss_ml'])
    assert np.array_equal(data['no_volume_loss'],(data['coffee_loss_ml']==0.) & (data['rinse_loss_ml']==0.))
    x=np.column_stack([data[v+'_loss'] for v in levels]);pre=np.column_stack([data[v+'_pre'] for v in levels])
    assert np.isfinite(x).all() and np.all((pre>=0.)&(pre<=x)) and (x<=data['fill'][:,None]+.00001).all()
    assert data['station'].all() and not (data['invalid']&data['success']).any()
    data['joint']=data['ok']&(x.max(1)==0.)
    data['strict']=data['joint']&data['no_volume_loss']
    data['worst']=x.max(1)
    data['pre_zero']=pre.max(1)==0.
    return data,stamps
def describe(d,m):
    def sel(k):return d[k][m]
    def cnt(k):return int(sel(k).sum())
    def loss(k):
        x=sel(k)
        return dict(zero=int((x==0.).sum()),median=float(np.median(x)),mean=float(x.mean()),
                    p95=float(np.percentile(x,95)),max=float(x.max()))
    group=dict(n=cnt('ok')+int((~sel('ok')).sum()),h1=cnt('ok'),joint=count(sel('joint')),strict=count(sel('strict')),
              invalid=cnt('invalid'),pre_zero=cnt('pre_zero'),moisture_zero=cnt('no_volume_loss'),
              per_resolution={k:dict(overall=loss(k+'_loss'),before_failure=loss(k+'_pre'),
              h1_zero=int((sel('ok')&(sel(k+'_loss')==0.)).sum())) for k in levels},
              cutoffs={str(v):int((sel('ok')&(sel('worst')<=v)).sum()) for v in tolerance},
              max_particle=loss('worst'),reference=loss('reference'))
    assert group['joint']['success']==group['cutoffs']['0.0']
    return group
def main(name,entries):
    cache={};hashes={};stats={};pairs={}
    for a in entries:
        label,evaluation=a.split('=')
        assert label.isidentifier() and evaluation.isidentifier() and label not in cache
        d,stamps=load(label,evaluation)
        cache[label]=d;hashes[label]=stamps
        allrows=np.ones(len(d['uid']),bool)
        masks={'all':allrows}
        if evaluation.startswith('panel_'):
            masks.update(test=d['family']<10,ood=d['family']>=10)
            assert masks['test'].sum()==60 and masks['ood'].sum()==36
        for col in ('family','fill'):
            for n in np.unique(d[col]):masks[col+'_'+str(int(n))]=d[col]==n
        stats[label]={j:describe(d,m) for j,m in masks.items()}
        for m in ('all','test','ood'):
            if m not in masks:continue
            s=stats[label][m]
            print(label,m,'n',s['n'],'h1',s['h1'],'joint',s['joint']['success'],'strict',s['strict']['success'],'counts',s['cutoffs'])
        first=next(iter(cache))
        if first==label:continue
        x=cache[first]
        for k in ('uid','family','fill'):assert np.array_equal(d[k],x[k])
        side={}
        for k,m in masks.items():
            if k not in ('all','test','ood'):continue
            cut=lambda z: {key:z[key][m] for key in ('family','ok','joint','strict','pre_zero')}
            side[k]={v:pair(cut(x),cut(d),v) for v in ('ok','joint','strict','pre_zero')}
            print('PAIR',first,label,k,side[k]['strict'])
        pairs[label]=side
    result=dict(protocol=sha(base/'DRINK_TEST.md'),hashes=hashes,summary=stats,first=next(iter(cache)),pairs=pairs)
    assert name.isidentifier()
    with (record/'analysis'/(name+'.json')).open('x') as f:json.dump(result,f,indent=1,allow_nan=False)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('name');q.add_argument('panels',nargs='+')
    a=q.parse_args()
    main(a.name,a.panels)
