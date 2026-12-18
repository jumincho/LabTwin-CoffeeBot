"""Audit the paper branch independently, including readout interlocks and exact pairing."""
from pathlib import Path
import numpy as np,json,sys
from audit_runs import check,compare,union,measure,pair,checksum
B=Path(__file__).resolve().parents[1];P=B.parent/'Paper'/'V3';R=P/'records'
D=B/'records'/'analysis'
def stock(d,t,full):
    q=dict(np.load(t));x=q['scan']
    assert np.array_equal(q['frames'],np.arange(974,1074))
    assert np.array_equal(q['accept'],q['estimate']>=20.)
    assert np.array_equal(q['scanned'],(x[:,:,3]>=6).any(0))
    assert np.array_equal(q['accept'],x[-1,:,4]>0)
    assert not (q['accept']&((q['truth']<18.)|~q['opened'])).any()
    good=(x[:,:,8:]>=0).sum(2)>=5
    assert not (good&(x[:,:,0]<=.03)).any()
    got=q['scanned'];idx=(x[:,:,3]>=6).argmax(0);v=np.flatnonzero(got)
    if len(v):
        assert (idx[v]>=5).all()
        assert good[idx[v,None]-np.arange(6),v[:,None]].all()
        assert np.allclose(q['estimate'][v],x[idx[v,None]-np.arange(6),v[:,None],1].mean(1),atol=2.e-4)
    if full:
        with np.load(d.with_suffix('.npz')) as trace:
            assert np.array_equal(trace['panel'][974:1074,:,4],x[:,:,0])
            assert (trace['status'][-1,~q['accept'],2]==0).all()
    return dict(bean=q['truth'],opened=q['opened'],examined=q['scanned'],go=q['accept'],
                estimate=q['estimate'],lid=x[:,:,0].max(0)*1.e3)
def verified(d,demo):
    if demo:return check(d,True)
    from benchmark import outcome
    q,stamp=check(d,False)
    ev=d/'evidence.npz'
    assert checksum(ev)==stamp['raw']
    with np.load(ev) as raw:y=outcome(raw)
    with np.load(d/'outcomes.npz') as run:
        assert sorted(run)==sorted(y)
        for k in y:
            old,new=run[k],y[k]
            if np.array_equal(old,new,equal_nan=True):continue
            # arccos float32 on two CPU instruction sets can differ by a few ULP.
            # Require exactly matching decisions and all other fields. Never rewrite either.
            assert k=='tilt' and np.array_equal(old<=6.,new<=6.),(d,k)
            assert np.allclose(old,new,equal_nan=True,rtol=0.,atol=.0000611),(d,k)
            diff=np.abs(old-new)
            stamp['tilt_roundoff_deg']=float(np.nanmax(diff))
            stamp['tilt_distinct']=int((diff>0).sum())
    return q,stamp
def load(k,demo):
    groups=[];checks=[]
    for i in ([0] if demo else [0,512]):
        name=('survey_demo_paper_'+k if demo else f'h2_{k}_{i:04d}')
        d=(B/'records' if demo else R)/name
        t=d.parent/(name+'_range.npz')
        y,stub=verified(d,demo)
        assert np.array_equal(y['scenarios'],np.load(d/'cases.npy'))
        if not demo:
            h=P/'frozen'/'paper_eval.npy'
            pr=json.loads(h.with_suffix('.json').read_text())
            assert checksum(h)==pr['digest'] and checksum(P/'PAPER.md')==pr['procedure']
            assert np.array_equal(y['scenarios'],np.load(h)[i:i+512])
            assert (y['seed']==640211+i).all()
        y.update(stock(d,t,demo))
        assert not ((y['station']|y['success'])&~y['go']).any()
        assert not ((y['filled_ml']>.01)&~y['go']).any()
        stub.update(stock=checksum(t))
        groups.append(y);checks.append(stub)
    q=union(groups)
    assert (np.bincount(q['family'].astype(int))==(3 if demo else 64)).all()
    m=measure(q)
    m.update({n:int(q[n].sum()) for n in ('opened','examined','go','released')})
    v=q['examined']
    m['errors_g']=np.percentile(np.abs(q['estimate'][v]-q['bean'][v]),[50,95,100]).tolist() if v.any() else None
    m['checks']=checks
    m['fail_by_index']=np.where(~q['success'])[0].tolist()
    m['lid_mm']=np.percentile(q['lid'],[0,50,100]).tolist()
    m['zero_loss_success']=int((q['success']&(q['coffee_loss_ml']==0.)&(q['rinse_loss_ml']==0.)).sum())
    print(k,*(str(key)+'='+str(m[key]) for key in ('n','opened','examined','go','station','contact','fall','drop','loss','placed','success','invalid','zero_loss_success')),flush=True)
    return q,m
def blocked(mode,ref):
    d=R/('survey_demo_paper_'+mode)
    assert np.array_equal(ref['scenarios'],np.load(d/'cases.npy'))
    t=d.parent/(d.name+'_range.npz')
    raw=d.with_suffix('.npz')
    assert checksum(raw)==(d/'trajectory.sha256').read_text().split()[0]
    r=stock(d,t,True)
    assert all(r['opened']) and not any(r['go'])
    if mode=='covered':
        assert not any(r['examined']) and np.array_equal(r['bean'],ref['bean'])
    else:
        assert all(r['examined']) and all(r['bean']<18.)
    with np.load(raw) as z:
        assert len(z['body'])==2777 and z['body'][:,:,0,2].min()>.49
        assert (z['status'][-1,:,1]==45).all() and z['status'][:,:,2].max()==0
        assert z['panel'][:,:,1:4].max()<.006 and z['panel'][-1,:,4].max()<.004
        for key,init in [('body','base0'),('cups','cup0')]:
            assert np.allclose(z[key][0,:,0],ref[init],atol=.0002)
    return dict(sha256=checksum(raw),scan=checksum(t),n=len(r['bean']),read=int(r['examined'].sum()),go=0,
                true47=float(r['bean'][47]),estimate47=float(r['estimate'][47]))
def main(tag,keys):
    demo=tag.startswith('demo')
    stats={};a={};results={}
    for k in keys:a[k],stats[k]=load(k,demo)
    for k in keys[1:]:
        assert np.array_equal(a[keys[0]]['bean'],a[k]['bean'])
        p=compare(a[keys[0]],a[k])
        results[keys[0]]={**results.get(keys[0],{}),k:p}
        print(k,'pair',p['comparisons']['success'],'initial',p['initial_mm_deg'],flush=True)
    block={m:blocked(m,a[keys[0]]) for m in ('low','covered')} if demo else {}
    path=D/('paper_'+tag+'.json')
    path.write_text(json.dumps(dict(metrics=stats,pairs=results,interlock=block),indent=1,allow_nan=False))
    print('FINISHED',path,checksum(path),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
