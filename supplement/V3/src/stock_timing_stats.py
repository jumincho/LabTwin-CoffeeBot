"""Analysis of action replay at original and displaced event times."""
from paper_stats import verified,stock,P,D,R
from clock_analysis import onset,traces
from replay_contrast import compare_metric
from audit_runs import compare,measure,checksum
import stock_timing
from stock_timing import condition
import numpy as np, json
def read(k):
    d=R/('h2_time_'+k)
    q,st=verified(d,False)
    f=d.parent/(d.name+'_range.npz')
    a=stock(d,f,False);assert not (q['success']&~a['go']).any()
    st['range']=checksum(f)
    with np.load(d/'evidence.npz') as z:
        obs={k:z[k][2777:]for k in ('pilot','actors','base','hazard')}
    return dict(out=q,obs=obs,source=st,stock=a)
def main():
    stock_timing.F=P/'frozen'
    a,b,s=condition()
    import hashlib
    assert [hashlib.sha256(t.tobytes()).hexdigest() for t in (a,b,s)]==json.loads((P/'frozen'/'stock_timing.json').read_text())['table']
    assert np.array_equal(a[:,0],b[:,0])
    timing=P/'frozen'/'stock_timing.json'
    stamp=json.loads(timing.read_text())
    assert checksum(P/'PAPER_CLOCK.md')==stamp['intent']
    assert checksum(P/'src'/'stock_timing.py')==stamp['source']
    names=['base','play','shift','copy']
    data=[read(k)for k in names]
    q=[v['out']for v in data]
    for k,v in enumerate(data):
        assert np.array_equal(q[k]['scenarios'],a if k<2 else b)
        assert np.array_equal(v['stock']['bean'],data[0]['stock']['bean'])
        for h in ('uid','goal','speed','fill','base0','cup0','seed'):
            assert np.array_equal(q[0][h],q[k][h]),h
        assert np.array_equal(v['obs']['actors'],data[2*(k//2)]['obs']['actors'])
        if k in [1,3]:assert np.array_equal(v['obs']['pilot'],data[0]['obs']['pilot'])
    j=onset(data[0]['obs'],data[2]['obs'],s==0)
    trace=traces(data[0],data[2],j)
    families=a[:,1].astype('i')
    marks={'moving':s!=0,'still':s==0,'all':s>-100.,'early':s<0,'late':s>0}
    out=dict(names=names,proof=[v['source']for v in data],groups={},origin=checksum(timing))
    for group,mask in marks.items():
        info={}
        for k in ('success','safe','drop','fall','station','contact','invalid','dry','placed'):
            info[k]=compare_metric(np.stack([m[k]for m in q]),families,mask)
        valid=mask&~trace['bad']
        h={k:int((trace[k]&valid).sum()) for k in ['before','after','precedes_contact','hit_by_window']}
        h.update(n=int(mask.sum()),usable=int(valid.sum()))
        h['clean']=int((valid&trace['precedes_contact']&~trace['before']).sum())
        sample=trace['response_time'][valid&trace['precedes_contact']&~trace['before']]
        if len(sample):h['delay']=np.quantile(sample,[.1,.5,.9]).tolist()
        info['signal']=h
        out['groups'][group]=info
        print(group,info['success']['counts'],info['success']['difference'],h,flush=True)
    dest=D/'h2_time'
    np.savez(dest.with_suffix('.npz'),t=j,delta=s,family=families,**trace)
    out['sha']=checksum(dest.with_suffix('.npz'))
    dest.with_suffix('.json').write_text(json.dumps(out,indent=1,allow_nan=False))
    print('FINISHED',dest,flush=True)
if __name__=='__main__':main()
