"""Explore the new four-bin timing split and keep all pairs even if they fail."""
import numpy as np,json
from paper_stats import P,R,D,verified,stock
from audit_runs import compare,union,measure,pair,checksum
from paper_push import design
def read(x):
    return json.loads(x.read_text())
def group(mix,blind,mask):
    both=mask&mix['success']&blind['success']
    q=dict(rows=int(mask.sum()),common=int(both.sum()))
    if both.any():
        q['time_advantage_s']=np.percentile(blind['arrival'][both]-mix['arrival'][both],[10,50,90]).tolist()
    v=[]
    for bundle in (mix,blind):
        v.append({k:bundle[k][mask]for k in ['family','success','station','invalid','fall','contact','drop','dry','arrival','first_hit','coffee_loss_ml']})
    for name,d in zip(('mix','blind'),v):
        q[name]={k:int(d[k].sum())for k in ['success','station','contact','fall','drop','invalid']}
        q[name]['loss']=int((d['coffee_loss_ml']>.001).sum())
        q[name]['median']=float(np.median(d['arrival'][d['success']]))if d['success'].any()else None
    q['paired']={k:pair(v[0],v[1],k)for k in ['success','contact','fall','dry']}
    return q
def main():
    q,shift,bins=design()
    frozen=P/'frozen'/'wide_time.npy'
    proof=read(frozen.with_suffix('.json'))
    assert checksum(frozen)==proof['digest']and np.array_equal(np.load(frozen),q)
    assert proof['source']==checksum(P/'src/paper_push.py')==checksum('paper_push.py')
    assert proof['procedure']==checksum(P/'WIDE_TIME.md')
    assert proof['policy']==checksum(P/'models/mix779/iter2400.pt')
    src={};data={};cfg={}
    for k in ('mix','blind'):
        records=[]
        src[k]=[]
        for j in (0,512):
            place=R/f'wide_{k}_{j:04d}'
            d,t=verified(place,False)
            f=place.with_name(place.name+'_range.npz')
            sensor=stock(place,f,False);t['sensor']=checksum(f)
            d.update(sensor)
            assert np.array_equal(q[j:j+512],d['scenarios'])and np.all(d['seed']==811325+j)
            assert not (d['success']&~d['go']).any()
            params=read(place/'config.json')['args']
            assert params['pilot']==('policy' if k=='mix'else 'blind')
            if k=='mix':cfg[j]=params
            else:
                assert np.array_equal(data['mix']['bean'][j:j+512],d['bean'])
                for v in ('balance','place','skill','navigation','offset','n','steps','seed','scenario_seed','console','field'):
                    assert params[v]==cfg[j][v],v
            records.append(d);src[k].append(t)
        data[k]=union(records)
    a,b=data['mix'],data['blind']
    notes=compare(a,b)
    m=shift!=0.
    assert m.sum()==896 and np.max([v[1]for v in notes['initial_mm_deg'].values()])<1.e-4
    masks={'dynamic':m,'static':~m,'all':np.ones(len(q),bool)}
    for i in range(4):masks['bin'+str(i)]=(bins==i)&m
    for i in range(16):masks['family'+str(i)]=q[:,1]==i
    result=dict(proof=proof,source=src,full=notes,groups={})
    for label,mask in masks.items():
        z=group(a,b,mask);result['groups'][label]=z
        print(label,z['rows'],z['mix']['success'],z['blind']['success'],z.get('time_advantage_s'),flush=True)
    (D/'wide.json').write_text(json.dumps(result,indent=1,allow_nan=False))
    np.savez(D/'wide.npz',uid=a['uid'],family=a['family'],time=shift,trained=a['success'],masked=b['success'])
    print('VERIFIED',checksum(D/'wide.json'))
if __name__=='__main__':main()
