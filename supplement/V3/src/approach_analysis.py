"""Describe the approach to each contact of the untrained-navigation arm, using common time indices.
The reference stratum is deliberately selected on an event. Not used for policy fitting or success scores.
"""
from pathlib import Path
import json,sys,numpy as np
from benchmark import checksum
from audit_runs import pair
R=Path(__file__).resolve().parents[1]/'records'
def get(label,split,offset):
    folder=R/f'survey_{split}_{label}_{offset:04d}'
    path=folder/'evidence.npz'
    digest=checksum(path)
    assert digest==(folder/'trajectory.sha256').read_text().split()[0]
    stats=dict(np.load(folder/'outcomes.npz'))
    with np.load(path) as z:
        params=json.loads(str(z['meta']))['params']
        series={k:z[k] for k in ['base','cup','actors','pilot','scenarios']}
    return series,stats,params,digest
def chunk(label,split,offset):
    a,ea,ra,ha=get('pre_nav',split,offset);b,eb,rb,hb=get(label,split,offset)
    assert np.array_equal(a['actors'],b['actors']) and np.array_equal(a['scenarios'],b['scenarios'])
    for k in ['field','console','desk_zone','release','n','steps','stability','seed','offset','balance','place','skill']:
        assert ra[k]==rb[k],k
    for k in ['base','cup']:assert np.array_equal(a[k][0],b[k][0])
    for k in ['uid','goal','speed','fill','family']:assert np.array_equal(ea[k],eb[k])
    q=ea['first_hit'];idx=np.flatnonzero(q>=0);j=q[idx]
    assert (j>2777+320+200).all() and np.array_equal(q>=0,ea['contact'])
    at=j[:,None]+np.arange(-200,1)
    g=idx[:,None]
    y={'uid':ea['uid'][idx],'family':ea['family'][idx],'step':j,'index':idx+offset,'hit_b':eb['contact'][idx],
        'h1_b':eb['success'][idx],'valid':~(ea['invalid'][idx]|eb['invalid'][idx])}
    for k,arr in [('a',a),('b',b)]:
        m=arr['pilot'][at,g]
        pelvis=arr['base'][at,g,:2]
        cup=arr['cup'][at,g,:2]
        # 1 second of planar displacement ending 100 ms before contact. No look-ahead or smoothing of per-step motion.
        y[k+'_m']=np.linalg.norm(pelvis[:,-6]-pelvis[:,-56],axis=1)
        y[k+'_xy']=pelvis
        y[k+'_cup']=cup
        y[k+'_u']=m
        y[k+'_brake']=m[:,-151:-1,0].min(1)<-.5
    y['outer']=a['actors'][at,g]
    y['sep']=np.linalg.norm(y['a_xy'][:,-1]-y['b_xy'][:,-1],axis=1)
    y['sep_cup']=np.linalg.norm(y['a_cup'][:,-1]-y['b_cup'][:,-1],axis=1)
    t=eb['first_spill']
    extra=dict(n=len(q),events=len(j),first_contact=int(j.min()),last_contact=int(j.max()),first=ha,second=hb,
               spill_before_start=int(((t>=0)&(t<2777+320)).sum()),early_and_fails=int(((t>=0)&(t<2777+320)&~eb['success']).sum()))
    return y,extra
def run(tag,label,split,allblocks=False):
    n=1280 if split=='test' else 768
    reports=[chunk(label,split,i) for i in range(0,n if allblocks else 512,512)]
    z={k:np.concatenate([r[0][k] for r in reports]) for k in reports[0][0]}
    y=dict(selection='any pre_nav first_hit before examining its pair',label=label,split=split,
           blocks=[r[1] for r in reports],n=sum(o['n'] for _,o in reports),events=len(z['uid']),nvalid=int(z['valid'].sum()))
    y['summary']={}
    for g in [-1]+sorted(set(z['family'].tolist())):
        mask=z['valid'] if g==-1 else z['valid']&(z['family']==g)
        if not mask.any():continue
        m=y['summary'][str(g)]=dict(n=int(mask.sum()))
        for k in ['hit_b','h1_b','a_brake','b_brake']:m[k]=int(z[k][mask].sum())
        for k in ['a_m','b_m','sep','sep_cup']:
            m[k]=np.percentile(z[k][mask],[10,25,50,75,90]).tolist()
    out=R/'analysis'/tag
    np.savez_compressed(out.with_suffix('.npz'),**z)
    y['table']=checksum(out.with_suffix('.npz'))
    out.with_suffix('.json').write_text(json.dumps(y,indent=1,allow_nan=False))
    print('STRATUM',y['n'],y['events'],y['nvalid'],y['summary']['-1'],flush=True)
    print('VERIFIED',tag,y['table'])
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3],'--all' in sys.argv)
