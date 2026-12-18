"""Audit observations and initial states of paired independent full trials up to intervention.
Keep every outcome, including discrepancies and nonfinite values. No score overrides.
"""
from pathlib import Path
import json,sys,numpy as np
from benchmark import checksum
B=Path(__file__).resolve().parents[1];R=B/'records';A=R/'analysis'
M=2777;H=M+320
def select(folder):
    f=folder/'evidence.npz'
    h=(folder/'trajectory.sha256').read_text().split()[0]
    assert checksum(f)==h
    return np.load(f,allow_pickle=False),h
def audit(split,u,v,block):
    f=R/f'survey_{split}_{u}_{block:04d}';g=R/f'survey_{split}_{v}_{block:04d}'
    x,h1=select(f);y,h2=select(g)
    ac,bc=[json.loads(str(z['meta']))['params'] for z in (x,y)]
    for k in ('skill','balance','place','release','stability','field','console','seed','offset','data','n'):
        assert ac[k]==bc[k],(k,f,g)
    for k in ('goal','fill','speed','scenarios'):assert np.array_equal(x[k],y[k]),k
    uid=x['scenarios'][:,0].astype(np.int64);n=len(uid)
    out={};files=dict(a=h1,b=h2)
    for k in ('base','cup','panel','pilot','actors','finger_n','support_z','fluid','wash','route','hazard'):
        a=x[k];b=y[k]
        assert a.shape==b.shape and a.shape[:2]==(6037,n)
        neq=(a!=b).reshape(6037,n,-1).any(-1)
        out[k+'_first']=np.where(neq.any(0),neq.argmax(0),-1)
        if k in ('base','cup'):
            mm=np.linalg.norm((a[:H,:,:3]-b[:H,:,:3]).astype(np.float64),axis=-1)*1000
            for label,series in (('first',mm[:1]),('station',mm[:M]),('early',mm[M:])):
                out[k+'_'+label+'_mm']=series.max(0)
        if k=='support_z':
            out['support_delta_n']=np.abs(a[:H]-b[:H]).reshape(H,n,-1).max((0,2))
        del a,b
    for r,d in [('a',f),('b',g)]:
        with np.load(d/'outcomes.npz') as o:
            assert np.array_equal(uid,o['uid'])
            for key in ('success','first_spill','invalid','first_fall','first_hit','first_drop'):
                out[r+'_'+key]=o[key]
    x.close();y.close()
    out['uid']=uid
    out['family']=np.load(f/'cases.npy')[:,1].astype(int)
    print('BLOCK',u,v,split,block,n,'PRE',np.max(out['base_early_mm']),np.max(out['cup_early_mm']),flush=True)
    return out,files
def counts(x,mask):
    a=x['a_success'][mask];b=x['b_success'][mask]
    return dict(n=len(a),a=int(a.sum()),b=int(b.sum()),both=int((a&b).sum()),neither=int((~a&~b).sum()),only_a=int((a&~b).sum()),only_b=int((b&~a).sum()))
def run(label,split,u,v):
    assert split in ('test','ood');n=1280 if split=='test' else 768
    out=[];src=[]
    for i in range(0,n,512):
        z,files=audit(split,u,v,i)
        out.append(z);src.append(files)
    z={k:np.concatenate([q[k]for q in out])for k in out[0]}
    assert len(set(z['uid']))==n and all(len(a)==n for a in z.values())
    details={};history={}
    for k,a in z.items():
        if k.endswith('_mm'):
            mask=np.isfinite(a)
            details[k]=dict(finite=int(mask.sum()),above1=int((a>1).sum()),q50_90_99_max=np.percentile(a[mask],[50,90,99,100]).tolist())
        if k.endswith('_first'):
            history[k]=dict(equivalent=int((a<0).sum()),before=int(((a>=0)&(a<H)).sum()),first=int(a[a>=0].min()) if (a>=0).any()else None,at_decision=int((a==H).sum()))
    m=np.ones(n,bool)
    for k in ('base','cup','pilot','panel','actors'):
        a=z[k+'_first'];m&=(a<0)|(a>=H)
    out=dict(names=[u,v],split=split,cut=H,inputs=src,n=n,first=history,mm=details,all=counts(z,np.ones(n,bool)),matched=counts(z,m),other=counts(z,~m))
    out['support_diff_n']=float(np.nanmax(z['support_delta_n']))
    path=A/(label+'_'+split)
    with path.with_suffix('.npz').open('xb') as h:np.savez_compressed(h,**z)
    out['raw']=checksum(path.with_suffix('.npz'))
    with path.with_suffix('.json').open('x')as h:json.dump(out,h,allow_nan=False,indent=1)
    print('VERIFIED',path,out['matched'],out['other'],checksum(path.with_suffix('.json')),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
