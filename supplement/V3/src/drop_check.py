"""Post-hoc kinematic cross-check using all 200 Hz samples, independent of the binary drop indicator."""
from benchmark import checksum
from pathlib import Path
import json,numpy as np
B=Path(__file__).resolve().parents[1];R=B/'records';A=R/'analysis'
def quant(x):
    return np.percentile(x,[0.,25.,50.,75.,100.]).tolist()
def main():
    raw=R/'survey_demo_open.npz'
    m=json.loads((A/'finger_release.json').read_text())
    src=A/'finger_release.npz'
    assert m['hashes']['release']==checksum(raw) and m['table']==checksum(src)
    d=dict(np.load(src));iv=d['start']+d['open_off'];n=len(iv);idx=np.arange(n)
    assert n==48 and np.all(d['open_off']>=0) and np.all(d['open_off']+4<d['open_drop'])
    with np.load(raw) as z:
        assert int(z['hz'])==50 and json.loads(str(z['meta']))['lift_frame']==2777
        assert np.array_equal(d['uid'],z['scenarios'][:,0])
        raw200=z['subcup']
        assert np.array_equal(raw200[::4],z['cups'][2776:-1,:,0])
        window50=iv+np.arange(15)[:,None]
        force=np.linalg.norm(z['support'][window50,idx,0,:],axis=-1)
        finger=np.linalg.norm(z['finger'][window50,idx].reshape(15,n,2,2,3).sum(3),axis=-1)
        window4=(iv-2776)*4+np.arange(57)[:,None]
        p=raw200[window4,idx,:3].astype('d')
    # Start at the first of five consecutive off samples and stop after 0.280 s, before floor contact.
    assert np.isfinite(p).all() and p[:,:,2].min()>.3
    assert np.all(finger<=.02)
    h=.005
    t=h*np.arange(len(p))
    x=p[:,:,2]
    par=np.polyfit(t,x,2)
    fitted=np.vander(t,3)@par
    def propagate(g,damp):
        pred=x.copy();rho=1.-h*damp
        for k in range(2,len(x)):
            pred[k]=pred[k-1]+rho*(pred[k-1]-pred[k-2])-g*h*h
        return np.abs(pred-x).max(0)*1.e3
    # This numerical baseline predicts from just the first two positions. No fit to the rest of the curve.
    names=dict(acceleration=-2.*par[0],fit_max_mm=np.abs(fitted-x).max(0)*1e3,fall_mm=(x[0]-x[-1])*1e3,
        damped_max_mm=propagate(9.81,.01),free_max_mm=propagate(9.81,0.),no_gravity_max_mm=propagate(0.,0.),
        support_max_n=force.max(0),finger_max_n=finger.max((0,2)),last_low=x[-1])
    report=dict(source=checksum(raw),cut=checksum(src),n=n,duration_s=t[-1],hz=200,samples=len(t),
       offset_counts={str(i):int((d['open_off']==i).sum()) for i in np.unique(d['open_off'])},
       quantiles={k:quant(v) for k,v in names.items()})
    dest=A/'release_gravity.npz'
    np.savez(dest,uid=d['uid'],t=t,pos=p,force=force,finger=finger,off=iv,**names)
    report['table']=checksum(dest)
    dest.with_suffix('.json').write_text(json.dumps(report,allow_nan=False,indent=1))
    print('VALIDATED',n,report['offset_counts'],flush=True)
    for k,v in names.items():print(k,np.round(quant(v),6))
if __name__=='__main__':main()
