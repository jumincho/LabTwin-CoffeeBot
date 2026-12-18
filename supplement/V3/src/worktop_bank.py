"""Reach the D02 cluttered patch with the frozen paper policy. Save actual pre-landing states for training only."""
from pathlib import Path
import numpy as np,json,hashlib
import flight
from flight import suite,rl,audit_launch,instrument,torch,pilot,T
from benchmark import checksum
R=Path('../records')
def setup():
    k=57726
    f=np.tile(np.arange(16),32)
    np.random.default_rng(553426).shuffle(f)
    cases=suite(512,k,'hard',f)
    for x in ('paper_eval','wide_time'):
        assert not np.isin(cases[:,0],np.load('../frozen/'+x+'.npy')[:,0]).any()
    name='worktop_bank'
    p=flight.arguments()
    p.set_defaults(tag=name,field='ultra',console='survey',n=len(f),steps=3260,seed=881825,scenario_seed=k,pilot='policy',
                   data='d02bank',desk_zone='observed',summary=True,hz200=False,
                   navigation='../models/mix779/iter2400.pt',skill='../models/paper285/iter0042.pt',
                   place='../models/gentle761/iter0040.pt',balance='../models/steady813/iter0000.pt')
    a=p.parse_args([]);states=[];ticks=[];phases=[]
    class Writer(flight.Operator):
        def after(self,j,trip):
            super().after(j,trip)
            if j>=1710 and j<2840 and j%4==0:
                states.append(trip.state().clone())
                ticks.append(j)
                phases.append(trip.nav.arrival.clone())
    flight.Operator=Writer
    flight.dataset=lambda _:cases.copy()
    def run(e,a):
        pilot(e,a)
        out=R/name
        assert np.array_equal(np.load(out/'cases.npy'),cases)
        arr=torch.stack(states).cpu().numpy();decision=torch.stack(phases).cpu().numpy()
        z=dict(np.load(out/'outcomes.npz'))
        t=np.array(ticks)
        remain=z['arrival'][None,:]-t[:,None]*.02
        valid=(arr[:,:,138]==15)&(decision<0.)&(remain>.012)&(remain<.65)
        valid&=np.isfinite(arr).all(-1)&(arr[:,:,120]>.70)
        valid&=(z['station']&~z['invalid']&~z['contact']&~z['fall'])[None,:]
        print('RECORDS',arr.shape,valid.sum(),valid.any(0).sum(),flush=True)
        assert valid.any(0).sum()>350 and np.array_equal(z['uid'],cases[:,0])
        j,i=np.nonzero(valid)
        file=R/'worktop_sources.npz'
        np.savez(file,frame=t[j],source=i,states=arr[j,i],trial_id=cases[i,0],remaining=remain[j,i],
                 sha=checksum(out/'evidence.npz'))
        print('BANK',len(i),checksum(file),flush=True)
    rl.seed_all(a.seed)
    audit_launch(a,run,cls=instrument(a.field,a.console,a.desk_zone))
if __name__=='__main__':setup()
