"""Cross-model checks for the same motions. The panel never changes the primary endpoint."""
from pathlib import Path
import argparse,numpy as np,json,hashlib
root=Path(__file__).resolve().parents[1]/'records'
def region(x):
    a=np.asarray(x)
    if not a.size:return None
    return dict(n=int(len(a)),mean=float(np.mean(a)),min=float(np.min(a)),median=float(np.median(a)),max=float(np.max(a)))
def ctl(q):
    t=q['time']
    m=t>2.35
    static=np.median(q['highest'][m],axis=0)
    freq=[]
    for i in [5,7]:
        x=q['com'][t>.318,i,0]
        z=np.fft.rfftfreq(4096,.005);y=np.abs(np.fft.rfft(x-x.mean(),4096));peak=z[1+np.argmax(y[1:])]
        theory=np.sqrt(9.81*1.84118/.0235*np.tanh(1.84118*float(q['fill'][i])*1e3/(np.pi*23.5**3)))/(2*np.pi)
        freq.append(dict(ml=int(q['fill'][i]),hz=float(peak),ideal_hz=float(theory),percent=100.*float(peak/theory-1)))
    return dict(heights_mm=static[:2].tolist(),nominal_mm=(q['fill'][:2]*1e3/(np.pi*23.5**2)).tolist(),losses=q['overflow'][-1].tolist(),
            mode=freq,labels=['60ml static','82ml static','21 deg','78 deg','145 deg','60ml small pulse','72ml large pulse','72ml small pulse'])
def enrich(evaluation,stats,source):
    if 'first_spill' in stats:return stats
    assert evaluation.startswith('panel_')
    ev=root/evaluation
    info=json.loads((ev/'provenance.json').read_text())
    with (root/source).open('rb') as fp:assert info['output']==hashlib.file_digest(fp,'sha256').hexdigest()
    mapping={};frames=[]
    keys=('first_spill','first_drop','first_fall','first_hit','placed','station','dry','family','success','fill','contact','invalid','coffee_loss_ml')
    for folder,digest in info['inputs'].items():
        f=root/folder
        assert digest==(f/'measurements.sha256').read_text().split()[0]
        raw=dict(np.load(f/'outcomes.npz'))
        frames.append(int(raw['lift']))
        for j,x in enumerate(raw['uid']):
            i=int(x)
            assert i not in mapping
            mapping[i]=tuple(raw[k][j] for k in keys)
    assert len(set(frames))==1
    rec=[mapping[int(v)] for v in stats['uid']]
    for j,k in enumerate(keys):
        val=np.array([r[j] for r in rec])
        if k in stats:assert np.array_equal(val,stats[k],equal_nan=True)
        stats[k]=val
    stats['lift']=frames[0]
    return stats
def check(prefix,evaluation,source,label=None):
    label=label or prefix+'_comparison'
    assert label.isidentifier()
    if (root/(label+'.json')).exists() or (root/(label+'.npz')).exists():raise FileExistsError(label)
    d=dict(np.load(root/source))
    stats=dict(np.load(root/evaluation/'outcomes.npz'))
    assert (stats['uid']==d['uid']).all()
    stats=enrich(evaluation,stats,source)
    assert stats['station'].all() and np.allclose(stats['fill'],d['fill'],atol=.05)
    assert np.isfinite(d['pose']).all() and np.isfinite(stats['coffee_loss_ml']).all()
    n=len(stats['uid']);left=stats['coffee_loss_ml'];ok=stats['success'].astype(bool)
    report={};outputs={}
    for res in ['coarse','standard','fine']:
        folder=root/(prefix+'_'+res)
        ctlfile=folder/'controls.npz'
        checks=ctl(np.load(ctlfile))
        filled=np.zeros(n,dtype=int)
        losses=np.zeros(n);times=np.zeros(n);touch=np.zeros(n);counts=np.zeros(n);dur=0.
        stops=np.full(n,len(d['pose'])-1,dtype='i8')
        for k in ('first_hit','first_drop','first_fall'):
            at=stats[k]
            ok_at=at>=0
            stops[ok_at]=np.minimum(stops[ok_at],np.maximum(0,(at[ok_at]-stats['lift']+1)*4-4))
        prefix_loss=np.zeros(n)
        for file in sorted(folder.glob('trial*.npz')):
            if file.name.endswith('markers.npz'):continue
            idx=np.load(file.with_suffix('.index.npy'))
            items=dict(np.load(file))
            assert np.array_equal(items['fill'],d['fill'][idx])
            assert str(items['source'])==hashlib.sha256(d['pose'][:,idx].tobytes()).hexdigest()
            assert not items['invalid'].any() and not items['truncation'].any()
            assert abs(items['time'][-1]-(len(d['pose'])-1)/200.)<1e-8
            filled[idx]+=1
            losses[idx]=items['overflow'][-1]
            clock=items['time'];assert (np.abs(np.diff(clock)-.005)<1.e-8).all()
            cut=np.searchsorted(clock,stops[idx]/200.-1.e-8)
            assert np.max(abs(clock[cut]-stops[idx]/200.))<1.e-7
            prefix_loss[idx]=items['overflow'][cut,np.arange(len(idx))]
            assert (losses[idx]>=prefix_loss[idx]).all()
            times[idx]=np.where(losses[idx]>0.,items['time'][(items['overflow']>0.).argmax(0)],np.nan)
            counts[idx]=items['count']
            touch[idx]=items['raw'][:,:,7].max(0)
            dur+=float(items['duration_s'])
        assert (filled==1).all()
        measure=left>.001;other=losses>0.
        freq=np.bincount(measure*2+other,minlength=4).reshape(2,2)
        diff=np.flatnonzero(measure!=other)
        onset=(stats['first_spill']-stats['lift']+1)*.02
        item=dict(inputs=len(stats['uid']),checks=checks,seconds=dur,markers=region(counts),
                  agreement=float(np.mean(measure==other)),matrix_analytical_by_particle=freq.tolist(),
                  in_success=int(other[ok].sum()),n_success=int(ok.sum()),any_particle_loss=int(other.sum()),
                  unpaired=diff.tolist(),analytical_error_ml=region(np.abs(left-losses)),loss_ml=region(losses),
                  first_time_difference_s=region((times-onset)[measure&other]),nondry_tolerance_ml=region(d['fill']/counts))
        outputs[res+'_pre']=prefix_loss
        item.update(pre_event_ml=region(prefix_loss),pre_event_n=int((prefix_loss>0.).sum()),
                    zero_joint=int((ok&~other).sum()),h1_loss_ml=region(losses[ok]),
                    h1_tolerances={str(x):int((ok&(losses<=x)).sum()) for x in (.01,.1,.25,.5,1.)})
        report[res]=item
        outputs[res+'_loss']=losses;outputs[res+'_time']=times;outputs[res+'_lip']=touch
        print('CROSS_CHECK',res,freq.ravel().tolist(),diff.tolist(),'control',item['checks']['mode'][0],flush=True)
    for a,b in [('coarse','standard'),('standard','fine')]:
        report[a+'_vs_'+b]=region(abs(outputs[a+'_loss']-outputs[b+'_loss']))
    np.savez(root/(label+'.npz'),**outputs,reference=left,ok=ok,uid=stats['uid'],fill=stats['fill'],stops=stops,family=stats['family'])
    (root/(label+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prefix',default='liquid240');p.add_argument('--evaluation',default='pilot240');p.add_argument('--source',default='pilot240_cups.npz')
    p.add_argument('--label')
    a=p.parse_args();check(a.prefix,a.evaluation,a.source,a.label)
