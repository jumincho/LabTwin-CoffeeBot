from pathlib import Path
import numpy as np,hashlib,sys,json
R=Path(__file__).resolve().parents[1]/'records'
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def analyze(tag):
    d=R/tag;f=d/'evidence.npz';r=R/(tag+'_range.npz')
    assert sha(f)==(d/'trajectory.sha256').read_text().split()[0]
    z=dict(np.load(f));v=dict(np.load(r))
    # Independent check from the logged valid rays and panel. Estimate uses 6 complete samples.
    scan=v['scan'];ok=(scan[:,:,8:]>0).sum(axis=-1)>=5
    assert (scan[:,:,1][~ok]==-1).all()
    stable=np.lib.stride_tricks.sliding_window_view(ok,6,axis=0).all(-1)
    assert np.array_equal(stable.any(0),v['scanned'])
    mean=np.lib.stride_tricks.sliding_window_view(scan[:,:,1],6,axis=0).mean(-1)
    g=np.where(stable.any(0),np.take_along_axis(mean,stable.argmax(0)[None,:],0)[0],-1.)
    assert np.max(abs(g-v['estimate']))<.0001 and np.array_equal(g>=20,v['accept'])
    assert np.array_equal(z['panel'][974:1074,:,4],scan[:,:,0])
    assert ((z['panel'][974:1074,:,4]>.03)|~ok).all()
    y=z['status'];k=z['panel'];b=z['base']
    approved=v['accept']
    closed=(k[1090:,:,4]<.004).all(0)
    power=k[:,:,0].max(0)>.006
    raised=y[-1,:,9]>0
    brew=y[-1,:,2]>.1
    water=y[-1,:,1]>=44.9
    dry=(z['rinse'][:,:,6].max(0)<=.001)&(z['fluid'][:,:,6].max(0)<=.001)
    fault=y[-1,:,5]>0
    upright=(b[:,:,2].min(0)>.49)&(np.square(b[:,:,3:5]).sum(-1).max(0)<.14)
    options=(k[:,:,1:4]>.006).any((0,2))
    up=(z['coffee'][-1,:,2]>.849)&(z['coffee'][-1,:,1]<11.)
    done=raised&up&brew&water&upright&~fault&dry&closed
    pause=~approved&~options&~brew&~raised&power&water&closed&upright&v['opened']
    cause=(v['truth']<18.)
    error=abs(g-v['truth'])
    def table(m):
        return {k:int((m&v0).sum())for k,v0 in dict(power=power,water=water,opened=v['opened'],measured=v['scanned'],approved=approved,
             false_go=approved&cause,closed=closed,orders=options,brewed=brew,raised=raised,fault=fault,upright=upright,dry=dry,station=done,
             stopped=pause,success=done|pause).items()}
    amount=sorted(set(v['truth']))
    t={str(int(q)):table(v['truth']==q) for q in amount} if len(amount)<=15 else {}
    z0=dict(source=sha(f),sensor=sha(r),n=len(g),mode=str(v['mode']),total=table(np.ones(len(g),bool)),by_mass=t,
            low=table(cause),rest=table(~cause),deviation=np.percentile(error[v['scanned']],[50,95,100]).tolist() if v['scanned'].any() else None)
    print('TEST',tag,z0['n'],z0['total'],z0['deviation'],flush=True)
    for q,s in t.items():print(q,s['approved'],s['station'],s['stopped'])
    (d/'stock_test.json').write_text(json.dumps(z0,indent=2))
if __name__=='__main__':
    for a in sys.argv[1:]:analyze(a)
