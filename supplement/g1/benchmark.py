"""Held-out tests in the reduced-order training environment, not independent G1 runs."""
from learn import *
logs=json.loads((B/'hand_policy.json').read_text())
N=1024
def evaluate(w):
    rng=np.random.default_rng(73091)
    err=rng.normal(size=(N,2))*.018
    dv=rng.normal(size=(N,2))*.071
    eta=rng.normal(size=(N,2))*.00065
    rate=rng.normal(size=(N,2))*.011
    acc=np.zeros((N,2))
    phase=rng.uniform(0,2*math.pi,(N,2))
    freq=rng.uniform(.65,5,(N,1))
    amplitude=rng.uniform(.2,1.05,(N,2))
    peak=np.zeros(N);tracking=[]
    for i in range(300):
        disturbance=amplitude*np.cos(phase+freq*(i*DT))
        cmd=infer(w,err,dv,eta,rate,acc)
        acc+=.40*(cmd-acc)
        dv+=DT*(disturbance-acc)
        err+=DT*dv
        for _ in range(4):
            rate=(rate+.005*K*(-acc*R/G-eta))/(1+.005*.36*math.sqrt(K))
            eta+=.005*rate
            peak=np.maximum(peak,np.linalg.norm(eta,axis=1))
        tracking.append(np.linalg.norm(err,axis=1))
    rms=np.sqrt(np.mean(np.square(tracking[50:]),axis=0))
    return dict(n=N,seed=73091,rms_mean_mm=1000*rms.mean(),max_wave_mean_mm=1000*peak.mean(),
                no_overflow=int((peak<=H-D).sum()),tracking_and_no_overflow=int(((peak<=H-D)&(rms<.02)).sum()))
w=np.array(logs['records'][-1]['weights'])
results=dict(zero=evaluate(np.zeros(5)),early=evaluate(np.array(logs['records'][2]['weights'])),
             without_wave_observations=evaluate(w*np.array([1,1,0,0,1])),trained=evaluate(w))
print(json.dumps(results,indent=2))
(B/'bench.json').write_text(json.dumps(results,indent=2))
