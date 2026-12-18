"""Verify raw 50 Hz records. Recompute fluid loss from measured poses and replay every actor decision."""
from carry import *
import sys,hashlib
def check(tag):
    d=dict(np.load(B/(tag+'.npz')))
    ix=int(2114-d['step'][0]);full=ix==2114
    assert np.all(np.diff(d['step'])==1)
    assert (d['stage']==5).any(), 'never released'
    j=np.where(d['stage']==5)[0][0]-1
    assert j>ix and (len(d['stage'])-1-j)>=100
    s=slice(ix,j+1);n=d['names'].tolist()
    palms=d['poses'][s,n.index('right_palm_link')]
    hand=palms[:,:3]+Rot.from_quat(palms[:,3:]).apply(GRIP)
    expected=hand+np.c_[.07*np.cos(d['yaw'][s]),.07*np.sin(d['yaw'][s]),np.zeros(len(hand))]
    cup=d['cup'];assert np.max(abs(expected-cup[s]))<1.e-7
    # Independent policy check. The only variables used are from the current or preceding frame.
    coeff=policy()
    if tag=='ablated':coeff[2:4]=0
    assert np.allclose(d['weights'],coeff)
    f=Wave(np.array([5.001,11.055]));z=np.zeros(2);maxerr=0
    for k in range(ix,len(cup)):
        if k<=j:
            obs=d['sense'][k]
            assert np.allclose(obs[:,2:],np.stack([f.eta/.004,f.rate/.08,z/2.],axis=1))
            z=.6*z+.4*3.6*np.tanh(obs@coeff)
            assert np.allclose(z,d['act'][k],atol=1e-10)
            maxerr=max(maxerr,np.linalg.norm(f.xy+DT*(f.v+DT*z)-cup[k,:2]))
        assert np.allclose(f.step(cup[k,:2]),d['wave'][k],atol=1e-9)
    assert np.allclose(d['free'][j:,:3],cup[j:])
    clearance=(np.linalg.norm(d['hand'][-50:]-cup[-50:],axis=1)).min()
    tilt=np.rad2deg(np.arccos(np.clip(Rot.from_quat(d['free'][j:,3:]).as_matrix()[:,2,2],-1,1)))
    stop=np.linalg.norm(cup[-50:]-cup[-1],axis=1).max()
    drift=np.linalg.norm(cup[j:,:2]-cup[j,:2],axis=1).max()
    rest=abs(cup[-1,2]-.032-.740)
    goal=np.linalg.norm(cup[-1,:2]-[2.914,.679])
    low=d['poses'][:,0,2].min()
    pressed=[];ready=True
    for i,row in enumerate(d['switch']):
        if row.max()<.002:ready=True
        if row.max()>.006 and ready:pressed.append([int(row.argmax()),i/50]);ready=False
    if full:assert [k for k,t in pressed]==[0,1,2,3]
    assert clearance>.105 and low>.43 and goal<.025 and rest<.0015 and stop<.001 and tilt.max()<4.,(clearance,low,goal,rest,stop,tilt.max())
    metrics=dict(tag=tag,full_recipe=full,sha256=hashlib.sha256((B/(tag+'.npz')).read_bytes()).hexdigest(),
        samples=len(cup),button_times=pressed,actor_calls=int(j-ix+1),
        path_m=float(np.linalg.norm(np.diff(d['poses'][ix:j,0,:2],axis=0),axis=1).sum()),
        filled_ml=D*math.pi*R*R*1.e6,spill_ml=f.loss*1e6,peak_mm=f.peak*1000,margin_mm=(H-D-f.peak)*1000,
        time_place_s=float(d['step'][np.flatnonzero(d['stage']==4)[0]]/50),release_s=float(d['step'][j]/50),
        independent_s=float((len(cup)-j-1)/50),final_cup_m=cup[-1].tolist(),desk_error_mm=goal*1000,drift_mm=drift*1000,
        rest_height_error_mm=rest*1000,last_sec_motion_mm=stop*1000,last_sec_hand_distance_mm=clearance*1000,
        max_free_tilt_deg=tilt.max(),min_pelvis_m=low,servo_max_error_mm=maxerr*1000,
        success=bool(f.loss==0 and drift<.002 and f.peak<H-D and maxerr<.00015))
    print(json.dumps(metrics,indent=2))
    (B/(tag+'.json')).write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':
    for t in sys.argv[1:]:check(t)
