"""Independent replay acceptance test, including missed-button and cup-swap counterexamples."""
from pathlib import Path
import numpy as np,json
from recipe import sequence,KEYS
base=Path(__file__).resolve().parent
a=dict(np.load(base/'recipe.npz'))
def check(button,objects,water):
    events=[];released=True;targets=[]
    for i,b in enumerate(button):
        if b.max()<.002:released=True
        if released and b.max()>.006:
            events.append((int(b.argmax()),i))
            released=False
    assert [k for k,i in events]==[0,1,2,3]
    power,double,strong,coffee=[i for k,i in events]
    for t,p,k,j in sequence:
        if k not in ['pick','place','open','close']:continue
        i=round(50*t)
        gap=np.linalg.norm(a['extras'][i,2:5]-p)
        assert gap<.031
        if j!=-1:
            assert np.linalg.norm(objects[i,j]-p)<.031
        targets.append([t,k,j,round(float(gap*1000),3)])
    tray=np.array([5.001,10.985,.833])
    assert np.linalg.norm(objects[power,1]-tray)<.01
    assert water.max()==1 and np.flatnonzero(water>0)[0]>power and water[1180]>=1
    assert np.max(np.linalg.norm(objects[(water>0)&(water<1),1]-tray,axis=1))<.01
    assert np.linalg.norm(objects[double,1]-tray)>.10
    assert np.max(np.linalg.norm(objects[double:coffee+150,2]-tray,axis=1))<.01
    assert not a['drinks'][:coffee,1].any() and a['drinks'][coffee+150,1]==1
    assert (a['drinks'][-1,0]==7 and np.linalg.norm(a['poses'][-1,0,:2]-[3.09,1.24])<.15)
    return dict(keys=[[KEYS[k][0],i/50] for k,i in events],checks=targets,
                rinse_s=[float(np.flatnonzero(water>0)[0]/50),float(np.flatnonzero(water==1)[0]/50)],
                travel_m=float(np.linalg.norm(np.diff(a['poses'][2280:,0,:2],axis=0),axis=1).sum()))
s=a['switch'];c=a['objects'];w=a['extras'][:,0]
out=check(s,c,w)
def reject(s,c,w):
    try:check(s,c,w)
    except AssertionError:return
    raise RuntimeError('Negative control was accepted')
for k in range(4):
    wrong=s.copy();wrong[:,k]=0;reject(wrong,c,w)
reject(s[:,[0,2,1,3]],c,w)
reject(s,c,w*0)
reject(s,c[:,[0,2,1]],w)
out['negative_controls_rejected']=7
print(out)
(base/'audit.json').write_text(json.dumps(out,indent=2))
