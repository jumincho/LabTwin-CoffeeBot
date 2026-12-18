"""Recorded hand pose -> upright handle constraint and reduced cup slosh.
The holder is virtual. Fluid inertia does not feed back into the arm."""
import numpy as np,math,json,sys
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
BASE=Path(__file__).resolve().parent
def process(name):
    d=np.load(BASE/(name+'.npz'))
    poses=d['poses'].astype(float);names=d['names'].tolist()
    stages,fill=d['drinks'][:,:2].T
    palm=poses[:,names.index('right_palm_link')]
    hand=d['drinks'][:,2:5]
    catch=np.nonzero(stages==5)[0][0]
    close=catch+15
    yaw=R.from_quat(palm[:,3:]).apply([1.,0,0])
    yaw=np.unwrap(np.arctan2(yaw[:,1],yaw[:,0]))
    mix=np.clip((np.arange(len(yaw))-catch-8)/12.,0.,1.)
    mix=mix*mix*(3.-2*mix)
    yaw=np.pi/2+mix*(yaw-yaw[catch])
    if name.endswith('_ik'):
        yaw=gaussian_filter1d(yaw,6.)
    # cup centre is 70 mm forward from the handle, held vertically
    cup=hand+np.column_stack([.07*np.cos(yaw),.07*np.sin(yaw),0*yaw])
    cup=(1-mix[:,None])*np.array([5.001,11.055,.833])+mix[:,None]*cup
    # Stabilized fill estimates use a short sensor filter at 50 Hz.
    xy=gaussian_filter1d(cup[:,:2],1.5,axis=0)
    acc=np.gradient(np.gradient(xy,.02,axis=0),.02,axis=0)
    r=.031;depth=.059;dose=.052;area=np.pi*r*r
    h=0.;loss=0.;eta=np.zeros(2);v=np.zeros(2);wave=[]
    for i,f in enumerate(fill):
        h=max(0.,f*dose-loss/area)
        if h>1e-6:
            w=(9.81*1.841/r*np.tanh(1.841*h/r))**.5
            for _ in range(4):
                v=(v+.005*w*w*(-acc[i]*r/9.81-eta))/(1+.005*.36*w)
                eta=eta+.005*v
                overflow=max(h+np.linalg.norm(eta)-depth,0.)
                loss+=min(h*area,.55*.038*np.sqrt(19.62)*overflow**1.5*.005)
                h=max(0.,f*dose-loss/area)
        wave.append([h,*eta,loss*1e6])
    wave=np.array(wave)
    enter=lambda k:float(np.flatnonzero(stages==k)[0]/50) if (stages==k).any() else None
    arrived=enter(7)
    summary=dict(source=name,power_s=enter(0),double_s=enter(1),strength_s=enter(2),brew_s=enter(3),filled_s=enter(4),grasp_s=enter(5),
                 travel_s=enter(6),arrived_s=arrived,frames=len(poses),peak_button_mm=(d['switch'].max(0)*1e3).tolist(),
                 grasp_distance_mm=float(np.linalg.norm(d["extras"][catch,2:5]-[5.001,10.985,.833])*1e3),
                 fill_ml=area*dose*1e6,lost_ml=float(loss*1e6),remaining_ml=float(wave[-1,0]*area*1e6),
                 peak_surface_mm=float(np.linalg.norm(wave[:,1:3],axis=1).max()*1e3),
                 goal_error_m=float(np.linalg.norm(poses[-1,0,:2]-[3.09,1.24])),
                 min_pelvis_height_m=float(poses[:,0,2].min()))
    print(json.dumps(summary))
    np.savez_compressed(BASE/(name+'_drink.npz'),cup=cup,yaw=yaw,wave=wave)
    (BASE/(name+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    for n in sys.argv[1:]:process(n)
