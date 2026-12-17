import numpy as np, json
from pathlib import Path
from scipy.spatial.transform import Rotation
B=Path(__file__).resolve().parent
def measures(tag):
    d=dict(np.load(B/(tag+'.npz')))
    q=d['poses'];H=q[:,0,:3]
    data=json.loads((B/(tag+'.json')).read_text()) if (B/(tag+'.json')).exists() else {}
    out={k:v for k,v in data.items() if k in ['success','path_m','actor_calls','filled_ml','peak_mm','margin_mm','independent_s','drift_mm','last_sec_hand_distance_mm','max_free_tilt_deg','servo_max_error_mm']}
    out['lost_ml']=float(d['wave'][-1,-1])
    out['release_clip_s']=None if not data else float(data['release_s']-d['step'][0]*.02)
    out['min_pelvis_m']=float(H[:,2].min())
    b=d.get('traffic',[])
    if len(b):
        assert len(q)==len(b)
        h=q[:,list(d['names']).index('right_four_link')]
        pad=h[:,:3]+Rotation.from_quat(h[:,3:]).apply([.043,0.,0.])
        out['min_finger_to_pedestrian_axis_m']=float(np.linalg.norm(pad[:,:2]-b[:,:2],axis=1).min())
        out['min_pelvis_to_seat_center_m']=float(np.linalg.norm(H[:,:2]-b[:,2:4],axis=1).min())
        out['events']={}
        for j,name in enumerate(['crossing','seat','door'],1):
            ids=np.flatnonzero(b[:,4]==j)
            if len(ids):
                out['events'][name]=dict(first=float(ids[0]/50),last=float(ids[-1]/50),zero_command_s=float((b[ids,5]==0.).sum()/50))
        if tag in ('rush','rapid','slip'):
            f=q[:,[20,21],:3]
            mask=(f[:,:,0]>.95)&(f[:,:,0]<1.44)&(f[:,:,1]>4.20)&(f[:,:,1]<5.)&(f[:,:,2]<.065)
            out['wet_low_ankle_samples']=int(mask.sum())
            out['foot_low_min_x_m']=float(f[(f[:,:,1]>4.2)&(f[:,:,1]<5.),0].min())
    return out
report={t:measures(t) for t in ['run','ablated','social','blind','careful','rush','slip']+(['rapid'] if (B/'rapid.json').exists() else [])}
(B/'experiments.json').write_text(json.dumps(report,indent=2))
for name,v in report.items():print(name,v.get('success'),v.get('lost_ml'),v.get('min_finger_to_pedestrian_axis_m'),v.get('events'))
