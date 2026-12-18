"""MuJoCo gravity audit using AABBs for approximate support screening. Static background, one free item at a time."""
import json, numpy as np,mujoco,sys
from pathlib import Path
def spec(row):
    c=np.array(row['min'])/2+np.array(row['max'])/2
    h=np.array(row['max'])-c
    assert np.all(h>0) and np.isfinite(c).all()
    return row['name'],c,h
def text(v):return ' '.join('%.8f'%x for x in v)
def check(objects,chosen):
    result=[]
    for j,(name,c,h) in enumerate(objects):
        if not chosen(name):continue
        geom=['<geom type="plane" size="20 20 0.1" />']
        near=[]
        for k,(label,u,s) in enumerate(objects):
            if k==j:continue
            ov=h+s-np.abs(c-u)
            if np.all(ov>.003):
                near.append([label,float(np.min(ov))])
            if np.any(ov[:2]<-.5):continue
            geom.append(f'<geom type="box" pos="{text(u)}" size="{text(s)}"/>')
        item=f'<body pos="{text(c)}"><freejoint/><geom type="box" size="{text(h)}" density="400"/></body>'
        xml='<mujoco><option timestep=".002" gravity="0 0 -9.81"/><worldbody>'+''.join(geom)+item+'</worldbody></mujoco>'
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
        mujoco.mj_step(m,d,nstep=5000)
        assert abs(d.time-10)<.001 and np.isfinite(d.qpos).all()
        change=float(np.linalg.norm(d.qpos[:3]-c))
        result.append(dict(name=name,drift_m=change,stable=change<.05,starting_box_intersections=near))
    return result
if __name__=='__main__':
    if len(sys.argv)==1:
        raw=json.load(open('../studio/scan_layout.json'))['colliders']
        items=[]
        for i in raw:
            if i['path'].endswith('Floor'):continue
            c=np.array(i['center']);h=np.array(i['size'])/2
            items.append(spec(dict(name=i['path'].split('/')[-1],min=c-h,max=c+h)))
        selected=lambda name:'Wall' not in name and name not in ['Column','Television','Monitors']
        file='scan_gravity.json'
    else:
        items=[spec(row) for row in json.load(open(sys.argv[1]))]
        selected=lambda name:True
        file='blender_gravity.json'
    scores=check(items,selected)
    print(len(scores),sum(x['stable'] for x in scores),sum(bool(x['starting_box_intersections']) for x in scores))
    print([(x['name'],round(x['drift_m'],4)) for x in scores if not x['stable']])
    json.dump(scores,open(file,'w'),indent=2,ensure_ascii=False)
