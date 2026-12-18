"""Proxy support check with compound shapes and paired initial penetration diagnostics."""
from pathlib import Path
import numpy as np,json,mujoco,sys
def geom(pos,half,r=0):
    return np.asarray(pos),np.maximum(.001,np.asarray(half)),float(r)
def from_usd():
    from pxr import Usd
    s=Usd.Stage.Open('hq/LabField.usdc')
    groups={}
    for p in s.GetPrimAtPath('/Bench/Collision').GetChildren():
        j=int(p.GetName()[3:])
        if j==0:continue
        ts=lambda k:p.GetAttribute('xformOp:'+k).Get()
        g=geom(ts('translate'),np.array(ts('scale'))/2,ts('rotateZ') or 0.)
        name='coffee_machine' if j in (43,44,45) else p.GetName()
        groups.setdefault(name,[]).append(g)
    return groups,{'box'+str(i) for i in range(1,7)}
def from_mesh(src):
    rows=json.load(open(src))
    groups={}
    for r in rows:
        a=[]
        for part in r.get('parts') or [r]:
            lo=np.array(part['min']);hi=np.array(part['max'])
            if (hi-lo).min()<.0001:continue
            a.append(geom(.5*(lo+hi),.5*(hi-lo)))
        if a:
            assert r['name'] not in groups
            groups[r['name']]=a
    return groups,set(json.load(open('static.json'))) if Path('static.json').exists() else set()
def fmt(a):return ' '.join(f'{x:.8g}' for x in a)
def box(g,offset=0):
    c,h,deg=g
    return f'<geom type="box" pos="{fmt(c-offset)}" size="{fmt(h)}" euler="0 0 {deg:.6f}" density="400"/>'
def audit(groups,static):
    rows=[]
    for name,target in groups.items():
        if name in static:continue
        pts=np.array([p for p,h,d in target]);w=np.array([np.prod(h) for p,h,d in target])
        c=np.average(pts,axis=0,weights=w)
        envelope=max(np.linalg.norm((p-c)[:2])+np.linalg.norm(h[:2]) for p,h,d in target)
        elements=['<geom type="plane" size="25 25 0.1"/>'];labels=['floor']
        for key,shapes in groups.items():
            if key==name:continue
            for g in shapes:
                if np.linalg.norm((g[0]-c)[:2])>envelope+np.linalg.norm(g[1][:2])+.35:continue
                elements.append(box(g));labels.append(key)
        fixed=''.join(elements);moving=''.join(box(g,c) for g in target)
        xml=f'<mujoco><option timestep="0.002" gravity="0 0 -9.81"/><worldbody>{fixed}<body pos="{fmt(c)}"><freejoint/>{moving}</body></worldbody></mujoco>'
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
        mujoco.mj_forward(m,d)
        overlap={}
        for contact in d.contact:
            k=min(contact.geom)
            if k<len(labels) and contact.dist<-.003:
                lab=labels[k];overlap[lab]=max(overlap.get(lab,0),-float(contact.dist))
        peak=0.
        for _ in range(20):
            mujoco.mj_step(m,d,nstep=250)
            peak=max(peak,float(np.linalg.norm(d.qpos[:3]-c)))
        assert np.isfinite(d.qpos).all() and abs(d.time-10)<.001
        move=float(np.linalg.norm(d.qpos[:3]-c))
        rows.append(dict(name=name,parts=len(target),start=c.tolist(),delta=(d.qpos[:3]-c).tolist(),drift_m=move,
            max_sampled_drift_m=peak,stable=move<.05,overlap_m=overlap))
        print(name,len(target),round(move,3),len(overlap),flush=True)
    return rows
if __name__=='__main__':
    kind='blend' if len(sys.argv)>1 else 'usd'
    g,static=from_mesh(sys.argv[1]) if kind=='blend' else from_usd()
    rows=audit(g,static)
    print('RESULT',len(rows),sum(int(x['stable']) for x in rows),sum(bool(x['overlap_m']) for x in rows))
    Path(kind+'_support.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
