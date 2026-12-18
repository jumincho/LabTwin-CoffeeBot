"""Continuous single-reset protocol H1. Offline judge runs on full or compact logs.
No Isaac dependency for re-scoring files. All pose quaternions use xyzw.
"""
from pathlib import Path
import numpy as np,json,hashlib,time
def norm(x):return np.sqrt((x*x).sum(-1))
def first(mask,origin=0):
    return np.where(mask.any(0),mask.argmax(0)+origin,-1)
def compact(z):
    """Minimal traces plus scalar logs used in exactly the same tests as fresh runs."""
    if 'compact_version' in z:
        return {k:z[k] for k in z}
    k=json.loads(str(z['meta']))['lift_frame']
    assert z['body_names'][0]=='pelvis' and int(z['hz'])==50
    d={key:z[key] for key in ('meta','goal','fill','speed','scenarios','invalid','hit','slip','wet','landing','result','fluid','hazard','pilot','panel','actors')}
    d.update(base=z['body'][:,:,0].copy(),cup=z['cups'][:,:,0].copy(),switch=z['status'][k-1],route=z['ctrl'][:,:,:2],
          finger_n=norm(z['finger']),support_z=z['support'][:,:,0,2],wash=z['rinse'][:,:,6],compact_version=1)
    if 'desktop_n' in z:d['desktop_n']=z['desktop_n']
    return d
def outcome(z):
    a=compact(z)
    b,c,r=a['base'],a['cup'],a['route']
    f,w,sw=a['fluid'],a['wash'],a['switch']
    pk=a['hazard'].max(-1)
    hit=a['hit'].max(1)
    n=c.shape[1]
    l=json.loads(str(a['meta']))['lift_frame']
    assert len(c)>l+50 and pk.shape==c.shape[:2]
    assert np.allclose(pk.max(0),hit,equal_nan=True), 'contact log differs from simulator'
    invalid=a['invalid'].copy().astype(bool)
    for key in ('base','cup','fluid','wash','finger_n','support_z','hazard','panel','pilot','route','actors'):
        x=a[key]
        invalid|=~np.isfinite(x).reshape(len(x),n,-1).all((0,2))
    invalid|=~np.isfinite(sw).all(1)
    q=a['panel'][:l]
    press=q>np.array([.006,.006,.006,.006,.028])
    keyframe=first(press)
    order=keyframe[:,[0,4,1,2,3]]
    ordered=(order[:,0]>=0)&(np.diff(order,axis=1)>0).all(1)
    ok=(sw[:,0]==7)&(sw[:,5]==0)&(sw[:,6:10]==1).all(1)&(abs(sw[:,1]-45.)<=.1)&(abs(sw[:,2]-a['fill'])<=.05)&ordered
    spill=f[:,:,6].max(0)
    rinse=w.max(0)
    dry=(spill<=.001)&(rinse<=.001)
    gravity=1-2*(b[:,:,3:5]**2).sum(-1)
    fall=(b[:,:,2]<.49)|(gravity<.72)
    drop=c[l:,:,2]<.620
    hit_any=hit>1.
    released=a['finger_n'][-50:].max(0)<=.02
    load=a['support_z'][-50:].min(0)
    drift=norm(c[-50:,:,:3]-c[-50,:,:3]).max(0)
    goal=a['goal']
    lateral=norm(c[-50:,:,:2]-goal[None,:,:2]).max(0)
    tilt=np.degrees(np.arccos(np.clip(1-2*(c[-50:,:,3:5]**2).sum(-1),-1.,1.))).max(0)
    vertical=abs(c[-50:,:,2]-.781).max(0)
    parked=(load>=.4)&(drift<=.001)&(tilt<=6.)&(vertical<=.003)&released&(r[-1,:,1]>=0)&a['landing']
    placed=parked&(lateral<=.015)
    safe=ok&dry&~hit_any&~fall.any(0)&~drop.any(0)&~invalid
    success=safe&placed
    last=r[-1,:,1]
    timed=(last<0.)|(last>(len(c)-l-50)/50.)
    during=np.arange(len(c))[:,None]>=l
    before=(~during)|((np.arange(len(c))[:,None]-l)*.02<last[None,:]+1.45)|(last[None,:]<0)
    hold=during&before
    # Local physics only. Count how long the hand load is sustained before descent.
    grasp=(a['finger_n']>.05)&hold
    ratio=grasp.sum(0)/hold.sum(0).clip(1)
    i=first((spill[None,:]>.001)&(f[:,:,6]>.001))
    out=dict(uid=a['scenarios'][:,0].astype(np.int64),family=a['scenarios'][:,1].astype(int),
       success=success,invalid=invalid,station=ok,keys=keyframe,filled_ml=sw[:,2],water_ml=sw[:,1],fault=sw[:,5],stage=sw[:,0],
       fill=a['fill'],speed=a['speed'],drop=drop.any(0),fall=fall.any(0),dry=dry,coffee_loss_ml=spill,rinse_loss_ml=rinse,
       contact=hit_any,peak_n=hit,actors_n=a['hit'],safe=safe,released=released,stationary=parked,placed=placed,
       goal=goal,end=c[-1],min_load_n=load,drift_mm=drift*1e3,tilt=tilt,lat_mm=lateral*1e3,z_mm=vertical*1e3,
       lift=l,first_hit=first(pk>1.),first_fall=first(fall),first_drop=first(drop,l),first_spill=i,
       first_rinse_loss=first(w>.001),arrival=last,timed_out=timed,grip=ratio,
       peak_mm=norm(f[:,:,:2]).max(0)*1e3,rim_mm=f[:,:,5].min(0)*1e3,wet_s=a['wet'],slip_mm=a['slip']*1e3,
       no_volume_loss=(spill==0.)&(rinse==0.),walk_m=norm(np.diff(b[l::5,:,:2],axis=0)).sum(0),command=a['result'])
    if 'desktop_n' in a:
        force=a['desktop_n']
        assert force.shape==(len(c)-l,n)
        peak=force.max(0)
        out.update(desktop_peak_n=peak,first_desktop=first(force>1.,l),clear_desktop=peak<=1.,
                   clutter_success=success&(peak<=1.)&np.isfinite(peak))
    return out
def describe(out):
    stats={k:int(out[k].sum()) for k in ('success','invalid','station','fall','drop','dry','contact','safe','released','stationary','placed','timed_out','no_volume_loss')}
    if 'desktop_peak_n' in out:
        stats.update(desktop_touch=int((out['desktop_peak_n']>1.).sum()),clutter_success=int(out['clutter_success'].sum()))
    good=out['success']
    stats.update(total=len(good),any_coffee_loss=int((out['coffee_loss_ml']>.001).sum()),any_rinse_loss=int((out['rinse_loss_ml']>.001).sum()))
    for k in ('lat_mm','grip','arrival','drift_mm','peak_mm','rim_mm','walk_m','tilt'):
        if good.any():stats[k+'_successful_q10_50_90']=np.percentile(out[k][good],[10,50,90]).round(4).tolist()
    fam=out['family']
    stats['by_family']={str(v):[int(good[fam==v].sum()),int((fam==v).sum())] for v in np.unique(fam)}
    return stats
def checksum(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def score(z,dest):
    t=outcome(z)
    stats=describe(t)
    print('H1',json.dumps(stats),flush=True)
    dest=Path(dest)
    np.savez(dest/'outcomes.npz',**t)
    (dest/'report.json').write_text(json.dumps(dict(stats=stats,code_sha256=checksum(__file__),data_sha256=checksum(dest/'outcomes.npz')),indent=2))
    return t
class Recorder:
    """Keep the exact per-tick evidence. Transfer in bounded chunks, without a GPU trajectory stack."""
    def __init__(self):
        self.buffer=[];self.output=None;self.i=0
    def start(self,e,a,meta,header):
        self.meta=meta
        self.q_buffer=[];self.q=None;self.q_cursor=0
        if a.hz200:self.q=np.empty((a.steps*4+1,e.n,7),np.float32)
        self.n=e.n;self.frames=meta['lift_frame']+a.steps
        assert header['body_names'][0]=='pelvis'
    def observe_substep(self,pose):
        self.q_buffer.append(pose)
        if len(self.q_buffer)==512:self.q_flush()
    def q_flush(self):
        import torch
        if not self.q_buffer:return
        x=torch.stack(self.q_buffer).cpu().numpy()
        self.q[self.q_cursor:self.q_cursor+len(x)]=x
        self.q_cursor+=len(x);self.q_buffer.clear()
    def push(self,e,st,trip,d):
        from proof import contact
        from dispenser import keyread
        import torch
        v=d.log();z=e.zeros
        r=torch.stack((trip.nav.i,trip.nav.arrival),1) if trip else torch.stack((z,z-1.),1)
        x=[e.base(),e.cup(),r,trip.fluid if trip else st.fluid,v['hazard'],v['pilot'],keyread(e),v['actors'],
           torch.stack((contact(e).norm(dim=1),e.scene['support'].data.net_forces_w.torch[:,0,2],st.rinse[:,6]),1)]
        if not self.buffer and self.output is None:
            assert [f.shape[1] for f in x]==[7,7,2,8,4,3,5,10,3]
        self.buffer.append(torch.cat(x,1))
        if len(self.buffer)==64:self.flush()
    def flush(self):
        import torch
        if not self.buffer:return
        x=torch.stack(self.buffer).cpu().numpy()
        if self.output is None:self.output=np.empty((self.frames,self.n,x.shape[2]),np.float32)
        self.output[self.i:self.i+len(x)]=x;self.i+=len(x)
        self.buffer.clear()
    def end(self,a,st,fill,speed,d,dest):
        self.flush()
        assert self.i==self.frames
        z=d.info()
        z.update(compact_version=1,meta=json.dumps(self.meta),fill=fill.cpu().numpy(),speed=speed.cpu().numpy(),switch=st.status.cpu().numpy())
        y=self.output
        for k,s,t in (('base',0,7),('cup',7,14),('route',14,16),('fluid',16,24),('hazard',24,28),('pilot',28,31),('panel',31,36),('actors',36,46)):
            z[k]=y[:,:,s:t]
        z.update(finger_n=y[:,:,46],support_z=y[:,:,47],wash=y[:,:,48])
        if self.q is not None:
            self.q_flush()
            assert self.q_cursor==len(self.q)
            lift=self.meta['lift_frame']
            assert np.array_equal(self.q[4::4],z['cup'][lift:],equal_nan=True)
            raw=dest/'measurements.npz'
            np.savez(raw,pose=self.q,fill=z['fill'],uid=z['scenarios'][:,0].astype('int64'),sample_hz=200)
            (dest/'measurements.sha256').write_text(checksum(raw)+'  '+raw.name+'\n')
        f=dest/'evidence.npz'
        np.savez(f,**z)
        (dest/'trajectory.sha256').write_text(checksum(f)+'  '+f.name+'\n')
        return score(z,dest)
def episode(e,a,d,dest):
    from capture import collect_full
    rec=Recorder()
    fill,speed,st=collect_full(e,a,d,recorder=rec)
    return rec.end(a,st,fill,speed,d,dest)
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        folder=Path('../records')/name
        path=folder/'evidence.npz'
        if not path.exists():path=folder.with_suffix('.npz')
        assert checksum(path)==(folder/'trajectory.sha256').read_text().split()[0]
        print('H1 DATA',path,flush=True)
        with np.load(path,allow_pickle=False) as data:score(data,folder)
