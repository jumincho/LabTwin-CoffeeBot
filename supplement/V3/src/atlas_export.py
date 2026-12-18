"""Pack paired reads of raw, unmodified trajectories. Whole-trial metrics are rechecked before packaging."""
from pathlib import Path
import argparse,sys,base64,json,gzip,hashlib,os
import numpy as np
from benchmark import compact,outcome,checksum
BASE=Path(__file__).resolve().parents[1]
root=BASE/'records'
OUT=BASE/'analysis_view'
def atomic(path,b):
    path.parent.mkdir(exist_ok=True,parents=True)
    p=path.with_suffix(path.suffix+'.part');p.write_bytes(b);p.replace(path)
def text(x):
    return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def sanitize(f):
    if isinstance(f,np.ndarray):f=f.tolist()
    if isinstance(f,float):
        if not np.isfinite(f):return None
        return round(f,6)
    if isinstance(f,list):return [sanitize(x) for x in f]
    if isinstance(f,dict):return {k:sanitize(v) for k,v in f.items()}
    return f
def write_array(folder,tag,x):
    # Shape N x channels x 652. Delta-coded signed millimetres, mrad, etc.
    assert x.shape[2]==652 and x.dtype==np.int16
    assert tag.replace('_','').isalnum()
    y=x.copy()
    y[:,:,1:]-=x[:,:,:-1]
    b=np.ascontiguousarray(y,dtype='<i2').tobytes()
    packed=gzip.compress(b,compresslevel=4,mtime=0)
    raw=b'window.chunks("'+tag.encode()+b'","'+base64.b64encode(packed)+b'");'
    p=folder/(tag+'.js')
    h=hashlib.sha256(b).hexdigest()
    if p.exists():
        if hashlib.sha256(p.read_bytes()).digest()!=hashlib.sha256(raw).digest():raise ValueError(f'data changed: {tag}')
    else:atomic(p,raw)
    return dict(key=tag,shape=x.shape,sha=h,bytes=len(raw))
def encode(src,log,scores,frames):
    def snap(x,unit=1000):
        v=x[frames]*unit
        if not np.isfinite(v).all():
            assert not ((~np.isfinite(v)).any(0)&~scores['invalid']).any()
        return np.nan_to_num(v,nan=-32768,neginf=-32768,posinf=-32768).round().clip(-32768,32767).astype(np.int16).T
    if src=='actors':
        return np.stack([snap(log['actors'][:,:,i]) for i in [0,1,2,3,4,5,6,9]],1)
    x=log['base'];y=log['cup'];v=log['fluid'];u=log['pilot']
    norm=lambda a:np.linalg.norm(a,axis=-1)
    # Force is peak over bins of 5 simulation steps. Drop the trailing partial bin only if there is one.
    pk=log['hazard'][frames[0]:].max(2).reshape(len(frames),5,-1).max(1)
    pk=np.nan_to_num(np.ceil(pk.T*10),nan=-32768).clip(-32768,32767).astype(np.int16)
    theta=np.arctan2(2*(x[:,:,6]*x[:,:,5]+x[:,:,3]*x[:,:,4]),1.-2*(x[:,:,4]**2+x[:,:,5]**2))
    speed=norm(np.diff(x[:,:,:2],axis=0,prepend=x[:1,:,:2]))*50.
    return np.stack([snap(x[:,:,0]),snap(x[:,:,1]),snap(theta),snap(x[:,:,2]),snap(y[:,:,0]),snap(y[:,:,1]),snap(y[:,:,2]),
        snap(norm(v[:,:,:2]),100000),snap(v[:,:,5],100000),snap(v[:,:,6],100),snap(v[:,:,7],1000),
        snap(u[:,:,0]),snap(u[:,:,1]),snap(u[:,:,2]),snap(speed),pk],1)
def packet(split,name,folder,prefix):
    source=folder/'evidence.npz'
    if not source.exists():source=folder.with_suffix('.npz')
    h=checksum(source)
    assert h==(folder/'trajectory.sha256').read_text().split()[0]
    with np.load(source,allow_pickle=False) as data:
        z=compact(data)
        params=json.loads(str(z['meta']))['params']
        fresh=outcome(z)
    with np.load(folder/'outcomes.npz',allow_pickle=False) as old:
        for k,x in fresh.items():assert np.array_equal(old[k],x,equal_nan=True),(name,k)
    m=fresh
    n=len(m['uid']);l=int(m['lift']);frames=np.arange(l,len(z['base']),5)
    assert l==2777 and len(frames)==652 and len(z['base'])==6037
    # Check same state, scenario and destination for all records of a pair, including noise seed.
    common=hashlib.sha256()
    for v in (z['scenarios'],z['base'][0],z['cup'][0],z['goal'],z['speed'],z['fill']):
        common.update(np.ascontiguousarray(v).tobytes())
    common.update(str((params['seed'],params.get('scenario_seed'),params['desk_zone'],params['console'])).encode())
    actors=encode('actors',z,m,frames)
    shared=write_array(OUT/'data',prefix+'_actors',actors)
    state=write_array(OUT/'data',prefix+'_'+name,encode('robot',z,m,frames))
    idx=m['family']
    private_keys='uid family fill speed goal'.split()
    numeric_keys='success invalid station keys filled_ml water_ml fault stage drop fall dry coffee_loss_ml rinse_loss_ml contact peak_n actors_n safe released stationary placed end min_load_n drift_mm tilt lat_mm z_mm first_hit first_fall first_drop first_spill first_rinse_loss arrival timed_out grip peak_mm rim_mm wet_s slip_mm no_volume_loss walk_m'.split()
    a={k:sanitize(m[k]) for k in private_keys}
    a.update(wet=z['scenarios'][:,4].astype(int).tolist(),damp=z['scenarios'][:,5].astype(int).tolist(),scenario=sanitize(z['scenarios']),actors=shared,initial=common.hexdigest())
    first=[]
    for k in numeric_keys:
        assert m[k].shape[0]==n
    o={k:sanitize(m[k]) for k in numeric_keys};o.update(state=state,hash=h,name=folder.name,outcome=checksum(folder/'outcomes.npz'))
    print('VERIFIED',folder.name,int(np.sum(m['success'])),n,state['bytes'],shared['bytes'],flush=True)
    return a,o
def files(split,mode):
    if split=='valid':
        assert mode in ['dev263','dev492']
        return [root/('dev_'+mode)]
    if split=='demo':return [root/('survey_demo_'+mode)]
    n=1280 if split=='test' else 768
    return [root/f'survey_{split}_{mode}_{j:04d}' for j in range(0,n,512)]
def pack(split,modes):
    blocks=[]
    for mode in modes:
        for j,path in enumerate(files(split,mode)):
            prefix=split+'_'+str(j)
            comm,info=packet(split,mode,path,prefix)
            if len(blocks)==j:blocks.append(dict(common=comm,data={}))
            if blocks[j]['common']!=comm:
                print('DIFFERENT',[(k,str(comm[k])[:103]) for k in comm if blocks[j]['common'][k]!=comm[k]])
                raise ValueError('Unmatched initial state, environment or actor tracks')
            blocks[j]['data'][mode]=info
    k=OUT/'data'/(split+'.js')
    value=dict(modes=modes,blocks=blocks,name=split)
    atomic(k,('window.atlas["'+split+'"]='+text(value)+';').encode('utf-8'))
    return k
def overview():
    raw=json.loads((BASE/'web'/'export'/'meta.json').read_text())
    scene={k:raw[k] for k in ['stage','seat','route']}
    scene.update(splits=[q for q in ['test','ood','demo','valid'] if (OUT/'data'/(q+'.js')).exists()])
    atomic(OUT/'data'/'map.js',('window.labmap='+text(scene)+';window.atlas={};').encode('utf-8'))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('split',choices=['test','ood','demo','valid'])
    a.add_argument('modes',nargs='+')
    args=a.parse_args()
    pack(args.split,args.modes)
    overview()
