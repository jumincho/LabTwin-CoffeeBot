"""A separate paired test of summation order and the absorbing surface.
NEVER used for H1 or the main PBF panel. Raw channels 6/7 of THIS experiment
count the cumulative number removed radially / directly above the mouth.
"""
from pathlib import Path
import sys,json,os,hashlib,time,numpy as np,subprocess,shutil,ctypes as ct,functools
import particlecheck as pc
from slow_pour import setting
B=Path(__file__).resolve().parents[1]
R=B/'records'
def sha(p):
    with p.open('rb') as q:return hashlib.file_digest(q,'sha256').hexdigest()
def patched(scale):
    original=B/'src'/'particles.cu'
    assert sha(original)=='8884ffbbd1260e5cf0c47404e5c8b7c2fa7df34529dded7548205aa6e090e89a'
    src=original.read_text()
    # Sorting the per-cell linked lists does not change membership or acceptance.
    order="""
__global__ void sort_cells(int* heads,int *next,int n) {
    int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=n)return;
    int j=heads[cell],first=-1;
    if(j<0)return;
    while(j!=-1){
        int save=next[j];
        if(first==-1||j<first){ next[j]=first;first=j; }
        else {
            int p=first;
            while(next[p]!=-1 && next[p]<j)p=next[p];
            next[j]=next[p];next[p]=j;
        }
        j=save;
    }
    heads[cell]=first;
}
"""
    def replace(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    replace('__global__ void predict(',order+'\n__global__ void predict(int *counts,')
    replace('if(outside(xy,m)){P[i].w=0.f;return;}','''if(outside(xy,m)){
            bool radial=(xy.z>m.top-.02f && xy.x*xy.x+xy.y*xy.y>m.radius*m.radius);
            atomicAdd(counts+b*2+(radial?0:1),1);P[i].w=0.f;return;
        }''')
    replace('(p.z>m.top+m.radius)',f'(p.z>m.top+{scale}.f*m.radius)')
    replace('__global__ void audit(', '__global__ void audit(const int *counts,')
    replace('if(!u)for(int i=0;i<10;i++)out[10*b+i]=s[i][0];','''if(!u){
        for(int i=0;i<10;i++)out[10*b+i]=s[i][0];
        out[10*b+6]=counts[2*b];out[10*b+7]=counts[2*b+1];
    }''')
    replace('CLEAR(V0,count);','int *counts;ALLOC(counts,2*B);CLEAR(counts,2*B);CLEAR(V0,count);')
    replace('predict<<<BLOCKS(count),BLOCK>>>(P,','predict<<<BLOCKS(count),BLOCK>>>(counts,P,')
    replace('neighborhood<<<BLOCKS(NF),BLOCK>>>','sort_cells<<<BLOCKS(B*NC),BLOCK>>>(heads,next,B*NC);\n        neighborhood<<<BLOCKS(NF),BLOCK>>>')
    replace('audit<<<B,BLOCK>>>(P,','audit<<<B,BLOCK>>>(counts,P,')
    replace('cudaFree(neighbors);','cudaFree(counts);cudaFree(neighbors);')
    return src
def lib(scale):
    src=patched(scale)
    root=B/'tmp'/('order_'+hashlib.sha256(src.encode()).hexdigest()[:16])
    path=root.with_suffix('.cu');obj=root.with_suffix('.so')
    path.write_text(src)
    nv=shutil.which('nvcc')
    subprocess.run([nv,'-O3','-std=c++17','-arch=sm_86','--shared','-Xcompiler','-fPIC',str(path),'-o',str(obj)],check=True)
    f=ct.CDLL(str(obj)).liquid
    f.argtypes=[ct.c_int]*8+[ct.c_float]*7+[ct.c_void_p]*6
    f.restype=ct.c_int
    print('ORDERED',scale,sha(path),sha(obj),flush=True)
    return f
def trial(folder,d,ii,scale,lev,verify):
    q=setting(lev,48.)
    p=d['pose'][:,ii]
    file=folder/f'd{lev}_z{scale}.npz'
    z=pc.solve(p,d['fill'][ii],q,file)
    assert np.array_equal(z['raw'][:,:,6:8].sum(2),z['count'][None,:]-z['remaining'])
    report=dict(source=sha(file),scaler=scale,spacing=q.spacing,ids=ii.tolist(),
            loss=z['overflow'][-1].tolist(),radial=(z['raw'][-1,:,6]*z['mass']).tolist(),
            high=(z['raw'][-1,:,7]*z['mass']).tolist(),code=hashlib.sha256(patched(scale).encode()).hexdigest())
    if verify:
        other=pc.solve(p,d['fill'][ii],q,None)
        exact={k:np.array_equal(z[k],other[k]) for k in ('raw','count','invalid','overflow','truncation','remaining')}
        report.update(exact=exact,hash1=hashlib.sha256(z['raw'].tobytes()).hexdigest(),hash2=hashlib.sha256(other['raw'].tobytes()).hexdigest(),
                      repeat_max=float(abs(z['overflow']-other['overflow']).max()))
        print('EXACT',exact,flush=True)
    print('OBSERVED',lev,scale,'radial',np.round(report['radial'],4).tolist(),'high',np.round(report['high'],4).tolist(),flush=True)
    return report
def start(tag,input_):
    d=np.load(R/input_)
    assert len(d['fill'])==48 and int(d['sample_hz'])==200
    folder=R/tag
    folder.mkdir(exist_ok=False)
    # Includes all three wet-floor episodes, two crashes and a dry control.
    ids=np.array([0,7,14,23,28,39])
    rows=[]
    for scale in [1,4]:
        f=lib(scale)
        pc.library=lambda:f
        for lev in (1,0,2):
            rows.append(trial(folder,d,ids,scale,lev,scale==1 and lev==1))
    with (folder/'summary.json').open('x') as h:
        json.dump(dict(raw_channels_6_7='radial / ceiling removals',input=sha(R/input_),summary=rows),h,indent=1,allow_nan=False)
    subprocess.run([sys.executable,'pack_results.py',tag,'records/'+tag],check=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for k in [1,4]:print(k,len(patched(k)))
    else:start(*sys.argv[1:3])
