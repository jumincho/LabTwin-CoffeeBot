"""Read-only diagnostics. The cup axes are fixed in the image. Both models have
the same rim dimensions. Only the measured H2 mode is part of the actual score.
"""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import sys,json,argparse,subprocess,hashlib,time,math
import numpy as np
from PIL import Image,ImageDraw
from io import BytesIO
import imageio_ffmpeg as ff
from film_trials import Take,paired,text,stamp,asml,chip,line,MINT,GOLD,RED,SKY,MUTE,LIT,CAM,LINE,M,B,R,checksum
@lru_cache(None)
def renderer():
    source=Path(__file__).with_name('paper_view.cpp')
    obj=B/'tmp'/('vessel_'+checksum(source)[:18]+'.so')
    if not obj.is_file():
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(source),'-o',str(obj)],check=True)
    f=C.CDLL(str(obj)).labvessel
    f.argtypes=[C.c_int]*3+[C.c_float]*4+[C.c_void_p]*2
    f.restype=None
    return f
def glass(raw=None,state=None,spacing=2.75,w=394,h=578,up=2):
    if raw is not None:
        p=np.ascontiguousarray(raw,dtype='f')
        assert p.ndim==2 and p.shape[-1]==3
        assert np.isfinite(p).all(1).sum()==np.isfinite(p).any(1).sum()
        assert state is None
        count=len(p);x=y=d=0.
    else:
        assert state is not None
        x,y,d=state[[0,1,4]]*1e3
        p=np.array([],dtype='f');count=-1
    out=np.empty((h*up,w*up,3),dtype='u1')
    renderer()(w*up,h*up,count,spacing,x,y,d,p.ctypes.data,out.ctypes.data)
    return Image.fromarray(out).resize((w,h),Image.Resampling.LANCZOS)
def verify_card():
    z=np.load(R/'liquidC_standard'/'trial000.markers.npz')
    take=Take('p28')
    t=time.time()
    print('Frame test',z['captured'])
    sheet=Image.new('RGB',(3*394,2*578),CAM)
    for j,f in enumerate([3776,3848,3912]):
        k=np.flatnonzero(abs(z['t']-(f-2776)/50)<.001)[0]
        sheet.paste(glass(state=take.d['fluid'][f]),(j*394,0))
        sheet.paste(glass(raw=z['p'][k,0]),(j*394,578))
    sheet.save(B/'tmp'/'glass_check.png')
    print('Seconds',time.time()-t)
class Trace:
    def __init__(self,tag,prefix,frames=None):
        t=Take(tag);self.t=t
        assert t.paper
        assert t.h['station'] and not t.h['invalid']
        self.tag=tag
        src=R/(t.meta['name']+'_cups.npz')
        with np.load(src) as z:
            assert str(z['source'])==t.meta['source']
            assert int(z['sample_hz'])==200
            assert int(z['uid'][t.i])==t.case
            sub=z['pose'];fill=z['fill']
            assert np.array_equal(sub[::4,t.i],t.d['cups'][t.lift-1:,0])
        self.m=T=t.lift-1;self.files={}
        self.loss={};self.checks={}
        for res,delta in [('coarse',3.55),('standard',2.75),('fine',2.10)]:
            group=R/(prefix+'_'+res)
            nxt=[]
            for idx in sorted(group.glob('trial*.index.npy')):
                ids=np.load(idx)
                if t.i in ids:nxt.append((idx,ids))
            assert len(nxt)==1
            fi,ids=nxt[0];col=int(np.flatnonzero(ids==t.i)[0])
            path=fi.with_suffix('').with_suffix('.npz')
            if res=='standard' and (R/(prefix+'M'+str(t.i))).is_dir():
                from second_markers import compare
                original=path
                path,out=compare(prefix,int(ids[0]),t.i)
                self.checks['second_solve']=dict(original_hash=checksum(original),repeat_hash=checksum(path),**out)
            with np.load(path) as z:
                assert not z['truncation'].any() and not z['invalid'].any()
                assert np.array_equal(z['fill'],fill[ids])
                assert str(z['source'])==hashlib.sha256(sub[:,ids].tobytes()).hexdigest()
                params=json.loads(str(z['params']))
                assert params['sigma']==48 and float(z['spacing'])==delta and params['every']==8
                tm=z['time'];k=np.arange(int(params['settle']*200)-1,len(tm),4)
                assert len(k)==3261
                assert np.allclose(tm[k],np.arange(len(k))*.02,atol=1e-8)
                self.loss[res]=z['overflow'][k,col]
                self.checks[res]=dict(uid=t.case,delta=delta,iters=params['iters'],dt=1/(params['substeps']*200),
                  sigma=params['sigma'],pose_hash=str(z['source']),result_hash=checksum(path))
                if res=='standard':
                    count=int(z['count'][col]);qty=z['remaining'][:,col];mass=float(z['mass'][col])
                    self.mass=mass;self.start=count;self.remaining=qty[k]
                    self.high=z['wall'][k,col]
                    markers=path.with_suffix('.markers.npz')
                    assert col in z['captured']
                    with np.load(markers) as g:
                        j=int(np.flatnonzero(g['captured']==col)[0])
                        ii=np.arange(int(params['settle']*25)-1,len(g['t']))
                        assert np.allclose(g['t'][ii],tm[k][::2],atol=1e-8)
                        assert int(g['count'][j])==count
                        self.p=g['p'][ii,j]
                    self.checks['standard']['markers_sha256']=checksum(markers)
                    assert np.isfinite(self.p).any(-1).sum(1).tolist()==self.remaining[::2].tolist()
                    assert np.allclose((count-self.remaining)*mass,self.loss['standard'])
        self.main=t.d['fluid'][T:,6]
        assert abs(self.main[-1]-t.h['coffee_loss_ml'])<.0001
        assert np.isfinite(self.main).all() and np.all(np.diff(self.main)>=-1e-7)
        if frames:
            self.root=M/frames
            movie=self.root/'frames.json'
            v=json.loads(movie.read_text())
            assert v['take_hash']==t.sha and v['uid']==t.case and v['frame_hz']==50
            assert max(x['max_position'] for x in v['captures'])<1e-5
            assert max(x['max_quaternion'] for x in v['captures'])<2e-5
            self.files={x['source']:x for x in v['captures']}
            self.checks['movie_manifest']=checksum(movie)
        self.checks.update(trajectory=t.meta['source'],extraction=t.sha,water_trajectory=checksum(src))
        print('CHECKED',tag,t.case,self.start,[round(v[-1],4) for v in self.loss.values()],self.main[-1],flush=True)
    def picture(self,f):
        rec=self.files[f];file=self.root/rec['file']
        assert file.parent==self.root
        buf=file.read_bytes()
        assert hashlib.sha256(buf).hexdigest()==rec['sha256']
        img=Image.open(BytesIO(buf)).convert('RGB')
        assert img.size==(1408,985)
        return img
    def diagrams(self,f):
        j=f-self.m
        assert 0<=j<len(self.main) and j%2==0
        return (glass(state=self.t.d['fluid'][f]),glass(raw=self.p[j//2]))
    def draw(self,f,span):
        j=f-self.m;t=self.t;h=t.h
        img=Image.new('RGB',(1920,1080),CAM)
        d=ImageDraw.Draw(img)
        text(d,50,55,'종이컵 안에서 커피가 얼마나 넘쳤을까',37)
        text(d,1870,56,f'시연 {t.i:02d}    /    {t.name}       {stamp(f/50)}',26,MUTE,False,'rm')
        line(d,50,99,1870)
        chip(d,50,147,t.label,t.color,24)
        txt,color=t.event(f)
        text(d,870,147,txt,26,color,True,'rm')
        text(d,1158,147,'H2   ·   1차 액면 모드',28,MINT,True,'mm')
        text(d,1636,147,('PBF   ·   2.75 mm 재실행' if 'second_solve' in self.checks else 'PBF   ·   입자 2.75 mm'),28,SKY,True,'mm')
        img.paste(self.picture(f).resize((820,574),Image.Resampling.LANCZOS),(50,192))
        a,b=self.diagrams(f)
        img.paste(a,(1158-197,166));img.paste(b,(1636-197,166))
        baseline=738
        # A fixed axis means the viewer sees the liquid relative to the moving rim.
        text(d,1158,baseline,f'파고 {t.waves[f]:.1f} mm',23,MUTE,False,'mm')
        text(d,1636,baseline,f'잔류 입자 {self.remaining[j]:,} / {self.start:,}',23,MUTE,False,'mm')
        text(d,52,802,f'시작 {h["fill"]:.0f} mL      ·      컵 기울기 {math.degrees(t.d["fluid"][f,7]):.1f}°',25,LIT,False)
        text(d,871,802,f'최대 접촉력 {t.contact[f]:.1f} N',24,RED if t.contact[f]>1 else MUTE,False,'rm')
        text(d,1158,796,'유출  '+asml(self.main[j]),32,MINT,True,'mm')
        text(d,1636,796,'유출  '+asml(self.loss['standard'][j]),32,SKY,True,'mm')
        line(d,50,841,1870)
        lo,hi=span[0]-self.m,span[1]-self.m
        assert 0<=lo<hi<=3261
        self.curve(d,lo,hi,j,50,904,820,70)
        text(d,965,883,'입자 간격별 누적 유출량',24,LIT)
        for idx,(res,mm) in enumerate([('coarse',3.55),('standard',2.75),('fine',2.10)]):
            x=967+idx*318;c=SKY if idx==1 else LIT
            text(d,x,929,f'{mm:.2f} mm',22,MUTE,False)
            text(d,x,973,asml(self.loss[res][j]),29,c)
        line(d,50,1008,1870)
        if 'second_solve' in self.checks:
            rep=self.checks['second_solve']
            label=f"실험 발췌  1.0×    /    컵 기준 좌표    /    2.75 mm는 같은 궤적의 별도 재계산입니다. 전 구간 누적량은 최초 {rep['first']:.3f} mL, 재계산 {rep['repeat']:.3f} mL입니다."
        else:label='실험 발췌  1.0×    /    컵 기준 좌표    /    H2는 실시간 평가용 근사치, PBF는 200 Hz 컵 자세를 이용한 독립 계산입니다.'
        text(d,50,1043,label,23,MUTE,False)
        return img
    def curve(self,d,lo,hi,j,x,y,w,h):
        data=[(self.main,MINT),(self.loss['standard'],SKY)]
        maxval=max(float(np.max(q[lo:hi])) for q,c in data)
        top=max(getattr(self,"axis",0.),next((z for z in [.1,.25,.5,1,2,5,10,25,50,75,100,150] if z>=maxval),200))
        text(d,x,y-25,'구간 내 누적 유출량',22,LIT,False)
        text(d,x+322,y-25,'H2',21,MINT);text(d,x+386,y-25,'PBF',21,SKY)
        text(d,x+w,y-25,f'0 – {top:g} mL',21,MUTE,False,'rm')
        for dy in [0,h/2,h]:line(d,x,y+dy,x+w,LINE,1)
        k=np.arange(lo,j+1)
        xs=x+w*(k-lo)/(hi-lo-1)
        # A trace coincident with zero is plotted at zero for each series.
        for a,(q,c) in enumerate(data):
            ys=y+h*(1-q[k]/top)
            pts=[(float(u),float(v)) for u,v in zip(xs,ys)]
            if len(pts)>1:d.line(pts,fill=c,width=6 if not a else 3,joint='curve')
            r=6 if not a else 4;u,v=pts[-1]
            d.ellipse((u-r,v-r,u+r,v+r),fill=c)
def panel(args):
    t=Trace(args.tag,args.prefix,args.folder)
    assert args.start>=2776 and args.start%2==0 and args.stop<=6037
    ids=list(range(args.start,args.stop,2))
    assert len(ids)>1 and all(i in t.files for i in ids)
    span=[ids[0],ids[-1]+1]
    if args.stills:
        for k in args.stills:
            assert k in ids
            t.draw(k,span).save(B/'tmp'/f'{args.out}_{k:05d}.png')
        return
    dest=M/(args.out+'.mp4')
    assert not dest.exists()
    tmp=dest.with_suffix('.partial.mp4')
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-',
        '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-an','-vcodec','libx264',
        '-pix_fmt','yuv420p','-crf','15','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-threads','4','-preset','fast','-movflags','+faststart',str(tmp)]
    start=time.time()
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i,k in enumerate(ids):
        proc.stdin.write(t.draw(k,span).tobytes())
        if i%100==0:print('FILM',i,k,round(time.time()-start,2),flush=True)
    proc.stdin.close();assert proc.wait()==0
    count,duration=ff.count_frames_and_secs(str(tmp))
    assert count==len(ids) and abs(duration-count/25)<.025
    tmp.replace(dest)
    details=dict(tag=args.tag,physical_hz=200,sim_hz=50,video_hz=25,frames=count,seconds=duration,source_span=span,sha=checksum(dest),
       checks=t.checks,number=t.start,ml_per_marker=t.mass,case=t.t.case,index=t.t.i,resolver='mode + one-way PBF in prescribed 200 Hz frame')
    dest.with_suffix('.json').write_text(json.dumps(details,indent=2,ensure_ascii=False))
    print('VERIFIED',dest.name,count,duration,details['sha'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['out','tag','prefix','folder']:p.add_argument(name)
    p.add_argument('--start',type=int,default=3292);p.add_argument('--stop',type=int,default=4502)
    p.add_argument('--stills',type=int,nargs='+',default=[])
    panel(p.parse_args())
