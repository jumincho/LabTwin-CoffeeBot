"""Render one side-by-side film from immutable physics captures."""
from film_trials import Take,paired,M,B,R,ff,checksum,text,font,CAM,GOLD,MINT,MUTE,LIT,LINE
from frustum_view import glass
from PIL import Image,ImageDraw
from io import BytesIO
import numpy as np, json,hashlib,sys,subprocess,os,time
from functools import lru_cache
from pathlib import Path
# tag, ordered sets of matching camera streams on both sides, inclusive 50 Hz times
CUTS={
 'opening':('47',('PapNav47',),('PapHot47','MatchTurn'),3350,3856,'눈앞에서 방향을 바꾼 보행자'),
 'machine':('28',('PapCold28','MatchGround'),('PapHot28','MatchRunner'),0,6036,'종이컵에 커피를 뽑아 내 자리까지'),
 'alternate':('47',('PapCold47',),('PapHot47',),0,6036,'종이컵에 커피를 뽑아 내 자리까지'),
 'wet':('28',('PapNav28',),('PapHot28','MatchRunner'),3608,4040,'커피를 든 두 로봇이 같은 통로를 지날 때'),
 'door':('14',('PapNav14','Foyer2Before','Hall2Before','MatchDoor'),('PapHot14','Foyer2After','Hall2After'),3310,4208,'문 앞에서 두 사람이 엇갈릴 때'),
 'desk':('11',('FinishLeft','PapNav11','MatchDesk'),('FinishRight','PapHot11'),3460,5578,'열리는 문을 지나 뒤로 밀리는 의자까지'),
 'partdesk':('11',('PapNav11',),('PapHot11',),4200,5230,'뒤로 밀리는 의자 옆을 지날 때')
}
W=1920;H=1080;BH=649;BW=928;left='#ffb57e';right='#72e3c5';DARK='#0a161b'
def fmt(v):
    if v==0:return '0'
    if v<.1:return '0.1 미만'
    return f'{v:.1f}'
def at(t,f,event):
    return 0<=int(t.h['first_'+event])<=f
def stage(t,f):
    return next(label for stop,label in [
       (380,'사용한 컵 치우기'),(764,'세척수를 받을 컵 놓기'),(842,'전원 켜기'),(966,'세척수 받기'),
       (1010,'원두통 뚜껑 열기'),(1110,'원두 잔량 확인하기'),(1448,'빈 종이컵 준비하기'),(1796,'세척수 담긴 컵 치우기'),
       (2132,'추출구 아래에 종이컵 놓기'),(2244,'더블 선택하기'),(2328,'아로마 선택하기'),(2394,'에스프레소 선택하기'),
       (2550,'에스프레소 추출하기'),(2778,'종이컵 잡기'),(3180,'컵을 들고 돌아서기'),(3486,'탕비 공간 빠져나오기'),
       (4074,'출입문 지나기'),(4548,'통로 따라 걷기'),(4886,'의자 옆 지나기'),(5010,'책상으로 접근하기'),
       (5298,'종이컵 내려놓기'),(6037,'책상 위에 놓인 커피')] if f<stop)
def status(t,f,part):
    ok=bool(t.h['success']); amount=float(t.status[f,2]); water=float(t.status[f,1])
    lost=float(t.d['fluid'][f,6]); v=amount-lost
    if at(t,f,'fall'):
        return '넘어져서 배달 실패' if t.low[f] else '부딪힌 뒤 균형을 잃음'
    if at(t,f,'drop'):return '보행자와 부딪혀 컵을 놓침'
    if part in ('machine','alternate') and f<2778:
        if f<836:return '커피 추출 전'
        if not t.pressed[f,0]:return '전원 버튼이 눌리지 않음' if f<1110 else '전원이 꺼져 있어 추출 실패'
        if f<974:return '전원을 켜고 세척수 받는 중' if water==0 else f'세척수 {water:.0f} mL 받음'
        if f<1110:
            if f>=t.first_read:return '원두가 충분함   약 '+str(round(float(t.d['bean_estimate'])))+' g'
            return '뚜껑을 밀어 원두통 확인 중'
        if f<1796:return '세척수와 커피는 다른 컵에 받음'
        if f<2210:return '커피용 종이컵 준비 중'
        if f<2297:return '더블 선택 완료'
        if f<2384:return '아로마 선택 완료'
        if f<2543:return '에스프레소 추출 중'
        if f<2748:return '추출 완료'
        return '종이컵 양쪽을 잡고 들어 올림'
    if not t.h['station']:
        return '커피를 뽑지 못한 채 이동' if not at(t,f,'hit') else '보행자와 충돌'
    if f>=4900 and t.h['arrival']>=0 and f>=t.lift+round(t.h['arrival']*50):
        if float(t.d['support'][f,0,2])>.15 and float(t.effort[f])<.05:
            return f'{lost:.1f} mL 흘린 채 배달' if lost else '흘리지 않고 배달 완료'
        return '책상에 종이컵 내려놓는 중'
    if at(t,f,'spill'):
        if (part in ('desk','partdesk')) and f>=4754:return f'의자에 닿은 뒤 총 {lost:.1f} mL 흘림'
        return f'보행자와 부딪혀 {lost:.1f} mL 흘림' if lost>=.1 else '커피가 넘치기 시작함'
    if at(t,f,'hit'):return '보행자와 충돌'
    if f<3180:return '컵을 든 채 방향 전환'
    if f<3500:return '통로로 이동 중'
    if f<4074:
        if part in ('desk','partdesk'):return '출입문 앞을 지나는 중'
        return '사람과 부딪히지 않고 통과' if ok and f>=3920 else '보행자와 마주치는 구간'
    if part=='machine' and ok and 4068<=f<4312:
        if f<=4150:return '젖은 바닥을 밟으며 이동 중'
        return f'젖은 바닥을 밟은 시간 {float(t.h["wet_s"]):.2f}초'
    if f<4548:
        return '흘리지 않고 이동 중'
    if f<4886:return '의자 옆으로 이동 중'
    return '책상 앞에서 속도 조절 중'
@lru_cache(2500)
def lettering(label,size,ink,bold):
    ft=font(size,bold)
    l,t,r,b=ft.getbbox(label,anchor='lm')
    img=Image.new('RGBA',(r-l+6,b-t+6))
    ImageDraw.Draw(img).text((3-l,3-t),label,font=ft,fill=ink,anchor='lm')
    return img,l-3,t-3
def put(img,x,y,label,size=30,ink=LIT,bold=True,align='left',mx=None):
    assert not set('·—–|#').intersection(label),label
    stamp,l,t=lettering(label,size,ink,bold)
    if mx:assert stamp.width<mx,(label,stamp.width,mx)
    px=round(x+l if align=='left' else x-stamp.width+3 if align=='right' else x-stamp.width/2)
    py=round(y+t)
    assert px>=0 and py>=0 and px+stamp.width<=W and py+stamp.height<=H,(label,px,py)
    img.paste(stamp,(px,py),stamp)
class Source:
    def __init__(self,tag,folders,part,lo,hi):
        t=self.take=Take(tag)
        assert t.paper and not t.h['invalid']
        self.photos={};self.cameras={};self.links={};self.wide=part=='door';self.ledger={}
        for folder in folders:
            root=M/folder; file=root/'frames.json'
            meta=json.loads(file.read_text())
            assert meta['take_hash']==t.sha and meta['uid']==t.case and meta['engine']=='CYCLES' and meta['frame_hz']==50
            self.links[folder]=checksum(file)
            for i in meta['captures']:
                f=i['source']
                if not(lo<=f<=hi):continue
                if self.wide and (3500<=f<=4010)!=(folder.startswith(('Foyer','Hall'))):continue
                assert i['max_position']<1.e-5 and i['max_quaternion']<2.e-5
                camera=meta['cameras'][i['camera']]
                if folder.startswith('Match'):
                    assert len(self.photos[f])==1,(folder,f)
                    self.photos[f]=[];self.cameras[f]=[]
                self.photos.setdefault(f,[]).append((root/i['file'],i['sha256']))
                self.cameras.setdefault(f,[]).append(np.array([camera['lens']]+np.array(camera['matrix']).ravel().tolist()))
        for f in range(lo,hi+1,2):
            assert len(self.photos.get(f,[]))==1+int(self.wide and 3500<=f<=4010),(tag,f)
        self.rem=t.status[:,2].astype(np.float64)-t.d['fluid'][:,6]
        assert np.min(self.rem)>=0 and abs(self.rem[-1]-(float(t.h['filled_ml'])-float(t.h['coffee_loss_ml'])))<.0001
        assert np.all(np.diff(t.d['fluid'][:,6])>=-1.e-7)
        self.ledger=dict(trajectory=t.sha,manifests=self.links,first=float(self.rem[lo]),last=float(self.rem[hi]),pass_test=bool(t.h['success']),record=int(t.case))
    def shot(self,f):
        batch=self.photos[f]
        row=[]
        for path,sha in batch:
            raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
            src=Image.open(BytesIO(raw)).convert('RGB')
            width=BW if len(batch)==1 else round(BH*src.width/src.height)
            assert abs(src.width/src.height-width/BH)<.003
            row.append(src.resize((width,BH),Image.Resampling.LANCZOS))
        if len(row)==1:return row[0]
        out=Image.new('RGB',(BW,BH),DARK);pos=(BW-4-sum(one.width for one in row))//2;assert pos>=0
        for one in row:
            out.paste(one,(pos,0));pos+=one.width+4
        return out
class Cut:
    def __init__(self,part):
        self.part=part
        end,a,b,self.lo,self.hi,self.title=CUTS[part]
        self.full=part in ('machine','alternate')
        self.frames=range(self.lo,self.hi+1,2)
        self.src=[Source(('pb' if self.full else 'pp')+end,a,part,self.lo,self.hi),Source('pt'+end,b,part,self.lo,self.hi)]
        t,u=[i.take for i in self.src]
        paired(t,u)
        assert not t.h['success'] and u.h['success'] and u.h['coffee_loss_ml']==0
        if not self.full:assert t.h['station'] and u.h['station'] and t.h['filled_ml']==u.h['filled_ml']
        if part=='machine':
            feet=u.d['body'][2778::2,[u.d['body_names'].tolist().index(n+'_ankle_roll_link')for n in ('left','right')],:3]
            on=np.zeros(len(feet),bool)
            for j in [int(k)for k in u.d['scenarios'][4:6] if k>=0]:
                tile=[1.14+.72*(j%2),4.38+.72*(j//2)]
                on|=(((abs(feet[:,:,:2]-tile)<.36).all(2)) & (feet[:,:,2]<.047)).any(1)
            ticks=2778+np.flatnonzero(on)*2
            assert (ticks[0],ticks[-1])==(4068,4150) and abs(on.sum()*.04-float(u.h['wet_s']))<.00001
        self.cap=float(u.h['filled_ml'])
        calib=[p.cameras for p in self.src]
        self.optics=[]
        c0=None
        for f in self.frames:
            lhs,rhs=(np.array(c[f]) for c in calib)
            assert lhs.shape==rhs.shape
            same=np.allclose(lhs,rhs,atol=1.e-5,rtol=0.)
            if part not in ('partdesk','alternate'):
                assert same or (part=='machine' and f>=4042 and t.low[f]),(part,f,'viewpoint',lhs[0],rhs[0])
                if c0:
                    change=[a.shape!=b.shape or not np.allclose(a,b,atol=1.e-5,rtol=0.) for a,b in zip(c0,(lhs,rhs))]
                    assert change[0]==change[1],(part,f,'cut on only one side')
                    if not change[0]:continue
                c0=(lhs,rhs);self.optics.append([f,bool(same)])
        print('OPTICS',part,self.optics,flush=True)
        self.base=Image.new('RGB',(W,H),CAM)
        d=ImageDraw.Draw(self.base)
        d.rectangle((0,0,W,91),fill=DARK)
        d.line((960,105,960,1044),fill='#385156',width=2)
        for i,col in enumerate((left,right)):
            x=20+952*i
            d.rounded_rectangle((x+11,110,x+107,158),radius=10,fill=col)
            put(self.base,x+59,131,('실패','성공')[i],29,DARK,True,'mid')
            put(self.base,x+127,130,('' if self.full else '운반 ')+('학습 전','학습 후')[i],35)
            put(self.base,x+16,956,'커피 잔량',34,LIT)
            put(self.base,x+185,960,'실시간 추정',23,MUTE,False)
            d.rounded_rectangle((x+16,1020,x+685,1035),radius=7,fill='#31454c')
            put(self.base,x+842,1025,'컵 속 단면',22,MUTE,False,'mid')
        self.proof=dict(part=part,span=[self.lo,self.hi],hz=50,stride=2,camera_cuts=self.optics,sources=[i.ledger for i in self.src])
    def scene(self,f):
        assert f in self.frames
        out=self.base.copy()
        d=ImageDraw.Draw(out)
        title=self.title
        if self.full and f>=3180:title='뛰어오는 사람과 젖은 바닥' if self.part=='machine' else '방향을 바꾼 보행자와 젖은 바닥'
        if self.part=='machine' and f>=4350:title='커피를 지키며 책상까지 가는 길'
        if self.part=='desk' and f>=5300:title='같은 책상에 도착한 두 잔의 차이'
        put(out,32,41,title,39,LIT,True,'left',1250)
        put(out,1588,43,'실험 시작 후',26,MUTE,False,'right')
        put(out,1888,41,f'{f/50:.2f} 초',35,LIT,True,'right')
        for i,(s,col) in enumerate(zip(self.src,(left,right))):
            x=20+i*952;t=s.take
            out.paste(s.shot(f),(x,175))
            u=stage(t,f) if self.full else '같은 양의 커피로 출발'
            if self.part=='door' and 3500<=f<=4010:u='문 앞을 두 방향에서 본 모습'
            if self.part=='wet':u='60 mL를 들고 출발'
            if self.part=='opening':u='64 mL를 들고 출발'
            if self.part=='desk':u='58 mL를 들고 출발'
            if self.part=='desk' and f>=5120:u='두 로봇 모두 책상에 도착'
            if self.full and i and 3180<=f<3222:u='컵을 들고 돌아서기'
            if self.full and i and 3486<=f<3608:u='탕비 공간 빠져나오기'
            if self.full and i and 4042<=f<4312:u='미끄러운 구간 통과'
            if self.full and i and 4312<=f<4518:u='통로 따라 걷기'
            if self.full and i and 4518<=f<4924:u='의자 옆 지나기'
            if self.full and i and 4924<=f<5048:u='책상으로 접근하기'
            if self.full and i and 5232<=f:u='책상 위에 놓인 커피'
            if self.full and not i and f>=880:u='추출 실패' if f<2778 else ('바닥에 쓰러짐' if t.low[f] else '커피 없이 이동')
            put(out,x+915,134,u,26,MUTE,False,'right',520)
            note=status(t,f,self.part)
            put(out,x+16,875,note,34,LIT,True,'left',696)
            rem=s.rem[f]
            label='0.1 mL 미만' if 0<rem<.1 else fmt(rem)+' mL'
            put(out,x+685,950,label,56,col,True,'right',358)
            if rem>0:
                dx=max(1,round(669*rem/self.cap));assert dx<=669
                d.rounded_rectangle((x+16,1020,x+16+dx,1035),radius=min(dx//2,7),fill=col)
            img=glass(state=t.d['fluid'][f],w=134,h=187,up=2)
            out.paste(img,(x+775,826))
        return out
def make(name,parts,stills=False):
    dest=M/(name+'.mp4')
    tmp=dest.with_suffix('.partial.mp4')
    if not stills:
        cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-',
        '-map_metadata','-1','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-an','-vcodec','libx264',
        '-pix_fmt','yuv420p','-crf','16','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-threads','6','-preset','fast','-movflags','+faststart',str(tmp)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    start=time.time();count=0;proof=[];sums=hashlib.sha256()
    for part in parts:
        k=Cut(part);k.proof['first_output']=count
        keys={k.lo,k.hi,836,916,1016,1080,2270,2348,2456,2786,3486,3720,3742,3790,3860,3948,4134,4210,4520,4754,4784,5188,5300,5380}
        for f in k.frames:
            if stills and f not in keys:continue
            out=k.scene(f)
            if stills:
                out.save(B/'tmp'/f'proof_{part}_{f}.jpg',quality=96,subsampling=0)
            else:proc.stdin.write(out.tobytes())
            sums.update(np.array([count,f,k.src[0].rem[f],k.src[1].rem[f]],dtype='<f8').tobytes())
            if count%250==0:print('FILM',part,count,f,round(time.time()-start,2),flush=True)
            count+=1
        k.proof['end_output']=count-1;proof.append(k.proof)
        print('CUT',part,count,round(time.time()-start,1),flush=True)
    if stills:return
    proc.stdin.close();assert proc.wait()==0
    frames,duration=ff.count_frames_and_secs(str(tmp))
    assert frames==count and abs(duration-frames/25.)<.03
    tmp.replace(dest)
    result=dict(cuts=proof,timeline=sums.hexdigest(),frames=count,fps=25,sha=checksum(dest),seconds=duration,size=dest.stat().st_size)
    dest.with_suffix('.json').write_text(json.dumps(result,indent=1,ensure_ascii=False))
    print('VERIFIED',name,frames,duration,result['size'],result['sha'],flush=True)
if __name__=='__main__':make(sys.argv[1],[p for p in sys.argv[2:] if p!='--stills'],'--stills' in sys.argv)
