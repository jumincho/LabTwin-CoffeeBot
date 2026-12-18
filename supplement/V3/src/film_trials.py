"""Label and verify renders of measured H1 runs. Pixels from the source sequence are displayed at native size.
This module adds side panels and a timestamp. It never changes the robot, cup or people.
"""
from pathlib import Path
import numpy as np,sys,json,hashlib,time,argparse,subprocess,os
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from io import BytesIO
import imageio_ffmpeg as ff
from benchmark import checksum
B=Path(__file__).resolve().parents[1];M=B/'movies';R=B/'records'
CAM='#101d23';INK='#12232b';MUTE='#a6b9bd';LIT='#f1f5f4';LINE='#2f424a';MINT='#79e4c3';GOLD='#ffb67b';SKY='#8fcbff';RED='#ff947d'
NAMES=['평상시 운반','보행자 동쪽 횡단','보행자 서쪽 횡단','멈칫하는 보행자','문 개방과 달리기','뒤로 이동하는 의자','좁은 통로에서 교차',
       '젖은 바닥','되돌아오는 사람','두 보행자의 교차','늦은 방향 전환','문과 의자','달리기와 젖은 바닥','통로와 의자','문 앞 양방향 교차','방향 전환과 젖은 바닥']
LABEL={'paper_before':'학습 전','paper_pre_nav':'주행 학습 전','paper_warm':'학습 후 · 주행 PPO','paper_mix':'학습 후 · 복합 상황','paper_after':'학습 후','paper_post':'학습 후','traction_dry_demo':'주행 학습 전 · 마른 바닥 대조','compoundB':'복합 상황 학습','compoundA':'단일 상황 학습','before':'학습 전','pre_nav':'주행 학습 전','trained':'학습 후','init_joint':'학습 후 · 주행 PPO','all_final':'학습 후 · 최종 회차','arm_final':'손목 126회차',
       'nominal':'기본 주행','brake':'제동 규칙','base_arm':'기존 팔 · 학습 후','cold_arm':'기존 팔 · 학습 전','no_balance':'균형 보정 해제','blind':'이동체 관측 제외','fixed':'고정 손목',
     'entry_right_demo':'학습 후 · 우측 경첩','entry_right_before':'학습 전 · 우측 경첩','entry_right_pre_nav':'주행 초기 · 우측 경첩',
     'scratch0':'단기 주행 · 0회','scratch216':'단기 주행 · 216회','adapt120':'주행 적응 · 120회'}
@lru_cache(maxsize=40)
def font(size,bold=True):
    file=B/'fonts'/'static'/('Bold.ttf' if bold else 'Medium.ttf')
    return ImageFont.truetype(str(file),size)
def text(draw,x,y,s,size=30,color=LIT,b=True,anchor='lm',maxw=None):
    while maxw and draw.textlength(s,font=font(size,b))>maxw and size>12:size-=1
    draw.text((x,y),str(s),font=font(size,b),fill=color,anchor=anchor)
def line(d,x1,y,x2,color=LINE,w=2):d.line((x1,y,x2,y),fill=color,width=w)
def stamp(s):
    v=round(s*100);return f'{v//6000:02d}:{(v//100)%60:02d}.{v%100:02d}'
def asml(v):
    if not v:return '0.000 mL'
    if v<.0005:return '<0.0005 mL'
    return f'{v:.3f} mL'
class Take:
    def __init__(self,tag):
        file=R/f'take_{tag}.npz'
        with np.load(file,allow_pickle=False) as z:d={k:z[k] for k in z}
        self.d=d;self.tag=tag;self.sha=checksum(file)
        self.meta=c=json.loads(str(d['meta']))
        root=R/c['name'];i=c['index']
        self.i=i;self.mode=c['name'].split('survey_demo_')[-1];self.label=LABEL.get(self.mode,'예비 검증')
        self.color=MINT if self.mode in ['paper_warm','paper_mix','paper_after','paper_post','trained','init_joint','compoundA','compoundB','all_final','arm_final','base_arm','entry_right_demo','scratch216','adapt120'] else GOLD
        self.name=NAMES[int(d['family'])]
        self.lift=c['lift_frame'];self.case=int(d['uid'])
        assert int(d['hz'])==50 and len(d['body'])==6037 and self.lift==2777
        assert c['source']==(root/'trajectory.sha256').read_text().split()[0]
        assert c['source']==checksum(root.with_suffix('.npz'))
        with np.load(root/'outcomes.npz') as z:
            self.h={k:z[k][i] for k in z if z[k].ndim>=1}
        assert self.case==self.h['uid'] and self.h['success']==d['success']
        self.waves=np.linalg.norm(d['fluid'][:,:2],axis=-1)*1000
        self.wave_limit=max(15.,float(np.ceil(self.waves.max()/10)*10))
        self.effort=np.linalg.norm(d['finger'],axis=1)
        self.contact=np.maximum.accumulate(d['hazard'].max(-1))
        self.height=d['body'][:,0,2]
        self.up=1.-2.*(d['body'][:,0,3:5]**2).sum(-1)
        self.low=np.minimum.accumulate(self.height)<.49
        self.alarm=self.contact>30000.
        self.dists=np.linalg.norm(d['cups'][:,0,:2]-d['goal'][:2],axis=1)
        self.status=d['status']
        self.paper='bean_scan' in d
        if self.paper:
            assert self.mode.startswith('paper_') and d['bean_mode']=='regular'
            r=R/(c['name']+'_range.npz')
            assert checksum(r)==str(d['bean_hash'])
            with np.load(r) as v:assert np.array_equal(v['scan'][:,i],d['bean_scan'])
            assert np.array_equal(d['panel'][974:1074,4],d['bean_scan'][:,0])
            ix=np.flatnonzero(d['bean_scan'][:,3]>=6)
            self.first_read=int(ix[0])+974 if len(ix) else 10**6
        self.pressed=np.maximum.accumulate(d['panel'],axis=0)>np.array([.006,.006,.006,.006,.028])
    def event(self,f):
        a=self.h
        at=lambda name:a['first_'+name]>=0 and f>=a['first_'+name]
        if at('fall'):return ('전도 기준' if self.low[f] else '기울기 초과'),RED
        if at('drop'):return '컵 낙하',RED
        if at('hit'):return '이동체 접촉',RED
        if at('spill'):return '커피 유출',RED
        if at('rinse_loss'):return '세척수 유출',RED
        if f>=2777 and not a['station']:return '추출·파지 실패',RED
        if f>=6036:return ('통과',MINT) if a['success'] else ('미통과',RED)
        if f>=2777:return '운반 기록',MINT
        return '머신 조작',LIT
    def stock(self,f):
        if f<940:return '개방 전'
        if f>=self.first_read:return f'{max(0.,float(self.d["bean_estimate"])):.1f} g  ·  '+('충분' if self.d['bean_accept'] else '부족')
        if f>=1074:return '확인 실패'
        if f<974:return '개방 준비'
        m=int(self.d['bean_scan'][f-974,3])
        return f'감지 {m} / 6' if m else '판독 대기'
    def action(self,f):
        d=self.d;t=f/50.;a=self.h
        if self.paper and 954<=f<1110:
            if f>=self.first_read:return '확인 후 닫기' if f>=1032 else '원두량 확인'
            return '원두통 열기' if f<1045 else '덮개 복귀'
        for edge,name in [(8.04,'사용한 컵'),(15.,'세척수 컵'),(16.92,'전원 버튼'),(19.08,'초기 세척'),(21.54,'원두 투입구'),(28.28,'빈 컵 이동'),
                      (35.56,'세척수 컵 회수'),(42.52,'추출구에 컵 놓기'),(44.88,'더블 버튼'),(46.51,'아로마 버튼'),
                      (48.18,'에스프레소 버튼'),(51.72,'추출'),(55.54,'컵 파지')]:
            if t<edge:return '명령 · '+name
        if a['first_fall']>=0 and f>=a['first_fall']:return '기준 초과 이후' if self.low[f] else ('자세 회복' if self.up[f]>.93 else '균형 상실')
        if not a['station']:return '추출 실패 이후'
        if a['first_drop']>=0 and f>=a['first_drop']:return '낙하 이후'
        p=d['body'][f,0,:3]
        if a['arrival']>=0 and (f-self.lift)*.02>=a['arrival']:
            return '책상에 놓기' if (f-self.lift)*.02<a['arrival']+4.42 else '착지 상태'
        if t<62.:return '후진과 회전'
        return '탕비 공간' if p[1]>8.08 else '출입문 부근' if p[1]>5.6 else '중앙 통로' if p[1]>3.6 else '좌석 접근'
    def peak(self,f):return self.d['fluid'][f,6] if self.status[f,2]>0. else None
def paired(a,b):
    assert a.paper==b.paper
    if a.paper:assert a.d['bean_truth']==b.d['bean_truth']
    for key in ('uid','fill','speed','goal','scenarios','actors'):
        assert np.array_equal(a.d[key],b.d[key]),key
    for key in ('body','cups'):
        assert np.array_equal(a.d[key][0],b.d[key][0]),key
    assert a.meta['console']==b.meta['console']=='survey'
    assert a.meta['desk_zone']==b.meta['desk_zone']

def chip(d,x,y,t,col,size=25,pad=16):
    w=round(d.textlength(t,font(size)))+2*pad
    d.rounded_rectangle((x,y-25,x+w,y+25),radius=6,fill=col)
    text(d,x+pad,y-1,t,size,CAM)
    return w
def graph(d,x,y,w,h,data,first,last,f,limit,color,label):
    line(d,x,y+h,x+w,LINE,2)
    line(d,x,y,x+w,LINE,2)
    line(d,x,y+h//2,x+w,LINE,1)
    text(d,x,y-27,label,21,MUTE,False)
    text(d,x+w,y-27,f'0 – {limit:.0f} mm',19,MUTE,False,'rm')
    if f<=first:return
    # Per-pixel maxima preserve short peaks. Only past and present readings are shown.
    count=min(f,last)-first+1
    j=(np.arange(count)*w//(last-first)).astype(int)
    u=np.maximum.reduceat(data[first:first+count],np.r_[0,np.flatnonzero(j[1:]!=j[:-1])+1])
    pts=np.c_[x+np.unique(j),y+h-h*np.clip(u/limit,0.,1.)].astype(int)
    if len(pts)>1:d.line(list(map(tuple,pts)),fill=color,width=3,joint='curve')
    a,b=pts[-1]
    d.ellipse((a-5,b-5,a+5,b+5),fill=color)
def progress(d,f,x=50,y=1017,w=1820):
    line(d,x,y,x+w,'#3e5055',5)
    u=round(f/6036*w)
    if u:line(d,x,y,x+u,'#d1e2df',6)
    for h in [0,750,2126,2777,6036]:
        z=x+round(h*w/6036)
        d.rectangle((z-2,y-7,z+2,y+7),fill=MINT if h<=f else MUTE)
    d.ellipse((x+u-7,y-7,x+u+7,y+7),fill=MINT)
    for h,label in [(0,'준비'),(750,'전원·세척'),(2126,'메뉴 선택'),(2777,'운반'),(6036,'최종 판정')]:
        z=x+round(h*w/6036)
        text(d,z,y+33,label,21,LIT if h<=f else MUTE,False,'lm' if h==0 else ('rm' if h==6036 else 'mm'))
def individual(t,f,frame):
    img=Image.new('RGB',(1920,1080),CAM)
    assert frame.size==(1408,985),frame.size
    img.paste(frame,(0,0))
    d=ImageDraw.Draw(img)
    x=1450;right=1877
    c=t.color
    text(d,x,54,'LabTwin',35);text(d,right,57,'G1    /    '+str(t.i).zfill(2),24,MUTE,False,'rm')
    line(d,x,93,right);chip(d,x,151,t.label,c,26)
    text(d,right,151,stamp(f/50.),27,LIT,True,'rm')
    text(d,x,224,t.name,38,LIT,True,maxw=430)
    text(d,x,274,('종이컵   /   ' if t.paper else '')+'시연 조건 '+str(t.case),22,MUTE,False)
    line(d,x,321,right)
    txt,status=t.event(f)
    text(d,x,374,t.action(f),32,LIT,True,maxw=272)
    text(d,right,374,txt,22,status,True,'rm',maxw=151)
    p=t.status[f];s=t.h
    def row(y,name,val,col=LIT):
        text(d,x,y,name,24,MUTE,False)
        text(d,right,y,val,27,col,True,'rm')
    row(444,'세척수',f'{p[1]:.1f} mL')
    row(498,'커피 추출',f'{p[2]:.1f} / {int(s["fill"])} mL')
    if f<t.lift:
        row(552,'컵·손가락 접촉',f'{t.effort[f]:.2f} N')
        if t.paper and f>=875:
            row(606,'원두 잔량',t.stock(f),MINT if f>=t.first_read and t.d['bean_accept'] else GOLD)
        else:row(606,'커피 잔 높이',f'{100*t.d["cups"][f,0,2]:.1f} cm')
        line(d,x,648,right)
        text(d,x,694,'스위치 작동 기록',23,MUTE)
        stages=[(0,'전원',1),(4,'덮개',2),(1,'더블',4),(2,'아로마',5),(3,'추출',6)]
        for j,(ix,name,bound) in enumerate(stages):
            u=x+89*j
            on=p[0]>=bound
            d.rounded_rectangle((u,740,u+71,752),radius=4,fill=c if on else '#34494f')
            text(d,u+35,792,name,21,LIT if on else MUTE,False,'mm')
        status=['입력 대기','전원 인식','호퍼 열림','호퍼 닫힘','더블 선택','아로마 선택','커피 추출 중','추출 완료'][int(p[0])]
        if p[3]>.00001:status='자동 세척 중'
        if p[5]>0:status='순서 오류'
        if t.paper and 948<=f<=1110:status=f'덮개 {1000*t.d["panel"][f,4]:.1f} mm'
        text(d,x,860,'머신 상태',24,MUTE,False)
        text(d,right,860,status,26,LIT,True,'rm')
    else:
        loss=t.peak(f)
        row(552,'커피 유출',asml(loss) if loss is not None else '해당 없음',RED if loss is not None and loss>.001 else LIT)
        row(606,'컵·손가락 접촉',f'{t.effort[f]:.2f} N')
        row(660,'접촉력 주의' if t.alarm[f] else '이동체 최대 힘','30 kN 초과' if t.alarm[f] else f'{t.contact[f]:.1f} N',RED if t.contact[f]>1 else LIT)
        v=t.dists[f]
        row(714,'컵과 목표 거리',f'{v:.2f} m' if v>=.1 else f'{v*1e3:.1f} mm')
        if loss is not None:graph(d,x,806,427,77,t.waves,t.lift,6036,f,t.wave_limit,c,'커피 파고  ·  1차 모드')
        else:
            line(d,x,765,right)
            text(d,x,811,'추출량이 0 mL입니다.',26,RED)
            text(d,x,859,'커피가 없어 파고를 계산하지 않습니다.',22,MUTE,False,maxw=428)
    line(d,x,912,right)
    text(d,x,949,'수치 주의 · 첫 실패 이후의 큰 힘' if t.alarm[f] else 'Isaac Lab  50 Hz    /    Blender  25 fps',22,RED if t.alarm[f] else MUTE,False,maxw=426)
    progress(d,f)
    return img
def compared(a,b,f,frames):
    img=Image.new('RGB',(1920,1080),CAM)
    d=ImageDraw.Draw(img)
    text(d,57,59,'LabTwin    /    '+('종이컵    /    ' if a.paper else '')+a.name,37)
    text(d,1871,57,'동일 조건   '+str(a.case)+'      ·      '+stamp(f/50.),27,MUTE,False,'rm')
    for x,t,pic in [(54,a,frames[0]),(972,b,frames[1])]:
        c=t.color
        chip(d,x,132,t.label,c)
        stat,col=t.event(f)
        text(d,x+891,132,stat,27,col,True,'rm')
        img.paste(pic.resize((892,624),Image.Resampling.LANCZOS),(x,181))
        p=t.status[f]
        text(d,x+3,848,t.action(f),29,LIT)
        text(d,x+891,848,('유출  '+asml(t.peak(f))) if t.peak(f) is not None else '빈 컵 · 유출량 해당 없음',25,LIT,False,'rm')
        line(d,x,884,x+891)
        if f<2777:
            text(d,x+3,930,f'세척수  {p[1]:.1f} mL    /    추출  {p[2]:.1f} mL',25,MUTE,False)
            if t.paper and f>=900:
                text(d,x+891,930,'원두  '+t.stock(f),25,MINT if f>=t.first_read else GOLD,False,'rm')
            else:text(d,x+891,930,f'컵 접촉  {t.effort[f]:.1f} N',25,MUTE,False,'rm')
        else:
            reading='30 kN 초과 · 수치 주의' if t.alarm[f] else f'{t.contact[f]:.1f} N'
            text(d,x+3,930,f'최대 접촉력  {reading}    /    몸체 높이  {100*t.height[f]:.0f} cm',24,RED if t.alarm[f] else MUTE,False,maxw=610)
            v=t.dists[f];dist=f'{v:.2f} m' if v>=.1 else f'{v*1000:.1f} mm'
            text(d,x+891,930,'목표까지  '+dist,24,MUTE,False,'rm')
    progress(d,f)
    return img

def end_card(goods):
    img=Image.new('RGB',(1920,1080),CAM);d=ImageDraw.Draw(img)
    text(d,104,113,'LabTwin    /    시연 조건  '+str(goods[0].case),31,MUTE)
    text(d,104,211,goods[0].name,58)
    text(d,1810,214,('H2  /  원두 확인과 종이컵 배달' if goods[0].paper else 'H1  /  전 과정 판정'),31,LIT,True,'rm')
    line(d,104,283,1811)
    two=len(goods)==2
    for j,t in enumerate(goods):
        x=(104+j*880) if two else 505
        h=t.h;w=788
        chip(d,x,365,t.label,t.color,34,23)
        text(d,x+w,365,'통과' if h['success'] else '실패',40,MINT if h['success'] else RED,True,'rm')
        vals=[('커피 추출량',f'{h["filled_ml"]:.1f} mL'),
              ('커피 유출량',asml(h['coffee_loss_ml']) if h['filled_ml']>0 else '해당 없음'),
              ('이동체 충돌','감지' if h['contact'] else '없음'),('전도 기준',('높이 미달' if t.low[-1] else '기울기 초과') if h['fall'] else '해당 없음'),
              ('목표 안착','충족' if h['placed'] else '미충족')]
        for m,(title,val) in enumerate(vals):
            y=470+m*83;line(d,x,y-41,x+w,LINE)
            text(d,x,y,title,30,MUTE,False)
            text(d,x+w,y,val,33,LIT,True,'rm')
    line(d,104,879,1810)
    text(d,104,939,'원본 실험   Isaac Lab    /    재생   Blender Cycles    /    유출량   1차 액면 모드 추정',29,LIT,False)
    text(d,104,1001,'공통으로 사전학습 보행기를 사용합니다. 전도 기준은 몸체 높이 49 cm 미만 또는 수직축 내적 0.72 미만입니다.',26,MUTE,False)
    return img
def film(a):
    takes=[];sources=[];meta=[]
    for spec in a.reel:
        tag,folder=spec.split('/')
        t=Take(tag);root=M/folder
        manifest=json.loads((root/'frames.json').read_text())
        assert t.sha==manifest['take_hash'] and t.case==manifest['uid']
        assert manifest['frame_hz']==50 and manifest['engine']=='CYCLES'
        raw=manifest['captures']
        assert max(v['max_position'] for v in raw)<.00001
        assert max(v['max_quaternion'] for v in raw)<.00002
        assert len(set(q['source'] for q in raw))==len(raw)
        assert all(Path(q['file']).name==q['file'] for q in raw)
        source={v['source']:v for v in raw}
        meta.append(dict(tag=t.tag,case=t.case,label=t.label,source=t.meta,manifest=checksum(root/'frames.json'),motion=t.sha,
                       outcome=bool(t.h['success']),max_position=max(v['max_position'] for v in raw),max_quaternion=max(v['max_quaternion'] for v in raw)))
        takes.append(t);sources.append((source,root))
    if len(takes)==2:paired(*takes)
    assert len(takes) in [1,2]
    ids=list(range(a.start,a.stop,2))
    if (a.start,a.stop)==(0,6037):
        assert ids==list(range(0,6037,2)) and len(ids)==3019
    else:assert a.segment,'Explicit segment label required'
    for f in ids:
        for src,root in sources:assert f in src,(f,root)
    dest=M/(a.name+'.mp4')
    assert not dest.exists()
    tmp=dest.with_suffix('.partial.mp4')
    start=time.time()
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-',
          '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-an','-vcodec','libx264',
          '-pix_fmt','yuv420p','-crf',str(a.crf),'-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
          '-threads','4','-preset','fast','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i,f in enumerate(ids):
        images=[]
        for src,root in sources:
            item=src[f];b=(root/item['file']).read_bytes()
            assert hashlib.sha256(b).hexdigest()==item['sha256']
            images.append(Image.open(BytesIO(b)).convert('RGB'))
        img=individual(takes[0],f,images[0]) if len(takes)==1 else compared(*takes,f,images)
        if a.segment:
            d=ImageDraw.Draw(img);d.rectangle((0,984,1920,1080),fill=CAM)
            text(d,52,1030,a.segment,29,LIT)
            text(d,1867,1030,'실험 구간 발췌   /   1.0×',24,MUTE,False,'rm')
        proc.stdin.write(img.tobytes())
        if i%200==0:print('OUTPUT',a.name,i,f,round(time.time()-start,1),flush=True)
    end=100 if not a.segment else 0
    if end:
        card=end_card(takes).tobytes()
        for _ in range(end):proc.stdin.write(card)
    proc.stdin.close();assert proc.wait()==0
    frames,duration=ff.count_frames_and_secs(str(tmp))
    assert frames==len(ids)+end and abs(duration-frames/25.)<.03
    tmp.replace(dest)
    result=dict(sources=meta,segment=a.segment,span=[ids[0],ids[-1]],interval=2,simulation_hz=50,video_hz=25,frames=len(ids),
        final_annotation=end,sha=checksum(dest),seconds=duration,size=dest.stat().st_size)
    dest.with_suffix('.json').write_text(json.dumps(result,indent=1,ensure_ascii=False))
    print('VERIFIED',a.name,frames,duration,result['sha'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('reel',nargs='+')
    p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=6037)
    p.add_argument('--segment',default='');p.add_argument('--crf',type=int,default=16)
    film(p.parse_args())
