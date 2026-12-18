"""Synchronized videos from calibrated RGB-D sensor geometry and two recorded H1 trials.
REEL arguments are take/render-folder, e.g. p14/FoyerP14. No resynthesis of motion.
"""
from film_trials import *
from math import sin,cos
class Sequence:
    def __init__(self,source):
        tag,folder=source.split('/')
        self.take=t=Take(tag)
        self.folder=root=M/folder
        info=json.loads((root/'frames.json').read_text())
        self.manifest=info
        assert info['take_hash']==t.sha and info['uid']==t.case and info['frame_hz']==50
        assert info['engine']=='CYCLES'
        cam,=info['cameras']
        self.sensor=int(cam.split()[-1])
        assert cam=='Take · Measured %03d'%self.sensor
        self.cam=cam
        self.id=source;self.index={}
        for item in info['captures']:
            assert item['source'] not in self.index and item['camera']==cam
            assert item['max_position']<1.e-5 and item['max_quaternion']<2.e-5
            assert item['hopper_error']<1.e-4
            assert Path(item['file']).name==item['file']
            self.index[item['source']]=item
        self.digest=checksum(root/'frames.json')
        self.pose=info['cameras'][cam]
    def photo(self,j):
        item=self.index[j]
        b=(self.folder/item['file']).read_bytes()
        assert hashlib.sha256(b).hexdigest()==item['sha256']
        return Image.open(BytesIO(b)).convert('RGB')
    def metadata(self):
        return dict(name=self.id,tag=self.take.tag,case=self.take.case,sha256=self.take.sha,trajectory=self.take.meta['source'],
            h1=bool(self.take.h['success']),manifest=self.digest,camera=self.cam,pose=self.pose,frames=len(self.index))
def inset(pic,frame,area):
    x,y,w,h=area
    scale=min(w/frame.width,h/frame.height)
    a,b=round(scale*frame.width),round(scale*frame.height)
    pic.paste(frame.resize((a,b),Image.Resampling.LANCZOS),(x+(w-a)//2,y+(h-b)//2))
def map_inset(d,takes,j,x,y,w,h):
    # Equal scale for x and y. Plot reference body centres only, never infer clearance.
    raw=takes[0].d['actors'];a=raw[j]
    scale=min(w/5.3,h/4.12)
    def p(u,v):return round(x+w/2+scale*(u-1.92)),round(y+h/2-scale*(v-6.43))
    def ok(u,v):return -.68<=u<=4.53 and 4.48<=v<=8.36
    def trail(pts,col,r):
        prev=None
        for pt in pts:
            if not ok(*pt):
                prev=None;continue
            if prev is not None:d.line([prev,p(*pt)],fill=col,width=r)
            prev=p(*pt)
    d.rounded_rectangle((x,y,x+w,y+h),18,fill='#1c313a')
    for u in range(5):d.line([p(u,4.55),p(u,8.31)],fill='#2c444e',width=1)
    for v in range(5,9):d.line([p(-.58,v),p(4.43,v)],fill='#2c444e',width=1)
    for ya,yb in [(4.57,6.267),(7.123,8.32)]:d.line([p(0.,ya),p(0.,yb)],fill=MUTE,width=5)
    anchor=a[7:9];rad=np.array([sin(a[9]),cos(a[9])])*.428
    d.line([p(*(anchor-rad)),p(*(anchor+rad))],width=8,fill='#bcb9df')
    for i in [0,1]:
        pt=a[2*i:2*i+2]
        if not ok(*pt):continue
        trail(raw[max(0,j-53):j+1,2*i:2*i+2],SKY,2)
        u,v=p(*pt)
        d.ellipse((u-11,v-11,u+11,v+11),fill=SKY)
        text(d,u,v,str(i+1),15,CAM,True,'mm')
    for t in takes:
        body=t.d['body'][:,0,:2]
        trail(body[max(0,j-220):j+1:2],t.color,5)
        pt=body[j]
        if ok(*pt):
            u,v=p(*pt);r=14
            d.ellipse((u-r,v-r,u+r,v+r),fill=t.color,outline=CAM,width=2)
            cup=t.d['cups'][j,0,:2]
            if ok(*cup) and np.linalg.norm(cup-pt)<1.:
                d.line([(u,v),p(*cup)],fill=t.color,width=4)
                u,v=p(*cup);d.rectangle((u-4,v-4,u+4,v+4),fill=LIT)
    d.line((x+26,y+h-33,x+26+scale,y+h-33),fill=MUTE,width=3)
    text(d,x+round(scale)+35,y+h-33,'1 m',17,MUTE)
def status(d,t,j,x,y,width=492):
    h=t.h
    chip(d,x,y,t.label,t.color,23,14)
    msg,col=t.event(j)
    text(d,x+width,y,msg,23,col,True,'rm')
    text(d,x,y+60,'최초 접촉',23,MUTE,False)
    hit=h['first_hit']
    val=f'{hit/50:.2f} 초' if 0<=hit<=j else '없음'
    text(d,x+width,y+60,val,25,RED if 0<=hit<=j else LIT,True,'rm')
    text(d,x,y+104,'커피 유출  ·  H1',23,MUTE,False)
    v=t.peak(j);val=asml(v) if v is not None else '빈 컵'
    text(d,x+width,y+104,val,25,RED if v and v>.001 else LIT,True,'rm')
    text(d,x,y+148,'골반 높이',23,MUTE,False)
    text(d,x+width,y+148,f'{100.*t.height[j]:.1f} cm',25,RED if t.height[j]<.49 else LIT,True,'rm')
def paint(a,b,j,compare=True):
    A,B_=a.take,b.take
    pic=Image.new('RGB',(1920,1080),CAM)
    d=ImageDraw.Draw(pic)
    text(d,48,46,'LabTwin    /    '+('같은 문 앞에서 달라진 보행' if compare else '같은 순간을 두 곳에서 관찰'),34)
    text(d,1873,45,'조건  '+str(A.case)+'       '+stamp(j/50.)+'       1.0×',27,MUTE,False,'rm')
    line(d,47,88,1873)
    for X,cap,t in [(38,a,A),(1238,b,B_)]:
        note=(t.label if compare else '시점  '+str(cap.sensor).zfill(3))
        chip(d,X,137,note,t.color if compare else SKY,24)
        text(d,X+644,137,t.event(j)[0],23,t.event(j)[1],True,'rm')
        inset(pic,cap.photo(j),(X,188,644,815))
    x=717;w=486
    text(d,x,135,'골반 궤적과 행인의 위치',25,LIT)
    text(d,x+w,135,'위에서 본 모습',19,MUTE,False,'rm')
    map_inset(d,[A,B_] if compare else [A],j,x,185,w,341)
    text(d,x,552,'●  1·2  행인      ■  컵      ━  문짝',20,SKY,False)
    status(d,A,j,x,616,w)
    if compare:status(d,B_,j,x,835,w)
    else:
        line(d,x,805,x+w);text(d,x,853,'첫 접촉은 1 N 초과로 판정합니다.',23,LIT,False)
        text(d,x,907,'수치는 센서 기록, 지도는 중심 궤적입니다.',22,MUTE,False)
        text(d,x,960,'두 장면에 같은 원본 표본을 사용했습니다.',22,MUTE,False)
    line(d,46,1017,1872)
    text(d,47,1047,'Isaac Lab  50 Hz    /    실측 사진·영상 기반 3D 메시    /    Blender Cycles  25 fps',21,MUTE,False)
    text(d,1871,1047,('동일 카메라  S%03d'%a.sensor if compare else '동일 기록  '+A.label)+'      ·      구간 발췌',21,MUTE,False,'rm')
    return pic
def write(name,frames,out,meta,crf=16):
    target=M/(name+'.mp4')
    assert not target.exists(),target
    temp=target.with_suffix('.partial.mp4')
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-',
          '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-an','-vcodec','libx264',
          '-pix_fmt','yuv420p','-crf',str(crf),'-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
          '-threads','3','-preset','fast','-movflags','+faststart',str(temp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for k,j in enumerate(frames):
            pic=out(j)
            assert pic.mode=='RGB' and pic.size==(1920,1080)
            proc.stdin.write(pic.tobytes())
            if k==0 or k%150==0:print('FRAME',k,j,flush=True)
    finally:
        proc.stdin.close();code=proc.wait()
    assert code==0
    n,duration=ff.count_frames_and_secs(str(temp))
    assert n==len(frames) and abs(duration-n/25.)<.03
    temp.replace(target)
    meta.update(frames=n,seconds=duration,simulation_hz=50,video_hz=25,sha=checksum(target),size=target.stat().st_size)
    target.with_suffix('.json').write_text(json.dumps(meta,indent=1,ensure_ascii=False))
    print('VERIFIED',name,n,duration,meta['sha'],flush=True)
def main(ns):
    a,b=map(Sequence,(ns.left,ns.right))
    paired(a.take,b.take)
    same=a.take.tag==b.take.tag
    if same:
        assert a.sensor!=b.sensor
    else:
        assert a.sensor==b.sensor and a.pose==b.pose
    assert a.take.i==14 and b.take.i==14
    if ns.preview is not None:
        pic=paint(a,b,ns.preview,not same)
        pic.save(B/'tmp'/(ns.name+'.png'));return
    ids=list(range(ns.start,ns.end+1,2))
    assert all(j in a.index and j in b.index for j in ids)
    meta=dict(sources=[a.metadata(),b.metadata()],span=[ids[0],ids[-1]],interval=2,compare=not same)
    write(ns.name,ids,lambda j:paint(a,b,j,not same),meta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('left');p.add_argument('right')
    p.add_argument('--start',type=int,default=3500);p.add_argument('--end',type=int,default=4010)
    p.add_argument('--preview',type=int)
    main(p.parse_args())
