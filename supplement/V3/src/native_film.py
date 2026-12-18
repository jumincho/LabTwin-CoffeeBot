"""Faithful direct renderer recording with time-aligned diagnostics. All motion samples are from the logged run."""
from film_trials import *
from pathlib import Path
def individual(t,f,frame):
    img=Image.new('RGB',(1920,1080),CAM)
    assert frame.size==(1408,986),frame.size
    img.paste(frame,(0,0))
    d=ImageDraw.Draw(img)
    x=1450;right=1877
    c=t.color
    text(d,x,54,'Isaac Sim   /   RTX',31);text(d,right,57,'G1    /    '+str(t.i).zfill(2),24,MUTE,False,'rm')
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
    text(d,x,949,'수치 주의 · 첫 실패 이후의 큰 힘' if t.alarm[f] else 'Isaac Lab  50 Hz    /    RTX  25 fps',22,RED if t.alarm[f] else MUTE,False,maxw=426)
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
    text(d,104,939,'원본 실험   Isaac Lab    /    재생   Isaac Sim RTX    /    유출량   1차 액면 모드 추정',29,LIT,False)
    text(d,104,1001,'공통으로 사전학습 보행기를 사용합니다. 전도 기준은 몸체 높이 49 cm 미만 또는 수직축 내적 0.72 미만입니다.',26,MUTE,False)
    return img

def main(key,label,tag):
    folder=M/label
    index=folder/'verified.json'
    d=json.loads(index.read_text());r=d['input']
    assert d['engine']=='Isaac Sim RTX PathTracing' and r['tag']==tag+'_rt'
    sample=Take(tag)
    assert sample.sha==r['source'] and sample.case==r['id'] and r['sample_hz']==50
    assert r['rigid_poses']==259591 and r['position_error_m']<1.e-6 and r['quaternion_error']<1.e-6
    assert r['dependencies']['V3/Replay/'+r['tag']+'.usdc']==checksum(B/'Replay'/(r['tag']+'.usdc'))
    raw=d['captures'];ids=list(range(0,6037,2));assert [item['tick']for item in raw]==ids
    final=M/(key+'.mp4')
    assert not final.exists()
    out=final.with_suffix('.partial.mp4')
    cmd=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-',
      '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-an','-vcodec','libx264',
      '-pix_fmt','yuv420p','-crf','16','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
      '-threads','4','-preset','fast','-movflags','+faststart',str(out)]
    dst=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    hashes=set()
    for item in raw:
        f=item['tick']
        assert item['file']=='%05d.png'%f and abs(f-item['time_s']*50)<.01
        path=folder/item['file']
        data=path.read_bytes()
        assert hashlib.sha256(data).hexdigest()==item['sha']
        hashes.add(item['sha'])
        img=Image.open(BytesIO(data)).convert('RGB')
        dst.stdin.write(individual(sample,f,img).tobytes())
        if f%500==0:print('FRAME',f,len(hashes),flush=True)
    end=end_card([sample]).tobytes()
    for _ in range(100):dst.stdin.write(end)
    dst.stdin.close()
    assert dst.wait()==0
    frames,seconds=ff.count_frames_and_secs(str(out));assert frames==3119 and abs(seconds-124.76)<.03
    out.replace(final)
    info=dict(engine=d['engine'],spp=d['spp'],samples=ids[::500],span=[0,6036],interval=2,frames=len(ids),final_annotation=100,
              unique_hashes=len(hashes),simulation_hz=50,video_hz=25,original=checksum(index),seconds=seconds,sha=checksum(final),
              sources=[dict(case=r['id'],motion=r['source'],max_position=r['position_error_m'],max_quaternion=r['quaternion_error'])])
    final.with_suffix('.json').write_text(json.dumps(info,indent=1))
    print('VERIFIED',key,info['sha'],info['unique_hashes'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
