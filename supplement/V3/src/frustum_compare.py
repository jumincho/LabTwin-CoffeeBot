"""Time-aligned, verified handoff from two H2 motion records to the independent liquid check."""
from frustum_view import *
def draw(u,v,f,lo,hi):
    img=Image.new('RGB',(1920,1080),CAM);d=ImageDraw.Draw(img)
    text(d,51,62,'같은 64 mL를 들고 출발한 두 로봇',43)
    text(d,1867,62,'방향 전환과 젖은 바닥    /    47번     '+stamp(f*.02),28,MUTE,False,'rm')
    line(d,51,111,1869)
    for ix,trace in enumerate([u,v]):
        t=trace.t;x=51+944*ix;y=169;j=f-trace.m
        chip(d,x,y,'주행 학습 전' if not ix else '주행 학습 후',t.color,27)
        msg,tone=t.event(f);text(d,x+874,y,msg,28,tone,True,'rm')
        img.paste(trace.picture(f).resize((570,399),Image.Resampling.LANCZOS),(x,226))
        img.paste(glass(raw=trace.p[j//2],w=303,h=399,up=3),(x+579,226))
        text(d,x,664,'경과 시각  '+stamp(f*.02),23,MUTE,False)
        text(d,x+873,664,f'입자 {trace.remaining[j]:,} / {trace.start:,}개',24,MUTE,False,'rm')
        text(d,x,721,'실시간 유출  '+asml(trace.main[j]),28,MINT)
        text(d,x+873,721,'입자 유출  '+asml(trace.loss['standard'][j]),28,SKY,True,'rm')
        trace.curve(d,lo-trace.m,hi-trace.m+1,j,x,825,867,123)
    line(d,50,988,1867)
    text(d,51,1031,'H2    실시간 액면 추정     /     PBF    입자 간격 2.75 mm     /     200 Hz 컵 자세로 따로 계산한 입자입니다.',23,MUTE,False)
    text(d,1867,1031,'컵 기준 좌표    ·    1.0×',23,LIT,True,'rm')
    return img
def make(still=False):
    x=Trace('pp47','TaperBefore','PapNav47');y=Trace('pt47','TaperAfter','PapHot47')
    paired(x.t,y.t)
    x.axis=y.axis=75.
    assert x.t.case==y.t.case==36073100047 and x.t.h['filled_ml']==y.t.h['filled_ml']==64.
    assert all((trace.t.h['station'] and trace.t.paper) for trace in [x,y])
    lo,hi=3160,4140
    if still:
        for f in [3500,3726,3744,3760,3892,4070]:
            draw(x,y,f,lo,hi).save(B/'tmp'/('fcompare_'+str(f)+'.jpg'),quality=94)
        return
    dest=M/'20_Paper_Liquid.mp4'
    assert not dest.exists()
    tmp=dest.with_suffix('.partial.mp4')
    args=[ff.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-',
        '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-an','-vcodec','libx264',
        '-pix_fmt','yuv420p','-crf','15','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
        '-threads','4','-preset','fast','-movflags','+faststart',str(tmp)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    for f in range(lo,hi+1,2):
        proc.stdin.write(draw(x,y,f,lo,hi).tobytes())
        if not f%100:print('FRAME',f,flush=True)
    proc.stdin.close();assert proc.wait()==0
    count,duration=ff.count_frames_and_secs(str(tmp))
    assert count==491 and abs(duration-19.64)<.03
    tmp.replace(dest)
    report=dict(case=x.t.case,source_hashes=[t.checks for t in (x,y)],span=[lo,hi],sim_hz=50,physical_hz=200,video_hz=25,
                frames=count,seconds=duration,sha=checksum(dest),particle_spacing_mm=2.75,cubature='one way')
    dest.with_suffix('.json').write_text(json.dumps(report,indent=1,ensure_ascii=False))
    print('VERIFIED',dest.name,count,duration,report['sha'],flush=True)
if __name__=='__main__':make('still'in sys.argv)
