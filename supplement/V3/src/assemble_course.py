"""Build a self-contained submission from approved recordings. No source video, scans or environment data."""
from pathlib import Path
import sys, io, os, time, json, csv, re, subprocess, zipfile, hashlib, html, argparse
import pypdfium2 as pdf
B=Path(__file__).resolve().parents[1]; O=B/'output'; T=B.parent; W=T/'Videos/06_Contact_RL'
FF=next((T/'.reconstruction/Lib/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
FULL='01_Paper_Before 02_Paper_After 03_Paper_Pair'.split()
EVENTS='04_Bean_Check 05_WetTurn47 06_Entry14 07_Chair11 08_Drop27'.split()
SOLO='25_Door_Before 26_Door_After 27_Chair_Before 28_Chair_After'.split()
SECOND='21_Runner_Before 22_Runner_After 23_Runner_Pair 24_RunnerNav'.split()
BASE='07_Wet_23 08_Fluid14 09_Fluid28 12_Release'.split()
CAPTIONS={
 '00':'한 잔을 배달하는 과정과 실패 사례를 여러 시연에서 발췌했다.',
 '01':'방향을 바꾸는 행인과 젖은 바닥이 있는 47번 환경이다. 과제 정책을 학습하기 전이다.',
 '02':'01과 같은 위치와 목표에서 과제 정책을 학습한 뒤 실행했다.',
 '03':'01과 02를 같은 시각에 나란히 비교한다.',
 '04':'47번의 원두가 부족한 경우와 충분한 경우를 비교한다. 덮개와 측정 동작은 느리게 표시한다.',
 '05':'47번에서 주행 정책만 바꿔 다시 비교한다. 같은 양을 추출한 뒤의 차이가 보인다.',
 '06':'14번의 문 앞에서 두 방향으로 사람이 지날 때 주행을 비교한다.',
 '07':'11번에서 사람이 의자를 뒤로 미는 구간을 비교한다.',
 '08':'학습 후의 실패다. 27번에서 의자에 닿아 종이컵을 떨어뜨렸다.',
 '14':'같은 물리 기록에서 문 앞을 두 시점으로 관찰한다.',
 '21':'뛰어오는 사람과 젖은 바닥이 있는 28번 환경에서 과제 학습 전을 기록했다.',
 '22':'21과 같은 위치와 목표에서 과제 학습 후를 기록했다.',
 '23':'21과 22를 같은 시각에 나란히 비교한다.',
 '24':'28번에서 추출 정책을 고정하고 주행만 비교한다.',
 '25':'14번의 문 앞 양방향 교차 구간이다. 주행 학습 전이다.',
 '26':'14번의 같은 교차 구간을 주행 학습 후에 지났다.',
 '27':'11번의 의자가 움직이는 구간이다. 주행 학습 전이다.',
 '28':'11번의 같은 의자 구간을 주행 학습 후에 지났다.'}
def hashfile(p):
    if isinstance(p,bytes):return hashlib.sha256(p).hexdigest()
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def validate_pdf(p):
    document=pdf.PdfDocument(str(p));pages=len(document); full=[]
    assert pages>=8
    for i in range(pages):
        q=document[i]
        assert all(abs(a-b)<1.1 for a,b in zip(q.get_size(),(595.276,841.89)))
        s=q.get_textpage().get_text_range()
        assert len(s)>180 and '\ufffd' not in s,(i+1,len(s))
        full.append(s)
        im=q.render(scale=.42).to_pil().convert('L')
        h=im.histogram()
        assert sum(h[:195])>450
    assert all(k in '\n'.join(full) for k in ['202655251','조주민','993','주행 학습 전','PPO','1,024','421','참고'])
    document.close()
    print('A4',pages,hashfile(p),flush=True)
    return pages
def decode(file,digest):
    cache=B/'tmp'/'decode';cache.mkdir(exist_ok=True)
    receipt=cache/(digest+'.json')
    if receipt.exists():return load(receipt)
    cmd=[str(FF),'-v','error','-xerror','-nostdin','-threads','3','-i',str(file),'-map','0:v:0','-an','-progress','pipe:1','-nostats','-f','null','-']
    res=subprocess.run(cmd,capture_output=True,check=True)
    assert not res.stderr,res.stderr.decode(errors='ignore')
    values=dict(q.split('=',1) for q in res.stdout.decode().splitlines() if '=' in q)
    assert values['progress']=='end'
    stat={'seconds':int(values['out_time_us'])*1e-6,'frames':int(values['frame'])}
    assert stat['frames']>40 and stat['seconds']>1.
    receipt.write_text(json.dumps(stat),encoding='utf8')
    print('DECODE',file.stem,stat['frames'],flush=True)
    return stat
def text_guide(complete,pages,files):
    title='피지컬 AI 2 기말 프로젝트  |  202655251 조주민'
    msg=[title,'커피 한 잔을 옮기는 법','',f'202655251_report.pdf는 A4 {pages}쪽이다. ZIP 전체를 풀고 START.html을 열면 인터넷 연결 없이 영상을 선택하고 실험 결과를 살펴볼 수 있다. PDF와 MP4는 개별 파일로도 열 수 있다.','',
    '영상 안내','03에서 47번의 학습 전후를 비교할 수 있다. 01과 02는 각각 전체 기록이다.'+
    (' 28번의 같은 비교는 21~23에 있다.' if complete else ''),'04에서 원두 점검을, 05~07에서 주행만 바꾼 결과를 볼 수 있다. 08은 학습 후 실제로 컵을 떨어뜨린 사례다. 25~28은 14번과 11번의 같은 구간을 주행 학습 전후로 나눠 기록했다.','']
    for k,v in files.items():
        msg.append(k+'   '+v['note'])
    msg+=['','판정과 자료','H2는 원두를 확인하는 종이컵 실험이다. Videos/Basic은 보고서 앞부분에서 다루는 기본 컵 실험이다. 시연 48건과 독립 시험 1,024건은 서로 다르다. 각 비교 안에서는 출발 조건과 목표가 같다.',
       'NVIDIA의 보행 정책, 역기구학, 공통 경로와 커피머신 절차는 학습 전후에 공통이다. 주행만 바꾸는 비교에서는 종이컵 조작과 착지도 고정했다. 물체의 궤적은 Isaac Lab과 Isaac Sim의 물리 실행 기록이다. 영상은 저장한 움직임을 Blender Cycles로 그렸으며 영상 자막으로 시간과 상태를 표시했다. 액면과 입자 영상에는 별도 계산 시각화가 들어 있다.',
       'Evidence/episodes.csv는 독립 시험의 쌍별 결과다. conditions.csv는 상황 생성 변수이며 id로 연결한다. before는 과제 학습 전, pre는 주행 학습 전, warm은 기본 주행, single은 단일 상황 학습, blind는 주변 입력을 제거한 B, mix는 복합 상황 학습 B다.',
       'success는 통과, station은 추출·파지, contact는 이동체와의 접촉, fall은 전도, drop은 낙하를 뜻한다. 1은 해당, 0은 미해당이다. 추출 실패는 배달 실패다. coffee_loss_ml은 모형의 실시간 커피 손실량이고, arrival은 운반 시작 후 정렬 시각(초)이다. first_hit 등 첫 사건은 50 Hz 프레임 번호이며 -1은 사건이 없음을 뜻한다.',
       '저작물과 참고 자료의 용도는 보고서 끝의 출처를 참조한다. 실물 연구실의 원본 촬영 자료와 3차원 스캔은 배포 파일에 포함하지 않았다. SHA256SUMS.txt로 압축 내부 파일의 무결성을 확인할 수 있다.']
    if complete:msg+=['mix_coarse_loss_ml, mix_standard_loss_ml, mix_fine_loss_ml은 각각 3.55, 2.75, 2.10 mm 간격의 입자 재계산 결과다.']
    return '\r\n'.join(msg)+'\r\n'
def bundle(complete):
    folder=T if complete else O/'verified'
    folder.mkdir(exist_ok=True,parents=True)
    zipname=folder/'202655251_hw2.zip'
    temp=zipname.with_suffix('.building')
    table=O/('exhibit' if complete else 'casebook')
    report=O/'pdf'/('report.pdf' if complete else 'verified.pdf')
    pages=validate_pdf(report)
    sources=load(table/'source.json')
    assert sources['table']==hashfile(table/'episodes.csv') and sources['cases']==hashfile(table/'conditions.csv')
    rows=list(csv.DictReader((table/'episodes.csv').read_text(encoding='utf-8-sig').splitlines()))
    assert len(rows)==len(set(r['id']for r in rows))==1024
    assert [sum(int(r[k+'_success'])for r in rows)for k in ('before','pre','warm','single','blind','mix')]==[0,132,882,829,987,993]
    assert all(len([r for r in rows if int(r['family_no'])==k])==64 for k in range(16))
    media={};catalog=load(T/'Videos/catalog.json');files={'202655251_report.pdf':report}
    video_list=(['00_One_Cup']if complete else [])+FULL+EVENTS+(['14_Two_Cameras']+SECOND if complete else [])+SOLO+BASE
    for n in video_list:
        video=W/(n+'.mp4');c=catalog['06_Contact_RL/'+video.name]
        f=hashfile(video);proof=load(B/'movies'/(n+'.json'))
        assert c['sha256']==f and proof['sha']==f,n
        stats=decode(video,f)
        assert abs(c['duration']-stats['seconds'])<.16
        assert abs(proof.get('seconds',stats['seconds'])-stats['seconds'])<.16
        if n in FULL+SECOND[:3]:
            assert stats['frames']==3119 and proof['span']==[0,6036] and proof['simulation_hz']==50
            assert proof['interval']==2
            assert all(s['case']==(36073100047 if n in FULL else 36073100028) and s['max_position']<1e-6 for s in proof['sources'])
        path='Videos/'+('Basic/' if n in BASE else '')+video.name
        files[path]=video
        note=CAPTIONS[n[:2]] if n not in BASE else '기본 컵 실험 · '+c['title']
        media[path]=dict(note=note,title=c['title'],sha256=f,**stats)
    for name in ['episodes.csv','conditions.csv','source.json']:
        files['Evidence/'+name]=table/name
    files['Evidence/recordings.json']=json.dumps(media,indent=2,ensure_ascii=False).encode()
    files['README.txt']=text_guide(complete,pages,media).encode('utf-8-sig')
    data=json.dumps(dict(media=media,rows=rows,pages=pages,final=complete),ensure_ascii=False,separators=(',',':'))
    html=(B/'src/submit.html').read_text(encoding='utf8').replace('/*DATA*/',data)
    files['START.html']=html.encode('utf8')
    if complete:
        for path in advanced():files['Evidence/'+path.name]=path
    digests={k:hashfile(v) for k,v in files.items()}
    files['SHA256SUMS.txt']=''.join(h+'  '+n+'\n' for n,h in digests.items()).encode('ascii')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        for key,path in files.items():
            assert key.isascii() and not key.startswith('/') and '..'not in key
            if isinstance(path,bytes):z.writestr(key,path)
            else:z.write(path,key,compress_type=zipfile.ZIP_STORED if path.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp)as z:
        assert z.testzip()is None and len(z.namelist())==len(files)
        for key,value in digests.items():assert hashfile(z.read(key))==value,key
    temp.replace(zipname)
    stamp={'bytes':zipname.stat().st_size,'digest':hashfile(zipname),'count':len(files),'videos':len(video_list),'pages':pages}
    (B/'tmp'/('sealed_'+('final' if complete else 'verified')+'.json')).write_text(json.dumps(stamp,indent=1))
    print('VALIDATED',stamp,zipname)
def advanced():return []
if __name__=='__main__':
    if sys.argv[1]=='decode':
        for n in FULL+EVENTS+SOLO+BASE:
            f=W/(n+'.mp4');decode(f,hashfile(f))
    else:
        assert sys.argv[1] in ['verified','final']
        bundle(sys.argv[1]=='final')
