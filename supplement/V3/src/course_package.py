"""Make one clean, matched film and one Korean report the only two archive entries."""
from assemble_course import FF,B,O,T,decode,load,hashfile
import pypdfium2 as pdf
from pathlib import Path
import sys,os,zipfile,shutil,re,json,io,subprocess
def preflight(doc_path):
    check=load(doc_path.with_suffix('.json'))
    assert not check['badrefs'] and all(not v['off'] and v['overflow']<=1 for v in check['pages'])
    x=pdf.PdfDocument(str(doc_path))
    assert len(x)>=8 and len(x)==len(check['pages'])
    bad=re.compile(r'[·•—–→|�]|\b[HB]\d\b|\.py\b|\.json|\.npz|\.usda?|(?<!Three\.js )\b[A-Za-z_]+[0-9]{3,}\b|\d+번 시연|\d+번 환경|SHA.?256|LabTwin|COFFEEBOT|/root|메일|실험 번호',re.I)
    pages=[];folder=B/'tmp'/'reviewed'/doc_path.stem
    folder.mkdir(exist_ok=True,parents=True)
    for i,q in enumerate(x):
        assert max(abs(a-b)for a,b in zip(q.get_size(),(595.276,841.89)))<1.1
        s=q.get_textpage().get_text_bounded().replace('\r','').replace('\n',' ')
        assert len(s)>170 and not bad.search(s),(i+1,[a.group()for a in bad.finditer(s)])
        pages.append(s)
        img=q.render(scale=1.15).to_pil().convert('RGB')
        img.save(folder/('%02d.jpg'%(i+1)),quality=92)
        assert sum(img.convert('L').histogram()[:197])>5200
    x.close();joined=' '.join(pages)
    for phrase in ['202655251','조주민','운반 학습 전','PPO','421','1,024','993','참고 문헌','58 mL','Isaac Lab','종이컵','입자','원두']:
        assert phrase in joined,phrase
    (folder/'text.txt').write_text('\n\n'.join(pages),encoding='utf8')
    print('A4',len(pages),'checked',len(joined),flush=True)
    return len(pages)
def film(f):
    q=load(f.with_suffix('.json'));d=hashfile(f)
    assert q['sha']==d and q['size']==f.stat().st_size and q['fps']==25
    count=0
    for item in q['cuts']:
        a,b=item['sources']
        assert not a['pass_test'] and b['pass_test'] and a['record']==b['record']
        assert item['hz']==50 and item['stride']==2 and item['first_output']==count
        assert len(a['trajectory'])==len(b['trajectory'])==64
        if item['part']=='partdesk':
            assert item['span']==[4200,5230] and abs(a['first']-53.61522)<1.e-4 and b['first']==58
        elif item['span'][0]!=0:assert a['first']==b['first']>0
        count+=1+(item['span'][1]-item['span'][0])//2
        assert count==item['end_output']+1
    assert count==q['frames'] and any(x['span']==[0,6036] for x in q['cuts'])
    log=decode(f,d)
    assert log['frames']==count and abs(log['seconds']-q['seconds'])<.08
    stream=subprocess.run([str(FF),'-hide_banner','-i',str(f)],capture_output=True).stderr.decode(errors='replace')
    assert '1920x1080' in stream and '25 fps' in stream and 'h264' in stream and 'yuv420p' in stream and stream.count('Video:')==1
    print('MP4',count,log['seconds'],d,flush=True)
    return q
def keep(old):
    if old.exists():
        archive=B/'tmp'/'archive';archive.mkdir(exist_ok=True)
        name=archive/(old.stem+'_'+hashfile(old)[:12]+old.suffix)
        if not name.is_file():shutil.copy2(old,name)
        assert hashfile(name)==hashfile(old)
def replace(src,dst):
    if dst.exists() and hashfile(src)==hashfile(dst):return
    keep(dst)
    tmp=dst.with_suffix(dst.suffix+'.new')
    shutil.copy2(src,tmp)
    assert hashfile(tmp)==hashfile(src)
    os.replace(tmp,dst)
def main():
    final='--final' in sys.argv
    review='--review' in sys.argv
    report=O/'pdf'/('report.pdf' if final else 'masterReview.pdf' if review else 'safeReport.pdf')
    video=B/'movies'/('202655251_video.mp4' if final or review else 'saved_pair.mp4')
    count=preflight(report); proof=film(video)
    if final or review:
        assert [p['part'] for p in proof['cuts']]==['opening','machine','wet','door','desk']
        assert count>=20
    archive=(T if final else O/'verified')/'202655251_hw2.zip'
    entries={'202655251_report.pdf':report,'202655251_video.mp4':video}
    tmp=archive.with_suffix('.checked.zip')
    keep(archive)
    with zipfile.ZipFile(tmp,'w',allowZip64=True)as z:
        for k,v in entries.items():z.write(v,k,compress_type=zipfile.ZIP_STORED if k.endswith('mp4') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp)as z:
        assert z.testzip() is None
        assert z.namelist()==list(entries)
        for k,v in entries.items():assert hashfile(z.read(k))==hashfile(v)
    os.replace(tmp,archive)
    if final or review:
        replace(video,T/'Videos/202655251_video.mp4')
    if final:
        replace(archive,O/'verified'/archive.name)
    print('RELEASE',archive,archive.stat().st_size,hashfile(archive),flush=True)
if __name__=='__main__':main()
