"""Encode, then prove video payloads, timestamps, audio levels and alignment before publishing."""
from pathlib import Path
import sys, re, json, subprocess, hashlib
import numpy as np
from assemble_course import FF, B, T, hashfile
D=B/'tmp'/'foley'
sys.path.insert(0,str(D/'lib'))
from scipy import signal as sg
from scipy.io import wavfile
from course_package import film
orig=D/'before'/'202655251_video.mp4'
master=D/'mix.wav'
dest=D/'candidate.mp4'
S=48000
N=S*200
def ff(*args,log='error'):
    p=subprocess.run([str(FF),'-hide_banner','-xerror','-nostdin','-nostats','-v',log,'-y',*map(str,args)],capture_output=True)
    msg=p.stderr.decode('utf-8','replace')
    if p.returncode:raise RuntimeError(msg[-2600:])
    return p.stdout,msg
def formatcheck(f):
    cmd=('-i',f,'-map','0:a:0','-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-')
    log=ff(*cmd,log='info')[1];s=log.split('Summary:')[-1]
    assert '48000 Hz, stereo' in log and '00:03:20.00' in log
    if f!=master:
        assert 'Audio: aac (LC)' in log and log.split('Output #')[0].count('Audio:')==1
    return {k:float(re.search(v+r':\s+([-0-9.]+)',s).group(1)) for k,v in [('lufs','I'),('range','LRA'),('dbtp','Peak')]}
def packet_table(f):
    return ff('-i',f,'-map','0:v:0','-c:v','copy','-f','framehash','-hash','sha256','-')[0]
def mux(g,lim):
    chain=f'volume={g:.2f}dB,aresample=96000,alimiter=limit={lim}:attack=5:release=85:level=false:latency=true,aresample=48000,apad=whole_len={N},atrim=end_sample={N}'
    ff('-i',orig,'-i',master,'-map','0:v:0','-map','1:a:0','-map_metadata','-1','-c:v','copy','-af',chain,'-ar',S,'-ac','2','-c:a','aac','-b:a','224k','-movflags','+faststart','-t','200',dest)
def main():
    info=json.loads(orig.with_suffix('.json').read_text())
    cues=json.loads((D/'cue_check.json').read_text())
    assert hashfile(orig)==info['sha']==cues['sha'] and cues['timeline']==info['timeline']
    test={'input':formatcheck(master)}
    g=-17.5-test['input']['lufs'];limit=.76
    for i in range(3):
        mux(g,limit)
        out=formatcheck(dest)
        print('Pass',i+1,g,limit,out,flush=True)
        if abs(out['lufs']+17.5)<.45 and out['dbtp']<=-1.2:break
        g+=-17.5-out['lufs']
        if out['dbtp']>-1.2:limit=round(limit*10**((-1.65-out['dbtp'])/20),4)
    else:raise ValueError(out)
    test.update(output=out,gain=g,limit=limit)
    t=packet_table(dest);lines=[p for p in t.splitlines() if not p.startswith(b'#')]
    assert len(lines)==5000 and t==packet_table(orig), (len(lines),t[:320])
    test.update(packet_timestamps_and_sha256=hashlib.sha256(t).hexdigest(),video_packets=len(lines))
    y=np.frombuffer(ff('-i',dest,'-map','0:a:0','-vn','-c:a','pcm_f32le','-f','f32le','-')[0],dtype='<f4').reshape(-1,2)
    assert len(y)==N and np.isfinite(y).all() and np.max(np.abs(y))<.96,len(y)
    sr,x=wavfile.read(master,mmap=True)
    assert sr==S and x.shape==y.shape
    rms=lambda z:np.sqrt(np.mean(np.square(z,dtype='f8'),axis=0))
    test['side_rms_db']=(20*np.log10(rms(y))).tolist()
    test['mono_db']=float(20*np.log10(rms(y.mean(axis=1))))
    test['samples']=len(y)
    test['sync']=[]
    for t in (.6,7.51,8.16,26.88,30.14,54.36,57.88,60.22,87.5,114.04,136.18,149,173,183.48,191.86,193.46,199.45):
        k=int(S*t)
        a,b=k-16800,k+16800
        x0=x[a:b].mean(axis=1).astype('f8')
        y0=y[a-4800:b+4800].mean(axis=1).astype('f8')
        lag=int(sg.correlate(y0,x0,mode='valid',method='fft').argmax())-4800
        corr=np.corrcoef(x0,y0[4800+lag:4800+lag+len(x0)])[0,1]
        test['sync'].append([t,lag,round(corr.item(),6)])
        assert abs(lag)<=2 and corr>.91,(t,lag,corr)
    print('Samples',len(y),'dB',test['side_rms_db'],test['mono_db'],'sync range',max(abs(j[1]) for j in test['sync']),min(j[2]for j in test['sync']),flush=True)
    info.update(sha=hashfile(dest),size=dest.stat().st_size)
    dest.with_suffix('.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    film(dest)
    test['sha']=info['sha']
    (D/'sound_qa.json').write_text(json.dumps(test,indent=2))
    print('Verified',info['size'],flush=True)
if __name__=='__main__':main()
