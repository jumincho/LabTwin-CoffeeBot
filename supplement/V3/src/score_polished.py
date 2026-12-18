"""Render an effects track only. Times refer to the original 50 Hz motion records."""
from pathlib import Path
import json, hashlib, math, subprocess, collections, sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tmp/foley/lib'))
from scipy import signal as sg, ndimage as nd
from scipy.io import wavfile
from assemble_course import FF, B, T
D=B/'tmp/foley'; R=B/'records'; S=48000
orig=D/'before'
meta=json.loads((orig/'202655251_video.json').read_text())
assert meta['frames']==5000 and meta['fps']==25 and meta['seconds']==200
rec=np.load(D/'field.npy',mmap_mode='r')
lib=dict(np.load(D/'foley.npz'))
voice=np.load(D/'voice.npy')
external=dict(np.load(D/'fx2.npz'))
rng=np.random.default_rng(839102)
N=round(S*meta['seconds'])
mix=np.zeros((N,2),'f')
cues=[];raw_cuts=[];sounds=collections.Counter()
def sam(t):return round(S*float(t))
def clock(t):return (np.arange(t if isinstance(t,int) else sam(t))/S)
def gain(db):return 10.**(db/20)
def rms(x):return np.sqrt(np.mean(np.square(x,dtype='f8'))+1e-18)
def norm(x):return x/rms(x)
def band(x,lo=70,hi=12000,order=2):
    return sg.sosfilt(sg.butter(order,[lo,hi],fs=S,btype='bandpass',output='sos'),x).astype('f')
def ramp(x,attack=.002,release=.025):
    x=np.array(x,'f',copy=True)
    for n,q in [(sam(attack),x),(sam(release),x[::-1])]:
        n=min(n,len(x))
        if n>0:q[:n]*=(.5-.5*np.cos(np.linspace(0,np.pi,n)))
    return x
def regions(v,n=1):
    i=np.flatnonzero(v)
    return [(int(q[0]),int(q[-1]))for q in np.split(i,np.where(np.diff(i)>n)[0]+1)if len(q)]
def peaknorm(x):
    # Relative sound-pressure control by the loudest 48 ms block; attenuate sharp digital transients.
    x=np.asarray(x,'f')
    a=max(1,min(len(x),2304))
    blocks=np.add.reduceat(x.astype('f8')**2,np.arange(0,len(x),a))
    den=max(np.sqrt(max(blocks)/a),max(abs(x.min()),abs(x.max()))/5.4,1.e-7)
    return np.tanh(x/(den*4.2))*4.2
def noise(n,low,high):return norm(band(rng.normal(size=n),low,high))
def interp(v,n):return np.interp(np.arange(n)*50./S,np.arange(len(v)),v)
def warp(x,k):
    if abs(k-1.)<.0001:return x.copy()
    return np.interp(np.arange(0,len(x)-1,k),np.arange(len(x)),x).astype('f')
def raw(a,b,lo=135,hi=11700,k=1,fade=.02):
    # Only foreground sounds from the user's own machine. Exclude the potential speech ranges.
    v=float(voice[max(0,int(a/.032)-3):int(b/.032)+4].max())
    assert v<.16,(a,b,v)
    raw_cuts.append([a,b,round(v,4)])
    return ramp(warp(band(rec[sam(a):sam(b)].mean(1),lo,hi),k),min(fade,.028),fade)
def sample(name,speed=1.,lo=65,hi=12000,dur=None):
    sounds[name]+=1
    x=band(warp(lib[name],speed),lo,hi)
    if dur:x=x[:sam(dur)]
    return ramp(x,.00032,min(.052,len(x)*.19/S))
def pick(base):
    names=sorted(k for k in lib if k.startswith(base))
    return names[int(rng.integers(len(names)))]
def field(key,a,b,k=1,lo=80,hi=10000):
    sounds[key]+=1
    wave=warp(external[key][sam(a):sam(b)],k)
    return ramp(band(wave,lo,hi),.0015,min(.048,len(wave)/S*.24))
def stepfx(k,lo,hi):
    a=float(rng.choice([.71,1.40,1.77,2.11,2.46,2.81,3.16,3.52,4.23,4.59,4.95,5.31,5.66,6.01]))
    return field('0514',a,a+.25,k,lo,hi)
def ring(dur,freq,fall,brightness=.32):
    t=clock(float(dur))
    y=np.sin(2*np.pi*freq*t)+brightness*np.sin(2*np.pi*freq*2.04*t)*np.exp(-t*11)
    return ramp(y*np.exp(-t/fall),.0014,.015)
def thump(freq=92.,dur=.23,life=.048):
    t=clock(dur)
    return ramp((np.sin(2*np.pi*(freq*t+.97*(1-np.exp(-t*60))))+.11*noise(len(t),96,670))*np.exp(-t/life),.0016,.018)
def scatter(seconds,freq=1200,intensity=95):
    # Discrete, damped bubble modes, kept below the splash transients.
    n=sam(seconds);y=np.zeros(n)
    for j in range(int(seconds*intensity)):
        pos=int(rng.beta(1.1,1.64)*n);t=clock(.034)
        f=freq*np.exp(rng.normal(0.,.58)).clip(.42,4.)
        b=np.sin(2*np.pi*f*t*(1+3.5*t))*np.exp(-t*rng.uniform(117,360))
        z=min(n-pos,len(t));y[pos:pos+z]+=b[:z]*rng.uniform(.1,.85)
    return ramp(band(y,320,6200),.005,.034)
def add(t,x,db,pan,label,pin=False):
    pan=float(np.clip(pan,-.88,.88))
    x=peaknorm(x)*gain(db)
    begin=sam(t)
    if pin:
        # Align the onset of the hit rather than the beginning of file padding.
        i=np.flatnonzero(abs(x)>np.max(abs(x))*.13)
        if len(i):begin-=min(i[0],sam(.095))
    theta=(pan+1)*np.pi*.25
    for ch,coef in enumerate((np.cos(theta),np.sin(theta))):
        u=begin+max(0,round((1-2*ch)*pan*.00042*S))
        offset=max(0,-u);v=min(len(x),N-u)
        if v>offset:mix[u+offset:u+v,ch]+=x[offset:v]*coef
    cues.append([round(t,5),label,round(db,3),round(pan,3)])
def legs(tag,side,take,a,b,t0):
    # Subtle electric drive noise follows ankle speed relative to the pelvis.
    d=take['body'][a:b+1,:,:3].astype('f8')
    delta=d[:,24:26]-d[:,0,None]
    sp=np.sqrt(np.mean(np.sum((np.gradient(delta,axis=0)*50)**2,axis=-1),axis=1))
    act=nd.gaussian_filter1d(sp,1.3)
    envelope=np.clip((act-.082)/.98,0,1.13)**.77*np.clip((d[:,0,2]-.43)/.23,0,1)
    envelope*=np.clip((np.arange(a,b+1)-2760)/26,0,1)
    n=sam((b-a+2)/50.)
    if np.max(envelope)>.025:
        # Use independent excitation to keep all of the original trigger choices stable.
        gen=np.random.default_rng(sum(ord(c)*j for j,c in enumerate(tag,1))+a)
        env=interp(envelope,n)
        freq=interp(178+np.clip(act,0,1.2)*116,n)*(1.+.023*side)
        phase=np.cumsum(freq)*(2*np.pi/S)
        sheen=norm(band(gen.standard_normal(n),355,1430))
        brush=norm(band(gen.standard_normal(n),1040,3510))
        x=(.31*np.sin(phase)+.12*np.sin(phase*2.0)+.86*sheen+.16*brush)*env
        add(t0,ramp(x,.096,.125),-46.5+20.*np.log10(min(1.,envelope.max())),side*.54,'leg motors')
def roomtone():
    # Match the two quiet parts of the real room spectrum without replaying conversations.
    def colour(x):
        f,z=sg.welch(x,fs=S,nperseg=8192)
        v=nd.gaussian_filter1d(np.log(z+1e-16),2.1)
        target=np.exp(.5*(v-v.max()))
        target*=(1-np.exp(-(f/160.)**3))*np.exp(-(f/8600.)**2)
        target[0]=0
        return sg.firwin2(1537,f,target,fs=S)
    for start,stop,x in [(29.85,37.90,0),(89.2,95.15,1)]:
        ir=colour(rec[sam(start):sam(stop),x])
        tone=lambda:norm(sg.oaconvolve(rng.standard_normal(N,dtype='f'),ir.astype('f'),mode='same'))
        center=tone()
        for ch in (0,1):
            env=np.interp(np.arange(N)/S,[0,10,12,34,57,66,80,101,116,130,131,160,193,200],
                ([-44,-44,-39,-40,-39,-40,-45,-46,-47,-46,-44,-45,-47,-47] if x==0 else
                 [-41,-42,-47,-47,-46,-47,-42,-41,-39,-39,-42,-41,-40,-40]))
            mix[:,ch]+=(center*.70+tone()*.67)*gain(env-7.7)
    for ch in (0,1):
        t=clock(N)
        mix[:,ch]+=gain(-61)*np.sin(2*np.pi*119.986*t+.34*ch+.25*np.sin(t*.51))
        mix[:,ch]+=gain(-62)*np.sin(2*np.pi*239.9*t+.23*ch+.18*np.sin(t*.81))
def mechanism(tag,side,take,a,b,t0):
    # A varying motor whine and a wider friction band follow arm and jaw velocities.
    p=take['body'][a:b+1,:,:3].astype('f8')
    jaw=(p[:,37]+p[:,38])*.5
    base=p[:,0];elbow=p[:,23]
    ease=lambda v,k:nd.gaussian_filter1d(v.astype('f8'),k)
    v=lambda w:np.linalg.norm(np.gradient(w,axis=0),axis=1)*50.
    width=np.linalg.norm(p[:,37]-p[:,38],axis=1)
    sp=ease(v(jaw-base)*.69+.31*v(elbow-base),2.25)
    jawsp=ease(abs(np.gradient(width))*50,1.55)
    ticks=np.arange(a,b+1)
    att=np.interp(ticks,[0,2670,2800,3000,5010,5060,5310,5400,6036],[1,1,1,.21,.21,.76,.86,.29,.15])
    att*=np.clip((base[:,2]-.33)/.3,0,1)
    amp=np.clip((sp-.012)/.32,0,1.)**.67*att
    for typ,frequency,env,level in [('arm',156+340*np.minimum(sp,.65),amp,-35.7),('grip',392+375*jawsp.clip(0,.2),att*np.clip(jawsp/.12,0,1),-35.4)]:
        n=sam((b-a+2)/50.)
        t=clock(n)
        hz=interp(frequency,n)*(1.+.005*np.sin(27*t+side))*(1.+side*.012)
        phase=np.cumsum(hz)*2*np.pi/S+rng.uniform(0,6.2)
        tooth=np.sin(phase)+.31*np.sin(phase*2.003)+.13*np.sin(phase*4.13)
        envwave=interp(env,n)
        if envwave.max()<.03:continue
        x=(.48*tooth+.38*noise(n,490,1290)+.155*noise(n,1400,4850))*envwave
        add(t0,ramp(x,.055,.105),level+20*np.log10(min(1.,envwave.max())),side*.51,typ)
def machine(take):
    pan=.58
    put=lambda k,x,db,l,p=pan,**kw:add(10.16+k/50.,x,db,p,l,**kw)
    # Both hands make the first two movements. The untrained controller misses the power threshold.
    width=np.linalg.norm(take['body'][:,37,:3]-take['body'][:,38,:3],axis=1)
    for low,high in regions((abs(np.gradient(width))*50>.03)&(np.arange(len(width))<2777),4):
        if high-low<2:continue
        dur=min((high-low+2)/50,.72)
        v=rng.uniform(.46,.67)
        clip=field('2931',.075,.075+dur*v,v,135,2940)
        put(low,ramp(clip,.024,.048),-36.+rng.uniform(-1.,1.),'finger motor',.16 if low<830 else pan)
    for n,(j,k) in enumerate([(141,348),(505,689),(1215,1360),(1517,1724),(1881,2064),(2688,None)]):
        p=.04 if n<2 else pan
        start=[13.235,15.59,13.268,15.614,13.235,15.61][n]
        put(j,raw(start,start+.24,500,7800,rng.uniform(.8,1.22)), -31,'paper',p)
        put(j,sample(pick('impactGeneric_light'),1.29,390,2900),-34.6,'catch',p,pin=True)
        put(j+1,sample(pick('cloth'),1.69,500,7200,.16),-32,'paper squeeze',p)
        if k:
            tray=n in [1,4]
            put(k,sample(pick('impactWood_light'),1.3 if tray else 1.06,120,3300),-28.7,'set cup',p,pin=True)
            if tray:put(k,sample('impactMetal_light_002',.78,320,2350),-36.5,'drip tray',p,pin=True)
            put(k+2,raw(69.942,70.14,350,7200,1+.08*n,fade=.016),-32,'cup rim',p)
    for ix,k in enumerate((836,2210,2297,2384)):
        assert take['status'][k,0]>take['status'][k-1,0]
        switch=[.225,.81,1.86,2.855][ix]
        put(k,field('0036',switch,switch+.135,1.13-.046*ix,330,8700), -26.6,'control panel',pin=True)
        if ix==0:put(k,raw(16.819,17.066,270,7200,1.04),-31,'power',pin=True)
        else:put(k+2,raw(72.575,72.799,840,7000,1.024-.014*ix),-33,'trace',pin=True)
        put(k,sample('click_001',1.12,370,6230),-33,'button',pin=True)
        put(k+1,ring(.098,944 if k!=2384 else 1062,.034,.14),-34.3,'panel tone')
        put(k+20,sample('click_002',.92,240,5200),-36,'key return')
    put(836,sample('click_005',1.12,285,5100),-31.5,'missed press',-.58,pin=True)
    put(838,raw(47.735,49.4,94,7000,1.025,.052),-24.7,'rinse pump')
    put(844,raw(49.285,50.905,560,10200,1.067,.062),-23,'rinse water')
    put(856,scatter(1.13,1650,184),-32,'bubbles')
    put(913,raw(50.56,51.29,490,12100,.94,.12),-28.5,'rinse tail')
    put(920,raw(61.13,61.54,300,9900),-34,'drops')
    put(927,field('1384',.11,.41,1.17,380,8400),-33,'last drop')
    put(986,sample('cloth2',1.12,590,5200),-34,'fingertip')
    for k,v,db in [(999,1.04,-33.4),(1046,.92,-32.4)]:
        put(k,sample('switch_002',v,150,5200,.265),db,'lid rail',pin=True)
        put(k,raw(26.31,26.61,340,7600,v,fade=.055),-28.5,'hopper latch')
        put(k,sample('cloth4',1.09,270,6200,.24),-27,'lid slide')
    put(1005,sample('impactGeneric_light_001',.83,280,4880),-26,'lid open',pin=True)
    put(1055,thump(207,.125,.026),-26.5,'lid close')
    # The recorded grind and valve close are condensed into the simulated cycle.
    put(2386,raw(75.47,76.26,99,11200,1.09,.115),-23.7,'grinder')
    put(2416,raw(81.77,82.28,135,7200,1.07,.092),-24.6,'grinder stop')
    put(2395,raw(103.02,106.26,84,9600,1.055,.13),-26.2,'extraction pump')
    put(2395,raw(106.72,110.51,555,12100,1.215,.155),-24.8,'espresso')
    put(2420,scatter(2.50,1080,123),-32,'pour')
    put(2537,raw(117.9,118.79,105,10200,1,.19),-26.5,'pressure release')
    put(2561,field('1384',4.40,4.81,.95,560,8600),-34,'drip')
    put(2744,raw(124.16,124.52,380,9600,1.08,.047),-30,'cup lift')

def locomotion(tag,side,d,a,b,start):
    stamp=lambda i:start+(i-a)*.02
    p=side*.54
    put=lambda k,x,v,label,pan=p,**kw:add(stamp(k),x,v,pan,label,**kw)
    # Require a real flight phase, followed by force in the first grounded samples.
    previous=-100
    et=[]
    for j in range(2):
        foot=d['foot'][:,j,2]
        height=d['body'][:,24+j,2]
        for i,r in regions((height>.046)&(foot<10),1):
            if r-i<1 or r<a-1 or i>b or i<2776:continue
            q=np.flatnonzero(foot[r+1:r+5]>40)
            if len(q)==0:continue
            k=r+1+int(q[0])
            if k<a or k>b or d['body'][k,0,2]<.49:continue
            amp=np.clip(np.max(foot[k:k+3])/600.,.40,1.65)
            et.append((k,j,amp))
    for k,j,amp in sorted(et):
        if k-previous<5:continue
        previous=k
        pace=np.linalg.norm(d['body'][min(6036,k+12),0,:2]-d['body'][max(0,k-12),0,:2])/.48
        spin=float(np.interp(pace,[.0,.028,.12,.25,.5],[-19.,-16.,-6.2,-1.4,.0]))
        if k<2990:spin=max(spin,-10.)
        multiple=.7 if tag.startswith('pt')and k>3900 else 0.
        if tag=='pt28'and k>3925:multiple=2.
        # Let shuffle contacts stay audible without masking the motor or the people nearby.
        impact=np.clip((d['body'][k-3,24+j,2]-d['body'][k,24+j,2])/.06,.14,1.32)
        weight=11.*np.log10(amp)+6.*np.log10(impact/.84)
        force=-37.45+spin+multiple+np.clip(weight,-8.,2.6)+rng.uniform(-1.55,1.15)
        pan=p+.045*(2*j-1);vel=(.90 if j else 1.03)*rng.uniform(.92,1.09)
        put(k,sample(pick('footstep_concrete'),vel,139,3860),force-1.35,'robot step',pan,pin=True)
        put(k,stepfx(vel*1.11,224,4600),force-2.45,'ankle',pan,pin=True)
        if (amp>1.05 or pace>.33) and rng.uniform()<.46:
            put(k,sample('tick_001',vel*.85,390,2950),force-10,'joint',pan,pin=True)
        if amp>1.1:put(k,thump(99*vel,.097,.024),force-6.5,'sole',pan)
    # The two visible falls have different timings and impact strengths.
    fall=int(d['first_fall'])
    if a<=fall<=b:
        k=int(np.flatnonzero(d['body'][:,0,2]<.25)[0])
        put(fall, sample('cloth1',1.25,150,4100,.26),-24,'slide')
        put(k,thump(73,.43,.091),-14.6,'body to floor')
        put(k,sample('impactSoft_heavy_000',1.14,57,3300),-19.6,'landing',pin=True)
        put(k+1,sample('impactMetal_medium_003',.78,135,3960),-27.5,'robot casing',pin=True)
        put(k+5,sample('impactGeneric_light_002',.66,120,5740),-22.8,'rebound',pin=True)
        put(k+11,sample('impactMetal_light_001',.78,140,4600),-29,'rebound',pin=True)
    # No inferred floor hit for a cup if there is no contact record.
    hits=[j for j in [int(d['first_hit'])] if a<=j<=b]
    if tag=='pp11':
        j=int(np.flatnonzero(d['hazard'][:,2]>1.)[0]);assert j==4754;hits.append(j)
    for n,k in enumerate(hits):
        put(k-2,sample('cloth3',1.3,300,4900),-25,'fabric')
        put(k,thump(87+n*20,.26,.058),-18.8,'chair collision' if n else 'pedestrian collision')
        put(k,sample('impactSoft_medium_001',1.22,80,5100),-21.4,'bump',pin=True)
        put(k+1,sample('impactMetal_medium_002',.86,180,4950),-29.4,'casing',pin=True)
        if n:put(k+1,sample('impactWood_light_001',.68,120,2600),-22,'armrest',pin=True)
    spilled=d['fluid'][:,6]
    events=regions((np.diff(spilled,prepend=spilled[0])>.001),14)
    for k,r in events:
        if not(a<=k<=b):continue
        volume=spilled[min(r,b)]-spilled[k-1]
        if volume<.15:continue
        # The left cup may empty during the fall. A small dribble is much quieter than a cupful.
        vol=min(1.,float(volume)/45.)
        level=-30.6+6.8*np.sqrt(vol)
        dur=max(.28,min(1.15,(r-k)*.02+.24))
        put(k,field('1529',.108,.108+min(1.18,dur*1.24),1.44-.32*vol,395,9000),level,'liquid crossing rim',pin=True)
        put(k+2,scatter(dur,1350,174),level-4.3,'splash')
        put(k+5,raw(49.32,49.91,950,11500,1.12-.25*vol),level-6.,'drops')
    weight=d['support'][:,0,2]+d['finger'].reshape(-1,4,3)[:,:,2].sum(1)
    floor=np.flatnonzero((d['cups'][:,0,2]<.068)&(weight>.01)&(np.arange(len(weight))>3150))
    if len(floor)and a<=floor[0]<=b:
        k=int(floor[0])
        put(k,sample('impactWood_light_001',1.72,240,5400),-25.6,'cup to floor',pin=True)
        put(k+4,sample('impactGeneric_light_001',1.45,260,4370),-31.,'cup rebound')
    landing=np.flatnonzero((weight>.33)&(np.abs(d['cups'][:,0,2]-.781)<.008)&(np.arange(len(weight))>5000))
    if len(landing)and a<=landing[0]<=b:
        k=int(landing[0])
        put(k,raw(141.605,141.815,180,7900,1.02),-25.4,'cup to desk',pin=True)
        put(k,sample('impactWood_light_002',1.07,120,3000),-28.6,'desk',pin=True)
        put(k,thump(183,.128,.025),-27,'table resonance')
        put(k+5,raw(69.961,70.128,650,9400,1.15),-31.2,'paper release')
        put(k+11,sample('tick_001',.78,620,4800),-34,'finger retract')
    if tag=='pt28':
        floor=np.zeros(6037,dtype=bool)
        for j in [int(v)for v in d['scenarios'][4:6]if v>=0]:
            feet=d['body'][:,[24,25],:3];tile=[1.14+.72*(j%2),4.38+.72*(j//2)]
            floor|=(((np.abs(feet[:,:,:2]-tile)<.36).all(2))&(feet[:,:,2]<.047)).any(1)
        for i,r in regions(floor,5):
            if i<a or i>b:continue
            put(i,field('1529',.28,.54,rng.uniform(1.18,1.49),1050,6900),-34,'wet sole')
            put(i,sample('cloth4',1.32,590,6500,.145),-34,'wet friction')
def environment(d,a,b,t0):
    put=lambda k,x,v,label,p=.0,**kw:add(t0+(k-a)/50.,x,v,p,label,**kw)
    actors=d['actors']
    door=regions(abs(np.diff(actors[:,9],prepend=actors[0,9]))>.0001,4)
    for j,(k,r) in enumerate(door):
        if not a<=k<=b:continue
        if j==0:
            put(k,sample('metalLatch',.93,330,6100),-28.5,'handle',pin=True)
            put(k,sample('doorOpen_1',1.1,80,5600,.67),-25,'door open',pin=True)
            put(k+3,sample('creak3',1.10,430,4150),-32.7,'hinge')
            put(r,thump(120.,.134,.042),-28.,'door stop')
        else:
            put(k+3,sample('cloth3',.78,390,3700),-34,'swing back')
            # The animated door is shared. Do not duplicate it across both channels.
            z=sample('doorClose_4',1.02,106,6500)
            put(r-np.argmax(abs(z))/S*50,z,-22.2,'door close')
            put(r,thump(106.,.21,.061),-26.2,'door close bass')
    for person in [0,1]:
        xyz=actors[:,2*person:2*person+2]
        motion=regions(np.linalg.norm(np.diff(xyz,axis=0,prepend=xyz[0:1]),axis=1)>.0001,3)
        for k,r in motion:
            if not a<=k<=b:continue
            v=np.linalg.norm(xyz[r]-xyz[k-1])/((r-k+1)/50.)
            cadence=min(3.77,1.15+1.01*v)
            if r-k<4:continue
            for i,u in enumerate(np.arange(k+1.8,r,50./cadence)):
                u=int(round(u));fraction=(u-k)/(r-k)
                pan=(fraction-.5)*.63*np.sign(xyz[r,0]-xyz[k-1,0])
                strength=-25.6-4.8*abs(fraction-.5)*2+(.6 if v>2 else -1.4)
                step=stepfx(rng.uniform(.90,1.085),85,7950)
                put(u,step,strength+rng.uniform(-1.,1.),'pedestrian steps',pan,pin=True)
            put((k+r)/2-6,sample('cloth2',.95,300,6000),-31,'passerby')
    chair=regions(np.linalg.norm(np.diff(actors[:,4:6],axis=0,prepend=actors[0:1,4:6]),axis=1)>.0001,4)
    for j,(k,r) in enumerate(chair):
        if not a<=k<=b:continue
        n=sam((r-k+1)/50.)
        t=clock(n)
        rolling=ramp(noise(n,64,475)*(.56+.29*np.sin(2*np.pi*t*(10+7*np.sin(3*t))))+.17*noise(n,340,1520),.045,.07)
        put(k,rolling,-23.6-3*j,'chair wheels')
        put(k+3,sample('creak2',1.52,240,3900,(r-k)/50.),-28-j*2.,'chair squeak')
        put(r,sample('impactGeneric_light_002',.71,100,2730),-28.-2*j,'chair stop')
def reverberate():
    # Reflections of both sources in the same, small furnished room.
    dry=mix.copy()
    for j in [0,1]:
        for src in [0,1]:
            wet=np.zeros(sam(.54),'f')
            early=[(.0085,.14),(.0134,.113),(.0192,-.093),(.0241,.071),(.033,.053)]
            for time,level in early:wet[sam(time+rng.uniform(0,.00416))]=level*(1 if j==src else .66)
            n=len(wet);t=clock(n)
            haze=noise(n,198,5200)*np.exp(-t*6.91/.412)*np.minimum(1,np.maximum(0,(t-.019)/.018))
            wet+=haze*(.13 if j==src else .104)/np.linalg.norm(haze)
            wet=band(wet,82,7390)
            mix[:,j]+=sg.oaconvolve(dry[:,src],wet)[:N]
def main():
    tags={'opening':('pp47','pt47'),'machine':('pb28','pt28'),'wet':('pp28','pt28'),'door':('pp14','pt14'),'desk':('pp11','pt11')}
    for c in meta['cuts']:
        part=c['part'];a,b=c['span'];t=c['first_output']/25.
        for j,(name,side)in enumerate(zip(tags[part],[-1,1])):
            f=R/('take_'+name+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==c['sources'][j]['trajectory']
            d=dict(np.load(f))
            assert int(d['uid'])==c['sources'][j]['record']
            mechanism(name,side,d,a,b,t)
            locomotion(name,side,d,a,b,t)
            legs(name,side,d,a,b,t)
            if side==1:
                environment(d,a,b,t)
                if part=='machine':machine(d)
        print('MIX',part,len(cues),flush=True)
    roomtone()
    for ch in [0,1]:
        mix[:,ch]=band(mix[:,ch],44,16200,2)
    reverberate()
    for ch in [0,1]:mix[:,ch]=ramp(mix[:,ch],.105,1.085)
    # A stereo-linked gentle compressor catches thuds before normalisation.
    power=nd.uniform_filter1d(np.mean(mix.astype('f8')**2,axis=1),sam(.09))
    level=10*np.log10(1.e-12+np.maximum(0,power))
    change=-.48*np.logaddexp(0,(level+28.)*.74)/.74
    mix[:]*=gain(nd.uniform_filter1d(change,sam(.065)))[:,None]
    assert np.isfinite(mix).all()
    wavfile.write(D/'mix.wav',S,mix)
    (D/'cue_check.json').write_text(json.dumps(dict(sha=meta['sha'],timeline=meta['timeline'],source_cuts=raw_cuts,assets=sounds,cues=sorted(cues)),indent=1,default=float))
    print('PULSE',np.round(np.max(abs(mix),axis=0),4),'RMS',20*np.log10(rms(mix)))
    print('EVENTS',collections.Counter(t[1] for t in cues))
if __name__=='__main__': main()
