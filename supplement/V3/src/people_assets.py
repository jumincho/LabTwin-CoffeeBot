"""Download only selected Isaac Sim 6.2 simulation assets in the local private working directory.
The input models and textures are not redistributed with the source or slides.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,urllib.parse,urllib.request,json,time,os
root=Path(__file__).resolve().parents[1]/'visual'/'people'
url='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/People/'
male='70adb872-0410-11ef-92d5-b40ede968205'
female='3809dbd8-06f1-11ef-b76b-f4b30194174e'
files=['Characters/F_Business_02/F_Business_02.usd','Animations/stand_walk_loop_in_place.skelanim.usd','Animations/stand_idle_loop.skelanim.usd','Animations/Sit.skelanim.usd']
files+=[f'Characters/F_Business_02/textures/female_adult_business_02_{part}.png' for part in ('BaseColor','Normal','ORM')]
files+=['MotionLibrary/BuiltinActions/'+f+'.usd' for f in ('MoveWalk/WalkForward','MoveJog/JogForward','Sit/SitAndStandChair','MoveWalk/WalkForward_01')]
files+=[f'DH_Characters/{h}/{h}.'+ext for h in (male,female) for ext in ('json','usd')]
def asset(f):
    assert '..' not in f and not f.startswith('/')
    path=root/f;path.parent.mkdir(exist_ok=True,parents=True)
    u=url+urllib.parse.quote(f)
    if not path.exists():
        for i in range(4):
            try:
                with urllib.request.urlopen(u,timeout=65) as raw:
                    assert int(raw.headers.get('content-length',0))<128000000
                    data=raw.read(128000001)
                assert 0<len(data)<128000000
                if f.lower().endswith('.usd'):assert data[:4] in [b'PXR-',b'#usd']
                if f.lower().endswith('.png'):assert data[:4]==b'\x89PNG'
                path.write_bytes(data)
                break
            except Exception as exc:
                if i==3:print(f,exc,flush=True);return
                time.sleep(1.+i)
    r=dict(url=u,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(f,r['bytes'],flush=True)
    return r
def collect(arr=files):
    with ThreadPoolExecutor(5) as p:list_=list(p.map(asset,arr))
    base=root/'manifest.json'
    key=json.loads(base.read_text()) if base.exists() else {}
    key.update({k:v for k,v in zip(arr,list_) if v})
    base.write_text(json.dumps(key,indent=2))
if __name__=='__main__':collect()
