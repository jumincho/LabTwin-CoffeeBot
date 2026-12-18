from pathlib import Path
import json,hashlib,zipfile,tempfile,os,torch
from pxr import Usd,UsdUtils
import imageio_ffmpeg as ff
root=Path(__file__).resolve().parent.parent
os.chdir(root)
g=Path('g1')
def model(name):
    s=torch.load(g/'pilot'/(name+'.pt'),weights_only=True,map_location='cpu')
    return torch.cat([p.flatten() for p in s['actor_state_dict'].values() if torch.is_tensor(p)])
diff=(model('initial')-model('trained')).norm()
assert torch.isfinite(diff) and diff>0
frames=ff.count_frames_and_secs('g1/G1_delivery.mp4')
assert frames[0]==1868
logs=[]
for log in ['full5','gfilm','gtrain2','practice']:
    lines=Path('logs/'+log+'.log').read_text(errors='ignore').splitlines()
    assert 'FINISHED=0' in lines
    logs.extend([log]+[s for s in lines if s.lstrip().startswith(('KEY ','EVENT ','CATCH ','ARRIVED ','MAX ','MOVIE_OK','TRAIN_DONE','FINISHED','Total steps:'))])
(g/'evidence.txt').write_text('\n'.join(logs)+f'\nActor delta L2 {diff.item()}\nVideo {frames}\n')
files=[g/n for n in 'g1_minimal.usd Controls.usda hand.usda G1_Coffee.usdc G1_delivery.mp4 G1_delivery.srt index.html README.md evidence.txt pilot/initial.pt pilot/trained.pt pilot/report.json practice/report.json practice/initial.pt practice/trained.pt audit.json'.split()]
files+=[g/(n+'.py') for n in 'arm audit bake fluid optimize panel ppo recipe render report task train'.split()]
files+=[Path(n) for n in 'coffee/BrewRoom.usda coffee/BrewFloor.usdc studio/BrewLab.usdc studio/brew_layout.json'.split()]
for pat in ['g1/Isaac-Velocity*.pt','g1/recipe*.npz','g1/recipe*.json','g1/frames/g1_*.png','studio/assets/textures/*_diff_1k.jpg']:
    files+=list(Path().glob(pat))
target=g/'G1_Coffee_Project.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in files:z.write(f)
with tempfile.TemporaryDirectory(dir='tmp') as td:
    with zipfile.ZipFile(target) as z:
        assert z.testzip()==None
        z.extractall(td)
    root=Path(td)/'g1/G1_Coffee.usdc'
    ls,tex,err=UsdUtils.ComputeAllDependencies(str(root))
    assert set(err)<=set(['OmniPBR.mdl']) and len(tex)==6
    s=Usd.Stage.Open(str(root));assert s.GetPrimAtPath('/World/Film') and s.GetEndTimeCode()==3735
print('VERIFIED',len(files),target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),diff.item())
