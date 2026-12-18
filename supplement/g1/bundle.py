import os,zipfile
from pathlib import Path
from pxr import Usd,UsdUtils
from imageio_ffmpeg import count_frames_and_secs
import numpy as np
g=Path('g1')
files=[g/(n+'.py') for n in 'arm learn live traffic carry risk recipe panel task surface verify benchmark figures live_bake live_render measures'.split()]
files+=[g/n for n in 'Controls.usda Wet.usda Traffic.usda hand.usda g1_minimal.usd hand_policy.json risk.json recipe.npz bench.json experiments.json hand_ppo.pt run.usdc rush.usdc careful.usdc'.split()]
for t in ['run','social','rush','rapid','slip','ablated','careful','blind','v2']:
    files.append(g/(t+'.npz'))
    if t not in ['blind','v2']:files.append(g/(t+'.json'))
    if t in ['run','rush','ablated','careful','blind','v2']:
        files.append(g/(t+'.mp4'));print(t,count_frames_and_secs(str(files[-1])))
files.extend(g.glob('Isaac-Velocity*.pt'))
files.extend(Path('studio/assets/textures').glob('*_diff_1k.jpg'))
files.extend([Path(f) for f in ['coffee/BrewFloor.usdc','coffee/BrewRoom.usda','studio/BrewLab.usdc']])
for t in ['run','rush','careful']:
    a,b,c=UsdUtils.ComputeAllDependencies(str(g/(t+'.usdc')))
    assert set(c)<=set(['OmniPBR.mdl'])
    assert len(b)==6
text=[]
for tag in ['hv2','hv3','hv4','hv6','hv7','hv8','hv9','hv10','hv11','hfilm','hclips']:
    lines=Path('logs/'+tag+'.log').read_text(errors='ignore').splitlines()
    text.extend([tag]+[l for l in lines if l.startswith(('GRASP','RUN ','YIELD','LOWER','APPROACH','DETOUR','RELEASE','FALL','END ','MOVIE_OK','FINISHED'))])
(g/'rollouts.txt').write_text('\n'.join(text))
files.append(g/'rollouts.txt')
with zipfile.ZipFile(g/'handoff.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for p in files:z.write(p)
print('ZIP',len(files),(g/'handoff.zip').stat().st_size)
