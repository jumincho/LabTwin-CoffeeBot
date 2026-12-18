"""Freeze selection on validation only. Run paired ID and compositional tests."""
import numpy as np, sys, json, subprocess, hashlib
from pathlib import Path
run=Path('run71');out=Path('heldout')
out.mkdir(exist_ok=True)
def score(file):
    a=np.loadtxt(file,skiprows=1,delimiter=',')
    assert len(a)==256 and np.isfinite(a).all()
    return int(((a[:,1]==1)&(a[:,6]==0)).sum())
choices={str(p):score(p) for p in sorted(run.glob('val*.csv'))}
assert len(choices)==6
best=Path(max(choices,key=choices.get))
model=run/('epoch'+best.stem[3:]+'.pt')
manifest=dict(scores=choices,model=str(model),sha256=hashlib.sha256(model.read_bytes()).hexdigest())
print(manifest,flush=True);(out/'selected.json').write_text(json.dumps(manifest,indent=2))
subprocess.run([sys.executable,'-u','test_policy.py','--n','256','--load',str(model),'--eval','id,ood','--modes','constant,rule,initial,ppo,masked','--run','heldout'],check=True)
