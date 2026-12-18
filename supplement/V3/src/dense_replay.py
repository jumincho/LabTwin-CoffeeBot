"""Rerun the identical panel with extra storage on GPU for neighbour indices.
Do not alter distance checks, solver, trajectory batches or acceptance tests.
"""
from pathlib import Path
import subprocess,sys,numpy as np,hashlib,shutil
root=Path(__file__).resolve().parents[1]
def main(label,data,selection):
    assert label.isidentifier()
    with np.load(root/'records'/data) as z:
        assert z['pose'].shape[1:]==(len(z['fill']),7) and int(z['sample_hz'])==200
        assert z['fill'].max()<=90
    src=root/'src';stage=root/'tmp';stage.mkdir(exist_ok=True)
    orig=(src/'particles.cu').read_bytes()
    assert hashlib.sha256(orig).hexdigest()=='8884ffbbd1260e5cf0c47404e5c8b7c2fa7df34529dded7548205aa6e090e89a'
    assert orig.count(b'MAXN=384;')==1
    big=orig.replace(b'MAXN=384;',b'MAXN=12288;')
    (stage/'particles.cu').write_bytes(big)
    for name in ['particlecheck.py','drops.py']:
        shutil.copyfile(src/name,stage/name)
    print('ALLOCATED_NEIGHBOURS',12288,hashlib.sha256(big).hexdigest(),flush=True)
    for d,b in [(3.55,16),(2.75,16),(2.10,12)]:
        assert int(np.ceil(90000/d**3))*b*12288<2**31-1
    subprocess.run([sys.executable,'-u','drops.py',label,data,selection,'48'],cwd=stage,check=True)
    subprocess.run([sys.executable,'-u','pack_results.py',label,*['records/'+label+'_'+k for k in ['coarse','standard','fine']]],cwd=src,check=True)
if __name__=='__main__':main(*sys.argv[1:4])
