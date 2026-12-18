"""Fixed resolution sweep for all stored trajectories; no policy-dependent solver settings."""
import subprocess,sys,json,time
from pathlib import Path
base=Path(__file__).resolve().parents[1]
def apply(name,input_,markers,resolutions):
    for key,d,n,it,visc,b in resolutions:
        row=[sys.executable,'-u','particlecheck.py','--run',name+'_'+key,'--input',input_,'--spacing',str(d),'--substeps',str(n),'--iters',str(it),'--visc',str(visc),'--batch',str(b)]
        if len(sys.argv)>4:row+=['--sigma',sys.argv[4]]
        if len(sys.argv)>5:row+=['--wet',sys.argv[5]]
        if markers and key=='standard':row+=['--markers',markers]
        print('SWEEP',row,flush=True)
        subprocess.run(row,check=True)
if __name__=='__main__':
    # Every variant is first run through the fixed-floor, rotation and pulse controls.
    apply(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else '',[
        ('coarse',3.55,3,5,.046,16),('standard',2.75,4,6,.038,16),('fine',2.10,5,7,.030,12)])
