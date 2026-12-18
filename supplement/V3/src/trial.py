"""Run continuous validation, task-level PPO, or matched post-training comparisons.
Controlled by explicit files from select_models.py. All logs use an immutable identifier.
"""
import sys,json,hashlib,subprocess,argparse
from pathlib import Path
from select_models import sha,root,frozen
def verify(name):
    j=json.loads((frozen/(name+'.json')).read_text())
    for file,digest in j['sha256'].items():assert sha(file)==digest,file
    return j
def testcmd(name,case='valid',tag=None,offset=0,n=512):
    d=verify(name)
    assert case=='valid'
    a=['flight.py','--tag',tag or 'dev_'+name,'--n',str(n),'--field','ultra','--console','survey','--data',case,
        '--seed',str(730600+offset),'--offset',str(offset),'--summary','--hz200','--steps','3260']
    for key,path in d['models'].items():a+=['--'+key,path]
    return a
def endcmd(name,tag,updates,every=6,seed=6109):
    d=verify(name)
    a=['delivery_train.py','--run',tag,'--updates',str(updates),'--every',str(every),'--seed',str(seed),
       '--n','512','--field','ultra','--console','survey','--hz200','--steps','3260']
    for key,path in d['models'].items():a+=['--'+key,path]
    return a
def execute(argv,dry=False):
    print('RUN',argv,flush=True)
    if not dry:subprocess.run([sys.executable,'-u',*argv],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['valid','train'])
    p.add_argument('name');p.add_argument('--tag')
    p.add_argument('--updates',type=int,default=24);p.add_argument('--every',type=int,default=6);p.add_argument('--seed',type=int,default=6109)
    p.add_argument('--offset',type=int,default=0);p.add_argument('--n',type=int,default=512)
    p.add_argument('--dry',action='store_true')
    x=p.parse_args()
    if x.mode=='valid':execute(testcmd(x.name,tag=x.tag,offset=x.offset,n=x.n),x.dry)
    else:execute(endcmd(x.name,x.tag or 'delivery6109',x.updates,x.every,x.seed),x.dry)
