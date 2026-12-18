"""Transparent checkpoint selection from validation only, with immutable manifests.
All model paths are relative to V3/src. File hashes are recomputed before each comparison.
"""
import os,json,hashlib,argparse,sys
from pathlib import Path
root=Path('..');models=root/'models';logs=root/'logs';frozen=root/'frozen'
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def rows(task,mode='policy'):
    data=[json.loads(x[5:]) for x in (logs/(task+'.log')).read_text(errors='ignore').splitlines() if x.startswith('STAT ')]
    return [x for x in data if x['split']=='valid' and x.get('mode','policy')==mode]
def pick(task,key,limit=None):
    hist=rows(task)
    if limit is not None:hist=[x for x in hist if x['iter']<=limit]
    assert hist,task
    best=min(hist,key=lambda q:(*key(q),q['iter']))
    path=models/task/('iter%04d.pt'%best['iter'])
    assert path.exists(),path
    print('SELECT',task,best['iter'],key(best),'candidates',len(hist))
    return str(path),dict(selected=best,compared=[(x['iter'],key(x)) for x in hist])
def release(q):return (-q['success'],-q['soft'],q['p90_impact_n'])
def buttons(q):return (-q['total'],q['wrong_neighbor'],-q['mean_reward'])
def wrist(q):return (-q['joint'],q['loss_markers_ml'],q['wave_mm'])
def nav_select(task):
    data=json.loads((models/('screen_'+task)/'order.json').read_text())
    assert len(data)==46 and all(t['path'].startswith('../models/'+task+'/') for t in data)
    top=data[0];assert sha(top['path'])==top['sha256']
    print('GATE',task,top)
    return top['path'],dict(selected=top,compared=data)
def robot_key(q):
    return (-q['success'],q['contact'],q['any_coffee_loss']+q['any_rinse_loss'],
        q.get('arrival_successful_q10_50_90',[9999.]*3)[1])
def controls(a):
    result={};details={}
    if a.use:
        parent=json.loads((frozen/(a.use+'.json')).read_text())
        result.update(parent['models'])
        details.update(parent['choice'])
        for p,h in parent['sha256'].items():assert sha(p)==h,p
    if not a.use:
        result['skill'],details['skill']=pick(a.skill,buttons)
        result['place'],details['place']=pick(a.place,release)
    if not a.use or a.update_arm:
        result['balance'],details['balance']=pick(a.balance,wrist,a.upto)
    if a.delivery:
        result['navigation'],details['navigation']=pick(a.delivery,robot_key)
    elif a.nav:
        result['navigation'],details['navigation']=nav_select(a.nav)
    assert len(result)==4
    digest={file:sha(file) for file in result.values()}
    initial=result['navigation'] if not a.delivery else str(models/a.delivery/'iter0000.pt')
    digest[initial]=sha(initial)
    common=['../suite/train.csv','../suite/valid.csv','../suite/volume.npz','../Twin/ultra_twin.usda','../Twin/ultra_audit.json','../assets/SurveyKeys.usda','../Twin/keys.json','../PROTOCOL.md','../ENDPOINT.md']
    digest.update({k:sha(k) for k in common})
    data=dict(models=result,initial=initial,sha256=digest,choice=details,command=sys.argv,scope='validation only')
    f=frozen/(a.name+'.json')
    frozen.mkdir(exist_ok=True)
    with f.open('x') as o:json.dump(data,o,allow_nan=False,indent=1)
    print('SEALED',str(f),sha(f),result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('--skill',default='touch918')
    p.add_argument('--place',default='gentle761');p.add_argument('--balance',default='steady813')
    p.add_argument('--upto',type=int);p.add_argument('--nav',choices=['long263','long492'])
    p.add_argument('--delivery');p.add_argument('--use');p.add_argument('--update-arm',action='store_true')
    controls(p.parse_args())
