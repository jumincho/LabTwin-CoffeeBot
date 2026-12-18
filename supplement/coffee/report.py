import json, numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
D={}
for key in ('direct','gentle'):
    T=np.load('brewed/'+key+'.npz')['track']
    a=json.load(open('brewed/'+key+'.json'))
    traces=[x[:np.flatnonzero(x[:,4])[0]+1] for x in T.transpose(1,0,2)]
    V=a['episodes'][0]['fill_ml']
    D[key]=dict(summary=a['summary'],loss=np.mean([np.pad(x[:,27]*V,(0,625-len(x)),mode='edge') for x in traces],0).astype(float).round(4).tolist())
    if key=='gentle':
        x=traces[0]
        D['trace']=np.column_stack(((x[:,26]-x[:,27])*V,x[:,27]*V,np.linalg.norm(x[:,28:30],axis=1)*1000,x[:,7],x[:,20:22]*1000)).astype(float).round(4).tolist()
Path('index.html').write_text(Path('template.html').read_text().replace('DATA_HERE',json.dumps(D)))
