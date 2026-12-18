from pathlib import Path
import numpy as np,json,cv2
from scipy.ndimage import uniform_filter
base=Path('recon')
views=json.load(open(base/'views.json'))
def compare(a,b):
    x,y=[t.astype(np.float64)/255. for t in (a,b)]
    def f(t):return uniform_filter(t,(7,7,1))[3:-3,3:-3]
    u,v=f(x),f(y)
    sim=((2*u*v+.0001)*(2*(f(x*y)-u*v)+.0009))/((u*u+v*v+.0001)*(f(x*x)+f(y*y)-u*u-v*v+.0009))
    return [-10*np.log10(((x-y)**2).mean()),sim.mean(),abs(x-y).mean()]
methods={'Legacy':'hq/RT48Legacy','WorldMirror':'recon/novel','DA3':'metric_depth/novel','Pi3X':'metric_pi3/novel','Median':'consensus/novel','HQ':'hq/novel','IsaacHQ':'hq/RT48LabField'}
summary={}
for name,prefix in methods.items():
    scores=[]
    for i,v in enumerate(views):
        if not v['test']:continue
        gt=cv2.imread(str(base/f'{i:03d}.png'))
        im=cv2.imread(f'{prefix}{i:03d}.png')
        if im.shape!=gt.shape:im=cv2.resize(im,(378,672),interpolation=cv2.INTER_AREA)
        scores.append([i,*compare(im,gt)])
    summary[name]=scores
    print(name,np.mean(scores,axis=0))
json.dump(summary,open('view_metrics.json','w'),indent=2)
diff=np.array(summary['IsaacHQ'])-np.array(summary['Legacy'])
print('Paired differences',diff.mean(0),'improved',(diff>0).sum(0))
