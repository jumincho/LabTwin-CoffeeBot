from stability import from_mesh
import sys,numpy as np
groups,static=from_mesh(sys.argv[1])
for i,(key,items) in enumerate(groups.items()):
    for j,(other,obs) in enumerate(groups.items()):
        if i>=j:continue
        p,h,_=zip(*items);q,g,_=zip(*obs)
        a=(np.array(h)[:,None]+np.array(g)-abs(np.array(p)[:,None]-np.array(q))).min(2)
        if a.max()>.003:print(key,other,round(a.max()*1000,1),int((a>.003).sum()))
