"""Seeded, policy-independent scenarios for the reconstructed lab.
Episode clocks are sampled in advance. Robot observations never include these parameters.
"""
import torch,numpy as np,csv,json,hashlib
from pathlib import Path
from encounter_data import stack,T,D,heading,ease
from scenario_draws import FAMILIES, COLS, suite

def grid(c,t):
    # c shape (batch, fields), t shape (steps, batch). All positions in lab coordinates.
    (_,f,speed,fill,wet,damp,x0,x1,y,s,v,t0,stop,wait,turn,xb0,xb1,yb,sb,vb,tb,td,swing,hold,tc,duration,throw,shift,pause,noise,sc,bsc,app,appb)=c.T
    dist=(x1-x0).abs()
    first=(stop-x0).abs()
    walk=(t-t0).relu()*v
    walk=walk-(walk-first).relu().minimum(wait*v)
    walk=torch.where(turn>0,first-(walk-first).abs(),walk)
    x=x0+(x1-x0).sign()*walk.relu().minimum(dist)
    ay=y+s*(x-torch.where(td<100,0.,torch.where(y<4.,1.2,2.4)))
    xx=xb0+(xb1-xb0).sign()*((t-tb).relu()*vb).minimum((xb1-xb0).abs())
    by=yb+sb*(xx-1.91)
    a=1.535*(ease((t-td)/swing)-ease((t-td-swing-hold)/.91))
    retract=ease((t-tc)/duration)-ease((t-tc-duration-pause)/.87)
    chair_x=2.89+shift*retract
    chair_y=2.121-throw*retract
    return stack(x,ay,xx,by,chair_x,chair_y,retract*shift*1.55,
                 .068+.428*a.sin(),6.267+.428*a.cos(),a)
class Stage:
    def __init__(self,e,c,j0,steps):
        from tiles import wet_tiles
        self.e=e;self.c=c;self.n=e.n
        self.dt=.02;self.z=z=e.zeros
        self.start=j0+z
        times=torch.arange(steps+1,device=D,dtype=torch.float32)[:,None]*.02+self.start
        self.actors=grid(c,times)
        self.wet,self.damp=wet_tiles(e,c[:,4].long(),c[:,5].long())
        # Pose writes are made only for external kinematic actors.
        self.movers=[]
        for key,x,y,h,a in [('person',0,1,.86,None),('other',2,3,.84,None),('seat',4,5,0.,6),('door',7,8,1.018,9)]:
            xx=self.actors[:,:,x];yy=self.actors[:,:,y]
            angle=xx*0 if a is None else self.actors[:,:,a]*(-1 if key=='door' else 1)
            pos=stack(xx,yy,xx*0+h)+e.origins[None,:,:]
            self.movers.append((e.scene[key],torch.cat((pos,heading(angle)),2).contiguous()))
    def set(self,j):
        self.index=j
        for obj,loc in self.movers:obj.write_root_pose_to_sim_index(root_pose=loc[j])
        self.pos=self.actors[j]
        return self.pos
    def relative(self):
        return self.pos
def save_set(file,x):
    with open(file,'w',newline='') as h:
        w=csv.writer(h)
        w.writerow(COLS)
        for row in x:w.writerow([str(int(a)) if j in (0,1,4,5,14,32,33) else f'{a:.9g}' for j,a in enumerate(row)])
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()
if __name__=='__main__':
    base=Path('../suite');base.mkdir(exist_ok=True)
    spec={}
    for name,n,seed in [('train',61440,8410),('valid',1280,8411),('test',1280,8412),('ood',768,8413)]:
        x=suite(n,seed,name)
        digest=save_set(base/(name+'.csv'),x)
        spec[name]=dict(n=n,seed=seed,counts=np.bincount(x[:,1].astype(int),minlength=16).tolist(),sha256=digest)
        print(name,n,digest,flush=True)
    (base/'manifest.json').write_text(json.dumps(dict(sets=spec,families=FAMILIES,columns=COLS),indent=2))
