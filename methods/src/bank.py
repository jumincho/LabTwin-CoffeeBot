"""Disjoint curriculum subsets by source rollout. No intra-episode restoration in evaluation."""
from journey import *
class Bank:
    def __init__(self,name='bank'):
        p=np.load('../records/'+name+'.npz')
        self.a=p['states']
        t=p['frame']
        self.t=t*.02
        self.good=p['valid']
        self.row=np.arange(self.a.shape[1])
        self.progress=self.a[:,:,138]
        self.name=name
        self.speed=p['speed']
        self.arrive=p['history'][-1,:,-3]
        self.land=p['history'][-1,:,-2]
        self.splits={'train':self.row<76,'valid':(self.row>=76)&(self.row<92),'test':self.row>=92}
        print('CHECKPOINTS',self.a.shape,self.good.sum(),[sum(m&(self.arrive>0)) for m in self.splits.values()],flush=True)
    def draw(self,n,split,seed,subset=None):
        rng=np.random.default_rng(seed)
        mask=self.good&self.splits[split][None,:]
        if subset is not None:mask&=subset
        rows=np.argwhere(mask)
        if not len(rows):raise ValueError('No recorded states match')
        j=rows[rng.choice(len(rows),n,replace=n>len(rows))]
        f,e=j.T
        return T(self.a[f,e]),j
    def moving(self,n,split,seed):
        eligible=((self.progress<12)&(self.t[:,None]>1.0))&((self.arrive[None,:]-self.t[:,None])>6.5)
        return self.draw(n,split,seed,eligible)
def probe(e,b):
    x,ix=b.moving(e.n,'valid',45)
    now=time.time()
    trip=initialize_from_physics(e,x)
    wet_tiles(e,e.zeros.long()-1,e.zeros.long()-1)
    print('BEGIN',abs(e.base()-x[:,:7]).max().item(),abs(e.cup()-x[:,118:125]).max().item(),abs(e.a.joint_pos.torch-x[:,13:47]).max().item())
    records=[]
    for j in range(201):
        trip.step(10.+j*.02)
        rec=metrics(e,trip)
        records.append(rec)
        if j%50==0:
            dev=(rec[:,7:10]-rec[:,14:17]).norm(dim=1)
            print('CHK',j,int((e.base()[:,2]>.52).sum()),int((e.cup()[:,2]>.69).sum()),float(dev.median()),int((trip.wave.spill>.01).sum()),round(time.time()-now,2),flush=True)
    np.savez('../records/reset.npz',x=x.cpu().numpy(),orig=ix,a=torch.stack(records).cpu().numpy())
if __name__=='__main__':
    b=Bank()
    variable(192,probe,b)
