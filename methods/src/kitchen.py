"""Task-space motion primitives, timed only at their commanded endpoints.
Transitions of the dispenser depend entirely on measured switches and cups."""
from testwalk import *
ZERO=(4.842,10.575,.727)
USED=(4.756,10.941,.7815)
NEW=(4.872,10.935,.7815)
SOURCE=(5.208,10.953,.7815)
FRESH=0;WATER=1;OLD_CUP=2
CUPS=[NEW,SOURCE,TRAY]
KEYS=[(5.073,.992),(5.021,.992),(4.958,1.010),(4.971,1.060)]
OPEN=.054
PINCH=.0289
class BrewPlan:
    def __init__(self,keys=None):
        self.keys=KEYS if keys is None else keys
        self.nodes=[];self.marks={};self.time=0.
        self.free=(5.001,10.937,.853)
        self.move(0,self.free,OPEN)
        self.move(.76,self.free,OPEN)
        self.transfer('clear',OLD_CUP,TRAY,USED)
        self.transfer('rinse',WATER,SOURCE,TRAY)
        self.move(.7,(5.038,10.921,.963),.010)
        self.button(0)
        self.move(1.55,(5.036,10.934,1.058),.010,'wait_water')
        self.move(.58,(4.985,10.954,1.143),.010)
        self.move(.65,(4.985,11.054,1.143),.010,'lid_open')
        self.move(.37,(4.985,11.054,1.143),.010)
        self.move(.68,(4.985,10.942,1.143),.010,'lid_closed')
        self.move(.99,self.free,OPEN)
        self.transfer('stage',FRESH,NEW,SOURCE)
        self.transfer('drain',WATER,TRAY,NEW)
        self.transfer('serve',FRESH,SOURCE,TRAY)
        self.move(.66,(5.024,10.935,.98),.010)
        for k in [1,2,3]:self.button(k)
        self.move(.96,(5.089,10.92,.90),OPEN)
        self.move(2.36,self.free,OPEN,'wait_brew')
        self.transfer('carry',FRESH,TRAY,None)
        self.frames=round(self.time*50)+1
    def move(self,d,p,gap,label=None):
        self.time+=round(d*50)/50
        self.nodes.append((self.time,*p,gap))
        if label:self.marks[label]=round(self.time*50)
    def button(self,k):
        x,z=self.keys[k]
        for j,(d,y) in enumerate([(.55,10.929),(.5,10.981),(.23,10.981),(.43,10.930)]):
            self.move(d,(x-.016,y,z+.002),.010,f'key{k}' if j==2 else None)
    def transfer(self,label,idx,src,dst):
        x,y,z=src
        tray=src==TRAY
        pre=(x,10.937,.848) if tray else (x,y,.875)
        self.move(.82,pre,OPEN,label+'_pre')
        self.move(.80,(x,y,z+.0025),OPEN,label+'_reach')
        self.move(.15,(x,y,z+.0025),OPEN)
        self.move(.36,(x,y,z+.0025),PINCH,label+'_contact')
        self.move(.17,(x,y,z+.0025),PINCH)
        if tray:
            self.move(.38,(x,y,.860),PINCH,label+'_lift')
            self.move(.88,(x,10.940,.860),PINCH,label+'_out')
            if dst is None:
                self.move(.24,(x,10.959,.860),PINCH,label+'_end')
                return
        self.move(.57,(x,10.938,.884),PINCH,label+'_up')
        x,y,z=dst
        if dst==TRAY:
            self.move(1.,(x,10.932,.878),PINCH)
            self.move(.36,(x,10.942,.858),PINCH)
            self.move(.88,(x,y,.858),PINCH,label+'_in')
            self.move(.37,(x,y,z+.0035),PINCH,label+'_lower')
        else:
            self.move(1.12,(x,y,.889),PINCH,label+'_across')
            self.move(.71,(x,y,z+.0035),PINCH,label+'_lower')
        self.move(.13,(x,y,z+.0035),PINCH)
        self.move(.35,(x,y,z+.0035),OPEN,label+'_open')
        self.move(.14,(x,y,z+.0035),OPEN)
        if dst==TRAY:
            self.move(.88,(x,10.928,.850),OPEN,label+'_end')
        else:self.move(.7,(x,y,.887),OPEN,label+'_end')
    def table(self):
        return T(np.array([path(j*.02,self.nodes) for j in range(self.frames)]))
def keyread(e):return torch.cat((e.scene['panel'].data.joint_pos.torch,e.scene['lid'].data.joint_pos.torch),1)
def test(e,plan):
    np.set_printoptions(suppress=True,linewidth=280,precision=4)
    z=e.zeros
    y=T([10.555,10.563,10.570,10.575,10.581,10.586,10.591,10.596]*2)
    p=stack(z+4.842,y,z+.727)
    table=plan.table()
    q=ik(torch.cat((p,heading(z+math.pi/2)),1),goal(e,table[0,:3]))
    qp=e.begin(base=p,arm=q,cups=CUPS)
    legs(e,1400,64)
    data=[];now=time.time()
    marks={v:k for k,v in plan.marks.items()}
    print('LENGTH',plan.frames,plan.time,plan.marks)
    for j in range(plan.frames):
        g=table[j]
        a=goal(e,g[:3],g[3])
        q=ik(e.body(e.ti),a)
        qp[:,e.ri]=q
        hand=grip(e.body(e.pi));cups=torch.cat([e.cup(k) for k in range(3)],1);keys=keyread(e)
        data.append(torch.cat((e.base(),e.body(e.ti),hand,cups,keys,e.a.joint_pos.torch[:,e.ri],q,a),1))
        if j in marks:
            k=3
            value=torch.cat((hand[k,:3],cups[k].reshape(3,7)[:,:3].reshape(-1),keys[k])).cpu().numpy()
            print('PH',j,marks[j],*value.round(3),round(time.time()-now,1),flush=True)
            if marks[j].endswith('_end') or marks[j]=='lid_closed':
                np.save('../records/kitchen.npy',torch.stack(data).cpu().numpy())
        e.tick(qp)
    np.save('../records/kitchen.npy',torch.stack(data).cpu().numpy())
if __name__=='__main__':
    plan=BrewPlan()
    launch(16,test,plan)
