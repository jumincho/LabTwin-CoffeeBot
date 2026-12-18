"""Station execution. A finite-state coffee machine reads PhysX switch and cup sensors.
Machine outputs cannot follow elapsed episode time in the absence of physical contact.
"""
from kitchen import *
from skill import features,decode,SPOTS
from proof import mass,contact,bodies
import rl
from wavecup import Wave
def interp(i,start,stop):
    return smooth((i-start)/max(stop-start,1))
def button_depth(e):return keyread(e)
def near(p,a,xy=.018,z=.006):
    return ((p[:,:2]-a[:2]).norm(dim=1)<xy)&((p[:,2]-a[2]).abs()<z)&(p[:,3:5].norm(dim=1)<.085)
class Machine:
    def __init__(self,e,fill=60.):
        self.e=e;self.z=z=e.zeros
        self.stage=z.long()
        self.hit=(z[:,None].expand(-1,4)>1).clone()
        self.water=z.clone();self.coffee=z.clone()
        self.fault=z.bool();self.fill=z+fill
        self.key_times=torch.full((e.n,4),-1,device=D,dtype=torch.long)
        self.power=z-1000;self.brew=z-1000
        self.removed=z.bool();self.staged=z.bool();self.drained=z.bool()
        self.raised=z.bool();self.placed=z.bool()
        self.tray=T(TRAY);self.used=T(USED);self.clean=T(SOURCE);self.water_pos=T(NEW)
        self.lastwater=z.clone();self.lastbrew=z.clone()
        self.wave=Wave(e.cup(),z)
        self.wash=Wave(e.cup(1),z)
        from paper_sensor import Range
        self.sensor=Range(e)
        self.event=z.long()
    def step(self,j,cup,water,old,keys):
        t=j*.02;z=self.z
        self.removed|=near(old,self.used,.025,.008)
        self.staged|=near(cup,self.clean,.025,.008)&(self.stage>=2)
        self.drained|=near(water,self.water_pos,.025,.008)&(self.water>=44.9)
        rinsing=near(water,self.tray)
        brewing=near(cup,self.tray)
        q=keys[:,:4]
        pulse=(q>.006)&(~self.hit)
        self.hit=(self.hit&(q>.002))|(q>.006)
        self.key_times=torch.where(pulse&(self.key_times<0),j,self.key_times)
        power_ok=pulse[:,0]&(self.stage==0)&rinsing&self.removed
        opt=self.sensor.accept&pulse[:,1]&(self.stage==3)&self.staged&self.drained&brewing
        aroma=pulse[:,2]&(self.stage==4)&brewing
        coffee_ok=self.sensor.accept&pulse[:,3]&(self.stage==5)&brewing
        action=torch.stack((power_ok,opt,aroma,coffee_ok),1)
        self.event=(pulse.long()*torch.arange(1,5,device=D)).sum(1)
        self.fault|=(pulse&~action).any(1)
        self.power=torch.where(power_ok,z+t,self.power)
        self.brew=torch.where(coffee_ok,z+t,self.brew)
        self.stage+=action.long().sum(1)
        # The water cycle, hopper tab and brew interlocks are measured independently.
        opened=(keys[:,4]>.028)&(self.stage==1)&(self.water>=44.9)
        self.sensor.scan(j,keys[:,4],((self.stage==1)|(self.stage==2))&(self.water>=44.9))
        shut=(keys[:,4]<.004)&(self.stage==2)
        closed=shut&self.sensor.accept
        self.sensor.block|=shut&~self.sensor.accept
        self.stage+=opened.long()+closed.long()
        wt=t-self.power;ct=t-self.brew
        w=45.*torch.clamp((wt-.14)/1.48,0.,1.)*(self.stage>=1)
        f=self.fill*torch.clamp((ct-.20)/2.97,0.,1.)*(self.stage>=6)
        self.dwater=torch.relu(w-self.lastwater)*rinsing
        self.dcoffee=torch.relu(f-self.lastbrew)*brewing
        self.lastwater=w;self.lastbrew=f
        self.water+=self.dwater;self.coffee+=self.dcoffee
        complete=(self.coffee>=self.fill-.05)&(self.stage==6)
        self.stage+=complete.long()
        self.raised|=(self.stage==7)&(cup[:,2]>.849)&(cup[:,1]<11.00)
        self.placed|=self.raised&near(cup,T([2.914,.679,.781]),.05,.004)
        return torch.stack((self.stage,self.water,self.coffee,self.dwater,self.dcoffee,self.fault,self.removed,self.staged,self.drained,self.raised),1)
class Brew:
    def __init__(self,e,agent=None,tag='learned',plan=None):
        self.e=e;self.agent=agent;self.mode=tag
        from appliance import keys,installed,targets
        self.spots=targets(e,SPOTS)
        self.plan=BrewPlan(keys() if installed(e) else None) if plan is None else plan
        self.m=self.plan.marks;self.steps=self.plan.frames
        self.table=self.plan.table()
        self.program={}
        self.seq=[];self.times=[];self.log=[]
        for label,k,cup in [('clear',0,2),('rinse',1,1),('stage',2,0),('drain',0,1),('serve',1,0),('carry',0,0)]:
            a,b,c,d=[self.m[label+'_'+t] for t in ('pre','reach','contact','end')]
            if label!='carry':drop=self.m[label+'_open']
            else:drop=d+2600
            self.program[a]=(k,cup,label)
            for j in range(a,d+1):
                pos=interp(j,a,b)*(1-interp(j,c+8,c+(35 if k==0 else 37)))
                pressure=interp(j,c-18,c)*(1-interp(j,drop-18,drop))
                self.seq.append((j,pos,pressure))
        for k in range(4):
            d=self.m['key'+str(k)]
            a=d-12-25
            self.program[a]=(k+3,-1,'key'+str(k))
            for j in range(a,d+23):
                self.seq.append((j,interp(j,a,d-12)*(1-interp(j,d,d+22)),0.))
        d=self.m['lid_open'];b=self.m['lid_closed'];a=d-32
        self.program[a]=(7,-1,'lid')
        for j in range(a,b+1):self.seq.append((j,interp(j,a,d)*(1-interp(j,d+18,b)),0.))
        self.w={j:(w,g) for j,w,g in self.seq}
    def begin(self,base,yaw,cups,noise,fill=60.):
        e=self.e
        q=ik(torch.cat((base,heading(yaw)),1),goal(e,self.table[0,:3]))
        self.qp=e.begin(base=base,yaw=yaw,arm=q,cups=cups)
        legs(e,1400,64)
        for obj in e.cups:mass(obj,e.zeros+.014)
        self.noise=noise;self.decision=0
        self.brew=Machine(e,fill)
        self.gap=e.zeros+PINCH
        self.initial=cups
    def decide(self,j):
        e=self.e;k,idx,name=self.program[j]
        role=e.zeros.long()+k
        nom=T(self.spots[k]).expand(e.n,-1)
        measured=(e.cup(idx)[:,:3] if idx>=0 else nom)+self.noise[self.decision]
        obs=features(role,e.base(),nom,measured)
        self.decision+=1
        if self.agent is None:
            self.delta=torch.zeros((e.n,3),device=D)
            return
        self.action=decode(role,self.agent.policy(obs))
        if k<3:
            orig=T([0.,0.,.0025])
            self.gap=self.action[:,3]
        else:
            orig=T([0.,.044 if k==7 else .011,0.])
        self.delta=self.action[:,:3]-orig
        self.log.append(torch.cat((obs,self.action),1))
    def command(self,j):
        if j in self.program:self.decide(j)
        if self.agent is not None and j in self.w:
            w,g=self.w[j]
            pos=self.table[j,:3]+w*self.delta
            aperture=self.table[j,3]+g*(self.gap-PINCH)
        else:pos=self.table[j,:3];aperture=self.table[j,3]
        if j>=self.m['lid_closed']+46:
            # Return to the pre-transfer waiting posture. Only motor targets change.
            allow=self.brew.sensor.accept&(self.brew.stage>=3)
            pos=torch.where(allow[:,None],pos,T(self.plan.free))
            aperture=torch.where(allow,aperture,self.e.zeros+OPEN)
        self.last=goal(self.e,pos,aperture)
        self.qp[:,self.e.ri]=ik(self.e.body(self.e.ti),self.last)
        return self.qp
    def observe(self,j):
        e=self.e;M=self.brew
        cup=e.cup();water=e.cup(1);old=e.cup(2)
        self.status=M.step(j,cup,water,old,keyread(e))
        self.fluid=M.wave.observe(cup,M.dcoffee)
        self.rinse=M.wash.observe(water,M.dwater)
        if j%8==0:
            # The dry shell has a fixed 14 g mass. Water/coffee increases the measured load.
            if 812<=j<1680:mass(e.cups[1],.014+.001*(M.water-M.wash.spill).clamp_min(0))
            if 2340<=j<self.steps:mass(e.cups[0],.014+.001*(M.coffee-M.wave.spill).clamp_min(0))
    def run(self,rec=None):
        e=self.e
        for j in range(self.steps):
            q=self.command(j)
            e.tick(q)
            self.observe(j)
            if rec is not None:rec(self,j)
        legs(e,None)
def station_inputs(n,seed=4101,stress=1.):
    rng=np.random.default_rng(seed)
    u=T(rng.uniform(-1,1,(n,14)))
    z=u[:,0]*0
    base=stack(4.842+.008*u[:,0]*stress,10.574+.008*u[:,1]*stress,.727+.0005*u[:,2])
    yaw=z+math.pi/2+.024*u[:,3]*stress
    cups=[T(p)+stack(.009*u[:,4+2*k],.007*u[:,5+2*k],z)*stress for k,p in enumerate(CUPS)]
    noise=T(rng.uniform(-1,1,(11,n,3)))*.0012*stress
    return base,yaw,cups,noise
def inspect_station(e,args):
    agent=rl.Agent.load(args.model) if args.model!='hand' else None
    station=Brew(e,agent)
    station.begin(*station_inputs(e.n,args.seed,args.stress))
    data=[];t0=time.time()
    def record(st,j):
        m=st.brew
        data.append(torch.cat((e.base(),grip(e.body(e.pi)),e.cup(),e.cup(1),e.cup(2),keyread(e),st.status,st.fluid,st.rinse),1))
        if j%200==0 or j==st.steps-1:
            a=torch.stack(data).cpu().numpy()
            print('BREW',j,'states',np.bincount(a[-1,:,40].astype(int),minlength=8),'faults',a[-1,:,45].sum(),'lift',a[-1,:,49].sum(),'H2O >0.01',sum(a[-1,:,64]>.01),'coffee >0.01',sum(a[-1,:,56]>.01),'elapsed',round(time.time()-t0,1),flush=True)
            if j%800==0 or j==st.steps-1:
                np.savez('../records/'+args.tag+'.npz',a=a,key_times=m.key_times.cpu().numpy(),choices=torch.stack(st.log).cpu().numpy() if st.log else [])
    station.run(record)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='../models/reach44/iter0100.pt');p.add_argument('--seed',type=int,default=4101)
    p.add_argument('--n',type=int,default=96);p.add_argument('--stress',type=float,default=1.)
    p.add_argument('--tag',default='brew100')
    args=p.parse_args()
    launch(args.n,inspect_station,args)
