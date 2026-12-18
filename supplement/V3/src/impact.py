"""Force audit using the PhysX contact-report API on externally animated scene actors."""
from tiles import *
from proof import watch
from bank import *
from scenes import *
@configclass
class MeasuredRoom(Variable):
    person_impact=watch('Person',[],False)
    other_impact=watch('Other',[],False)
    seat_impact=watch('Seat',[],False)
    door_impact=watch('Door',[],False)
    def __post_init__(self):
        for k in ('person','other','seat','door'):
            getattr(self,k).spawn.activate_contact_sensors=True
            getattr(self,k+'_impact').history_length=4
def readings(e):
    fields=[]
    for k in ('person','other','seat','door'):
        d=e.scene[k+'_impact'].data
        v=d.net_forces_w_history.torch.reshape(e.n,-1,3)
        fields.append(v.norm(dim=2).max(1).values)
    return stack(*fields)
def fixture(e):
    b=Bank()
    eligible=(b.a[:,:,1]>7.425)&(b.a[:,:,1]<7.56)
    x,idx=b.draw(e.n,'train',15677,eligible)
    trip=initialize_from_physics(e,x)
    c=T(suite(e.n,786))
    stage=Stage(e,c,0,285)
    pose=stage.movers[0][1]
    # Positive control. One half of the batch approaches a stationary pedestrian.
    mask=(torch.arange(e.n,device=D)%2==0)
    pose[:,mask,0]=2.404+e.origins[mask,0]
    pose[:,mask,1]=6.687+e.origins[mask,1]
    pose[:,~mask,0]=-2.+e.origins[~mask,0]
    vals=[]
    for j in range(270):
        stage.set(j);trip.step(10.+j*.02)
        vals.append(torch.cat((e.base(),e.cup(),readings(e)),1))
        if j%50==0:
            a=torch.stack(vals)[:,:,14:].amax(0)
            print('FORCES',j,(a>1).sum(0).cpu().numpy(),a.max(0).values.cpu().numpy(),(e.base()[:,2]>.51).sum().item(),flush=True)
    np.save('../records/impact_clearstart.npy',torch.stack(vals).cpu().numpy())
if __name__=='__main__':variable(48,fixture,cls=MeasuredRoom)
