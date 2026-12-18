"""Local control points on the real appliance. Observations in the source MP4, not in replay frames.
Fit a single room-local Sim(3) and leave frame 0300 for a reproducible independent reprojection check.
No change to switch colliders, robot states, grasp frames or metric benchmark.
"""
import numpy as np, json
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def cameras():
    return json.loads((root/'records/field/bundle/cameras.json').read_text())
names=['tl','tr','bl','br','steam','espresso','coffee','americano','aroma','brush','settings','double','power',
       'lid_left_back','lid_right_back','lid_left_front','lid_right_front','lid_handle','spout_label','tray_float','steam_dial']
guide=np.array([
    [4.916,11.0271,1.0875],[5.086,11.0271,1.0875],[4.916,11.0271,.9545],[5.086,11.0271,.9545],
    [4.936,11.027,1.060],[4.971,11.027,1.060],[5.012,11.027,1.060],[5.055,11.027,1.060],
    [4.958,11.027,1.010],[4.936,11.027,.992],[4.982,11.027,.992],[5.021,11.027,.992],[5.073,11.027,.992],
    [4.8865,11.410,1.146],[5.1155,11.410,1.146],[4.8865,11.243,1.146],[5.1155,11.243,1.146],[5.001,11.253,1.146],
    [5.001,11.037,.937],[5.002,11.006,.801],[4.874,11.084,.997]])
# (crop x, crop y, pixel observations). No manual post-processing of rendered imagery.
manual={
 '0306':(0,294,[(201,219),(357,201),(231,369),(376,347),(237,267),(270,263),(304,260),(337,255),
     (270,300),(254,341),(286,336),(317,330),(350,326),(90,72),(310,56),(90,116),(354,94),(225,99),(309,372),(342,558),(148,256)]),
 '2412':(74,60,[(199,713),(643,744),(278,971),(607,999),(294,809),(379,819),(470,823),(564,829),
     (368,882),(320,937),(397,943),(472,949),(554,956),(301,106),(778,110),(202,253),(821,262),(501,238),(442,991),(461,1202),(77,754)]),
 '2904':(264,190,[(112,412),(422,416),(143,651),(400,655),(172,494),(234,498),(299,498),(369,499),
     (224,557),(184,614),(242,614),(300,615),(359,616),(124,34),(489,32),(68,129),(524,130),(294,116),(272,662),(278,898),(19,462)]),
 '3648':(68,50,[(86,646),(544,744),(184,932),(513,1013),(186,762),(273,783),(365,802),(463,824),
     (265,852),(220,900),(298,919),(375,939),(457,958),(370,40),None,(226,172),None,(539,189),(348,979),None,None]),
 '0300':(0,310,[(222,132),(347,116),(247,259),(362,243),(250,168),(277,168),(305,164),(332,162),
     (278,199),(263,234),(290,230),(316,227),(343,223),(110,26),(294,14),(117,57),(335,40),(228,42),(308,260),(340,426),(180,164)])}
def annotations():
    data={}
    for k,(x,y,obs) in manual.items():
        assert len(obs)==len(names)
        data[k]=np.array([p if p is not None else (np.nan,np.nan) for p in obs])+[x,y]
    return data
def project(v,P):
    m=np.array(v['pose']);K=np.array(v['K'])
    p=(P-m[:3,3])@m[:3,:3];n=p[:,:2]/p[:,2:]
    n=n*(1.+v['radial']*(n*n).sum(1,keepdims=True))
    return n@K[:2,:2].T+K[:2,2]
def transform(theta,P):
    C=np.array([5.001,11.027,1.02])
    return (P-C)@Rotation.from_rotvec(theta[:3]).as_matrix().T*np.exp(theta[3])+theta[4:]
def to_station(points,q):
    q=np.array(q)
    R=Rotation.from_rotvec(q[:3]).as_matrix()
    return (points-q[4:])@R/np.exp(q[3])+np.array([5.001,11.027,1.02])
def pose_to_station(matrix,q):
    C=np.array(matrix)
    C[:3,3]=to_station(C[:3,3],q)
    C[:3,:3]=Rotation.from_rotvec(q[:3]).as_matrix().T@C[:3,:3]
    return C
def solve():
    data=annotations()
    views={v['source'][6:10]:v for v in cameras() if v['source'].startswith('video/')}
    print('views',[(k,views[k]['i'],views[k]['test']) for k in sorted(data)])
    use=[k for k in data if k!='0300' and not views[k]['test']]
    ref=np.array([.0,.0,0.,np.log(.8),4.824,10.77,.911])
    def residual(q):
        p=transform(q,guide)
        e=[]
        for k in use:
            v=views[k];u=data[k]
            delta=project(v,p)-u
            weight=np.linalg.norm(u[0]-u[1])/300.
            e.extend((delta[np.isfinite(delta)]/weight).tolist())
        return np.r_[np.array(e),q[:2]*130.]
    opt=least_squares(residual,ref,loss='soft_l1',f_scale=10.,ftol=1.e-12)
    theta=opt.x
    out=dict(q=theta.tolist(),scale=float(np.exp(theta[3])),train=use,check='0300',controls=names)
    print('CALIBRATION',theta,'scale',out['scale'])
    for k,vv in data.items():
        v=views[k]
        P=project(v,transform(theta,guide))
        before=np.linalg.norm(project(v,guide)-vv,axis=1)
        after=np.linalg.norm(P-vv,axis=1)
        error=np.array([np.nanmedian(before),np.nanmedian(after),np.nanmax(after)])
        out[k]=dict(errors=error.tolist(),observed=[p if np.isfinite(p[0]) else None for p in vv.tolist()],prediction=P.tolist())
        print(k,error.round(2),'key',np.round(after[[12,11,8,5]],1))
    measured=[]
    for j,label in enumerate(names):
        valid=[k for k in use if np.isfinite(data[k][j]).all()]
        def loss(x):return np.concatenate([project(views[k],x[None])[0]-data[k][j] for k in valid])
        r=least_squares(loss,transform(theta,guide[j]),loss='soft_l1',f_scale=2.)
        measured.append(r.x)
    measured=np.stack(measured)
    out['recovered']=measured.tolist()
    out['cad_local']=to_station(measured,theta).tolist()
    check_error=np.linalg.norm(project(views['0300'],measured)-data['0300'],axis=1)
    print('RAY_FIT_0300',np.percentile(check_error,[0,50,100]),'key',check_error[[12,11,8,5]])
    out['triangulated_pixel_error']=check_error.tolist()
    (root/'Twin/station.json').write_text(json.dumps(out,indent=1,allow_nan=False))
    return theta
if __name__=='__main__':solve()
