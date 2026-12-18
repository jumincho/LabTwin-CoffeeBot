"""Desktop resection and hand-annotated demonstration landmarks. No robot trajectory is used."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from station_metric import cameras,project,root
# Source MP4 at 546 x 970. Coordinates refer to the tabletop front/right corner,
# can lid, clipboard back/right and near/right corners, bottle cap, plush muzzle,
# green, white and purple desktop stickers. The last frames show the user's fingers on the cup.
measured={
425:[[463,918],[429,580],[303,518],None,[544,398],[366,451],[442,820],[450,787],[387,790]],
431:[[407,888],[306,506],[160,471],[22,747],[408,258],[206,367],[367,778],[370,737],[302,767]],
442:[[422,890],[287,485],[139,460],None,[379,187],[165,339],[374,772],[375,732],[301,761]]}
ref=np.array([[2.6525,.775,.74],[2.841,.488,.86],[2.968,.510,.749],[2.968,.748,.749],[2.810,.358,.963],[2.967,.475,.870]])
tags=['corner','can','paper_back','paper_front','bottle','muzzle','green','white','purple']
def triangulate(v):
    Q=[]
    for j in range(len(tags)):
        def residual(x):
            return np.stack([project(v[i],x[None])[0]-np.array(points[j])*[1080./546,1920./970] for i,points in measured.items() if points[j] is not None]).ravel()
        if j==3:Q.append([np.nan]*3);continue
        fit=least_squares(residual,[3.,.84,.64],loss='soft_l1',f_scale=3.)
        Q.append(fit.x)
    return np.array(Q)
def up(theta):
    a=theta[0]
    return np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
def convert(q,t):
    return ((q-np.array([2.90,.93,.606]))@up(t).T)*t[1]+t[2:]
def local_camera(v,t):
    C=np.array(v['pose'])
    C[:3,3]=convert(C[:3,3],t);C[:3,:3]=up(t)@C[:3,:3]
    return C
def ray(v,C,xy,z):
    import cv2
    K=np.asarray(v['K'])
    p=np.array(xy,dtype=np.float64).reshape(-1,1,2)*np.array([1080./546,1920./970])
    uv=cv2.undistortPoints(p,K,np.array([v['radial'],0.,0.,0.])).reshape(-1,2)
    a=np.c_[uv,np.ones(len(uv))]@C[:3,:3].T
    return C[:3,3]+a*((z-C[2,3])/a[:,2])[:,None]
def solve():
    v=cameras();Q=triangulate(v)
    for j in (0,2,3,6,7,8):
        floor=[ray(v[i],np.array(v[i]['pose']),marks[j],.612 if j in [2,3] else .605)[0] for i,marks in measured.items() if marks[j] is not None]
        Q[j]=np.median(floor,axis=0)
    def residual(t):
        pred=convert(Q,t)
        weight=np.array([4.,1.15,1.,1.,1.,.8])
        return np.r_[((pred[:6]-ref)*weight[:,None]).ravel(),(pred[6:,2]-.740)*1.5,t[0]*.39,(t[1]-1.06)*.16]
    t=least_squares(residual,[0.,1.2,2.75,.71,.74],loss='soft_l1',f_scale=.030).x
    y=convert(Q,t);error=np.linalg.norm(y[:6]-ref,axis=1)
    print('ALIGNMENT',t.round(4),'error',np.round(error*1000,2))
    for k,p,b in zip(tags,Q,y):print(k,p.round(3),b.round(3))
    low=[]
    for i,xy in ((431,[265,648]),(442,[283,641])):
        hits=np.array([ray(v[i],local_camera(v[i],t),xy,z)[0] for z in [.80,.82,.84]])
        low.extend(hits.tolist())
        print('APPROXIMATE_USER_TARGET',i,hits.round(3))
    info=dict(photo_grid=[546,970],observations=measured,labels=tags,source=Q.tolist(),mapped=y.tolist(),map=t.tolist(),
              references=ref.tolist(),errors=error.tolist(),coffee_rim_sensitivity=low)
    (root/'Twin/desktop.json').write_text(json.dumps(info,indent=1))
if __name__=='__main__':solve()
