"""Batch Cartesian trajectory optimization of a recorded arm. No physics is re-stepped."""
import numpy as np,sys
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d as smooth
from pathlib import Path
from fluid import process
BASE=Path(__file__).resolve().parent
def optimize(name):
    d=np.load(BASE/(name+'.npz'));poses=d['poses'].astype(float)
    names=d['names'].tolist();dr=d['drinks'].copy()
    catch=np.nonzero(dr[:,0]==5)[0][0];times=np.arange(len(dr))
    links=[names.index('right_'+n+'_link') for n in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow_pitch','elbow_roll','palm','three','four','five','six','zero','one','two']]
    p=poses[:,links,:3].copy()
    r=R.from_quat(poses[:,links,3:].reshape(-1,4)).as_matrix().reshape(-1,len(links),3,3)
    def handle():return p[:,5]+r[:,5]@np.array([.084,.042,0.])
    def ease(q):
        q=np.clip(q,0,1)[:,None]
        return q*q*(3.-2*q)
    # Switch to the hand target with zero slope, then slide the mug out horizontally.
    aim=smooth(handle(),5.8,axis=0)
    rest=np.array([5.001,10.985,.833])
    drawn=rest+ease((times-catch-16)/55)*np.array([.016,-.18,.016])
    blend=ease((times-catch-50)/40)
    aim=(1-blend)*drawn+blend*aim
    blend=ease((times-catch+24)/22)
    aim=blend*aim+(1-blend)*handle()
    # Joint frames and limits in the Unitree 37-DOF USD asset.
    from arm import A
    tor=R.from_quat(poses[:,names.index('torso_link'),3:]).as_matrix()
    parent=np.stack([tor@A,r[:,0]@A.T,r[:,1],r[:,2],r[:,3]],axis=1)
    q=R.from_matrix((parent.transpose(0,1,3,2)@r[:,:5]).reshape(-1,3,3)).as_rotvec().reshape(-1,5,3)
    ids=[1,0,2,1,0]
    q=q[:,np.arange(5),ids]
    q0=q.copy()
    for k in range(15):
        axes=np.stack([r[:,j,:,a] for j,a in enumerate(ids)],axis=1)
        point=handle()
        J=np.cross(axes,point[:,None,:]-p[:,:5]).transpose(0,2,1)
        residual=aim-point
        dq=(J.transpose(0,2,1)@np.linalg.solve(J@J.transpose(0,2,1)+.00035*np.eye(3),residual[:,:,None])).squeeze(-1)
        new=np.clip(q+np.clip(dq,-.10,.10),[-2.96,-2.25,-2.61,-.226,-2.09],[2.79,1.58,2.61,3.42,2.09])
        new[:catch-24]=q[:catch-24]
        for j,a in enumerate(ids):
            m=R.from_rotvec((new[:,j]-q[:,j])[:,None]*r[:,j,:,a]).as_matrix()
            p[:,j+1:]=p[:,j,None,:]+(m@(p[:,j+1:]-p[:,j,None,:]).transpose(0,2,1)).transpose(0,2,1)
            r[:,j:]=m[:,None]@r[:,j:]
        q=new
    dr[catch:,2:5]=handle()[catch:]
    print('IK residual mm',np.percentile(np.linalg.norm((aim-handle())[catch:],axis=1)*1000,[50,95,100]))
    poses[:,links,:3]=p
    poses[:,links,3:]=R.from_matrix(r.reshape(-1,3,3)).as_quat().reshape(-1,len(links),4)
    np.savez_compressed(BASE/(name+'_ik.npz'),**{**dict(d), 'poses':poses, 'drinks':dr, 'd_joint':q-q0})
    process(name+'_ik')
if __name__=='__main__':
    for name in sys.argv[1:]:optimize(name)
