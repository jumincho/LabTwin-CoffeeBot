"""G1 arm calibration in metres. Forward kinematics use the USD joint frames."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from math import sin,cos
def X(t):return np.array([[1,0,0],[0,cos(t),-sin(t)],[0,sin(t),cos(t)]])
def Y(t):return np.array([[cos(t),0,sin(t)],[0,1,0],[-sin(t),0,cos(t)]])
def Z(t):return np.array([[cos(t),-sin(t),0],[sin(t),cos(t),0],[0,0,1]])
A=X(np.deg2rad(-16))
p0=np.array([-.0025,-.10396,.25928])
def fk(q):
    R=A@Y(q[0]);p=p0-.052*R[:,1]
    R=R@A.T@X(q[1])
    p=p+R@[-.00354,-.0062424,-.1032]
    R=R@Z(q[2])
    p=p+R@[0,-.00189,-.0855]
    R=R@Y(q[3])@X(q[4])
    return p+.22*R[:,0],R
TIP=np.array([.1751,-.0004,.02395])
GRIP=np.array([.084,.042,0.])
def solve(torso,aim,q,off=TIP):
    W=Rot.from_quat(torso[3:]).as_matrix()
    obs=W.T@(np.array(aim)-torso[:3])
    def f(x):
        p,R=fk(x)
        wr=W@R
        return np.r_[p+R@off-obs,.012*wr[2,:2],.004*wr[0,0], .014*(x-q),.005*(x-[-.9,-.25,.1,.6,0])]
    return least_squares(f,q,bounds=([-2.89,-2.2,-2.5,-.22,-2.05],[2.74,1.45,2.4,2.5,2.05]),max_nfev=6,ftol=1.e-5).x
def sample(poses,t):
    j=np.searchsorted([p[0] for p in poses],t)
    if j==0:return np.array(poses[0][1:])
    if j==len(poses):return np.array(poses[-1][1:])
    a,b=poses[j-1],poses[j]
    w=(t-a[0])/(b[0]-a[0]);w=w*w*(3-2*w)
    return np.array(a[1:])*(1-w)+np.array(b[1:])*w
