"""Closed-form 7-axis G1 inverse kinematics derived from the USD joint frames.
Batched on CUDA with Warp. Output is a desired PD position, not a pose write.
"""
import warp as wp
import torch
import math
@wp.func
def xr(a:float):
    return wp.quat(wp.sin(a*.5),0.,0.,wp.cos(a*.5))
@wp.func
def yr(a:float):
    return wp.quat(0.,wp.sin(a*.5),0.,wp.cos(a*.5))
@wp.func
def zr(a:float):
    return wp.quat(0.,0.,wp.sin(a*.5),wp.cos(a*.5))
@wp.func
def wrap_angle(a:float):
    return wp.atan2(wp.sin(a),wp.cos(a))
@wp.kernel
def solve(t:wp.array2d(dtype=float),g:wp.array2d(dtype=float),out:wp.array2d(dtype=float)):
    i=wp.tid()
    T=wp.vec3(t[i,0],t[i,1],t[i,2])
    torso=wp.normalize(wp.quat(t[i,3],t[i,4],t[i,5],t[i,6]))
    target=wp.vec3(g[i,0],g[i,1],g[i,2])
    R=wp.normalize(wp.quat(g[i,3],g[i,4],g[i,5],g[i,6]))
    K=0.27925268
    A=xr(-K)
    wr=target-wp.quat_rotate(R,wp.vec3(.111,0.,0.))
    sh=wp.vec3(-.0025,-.15394564,.27361301)
    w=wp.quat_rotate_inv(A,wp.quat_rotate_inv(torso,wr-T)-sh)
    # Pick the redundant upper-arm yaw so the elbow stays clear of the torso.
    q2=wp.clamp(.86*wp.atan2(w[1],wp.max(w[0],.04))+.09+g[i,8],-1.65,1.65)
    u=wp.vec3(-.00354,-.0062424,-.1032)+wp.quat_rotate(zr(q2),wp.vec3(0.,-.00189,-.0855))
    m=u[0]*wp.cos(q2)+u[1]*wp.sin(q2)
    beta=(wp.dot(w,w)-wp.dot(u,u)-.0484)/(.44*wp.sqrt(m*m+u[2]*u[2]))
    q3=wp.clamp(wp.asin(wp.clamp(beta,-1.,1.))-wp.atan2(m,-u[2]),-.221,1.54)
    v=u+wp.quat_rotate(zr(q2)*yr(q3),wp.vec3(.22,0.,0.))
    qv=wp.asin(wp.clamp(w[1]/wp.sqrt(v[1]*v[1]+v[2]*v[2]),-.998,.998))-wp.atan2(v[1],-v[2])
    q1=wp.clamp(qv-K,-2.20,1.54)
    q0=wp.clamp(wrap_angle(wp.atan2(w[0],w[2])-wp.atan2(v[0],v[1]*wp.sin(qv)+v[2]*wp.cos(qv))),-2.90,2.74)
    rel=wp.quat_to_matrix(wp.quat_inverse(torso*A*yr(q0)*xr(q1+K)*zr(q2)*yr(q3))*R)
    q4=wp.clamp(wp.atan2(-rel[1,2],rel[2,2]),-2.08,2.08)
    q5=wp.asin(wp.clamp(rel[0,2],-1.,1.))
    q6=wp.clamp(wp.atan2(-rel[0,1],rel[0,0]),-2.16,2.16)
    out[i,0]=q0
    out[i,1]=q1
    out[i,2]=q2
    out[i,3]=q3
    out[i,4]=q4
    out[i,5]=q5
    out[i,6]=q6
    out[i,7]=-g[i,7]
    out[i,8]=g[i,7]
def ik(torso,goal):
    out=torch.empty_like(goal,memory_format=torch.contiguous_format)
    wp.launch(solve,dim=torso.shape[0],inputs=[wp.from_torch(torso),wp.from_torch(goal)],outputs=[wp.from_torch(out)],device=str(torso.device),stream=wp.stream_from_torch(torch.cuda.current_stream()))
    return out
def rot(q,r):
    v=q[...,0:3]
    y=2*torch.cross(v,r,dim=-1)
    return r+q[...,3:4]*y+torch.cross(v,y,dim=-1)
def qmul(q,p):
    w=q[...,3:4];v=p[...,3:4]
    x=q[...,:3];y=p[...,:3]
    return torch.cat((w*y+v*x+torch.cross(x,y,dim=-1),w*v-(x*y).sum(-1,keepdim=True)),-1)
def mat(q):
    x,y,z,w=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)
def grip(p):
    return torch.cat((p[:,:3]+.111*mat(p[:,3:])[:,:,0],p[:,3:]),1)
