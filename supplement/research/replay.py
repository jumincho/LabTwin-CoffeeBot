"""Author an audit replay from recorded PhysX link transforms. Terminal frames are final, no smoothing."""
import numpy as np,json,sys
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdPhysics as P,Gf,UsdLux
from cases import families
d=Path('heldout')
def record(split,mode,i):
    data=np.load(d/f'links_{split}_{mode}.npz')
    names=data['names'];poses=data['link'][:,i];events=data['events'][:,i]
    n=int(events[:,7].sum())
    assert n>0 and np.all(events[:n,7]>0) and np.isfinite(poses[:n]).all()
    title=f'{split}_{mode}_{i:02d}'
    root=d/(title+'.usdc')
    st=Usd.Stage.CreateNew(str(root))
    G.SetStageMetersPerUnit(st,1.);G.SetStageUpAxis(st,'Z')
    st.SetDefaultPrim(G.Xform.Define(st,'/World').GetPrim())
    st.SetTimeCodesPerSecond(25);st.SetFramesPerSecond(25)
    st.SetStartTimeCode(0);st.SetEndTimeCode(n-1)
    for name,asset in [('G1','../../g1/g1_minimal.usd'),('Lab','../hq/LabField.usdc')]:
        G.Xform.Define(st,'/World/'+name).GetPrim().GetReferences().AddReference(asset)
    st.OverridePrim('/World/Lab/Collision').SetActive(False)
    st.OverridePrim('/World/Lab/Physics').SetActive(False)
    for p in list(st.Traverse()):
        if p.IsA(P.Joint):p.SetActive(False)
        if p.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        if p.HasAPI(P.ArticulationRootAPI):p.RemoveAPI(P.ArticulationRootAPI)
        if p.HasAPI(P.CollisionAPI):P.CollisionAPI(p).CreateCollisionEnabledAttr(False)
    for j,name in enumerate(names):
        link=st.GetPrimAtPath('/World/G1/'+name)
        xyz=link.GetAttribute('xformOp:translate');ori=link.GetAttribute('xformOp:orient')
        for t,row in enumerate(poses[:n,j].astype(float)):
            xyz.Set(Gf.Vec3d(*row[:3]),t);ori.Set(Gf.Quatd(row[6],*row[3:6]),t)
    def shape(name,cls,color,scale=None):
        g=cls.Define(st,'/World/'+name)
        g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        tr=g.AddTranslateOp();rot=g.AddRotateZOp()
        if scale:
            g.CreateSizeAttr(1.);g.AddScaleOp().Set(Gf.Vec3f(*scale))
        return g,tr,rot
    person,pt,_=shape('WalkerCollider',G.Capsule,(.078,.35,.77))
    person.CreateRadiusAttr(.27);person.CreateHeightAttr(1.15)
    seat,xt,_=shape('SecondCollider',G.Cube,(1.,.34,.058),(.616,.59,1.32))
    door,dt,dr=shape('DoorCollider',G.Cube,(.34,.24,.125),(.043,.856,2.025))
    wet,wt,_=shape('LowFrictionArea',G.Cube,(.09,.50,.53),(.49,.8,.004));wt.Set(Gf.Vec3d(1.195,4.6,.003))
    # This is a marker for the virtual holder XY, not a physically grasped rigid body.
    mug,mt,_=shape('VirtualCupXY',G.Cylinder,(.90,.92,.96))
    mug.CreateRadiusAttr(.031);mug.CreateHeightAttr(.059)
    palm=list(names).index('right_palm_link')
    for t,a in enumerate(events[:n].astype(float)):
        pt.Set(Gf.Vec3d(a[0],a[1],.85),t);xt.Set(Gf.Vec3d(a[2],a[3],.665),t)
        dt.Set(Gf.Vec3d(a[4],a[5],1.018),t);dr.Set(float(-np.rad2deg(a[6])),t)
        mt.Set(Gf.Vec3d(a[8],a[9],float(poses[t,palm,2])),t)
    light=UsdLux.DomeLight.Define(st,'/World/Light');light.CreateIntensityAttr(560.)
    cam=G.Camera.Define(st,'/World/Audit')
    cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(46.);cam.CreateFocalLengthAttr(19.)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.32,3.37,1.4),Gf.Vec3d(1.64,6.13,.70),Gf.Vec3d(0,0,1)).GetInverse())
    st.GetRootLayer().Save()
    print(root,n,len(names))
    return str(root)
if __name__=='__main__':
    split=sys.argv[1] if len(sys.argv)>1 else 'id'
    cases=np.load('suite/'+split+'.npy')
    score=lambda key:np.loadtxt(d/f'{split}_{key}.csv',delimiter=',',skiprows=1)[:32]
    baseline=score('initial');ppo=score('ppo')
    suc=lambda a:(a[:,1]==1)&(a[:,6]==0)
    picks={}
    for label,mask in [('gain',~suc(baseline)&suc(ppo)),('loss',suc(baseline)&~suc(ppo)),('failure',~suc(ppo))]:
        possible=np.flatnonzero(mask&(cases[:32,0]!=0))
        if len(possible):
            i=int(possible[0])
            picks[label]=dict(row=i,family=families[int(cases[i,0])],before=baseline[i].tolist(),after=ppo[i].tolist())
    rule=score('rule')
    for label,mask in [('rule_gain',~suc(rule)&suc(ppo)),('rule_loss',suc(rule)&~suc(ppo)),('spill',(ppo[:,6]>0)&(ppo[:,1]==1))]:
        possible=np.flatnonzero(mask&(cases[:32,0]!=0))
        if len(possible):
            i=int(possible[0])
            picks[label]=dict(row=i,family=families[int(cases[i,0])],before=rule[i].tolist(),after=ppo[i].tolist())
    for i in sorted(set(v['row'] for v in picks.values())):
        for mode in ('initial','rule','ppo'):record(split,mode,i)
    (d/(split+'_examples.json')).write_text(json.dumps(picks,indent=2))
