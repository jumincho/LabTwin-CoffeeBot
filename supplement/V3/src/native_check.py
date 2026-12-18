"""Open the on-disk authored stage. Compare every rigid-body sample, skin probes and source file dependency."""
from pathlib import Path
from pxr import Usd,UsdGeom as G,UsdUtils as U,UsdSkel as K,UsdPhysics as P,Gf,Vt
import sys,hashlib,json,numpy as np
from benchmark import checksum
B=Path(__file__).resolve().parents[1];R=B/'records';D=B/'Replay'
def test(tag,suffix=""):
    path=D/(tag+suffix+'.usdc')
    layers,assets,bad=U.ComputeAllDependencies(str(path))
    assert set(bad)<={'OmniPBR.mdl'},bad
    items=[Path(x.realPath)for x in layers]+[Path(f) for f in assets]
    deps={q.resolve().relative_to(B.parent).as_posix():checksum(q)for q in items}
    s=Usd.Stage.Open(str(path));dpath=R/('take_'+tag+'.npz')
    d=dict(np.load(dpath));assert s.GetRootLayer().customLayerData['sourceSHA256']==checksum(dpath)
    assert s.GetStartTimeCode()==0 and s.GetEndTimeCode()==6036 and s.GetTimeCodesPerSecond()==s.GetFramesPerSecond()==50
    nodes=['/World/G1/'+x for x in d['body_names']]+['/World/Cup'+str(i)for i in range(3)]
    expected=np.concatenate([d['body'],d['cups']],axis=1)
    flags=['Door_A_____hinge','S04__Chair_04_____retractable']
    for p in s.Traverse():
        if p.HasAPI(P.RigidBodyAPI):assert not P.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
        assert not p.IsA(P.Joint)
    dp=[];dq=[]
    for i,n in enumerate(nodes):
        obj=s.GetPrimAtPath(n)
        a=obj.GetAttribute('xformOp:translate:recording')
        b=obj.GetAttribute('xformOp:orient:recording')
        assert a.GetTimeSamples()==b.GetTimeSamples()==list(range(6037))
        t=np.array([tuple(a.Get(j))for j in range(6037)])
        r=np.asarray(Vt.QuatdArray([b.Get(j)for j in range(6037)]))
        x=expected[:,i]
        dp.append(np.linalg.norm(t-x[:,:3],axis=1).max())
        dq.append(np.minimum(np.linalg.norm(r-x[:,3:],axis=1),np.linalg.norm(r+x[:,3:],axis=1)).max())
        for j in [0,496,1014,1016,2108,2602,2777,3100,3716,3840,4210,4700,5082,5818,6036]:
            mat=G.Xformable(obj).ComputeLocalToWorldTransform(j)
            assert np.linalg.norm(np.array(mat.ExtractTranslation())-x[j,:3])<1.e-5
            assert np.max(abs(np.array(mat)[:3,:3]-np.array(Gf.Matrix3d(Gf.Quatd(float(x[j,6]),*map(float,x[j,3:6]))))))<1e-5
    assert len(nodes)==43 and max(dp)<1.e-5 and max(dq)<2.e-5
    lid=s.GetPrimAtPath('/World/PrintObjects/Lid').GetAttribute('xformOp:translate')
    dy=max(abs(lid.Get(j)[1]-11.06-float(d['panel'][j,4]))for j in range(6037))
    assert dy<1.e-6
    probes=[]
    folder=R/('guests_'+tag)
    for record in json.loads((folder/'manifest.json').read_text())['actors']:
        actor=record['slot']
        a=dict(np.load(folder/f'person{actor}.npz'))
        c=K.Cache();head='/World/Walking/Actor'+str(actor)
        root=K.Root.Get(s,head);assert c.Populate(root,Usd.PrimDefaultPredicate)
        sk=c.GetSkelQuery(K.Skeleton.Get(s,head+'/Skeleton'))
        for j,part in enumerate(a['kinds']):
            route=head+'/Piece'+str(j)+'_'+part
            q=c.GetSkinningQuery(s.GetPrimAtPath(route));assert q
            for i,tick in enumerate(a['verify_at']):
                trs=sk.ComputeSkinningTransforms(int(tick))
                pts=G.Mesh.Get(s,route).GetPointsAttr().Get()
                assert q.ComputeSkinnedPoints(trs,pts,int(tick))
                probes.extend(np.linalg.norm(np.asarray(pts)[a[str(j)+'_probe']]-a[str(j)+'_test'][i],axis=1).tolist())
    assert probes and max(probes)<.00001
    info=dict(tag=tag+suffix,source=checksum(dpath),id=int(d['uid']),success=bool(d['success']),sample_hz=50,rigid_poses=len(nodes)*6037,
              position_error_m=float(max(dp)),quaternion_error=float(max(dq)),slider_y_error_m=dy,skin_probe_error_m=max(probes),
              skin_probes=len(probes),system_materials=list(bad),dependencies=deps)
    path.with_suffix('.json').write_text(json.dumps(info,indent=1))
    print('CHECKED',tag,len(items),info['rigid_poses'],info['position_error_m'],info['quaternion_error'],dy,max(probes),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:test(tag)
