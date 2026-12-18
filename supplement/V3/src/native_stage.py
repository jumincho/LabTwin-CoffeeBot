"""Editable animation-only USD layer using the original 50 Hz rigid link states.
Uses the authored room USD and USD Preview Surface. No dynamics are re-simulated.
"""
from pathlib import Path
import hashlib,json,os,sys,math,re,time
import numpy as np
from pxr import Usd,UsdGeom as G,UsdShade as S,UsdSkel as K,UsdLux,UsdPhysics as P,Sdf,Gf,Tf,Vt
from benchmark import checksum
from movement import spill
B=Path(__file__).resolve().parents[1];R=B/'records';D=B/'Replay'
D.mkdir(exist_ok=True)
MCH='/World/Lab/Counter__Brew_counter/BREW_____machine'
def v3(x):return Gf.Vec3d(*map(float,x))
def mx(a):return Gf.Matrix4d(np.asarray(a,dtype=float).T.tolist())
def mesh(st,path,p,n,ii):
    a=G.Mesh.Define(st,path)
    a.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p,dtype='f')))
    a.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(n,dtype='i')))
    a.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(ii,dtype='i')))
    a.CreateSubdivisionSchemeAttr(G.Tokens.none)
    a.CreateDoubleSidedAttr(True)
    return a
def material(st,node,col,uv='',em=0.):
    rgb=list(map(float,col[:3]));spec=list(map(float,col[3:]))
    key=hashlib.sha256(str((rgb,spec,uv,em)).encode()).hexdigest()[:13]
    loc='/World/Print/V'+key
    if not st.GetPrimAtPath(loc):
        mt=S.Material.Define(st,loc)
        p=S.Shader.Define(st,loc+'/Surface');p.CreateIdAttr('UsdPreviewSurface')
        T=Sdf.ValueTypeNames
        base=p.CreateInput('diffuseColor',T.Color3f)
        if not uv:base.Set(Gf.Vec3f(*rgb))
        else:
            reader=S.Shader.Define(st,loc+'/UV');reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname',T.Token).Set('st')
            pic=S.Shader.Define(st,loc+'/Image');pic.CreateIdAttr('UsdUVTexture')
            pic.CreateInput('st',T.Float2).ConnectToSource(reader.CreateOutput('result',T.Float2))
            pic.CreateInput('file',T.Asset).Set(Sdf.AssetPath(uv))
            pic.CreateInput('sourceColorSpace',T.Token).Set('raw')
            pic.CreateInput('scale',T.Float4).Set(Gf.Vec4f(.842,.548,.361,1.))
            pic.CreateInput('bias',T.Float4).Set(Gf.Vec4f(.017,.012,.008,0.))
            base.ConnectToSource(pic.CreateOutput('rgb',T.Float3))
        p.CreateInput('roughness',T.Float).Set(spec[0])
        p.CreateInput('metallic',T.Float).Set(spec[1])
        if em:p.CreateInput('emissiveColor',T.Color3f).Set(Gf.Vec3f(*rgb)*em)
        mt.CreateSurfaceOutput().ConnectToSource(p.ConnectableAPI(),'surface')
    S.MaterialBindingAPI.Apply(node.GetPrim()).Bind(S.Material.Get(st,loc))
def show(g,on):
    op=G.Imageable(g).CreateVisibilityAttr()
    for i in np.r_[0,np.flatnonzero(np.diff(on.astype('i'))!=0)+1]:
        op.Set('inherited' if on[i]else'invisible',int(i))
def sample_pose(prim,vals,scale=1.):
    a=G.Xformable(prim)
    a.ClearXformOpOrder()
    t=a.AddTranslateOp(opSuffix='recording')
    r=a.AddOrientOp(G.XformOp.PrecisionDouble,opSuffix='recording')
    if scale!=1.:a.AddScaleOp(opSuffix='costume').Set(Gf.Vec3f(float(scale)))
    assert vals.shape==(6037,7)and np.isfinite(vals).all()
    rot=vals[:,3:7].astype('d')
    # USD extracts axis angles. Normalize floating-point roundoff in float64 to
    # retain tiny tilts whose float32 scalar component rounded to exactly 1.
    rot/=np.linalg.norm(rot,axis=1,keepdims=True)
    rot[1:]*=np.where((rot[1:]*rot[:-1]).sum(-1)<0.,-1.,1.).cumprod()[:,None]
    quats=Vt.QuatdArray.FromNumpy(np.ascontiguousarray(rot,'d'))
    positions=Vt.Vec3dArray.FromNumpy(np.ascontiguousarray(vals[:,:3],'d'))
    for i,(q,p)in enumerate(zip(quats,positions)):
        r.Set(q,i);t.Set(p,i)
def guests(st,tag,track):
    folder=R/('guests_'+tag)
    info=json.loads((folder/'manifest.json').read_text())
    assert info['source']==checksum(R/('take_'+tag+'.npz'))
    for person in info['actors']:
        i=person['slot']
        path='/World/Walking/Actor'+str(i)
        f=folder/f'person{i}.npz';assert person['sha256']==checksum(f)
        d=dict(np.load(f))
        root=K.Root.Define(st,path)
        sample_pose(root.GetPrim(),d['root'],d['factor'])
        if not person['seat']:assert np.max(abs(d['root'][:,:2]-track['actors'][:,2*i:2*i+2]))<2e-5
        root.CreateExtentAttr().Set([(-1.2,-1.2,-.5),(1.2,1.2,2.4)])
        rig=K.Skeleton.Define(st,path+'/Skeleton')
        tags=[str(k)for k in d['names']]
        rig.CreateJointsAttr(tags)
        bind=[Gf.Matrix4d(1).SetTranslate(v3(x)) for x in d['rest']]
        rig.CreateBindTransformsAttr(bind);rig.CreateRestTransformsAttr(bind)
        anim=K.Animation.Define(st,path+'/Action')
        anim.CreateJointsAttr(tags)
        t=anim.CreateTranslationsAttr();r=anim.CreateRotationsAttr()
        anim.CreateScalesAttr([Gf.Vec3h(1)]*len(tags))
        K.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        K.BindingAPI.Apply(root.GetPrim()).CreateSkeletonRel().SetTargets([rig.GetPath()])
        for j,q in zip(d['ticks'],d['change']):
            t.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(d['rest']+q[:,:3],dtype='f')),int(j))
            r.Set(Vt.QuatfArray.FromNumpy(np.ascontiguousarray(q[:,3:],dtype='f')),int(j))
        palette=dict(phone='212338',hair='291C19',eye='291c1e',face='D19A79',specs='312D35',shoe='282930',
                 shirt=d['kit'][0],knit=d['kit'][0],pants=d['kit'][1])
        for l,name in enumerate(d['kinds']):
            a=lambda s:d[str(l)+'_'+s]
            m=mesh(st,path+'/Piece'+str(l)+'_'+name,a('vertices'),a('faces'),a('corners'))
            api=K.BindingAPI.Apply(m.GetPrim())
            api.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
            api.CreateJointIndicesPrimvar(False,a('indices').shape[1]).Set(Vt.IntArray.FromNumpy(a('indices').astype('i').ravel()))
            api.CreateJointWeightsPrimvar(False,a('weights').shape[1]).Set(Vt.FloatArray.FromNumpy(a('weights').astype('f').ravel()))
            uv=''
            if name=='face':
                coords=G.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.faceVarying)
                coords.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(a('uv'),'f')))
                uv='../records/guests_'+tag+'/face'+str(i)+'.png'
            color=[(int(str(palette[name])[j:j+2],16)/255)**2.2 for j in (0,2,4)]
            material(st,m,color+[.39 if name in ['shoe','hair']else .61,0.],uv)
def water(st,d):
    n=48
    angle=np.arange(n)*(2.*np.pi/n)
    circle=np.c_[np.cos(angle),np.sin(angle)]
    for i,key in enumerate(['fluid','rinse']):
        p='/World/Cup'+str(i)+'/Surface'
        water=d[key];h=water[:,4].astype('d')
        q=.0245+h*7.75/73.
        tints=[[.086,.019,.003,.123,0.],[.55,.72,.85,.138,.06]]
        for l,scale in enumerate([1.,.88]):
            uv=circle*scale
            if l==0:
                uv=np.vstack([circle,circle*.88])
                idx=np.array([[u,(u+1)%n,(u+1)%n+n,u+n] for u in range(n)],'i')
            else:
                uv=np.vstack([uv,[[0.,0.]]])
                idx=np.array([[u,(u+1)%n,n] for u in range(n)],'i')
            a=mesh(st,p+str(l),np.zeros((len(uv),3)),np.full(n,idx.shape[1]),idx.ravel())
            material(st,a,[.432,.173,.041,.14,0.]if not (l or i)else tints[i])
            show(a,h>=.00015)
            points=np.empty((len(h),len(uv),3),'f')
            points[:,:,:2]=q[:,None,None]*uv[None]
            points[:,:,2]=h[:,None]-.034+water[:,:2]@uv.T*.02345/.0235
            att=a.GetPointsAttr()
            for j in np.flatnonzero(h>=.00015):att.Set(Vt.Vec3fArray.FromNumpy(points[j]),int(j))
            a.CreateExtentAttr().Set([(-.042,-.042,-.09),(.042,.042,.09)])
        for k in [0,1]:
            a=G.Cylinder.Define(st,'/World/Spout/Flow%d%d'%(i,k));a.CreateRadiusAttr(.00165);a.CreateHeightAttr(1)
            step=d['status'][:,3 if i else 4]>.00001;show(a,step)
            tr=a.AddTranslateOp();size=a.AddScaleOp()
            for j in np.flatnonzero(step):
                src=.808+h[j]
                tr.Set(Gf.Vec3d(5.001+.014*(2*k-1),11.057,float((src+.9115)*.5)),int(j))
                size.Set(Gf.Vec3f(1.,1.,float(.9115-src)),int(j))
            material(st,a,tints[i])
def props(st,d,trim,doc):
    base='/World/PrintObjects/'
    groups={k:base+k for k in ['Lid','Machine','Beans']}
    groups.update(Sensor='/World/G1/right_inner_link/DepthSensor')
    groups.update({'Cup'+str(i):'/World/Cup'+str(i) for i in range(3)})
    for path in groups.values():G.Xform.Define(st,path)
    for part in ['Top_ledge','Top_grille','Front_cowling','Brew_group']+['Grille_rim_%03d'%j for j in range(3,11)]:
        a=st.GetPrimAtPath(MCH+'/Casework/'+part)
        if a:a.SetActive(False)
    st.GetPrimAtPath(MCH+'/BREW_____hopper_lid').SetActive(False)
    for i,(name,g,col)in enumerate(doc['meshes']):
        id=groups[g]+'/'+Tf.MakeValidIdentifier(name)+'_'+str(i)
        t=lambda k:trim[str(i)+k]
        m=mesh(st,id,t('p'),t('f'),t('c'))
        if len(col)>1:
            for j,color in enumerate(col):
                pick=np.flatnonzero(t('m')==j).astype('i')
                sub=S.MaterialBindingAPI.Apply(m.GetPrim()).CreateMaterialBindSubset('Part'+str(j),Vt.IntArray.FromNumpy(pick))
                material(st,sub,color)
        else:material(st,m,col[0],em=1.5 if name=='Range valid'else 0.)
        if name=='Range valid':
            on=np.zeros(len(d['body']),bool)
            on[974:1074]=d['bean_scan'][:,1]>=0
            show(m,on)
    u=d['panel']
    lid=G.Xform.Get(st,groups['Lid']).AddTranslateOp()
    dose=G.Xform.Get(st,groups['Beans']).AddTranslateOp()
    tr=d['actors']
    for n,a in [('Door_A_____hinge',-tr[:,9]),('S04__Chair_04_____retractable',tr[:,6])]:
        prim=st.GetPrimAtPath('/World/Lab/'+n)
        rot=prim.GetAttribute('xformOp:rotateXYZ')
        xy=prim.GetAttribute('xformOp:translate')
        for j,v in enumerate(a):
            rot.Set(Gf.Vec3f(0,0,float(np.rad2deg(v))),j)
            if n.startswith('S04'):xy.Set(v3([*tr[j,4:6],0.]),j)
    for i,name in enumerate(['Power','Double','Aroma','Espresso']):
        a=st.GetPrimAtPath(MCH+'/KEY_%d_____%s'%(i+1,name)).GetAttribute('xformOp:translate')
        p=a.Get()
        for j,h in enumerate(u[:,i]):a.Set(p+Gf.Vec3d(0,float(h),0),j)
    for i,q in enumerate([1,4,5,5,6]):
        p,=[x for x in st.Traverse()if x.GetName()=='LED'+str(i)]
        show(p,d['status'][:,0]>=q)
    for j,h in enumerate(u[:,4]):
        lid.Set(Gf.Vec3d(5.001,11.06+float(h),1.139),j)
        dose.Set(Gf.Vec3d(0.,0.,-float(d['status'][j,2]/d['fill'])*18/3528),j)
    for i in range(2):spill(st,i,int(d['scenarios'][4+i]),int(d['uid']))
def cameras(st,doc):
    def lens(path):
        a=G.Camera.Define(st,path)
        a.CreateClippingRangeAttr(Gf.Vec2f(.006,100.))
        a.CreateHorizontalApertureAttr(36.);a.CreateVerticalApertureAttr(25.2)
        return a.AddTransformOp(),a.CreateFocalLengthAttr()
    movie,zoom=lens('/World/Program')
    for f,k,m,v in doc['shots']:
        a,b=lens('/World/Camera/'+Tf.MakeValidIdentifier(k))
        a.Set(mx(m));b.Set(float(v))
        if f<0:continue
        if not f:
            movie.Set(mx(m));zoom.Set(float(v))
        else:
            movie.Set(mx(old),f-.001);zoom.Set(float(oldf),f-.001)
        movie.Set(mx(m),f);zoom.Set(float(v),f)
        old,oldf=m,v
def create(tag):
    assert tag in ['pt14','pp14','pt47','pb47','pt28','pb28']
    data=dict(np.load(R/('take_'+tag+'.npz')))
    trim=dict(np.load(B/'tmp'/'trim'/(tag+'.npz')));doc=json.loads(str(trim['doc']))
    assert checksum(R/('take_'+tag+'.npz'))==doc['src']
    path=D/(tag+'.usdc')
    scene=Usd.Stage.CreateNew(str(path))
    scene.GetRootLayer().subLayerPaths=['../visual/LabTwin_H1.usda']
    scene.SetDefaultPrim(scene.GetPrimAtPath('/World'))
    scene.SetTimeCodesPerSecond(50);scene.SetFramesPerSecond(50)
    scene.SetStartTimeCode(0);scene.SetEndTimeCode(6036)
    scene.GetRootLayer().customLayerData={'sourceSHA256':doc['src'],'type':'Rigid motion capture, non interactive','uid':str(int(data['uid'])),'trial':tag}
    G.SetStageUpAxis(scene,G.Tokens.z);G.SetStageMetersPerUnit(scene,1.)
    g=G.Xform.Define(scene,'/World/G1').GetPrim();g.GetReferences().AddReference('../assets/G1Reach.usda')
    for a in list(Usd.PrimRange(g)):
        if a.IsInstance():a.SetInstanceable(False)
    for a in list(Usd.PrimRange(g)):
        if a.IsA(P.Joint):a.SetActive(False);continue
        if a.HasAPI(P.RigidBodyAPI):P.RigidBodyAPI(a).CreateRigidBodyEnabledAttr(False)
        if a.HasAPI(P.ArticulationRootAPI):a.RemoveAPI(P.ArticulationRootAPI)
        if a.HasAPI(P.CollisionAPI):P.CollisionAPI(a).CreateCollisionEnabledAttr(False)
    for q in ['Cap','Faceplate']:
        a=G.Sphere.Define(scene,'/World/G1/head_link/'+q);a.CreateRadiusAttr(1)
        face=q=='Faceplate'
        a.AddTranslateOp().Set(v3([.031,0,.419]if face else[-.013,0,.428]))
        a.AddScaleOp().Set(Gf.Vec3f(*([.030,.055,.049]if face else[.061,.057,.073])))
        material(scene,a,[.007,.011,.019,.17,.25]if face else[.053,.063,.077,.38,.25])
    key=UsdLux.DomeLight.Define(scene,'/World/Fill')
    key.CreateIntensityAttr(264.);key.CreateColorAttr(Gf.Vec3f(.94,.96,1.))
    props(scene,data,trim,doc)
    for j,n in enumerate(data['body_names']):sample_pose(scene.GetPrimAtPath('/World/G1/'+n),data['body'][:,j])
    for i in range(3):sample_pose(scene.GetPrimAtPath('/World/Cup'+str(i)),data['cups'][:,i])
    water(scene,data);cameras(scene,doc)
    guests(scene,tag,data)
    print('BUILT',tag,flush=True)
    scene.GetRootLayer().Save()
    print('SAVED',path,checksum(path),path.stat().st_size,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:create(n)
