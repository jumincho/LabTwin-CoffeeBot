"""Display-only layer. Use the same link-local outer shells and finishes as the Cycles version.
The underlying time samples and articulated rig remain in the referenced USD."""
from native_stage import *
from native_check import test
def build():
    path=D/'G1Enamel.usdc'
    st=Usd.Stage.CreateNew(str(path))
    G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.)
    fin=dict(np.load(B/'tmp/trim/G1finish.npz'));aux=json.loads(str(fin['doc']))
    src=Usd.Stage.Open(str(D/'pt14.usdc'))
    st.SetTimeCodesPerSecond(50);st.SetFramesPerSecond(50)
    meta=list(aux['meshes'])
    prims=set(g for _,g,_ in meta);print('G1',len(prims),len(meta),flush=True)
    assert len(prims)>=36
    for link in prims:
        root='/World/G1/'+link
        assert src.GetPrimAtPath(root)
        for item in Usd.PrimRange(src.GetPrimAtPath(root)):
            p=str(item.GetPath())
            if '/DepthSensor' in p:continue
            if item.IsA(G.Gprim):
                G.Imageable(st.OverridePrim(p)).CreateVisibilityAttr().Set('invisible')
    for i,(name,link,col) in enumerate(meta):
        group='/World/G1/'+link+'/Coat'
        st.OverridePrim('/World/G1/'+link)
        G.Xform.Define(st,group)
        t=lambda key:fin[str(i)+key]
        m=mesh(st,group+'/'+Tf.MakeValidIdentifier(name)+'_'+str(i),t('p'),t('f'),t('c'))
        if name.startswith('Shell') and len(t('f'))>160:
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(t('n'))))
            m.SetNormalsInterpolation(G.Tokens.vertex)
        if len(col)>1:
            for j,tone in enumerate(col):
                pick=np.flatnonzero(t('m')==j).astype('i')
                if not len(pick):continue
                sub=S.MaterialBindingAPI.Apply(m.GetPrim()).CreateMaterialBindSubset('Part'+str(j),Vt.IntArray.FromNumpy(pick))
                material(st,sub,tone)
        else:material(st,m,col[0])
    st.GetRootLayer().Save()
def finish(tag):
    loc=D/(tag+'_rt.usdc')
    stage=Usd.Stage.CreateNew(str(loc))
    stage.GetRootLayer().subLayerPaths=['G1Enamel.usdc',tag+'.usdc']
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    stage.SetTimeCodesPerSecond(50);stage.SetFramesPerSecond(50)
    stage.SetStartTimeCode(0);stage.SetEndTimeCode(6036)
    stage.GetRootLayer().customLayerData={'sourceSHA256':checksum(R/('take_'+tag+'.npz')),'type':'Presentation materials only. Rigid motion capture 50 Hz.','trial':tag}
    G.SetStageUpAxis(stage,G.Tokens.z);G.SetStageMetersPerUnit(stage,1.)
    stage.GetRootLayer().Save()
    test(tag,'_rt')
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    for n in sys.argv[1:]:
        if n!='build':finish(n)
