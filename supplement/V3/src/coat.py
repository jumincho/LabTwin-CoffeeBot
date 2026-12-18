"""Optional PBR finish in the film stage. Geometry, motion and sensor states are immutable."""
def install(stage,cover='ivory'):
    from pxr import Gf,Usd,UsdShade as S,Sdf,UsdLux,UsdGeom as G
    top=stage.GetPrimAtPath('/World/G1')
    for p in list(top.GetChildren()):
        v=p.GetChild('visuals')
        if v and v.IsInstance():v.SetInstanceable(False)
    count=0
    def color(rgb):
        return Gf.Vec3f(*[float(x) for x in rgb])
    for p in Usd.PrimRange(top):
        if not p.IsA(S.Shader) or p.GetName()!='Shader':continue
        ref=str(p.GetPath())
        surf=S.Shader(p)
        if 'material_B3B3B3' in ref:
            c=(.86,.90,.932); rough=.276;metal=.104
            if 'ankle_pitch' in ref or 'shoulder_yaw' in ref or 'hip_yaw' in ref:c=(.461,.540,.615);rough=.265;metal=.54
            if any(s in ref for s in ['_palm_','_five_','_zero_','_two_','_one_','_four_','_six_','_three_']):
                c=(.133,.176,.19);rough=.39;metal=.24
            if cover=='jade' and ('shoulder_pitch' in ref or 'hip_roll' in ref):
                c=(.012,.299,.274);metal=.24;rough=.25
        else:
            c=(.018,.025,.036);rough=.315;metal=.32
            if 'head_link' in ref:c=(.008,.015,.023);metal=.535;rough=.094
            if 'ankle_roll' in ref:metal=.05;rough=.6;c=(.026,.031,.037)
        surf.CreateInput('diffuse_color_constant',Sdf.ValueTypeNames.Color3f).Set(color(c))
        surf.CreateInput('reflection_roughness_constant',Sdf.ValueTypeNames.Float).Set(float(rough))
        surf.CreateInput('metallic_constant',Sdf.ValueTypeNames.Float).Set(float(metal))
        count+=1
    print('COATING',count,cover,flush=True)
    assert count>=28
def panels(stage,amount=.035):
    """Soft reflected daylight from the windows and walls. Static with respect to the room."""
    from pxr import UsdLux, Gf,Sdf
    lightset=[((2.54,8.40,1.92),(0,-90,5),1.46,.84,114.),((5.9,9.56,2.12),(0,75,6),1.2,.95,140.),
        ((1.22,5.88,2.11),(0,-55,25),1.2,1.10,118.),((.69,2.36,2.24),(0,-53,-24),.75,1.1,114.),
        ((3.16,1.32,2.13),(0,42,65),1.08,.68,145.)]
    for i,(xyz,angles,w,h,watts) in enumerate(lightset):
        light=UsdLux.RectLight.Define(stage,f'/World/WallReturn/R{i}')
        light.CreateIntensityAttr(float(watts*amount))
        light.CreateColorAttr(Gf.Vec3f(.915,.966,1.))
        light.CreateNormalizeAttr(False)
        light.CreateWidthAttr(w);light.CreateHeightAttr(h)
        light.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        light.AddRotateXYZOp().Set(Gf.Vec3f(*angles))
        light.GetPrim().CreateAttribute('inputs:visibleInPrimaryRay',Sdf.ValueTypeNames.Bool).Set(False)
