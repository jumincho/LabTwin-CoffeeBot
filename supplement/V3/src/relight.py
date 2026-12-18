"""Set the approximate diffuse light layout for the measured shell. No geometry is moved."""
def install(stage,power=2200.,window=0.,old=0.):
    from pxr import UsdLux,Gf,UsdGeom as G,Sdf
    # Wide, rectangular LED ceiling fixtures. The lamp coordinates follow the camera survey.
    rows=[(1.375,[1.72,4.35,6.99,9.56]),(4.24,[1.55,4.42,7.33,9.72]),(6.9,[1.64,4.35,7.23,9.9])]
    for j in range(3):
        it=stage.GetPrimAtPath('/World/Bounce'+str(j)).GetAttribute('inputs:intensity')
        it.Set(float(old)*float(it.Get()))
    for i,(x,ys) in enumerate(rows):
        for j,y in enumerate(ys):
            light=UsdLux.RectLight.Define(stage,f'/World/Studio/Panel{i}_{j}')
            light.CreateIntensityAttr(float(power))
            light.CreateWidthAttr(.326)
            light.CreateHeightAttr(1.167)
            light.CreateNormalizeAttr(False)
            light.CreateColorAttr(Gf.Vec3f(.993,.989,1.))
            light.AddTranslateOp().Set(Gf.Vec3d(x,y,2.329))
            light.GetPrim().CreateAttribute('inputs:visibleInPrimaryRay',Sdf.ValueTypeNames.Bool).Set(False)
    if window:
        for j,y in enumerate([2.,5.,8.55,10.8]):
            light=UsdLux.RectLight.Define(stage,f'/World/Studio/Daylight{j}')
            light.CreateIntensityAttr(float(window))
            light.CreateWidthAttr(1.54);light.CreateHeightAttr(1.73)
            light.CreateColorAttr(Gf.Vec3f(.84,.92,1.))
            light.AddTranslateOp().Set(Gf.Vec3d(7.86,y,1.55))
            light.AddRotateYOp().Set(90.)
            light.GetPrim().CreateAttribute('inputs:visibleInPrimaryRay',Sdf.ValueTypeNames.Bool).Set(False)
