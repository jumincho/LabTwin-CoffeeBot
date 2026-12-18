"""Produce a separate collision variant. Keep the RL baseline and all visual attributes frozen."""
from stability import *
from pxr import Usd, UsdGeom as G,UsdPhysics as P,Gf
src=Usd.Stage.Open('hq/LabField.usdc')
src.GetRootLayer().Export('hq/Compound.usdc')
st=Usd.Stage.Open('hq/Compound.usdc')
groups,stable=from_usd()
def create(name,seq):
    path='/Bench/Collision/'+name
    st.RemovePrim(path)
    G.Xform.Define(st,path)
    groups[name]=[]
    for j,(p,h,a) in enumerate(seq):
        b=G.Cube.Define(st,path+f'/piece_{j}')
        b.CreateSizeAttr(1.);b.CreateVisibilityAttr('invisible')
        b.AddTranslateOp().Set(Gf.Vec3d(*np.array(p,dtype=float)))
        b.AddRotateZOp().Set(float(a))
        b.AddScaleOp().Set(Gf.Vec3f(*map(float,2*np.array(h))))
        P.CollisionAPI.Apply(b.GetPrim())
        groups[name].append(geom(p,h,a))
for i in list(range(7,20))+[37]:
    key=f'box{i}';c,h,angle=groups[key][0]
    width,length,height=h
    H=float(2*height)
    pads=[([c[0],c[1],H-.022],[width,length,.022],angle)]
    for x in (-1,1):
        for y in (-1,1):
            pads.append(([c[0]+x*(width-.094),c[1]+y*(length-.105),(H-.044)/2],[.026,.026,(H-.044)/2],0))
    create(key,pads)
for i in range(20,37):
    key=f'box{i}';c,h,angle=groups[key][0]
    rad=np.radians(angle)
    f=np.array([-np.sin(rad),np.cos(rad)])
    def xy(d,z):return [*(c[:2]+f*d),z]
    create(key,[(xy(0,.045),[.285,.265,.045],angle),(xy(0,.245),[.038,.038,.155],angle),
                (xy(0,.436),[.242,.236,.036],angle),(xy(.239,.717),[.239,.035,.265],angle)])
# Restrict the overlapping back-wall cabinet and small bin to their free intervals.
create('box51',[([.291,(3.82+5.1245)/2,.274],[(5.1245-3.82)/2,.207,.274],90)])
create('box52',[([.291,(5.162+5.24)/2,.219],[(5.24-5.162)/2,.187,.219],90)])
st.GetRootLayer().Save()
reopened=Usd.Stage.Open('hq/Compound.usdc')
print('COLLIDERS',sum(p.HasAPI(P.CollisionAPI) for p in reopened.Traverse()))
# Read the USD after serialization before auditing.
for name,parts in groups.items():
    path=reopened.GetPrimAtPath('/Bench/Collision/'+name)
    if path and path.GetChildren():
        read=[]
        for ch in path.GetChildren():
            ts=lambda k:ch.GetAttribute('xformOp:'+k).Get()
            read.append(geom(ts('translate'),np.array(ts('scale'))/2,ts('rotateZ') or 0.))
        groups[name]=read
rows=audit(groups,stable)
Path('compound_support.json').write_text(json.dumps(rows,indent=2))
print('RESULT',len(rows),sum(int(x['stable']) for x in rows),sum(bool(x['overlap_m']) for x in rows))
