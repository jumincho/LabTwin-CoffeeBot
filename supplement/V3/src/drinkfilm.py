"""USD display for measured free-surface estimates. The mesh is for viewing only."""
import numpy as np,math
from pxr import UsdGeom as G,Gf,UsdShade as S,Sdf
def color(st,g,hex,rough=.35,metal=.0):
    c=tuple((int(hex[i:i+2],16)/255.)**2.2 for i in (0,2,4))
    key='/World/Coatings/C'+hex
    m=S.Material.Define(st,key)
    sh=S.Shader.Define(st,key+'/Surface')
    sh.CreateIdAttr('UsdPreviewSurface')
    for name,tp,v in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*c)),('metallic',Sdf.ValueTypeNames.Float,metal),('roughness',Sdf.ValueTypeNames.Float,rough)]:
        sh.CreateInput(name,tp).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
class CupView:
    def __init__(self,st,k):
        root='/World/Cup'+str(k)+'/'
        N=64
        a=np.arange(N)*2*np.pi/N
        self.unit=np.c_[np.cos(a),np.sin(a)]
        r=.0235
        def disk(p,clr,annulus=False):
            g=G.Mesh.Define(st,root+p)
            if annulus:
                counts=[4]*N
                indices=[j for i in range(N) for j in (i,N+i,N+(i+1)%N,(i+1)%N)]
            else:
                counts=[3]*N;indices=[j for i in range(N) for j in (0,i+1,(i+1)%N+1)]
            g.CreateFaceVertexCountsAttr(counts);g.CreateFaceVertexIndicesAttr(indices)
            g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
            color(st,g,clr,.2 if p.startswith('Liquid') else .37)
            return g
        def ring(rad,h):
            return np.c_[self.unit*rad,np.full(N,h)]
        # The external cross-section has rounded corners and an insulated circular interior.
        c=self.unit
        lo=np.zeros(N);hi=np.full(N,.048)
        for i in range(19):
            mid=(lo+hi)/2
            dist=np.maximum(abs(c*mid[:,None])-np.array([.0206,.0186]),0.)
            good=np.linalg.norm(dist,axis=1)<.012
            lo=np.where(good,mid,lo);hi=np.where(good,hi,mid)
        disk('Rim','f1f1e7',True).CreatePointsAttr(np.vstack((ring(r,.0408),ring(lo[:,None],.0408))))
        disk('Inside','e5dccb',True).CreatePointsAttr(np.vstack((ring(r,-.034),ring(r,.041))))
        disk('Bottom','ddd2bf').CreatePointsAttr(np.vstack(([0.,0.,-.034],ring(r,-.034))))
        if k==2:return
        self.flat=disk('Liquid','602e14' if not k else 'aebdc5')
        self.crema=disk('LiquidEdge','b9763e' if not k else 'dbebf1',True)
        self.grid=ring(.02355,0.)
        self.centre=ring(.0208,0.)
        self.stream=[]
        for m in [1,2]:
            g=G.Cylinder.Define(st,f'/World/Water{k}_{m}');g.CreateRadiusAttr(.00175);g.CreateHeightAttr(1.)
            color(st,g,'834621' if not k else 'd1e4f1',.12)
            self.stream.append((g,g.AddTranslateOp(),g.AddScaleOp(),5.001+(m-1.5)*.028))
    def update(self,fluid,flow):
        x,y,_,_,h,_,_,_=map(float,fluid)
        z=-.034+h
        state='inherited' if h>.00015 else 'invisible'
        self.flat.GetVisibilityAttr().Set(state);self.crema.GetVisibilityAttr().Set(state)
        q=self.unit@np.array([x,y])
        self.grid[:,2]=np.clip(z+q,-.03396,.041)
        self.centre[:,2]=np.clip(z+.885*q,-.03396,.041)
        self.flat.GetPointsAttr().Set(np.vstack(([0.,0.,z],self.centre)).astype(np.float32))
        self.crema.GetPointsAttr().Set(np.vstack((self.centre,self.grid)).astype(np.float32))
        bottom=.842+z;top=.9115
        for g,op,scale,xx in self.stream:
            g.GetVisibilityAttr().Set('inherited' if flow>.00001 else 'invisible')
            op.Set(Gf.Vec3d(float(xx),11.057,(bottom+top)/2))
            scale.Set(Gf.Vec3f(1,1,float(max(.001,top-bottom))))
def frames(e):
    from scipy.ndimage import gaussian_filter1d
    e.docktime=e.record["ctrl"][-1,e.n,1]
    e.track=gaussian_filter1d(e.body[:,0,:3].astype(float),10.,axis=0)
    p=e.track
    def hit(start,pred):
        c=np.where(pred&(np.arange(len(p))>=start))[0]
        return c[0] if len(c) else len(p)
    L=e.lift
    e.cuts=[L+285]+[hit(L,f) for f in (p[:,1]<8.5,p[:,0]<3.45,p[:,1]<5.48,p[:,1]<3.43,(p[:,1]<2.05)&(p[:,0]>1.73),(p[:,1]<1.42)&(p[:,0]>2.86))]
def view(self,j):
    t=j/50
    if j<self.lift:
        shots=[
        (2.02,(3.755,8.589,1.57),(4.826,10.756,.798),24),
        (5.24,(5.339,10.714,1.03),(4.981,10.989,.858),36),
        (8.21,(5.264,10.30,1.22),(4.9,10.924,.854),34),
        (11.55,(5.549,10.52,1.18),(5.12,10.924,.846),41),
        (15.1,(5.332,10.706,1.023),(5.021,10.985,.855),40),
        (17.4,(5.357,10.65,1.18),(5.006,11.026,1.023),53),
        (19.16,(5.235,10.747,.942),(5.00,11.046,.878),65),
        (21.73,(5.431,10.825,1.53),(5.009,11.112,1.115),39),
        (25.8,(4.481,10.346,1.388),(4.93,10.954,.842),37),
        (28.55,(5.548,10.344,1.18),(5.081,10.956,.823),32),
        (32.39,(5.363,10.695,1.012),(5.00,10.986,.86),37),
        (35.77,(4.459,10.433,1.247),(4.895,10.963,.816),38),
        (39.29,(5.492,10.402,1.283),(5.121,10.939,.856),36),
        (42.57,(5.333,10.664,1.08),(5.011,10.986,.861),40),
        (48.14,(5.293,10.69,1.121),(5.012,11.016,1.023),49),
        (51.74,(4.783,10.865,.938),(5.005,11.053,.871),44),
        (56.,(5.321,10.704,1.035),(4.998,10.982,.862),43)]
        for i,(end,p,q,fl) in enumerate(shots):
            if t<end:return p,q,fl,i
    x,y,z=self.track[j]
    k=sum(j>=a for a in self.cuts)
    if k==0:return (3.566,9.026,1.678),(4.885,10.575,.80),23,30
    if k==1:return (3.254,7.726,1.443),(x,y,.712),20.+4.*min(1.,max(0.,y-8.5)),31
    if k==2:return (1.74,6.591,1.59),(x,y,.71),21,32
    if k==3:return (3.91,5.37,2.344),(1.95,6.661,.627),18.5,33
    if k==4:return (3.444,4.245,2.209),(1.483,y,.663),20,34
    if k==5:return (1.18,.493,1.958),(x,y,.702),19,35
    if k==6:return (1.40,.702,2.258),(2.548,1.716,.782),18,36
    if j<self.cuts[-1]+110:return (2.179,1.247,1.522),(3.014,1.02,.911),24,37
    arrive=self.record['ctrl'][-1,self.n,1] if not hasattr(self,'docktime') else self.docktime
    self.docktime=arrive
    if arrive<0 or (j-self.lift)/50.<arrive+4.67:
        return (2.466,1.032,1.158),(2.939,.739,.847),38,38
    if (j-self.lift)/50.<arrive+8.16:
        return (2.721,1.003,1.513),(2.918,.727,.81),51,39
    return (1.911,1.702,1.745),(3.102,1.018,.757),22,40
