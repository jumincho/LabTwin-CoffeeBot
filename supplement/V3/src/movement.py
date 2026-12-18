"""Scene motion attached to raw scenario states. Only the person rig uses motion capture.
The 2-D roots, chair and door are direct samples of the contact simulation.
"""
import numpy as np,math
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from pxr import Gf,Usd,UsdGeom as G,UsdShade as S,Sdf,Vt
root=Path(__file__).resolve().parents[1]
def transform(x,y,z,r=0.):
    m=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(float(r))))
    return m.SetTranslateOnly(Gf.Vec3d(float(x),float(y),float(z)))
def path(stage,key):
    return G.Xform.Define(stage,'/World/Traffic/'+key)
def spill(stage,index,tile,seed):
    # A shallow reflective film inside the affected 0.72 m square. The physical tile is flat.
    if tile<0:return
    x,y=1.14+.72*(tile%2),4.38+.72*(tile//2)
    g=path(stage,'Moist'+str(index));g.AddTranslateOp().Set(Gf.Vec3d(x,y,.00065+.00004*index))
    p=str(g.GetPath())
    mat=S.Material.Define(stage,p+'/Water')
    s=S.Shader.Define(stage,p+'/Water/Surface');s.CreateIdAttr('UsdPreviewSurface')
    t=Sdf.ValueTypeNames
    s.CreateInput('diffuseColor',t.Color3f).Set(Gf.Vec3f(.148,.194,.222))
    s.CreateInput('metallic',t.Float).Set(.22);s.CreateInput('roughness',t.Float).Set(.067)
    s.CreateInput('opacity',t.Float).Set(.56 if not index else .295)
    s.CreateInput('ior',t.Float).Set(1.333)
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    rng=np.random.default_rng(seed+2*index)
    def pool(i,x,y,r,n,squash):
        angles=np.arange(n)*2*np.pi/n
        dist=np.ones_like(angles)
        for k in range(1,11):dist+=rng.uniform(.05,.14)*np.cos(k*angles+6.28*rng.random())/math.sqrt(k)
        d=dist*r
        xy=np.stack((x+d*np.cos(angles),y+d*np.sin(angles)*squash),1).clip(-.348,.348)
        verts=np.r_[np.array([[x,y,.00032]]),np.column_stack((xy,np.full(n,.00012)))]
        idx=np.stack((np.zeros(n,int),np.arange(n)+1,(np.arange(n)+1)%n+1),1)
        mesh=G.Mesh.Define(stage,p+f'/Drop{i}')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype('f')))
        mesh.CreateFaceVertexCountsAttr([3]*n)
        mesh.CreateFaceVertexIndicesAttr(idx.ravel().tolist());mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateNormalsAttr([(0.,0.,1.)]*(n+1));mesh.SetNormalsInterpolation('vertex')
        mesh.CreateExtentAttr([(-.36,-.36,0.),(.36,.36,.001)])
        S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    pool(0,0.,0.,.301 if index==0 else .223,156,.861)
    for i in range(45):
        a=rng.uniform(-np.pi,np.pi);r=rng.uniform(.271,.336)
        pool(i+1,r*np.cos(a),r*np.sin(a),rng.uniform(.004,.032)*(1.-index*.25),22,rng.uniform(.6,1.3))
class StageMotion:
    def __init__(self,stage,film,args):
        from crowd import Human,selected
        self.stage=stage
        n=film.n;d=film.record
        c=self.c=d['scenarios'][n].copy()
        rec=self.rec=d['actors'][:,n]
        assert np.isfinite(rec).all()
        self.guests=[]
        self.lift=film.lift
        self.persons=args.persons
        self.entry=self.seat=self.seated=None
        self.t0=int(c[0])
        for i in range(2):
            if i>=self.persons:break
            xy=rec[:,2*i:2*i+2].copy()
            if xy[:,0].max()<0.:continue
            dxy=np.diff(xy,axis=0,prepend=xy[:1])
            distance=np.linalg.norm(dxy,axis=1).cumsum()
            strength=np.clip(gaussian_filter1d(np.linalg.norm(dxy,axis=1)*50.,2.6)/.695,0.,1.)
            speed=c[10+9*i];run=(speed>1.76)
            delta=np.sign(c[7+9*i]-c[6+9*i])
            # The body rotates around the recorded root on a reversal.
            slope=c[9+9*i];a=math.atan(float(slope))+(math.pi if delta<0 else 0.)
            orient=np.full(len(rec),a)
            turn=np.flatnonzero(dxy[:,0]*delta<-.00028)
            if len(turn):
                start=turn[0]-9
                u=np.clip((np.arange(len(rec))-start)/13.,0.,1.)
                orient+=math.pi*(3.-2.*u)*u*u
            i0=int(c[32+i]);asset=selected[i0%len(selected)]
            person=Human(stage,'/World/Traffic/P'+str(i),asset,i0,float(c[30+i]),not args.blank)
            self.guests.append((person,xy,distance,strength,orient,run,i0+i*3))
        self.move_entry=args.entry
        if args.entry:
            q=path(stage,'Entry')
            q.GetPrim().GetReferences().AddReference(str(root/'Twin/surfaces/PhysicalDoor.usdc'))
            self.entry=G.Xformable(stage.GetPrimAtPath('/World/Traffic/Entry/Leaf')).MakeMatrixXform()
        if args.chair:
            s=path(stage,'DeskChair')
            s.GetPrim().GetReferences().AddReference(str(root/'visual/usd/LabTwin_Editable.usdc'),'/Lab/S04__Chair_04_____retractable')
            self.seat=G.Xformable(s).MakeMatrixXform()
            if args.seat and c[24]<100.:
                self.seated=Human(stage,'/World/Traffic/Seated',selected[(int(c[32])+1)%len(selected)],(int(c[32])+4)%10,.992,not args.blank)
        if args.wet:
            for i in range(2):spill(stage,i,int(c[4+i]),self.t0)
        self.label=str(n)
        print('REPLAY',n,film.lift,len(rec),int(c[0]),int(c[1]),len(self.guests),bool(self.entry),bool(self.seat),bool(self.seated),flush=True)
    def apply(self,j):
        row=self.rec[j];t=(j-self.lift)*.02
        if self.entry is not None:self.entry.Set(transform(row[7],row[8],1.018,-row[9]))
        if self.seat is not None:self.seat.Set(transform(row[4],row[5],0.,row[6]))
        if self.seated:
            self.seated.pose([row[4],row[5],-.01],math.pi/2+row[6],0.,t,seat=True,phase=8.)
        for person,xy,distance,weight,orient,run,phase in self.guests:
            person.pose([xy[j,0],xy[j,1],0.],orient[j],distance[j],t,run,weight[j],phase=phase)
def flags(p):
    p.add_argument('--traffic',action='store_true')
    p.add_argument('--entry',action='store_true')
    p.add_argument('--chair',action='store_true')
    p.add_argument('--seat',action='store_true')
    p.add_argument('--persons',type=int,default=2)
    p.add_argument('--wet',action='store_true')
