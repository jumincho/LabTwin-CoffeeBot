"""Translate anonymous Isaac People motion clips to the measured actor centrelines.
This utility never reads or writes G1, cup, policy or scene events. Only generic office bystanders use these clips.
The original NVIDIA models are fetched by the user-side asset script and do not go into the source bundle.
"""
import numpy as np, json, os, sys, re, math
from functools import lru_cache
from pathlib import Path
from pxr import Usd,UsdSkel as Sk,UsdGeom as G,UsdShade as S,Vt,Sdf,Gf
from scipy.spatial.transform import Rotation
from people_assets import root
from pick_people import selected
def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)
def rz(radians):return Rotation.from_euler('z',radians).as_matrix()
def basis(up,h):
    Z=unit(up);Y=unit(np.cross(Z,h));X=np.cross(Y,Z)
    return np.stack([X,Y,Z],-1)
def match(u,v):
    u=unit(u);v=unit(v)
    q=np.r_[np.cross(u,v),1.+u@v]
    if np.linalg.norm(q)<1.e-6:q=np.r_[unit(np.cross(u,[0,1,0])),0.]
    return Rotation.from_quat(q).as_matrix()
@lru_cache(maxsize=4)
def mocap(choice):
    titles={'walk':'stand_walk_loop_in_place.skelanim.usd','jog':'JogForward.usd','sit':'SitAndStandChair.usd','rest':'stand_idle_loop.skelanim.usd'}
    path=next(root.rglob(titles[choice]));s=Usd.Stage.Open(str(path))
    a=Sk.Animation(s.GetDefaultPrim())
    top=Sk.Topology(a.GetJointsAttr().Get())
    # The earlier Y-up loop clips are already in m, the newer library translations are in cm.
    p=np.stack([np.asarray(Sk.ConcatJointTransforms(top,a.GetTransforms(t)))[:,3,:3] for t in range(int(s.GetEndTimeCode())+1)])
    if np.median(p[:,1,1])>10:p*=.01
    p=p[:,:,[0,2,1]];p[:,:,1]*=-1
    start,end={'sit':(157,284),'jog':(34,116),'rest':(1,128),'walk':(0,len(p)-1)}[choice]
    p=p[start:end].copy()
    # Remove translation and align a single heading over the measured stride, retaining natural trunk sway.
    disp=p[-1,0]-p[0,0]
    across=(p[:,8]-p[:,2])*.52+(p[:,22]-p[:,52])*.48
    ang=math.atan2(across[:,1].mean(),across[:,0].mean())
    p[:,:,:2]-=p[:,0:1,:2].copy()
    p=p@rz(-ang).T
    topmark=(p[:,10,2]+p[:,11,2])
    if choice in ('jog','walk'):
        # Pick a complete cycle with matching velocity and foot height at the seam.
        shape=p[:,[1,2,3,4,5,8,9,10,11,17,20,23,24,53,54]]
        xy=np.concatenate([shape,np.diff(shape,axis=0,prepend=shape[:1])*1.6],2)
        a0,a1=(18,30) if choice=='jog' else (28,48)
        mse,i,j=min((np.mean((xy[i]-xy[i+span])**2),i,i+span) for span in range(a0,a1+1) for i in range(1,len(xy)-span-1))
        p=p[i:j]
    if choice in ('sit','rest'):p=np.concatenate([p,p[-2:0:-1]])
    print('CLIP',choice,len(p),round(ang,3),np.round([p[:,4,2].min(),p[:,4,2].max(),p[:,20,2].mean()],3))
    return p
def sample(name,f):
    p=mocap(name);t=f%len(p)
    idx=int(t)
    return p[idx]*(1.-t%1)+p[(idx+1)%len(p)]*(t%1)
def motion(distance,clock,run,weight,seat=False,phase=0.):
    if seat:return sample('sit',clock*20+phase)
    work=sample('rest',clock*25+phase)
    if weight<.001:return work
    name='jog' if run else 'walk'
    stride=1.673 if run else 1.36
    x=sample(name,distance/stride*len(mocap(name))+phase)
    return (1.-weight)*work+weight*x
class Proportions:
    def __init__(self,skel):
        a=Sk.Skeleton(skel)
        self.parents=Sk.Topology(a.GetJointsAttr().Get()).GetParentIndices()
        self.tags=[p.split('/')[-1] for p in a.GetJointsAttr().Get()]
        assert len(self.parents)==78 and self.tags[69]=='LeftShin'
        self.pos=np.asarray(a.GetBindTransformsAttr().Get())[:,3,:3].copy()
        self.extent=self.pos[:,2].max()
    def matrices(self,scene,seat=False):
        B=self.pos;M=scene
        # Bone length preserving FK. Fit torso frames and solve one-vector rotations for the limbs.
        segments={68:(69,8,9),69:(70,9,10),70:(71,10,11),
                73:(74,2,3),74:(75,3,4),75:(76,4,5),
                13:(14,22,23),14:(15,23,24),41:(42,52,53),42:(43,53,54)}
        body=basis(B[5]-B[1],B[13]-B[41])
        back=basis(M[18]-M[1],M[22]-M[52])@body.T
        hips=basis(.46*(M[15]-M[1])+[0,0,.095],M[8]-M[2])@basis(B[3]-B[1],B[68]-B[73]).T
        skull=basis(M[20]-M[18],M[22]-M[52])@basis(B[7]-B[5],B[13]-B[41]).T
        R=np.empty((78,3,3));P=np.empty_like(B)
        R[0]=np.eye(3);R[1]=hips
        P[0]=B[0];P[1]=B[1].copy()
        P[1,:2]=M[1,:2]*.65
        for j in range(2,78):
            k=self.parents[j]
            P[j]=P[k]+R[k]@(B[j]-B[k])
            if j in [2,3,4]:R[j]=back
            elif j in (5,6,7):
                R[j]=skull@Rotation.from_euler('x',(.145 if not seat else .18)).as_matrix()
            elif j in segments:
                c,a,b=segments[j]
                v=M[b]-M[a]
                # Preserve a narrow but non-intersecting stance for the differently proportioned models.
                if j in (68,73):v=v+np.array([.013 if j==68 else -.013,0.,0.])
                if j in (14,42):
                    # Keep wrists clear of the hips despite differing shoulder widths.
                    v=v+[.017 if j==14 else -.017,0.,0.]
                parent=R[k] if j not in [70,75] else np.eye(3)
                R[j]=match(parent@(B[c]-B[j]),v)@parent
            else:R[j]=R[k]
        # Foot contact registration is only for externally animated people, never applied to the robot.
        z=min(P[70,2]-.103,P[75,2]-.103,P[71,2]-.053,P[76,2]-.053)
        rootz=.548-P[1,2] if seat else -z+np.clip(min(M[4,2],M[10,2])-.098,0.,.105)
        P[:,2]+=rootz
        m=np.empty((78,3,4),'f');m[:,:,:3]=R
        m[:,:,3]=P-np.einsum('nij,nj->ni',R,B)
        return m
def pick_surface(n):
    for needle,kind in [('I2A_NvHuman','face'),('choroid','eye'),('scalpHair','hair'),('beardHair','hair'),('upper_mid_fitted','shoe'),('pant','pants'),('shirt','shirt'),('sweater','knit'),('glasses','specs'),('headphone','phone')]:
        if needle in n:return kind
    return None
def build_part(p,skel):
    # Keep full topology, UV indices and imported skin weights; compute USD-compatible points for playback.
    skin=Sk.BindingAPI(p);mesh=G.Mesh(p)
    v=np.array(mesh.GetPointsAttr().Get(),dtype='f')
    weights=skin.GetJointWeightsPrimvar()
    values=np.array(weights.ComputeFlattened()).reshape(len(v),-1)
    indices=np.array(skin.GetJointIndicesPrimvar().ComputeFlattened()).reshape(len(v),-1)
    lookup={name:k for k,name in enumerate(skel.GetAttribute('joints').Get())}
    bones=np.array([lookup[str(name)] for name in skin.GetJointsAttr().Get()])
    indices=bones[indices]
    # Top four influences keep preview deformation inexpensive while retaining normalized weights.
    if values.shape[1]>4:
        order=np.argsort(-values,axis=1)[:,:4]
        values=np.take_along_axis(values,order,axis=1)
        indices=np.take_along_axis(indices,order,axis=1)
    values/=values.sum(1,keepdims=True).clip(1e-6)
    result=dict(vertices=v,weights=values.astype('f'),indices=indices.astype('i'),faces=np.array(mesh.GetFaceVertexCountsAttr().Get()),corners=np.array(mesh.GetFaceVertexIndicesAttr().Get()))
    uv=G.PrimvarsAPI(mesh).GetPrimvar('st')
    if uv:
        result['uv']=np.array(uv.ComputeFlattened(),dtype='f')
        result['interpolation']=str(uv.GetInterpolation())
    return result
def asset_data(short):
    f=next(root.rglob(short+'*.usd'));s=Usd.Stage.Open(str(f))
    skel=next(p for p in s.Traverse() if p.IsA(Sk.Skeleton))
    bones=Proportions(skel)
    label=next(a.Get().path for p in s.Traverse() for a in p.GetAttributes() if a.GetTypeName()==Sdf.ValueTypeNames.Asset and a.HasAuthoredValue() and a.Get() and 'skin_diffuse' in a.Get().path)
    tex=str((f.parent/label).resolve())
    parts=[]
    for p in s.Traverse():
        if not p.IsA(G.Mesh):continue
        k=pick_surface(p.GetName())
        if not k or 'beardHair' in p.GetName() or (k=='phone' and short!='f50e69') or (k=='specs' and short not in ['83673a','a87772']):continue
        part=build_part(p,skel);part['kind']=k
        if k=='face':
            # Exclude the skin surface inside an opaque boot. Keep native topology elsewhere.
            corner=part['corners'];counts=part['faces'];v=part['vertices']
            keep=np.maximum.reduceat(v[corner,2],np.r_[0,counts.cumsum()[:-1]])>.205
            ii=np.repeat(keep,counts)
            part['corners']=corner[ii];part['faces']=counts[keep]
            if part.get('interpolation')=='faceVarying':part['uv']=part['uv'][ii]
        parts.append(part)
    assert all(any(p['kind']==k for p in parts) for k in ('pants','shoe','face'))
    assert any(p['kind'] in ('shirt','knit') for p in parts)
    return bones,parts,tex
def rest_normals(part):
    # Angle-weighted vertex adjacency stays constant for the skinned mesh.
    p=part['vertices'];idx=part['corners'].astype(int);counts=part['faces'].astype(int)
    base=np.r_[0,counts.cumsum()[:-1]]
    edges=np.roll(idx,-1);edges[base+counts-1]=idx[base]
    cross=np.cross(p[idx],p[edges])
    faces=unit(np.add.reduceat(cross,base,axis=0))
    reps=np.repeat(faces,counts,axis=0)
    d=np.stack([np.bincount(idx,weights=g,minlength=len(p)) for g in reps.T],axis=1)
    return unit(d).astype('f')
def deform(part,m):
    v=part['vertices'];w=part['weights'];id=part['indices']
    blend=np.einsum('nk,nkij->nij',w,m[id])
    if 'normals' in part:part['display_normals']=unit(np.einsum('nij,nj->ni',blend[:,:,:3],part['normals']))
    return np.einsum('nij,nj->ni',blend[:,:,:3],v)+blend[:,:,3]
def linear(rgb):
    v=tuple(int(rgb[i:i+2],16)/255. for i in range(0,6,2))
    return tuple(t/12.92 if t<=.04045 else ((t+.055)/1.055)**2.4 for t in v)
def material(stage,path,kind,shades,face_map,albedo=True):
    types=Sdf.ValueTypeNames
    mat=S.Material.Define(stage,path)
    def shader(key,which):
        q=S.Shader.Define(stage,path+'/'+key)
        q.CreateIdAttr(which)
        return q
    s=shader('Surface','UsdPreviewSurface')
    palette=dict(phone='212338',hair='291C19',eye='382725',face='D19A79',specs='312D35',shoe='282930',
                 shirt=shades[0],knit=shades[0],pants=shades[1])
    color=linear(palette[kind])
    s.CreateInput('roughness',types.Float).Set(.60 if kind=='face' else .42 if kind in ['hair','shoe','phone'] else .79)
    s.CreateInput('metallic',types.Float).Set(.27 if kind in ('specs','phone') else .0)
    if kind=='specs':
        s.CreateInput('opacity',types.Float).Set(.77)
    value=s.CreateInput('diffuseColor',types.Color3f)
    value.Set(Gf.Vec3f(*color))
    def tex(name,file,scale,bias):
        uv=shader(name+'Read','UsdPrimvarReader_float2')
        uv.CreateInput('varname',types.String).Set('st')
        uv.CreateOutput('result',types.Float2)
        tx=shader(name+'Map','UsdUVTexture')
        tx.CreateInput('file',types.Asset).Set(Sdf.AssetPath(str(file)))
        tx.CreateInput('sourceColorSpace',types.Token).Set('raw')
        tx.CreateInput('wrapS',types.Token).Set('repeat')
        tx.CreateInput('wrapT',types.Token).Set('repeat')
        tx.CreateInput('st',types.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        tx.CreateInput('scale',types.Float4).Set(Gf.Vec4f(*scale,1.))
        tx.CreateInput('bias',types.Float4).Set(Gf.Vec4f(*bias,0.))
        return tx.CreateOutput('rgb',types.Float3)
    if kind=='eye':
        eye=shader('EyeColour','UsdPrimvarReader_float3')
        eye.CreateInput('varname',types.String).Set('displayColor')
        value.ConnectToSource(eye.CreateOutput('result',types.Float3))
        s.GetInput('roughness').Set(.19)
    if kind=='face' and albedo:
        mip=face_map.replace('.exr','.mesh.png')
        if Path(mip.replace('<UDIM>','1001')).exists():
            value.ConnectToSource(tex('Skin',mip,(.842,.548,.361),(.017,.012,.008)))
    if kind in ['shirt','knit','pants']:
        file=next(root.rglob('denim_norm.jpg' if kind=='pants' else 'cot_ox_norm.jpg'),None)
        if file is not None:
            file=file.with_suffix('.mesh.png')
            if not file.exists():file=None
        if file is not None:
            s.CreateInput('normal',types.Normal3f).ConnectToSource(tex('Textile',file,(.82,.82,2.),(-.41,-.41,-1.)))
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    return mat
def vtvec(x):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype='f'))
suited=[('EEE6D6','24344A'),('AF4825','273244'),('51769D','20282F'),('C7AE95','384C60'),('385F59','282B39'),
        ('E7DDC1','264053'),('375179','847762'),('A8B1BC','312B30'),('7F3846','293646'),('34393E','5D635C')]
class Human:
    def __init__(self,stage,path,short,style=0,scale=1.,mapped=True):
        self.root=G.Xform.Define(stage,path)
        self.op=self.root.AddTransformOp()
        self.meshes=[];self.path=path
        self.scale=scale
        self.bones,items,face_map=asset_data(short)
        self.floor=None
        materials={}
        for i,part in enumerate(items):
            k=part['kind']
            mesh=G.Mesh.Define(stage,path+'/Part%d_%s'%(i,k))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(part['faces'].astype('i')))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(part['corners'].astype('i')))
            mesh.CreateSubdivisionSchemeAttr('none')
            mesh.CreateDoubleSidedAttr(True)
            if k not in ('specs','phone','shoe'):
                part['normals']=rest_normals(part)
                mesh.CreateNormalsAttr(vtvec(part['normals']))
                mesh.SetNormalsInterpolation(G.Tokens.vertex)
            if k=='eye':
                x,y,z=part['vertices'].T
                d=np.hypot(x-(x.min()+x.max())*.5,z-(z.min()+z.max())*.5)
                shade=np.tile([.65,.66,.625],(len(x),1))
                shade[d<.00556]=[.061,.043,.032]
                shade[d<.0026]=[.005,.004,.006]
                mesh.CreateDisplayColorPrimvar('vertex').Set(vtvec(shade))
            if 'uv' in part:
                uv=G.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,part['interpolation'])
                if k in ('shirt','knit','pants'):part['uv']*=8.
                uv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(part['uv'],'f')))
            if k not in materials:materials[k]=material(stage,path+'/Materials/'+k,k,suited[style%10],face_map,mapped)
            S.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[k])
            mesh.CreateExtentAttr([(-1.2,-1.2,-.2),(1.2,1.2,2.5)])
            self.meshes.append((part,mesh))
    def pose(self,pos,angle,distance,clock,run=False,weight=1.,seat=False,phase=0.):
        x,y,h=map(float,pos)
        p=motion(distance/self.scale,clock,run,weight,seat,phase)
        m=self.bones.matrices(p,seat)
        verts=[deform(k,m) for k,g in self.meshes]
        low=min(v[:,2].min() for v,(k,g) in zip(verts,self.meshes) if k['kind']=='shoe')
        # The motion of the visual walker is registered to a flat contact plane; its rigid collision proxy is read separately.
        flight=np.clip(min(p[4,2],p[10,2])-.098,0.,.098) if run else .0
        if not seat:h+=float(-low+flight)*self.scale
        for v,(part,mesh) in zip(verts,self.meshes):
            mesh.GetPointsAttr().Set(vtvec(v))
            if 'display_normals' in part:mesh.GetNormalsAttr().Set(vtvec(part['display_normals']))
        ma=np.eye(4);ma[:3,:3]=rz(angle+math.pi/2).T*self.scale;ma[3,:3]=x,y,h
        self.op.Set(Gf.Matrix4d(*ma.ravel().tolist()))
