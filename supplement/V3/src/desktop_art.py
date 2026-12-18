"""D02 measured desktop. Only non-personal labels near the delivery region enter the UV charts."""
from pathlib import Path
import json,hashlib,math
import numpy as np
from fascia import path,base,finish
from clutter import items
desk='/World/Lab/D02__Desk_02_____delivery/'
def bake():
    import cv2
    from desktop_metric import cameras,ray,local_camera
    path.mkdir(exist_ok=True,parents=True)
    source=base/'records/field/native/images/video'
    v=cameras();t=json.loads((base/'Twin/desktop.json').read_text())['map']
    provenance={'map':t,'items':items,'sources':{}}
    def get(name):
        f=source/(name+'.png')
        provenance['sources'][name]=hashlib.sha256(f.read_bytes()).hexdigest()
        return cv2.imread(str(f))
    def write(name,img):
        f=path/(name+'.png')
        assert cv2.imwrite(str(f),img)
        provenance[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    def warp(name,img,src,w,h):
        uv=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[0,h],[w,h]]),np.float32(src))
        write(name,cv2.warpPerspective(img,uv,(w,h),flags=cv2.INTER_LANCZOS4+cv2.WARP_INVERSE_MAP))
    photo=get('0012');close=get('4254')
    # Four physical decals, sampled at the fitted table height, using the unobstructed opening frame.
    coords=[[(391,250),(406,240),(424,245),(433,257),(426,269),(402,271),(386,267)],
            [(409,291),(414,281),(430,273),(441,276),(452,287),(458,302),(445,312),(422,311)],
            [(341,311),(348,306),(354,311),(361,303),(370,303),(373,324),(369,338),(349,342),(342,329)],
            [(298,319),(304,317),(318,325),(323,333),(339,335),(355,355),(330,366),(297,359),(302,339)]]
    write('decals',photo[1030:1180,820:1000])
    points=[]
    for c in coords:
        xy=np.array(c)+[530.,800.]
        xyz=ray(v[10],local_camera(v[10],t),xy*[546./1080.,970./1920.],.740)
        xyz[:,2]=.74035
        uv=(xy-[820.,1030.])/[180.,150.];uv[:,1]=1.-uv[:,1]
        assert np.all((uv>=0.)&(uv<=1.))
        points.append([xyz.tolist(),uv.tolist()])
    provenance['decals_xyuv']=points
    # Only isolated products are sampled. No screen, document text or hands.
    warp('stick',photo,[[565,1054],[602,1040],[615,1206],[651,1193]],72,316)
    warp('case',photo,[[651,1070],[704,1047],[683,1128],[738,1102]],160,156)
    warp('mouthwash',close,[[610,614],[795,675],[604,818],[743,876]],204,252)
    warp('lid',close,[[501,898],[638,898],[495,1018],[646,1018]],192,192)
    # Unroll the visible arc of the cylindrical printed label and mirror only the unobserved rear arc.
    y,angle=np.mgrid[0:1:200j,-np.pi:np.pi:512j]
    a=np.arcsin(np.sin(angle))*.766
    u=574+np.sin(a)*(76.-12.*y)+4.*y
    w=977+64*np.cos(a)+y*109.-np.sin(a)*20.
    can=cv2.remap(close,u.astype('f'),w.astype('f'),None,cv2.INTER_LANCZOS4)
    write('tin',can)
    (path/'desk.json').write_text(json.dumps(provenance,indent=1))
def patch(st,name,xyz,uv,faces,mat):
    from pxr import UsdShade as S,UsdGeom as G,Sdf
    route='/World/WritingDesk/'+name
    m=G.Mesh.Define(st,route)
    xyz=np.float32(xyz);uv=np.float32(uv)
    m.CreatePointsAttr(xyz);m.CreateFaceVertexCountsAttr([len(row) for row in faces])
    m.CreateFaceVertexIndicesAttr([int(i) for row in faces for i in row])
    m.CreateExtentAttr(np.array([xyz.min(0),xyz.max(0)]))
    m.CreateDoubleSidedAttr(True);m.CreateSubdivisionSchemeAttr('none')
    G.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.vertex).Set(uv)
    S.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m
def rotate(p,a):
    k=math.radians(a)
    return np.asarray(p)@np.array([[np.cos(k),np.sin(k),0.],[-np.sin(k),np.cos(k),0.],[0.,0.,1.]])
def shift(st,p,d):
    from pxr import UsdGeom as G,Gf
    if not p:return
    g=G.Xformable(p);old=g.GetOrderedXformOps()
    op=g.AddTranslateOp(opSuffix='desk');op.Set(Gf.Vec3d(*d))
    g.SetXformOpOrder([op]+old)
def fit(st,zone):
    from pxr import Usd,UsdGeom as G,Gf
    from drinkfilm import color
    info=json.loads((path/'desk.json').read_text())
    m=finish(st,'Stickers','decals',.49,.025)
    for i,(xyz,uv) in enumerate(info['decals_xyuv']):
        coords=np.array(xyz)
        signed=np.dot(coords[:,0],np.roll(coords[:,1],-1))-np.dot(coords[:,1],np.roll(coords[:,0],-1))
        idx=list(range(len(xyz)))
        patch(st,'Decal'+str(i),xyz,uv,[idx if signed>0 else idx[::-1]],m)
    tin=(2.841,.488) if zone=='original' else items['Tin'][:2]
    wash=(2.81,.358) if zone=='original' else items['Bottle'][:2]
    # Shift two small pre-existing visual groups to the measured positions for the clutter transfer only.
    item=st.GetPrimAtPath(desk+'D02_____Desk_items');toy=st.GetPrimAtPath(desk+'D02_____Mascot')
    for p in list(item.GetChildren())+list(toy.GetChildren()):
        name=p.GetName()
        if name in ('Tin_label','Tin_tab'):p.SetActive(False);continue
        if zone=='original':continue
        if name.startswith(('Tin_','D02_____Finish_c3c6c7','D02_____Finish_393b40')):
            shift(st,p,(tin[0]-2.841,tin[1]-.488,0.))
        if name.startswith(('D02_____Finish_b8d7dd','D02_____Finish_285689','D02_____Finish_d6e4ec')):
            shift(st,p,(wash[0]-2.810,wash[1]-.358,0.))
        if name=='D02_____Finish_f2f1ec_008_Desk_items':
            g=G.Mesh(p)
            xf=G.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            x=np.asarray(g.GetPointsAttr().Get()).copy()
            pts=np.array([xf.Transform(Gf.Vec3d(*map(float,v))) for v in x])
            cap=(pts[:,2]>.939)&(pts[:,0]<2.86)
            x[cap,:2]+=np.array(wash)-[2.810,.358]
            g.GetPointsAttr().Set(x)
            g.CreateExtentAttr(np.float32([x.min(0),x.max(0)]))
    u=np.linspace(-np.pi,np.pi,97)
    def cylinder(name,center,r,b,t,material,seam=0.):
        n=len(u)
        x=center[0]-r*np.sin(u+seam);y=center[1]+r*np.cos(u+seam)
        xyz=np.vstack([np.c_[x,y,np.full(n,k)] for k in (b,t)])
        uv=np.vstack([np.c_[np.linspace(0.,1.,n),np.full(n,k)] for k in (0.,1.)])
        patch(st,name,xyz,uv,[[i,i+1,n+i+1,n+i] for i in range(n-1)],material)
    cylinder('Beverage',tin,.03038,.745,.849,finish(st,'TinPrint','tin',.29,.35))
    arc=np.linspace(0.,2.*np.pi,65)[:-1]
    c=np.stack([np.cos(arc),np.sin(arc)],1)
    xyz=np.c_[np.array(tin)[None]+c*.02845,np.full(len(c),.86038)]
    uv=.5-.465*c
    patch(st,'CanLid',xyz,uv,[list(range(64))],finish(st,'TinTop','lid',.235,.33))
    # Partial arc on the existing bottle.
    u=np.linspace(-1.28,1.28,49)
    cylinder('Rinse',wash,.03385,.778,.887,finish(st,'RinsePrint','mouthwash',.32,.05),-.14)
    if zone=='original':return
    def box(name,hex,key):
        x,y,w,d,h,a,b,_=items[name]
        z=.740+b
        g=G.Cube.Define(st,'/World/WritingDesk/'+name);g.CreateSizeAttr(1.)
        g.AddTranslateOp().Set(Gf.Vec3d(x,y,z+h*.5))
        g.AddRotateZOp().Set(a);g.AddScaleOp().Set(Gf.Vec3f(w,d,h))
        color(st,g,hex,.25 if key=='case' else .53,.12)
        corner=np.array([[1,-1,0],[-1,-1,0],[-1,1,0],[1,1,0]])*np.array([w*.50,d*.50,0.])
        xyz=rotate(corner,a)+[x,y,z+h+.00013]
        mat=finish(st,'Print'+name,key,.26,.025)
        patch(st,name+'Image',xyz,[[0.,1.],[1.,1.],[1.,0.],[0.,0.]],[[3,2,1,0]],mat)
    box('Case','946752','case')
    box('Stick','e9c2a7','stick')
    def roundpart(name,xyz,r,h,hex):
        g=G.Cylinder.Define(st,'/World/WritingDesk/'+name)
        g.CreateAxisAttr('Z');g.CreateRadiusAttr(r);g.CreateHeightAttr(h)
        g.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        color(st,g,hex,.395,.054)
    for j,(h,r,z,hex) in enumerate([(.047,.0135,.764,'beddd8'),(.020,.0139,.764,'67a69d'),(.017,.008,.795,'f4f7f5'),(.010,.005,.809,'e5eae8')]):
        roundpart('Drop'+str(j),(*items['Vial'][:2],z),r,h,hex)
    for j in range(2):
        roundpart('Loop'+str(j),(2.876+j*.006,.618-j*.019,.747+j*.0002),.011,.013,'bc7449')
if __name__=='__main__':bake()
