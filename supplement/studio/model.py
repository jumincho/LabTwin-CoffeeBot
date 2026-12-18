"""LabTwin. Metric layout, origin at the door-side corner of the workstation wall.
+x toward windows. +y toward coffee machine. z up. All dimensions estimated."""
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
import random, json, math, os
import numpy as np
from math import cos,sin,pi,radians,sqrt
from pxr import Usd, UsdGeom as G, UsdLux, UsdShade as S, UsdPhysics as P, Gf, Vt, Sdf
os.chdir(Path(__file__).resolve().parent)
random.seed(23)
rnd=random.uniform
pick=random.choice
rng=np.random.default_rng(7)
W,L,H=8.,11.60,2.68
st=Usd.Stage.CreateNew('LabTwin.usdc')
G.SetStageMetersPerUnit(st,1.0)
G.SetStageUpAxis(st,G.Tokens.z)
root='/Lab'
st.SetDefaultPrim(G.Xform.Define(st,root).GetPrim())
P.Scene.Define(st,root+'/Physics').CreateGravityMagnitudeAttr(9.81)
A=np.array
blk='21242a'; ink='10141a'; gray='77797e'; white='f2f1ec'; steel='949ba0'; silver='c3c6c7'
oak='e2b98e'; ash='d6d5d0'; cream='efece3'; paper='fafafa'; coal='393b40'; red='bd3336'; blue='285689'; mint='6bc0af'; sun='f7c44d'; rose='ed8d9f'
palette=[blue,red,mint,rose,cream,paper,sun,'665f8b','8fb7cf','bf724e']
metal={steel,silver,'959698','9da6b1'}
def srgb(c):
    v=A([int(c[i:i+2],16)/255 for i in (0,2,4)])
    return tuple(np.where(v<.04045,v/12.92,((v+.055)/1.055)**2.4).tolist())
mats={}
def material(c):
    if c in mats:return mats[c]
    path=root+'/Materials/M'+c
    m=S.Material.Define(st,path)
    sh=S.Shader.Define(st,path+'/PBR')
    sh.CreateIdAttr('UsdPreviewSurface')
    t=Sdf.ValueTypeNames
    def inp(name,kind,val):sh.CreateInput(name,kind).Set(val)
    inp('diffuseColor',t.Color3f,srgb(c[:6]))
    inp('roughness',t.Float,.27 if c in metal or c in (ink,'16191e') else .56)
    inp('metallic',t.Float,.65 if c in metal else 0.)
    if c.endswith('_lit'):inp('emissiveColor',t.Color3f,tuple(v*(4 if c.startswith('fff') else .65) for v in srgb(c)))
    else:inp('emissiveColor',t.Color3f,tuple(v*.108 for v in srgb(c)))
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    mats[c]=m
    return m
def rot(ang):
    a=radians(ang)
    return A([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]])
def tilt(a):
    a=radians(a)
    return A([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]])
R=np.eye(3); T=np.zeros(3)
@contextmanager
def pose(x,y,z=0,a=0,rx=0):
    global R,T
    r,t=R,T
    T=R@A([x,y,z])+T
    R=R@rot(a)@tilt(rx)
    yield
    R,T=r,t
group=''
meshes=defaultdict(list)
bounds=[]
def part(n):
    global group,T
    offsets={'Coffee/Bookshelf':(0,2.05),'Meeting/ConferenceTable':(.60,1.69),'West/Printers':(.074,2.015),'West/Recycling':(.13,1.91),'Meeting/FoldedSeats':(.67,2.05)}
    T=A([*offsets.get(n,(.74,2.05) if n.startswith('Coffee/') else (0.,0.)),0.])
    group=root+'/'+n
    G.Xform.Define(st,group)
def collision(pos,dims,name='solid'):
    p=R@A(pos)+T
    ang=math.degrees(math.atan2(R[1,0],R[0,0]))
    key=group+'/Collision/'+name+str(len(bounds))
    g=G.Cube.Define(st,key);g.CreateSizeAttr(1)
    g.AddTranslateOp().Set(Gf.Vec3d(*p))
    g.AddRotateZOp().Set(float(ang));g.AddScaleOp().Set(Gf.Vec3f(*map(float,dims)))
    g.CreateVisibilityAttr('invisible')
    P.CollisionAPI.Apply(g.GetPrim())
    bounds.append(dict(path=key,center=p.tolist(),size=dims,yaw=ang))
def mesh(v,faces,c):
    meshes[group,c].append((A(v)@R.T+T,faces))
def finish():
    for (path,c),pieces in meshes.items():
        vs=[]; inds=[]; counts=[]; off=0
        for pts,faces in pieces:
            vs.append(pts)
            for f in faces:counts.append(len(f));inds.extend(i+off for i in f)
            off+=len(pts)
        pts=np.vstack(vs).astype(np.float32)
        g=G.Mesh.Define(st,path+'/geo_'+c)
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
        g.CreateFaceVertexCountsAttr(counts);g.CreateFaceVertexIndicesAttr(inds)
        g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
        g.CreateExtentAttr([Gf.Vec3f(*pts.min(0).tolist()),Gf.Vec3f(*pts.max(0).tolist())])
        if c==oak:paint(g,'oak_veneer_01',np.column_stack([pts[:,0]*.74+pts[:,2]*.53,pts[:,1]*.78+pts[:,2]*.68]))
        elif path.endswith('Floor') and c in ('b5b5b4','b9b9b8','b5b6b6','b8b7b6'):paint(g,'smooth_concrete_floor',pts[:,:2]*.42)
        else:S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material(c))
def loft(rows,c,cap=True):
    n=len(rows[0]); k=len(rows)
    fs=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(k-1) for j in range(n)]
    if cap:fs.extend([list(reversed(range(n))),list(range((k-1)*n,k*n))])
    mesh(np.vstack(rows),fs,c)
def box(x,y,z,w,d,h,c,r=0,b=0):
    if not r and not b:
        mesh(A([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*[w/2,d/2,h/2]+[x,y,z],
             [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],c)
        return
    r=max(.0001,min(max(r,b),w*.49,d*.49));b=min(b,.95*r,h*.49)
    def row(dz,q):
        return [[x+sx*(w/2-r)+(r-q)*cos(a),y+sy*(d/2-r)+(r-q)*sin(a),z+dz]
            for i,(sx,sy) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]) for a in np.linspace(i*pi/2,(i+1)*pi/2,5)]
    rows=[row(-h/2+b,0),row(h/2-b,0)]
    if b:rows=[row(-h/2,b)]+rows+[row(h/2,b)]
    loft(rows,c)
def rod(a,b,r,c,r2=None,n=12):
    v=A(b)-A(a);v=v/(np.linalg.norm(v)+1e-14)
    u=np.cross(v,[0,0,1] if abs(v[2])<.98 else [1,0,0]);u/=np.linalg.norm(u)
    q=np.cross(v,u);arr=A([cos(t)*u+sin(t)*q for t in np.arange(n)*2*pi/n])
    loft([arr*r+a,arr*(r2 if r2!=None else r)+b],c)
def cyl(x,y,z,r,h,c,r2=None,n=24):
    rod([x,y,z-h/2],[x,y,z+h/2],r,c,r2,n)
def ball(x,y,z,w,d,h,c,n=16):
    loft([[[x+w*.5*cos(a)*cos(t),y+d*.5*cos(a)*sin(t),z+h*.5*sin(a)] for t in np.arange(n)*2*pi/n] for a in np.linspace(-1.54,1.54,10)],c)
def line(pts,r,c):
    for a,b in zip(pts,pts[1:]):rod(a,b,r,c,n=8)
def wire(start,end,drop,c=ink):
    a,b=A(start),A(end)
    line([a*(1-t)+b*t-[0,0,drop*4*t*(1-t)] for t in np.linspace(0,1,15)],.004,c)
def ring(x,y,z,r,s,c):
    line([(x+r*cos(a),y+r*sin(a),z) for a in np.linspace(0,2*pi,30)],s,c)
def front(x,y,z,w,h,c,r=.004):
    with pose(x,y,z,0,90):box(0,0,0,w,h,.004,c,r)
def table(x,y,w,d,c=oak,h=.74,legs=True,rounding=.012):
    box(x,y,h-.017,w,d,.034,c,rounding,.003)
    collision((x,y,h/2),(w,d,h))
    if legs:
        for i in [-1,1]:
            for j in [-1,1]:
                box(x+i*(w/2-.057),y+j*(d/2-.057),(h-.033)/2,.041,.041,h-.033,steel,.006)
    if c==oak:
        for _ in range(0):
            k=rnd(.025,.32)
            box(x+rnd(-(w-k)*.49,(w-k)*.49),y+rnd(-d*.47,d*.47),h+.0002,k,rnd(.0006,.0026),.0003,pick(['dbb38b','eac39a','d8b08a']))
def cup(x,y,z,filled=False):
    cyl(x,y,z+.038,.025,.076,cream,.035,36)
    cyl(x,y,z+.076,.035,.002,'d2c8b7',n=36)
    if filled:cyl(x,y,z+.077,.032,.001,'9e5d31',n=36)
    ring(x,y,z+.077,.035,.0019,white)
def bottle(x,y,z,h=.22,c='b8d7dd'):
    cyl(x,y,z+h*.36,.032,h*.72,c)
    cyl(x,y,z+h*.775,.032,h*.11,c,.015)
    cyl(x,y,z+h*.87,.014,h*.08,c)
    cyl(x,y,z+h*.94,.016,h*.08,white)
    cyl(x,y,z+h*.5,.0325,h*.29,'d6e4ec')
    cyl(x,y,z+h*.58,.033,h*.065,blue)
def wallprint(x,y,z,w,h,c):
    front(x,y,z,w,h,c)
    for i in range(7):
        front(x,y-.003,z+h*(.3-i*.105),w*rnd(.55,.83),h*(.055 if i==0 else .014),ink if c in (cream,paper,white) else white)

part('Shell/Floor')
box(W/2,L/2,-.061,W,L,.112,'8b8987')
collision((W/2,L/2,-.06),(W,L,.12),'ground')
for i in range(16):
    for j in range(25):
        x,y=i*.5,j*.464
        c=pick(['aaa6a5','ada9a8','aca9a7','afaba9']) if j<16 else pick(['b5b5b4','b9b9b8','b5b6b6','b8b7b6'])
        box(x+.25,y+.232,-.004,.4988,.4628,.008,c)
        if j>=16:
            for k in range(3):box(x+.25,y+(k+1)*.116,.00015,.499,.00075,.0002,'a3a3a0')
part('Shell/Walls')
for x,y,w,d in [(-.07,L/2,.14,L),(W+.07,L/2,.14,L),(W/2,-.07,W,.14),(W/2,L+.07,W,.14)]:
    part('Shell/Far' if x>W or y>L else 'Shell/Walls')
    box(x,y,H/2,w,d,H,cream)
    box(x,y,.049,w+.024,d+.024,.098,coal)
    collision((x,y,H/2),(w,d,H),'wall')
part('Shell/Walls')
for y in [3.54,8.28]:
    box(.088,y,H/2,.176,.54,H,white)
    box(.095,y,.05,.19,.55,.10,coal)
    collision((.09,y,H/2),(.18,.54,H))
def windows(x,y,a,width,count):
    with pose(x,y,0,a):
        box(0,0,1.59,width,.055,1.47,coal)
        for j in range(count):
            w=width/count
            k=(j-(count-1)/2)*w
            front(k,-.03,1.59,w-.047,1.371,'a4c9dc_lit')
            front(k,-.034,1.11,w-.05,.406,'718d99_lit')
            for _ in range(24):
                v=rnd(.06,.48)
                box(k+rnd(-.39*w,.39*w),-.038,.915+v*.5,rnd(.025,.10),.003,v,pick(['65838a','738f91','506970','62757e']))
            box(k,-.055,1.96,w-.038,.035,.047,coal)
            box(k,-.057,1.36,w-.038,.035,.045,coal)
            box(k-w*.5,-.057,1.59,.048,.055,1.43,blk)
        box(0,-.073,.85,width+.07,.15,.037,white)
        for i in range(count//2):
            w=width/(count//2)
            h=pick([.52,.66,.85,1.02])
            k=-width/2+w*(i+.5)
            box(k,-.105,2.403-h*.5,w-.012,.021,h,'d8d8d4')
            box(k,-.11,2.4-h,w,.034,.026,silver)
            for n in range(int(h/.036)):box(k,-.12,2.39-n*.036,w-.02,.005,.0016,'c3c3c1')
        box(0,-.11,2.41,width+.15,.23,.18,white)
part('Shell/Far')
windows(W-.02,6.04,-90,10.675,12)
part('Shell/Walls')
windows(6.48,.02,180,2.83,4)
# The emergency exit, sidelight and far door occupy the west wall.
for yc,wide in [(7.132,1.74),(1.13,.87),(10.48,.97)]:
    with pose(.023,yc,0,90):
        box(0,0,1.209,wide+.085,.065,2.418,steel)
        front(0,-.035,2.223,wide-.05,.31,'8d9c9e')
        num=2 if wide>1 else 1
        for i in range(num):
            k=(i-(num-1)/2)*wide/num
            box(k,-.044,1.014,wide/num-.012,.032,2.022,'929399')
            box(k,-.044,2.23,.024,.024,.27,steel)
            hx=(.344 if i==0 else -.344)+k
            rod((hx,-.058,.93),(hx,-.13,.93),.021,steel)
            ball(hx,-.133,.93,.068,.055,.068,silver)
        if num==2:
            for i,(xx,zz,cc) in enumerate([(-.66,1.48,white),(-.35,1.63,blue),(-.35,1.27,'80bace'),(-.105,1.67,'294075'),(.39,1.52,'64aadc')]):
                wallprint(xx,-.07,zz,[.207,.26,.253,.137,.365][i],[.296,.34,.294,.42,.508][i],cc)
            box(-.04,-.099,1.12,.152,.085,.091,blk,.014)
            box(.45,-.093,.93,.742,.034,.034,silver)
            front(.42,-.078,1.946,.313,.086,'38876e')
            front(.42,-.081,1.946,.23,.017,white)
            box(.674,-.113,1.964,.255,.104,.058,silver)
            box(-1.06,-.053,1.28,.115,.049,.134,white)
            front(-1.06,-.08,1.297,.087,.049,coal)
part('Ceiling')
box(W/2,L/2,H+.045,W,L,.09,'ecebe7')
for i in range(14):box(i*.6,L/2,H-.002,.006,L,.004,'adaca8')
for j in range(20):box(W/2,j*.6,H-.002,W,.006,.004,'adaca8')
for x,y in [(3.8,2.72),(4.6,8.23)]:
    box(x,y,H-.04,.9,.9,.08,white,.055)
    for i in [-1,1]:
        box(x+.352*i,y,H-.083,.071,.602,.012,'929694')
        box(x,y+.352*i,H-.083,.602,.071,.012,'929694')
    for i in range(31):box(x,y-.242+.016*i,H-.085,.505,.008,.01,'b6b7b4')
def soft(name,p,w,h,power,angle=0):
    o=UsdLux.RectLight.Define(st,root+'/Lighting/'+name)
    o.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
    if angle:o.AddRotateYOp().Set(float(angle))
    o.CreateWidthAttr(w);o.CreateHeightAttr(h);o.CreateIntensityAttr(power)
    o.CreateColorAttr(Gf.Vec3f(*((.905,.95,1.) if angle else (1.,.977,.942))))
for i,x in enumerate([1.36,3.76,6.34]):
    for j,y in enumerate([1.12,3.69,6.02,8.42,10.674]):
        box(x,y,H-.028,.39,1.24,.05,white,.01)
        box(x,y,H-.059,.335,1.18,.015,'fffcfa_lit')
        soft('Panel%d%d'%(i,j),(x,y,H-.08),.60,1.23,5300)
for i,y in enumerate([1.6,4.5,7.6,10.5]):soft('Window%d'%i,(W-.23,y,1.72),1.35,2.5,1350,90)
sky=UsdLux.DomeLight.Define(st,root+'/Lighting/Ambient')
sky.CreateIntensityAttr(280.)
sky.CreateColorAttr(Gf.Vec3f(.18,.24,.31))

import trimesh
def paint(g,name,uv):
    path=root+'/Materials/T_'+name
    if name not in mats:
        m=S.Material.Define(st,path)
        sh=S.Shader.Define(st,path+'/PBR');sh.CreateIdAttr('UsdPreviewSurface')
        t=Sdf.ValueTypeNames
        reader=S.Shader.Define(st,path+'/UV');reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',t.String).Set('st')
        tex=S.Shader.Define(st,path+'/Tex');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',t.Asset).Set(Sdf.AssetPath('./assets/textures/'+name+'_diff_1k.jpg'))
        tex.CreateInput('sourceColorSpace',t.Token).Set('sRGB')
        if name=='smooth_concrete_floor':
            tex.CreateInput('scale',t.Float4).Set(Gf.Vec4f(.38,.39,.39,1))
            tex.CreateInput('bias',t.Float4).Set(Gf.Vec4f(.41,.407,.395,0.))
        if name=='oak_veneer_01':
            tex.CreateInput('bias',t.Float4).Set(Gf.Vec4f(.144,.102,.052,0.))
        for axis in 'ST':tex.CreateInput('wrap'+axis,t.Token).Set('repeat')
        tex.CreateInput('st',t.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        sh.CreateInput('diffuseColor',t.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
        sh.CreateInput('roughness',t.Float).Set(.56)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
        mats[name]=m
    G.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv,dtype='f')))
    S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[name])
def geom(path,v,f):
    g=G.Mesh.Define(st,path)
    g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype='f')))
    g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,dtype='i')))
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(f,dtype='i').ravel()))
    g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
    g.CreateExtentAttr([Gf.Vec3f(*v.min(0).tolist()),Gf.Vec3f(*v.max(0).tolist())])
    return g
items=0
def prop(name,x,y,z,a=0,scale=1):
    global items
    items+=1
    scene=trimesh.load_scene('assets/'+name+'.gltf')
    v0,v1=scene.bounds
    offset=[(v0[0]+v1[0])/2,v0[1],(v0[2]+v1[2])/2]
    with pose(x,y,z,a):
        for i,m in enumerate(scene.dump()):
            vs=(m.vertices-offset)@tilt(90).T*scale
            g=geom(group+'/PH_'+name+str(items)+'_'+str(i),vs@R.T+T,m.faces)
            paint(g,name,m.visual.uv)
seat_count=0
def chair(x,y,a,model='Steelbook',color='393c42',head=False,coat=None):
    global seat_count
    seat_count+=1
    part('Seats/S%02d_%s'%(seat_count,model))
    with pose(x,y,0,a):
        data=np.load('assets/'+model+'.npz')
        for key in data.files:
            if not key.endswith('_v'):continue
            n=key[:-2]
            vs=data[key].copy()
            vs[:,:2]*=.91
            g=geom(group+'/'+n,vs@R.T+T,data[n+'_f'])
            c=dict(Nickel=steel,steel=silver,mil=steel,Leg=steel,net='494951',Fabric2=color,Fabric1='8b8785',White1=white,White2=white,Cushion=blk,seat=color).get(n,'202126')
            S.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material(c))
        collision((0,0,.491),(.616,.59,.982))
        if head:
            rod((0,.218,.95),(0,.26,1.145),.021,coal)
            box(0,.246,1.148,.303,.109,.165,blk,.052,.029)
        if coat:
            box(0,.25,.812,.491,.142,.582,coat,.065,.028)
            for i in [-1,1]:
                rod((i*.201,.21,1.009),(i*.29,.17,.45),.091,coat,.067,20)
                ball(i*.193,.22,1.012,.218,.182,.193,coat)
                if coat==cream:
                    for z in np.arange(.52,1.03,.095):box(0,.255,z,.521,.164,.105,coat,.062,.016)
def monitor(x,y,z,width=.58,mode=0,a=0,portrait=False):
    with pose(x,y,z,a):
        h=width*.588
        if portrait:h,width=width,h
        box(0,0,.009,.223,.178,.018,steel,.021)
        box(0,.05,.16,.06,.039,.31,steel,.007)
        z0=.126+h/2
        with pose(0,0,z0):
            box(0,0,0,width,.04,h,blk,.012,.004)
            front(0,-.021,0,width-.016,h-.021,('101317','263947_lit','d1dce3_lit','abbf78_lit')[mode])
            if mode:
                if mode==3:
                    for i in range(38):
                        front(rnd(-.39,.39)*width,-.024,rnd(-.39,.39)*h,.052,.014,pick(['5c7244','456550','769843','668a59']))
                    front(.014,-.027,0,width*.72,h*.87,'192638_lit')
                if mode==2:front(-width*.31,-.027,0,width*.276,h*.89,'8296a7_lit')
                for j in range(18):
                    u=-.234*width+rnd(0,.029)
                    for _ in range(3):
                        w=width*rnd(.035,.128)
                        front(u+w/2,-.03,h*(.35-j*.04),w,.0027,pick(['7192b6','c69b76','b7c4d6','90b6b2']) if mode!=2 else '637884',0)
                        u+=w+.007
def workstation(num,x,y,a,wide,mode,top=oak):
    part('Desks/D%02d'%num)
    with pose(x,y,0,a):
        table(0,0,wide,.74,top)
        if mode=='empty':
            monitor(.02,.053,.74,.69);return
        if mode=='user':
            box(0,.155,.807,1.29,.242,.017,white,.023)
            for i in [-1,1]:box(.587*i,.156,.77,.025,.224,.06,white)
            monitor(-.325,.17,.818,.629,2,8);monitor(.316,.17,.818,.629,3,-9)
            box(-.15,-.151,.743,.846,.411,.006,ink,.025)
            # black bear mascot with pink clothes
            with pose(.492,-.007,.742,-13):
                ball(0,0,.059,.122,.098,.104,'ec89a9')
                ball(0,0,.145,.168,.129,.135,ink)
                ball(0,-.064,.129,.046,.021,.025,white)
                for j in [-1,1]:
                    ball(j*.056,0,.19,.053,.042,.051,ink)
                    ball(j*.078,-.015,.096,.046,.048,.060,blk)
                    ball(j*.076,-.04,.102,.015,.009,.018,rose)
                    ball(j*.029,-.014,.017,.045,.062,.032,blk)
                    ball(j*.039,-.056,.153,.009,.009,.009,'545456')
            bottle(.635,.047,.74,.228)
            cyl(.604,-.083,.795,.03,.11,coal)
            cyl(.604,-.083,.853,.029,.006,silver)
            box(.386,-.224,.745,.181,.238,.008,paper)
            for k in range(14):box(.38,-.156-k*.01,.7495,.139,.0015,.0003,gray)
            for i in [-1,1]:ball(.18+i*.042,-.309,.753,.082,.066,.023,white)
        else:
            monitor(.03,.112,.74,.62,mode,a=rnd(-9,6))
            if wide>=1.31:monitor(-.455,.047,.74,.48,pick([0,1,2]),20,True)
            if num%2:prop('binder_notebook',.445,-.129,.742,-6,.49)
            bottle(-.51,-.214,.74,rnd(.18,.255));cup(.52,.024,.74)
            box(-.089,-.155,.743,.736,.36,.006,coal,.019)
        box(-.14,-.149,.76,.437,.155,.031,white if mode=='user' else blk,.013)
        for row in range(5):
            for col in range(16):box(-.335+col*.026,-.202+row*.026,.779,.023,.023,.013,(rose if col in [0,15] else ash) if mode=='user' else '454852',.003)
        ball(.184,-.152,.768,.069,.122,.047,white if mode=='user' else blk)
        box(-wide/2+.129,.114,.257,.212,.438,.514,blk,.024,.005)
        front(-wide/2+.128,-.11,.398,.158,.057,coal)
        wire((-.115,.31,.756),(-wide/2+.12,.34,.49),.338)
        if num%3==2:
            box(.387,.03,.275,.386,.51,.546,ash,.022)
            for j in range(3):box(.387,-.233,.106+.172*j,.36,.019,.163,white,.005)
# Window wall and dual banks of desks
workstation(1,1.967,.405,180,1.36,'empty',white)
workstation(2,3.445,.405,180,1.585,'user')
workstation(3,5.044,.405,180,1.58,1)
chair(2.02,1.04,7,color='82373b',head=True)
chair(3.956,1.199,-31,color='263859',coat='25252a')
chair(5.43,1.16,10,head=True)
for i,x in enumerate([2.89,4.36,5.83]):
    workstation(4+i,x,2.847,0,1.46,[1,2,0][i])
    workstation(7+i,x,3.605,180,1.46,[0,1,0][i],white if i==2 else oak)
    chair(x,2.121,179+i*6,color='303944',coat=[cream,'232323','b0adab'][i])
    chair(x+.06,4.417,-12+9*i,'Phineas' if i else 'Steelbook','636775',True)
part('Desks/Partition')
box(4.36,3.226,1.037,4.395,.038,.591,'c4c1be')
for x in [2.17,3.63,5.09,6.55]:box(x,3.226,1.048,.027,.048,.61,silver)
for i in range(8):front(2.51+i*.46,3.201,1.217,.075,.067,pick(palette))
workstation(10,6.633,.405,180,1.58,0,white)
chair(6.90,1.144,5,head=True)
for i in range(2):
    workstation(11+i,5.135+i*1.58,7.297,180,1.57,1,white)
    chair(5.107+i*1.58,8.019,4,'Phineas',head=True)
workstation(13,5.109,6.399,0,1.845,2)
chair(5.332,5.665,182,'Phineas')
# Conference table with two visitor chairs, two office chairs and rolling screen
part('Meeting/ConferenceTable')
table(2.196,7.397,2.32,1.025,white,.746,False,.114)
for x in (1.42,2.97):
    cyl(x,7.397,.375,.051,.677,steel)
    for i in [-1,1]:
        for j in [-1,1]:rod((x,7.397,.124),(x+i*.276,7.397+j*.399,.035),.024,steel)
prop('office_notepads',2.76,7.28,.748,5,.516)
box(2.12,7.41,.75,.36,.14,.008,gray,.016)
box(2.12,7.41,.755,.337,.127,.008,white,.014)
cyl(2.31,7.196,.768,.064,.042,sun)
cyl(2.31,7.196,.789,.036,.003,white)
for x,c in [(1.86,'d97b4d'),(1.919,white),(1.96,sun)]:box(x,7.285,.76,.039,.194,.024,c,.009)
chair(1.832,8.055,180,head=True)
chair(3.096,8.303,172,'Phineas','817f81')
chair(2.28,9.849,4,'Basic')
chair(3.24,9.844,-3,'Basic')
part('Meeting/Display')
with pose(.41,9.589,0,90):
    box(0,0,1.364,1.82,.09,1.048,white,.026)
    front(0,-.049,1.364,1.769,.997,ink)
    for i in [-1,1]:box(i*.263,0,.469,.108,.103,.859,blk)
    box(0,0,.123,1.24,.509,.083,blk,.025)
    for i in [-1,1]:
        for j in [-1,1]:ball(i*.51,j*.19,.055,.098,.098,.098,blk)
    collision((0,0,.934),(1.82,.54,1.87))
part('Meeting/Board')
with pose(6.366,9.286,0,2):
    for i in [-1,1]:
        x=i*.842
        box(x,0,.982,.038,.052,1.808,silver)
        box(x,0,.106,.066,.708,.052,white)
        for j in [-1,1]:ball(x,j*.31,.048,.061,.082,.091,blk)
    box(0,0,1.366,1.677,.04,1.037,steel)
    front(0,-.022,1.366,1.62,.978,'946b53')
    front(0,.022,1.366,1.62,.978,white)
    box(0,-.05,.807,1.659,.123,.026,silver)
    collision((0,0,.917),(1.75,.68,1.834))

# Rear worktop, bean-to-cup coffee station, water dispenser and refrigerators.
part('Coffee/Counter')
for x in (1.95,3.69):table(x,9.186,1.734,.70)
part('Coffee/Machine')
with pose(4.261,9.152,.741):
    box(0,0,.024,.249,.446,.046,'24232a',.037,.006)
    box(0,.073,.186,.246,.319,.338,'292a2e',.032,.009)
    box(0,.062,.347,.242,.335,.026,'16191e',.025,.004)
    box(0,.144,.369,.205,.16,.025,'2b2b2b',.018)
    box(0,.14,.383,.139,.073,.009,ink,.01)
    for i in range(8):box(0,.112+i*.008,.389,.118,.004,.004,coal)
    for i in range(12):box(-.093+i*.017,.003,.362,.007,.093,.005,coal,.002)
    box(0,-.102,.273,.25,.108,.154,'28292b',.022,.012)
    front(0,-.158,.28,.232,.116,'0d1016',.011)
    for i in [-1,1]:
        box(i*.118,-.081,.153,.012,.063,.212,'17181a',.005)
        box(i*.033,-.129,.169,.022,.042,.064,steel,.009)
        cyl(i*.012,-.145,.147,.006,.027,silver)
    box(0,-.134,.18,.096,.044,.054,ink,.008)
    front(0,-.159,.182,.058,.014,silver,.006)
    front(0,-.162,.182,.051,.009,ink)
    for i in range(4):
        xx=-.086+i*.054
        front(xx,-.161,.297,.014,.012,silver)
        front(xx,-.164,.298,.011,.009,blk)
        front(xx,-.162,.287,.018,.0018,ash)
        rod((xx,-.158,.251),(xx,-.163,.251),.0105,gray)
        rod((xx,-.163,.251),(xx,-.164,.251),.009,ink)
        front(xx,-.165,.251,.007,.0013,white)
    for i in range(3):front(-.031+i*.013,-.165,.269,.003,.002,'fffaf2_lit')
    box(0,-.152,.05,.225,.134,.013,silver,.024)
    for i in range(12):box(-.092+i*.0166,-.154,.057,.008,.098,.002,ink,.004)
    box(0,-.186,.059,.005,.014,.003,red)
    line([(-.116,-.073,.235),(-.141,-.105,.188),(-.141,-.148,.156)],.006,silver)
    rod((-.141,-.146,.168),(-.145,-.178,.067),.011,ink)
    cup(0,-.143,.059,True)
    collision((0,0,.189),(.254,.446,.378))
part('Coffee/Accessories')
box(3.939,9.052,.745,.247,.304,.009,'666777',.009)
for i in range(21):cup(3.936,9.01,.751+i*.009)
for j in range(3):cup(3.583+j*.092,8.962,.742,True)
for i,c in enumerate(['6c342a',sun,'ae693a','955132']):
    h=[.18,.239,.215,.158][i]
    x=3.664+i*.129
    box(x,9.229,.74+h/2,.117,.098,h,c,.011,.004)
    front(x,9.176,.833,.078,.071,cream)
    front(x,9.173,.838,.045,.024,'63342a')
    box(x,9.229,.746+h,.118,.014,.023,c)
for x,z in [(3.754,1.003),(3.908,1.054),(3.313,1.038)]:front(x,9.542,z,.069,.068,pick([rose,sun]))
box(3.279,9.241,.9,.443,.244,.317,'dddae9',.014)
for i in range(5):
    for j in range(3):
        x=3.138+j*.141;z=.776+i*.061
        front(x,9.115,z,.131,.054,'9599a6')
        front(x,9.111,z,.091,.024,pick(palette))
        box(x,9.1,z,.041,.024,.015,silver)
prop('stationery_supplies',3.296,9.217,1.06,48,.75)
prop('cardboard_box_01',1.491,9.16,.741,0,1.06)
prop('cardboard_box_01',1.963,9.157,.741,4,.881)
box(2.613,9.204,.899,.388,.353,.32,coal,.02)
for j in range(3):front(2.613,9.021,.796+j*.104,.36,.091,'55545a')
for i in range(4):cup(2.212+i*.114,9.04,.741)
# Under-counter printer, cable bundle, spare water jug and storage
def printer(x,y,z):
    box(x,y,z+.132,.417,.36,.262,white,.016,.005)
    box(x,y-.036,z+.254,.396,.321,.04,blk,.007)
    box(x-.026,y+.018,z+.296,.338,.284,.048,ash,.008)
    front(x,y-.183,z+.139,.376,.006,gray)
    front(x,y-.183,z+.215,.047,.015,blk)
    box(x,y-.198,z+.101,.269,.082,.022,white)
printer(4.105,9.096,0)
cyl(4.705,9.305,.167,.109,.334,'4099bb')
cyl(4.705,9.305,.35,.109,.069,'429ebc',.042)
cyl(4.705,9.305,.398,.043,.027,white)
box(4.6,8.959,.021,.071,.38,.042,cream)
for k in range(5):
    ring(4.61,9.036+k*.009,.059+.007*k,.101+.009*k,.004,white)
wire((4.545,9.32,.717),(4.64,9.051,.06),.18,white)
box(3.29,9.156,.254,.781,.568,.502,coal,.02)
for j in range(3):front(3.29,8.864,.084+j*.166,.755,.155,'484849')
for i in range(14):bottle(1.263+i%7*.082,9.18+(i//7)*.075,.006,.288)
part('Coffee/Fridges')
for i,x in enumerate([5.566,6.189]):
    box(x,9.172,.849,.617,.69,1.688,'dadcde',.039,.01)
    box(x,8.819,.86,.607,.073,1.652,blk,.028)
    for z,h in [(.551,1.006),(1.399,.569)]:box(x,8.762,z,.615,.079,h,'e5e9ee',.033,.011)
    box(x,9.159,1.842,.49,.428,.299,gray,.009)
    front(x,8.942,1.842,.485,.294,ink)
    front(x-.047,8.937,1.842,.325,.206,'242631')
    for z in [1.79,1.881]:rod((x+.186,8.939,z),(x+.186,8.916,z),.025,steel)
    for j in range(3):front(x-.22+j*.084,8.716,1.628-rnd(0,.095),.068,.076,pick(palette))
    collision((x,9.127,.854),(.623,.816,1.71))
x=5.024
box(x,9.132,.656,.391,.46,1.312,white,.031,.009)
box(x,8.837,.36,.39,.157,.72,white,.022)
box(x,8.837,1.157,.39,.157,.289,white,.022)
front(x,8.754,1.183,.259,.108,ash)
for i in [-1,1]:
    cyl(x+i*.063,8.836,.977,.018,.096,white)
    front(x+i*.063,8.75,1.11,.032,.014,blue if i==-1 else red)
box(x,8.819,.729,.287,.113,.015,steel,.011)
collision((x,9.058,.656),(.401,.63,1.312))
prop('cardboard_box_01',6.831,9.012,.005,-11,1.14)
prop('cardboard_box_01',6.851,9.042,.39,0,.87)

part('Coffee/Bookshelf')
with pose(.655,9.316):
    box(0,.165,.914,.872,.032,1.832,'b27847')
    for j in [-1,1]:box(j*.434,0,.914,.036,.351,1.828,'d3a671')
    for i in range(6):box(0,0,.074+i*.346,.896,.37,.029,'c38f59')
    collision((0,0,.914),(.91,.371,1.828))
    for i in range(5):
        x=-.404
        while x<.345:
            w=rnd(.023,.057);h=rnd(.192,.317)
            c=pick(palette+[white,cream,white,white,blk])
            box(x+w/2,.002,.088+i*.346+h/2,w,.253,h,c,.004)
            front(x+w/2,-.128,.149+i*.346,w*.78,.014,white if c!=white else red)
            front(x+w/2,-.128,.23+i*.346,w*.51,.065,ash)
            x+=w+.004
prop('cardboard_box_01',.831,8.786,.006,9,1.38)
collision((.831,8.786,.226),(.54,.61,.45))
part('West/Printers')
with pose(.217,2.425,0,90):
    table(0,0,1.369,.414,white,.548,False)
    for x in [-.662,-.181,.23,.662]:box(x,0,.263,.023,.405,.526,white)
    box(0,0,.028,1.337,.402,.056,ash)
    printer(-.407,0,.55)
    box(.414,0,.624,.409,.367,.152,coal,.012)
    front(.411,-.19,.611,.383,.089,white)
    box(.053,0,.749,.142,.194,.401,blue)
    front(.05,-.102,.748,.107,.246,white)
    box(.819,0,.219,.194,.374,.438,blk)
    collision((.819,0,.219),(.194,.374,.438))
    for i in range(4):ring(-.842,0,.012*i+.013,.125+i*.006,.006,gray)
    wire((.539,-.21,.627),(.811,-.224,.136),.273)
    line([(.741,-.24,.008),(.991,-.349,.007),(1.486,-.17,.008),(1.587,-.369,.008)],.008,white)
part('West/Recycling')
for i,c in enumerate(['78c6df','eea7bd','c5c1aa','e6e3dc']):
    y=4.241-i*.259;h=.341 if i!=3 else .594
    box(.182,y,h/2,.339,.249,h,c,.024,.009)
    box(.182,y,h,.295,.201,.011,coal,.03)
    if i==3:box(.182,y,h+.029,.35,.253,.078,blk,.028,.015)
    else:
        for n in range(4):ball(rnd(.09,.231),y+rnd(-.06,.06),h+.026,.09,.079,rnd(.04,.129),pick([ash,paper,cream]))
    collision((.182,y,h/2),(.35,.257,h))
part('West/Extinguisher')
cyl(1.973,3.346,.047,.124,.094,red)
cyl(1.973,3.346,.234,.082,.332,'c31b29')
ball(1.973,3.346,.398,.166,.166,.097,'c31b29')
box(1.973,3.346,.48,.149,.033,.036,blk,.009)
line([(1.937,3.346,.461),(1.867,3.346,.469),(1.85,3.346,.25)],.013,ink)
collision((1.973,3.346,.256),(.275,.25,.51))
# Rolling rack. Garments drape off individual wire hangers.
part('Obstacles/CoatRack')
with pose(3.81,6.565,0,87):
    for xx in [-.743,.743]:
        box(xx,0,.071,.042,.67,.044,white,.008)
        for s in [-1,1]:ball(xx,.292*s,.035,.051,.073,.064,blk)
        cyl(xx,0,.625,.022,1.115,white);cyl(xx,0,1.302,.017,.616,silver)
        cyl(xx,0,1.158,.035,.073,white)
    rod((-.792,0,1.608),(.792,0,1.608),.019,steel)
    rod((-.743,0,.13),(.743,0,.13),.016,white)
    collision((0,0,.805),(1.592,.654,1.61))
    for i in range(15):
        x=-.673+i*.094
        c=pick([rose,'58cfae','a280ce','77bce7',white,blk])
        with pose(x,0,0,rnd(-14,14)):
            line([(0,.033,1.593),(0,.035,1.634),(0,0,1.65),(0,-.034,1.635),(0,-.035,1.603),(0,0,1.551),(0,0,1.52)],.006,c)
            line([(0,0,1.518),(0,.218,1.425),(0,.208,1.392),(0,-.215,1.392),(0,-.222,1.42),(0,0,1.518)],.007,c)
            if i in [1,2,4,5,7,8,9,12,13]:
                bottom=rnd(.466,.802);coat=pick(['252529','1d202b','171a20','30333a']) if i!=1 else 'eee6d2'
                rows=[]
                for dz,w,d in [(bottom,.079,.252),(bottom+.12,.074,.249),(1.219,.049,.202),(1.421,.065,.224),(1.48,.04,.095),(1.53,.045,.075)]:
                    rows.append([[w*cos(t)+.009*cos(8*t),d*sin(t),dz+.01*cos(6*t)] for t in np.arange(28)*pi/14])
                loft(rows,coat)
                for s in [-1,1]:rod((0,.176*s,1.417),(.012,.269*s,bottom+.128),.073,coat,.056)
part('Desks/Tripod')
with pose(5.219,3.841,.743):
    cyl(0,0,.532,.009,1.056,blk)
    for j in [0,120,240]:
        with pose(0,0,0,j):rod((0,0,.291),(.162,0,.009),.009,blk)
    box(0,0,1.06,.088,.049,.035,blk)
part('Meeting/FoldedSeats')
box(6.969,7.541,.435,.437,1.103,.87,'99999b',.096,.05)
for i in range(3):box(6.743+i*.097,7.66,.501,.084,1.089,1.002,'a2a1a2',.04,.022)
collision((6.891,7.59,.483),(.514,1.22,.97))

finish()
views={k:v for k,v in json.loads(Path('scan_layout.json').read_text())['cameras'].items() if not k.startswith('P')}
for name,(eye,at,f) in views.items():
    cam=G.Camera.Define(st,root+'/Cameras/C'+name)
    cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(22.5);cam.CreateFocalLengthAttr(float(f))
    cam.CreateClippingRangeAttr(Gf.Vec2f(.018,1000))
    up=Gf.Vec3d(0,1,0) if name=='10_plan' else Gf.Vec3d(0,0,1)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*at),up).GetInverse())
st.GetRootLayer().Save()
Path('layout.json').write_text(json.dumps(dict(estimated=True,size_m=[W,L,H],colliders=bounds,cameras=views),indent=2))
print('CREATED',len(bounds),len(meshes),len(mats))
