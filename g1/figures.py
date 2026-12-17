"""Animated proxy artwork for the collision objects in the event tests."""
from pxr import UsdGeom as G, Gf,Vt
import numpy as np,math
def people(s,paint,wet=False,slip=False):
    root='/World/Actors'
    chair=G.Xformable(s.GetPrimAtPath('/World/Room/Seats/S04_Steelbook')).AddTranslateOp()
    def box(path,p,d,col,parent=root):
        g=G.Cube.Define(s,parent+'/'+path);g.CreateSizeAttr(1.)
        g.AddTranslateOp().Set(Gf.Vec3d(*p));g.AddScaleOp().Set(Gf.Vec3f(*d));paint(g,col)
        return g
    def actor(name,hue,seated=False):
        path=root+'/'+name;man=G.Xform.Define(s,path)
        move=man.AddTranslateOp();turn=man.AddRotateZOp()
        skin='c68862';pants='283a53';shoe='f2f0e8';hair='302522'
        def ball(k,center,sc,col):
            g=G.Sphere.Define(s,path+'/'+k);g.CreateRadiusAttr(1)
            op=g.AddTranslateOp();op.Set(Gf.Vec3d(*center));g.AddScaleOp().Set(Gf.Vec3f(*sc));paint(g,col)
            return op
        def limb(k,r,col):
            g=G.Capsule.Define(s,path+'/'+k);g.CreateRadiusAttr(r);paint(g,col)
            tr=g.AddTranslateOp()
            rot=g.AddOrientOp(precision=G.XformOp.PrecisionDouble)
            h=g.CreateHeightAttr(.21)
            def pose(t,a,b):
                a=np.asarray(a);b=np.asarray(b)
                tr.Set(Gf.Vec3d(*((a+b)*.5)),t);h.Set(float(np.linalg.norm(b-a)),t)
                rot.Set(Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*(b-a))).GetQuat(),t)
            return pose
        ball('Chest',(0,0,.312),(.142,.213,.274),hue)
        ball('Shirt',(0,0,.155),(.129,.174,.22),hue)
        ball('Hip',(0,0,.013),(.112,.17,.116),pants)
        ball('Neck',(.013,0,.562),(.076,.073,.118),skin)
        ball('Head',(.034,0,.681),(.113,.097,.146),skin)
        ball('Hair',(.007,0,.733),(.126,.106,.12),hair)
        ball('Nose',(.138,0,.665),(.024,.022,.026),skin)
        if seated:ball('Bun',(-.105,0,.732),(.071,.072,.069),hair)
        links=[]
        for j,sign in enumerate([-1,1]):
            k=str(j)
            ball('Eye'+k,(.132,.039*sign,.69),(.008,.008,.011),'302222')
            ball('Ear'+k,(.032,.095*sign,.664),(.026,.018,.034),skin)
            links.append((limb('Thigh'+k,.078,pants),limb('Shin'+k,.059,pants),
                  limb('Sleeve'+k,.065,hue),limb('Arm'+k,.047,skin),ball('Foot'+k,(0,0,0),(.135,.056,.056),shoe),
                  ball('Hand'+k,(0,0,0),(.055,.042,.068),skin)))
        def frame(i,x,y,phase,yaw=0.,run=False):
            amp=0 if phase==0 else (1. if run else .68)
            z=.535 if seated else .899+.025*amp*math.cos(phase*2)
            move.Set(Gf.Vec3d(x,y,z),i);turn.Set(float(yaw),i)
            for j,sign in enumerate([-1,1]):
                leg,shin,upper,arm,foot,hand=links[j]
                a=math.sin(phase)*sign*amp
                high=max(0,math.cos(phase)*sign)*amp
                hip=[0,.098*sign,0.]
                ankle=[.29*a,.106*sign,.096-z+high*(.195 if run else .102)]
                knee=[.06+.135*a+.16*high,.10*sign,-.422+.075*high]
                shoulder=[.007,.195*sign,.457]
                elbow=[-.145*a-.036,.246*sign,.193+.065*abs(a)]
                palm=[.075-.27*a,.248*sign,.15 if run else .015+.15*abs(a)]
                if seated:
                    knee=[.384,.116*sign,-.033];ankle=[.46,.12*sign,-.438]
                    elbow=[.036,.238*sign,.161];palm=[.273,.164*sign,.133]
                leg(i,hip,knee);shin(i,knee,ankle);upper(i,shoulder,elbow);arm(i,elbow,palm)
                foot.Set(Gf.Vec3d(ankle[0]+.05,ankle[1],ankle[2]-.036),i);hand.Set(Gf.Vec3d(*palm),i)
        return frame
    ped=actor('Pedestrian','bb4332' if wet else 'dd7734');sitter=actor('Student','2c8384',True)
    if wet:
        # Remove the old fixed door and the continuous west wall in the visible scene.
        for p in s.GetPrimAtPath('/World/Room/Shell/Walls').GetChildren():
            if not p.IsA(G.Mesh):continue
            m=G.Mesh(p);pts=np.array(m.GetPointsAttr().Get())
            ids=np.array(m.GetFaceVertexIndicesAttr().Get());counts=np.array(m.GetFaceVertexCountsAttr().Get())
            if len(ids)==0:continue
            v=pts[ids];sep=np.r_[0,np.cumsum(counts)[:-1]]
            mn=np.minimum.reduceat(v,sep);mx=np.maximum.reduceat(v,sep)
            hide=(mx[:,0]<.24)&(mx[:,1]>6.26)&(mn[:,1]<8.0)
            m.CreateHoleIndicesAttr().Set(np.flatnonzero(hide).astype('int32').tolist())
        for k,(y,wid) in enumerate([(3.131,6.262),(9.799,3.602)]):
            box('Wall'+str(k),(-.077,y,1.34),(.14,wid,2.68),'f1efeb')
        box('Lintel',(0,7.13,2.355),(.093,1.76,.66),'dfdfd9')
        box('Panel',(.04,7.566,1.014),(.05,.863,2.022),'929399')
        box('Sign',(.071,7.56,1.92),(.018,.38,.091),'21936c')
        box('Handle',(.099,7.55,.93),(.079,.72,.024),'e3e5e4')
        box('Hall',(-1.,6.68,-.021),(2.,1.88,.04),'8d8d8b')
        box('Behind',(-1.55,6.7,1.26),(.16,3.,2.52),'e8e6db')
        for j,y in enumerate([6.24,7.99]):box('Frame'+str(j),(.03,y,1.05),(.10,.045,2.10),'7d7b79')
        door=G.Xform.Define(s,root+'/Leaf');door.AddTranslateOp().Set(Gf.Vec3d(.068,6.267,0))
        swing=door.AddRotateZOp()
        box('Door',(0,.428,1.016),(.042,.856,2.024),'82858c',root+'/Leaf')
        box('Lever',(.055,.755,.922),(.076,.148,.038),'efeff0',root+'/Leaf')
        for j in [-1,1]:
            box('Poster'+str(j+1),(.028,.41+.158*j,1.52),(.008,.245,.315),'e6e4cd' if j==-1 else '6684a4',root+'/Leaf')
        for j,(x,y,r,l) in enumerate([(1.18,4.57,.207,.343),(1.12,4.79,.144,.203),(1.31,4.74,.126,.142),(1.265,4.32,.123,.109),(1.045,4.268,.04,.063),(1.396,4.882,.031,.045)]):
            g=G.Sphere.Define(s,root+'/Puddle'+str(j));g.CreateRadiusAttr(1.)
            g.AddTranslateOp().Set(Gf.Vec3d(x,y,.002));g.AddScaleOp().Set(Gf.Vec3f(r,l,.002))
            paint(g,'469db4')
    def pose(i,row):
        x,y,cx,cy=row[:4]
        if wet:swing.Set(float(-np.degrees(row[8])),i)
        chair.Set(Gf.Vec3d(0,cy-2.121,0),i)
        sitter(i,cx,cy,0.,90.)
        if wet:
            phase=(x+.62+6.718-y)*3.96;angle=-90*min(1.,max(0.,(x-2.35)/.50))
        else:phase=(x-.89)*6.33;angle=0
        ped(i,x,y,phase,angle,wet)
    return pose
