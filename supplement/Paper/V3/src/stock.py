"""Static layer from measured auxiliary surfaces. Does not touch any moving object."""
from pathlib import Path
import numpy as np
from pxr import UsdGeom as G,UsdShade as S,Gf,Sdf
from fascia import MACHINE,finish
from drinkfilm import color
base=Path(__file__).resolve().parents[1]
def install(st):
    floor(st)
    clutter(st)
    loc=MACHINE.split('/BREW_____')[0]+'/Accessories__Counter_props'
    group=st.GetPrimAtPath(loc)
    for p in group.GetChildren():
        if p.GetName().startswith(('Accessories_____Coffee_packets','Roast_label','Weight_')):p.SetActive(False)
    packet=G.Xform.Define(st,'/World/Stock')
    f=base/'Twin/pantry/CoffeeSupplies.usdc'
    assert f.exists()
    packet.GetPrim().GetReferences().AddReference(str(f) if st.GetEditTarget().GetLayer().anonymous else '../Twin/pantry/CoffeeSupplies.usdc')
    for p in st.GetPrimAtPath(MACHINE+'/Casework').GetChildren():
        k=p.GetName()
        if k=='Steel_drip_tray':color(st,G.Mesh(p),'27282c',.21,.57)
        if k.startswith('Chrome_pillar'):color(st,G.Mesh(p),'242529',.29,.31)
        if k=='Front_cowling':color(st,G.Mesh(p),'393c42',.28,.09)
    # Support the small paper packaging by a dark base at the back of the counter.
    for j,(x,y,z,w,d,h) in enumerate([(4.579,11.359,.746,.486,.308,.012),(4.362,11.333,.796,.036,.214,.112)]):
        g=G.Cube.Define(st,f'/World/PacketBase{j}')
        g.CreateSizeAttr(1.);g.AddTranslateOp().Set(Gf.Vec3d(x,y,z))
        g.AddScaleOp().Set(Gf.Vec3f(w,d,h))
        color(st,g,'a18a68' if j==0 else 'd7c8a6',.79)

def floor(st):
    for target,key in [('Cool_tiles','hallstone'),('Warm_tiles','aislestone')]:
        p=st.GetPrimAtPath('/World/Lab/Vinyl_floor/'+target)
        mat=finish(st,key,key,.66,.032)
        g=G.Mesh(p)
        from pxr import Usd
        M=np.asarray(G.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        points=np.asarray(g.GetPointsAttr().Get())
        world=points@M[:3,:3]+M[3,:3]
        uv=world[:,:2]/1.24
        a=G.PrimvarsAPI(g).GetPrimvar('st')
        if not a:a=G.PrimvarsAPI(g).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.vertex)
        if a.IsIndexed():a.BlockIndices()
        a.SetInterpolation(G.Tokens.vertex)
        a.Set(uv.astype('f'))
        tex=S.Shader(st.GetPrimAtPath(str(mat.GetPath())+'/Texture'))
        for k in ('wrapS','wrapT'):tex.CreateInput(k,Sdf.ValueTypeNames.Token).Set('repeat')
        S.MaterialBindingAPI.Apply(p).Bind(mat)
def make():
    import cv2
    frame=cv2.imread(str(base/'records/field/native/images/video/1464.png'))
    def sample(k,x,y,quad,w,h):
        M=cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[0,h],[w,h]]),np.float32(quad)+np.float32([x,y]))
        tile=cv2.warpPerspective(frame,M,(w,h),flags=cv2.INTER_LANCZOS4+cv2.WARP_INVERSE_MAP)
        assert cv2.imwrite(str(base/'Twin/materials'/(k+'.png')),tile)
    sample('switchboard',596,1430,[[155,39],[216,39],[151,204],[215,204]],132,315)
    sample('towel',66,858,[[230,69],[272,76],[203,138],[239,148]],106,204)
    data=np.load(base/'Twin/visibility.npz')
    d=float(data['d']);k=data['count']
    src=cv2.imread(str(base/'Twin/floor.png'))[::-1]
    for k,x,y in [('hallstone',4.1,9.3),('aislestone',1.3,4.7)]:
        i,j=round(x*d),round(y*d);h=round(.31*d)
        tile=src[j-h:j+h,i-h:i+h]
        strip=np.concatenate([tile,tile[:,::-1]],1);repeat=np.concatenate([strip[::-1],strip])
        assert cv2.imwrite(str(base/'Twin/materials'/(k+'.png')),repeat)
def clutter(st):
    from desktop_art import patch
    def decal(name,x,y,z,w,h,tex):
        m=finish(st,name+'Ink',tex,.47,.082)
        xyz=np.array([[1,-1,0],[-1,-1,0],[-1,1,0],[1,1,0]])*[w*.5,h*.5,0.]+[x,y,z]
        # The reference view looks from the south. Keep the frame's left-to-right orientation.
        return patch(st,name,xyz,[[1,0],[0,0],[0,1],[1,1]],[[3,2,1,0]],m)
    decal('Breaker',5.3405,10.977,.04212,.066,.251,'switchboard')
    decal('TowelMark',4.639,11.2,.74912,.038,.071,'towel')
    def cyl(name,x,y,z,r,d,axis,c,rough):
        g=G.Cylinder.Define(st,'/World/Details/'+name)
        g.CreateAxisAttr(axis);g.CreateRadiusAttr(r);g.CreateHeightAttr(d)
        g.AddTranslateOp().Set(Gf.Vec3d(x,y,z))
        color(st,g,c,rough,.03)
    cyl('Scoop',4.461,10.976,.766,.022,.034,'Y','18171a',.27)
    cyl('ScoopHandle',4.531,10.976,.756,.0063,.103,'X','211f23',.31)
    cyl('Plug',5.345,11.143,.057,.025,.03,'Z','ecebe6',.48)
    for i in range(4):
        cyl('Load'+str(i),5.322,10.922+.056*i,.043,.0055,.0012,'Z','f47539',.31)
if __name__=='__main__':make()
