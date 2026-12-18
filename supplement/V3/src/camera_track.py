"""Edit-only camera list and line-of-sight tests, all with monotone source time.
No simulation transform is changed by the camera planner.
"""
import numpy as np, bpy, sys, json, os
from mathutils import Vector
from pathlib import Path
from blender_take import B, make, make_group,drive
def first(x,k,clip):
    y=np.flatnonzero(x)
    return int(np.clip(y[0] if len(y) else k,clip[0],clip[1]))
def itinerary(rec):
    n=len(rec['body'])
    x,y,z=rec['body'][:,0,:3].T
    t=np.arange(n)
    arrival=float(rec['arrival'])
    lift=int(json.loads(str(rec['meta']))['lift_frame'])
    at=lift+round(50*arrival)
    gone=(rec['first_fall']>=0) or (arrival<=0)
    head=first((t>3084)&(y<9.63),3248,(3132,3485))
    turn=first((t>head)&(x<3.60),3550,(head+111,3804))
    entry=first((t>turn)&(y<6.38),4106,(turn+177,4425))
    aisle=first((t>entry)&(y<4.4),4384,(entry+120,4640))
    east=first((t>aisle)&(y<2.82),4581,(aisle+100,5000))
    seat=first((t>east)&(x>2.69),4839,(east+80,5244))
    close=int(np.clip(at-6 if not gone else 5410,seat+71,n-307))
    goal=tuple(rec['goal'][:2]);u,v=goal
    shots=[
        ('Overview',(3.72,8.76,1.64),(4.912,10.71,.823),27,0),
        ('Clear',(5.38,10.698,1.139),(4.949,10.966,.87),30,91),
        ('Rinse cup',(5.39,10.483,1.286),(5.07,10.98,.881),32,379),
        ('Power',(5.30,10.702,1.112),(5.029,11.011,.989),57,764),
        ('Rinse',(5.295,10.676,1.034),(5.011,11.035,.887),40,875),
        ('Hopper',(5.421,10.694,1.459),(4.983,11.113,1.058),40,965),
        ('Move fresh',(5.353,10.437,1.371),(5.026,10.948,.832),34,1110),
        ('Retire water',(4.37,10.31,1.31),(4.935,10.998,.83),38,1448),
        ('Under spout',(5.408,10.699,1.129),(5.065,10.999,.86),31,1795),
        ('Choices',(5.249,10.673,1.078),(4.989,11.016,1.016),56,2132),
        ('Pour',(4.821,10.82,.954),(5.001,11.052,.864),48,2428),
        ('Grasp',(5.393,10.737,.994),(4.971,10.944,.893),39,2599),
        ('Turn',(3.651,9.1,1.598),(4.831,10.484,.772),26,2789),
        ('Pantry',(3.02,7.18,1.91),(4.47,8.68,.69),19,head),
        ('Opening',(2.001,5.31,2.47),(1.762,7.4,.745),17,turn),
        ('Floor',(3.631,3.57,2.277),(1.67,5.55,.704),21,entry),
        ('Rows',(.414,2.234,1.896),(1.64,3.768,.728),19,aisle),
        ('Chair',(1.142,1.102,2.267),(2.533,1.741,.78),18,east),
        ('Desk',(2.262,1.373,1.327),(2.977,.886,.851),26,seat),
        ('Release',(u-.178,v+.172,1.337),(u,v,.812),49,close),
        ('Level',(u-.063,v+.07,1.152),(u,v,.811),62,min(n-80,close+184)),
        ('Complete',(u-.54,v+.605,1.423),(u+.088,v+.203,.825),28,min(n-16,close+288))]
    if gone:
        if rec['first_fall']>=3491 and rec['first_fall']<4040:
            shots[14]=('Opening',(3.88,8.669,2.22),(2.091,7.126,.682),18,turn)
        if rec['first_fall']<0 and arrival<=0:
            shots=shots[:18]
        shots=shots[:13]+[shot for shot in shots[13:19] if shot[-1] < (int(rec['first_fall'])+80 if rec['first_fall']>=0 else n-1)]
        if rec['first_fall']>=0 and rec['first_fall']<2788:shots=shots[:13]
    # Match both hands and both possible cup locations with one fixed optical centre.
    slot=next(i for i,shot in enumerate(shots) if shot[0]=='Turn')
    shots[slot]=(*shots[slot][:-1],2825)
    shots.insert(slot,('Lifted',(5.003,10.895,1.361),(4.971,10.939,.854),46,2748))
    return shots
def make_camera(g,name,p,t,f):
    cam=make(g,'Take · '+name,bpy.data.cameras.new('Lab | '+name))
    cam.location=p
    cam.rotation_euler=(Vector(t)-Vector(p)).to_track_quat('-Z','Y').to_euler()
    cam.data.lens=f;cam.data.clip_start=.009
    cam.data.clip_end=62.
    return cam
def cameras(sc,rec):
    g=make_group('06   Replay    /    camera cuts')
    for q in list(sc.timeline_markers):
        if q.camera:sc.timeline_markers.remove(q)
    all=[];names=[]
    for name,p,t,f,k in itinerary(rec):
        obj=make_camera(g,name,p,t,f)
        names.append([name,k]);all.append(obj)
        mark=sc.timeline_markers.new(name,frame=k+1);mark.camera=obj
    sc['view_plan']=json.dumps(names)
    print("CUTS",sc["view_plan"],flush=True)
    sc.camera=all[0]
    for name,p,t,f in [
        ('Joint',(3.88,8.669,2.22),(2.091,7.126,.682),18),
        ('FallenA',(3.669,8.477,1.352),(2.51,7.182,.306),22),
        ('FallenB',(2.108,5.59,2.067),(2.441,7.231,.374),21),
        ('FallenC',(3.78,6.74,.71),(2.539,7.139,.344),20),
        ('FallenD',(1.865,7.07,2.904),(2.519,7.133,.193),30),
        ('FallenE',(1.615,8.604,1.346),(2.587,7.22,.291),21),
        ('FallenF',(3.028,5.666,1.331),(2.551,7.158,.236),22),
        ('East',(3.88,8.669,2.22),(1.927,7.126,.682),20),
        ('Side',(3.94,5.09,2.184),(1.865,7.064,.811),20),
        ('Door',(2.117,5.42,1.45),(1.399,6.936,.899),17),
        ('Crossing',(3.518,5.844,2.21),(1.565,7.135,.816),19),
        ('Desk B',(3.618,1.546,1.681),(2.91,.893,.825),27),
        ('Melamine',(2.522,.88,1.025),(2.914,.684,.828),38),
        ('Aisle B',(.623,5.70,2.32),(1.41,3.83,.68),17),
        ('Aisle C',(3.756,3.435,2.436),(1.475,4.111,.563),22),
        ('Low',(.414,3.169,.34),(1.628,4.822,.65),21),
        ('Waiting',(3.727,2.838,1.946),(2.636,1.56,.809),18)]:
        all.append(make_camera(g,name,p,t,f))
    return all
def sightline(sc,cam,point,margin=.04):
    from bpy_extras.object_utils import world_to_camera_view
    u,v,d=world_to_camera_view(sc,cam,Vector(point))
    if not (0.<u<1. and 0.<v<1. and d>.01):return 'outside'
    target=Vector(point);start=cam.matrix_world.translation;delta=target-start
    dg=bpy.context.evaluated_depsgraph_get()
    hit,p,normal,j,obj,mat=sc.ray_cast(dg,start,delta.normalized(),distance=max(.001,delta.length-margin))
    if not hit:return '.'
    if obj.name.startswith(('Shell','Enamel','Espresso','Water','Stream')):return 'g'
    return obj.name[:21].replace(' ','_')
def witness(sc,rec,cams,tag):
    out=[]
    for j in sorted(set(list(range(0,len(rec['body']),56))+[835,1001,2209,2296,2383,2500,2651,2790,3847,4540,4816,5404,5987])):
        sc.frame_set(j+1)
        p=rec['body'][j]
        positions=np.vstack((p[0,:3],p[0,:3]+[0.,0.,.443],p[24,:3],rec['cups'][j,0,:3],p[-2,:3]))
        if j<2780:positions=np.vstack([positions[-2:],rec['cups'][j,1:,:3]])
        for cam in (cams if j>=2780 else [sc.camera]):
            name=cam.name.split(' · ')[-1]
            if j>=2780 and name in ['Overview','Clear','Rinse cup','Rinse','Power','Move fresh','Retire water','Under spout','Choices','Pour','Grasp','Hopper']:continue
            ret=[sightline(sc,cam,t) for t in positions]
            out.append(dict(frame=j,name=name,current=cam==sc.camera,rays=ret))
    (B/'tmp'/('visibility_'+tag+'.json')).write_text(json.dumps(out))
    print('SIGHT',len(out),flush=True)
