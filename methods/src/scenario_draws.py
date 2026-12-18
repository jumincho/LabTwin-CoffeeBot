"""Exact random scene generator for the paper cup trials. Requires NumPy only."""
import numpy as np

FAMILIES=['clear','across_east','across_west','hesitation','door_sprint','chair','south_aisle',
          'wet_floor','turn_back','two_people','late_return','door_chair','sprint_wet','aisle_chair','door_counterflow','turn_wet']
COLS=['id','family','speed','fill_ml','wet','damp','x0','x1','y','slope','speed_a','start','stopx','wait','return',
      'xb0','xb1','yb','slope_b','speed_b','start_b','door_t','swing','open_s','chair_t','duration','throw','shift','chair_wait','noise','scale','scale_b','appearance','appearance_b']
def suite(n,seed,split='train',ids=None):
    g=np.random.default_rng(seed)
    stress=split in ('ood','hard')
    domain=np.arange(10,16) if split=='ood' else np.arange(10)
    f=np.resize(domain,n) if ids is None else np.asarray(ids,int)
    if ids is None:g.shuffle(f)
    uni=lambda a,b:g.uniform(a,b,n)
    belongs=lambda *a:np.isin(f,a)
    speed=uni(.399,.426)
    fill=g.choice([58.,60.,64.,68.,72.],n) if not stress else g.choice([60.,72.,78.,82.],n)
    wet=belongs(7,12,15)
    slot=g.integers(0,6,n);second=g.random(n)<(.56 if stress else .25)
    pad=np.where((slot>=4)|((slot>=2)&(g.random(n)<.5)),slot-2,slot+2)
    window=1.36 if stress else 1.04
    ctime=20.70-32*(speed-.41);ltime=33.1-59*(speed-.41)
    stime=40.18-76*(speed-.41)
    door=belongs(4,11,12,14)
    seat=belongs(5,11,13)
    south=belongs(6,13)
    east=~belongs(2,9,10)&(~(south&(g.random(n)>.51)))
    waiting=belongs(3,8,10,15)
    returning=belongs(8,10,15)
    none=belongs(0,5,7)
    pair=belongs(9,14)
    l=np.where(south,uni(.39,.57),np.where(door,-.74,uni(.795,.99)))
    r=np.where(south,uni(1.83,1.89),uni(3.06,3.16))
    x0=np.where(east,l,r);x1=np.where(east,r,l)
    y=np.where(south,uni(2.42,2.82),np.where(door,uni(6.713,6.854),uni(6.18,7.15)))
    y=np.where(f==9,uni(6.84,7.11),y)
    slope=np.where(door,uni(-.025,.084),uni(-.14,.14))
    slope=np.where((f==9)|south,slope*.45,slope)
    refx=np.where(south,1.19,2.405+(y-6.70)*.90).clip(.98,2.89)
    velocity=np.where(door,uni(1.8,3.6 if stress else 2.98),uni(.65,1.72 if stress else 1.52))
    desired=np.where(south,ltime+(2.85-y)/.345,ctime+(6.70-y)/.266)
    desired+=uni(-window,window)-np.where(waiting,.62,.18)
    start=desired-np.abs(refx-x0)/velocity
    wait=np.where(waiting,uni(.65,2.75 if stress else 2.13),0.)
    stopx=refx+uni(-.24,.20)
    # All moving bodies remain on one of the mapped open strips.
    y2=np.where(f==9,y-.765,5.868+(y-6.78)*.2);slope_b=uni(-.055,.055)
    v2=uni(.84,1.61)
    x20=np.where(f==9,.81,3.14);x21=np.where(f==9,3.14,.81)
    s2=ctime+uni(.32,2.42)-np.abs(x20-1.91)/v2
    swing=uni(.32,.76) if not stress else uni(.22,.68)
    tt=np.where(door,start-swing-.07,200.)
    st=np.where(seat,stime+uni(-1.85,-.15),200.)
    slot=np.where(wet,slot,-1);pad=np.where(wet&second,pad,-1)
    noise=uni(.002,.012) if not stress else uni(.01,.027)
    # Optional appearance factors are only used by the actor renderer.
    scale=uni(.92,1.07);scale_b=uni(.90,1.06)
    a=np.stack([seed*100000+np.arange(n,dtype=np.int64),f,speed,fill,slot,pad,np.where(none,-2.5,x0),np.where(none,-2.5,x1),y,slope,
           velocity,start,stopx,wait,returning,np.where(pair,x20,-2.7),np.where(pair,x21,-2.7),y2,slope_b,
           v2,s2,tt,swing,uni(1.57,2.93),st,uni(.31,.76),uni(.46,.77),uni(-.17,.095),uni(1.08,2.65),noise,
           scale,scale_b,g.integers(0,10,n),g.integers(0,10,n)],1)
    assert a.shape==(n,len(COLS))
    return a
