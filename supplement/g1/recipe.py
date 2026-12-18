import numpy as np
KEYS=[('Power',.072,0.),('Double',.020,0.),('Aroma',-.043,.018),('Espresso',-.030,.068)]
# All cup contacts are at the centre of the loop, 70 mm in front of the cup.
tray=[5.001,10.985,.833]
supply=[4.804,10.924,.786]
park=[5.201,10.931,.776]
old=[4.765,11.000,.786]
waste=[4.844,10.997,.786]
second=[4.883,10.892,.799]
home=[5.066,10.856,.878]
init=[tray,supply,second]
sequence=[]
def add(t,point,kind='move',idx=-1):
    sequence.append((t,point,kind,idx))
def shift(t,j,a,b):
    add(t,a,'pick',j)
    add(t+.32,a)
    add(t+1.04,[a[0],10.849,.841 if a==tray else .857])
    add(t+1.94,[b[0],10.849,.841 if b==tray else .857])
    add(t+2.65,b,'place',j)
    add(t+2.96,b)
    add(t+3.48,[b[0],10.842,.85])
def button(t,j):
    n,x,z=KEYS[j]
    add(t,[5.001+x,10.921,.992+z],'extend',j)
    add(t+.60,[5.001+x,11.024,.992+z],'press',j)
    add(t+.90,[5.001+x,11.024,.992+z],'press',j)
    add(t+1.38,[5.001+x,10.918,.992+z],'release',j)
add(1.7,home)
shift(2.7,0,tray,old)
shift(7.1,1,supply,tray)
button(11.9,0)
add(14.2,[4.98,10.957,1.153])
add(14.96,[5.,11.06,1.145],'open')
add(15.82,[5.,10.998,1.26])
add(16.50,[5.,10.998,1.26])
add(17.2,[5.,11.06,1.145],'close')
add(17.75,[4.982,10.845,1.127])
add(18.45,[4.898,10.845,.907])
shift(19.,2,second,park)
shift(23.6,1,tray,waste)
add(27.82,park)
shift(28.,2,park,tray)
button(32.6,1)
button(34.4,2)
button(36.2,3)
add(38.7,[5.18,10.836,.941])
add(40.5,home)
add(41.5,[5.005,10.945,.835])
add(42.4,tray,'grasp',2)
